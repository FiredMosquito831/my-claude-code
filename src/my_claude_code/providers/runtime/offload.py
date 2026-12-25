"""Resolve providers on a worker thread, and never abandon their construction.

F-START-1b. Resolving a provider constructs its client -- the OpenAI SDK import
when it is cold (F-START-1a), ``AsyncOpenAI(...)``, an ``httpx.AsyncClient``,
the credential pool, the proxy plan -- all synchronous work. Both the startup
discovery sweep and the startup configured-model validator used to run it on
the event loop, one provider at a time: hundreds of milliseconds each, seconds
for the first one while the SDK was cold, and every request that arrived in
that window waited for the loop.

The construction now runs in a worker thread (``asyncio.to_thread``). The part
that needs care is ownership across cancellation. Cancelling the awaiting
coroutine does *not* stop a thread already inside ``create_provider``, nor one
still queued in the executor; the provider lands in the generation's runtime
when the worker returns, whatever the task's state.

R04: the runtime counts its own in-flight constructions
(``ProviderRuntime.resolve_provider``): while one is pending the generation's
lease is not released and its cleanup does not run, and a construction that
finishes late on a closed runtime is never published and is closed exactly
once by the runtime's late closer. A worker still queued when its generation
closes constructs nothing on landing (the closed runtime refuses it).

Without a stop request a cancelled await keeps waiting for the worker to land
before the ``CancelledError`` is propagated. During a stop the wait is bounded
by the shared stop deadline: a worker still running past it is logged and the
``CancelledError`` is raised at once (the stop never hangs). The caller's
``finally`` releases its lease, but the runtime's pending-flight accounting
keeps the generation owned; ``ProviderRuntimeManager.close()`` reports the
shutdown incomplete and stays retryable, and the landing flight closes the
retired generation (the same contract :meth:`ProviderRuntimeManager._drain`
has).
"""

import asyncio
from collections.abc import Callable

from loguru import logger

from my_claude_code.core.stop_deadline import stop_deadline


async def resolve_provider_off_loop[T](
    resolver: Callable[[str], T], provider_id: str
) -> T:
    """Resolve ``provider_id`` through ``resolver`` in a worker thread.

    ``resolver`` is a synchronous ``Callable[[str], T]`` (a generation lease's
    or a runtime's ``resolve_provider``). Construction errors propagate from
    the worker unchanged. Cancellation is delivered only after an in-flight
    construction has landed, bounded by the shared stop deadline.
    """

    worker: asyncio.Future[T] = asyncio.ensure_future(
        asyncio.to_thread(resolver, provider_id)
    )
    cancelled = False
    while not worker.done():
        try:
            await asyncio.shield(worker)
        except asyncio.CancelledError:
            if not cancelled:
                cancelled = True
                # One debug line is enough however often the caller is cancelled.
                logger.debug(
                    "Provider construction for {} outlives its cancelled await; "
                    "waiting for the worker to land before releasing the generation",
                    provider_id,
                )
            deadline = stop_deadline()
            if not deadline.requested:
                continue
            try:
                await asyncio.wait_for(
                    asyncio.shield(worker), deadline.teardown_remaining()
                )
            except TimeoutError:
                if worker.done() and not worker.cancelled():
                    worker.exception()
                logger.warning(
                    "Provider construction for {} did not finish within the "
                    "graceful shutdown budget; its generation stays owned until "
                    "the worker lands.",
                    provider_id,
                )
                raise asyncio.CancelledError from None
            except asyncio.CancelledError:
                # Cancelled again while bounded: loop; the next pass re-reads
                # the remaining stop budget.
                continue
    if cancelled:
        if worker.done() and not worker.cancelled():
            worker.exception()
        raise asyncio.CancelledError
    return worker.result()
