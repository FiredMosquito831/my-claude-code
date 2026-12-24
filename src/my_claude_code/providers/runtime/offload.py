"""Resolve providers on a worker thread, and never abandon their construction.

F-START-1b. Resolving a provider constructs its client -- the OpenAI SDK import
when it is cold (F-START-1a), ``AsyncOpenAI(...)``, an ``httpx.AsyncClient``,
the credential pool, the proxy plan -- all synchronous work. Both the startup
discovery sweep and the startup configured-model validator used to run it on
the event loop, one provider at a time: hundreds of milliseconds each, seconds
for the first one while the SDK was cold, and every request that arrived in
that window waited for the loop.

The construction now runs in a worker thread (``asyncio.to_thread``). The part
that needs care is cancellation. Cancelling the awaiting coroutine does *not*
stop a thread already inside ``create_provider``; the provider lands in the
generation's runtime when the worker returns, whatever the task's state. If
the sweep dropped its generation lease at the instant of cancellation, a
replaced (retired) generation could be cleaned up while that worker still
inserted its provider into it -- an abandoned task mutating a retired
generation (owner Q7).

So a cancelled await waits for the worker to land before the ``CancelledError``
is propagated. The sweep (or validator) holds a generation lease for its whole
run, and that lease is what keeps the generation out of cleanup until the
provider has been published into it; cleanup then closes every provider the
generation holds, including that one, exactly once. During a stop the wait is
bounded by the shared stop deadline: a worker still running past it is logged,
and the lease that task still holds keeps the generation unclosed (the
shutdown reports itself incomplete and stays retryable -- the same contract
:meth:`ProviderRuntimeManager._drain` has).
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
                    "graceful shutdown budget; its generation lease is still held.",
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
