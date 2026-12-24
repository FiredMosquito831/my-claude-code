"""F-MEM-3: a replaced media stack closes once no lease uses it.

Before this, every media rebuild appended the replaced ``MediaLeaf``/pool node
to ``MediaRegistry._retired`` and left it open until ``close()`` at shutdown:
six rebuilds held six live stacks (each an ``httpx.AsyncClient``, transport,
pool and rate limiter) and nothing ever drained them. Now a lease covers every
in-flight stream and every pinned video-job client, a retired stack closes as
soon as its lease count reaches zero, and a stack a stream or a job is still
using stays open across the rebuild until that user lets go.
"""

import asyncio
import gc
import weakref
from typing import Any

import httpx
import pytest
from fastapi.responses import JSONResponse

from my_claude_code.api.media_video_routes import _client_for
from my_claude_code.application.media.executor import MediaExecutor
from my_claude_code.application.media.rails import MediaRouter
from my_claude_code.application.media.request import (
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.config.media_surfaces import MEDIA_OPERATION_IMAGE_GENERATE
from my_claude_code.config.settings import Settings
from my_claude_code.providers.media.registry import MediaRegistry

KEY = "xai-" + "a" * 40
REBUILT_KEY = "xai-" + "b" * 40


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "XAI_API_KEY": KEY,
            "MODEL_IMAGE": "xai/grok-2-image",
            "PROVIDER_RETRY_ATTEMPTS": "1",
        }
    )


def _ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "aGVsbG8="}]})


def _leases(node: object) -> Any:
    typed: Any = node
    return typed._leases


async def _wait_closed(leases: Any, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not leases.closed:
        assert asyncio.get_running_loop().time() < deadline, (
            "the retired stack never closed"
        )
        await asyncio.sleep(0)


def test_six_rebuilds_close_every_replaced_stack_and_leave_no_live_reference() -> None:
    async def run() -> None:
        registry = MediaRegistry(transport=httpx.MockTransport(_ok))
        settings = _settings()
        refs: list[weakref.ReferenceType[object]] = []
        previous: Any = None
        current: Any = None
        for index in range(6):
            changed = settings.model_copy(
                update={"xai_api_key": f"xai-{'b' * 39}{index}"}
            )
            node = registry.resolve("xai", changed)
            refs.append(weakref.ref(node))
            current = _leases(node)
            del node
            await asyncio.sleep(0)
            if previous is not None:
                # Resolving a changed key retired the stack that was current:
                # idle, so it has already closed.
                assert previous.retired is True
                assert previous.closed is True
                previous = None
            previous, current = current, None
        current = previous
        # The six replaced stacks are idle: each has closed and only the
        # current one is still live.
        await registry.drain_retired()
        closed = await registry.drain_retired()
        assert closed == 0  # nothing left to drain: the tasks already closed them
        assert not current.closed
        assert registry._retired == []
        del current, previous
        # Only the entry the registry still serves is alive.
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
        assert all(ref() is None for ref in refs[:-1])
        assert refs[-1]() is not None
        await registry.close()
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
        assert refs[-1]() is None
        assert registry._retired == []

    asyncio.run(run())


def test_an_in_flight_stream_keeps_its_stack_open_across_a_rebuild() -> None:
    async def run() -> None:
        started = asyncio.Event()
        gate = asyncio.Event()

        async def handler(request: httpx.Request) -> httpx.Response:
            started.set()
            await gate.wait()
            return _ok(request)

        registry = MediaRegistry(transport=httpx.MockTransport(handler))
        settings = _settings()
        request = MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="",
            body={"prompt": "a lighthouse"},
        )
        plan = MediaRouter(settings).plan(request)
        node = registry.resolve("xai", settings)
        leases = _leases(node)
        ref = weakref.ref(node)
        del node

        stream: Any = MediaExecutor(registry.resolver(settings)).execute(
            plan, request_id="req-in-flight"
        )

        async def _first_chunk() -> object:
            return await anext(stream)

        pending = asyncio.create_task(_first_chunk())
        await asyncio.wait_for(started.wait(), 5.0)
        # The request is on the wire through the old stack: a rebuild retires
        # it, and it must NOT be closed while the stream is still using it.
        rebuilt = registry.resolve(
            "xai", settings.model_copy(update={"xai_api_key": REBUILT_KEY})
        )
        assert ref() is not None
        assert leases.retired is True
        assert leases.active == 1
        # Give any close task the rebuild scheduled a turn: the stack must
        # stay open while the stream is still using it.
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert leases.closed is False
        assert ref() is not None
        gate.set()
        first = await asyncio.wait_for(pending, 5.0)
        assert isinstance(first, MediaResponse)
        assert first.status_code == 200
        await stream.aclose()
        await _wait_closed(leases)
        await registry.drain_retired()
        assert leases.closed is True
        assert registry._retired == []
        stream = None
        del rebuilt, leases, pending, plan, request
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
        assert ref() is None
        await registry.close()

    asyncio.run(run())


def test_a_pinned_job_client_keeps_its_stack_open_across_a_rebuild() -> None:
    async def run() -> None:
        registry = MediaRegistry(transport=httpx.MockTransport(_ok))
        settings = _settings()
        fingerprint = registry.key_fingerprint(settings, "xai", 0)
        node = registry.resolve("xai", settings)
        leases = _leases(node)
        ref = weakref.ref(node)
        del node
        client = registry.job_client(
            settings,
            "xai",
            key_fingerprint=fingerprint,
            key_index=0,
            proxy_label=None,
        )
        assert client is not None
        assert leases.active == 1
        rebuilt = registry.resolve(
            "xai", settings.model_copy(update={"xai_api_key": REBUILT_KEY})
        )
        assert ref() is not None
        assert leases.retired is True
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert leases.closed is False
        # The job's call still goes out through the leaf it was pinned to.
        response = await client.call(
            MEDIA_OPERATION_IMAGE_GENERATE,
            "job-1",
            model="grok-2-image",
            request_id="req-job",
        )
        assert response.status_code == 200
        assert leases.closed is False
        await client.release()
        await _wait_closed(leases)
        assert leases.closed is True
        # Releasing twice is harmless.
        await client.release()
        await registry.drain_retired()
        del rebuilt, client, leases
        gc.collect()
        await asyncio.sleep(0)
        gc.collect()
        assert ref() is None
        await registry.close()

    asyncio.run(run())


def test_client_for_hands_out_a_leased_job_client() -> None:
    async def run() -> None:
        registry = MediaRegistry(transport=httpx.MockTransport(_ok))
        settings = _settings()
        node = registry.resolve("xai", settings)
        leases = _leases(node)
        del node
        job = {
            "job_id": "job-1",
            "provider": "xai",
            "key_index": 0,
            "key_fingerprint": registry.key_fingerprint(settings, "xai", 0),
            "proxy_label": None,
        }
        client = _client_for(settings, registry, job)
        if isinstance(client, JSONResponse):
            pytest.fail(f"a job client was expected, got {client.status_code}")
        assert leases.active == 1
        await client.release()
        assert leases.active == 0
        await registry.close()

    asyncio.run(run())
