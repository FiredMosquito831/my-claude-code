"""R06 pre-existing shape: the OpenAI-chat surface delegations forward aclose.

``providers/openai_chat/provider.py``: ``_stream_with_ceiling`` (the
marketplace wrapper) delegated to ``_stream_across_surfaces`` and
``_stream_across_surfaces`` delegated to the door stream
(``_stream_on_surface``) with a bare ``async for ...: yield`` and no close.
``async for`` does not close what it iterates: closing either generator at a
yield returned before the inner one was closed (the inner ``finally`` --
``response.aclose()`` and the limiter slot release -- ran about two loop turns
later from asyncio's asyncgen finalizer), and a failing close became an
unretrieved task exception. R01 fixed the ContextVar half of the keepalive-off
symptom; forwarding the close is its own shape, pinned here: on normal
completion, early close, cancellation and exception the inner door stream is
closed deterministically in the same task.
"""

import asyncio
from collections.abc import AsyncGenerator
from typing import Any

import pytest

from my_claude_code.application.model_metadata import (
    ResolvedResponseSurface,
    ResponseSurface,
    ResponseSurfaceSource,
)
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.openai_chat import create_openai_chat_provider
from my_claude_code.providers.openai_chat.response_surface import ResolvedSurfaceLadder
from tests.providers.support import passthrough_rate_limiter

FIRST = "event: message_start\n\n"
SECOND = "event: message_stop\n\n"


def _provider() -> Any:
    return create_openai_chat_provider(
        "inferhub",
        ProviderConfig(api_key="sk-test", base_url="https://api.inferhub.invalid/v1"),
        passthrough_rate_limiter(),
    )


def _request() -> MessagesRequest:
    return MessagesRequest(
        model="cc/claude-sonnet-4-6",
        max_tokens=64,
        messages=[Message(role="user", content="hi")],
        stream=True,
    )


def _door_inner(closed: list[str], *, mode: str) -> AsyncGenerator[str]:
    async def generator() -> AsyncGenerator[str]:
        try:
            yield FIRST
            if mode == "fail":
                raise RuntimeError("upstream failed mid-stream")
            if mode == "complete":
                yield SECOND
                return
            await asyncio.Event().wait()
        finally:
            closed.append("closed")

    return generator()


def _delegated_stream(
    provider: Any,
    monkeypatch: pytest.MonkeyPatch,
    closed: list[str],
    *,
    delegation: str,
    mode: str,
) -> Any:
    """The real delegation under test, over a recording door stream."""
    monkeypatch.setattr(
        provider,
        "resolved_surface_ladder",
        lambda model_id: ResolvedSurfaceLadder(
            candidates=(
                ResolvedResponseSurface(
                    ResponseSurface.CHAT_COMPLETIONS,
                    ResponseSurfaceSource.LEARNED,
                    "measured",
                ),
            )
        ),
    )
    monkeypatch.setattr(
        provider, "_stream_on_surface", lambda *a, **k: _door_inner(closed, mode=mode)
    )
    if delegation == "ceiling":
        monkeypatch.setattr(provider, "marketplace_choice_for", lambda model_id: None)
        return provider._stream_with_ceiling(
            _request(),
            input_tokens=0,
            request_id="req_r06b",
            reasoning=DEFAULT_REASONING_POLICY,
        )
    return provider._stream_across_surfaces(
        _request(),
        input_tokens=0,
        request_id="req_r06b",
        reasoning=DEFAULT_REASONING_POLICY,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("delegation", ["across_surfaces", "ceiling"])
async def test_early_close_closes_the_inner_stream_before_aclose_returns(
    monkeypatch: pytest.MonkeyPatch, delegation: str
) -> None:
    provider = _provider()
    closed: list[str] = []
    stream = _delegated_stream(
        provider, monkeypatch, closed, delegation=delegation, mode="park"
    )
    assert await anext(stream) == FIRST
    assert closed == []
    await stream.aclose()
    # Closed in the same task inside aclose(), before it returned.
    assert closed == ["closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delegation", ["across_surfaces", "ceiling"])
async def test_normal_completion_closes_the_inner_stream_once(
    monkeypatch: pytest.MonkeyPatch, delegation: str
) -> None:
    provider = _provider()
    closed: list[str] = []
    stream = _delegated_stream(
        provider, monkeypatch, closed, delegation=delegation, mode="complete"
    )
    chunks = [chunk async for chunk in stream]
    assert chunks == [FIRST, SECOND]
    assert closed == ["closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delegation", ["across_surfaces", "ceiling"])
async def test_cancellation_mid_stream_closes_the_inner_stream(
    monkeypatch: pytest.MonkeyPatch, delegation: str
) -> None:
    provider = _provider()
    closed: list[str] = []
    stream = _delegated_stream(
        provider, monkeypatch, closed, delegation=delegation, mode="park"
    )
    assert await anext(stream) == FIRST
    pending = asyncio.create_task(anext(stream))
    await asyncio.sleep(0.01)
    assert not pending.done()
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert closed == ["closed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("delegation", ["across_surfaces", "ceiling"])
async def test_an_exception_mid_stream_closes_the_inner_stream_and_propagates(
    monkeypatch: pytest.MonkeyPatch, delegation: str
) -> None:
    provider = _provider()
    closed: list[str] = []
    stream = _delegated_stream(
        provider, monkeypatch, closed, delegation=delegation, mode="fail"
    )
    assert await anext(stream) == FIRST
    with pytest.raises(RuntimeError, match="upstream failed mid-stream"):
        await anext(stream)
    assert closed == ["closed"]
