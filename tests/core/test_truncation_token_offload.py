"""F-ST-3c: the truncation/splice one-shot token count runs on the token pool.

A committed stream that fails before any ``message_delta`` carried
``output_tokens`` has its truncation usage estimated by ``count_text_tokens``
over everything the reader saw -- 228 ms per MB of tiktoken on the event loop
when ``freeze_stream`` / ``close`` ran synchronously. ``freeze_stream_async``
and ``close_async`` compute the identical integer with the identical function
over the identical text on the existing ``mcc-tokens`` pool; when the upstream
reported a count nothing is counted and no await happens.

Pinned here:
* ``count_text_tokens_async`` returns the sync value and runs on another thread;
* async ``freeze_stream`` / ``close`` are equal in every field and every frame
  to the synchronous results, for text/thinking/incomplete-tool shapes, and
  the count recorded off the loop;
* with a reported ``output_tokens`` the count function is never called;
* the truncation flags (``max_tokens`` stop reason, ``ended_cleanly``,
  ``incomplete_tool_use``, state ``IN_TOOL_USE``, ``abandoned`` payload) are
  unchanged on the async path.
"""

import json
import threading

import pytest

from my_claude_code.core.anthropic import tokens as tokens_module
from my_claude_code.core.anthropic.streaming.splice import (
    SpliceState,
    freeze_stream,
    freeze_stream_async,
)
from my_claude_code.core.anthropic.streaming.truncation import (
    CommittedStreamTracker,
)


def _ev(name: str, payload: dict[str, object]) -> str:
    return f"event: {name}\ndata: {json.dumps(payload)}\n\n"


def _tracker(
    text_parts: list[str],
    *,
    thinking: bool = False,
    incomplete_tool: bool = False,
    usage: int | None = None,
    stop_reason_sent: bool = False,
) -> CommittedStreamTracker:
    tracker = CommittedStreamTracker()
    tracker.observe(
        _ev(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "m",
                    "content": [],
                    "usage": {"input_tokens": 41},
                },
            },
        )
    )
    index = 0
    if thinking:
        tracker.observe(
            _ev(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            )
        )
        tracker.observe(
            _ev(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "thinking_delta", "thinking": "hmm " * 20},
                },
            )
        )
        index += 1
    tracker.observe(
        _ev(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": index,
                "content_block": {"type": "text", "text": ""},
            },
        )
    )
    for part in text_parts:
        tracker.observe(
            _ev(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {"type": "text_delta", "text": part},
                },
            )
        )
    if incomplete_tool:
        index += 1
        tracker.observe(
            _ev(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "Bash",
                        "input": {},
                    },
                },
            )
        )
        tracker.observe(
            _ev(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": index,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": '{"command": "ls',
                    },
                },
            )
        )
    if stop_reason_sent or usage is not None:
        payload: dict[str, object] = {"type": "message_delta", "delta": {}}
        if stop_reason_sent:
            payload["delta"] = {"stop_reason": "end_turn", "stop_sequence": None}
        if usage is not None:
            payload["usage"] = {"input_tokens": 41, "output_tokens": usage}
        tracker.observe(_ev("message_delta", payload))
    return tracker


@pytest.mark.asyncio
async def test_count_text_tokens_async_returns_the_sync_value_on_the_pool(
    monkeypatch,
) -> None:
    main_thread = threading.get_ident()
    seen_threads: list[int] = []
    real = tokens_module.count_text_tokens

    def recording(text: str) -> int:
        seen_threads.append(threading.get_ident())
        return real(text)

    monkeypatch.setattr(tokens_module, "count_text_tokens", recording)
    for text in ("", "hello world", "héllo 中文 😀 " * 400):
        expected = real(text)
        assert await tokens_module.count_text_tokens_async(text) == expected
    assert len(seen_threads) == 3
    assert all(thread != main_thread for thread in seen_threads)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("text_parts", "thinking", "incomplete_tool", "stop_reason_sent"),
    [
        (["Hello ", "world"], False, False, False),
        (["é中😀 ", "x" * 4000], True, False, False),
        ([], False, True, False),
        (["partial", " answer"], False, False, True),
    ],
)
async def test_async_freeze_and_close_equal_the_sync_results(
    monkeypatch,
    text_parts: list[str],
    thinking: bool,
    incomplete_tool: bool,
    stop_reason_sent: bool,
) -> None:
    sync_tracker = _tracker(
        text_parts,
        thinking=thinking,
        incomplete_tool=incomplete_tool,
        stop_reason_sent=stop_reason_sent,
    )
    expected_freeze = freeze_stream(sync_tracker)
    expected_close = sync_tracker.close(reason="timeout")
    expected_flags = (
        sync_tracker.closable,
        sync_tracker.incomplete_tool_use,
        sync_tracker.consumed_output_tokens,
    )

    main_thread = threading.get_ident()
    seen_threads: list[int] = []
    real = tokens_module.count_text_tokens

    def recording(text: str) -> int:
        seen_threads.append(threading.get_ident())
        return real(text)

    monkeypatch.setattr(tokens_module, "count_text_tokens", recording)
    async_tracker = _tracker(
        text_parts,
        thinking=thinking,
        incomplete_tool=incomplete_tool,
        stop_reason_sent=stop_reason_sent,
    )
    actual_freeze = await freeze_stream_async(async_tracker)
    actual_close = await async_tracker.close_async(reason="timeout")

    assert actual_freeze == expected_freeze
    assert actual_close == expected_close
    assert actual_close.frames == expected_close.frames
    assert actual_close.stop_reason_sent == "max_tokens"
    assert actual_close.ended_cleanly is True
    assert (
        async_tracker.closable,
        async_tracker.incomplete_tool_use,
        async_tracker.consumed_output_tokens,
    ) == expected_flags
    if thinking:
        assert actual_freeze.state is SpliceState.IN_TEXT
        assert actual_freeze.prefix_thinking == sync_tracker.thinking_prefix
    if incomplete_tool:
        assert actual_freeze.state is SpliceState.IN_TOOL_USE
    # The two async calls each counted once, both off the event-loop thread.
    assert len(seen_threads) == 2
    assert all(thread != main_thread for thread in seen_threads)


@pytest.mark.asyncio
async def test_reported_usage_skips_the_count_entirely(monkeypatch) -> None:
    sync_tracker = _tracker(["Hello ", "world"], usage=333, stop_reason_sent=True)
    expected_freeze = freeze_stream(sync_tracker)
    expected_close = sync_tracker.close(reason="upstream")
    assert expected_freeze.output_tokens == 333

    def refuse(_text: str) -> int:
        raise AssertionError("counted although the upstream reported output_tokens")

    monkeypatch.setattr(tokens_module, "count_text_tokens", refuse)
    async_tracker = _tracker(["Hello ", "world"], usage=333, stop_reason_sent=True)
    assert await freeze_stream_async(async_tracker) == expected_freeze
    assert await async_tracker.close_async(reason="upstream") == expected_close


@pytest.mark.asyncio
async def test_abandoned_payload_for_incomplete_tool_is_unchanged() -> None:
    tracker = _tracker(["some text"], incomplete_tool=True)
    abandoned = tracker.abandoned(reason="incomplete_tool_use")
    assert abandoned.frames == ()
    assert abandoned.ended_cleanly is False
    assert abandoned.stop_reason_sent is None
    assert abandoned.incomplete_tool_call == {"name": "Bash", "chars": 15}
    freeze = await freeze_stream_async(tracker)
    assert freeze.state is SpliceState.IN_TOOL_USE
    assert freeze.output_tokens == tracker.consumed_output_tokens
