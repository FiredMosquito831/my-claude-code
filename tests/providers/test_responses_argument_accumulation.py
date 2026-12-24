"""F-ST-3a: Responses tool arguments accumulate in a list, not with ``+=``.

``ResponsesStreamConverter`` kept each active tool call's streamed ``arguments``
and ``raw_input`` in a string and did ``tool["arguments"] += delta`` /
``tool["raw_input"] += delta`` on every event. That is quadratic in the size
of one tool call -- 1 MB of 64-character deltas took ~660 ms (function_call)
and ~1.4 s (custom_tool_call) on this machine. The pieces are now appended to
a list and joined only where the whole string is needed (``output_item.done``);
what is emitted, and the final JSON a client assembles, are unchanged.

Pinned here:
* the emitted input_json_delta pieces join to the exact arguments, across
  whole / 1-character / chunked delta splits and unicode + escapes;
* ``output_item.done`` emits only the missing suffix (or nothing when the
  completed item disagrees), and the no-deltas fallback still emits ``{}``;
* custom_tool_call's ``{"input": ...}`` envelope, open/close and suffix;
* 1 MB of arguments stays linear where the ``+=`` form took 0.7-1.4 s.
"""

import json
import time
from collections.abc import Iterable, Sequence
from typing import Any

import pytest

from my_claude_code.core.anthropic.stream_contracts import parse_sse_text
from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger
from my_claude_code.providers.openai_responses import ResponsesStreamConverter

_ARGS = '{"command": "echo h\\u00e9llo \\u4e2d\\u6587 \\ud83d\\ude00 \\"q\\" \\\\ b", "timeout": 12}'


def _convert(frames: Iterable[dict[str, Any]]) -> list[str]:
    ledger = AnthropicStreamLedger("msg_x", "gpt-6-sol", input_tokens=0)
    converter = ResponsesStreamConverter(ledger, output_reasoning=False)
    out = [ledger.message_start()]
    for frame in frames:
        out.extend(converter.feed(frame))
    out.extend(converter.finish())
    return out


def _frames(sse: list[str]) -> list[tuple[str, dict[str, Any]]]:
    parsed = []
    for frame in sse:
        parsed.extend(
            (event.event or str(event.data.get("type", "")), event.data)
            for event in parse_sse_text(frame)
        )
    return parsed


def _delta_payload(events: list[tuple[str, dict[str, Any]]]) -> str:
    parts = []
    for name, data in events:
        if name == "content_block_delta":
            delta = data["delta"]
            if delta.get("type") == "input_json_delta":
                parts.append(delta["partial_json"])
    return "".join(parts)


def _function_frames(
    item_id: str, chunks: Sequence[str], done_arguments: Any
) -> list[dict[str, Any]]:
    item = {
        "type": "function_call",
        "id": item_id,
        "call_id": "call_1",
        "name": "Bash",
        "arguments": "",
    }
    frames: list[dict[str, Any]] = [
        {"type": "response.output_item.added", "item": item}
    ]
    frames.extend(
        {
            "type": "response.function_call_arguments.delta",
            "item_id": item_id,
            "delta": piece,
        }
        for piece in chunks
    )
    done_item: dict[str, Any] = {
        "type": "function_call",
        "id": item_id,
        "call_id": "call_1",
        "name": "Bash",
    }
    if done_arguments is not None:
        done_item["arguments"] = done_arguments
    frames.append({"type": "response.output_item.done", "item": done_item})
    frames.append({"type": "response.completed", "response": {"status": "completed"}})
    return frames


@pytest.mark.parametrize("step", [len(_ARGS), 7, 1])
def test_function_call_argument_parts_join_to_the_streamed_arguments(
    step: int,
) -> None:
    chunks = [_ARGS[index : index + step] for index in range(0, len(_ARGS), step)]
    events = _frames(_convert(_function_frames("fc_1", chunks, _ARGS)))

    starts = [data for name, data in events if name == "content_block_start"]
    assert len(starts) == 1
    assert starts[0]["content_block"]["type"] == "tool_use"
    assert starts[0]["content_block"]["name"] == "Bash"
    assert _delta_payload(events) == _ARGS
    assert sum(1 for name, _ in events if name == "content_block_stop") == 1


def test_function_call_done_emits_only_the_missing_suffix() -> None:
    prefix = '{"command": "echo'
    full = _ARGS
    events = _frames(_convert(_function_frames("fc_1", [prefix], full)))
    assert _delta_payload(events) == full
    deltas = [
        data["delta"]["partial_json"]
        for name, data in events
        if name == "content_block_delta"
    ]
    assert deltas == [prefix, full[len(prefix) :]]

    # A completed item that does not extend what was streamed adds nothing.
    events = _frames(_convert(_function_frames("fc_1", [prefix], '{"other": 1}')))
    assert _delta_payload(events) == prefix

    # With no deltas and no item arguments the old fallback still emits "{}".
    events = _frames(_convert(_function_frames("fc_1", [], None)))
    assert _delta_payload(events) == "{}"
    # With no deltas but a complete item, the whole argument arrives once.
    events = _frames(_convert(_function_frames("fc_1", [], full)))
    assert _delta_payload(events) == full


def _custom_frames(chunks: Sequence[str], done_input: Any) -> list[dict[str, Any]]:
    item = {
        "type": "custom_tool_call",
        "id": "ct_1",
        "call_id": "call_2",
        "name": "MyTool",
        "input": "",
    }
    frames: list[dict[str, Any]] = [
        {"type": "response.output_item.added", "item": item}
    ]
    frames.extend(
        {
            "type": "response.custom_tool_call_input.delta",
            "item_id": "ct_1",
            "delta": piece,
        }
        for piece in chunks
    )
    done_item: dict[str, Any] = {"type": "custom_tool_call", "id": "ct_1"}
    if done_input is not None:
        done_item["input"] = done_input
    frames.append({"type": "response.output_item.done", "item": done_item})
    frames.append({"type": "response.completed", "response": {"status": "completed"}})
    return frames


@pytest.mark.parametrize("step", [7, 1])
def test_custom_tool_call_raw_input_parts_join_to_the_input_envelope(
    step: int,
) -> None:
    raw = 'hello "quoted" \\ backslash é中\U0001f600'
    chunks = [raw[index : index + step] for index in range(0, len(raw), step)]
    events = _frames(_convert(_custom_frames(chunks, raw)))
    payload = _delta_payload(events)
    assert json.loads(payload) == {"input": raw}
    assert sum(1 for name, _ in events if name == "content_block_stop") == 1


def test_custom_tool_call_done_emits_only_the_missing_suffix_and_still_closes() -> None:
    prefix = "abc"
    full = "abcdef"
    events = _frames(_convert(_custom_frames([prefix], full)))
    assert json.loads(_delta_payload(events)) == {"input": full}
    deltas = [
        data["delta"]["partial_json"]
        for name, data in events
        if name == "content_block_delta"
    ]
    # open envelope, streamed prefix escaped, closed by the done frame
    assert deltas[0] == '{"input":"'
    assert deltas[1] == prefix
    assert deltas[2] == "def"
    assert deltas[-1] == '"}'

    # No deltas at all: the done frame emits the whole envelope in one piece.
    events = _frames(_convert(_custom_frames([], "xyz")))
    assert json.loads(_delta_payload(events)) == {"input": "xyz"}

    # A completed item that does not extend the streamed input is ignored.
    events = _frames(_convert(_custom_frames([prefix], "zzz")))
    assert json.loads(_delta_payload(events)) == {"input": prefix}


@pytest.mark.parametrize(
    ("kind", "delta_type", "total"),
    [
        ("function_call", "response.function_call_arguments.delta", 1_048_576),
        ("custom_tool_call", "response.custom_tool_call_input.delta", 1_048_576),
    ],
)
def test_megabyte_of_arguments_stays_linear(
    kind: str, delta_type: str, total: int
) -> None:
    """The ``+=`` form took ~660 ms / ~1.4 s here; list+join is ~130-175 ms."""
    ledger = AnthropicStreamLedger("msg_q", "m", 10)
    converter = ResponsesStreamConverter(ledger, output_reasoning=False)
    first = {
        "type": "response.output_item.added",
        "item": {
            "type": kind,
            "id": "fc_1",
            "call_id": "call_1",
            "name": "Bash",
            ("arguments" if kind == "function_call" else "input"): "",
        },
    }
    for _ in converter.feed(first):
        pass
    piece = "x" * 64
    started = time.perf_counter()
    for _index in range(0, total, 64):
        for _event in converter.feed(
            {"type": delta_type, "item_id": "fc_1", "delta": piece}
        ):
            pass
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert elapsed_ms < 300, f"{kind} 1 MB of deltas took {elapsed_ms:.0f} ms"
