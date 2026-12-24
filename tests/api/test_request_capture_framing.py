"""F-ST-2: the capture observer frames SSE through ``SseFrameScanner``, not a string buffer.

The observer used to hold the unread remainder in one string and re-split it
after every chunk (``buffer = self._consume_buffer(buffer + chunk)``). That is
quadratic in the size of an unterminated frame -- the hot-path measurements
put 1 MB of 8 KiB chunks with no blank line at ~50-60 ms and 4 MB at 0.8-0.9 s
on the event loop -- and the shape is chosen by the upstream, not the client.
The observer now feeds chunks to ``SseFrameScanner(normalize_crlf=False)``.

What is pinned here:

* the observer's state and yielded chunks are identical to the old string
  buffer over a corpus of shapes and chunkings -- CR/LF, multi-CR, split
  delimiters, multiline ``data:``, interleaved tool arguments, malformed JSON,
  unicode, errors and duplicate terminals;
* an unterminated frame is linear: 4 MB in 8 KiB chunks stays milliseconds
  where the old loop took ~0.9 s (reverting the migration fails this test).
"""

import random
import time
from collections.abc import AsyncIterator, Sequence
from itertools import pairwise
from typing import Any

import pytest

from my_claude_code.api.request_capture import RequestCapture
from my_claude_code.core.request_log import MAX_TEXT_CHARS

_LF_NORMAL = (
    'event: message_start\ndata: {"type":"message_start","message":{"usage":'
    '{"input_tokens":123,"output_tokens":1,"cache_read_input_tokens":55,'
    '"cache_creation_input_tokens":7,"cache_creation":'
    '{"ephemeral_5m_input_tokens":3,"ephemeral_1h_input_tokens":4}}}}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    '"content_block":{"type":"text","text":""}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"Hello "}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"world"}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    'event: message_delta\ndata: {"type":"message_delta","delta":'
    '{"stop_reason":"end_turn","stop_sequence":null},"usage":'
    '{"input_tokens":200,"output_tokens":300}}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)

_TOOL_STREAM = (
    'event: message_start\ndata: {"type":"message_start","message":'
    '{"usage":{"input_tokens":5}}}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    '"content_block":{"type":"tool_use","id":"toolu_1","name":"Bash"}}\n\n'
    'event: content_block_start\ndata: {"type":"content_block_start","index":1,'
    '"content_block":{"type":"tool_use","id":"toolu_2","name":"Read"}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"input_json_delta","partial_json":"{\\"a"}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,'
    '"delta":{"type":"input_json_delta","partial_json":"{\\"b"}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"T"}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"thinking_delta","thinking":"hmm"}}\n\n'
    'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":1,'
    '"delta":{"type":"input_json_delta","partial_json":"}"}}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)

_MIXED = (
    'event: ping\ndata: {"type":"ping"}\n\n\n\n'
    'data: {"type":"message_start",\ndata: "message":{"usage":'
    '{"input_tokens":9}}}\n\n'
    ": comment only\n\n"
    "data: not-json\n\n"
    "data: [1,2,3]\n\n"
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"héllo 中文 😀"}}\n\n'
    'data: {"type":"message_delta","usage":{"output_tokens":NaN}}\n\n'
    'event: error\ndata: {"type":"error","error":{"type":"overloaded_error",'
    '"message":"boom"}}\n\n'
    "garbage without delimiter"
)


async def _agen(chunks: Sequence[str]) -> AsyncIterator[str]:
    for chunk in chunks:
        yield chunk


def _capture() -> RequestCapture:
    return RequestCapture(
        None,
        request_id="req_framing",
        endpoint="/v1/messages",
        protocol="anthropic",
        stream=True,
        requested_model=None,
        input_text=None,
        params=None,
        capture_bodies=True,
        cost_enabled=False,
    )


def _state(cap: RequestCapture) -> dict[str, Any]:
    return {
        "tokens_in": cap._tokens_in,
        "tokens_out": cap._tokens_out,
        "cache_read": cap._cache_read_tokens,
        "cache_write": cap._cache_write_tokens,
        "cache_write_5m": cap._cache_write_5m_tokens,
        "cache_write_1h": cap._cache_write_1h_tokens,
        "saw_terminal": cap._saw_terminal_event,
        "error": cap._error,
        "output_chars": cap._output_chars,
        "thinking_chars": cap._thinking_chars,
        "output": "".join(cap._output_parts),
        "thinking": "".join(cap._thinking_parts),
        "tool_blocks": {
            str(index): (block["name"], list(block["parts"]))
            for index, block in cap._tool_blocks.items()
        },
    }


def _observe_with_string_buffer(cap: RequestCapture, chunks: list[str]) -> list[str]:
    """The pre-F-ST-2 observer loop, kept as the reference for this test."""

    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            cap._parse_frame(frame)
    return list(chunks)


def _chunkings(stream: str) -> list[tuple[str, list[str]]]:
    rng = random.Random(len(stream))
    cases: list[tuple[str, list[str]]] = [
        ("whole", [stream]),
        ("one-char", list(stream)),
    ]
    cases.extend(
        (f"cut-{cut}", [stream[:cut], stream[cut:]])
        for cut in range(0, len(stream) + 1, max(1, len(stream) // 23))
    )
    # Cuts exactly between the two newlines of every delimiter prove the
    # junction is handled the same way the concatenated string handled it.
    cases.extend(
        (f"delim-cut-{index}", [stream[: index + 1], stream[index + 1 :]])
        for index, (left, right) in enumerate(pairwise(stream))
        if left == "\n" and right == "\n"
    )
    for case in range(6):
        chunks: list[str] = []
        position = 0
        while position < len(stream):
            step = rng.randrange(1, 31)
            chunks.append(stream[position : position + step])
            position += step
        cases.append((f"random-{case}", chunks))
    return cases


def _corpus() -> list[tuple[str, str]]:
    return [
        ("lf-normal", _LF_NORMAL),
        ("crlf", _LF_NORMAL.replace("\n", "\r\n")),
        ("crlf-delimiters", _LF_NORMAL.replace("\n\n", "\r\n\r\n")),
        ("multi-cr", _LF_NORMAL.replace("\n", "\r\r\n")),
        ("mixed-cr-lf", "a\r\nb\r\r\nc\n\ndata: {}\n\r\n\r\n" + _LF_NORMAL[:200]),
        ("tools-interleaved", _TOOL_STREAM),
        ("mixed-malformed", _MIXED),
        ("empty-frame-run", "\n\n\n\n" + _LF_NORMAL[:120] + "\n\n\n"),
        (
            "unicode",
            'event: content_block_delta\ndata: {"type":"content_block_delta",'
            '"index":0,"delta":{"type":"text_delta","text":"héllo 中文 😀 '
            'é́ end"}}\n\n' + _LF_NORMAL[:80],
        ),
        ("data-after-end", _LF_NORMAL + "tail-without-delimiter"),
    ]


@pytest.mark.asyncio
async def test_observer_matches_the_string_buffer_across_the_corpus() -> None:
    for name, stream in _corpus():
        for chunking_name, chunks in _chunkings(stream):
            migrated = _capture()
            yielded = [chunk async for chunk in migrated._observe(_agen(chunks))]

            reference = _capture()
            expected_yielded = _observe_with_string_buffer(reference, chunks)

            assert yielded == expected_yielded, (name, chunking_name)
            assert _state(migrated) == _state(reference), (name, chunking_name)


@pytest.mark.asyncio
async def test_unterminated_frame_is_linear_in_the_observer() -> None:
    """4 MB of 8 KiB chunks with no delimiter: ~5 ms now, ~0.9 s with the old buffer."""
    total = 4 * 1024 * 1024
    chunks = ["a" * 8192] * (total // 8192)
    capture = _capture()

    started = time.perf_counter()
    yielded = [chunk async for chunk in capture._observe(_agen(chunks))]
    elapsed_ms = (time.perf_counter() - started) * 1000

    assert len(yielded) == len(chunks)
    assert _state(capture) == _state(_capture())
    assert elapsed_ms < 300, f"unterminated 4 MB frame took {elapsed_ms:.0f} ms"


@pytest.mark.asyncio
async def test_unterminated_frame_still_completes_when_the_delimiter_arrives() -> None:
    """The tail is not lost: the frame that finally terminates is parsed in full."""
    body = "a" * 1_000_003
    stream = (
        'event: content_block_delta\ndata: {"type":"content_block_delta",'
        '"index":0,"delta":{"type":"text_delta","text":"' + body + '"}}\n\n'
    )
    chunks = [stream[index : index + 8192] for index in range(0, len(stream), 8192)]
    capture = _capture()
    _ = [chunk async for chunk in capture._observe(_agen(chunks))]
    assert capture._output_chars == len(body)
    assert "".join(capture._output_parts) == body[:MAX_TEXT_CHARS]
