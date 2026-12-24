"""Every SSE reader frames the same bytes the same way, in linear time.

The three parsers that frame SSE on ``\\n\\n`` (and the Responses reader that
frames on a single ``\\n``) used to keep an unread remainder in one string and
re-scan the whole of it after every transport chunk. That is quadratic in the
size of one unterminated frame: the hot-path investigation measured 4.79 s at
4 MiB in ``iter_sse_events`` and 9.69 s in the Anthropic relay, both reachable
from a provider alone (a gateway error page delivered as one line, a proxy
that rewrites the stream). ``SseFrameScanner`` keeps the pending text as the
chunks it arrived in, so this file drives every reader through the same frame
corpus at every chunk boundary and asserts the frames, the parsed events and
the emitted bytes are unchanged -- and that the pathological frame is
milliseconds, not seconds.

One deliberate divergence is documented on
``test_multi_cr_runs_are_normalised_once_per_byte``: the old relay re-ran its
CRLF replacement over the whole pending buffer on every chunk, so a run of two
or more ``\\r`` before a ``\\n`` lost one extra ``\\r`` per chunk and could
manufacture a frame boundary several chunks after the bytes arrived -- a
result that depended on how the transport happened to split the stream, not on
the octets. The scanner normalises each CRLF pair once; the same octets now
frame the same way however they are chunked.
"""

import asyncio
import codecs
import json
import random
import time
from collections.abc import Sequence

import pytest

from my_claude_code.core.anthropic.sse_aggregation import (
    aggregate_anthropic_sse_to_message,
)
from my_claude_code.core.anthropic.streaming.splice import (
    ContinuationSplicer,
    freeze_stream,
)
from my_claude_code.core.anthropic.streaming.truncation import CommittedStreamTracker
from my_claude_code.core.openai_common.anthropic_sse import (
    iter_sse_events,
    parse_sse_event,
)
from my_claude_code.core.sse_buffer import SseFrameScanner
from my_claude_code.providers.anthropic_messages import streaming as relay_module
from my_claude_code.providers.anthropic_messages.streaming import (
    iter_anthropic_sse_frames,
)
from my_claude_code.providers.openai_responses.streaming import (
    _parse_responses_sse_line,
    iter_responses_sse_events,
)

# --------------------------------------------------------------- references


def _old_split(
    chunks: list[str],
    delimiter: str = "\n\n",
    *,
    normalize_crlf: bool = False,
) -> tuple[list[list[str]], str]:
    """The frames each chunk completed under the pre-8.86.3 string buffer."""
    per_chunk: list[list[str]] = []
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        if normalize_crlf:
            buffer = buffer.replace("\r\n", "\n")
        frames = []
        while delimiter in buffer:
            frame, buffer = buffer.split(delimiter, 1)
            frames.append(frame)
        per_chunk.append(frames)
    return per_chunk, buffer


def _new_split(
    chunks: list[str],
    delimiter: str = "\n\n",
    *,
    normalize_crlf: bool = False,
) -> tuple[list[list[str]], str]:
    scanner = SseFrameScanner(delimiter, normalize_crlf=normalize_crlf)
    return [scanner.feed(chunk) for chunk in chunks], scanner.pending


def _old_iter_sse_events(
    chunks: Sequence[object],
) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    buffer = ""
    for chunk in chunks:
        if isinstance(chunk, bytes):
            buffer += chunk.decode("utf-8", errors="replace")
        else:
            buffer += str(chunk)
        while "\n\n" in buffer:
            raw, buffer = buffer.split("\n\n", 1)
            event = parse_sse_event(raw)
            if event is not None:
                events.append((event.event, event.data))
    if buffer.strip():
        event = parse_sse_event(buffer)
        if event is not None:
            events.append((event.event, event.data))
    return events


def _new_iter_sse_events(
    chunks: Sequence[object],
) -> list[tuple[str, dict[str, object]]]:
    async def run() -> list[tuple[str, dict[str, object]]]:
        async def source():
            for chunk in chunks:
                yield chunk

        return [(event.event, event.data) async for event in iter_sse_events(source())]

    return asyncio.run(run())


def _old_relay(chunks: Sequence[bytes]) -> list[str]:
    """The pre-8.86.3 relay buffering, around the same frame validator."""
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    frames: list[str] = []
    buffer = ""
    terminal_seen = False
    for chunk in chunks:
        buffer += decoder.decode(chunk)
        buffer = buffer.replace("\r\n", "\n")
        while "\n\n" in buffer:
            raw, buffer = buffer.split("\n\n", 1)
            frame, event_name, payload = relay_module._validated_frame(raw)
            if frame is None or event_name is None or payload is None:
                continue
            if event_name == relay_module._ERROR_EVENT:
                raise relay_module.anthropic_stream_failure(payload)
            terminal_seen = terminal_seen or event_name == relay_module._TERMINAL_EVENT
            frames.append(frame)
    buffer += decoder.decode(b"", final=True)
    buffer = buffer.replace("\r\n", "\n")
    if buffer.strip():
        frame, event_name, payload = relay_module._validated_frame(buffer)
        if frame is not None and event_name is not None and payload is not None:
            if event_name == relay_module._ERROR_EVENT:
                raise relay_module.anthropic_stream_failure(payload)
            terminal_seen = terminal_seen or event_name == relay_module._TERMINAL_EVENT
            frames.append(frame)
    if not terminal_seen:
        raise relay_module.TruncatedProviderStreamError(
            "Anthropic Messages stream ended without message_stop."
        )
    return frames


def _new_relay(chunks: Sequence[bytes]) -> list[str]:
    async def run() -> list[str]:
        async def source():
            for chunk in chunks:
                yield chunk

        return [frame async for frame in iter_anthropic_sse_frames(source())]

    return asyncio.run(run())


def _old_iter_responses(chunks: Sequence[str]) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    buffer = ""
    for chunk in chunks:
        buffer += chunk
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            done, event = _parse_responses_sse_line(line)
            if done:
                return events
            if event is not None:
                events.append(event)
    if buffer.strip():
        done, event = _parse_responses_sse_line(buffer)
        if not done and event is not None:
            events.append(event)
    return events


def _new_iter_responses(chunks: Sequence[str]) -> list[dict[str, object]]:
    async def run() -> list[dict[str, object]]:
        async def source():
            for chunk in chunks:
                yield chunk

        return [event async for event in iter_responses_sse_events(source())]

    return asyncio.run(run())


# ------------------------------------------------------------------ corpora

_LF_STREAM = (
    'event: message_start\ndata: {"type":"message_start","message":{}}\n\n'
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0}\n\n'
    "\n\n"
    ": comment line\n\n"
    'event: ping\ndata: {"type":"ping"}\n\n'
    "event: weird\ndata: not-json\n\n"
    "data: only-data\n\n"
    'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    "tail-without-delimiter"
)


def _stream_cases() -> list[tuple[str, list[str]]]:
    cases: list[tuple[str, list[str]]] = []
    for name, stream in (
        ("lf", _LF_STREAM),
        ("crlf", _LF_STREAM.replace("\n", "\r\n")),
        ("mixed", _LF_STREAM.replace("\n\n", "\r\n\r\n")),
        (
            "unicode",
            'event: d\ndata: {"text":"héllo 中文 🚀"}\n\n'
            'event: d\ndata: {"text":"é"}\n\n',
        ),
    ):
        cases.append((name + "-whole", [stream]))
        cases.append((name + "-1-byte", list(stream)))
        step = 1 if len(stream) < 400 else 7
        cases.extend(
            (f"{name}-cut{cut}", [stream[:cut], stream[cut:]])
            for cut in range(0, len(stream) + 1, step)
        )
        rng = random.Random(len(stream))
        for index in range(25):
            chunks: list[str] = []
            position = 0
            while position < len(stream):
                step = rng.randrange(1, 25)
                chunks.append(stream[position : position + step])
                position += step
            cases.append((f"{name}-rand{index}", chunks))
    frame = (
        'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"word word word"}}\n\n'
    )
    big = frame * (64 * 1024 // len(frame))
    cases.append(("64k-1-byte", list(big)))
    rng = random.Random(11)
    chunks = []
    position = 0
    while position < len(big):
        step = rng.randrange(1, 97)
        chunks.append(big[position : position + step])
        position += step
    cases.append(("64k-random", chunks))
    cases.append(
        (
            "empties",
            ["", _LF_STREAM[:10], "", _LF_STREAM[10:40], "", _LF_STREAM[40:], ""],
        )
    )
    return cases


# -------------------------------------------------------------------- tests


def test_scanner_matches_the_string_buffer_at_every_boundary() -> None:
    """Frames per chunk, and the pending tail, are identical to the old loop."""
    for name, chunks in _stream_cases():
        for delimiter, normalize in (
            ("\n\n", False),
            ("\n\n", True),
            ("\n", False),
            ("\n", True),
        ):
            old_frames, old_pending = _old_split(
                chunks, delimiter, normalize_crlf=normalize
            )
            new_frames, new_pending = _new_split(
                chunks, delimiter, normalize_crlf=normalize
            )
            assert new_frames == old_frames, (name, delimiter, normalize)
            assert new_pending == old_pending, (name, delimiter, normalize)


def test_iter_sse_events_parses_the_same_events() -> None:
    for name, chunks in _stream_cases():
        assert _new_iter_sse_events(chunks) == _old_iter_sse_events(chunks), name
    # The bytes path decodes each chunk on its own exactly as before: a
    # multi-byte character split across chunks still becomes U+FFFD twice.
    byte_cases = [
        [b'event: a\ndata: {"type":"a"}\n\n'],
        [b'event: a\ndata: {"type":"a"}\n\n', "中".encode()],
        ["中".encode()[:1], "中".encode()[1:]],
    ]
    assert _new_iter_sse_events(byte_cases) == _old_iter_sse_events(byte_cases)


def test_relay_emits_the_same_frames() -> None:
    for name, chunks in _stream_cases():
        old_outcome = _outcome(_old_relay, chunks)
        new_outcome = _outcome(_new_relay, chunks)
        assert new_outcome == old_outcome, name


def test_responses_reader_parses_the_same_events() -> None:
    lines = (
        "event: response.output_text.delta\n"
        'data: {"type":"response.output_text.delta"}\n'
        'data: {"type":"x"}\n'
        "\n"
        "data: [DONE]\n"
        'data: {"type":"tail"}'
    )
    cases: list[tuple[str, list[str]]] = [
        ("whole", [lines]),
        ("1-byte", list(lines)),
    ]
    cases.extend(
        (f"cut{cut}", [lines[:cut], lines[cut:]]) for cut in range(0, len(lines) + 1)
    )
    without_done = lines.split("data: [DONE]")[0]
    cases.append(("no-done", [without_done]))
    cases.append(("no-done-1-byte", list(without_done)))
    for name, chunks in cases:
        assert _new_iter_responses(chunks) == _old_iter_responses(chunks), name


def test_aggregation_and_truncation_are_chunking_invariant() -> None:
    stream = _LF_STREAM
    whole = [_LF_STREAM]
    one_byte = list(stream)

    async def aggregate(chunks: list[str]):
        async def source():
            for chunk in chunks:
                yield chunk

        message, error = await aggregate_anthropic_sse_to_message(source())
        # The aggregation mints a random id when the stream starts without
        # one; the id is not what this test compares.
        message.pop("id", None)
        return message, error

    assert asyncio.run(aggregate(whole)) == asyncio.run(aggregate(one_byte))

    def tracked(chunks: list[str]) -> tuple[object, ...]:
        tracker = CommittedStreamTracker()
        for chunk in chunks:
            tracker.observe(chunk)
        return (
            tracker.blocks,
            tracker.chars,
            tracker.input_tokens,
            tracker.output_tokens,
            tracker.stop_reason_seen,
            tracker.text_prefix,
            tracker.thinking_prefix,
            tracker.next_index,
            tracker.open_blocks,
            tracker.incomplete_tool_use,
            tracker.closable,
        )

    assert tracked(whole) == tracked(one_byte)


def test_splice_rewrite_is_chunking_invariant() -> None:
    first = (
        'event: message_start\ndata: {"type":"message_start","message":'
        '{"id":"msg_1","type":"message","role":"assistant","content":[],'
        '"model":"first","usage":{"input_tokens":41,"output_tokens":1}}}\n\n'
        'event: content_block_start\ndata: {"type":"content_block_start",'
        '"index":0,"content_block":{"type":"text","text":""}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta",'
        '"index":0,"delta":{"type":"text_delta","text":"The sea is vast"}}\n\n'
    )
    second = (
        'event: message_start\ndata: {"type":"message_start","message":'
        '{"id":"msg_2","type":"message","role":"assistant","content":[],'
        '"model":"second","usage":{"input_tokens":9,"output_tokens":1}}}\n\n'
        'event: content_block_start\ndata: {"type":"content_block_start",'
        '"index":0,"content_block":{"type":"text","text":""}}\n\n'
        'event: content_block_delta\ndata: {"type":"content_block_delta",'
        '"index":0,"delta":{"type":"text_delta","text":" and restless."}}\n\n'
        'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    )

    def spliced(chunks: list[str]) -> list[str]:
        tracker = CommittedStreamTracker()
        tracker.observe(first)
        freeze = freeze_stream(tracker)
        splicer = ContinuationSplicer(freeze, keep_text_open=True)
        sent: list[str] = []
        for chunk in chunks:
            sent.extend(splicer.rewrite(chunk))
        sent.extend(splicer.finish())
        return sent

    assert spliced(list(second)) == spliced([second])


def test_multi_cr_runs_are_normalised_once_per_byte() -> None:
    """The documented divergence: framing no longer depends on chunk timing.

    ``\\r\\r\\n`` is two line endings with an extra ``\\r``. The old relay
    re-ran ``buffer.replace("\\r\\n", "\\n")`` over the whole pending buffer
    once per chunk, so that extra ``\\r`` was removed one chunk later -- and a
    frame boundary could appear several chunks *after* the octets arrived, or
    not at all when the same octets arrived in one chunk. The scanner
    normalises each pair once, so the same octets now produce the same frames
    however the transport splits them.
    """
    stream = (
        'event: message_start\r\r\ndata: {"type":"message_start","message":{}}'
        "\r\r\n\r\r\n"
        'event: message_stop\r\r\ndata: {"type":"message_stop"}\r\r\n\r\r\n'
    )
    outcomes = {
        tuple(_outcome(_new_relay, chunks)) for chunks in ([stream], list(stream))
    }
    assert len(outcomes) == 1


def test_every_reader_is_linear_on_an_unterminated_frame() -> None:
    """4 MiB with no blank line: the old buffers measured 4.79 s / 9.69 s."""
    text = "data: " + "x" * (4 * 1024 * 1024)
    chunks = [text[index : index + 1024] for index in range(0, len(text), 1024)]
    byte_chunks = [chunk.encode() for chunk in chunks]

    started = time.perf_counter()
    events = _new_iter_sse_events(chunks)
    sse_ms = (time.perf_counter() - started) * 1000
    # The unterminated frame still reaches the final flush and is parsed as
    # one data-only frame, exactly as before.
    assert len(events) == 1

    started = time.perf_counter()
    with pytest.raises(json.JSONDecodeError):
        _new_relay(byte_chunks)
    relay_ms = (time.perf_counter() - started) * 1000

    assert sse_ms < 2000, f"iter_sse_events took {sse_ms:.0f} ms at 4 MiB"
    assert relay_ms < 2000, f"the relay took {relay_ms:.0f} ms at 4 MiB"


def test_whole_chunk_fast_path_keeps_the_old_split_semantics() -> None:
    """F-ST-2b: with no pending text a chunk is split in one C-level call."""
    scanner = SseFrameScanner()
    assert scanner.feed("a\n\nb\n\n") == ["a", "b"]
    assert scanner.pending == ""
    assert scanner.feed("\n\n") == [""]
    assert scanner.pending == ""
    assert scanner.feed("c\n\ntail") == ["c"]
    assert scanner.pending == "tail"
    # A pending remainder goes through the general junction scan.
    assert scanner.feed(" more\n\n") == ["tail more"]
    assert scanner.pending == ""
    assert scanner.feed("p\n\nq") == ["p"]
    assert scanner.feed("\n\nr") == ["q"]
    assert scanner.pending == "r"
    assert scanner.feed("\n\n") == ["r"]
    assert scanner.pending == ""
    # A one-newline delimiter takes the same fast path.
    lines = SseFrameScanner("\n")
    assert lines.feed("line1\nline2\n") == ["line1", "line2"]
    assert lines.pending == ""
    assert lines.feed("line3") == []
    assert lines.feed("\nline4\n") == ["line3", "line4"]
    # CRLF normalisation must not take the raw fast path.
    crlf = SseFrameScanner(normalize_crlf=True)
    assert crlf.feed("a\r\nb\r\n\r\n") == ["a\nb"]
    assert crlf.pending == ""


# ------------------------------------------------------------------ helpers


def _outcome(runner, chunks: Sequence[object]) -> list[str]:
    try:
        return runner(chunks)
    except Exception as exc:
        # The raised type is part of the equality the readers must keep.
        return [f"EXC {type(exc).__name__}"]
