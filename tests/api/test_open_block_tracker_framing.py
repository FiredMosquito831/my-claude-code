"""F-ST-3 (OpenBlockTracker): frames-mode block tracking frames chunks linearly.

``_OpenBlockTracker.feed`` -- used only in keepalive frames mode -- kept the
unread remainder in one string and re-ran two CR replacements, ``rfind`` and
``split`` over the whole pending tail after every chunk. That is quadratic in
an unterminated frame: 65 ms per MB of 8 KiB chunks on this machine. It now
normalises each chunk on its own (the old tail was stored LF-only, so a CRLF
pair never straddled a chunk boundary) and hands the framing to
``SseFrameScanner``. What the tracker decides -- which block is open, its
empty delta frame, and when an unreadable or non-neutral frame closes it --
must be byte-for-byte identical to the old loop for every chunking.

Pinned here:
* after every chunk of a corpus of frame streams (CRLF, CR-only, multi-CR,
  1-character and random chunkings, comments, malformed starts, text and
  tool blocks) the old and new trackers report the same open frame and
  message state;
* 2 MB of 8 KiB chunks with no delimiter stays milliseconds where the old
  loop took ~260 ms.
"""

import random
import time

from my_claude_code.api.response_streams import _OpenBlockTracker, empty_delta_frame

_MS = 'event: message_start\ndata: {"type":"message_start","message":{}}\n\n'
_TEXT_START = (
    'event: content_block_start\ndata: {"type":"content_block_start","index":0,'
    '"content_block":{"type":"text","text":""}}\n\n'
)
_TOOL_START = (
    'event: content_block_start\ndata: {"type":"content_block_start","index":2,'
    '"content_block":{"type":"tool_use","id":"t","name":"Bash"}}\n\n'
)
_DELTA = (
    'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    '"delta":{"type":"text_delta","text":"hi"}}\n\n'
)
_STOP = 'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
_PING = 'event: ping\ndata: {"type":"ping"}\n\n'
_TURN = _MS + _TEXT_START + _DELTA + _STOP + _TOOL_START + _PING + _DELTA + _STOP


class _OldBlockTracker(_OpenBlockTracker):
    """The pre-F-ST-3 string-buffer feed, kept as the reference for this test."""

    def __init__(self) -> None:
        super().__init__()
        self._tail = ""

    def feed(self, chunk: str) -> None:
        text = self._tail + chunk if self._tail else chunk
        if "\r" in text:
            text = text.replace("\r\n", "\n").replace("\r", "\n")
        end = text.rfind("\n\n")
        if end < 0:
            self._tail = text
            return
        self._tail = text[end + 2 :]
        for frame in text[:end].split("\n\n"):
            frame = frame.strip("\n")
            if frame:
                self._observe(frame)


def _streams() -> list[tuple[str, str]]:
    mixed = (
        ": comment line\n\n"
        "event: content_block_start\ndata: {not json\n\n"
        'data: {"type":"content_block_start","index":1,"content_block":'
        '{"type":"thinking","thinking":""}}\n\n'
        'data: {"type":"message_stop"}\n\n'
        "event-only\n\n" + _TURN
    )
    return [
        ("turn", _TURN),
        ("crlf", _TURN.replace("\n", "\r\n")),
        ("cr-only", _TURN.replace("\n", "\r")),
        ("multi-cr", _TURN.replace("\n", "\r\r\n")),
        ("mixed-cr-lf", "a\r\nb\r\r\nc\n\n" + _TURN),
        ("comments-and-garbage", mixed),
        ("split-crlf", "a\r" + "\n\r" + "\n" + _TURN),
    ]


def _chunkings(stream: str) -> list[tuple[str, list[str]]]:
    rng = random.Random(len(stream))
    cases: list[tuple[str, list[str]]] = [
        ("whole", [stream]),
        ("one-char", list(stream)),
    ]
    cases.extend(
        (f"cut-{cut}", [stream[:cut], stream[cut:]])
        for cut in range(0, len(stream) + 1, max(1, len(stream) // 13))
    )
    for case in range(6):
        chunks: list[str] = []
        position = 0
        while position < len(stream):
            step = rng.randrange(1, 19)
            chunks.append(stream[position : position + step])
            position += step
        cases.append((f"random-{case}", chunks))
    return cases


def test_tracker_matches_the_old_string_buffer_across_corpus() -> None:
    for name, stream in _streams():
        for chunking_name, chunks in _chunkings(stream):
            old = _OldBlockTracker()
            new = _OpenBlockTracker()
            for index, chunk in enumerate(chunks):
                old.feed(chunk)
                new.feed(chunk)
                assert (new.open_frame, new._in_message) == (
                    old.open_frame,
                    old._in_message,
                ), (name, chunking_name, index)


def test_tracker_opens_the_expected_frames_for_text_and_tool() -> None:
    tracker = _OpenBlockTracker()
    tracker.feed(_MS)
    assert tracker.open_frame is None
    tracker.feed(_TEXT_START)
    assert tracker.open_frame == empty_delta_frame(0, "text")
    tracker.feed(_PING)
    assert tracker.open_frame == empty_delta_frame(0, "text")
    tracker.feed(_STOP)
    assert tracker.open_frame is None
    tracker.feed(_TOOL_START)
    assert tracker.open_frame == empty_delta_frame(2, "tool_use")


def test_unterminated_frames_mode_stream_is_linear() -> None:
    """2 MB in 8 KiB chunks: ~260 ms with the old string tail, milliseconds now."""
    chunks = ["a" * 8192] * (2 * 1024 * 1024 // 8192)
    tracker = _OpenBlockTracker()
    started = time.perf_counter()
    for chunk in chunks:
        tracker.feed(chunk)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert tracker.open_frame is None
    assert elapsed_ms < 100, f"unterminated 2 MB tracker feed took {elapsed_ms:.0f} ms"
