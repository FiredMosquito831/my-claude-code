"""Incremental SSE frame splitting that is linear in the bytes it reads.

Every SSE reader in the tree used to keep its unread remainder in one string
and re-scan the whole of it for the frame delimiter after every transport
chunk (``buffer += chunk`` followed by ``delimiter in buffer``). That is
quadratic in the size of one unterminated frame, and the shape is chosen by
the provider, not the client: a response whose octets contain no blank line
for megabytes (a gateway error page delivered as one line, a host streaming
an HTML document, a proxy that rewrites the stream) held the event loop for
4.79 s at 4 MiB in ``iter_sse_events`` and 9.69 s in the Anthropic relay
(hot-path measurements at 8.86.2).

This scanner keeps the pending text as the chunks it arrived in and searches
only the newest chunk plus the junction with the chunk before it, so the
total work is linear in the bytes read and the pathological frame costs
milliseconds.
"""

__all__ = ["SseFrameScanner"]


class SseFrameScanner:
    """Split a text stream into SSE frames on a delimiter, incrementally.

    ``feed`` returns the frames completed by one chunk, in order and with the
    delimiter removed -- exactly the pieces ``buffer.split(delimiter, 1)``
    produced when the reader kept one string and re-split it after every
    chunk. Text after the last delimiter is retained for later chunks without
    being copied; a frame is joined from its pieces only when it completes.

    ``normalize_crlf`` reproduces the Anthropic relay's per-chunk
    ``buffer.replace("\\r\\n", "\\n")``: a ``\\r`` that ends one chunk and the
    ``\\n`` that starts the next are joined and normalized as if they had
    arrived together. The relay used to re-run that replacement over the whole
    pending buffer on every chunk, which stripped one extra ``\\r`` per chunk
    from a run such as ``\\r\\r\\n``; two CR line endings could therefore
    become a frame delimiter several chunks after the bytes arrived -- or
    never, when the same octets arrived in one chunk. The scanner normalises
    each pair exactly once, so the same octets now frame the same way however
    the transport splits them. That is the one deliberate framing difference
    from 8.86.2, on malformed line endings only, and it is stated in the
    release notes.
    """

    __slots__ = ("_delimiter", "_normalize_crlf", "_parts")

    def __init__(
        self, delimiter: str = "\n\n", *, normalize_crlf: bool = False
    ) -> None:
        if not delimiter:
            raise ValueError("an SSE frame delimiter cannot be empty")
        self._delimiter = delimiter
        self._normalize_crlf = normalize_crlf
        self._parts: list[str] = []

    @property
    def pending(self) -> str:
        """The unread text, as the old single ``buffer`` would have held it."""
        return "".join(self._parts)

    def feed(self, text: str) -> list[str]:
        """Append one chunk and return the frames it completed, in order."""
        if not text:
            return []
        delimiter = self._delimiter
        if not self._normalize_crlf and not self._parts:
            # F-ST-2b: the common shape -- no pending text, one or more whole
            # frames (or plain text) in this chunk. There is no junction for a
            # delimiter to finish at, so a single C-level split reproduces the
            # old string loop exactly: every piece before the last delimiter is
            # a frame, and a trailing remainder is kept as the pending text.
            # This is the path a frame-per-chunk stream takes for every event;
            # the general scanner below was ~1.2 us/event slower on it.
            pieces = text.split(delimiter)
            if len(pieces) == 1:
                self._parts.append(text)
                return []
            frames = pieces[:-1]
            remainder = pieces[-1]
            if remainder:
                self._parts.append(remainder)
            return frames
        if self._normalize_crlf:
            self._join_split_crlf(text)
            text = text.replace("\r\n", "\n")
        # A delimiter can finish at the junction when the pending text ends
        # with the delimiter's head and this chunk supplies only its tail --
        # which may be shorter than the whole delimiter (a one-byte chunk that
        # carries the second ``\\n`` of a blank line).
        junction_head = self._junction_head(text)
        index = text.find(delimiter)
        if junction_head == 0 and index < 0:
            # Nothing completes: keep the chunk by reference, spend no copy.
            self._parts.append(text)
            return []

        pending = "".join(self._parts)
        self._parts.clear()
        frames: list[str] = []
        if junction_head:
            frames.append(pending[:-junction_head])
            pending = ""
            text = text[len(delimiter) - junction_head :]
            index = text.find(delimiter)
        start = 0
        while index >= 0:
            frames.append(pending + text[start:index])
            pending = ""
            start = index + len(delimiter)
            index = text.find(delimiter, start)
        if start < len(text):
            # The invariant the old loop maintained: the pending text holds
            # no complete delimiter.
            self._parts.append(text[start:])
        return frames

    def _junction_head(self, text: str) -> int:
        """How many pending characters complete this chunk into a delimiter.

        Returns the largest such head, which is the earliest delimiter the
        combined text can contain, or ``0`` when the delimiter is wholly
        inside ``text`` (or does not complete at all).
        """
        delimiter = self._delimiter
        for head in range(len(delimiter) - 1, 0, -1):
            if text.startswith(delimiter[head:]) and self._ends_with(delimiter[:head]):
                return head
        return 0

    def _ends_with(self, suffix: str) -> bool:
        if not suffix:
            return True
        needed = len(suffix)
        tail = ""
        for part in reversed(self._parts):
            tail = part + tail
            if len(tail) >= needed:
                break
        return tail.endswith(suffix)

    def _join_split_crlf(self, text: str) -> None:
        """Normalize a ``\\r`` at the end of the pending text with this ``\\n``.

        The ``\\n`` stays at the head of ``text``: it is the one character the
        pair normalizes to, and the scan below may still find it adjacent to
        another ``\\n`` (which is a frame delimiter).
        """
        if not text.startswith("\n") or not self._parts:
            return
        last = self._parts[-1]
        if not last.endswith("\r"):
            return
        trimmed = last[:-1]
        self._parts.pop()
        if trimmed:
            self._parts.append(trimmed)
