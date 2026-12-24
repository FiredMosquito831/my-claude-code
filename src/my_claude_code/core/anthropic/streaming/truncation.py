"""End a committed Anthropic stream as a valid message instead of an error.

A stream that has already shown the reader text cannot fall back to another
model -- the client has seen the first model's words, and no second model can
un-send them. Until now that meant the only thing left to do with a stall, a
mid-stream 5xx or a dropped transport was to raise, so the client received an
HTTP/SSE error *after* a partial answer and the turn died.

The protocol has a better ending available. Every block the stream left open
can be closed, and one ``message_delta``/``message_stop`` pair turns the
partial answer into a short but structurally complete message. This module is
the bookkeeping that makes that ending honest: it follows the frames already
forwarded closely enough to know which blocks are open, how much the reader
actually saw, and whether the stream is in the one state that cannot be closed
truthfully -- a ``tool_use`` block whose arguments never finished arriving.

Deliberately free of any judgement about *when* to use it: the executor owns
that decision, this owns the frames.
"""

import json
from dataclasses import dataclass, field
from typing import Any

from my_claude_code.core.sse_buffer import SseFrameScanner

from ..stream_contracts import SSEEvent, parse_sse_text
from ..tokens import count_text_tokens, count_text_tokens_async
from .emitter import format_sse_event

#: Sent as the ``stop_reason`` of a truncated message. The Anthropic protocol
#: has exactly one value meaning "cut short rather than finished", and this is
#: it: ``end_turn`` would tell Claude Code the model had said everything it
#: meant to say, which for a half-written plan is the dangerous lie. The real
#: cause is recorded on the attempt row instead, where it can be read without
#: being mistaken for a completed answer.
TRUNCATED_STOP_REASON = "max_tokens"


@dataclass(frozen=True, slots=True)
class StreamTruncation:
    """The frames that end a committed stream, and what the reader received."""

    frames: tuple[str, ...]
    chars: int
    blocks: int
    reason: str
    stop_reason_sent: str | None
    ended_cleanly: bool
    #: Which tool call the stream died inside, and how far its arguments got
    #: (8.20.1): ``{"name": "Bash", "chars": 1841}``. Written only when a tool
    #: call was actually left incomplete, so every existing payload -- a clean
    #: ending, or a stream that died between blocks -- is byte-identical.
    incomplete_tool_call: dict[str, object] | None = None

    def as_params(self) -> dict[str, object]:
        """The request-log payload for ``params.truncated_after_commit``."""
        params: dict[str, object] = {
            "chars": self.chars,
            "blocks": self.blocks,
            "reason": self.reason,
            "stop_reason_sent": self.stop_reason_sent,
            "ended_cleanly": self.ended_cleanly,
        }
        if self.incomplete_tool_call is not None:
            params["incomplete_tool_call"] = self.incomplete_tool_call
        return params


@dataclass(slots=True)
class CommittedStreamTracker:
    """Follow a forwarded Anthropic SSE stream closely enough to end it.

    Fed every chunk that reaches the client, in order. Chunks are buffered on
    frame boundaries rather than parsed as they arrive, because a provider is
    free to split one SSE frame across two yields and half a frame parses as
    nothing at all.

    Nothing here decides policy. ``closable`` answers only the protocol
    question -- can the frames already sent be completed into a valid message
    -- and the two counters exist so the request log can say how much of an
    answer the reader was actually left with.
    """

    _scanner: SseFrameScanner = field(default_factory=SseFrameScanner)
    _open_blocks: dict[int, str] = field(default_factory=dict)
    _tool_json: dict[int, list[str]] = field(default_factory=dict)
    #: The name each open tool block announced, so a stream that dies inside
    #: one can say *which* tool it died in (8.20.1). One extra entry per open
    #: block; nothing reads it back while the block is healthy.
    _tool_names: dict[int, str] = field(default_factory=dict)
    _output_parts: list[str] = field(default_factory=list)
    #: Kept apart from ``_output_parts`` because a continuation may only be
    #: prefilled with what the reader can actually read back to a model: text.
    #: Thinking is provider-cryptographic and tool JSON is machine-only.
    _text_parts: list[str] = field(default_factory=list)
    _thinking_parts: list[str] = field(default_factory=list)
    #: Highest block index this stream has *ever* opened. Block indices are
    #: single-use for the whole message (``stream_contracts`` rejects a reused
    #: one), so anything spliced in behind this stream has to start above it.
    _max_index: int = -1
    blocks: int = 0
    chars: int = 0
    input_tokens: int = 0
    output_tokens: int | None = None
    stop_reason_seen: bool = False

    def observe(self, chunk: str) -> None:
        """Record one chunk on its way to the client."""
        for frame in self._scanner.feed(chunk):
            for event in parse_sse_text(frame):
                self._observe_event(event)

    def _observe_event(self, event: SSEEvent) -> None:
        name = event.event or str(event.data.get("type", ""))
        if name == "message_start":
            self._observe_message_start(event.data)
        elif name == "content_block_start":
            self._observe_block_start(event.data)
        elif name == "content_block_delta":
            self._observe_delta(event.data)
        elif name == "content_block_stop":
            index = event.data.get("index")
            if isinstance(index, int):
                self._open_blocks.pop(index, None)
                self._tool_json.pop(index, None)
                self._tool_names.pop(index, None)
        elif name == "message_delta":
            self._observe_message_delta(event.data)

    def _observe_message_start(self, data: dict[str, Any]) -> None:
        message = data.get("message")
        usage = message.get("usage") if isinstance(message, dict) else None
        if isinstance(usage, dict) and isinstance(usage.get("input_tokens"), int):
            self.input_tokens = usage["input_tokens"]

    def _observe_block_start(self, data: dict[str, Any]) -> None:
        index = data.get("index")
        block = data.get("content_block")
        if not isinstance(index, int) or not isinstance(block, dict):
            return
        self._open_blocks[index] = str(block.get("type", ""))
        # The name rides beside the type so a stream that dies inside this
        # block can name the tool it died in (8.20.1). No behaviour depends on
        # it while the block is healthy.
        name = block.get("name")
        if isinstance(name, str) and name:
            self._tool_names[index] = name
        self._max_index = max(self._max_index, index)
        self.blocks += 1
        # A ``text`` block may carry its whole body on the start frame; that
        # text is as visible to the reader as any delta and has to be counted.
        eager = block.get("text")
        if isinstance(eager, str) and eager:
            self.chars += len(eager)
            self._output_parts.append(eager)
            self._text_parts.append(eager)

    def _observe_delta(self, data: dict[str, Any]) -> None:
        index = data.get("index")
        delta = data.get("delta")
        if not isinstance(index, int) or not isinstance(delta, dict):
            return
        kind = delta.get("type")
        if kind == "text_delta":
            text = str(delta.get("text", ""))
            self.chars += len(text)
            self._output_parts.append(text)
            self._text_parts.append(text)
        elif kind == "thinking_delta":
            thinking = str(delta.get("thinking", ""))
            self._output_parts.append(thinking)
            self._thinking_parts.append(thinking)
        elif kind == "input_json_delta":
            fragment = str(delta.get("partial_json", ""))
            self._tool_json.setdefault(index, []).append(fragment)
            self._output_parts.append(fragment)

    def _observe_message_delta(self, data: dict[str, Any]) -> None:
        delta = data.get("delta")
        if isinstance(delta, dict) and delta.get("stop_reason"):
            self.stop_reason_seen = True
        usage = data.get("usage")
        if isinstance(usage, dict) and isinstance(usage.get("output_tokens"), int):
            self.output_tokens = usage["output_tokens"]

    @property
    def text_prefix(self) -> str:
        """Every character of ``text`` the reader has been shown, in order."""
        return "".join(self._text_parts)

    @property
    def thinking_prefix(self) -> str:
        """Every character of reasoning the reader has been shown, in order."""
        return "".join(self._thinking_parts)

    @property
    def next_index(self) -> int:
        """The first content block index nothing in this message has used."""
        return self._max_index + 1

    @property
    def open_blocks(self) -> dict[int, str]:
        """Index to block type, for every block still open. A copy."""
        return dict(self._open_blocks)

    @property
    def incomplete_tool_use(self) -> bool:
        """Whether a ``tool_use`` block is open on arguments that never parsed.

        The one state with no honest ending. Closing the block would leave
        ``sse_aggregation`` to substitute ``input={}`` for the JSON it cannot
        read, and Claude Code executes tool calls: a ``Bash`` call with silently
        empty arguments is worse for the reader than an error saying the turn
        died. Arguments that *did* finish arriving are closable -- the block is
        complete, only the message around it is not.
        """
        return self._first_incomplete_tool_index() is not None

    def _first_incomplete_tool_index(self) -> int | None:
        """The first open ``tool_use`` block whose arguments never parsed.

        One predicate, two readers: :attr:`incomplete_tool_use` decides whether
        the stream can be closed at all, and :meth:`abandoned` names the tool
        the record is about. Sharing it is what keeps the two from drifting.
        """
        for index, block_type in self._open_blocks.items():
            if block_type != "tool_use":
                continue
            emitted = "".join(self._tool_json.get(index, []))
            if not emitted.strip():
                return index
            try:
                json.loads(emitted)
            except json.JSONDecodeError:
                return index
        return None

    @property
    def closable(self) -> bool:
        """Whether these frames can be completed into a valid message.

        Three protocol facts, no policy. There must be a content block to
        close, because a stream with none has shown the reader nothing and its
        "message" would be an empty envelope the contract validator rejects.
        The message must not already carry a ``stop_reason``, because a second
        ``message_delta`` would overwrite an ending the model itself chose. And
        no tool call may be left half-written.
        """
        return (
            self.blocks > 0
            and not self.stop_reason_seen
            and not self.incomplete_tool_use
        )

    def close(
        self, *, reason: str, resolved_output_tokens: int | None = None
    ) -> StreamTruncation:
        """Build the frames that end the message, in protocol order.

        Every open block is closed first -- ``stream_contracts`` rejects a
        message with an unclosed block -- then exactly one ``message_delta``
        carrying the truncation stop reason and the usage actually consumed,
        then ``message_stop``. ``resolved_output_tokens`` lets the async caller
        pass a count already computed on the token pool; ``None`` keeps the
        synchronous estimate for direct callers and tests.
        """
        output_tokens = (
            self.consumed_output_tokens
            if resolved_output_tokens is None
            else resolved_output_tokens
        )
        frames = [
            format_sse_event(
                "content_block_stop", {"type": "content_block_stop", "index": index}
            )
            for index in sorted(self._open_blocks)
        ]
        frames.append(
            format_sse_event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {
                        "stop_reason": TRUNCATED_STOP_REASON,
                        "stop_sequence": None,
                    },
                    "usage": {
                        "input_tokens": self.input_tokens,
                        "output_tokens": output_tokens,
                    },
                },
            )
        )
        frames.append(format_sse_event("message_stop", {"type": "message_stop"}))
        return StreamTruncation(
            frames=tuple(frames),
            chars=self.chars,
            blocks=self.blocks,
            reason=reason,
            stop_reason_sent=TRUNCATED_STOP_REASON,
            ended_cleanly=True,
        )

    async def close_async(self, *, reason: str) -> StreamTruncation:
        """F-ST-3c: ``close`` with the one-shot token count off the event loop.

        The frames and flags are exactly ``close``'s: when the upstream reported
        ``output_tokens`` nothing is counted and no await happens; otherwise
        the identical ``count_text_tokens`` runs on the ``mcc-tokens`` pool.
        """
        if self.output_tokens is not None:
            return self.close(reason=reason)
        counted = await count_text_tokens_async(self.output_prefix)
        return self.close(reason=reason, resolved_output_tokens=counted)

    def abandoned(self, *, reason: str) -> StreamTruncation:
        """Record a committed stream that could *not* be ended cleanly.

        No frames: the caller re-raises and the client gets today's error. The
        counters still go to the request log, because "the turn died 900
        characters in, inside a tool call" is the sentence the reader needs and
        the exception alone cannot say it.

        Since 8.20.1 the record also names the tool the turn died in and how
        many characters of its arguments had arrived -- the two facts that turn
        that sentence into one an operator can act on. Written only when a tool
        call really was left incomplete, so every other truncation payload is
        byte-identical.
        """
        index = self._first_incomplete_tool_index()
        incomplete: dict[str, object] | None = None
        if index is not None:
            incomplete = {
                "name": self._tool_names.get(index, ""),
                "chars": len("".join(self._tool_json.get(index, []))),
            }
        return StreamTruncation(
            frames=(),
            chars=self.chars,
            blocks=self.blocks,
            reason=reason,
            stop_reason_sent=None,
            ended_cleanly=False,
            incomplete_tool_call=incomplete,
        )

    @property
    def output_prefix(self) -> str:
        """Every character the truncation usage estimate is counted over."""
        return "".join(self._output_parts)

    @property
    def consumed_output_tokens(self) -> int:
        """What the model actually produced, as far as anything can know.

        The upstream's own count when it sent one; otherwise the same estimate
        the provider ledger would have published had the stream finished. A
        stalled stream usually dies before its ``message_delta``, and reporting
        zero output tokens for an answer the reader can see on screen is a
        worse lie than an estimate.
        """
        if self.output_tokens is not None:
            return self.output_tokens
        return count_text_tokens(self.output_prefix)

    async def consumed_output_tokens_async(self) -> int:
        """The same integer as :attr:`consumed_output_tokens`, counted on the pool."""
        if self.output_tokens is not None:
            return self.output_tokens
        return await count_text_tokens_async(self.output_prefix)
