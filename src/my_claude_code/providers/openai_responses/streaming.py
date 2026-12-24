"""Convert OpenAI Responses API SSE events to Anthropic SSE format.

Protocol, not provider. Every host that speaks the Responses API streams the
same frames, so the translation belongs to the protocol and not to whichever
backend happens to be answering: ``chatgpt_oauth`` was simply the first to
need it, and OpenCode Zen serves two of its free models on the same wire.
Nothing in this module names a provider, a base URL or a credential.
"""

import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any

from loguru import logger

from my_claude_code.core.anthropic.openai_tool_names import OpenAIToolNameCodec
from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger
from my_claude_code.core.anthropic.thinking import (
    ContentChunk,
    ContentType,
    ThinkTagParser,
)
from my_claude_code.core.generation_rate import GenerationClock
from my_claude_code.core.openai_responses import (
    ReplayOrigin,
    call_id_from_item,
    encode_carrier,
    responses_tool_name_to_anthropic_name,
)
from my_claude_code.core.reported_cost import (
    record_reported_reasoning,
    reported_reasoning_tokens,
)
from my_claude_code.core.sse_buffer import SseFrameScanner
from my_claude_code.core.wire_capture import ResponseShape
from my_claude_code.providers.raw_upstream import (
    DOOR_OPENAI_RESPONSES,
    capture_chunks,
)
from my_claude_code.providers.stream_recovery import TruncatedProviderStreamError


def _finish_reason_from_status(status: Any) -> str:
    if not isinstance(status, str):
        return "end_turn"
    status_lower = status.lower()
    if status_lower in {"completed", "stop"}:
        return "end_turn"
    if status_lower in {"max_tokens", "length"}:
        return "max_tokens"
    if status_lower in {"content_filter"}:
        return "refusal"
    return "end_turn"


def _usage_int(source: Any, key: str) -> int | None:
    """Return one integer usage field, or ``None`` when it was not reported.

    The distinction is load-bearing and is the §44 rule in two lines: a frame
    carrying no ``input_tokens_details`` never measured a cache hit and must
    leave the request-log column NULL ("not measured"), while a frame carrying
    ``cached_tokens: 0`` did measure one and found none, and must record ``0``.
    """
    if not isinstance(source, Mapping):
        return None
    value = source.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


#: Responses frames that stream a piece of the model's visible reasoning.
#: ``reasoning_summary_text`` is the summary the endpoint writes for a client;
#: ``reasoning_text`` is raw reasoning, which only some models expose. Both are
#: thinking as far as Anthropic's protocol is concerned.
_REASONING_DELTA_EVENTS = frozenset(
    {
        "response.reasoning_summary_text.delta",
        "response.reasoning_text.delta",
    }
)

#: Every frame with which a Responses stream can end, and the status each one
#: announces. ``response.done`` is the protocol's alias for "the stream is
#: over" and carries the real status inside ``response``, so it is resolved
#: from the payload rather than from the event name.
_TERMINAL_EVENT_TYPES = frozenset(
    {
        "response.completed",
        "response.done",
        "response.incomplete",
        "response.failed",
    }
)

#: The Anthropic stop reason a truncated-by-the-host turn reports. Not
#: ``end_turn``: the model did not finish saying what it meant to say, and
#: Claude Code treats ``max_tokens`` as "the answer is cut, ask again".
_INCOMPLETE_STOP_REASON = "max_tokens"


def _terminal_status(event_type: str, response: Mapping[str, Any]) -> str:
    """Name the terminal kind one terminal frame announces.

    The event name is authoritative for ``response.incomplete`` and
    ``response.failed``; ``response.completed`` and the ``response.done``
    alias are resolved from the payload's own ``status``, because a host that
    ends a turn with ``response.done`` still says *why* there.
    """
    if event_type == "response.incomplete":
        return "incomplete"
    if event_type == "response.failed":
        return "failed"
    status = response.get("status")
    if isinstance(status, str):
        lowered = status.lower()
        if lowered == "incomplete":
            return "incomplete"
        if lowered == "failed":
            return "failed"
    return "completed"


def _usage_reports_no_output(usage: Any) -> bool:
    """Whether a usage block says the host generated no output tokens.

    The recorded failing shape reported every counter as zero, and a missing
    block counts as zero for the same reason: silence about generated tokens is
    not evidence that any were generated. The input count is deliberately not
    consulted -- prompt tokens say what was *asked*, not what came back, and a
    turn that charged the prompt while generating nothing has still produced
    nothing. (A reported zero and an absent key are different facts everywhere
    else, which is why the values are only ever *read* through
    :meth:`_read_usage`; here the question is only whether any output existed.)
    """
    if not isinstance(usage, Mapping):
        return True
    return (_usage_int(usage, "output_tokens") or 0) == 0


def _incomplete_reason(response: Mapping[str, Any]) -> str:
    """The host's own words for an unfinished turn, for the failure message."""
    details = response.get("incomplete_details")
    if isinstance(details, Mapping):
        reason = details.get("reason")
        if isinstance(reason, str) and reason:
            return reason
    return "no reason reported"


def _sse_error_message(event: Mapping[str, Any]) -> str:
    """Preserve upstream error code, type, and message for failure classification."""
    err = event.get("error")
    code: object = None
    err_type: object = None
    message: object = None
    if isinstance(err, Mapping):
        code = err.get("code")
        err_type = err.get("type")
        message = err.get("message")
    elif isinstance(err, str) and err.strip():
        message = err
    if not code:
        code = event.get("code")
    if not message:
        message = event.get("message")
    label_parts = [
        part.strip()
        for part in (code, err_type)
        if isinstance(part, str) and part.strip()
    ]
    label = "/".join(dict.fromkeys(label_parts))
    msg = message.strip() if isinstance(message, str) and message.strip() else ""
    if label and msg:
        return f"Responses stream error ({label}): {msg}"
    if label:
        return f"Responses stream error ({label})."
    if msg:
        return f"Responses stream error: {msg}"
    return "Responses stream ended with an upstream error event."


#: Frames that repeat a whole reasoning part after its deltas. They are the
#: only source of the text when a part arrives in one piece, and a duplicate of
#: it otherwise, which is why every emission is keyed (see
#: ``_reasoning_part_key``).
_REASONING_DONE_EVENTS = frozenset(
    {
        "response.reasoning_summary_text.done",
        "response.reasoning_text.done",
        "response.reasoning_summary_part.done",
    }
)

#: Output item types that prove the host produced model output, even when no
#: text delta was emitted (e.g. encrypted reasoning or hosted server tools).
_OUTPUT_ITEM_TYPES = frozenset(
    {
        "reasoning",
        "function_call",
        "custom_tool_call",
        "web_search_call",
        "image_generation_call",
    }
)

#: Hosted Responses server-tool SSE lifecycle events that confirm host output.
_SERVER_TOOL_CALL_EVENTS = frozenset(
    {
        "response.web_search_call.in_progress",
        "response.web_search_call.searching",
        "response.web_search_call.completed",
        "response.image_generation_call.in_progress",
        "response.image_generation_call.generating",
        "response.image_generation_call.partial_image",
        "response.image_generation_call.completed",
    }
)


def _reasoning_done_text(event: Mapping[str, Any]) -> str:
    """Read the complete part text off one terminal reasoning frame.

    ``*_text.done`` carries it as ``text``; ``reasoning_summary_part.done``
    nests it under ``part``.
    """
    text = event.get("text")
    if isinstance(text, str) and text:
        return text
    part = event.get("part")
    if isinstance(part, Mapping):
        nested = part.get("text")
        if isinstance(nested, str):
            return nested
    return ""


class ResponsesStreamConverter:
    """Own state for one OpenAI Responses API stream.

    Usage is read off whichever terminal frame ends the stream --
    ``response.completed``, ``response.incomplete`` or ``response.failed`` --
    and normalised into Anthropic's shape by :meth:`_read_usage`, which carries
    the field names, the invariant and the evidence. Every terminal kind is
    translated rather than ignored (8.0.1); :meth:`feed` says what each means.
    """

    def __init__(
        self,
        ledger: AnthropicStreamLedger,
        *,
        log_raw_events: bool = False,
        output_reasoning: bool = True,
        tool_names: OpenAIToolNameCodec | None = None,
        origin: ReplayOrigin | None = None,
        carrier_replay: bool = False,
    ) -> None:
        self._ledger = ledger
        #: The codec the request body was built with, when its host declared a
        #: tool-name limit. ``None`` passes every streamed name through as sent,
        #: which is what a host that was never sent an alias needs.
        self._tool_names = tool_names
        self._log_raw_events = log_raw_events
        #: Whether the client's reasoning policy allows the model's thinking to
        #: be shown. ``True`` by default because a converter handed no policy
        #: has been told nothing that would justify dropping content the
        #: endpoint sent; ``stream_response`` passes the real intent.
        self._output_reasoning = output_reasoning
        #: Where this stream's items will be replayed (8.16.0), or ``None`` --
        #: which is every caller until the operator turns
        #: ``RESPONSES_CARRIER_REPLAY`` on. Both this and
        #: :attr:`_carrier_replay` must be set before a carrier is minted: the
        #: setting says whether the feature is on, and the origin says which
        #: host the envelope must be bound to. A host MCC cannot name mints
        #: nothing rather than minting an envelope that could never match.
        self._origin = origin
        self._carrier_replay = carrier_replay
        #: Carriers minted and items whose carrier would have exceeded
        #: :data:`~my_claude_code.core.openai_responses.carrier.
        #: CARRIER_MAX_CHARS`, for the reply's shape record. Counts only.
        self._carrier_minted = 0
        self._carrier_oversize = 0
        #: The reasoning item whose text is currently in the open thinking
        #: block, so a carrier is appended to the block it belongs to and never
        #: to a previous item's. Reset implicitly: the ledger's own
        #: ``thinking_started`` says whether any block is open at all.
        self._thinking_block_item: str | None = None
        #: Summary/reasoning parts already streamed as deltas, keyed by
        #: ``(kind, item_id, index)``. A terminal ``.done`` frame repeats the
        #: whole part, so it must only be emitted for a part nobody streamed.
        self._reasoning_parts_streamed: set[tuple[str, str, int]] = set()
        #: Characters emitted into the currently open thinking block, so a
        #: second summary part is separated from the first instead of being
        #: glued onto it.
        self._thinking_chars_in_block = 0
        #: The Chat door's own ``<think>`` parser, run over the answer text.
        #: A model that writes its reasoning as tags -- the format MCC itself
        #: replayed on this surface until 7.58.1 -- gets a thinking block
        #: instead of literal tags in the answer. The same class the Chat
        #: Completions path uses, so the same text parses the same way on
        #: either door, including a genuine answer that spells the tag.
        self._think_parser = ThinkTagParser()
        #: Whether the model sent any answer text at all. Before the parser,
        #: answer text always opened a text block; see :meth:`finish`.
        self._answer_text_seen = False
        self._active_tool_calls: dict[str, dict[str, Any]] = {}
        self._emitted_citations: set[tuple[int, str, int | None, int | None]] = set()
        self._usage: dict[str, int] = {
            "input_tokens": 0,
            "output_tokens": 0,
        }
        #: Extra Anthropic usage keys the upstream actually reported. Empty
        #: means "not measured" -- never a zero standing in for silence.
        self._usage_fields: dict[str, int] = {}
        self._finished = False
        #: Whether the stream has carried any model output at all -- answer
        #: text, reasoning, or a tool call, on a delta frame or as an item.
        #: A terminal frame that arrives with this still ``False`` is a turn
        #: the host generated nothing for, which is not the same fact as a
        #: turn whose answer was cut short.
        self._output_seen = False
        #: The stop reason a terminal frame chose, when it overrides the
        #: ledger's own (only ``incomplete`` does: ``max_tokens``).
        self._stop_reason: str | None = None

    def _log_event(self, event: dict[str, Any]) -> None:
        """Write one raw upstream frame where an operator can actually read it.

        Until 7.113.4 this was ``print(json.dumps(...))``. With a console that
        is noise nobody keeps; without one -- the desktop app, the scheduled
        task, any launched server -- it reaches nowhere at all, which is why a
        live Codex ``incomplete_details.reason`` survived four reproductions
        and arrived nowhere. ``SSE_EVENT:`` is the prefix the raw-diagnostics
        sink in ``config/logging_config.py`` recognises, so with
        ``LOG_RAW_SSE_EVENTS`` on the frame lands in ``raw-diagnostics.log``
        tagged with the request id, and with it off nothing is written.
        """

        if self._log_raw_events:
            logger.debug(
                "SSE_EVENT: responses_event {}", json.dumps(event, default=str)
            )

    def feed(self, event: dict[str, Any]) -> Iterator[str]:
        """Yield Anthropic SSE events for one Responses API event."""
        self._log_event(event)
        event_type = event.get("type")
        if not isinstance(event_type, str):
            return

        if event_type.endswith(".delta"):
            # The protocol's own spelling of "this frame is a token-bearing
            # delta": answer text, reasoning summary or text, function-call
            # arguments and a refusal all end this way. Read here, before the
            # per-kind branches, so a delta this converter does not translate
            # still counts as output when a terminal frame asks whether the
            # turn produced anything (8.0.1).
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                self._output_seen = True

        if event_type == "response.output_text.delta":
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                self._answer_text_seen = True
                for part in self._think_parser.feed(delta):
                    yield from self._emit_answer_part(part)
            return

        if event_type in _REASONING_DELTA_EVENTS:
            delta = event.get("delta")
            if isinstance(delta, str) and delta:
                key = self._reasoning_part_key(event_type, event)
                if key is not None and key not in self._reasoning_parts_streamed:
                    self._reasoning_parts_streamed.add(key)
                    yield from self._begin_reasoning_part()
                self._note_thinking_owner(event.get("item_id"))
                yield from self._emit_thinking(delta)
            return

        if event_type in _REASONING_DONE_EVENTS:
            key = self._reasoning_part_key(event_type, event)
            text = _reasoning_done_text(event)
            if key is not None and key not in self._reasoning_parts_streamed and text:
                self._reasoning_parts_streamed.add(key)
                yield from self._begin_reasoning_part()
                self._note_thinking_owner(event.get("item_id"))
                yield from self._emit_thinking(text)
            return

        if event_type in _SERVER_TOOL_CALL_EVENTS:
            self._output_seen = True
            return

        if event_type == "response.output_text.annotation.added":
            yield from self._emit_citation_annotation(event.get("annotation"))
            return

        if event_type == "response.content_part.done":
            part = event.get("part")
            if isinstance(part, Mapping):
                annotations = part.get("annotations")
                if isinstance(annotations, list):
                    yield from self._flush_answer_text()
                    for ann in annotations:
                        yield from self._emit_citation_annotation(ann)
            return

        if event_type == "response.output_item.added":
            item = event.get("item") or {}
            item_type = item.get("type")
            if item_type in _OUTPUT_ITEM_TYPES:
                # An item the host opened is output the host produced, even
                # when its text is withheld (``encrypted_content``) or it is a
                # hosted server-tool call (``web_search_call``, ``image_generation_call``).
                self._output_seen = True
            if item_type == "reasoning":
                # Deliberately opens nothing. A reasoning item whose only
                # payload is ``encrypted_content`` carries no text anybody may
                # read, and an empty thinking block would claim otherwise.
                return
            if item_type in {"function_call", "custom_tool_call"}:
                # Two ids, and the protocol gives them different jobs. The
                # item ``id`` names this output item and is what the
                # ``function_call_arguments.delta`` / ``custom_tool_call_input.delta``
                # and ``.done`` frames are keyed by, so it is the key of
                # ``_active_tool_calls`` and nothing may take its place there.
                # The ``call_id`` is what pairs the call with its
                # ``*_call_output``, so it is the only id the client may see.
                item_id = item.get("id") or f"call_{len(self._active_tool_calls)}"
                tool_id = call_id_from_item(item)
                raw_name = item.get("name") or "unknown"
                name = (
                    self._tool_names.decode(raw_name)
                    if self._tool_names is not None
                    else raw_name
                )
                namespace = item.get("namespace")
                if isinstance(namespace, str) and namespace:
                    # Avoid double-prefixing when an aliased or wire name
                    # already carries the ``namespace__`` prefix.
                    normalized_ns = (
                        re.sub(r"[^A-Za-z0-9_-]+", "_", namespace).strip("_") or "tool"
                    )
                    if not name.startswith((f"{namespace}__", f"{normalized_ns}__")):
                        name = responses_tool_name_to_anthropic_name(
                            name, namespace=namespace
                        )
                self._active_tool_calls[item_id] = {
                    "id": item_id,
                    # The ``call_id`` this entry's tool_use block was opened
                    # with. Recorded so the two ids stay legible side by side
                    # at the one site that has both; nothing reads it back.
                    "client_id": tool_id,
                    "kind": item_type,
                    "name": name,
                    # F-ST-3a: accumulated as a list of pieces and joined only
                    # where the whole string is needed. `arguments += delta`
                    # and `raw_input += delta` copied the growing string on
                    # every delta -- quadratic at 675 ms for 1 MB of arguments.
                    "argument_parts": [],
                    "raw_input_parts": [],
                    "input_started": False,
                    "index": len(self._active_tool_calls),
                }
                # Answer text the tag parser still holds belongs before the
                # call, not after it.
                yield from self._flush_answer_text()
                yield from self._ledger.close_content_blocks()
                yield self._ledger.start_tool_block(
                    tool_index=self._active_tool_calls[item_id]["index"],
                    tool_id=tool_id,
                    name=name,
                )
            return

        if event_type == "response.function_call_arguments.delta":
            item_id = event.get("item_id")
            delta = event.get("delta")
            tool = self._active_tool_calls.get(item_id)
            if (
                tool is not None
                and tool.get("kind") == "function_call"
                and isinstance(delta, str)
            ):
                tool["argument_parts"].append(delta)
                yield self._ledger.emit_tool_delta(tool["index"], delta)
            return

        if event_type == "response.custom_tool_call_input.delta":
            item_id = event.get("item_id")
            delta = event.get("delta")
            tool = self._active_tool_calls.get(item_id)
            if (
                tool is not None
                and tool.get("kind") == "custom_tool_call"
                and isinstance(delta, str)
                and delta
            ):
                if not tool["input_started"]:
                    yield self._ledger.emit_tool_delta(tool["index"], '{"input":"')
                    tool["input_started"] = True
                tool["raw_input_parts"].append(delta)
                yield self._ledger.emit_tool_delta(
                    tool["index"], json.dumps(delta, ensure_ascii=False)[1:-1]
                )
            return

        if event_type == "response.output_item.done":
            item = event.get("item") or {}
            item_type = item.get("type")
            if item_type in _OUTPUT_ITEM_TYPES:
                self._output_seen = True
            if item_type == "reasoning":
                yield from self._flush_reasoning_item(item)
                return
            if item_type == "message":
                # The message's text is complete: a held partial tag was not
                # a tag after all.
                yield from self._flush_answer_text()
                content_parts = item.get("content")
                if isinstance(content_parts, list):
                    for part in content_parts:
                        if isinstance(part, Mapping):
                            annotations = part.get("annotations")
                            if isinstance(annotations, list):
                                for ann in annotations:
                                    yield from self._emit_citation_annotation(ann)
                return
            if item_type == "web_search_call":
                yield from self._emit_web_search_call_item(item)
                return
            if item_type == "function_call":
                # The item ``id``, deliberately -- not the ``call_id`` the
                # block was opened with. This frame and the argument deltas
                # are keyed by the item id, and ``_active_tool_calls`` is keyed
                # by it for exactly that reason; using the client-visible id
                # here would match nothing.
                tool_id = item.get("id")
                tool = self._active_tool_calls.get(tool_id)
                if tool is not None:
                    # Ensure the complete argument object has been emitted.
                    emitted_args = "".join(tool["argument_parts"])
                    full_args = item.get("arguments") or emitted_args or "{}"
                    if (
                        isinstance(full_args, str)
                        and full_args != emitted_args
                        and (not emitted_args or full_args.startswith(emitted_args))
                    ):
                        remaining = full_args[len(emitted_args) :]
                        if remaining:
                            yield self._ledger.emit_tool_delta(tool["index"], remaining)
                            tool["argument_parts"] = [full_args]
                    yield self._ledger.stop_tool_block(tool["index"])
                return
            if item_type == "custom_tool_call":
                tool_id = item.get("id")
                tool = self._active_tool_calls.get(tool_id)
                if tool is not None:
                    emitted_raw_input = "".join(tool["raw_input_parts"])
                    raw_item_input = item.get("input")
                    full_input = (
                        raw_item_input
                        if isinstance(raw_item_input, str)
                        else emitted_raw_input
                    )
                    if not tool["input_started"]:
                        yield self._ledger.emit_tool_delta(
                            tool["index"],
                            json.dumps({"input": full_input}, ensure_ascii=False),
                        )
                    else:
                        if full_input != emitted_raw_input and full_input.startswith(
                            emitted_raw_input
                        ):
                            remaining = full_input[len(emitted_raw_input) :]
                            if remaining:
                                yield self._ledger.emit_tool_delta(
                                    tool["index"],
                                    json.dumps(remaining, ensure_ascii=False)[1:-1],
                                )
                        yield self._ledger.emit_tool_delta(tool["index"], '"}')
                    yield self._ledger.stop_tool_block(tool["index"])
            return

        if event_type == "error":
            yield from self._flush_answer_text()
            yield from self._ledger.close_content_blocks()
            self._finished = True
            raise TruncatedProviderStreamError(_sse_error_message(event))

        if event_type in _TERMINAL_EVENT_TYPES:
            yield from self._terminal(event_type, event)
            return

    def _terminal(self, event_type: str, event: Mapping[str, Any]) -> Iterator[str]:
        """Translate the one frame that ends a Responses stream.

        The protocol ends a stream in one of three ways, and until 8.0.1 only
        the first was translated:

        * ``completed`` -- a finished turn, on the path it always took;
        * ``incomplete`` -- the host stopped the turn itself. With partial
          output that is a truncated answer and ends the message with
          ``max_tokens``. With no output at all and no output tokens reported
          it is the shape the Codex backend produced for a 513-tool request:
          four SSE frames, ``incomplete_details.reason: max_output_tokens``,
          no output items and zero usage. Reporting that as an empty success
          is what made 34 dead turns look answered, so it is raised as a
          classified provider failure instead and the route moves on;
        * ``failed`` -- the host failed the turn outright. Always a failure,
          whatever it managed to stream before it.

        Usage is read on every terminal kind that carries a block, with the
        same fields and the same zero-vs-NULL rules as ``completed``: the
        tokens a host reports are a fact about the turn, not a property of a
        successful one.
        """
        # ``or event`` exactly as the completed-only branch read it: a frame
        # whose ``response`` is empty still describes itself at the top level.
        response = event.get("response") or event
        if not isinstance(response, Mapping):
            response = event
        if self._finished:
            return
        self._finished = True
        usage = response.get("usage")
        yield from self._flush_answer_text()
        yield from self._ledger.close_content_blocks()
        if isinstance(usage, Mapping):
            self._read_usage(usage)
        status = _terminal_status(event_type, response)
        if status == "failed":
            raise TruncatedProviderStreamError(
                "Responses stream ended failed upstream."
            )
        if status == "incomplete":
            if not self._output_seen and _usage_reports_no_output(usage):
                raise TruncatedProviderStreamError(
                    "Responses stream ended incomplete with no output"
                    " (incomplete_details.reason:"
                    f" {_incomplete_reason(response)})."
                )
            self._stop_reason = (
                "refusal"
                if _incomplete_reason(response) == "content_filter"
                else _INCOMPLETE_STOP_REASON
            )

    def _emit_web_search_call_item(self, item: Mapping[str, Any]) -> Iterator[str]:
        """Translate a completed Responses ``web_search_call`` into Anthropic server tool blocks."""
        yield from self._flush_answer_text()
        yield from self._ledger.close_content_blocks()

        raw_id = item.get("id")
        ws_id = (
            raw_id
            if isinstance(raw_id, str) and raw_id
            else f"ws_{uuid.uuid4().hex[:12]}"
        )
        srv_id = (
            ws_id
            if ws_id.startswith("srvtoolu_")
            else f"srvtoolu_{ws_id.removeprefix('ws_')}"
        )

        action = item.get("action")
        tool_input: dict[str, Any] = {}
        result_content: list[dict[str, Any]] = []
        if isinstance(action, Mapping):
            query = action.get("query")
            url = action.get("url")
            if isinstance(query, str) and query:
                tool_input["query"] = query
            elif isinstance(url, str) and url:
                tool_input["url"] = url
            sources = action.get("sources")
            if isinstance(sources, list):
                for src in sources:
                    if not isinstance(src, Mapping):
                        continue
                    src_url = src.get("url")
                    if not isinstance(src_url, str) or not src_url.strip():
                        continue
                    title = src.get("title")
                    result_content.append(
                        {
                            "type": "web_search_result",
                            "url": src_url,
                            "title": title
                            if isinstance(title, str) and title
                            else src_url,
                            "encrypted_content": "",
                            "page_age": None,
                        }
                    )

        tool_idx = self._ledger.blocks.allocate_index()
        yield self._ledger.content_block_start(
            tool_idx,
            "server_tool_use",
            id=srv_id,
            name="web_search",
            input=tool_input,
        )
        yield self._ledger.content_block_stop(tool_idx)

        res_idx = self._ledger.blocks.allocate_index()
        yield self._ledger.content_block_start(
            res_idx,
            "web_search_tool_result",
            tool_use_id=srv_id,
            content=result_content,
        )
        yield self._ledger.content_block_stop(res_idx)

    def _emit_citation_annotation(self, annotation: object) -> Iterator[str]:
        """Emit an Anthropic ``citations_delta`` for a ``url_citation`` on the open text block."""
        if not self._ledger.blocks.text_started or not isinstance(annotation, Mapping):
            return
        ann_type = annotation.get("type")
        if ann_type not in {"url_citation", "web_search_result_location"}:
            return
        url = annotation.get("url")
        if not isinstance(url, str) or not url.strip():
            return

        citation: dict[str, Any] = {
            "type": "web_search_result_location",
            "url": url,
        }
        title = annotation.get("title")
        if isinstance(title, str) and title:
            citation["title"] = title
        start_idx = annotation.get("start_index")
        if isinstance(start_idx, int) and not isinstance(start_idx, bool):
            citation["start_index"] = start_idx
        else:
            start_idx = None
        end_idx = annotation.get("end_index")
        if isinstance(end_idx, int) and not isinstance(end_idx, bool):
            citation["end_index"] = end_idx
        else:
            end_idx = None
        cited_text = annotation.get("cited_text")
        if isinstance(cited_text, str) and cited_text:
            citation["cited_text"] = cited_text

        key = (self._ledger.blocks.text_index, url, start_idx, end_idx)
        if key in self._emitted_citations:
            return
        self._emitted_citations.add(key)
        yield self._ledger.content_block_delta(
            self._ledger.blocks.text_index,
            "citations_delta",
            citation,
        )

    def _reasoning_part_key(
        self, event_type: str, event: Mapping[str, Any]
    ) -> tuple[str, str, int] | None:
        """Name the one summary/reasoning part an event belongs to.

        The Responses API numbers summary parts with ``summary_index`` and raw
        reasoning parts with ``content_index``, both scoped to the reasoning
        item's ``item_id``. The triple is what makes a ``.done`` frame
        recognisable as a repeat of deltas already streamed.
        """
        item_id = event.get("item_id")
        if not isinstance(item_id, str):
            return None
        kind = "text" if "reasoning_text" in event_type else "summary"
        index_key = "content_index" if kind == "text" else "summary_index"
        index = event.get(index_key)
        if not isinstance(index, int) or isinstance(index, bool):
            index = 0
        return (kind, item_id, index)

    def _begin_reasoning_part(self) -> Iterator[str]:
        """Separate a new summary part from whatever is already in the block.

        Every part of a summary lands in one thinking block (see
        :meth:`_emit_thinking`), so without this the last word of one part and
        the first word of the next would run together. A part that opens a
        *new* block -- because text intervened and closed the last one -- needs
        no separator, which is why the ledger's own flag decides and not the
        character count alone.
        """
        if (
            self._output_reasoning
            and self._ledger.blocks.thinking_started
            and self._thinking_chars_in_block
        ):
            yield from self._emit_thinking("\n\n")

    def _emit_thinking(self, text: str) -> Iterator[str]:
        """Route one piece of model reasoning into the Anthropic thinking block.

        The ledger owns the block bookkeeping: ``ensure_thinking_block`` closes
        an open text block first and ``ensure_text_block`` closes an open
        thinking block, so a thinking block can never interleave illegally with
        text or tool_use -- the same contract ``openai_chat/provider.py`` relies
        on for the Chat Completions family.
        """
        if not self._output_reasoning or not text:
            return
        if not self._ledger.blocks.thinking_started:
            self._thinking_chars_in_block = 0
        yield from self._ledger.ensure_thinking_block()
        yield self._ledger.emit_thinking_delta(text)
        self._thinking_chars_in_block += len(text)

    def _emit_answer_part(self, part: ContentChunk) -> Iterator[str]:
        """Emit one piece of answer text the tag parser has classified.

        Tagged reasoning goes where the Chat door sends it: into the thinking
        block, and nowhere when the client's policy hides reasoning. Every
        other piece is answer text, exactly as it arrived.
        """
        if part.type is ContentType.THINKING:
            # Answer text the tag parser classified as reasoning belongs to no
            # reasoning *item*, so the block it opens must not adopt one.
            self._note_thinking_owner(None)
            yield from self._emit_thinking(part.content)
            return
        if not part.content:
            return
        yield from self._ledger.ensure_text_block()
        yield self._ledger.emit_text_delta(part.content)

    def _flush_answer_text(self) -> Iterator[str]:
        """Emit whatever the tag parser is holding back as a possible tag.

        It holds at most a trailing ``<``-prefix of ``<think>``/``</think>``;
        once the text around it is known to be complete, that is text (or,
        inside an open tag, thinking) and must not be lost.
        """
        remaining = self._think_parser.flush()
        if remaining is not None:
            yield from self._emit_answer_part(remaining)

    def _flush_reasoning_item(self, item: Mapping[str, Any]) -> Iterator[str]:
        """Emit any summary text of a finished reasoning item nobody streamed.

        The endpoint may deliver a summary only on the item's terminal frame,
        and an item that carries ``encrypted_content`` and an empty ``summary``
        carries nothing to show -- which is the honest "it thought, and
        returned none of it" case that must stay ``thinking_chars = 0``.

        Since 8.16.0 the same frame is also where a carrier is minted: the item
        is the one the host wrote, and the client's transcript is the only
        place that can carry it to the next turn. The text half is untouched --
        the carrier is *appended* to the block as its signature, or emitted as
        a standalone ``redacted_thinking`` block when there is no text block to
        append it to. It never replaces or augments a single character of what
        the host said.
        """

        item_id = item.get("id")
        if isinstance(item_id, str):
            for kind, field in (("summary", "summary"), ("text", "content")):
                parts = item.get(field)
                if not isinstance(parts, list):
                    continue
                for index, part in enumerate(parts):
                    if not isinstance(part, Mapping):
                        continue
                    text = part.get("text")
                    key = (kind, item_id, index)
                    if not isinstance(text, str) or not text:
                        continue
                    if key in self._reasoning_parts_streamed:
                        continue
                    self._reasoning_parts_streamed.add(key)
                    yield from self._begin_reasoning_part()
                    self._note_thinking_owner(item_id)
                    yield from self._emit_thinking(text)
        yield from self._emit_carrier(item, item_id)

    def _note_thinking_owner(self, item_id: Any) -> None:
        """Remember which reasoning item the open thinking block belongs to.

        Only when the text actually reached the block: with the client's policy
        hiding reasoning, ``_emit_thinking`` is a no-op, so a block opened by an
        *earlier* item may still be open and must not adopt this item's carrier.
        ``None`` clears the owner, which is what answer text parsed into a
        thinking block needs -- that block belongs to no reasoning item.
        """

        if not self._output_reasoning:
            return
        self._thinking_block_item = item_id if isinstance(item_id, str) else None

    def _emit_carrier(
        self, item: Mapping[str, Any], item_id: str | None
    ) -> Iterator[str]:
        """Hand the client the opaque item this reasoning item came from.

        The rule is the field consensus (LiteLLM, claude-code-router, Bifrost,
        and the Responses adapter research): **a ``thinking`` block when the
        item has readable summary text, a standalone ``redacted_thinking``
        block when it does not, never both for one item, and never a
        ``thinking`` block whose text is anything but what the host sent.**

        A thinking block is reused only when it is open *for this item*. An
        earlier item's block may still be open -- nothing closes it until text,
        a tool call or the end of the stream -- and appending this item's
        carrier to it would bind the wrong blob to the wrong block.

        ``encrypted_content`` absent or empty means there is nothing to carry,
        and the summary-only block is emitted exactly as it is today (Q8). An
        item whose carrier would exceed the guard mints nothing at all: a
        truncated blob is a corrupted blob, and the host would reject it, which
        is worse than no continuity.
        """

        if not self._carrier_replay or self._origin is None:
            return
        encrypted = item.get("encrypted_content")
        if not isinstance(encrypted, str) or not encrypted:
            return
        carrier = encode_carrier(self._origin, item)
        if carrier is None:
            self._carrier_oversize += 1
            return
        self._carrier_minted += 1
        if (
            self._ledger.blocks.thinking_started
            and item_id is not None
            and self._thinking_block_item == item_id
        ):
            yield self._ledger.content_block_delta(
                self._ledger.blocks.thinking_index, "signature_delta", carrier
            )
            # Close the finished item's thinking block immediately so a
            # consecutive reasoning item opens its own thinking block instead
            # of concatenating a second signature_delta onto the same block.
            yield from self._ledger.close_content_blocks()
            self._thinking_block_item = None
            return
        yield from self._ledger.close_content_blocks()
        self._thinking_block_item = None
        index = self._ledger.blocks.allocate_index()
        yield self._ledger.content_block_start(index, "redacted_thinking", data=carrier)
        yield self._ledger.content_block_stop(index)

    @property
    def carrier_counts(self) -> tuple[int, int]:
        """``(minted, oversize)`` for this stream, for the reply's shape record.

        Counts only. ``history_carrier_oversize`` cannot be a ``params.wire``
        note: it is only knowable once the host has sent the item that would
        have carried it, which is after this request's body was recorded. It
        lands on the reply's shape instead, beside the reasoning tally it
        belongs to, where the operator reads it against the turn it describes.
        """

        return self._carrier_minted, self._carrier_oversize

    def _read_usage(self, usage: Mapping[str, Any]) -> None:
        """Fold one Responses ``usage`` block into Anthropic's shape.

        The endpoint reports prompt-cache hits under
        ``usage.input_tokens_details.cached_tokens``, with
        ``cache_write_tokens`` alongside it. That is not inference: Codex CLI
        0.153.4 deserialises exactly those two names into its own
        ``cached_input_tokens`` / ``cache_write_input_tokens`` and emits them
        as ``codex.turn.token_usage.*`` metrics. Until 6.68.2 this converter
        read ``input_tokens`` and ``output_tokens`` and stopped, so all 11,132
        ``chatgpt_oauth`` rows in the request log carried a NULL cache column
        -- not one zero, which is the signature of a key never read rather
        than of an upstream reporting no hit.

        The two protocols count the prompt differently: a Responses
        ``input_tokens`` *includes* the tokens served from cache, while
        Anthropic's ``input_tokens`` excludes them and expects the caller to
        add ``cache_read_input_tokens`` back for the total. Emitting the
        upstream number under the Anthropic name double-counts every cache
        hit -- the 4.22.1 defect, which
        ``providers/openai_chat/provider.py`` fixed the same way for the Chat
        Completions family. Hence the invariant this holds, asserted in
        ``test_input_plus_cache_read_equals_the_upstream_prompt_count``:

            ``input_tokens + cache_read_input_tokens == usage.input_tokens``

        A usage block with no details reports nothing rather than a zero, so
        "not measured" survives all the way to the column.

        ``output_tokens_details.reasoning_tokens`` -- how many of the output
        tokens were reasoning, reported even when no summary text came back --
        goes to the request's reported-usage collector (7.103.0). Nothing the
        client receives changes.
        """
        record_reported_reasoning(usage)
        provider_input = _usage_int(usage, "input_tokens") or 0
        self._usage["output_tokens"] = _usage_int(usage, "output_tokens") or 0
        details = usage.get("input_tokens_details")
        cached = _usage_int(details, "cached_tokens")
        written = _usage_int(details, "cache_write_tokens")
        if cached is not None:
            self._usage_fields["cache_read_input_tokens"] = cached
        if written is not None:
            self._usage_fields["cache_creation_input_tokens"] = written
        self._usage["input_tokens"] = (
            max(0, provider_input - cached) if cached is not None else provider_input
        )

    def finish(self, stop_reason: str | None = None) -> Iterator[str]:
        """Emit final message_delta and message_stop events."""
        if not self._finished and not self._output_seen:
            raise TruncatedProviderStreamError(
                "Responses stream ended without a terminal event or any output."
            )
        yield from self._flush_answer_text()
        if self._answer_text_seen and self._ledger.blocks.next_index == 0:
            # The answer was nothing but tagged reasoning, and the client's
            # policy hides reasoning: without this the message would carry no
            # content block at all, which answer text never produced before
            # the tag parser. One space, as the Chat door emits in the same
            # case.
            yield from self._ledger.ensure_text_block()
            yield self._ledger.emit_text_delta(" ")
        yield from self._ledger.close_content_blocks()
        # A turn that carried a tool call ends for the call, as the Chat door
        # and Anthropic itself say; any other turn still ends ``end_turn``.
        # A turn the host itself cut short ends ``max_tokens``, whatever the
        # ledger believes: an incomplete tool call must not be reported as a
        # call the client may run.
        reason = (
            stop_reason
            or self._stop_reason
            or self._ledger.final_stop_reason("end_turn")
        )
        yield self._ledger.message_delta(
            reason,
            self._usage.get("output_tokens", 0),
            input_tokens=self._usage.get("input_tokens", 0),
            usage_fields=self._usage_fields or None,
        )
        yield self._ledger.message_stop()


def note_carrier_shape(
    shape: ResponseShape | None, converter: ResponsesStreamConverter
) -> None:
    """Record a stream's carrier counts on the reply's own shape (8.16.0).

    ``history_carrier_oversize`` cannot be a ``params.wire`` note: it is only
    knowable once the host has sent the item that would have carried it, which
    is after this request's body was recorded. It lands here instead, beside the
    reasoning tally it belongs to, where the operator reads it against the turn
    it describes. Counts only, and written only when non-zero, so a reply
    without a carrier records exactly the payload it always recorded.
    """

    if shape is None:
        return
    minted, oversize = converter.carrier_counts
    if minted:
        shape.count_reasoning("carrier_minted", minted)
    if oversize:
        shape.count_reasoning("carrier_oversize", oversize)


def _parse_responses_sse_line(line: str) -> tuple[bool, dict[str, Any] | None]:
    stripped = line.strip()
    if not stripped or not stripped.startswith("data:"):
        return False, None
    data = stripped[5:].lstrip(" ").strip()
    if data == "[DONE]":
        return True, None
    try:
        event = json.loads(data)
    except json.JSONDecodeError:
        return False, None
    return False, event if isinstance(event, dict) else None


async def iter_responses_sse_events(
    raw_stream: Any,
    *,
    door: str = DOOR_OPENAI_RESPONSES,
    log_raw_bytes: bool = False,
) -> AsyncIterator[dict[str, Any]]:
    """Parse a raw async SSE byte stream into Responses API event dicts.

    ``door`` and ``log_raw_bytes`` (8.8.0) name the door these bytes came
    through and say whether the provider's own octets are written to the raw
    log as they pass. They exist here because this is the last place they
    exist: after this generator the ``data: `` prefix, the ``event:`` and
    comment lines and ``[DONE]`` are all gone, and the only other copy is
    ``json.dumps(event)`` -- a re-serialisation the host never sent. Keyword
    arguments with the old defaults, so every existing call site keeps exactly
    the code path (and the timing) it had.
    """
    raw_stream = capture_chunks(raw_stream, door, enabled=log_raw_bytes)
    scanner = SseFrameScanner("\n")
    async for chunk in raw_stream:
        if isinstance(chunk, bytes):
            text = chunk.decode("utf-8", errors="replace")
        else:
            text = str(chunk)
        for line in scanner.feed(text):
            done, event = _parse_responses_sse_line(line)
            if done:
                return
            if event is not None:
                yield event
    remainder = scanner.pending
    if remainder.strip():
        done, event = _parse_responses_sse_line(remainder)
        if not done and event is not None:
            yield event


_RESPONSES_SHAPE_FIELDS = {
    "response.output_text.delta": "content",
    "response.reasoning_summary_text.delta": "reasoning",
    "response.reasoning_text.delta": "reasoning",
    "response.function_call_arguments.delta": "tool_calls",
    "response.custom_tool_call_input.delta": "tool_calls",
}


def note_responses_generation_delta(clock: GenerationClock, event: Any) -> None:
    """Stamp ``clock`` when a raw Responses event carries model output.

    The Responses API names every fragment of output ``*.delta`` -- answer
    text, reasoning summary text, reasoning text, function-call arguments and
    refusals -- and names its lifecycle frames anything else. That is the
    protocol's own spelling of "this frame is a token-bearing delta", so the
    window it measures counts exactly what the token total counts, including
    reasoning the client's policy never sees.

    Taken on the raw event rather than on the Anthropic SSE the converter
    emits, because the converter assembles: answer text is buffered while
    think tags are parsed, and a delta released at the end of the stream was
    generated long before MCC released it (7.122.2).
    """
    if not isinstance(event, Mapping):
        return
    if str(event.get("type", "")).endswith(".delta"):
        clock.stamp()


def note_responses_event_shape(shape: ResponseShape | None, event: Any) -> None:
    """Tally one Responses API event, storing no text.

    The Responses API spells its channels as event types rather than delta
    fields, so the mapping is named here rather than guessed downstream. Only
    the four that carry model output are counted as fields; the rest are
    lifecycle.

    Since 7.103.0 the reasoning items are counted too, because a host that
    reasons and returns only ``encrypted_content`` sends no summary text and
    used to leave no trace: ``reasoning_items``, ``encrypted_only_items``
    (encrypted content, no summary or reasoning text), ``summary_parts`` and
    ``summary_parts_with_text``, and the ``reasoning_tokens`` the final usage
    reports. Counts only.

    Since 8.20.1 a finished ``function_call`` item is measured too -- its
    name, how many characters of arguments it carried, whether they parsed and
    a three-word class -- because a call whose arguments fail to parse or run
    away left no trace anywhere. Both Responses callers (the ChatGPT OAuth
    door and the shared transport) feed this one function, so one edit covers
    both. The arguments themselves are never kept.
    """
    if shape is None or not isinstance(event, Mapping):
        return
    shape.note_chunk(time.monotonic())
    kind = str(event.get("type", ""))
    name = _RESPONSES_SHAPE_FIELDS.get(kind)
    if name is not None:
        delta = event.get("delta")
        shape.note_field(name, len(delta) if isinstance(delta, str) else 0)
        return
    if kind == "response.output_item.added":
        item = event.get("item")
        if isinstance(item, Mapping) and item.get("type") == "reasoning":
            shape.count_reasoning("reasoning_items")
        return
    if kind == "response.output_item.done":
        item = event.get("item")
        if isinstance(item, Mapping) and item.get("type") == "reasoning":
            _note_reasoning_item(shape, item)
        elif isinstance(item, Mapping) and item.get("type") == "function_call":
            _note_function_call(shape, item)
        return
    if kind == "error":
        shape.note_finish("error")
        return
    if kind in ("response.completed", "response.incomplete", "response.failed"):
        response = event.get("response")
        if isinstance(response, Mapping):
            usage = response.get("usage")
            shape.note_usage(usage)
            tokens = reported_reasoning_tokens(usage)
            if tokens is not None:
                shape.note_reasoning_tokens(tokens)
            # The host's own word for *why* it stopped (8.0.1). Until then
            # only ``status`` was kept, so the one measurement that would name
            # the Codex backend's real reason (`max_output_tokens`) survived
            # four reproductions and arrived nowhere.
            details = response.get("incomplete_details")
            if isinstance(details, Mapping):
                shape.note_incomplete_reason(details.get("reason"))
            status = response.get("status")
            shape.note_finish(status if isinstance(status, str) else kind)
        else:
            shape.note_finish(kind)


def _part_texts(parts: Any) -> list[str]:
    if not isinstance(parts, list):
        return []
    return [
        part.get("text") if isinstance(part.get("text"), str) else ""
        for part in parts
        if isinstance(part, Mapping)
    ]


def _note_function_call(shape: ResponseShape, item: Mapping[str, Any]) -> None:
    """Measure one finished ``function_call`` item, storing none of it.

    ``response.output_item.done`` is the frame that carries the call's complete
    ``arguments`` string -- the same value the converter assembles for the
    client -- so the measurement is taken here rather than from the deltas.
    A call whose item carries no argument string at all is not measured: there
    is nothing to count, and "not measured" is not "zero characters".
    """
    name = item.get("name")
    arguments = item.get("arguments")
    if not isinstance(arguments, str):
        return
    shape.note_tool_call(name if isinstance(name, str) else "", arguments)


def _note_reasoning_item(shape: ResponseShape, item: Mapping[str, Any]) -> None:
    """Count one finished reasoning item's summary parts, and whether it was
    nothing but encrypted content."""
    summary = _part_texts(item.get("summary"))
    content = _part_texts(item.get("content"))
    with_text = sum(1 for text in summary if text)
    shape.count_reasoning("summary_parts", len(summary))
    shape.count_reasoning("summary_parts_with_text", with_text)
    encrypted = item.get("encrypted_content")
    if isinstance(encrypted, str) and encrypted and not with_text and not any(content):
        shape.count_reasoning("encrypted_only_items")
