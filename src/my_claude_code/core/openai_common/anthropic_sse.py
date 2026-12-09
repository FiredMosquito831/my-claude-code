"""Anthropic SSE parsing shared by the OpenAI-compatible stream adapters.

Both OpenAI ingress surfaces receive the same thing from the provider path --
an Anthropic SSE byte stream -- and have to turn it into discrete events
before they can translate anything. That reader is protocol-neutral, so it
lives here rather than inside either adapter.
"""

import json
import sys
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from typing import Any

from my_claude_code.core.sse_buffer import SseFrameScanner
from my_claude_code.core.trace import close_stream_input


@dataclass(slots=True)
class AnthropicSseEvent:
    event: str
    data: dict[str, Any]


async def iter_sse_events(
    chunks: AsyncIterable[Any],
) -> AsyncIterator[AnthropicSseEvent]:
    scanner = SseFrameScanner()
    iterator = aiter(chunks)
    try:
        async for chunk in iterator:
            if isinstance(chunk, bytes):
                text = chunk.decode("utf-8", errors="replace")
            else:
                text = str(chunk)

            for raw in scanner.feed(text):
                event = parse_sse_event(raw)
                if event is not None:
                    yield event

        remainder = scanner.pending
        if remainder.strip():
            event = parse_sse_event(remainder)
            if event is not None:
                yield event
    finally:
        await close_stream_input(
            iterator,
            owner="openai_common.anthropic_sse",
            source="core",
            preserved_error=sys.exception(),
        )


def parse_sse_event(raw: str) -> AnthropicSseEvent | None:
    event_type = ""
    data_parts: list[str] = []
    for line in raw.splitlines():
        stripped = line.rstrip("\r")
        if stripped.startswith("event:"):
            event_type = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("data:"):
            data_parts.append(stripped.split(":", 1)[1].strip())
    if not event_type and not data_parts:
        return None
    data_text = "\n".join(data_parts)
    if data_text == "[DONE]":
        return None
    try:
        parsed = json.loads(data_text) if data_text else {}
    except json.JSONDecodeError:
        parsed = {"raw": data_text}
    if not isinstance(parsed, dict):
        parsed = {"value": parsed}
    return AnthropicSseEvent(event=event_type, data=parsed)
