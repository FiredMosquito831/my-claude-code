"""The shared OpenAI-chat provider owns explicit request preflight."""

from collections.abc import AsyncIterator
from typing import Any

import pytest

from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from my_claude_code.providers.base import BaseProvider, ProviderConfig
from my_claude_code.providers.openai_chat import (
    GENERIC_OPENAI_PROFILE,
    OpenAIChatProvider,
    ResolvedAffinity,
)


class RecordingOpenAIProvider(OpenAIChatProvider):
    def __init__(self) -> None:
        self.build_calls: list[tuple[MessagesRequest, ReasoningPolicy]] = []
        # 7.109.0: preflight asks the profile whether the host is a price
        # marketplace; the generic profile declares none.
        self._profile = GENERIC_OPENAI_PROFILE

    def _build_request_body(
        self,
        request: MessagesRequest,
        *,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
        wire_notes: dict[str, Any] | None = None,
        affinity: ResolvedAffinity | None = None,
    ) -> dict:
        # ``wire_notes`` is part of the hook's contract since 8.19.0; this
        # double records nothing and only counts the calls.
        del wire_notes, affinity
        self.build_calls.append((request, reasoning))
        return {}


class ProviderWithoutPreflight(BaseProvider):
    async def cleanup(self) -> None:
        return None

    async def list_model_ids(self) -> frozenset[str]:
        return frozenset()

    async def stream_response(
        self,
        request: MessagesRequest,
        input_tokens: int = 0,
        *,
        request_id: str | None = None,
        reasoning: ReasoningPolicy = DEFAULT_REASONING_POLICY,
    ) -> AsyncIterator[str]:
        if False:
            yield ""


def test_provider_base_requires_an_explicit_preflight_implementation() -> None:
    with pytest.raises(TypeError, match="preflight_stream"):
        ProviderWithoutPreflight(
            ProviderConfig(api_key="test", base_url="https://test.invalid")
        )


def test_openai_provider_owns_preflight() -> None:
    assert OpenAIChatProvider.preflight_stream is not BaseProvider.preflight_stream


def test_provider_preflight_calls_builder_and_preserves_policy() -> None:
    provider = RecordingOpenAIProvider()
    request = MessagesRequest(
        model="test-model",
        messages=[Message(role="user", content="hello")],
    )

    provider.preflight_stream(request, reasoning=ReasoningPolicy.off())

    assert provider.build_calls == [(request, ReasoningPolicy.off())]
