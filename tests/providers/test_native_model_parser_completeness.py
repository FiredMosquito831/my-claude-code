"""PR-D2 tests: native provider /models parser completeness (EC-1 safe)."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from google.auth.credentials import Credentials

from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ModelListingProvenance,
    canonical_model_info,
    model_info_document,
)
from my_claude_code.config.provider_catalog import (
    CLOUDFLARE_AI_REST_ROOT,
    GEMINI_DEFAULT_BASE,
    VERTEX_DEFAULT_BASE,
)
from my_claude_code.core.reasoning import ReasoningEffort
from my_claude_code.providers.antigravity_oauth import listing as ag_listing
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.cloudflare import CloudflareProvider
from my_claude_code.providers.gemini import GeminiProvider
from my_claude_code.providers.model_listing import (
    declared_from_row,
    extract_openai_model_infos,
    extract_row_extras,
    row_extras_from_published_row,
)
from my_claude_code.providers.openrouter_gateway import (
    OpenRouterGatewayProvider,
    openrouter_gateway_profile,
)
from my_claude_code.providers.vertex.auth import GoogleAccessTokenProvider
from my_claude_code.providers.vertex.client import VertexProvider
from my_claude_code.providers.vertex.models import extract_vertex_model_info_page
from tests.providers.support import passthrough_rate_limiter


def test_opencode_limit_nested_capabilities_and_extras() -> None:
    row = {
        "id": "gemini-3.8-flash",
        "limit": {"context": 1048576, "output": 65536},
        "capabilities": {
            "tools": {"supported": True},
            "reasoning": {"supported": True, "effort": ["low", "medium", "high"]},
            "structured_output": True,
        },
        "family": "gemini-flash",
        "open_weights": False,
        "recommended_api": "interactions",
        "release_date": "2026-09-02",
        "last_updated": "2026-09-03",
        "status": "beta",
    }
    (info,) = extract_openai_model_infos({"data": [row]}, provider_name="OPENCODE")
    assert info.context_length == 1048576
    assert info.max_output_tokens == 65536
    assert info.supports_thinking is True
    assert info.declared is not None
    assert info.declared.tool_calls is True
    assert info.declared.reasoning is True
    assert info.declared.published_at == "2026-09-02"

    extras = row_extras_from_published_row(info.published_row)
    assert extras["supports_structured_output"] is True
    assert extras["reasoning_efforts"] == ("low", "medium", "high")
    assert extras["family"] == "gemini-flash"
    assert extras["open_weights"] is False
    assert extras["recommended_api"] == "interactions"
    assert extras["last_updated"] == "2026-09-03"
    assert extras["status"] == "beta"


def test_zero_bool_negative_limits_are_skipped() -> None:
    for bad in (0, -100, False, True):
        declared = declared_from_row(
            {"id": "x", "limit": {"context": bad, "output": bad}}
        )
        assert declared is None
        declared_tok = declared_from_row({"id": "x", "input_token_limit": bad})
        assert declared_tok is None


def test_pricing_per_million_never_multiplied_by_1e6() -> None:
    refuseles_row = {
        "id": "glm-5.3-flash-abliterated",
        "pricing": {
            "currency": "USD",
            "input_per_m": 0.12,
            "cached_input_per_m": 0.025,
            "output_per_m": 0.5,
        },
        "reasoning_efforts": ["low", "medium", "high", "xhigh", "max"],
        "reasoning_default": "low",
    }
    (ref_info,) = extract_openai_model_infos(
        {"data": [refuseles_row]}, provider_name="REFUSELES"
    )
    assert ref_info.input_price == 0.12
    assert ref_info.output_price == 0.5
    ref_extras = extract_row_extras(refuseles_row)
    assert ref_extras["cached_input_price"] == 0.025
    assert ref_extras["reasoning_efforts"] == ("low", "medium", "high", "xhigh", "max")
    assert ref_extras["reasoning_default"] == "low"

    inferhub_row = {
        "id": "cc/claude-opus-5-6",
        "input_token_limit": 1000000,
        "max_output_tokens": 128000,
        "supports_cache": True,
        "modality": "text,image",
        "output_modality": "image",
        "reasoning_levels": ["low", "high", "max"],
        "pricing": {"official_in": 4, "official_out": 20},
    }
    (ih_info,) = extract_openai_model_infos(
        {"data": [inferhub_row]}, provider_name="INFERHUB"
    )
    assert ih_info.context_length == 1000000
    assert ih_info.max_output_tokens == 128000
    assert ih_info.input_price == 4.0
    assert ih_info.output_price == 20.0
    assert ih_info.declared is not None
    assert ih_info.declared.modalities == DeclaredModalities(
        inputs=("image", "text"), outputs=("image",)
    )
    ih_extras = extract_row_extras(inferhub_row)
    assert ih_extras["supports_cache"] is True
    assert ih_extras["modality"] == ("image", "text")
    assert ih_extras["output_modality"] == ("image",)
    assert ih_extras["reasoning_efforts"] == ("low", "high", "max")

    hyper_row = {
        "id": "minimax-m3",
        "pricing": {"input": 0.33, "output": 1.31, "cache_hit": 0.064239},
        "reasoning": {
            "effort_levels": [{"value": "low"}, {"value": "medium"}, {"value": "high"}],
            "default_effort_level": "medium",
        },
    }
    hyper_extras = extract_row_extras(hyper_row)
    assert hyper_extras["cached_input_price"] == 0.064239
    assert hyper_extras["reasoning_efforts"] == ("low", "medium", "high")
    assert hyper_extras["reasoning_default"] == "medium"


def test_mistral_deepseek_kimi_nim_extras_and_top_level_bools() -> None:
    mistral_row = {
        "id": "voxtral-mini-tts-2603",
        "deprecation": "2027-02-28T12:00:00Z",
        "deprecation_replacement_model": "voxtral-mini-tts-3",
        "max_images": 8,
        "released_at": "2026-03-16",
        "default_model_temperature": 0.3,
        "reasoning_efforts": ["none", "high"],
        "aliases": ["voxtral-tts-latest"],
        "audio_speech_capabilities": {
            "modes": ["offline"],
            "response_formats": ["mp3", "wav"],
        },
        "audio_transcription_capabilities": {
            "modes": ["realtime"],
            "diarization": True,
        },
    }
    (m_info,) = extract_openai_model_infos(
        {"data": [mistral_row]}, provider_name="MISTRAL"
    )
    assert m_info.declared is not None
    assert m_info.declared.retires_at == "2027-02-28T12:00:00Z"
    assert m_info.declared.published_at == "2026-03-16"
    m_extras = extract_row_extras(mistral_row)
    assert m_extras["replacement_model_id"] == "voxtral-mini-tts-3"
    assert m_extras["max_images"] == 8
    assert m_extras["default_model_temperature"] == 0.3
    assert m_extras["aliases"] == ("voxtral-tts-latest",)
    assert m_extras["audio_speech_capabilities"]["response_formats"] == ["mp3", "wav"]
    assert m_extras["audio_transcription_capabilities"]["diarization"] is True

    deepseek_row = {
        "id": "deepseek-v4-pro",
        "effort": {"supported_levels": ["low", "high", "max"], "default_level": "high"},
        "api_capabilities": {"anthropic_messages": {"tool_update": "leading-only"}},
    }
    ds_extras = extract_row_extras(deepseek_row)
    assert ds_extras["effort_supported_levels"] == ("low", "high", "max")
    assert ds_extras["effort_default_level"] == "high"
    assert ds_extras["api_capabilities"] == {
        "anthropic_messages": {"tool_update": "leading-only"}
    }

    kimi_row = {
        "id": "k3.2-flash",
        "limit": {"context": 1048576},
        "supports_image_in": True,
        "supports_video_in": True,
        "think_efforts": {
            "support": True,
            "valid_efforts": ["low", "high", "max"],
            "default_effort": "high",
        },
        "reasoning": {
            "type": "only",
            "effort": {"valid": ["low", "high", "max"], "default": "high"},
        },
    }
    (k_info,) = extract_openai_model_infos(
        {"data": [kimi_row]}, provider_name="KIMI_CODING"
    )
    assert k_info.context_length == 1048576
    assert k_info.supports_vision is True
    assert k_info.supports_thinking is True
    k_extras = extract_row_extras(kimi_row)
    assert k_extras["supports_video_in"] is True
    assert k_extras["think_efforts"]["default_effort"] == "high"
    assert k_extras["reasoning_type"] == "only"

    nim_row = {
        "id": "moonshotai/kimi-k3.1-pro",
        "supports_thinking": True,
        "supports_tools": True,
        "supports_structured_output": True,
    }
    (n_info,) = extract_openai_model_infos({"data": [nim_row]}, provider_name="NIM")
    assert n_info.supports_thinking is True
    assert n_info.declared is not None and n_info.declared.tool_calls is True
    assert extract_row_extras(nim_row)["supports_structured_output"] is True


def test_list_and_summary_modalities_win_over_singular_fallback() -> None:
    row = {
        "id": "or-model",
        "architecture": {"modality": "text+image->text"},
        "modality": "audio",
        "output_modality": "video",
    }
    declared = declared_from_row(row)
    assert declared is not None
    assert declared.modalities == DeclaredModalities(
        inputs=("image", "text"), outputs=("text",)
    )

    # Extras stay strictly outside canonical_model_info and model_info_document.
    (info,) = extract_openai_model_infos({"data": [row]}, provider_name="TEST")
    assert "modality" not in model_info_document(info)
    assert "supports_structured_output" not in canonical_model_info(info)


@pytest.mark.asyncio
async def test_gemini_native_pagination_loop_guard_and_tristate_thinking() -> None:
    calls: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        token = request.url.params.get("pageToken")
        if token is None:
            return httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/gemini-think-yes", "thinking": True},
                        {"name": "models/gemini-think-no", "thinking": False},
                    ],
                    "nextPageToken": "p2",
                },
            )
        if token == "p2":
            return httpx.Response(
                200,
                json={
                    "models": [{"name": "models/gemini-think-absent"}],
                    # Repeated token must stop cleanly without infinite looping.
                    "nextPageToken": "p2",
                },
            )
        return httpx.Response(404)

    provider = GeminiProvider(
        ProviderConfig(
            api_key="test_gemini_key",
            base_url=GEMINI_DEFAULT_BASE,
            rate_limit=10,
            rate_window=60,
        ),
        rate_limiter=passthrough_rate_limiter(),
    )
    provider._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    provider._client.models.list = AsyncMock(
        return_value=SimpleNamespace(
            data=[
                SimpleNamespace(
                    id="gemini-think-yes", object="model", owned_by="google"
                )
            ]
        )
    )

    infos = {info.model_id: info for info in await provider.list_model_infos()}
    assert len(calls) == 2
    assert calls[0] == {"pageSize": "100"}
    assert calls[1] == {"pageSize": "100", "pageToken": "p2"}
    assert set(infos) == {
        "gemini-think-yes",
        "gemini-think-no",
        "gemini-think-absent",
    }
    assert infos["gemini-think-yes"].supports_thinking is True
    assert infos["gemini-think-no"].supports_thinking is False
    assert infos["gemini-think-absent"].supports_thinking is None
    assert (
        json.loads(infos["gemini-think-yes"].published_row or "{}")["thinking"] is True
    )


@pytest.mark.asyncio
async def test_cloudflare_uses_openrouter_extractor_preserving_reasoning() -> None:
    provider = CloudflareProvider(
        ProviderConfig(
            api_key="test-cloudflare-token",
            base_url=CLOUDFLARE_AI_REST_ROOT,
            rate_limit=10,
            rate_window=60,
        ),
        account_id="acct-1",
        rate_limiter=passthrough_rate_limiter(),
    )
    response = httpx.Response(
        200,
        json={
            "object": "list",
            "data": [
                {
                    "id": "@cf/test/reasoning-model",
                    "context_length": 32768,
                    "top_provider": {
                        "context_length": 131072,
                        "max_completion_tokens": 16384,
                    },
                    "supported_parameters": ["reasoning", "tools", "temperature"],
                    "default_parameters": {"temperature": 0.6, "top_p": 0.95},
                    "reasoning": {
                        "mandatory": True,
                        "default_enabled": True,
                        "supports_max_tokens": False,
                        "supported_efforts": ["low", "high"],
                    },
                }
            ],
        },
        request=httpx.Request("GET", provider._model_search_url),
    )
    with patch.object(
        provider._model_list_client,
        "get",
        new_callable=AsyncMock,
        return_value=response,
    ):
        (info,) = await provider.list_model_infos()

    assert info.context_length == 131072
    assert info.max_output_tokens == 16384
    assert info.default_parameters == (("temperature", 0.6), ("top_p", 0.95))
    assert info.reasoning_capability is not None
    assert info.reasoning_capability.mandatory is True
    assert info.reasoning_capability.default_enabled is True
    assert info.reasoning_capability.supports_budget_control is False
    assert info.reasoning_capability.supported_efforts == frozenset(
        {ReasoningEffort.LOW, ReasoningEffort.HIGH}
    )


class _StatusError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["nous_portal", "kilo"])
@pytest.mark.parametrize("fallback_status", [400, 422])
async def test_openrouter_gateway_requests_all_modalities_with_400_422_fallback(
    provider_id: str, fallback_status: int
) -> None:
    provider = OpenRouterGatewayProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            rate_limit=10,
            rate_window=60,
        ),
        profile=openrouter_gateway_profile(provider_id.upper()),
        rate_limiter=passthrough_rate_limiter(),
        provider_id=provider_id,
    )
    calls: list[dict[str, object]] = []
    expected_payload = SimpleNamespace(data=[SimpleNamespace(id="m/test")])

    async def fake_list(**kwargs: object):
        calls.append(dict(kwargs))
        if "extra_query" in kwargs:
            raise _StatusError(fallback_status)
        return expected_payload

    provider._client.models.list = AsyncMock(side_effect=fake_list)
    payload = await provider._list_models_payload()
    assert payload is expected_payload
    assert calls == [{"extra_query": {"output_modalities": "all"}}, {}]


@pytest.mark.asyncio
async def test_openrouter_gateway_reraises_non_400_422_errors() -> None:
    provider = OpenRouterGatewayProvider(
        ProviderConfig(
            api_key="test-key",
            base_url="https://example.test/v1",
            rate_limit=10,
            rate_window=60,
        ),
        profile=openrouter_gateway_profile("NOUS_PORTAL"),
        rate_limiter=passthrough_rate_limiter(),
        provider_id="nous_portal",
    )
    provider._client.models.list = AsyncMock(side_effect=_StatusError(401))
    with pytest.raises(_StatusError):
        await provider._list_models_payload()


@pytest.mark.asyncio
async def test_vertex_preserves_publisher_model_row_metadata() -> None:
    page = {
        "publisherModels": [
            {
                "name": "publishers/google/models/gemini-3.5-flash",
                "displayName": "Gemini 3.5 Flash",
                "description": "Fast multimodal model",
                "inputTokenLimit": 1048576,
                "supportedGenerationMethods": ["generateContent"],
            }
        ]
    }
    infos, token = extract_vertex_model_info_page(page)
    assert token is None
    (info,) = infos
    assert info.model_id == "google/gemini-3.5-flash"
    assert info.published_row is not None
    parsed = json.loads(info.published_row)
    assert parsed["displayName"] == "Gemini 3.5 Flash"
    assert info.declared is not None
    assert info.declared.description == "Fast multimodal model"
    assert info.declared.endpoints == ("generatecontent",)

    class _StaticCredentials(Credentials):
        def __init__(self) -> None:
            super().__init__()
            self.token = "access-token"

        @property
        def expired(self) -> bool:
            return False

        def refresh(self, request: object) -> None:
            del request

    token_provider = GoogleAccessTokenProvider(_StaticCredentials)
    with (
        patch("my_claude_code.providers.openai_chat.provider.AsyncOpenAI"),
        patch("httpx.AsyncClient"),
    ):
        provider = VertexProvider(
            ProviderConfig(
                api_key="",
                base_url=VERTEX_DEFAULT_BASE,
                rate_limit=10,
                rate_window=60,
            ),
            project_id="proj",
            location="global",
            rate_limiter=passthrough_rate_limiter(),
            access_token_provider=token_provider,
        )
    response = httpx.Response(
        200,
        json=page,
        request=httpx.Request("GET", provider._models_url),
    )
    with patch.object(
        provider._model_list_client,
        "get",
        new_callable=AsyncMock,
        return_value=response,
    ):
        (live_info,) = await provider.list_model_infos()
    assert live_info.published_row is not None
    assert json.loads(live_info.published_row)["displayName"] == "Gemini 3.5 Flash"


def test_antigravity_forwards_upgrade_model_and_display_name() -> None:
    parse = ag_listing.parse_available_models(
        {
            "models": {
                "gemini-3.8-flash": {
                    "displayName": "Gemini 3.8 Flash",
                    "maxOutputTokens": 65536,
                    "recommendedUpgradeModel": "gemini-3.9-flash",
                }
            }
        }
    )
    (info,) = ag_listing.model_infos(parse)
    assert info.model_id == "gemini-3.8-flash"
    assert info.max_output_tokens == 65536
    assert info.listing is not None
    assert info.listing.provenance is ModelListingProvenance.GATEWAY
    assert info.listing.detail == "Gemini 3.8 Flash"
    assert info.listing.replacement_model_id == "gemini-3.9-flash"
    extras = row_extras_from_published_row(info.published_row)
    assert extras["display_name"] == "Gemini 3.8 Flash"
    assert extras["replacement_model_id"] == "gemini-3.9-flash"
