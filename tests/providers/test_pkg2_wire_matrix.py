"""End-to-end wire payload matrix for PKG-2 (R-01, N-A2, R-02, N-A1, N-A3, F-RF1)."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.api.model_admin import (
    _sourced,
    with_litellm_metadata,
    with_openrouter_live,
)
from my_claude_code.application.litellm_model_map import (
    LITELLM_SOURCE,
)
from my_claude_code.application.openrouter_live import LIVE_MATCH_EXACT, LiveModel
from my_claude_code.application.reasoning import resolve_reasoning_policy
from my_claude_code.application.reasoning_gating import adapt_reasoning_policy
from my_claude_code.config.provider_registry import (
    get_provider_registry,
    reset_provider_registry,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.model_ids import ResolutionTier
from my_claude_code.core.reasoning import (
    ReasoningAdaptationKind,
    ReasoningEffort,
    ReasoningPolicy,
)
from my_claude_code.core.wire_capture import set_reasoning_suppressed
from my_claude_code.providers.anthropic_messages.request import (
    build_anthropic_messages_body,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.chatgpt_oauth.conversion import (
    build_chatgpt_oauth_request_body,
)
from my_claude_code.providers.cloudflare import CloudflareProvider
from my_claude_code.providers.model_listing import extract_openai_model_infos
from my_claude_code.providers.openai_chat.learned_dialect import (
    profile_with_learned_dialect,
)
from my_claude_code.providers.openai_chat.profiles import GENERIC_OPENAI_PROFILE
from my_claude_code.providers.openai_chat.provider import OpenAIChatProvider
from my_claude_code.providers.openai_chat.request_policy import (
    build_openai_chat_request_body,
)
from my_claude_code.providers.openai_responses.conversion import (
    build_responses_passthrough_body,
    build_responses_request_body,
)
from my_claude_code.providers.runtime import litellm_prices, models_dev
from my_claude_code.providers.runtime.model_cache import ProviderModelCache
from tests.providers.support import passthrough_rate_limiter


def _req(
    model: str = "vendor/reasoning-x", effort: str | None = "high"
) -> MessagesRequest:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": "hi"}],
    }
    if effort is not None:
        payload["output_config"] = {"effort": effort}
    return MessagesRequest.model_validate(payload)


def _write_fixture_cache(md_path: Path) -> None:
    models_dev.write_models_dev_cache(
        {
            "fixture-gw": {
                "api": "https://shared.example/v1",
                "models": {
                    "vendor/reasoning-x": {
                        "reasoning": False,
                        "limit": {"context": 32000, "output": 4096},
                        "modalities": {"input": ["text"], "output": ["text"]},
                        "provider": {"npm": "@ai-sdk/openai"},
                    },
                    "vendor/empty-opts": {
                        "reasoning": True,
                        "reasoning_options": [],
                        "limit": {"context": 32000, "output": 4096},
                    },
                },
            },
            "openrouter": {
                "api": "https://openrouter.ai/api/v1",
                "models": {
                    "vendor/reasoning-x": {
                        "reasoning": True,
                        "reasoning_options": [
                            {
                                "type": "effort",
                                "values": ["low", "medium", "high", "xhigh", "max"],
                            }
                        ],
                        "limit": {"context": 200000, "output": 64000},
                    },
                    "vendor/empty-opts": {
                        "reasoning": True,
                        "reasoning_options": [
                            {"type": "effort", "values": ["low", "medium", "high"]}
                        ],
                        "limit": {"context": 200000, "output": 64000},
                    },
                    "vendor/or-only": {
                        "reasoning": True,
                        "limit": {"context": 128000, "output": 32000},
                    },
                },
            },
            "vote-a": {
                "api": "https://vote-a.example/v1",
                "models": {
                    "vendor/consensus-model": {
                        "reasoning": True,
                        "limit": {"context": 100000, "output": 16384},
                    }
                },
            },
            "vote-b": {
                "api": "https://vote-b.example/v1",
                "models": {
                    "vendor/consensus-model": {
                        "reasoning": True,
                        "limit": {"context": 100000, "output": 16384},
                    }
                },
            },
            "vote-c": {
                "api": "https://vote-c.example/v1",
                "models": {
                    "vendor/consensus-model": {
                        "reasoning": True,
                        "limit": {"context": 100000, "output": 16384},
                    }
                },
            },
            "opencode": {
                "api": "https://opencode.ai/inference/v1",
                "models": {"zen-only": {"reasoning": True}},
            },
            "opencode-go": {
                "api": "https://opencode.ai/inference/v1",
                "models": {"go-only": {"reasoning": True}},
            },
        },
        path=md_path,
    )


@pytest.mark.parametrize("stream", [False, True])
def test_wire_matrix_chat_and_responses_doors_for_custom_diff_port_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stream: bool
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    reset_provider_registry()
    md_path = tmp_path / ".mcc" / "cache" / "models-dev.json"
    _write_fixture_cache(md_path)
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)

    reg = get_provider_registry()
    entry = reg.add(
        display_name="Diff Port Path",
        base_url="https://shared.example:9443/other/v1",
        api_keys=("sk-fake-1",),
    )

    # Case 1 & 2: wrong-port/path custom enriches from OpenRouter (tier 5), never suppressed.
    req = _req("vendor/reasoning-x", effort="high")
    forced_max = resolve_reasoning_policy(req, ReasoningPreference.MAX)
    cap1, tiers1 = models_dev.model_reasoning_capability_tiered(
        entry.provider_id, "vendor/reasoning-x", path=md_path
    )
    assert cap1 is not None and cap1.can_reason is True
    assert tiers1["can_reason"] is ResolutionTier.OPENROUTER_EXACT

    gated_generic, adapt_generic = adapt_reasoning_policy(
        forced_max,
        cap1,
        dialect=GENERIC_OPENAI_PROFILE.reasoning.dialect,
        max_tokens=req.max_tokens,
    )
    chat_body = build_openai_chat_request_body(
        req,
        reasoning=gated_generic,
        policy=GENERIC_OPENAI_PROFILE.request_policy,
        postprocessors=GENERIC_OPENAI_PROFILE.request_postprocessors,
        provider_id=entry.provider_id,
    )
    chat_body["stream"] = stream
    assert chat_body["reasoning_effort"] == "high"
    assert adapt_generic.kind is ReasoningAdaptationKind.CLAMPED

    # Wider configured reasoning_effort_enum preserves xhigh and max verbatim on final wire!
    wider_profile = profile_with_learned_dialect(
        GENERIC_OPENAI_PROFILE, ("low", "medium", "high", "xhigh", "max")
    )
    for target_effort, pref in (
        ("xhigh", ReasoningPreference.XHIGH),
        ("max", ReasoningPreference.MAX),
    ):
        pol = resolve_reasoning_policy(req, pref)
        gated_w, adapt_w = adapt_reasoning_policy(
            pol,
            cap1,
            dialect=wider_profile.reasoning.dialect,
            max_tokens=req.max_tokens,
        )
        wire_w = build_openai_chat_request_body(
            req,
            reasoning=gated_w,
            policy=wider_profile.request_policy,
            postprocessors=wider_profile.request_postprocessors,
            provider_id=entry.provider_id,
        )
        assert wire_w["reasoning_effort"] == target_effort
        assert adapt_w.kind is ReasoningAdaptationKind.UNCHANGED

    # Responses door (stream and non-stream shapes) sends high, never drops to medium.
    resp_body = build_responses_request_body(
        req, reasoning=gated_generic, stream=stream
    )
    assert resp_body["reasoning"] == {"effort": "high", "summary": "auto"}

    # Absent-in-wrong-bucket still enriches via OpenRouter AND cross-provider consensus.
    out_or, tier_or = models_dev.model_output_limit_tiered(
        entry.provider_id, "vendor/or-only", path=md_path
    )
    assert out_or == 32000 and tier_or is ResolutionTier.OPENROUTER_EXACT
    out_vote, tier_vote = models_dev.model_output_limit_tiered(
        entry.provider_id, "vendor/consensus-model", path=md_path
    )
    assert out_vote == 16384 and tier_vote is ResolutionTier.CROSS_PROVIDER_EXACT

    # IV.24: shared opencode host stays isolated / None without explicit binding.
    oc_entry = reg.add(
        display_name="Shared OpenCode",
        base_url="https://opencode.ai/inference/v1",
        api_keys=("sk-fake-2",),
    )
    cache = models_dev.read_models_dev_cache(md_path)
    assert cache is not None
    assert models_dev.models_dev_bucket_id(cache.index, oc_entry.provider_id) is None


@pytest.mark.asyncio
async def test_wire_matrix_mock_transport_chat_and_cloudflare_and_oauth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    reset_provider_registry()
    md_path = tmp_path / ".mcc" / "cache" / "models-dev.json"
    _write_fixture_cache(md_path)
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)

    # 1. MockTransport verifies final outgoing HTTP wire JSON for Chat Completions (non-stream).
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            captured_bodies.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": "vendor/conflict",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        provider = OpenAIChatProvider(
            ProviderConfig(
                api_key="sk-fake-key",
                base_url="https://shared.example:9443/other/v1",
                rate_limit=100,
                rate_window=60,
            ),
            profile=GENERIC_OPENAI_PROFILE,
            rate_limiter=passthrough_rate_limiter(),
        )
        try:
            # R-02 contradictory native row must NOT suppress reasoning on outgoing wire.
            infos = extract_openai_model_infos(
                {
                    "data": [
                        {
                            "id": "vendor/conflict",
                            "supports_thinking": False,
                            "supported_parameters": ["reasoning_effort"],
                        }
                    ]
                },
                provider_name="CUSTOM",
            )
            mcache = ProviderModelCache({"custom_a"})
            mcache.cache_model_infos("custom_a", infos)
            cap = models_dev.resolve_model_reasoning_capability(
                "custom_a",
                "vendor/conflict",
                mcache.cached_model_reasoning_capability("custom_a", "vendor/conflict"),
                path=md_path,
            )
            req = _req("vendor/conflict", effort="high")
            gated, _ = adapt_reasoning_policy(
                resolve_reasoning_policy(req, ReasoningPreference.MAX),
                cap,
                dialect=GENERIC_OPENAI_PROFILE.reasoning.dialect,
                max_tokens=req.max_tokens,
            )
            body = provider._build_request_body(req, reasoning=gated)
            body["stream"] = False
            await http_client.post(
                "https://shared.example:9443/other/v1/chat/completions", json=body
            )
        finally:
            await provider.cleanup()

    assert len(captured_bodies) == 1
    assert captured_bodies[0]["reasoning_effort"] == "high"

    # 2. Cloudflare MockTransport listing: absent supported_parameters stays unknown / true.
    def cf_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "data": [
                    {"id": "@cf/bare"},
                    {"id": "@cf/flag", "supports_thinking": True},
                ]
            },
        )

    cf_provider = CloudflareProvider(
        ProviderConfig(
            api_key="cf-fake-key",
            base_url="https://api.cloudflare.com/client/v4",
            rate_limit=100,
            rate_window=60,
        ),
        account_id="acct-1",
        rate_limiter=passthrough_rate_limiter(),
    )
    await cf_provider._model_list_client.aclose()
    cf_provider._model_list_client = httpx.AsyncClient(
        transport=httpx.MockTransport(cf_handler)
    )
    try:
        cf_infos = {
            info.model_id: info for info in await cf_provider.list_model_infos()
        }
    finally:
        await cf_provider.cleanup()
    assert cf_infos["@cf/bare"].supports_thinking is None
    assert cf_infos["@cf/flag"].supports_thinking is True

    # 3. Native Messages & Responses & ChatGPT OAuth doors respect F-RF1 suppression cleanly.
    bare_req = _req("claude-opus-4-6", effort=None)
    set_reasoning_suppressed(True)
    try:
        native_sup = build_anthropic_messages_body(
            bare_req, reasoning=ReasoningPolicy.provider_default()
        )
        resp_sup = build_responses_request_body(
            bare_req, reasoning=ReasoningPolicy.provider_default()
        )
        resp_pass_sup = build_responses_passthrough_body(
            bare_req.model_copy(
                update={
                    "responses_envelope": {
                        "input": [{"role": "user", "content": "hi"}],
                        "reasoning": {"effort": "medium", "summary": "auto"},
                    }
                }
            ),
            reasoning=ReasoningPolicy.provider_default(),
        )
        oauth_sup = build_chatgpt_oauth_request_body(
            bare_req, reasoning=ReasoningPolicy.provider_default()
        )
    finally:
        set_reasoning_suppressed(False)
    assert "thinking" not in native_sup
    assert "reasoning" not in resp_sup
    assert "reasoning" not in resp_pass_sup
    assert "reasoning" not in oauth_sup

    # Unrestricted historical DEFAULT stays medium on Responses/OAuth and ON stays high.
    assert build_responses_request_body(
        bare_req, reasoning=ReasoningPolicy.provider_default()
    )["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert build_chatgpt_oauth_request_body(
        bare_req, reasoning=ReasoningPolicy.on(effort=ReasoningEffort.HIGH)
    )["reasoning"] == {"effort": "high", "summary": "auto"}

    # 4. N-A3: LiteLLM False does not clobber tier-5 OPENROUTER_EXACT True or lock out live.
    lite = litellm_prices.litellm_model_facts(
        {"vendor/m": {"litellm_provider": "vendor", "supports_reasoning": False}},
        "vendor",
        "m",
    )
    assert lite is not None
    after_lite = with_litellm_metadata(
        {
            "reasoning": {
                "can_reason": _sourced(
                    True, "models_dev", ResolutionTier.OPENROUTER_EXACT
                )
            }
        },
        lite,
    )
    after_live = with_openrouter_live(
        after_lite,
        LiveModel(
            slugs=("vendor/m",),
            match=LIVE_MATCH_EXACT,
            own_list=False,
            can_reason=True,
        ),
    )
    assert after_lite["reasoning"]["can_reason"]["value"] is True
    assert after_lite["reasoning"]["can_reason"]["tier"] == int(
        ResolutionTier.OPENROUTER_EXACT
    )
    assert after_live["reasoning"]["can_reason"]["source"] == "openrouter_live"
    assert (
        after_live["reasoning"]["can_reason"]["also_stated"]["source"] == LITELLM_SOURCE
    )
