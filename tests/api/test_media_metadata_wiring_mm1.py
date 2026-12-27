"""MM-1 tests: media metadata wiring parity, OpenRouter voices, chat-param filter."""

import ast
import dataclasses
import inspect
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_mcp_media_routes, media_routes
from my_claude_code.api.admin_media_routes import ref_request_schemas
from my_claude_code.api.ports import ApiServices
from my_claude_code.application.litellm_model_map import LiteLLMCatalogue
from my_claude_code.application.media.capabilities import (
    SOURCE_MODELS_DEV,
    SOURCE_OPENROUTER_LIVE,
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.request import MediaRail
from my_claude_code.application.media.schemas import MediaSchemaInputs, schema_inputs
from my_claude_code.application.model_metadata import DeclaredModalities
from my_claude_code.application.openrouter_live import (
    LIVE_MATCH_BARE,
    LIVE_MATCH_EXACT,
    LiveCatalogue,
    LiveModel,
)
from my_claude_code.config.media_request_fields import EMPTY_STATEMENTS
from my_claude_code.config.media_surfaces import (
    GEMINI_TTS_VOICES,
    OPENAI_TTS_VOICES,
    speech_surface,
    video_surfaces,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.settings import Settings
from my_claude_code.providers.runtime.litellm_prices import (
    litellm_cache_path,
    reset_litellm_model_map_cache,
    write_litellm_cache,
)
from my_claude_code.providers.runtime.models_dev import (
    models_dev_cache_path,
    models_dev_entry_lookup,
    reset_models_dev_payload_cache,
    write_models_dev_cache,
)
from my_claude_code.providers.runtime.openrouter_catalogue import (
    build_live_index,
    live_model_from_row,
    match_live_model,
    openrouter_live_cache_path,
    reset_openrouter_live_cache,
    write_openrouter_live_cache,
)
from tests.api.support import create_test_app

TOKEN = "proxy-" + "m" * 24


def _reset_caches() -> None:
    reset_openrouter_live_cache()
    reset_litellm_model_map_cache()
    reset_models_dev_payload_cache()


def _base_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **extra: str
) -> Settings:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _reset_caches()
    base = {
        "ANTHROPIC_AUTH_TOKEN": TOKEN,
        "OPENROUTER_API_KEY": "sk-or-" + "r" * 32,
        "GEMINI_API_KEY": "AIza" + "g" * 35,
        "CHATGPT_OAUTH_ACCESS_TOKEN": "sk-test-" + "o" * 32,
        "TOGETHER_API_KEY": "tg-" + "t" * 32,
        "MODEL_METADATA_OPENROUTER_LIVE": "true",
        "COST_SOURCE_LITELLM_ENABLED": "true",
        "MODEL_TTS": "open_router/vendor/speech-one",
        "MODEL_TTS_FALLBACKS": "together/vendor/speech-one",
        "MODEL_VIDEO": "open_router/vendor/vid-one",
        "MODEL_IMAGE": "open_router/vendor/img-one",
    }
    base.update(extra)
    return Settings.model_validate(base)


def test_openrouter_facts_parse_supported_voices_states() -> None:
    """IV.16: absent/null -> None, [] -> (), list -> deduped trimmed tuple."""

    absent = live_model_from_row({"id": "vendor/a"})
    assert absent is not None
    assert absent.supported_voices is None

    null_val = live_model_from_row({"id": "vendor/b", "supported_voices": None})
    assert null_val is not None
    assert null_val.supported_voices is None

    empty = live_model_from_row({"id": "vendor/c", "supported_voices": []})
    assert empty is not None
    assert empty.supported_voices == ()

    populated = live_model_from_row(
        {
            "id": "vendor/d",
            "supported_voices": [" alpha ", "beta", "alpha", "", "  "],
        }
    )
    assert populated is not None
    assert populated.supported_voices == ("alpha", "beta")


def test_supported_voices_scoped_strictly_to_open_router_exact_slug() -> None:
    """Q8=(a): sibling providers sharing bare id or bare match get ZERO OR voices."""

    index = build_live_index(
        [
            {
                "id": "vendor/speech-one",
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["speech"],
                },
                "supported_voices": ["voice-a", "voice-b"],
            }
        ]
    )
    own_exact = match_live_model(index, "open_router", "vendor/speech-one")
    assert own_exact is not None
    assert own_exact.own_list is True
    assert own_exact.match == LIVE_MATCH_EXACT

    prof_own = resolve_media_capability_profile(
        "open_router/vendor/speech-one",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3", "pcm")),),
            openrouter_live=own_exact,
            openrouter_live_as_of="2026-12-26T00:00:00+00:00",
        ),
    )
    assert prof_own.accepted_voices == ("voice-a", "voice-b")
    assert prof_own.field_provenance["accepted_voices"] == (
        SOURCE_OPENROUTER_LIVE,
        "2026-12-26T00:00:00+00:00",
    )

    # Sibling provider matching exact or bare id MUST NOT receive OR voices.
    sibling = match_live_model(index, "custom_sibling", "speech-one")
    assert sibling is not None
    assert sibling.own_list is False
    prof_sib = resolve_media_capability_profile(
        "custom_sibling/speech-one",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3", "pcm")),),
            openrouter_live=sibling,
        ),
    )
    assert prof_sib.accepted_voices is None

    # Even open_router matching only via bare id MUST NOT pull voices.
    bare_or = LiveModel(
        slugs=("vendor/speech-one",),
        match=LIVE_MATCH_BARE,
        own_list=True,
        supported_voices=("voice-a", "voice-b"),
    )
    prof_bare = resolve_media_capability_profile(
        "open_router/speech-one",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3", "pcm")),),
            openrouter_live=bare_or,
        ),
    )
    assert prof_bare.accepted_voices is None


def test_openrouter_chat_only_parameters_filtered_modality_aware() -> None:
    """D5: chat-only params excluded; media params kept; temperature STT/translate only."""

    mixed = frozenset(
        {
            "seed",
            "response_format",
            "aspect_ratio",
            "temperature",
            "max_tokens",
            "top_p",
            "logprobs",
            "top_logprobs",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "reasoning",
            "include_reasoning",
            "reasoning_effort",
            "structured_outputs",
            "frequency_penalty",
            "presence_penalty",
            "stop",
        }
    )

    # Image model: temperature and all chat-only params excluded; media params kept.
    img_prof = resolve_media_capability_profile(
        "open_router/vendor/img-one",
        MediaCapabilityInputs(
            openrouter_live=LiveModel(
                slugs=("vendor/img-one",),
                match=LIVE_MATCH_EXACT,
                modalities=DeclaredModalities(inputs=("text",), outputs=("image",)),
                supported_parameters=mixed,
            )
        ),
    )
    assert img_prof.supported_parameters == frozenset(
        {"seed", "response_format", "aspect_ratio"}
    )

    # Audio transcription model: temperature IS valid and kept.
    stt_prof = resolve_media_capability_profile(
        "open_router/vendor/stt-one",
        MediaCapabilityInputs(
            openrouter_live=LiveModel(
                slugs=("vendor/stt-one",),
                match=LIVE_MATCH_EXACT,
                modalities=DeclaredModalities(inputs=("audio",), outputs=("text",)),
                supported_parameters=mixed,
            )
        ),
    )
    assert stt_prof.supported_parameters == frozenset(
        {"seed", "response_format", "aspect_ratio", "temperature"}
    )


def test_ref_request_schemas_injects_capability_profile() -> None:
    """D4: ref_request_schemas passes capability_profile into rail_model_schemas."""

    profile = resolve_media_capability_profile(
        "open_router/vendor/vid-one",
        MediaCapabilityInputs(
            surfaces=video_surfaces(),
            openrouter_live=LiveModel(
                slugs=("vendor/vid-one",),
                match=LIVE_MATCH_EXACT,
                modalities=DeclaredModalities(inputs=("text",), outputs=("video",)),
                supported_parameters=frozenset({"seed", "max_tokens", "tools"}),
            ),
        ),
    )
    bound = schema_inputs({}, (), operator=EMPTY_STATEMENTS)
    schemas = ref_request_schemas(
        "open_router/vendor/vid-one",
        PROVIDER_CATALOG["open_router"],
        (MediaRail.VIDEO,),
        bound,
        capability_profile=profile,
    )
    video_schema = schemas["video_create"]
    assert video_schema["x-mcc"]["capability_profile"]["sync_mode"] == "async_job"
    assert video_schema["properties"]["seed"]["x-mcc"]["source"] == "provider_list"
    assert "max_tokens" not in video_schema["properties"]
    assert "tools" not in video_schema["properties"]


def test_all_four_http_surfaces_share_live_litellm_and_models_dev_wiring(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D1/D2/D4/D10/F1/F2/F3/F18: all 4 routes see live, litellm, and models.dev."""

    settings = _base_settings(monkeypatch, tmp_path)
    write_openrouter_live_cache(
        [
            {
                "id": "vendor/speech-one",
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["speech"],
                },
                "supported_voices": ["or-voice-1", "or-voice-2"],
                "supported_parameters": ["response_format", "max_tokens", "logprobs"],
            },
            {
                "id": "vendor/vid-one",
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["video"],
                },
                "supported_parameters": ["seed", "tools", "max_tokens"],
            },
            {
                "id": "vendor/img-one",
                "architecture": {
                    "input_modalities": ["text"],
                    "output_modalities": ["image"],
                },
                "supported_parameters": [
                    "response_format",
                    "seed",
                    "top_p",
                    "logprobs",
                ],
            },
        ],
        openrouter_live_cache_path(),
    )
    write_litellm_cache(
        {
            "vendor/img-one": {
                "mode": "image_generation",
                "output_cost_per_image": 0.04,
            }
        },
        litellm_cache_path(),
    )
    write_models_dev_cache(
        {
            "togetherai": {
                "models": {
                    "vendor/speech-one": {
                        "id": "vendor/speech-one",
                        "modalities": {"input": ["text"], "output": ["audio"]},
                    }
                }
            }
        },
        models_dev_cache_path(),
    )

    # Verify /admin/api/mcp-media passes non-None live, litellm, models_dev_lookup
    seen_mcp_kwargs: list[dict[str, object]] = []
    orig_inputs = admin_mcp_media_routes.request_schema_inputs

    def spy_inputs(
        services: ApiServices,
        learned: Mapping[str, Sequence[Mapping[str, Any]]],
        *,
        live: LiveCatalogue | None = None,
        litellm: LiteLLMCatalogue | None = None,
        models_dev_lookup: (
            Callable[[str, str], tuple[Mapping[str, Any] | None, str | None]] | None
        ) = None,
    ) -> MediaSchemaInputs:
        seen_mcp_kwargs.append(
            {
                "live": live,
                "litellm": litellm,
                "models_dev_lookup": models_dev_lookup,
            }
        )
        return orig_inputs(
            services,
            learned,
            live=live,
            litellm=litellm,
            models_dev_lookup=models_dev_lookup,
        )

    monkeypatch.setattr(admin_mcp_media_routes, "request_schema_inputs", spy_inputs)

    auth = {"Authorization": f"Bearer {TOKEN}"}
    with TestClient(create_test_app(settings), client=("127.0.0.1", 50000)) as client:
        admin_models = client.get("/admin/api/media/models")
        assert admin_models.status_code == 200, admin_models.text
        admin_rows = {r["model_ref"]: r for r in admin_models.json()["models"]}

        v1_models = client.get("/v1/media/models", headers=auth)
        assert v1_models.status_code == 200, v1_models.text
        v1_rows = {r["id"]: r for r in v1_models.json()["data"]}

        mcp_card = client.get("/admin/api/mcp-media")
        assert mcp_card.status_code == 200, mcp_card.text
        assert mcp_card.json()["tool_bytes"] is not None
        assert len(seen_mcp_kwargs) == 1
        assert seen_mcp_kwargs[0]["live"] is not None
        assert seen_mcp_kwargs[0]["litellm"] is not None
        assert seen_mcp_kwargs[0]["models_dev_lookup"] is not None

        voices_resp = client.get("/v1/audio/voices", headers=auth)
        assert voices_resp.status_code == 200, voices_resp.text
        voices_by_model = voices_resp.json()["by_model"]

    # OpenRouter speech model gets supported_voices on /v1/audio/voices
    assert [v["id"] for v in voices_by_model["open_router/vendor/speech-one"]] == [
        "or-voice-1",
        "or-voice-2",
    ]
    assert (
        voices_by_model["open_router/vendor/speech-one"][0]["source"]
        == SOURCE_OPENROUTER_LIVE
    )
    # Sibling provider sharing bare id MUST NOT leak OpenRouter voices!
    assert voices_by_model["together/vendor/speech-one"] == []

    # Both /admin/api/media/models and /v1/media/models inject capability_profile
    # and match on video/image schemas with chat-only params filtered out.
    for ref, op, expected_param in (
        ("open_router/vendor/vid-one", "video_create", "seed"),
        ("open_router/vendor/img-one", "image_generate", "response_format"),
    ):
        admin_schema = admin_rows[ref]["request_schema"][op]
        v1_schema = v1_rows[ref]["operations"][op]["request_schema"]
        assert admin_schema == v1_schema
        assert "capability_profile" in admin_schema["x-mcc"]
        assert expected_param in admin_schema["properties"]
        assert (
            admin_schema["properties"][expected_param]["x-mcc"]["source"]
            == "provider_list"
        )
        for chat_only in ("max_tokens", "tools", "logprobs", "top_p"):
            assert chat_only not in admin_schema["properties"]


def test_models_dev_entry_lookup_respects_v11_bucket_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """V.11: bucketed provider reads only its own bucket; bucket-less falls back."""

    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _reset_caches()
    cache_path = tmp_path / "cache" / "models-dev.json"
    write_models_dev_cache(
        {
            "togetherai": {"models": {"other-model": {"id": "other-model"}}},
            "openrouter": {
                "models": {
                    "shared/tts-model": {
                        "id": "shared/tts-model",
                        "modalities": {"input": ["text"], "output": ["audio"]},
                    }
                }
            },
        },
        cache_path,
    )
    lookup = models_dev_entry_lookup(cache_path)

    # Together has a bucket -> MUST NOT leak from openrouter reference bucket.
    entry_tg, _as_of = lookup("together", "shared/tts-model")
    assert entry_tg is None

    # Custom provider has no bucket -> reads openrouter reference bucket.
    entry_custom, as_of_custom = lookup("custom_gw", "shared/tts-model")
    assert entry_custom is not None
    assert as_of_custom is not None
    prof = resolve_media_capability_profile(
        "custom_gw/shared/tts-model",
        MediaCapabilityInputs(
            models_dev_entry=entry_custom, models_dev_as_of=as_of_custom
        ),
    )
    assert prof.field_provenance["operations"][0] == SOURCE_MODELS_DEV


def test_gemini_and_openai_voices_come_from_surface_voices_without_hardcoding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """D11: media_routes has no provider_id == 'gemini'/'openai' voice branch."""

    source = Path(inspect.getfile(media_routes)).read_text(encoding="utf-8")
    tree = ast.parse(source)
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            text = ast.unparse(node)
            if "provider_id" in text and ('"gemini"' in text or '"openai"' in text):
                offenders.append(text)
    assert offenders == []
    # 8.97.0 (Q2=(a)): built-in openai (Codex OAuth base) declares no media
    # surfaces; mount a synthetic speech surface here to verify surface-driven
    # voice listing without hardcoding.
    assert PROVIDER_CATALOG["openai"].media_surfaces == ()
    monkeypatch.setitem(
        PROVIDER_CATALOG,
        "openai",
        dataclasses.replace(
            PROVIDER_CATALOG["openai"],
            media_surfaces=(speech_surface(stream=True, voices=OPENAI_TTS_VOICES),),
        ),
    )

    settings = _base_settings(
        monkeypatch,
        tmp_path,
        MODEL_TTS="gemini/gemini-2.5-flash-preview-tts",
        MODEL_TTS_FALLBACKS="openai/gpt-4o-mini-tts",
    )
    with TestClient(create_test_app(settings)) as client:
        resp = client.get(
            "/v1/audio/voices", headers={"Authorization": f"Bearer {TOKEN}"}
        )
    assert resp.status_code == 200
    by_model = resp.json()["by_model"]
    assert [v["id"] for v in by_model["gemini/gemini-2.5-flash-preview-tts"]] == list(
        GEMINI_TTS_VOICES
    )
    assert [v["id"] for v in by_model["openai/gpt-4o-mini-tts"]] == list(
        OPENAI_TTS_VOICES
    )
    assert all(
        v["source"] == "provider_default"
        for v in by_model["gemini/gemini-2.5-flash-preview-tts"]
    )
    assert all(
        v["source"] == "provider_default" for v in by_model["openai/gpt-4o-mini-tts"]
    )
