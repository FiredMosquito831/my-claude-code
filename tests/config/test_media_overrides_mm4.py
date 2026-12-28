"""Tests for MM-4: extended media_overrides.json, 14 capability overrides,
force_params, opt-in policy gates, bounded depth-2 validation, and
STATED_OPERATIONS / CUSTOM_MEDIA_OPERATIONS parity (v8.99.0).
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.media_routes import _collect_audio_voices
from my_claude_code.application.media.capabilities import (
    SOURCE_OPERATOR,
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
)
from my_claude_code.application.media_cost import MediaRateCard
from my_claude_code.application.routing import ReasoningPreference, ResolvedModel
from my_claude_code.config.media_overrides import (
    CAPABILITY_OVERRIDE_KEYS,
    EMPTY_MEDIA_OVERRIDES,
    MediaOperationOverride,
    MediaOverridesDocument,
    MediaPolicyOverride,
    effective_media_override,
    load_media_overrides,
    merged_capability_overrides,
    reset_media_overrides_cache,
    save_media_overrides,
    validate_capability_overrides,
    validate_choice,
    validate_media_param_value,
    validate_media_policy,
    with_media_override,
)
from my_claude_code.config.media_request_fields import STATED_OPERATIONS
from my_claude_code.config.media_surfaces import (
    CUSTOM_MEDIA_OPERATIONS,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_VIDEO_EDIT,
    custom_media_surfaces,
    image_generation_surface,
    speech_surface,
)
from my_claude_code.config.provider_registry import ProviderRegistry
from my_claude_code.config.settings import Settings
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.media.recovery import (
    apply_media_preflight,
    check_media_policy,
)
from my_claude_code.providers.media.registry import MediaRegistry
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from tests.api.support import create_test_app

ALL_14_CAPS: dict[str, Any] = {
    "operations": ["image_generate", "image_variation", "ocr"],
    "sync_mode": "async_job",
    "accepts_encodings": ["json"],
    "supports_streaming": True,
    "accepted_formats": ["png", "webp"],
    "accepted_voices": ["voice_a", "voice_b"],
    "accepted_sizes": ["1024x1024"],
    "accepted_aspect_ratios": ["16:9", "1:1"],
    "accepted_resolutions": ["1K", "2K"],
    "accepted_durations": [4, 8],
    "supports_mask": False,
    "max_input_images": 5,
    "required_params": ["mode"],
    "refused_params": ["response_format"],
}


def _attempt(
    operation: str,
    body: dict[str, Any],
    *,
    provider_id: str = "openai",
    model_id: str = "gpt-image-1",
    rail: MediaRail = MediaRail.IMAGE,
) -> MediaAttempt:
    ref = f"{provider_id}/{model_id}"
    return MediaAttempt(
        request=MediaRequest(operation=operation, rail=rail, model=ref, body=body),
        resolved=ResolvedModel(
            original_model=ref,
            provider_id=provider_id,
            provider_model=model_id,
            provider_model_ref=ref,
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
    )


def _settings(monkeypatch, tmp_path: Path, **extra: str) -> Settings:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    reset_media_overrides_cache()
    base = {
        "OPENAI_API_KEY": "sk-" + "a" * 40,
        "GEMINI_API_KEY": "gm-" + "b" * 40,
        "MODEL_IMAGE": "gemini/gemini-2.5-flash-image",
        "MODEL_TTS": "gemini/gemini-2.5-flash-preview-tts",
    }
    base.update(extra)
    return Settings.model_validate(base)


def test_legacy_media_overrides_json_loads_with_byte_identical_row(
    tmp_path: Path,
) -> None:
    path = tmp_path / "media_overrides.json"
    legacy = {
        "providers": {
            "openai": {
                "image_generate": {
                    "preferred_surface": "openai_images",
                    "pin_surface": True,
                    "param_defaults": {"quality": "standard"},
                    "unset_params": ["style"],
                }
            }
        },
        "models": {},
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_media_overrides(path)
    ov = effective_media_override(loaded, "openai/gpt-image-1", "image_generate")
    assert ov.capability_overrides == {}
    assert ov.force_params == {}
    assert ov.preferred_input_mode is None
    assert ov.async_mode is None
    assert ov.policy is None
    assert ov.as_row() == legacy["providers"]["openai"]["image_generate"]


def test_capability_overrides_allowlist_and_validation() -> None:
    assert len(CAPABILITY_OVERRIDE_KEYS) == 14
    assert set(ALL_14_CAPS) == CAPABILITY_OVERRIDE_KEYS
    validated = validate_capability_overrides(ALL_14_CAPS)
    assert validated["operations"] == ["image_generate", "image_variation", "ocr"]
    assert validated["max_input_images"] == 5

    # Unknown key rejected cleanly with ValueError.
    with pytest.raises(ValueError, match="Unknown capability_overrides key"):
        validate_capability_overrides({"bogus_cap": True})

    # Bad types rejected cleanly.
    with pytest.raises(ValueError, match="positive integer"):
        validate_capability_overrides({"max_input_images": 0})
    with pytest.raises(ValueError, match="positive integer"):
        validate_capability_overrides({"max_input_images": True})
    with pytest.raises(ValueError, match="boolean"):
        validate_capability_overrides({"supports_mask": "yes"})
    with pytest.raises(ValueError, match="sync_mode"):
        validate_capability_overrides({"sync_mode": "telepathic"})
    with pytest.raises(ValueError, match="unknown operation"):
        validate_capability_overrides({"operations": ["hologram"]})
    with pytest.raises(ValueError, match="invalid encoding"):
        validate_capability_overrides({"accepts_encodings": ["xml"]})
    with pytest.raises(ValueError, match="positive finite number"):
        validate_capability_overrides({"accepted_durations": [-2]})

    # Profile resolution consumes all 14 keys with SOURCE_OPERATOR provenance.
    profile = resolve_media_capability_profile(
        "openai/gpt-image-1",
        MediaCapabilityInputs(operator_overrides=validated),
    )
    assert profile.operations == frozenset({"image_generate", "image_variation", "ocr"})
    assert profile.sync_mode == "async_job"
    assert profile.accepts_encodings == frozenset({"json"})
    assert profile.supports_streaming is True
    assert profile.accepted_formats == ("png", "webp")
    assert profile.accepted_voices == ("voice_a", "voice_b")
    assert profile.accepted_sizes == ("1024x1024",)
    assert profile.accepted_aspect_ratios == ("16:9", "1:1")
    assert profile.accepted_resolutions == ("1K", "2K")
    assert profile.accepted_durations == (4, 8)
    assert profile.supports_mask is False
    assert profile.max_input_images == 5
    assert profile.required_params == frozenset({"mode"})
    assert profile.refused_params == frozenset({"response_format"})
    for key in CAPABILITY_OVERRIDE_KEYS:
        assert profile.field_provenance[key] == (SOURCE_OPERATOR, None)


def test_capability_overrides_wired_across_admin_catalog_voices_and_registry(
    monkeypatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    img_ref = "gemini/gemini-2.5-flash-image"
    tts_ref = "gemini/gemini-2.5-flash-preview-tts"
    doc = EMPTY_MEDIA_OVERRIDES
    doc = with_media_override(
        doc,
        img_ref,
        MEDIA_OPERATION_IMAGE_GENERATE,
        MediaOperationOverride(
            capability_overrides={
                "accepted_sizes": ["512x512", "1024x1024"],
                "max_input_images": 4,
            }
        ),
    )
    doc = with_media_override(
        doc,
        tts_ref,
        MEDIA_OPERATION_SPEECH,
        MediaOperationOverride(
            capability_overrides={
                "accepted_voices": ["op_voice_one", "op_voice_two"],
            }
        ),
    )
    save_media_overrides(doc)

    # 1. /admin/api/media/models
    client = TestClient(create_test_app(settings), client=("127.0.0.1", 50000))
    admin_resp = client.get("/admin/api/media/models")
    assert admin_resp.status_code == 200, admin_resp.text
    img_row = next(
        row for row in admin_resp.json()["models"] if row["model_ref"] == img_ref
    )
    assert img_row["capability"]["accepted_sizes"] == ["512x512", "1024x1024"]
    assert img_row["capability"]["max_input_images"] == 4
    assert img_row["capability"]["field_provenance"]["accepted_sizes"]["source"] == (
        SOURCE_OPERATOR
    )

    # 2. /v1/media/models
    cat_resp = client.get("/v1/media/models")
    assert cat_resp.status_code == 200, cat_resp.text
    cat_entry = next(row for row in cat_resp.json()["data"] if row["id"] == img_ref)
    assert cat_entry["operations"]["image_generate"]["capabilities"][
        "accepted_sizes"
    ] == ["512x512", "1024x1024"]

    # 3. /v1/audio/voices (_collect_audio_voices)
    voices_payload = _collect_audio_voices(settings, {}, {})
    voice_ids = [v["id"] for v in voices_payload["by_model"][tts_ref]]
    assert voice_ids == ["op_voice_one", "op_voice_two"]
    assert all(
        v["source"] == SOURCE_OPERATOR for v in voices_payload["by_model"][tts_ref]
    )

    # 4. MediaRegistry._resolve_endpoint_ladder passes operator_overrides even
    # when provider/live/litellm/models.dev entries are all absent.
    doc_enc = with_media_override(
        doc,
        tts_ref,
        MEDIA_OPERATION_SPEECH,
        MediaOperationOverride(
            capability_overrides={
                "accepted_voices": ["op_voice_one"],
                "supports_streaming": False,
            }
        ),
    )
    save_media_overrides(doc_enc)
    ladder = MediaRegistry._resolve_endpoint_ladder(
        tts_ref,
        MEDIA_OPERATION_SPEECH,
        (speech_surface(stream=True),),
        settings=settings,
    )
    assert ladder.candidates
    assert merged_capability_overrides(doc_enc, tts_ref, ("speech",)) == {
        "accepted_voices": ["op_voice_one"],
        "supports_streaming": False,
    }


def test_force_params_and_policy_defaults_precedence() -> None:
    doc = MediaOverridesDocument(
        models={
            "openai/gpt-image-1": {
                MEDIA_OPERATION_IMAGE_GENERATE: MediaOperationOverride(
                    param_defaults={
                        "quality": "standard",
                        "style": "from_defaults",
                        "size": "1024x1024",
                    },
                    force_params={
                        "quality": "hd",
                        "prompt": "cannot_hijack",
                    },
                    policy=MediaPolicyOverride(
                        default_voice="policy_voice",
                        default_language="en",
                        default_style="from_policy",
                    ),
                )
            }
        }
    )
    # Caller provides size and voice -> caller wins over param_defaults/policy.
    # param_defaults wins over policy.default_style.
    # force_params wins over caller AND param_defaults, skips CORE_PROTECTED_PARAMS.
    attempt = _attempt(
        MEDIA_OPERATION_IMAGE_GENERATE,
        {"prompt": "my cat", "size": "512x512", "quality": "low", "voice": "caller_v"},
    )
    updated, adaptations = apply_media_preflight(
        attempt,
        image_generation_surface(),
        overrides=doc,
    )
    assert updated.request.body == {
        "prompt": "my cat",
        "size": "512x512",
        "quality": "hd",
        "voice": "caller_v",
        "style": "from_defaults",
        "language": "en",
    }
    assert "override:force:quality" in adaptations
    assert "override:default:style" in adaptations
    assert "policy:default:language" in adaptations
    assert "policy:default:style" not in adaptations
    assert "policy:default:voice" not in adaptations
    assert "override:force:prompt" not in adaptations


def test_policy_allow_paid_fail_closed_and_max_cost_gate(
    monkeypatch, tmp_path: Path
) -> None:
    # Unset policy -> zero refusal even with unknown price.
    assert check_media_policy(None, card=None, estimated_usd=None) is None
    assert (
        check_media_policy(
            MediaOperationOverride(policy=None), card=None, estimated_usd=None
        )
        is None
    )

    # allow_paid=False -> fails closed on BOTH unknown-price AND confirmed-paid.
    free_only = MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False))
    reason_unknown = check_media_policy(free_only, card=None, estimated_usd=None)
    assert reason_unknown is not None
    assert "unknown" in reason_unknown.lower()

    paid_card = MediaRateCard(source="litellm", per_image=0.04)
    reason_missing_est = check_media_policy(
        free_only, card=paid_card, estimated_usd=None
    )
    assert reason_missing_est is not None

    reason_paid = check_media_policy(free_only, card=paid_card, estimated_usd=0.04)
    assert reason_paid is not None
    assert "0.04" in reason_paid

    # Confirmed free (card present, estimated_usd == 0.0) -> allowed!
    free_card = MediaRateCard(source="openrouter_live")
    assert check_media_policy(free_only, card=free_card, estimated_usd=0.0) is None

    # max_cost_per_call_usd refuses when exceeded, allows when within cap.
    capped = MediaOperationOverride(
        policy=MediaPolicyOverride(max_cost_per_call_usd=0.05)
    )
    assert check_media_policy(capped, card=paid_card, estimated_usd=0.04) is None
    cap_reason = check_media_policy(capped, card=paid_card, estimated_usd=0.08)
    assert cap_reason is not None
    assert "max_cost_per_call_usd" in cap_reason

    # End-to-end MediaLeaf refuses BEFORE dialing upstream when allow_paid=False!
    settings = _settings(monkeypatch, tmp_path)
    save_media_overrides(
        with_media_override(
            EMPTY_MEDIA_OVERRIDES,
            "openai/gpt-image-1",
            MEDIA_OPERATION_IMAGE_GENERATE,
            free_only,
        )
    )
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(200, json={"data": []})

    leaf = MediaLeaf(
        provider_id="openai",
        config=ProviderConfig(
            api_key="sk-" + "a" * 40,
            base_url="https://api.openai.example/v1",
            retry_attempts=1,
        ),
        surfaces=(image_generation_surface(),),
        rate_limiter=ProviderRateLimiter(
            rate_limit=0, rate_window=60.0, max_concurrency=1, max_retries=0
        ),
        transport=httpx.MockTransport(handler),
        settings_getter=lambda: settings,
    )

    async def run() -> None:
        with pytest.raises(ExecutionFailure) as exc_info:
            await leaf.execute(
                _attempt(MEDIA_OPERATION_IMAGE_GENERATE, {"prompt": "cat"})
            ).__anext__()
        assert exc_info.value.kind is FailureKind.INVALID_REQUEST
        assert exc_info.value.retryable is False

    asyncio.run(run())
    assert called is False


def test_bounded_depth2_validator_and_choice_and_policy_validation(
    tmp_path: Path,
) -> None:
    # Allowed: scalars, flat lists of scalars, single-level dict of scalars.
    assert validate_media_param_value("16:9") == "16:9"
    assert validate_media_param_value(4) == 4
    assert validate_media_param_value(1.5) == 1.5
    assert validate_media_param_value(True) is True
    assert validate_media_param_value(["a", 1, True]) == ["a", 1, True]
    assert validate_media_param_value({"aspect_ratio": "16:9", "steps": 20}) == {
        "aspect_ratio": "16:9",
        "steps": 20,
    }

    # Rejected: deep nesting, nested list, None, non-finite float, oversized str.
    with pytest.raises(ValueError):
        validate_media_param_value({"outer": {"inner": "too_deep"}})
    with pytest.raises(ValueError):
        validate_media_param_value([["nested"]])
    with pytest.raises(ValueError):
        validate_media_param_value({"nested_list": [1, 2]})
    with pytest.raises(ValueError):
        validate_media_param_value(None)
    with pytest.raises(ValueError):
        validate_media_param_value(float("nan"))
    with pytest.raises(ValueError):
        validate_media_param_value("x" * 5000)

    # Disk loader drops deep nested entry while keeping valid sibling entries.
    path = tmp_path / "media_overrides.json"
    path.write_text(
        json.dumps(
            {
                "models": {
                    "openai/gpt-image-1": {
                        "image_generate": {
                            "param_defaults": {
                                "image_config": {"aspect_ratio": "16:9"},
                                "bad_nested": {"a": {"b": 1}},
                            },
                            "preferred_input_mode": "signed_url",
                            "async_mode": "async",
                            "policy": {
                                "allow_paid": False,
                                "max_cost_per_call_usd": 0.25,
                                "prefer_free_first": True,
                                "default_voice": "nova",
                                "default_language": "ro",
                                "default_style": "vivid",
                                "ref_frame_mode": "keyframe",
                            },
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_media_overrides(path)
    ov = effective_media_override(loaded, "openai/gpt-image-1", "image_generate")
    assert ov.param_defaults == {"image_config": {"aspect_ratio": "16:9"}}
    assert ov.preferred_input_mode == "signed_url"
    assert ov.async_mode == "async"
    assert ov.policy == MediaPolicyOverride(
        allow_paid=False,
        max_cost_per_call_usd=0.25,
        prefer_free_first=True,
        default_voice="nova",
        default_language="ro",
        default_style="vivid",
        ref_frame_mode="keyframe",
    )

    with pytest.raises(ValueError):
        validate_choice("ftp_upload", ("auto", "data_uri"), field_label="mode")
    assert validate_media_policy({"max_cost_per_call_usd": 0}) == MediaPolicyOverride(
        max_cost_per_call_usd=0.0
    )
    with pytest.raises(ValueError):
        validate_media_policy({"max_cost_per_call_usd": -0.01})
    with pytest.raises(ValueError):
        validate_media_policy({"max_cost_per_call_usd": float("nan")})
    with pytest.raises(ValueError):
        validate_media_policy({"max_cost_per_call_usd": float("inf")})
    with pytest.raises(ValueError):
        validate_media_policy({"max_cost_per_call_usd": True})
    with pytest.raises(ValueError):
        validate_media_policy({"unknown_key": True})


def test_admin_override_api_accepts_and_validates_new_fields(
    monkeypatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    img_ref = "gemini/gemini-2.5-flash-image"
    client = TestClient(create_test_app(settings), client=("127.0.0.1", 50000))

    resp = client.post(
        "/admin/api/media/overrides",
        json={
            "modelRef": img_ref,
            "operation": "image_generate",
            "capabilityOverrides": {"max_input_images": 3, "supports_mask": True},
            "forceParams": {"quality": "hd"},
            "preferredInputMode": "data_uri",
            "asyncMode": "sync",
            "policy": {"allow_paid": False, "default_style": "natural"},
        },
    )
    assert resp.status_code == 200, resp.text
    ov = resp.json()["override"]
    assert ov["capability_overrides"] == {"max_input_images": 3, "supports_mask": True}
    assert ov["force_params"] == {"quality": "hd"}
    assert ov["preferred_input_mode"] == "data_uri"
    assert ov["async_mode"] == "sync"
    assert ov["policy"] == {"allow_paid": False, "default_style": "natural"}

    # Bad capability key -> 400.
    bad_cap = client.post(
        "/admin/api/media/overrides",
        json={
            "modelRef": img_ref,
            "operation": "image_generate",
            "capabilityOverrides": {"unknown_flag": True},
        },
    )
    assert bad_cap.status_code == 400

    # Deep nested force_params -> 400.
    bad_force = client.post(
        "/admin/api/media/overrides",
        json={
            "modelRef": img_ref,
            "operation": "image_generate",
            "forceParams": {"deep": {"nested": {"bad": 1}}},
        },
    )
    assert bad_force.status_code == 400


def test_stated_and_custom_operations_parity(tmp_path: Path) -> None:
    for op in (
        MEDIA_OPERATION_IMAGE_VARIATION,
        MEDIA_OPERATION_VIDEO_EDIT,
        MEDIA_OPERATION_OCR,
    ):
        assert op in STATED_OPERATIONS
        assert op in CUSTOM_MEDIA_OPERATIONS

    # Existing custom provider JSON without new keys stays unchecked (empty).
    path = tmp_path / "custom_providers.json"
    path.write_text(
        json.dumps(
            {
                "providers": [
                    {
                        "provider_id": "custom_legacy",
                        "display_name": "Legacy",
                        "base_url": "https://legacy.example/v1",
                        "api_keys": ["sk-legacy-" + "a" * 20],
                        "media_operations": ["image_generate"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (entry,) = ProviderRegistry(path).list_custom()
    assert entry.media_operations == ("image_generate",)

    # Declaring the 3 new ops produces working surface objects.
    surfaces = custom_media_surfaces(
        (
            MEDIA_OPERATION_IMAGE_VARIATION,
            MEDIA_OPERATION_VIDEO_EDIT,
            MEDIA_OPERATION_OCR,
        )
    )
    assert [s.operation for s in surfaces] == [
        MEDIA_OPERATION_IMAGE_VARIATION,
        MEDIA_OPERATION_VIDEO_EDIT,
        MEDIA_OPERATION_OCR,
    ]
