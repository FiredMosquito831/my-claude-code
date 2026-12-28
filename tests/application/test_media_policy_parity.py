"""Unified fail-closed spending policy & runtime<->preview parity (PKG-1).

Covers N-B4, N-C4, N-C6, and N-B11f.
"""

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.media.planner import (
    build_media_plan,
    check_media_policy,
)
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
)
from my_claude_code.application.media_cost import MediaRateCard
from my_claude_code.application.openrouter_live import LIVE_MATCH_EXACT, LiveModel
from my_claude_code.application.routing import ReasoningPreference, ResolvedModel
from my_claude_code.config.media_overrides import (
    EMPTY_MEDIA_OVERRIDES,
    MediaOperationOverride,
    MediaPolicyOverride,
    save_media_overrides,
    validate_media_policy,
    with_media_override,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_VIDEO_CREATE,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.providers.media import leaf as leaf_mod
from my_claude_code.providers.media.leaf import (
    _estimate_media_policy_cost,
    _precall_media_usage,
    enforce_media_policy,
)
from tests.api.support import create_test_app

OR_MODEL = "acme/free-image"
OR_REF = f"open_router/{OR_MODEL}"
GEMINI_IMAGE = "gemini/gemini-2.5-flash-image"


def _settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **extra: str
) -> Settings:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    data = {
        "OPENROUTER_API_KEY": "sk-or-" + "a" * 32,
        "GEMINI_API_KEY": "gm-" + "b" * 32,
        "MODEL_IMAGE": OR_REF,
        "MODEL_IMAGE_FALLBACKS": GEMINI_IMAGE,
        "MODEL_METADATA_OPENROUTER_LIVE": "true",
        "COST_ESTIMATION_ENABLED": "true",
        "COST_SOURCE_LITELLM_ENABLED": "false",
    }
    data.update(extra)
    return Settings.model_validate(data)


def _live_entry(**overrides: Any) -> LiveModel:
    base: dict[str, Any] = {
        "slugs": (OR_MODEL,),
        "match": LIVE_MATCH_EXACT,
        "own_list": True,
        "input_price": 0.0,
        "output_price": 0.0,
    }
    base.update(overrides)
    return LiveModel(**base)


def _attempt(
    provider_id: str, model_id: str, op: str, body: dict[str, Any]
) -> MediaAttempt:
    rail = {
        MEDIA_OPERATION_IMAGE_GENERATE: MediaRail.IMAGE,
        MEDIA_OPERATION_VIDEO_CREATE: MediaRail.VIDEO,
        MEDIA_OPERATION_OCR: MediaRail.OCR,
        MEDIA_OPERATION_TRANSCRIBE: MediaRail.ASR,
    }[op]
    return MediaAttempt(
        request=MediaRequest(operation=op, rail=rail, model=model_id, body=body),
        resolved=ResolvedModel(
            provider_id=provider_id,
            provider_model=model_id,
            provider_model_ref=f"{provider_id}/{model_id}",
            original_model=f"{provider_id}/{model_id}",
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
    )


def _fake_live_lookup(entry: LiveModel):
    def _lookup(provider_id: str, model_id: str) -> LiveModel | None:
        if provider_id == "open_router" and model_id == OR_MODEL:
            return entry
        return None

    return _lookup


@pytest.mark.parametrize(
    "label,field_overrides",
    [
        ("image_price_raw_paid", {"image_price_raw": "0.04"}),
        ("image_price_raw_ambiguous", {"image_price_raw": "varies"}),
        ("image_token_price", {"image_token_price": 0.00001}),
        ("image_output_token_price", {"image_output_token_price": 0.00002}),
        ("input_audio_price", {"input_audio_price": 0.00001}),
        ("output_audio_price", {"output_audio_price": 0.00001}),
        ("input_audio_cache_price", {"input_audio_cache_price": 0.00001}),
        ("web_search_price_paid", {"web_search_price": "0.01"}),
        ("web_search_price_ambiguous", {"web_search_price": "dynamic"}),
        ("request_price", {"request_price": 0.02}),
        ("pricing_overrides", {"pricing_overrides": [{"min_tokens": 0, "price": 1}]}),
        ("cache_read_price", {"cache_read_price": 0.00001}),
        ("cache_write_price", {"cache_write_price": 0.00001}),
        ("reasoning_price", {"reasoning_price": 0.00001}),
    ],
)
def test_nb4_allow_paid_false_blocks_any_nonzero_or_ambiguous_or_component(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    label: str,
    field_overrides: dict[str, Any],
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    entry = _live_entry(**field_overrides)
    monkeypatch.setattr(
        leaf_mod, "openrouter_live_catalogue", lambda _s: _fake_live_lookup(entry)
    )
    monkeypatch.setattr(leaf_mod, "openrouter_live_media_card", lambda _p, _m: None)
    monkeypatch.setattr(leaf_mod, "litellm_media_card", lambda _p, _m: None)
    monkeypatch.setattr(leaf_mod, "model_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(leaf_mod, "model_audio_prices_tiered", lambda _p, _m: {})

    req = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        rail=MediaRail.IMAGE,
        model=OR_MODEL,
        body={"prompt": "cat"},
    )
    _card, est = _estimate_media_policy_cost("open_router", OR_MODEL, req, settings)
    assert est != 0.0, f"{label} falsely treated as confirmed-free ($0.0)"

    ov = with_media_override(
        EMPTY_MEDIA_OVERRIDES,
        OR_REF,
        MEDIA_OPERATION_IMAGE_GENERATE,
        MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False)),
    )
    with pytest.raises(ExecutionFailure):
        enforce_media_policy(
            ov,
            _attempt(
                "open_router",
                OR_MODEL,
                MEDIA_OPERATION_IMAGE_GENERATE,
                {"prompt": "cat"},
            ),
            settings=settings,
        )


def test_nb4_truly_free_openrouter_row_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    entry = _live_entry(
        image_price_raw="0.0",
        web_search_price="0",
        image_token_price=0.0,
        image_output_token_price=0.0,
        input_audio_price=0.0,
        output_audio_price=0.0,
        input_audio_cache_price=0.0,
        request_price=0.0,
        pricing_overrides=[],
    )
    monkeypatch.setattr(
        leaf_mod, "openrouter_live_catalogue", lambda _s: _fake_live_lookup(entry)
    )
    monkeypatch.setattr(leaf_mod, "openrouter_live_media_card", lambda _p, _m: None)
    monkeypatch.setattr(leaf_mod, "litellm_media_card", lambda _p, _m: None)
    monkeypatch.setattr(leaf_mod, "model_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(leaf_mod, "model_audio_prices_tiered", lambda _p, _m: {})

    ov = with_media_override(
        EMPTY_MEDIA_OVERRIDES,
        OR_REF,
        MEDIA_OPERATION_IMAGE_GENERATE,
        MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False)),
    )
    enforce_media_policy(
        ov,
        _attempt(
            "open_router", OR_MODEL, MEDIA_OPERATION_IMAGE_GENERATE, {"prompt": "cat"}
        ),
        settings=settings,
    )


def test_nc6_full_4x3_policy_truth_table_and_zero_cap_validation() -> None:
    assert validate_media_policy({"max_cost_per_call_usd": 0}) == MediaPolicyOverride(
        max_cost_per_call_usd=0.0
    )
    assert validate_media_policy({"max_cost_per_call_usd": 0.0}) == MediaPolicyOverride(
        max_cost_per_call_usd=0.0
    )
    for bad in (-0.01, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError):
            validate_media_policy({"max_cost_per_call_usd": bad})

    free_card = MediaRateCard(source="openrouter_live")
    paid_card = MediaRateCard(source="litellm", per_image=0.04)
    big_card = MediaRateCard(source="litellm", per_image=0.20)

    cases: list[
        tuple[str, MediaOperationOverride | None, tuple[bool, bool, bool, bool]]
    ] = [
        # (label, override, expected_allowed_for [free, paid_0.04, paid_0.20, unknown])
        ("no_restriction", None, (True, True, True, True)),
        (
            "allow_paid_false",
            MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False)),
            (True, False, False, False),
        ),
        (
            "max_cost_zero",
            MediaOperationOverride(
                policy=MediaPolicyOverride(max_cost_per_call_usd=0.0)
            ),
            (True, False, False, False),
        ),
        (
            "max_cost_positive",
            MediaOperationOverride(
                policy=MediaPolicyOverride(max_cost_per_call_usd=0.05)
            ),
            (True, True, False, False),
        ),
    ]
    for label, ov, (exp_free, exp_04, exp_20, exp_unk) in cases:
        assert (
            check_media_policy(ov, card=free_card, estimated_usd=0.0) is None
        ) is exp_free, label
        assert (
            check_media_policy(ov, card=paid_card, estimated_usd=0.04) is None
        ) is exp_04, label
        assert (
            check_media_policy(ov, card=big_card, estimated_usd=0.20) is None
        ) is exp_20, label
        assert (
            check_media_policy(ov, card=None, estimated_usd=None) is None
        ) is exp_unk, label
        assert (
            check_media_policy(ov, card=paid_card, estimated_usd=None) is None
        ) is exp_unk, label


def test_nb11f_positive_cap_fails_closed_on_unpriced_per_second_asr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    monkeypatch.setattr(leaf_mod, "openrouter_live_catalogue", lambda _s: None)
    monkeypatch.setattr(leaf_mod, "openrouter_live_media_card", lambda _p, _m: None)
    monkeypatch.setattr(
        leaf_mod,
        "litellm_media_card",
        lambda _p, _m: MediaRateCard(source="litellm", per_input_audio_second=0.001),
    )
    monkeypatch.setattr(leaf_mod, "model_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(leaf_mod, "model_audio_prices_tiered", lambda _p, _m: {})

    ov = with_media_override(
        EMPTY_MEDIA_OVERRIDES,
        "openai/whisper-1",
        MEDIA_OPERATION_TRANSCRIBE,
        MediaOperationOverride(policy=MediaPolicyOverride(max_cost_per_call_usd=0.50)),
    )
    with pytest.raises(ExecutionFailure) as exc_info:
        enforce_media_policy(
            ov,
            _attempt("openai", "whisper-1", MEDIA_OPERATION_TRANSCRIBE, {}),
            settings=settings,
        )
    assert "unknown" in exc_info.value.message.lower()


def test_nc4_runtime_and_preview_parity_across_free_or_est_off_and_usage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import my_claude_code.api.request_pricing as rp_mod
    import my_claude_code.providers.runtime.openrouter_catalogue as or_mod

    # Usage extraction parity.
    video_usage = _precall_media_usage(
        MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="veo",
            body={"duration": 8, "resolution_tier": "1080p", "size": "1280x720"},
        )
    )
    assert video_usage.output_video_seconds == 8.0
    assert video_usage.resolution_tier == "1080p"

    ocr_usage = _precall_media_usage(
        MediaRequest(
            operation=MEDIA_OPERATION_OCR,
            rail=MediaRail.OCR,
            model="ocr-1",
            body={"pages": [0, 1, 2, 3]},
        )
    )
    assert ocr_usage.pages == 4

    img_usage = _precall_media_usage(
        MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="img-1",
            body={"size": "1024x1024"},
        )
    )
    assert img_usage.resolution_tier is None

    img_tier_usage = _precall_media_usage(
        MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="img-1",
            body={"resolution": "2k"},
        )
    )
    assert img_tier_usage.resolution_tier == "2K"

    # Confirmed-free OR slug allowed in BOTH runtime and preview even when
    # COST_ESTIMATION_ENABLED=false!
    settings = _settings(
        monkeypatch,
        tmp_path,
        COST_ESTIMATION_ENABLED="false",
        COST_ESTIMATION_MODE="reported_only",
    )
    free_entry = _live_entry()
    monkeypatch.setattr(
        or_mod, "openrouter_live_catalogue", lambda _s: _fake_live_lookup(free_entry)
    )
    monkeypatch.setattr(
        leaf_mod, "openrouter_live_catalogue", lambda _s: _fake_live_lookup(free_entry)
    )
    monkeypatch.setattr(rp_mod, "model_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(rp_mod, "model_audio_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(rp_mod, "openrouter_live_media_card", lambda _p, _m: None)
    monkeypatch.setattr(rp_mod, "litellm_media_card", lambda _p, _m: None)
    monkeypatch.setattr(leaf_mod, "model_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(leaf_mod, "model_audio_prices_tiered", lambda _p, _m: {})
    monkeypatch.setattr(leaf_mod, "openrouter_live_media_card", lambda _p, _m: None)
    monkeypatch.setattr(leaf_mod, "litellm_media_card", lambda _p, _m: None)

    save_media_overrides(
        with_media_override(
            EMPTY_MEDIA_OVERRIDES,
            OR_REF,
            MEDIA_OPERATION_IMAGE_GENERATE,
            MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False)),
        )
    )
    # Runtime allows confirmed-free OR slug even with COST_ESTIMATION_ENABLED=false.
    enforce_media_policy(
        with_media_override(
            EMPTY_MEDIA_OVERRIDES,
            OR_REF,
            MEDIA_OPERATION_IMAGE_GENERATE,
            MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False)),
        ),
        _attempt(
            "open_router", OR_MODEL, MEDIA_OPERATION_IMAGE_GENERATE, {"prompt": "hi"}
        ),
        settings=settings,
    )
    client = TestClient(create_test_app(settings), client=("127.0.0.1", 50000))
    resp = client.post(
        "/admin/api/media/overrides/preview",
        json={
            "modelRef": OR_REF,
            "operation": MEDIA_OPERATION_IMAGE_GENERATE,
            "params": {"prompt": "hi"},
            "override": {"policy": {"allow_paid": False}},
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["policy_check"]["allowed"] is True

    # Paid model MUST still be BLOCKED in BOTH runtime and preview even when
    # COST_ESTIMATION_ENABLED=false and COST_ESTIMATION_MODE=reported_only!
    paid_card = MediaRateCard(source="litellm", per_image=0.05)
    monkeypatch.setattr(rp_mod, "litellm_media_card", lambda _p, _m: paid_card)
    monkeypatch.setattr(leaf_mod, "litellm_media_card", lambda _p, _m: paid_card)
    monkeypatch.setattr(or_mod, "openrouter_live_catalogue", lambda _s: None)
    monkeypatch.setattr(leaf_mod, "openrouter_live_catalogue", lambda _s: None)
    settings_paid = _settings(
        monkeypatch,
        tmp_path,
        COST_ESTIMATION_ENABLED="false",
        COST_ESTIMATION_MODE="reported_only",
        COST_SOURCE_LITELLM_ENABLED="true",
    )
    with pytest.raises(ExecutionFailure):
        enforce_media_policy(
            with_media_override(
                EMPTY_MEDIA_OVERRIDES,
                GEMINI_IMAGE,
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaOperationOverride(policy=MediaPolicyOverride(allow_paid=False)),
            ),
            _attempt(
                "gemini",
                "gemini-2.5-flash-image",
                MEDIA_OPERATION_IMAGE_GENERATE,
                {"prompt": "hi"},
            ),
            settings=settings_paid,
        )
    client_paid = TestClient(
        create_test_app(settings_paid), client=("127.0.0.1", 50000)
    )
    resp_paid = client_paid.post(
        "/admin/api/media/overrides/preview",
        json={
            "modelRef": GEMINI_IMAGE,
            "operation": MEDIA_OPERATION_IMAGE_GENERATE,
            "params": {"prompt": "hi"},
            "override": {"policy": {"allow_paid": False}},
        },
    )
    assert resp_paid.status_code == 200, resp_paid.text
    assert resp_paid.json()["policy_check"]["allowed"] is False

    # Also test build_media_plan leaves behavior unchanged when no policy is set.
    no_policy_plan = build_media_plan(
        settings_paid,
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        model=GEMINI_IMAGE,
        params={"prompt": "hi"},
        overrides_doc=EMPTY_MEDIA_OVERRIDES,
    )
    assert no_policy_plan["policy_check"] == {"allowed": True, "reason": None}
