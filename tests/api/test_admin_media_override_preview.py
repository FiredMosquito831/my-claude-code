"""Tests for ``POST /admin/api/media/overrides/preview`` and pricing summary (8.109.0)."""

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.config.media_overrides import (
    EMPTY_MEDIA_OVERRIDES,
    MediaOperationOverride,
    load_media_overrides,
    reset_media_overrides_cache,
    save_media_overrides,
    with_media_override,
)
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app

GEMINI_IMAGE = "gemini/gemini-2.5-flash-image"
TOGETHER_IMAGE = "together/black-forest-labs/FLUX.1-schnell"
GEMINI_VIDEO = "gemini/veo-3.1-generate-preview"


def _settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **values: str
) -> Settings:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    reset_media_overrides_cache()
    base = {
        "GEMINI_API_KEY": "gm-" + "a" * 40,
        "TOGETHER_API_KEY": "tg-" + "b" * 40,
        "MODEL_IMAGE": GEMINI_IMAGE,
        "MODEL_IMAGE_FALLBACKS": TOGETHER_IMAGE,
        "MODEL_VIDEO": GEMINI_VIDEO,
    }
    base.update(values)
    return Settings.model_validate(base)


def _local_client(settings: Settings) -> TestClient:
    return TestClient(create_test_app(settings), client=("127.0.0.1", 50000))


def _forbid_outbound_http(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block outbound HTTP without breaking Starlette TestClient."""

    async def _boom_async(self, *args, **kwargs):
        raise AssertionError(f"Unexpected outbound AsyncClient call: {args!r}")

    def _boom_transport(self, request):
        raise AssertionError(f"Unexpected outbound HTTP request: {request.url}")

    monkeypatch.setattr(httpx.AsyncClient, "get", _boom_async)
    monkeypatch.setattr(httpx.AsyncClient, "send", _boom_async)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _boom_transport)


def test_preview_requires_loopback_admin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    remote = TestClient(create_test_app(settings), client=("203.0.113.42", 50000))

    resp = remote.post(
        "/admin/api/media/overrides/preview",
        json={"modelRef": GEMINI_IMAGE, "operation": "image_generate"},
    )
    assert resp.status_code == 403


def test_preview_zero_network_and_does_not_persist_draft_override(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    # Seed a saved override on disk to prove preview overlays without mutating it.
    save_media_overrides(
        with_media_override(
            EMPTY_MEDIA_OVERRIDES,
            GEMINI_IMAGE,
            "image_generate",
            MediaOperationOverride(
                param_defaults={"aspect_ratio": "1:1"},
            ),
        )
    )
    overrides_file = tmp_path / "media_overrides.json"
    before_bytes = overrides_file.read_bytes()

    client = _local_client(settings)
    resp = client.post(
        "/admin/api/media/overrides/preview",
        json={
            "modelRef": GEMINI_IMAGE,
            "operation": "image_generate",
            "params": {"prompt": "a red cube", "aspect_ratio": "16:9"},
            "override": {
                "preferredSurface": "gemini_generate_content_image",
                "pinSurface": True,
                "forceParams": {"aspect_ratio": "9:16"},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()

    assert body["model_selected"] == GEMINI_IMAGE
    assert body["provider"] == "gemini"
    assert body["surface"] == "gemini_generate_content_image"
    assert body["surface_source"] == "operator"
    assert body["driver_id"]
    assert body["encoding"]
    assert body["input_media_transport"]
    assert body["translated_params"]["aspect_ratio"] == "9:16"
    assert any(
        item.get("from") == "aspect_ratio" and item.get("reason") == "override_force"
        for item in body["adaptation_report"]["mapped"]
    )
    assert body["policy_check"]["allowed"] is True
    assert body["estimated_cost"]["usd"] is None
    assert body["estimated_cost"]["source"] == "unpriced"
    assert isinstance(body["warnings"], list)

    # Disk file and in-memory saved overrides remain untouched.
    assert overrides_file.read_bytes() == before_bytes
    saved = load_media_overrides().for_model(GEMINI_IMAGE)["image_generate"]
    assert saved.force_params == {}
    assert dict(saved.param_defaults) == {"aspect_ratio": "1:1"}


def test_preview_allow_paid_false_fails_closed_when_unpriced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    client = _local_client(settings)

    resp = client.post(
        "/admin/api/media/overrides/preview",
        json={
            "modelRef": GEMINI_IMAGE,
            "operation": "image_generate",
            "params": {"prompt": "a red cube"},
            "override": {
                "policy": {"allow_paid": False},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["estimated_cost"]["usd"] is None
    assert body["estimated_cost"]["source"] == "unpriced"
    assert body["policy_check"]["allowed"] is False
    assert "allow_paid=false" in (body["policy_check"]["reason"] or "")
    assert not (tmp_path / "media_overrides.json").exists()


def test_preview_rejects_invalid_model_and_operation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    client = _local_client(settings)

    bad_model = client.post(
        "/admin/api/media/overrides/preview",
        json={"modelRef": "deepseek/deepseek-chat", "operation": "image_generate"},
    )
    assert bad_model.status_code == 404

    bad_op = client.post(
        "/admin/api/media/overrides/preview",
        json={"modelRef": GEMINI_IMAGE, "operation": "bogus_op"},
    )
    assert bad_op.status_code == 400


def test_admin_media_models_includes_honest_pricing_badge(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    client = _local_client(settings)

    resp = client.get("/admin/api/media/models")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    row = next(item for item in payload["models"] if item["model_ref"] == GEMINI_IMAGE)
    pricing = row["pricing"]
    assert pricing["state"] == "unpriced"
    assert pricing["label"] == "unpriced — no source"
    assert "$0.00" not in pricing["label"]
    assert pricing["rate_usd"] is None
    assert json.dumps(pricing)


@pytest.mark.parametrize(
    "bad_override",
    [
        {"preferredSurface": 123},
        {"surface": 789},
        {"encoding": 456},
        {"pinSurface": "yes"},
        {"paramDefaults": "bad"},
        {"forceParams": [1, 2]},
        {"unsetParams": "size"},
        {"capabilityOverrides": "bad"},
        {"preferredInputMode": 42},
        {"asyncMode": True},
        {"policy": [1, 2]},
    ],
)
def test_preview_rejects_malformed_override_field_types_with_4xx(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    bad_override: dict[str, object],
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    client = TestClient(
        create_test_app(settings),
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    )

    resp = client.post(
        "/admin/api/media/overrides/preview",
        json={
            "modelRef": GEMINI_IMAGE,
            "operation": "image_generate",
            "override": bad_override,
        },
    )
    assert resp.status_code in (400, 422), (bad_override, resp.status_code, resp.text)


def test_preview_accepts_snake_case_draft_override_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    _forbid_outbound_http(monkeypatch)
    client = _local_client(settings)

    resp = client.post(
        "/admin/api/media/overrides/preview",
        json={
            "modelRef": GEMINI_IMAGE,
            "operation": "image_generate",
            "params": {"prompt": "hi", "size": "1024x1024"},
            "override": {
                "preferred_surface": "gemini_generate_content_image",
                "pin_surface": True,
                "param_defaults": {"aspect_ratio": "1:1"},
                "force_params": {"quality": "high"},
                "unset_params": ["size"],
                "policy": {"allow_paid": True},
            },
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["surface"] == "gemini_generate_content_image"
    assert "size" not in body["translated_params"]
    assert body["translated_params"]["aspect_ratio"] == "1:1"
    assert body["translated_params"]["quality"] == "high"


def test_first_card_rate_scopes_to_operation_and_avoids_alphabetical_tier(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from my_claude_code.api import admin_media_routes as amr
    from my_claude_code.application.media_cost import MediaRateCard

    # Speech-only row must NEVER inherit per_image rate.
    img_only = MediaRateCard(source="litellm", per_image=0.05)
    assert amr._first_card_rate(img_only, ["speech"]) == (None, None)
    assert amr._first_card_rate(img_only, ["transcribe"]) == (None, None)
    assert amr._first_card_rate(img_only, ["video_create"]) == (None, None)
    assert amr._first_card_rate(img_only, ["ocr"]) == (None, None)

    # Alphabetical "hd" ($0.08) must NOT beat "standard" ($0.04).
    tiered = MediaRateCard(
        source="litellm", per_image_by_tier={"hd": 0.08, "standard": 0.04}
    )
    rate, unit = amr._first_card_rate(tiered, ["image_generate"])
    assert rate == 0.04
    assert unit is not None
    assert "standard" in unit
    assert "hd+" not in unit

    # Non-standard tier names pick lowest rate, never alphabetical.
    custom_tiers = MediaRateCard(
        source="litellm", per_image_by_tier={"alpha_ultra": 0.12, "zeta_base": 0.03}
    )
    low_rate, low_unit = amr._first_card_rate(custom_tiers, ["image_generate"])
    assert low_rate == 0.03
    assert low_unit is not None
    assert "zeta_base" in low_unit

    # Summary badge shows range honestly when tiers differ, never "$0.00".
    settings = _settings(monkeypatch, tmp_path, COST_SOURCE_LITELLM_ENABLED="true")
    monkeypatch.setattr(amr, "media_rate_cards", lambda *_a, **_kw: (tiered,))
    summary = amr._media_pricing_summary(
        "openai", "dall-e-3", settings=settings, operations=["image_generate"]
    )
    assert summary["state"] == "priced"
    assert summary["rate_usd"] == 0.04
    assert "$0.04" in summary["label"]
    assert "$0.08" in summary["label"]
    assert "standard" in summary["label"]
    assert "$0.00" not in summary["label"]
