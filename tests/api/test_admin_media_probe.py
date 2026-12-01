"""API tests for loopback media dialect probing routes and learned-fact integration (8.80.0)."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
from fastapi.testclient import TestClient

from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.providers.recovery import (
    FACT_MEDIA_ENCODING_REFUSED,
    FACT_MEDIA_ENDPOINT_SURFACE,
    FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_PARAM_REQUIRED,
    learned_fact_store,
    reset_learned_fact_store,
)
from tests.api.support import create_test_app, runtime_for_app

KEY = "sk-probe-" + "a" * 24


def _setup_app(
    monkeypatch,
    tmp_path: Path,
    *,
    cached_models: dict[str, frozenset[str]] | None = None,
):
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    reset_learned_fact_store()
    app = create_test_app()
    runtime = runtime_for_app(app)
    monkeypatch.setattr(runtime, "reload_providers", AsyncMock(return_value={}))
    monkeypatch.setattr(runtime, "cached_model_ids", lambda: cached_models or {})
    monkeypatch.setattr(
        runtime, "probe_custom_provider_dialect", AsyncMock(return_value={})
    )
    return app, runtime


def test_media_probe_routes_require_loopback(monkeypatch, tmp_path: Path) -> None:
    app, _ = _setup_app(monkeypatch, tmp_path)
    remote = TestClient(app, client=("192.0.2.50", 50000))

    resp1 = remote.post("/admin/api/custom-providers/custom_x/media-probe", json={})
    resp2 = remote.post(
        "/admin/api/media/probe", json={"model_ref": "gemini/veo-3.1-generate-preview"}
    )
    assert resp1.status_code == 403
    assert resp2.status_code == 403


def test_create_custom_provider_quiet_media_probe_is_non_fatal(
    monkeypatch, tmp_path: Path
) -> None:
    app, runtime = _setup_app(
        monkeypatch,
        tmp_path,
        cached_models={"custom_agnes": frozenset({"agnes-video-2.5"})},
    )
    monkeypatch.setattr(
        runtime,
        "probe_custom_provider_media",
        AsyncMock(side_effect=RuntimeError("upstream offline")),
    )
    client = TestClient(app, client=("127.0.0.1", 50000))
    res = client.post(
        "/admin/api/custom-providers",
        json={
            "display_name": "Agnes",
            "base_url": "https://agnes.example/v1",
            "api_key": KEY,
            "media_operations": ["video"],
        },
    )
    assert res.status_code == 200, res.text
    assert res.json()["media_operations"] == ["video"]
    assert res.json()["media_dialect_label"] == "unknown (not probed)"


def test_custom_provider_media_probe_updates_entry_and_persists_facts(
    monkeypatch, tmp_path: Path
) -> None:
    app, _ = _setup_app(
        monkeypatch,
        tmp_path,
        cached_models={"custom_agnes": frozenset({"agnes-video-2.5"})},
    )

    def handler(request: httpx.Request) -> httpx.Response:
        ctype = request.headers.get("content-type", "")
        if ctype.startswith("multipart/form-data"):
            return httpx.Response(
                400,
                json={"error": {"message": "multipart/form-data is not supported"}},
            )
        body = json.loads(request.content)
        if "size" in body:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "aspect_ratio",
                        "message": "aspect_ratio must be one of 16:9, 9:16",
                    }
                },
            )
        return httpx.Response(
            400,
            json={
                "code": "invalid_request",
                "message": "mode is required",
                "data": {"param": "mode"},
            },
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("proxy", None)
        return orig_client(transport=transport, **kwargs)

    monkeypatch.setattr(
        "my_claude_code.providers.media.media_probe.httpx.AsyncClient",
        mock_client,
    )
    monkeypatch.setattr(
        "my_claude_code.providers.media.media_probe.bound_socks_handshake",
        lambda c: c,
    )

    client = TestClient(app, client=("127.0.0.1", 50000))
    created = client.post(
        "/admin/api/custom-providers",
        json={
            "display_name": "Agnes",
            "base_url": "https://agnes.example/v1",
            "api_key": KEY,
            "media_operations": ["video"],
        },
    )
    assert created.status_code == 200, created.text
    created_body = created.json()
    assert created_body["media_probe_status"] == "learned"
    assert "json-only" in created_body["media_dialect_label"]

    # Explicit POST /admin/api/custom-providers/{id}/media-probe also works and updates entry.
    probed = client.post(
        "/admin/api/custom-providers/custom_agnes/media-probe",
        json={},
    )
    assert probed.status_code == 200, probed.text
    body = probed.json()
    assert body["probe"]["status"] == "learned"
    assert body["media_probe_status"] == "learned"
    assert "json-only" in body["media_dialect_summary"]

    stored = get_provider_registry().get("custom_agnes")
    assert stored is not None
    assert stored.media_probe_status == "learned"

    facts = learned_fact_store().all_facts()
    kinds = {(f.fact_kind, f.detail): f.value for f in facts}
    assert kinds[(FACT_MEDIA_ENCODING_REFUSED, "video_create:multipart")] is True
    assert kinds[(FACT_MEDIA_PARAM_REQUIRED, "video_create:mode")] is True
    assert kinds[(FACT_MEDIA_PARAM_ENUM, "video_create:aspect_ratio")] == [
        "16:9",
        "9:16",
    ]


def test_custom_provider_media_probe_respects_masked_exit_refusal(
    monkeypatch, tmp_path: Path
) -> None:
    app, runtime = _setup_app(
        monkeypatch,
        tmp_path,
        cached_models={"custom_agnes": frozenset({"agnes-video-2.5"})},
    )
    registry = get_provider_registry()
    registry.add(
        display_name="Agnes",
        base_url="https://agnes.example/v1",
        api_keys=(KEY,),
        media_operations=["video"],
    )

    class _RefusedExit:
        proxy = None
        label = None
        refused = "Proxy chain refused direct exit."

    monkeypatch.setattr(
        "my_claude_code.runtime.application.masked_exit_for",
        lambda *a, **kw: _RefusedExit(),
    )

    client = TestClient(app, client=("127.0.0.1", 50000))
    resp = client.post(
        "/admin/api/custom-providers/custom_agnes/media-probe",
        json={},
    )
    assert resp.status_code == 200
    assert resp.json()["probe"]["status"] == "not_sent"
    assert "Proxy chain refused" in resp.json()["probe"]["detail"]

    resp_model = client.post(
        "/admin/api/media/probe",
        json={"modelRef": "custom_agnes/agnes-video-2.5"},
    )
    assert resp_model.status_code == 200
    assert resp_model.json()["probe"]["status"] == "not_sent"
    assert "Proxy chain refused" in resp_model.json()["probe"]["detail"]
    assert runtime.learned_facts_by_model() == {}


def test_media_model_probe_returns_refreshed_ladders_and_facts_and_forget_clears(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza" + "x" * 35)
    monkeypatch.setenv("MODEL_VIDEO", "gemini/veo-3.1-generate-preview")
    app, _ = _setup_app(monkeypatch, tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/videos"):
            return httpx.Response(404, json={"error": {"message": "Not found"}})
        return httpx.Response(
            400,
            json={
                "error": {
                    "param": "aspect_ratio",
                    "message": "aspect_ratio must be one of 16:9, 9:16",
                }
            },
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("proxy", None)
        return orig_client(transport=transport, **kwargs)

    monkeypatch.setattr(
        "my_claude_code.providers.media.media_probe.httpx.AsyncClient",
        mock_client,
    )
    monkeypatch.setattr(
        "my_claude_code.providers.media.media_probe.bound_socks_handshake",
        lambda c: c,
    )

    client = TestClient(app, client=("127.0.0.1", 50000))
    res = client.post(
        "/admin/api/media/probe",
        json={"modelRef": "gemini/veo-3.1-generate-preview"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["model_ref"] == "gemini/veo-3.1-generate-preview"
    assert body["probe"]["status"] == "learned"
    fact_kinds = {f["fact_kind"] for f in body["learned_facts"]}
    assert FACT_MEDIA_ENDPOINT_SURFACE in fact_kinds
    assert FACT_MEDIA_PARAM_ENUM in fact_kinds
    assert "endpoint_ladders" in body
    assert "overrides" in body
    assert "capability" in body

    # Verify Forget clears the probed facts via existing learned-fact route.
    forget_res = client.post(
        "/admin/api/model-admin/learned/forget",
        json={
            "providerId": "gemini",
            "modelId": "veo-3.1-generate-preview",
        },
    )
    assert forget_res.status_code == 200
    assert forget_res.json()["forgotten"] >= 2
    assert learned_fact_store().all_facts() == ()

    # Invalid inputs fail cleanly.
    bad_ref = client.post("/admin/api/media/probe", json={"modelRef": "no-slash"})
    assert bad_ref.status_code == 400
    bad_prov = client.post(
        "/admin/api/media/probe", json={"modelRef": "nonexistent/m1"}
    )
    assert bad_prov.status_code == 404
    bad_op = client.post(
        "/admin/api/media/probe",
        json={
            "modelRef": "gemini/veo-3.1-generate-preview",
            "operations": ["hologram"],
        },
    )
    assert bad_op.status_code == 400
