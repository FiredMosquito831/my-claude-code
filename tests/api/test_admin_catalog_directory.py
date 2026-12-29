"""Offline read-only tests for GET /admin/api/catalog-directory (PR-D6)."""

import threading
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_custom_routes
from my_claude_code.config.provider_registry import ProviderRegistry
from my_claude_code.providers.runtime import litellm_prices, models_dev
from tests.api.support import create_test_app, runtime_for_app

_ENV_KEYS = ("FCC_ENV_FILE", "MCC_ENV_FILE")


def _write_models_dev(path: Path, payload: dict[str, Any]) -> Path:
    models_dev.write_models_dev_cache(payload, path=path)
    return path


def _write_litellm(path: Path, payload: dict[str, Any]) -> Path:
    litellm_prices.write_litellm_cache(payload, path=path)
    return path


def _seed_caches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    include_models_dev: bool = True,
    include_litellm: bool = True,
) -> tuple[Path, Path]:
    md_path = tmp_path / "cache" / "models-dev.json"
    ll_path = tmp_path / "cache" / "litellm-prices.json"
    monkeypatch.setattr(models_dev, "models_dev_cache_path", lambda: md_path)
    monkeypatch.setattr(litellm_prices, "litellm_cache_path", lambda: ll_path)
    if include_models_dev:
        _write_models_dev(
            md_path,
            {
                "acme": {
                    "name": "Acme AI",
                    "api": "https://api.acme.example/v1",
                    "models": {
                        "acme-chat": {
                            "type": "chat",
                            "modalities": {"input": ["text"], "output": ["text"]},
                        },
                        "acme-img": {
                            "type": "image",
                            "modalities": {"input": ["text"], "output": ["image"]},
                        },
                        "acme-old": {
                            "type": "chat",
                            "status": "deprecated",
                            "modalities": {"input": ["text"], "output": ["text"]},
                        },
                    },
                },
                "textonly": {
                    "name": "Text Only Lab",
                    "api": "https://textonly.example/v1",
                    "models": {
                        "text-1": {
                            "type": "chat",
                            "modalities": {"input": ["text"], "output": ["text"]},
                        }
                    },
                },
            },
        )
    if include_litellm:
        _write_litellm(
            ll_path,
            {
                "fal-ai/flux/dev": {
                    "litellm_provider": "fal_ai",
                    "mode": "image_generation",
                    "supported_output_modalities": ["image"],
                },
                "fal-ai/wan": {
                    "litellm_provider": "fal_ai",
                    "mode": "video_generation",
                    "supported_output_modalities": ["video"],
                },
                "fal-ai/chat": {
                    "litellm_provider": "fal_ai",
                    "mode": "chat",
                    "supported_output_modalities": ["text"],
                },
                "pure-chat/alpha": {
                    "litellm_provider": "pure_chat",
                    "mode": "chat",
                    "supported_output_modalities": ["text"],
                },
            },
        )
    return md_path, ll_path


def _make_app(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    registry: ProviderRegistry | None = None,
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for key in _ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    app = create_test_app()
    runtime = runtime_for_app(app)
    reg = (
        registry if registry is not None else ProviderRegistry(tmp_path / "custom.json")
    )
    monkeypatch.setattr(
        runtime,
        "reload_providers",
        AsyncMock(return_value={"ok": True, "model_count": 0}),
    )
    monkeypatch.setattr(runtime, "cached_model_ids", lambda: {})
    monkeypatch.setattr(
        runtime, "probe_custom_provider_dialect", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        runtime, "probe_custom_provider_media", AsyncMock(return_value={})
    )
    app.dependency_overrides[admin_custom_routes.get_custom_provider_registry] = (
        lambda: reg
    )
    return app, reg


def test_catalog_directory_requires_loopback_admin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _seed_caches(monkeypatch, tmp_path)
    app, _ = _make_app(monkeypatch, tmp_path)
    remote = TestClient(app, client=("203.0.113.10", 51234))
    response = remote.get("/admin/api/catalog-directory")
    assert response.status_code == 403


def test_catalog_directory_lists_offline_with_media_counts_and_runs_off_loop(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _seed_caches(monkeypatch, tmp_path)

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("catalog-directory must never perform outbound HTTP")

    monkeypatch.setattr(httpx.AsyncClient, "get", _forbid_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", _forbid_network)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _forbid_network)

    real_snapshot = admin_custom_routes.catalog_directory_snapshot
    worker_threads: list[int] = []

    def _recording_snapshot() -> dict[str, Any]:
        worker_threads.append(threading.get_ident())
        return real_snapshot()

    monkeypatch.setattr(
        admin_custom_routes, "catalog_directory_snapshot", _recording_snapshot
    )

    app, _ = _make_app(monkeypatch, tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))
    caller_thread = threading.get_ident()
    response = client.get("/admin/api/catalog-directory")
    assert response.status_code == 200
    body = response.json()

    assert worker_threads and worker_threads[0] != caller_thread
    assert body["sources_available"] == {"models_dev": True, "litellm": True}
    assert body["total"] == 4
    assert "hybrid" in body["available_discovery_modes"]

    by_key = {(row["source"], row["id"]): row for row in body["providers"]}
    acme = by_key[("models_dev", "acme")]
    assert acme["name"] == "Acme AI"
    assert acme["base_url"] == "https://api.acme.example/v1"
    assert acme["model_count"] == 3
    assert acme["media_count"] == 1
    assert acme["active_model_count"] == 2
    assert acme["deprecated_count"] == 1
    assert acme["models_dev_bucket"] == "acme"
    assert acme["litellm_provider"] is None
    assert acme["discovery_mode"] == "models_dev"

    fal = by_key[("litellm", "fal_ai")]
    assert fal["name"] == "fal_ai"
    assert fal["base_url"] is None
    assert fal["model_count"] == 3
    assert fal["media_count"] == 2
    assert fal["models_dev_bucket"] is None
    assert fal["litellm_provider"] == "fal_ai"
    assert fal["discovery_mode"] == "litellm"


def test_catalog_directory_filters_q_source_and_media_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _seed_caches(monkeypatch, tmp_path)
    app, _ = _make_app(monkeypatch, tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))

    by_url = client.get("/admin/api/catalog-directory?q=TEXTONLY.EXAMPLE").json()
    assert [row["id"] for row in by_url["providers"]] == ["textonly"]

    only_md = client.get("/admin/api/catalog-directory?source=models_dev").json()
    assert {row["source"] for row in only_md["providers"]} == {"models_dev"}
    assert only_md["total"] == 2

    only_ll = client.get("/admin/api/catalog-directory?source=litellm").json()
    assert {row["source"] for row in only_ll["providers"]} == {"litellm"}
    assert only_ll["total"] == 2

    media_only = client.get("/admin/api/catalog-directory?media_only=true").json()
    assert [row["id"] for row in media_only["providers"]] == ["fal_ai", "acme"]
    assert media_only["total"] == 2

    invalid = client.get("/admin/api/catalog-directory?source=bogus")
    assert invalid.status_code == 422


def test_catalog_directory_reports_honest_missing_sources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _seed_caches(monkeypatch, tmp_path, include_models_dev=False, include_litellm=False)
    app, _ = _make_app(monkeypatch, tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))
    body = client.get("/admin/api/catalog-directory").json()
    assert body["sources_available"] == {"models_dev": False, "litellm": False}
    assert body["providers"] == []
    assert body["total"] == 0

    _seed_caches(monkeypatch, tmp_path, include_models_dev=True, include_litellm=False)
    partial = client.get("/admin/api/catalog-directory").json()
    assert partial["sources_available"] == {"models_dev": True, "litellm": False}
    assert partial["total"] == 2


def test_custom_provider_create_and_clear_catalog_fields(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _seed_caches(monkeypatch, tmp_path)
    app, registry = _make_app(monkeypatch, tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))

    created = client.post(
        "/admin/api/custom-providers",
        json={
            "display_name": "Fal Demo",
            "base_url": "https://queue.fal.run",
            "api_key": "fal-test-12345678",
            "models_dev_bucket": "acme",
            "litellm_provider": "fal_ai",
            "discovery_mode": "litellm",
        },
    )
    assert created.status_code == 200
    data = created.json()
    assert data["models_dev_bucket"] == "acme"
    assert data["litellm_provider"] == "fal_ai"
    assert data["discovery_mode"] == "litellm"

    entry = registry.get(data["provider_id"])
    assert entry is not None
    assert entry.models_dev_bucket == "acme"
    assert entry.litellm_provider == "fal_ai"
    assert entry.discovery_mode == "litellm"

    cleared = client.patch(
        f"/admin/api/custom-providers/{data['provider_id']}",
        json={
            "models_dev_bucket": "",
            "litellm_provider": "",
            "discovery_mode": "live_listing",
        },
    )
    assert cleared.status_code == 200
    after = cleared.json()
    assert after["models_dev_bucket"] is None
    assert after["litellm_provider"] is None
    assert after["discovery_mode"] == "live_listing"


def test_r09_catalog_directory_snapshot_caches_and_invalidates(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import os
    from datetime import date

    from my_claude_code.providers.runtime import discovery

    md_path, ll_path = _seed_caches(monkeypatch, tmp_path)
    discovery.reset_catalog_directory_cache()
    md_calls = 0
    ll_calls = 0
    real_md = models_dev.list_models_dev_catalog_providers
    real_ll = litellm_prices.list_litellm_catalog_providers

    def _counting_md(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal md_calls
        md_calls += 1
        return real_md(*args, **kwargs)

    def _counting_ll(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        nonlocal ll_calls
        ll_calls += 1
        return real_ll(*args, **kwargs)

    monkeypatch.setattr(models_dev, "list_models_dev_catalog_providers", _counting_md)
    monkeypatch.setattr(litellm_prices, "list_litellm_catalog_providers", _counting_ll)

    first = discovery.catalog_directory_snapshot(
        models_dev_path=md_path, litellm_path=ll_path, today=date(2026, 12, 29)
    )
    assert (md_calls, ll_calls) == (1, 1)

    # Mutate returned snapshot to confirm callers cannot poison the cache.
    first["models_dev"].clear()
    first["counts"]["models_dev_providers"] = 999
    first["sources_available"]["models_dev"] = False

    second = discovery.catalog_directory_snapshot(
        models_dev_path=md_path, litellm_path=ll_path, today=date(2026, 12, 29)
    )
    assert (md_calls, ll_calls) == (1, 1)
    assert second["counts"]["models_dev_providers"] == 2
    assert second["sources_available"]["models_dev"] is True

    # Changing date invalidates the memo (LiteLLM deprecation checks depend on today).
    discovery.catalog_directory_snapshot(
        models_dev_path=md_path, litellm_path=ll_path, today=date(2026, 12, 30)
    )
    assert (md_calls, ll_calls) == (2, 2)

    # Touching source mtime invalidates the memo cleanly.
    st = md_path.stat()
    os.utime(md_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    discovery.catalog_directory_snapshot(
        models_dev_path=md_path, litellm_path=ll_path, today=date(2026, 12, 30)
    )
    assert (md_calls, ll_calls) == (3, 3)

    # Replacing source file with different size invalidates even if same mtime.
    _write_models_dev(
        md_path,
        {
            "onlyone": {
                "name": "Only One",
                "api": "https://onlyone.example/v1",
                "models": {"m1": {"type": "chat"}},
            }
        },
    )
    st_after = md_path.stat()
    os.utime(md_path, ns=(st_after.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    fourth = discovery.catalog_directory_snapshot(
        models_dev_path=md_path, litellm_path=ll_path, today=date(2026, 12, 30)
    )
    assert (md_calls, ll_calls) == (4, 4)
    assert fourth["counts"]["models_dev_providers"] == 1


def test_na5_config_bootstrap_serves_all_discovery_modes_without_js_literal(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from my_claude_code.config.constants import DISCOVERY_MODES

    _seed_caches(monkeypatch, tmp_path)
    app, _ = _make_app(monkeypatch, tmp_path)
    client = TestClient(app, client=("127.0.0.1", 50000))
    resp = client.get("/admin/api/config")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["available_discovery_modes"] == list(DISCOVERY_MODES)
    assert "hybrid" in body["available_discovery_modes"]
    assert len(body["available_discovery_modes"]) == 5

    admin_js = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "my_claude_code"
        / "api"
        / "admin_static"
        / "admin.js"
    ).read_text(encoding="utf-8")
    assert '"hybrid"' not in admin_js
    assert "'hybrid'" not in admin_js
    assert (
        "state.catalogDirectoryDiscoveryModes = config.available_discovery_modes;"
        in admin_js
    )


def test_r09_prefill_defaults_to_live_listing_and_load_uses_abort_controller() -> None:
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    assert node is not None
    admin_js = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "my_claude_code"
        / "api"
        / "admin_static"
        / "admin.js"
    ).read_text(encoding="utf-8")

    def extract(name: str) -> str:
        for prefix in (f"async function {name}(", f"function {name}("):
            start = admin_js.find(prefix)
            if start != -1:
                break
        else:
            raise AssertionError(f"{name} not found")
        brace = admin_js.find("{", start)
        depth = 0
        for idx in range(brace, len(admin_js)):
            if admin_js[idx] == "{":
                depth += 1
            elif admin_js[idx] == "}":
                depth -= 1
                if depth == 0:
                    return admin_js[start : idx + 1]
        raise AssertionError(f"Unclosed {name}")

    script = f"""
{extract("catalogPrefillPayload")}
{extract("loadCatalogDirectory")}
const withUrl = catalogPrefillPayload({{
  source: "models_dev",
  id: "fireworks",
  name: "Fireworks AI",
  base_url: "https://api.fireworks.ai/inference/v1",
  models_dev_bucket: "fireworks",
  litellm_provider: "fireworks_ai",
  discovery_mode: "models_dev",
}});
const offlineOnly = catalogPrefillPayload({{
  source: "litellm",
  id: "fal_ai",
  name: "fal_ai",
  base_url: null,
  models_dev_bucket: null,
  litellm_provider: "fal_ai",
  discovery_mode: "litellm",
}});
const statusEl = {{ textContent: "" }};
const listEl = {{ textContent: "" }};
const byId = (id) => {{
  if (id === "catalogDirectoryStatus") return statusEl;
  if (id === "catalogDirectoryList") return listEl;
  if (id === "catalogDirectorySearch") return {{ value: "fire" }};
  if (id === "catalogDirectoryMediaOnly") return {{ checked: false }};
  return null;
}};
const state = {{
  catalogDirectoryLoadId: 0,
  catalogDirectorySource: "all",
  catalogDirectoryAbortController: null,
  catalogDirectoryDiscoveryModes: null,
}};
const signals = [];
let resolveSecond;
const api = (url, opts) => {{
  signals.push(opts && opts.signal);
  if (signals.length === 1) {{
    return new Promise((_, reject) => {{
      opts.signal.addEventListener("abort", () => {{
        const err = new Error("Aborted");
        err.name = "AbortError";
        reject(err);
      }});
    }});
  }}
  return new Promise((resolve) => {{ resolveSecond = resolve; }});
}};
let rendered = null;
const renderCatalogDirectoryRows = (p) => {{ rendered = p; }};
(async () => {{
  const p1 = loadCatalogDirectory();
  const p2 = loadCatalogDirectory();
  const firstAborted = signals[0] ? signals[0].aborted : false;
  const secondAbortedBefore = signals[1] ? signals[1].aborted : false;
  resolveSecond({{ providers: [], total: 0, available_discovery_modes: ["live_listing", "models_dev", "litellm", "manual_only", "hybrid"] }});
  await Promise.all([p1, p2]);
  process.stdout.write(JSON.stringify({{
    withUrl,
    offlineOnly,
    firstAborted,
    secondAbortedBefore,
    statusAfterAbort: statusEl.textContent,
    modeCount: state.catalogDirectoryDiscoveryModes ? state.catalogDirectoryDiscoveryModes.length : 0,
  }}));
}})();
"""
    proc = subprocess.run(
        [node, "-e", script], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout)
    assert out["withUrl"]["discovery_mode"] == "live_listing"
    assert out["withUrl"]["models_dev_bucket"] == "fireworks"
    assert out["withUrl"]["litellm_provider"] == "fireworks_ai"
    assert out["offlineOnly"]["discovery_mode"] == "litellm"
    assert out["firstAborted"] is True
    assert out["secondAbortedBefore"] is False
    assert "Could not load" not in out["statusAfterAbort"]
    assert out["modeCount"] == 5
