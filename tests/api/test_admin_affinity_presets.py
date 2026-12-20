"""The admin API echo of the cache-affinity presets (8.90.0, PR-2).

The preset rows ride on the existing config payload's
``cache_affinity_validation`` block (once per payload, beside the refusal
rules the page already mirrors) -- there is no parallel route, nothing is
stored, and reading the echo never changes a saved policy or a provider's
outbound configuration. The rows themselves are pure data from
``config/affinity_presets.py``.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_DEFAULT_HEADER_NAME,
    AFFINITY_POLICY_MODES,
)
from my_claude_code.config.affinity_presets import (
    AFFINITY_PRESET_SECTIONS,
    AFFINITY_PRESETS,
    AFFINITY_PRESETS_BY_ID,
    affinity_preset_support_labels,
    affinity_presets_payload,
)
from my_claude_code.config.paths import affinity_policy_path
from tests.api.support import create_test_app, runtime_for_app

KEY = "sk-preset-custom-" + "a" * 24
ECHO_KEYS = {
    "id",
    "label",
    "mode",
    "section",
    "header_name",
    "body_key",
    "session_header",
    "support",
    "note",
}


def _app(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    app = create_test_app()
    runtime = runtime_for_app(app)
    monkeypatch.setattr(runtime, "reload_providers", AsyncMock(return_value={}))
    monkeypatch.setattr(runtime, "cached_model_ids", lambda: {})
    monkeypatch.setattr(
        runtime, "probe_custom_provider_dialect", AsyncMock(return_value={})
    )
    return TestClient(app, client=("127.0.0.1", 50000))


def _stored_bytes() -> bytes:
    path = affinity_policy_path()
    return path.read_bytes() if path.exists() else b""


def _post_policy(client: TestClient, **payload: Any):
    return client.post("/admin/api/cache-affinity", json=payload)


def _create_custom(client: TestClient, **extra: Any):
    return client.post(
        "/admin/api/custom-providers",
        json={
            "display_name": "Preset House",
            "base_url": "https://preset.example/v1",
            "api_key": KEY,
            **extra,
        },
    )


# ----------------------------------------------------------- the API echo ---


def test_the_config_payload_echoes_the_presets_beside_the_validation_rules(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    response = client.get("/admin/api/config")
    assert response.status_code == 200, response.text
    body = response.json()

    validation = body["cache_affinity_validation"]
    presets = validation["available_affinity_presets"]
    assert presets == affinity_presets_payload()
    assert validation["preset_support_labels"] == affinity_preset_support_labels()
    for entry in presets:
        assert set(entry) == ECHO_KEYS
        assert entry["support"] in ("documented", "observed", "unverified")
        assert entry["note"]
        assert entry["label"]
        assert entry["section"] in AFFINITY_PRESET_SECTIONS
        if entry["section"] == "cache":
            assert entry["mode"] in AFFINITY_POLICY_MODES
            assert entry["mode"] != "off"
        else:
            assert entry["mode"] is None
    ids = [entry["id"] for entry in presets]
    assert len(ids) == len(set(ids))
    assert {
        "commandcode",
        "mistral",
        "openai_compatible",
        "generic_session",
        "session_affinity",
        "codex_session",
        "generic_cache",
        "session_id_underscore",
        "deepseek_harness",
        "x_claude_code_session",
        "agent_session",
        "recommended_both",
    } <= set(ids)
    assert "provider-session-id" not in ids
    by_id = {entry["id"]: entry for entry in presets}
    assert by_id["recommended_both"]["mode"] == "both"
    assert by_id["recommended_both"]["section"] == "cache"
    assert by_id["openai_compatible"]["mode"] == "body"
    assert by_id["generic_cache"]["mode"] == "header"
    assert by_id["mistral"]["mode"] == "both"
    assert (
        by_id["x_claude_code_session"]["session_header"] == "x-claude-code-session-id"
    )
    assert by_id["agent_session"]["session_header"] == "agent-session-id"
    for session_id in (
        "commandcode",
        "generic_session",
        "session_affinity",
        "codex_session",
        "session_id_underscore",
        "deepseek_harness",
        "x_claude_code_session",
        "agent_session",
    ):
        assert by_id[session_id]["section"] == "session"
        assert by_id[session_id]["mode"] is None

    # The echo is once per payload, not repeated on every provider card.
    statuses = {entry["provider_id"]: entry for entry in body["provider_status"]}
    assert len(statuses) >= 60
    for entry in statuses.values():
        assert "available_affinity_presets" not in entry["cache_affinity_policy"]

    # Two reads return the same pure data.
    again = client.get("/admin/api/config").json()
    assert again["cache_affinity_validation"]["available_affinity_presets"] == presets


def test_the_echo_is_pure_data_and_changes_no_store_when_none_exists(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    assert not affinity_policy_path().exists()
    for _ in range(2):
        body = client.get("/admin/api/config").json()
        assert body["cache_affinity_validation"]["available_affinity_presets"]
    # Reading the presets never creates or rewrites the policy document.
    assert not affinity_policy_path().exists()


def test_a_stored_custom_policy_survives_the_presets_and_a_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    saved = _post_policy(
        client,
        provider_id="groq",
        mode="both",
        header_name="X-Saved-Aff",
        body_key="saved_key",
        session_header="x-saved-session",
    )
    assert saved.status_code == 200, saved.text
    stored_before = _stored_bytes()
    assert json.loads(stored_before) == {
        "providers": {
            "groq": {
                "mode": "both",
                "header_name": "X-Saved-Aff",
                "body_key": "saved_key",
                "session_header": "x-saved-session",
            }
        }
    }

    # Reading the config (which now echoes the presets) changes nothing: the
    # stored custom policy is byte-identical and still reported on the card.
    body = client.get("/admin/api/config").json()
    assert body["cache_affinity_validation"]["available_affinity_presets"]
    assert _stored_bytes() == stored_before
    groq = {entry["provider_id"]: entry for entry in body["provider_status"]}["groq"][
        "cache_affinity_policy"
    ]
    assert groq["mode"] == "both"
    assert groq["header_name"] == "X-Saved-Aff"
    assert groq["body_key"] == "saved_key"
    assert groq["session_header"] == "x-saved-session"

    # A reload (a fresh app over the same config dir) still shows the saved
    # values, never a preset's.
    reloaded = _app(monkeypatch, tmp_path)
    body2 = reloaded.get("/admin/api/config").json()
    groq2 = {entry["provider_id"]: entry for entry in body2["provider_status"]}["groq"][
        "cache_affinity_policy"
    ]
    assert groq2["mode"] == "both"
    assert groq2["header_name"] == "X-Saved-Aff"
    assert groq2["body_key"] == "saved_key"
    assert groq2["session_header"] == "x-saved-session"
    assert _stored_bytes() == stored_before


def test_a_saved_custom_provider_policy_survives_the_presets_and_a_reload(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    created = _create_custom(
        client,
        cache_affinity="both",
        cache_affinity_header_name="X-Custom-Saved",
        cache_affinity_body_key="custom_saved_key",
        cache_affinity_session_header="x-custom-session",
    )
    assert created.status_code == 200, created.text
    provider_id = created.json()["provider_id"]
    stored_before = _stored_bytes()

    client.get("/admin/api/config")
    listed = client.get("/admin/api/custom-providers").json()["providers"]
    entry = {row["provider_id"]: row for row in listed}[provider_id]
    assert entry["cache_affinity"] == "both"
    assert entry["cache_affinity_policy"]["header_name"] == "X-Custom-Saved"
    assert entry["cache_affinity_policy"]["body_key"] == "custom_saved_key"
    assert entry["cache_affinity_policy"]["session_header"] == "x-custom-session"
    assert _stored_bytes() == stored_before

    reloaded = _app(monkeypatch, tmp_path)
    listed2 = reloaded.get("/admin/api/custom-providers").json()["providers"]
    entry2 = {row["provider_id"]: row for row in listed2}[provider_id]
    assert entry2["cache_affinity"] == "both"
    assert entry2["cache_affinity_policy"]["header_name"] == "X-Custom-Saved"
    assert entry2["cache_affinity_policy"]["body_key"] == "custom_saved_key"
    assert entry2["cache_affinity_policy"]["session_header"] == "x-custom-session"
    assert _stored_bytes() == stored_before


# ------------------------------------------- presets are valid policies ----


@pytest.mark.parametrize("preset", AFFINITY_PRESETS, ids=lambda p: p.id)
def test_every_preset_row_is_accepted_by_the_policy_route(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, preset: Any
) -> None:
    client = _app(monkeypatch, tmp_path)
    # 8.93.0: a cache-affinity row's own mode is posted as the form would
    # submit it; a session row (mode None) is posted with "both" as before.
    mode = preset.mode or "both"
    saved = _post_policy(
        client,
        provider_id="groq",
        mode=mode,
        header_name=preset.header_name or "",
        body_key=preset.body_key or "",
        session_header=preset.session_header or "",
    )
    assert saved.status_code == 200, saved.text
    block = saved.json()["cache_affinity_policy"]
    assert block["mode"] == mode
    assert block["header_name"] == (preset.header_name or AFFINITY_DEFAULT_HEADER_NAME)
    assert block["body_key"] == (preset.body_key or AFFINITY_DEFAULT_BODY_KEY)
    assert block["session_header"] == (preset.session_header or "")
    # The stored row is the preset's defined values only (defaults dropped).
    stored = json.loads(_stored_bytes())["providers"]["groq"]
    expected: dict[str, str] = {"mode": mode}
    if (
        preset.header_name is not None
        and preset.header_name != AFFINITY_DEFAULT_HEADER_NAME
    ):
        expected["header_name"] = preset.header_name
    if preset.body_key is not None and preset.body_key != AFFINITY_DEFAULT_BODY_KEY:
        expected["body_key"] = preset.body_key
    if preset.session_header is not None:
        expected["session_header"] = preset.session_header
    assert stored == expected


def test_a_protected_provider_still_refuses_a_preset_shaped_write(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    mistral = AFFINITY_PRESETS_BY_ID["mistral"]
    refused = _post_policy(
        client,
        provider_id="mistral",
        mode="both",
        header_name=mistral.header_name,
        body_key=mistral.body_key,
    )
    assert refused.status_code == 422
    assert _stored_bytes() == b""
