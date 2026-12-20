"""Admin API for incoming client session preservation (8.91.0, PR-3).

``POST /admin/api/cache-affinity`` and the custom-provider routes carry the
``incoming`` opt-in: off by default on every card, refused (422) for the §4.2
protected providers exactly as every other generic field, accepted for
Command Code's generic affinity fields only (its session header stays owned),
and round-tripped on custom cards.
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from my_claude_code.config.affinity_policy import PROTECTED_AFFINITY_PROVIDERS
from my_claude_code.config.paths import affinity_policy_path
from my_claude_code.config.provider_registry import get_provider_registry
from tests.api.support import create_test_app, runtime_for_app

KEY = "sk-affinity-incoming-" + "a" * 24

PROTECTED = (
    "chatgpt_oauth",
    "openai",
    "anthropic_oauth",
    "antigravity_oauth",
    "opencode",
    "opencode_go",
    "mistral_vibe",
    "mistral",
    "anthropic",
)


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


def _stored_policies() -> dict[str, Any]:
    path = affinity_policy_path()
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get("providers", {})


def _post_policy(client: TestClient, **payload: Any):
    return client.post("/admin/api/cache-affinity", json=payload)


def _create_custom(client: TestClient, **extra: Any):
    return client.post(
        "/admin/api/custom-providers",
        json={
            "display_name": "Incoming House",
            "base_url": "https://incoming.example/v1",
            "api_key": KEY,
            **extra,
        },
    )


# ------------------------------------------------------------- card payloads --


def test_every_card_reports_incoming_false_by_default(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    body = client.get("/admin/api/config").json()
    statuses = {entry["provider_id"]: entry for entry in body["provider_status"]}
    assert len(statuses) >= 60
    for entry in statuses.values():
        assert entry["cache_affinity_policy"]["incoming"] is False, entry["provider_id"]
    assert set(PROTECTED) <= set(PROTECTED_AFFINITY_PROVIDERS)


# ------------------------------------------------------------- save a policy --


def test_saving_incoming_true_round_trips_through_the_shared_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    saved = _post_policy(client, provider_id="groq", mode="both", incoming=True)
    assert saved.status_code == 200, saved.text
    block = saved.json()["cache_affinity_policy"]
    assert block["incoming"] is True
    assert block["mode"] == "both"
    assert _stored_policies() == {"groq": {"mode": "both", "incoming": True}}

    statuses = {
        entry["provider_id"]: entry
        for entry in client.get("/admin/api/config").json()["provider_status"]
    }
    assert statuses["groq"]["cache_affinity_policy"]["incoming"] is True

    # Turning it off drops the key from the document; the mode stays.
    off = _post_policy(client, provider_id="groq", mode="both", incoming=False)
    assert off.status_code == 200, off.text
    assert off.json()["cache_affinity_policy"]["incoming"] is False
    assert _stored_policies() == {"groq": {"mode": "both"}}

    # Setting the toggle on while the mode is off persists the opt-in alone.
    idle = _post_policy(client, provider_id="groq", mode="off", incoming=True)
    assert idle.status_code == 200, idle.text
    assert idle.json()["cache_affinity_policy"]["incoming"] is True
    assert _stored_policies() == {"groq": {"incoming": True}}

    # Clearing the mode and leaving incoming absent resets the whole row.
    cleared = _post_policy(client, provider_id="groq", mode="off")
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["cache_affinity_policy"]["incoming"] is False
    assert _stored_policies() == {}


def test_a_save_without_incoming_leaves_it_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    saved = _post_policy(client, provider_id="groq", mode="header", header_name="X-H")
    assert saved.status_code == 200, saved.text
    assert saved.json()["cache_affinity_policy"]["incoming"] is False
    assert _stored_policies() == {"groq": {"mode": "header", "header_name": "X-H"}}


# ------------------------------------------------------- protected providers --


@pytest.mark.parametrize("provider_id", PROTECTED)
def test_a_protected_provider_refuses_incoming_with_422(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, provider_id: str
) -> None:
    client = _app(monkeypatch, tmp_path)
    refused = _post_policy(client, provider_id=provider_id, mode="both", incoming=True)
    assert refused.status_code == 422, refused.text
    assert "protected" in refused.json()["detail"]
    assert _stored_policies() == {}
    statuses = {
        entry["provider_id"]: entry
        for entry in client.get("/admin/api/config").json()["provider_status"]
    }
    block = statuses[provider_id]["cache_affinity_policy"]
    assert block["status"] == "protected"
    assert block["editable"] is False
    assert block["incoming"] is False


def test_commandcode_accepts_incoming_for_its_affinity_fields_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    saved = _post_policy(
        client,
        provider_id="commandcode",
        mode="both",
        header_name="X-Cmd-Aff",
        incoming=True,
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["cache_affinity_policy"]["incoming"] is True
    refused = _post_policy(
        client,
        provider_id="commandcode",
        mode="both",
        session_header="x-session-id",
        incoming=True,
    )
    assert refused.status_code == 422, refused.text
    assert "COMMANDCODE_SESSION_IDENTITY" in refused.json()["detail"]


# ---------------------------------------------------------- custom providers --


def test_custom_provider_create_patch_and_route_carry_incoming(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    created = _create_custom(
        client,
        cache_affinity="both",
        cache_affinity_header_name="X-Custom-Aff",
        cache_affinity_body_key="custom_key",
        cache_affinity_session_header="x-session-id",
        cache_affinity_incoming=True,
    )
    assert created.status_code == 200, created.text
    body = created.json()
    provider_id = body["provider_id"]
    block = body["cache_affinity_policy"]
    assert block["incoming"] is True
    assert block["editable"] is True
    assert _stored_policies() == {
        provider_id: {
            "header_name": "X-Custom-Aff",
            "body_key": "custom_key",
            "session_header": "x-session-id",
            "incoming": True,
        }
    }

    # A patch of the toggle alone is a real update and does not lose the names.
    off = client.patch(
        f"/admin/api/custom-providers/{provider_id}",
        json={"cache_affinity_incoming": False},
    )
    assert off.status_code == 200, off.text
    assert off.json()["cache_affinity_policy"]["incoming"] is False
    assert _stored_policies()[provider_id] == {
        "header_name": "X-Custom-Aff",
        "body_key": "custom_key",
        "session_header": "x-session-id",
    }
    entry = get_provider_registry().get(provider_id)
    assert entry is not None
    assert entry.cache_affinity == "both"

    # Default create with no incoming stores no incoming key.
    other = _create_custom(
        client,
        display_name="Incoming Plain",
        cache_affinity="header",
    )
    assert other.status_code == 200, other.text
    other_id = other.json()["provider_id"]
    assert other.json()["cache_affinity_policy"]["incoming"] is False
    assert other_id not in _stored_policies()

    # The unified route edits the custom card's opt-in too.
    via_route = _post_policy(
        client, provider_id=provider_id, mode="both", incoming=True
    )
    assert via_route.status_code == 200, via_route.text
    assert via_route.json()["cache_affinity_policy"]["incoming"] is True
    assert _stored_policies()[provider_id]["incoming"] is True

    deleted = client.delete(f"/admin/api/custom-providers/{provider_id}")
    assert deleted.status_code == 200, deleted.text
    assert provider_id not in _stored_policies()
