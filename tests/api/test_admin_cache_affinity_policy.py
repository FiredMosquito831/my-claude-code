"""Admin API for the shared cache-affinity / session policy (8.89.0).

The uniform control on every provider card: the policy block on each built-in
``provider_status[]`` entry and each custom-provider entry, the refusal rules
sent once per payload, and ``POST /admin/api/cache-affinity`` reading and
writing the shared document with backend validation (422, never a repair).
"""

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from my_claude_code.config.affinity_policy import (
    AFFINITY_POLICY_MODES,
    PROTECTED_AFFINITY_PROVIDERS,
)
from my_claude_code.config.paths import affinity_policy_path
from my_claude_code.config.provider_registry import get_provider_registry
from tests.api.support import create_test_app, runtime_for_app

KEY = "sk-affinity-custom-" + "a" * 24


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
            "display_name": "Affinity House",
            "base_url": "https://affinity.example/v1",
            "api_key": KEY,
            **extra,
        },
    )


# ------------------------------------------------------ payload on the cards --


def test_every_builtin_card_carries_the_uniform_policy_block(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    response = client.get("/admin/api/config")
    assert response.status_code == 200, response.text
    body = response.json()

    validation = body["cache_affinity_validation"]
    assert validation["modes"] == list(AFFINITY_POLICY_MODES)
    assert validation["defaults"] == {
        "header_name": "x-affinity",
        "body_key": "prompt_cache_key",
        "session_header": "",
    }
    assert "authorization" in validation["reserved_header_names"]
    assert "host" in validation["reserved_header_names"]
    assert "model" in validation["reserved_body_keys"]
    assert "commandcode-session-id" in validation["documented_session_headers"]
    assert validation["status_labels"]

    statuses = {entry["provider_id"]: entry for entry in body["provider_status"]}
    assert len(statuses) >= 60
    for entry in statuses.values():
        assert "cache_affinity_policy" in entry, entry["provider_id"]

    groq = statuses["groq"]["cache_affinity_policy"]
    assert groq["status"] == "supported"
    assert groq["editable"] is True
    assert groq["mode"] == "off"
    assert groq["header_name"] == "x-affinity"
    assert groq["body_key"] == "prompt_cache_key"
    assert groq["session_header"] == ""
    assert groq["incoming"] is False
    assert groq["protected"] is False
    assert groq["surfaces"] == ["chat_completions"]
    assert groq["surface_fields"] == {"chat_completions": ["body", "header", "session"]}
    assert groq["capabilities"] == {
        "header": "supported",
        "body": "supported",
        "session": "supported",
    }
    assert [mode["value"] for mode in groq["modes"]] == list(AFFINITY_POLICY_MODES)
    assert [mode["label"] for mode in groq["modes"]] == [
        "Off (default)",
        "Header only (x-affinity)",
        "Body only (prompt_cache_key)",
        "Both (prompt_cache_key + x-affinity)",
    ]


def test_protected_cards_show_a_readonly_summary_of_their_own_setting(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    body = client.get("/admin/api/config").json()
    statuses = {entry["provider_id"]: entry for entry in body["provider_status"]}
    fields = {field["key"]: field for field in body["fields"]}

    for provider_id in PROTECTED_AFFINITY_PROVIDERS:
        policy = statuses[provider_id]["cache_affinity_policy"]
        assert policy["status"] == "protected", provider_id
        assert policy["editable"] is False
        assert policy["protected"] is True
        assert policy["capabilities"] == {
            "header": "protected",
            "body": "protected",
            "session": "protected",
        }
        mechanism = policy["protected_mechanism"]
        assert mechanism["summary"] == policy["note"]
        assert len(mechanism["summary"]) > 20

    mistral = statuses["mistral"]["cache_affinity_policy"]["protected_mechanism"]
    assert mistral["setting"] == "MISTRAL_PROMPT_CACHE_AFFINITY"
    assert mistral["value"] == fields["MISTRAL_PROMPT_CACHE_AFFINITY"]["value"]
    chatgpt = statuses["chatgpt_oauth"]["cache_affinity_policy"]["protected_mechanism"]
    assert chatgpt["setting"] == "CHATGPT_OAUTH_SESSION_AFFINITY"
    opencode = statuses["opencode"]["cache_affinity_policy"]["protected_mechanism"]
    assert opencode["setting"] == "OPENCODE_CLIENT_IDENTITY"
    # anthropic owns a native protocol identity, no toggle of its own.
    assert (
        statuses["anthropic"]["cache_affinity_policy"]["protected_mechanism"]["setting"]
        == ""
    )


def test_commandcode_card_is_supported_with_its_session_header_owned(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    body = client.get("/admin/api/config").json()
    statuses = {entry["provider_id"]: entry for entry in body["provider_status"]}
    policy = statuses["commandcode"]["cache_affinity_policy"]

    assert policy["status"] == "supported"
    assert policy["editable"] is True
    assert policy["protected"] is False
    assert policy["capabilities"] == {
        "header": "supported",
        "body": "supported",
        "session": "protected",
    }
    assert policy["session_header_editable"] is False
    assert policy["session_header_owned_by"] == "COMMANDCODE_SESSION_IDENTITY"
    assert policy["surfaces"] == ["chat_completions", "responses", "messages"]
    assert policy["surface_fields"]["messages"] == ["header", "session"]


def test_a_multi_surface_provider_declares_body_only_where_it_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    body = client.get("/admin/api/config").json()
    statuses = {entry["provider_id"]: entry for entry in body["provider_status"]}
    policy = statuses["inferhub"]["cache_affinity_policy"]

    assert policy["surfaces"] == ["chat_completions", "messages", "responses"]
    assert policy["surface_fields"]["chat_completions"] == [
        "body",
        "header",
        "session",
    ]
    assert policy["surface_fields"]["responses"] == ["body", "header", "session"]
    assert policy["surface_fields"]["messages"] == ["header", "session"]


# -------------------------------------------------------------- save a policy --


def test_saving_a_builtin_policy_round_trips_through_the_shared_document(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    saved = _post_policy(
        client,
        provider_id="groq",
        mode="both",
        header_name="X-My-Affinity",
        body_key="my_cache_key",
        session_header="x-session-id",
    )
    assert saved.status_code == 200, saved.text
    block = saved.json()["cache_affinity_policy"]
    assert block["mode"] == "both"
    assert block["header_name"] == "X-My-Affinity"
    assert block["body_key"] == "my_cache_key"
    assert block["session_header"] == "x-session-id"

    assert _stored_policies() == {
        "groq": {
            "mode": "both",
            "header_name": "X-My-Affinity",
            "body_key": "my_cache_key",
            "session_header": "x-session-id",
        }
    }
    statuses = {
        entry["provider_id"]: entry
        for entry in client.get("/admin/api/config").json()["provider_status"]
    }
    groq = statuses["groq"]["cache_affinity_policy"]
    assert groq["mode"] == "both"
    assert groq["header_name"] == "X-My-Affinity"
    assert groq["modes"][3]["label"] == "Both (my_cache_key + X-My-Affinity)"

    cleared = _post_policy(
        client,
        provider_id="groq",
        mode="off",
        header_name="x-affinity",
        body_key="prompt_cache_key",
        session_header="",
    )
    assert cleared.status_code == 200, cleared.text
    assert _stored_policies() == {}
    statuses = {
        entry["provider_id"]: entry
        for entry in client.get("/admin/api/config").json()["provider_status"]
    }
    assert statuses["groq"]["cache_affinity_policy"]["mode"] == "off"


@pytest.mark.parametrize(
    "payload",
    [
        {"provider_id": "groq", "mode": "both", "header_name": "Authorization"},
        {"provider_id": "groq", "mode": "both", "header_name": "authorization"},
        {"provider_id": "groq", "mode": "header", "header_name": "x-opencode-session"},
        {
            "provider_id": "groq",
            "mode": "header",
            "header_name": "CommandCode-Session-Id",
        },
        {"provider_id": "groq", "mode": "header", "header_name": "bad name"},
        {"provider_id": "groq", "mode": "header", "header_name": "h" * 65},
        {"provider_id": "groq", "mode": "body", "body_key": "model"},
        {"provider_id": "groq", "mode": "body", "body_key": "metadata"},
        {"provider_id": "groq", "mode": "body", "body_key": "9bad"},
        {
            "provider_id": "groq",
            "mode": "off",
            "session_header": "x-opencode-request",
        },
        {"provider_id": "groq", "mode": "off", "session_header": "Cookie"},
        {"provider_id": "groq", "mode": "both", "incoming": "maybe"},
        {"provider_id": "mistral", "mode": "both"},
        {"provider_id": "mistral", "mode": "both", "incoming": True},
        {"provider_id": "chatgpt_oauth", "mode": "both"},
        {"provider_id": "commandcode", "mode": "off", "session_header": "x-session-id"},
    ],
)
def test_refused_policies_are_422_and_never_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, payload: dict[str, Any]
) -> None:
    client = _app(monkeypatch, tmp_path)
    response = _post_policy(client, **payload)
    assert response.status_code == 422, response.text
    assert _stored_policies() == {}


def test_an_unknown_provider_is_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    response = _post_policy(client, provider_id="not_a_provider", mode="both")
    assert response.status_code == 404
    assert _stored_policies() == {}


# ---------------------------------------------------------- custom providers --


def test_custom_provider_listing_carries_the_policy_block_and_validation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    created = _create_custom(client)
    assert created.status_code == 200, created.text
    block = created.json()["cache_affinity_policy"]
    assert block["status"] == "unknown_unverified"
    assert block["editable"] is True
    assert block["mode"] == "off"
    assert block["surfaces"] == ["chat_completions"]
    assert block["capabilities"] == {
        "header": "unknown_unverified",
        "body": "unknown_unverified",
        "session": "unknown_unverified",
    }
    assert "unverified" in block["note"].lower()
    listed = client.get("/admin/api/custom-providers").json()
    # The refusal rules ride on the config payload the page already loads;
    # the custom listing keeps its shape ({"providers": [...]}).
    assert "cache_affinity_validation" not in listed
    assert listed["providers"][0]["cache_affinity_policy"] == block


def test_a_messages_only_custom_card_marks_the_body_field_unsupported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    created = _create_custom(client, surfaces=["messages"])
    assert created.status_code == 200, created.text
    block = created.json()["cache_affinity_policy"]
    assert block["surfaces"] == ["messages"]
    assert block["capabilities"]["body"] == "unsupported"
    assert block["capabilities"]["header"] == "unknown_unverified"
    assert block["capabilities"]["session"] == "unknown_unverified"


def test_custom_create_patch_and_delete_share_the_policy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    created = _create_custom(
        client,
        cache_affinity="both",
        cache_affinity_header_name="X-Custom-Aff",
        cache_affinity_body_key="custom_key",
        cache_affinity_session_header="x-session-id",
    )
    assert created.status_code == 200, created.text
    body = created.json()
    provider_id = body["provider_id"]
    assert body["cache_affinity"] == "both"
    assert body["cache_affinity_policy"]["mode"] == "both"
    assert body["cache_affinity_policy"]["header_name"] == "X-Custom-Aff"
    assert body["cache_affinity_policy"]["body_key"] == "custom_key"
    assert body["cache_affinity_policy"]["session_header"] == "x-session-id"
    # The registry entry stays the mode authority; the shared row carries the
    # names only.
    entry = get_provider_registry().get(provider_id)
    assert entry is not None and entry.cache_affinity == "both"
    assert _stored_policies() == {
        provider_id: {
            "header_name": "X-Custom-Aff",
            "body_key": "custom_key",
            "session_header": "x-session-id",
        }
    }

    # A names-only PATCH is a real update (not "No updatable fields provided").
    patched = client.patch(
        f"/admin/api/custom-providers/{provider_id}",
        json={"cache_affinity_header_name": ""},
    )
    assert patched.status_code == 200, patched.text
    assert patched.json()["cache_affinity_policy"]["header_name"] == "x-affinity"
    assert _stored_policies()[provider_id] == {
        "body_key": "custom_key",
        "session_header": "x-session-id",
    }

    # A refused name is a 422 and changes nothing.
    refused = client.patch(
        f"/admin/api/custom-providers/{provider_id}",
        json={"cache_affinity_body_key": "messages"},
    )
    assert refused.status_code == 422
    assert _stored_policies()[provider_id]["body_key"] == "custom_key"

    refused_create = _create_custom(
        client,
        display_name="Bad Name House",
        cache_affinity="both",
        cache_affinity_header_name="Authorization",
    )
    assert refused_create.status_code == 422
    assert "bad_name_house" not in _stored_policies()

    # Deleting the provider clears its policy row.
    deleted = client.delete(f"/admin/api/custom-providers/{provider_id}")
    assert deleted.status_code == 200, deleted.text
    assert provider_id not in _stored_policies()


def test_the_unified_route_edits_a_custom_providers_policy_too(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    client = _app(monkeypatch, tmp_path)
    created = _create_custom(client)
    assert created.status_code == 200, created.text
    provider_id = created.json()["provider_id"]

    saved = _post_policy(
        client,
        provider_id=provider_id,
        mode="header",
        header_name="X-From-Route",
        body_key="",
        session_header="x-session-id",
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["cache_affinity_policy"]["mode"] == "header"
    assert saved.json()["cache_affinity_policy"]["status"] == "unknown_unverified"
    entry = get_provider_registry().get(provider_id)
    assert entry is not None and entry.cache_affinity == "header"
    assert _stored_policies()[provider_id] == {
        "header_name": "X-From-Route",
        "session_header": "x-session-id",
    }
