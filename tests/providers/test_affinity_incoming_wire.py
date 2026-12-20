"""Incoming client session preservation on the wire (8.91.0, PR-3).

One shared policy store row with ``incoming: true`` replaces MCC's digest in
the configured affinity header / body field / session header with the
validated inbound client session id, for that provider only, on the surfaces
that accept the field. ``incoming`` false (the default) is the existing digest
-- byte-identical to v8.90.0 across the 22-case baseline. An invalid or
oversized inbound value falls back to the digest; the raw value never appears
in the wire record, the body summary or error text.
"""

import asyncio
import hashlib
import json
from typing import Any

import httpx
import pytest

from my_claude_code.config.affinity_policy import (
    AffinityPolicy,
    load_affinity_policies,
    reset_affinity_policy_cache,
    save_affinity_policies,
)
from my_claude_code.config.paths import affinity_policy_path
from my_claude_code.config.provider_registry import ProviderRegistry
from my_claude_code.config.settings import Settings
from my_claude_code.core.client_fingerprint import install_fingerprint
from my_claude_code.core.diagnostics import (
    redact_sensitive_error_text,
    redact_sensitive_error_text_bounded,
    register_sensitive_values,
    reset_sensitive_values,
)
from my_claude_code.core.wire_capture import _WIRE_TRACE, install_wire_trace
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.openai_chat import OpenAIChatProvider
from my_claude_code.providers.runtime.factory import _instantiate_leaf
from tests.providers import test_affinity_policy_wire as policy_wire

BASELINE = policy_wire.BASELINE
ROOT_SESSION = policy_wire.ROOT_SESSION
REDACTED = "<redacted>"


def _digest(*, header: str | None = None, text: str | None = None) -> str:
    """The MCC digest for one seed, computed independently of the code."""
    if header is not None:
        seed = f"header:{header[:256]}"
    else:
        assert text is not None
        seed = f"messages:{text}"
    return (
        "mcc-aff-"
        + hashlib.sha256(("mcc:cache-affinity:v1:" + seed).encode("utf-8")).hexdigest()[
            :32
        ]
    )


def _capture_with_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
    headers: dict[str, str],
    provider_id: str,
    door: str,
) -> dict[str, Any]:
    monkeypatch.setattr(policy_wire, "FINGERPRINT", headers)
    captured = asyncio.run(policy_wire._capture(provider_id, door))
    assert len(captured) == 1
    return captured[0]


# ------------------------------------------------------------ default-off eq --


@pytest.mark.parametrize("case", sorted(BASELINE["doors"]))
def test_the_default_off_baseline_replays_byte_identically(case: str) -> None:
    """incoming off (no policy): byte-identical to the v8.90.0 baseline."""
    provider_id, door = case.split(":", 1)
    custom_surfaces = (
        ("chat_completions", "responses", "messages")
        if provider_id == "custom_probe"
        else ()
    )
    captured = asyncio.run(
        policy_wire._capture(provider_id, door, custom_surfaces=custom_surfaces)
    )
    assert len(captured) == 1
    assert policy_wire._shape(captured[0]) == BASELINE["doors"][case]


def test_a_stored_incoming_false_policy_is_the_digest_baseline() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both",
                header_name="X-My-Affinity",
                body_key="my_cache_key",
                session_header="x-session-id",
                incoming=False,
            )
        }
    )
    captured = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    base = BASELINE["doors"]["groq:chat"]
    digest = policy_wire._expected_digest()

    assert digest != ROOT_SESSION
    assert captured["headers"]["x-my-affinity"] == digest
    assert captured["headers"]["x-session-id"] == digest
    assert captured["json"]["my_cache_key"] == digest
    assert ROOT_SESSION not in captured["headers"]["x-my-affinity"]
    assert set(captured["header_names"]) - set(base["header_names"]) == {
        "x-my-affinity",
        "x-session-id",
    }
    # Clearing the row restores the baseline exactly.
    save_affinity_policies({})
    restored = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    assert policy_wire._shape(restored) == base
    stripped = {k: v for k, v in captured["json"].items() if k != "my_cache_key"}
    assert stripped == restored["json"]


# --------------------------------------------------- incoming true: one diff --


def test_incoming_true_changes_only_the_opted_in_providers_configured_fields() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both",
                header_name="X-Inc-Aff",
                body_key="inc_key",
                session_header="x-session-id",
                incoming=True,
            )
        }
    )
    groq = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    base = BASELINE["doors"]["groq:chat"]

    # Only the configured header(s) and the configured body key change.
    assert set(groq["header_names"]) - set(base["header_names"]) == {
        "x-inc-aff",
        "x-session-id",
    }
    assert set(base["header_names"]) <= set(groq["header_names"])
    assert groq["headers"]["x-inc-aff"] == ROOT_SESSION
    assert groq["headers"]["x-session-id"] == ROOT_SESSION
    assert groq["json"]["inc_key"] == ROOT_SESSION
    assert "prompt_cache_key" not in groq["json"]
    assert groq["path"] == base["path"]

    # Every other provider's bytes are untouched.
    deepseek = asyncio.run(policy_wire._capture("deepseek", "chat"))[0]
    assert policy_wire._shape(deepseek) == BASELINE["doors"]["deepseek:chat"]

    # Removing the configured body key leaves the baseline body fields, and
    # clearing the row restores the baseline byte for byte.
    stripped = {k: v for k, v in groq["json"].items() if k != "inc_key"}
    save_affinity_policies({})
    cleared = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    assert policy_wire._shape(cleared) == base
    assert stripped == cleared["json"]


def test_the_same_value_is_sent_on_header_and_body_when_both_are_configured() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(mode="both", incoming=True),
        }
    )
    captured = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    assert captured["headers"]["x-affinity"] == ROOT_SESSION
    assert captured["json"]["prompt_cache_key"] == ROOT_SESSION
    assert (
        captured["headers"]["x-affinity"]
        == captured["json"]["prompt_cache_key"]
        == ROOT_SESSION
    )


def test_incoming_true_reaches_the_responses_door_header_and_body() -> None:
    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both",
                header_name="X-Res-Aff",
                body_key="responses_cache_key",
                session_header="x-session-id",
                incoming=True,
            )
        }
    )
    entry = asyncio.run(policy_wire._capture("inferhub", "responses"))[0]
    assert entry["headers"]["x-res-aff"] == ROOT_SESSION
    assert entry["headers"]["x-session-id"] == ROOT_SESSION
    assert entry["json"]["responses_cache_key"] == ROOT_SESSION
    assert "prompt_cache_key" not in entry["json"]
    assert "x-affinity" not in entry["headers"]
    # The provider's Chat surface uses the same policy and the same value.
    chat = asyncio.run(policy_wire._capture("inferhub", "chat"))[0]
    assert chat["json"]["responses_cache_key"] == ROOT_SESSION
    assert chat["headers"]["x-res-aff"] == ROOT_SESSION


def test_the_messages_door_gets_the_headers_and_never_a_body_field() -> None:
    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both",
                header_name="X-Res-Aff",
                body_key="responses_cache_key",
                session_header="x-session-id",
                incoming=True,
            )
        }
    )
    messages = asyncio.run(policy_wire._capture("inferhub", "messages-transport"))[0]
    base = BASELINE["doors"]["inferhub:messages-transport"]
    assert messages["headers"]["x-res-aff"] == ROOT_SESSION
    assert messages["headers"]["x-session-id"] == ROOT_SESSION
    assert "responses_cache_key" not in messages["json"]
    assert "prompt_cache_key" not in messages["json"]
    # No body field is declared for the Anthropic Messages surface: the body
    # bytes stay the baseline's.
    assert policy_wire._shape(messages)["body_sha256"] == base["body_sha256"]


def test_a_session_header_alone_carries_the_incoming_value() -> None:
    save_affinity_policies(
        {"groq": AffinityPolicy(session_header="x-session-id", incoming=True)}
    )
    captured = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    base = BASELINE["doors"]["groq:chat"]
    assert set(captured["header_names"]) - set(base["header_names"]) == {"x-session-id"}
    assert captured["headers"]["x-session-id"] == ROOT_SESSION
    assert "prompt_cache_key" not in captured["json"]
    assert "x-affinity" not in captured["headers"]


# ------------------------------------------------- invalid -> digest fallback --


def test_an_invalid_incoming_header_falls_back_to_the_digest_on_the_wire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both",
                header_name="X-Inc-Aff",
                body_key="inc_key",
                session_header="x-session-id",
                incoming=True,
            )
        }
    )
    captured = _capture_with_fingerprint(
        monkeypatch,
        {
            "x-claude-code-session-id": "null",
            "user-agent": "opencode/1.18.30",
            "x-opencode-session": policy_wire.OPENCODE_SESSION,
        },
        "groq",
        "chat",
    )
    digest = _digest(header="null")
    assert captured["headers"]["x-inc-aff"] == digest
    assert captured["headers"]["x-session-id"] == digest
    assert captured["json"]["inc_key"] == digest
    assert captured["headers"]["x-inc-aff"] != "null"


def test_an_overlong_incoming_header_is_refused_not_forwarded_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    long_value = "s" * 300
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-Inc-Aff", body_key="inc_key", incoming=True
            )
        }
    )
    captured = _capture_with_fingerprint(
        monkeypatch,
        {
            "x-claude-code-session-id": long_value,
            "user-agent": "opencode/1.18.30",
            "x-opencode-session": policy_wire.OPENCODE_SESSION,
        },
        "groq",
        "chat",
    )
    # The existing affinity seed cuts the header at 256 characters; the
    # forwarded value is that seed's digest, never the raw 300-char id and
    # never an unhashed 256-char prefix.
    digest = _digest(header=long_value)
    assert captured["headers"]["x-inc-aff"] == digest
    assert captured["json"]["inc_key"] == digest
    assert long_value not in json.dumps(captured["headers"])
    assert long_value[:256] != captured["headers"]["x-inc-aff"]


def test_a_metadata_source_reaches_the_wire(monkeypatch: pytest.MonkeyPatch) -> None:
    # No inbound session header at all: metadata.session_id supplies the same
    # value to header and body.
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-Inc-Aff", body_key="inc_key", incoming=True
            )
        }
    )
    monkeypatch.setattr(
        policy_wire,
        "FINGERPRINT",
        {"user-agent": "curl/8.0"},
    )
    meta_value = "33333333-4444-4555-8666-777777777777"
    request = policy_wire._request(policy_wire.PROBE_MODEL)
    request = request.model_copy(update={"metadata": {"session_id": meta_value}})
    # Drive one real Chat request through the provider with that request.
    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(policy_wire._recording_handler(captured))
    )
    owner = policy_wire._instantiate("groq")
    install_fingerprint({"user-agent": "curl/8.0"})
    try:
        owner._client._client = mock_http
        asyncio.run(policy_wire._drain(owner.stream_response(request)))
        asyncio.run(owner.cleanup())
    finally:
        install_fingerprint(None)
        asyncio.run(mock_http.aclose())
    entry = captured[0]
    assert entry["headers"]["x-inc-aff"] == meta_value
    assert entry["json"]["inc_key"] == meta_value


# ------------------------------------------------------------------- redaction --


def test_the_forwarded_value_never_appears_in_the_wire_record() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both",
                header_name="X-Inc-Aff",
                body_key="inc_key",
                session_header="x-session-id",
                incoming=True,
            )
        }
    )
    trace = install_wire_trace()
    try:
        captured = asyncio.run(policy_wire._capture("groq", "chat"))[0]
    finally:
        _WIRE_TRACE.set(None)

    assert captured["headers"]["x-inc-aff"] == ROOT_SESSION
    assert captured["json"]["inc_key"] == ROOT_SESSION
    record = trace.requests[0]
    params_text = json.dumps(record.params, default=str)
    assert ROOT_SESSION not in params_text
    assert ROOT_SESSION not in record.body_json
    # The header name is kept; the value is the redaction marker.
    assert record.params["cache_affinity"] == {"X-Inc-Aff": REDACTED}
    assert record.params["inc_key"] == REDACTED
    assert json.loads(record.body_json)["inc_key"] == REDACTED


def test_the_responses_wire_record_redacts_the_forwarded_value() -> None:
    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both",
                header_name="X-Res-Aff",
                body_key="responses_cache_key",
                incoming=True,
            )
        }
    )
    trace = install_wire_trace()
    try:
        asyncio.run(policy_wire._capture("inferhub", "responses"))
    finally:
        _WIRE_TRACE.set(None)
    record = trace.requests[0]
    assert ROOT_SESSION not in json.dumps(record.params, default=str)
    assert ROOT_SESSION not in record.body_json
    assert record.params["cache_affinity"] == {"X-Res-Aff": REDACTED}
    assert record.params["responses_cache_key"] == REDACTED


def test_incoming_false_wire_record_still_carries_the_digest() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-Inc-Aff", body_key="inc_key"
            )
        }
    )
    digest = policy_wire._expected_digest()
    trace = install_wire_trace()
    try:
        asyncio.run(policy_wire._capture("groq", "chat"))
    finally:
        _WIRE_TRACE.set(None)
    record = trace.requests[0]
    assert record.params["cache_affinity"] == {"X-Inc-Aff": digest}
    assert record.params["inc_key"] == digest


def test_a_registered_incoming_value_is_redacted_from_diagnostic_text() -> None:
    reset_sensitive_values()
    message = f"upstream refused prompt_cache_key={ROOT_SESSION} for model m"
    # Nothing registered: the text is unchanged (existing behaviour).
    assert redact_sensitive_error_text(message) == message
    register_sensitive_values((ROOT_SESSION,))
    cleaned = redact_sensitive_error_text(message)
    assert ROOT_SESSION not in cleaned
    assert REDACTED in cleaned


def test_a_short_registered_value_is_redacted_as_a_whole_token_only() -> None:
    reset_sensitive_values()
    register_sensitive_values(("ab",))
    assert redact_sensitive_error_text("about the table") == "about the table"
    assert redact_sensitive_error_text('bad session "ab" seen') == (
        'bad session "<redacted>" seen'
    )


def test_the_bounded_redactor_applies_registered_values() -> None:
    reset_sensitive_values()
    register_sensitive_values((ROOT_SESSION,))
    short = "error: " + ROOT_SESSION + " " + ("y" * 70_000)
    bounded = redact_sensitive_error_text_bounded(short, 800)
    assert ROOT_SESSION not in bounded
    assert REDACTED in bounded
    # A cap so close to the scan prefix that a value could straddle the cut
    # falls back to redacting the whole body.
    big = ("a" * (64 * 1024 - 5)) + ROOT_SESSION
    whole = redact_sensitive_error_text_bounded(big, 64 * 1024)
    assert ROOT_SESSION not in whole


# ------------------------------------------------ protected / command code --


def test_protected_providers_ignore_a_smuggled_incoming_row() -> None:
    path = affinity_policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "mistral": {"mode": "both", "incoming": True},
                    "mistral_vibe": {"mode": "both", "incoming": True},
                    "opencode": {"mode": "both", "incoming": True},
                    "opencode_go": {"mode": "both", "incoming": True},
                }
            }
        ),
        encoding="utf-8",
    )
    reset_affinity_policy_cache()
    assert load_affinity_policies(path) == {}
    for case in (
        "mistral:chat",
        "mistral:responses",
        "mistral_vibe:chat",
        "opencode:chat",
        "opencode:responses",
        "opencode:messages-transport",
        "opencode_go:responses",
    ):
        provider_id, door = case.split(":", 1)
        captured = asyncio.run(policy_wire._capture(provider_id, door))[0]
        assert policy_wire._shape(captured) == BASELINE["doors"][case], case


def test_commandcode_keeps_its_own_session_header_with_incoming_on() -> None:
    save_affinity_policies(
        {
            "commandcode": AffinityPolicy(
                mode="both",
                header_name="X-Cmd-Aff",
                body_key="cmd_cache_key",
                incoming=True,
            )
        }
    )
    digest = policy_wire._expected_digest()
    chat = asyncio.run(policy_wire._capture("commandcode", "chat"))[0]
    # Its dedicated CommandCode-Session-Id keeps PR-0's source (the digest
    # when no CommandCode-Session-Id arrived); the generic affinity outputs
    # carry the preserved incoming id.
    assert chat["headers"]["commandcode-session-id"] == digest
    assert chat["headers"]["x-cmd-aff"] == ROOT_SESSION
    assert chat["json"]["cmd_cache_key"] == ROOT_SESSION

    responses = asyncio.run(policy_wire._capture("commandcode", "responses"))[0]
    assert responses["headers"]["commandcode-session-id"] == digest
    assert responses["headers"]["x-cmd-aff"] == ROOT_SESSION
    assert responses["json"]["cmd_cache_key"] == ROOT_SESSION

    for door in ("messages-transport", "messages-native"):
        messages = asyncio.run(policy_wire._capture("commandcode", door))[0]
        base = BASELINE["doors"][f"commandcode:{door}"]
        assert messages["headers"]["commandcode-session-id"] == digest
        assert messages["headers"]["x-cmd-aff"] == ROOT_SESSION
        assert policy_wire._shape(messages)["body_sha256"] == base["body_sha256"]


# --------------------------------------------------------- custom provider --


def test_a_custom_provider_carries_its_stored_incoming_opt_in() -> None:
    registry = ProviderRegistry()
    entry = registry.add(
        display_name="Incoming Custom",
        base_url="https://incoming.example.invalid/v1",
        api_keys=("sk-custom-" + "c" * 24,),
        cache_affinity="both",
    )
    descriptor = registry.descriptor_for(entry)
    save_affinity_policies(
        {
            entry.provider_id: AffinityPolicy(
                header_name="X-Custom-Inc",
                body_key="incoming_key",
                session_header="x-session-id",
                incoming=True,
            )
        }
    )
    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(policy_wire._recording_handler(captured))
    )
    settings = Settings.model_validate({})
    install_fingerprint(policy_wire.FINGERPRINT)
    try:
        leaf = _instantiate_leaf(
            descriptor,
            ProviderConfig(
                api_key=entry.api_keys[0],
                base_url=entry.base_url,
                rate_limit=100,
                rate_window=60,
                max_concurrency=5,
            ),
            settings,
            policy_wire._limiter(),
        )
        assert isinstance(leaf, OpenAIChatProvider)
        leaf._client._client = mock_http
        asyncio.run(
            policy_wire._drain(
                leaf.stream_response(policy_wire._request(policy_wire.PROBE_MODEL))
            )
        )
        asyncio.run(leaf.cleanup())
    finally:
        install_fingerprint(None)
        asyncio.run(mock_http.aclose())

    chat = captured[0]
    assert chat["headers"]["x-custom-inc"] == ROOT_SESSION
    assert chat["headers"]["x-session-id"] == ROOT_SESSION
    assert chat["json"]["incoming_key"] == ROOT_SESSION
    assert "prompt_cache_key" not in chat["json"]
