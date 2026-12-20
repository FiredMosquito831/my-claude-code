"""Incoming client session preservation: the policy field, its validator and
the source precedence (8.91.0, PR-3).

``incoming`` is an explicit per-provider opt-in, OFF by default: when on, the
value written into the configured affinity header / body field / session
header is the validated inbound client session id instead of the MCC digest,
and an absent or invalid incoming value falls back to that digest. Protected
§4.2 providers refuse it exactly as they refuse every other generic field.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.config.affinity_policy import (
    PROTECTED_AFFINITY_PROVIDERS,
    AffinityPolicy,
    affinity_names_policy,
    effective_affinity_policy,
    load_affinity_policies,
    normalize_affinity_policy,
    save_affinity_policies,
    write_affinity_policy_row,
)
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.client_fingerprint import (
    MAX_INCOMING_SESSION_CAPTURE_CHARS,
    current_incoming_session_id,
    incoming_session_id_from_headers,
    install_fingerprint,
)
from my_claude_code.providers.openai_chat import (
    CacheAffinitySpec,
    SessionIdentitySpec,
    profile_with_cache_affinity,
)
from my_claude_code.providers.openai_chat.cache_affinity import (
    apply_cache_affinity_body,
    cache_affinity_headers,
    resolve_affinity_digest,
    resolve_affinity_value,
    resolve_incoming_session_id,
    resolve_session_identity_value,
    valid_incoming_session_value,
)
from my_claude_code.providers.openai_chat.profiles import GENERIC_OPENAI_PROFILE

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

ROOT_SESSION = "6f1c9a3e-8b2d-4e71-9c05-2a7f4b1d8e33"
META_SESSION = "meta-session-1234-5678"
USER_TAIL = "tail-session-9f3a"


def _request(
    *, metadata: dict[str, Any] | None = None, text: str = "ping"
) -> MessagesRequest:
    return MessagesRequest(
        model="probe-model",
        max_tokens=64,
        messages=[Message(role="user", content=text)],
        system="Be brief.",
        stream=True,
        metadata=metadata,
    )


def _affinity(
    *, incoming: bool, mode: str = "both", body_key: str = "probe_cache_key"
) -> CacheAffinitySpec:
    return CacheAffinitySpec(
        header_name="X-Probe-Aff",
        send_body_key=mode in ("body", "both"),
        body_key=body_key,
        incoming=incoming,
    )


def _session(*, incoming: bool) -> SessionIdentitySpec:
    return SessionIdentitySpec(
        header_name="x-session-id",
        preserve_inbound=False,
        last_resort_uuid=False,
        incoming=incoming,
    )


# ------------------------------------------------------------ store round-trip --


def test_incoming_round_trips_through_the_shared_document(tmp_path: Path) -> None:
    path = tmp_path / "cache_affinity.json"
    policy = AffinityPolicy(mode="both", incoming=True)
    save_affinity_policies({"groq": policy}, path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw == {"providers": {"groq": {"mode": "both", "incoming": True}}}
    assert load_affinity_policies(path) == {"groq": policy}

    # The locked read-modify-write sets and clears the opt-in.
    write_affinity_policy_row("deepseek", AffinityPolicy(mode="header", incoming=True))
    loaded = load_affinity_policies()
    assert loaded["deepseek"] == AffinityPolicy(mode="header", incoming=True)
    assert loaded["deepseek"].incoming is True
    write_affinity_policy_row("deepseek", None)
    assert "deepseek" not in load_affinity_policies()


def test_incoming_defaults_off_and_is_not_written_when_false(tmp_path: Path) -> None:
    assert AffinityPolicy().incoming is False
    assert "incoming" not in AffinityPolicy().as_document()
    assert normalize_affinity_policy("groq", mode="both").incoming is False
    explicit_false = normalize_affinity_policy("groq", mode="both", incoming=False)
    assert explicit_false.incoming is False
    assert "incoming" not in explicit_false.as_document()

    path = tmp_path / "cache_affinity.json"
    save_affinity_policies({"groq": AffinityPolicy(mode="both", incoming=False)}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "providers": {"groq": {"mode": "both"}}
    }


def test_incoming_true_is_kept_on_the_document_even_with_nothing_else_on() -> None:
    # Turning the toggle on before choosing a mode persists the opt-in; the
    # policy is idle (sends nothing) until a mode or session header is set.
    policy = normalize_affinity_policy("groq", mode="off", incoming=True)
    assert policy.incoming is True
    assert policy.as_document() == {"incoming": True}
    assert policy.is_idle is True
    assert effective_affinity_policy("groq", policies={"groq": policy}) is None
    active = normalize_affinity_policy("groq", mode="both", incoming=True)
    assert active.is_idle is False
    assert effective_affinity_policy("groq", policies={"groq": active}) == active


def test_incoming_must_be_a_boolean() -> None:
    with pytest.raises(ValueError, match="incoming must be a boolean"):
        normalize_affinity_policy("groq", mode="both", incoming="yes")
    with pytest.raises(ValueError, match="incoming must be a boolean"):
        normalize_affinity_policy("groq", mode="both", incoming=1)


def test_a_lenient_load_reads_only_a_real_boolean_incoming(tmp_path: Path) -> None:
    path = tmp_path / "cache_affinity.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "groq": {"mode": "both", "incoming": True},
                    "deepseek": {"mode": "both", "incoming": "true"},
                    "open_router": {"mode": "both", "incoming": 1},
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_affinity_policies(path)
    assert loaded["groq"] == AffinityPolicy(mode="both", incoming=True)
    assert loaded["deepseek"] == AffinityPolicy(mode="both")
    assert loaded["deepseek"].incoming is False
    assert loaded["open_router"] == AffinityPolicy(mode="both")
    assert loaded["open_router"].incoming is False


def test_custom_provider_rows_carry_the_incoming_opt_in() -> None:
    from my_claude_code.config.provider_registry import get_provider_registry

    registry = get_provider_registry()
    entry = registry.add(
        display_name="Incoming Store Custom",
        base_url="https://custom.example/v1",
        api_keys=("sk-custom-" + "b" * 24,),
        cache_affinity="both",
    )
    full = AffinityPolicy(
        mode="both",
        header_name="X-Custom-H",
        body_key="custom_key",
        session_header="x-session-id",
        incoming=True,
    )
    names = affinity_names_policy(full)
    assert names.mode == "off"
    assert names.incoming is True
    assert names.as_document() == {
        "header_name": "X-Custom-H",
        "body_key": "custom_key",
        "session_header": "x-session-id",
        "incoming": True,
    }
    policy = effective_affinity_policy(
        entry.provider_id, policies={entry.provider_id: names}
    )
    assert policy is not None
    assert policy.mode == "both"
    assert policy.incoming is True
    registry.update(entry.provider_id, cache_affinity="off")
    # With the mode off and no session header, the stored opt-in alone sends
    # nothing (idle).
    names_only = affinity_names_policy(
        AffinityPolicy(header_name="X-Custom-H", body_key="custom_key", incoming=True)
    )
    assert (
        effective_affinity_policy(
            entry.provider_id, policies={entry.provider_id: names_only}
        )
        is None
    )


# ------------------------------------------------------------ value validator --


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("x", "x"),
        ("a" * 256, "a" * 256),
        ("  padded-id  ", "padded-id"),
        (ROOT_SESSION, ROOT_SESSION),
        ("ses_0123456789abABCDEFGHIJKLMN", "ses_0123456789abABCDEFGHIJKLMN"),
    ],
)
def test_a_usable_incoming_value_is_trimmed_printable_ascii(
    value: str, expected: str
) -> None:
    assert valid_incoming_session_value(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "a" * 257,
        "bad\nvalue",
        "bad\rvalue",
        "bad\x00value",
        "bad\tvalue",
        "bad\x7fvalue",
        "café",
        "é",
        "null",
        "NULL",
        "Null",
        "undefined",
        "Undefined",
        " null ",
        "UNDEFINED",
        123,
        None,
        ["list"],
    ],
)
def test_an_invalid_incoming_value_is_refused(value: object) -> None:
    assert valid_incoming_session_value(value) is None


# --------------------------------------------------------- source precedence --


def test_the_inbound_session_header_is_the_first_source() -> None:
    request = _request(
        metadata={
            "user_id": f"user_x_account_y_session_{USER_TAIL}",
            "session_id": META_SESSION,
        }
    )
    install_fingerprint(
        {
            "X-Claude-Code-Session-Id": f"  {ROOT_SESSION}  ",
            "x-session-id": "second-header",
        }
    )
    assert resolve_incoming_session_id(request) == ROOT_SESSION
    # The digest seed reads the same header, so the fallback digest exists too.
    assert resolve_affinity_digest(request) is not None


def test_the_header_order_is_the_affinity_session_header_list() -> None:
    install_fingerprint({"x-opencode-session": "opencode-value"})
    assert current_incoming_session_id() == "opencode-value"
    install_fingerprint({"x-opencode-session": "opencode-value", "x-session-id": "s"})
    assert resolve_incoming_session_id(_request()) == "s"
    install_fingerprint(
        {
            "x-session-affinity": "aff",
            "x-session-id": "sid",
            "session-id": "codex",
            "session_id": "codex-under",
            "thread-id": "thread",
            "anthropic-session-id": "anth",
            "x-anthropic-session-id": "xanth",
            "claude-session-id": "claude",
            "x-claude-session-id": "xclaude",
            "x-opencode-session": "opencode",
        }
    )
    order = [
        "x-claude-code-session-id",
        "x-session-affinity",
        "x-session-id",
        "session-id",
        "session_id",
        "thread-id",
        "anthropic-session-id",
        "x-anthropic-session-id",
        "claude-session-id",
        "x-claude-session-id",
        "x-opencode-session",
    ]
    assert (
        incoming_session_id_from_headers(
            {
                "x-claude-code-session-id": "cc",
                **{
                    name: f"v-{index}"
                    for index, name in enumerate(order)
                    if name != "x-claude-code-session-id"
                },
            }
        )
        == "cc"
    )
    # Drop the first header and the next in order answers.
    install_fingerprint({"x-session-affinity": "aff", "x-session-id": "sid"})
    assert resolve_incoming_session_id(_request()) == "aff"


def test_metadata_user_id_tail_is_the_second_source() -> None:
    install_fingerprint(None)
    request = _request(
        metadata={
            "user_id": f"user_abc_account_x_session_{USER_TAIL}",
            "session_id": META_SESSION,
        }
    )
    assert resolve_incoming_session_id(request) == USER_TAIL
    # A dict body (the Responses / Chat shape) reads the same metadata.
    assert (
        resolve_incoming_session_id(
            {"metadata": {"user_id": f"user_abc_account_x_session_{USER_TAIL}"}}
        )
        == USER_TAIL
    )


def test_metadata_session_id_is_the_third_source() -> None:
    install_fingerprint(None)
    request = _request(
        metadata={"user_id": "user_abc_account_x", "session_id": META_SESSION}
    )
    assert resolve_incoming_session_id(request) == META_SESSION
    request = _request(metadata={"session_id": f"  {META_SESSION}  "})
    assert resolve_incoming_session_id(request) == META_SESSION


def test_no_source_yields_none_and_the_digest_is_the_fallback() -> None:
    install_fingerprint(None)
    bare = MessagesRequest.model_validate(
        {
            "model": "probe-model",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": ""}],
        }
    )
    assert resolve_incoming_session_id(bare) is None
    spec = _affinity(incoming=True)
    assert resolve_affinity_value(spec, bare) is None
    # With text, the opening-turn digest exists and is the fallback value.
    seeded = _request()
    assert resolve_incoming_session_id(seeded) is None
    assert resolve_affinity_value(spec, seeded) == resolve_affinity_digest(seeded)


def test_a_present_but_invalid_header_does_not_fall_through_to_metadata() -> None:
    # Source precedence resolves one value: the first source that supplies one
    # wins, and if it fails validation the digest is the fallback -- metadata
    # is never consulted behind a header the client did send.
    install_fingerprint({"x-claude-code-session-id": "null"})
    request = _request(metadata={"session_id": META_SESSION})
    assert resolve_incoming_session_id(request) is None
    spec = _affinity(incoming=True)
    assert resolve_affinity_value(spec, request) == resolve_affinity_digest(request)
    assert resolve_affinity_value(spec, request) != META_SESSION


def test_an_overlong_header_is_refused_not_truncated_to_a_valid_looking_id() -> None:
    long_value = "s" * 300
    install_fingerprint({"x-claude-code-session-id": long_value})
    assert current_incoming_session_id() == long_value
    assert max(len(long_value), 0) <= MAX_INCOMING_SESSION_CAPTURE_CHARS
    assert resolve_incoming_session_id(_request()) is None
    spec = _affinity(incoming=True)
    request = _request()
    assert resolve_affinity_value(spec, request) == resolve_affinity_digest(request)
    # The existing affinity seed capture is unchanged: it still cuts at 256.
    from my_claude_code.core.client_fingerprint import current_affinity_session_id

    assert len(current_affinity_session_id() or "") == 256


def test_an_invalid_incoming_falls_back_to_the_digest_everywhere() -> None:
    install_fingerprint({"x-claude-code-session-id": "undefined"})
    request = _request()
    digest = resolve_affinity_digest(request)
    assert digest is not None

    affinity = _affinity(incoming=True)
    assert resolve_affinity_value(affinity, request) == digest
    body: dict[str, Any] = {}
    assert apply_cache_affinity_body(body, request, affinity) == digest
    assert body["probe_cache_key"] == digest
    assert cache_affinity_headers(affinity, request) == {"X-Probe-Aff": digest}

    session = _session(incoming=True)
    assert resolve_session_identity_value(session, request) == digest
    assert resolve_session_identity_value(session, {"metadata": {}}) == digest


def test_an_invalid_incoming_with_no_usable_seed_sends_nothing() -> None:
    install_fingerprint(None)
    bare = MessagesRequest.model_validate(
        {
            "model": "probe-model",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": ""}],
        }
    )
    session = _session(incoming=True)
    assert resolve_session_identity_value(session, bare) is None
    body: dict[str, Any] = {}
    assert apply_cache_affinity_body(body, bare, _affinity(incoming=True)) is None
    assert body == {}
    assert cache_affinity_headers(_affinity(incoming=True), bare) == {}


# ------------------------------------------------------ opt-in is off by default --


def test_incoming_false_keeps_the_digest_with_a_valid_header_present() -> None:
    install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
    request = _request(metadata={"session_id": META_SESSION})
    digest = resolve_affinity_digest(request)
    assert digest is not None

    affinity = _affinity(incoming=False)
    assert resolve_affinity_value(affinity, request) == digest
    body: dict[str, Any] = {}
    apply_cache_affinity_body(body, request, affinity)
    assert body["probe_cache_key"] == digest
    assert cache_affinity_headers(affinity, request) == {"X-Probe-Aff": digest}
    assert resolve_session_identity_value(_session(incoming=False), request) == digest
    # The valid inbound id is present; only the opt-in replaces the digest.
    assert resolve_incoming_session_id(request) == ROOT_SESSION


def test_incoming_true_writes_the_same_validated_value_to_header_and_body() -> None:
    install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
    request = _request()
    affinity = _affinity(incoming=True)
    body: dict[str, Any] = {}
    returned = apply_cache_affinity_body(body, request, affinity)
    headers = cache_affinity_headers(affinity, request)
    assert returned == ROOT_SESSION
    assert body["probe_cache_key"] == ROOT_SESSION
    assert headers == {"X-Probe-Aff": ROOT_SESSION}
    assert resolve_affinity_value(affinity, request) == ROOT_SESSION
    assert resolve_session_identity_value(_session(incoming=True), request) == (
        ROOT_SESSION
    )


def test_the_header_and_body_agree_from_the_same_metadata_source() -> None:
    install_fingerprint(None)
    request = _request(metadata={"user_id": f"user_a_account_b_session_{USER_TAIL}"})
    affinity = _affinity(incoming=True)
    body: dict[str, Any] = {}
    apply_cache_affinity_body(body, request, affinity)
    assert body["probe_cache_key"] == USER_TAIL
    assert cache_affinity_headers(affinity, request) == {"X-Probe-Aff": USER_TAIL}


# ---------------------------------------------------------- protected refusal --


@pytest.mark.parametrize("provider_id", PROTECTED)
def test_every_protected_provider_refuses_the_incoming_opt_in(provider_id: str) -> None:
    assert provider_id in PROTECTED_AFFINITY_PROVIDERS
    with pytest.raises(ValueError, match="protected"):
        normalize_affinity_policy(provider_id, mode="both", incoming=True)
    with pytest.raises(ValueError, match="protected"):
        normalize_affinity_policy(provider_id, mode="off", incoming=True)
    assert (
        effective_affinity_policy(
            provider_id,
            policies={provider_id: AffinityPolicy(mode="both", incoming=True)},
        )
        is None
    )


def test_a_hand_edited_protected_row_with_incoming_is_dropped_at_load(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache_affinity.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "mistral": {"mode": "both", "incoming": True},
                    "chatgpt_oauth": {
                        "session_header": "x-session-id",
                        "incoming": True,
                    },
                    "opencode": {"mode": "header", "incoming": True},
                    "groq": {"mode": "both", "incoming": True},
                }
            }
        ),
        encoding="utf-8",
    )
    loaded = load_affinity_policies(path)
    assert set(loaded) == {"groq"}
    assert loaded["groq"].incoming is True


def test_commandcode_keeps_its_own_header_and_accepts_incoming_for_affinity_only() -> (
    None
):
    policy = normalize_affinity_policy(
        "commandcode",
        mode="both",
        header_name="X-My-Affinity",
        body_key="my_key",
        incoming=True,
    )
    assert policy.incoming is True
    assert policy.mode == "both"
    with pytest.raises(ValueError, match="COMMANDCODE_SESSION_IDENTITY"):
        normalize_affinity_policy(
            "commandcode",
            mode="off",
            session_header="x-session-id",
            incoming=True,
        )


# --------------------------------------------------------------- profile flow --


def test_profile_with_cache_affinity_carries_incoming_into_both_specs() -> None:
    profile = profile_with_cache_affinity(
        GENERIC_OPENAI_PROFILE,
        "both",
        header_name="X-Prof",
        body_key="prof_key",
        session_header="x-session-id",
        incoming=True,
    )
    assert profile.cache_affinity is not None
    assert profile.cache_affinity.incoming is True
    assert profile.session_identity is not None
    assert profile.session_identity.incoming is True
    assert profile.session_identity.preserve_inbound is False
    assert profile.session_identity.last_resort_uuid is False

    off = profile_with_cache_affinity(
        GENERIC_OPENAI_PROFILE,
        "both",
        header_name="X-Prof",
        body_key="prof_key",
        session_header="x-session-id",
    )
    assert off.cache_affinity is not None
    assert off.cache_affinity.incoming is False
    assert off.session_identity is not None
    assert off.session_identity.incoming is False
