"""The shared per-provider cache-affinity / session policy store (8.89.0).

One declarative policy per provider -- built-in and custom -- validated here
and read by the admin API, the dashboard and the request path. Absence (or
``mode: "off"`` with default names) sends nothing; every refusal below is
case-insensitive where a name is compared.
"""

import json
from pathlib import Path

import pytest

from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_DEFAULT_HEADER_NAME,
    AFFINITY_FIELDS,
    AFFINITY_HEADER_NAME_MAX_CHARS,
    AFFINITY_POLICY_MODES,
    AFFINITY_STATUS_LABELS,
    AFFINITY_STATUS_PROTECTED,
    AFFINITY_STATUS_SUPPORTED,
    AFFINITY_STATUS_UNKNOWN,
    AFFINITY_STATUS_UNSUPPORTED,
    AFFINITY_VALUE_MAX_CHARS,
    DEFAULT_AFFINITY_POLICY_MODE,
    DOCUMENTED_SESSION_HEADER_NAMES,
    PROTECTED_AFFINITY_PROVIDERS,
    PROVIDER_OWNED_HEADER_NAMES,
    PROVIDER_OWNED_HEADER_PREFIXES,
    RESERVED_BODY_KEYS,
    RESERVED_HEADER_NAMES,
    SURFACE_AFFINITY_FIELDS,
    AffinityPolicy,
    affinity_field_status,
    affinity_mode_label,
    affinity_names_policy,
    affinity_validation_payload,
    body_key_problem,
    current_affinity_policies,
    effective_affinity_policy,
    header_name_problem,
    is_protected_affinity_provider,
    load_affinity_policies,
    normalize_affinity_mode,
    normalize_affinity_policy,
    provider_affinity_status,
    reset_affinity_policy_cache,
    save_affinity_policies,
    surface_affinity_fields,
    valid_affinity_value,
    with_affinity_policy_row,
    write_affinity_policy_row,
)

#: Every protected provider named by spec §4.2 (the owner's list, 2026-12-19).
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

#: The credential / protocol / transport names the owner named outright.
OWNER_RESERVED = (
    "Authorization",
    "Proxy-Authorization",
    "Cookie",
    "Set-Cookie",
    "Host",
    "Content-Length",
    "Content-Type",
    "Transfer-Encoding",
    "Connection",
    "User-Agent",
    "x-api-key",
    "api-key",
    "anthropic-version",
    "anthropic-beta",
)


# ------------------------------------------------------------------ defaults --


def test_the_shipped_default_policy_is_off_with_todays_names() -> None:
    policy = AffinityPolicy()

    assert AFFINITY_POLICY_MODES == ("off", "header", "body", "both")
    assert DEFAULT_AFFINITY_POLICY_MODE == "off"
    assert policy.mode == "off"
    assert policy.header_name == AFFINITY_DEFAULT_HEADER_NAME == "x-affinity"
    assert policy.body_key == AFFINITY_DEFAULT_BODY_KEY == "prompt_cache_key"
    assert policy.session_header is None
    assert policy.incoming is False
    assert policy.is_default is True
    assert policy.is_idle is True
    assert policy.affinity_header_active is False
    assert policy.affinity_body_active is False
    assert policy.as_document() == {}


def test_the_defaults_are_what_the_existing_custom_control_wrote() -> None:
    from my_claude_code.providers.openai_chat.cache_affinity import (
        CACHE_AFFINITY_BODY_KEY,
        CACHE_AFFINITY_HEADER_NAME,
    )
    from my_claude_code.providers.openai_chat.cache_affinity import (
        cache_affinity_spec_for_mode as spec_for_mode,
    )

    assert CACHE_AFFINITY_HEADER_NAME == AFFINITY_DEFAULT_HEADER_NAME
    assert CACHE_AFFINITY_BODY_KEY == AFFINITY_DEFAULT_BODY_KEY
    for mode in ("body", "header", "both"):
        spec = spec_for_mode(mode)
        assert spec is not None
        assert spec.body_key == AFFINITY_DEFAULT_BODY_KEY
        if mode in ("header", "both"):
            assert spec.header_name == AFFINITY_DEFAULT_HEADER_NAME


@pytest.mark.parametrize(
    ("mode", "header", "body"),
    [
        ("off", False, False),
        ("header", True, False),
        ("body", False, True),
        ("both", True, True),
    ],
)
def test_the_mode_words_switch_independent_outputs(
    mode: str, header: bool, body: bool
) -> None:
    policy = AffinityPolicy(mode=mode)

    assert policy.affinity_header_active is header
    assert policy.affinity_body_active is body
    assert policy.is_idle is (mode == "off")
    assert policy.as_document() == ({} if mode == "off" else {"mode": mode})


def test_a_session_header_alone_is_not_idle_and_validates_mode_text() -> None:
    policy = AffinityPolicy(session_header="x-session-id")

    assert policy.mode == "off"
    assert policy.is_default is False
    assert policy.is_idle is False
    assert normalize_affinity_mode("  Both ") == "both"
    assert normalize_affinity_mode(None) == "off"
    assert normalize_affinity_mode("") == "off"
    with pytest.raises(ValueError, match="Unknown affinity mode"):
        normalize_affinity_mode("sticky")


# ------------------------------------------------------------ name refusal --


@pytest.mark.parametrize("name", OWNER_RESERVED)
def test_credential_protocol_and_transport_names_are_refused_case_insensitively(
    name: str,
) -> None:
    for spelled in (name.lower(), name.upper()):
        assert spelled.lower() in RESERVED_HEADER_NAMES
        assert header_name_problem(spelled) is not None
        assert header_name_problem(spelled, field="session") is not None
        with pytest.raises(ValueError):
            normalize_affinity_policy("groq", mode="both", header_name=spelled)
        with pytest.raises(ValueError):
            normalize_affinity_policy("groq", mode="off", session_header=spelled)


@pytest.mark.parametrize(
    "name",
    [
        "x-opencode-session",
        "X-OpenCode-Request",
        "x-codex-turn-state",
        "ChatGPT-Account-ID",
        "x-goog-api-client",
        "x-stainless-lang",
        "x-claude-code-agent-id",
        "x-client-request-id",
        "originator",
        "openai-beta",
        "x-parent-session-id",
        "CommandCode-Session-Id",
        "session-id",
    ],
)
def test_provider_owned_identity_names_and_prefixes_are_refused_for_headers(
    name: str,
) -> None:
    assert header_name_problem(name, field="header") is not None
    with pytest.raises(ValueError):
        normalize_affinity_policy("groq", mode="header", header_name=name)


@pytest.mark.parametrize(
    "name",
    [
        "x-opencode-session",
        "x-codex-turn-state",
        "chatgpt-account-id",
        "x-goog-api-client",
        "originator",
        "openai-beta",
        "x-client-request-id",
        "thread-id",
        "x-parent-session-id",
    ],
)
def test_provider_owned_names_are_refused_for_the_session_header_too(
    name: str,
) -> None:
    assert header_name_problem(name, field="session") is not None
    with pytest.raises(ValueError):
        normalize_affinity_policy("groq", mode="off", session_header=name)


@pytest.mark.parametrize(
    "name",
    [
        "CommandCode-Session-Id",
        "X-Claude-Code-Session-Id",
        "session-id",
        "session_id",
        "x-session-affinity",
        "x-deepseek-harness-session-id",
        "agent-session-id",
        "x-session-id",
    ],
)
def test_the_documented_session_headers_are_accepted_as_the_session_header(
    name: str,
) -> None:
    assert name.lower() in DOCUMENTED_SESSION_HEADER_NAMES
    assert header_name_problem(name, field="session") is None
    policy = normalize_affinity_policy("groq", mode="off", session_header=name)
    assert policy.session_header == name


@pytest.mark.parametrize("name", ["bad name", "x:affinity", "x/affinity", "a" * 65])
def test_header_names_must_be_tokens_of_at_most_64_characters(name: str) -> None:
    assert header_name_problem(name) is not None
    with pytest.raises(ValueError):
        normalize_affinity_policy("groq", mode="header", header_name=name)


def test_surrounding_whitespace_is_trimmed_never_smuggled() -> None:
    # A newline in a raw value does not pass the token check...
    assert header_name_problem("x-affinity\n") is not None
    # ...and the submitted form trims it to the plain valid name.
    policy = normalize_affinity_policy(
        "groq", mode="header", header_name=" x-affinity "
    )
    assert policy.header_name == "x-affinity"


def test_a_64_character_token_is_accepted_and_a_free_text_name_is_kept() -> None:
    name = "X-" + "a" * 62
    assert len(name) == AFFINITY_HEADER_NAME_MAX_CHARS
    assert header_name_problem(name) is None
    policy = normalize_affinity_policy(
        "groq", mode="both", header_name=name, body_key="my_cache_key"
    )
    assert policy.header_name == name
    assert policy.body_key == "my_cache_key"


@pytest.mark.parametrize(
    "field", ["model", "messages", "input", "tools", "stream", "metadata", "store"]
)
def test_reserved_body_fields_are_refused_case_insensitively(field: str) -> None:
    assert field in RESERVED_BODY_KEYS
    assert body_key_problem(field) is not None
    assert body_key_problem(field.title()) is not None
    with pytest.raises(ValueError, match="reserved request body field"):
        normalize_affinity_policy("groq", mode="body", body_key=field.title())


@pytest.mark.parametrize(
    "key", ["9leading_digit", "dash-key", "space key", "", "k" * 65]
)
def test_body_keys_must_be_json_keys_of_at_most_64_characters(key: str) -> None:
    if key:
        assert body_key_problem(key) is not None
    with pytest.raises(ValueError):
        normalize_affinity_policy("groq", mode="body", body_key=key or "x" * 65)


def test_prompt_cache_key_and_free_text_body_keys_are_accepted() -> None:
    assert body_key_problem(AFFINITY_DEFAULT_BODY_KEY) is None
    policy = normalize_affinity_policy("groq", mode="body", body_key="router_trace")
    assert policy.body_key == "router_trace"


# ------------------------------------------------------ identifier values --


@pytest.mark.parametrize("value", ["x", "mcc-aff-" + "0" * 32, "a" * 256, "  ok  "])
def test_identifier_values_are_one_to_256_printable_ascii_trimmed(
    value: str,
) -> None:
    cleaned = valid_affinity_value(value)
    assert cleaned is not None
    assert 1 <= len(cleaned) <= AFFINITY_VALUE_MAX_CHARS
    assert cleaned == value.strip()


@pytest.mark.parametrize(
    "value",
    ["", "   ", "a" * 257, "bad\nvalue", "bad\x00value", "café", 123, None],
)
def test_invalid_identifier_values_are_refused(value: object) -> None:
    assert valid_affinity_value(value) is None


def test_the_session_identity_validator_and_the_policy_value_validator_agree() -> None:
    from my_claude_code.providers.openai_chat.cache_affinity import (
        SESSION_IDENTITY_MAX_CHARS,
        valid_session_identity_value,
    )

    assert SESSION_IDENTITY_MAX_CHARS == AFFINITY_VALUE_MAX_CHARS
    for value in (
        "abc",
        " a b ",
        "mcc-aff-0123456789abcdef0123456789abcdef",
        "a" * 257,
    ):
        assert valid_session_identity_value(value) == valid_affinity_value(value)


# ---------------------------------------------------------------- incoming --


def test_incoming_is_an_opt_in_boolean_off_by_default() -> None:
    # 8.91.0 (PR-3): incoming preservation is a real opt-in field, off by
    # default; the detail tests live in test_affinity_policy_incoming.py.
    assert AffinityPolicy().incoming is False
    assert "incoming" not in AffinityPolicy().as_document()
    assert AffinityPolicy(incoming=True).is_default is False
    assert AffinityPolicy(incoming=True).as_document() == {"incoming": True}
    with pytest.raises(ValueError, match="incoming must be a boolean"):
        normalize_affinity_policy("groq", mode="both", incoming="yes")
    policy = normalize_affinity_policy("groq", mode="both", incoming=False)
    assert policy.incoming is False
    assert "incoming" not in policy.as_document()
    opted_in = normalize_affinity_policy("groq", mode="both", incoming=True)
    assert opted_in.incoming is True
    assert opted_in.as_document()["incoming"] is True


# ----------------------------------------------------- protected providers --


@pytest.mark.parametrize("provider_id", PROTECTED)
def test_every_protected_provider_refuses_a_generic_policy(provider_id: str) -> None:
    assert is_protected_affinity_provider(provider_id) is True
    assert provider_id in PROTECTED_AFFINITY_PROVIDERS
    with pytest.raises(ValueError, match="protected"):
        normalize_affinity_policy(provider_id, mode="both")


def test_protected_is_case_insensitive_and_the_data_names_their_own_settings() -> None:
    assert is_protected_affinity_provider("Mistral") is True
    assert (
        PROTECTED_AFFINITY_PROVIDERS["mistral"].dedicated_setting
        == "MISTRAL_PROMPT_CACHE_AFFINITY"
    )
    assert (
        PROTECTED_AFFINITY_PROVIDERS["chatgpt_oauth"].dedicated_setting
        == "CHATGPT_OAUTH_SESSION_AFFINITY"
    )
    assert (
        PROTECTED_AFFINITY_PROVIDERS["openai"].summary
        == PROTECTED_AFFINITY_PROVIDERS["chatgpt_oauth"].summary
    )
    assert PROTECTED_AFFINITY_PROVIDERS["opencode"].dedicated_setting == (
        "OPENCODE_CLIENT_IDENTITY"
    )
    assert PROTECTED_AFFINITY_PROVIDERS["anthropic"].dedicated_setting is None
    for provider in PROTECTED_AFFINITY_PROVIDERS.values():
        assert len(provider.summary) > 20


def test_commandcode_keeps_its_own_session_header_and_may_only_add_affinity() -> None:
    policy = normalize_affinity_policy(
        "commandcode", mode="both", header_name="x-my-affinity", body_key="my_key"
    )
    assert policy.mode == "both"
    with pytest.raises(ValueError, match="COMMANDCODE_SESSION_IDENTITY"):
        normalize_affinity_policy(
            "commandcode", mode="off", session_header="x-session-id"
        )
    with pytest.raises(ValueError, match="provider-owned identity header"):
        normalize_affinity_policy(
            "commandcode", mode="header", header_name="CommandCode-Session-Id"
        )


# -------------------------------------------------------- per-surface rules --


def test_the_surface_capability_table_declares_what_each_protocol_accepts() -> None:
    assert SURFACE_AFFINITY_FIELDS["chat_completions"] == frozenset(
        {"header", "body", "session"}
    )
    assert SURFACE_AFFINITY_FIELDS["responses"] == frozenset(
        {"header", "body", "session"}
    )
    # An Anthropic Messages request has no affinity body field.
    assert SURFACE_AFFINITY_FIELDS["messages"] == frozenset({"header", "session"})
    assert "body" not in surface_affinity_fields("messages")
    assert surface_affinity_fields("unknown") == frozenset()


def test_the_capability_states_distinguish_supported_unknown_unsupported_protected() -> (
    None
):
    assert set(AFFINITY_STATUS_LABELS) == {
        "supported",
        "unknown_unverified",
        "unsupported",
        "protected",
    }
    assert len(set(AFFINITY_STATUS_LABELS.values())) == 4
    assert (
        provider_affinity_status("groq", custom=False, surfaces=("chat_completions",))
        == AFFINITY_STATUS_SUPPORTED
    )
    assert (
        provider_affinity_status(
            "custom_house", custom=True, surfaces=("chat_completions",)
        )
        == AFFINITY_STATUS_UNKNOWN
    )
    assert (
        provider_affinity_status(
            "mistral", custom=False, surfaces=("chat_completions",)
        )
        == AFFINITY_STATUS_PROTECTED
    )
    assert (
        affinity_field_status("groq", "body", custom=False, surfaces=("messages",))
        == AFFINITY_STATUS_UNSUPPORTED
    )
    assert (
        affinity_field_status("groq", "header", custom=False, surfaces=("messages",))
        == AFFINITY_STATUS_SUPPORTED
    )
    assert (
        affinity_field_status(
            "custom_house", "body", custom=True, surfaces=("messages",)
        )
        == AFFINITY_STATUS_UNSUPPORTED
    )
    # Command Code's session header is owned by its dedicated setting.
    assert (
        affinity_field_status(
            "commandcode",
            "session",
            custom=False,
            surfaces=("chat_completions", "responses", "messages"),
        )
        == AFFINITY_STATUS_PROTECTED
    )
    assert (
        provider_affinity_status(
            "commandcode",
            custom=False,
            surfaces=("chat_completions", "responses", "messages"),
        )
        == AFFINITY_STATUS_SUPPORTED
    )
    assert AFFINITY_FIELDS == ("header", "body", "session")


def test_mode_labels_name_the_configured_outputs() -> None:
    assert affinity_mode_label("off", header_name="h", body_key="b") == "Off (default)"
    assert affinity_mode_label("header", header_name="X-H", body_key="b") == (
        "Header only (X-H)"
    )
    assert affinity_mode_label("body", header_name="h", body_key="my_key") == (
        "Body only (my_key)"
    )
    assert affinity_mode_label("both", header_name="X-H", body_key="my_key") == (
        "Both (my_key + X-H)"
    )


def test_the_validation_payload_lists_the_same_refusal_rules() -> None:
    payload = affinity_validation_payload()

    assert payload["modes"] == list(AFFINITY_POLICY_MODES)
    assert payload["defaults"] == {
        "header_name": "x-affinity",
        "body_key": "prompt_cache_key",
        "session_header": "",
    }
    assert set(payload["reserved_header_names"]) == set(RESERVED_HEADER_NAMES)
    assert set(payload["reserved_body_keys"]) == set(RESERVED_BODY_KEYS)
    assert set(payload["documented_session_headers"]) == set(
        DOCUMENTED_SESSION_HEADER_NAMES
    )
    assert set(payload["session_header_refused_names"]) == set(
        PROVIDER_OWNED_HEADER_NAMES - DOCUMENTED_SESSION_HEADER_NAMES
    )
    assert payload["header_name_refused_prefixes"] == list(
        PROVIDER_OWNED_HEADER_PREFIXES
    )
    assert payload["max_header_name_chars"] == AFFINITY_HEADER_NAME_MAX_CHARS
    assert payload["max_value_chars"] == AFFINITY_VALUE_MAX_CHARS
    assert payload["status_labels"] == AFFINITY_STATUS_LABELS


# ------------------------------------------------------------- the document --


def test_the_document_keeps_only_non_default_fields(tmp_path: Path) -> None:
    path = tmp_path / "cache_affinity.json"
    policies = {
        "groq": AffinityPolicy(mode="both", header_name="X-My-Affinity", body_key="bk"),
        "deepseek": AffinityPolicy(session_header="x-session-id"),
        "open_router": AffinityPolicy(mode="header"),
    }
    save_affinity_policies(policies, path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw == {
        "providers": {
            "deepseek": {"session_header": "x-session-id"},
            "groq": {
                "body_key": "bk",
                "header_name": "X-My-Affinity",
                "mode": "both",
            },
            "open_router": {"mode": "header"},
        }
    }
    loaded = load_affinity_policies(path)
    assert loaded["groq"] == policies["groq"]
    assert loaded["deepseek"] == policies["deepseek"]
    assert loaded["open_router"] == policies["open_router"]


def test_setting_a_provider_back_to_default_removes_its_row(tmp_path: Path) -> None:
    path = tmp_path / "cache_affinity.json"
    table = with_affinity_policy_row({}, "groq", AffinityPolicy(mode="body"))
    table = with_affinity_policy_row(table, "groq", AffinityPolicy())
    assert table == {}
    # The hermetic HOME puts the default document under the test's own
    # config dir; the locked read-modify-write sets and clears one row.
    write_affinity_policy_row("groq", AffinityPolicy(mode="header"))
    assert current_affinity_policies().get("groq") == AffinityPolicy(mode="header")
    write_affinity_policy_row("groq", None)
    assert current_affinity_policies().get("groq") is None
    save_affinity_policies({}, path)
    assert load_affinity_policies(path) == {}


def test_an_absent_or_unreadable_document_is_no_policies(tmp_path: Path) -> None:
    assert load_affinity_policies(tmp_path / "missing.json") == {}
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    assert load_affinity_policies(broken) == {}
    not_object = tmp_path / "list.json"
    not_object.write_text("[1, 2]", encoding="utf-8")
    assert load_affinity_policies(not_object) == {}


def test_a_lenient_load_drops_refused_or_suppressed_fields(
    tmp_path: Path,
) -> None:
    path = tmp_path / "cache_affinity.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "groq": {
                        "mode": "future-mode",
                        "header_name": "Authorization",
                        "body_key": "model",
                        "session_header": "x-opencode-session",
                        "incoming": "yes",
                    },
                    "deepseek": {"incoming": True},
                    "mistral": {"mode": "both"},
                    "commandcode": {
                        "mode": "header",
                        "session_header": "x-session-id",
                    },
                    "weird": "not-an-object",
                    "": {"mode": "both"},
                }
            }
        ),
        encoding="utf-8",
    )

    loaded = load_affinity_policies(path)
    # Every bad field fell back to its default; the row itself stays because
    # a non-boolean ``incoming`` is ignored too (so it is the all-default row
    # and dropped). A real boolean ``incoming`` is kept on its own (8.91.0).
    assert loaded.get("groq") is None
    assert loaded["deepseek"] == AffinityPolicy(incoming=True)
    # A protected provider's row is never honoured.
    assert "mistral" not in loaded
    # Command Code's session header stays owned by its dedicated setting.
    assert loaded["commandcode"] == AffinityPolicy(mode="header")


def test_current_policies_re_read_only_when_the_file_changes(tmp_path: Path) -> None:
    path = tmp_path / "cache_affinity.json"
    save_affinity_policies({"groq": AffinityPolicy(mode="body")}, path)
    reset_affinity_policy_cache()
    first = current_affinity_policies(path)
    assert first["groq"].mode == "body"
    # An external edit with a different size is re-read (the stat signature).
    path.write_text(
        json.dumps({"providers": {"groq": {"mode": "both", "body_key": "bk"}}}),
        encoding="utf-8",
    )
    second = current_affinity_policies(path)
    assert second["groq"].mode == "both"
    assert second["groq"].body_key == "bk"
    # A deleted file is "no policies".
    path.unlink()
    assert current_affinity_policies(path) == {}


# ------------------------------------------------------- effective policy --


def test_effective_policy_is_none_for_protected_and_off_and_idle() -> None:
    table = {
        "groq": AffinityPolicy(mode="both"),
        "deepseek": AffinityPolicy(),
        "open_router": AffinityPolicy(header_name="X-Only-Name"),
    }
    assert effective_affinity_policy("mistral", policies=table) is None
    assert effective_affinity_policy("groq", policies=table) == AffinityPolicy(
        mode="both"
    )
    assert effective_affinity_policy("deepseek", policies=table) is None
    assert effective_affinity_policy("open_router", policies=table) is None
    assert effective_affinity_policy("", policies=table) is None
    assert effective_affinity_policy("absent_provider", policies=table) is None


def test_effective_policy_for_a_custom_provider_uses_the_registry_mode_and_stored_names() -> (
    None
):
    from my_claude_code.config.provider_registry import get_provider_registry

    registry = get_provider_registry()
    entry = registry.add(
        display_name="Affinity Store Custom",
        base_url="https://custom.example/v1",
        api_keys=("sk-custom-" + "a" * 24,),
        cache_affinity="header",
    )
    table = {
        entry.provider_id: AffinityPolicy(
            header_name="X-Custom-Aff",
            body_key="custom_key",
            session_header="x-session-id",
        )
    }
    policy = effective_affinity_policy(entry.provider_id, policies=table)
    assert policy is not None
    assert policy.mode == "header"
    assert policy.header_name == "X-Custom-Aff"
    assert policy.body_key == "custom_key"
    assert policy.session_header == "x-session-id"
    # Registry says off and nothing else declared: nothing at all.
    registry.update(entry.provider_id, cache_affinity="off")
    no_session = {entry.provider_id: AffinityPolicy(header_name="X-Custom-Aff")}
    assert effective_affinity_policy(entry.provider_id, policies=no_session) is None
    restored = effective_affinity_policy(entry.provider_id, policies=table)
    assert restored is not None
    assert restored.session_header == "x-session-id"
    # An unknown custom id is none.
    assert effective_affinity_policy("custom_absent", policies=table) is None


def test_affinity_names_policy_carries_no_mode() -> None:
    full = AffinityPolicy(mode="both", header_name="X-H", body_key="bk")
    names = affinity_names_policy(full)
    assert names.mode == "off"
    assert names.header_name == "X-H"
    assert names.body_key == "bk"
    assert names.as_document() == {"header_name": "X-H", "body_key": "bk"}
