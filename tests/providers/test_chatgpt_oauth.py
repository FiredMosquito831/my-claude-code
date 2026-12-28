"""Tests for the direct ChatGPT OAuth Responses API provider."""

import json
import platform
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from my_claude_code.application.errors import (
    InvalidRequestError,
)
from my_claude_code.application.model_metadata import (
    ModelListingEvidence,
    ModelListingProvenance,
)
from my_claude_code.config.provider_catalog import CHATGPT_OAUTH_DEFAULT_BASE
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
    ReasoningEffort,
    ReasoningPolicy,
)
from my_claude_code.core.version import package_version
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.chatgpt_oauth import ChatGPTOAuthProvider
from my_claude_code.providers.chatgpt_oauth.conversion import (
    build_chatgpt_oauth_request_body,
    chatgpt_tool_call_to_anthropic,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    CODEX_OAUTH_CLIENT_ID,
    CODEX_OAUTH_ORIGINATOR,
    load_chatgpt_oauth_credentials,
)
from my_claude_code.providers.chatgpt_oauth.streaming import (
    ChatGPTOAuthStreamConverter,
)
from tests.providers.support import passthrough_rate_limiter


def _provider_config(**overrides) -> ProviderConfig:
    return ProviderConfig(
        api_key=overrides.get("api_key", "test_token"),
        base_url=overrides.get("base_url", CHATGPT_OAUTH_DEFAULT_BASE),
        rate_limit=overrides.get("rate_limit", 10),
        rate_window=overrides.get("rate_window", 60),
        max_concurrency=overrides.get("max_concurrency", 5),
        http_read_timeout=overrides.get("http_read_timeout", 300.0),
        http_write_timeout=overrides.get("http_write_timeout", 10.0),
        http_connect_timeout=overrides.get("http_connect_timeout", 60.0),
        proxy=overrides.get("proxy", ""),
    )


@pytest.fixture
def chatgpt_oauth_provider():
    return ChatGPTOAuthProvider(
        _provider_config(),
        rate_limiter=passthrough_rate_limiter(),
        account_id="test_account_id",
    )


def test_provider_uses_default_base_url():
    provider = ChatGPTOAuthProvider(
        _provider_config(base_url=""),
        rate_limiter=passthrough_rate_limiter(),
    )
    assert provider._base_url == CHATGPT_OAUTH_DEFAULT_BASE


def test_provider_uses_configured_base_url():
    provider = ChatGPTOAuthProvider(
        _provider_config(base_url="https://example.com/backend-api"),
        rate_limiter=passthrough_rate_limiter(),
    )
    assert provider._base_url == "https://example.com/backend-api"


def test_build_request_body_converts_messages():
    request = MessagesRequest(
        model="gpt-5",
        max_tokens=50,
        messages=[Message(role="user", content="hi")],
    )

    body = build_chatgpt_oauth_request_body(request, reasoning=DEFAULT_REASONING_POLICY)

    assert body["model"] == "gpt-5"
    assert body["store"] is False
    assert body["stream"] is True
    # 8.15.0: the field is no longer a constant of this door -- it is the
    # adapter-level setting, which ships on. The value itself, and the proof
    # that it is the only cell the setting moves, live in
    # ``tests/providers/test_responses_parallel_tool_calls.py``.
    assert body["parallel_tool_calls"] is True
    assert "max_output_tokens" not in body
    assert body["input"] == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "hi"}],
        }
    ]


def test_build_request_body_converts_tool_calls_to_function_items():
    """Assistant tool calls become function_call items; results become outputs."""
    request = MessagesRequest.model_validate(
        {
            "model": "gpt-5",
            "messages": [
                {"role": "user", "content": "list files"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Let me check."},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "bash",
                            "input": {"command": "ls"},
                        },
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "file.txt",
                        }
                    ],
                },
            ],
        }
    )

    body = build_chatgpt_oauth_request_body(request, reasoning=DEFAULT_REASONING_POLICY)

    items = body["input"]
    types = [item["type"] for item in items]
    assert "tool_calls" not in str(items)
    function_calls = [item for item in items if item["type"] == "function_call"]
    function_outputs = [
        item for item in items if item["type"] == "function_call_output"
    ]
    assert function_calls == [
        {
            "type": "function_call",
            "call_id": "toolu_1",
            "name": "bash",
            "arguments": '{"command": "ls"}',
        }
    ]
    assert function_outputs == [
        {
            "type": "function_call_output",
            "call_id": "toolu_1",
            "output": "file.txt",
        }
    ]
    assistant_messages = [
        item
        for item in items
        if item["type"] == "message" and item["role"] == "assistant"
    ]
    assert assistant_messages[0]["content"] == [
        {"type": "output_text", "text": "Let me check."}
    ]
    assert types[0] == "message"


def _reasoning_request(model: str = "gpt-5.5") -> MessagesRequest:
    return MessagesRequest(
        model=model,
        messages=[Message(role="user", content="hi")],
    )


def test_build_request_body_keeps_medium_for_the_provider_default_policy():
    """An unspecified policy must keep the effort this provider always sent."""
    body = build_chatgpt_oauth_request_body(
        _reasoning_request(), reasoning=DEFAULT_REASONING_POLICY
    )

    assert body["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert body["include"] == ["reasoning.encrypted_content"]


def test_build_request_body_omits_reasoning_and_include_when_off():
    body = build_chatgpt_oauth_request_body(
        _reasoning_request(), reasoning=ReasoningPolicy.off()
    )

    assert "reasoning" not in body
    assert "include" not in body


@pytest.mark.parametrize(
    ("effort", "expected"),
    [
        (ReasoningEffort.MINIMAL, "minimal"),
        (ReasoningEffort.LOW, "low"),
        (ReasoningEffort.MEDIUM, "medium"),
        (ReasoningEffort.HIGH, "high"),
        # 5.61.1 mapped these two down to "high" because "the Responses
        # endpoint documents no effort above high". OpenAI's own client says
        # otherwise: Codex CLI 0.153.4 interns its effort enum as
        # none|minimal|low|medium|high|xhigh|max|ultra|persistent and embeds
        # "GPT-5.6 supports `none`, `low`, `medium`, `high`, `xhigh`, and
        # `max`."  Both rungs are host vocabulary and go out verbatim; a model
        # that does not publish one is clamped by gating and the clamp is
        # recorded (see test_reasoning_wire_table.py).
        (ReasoningEffort.XHIGH, "xhigh"),
        (ReasoningEffort.MAX, "max"),
    ],
)
def test_build_request_body_encodes_each_named_effort(effort, expected):
    body = build_chatgpt_oauth_request_body(
        _reasoning_request(), reasoning=ReasoningPolicy.on(effort=effort)
    )

    assert body["reasoning"] == {"effort": expected, "summary": "auto"}
    assert body["include"] == ["reasoning.encrypted_content"]


def test_build_request_body_sends_xhigh_and_max_verbatim():
    """Every rung the ladder has reaches the body under its own name."""

    for effort in ReasoningEffort:
        body = build_chatgpt_oauth_request_body(
            _reasoning_request(), reasoning=ReasoningPolicy.on(effort=effort)
        )

        assert body["reasoning"]["effort"] == effort.value


def test_no_effort_is_rewritten_between_the_policy_and_the_body():
    """The encoder is the identity on the effort word.

    The anti-regression for 5.61.1: a private lookup table reintroduced in
    ``conversion.py`` cannot pass this without also renaming a rung, and
    renaming a rung is what the ladder exists to prevent.
    """

    encoded = {
        effort: build_chatgpt_oauth_request_body(
            _reasoning_request(), reasoning=ReasoningPolicy.on(effort=effort)
        )["reasoning"]["effort"]
        for effort in ReasoningEffort
    }

    assert encoded == {effort: effort.value for effort in ReasoningEffort}
    # No two rungs collapse onto the same wire word.
    assert len(set(encoded.values())) == len(list(ReasoningEffort))


def test_build_request_body_keeps_encrypted_content_whenever_reasoning_is_sent():
    for policy in (
        DEFAULT_REASONING_POLICY,
        ReasoningPolicy.on(),
        ReasoningPolicy.on(effort=ReasoningEffort.LOW),
        ReasoningPolicy.adaptive(),
    ):
        body = build_chatgpt_oauth_request_body(_reasoning_request(), reasoning=policy)

        assert "reasoning" in body
        assert body["include"] == ["reasoning.encrypted_content"]


def test_build_request_body_no_longer_reasons_on_a_model_id_starting_with_o():
    """Regression: capability was decided by ``model.startswith("o")``.

    Any id beginning with the letter "o" reasoned unconditionally, so an
    explicit "off" from the client was ignored. The policy decides now.
    """
    body = build_chatgpt_oauth_request_body(
        _reasoning_request(model="omni-nonreasoning"),
        reasoning=ReasoningPolicy.off(),
    )

    assert "reasoning" not in body
    assert "include" not in body


def test_build_request_body_extracts_system_as_instructions():
    request = MessagesRequest(
        model="gpt-5",
        system="You are a helpful assistant.",
        messages=[Message(role="user", content="hi")],
    )

    body = build_chatgpt_oauth_request_body(request, reasoning=DEFAULT_REASONING_POLICY)

    assert body["instructions"] == "You are a helpful assistant."


def test_build_request_body_rejects_extra_body():
    request = MessagesRequest.model_validate(
        {
            "model": "gpt-5",
            "messages": [{"role": "user", "content": "x"}],
            "extra_body": {"x": 1},
        }
    )

    with pytest.raises(InvalidRequestError):
        build_chatgpt_oauth_request_body(request, reasoning=DEFAULT_REASONING_POLICY)


def test_chatgpt_tool_call_to_anthropic():
    item = {
        "id": "call_1",
        "name": "bash",
        "arguments": json.dumps({"command": "ls"}),
    }

    block = chatgpt_tool_call_to_anthropic(item)

    assert block["type"] == "tool_use"
    assert block["id"] == "call_1"
    assert block["name"] == "bash"
    assert block["input"] == {"command": "ls"}


def test_stream_converter_emits_text_delta():
    from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger

    ledger = AnthropicStreamLedger("msg_1", "gpt-5", input_tokens=0)
    converter = ChatGPTOAuthStreamConverter(ledger)

    events = list(
        converter.feed({"type": "response.output_text.delta", "delta": "hello"})
    )

    assert any("content_block_start" in e and "text" in e for e in events)
    assert any("text_delta" in e and "hello" in e for e in events)


def test_stream_converter_emits_tool_call():
    from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger

    ledger = AnthropicStreamLedger("msg_1", "gpt-5", input_tokens=0)
    converter = ChatGPTOAuthStreamConverter(ledger)

    events = list(
        converter.feed(
            {
                "type": "response.output_item.added",
                "item": {"type": "function_call", "id": "call_1", "name": "bash"},
            }
        )
    )
    events += list(
        converter.feed(
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "call_1",
                "delta": '{"command":',
            }
        )
    )
    events += list(
        converter.feed(
            {
                "type": "response.function_call_arguments.delta",
                "item_id": "call_1",
                "delta": '"ls"}',
            }
        )
    )
    events += list(
        converter.feed(
            {
                "type": "response.output_item.done",
                "item": {
                    "type": "function_call",
                    "id": "call_1",
                    "arguments": '{"command":"ls"}',
                },
            }
        )
    )

    assert any("tool_use" in e for e in events)
    assert any('"bash"' in e for e in events)
    # partial_json contains the raw argument string; look for the key without
    # requiring exact JSON quote escaping in the serialized SSE line.
    assert any("command" in e for e in events)


@pytest.mark.asyncio
async def test_list_model_ids_unions_the_vendor_catalogue_and_the_log(
    chatgpt_oauth_provider, monkeypatch
):
    """Existence comes from evidence now, not from a hand-written allowlist.

    Replaces ``test_list_model_ids_returns_known_models``, which asserted the
    OpenCode-derived allowlist verbatim -- including ``gpt-5.3-codex-spark``,
    which appears in no OpenAI artefact, and ``gpt-5.4``/``gpt-5.4-mini``,
    which OpenAI retired on 2026-08-31. Both rungs are stubbed here because
    the real ones read this machine's Codex install and request log, and a
    test that changes answer depending on what the developer has installed is
    not a test.

    What this pins is the *merge*: three rungs union, and the strongest wins a
    shared id. Whether any particular observation survives the vendor own
    vetoes is decided inside ``observed_evidence`` -- stubbed out here, and
    tested on its own in ``test_chatgpt_oauth_catalogue.py``.
    """
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module

    monkeypatch.setattr(
        provider_module.ChatGPTOAuthProvider,
        "_gateway_catalogue_bundle",
        AsyncMock(return_value=({}, {}, None)),
    )
    monkeypatch.setattr(
        provider_module,
        "vendor_client_evidence",
        lambda: {
            "gpt-5.6-luna": ModelListingEvidence(
                provenance=ModelListingProvenance.VENDOR_CLIENT
            ),
            "gpt-5.2": ModelListingEvidence(
                provenance=ModelListingProvenance.VENDOR_CLIENT
            ),
        },
    )
    monkeypatch.setattr(
        provider_module,
        "observed_evidence",
        lambda: {
            # Absent from the vendor rung -- a catalogue that never named it,
            # or named it and was overruled by a newer success -- but this
            # credential has been served it. The log is proof, so it lists.
            "gpt-5.6-nova": ModelListingEvidence(
                provenance=ModelListingProvenance.OBSERVED, detail="served 145x"
            )
        },
    )

    models = await chatgpt_oauth_provider.list_model_ids()

    assert models == frozenset({"gpt-5.6-luna", "gpt-5.2", "gpt-5.6-nova"})
    evidence = await chatgpt_oauth_provider.list_model_evidence()
    assert evidence["gpt-5.6-nova"].provenance is ModelListingProvenance.OBSERVED
    assert evidence["gpt-5.2"].provenance is ModelListingProvenance.VENDOR_CLIENT


@pytest.mark.asyncio
async def test_list_model_infos_populates_codex_capabilities_option_a(
    chatgpt_oauth_provider, monkeypatch
):
    """Option A: Codex entries populate capabilities while unknown entries stay None."""
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module
    from my_claude_code.providers.chatgpt_oauth.codex_catalogue import (
        CodexCatalogue,
        CodexCatalogueEntry,
    )

    monkeypatch.setattr(
        provider_module.ChatGPTOAuthProvider,
        "_gateway_catalogue_bundle",
        AsyncMock(return_value=({}, {}, None)),
    )
    monkeypatch.setattr(
        provider_module,
        "vendor_client_evidence",
        lambda: {
            "gpt-5.6-luna": ModelListingEvidence(
                provenance=ModelListingProvenance.VENDOR_CLIENT,
                detail="Codex CLI 0.151.0",
            )
        },
    )
    monkeypatch.setattr(provider_module, "observed_evidence", dict)
    monkeypatch.setattr(provider_module, "load_codex_catalogue", lambda: None)

    infos = await chatgpt_oauth_provider.list_model_infos()

    (info,) = infos
    assert info.model_id == "gpt-5.6-luna"
    assert info.listing is not None
    assert info.listing.detail == "Codex CLI 0.151.0"
    assert info.context_length is None
    assert info.max_output_tokens is None
    assert info.input_price is None
    assert info.output_price is None
    assert info.supports_vision is None
    assert info.reasoning_capability is None
    assert info.supported_parameters is None

    codex_row = {
        "slug": "gpt-6.2-sol",
        "visibility": "list",
        "description": "Frontier Codex model",
        "context_window": 500000,
        "max_context_window": 872000,
        "input_modalities": ["text", "image"],
        "supported_reasoning_levels": [
            {"effort": "low"},
            {"effort": "medium"},
            {"effort": "high"},
            {"effort": "xhigh"},
            {"effort": "ultra"},
        ],
        "additional_speed_tiers": ["fast"],
        "service_tiers": [
            {"id": "priority", "name": "Fast", "description": "2x speed"}
        ],
    }
    fake_catalogue = CodexCatalogue(
        version="0.172.0",
        source_path="models_cache.json",
        entries=(
            CodexCatalogueEntry(slug="gpt-6.2-sol", visibility="list", raw=codex_row),
        ),
    )
    monkeypatch.setattr(
        provider_module,
        "vendor_client_evidence",
        lambda: {
            "gpt-6.2-sol": ModelListingEvidence(
                provenance=ModelListingProvenance.VENDOR_CLIENT,
                detail="Codex cache 0.172.0",
            )
        },
    )
    monkeypatch.setattr(provider_module, "load_codex_catalogue", lambda: fake_catalogue)

    rich_infos = await chatgpt_oauth_provider.list_model_infos()
    (rich,) = rich_infos
    assert rich.model_id == "gpt-6.2-sol"
    assert rich.context_length == 872000
    assert rich.supports_vision is True
    assert rich.supports_thinking is True
    assert rich.reasoning_capability is not None
    assert rich.reasoning_capability.can_reason is True
    assert rich.reasoning_capability.supports_effort_control is True
    assert rich.reasoning_capability.supported_efforts == frozenset(
        {
            ReasoningEffort.LOW,
            ReasoningEffort.MEDIUM,
            ReasoningEffort.HIGH,
            ReasoningEffort.XHIGH,
            ReasoningEffort.MAX,
        }
    )
    assert rich.declared is not None
    assert rich.declared.context_length == 872000
    assert rich.declared.vision is True
    assert rich.declared.reasoning is True
    assert rich.declared.description == "Frontier Codex model"
    assert rich.published_row is not None
    assert rich.input_price is None
    assert rich.output_price is None
    assert rich.max_output_tokens is None


@pytest.mark.asyncio
async def test_cleanup_closes_http_client(chatgpt_oauth_provider):
    chatgpt_oauth_provider._client.aclose = AsyncMock()

    await chatgpt_oauth_provider.cleanup()

    chatgpt_oauth_provider._client.aclose.assert_awaited_once()


def test_load_credentials_prefers_explicit_token():
    creds = load_chatgpt_oauth_credentials(
        access_token="explicit_token",
        account_id="explicit_account",
    )

    assert creds.access_token == "explicit_token"
    assert creds.account_id == "explicit_account"


def test_runtime_does_not_implicitly_read_codex_auth_file(tmp_path, monkeypatch):
    from my_claude_code.providers.chatgpt_oauth import credentials as creds_module
    from my_claude_code.providers.chatgpt_oauth.credentials import ChatGPTOAuthError

    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    (codex_home / "auth.json").write_text(
        '{"tokens": {"access_token": "file_token"}}', encoding="utf-8"
    )
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(
        creds_module,
        "chatgpt_oauth_auth_path",
        lambda: tmp_path / ".fcc" / "auth" / "chatgpt-oauth.json",
    )

    with pytest.raises(ChatGPTOAuthError, match="Sign in or import"):
        load_chatgpt_oauth_credentials()


def _jwt(payload_dict: dict) -> str:
    import base64

    header = base64.urlsafe_b64encode(b"{}").decode().rstrip("=")
    payload = (
        base64.urlsafe_b64encode(json.dumps(payload_dict).encode()).decode().rstrip("=")
    )
    return f"{header}.{payload}."


def _store_managed_credentials(tmp_path, monkeypatch, tokens):
    from my_claude_code.providers.chatgpt_oauth import credentials as creds_module

    auth_path = tmp_path / ".fcc" / "auth" / "chatgpt-oauth.json"
    monkeypatch.setattr(
        creds_module,
        "chatgpt_oauth_auth_path",
        lambda: auth_path,
    )
    creds_module.store_managed_chatgpt_oauth_tokens(tokens, auth_path=auth_path)
    return auth_path


def test_load_credentials_prefers_id_token_for_account_id(tmp_path, monkeypatch):
    access_token = _jwt({"exp": 9999999999})
    id_token = _jwt({"chatgpt_account_id": "acct_from_id_token"})
    _store_managed_credentials(
        tmp_path,
        monkeypatch,
        {
            "access_token": access_token,
            "refresh_token": "refresh_1",
            "id_token": id_token,
        },
    )

    creds = load_chatgpt_oauth_credentials()

    assert creds.account_id == "acct_from_id_token"


def test_load_credentials_falls_back_to_organization_id(tmp_path, monkeypatch):
    access_token = _jwt({"organizations": [{"id": "org_123"}], "exp": 9999999999})
    _store_managed_credentials(
        tmp_path,
        monkeypatch,
        {
            "access_token": access_token,
            "refresh_token": "refresh_1",
            "id_token": "id_1",
        },
    )

    creds = load_chatgpt_oauth_credentials()

    assert creds.account_id == "org_123"


def test_refresh_persists_rotated_tokens_to_managed_auth_file(tmp_path, monkeypatch):
    import time

    from my_claude_code.providers.chatgpt_oauth import credentials as creds_module

    expired_access = _jwt({"exp": int(time.time()) - 100})
    auth_path = _store_managed_credentials(
        tmp_path,
        monkeypatch,
        {
            "access_token": expired_access,
            "refresh_token": "refresh_old",
            "id_token": "id_old",
            "account_id": "acct_old",
        },
    )

    new_access = _jwt({"exp": 9999999999, "chatgpt_account_id": "acct_new"})
    monkeypatch.setattr(
        creds_module,
        "_refresh_access_token",
        lambda refresh: (new_access, "refresh_rotated", 9999999999, None),
    )

    creds = load_chatgpt_oauth_credentials()

    assert creds.access_token == new_access
    assert creds.account_id == "acct_new"
    saved = json.loads(auth_path.read_text(encoding="utf-8"))
    assert saved["tokens"]["access_token"] == new_access
    assert saved["tokens"]["refresh_token"] == "refresh_rotated"
    assert saved["tokens"]["expires_at"] == 9999999999


def test_refresh_uses_current_origin_request_shape(monkeypatch):
    from my_claude_code.providers.chatgpt_oauth import credentials as creds_module

    captured: dict = {}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return httpx.Response(
            200,
            json={
                "access_token": "access_new",
                "refresh_token": "refresh_new",
                "id_token": "id_new",
                "expires_in": 3600,
            },
        )

    monkeypatch.setattr(creds_module.httpx, "post", fake_post)

    access, refresh, _, id_token = creds_module._refresh_access_token("refresh_old")

    assert access == "access_new"
    assert refresh == "refresh_new"
    assert id_token == "id_new"
    assert captured["json"] == {
        "grant_type": "refresh_token",
        "refresh_token": "refresh_old",
        "client_id": "app_EMoamEEZ73f0CkXaXp7hrann",
    }
    assert captured["headers"]["originator"] == "codex_cli_rs"
    assert "data" not in captured


def test_import_codex_copies_renewable_bundle_without_modifying_source(
    tmp_path, monkeypatch
):
    from my_claude_code.providers.chatgpt_oauth import credentials as creds_module

    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    codex_path = codex_home / "auth.json"
    source_payload = {
        "OPENAI_API_KEY": None,
        "tokens": {
            "access_token": _jwt(
                {"exp": 9999999999, "chatgpt_account_id": "acct_codex"}
            ),
            "refresh_token": "refresh_codex",
            "id_token": "id_codex",
            "account_id": "acct_codex",
        },
        "last_refresh": "preserve-me",
    }
    codex_path.write_text(json.dumps(source_payload, indent=2), encoding="utf-8")
    source_bytes = codex_path.read_bytes()
    managed_path = tmp_path / ".fcc" / "auth" / "chatgpt-oauth.json"
    monkeypatch.setenv("CODEX_HOME", str(codex_home))
    monkeypatch.setattr(
        creds_module,
        "chatgpt_oauth_auth_path",
        lambda: managed_path,
    )

    credentials = creds_module.import_codex_cli_tokens()

    assert credentials.source_name == "fcc-managed"
    assert credentials.account_id == "acct_codex"
    assert codex_path.read_bytes() == source_bytes
    managed = json.loads(managed_path.read_text(encoding="utf-8"))
    assert managed["tokens"]["refresh_token"] == "refresh_codex"
    assert managed["tokens"]["id_token"] == "id_codex"


def test_settings_references_managed_credentials_without_copying_secret(
    tmp_path, monkeypatch
):
    from my_claude_code.config import settings as settings_module
    from my_claude_code.config.constants import (
        CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    )
    from my_claude_code.config.settings import Settings

    managed_path = tmp_path / ".fcc" / "auth" / "chatgpt-oauth.json"
    managed_path.parent.mkdir(parents=True)
    managed_path.write_text('{"secret": "must-not-enter-settings"}', encoding="utf-8")
    monkeypatch.delenv("CHATGPT_OAUTH_ACCESS_TOKEN", raising=False)
    monkeypatch.setattr(
        settings_module,
        "chatgpt_oauth_auth_path",
        lambda: managed_path,
    )

    settings = Settings()

    assert (
        settings.chatgpt_oauth_access_token
        == CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE
    )
    assert "must-not-enter-settings" not in settings.chatgpt_oauth_access_token


def test_rejected_refresh_removes_only_fcc_managed_credentials(tmp_path, monkeypatch):
    from my_claude_code.providers.chatgpt_oauth import credentials as creds_module

    managed_path = _store_managed_credentials(
        tmp_path,
        monkeypatch,
        {
            "access_token": _jwt({"exp": 9999999999}),
            "refresh_token": "refresh_invalid",
            "id_token": "id_1",
            "account_id": "acct_1",
        },
    )
    codex_path = tmp_path / ".codex" / "auth.json"
    codex_path.parent.mkdir()
    codex_path.write_text('{"preserve": true}', encoding="utf-8")
    monkeypatch.setattr(
        creds_module,
        "_refresh_access_token",
        lambda refresh: (_ for _ in ()).throw(
            creds_module.ChatGPTOAuthRefreshError(401)
        ),
    )

    with pytest.raises(creds_module.ChatGPTOAuthError, match="Reconnect"):
        creds_module.force_refresh_managed_chatgpt_oauth_credentials()

    assert not managed_path.exists()
    assert codex_path.read_text(encoding="utf-8") == '{"preserve": true}'


def test_write_managed_auth_file_stores_complete_bundle(tmp_path):
    from my_claude_code.providers.chatgpt_oauth import oauth_login

    auth_path = tmp_path / ".fcc" / "auth" / "chatgpt-oauth.json"
    oauth_login._write_managed_auth_file(
        {
            "access_token": "access_1",
            "refresh_token": "refresh_1",
            "id_token": "id_1",
            "account_id": "acct_1",
            "expires_in": 3600,
        },
        auth_path=auth_path,
    )

    saved = json.loads(auth_path.read_text(encoding="utf-8"))
    assert saved["version"] == 1
    assert saved["tokens"]["id_token"] == "id_1"


def test_load_credentials_extracts_account_id_from_jwt(tmp_path, monkeypatch):
    import base64

    header = base64.urlsafe_b64encode(b"{}").decode().rstrip("=")
    payload_dict = {"https://api.openai.com/auth": {"chatgpt_account_id": "acct_123"}}
    payload = (
        base64.urlsafe_b64encode(json.dumps(payload_dict).encode()).decode().rstrip("=")
    )
    token = f"{header}.{payload}."

    _store_managed_credentials(
        tmp_path,
        monkeypatch,
        {
            "access_token": token,
            "refresh_token": "refresh_1",
            "id_token": "id_1",
        },
    )

    creds = load_chatgpt_oauth_credentials()

    assert creds.account_id == "acct_123"


def test_build_headers_matches_opencode_shape(chatgpt_oauth_provider):
    from my_claude_code.providers.chatgpt_oauth.credentials import (
        ChatGPTOAuthCredentials,
    )
    from my_claude_code.providers.chatgpt_oauth.provider import _build_headers

    credentials = ChatGPTOAuthCredentials(
        access_token="test_token",
        account_id="acct_123",
    )
    headers = _build_headers(credentials, chatgpt_oauth_provider._session_id)

    assert headers["Authorization"] == "Bearer test_token"
    assert headers["originator"] == "codex_cli_rs"
    assert headers["session-id"] == chatgpt_oauth_provider._session_id
    assert "User-Agent" in headers
    assert headers["User-Agent"].startswith("codex_cli_rs/")
    assert headers["ChatGPT-Account-ID"] == "acct_123"


def test_session_id_is_stable_per_provider():
    from my_claude_code.providers.base import ProviderConfig

    config = ProviderConfig(
        api_key="x",
        base_url="",
        rate_limit=10,
        rate_window=60,
        max_concurrency=5,
        http_read_timeout=300.0,
        http_write_timeout=10.0,
        http_connect_timeout=60.0,
        proxy="",
    )
    provider1 = ChatGPTOAuthProvider(
        config,
        rate_limiter=passthrough_rate_limiter(),
    )
    provider2 = ChatGPTOAuthProvider(
        config,
        rate_limiter=passthrough_rate_limiter(),
    )
    assert provider1._session_id
    assert provider1._session_id == provider1._session_id
    assert provider1._session_id != provider2._session_id


def test_the_hand_written_filter_is_gone():
    """``_is_chatgpt_oauth_model`` and its three literals no longer exist.

    Replaces ``test_model_filter_logic``, which asserted the filter's answers
    one id at a time -- and passed, including for ``gpt-5.4-mini``, five days
    after OpenAI retired it. A test can only pin what the code claims, and
    what the code claimed was wrong; the replacement pins that the claim is no
    longer being made anywhere.
    """
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module

    source = Path(provider_module.__file__).read_text(encoding="utf-8")
    assert not hasattr(provider_module, "_is_chatgpt_oauth_model")
    for banned in (
        "_CHATGPT_OAUTH_ALLOWED_MODELS",
        "_CHATGPT_OAUTH_DISALLOWED_MODELS",
        "_CHATGPT_OAUTH_MIN_GPT_VERSION",
        "_CHATGPT_OAUTH_STATIC_MODELS",
    ):
        assert banned not in source
    # The version heuristic that could not read "gpt-5.10" is gone with it.
    assert "gpt-(" not in source


def test_perform_chatgpt_oauth_login_writes_managed_auth_file(tmp_path, monkeypatch):
    import base64

    from my_claude_code.providers.chatgpt_oauth import oauth_login

    monkeypatch.setattr(oauth_login, "CHATGPT_OAUTH_POLL_SAFETY_MS", 1)
    auth_file = tmp_path / ".fcc" / "auth" / "chatgpt-oauth.json"

    header = base64.urlsafe_b64encode(b"{}").decode().rstrip("=")
    payload = (
        base64.urlsafe_b64encode(
            json.dumps(
                {"https://api.openai.com/auth": {"chatgpt_account_id": "acct_xyz"}}
            ).encode()
        )
        .decode()
        .rstrip("=")
    )
    access_token = f"{header}.{payload}."

    responses = {
        ("POST", oauth_login.CHATGPT_OAUTH_DEVICE_URL): {
            "json": {
                "device_auth_id": "device_1",
                "user_code": "ABCD-EFGH",
                "interval": "1",
            }
        },
        ("POST", oauth_login.CHATGPT_OAUTH_DEVICE_TOKEN_URL): {
            "json": {
                "authorization_code": "auth_code_1",
                "code_verifier": "verifier_1",
            }
        },
        ("POST", oauth_login.CODEX_OAUTH_TOKEN_URL): {
            "json": {
                "access_token": access_token,
                "refresh_token": "refresh_1",
                "id_token": "id_1",
                "expires_in": 3600,
            }
        },
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        payload = responses[("POST", str(request.url))]
        return httpx.Response(200, json=payload["json"])

    fake_client = httpx.Client(transport=httpx.MockTransport(_handler))
    tokens = oauth_login.perform_chatgpt_oauth_login(
        timeout_seconds=2,
        auth_path=auth_file,
        http_client=fake_client,
    )

    assert tokens["access_token"] == access_token
    assert tokens["account_id"] == "acct_xyz"
    assert auth_file.exists()
    saved = json.loads(auth_file.read_text(encoding="utf-8"))
    assert saved["tokens"]["access_token"] == access_token
    assert saved["tokens"]["refresh_token"] == "refresh_1"
    assert "expires_at" in saved["tokens"]


def test_the_device_flow_sends_the_codex_client_identity_on_the_wire():
    """Both device endpoints carry the identity the inference path carries.

    The device flow used to send the retired tool's name and a version -- a
    second identity on the same provider, and one the vendor's own client never
    spells. This pins the header on the wire with a fake transport: no live
    call reaches the device or token endpoint.
    """
    from my_claude_code.providers.chatgpt_oauth import oauth_login

    requests: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if str(request.url) == oauth_login.CHATGPT_OAUTH_DEVICE_URL:
            return httpx.Response(
                200,
                json={
                    "device_auth_id": "device_1",
                    "user_code": "ABCD-EFGH",
                    "interval": "1",
                },
            )
        assert str(request.url) == oauth_login.CHATGPT_OAUTH_DEVICE_TOKEN_URL
        return httpx.Response(
            200,
            json={"authorization_code": "auth_code_1", "code_verifier": "verifier_1"},
        )

    fake_client = httpx.Client(transport=httpx.MockTransport(_handler))
    device_auth_id, user_code, _ = oauth_login._initiate_device_auth(fake_client)
    oauth_login._poll_device_auth(
        device_auth_id,
        user_code,
        deadline=float("inf"),
        interval_ms=1,
        http_client=fake_client,
    )

    expected = (
        f"{CODEX_OAUTH_ORIGINATOR}/{package_version()} "
        f"({platform.system()} {platform.release()}; {platform.machine()})"
    )
    assert len(requests) == 2
    for request in requests:
        assert "free-claude-code" not in request.headers["User-Agent"]
        assert request.headers["User-Agent"] == expected
        assert request.headers["originator"] == CODEX_OAUTH_ORIGINATOR
    assert requests[0].headers["User-Agent"] == requests[1].headers["User-Agent"]
    assert json.loads(requests[0].content) == {"client_id": CODEX_OAUTH_CLIENT_ID}
    assert json.loads(requests[1].content) == {
        "device_auth_id": device_auth_id,
        "user_code": user_code,
    }


def test_the_device_flow_and_the_inference_path_agree_on_the_client_identity():
    """One provider, one identity -- the invariant this change creates.

    ``oauth_login._user_agent`` returned a second, unrelated string, so an edit
    to either builder could silently split the two again.
    """
    from my_claude_code.providers.chatgpt_oauth import oauth_login
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module

    assert oauth_login._user_agent() == provider_module._user_agent()


@pytest.mark.asyncio
async def test_stream_response_uses_send_not_stream_context_manager(
    chatgpt_oauth_provider,
):
    """Regression: awaiting httpx.AsyncClient.stream() raises TypeError."""
    from unittest.mock import MagicMock

    request = MessagesRequest(
        model="gpt-5",
        messages=[Message(role="user", content="hi")],
    )

    async def _raw_stream():
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        yield b'data: {"type":"response.completed","response":{}}\n\n'

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.aiter_raw = _raw_stream
    fake_response.aclose = AsyncMock()

    client = chatgpt_oauth_provider._client
    client.build_request = MagicMock(return_value=MagicMock())
    client.send = AsyncMock(return_value=fake_response)

    chunks = [
        chunk
        async for chunk in chatgpt_oauth_provider.stream_response(
            request, request_id="req_1"
        )
    ]

    assert any("content_block_start" in chunk and "text" in chunk for chunk in chunks)
    assert any("text_delta" in chunk and "hello" in chunk for chunk in chunks)
    client.send.assert_awaited_once()
    send_call = client.send.await_args
    assert send_call is not None
    assert send_call.kwargs.get("stream") is True
    fake_response.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_stream_response_refreshes_managed_credentials_once_after_401(
    monkeypatch,
):
    from unittest.mock import MagicMock

    from my_claude_code.config.constants import (
        CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    )
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module
    from my_claude_code.providers.chatgpt_oauth.credentials import (
        ChatGPTOAuthCredentials,
    )

    provider = ChatGPTOAuthProvider(
        _provider_config(api_key=CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE),
        rate_limiter=passthrough_rate_limiter(),
    )
    rejected = ChatGPTOAuthCredentials(
        access_token="access_old",
        account_id="acct_1",
        refresh_token="refresh_old",
        source_name="fcc-managed",
    )
    refreshed = ChatGPTOAuthCredentials(
        access_token="access_new",
        account_id="acct_1",
        refresh_token="refresh_new",
        source_name="fcc-managed",
    )
    refresh_calls: list[str] = []
    monkeypatch.setattr(
        provider_module,
        "load_chatgpt_oauth_credentials",
        lambda **kwargs: rejected,
    )

    def _refresh(account_id=None):
        # 7.30.0 threads the account id through, so the 401 path refreshes the
        # account that served the request rather than whichever one is first.
        refresh_calls.append(str(account_id))
        return refreshed

    monkeypatch.setattr(
        provider_module,
        "force_refresh_managed_chatgpt_oauth_credentials",
        _refresh,
    )

    unauthorized = MagicMock(status_code=401)
    unauthorized.aclose = AsyncMock()

    async def _raw_stream():
        yield b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
        yield b'data: {"type":"response.completed","response":{}}\n\n'

    success = MagicMock(status_code=200)
    success.aiter_raw = _raw_stream
    success.aclose = AsyncMock()
    provider._send_stream_request = AsyncMock(side_effect=[unauthorized, success])
    request = MessagesRequest(
        model="gpt-5",
        messages=[Message(role="user", content="hi")],
    )

    chunks = [chunk async for chunk in provider.stream_response(request)]

    assert any("text_delta" in chunk and "ok" in chunk for chunk in chunks)
    assert len(refresh_calls) == 1
    assert provider._send_stream_request.await_count == 2
    second_call = provider._send_stream_request.await_args_list[1]
    assert second_call.kwargs["headers"]["Authorization"] == "Bearer access_new"
    unauthorized.aclose.assert_awaited_once()
    success.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_list_model_ids_falls_back_to_the_seed_when_nothing_answers(
    chatgpt_oauth_provider, monkeypatch
):
    """No Codex, no log, no network: the picker is still drawn, and says so.

    Replaces the pair of models.dev tests that used to live here. models.dev
    is no longer an *existence* rung for this provider -- its ``openai``
    bucket describes the paid API deployment and carries 44 ids this surface
    has never served -- but it is still the source of every number, through
    the alias that was already there and is untouched.
    """
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module

    monkeypatch.setattr(
        provider_module.ChatGPTOAuthProvider,
        "_gateway_catalogue_bundle",
        AsyncMock(return_value=({}, {}, None)),
    )
    monkeypatch.setattr(provider_module, "vendor_client_evidence", dict)
    monkeypatch.setattr(provider_module, "observed_evidence", dict)

    evidence = await chatgpt_oauth_provider.list_model_evidence()

    assert set(evidence) == set(provider_module.CHATGPT_OAUTH_SEED_MODELS)
    assert all(
        item.provenance is ModelListingProvenance.SEED for item in evidence.values()
    )
    # The seed is not filtered by anything: the list it replaced held fifteen
    # ids of which the filter reading it deleted eight.
    assert len(provider_module.CHATGPT_OAUTH_SEED_MODELS) == len(evidence)


def _record_body_builder(monkeypatch, calls: list):
    """Replace the provider's body builder with a recorder of its kwargs."""
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module

    def _record(request, *, reasoning, **kwargs):
        calls.append(reasoning)
        return {"model": request.model, "input": [], "tools": []}

    monkeypatch.setattr(provider_module, "build_chatgpt_oauth_request_body", _record)


def test_preflight_stream_passes_the_policy_to_the_body_builder(
    chatgpt_oauth_provider, monkeypatch
):
    calls: list = []
    _record_body_builder(monkeypatch, calls)
    policy = ReasoningPolicy.on(effort=ReasoningEffort.HIGH)

    chatgpt_oauth_provider.preflight_stream(_reasoning_request(), reasoning=policy)

    assert calls == [policy]


class _ProbeStop(BaseException):
    """Ends a probe stream right after the body is built, past every handler."""


@pytest.mark.asyncio
async def test_stream_response_passes_the_policy_to_the_body_builder(
    chatgpt_oauth_provider, monkeypatch
):
    calls: list = []
    _record_body_builder(monkeypatch, calls)
    policy = ReasoningPolicy.off()

    async def _stop(**_kwargs: object) -> None:
        raise _ProbeStop

    monkeypatch.setattr(chatgpt_oauth_provider, "_send_stream_request", _stop)
    with pytest.raises(_ProbeStop):
        async for _chunk in chatgpt_oauth_provider.stream_response(
            _reasoning_request(), reasoning=policy
        ):
            pass

    assert calls == [policy]


def test_tool_result_image_stays_inside_function_call_output():
    """The Responses dialect can carry the picture; it must not be hoisted.

    ``FunctionCallOutput.output`` accepts a list of content parts including
    ``input_image``, so the image stays attached to the call that produced it --
    no extra user message, no boundary part, nothing for the model to
    misattribute.
    """
    request = MessagesRequest.model_validate(
        {
            "model": "gpt-5",
            "messages": [
                {"role": "user", "content": "screenshot it"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "take_screenshot",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {"type": "text", "text": "captured"},
                                {
                                    "type": "image",
                                    "source": {
                                        "type": "base64",
                                        "media_type": "image/png",
                                        "data": "QUJDRA==",
                                    },
                                },
                            ],
                        }
                    ],
                },
            ],
        }
    )

    body = build_chatgpt_oauth_request_body(request, reasoning=DEFAULT_REASONING_POLICY)

    outputs = [item for item in body["input"] if item["type"] == "function_call_output"]
    assert len(outputs) == 1
    parts = outputs[0]["output"]
    assert parts[0]["type"] == "input_text"
    assert "captured" in parts[0]["text"]
    assert parts[1] == {
        "type": "input_image",
        "image_url": "data:image/png;base64,QUJDRA==",
    }
    # No hoisted user turn: the image never left the tool result.
    user_messages = [
        item
        for item in body["input"]
        if item.get("type") == "message" and item.get("role") == "user"
    ]
    assert all(
        part.get("type") != "input_image"
        for item in user_messages
        for part in item["content"]
        if isinstance(part, dict)
    )


def test_text_only_tool_result_output_is_still_a_bare_string():
    """The no-regression guard for every tool result that carried no media."""
    request = MessagesRequest.model_validate(
        {
            "model": "gpt-5",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "bash",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": "plain text",
                        }
                    ],
                },
            ],
        }
    )

    body = build_chatgpt_oauth_request_body(request, reasoning=DEFAULT_REASONING_POLICY)

    outputs = [item for item in body["input"] if item["type"] == "function_call_output"]
    assert outputs == [
        {
            "type": "function_call_output",
            "call_id": "toolu_1",
            "output": "plain text",
        }
    ]


# ------------------------------------------------- prompt-cache usage (6.68.2)


def _completed_frame(usage: dict[str, object]) -> dict[str, object]:
    """One terminal Responses frame carrying a usage block."""
    return {"type": "response.completed", "response": {"usage": usage}}


def _message_delta_usage(usage: dict[str, object]) -> dict[str, int]:
    """Run one completed frame through the converter and read the SSE usage."""
    from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger

    ledger = AnthropicStreamLedger("msg_1", "gpt-5.6-sol", input_tokens=0)
    converter = ChatGPTOAuthStreamConverter(ledger)
    events = list(converter.feed(_completed_frame(usage)))
    events += list(converter.finish())

    for event in events:
        if '"type": "message_delta"' not in event:
            continue
        payload = event.split("data: ", 1)[1].strip()
        return json.loads(payload)["usage"]
    raise AssertionError("the converter emitted no message_delta")


#: The shape the endpoint actually sends, as Codex CLI 0.153.4 deserialises it.
_REAL_USAGE: dict[str, object] = {
    "input_tokens": 1000,
    "input_tokens_details": {"cached_tokens": 900},
    "output_tokens": 50,
    "output_tokens_details": {"reasoning_tokens": 20},
    "total_tokens": 1050,
}


def test_response_completed_reports_cache_read_tokens():
    """The first inch of a pipe that was complete everywhere else.

    Before 6.68.2 the converter read ``input_tokens``/``output_tokens`` and
    stopped, so 11,132 consecutive chatgpt_oauth rows recorded a NULL cache
    column while the endpoint was reporting the number all along.
    """

    assert _message_delta_usage(dict(_REAL_USAGE)) == {
        "input_tokens": 100,
        "output_tokens": 50,
        "cache_read_input_tokens": 900,
    }


def test_input_plus_cache_read_equals_the_upstream_prompt_count():
    """The anti-double-count invariant, as arithmetic.

    A Responses ``input_tokens`` includes what the cache served; Anthropic's
    excludes it. Renaming one to the other inflates every warm prompt -- the
    4.22.1 defect. This is the test that would have caught it.
    """

    usage = _message_delta_usage(dict(_REAL_USAGE))

    assert usage["input_tokens"] + usage["cache_read_input_tokens"] == 1000


def test_a_usage_block_with_no_details_reports_nothing_rather_than_zero():
    """NULL must stay NULL: no details block means the hit was never measured."""

    usage = _message_delta_usage(
        {"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050}
    )

    assert "cache_read_input_tokens" not in usage
    assert "cache_creation_input_tokens" not in usage
    assert usage["input_tokens"] == 1000


def test_a_reported_zero_cache_read_is_recorded_as_zero():
    """And 0 must stay 0: the upstream measured, and found no hit.

    The other half of the pair. A provider that reports zero produces zeros in
    the column, the way open_router does; one that is never read produces
    nothing at all, the way this provider did for 11,132 requests.
    """

    usage = _message_delta_usage(
        {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 50,
        }
    )

    assert usage["cache_read_input_tokens"] == 0
    assert usage["input_tokens"] == 1000


def test_a_reported_cache_write_reaches_the_anthropic_name():
    """``cache_write_tokens`` is the write side, under Anthropic's spelling.

    It is not subtracted from the prompt count: only the read side is double
    counted by a straight rename, which is what ``openai_chat`` established.
    """

    usage = _message_delta_usage(
        {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 900, "cache_write_tokens": 40},
            "output_tokens": 50,
        }
    )

    assert usage["cache_creation_input_tokens"] == 40
    assert usage["input_tokens"] == 100


@pytest.mark.asyncio
async def test_cache_read_reaches_the_request_log_row(tmp_path):
    """End to end: a real-shaped frame becomes a row with the column filled.

    The converter's own SSE output is driven through the ordinary capture
    wrapper and the row is read back, so this proves the dashboard changes --
    not merely that the converter emits a key.
    """
    from collections.abc import AsyncIterator

    from my_claude_code.api.request_capture import RequestCapture
    from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger
    from my_claude_code.core.request_log import RequestLogStore

    store = RequestLogStore(tmp_path / "requests.db")
    ledger = AnthropicStreamLedger("msg_1", "gpt-5.6-sol", input_tokens=0)
    converter = ChatGPTOAuthStreamConverter(ledger)

    frames = [ledger.message_start()]
    frames += list(
        converter.feed({"type": "response.output_text.delta", "delta": "hi"})
    )
    frames += list(converter.feed(_completed_frame(dict(_REAL_USAGE))))
    frames += list(converter.finish())

    capture = RequestCapture(
        store,
        request_id="req_cache",
        endpoint="/v1/messages",
        protocol="anthropic",
        stream=True,
        requested_model="gpt-5.6-sol",
        input_text="hello",
        params=None,
    )

    async def body() -> AsyncIterator[str]:
        for frame in frames:
            yield frame

    async for _ in capture.wrap(body()):
        pass
    store.close()

    row = store.get_request("req_cache")
    assert row is not None
    assert row["cache_read_tokens"] == 900
    assert row["tokens_in"] == 100
    # The prompt really was 1,000 tokens; 900 of them came from the cache.
    assert row["tokens_in"] + row["cache_read_tokens"] == 1000


def test_adaptive_body_uses_top_rung_and_records_actual_effort() -> None:
    """P3: ADAPTIVE on ChatGPT OAuth sends top rung and logs the actual effort."""
    from my_claude_code.core.wire_capture import _WIRE_TRACE, install_wire_trace

    trace = install_wire_trace()
    try:
        body = build_chatgpt_oauth_request_body(
            _reasoning_request("gpt-6-luna"),
            reasoning=ReasoningPolicy.adaptive(),
        )
        adaptations = list(trace.reasoning_adaptations)
    finally:
        _WIRE_TRACE.set(None)

    assert body["reasoning"] == {"effort": "max", "summary": "auto"}
    assert len(adaptations) == 1
    assert adaptations[0].message is not None
    assert "'max'" in adaptations[0].message
    assert "'medium'" not in adaptations[0].message


def test_responses_builder_without_override_keeps_medium_byte_identical() -> None:
    """Non-ChatGPT Responses callers stay byte-identical when unspecified_effort=None."""
    from my_claude_code.providers.openai_responses.conversion import (
        build_responses_request_body,
    )

    for policy in (
        DEFAULT_REASONING_POLICY,
        ReasoningPolicy.on(),
        ReasoningPolicy.adaptive(),
    ):
        body = build_responses_request_body(_reasoning_request(), reasoning=policy)
        assert body["reasoning"] == {"effort": "medium", "summary": "auto"}


def test_f_rf1_suppressed_default_omits_reasoning_block_on_responses_doors() -> None:
    """When gating suppresses reasoning to DEFAULT, omit reasoning instead of emitting medium."""
    from my_claude_code.core.wire_capture import set_reasoning_suppressed
    from my_claude_code.providers.openai_responses.conversion import (
        build_responses_passthrough_body,
        build_responses_request_body,
    )

    req_with_envelope = _reasoning_request().model_copy(
        update={
            "responses_envelope": {
                "input": [{"role": "user", "content": "hi"}],
                "reasoning": {"effort": "medium", "summary": "auto"},
            }
        }
    )

    set_reasoning_suppressed(True)
    try:
        responses_body = build_responses_request_body(
            _reasoning_request(), reasoning=DEFAULT_REASONING_POLICY
        )
        passthrough_body = build_responses_passthrough_body(
            req_with_envelope, reasoning=DEFAULT_REASONING_POLICY
        )
        oauth_body = build_chatgpt_oauth_request_body(
            _reasoning_request(), reasoning=DEFAULT_REASONING_POLICY
        )
        # Explicit ON with effort still emits effort even if context flag were set.
        explicit_body = build_responses_request_body(
            _reasoning_request(),
            reasoning=ReasoningPolicy.on(effort=ReasoningEffort.HIGH),
        )
    finally:
        set_reasoning_suppressed(False)

    assert "reasoning" not in responses_body
    assert "include" not in responses_body
    assert "reasoning" not in passthrough_body
    assert "reasoning" not in oauth_body
    assert "include" not in oauth_body
    assert explicit_body["reasoning"] == {"effort": "high", "summary": "auto"}

    # Unrestricted historical DEFAULT stays 100% preserved.
    unrestricted = build_responses_request_body(
        _reasoning_request(), reasoning=DEFAULT_REASONING_POLICY
    )
    assert unrestricted["reasoning"] == {"effort": "medium", "summary": "auto"}


@pytest.mark.asyncio
async def test_provider_adaptive_and_unspecified_on_use_top_rung_and_clamp_via_capability_and_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P3: ChatGPTOAuthProvider sends TOP_RUNG for ADAPTIVE and ON(effort=None),
    clamped by models.dev capability and RecoveryMemory rejections, while keeping
    DEFAULT and explicit efforts unchanged.
    """
    from my_claude_code.application.model_metadata import ModelReasoningCapability
    from my_claude_code.core.wire_capture import _WIRE_TRACE, install_wire_trace
    from my_claude_code.providers.chatgpt_oauth import provider as provider_module

    sent_bodies: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_bodies.append(body)
        if (
            body.get("reasoning", {}).get("effort") == "max"
            and body.get("model") == "gpt-6-reject-max"
        ):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Unsupported value: 'max' is not supported with this model. Supported values are: 'low', 'medium', 'high', 'xhigh'.",
                        "type": "invalid_request_error",
                        "param": "reasoning.effort",
                        "code": "unsupported_value",
                    }
                },
            )

        async def _sse():
            yield b'data: {"type":"response.output_text.delta","delta":"ok"}\n\n'
            yield b'data: {"type":"response.completed","response":{}}\n\n'

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(),
        )

    provider = ChatGPTOAuthProvider(
        _provider_config(),
        rate_limiter=passthrough_rate_limiter(),
        account_id="acct_p3",
    )
    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))

    # 1. Model with full/unknown capability: ADAPTIVE & ON(effort=None) send "max".
    monkeypatch.setattr(
        provider_module,
        "model_reasoning_capability_from_models_dev",
        lambda _pid, model_id: (
            ModelReasoningCapability(
                can_reason=True,
                supports_effort_control=True,
                supported_efforts=frozenset(
                    {
                        ReasoningEffort.LOW,
                        ReasoningEffort.MEDIUM,
                        ReasoningEffort.HIGH,
                        ReasoningEffort.XHIGH,
                    }
                ),
            )
            if model_id == "gpt-5.5"
            else None
        ),
    )

    trace = install_wire_trace()
    try:
        _ = [
            c
            async for c in provider.stream_response(
                _reasoning_request("gpt-6-luna"),
                reasoning=ReasoningPolicy.adaptive(),
            )
        ]
        _ = [
            c
            async for c in provider.stream_response(
                _reasoning_request("gpt-6-luna"),
                reasoning=ReasoningPolicy.on(),
            )
        ]
        _ = [
            c
            async for c in provider.stream_response(
                _reasoning_request("gpt-5.5"),
                reasoning=ReasoningPolicy.adaptive(),
            )
        ]
        _ = [
            c
            async for c in provider.stream_response(
                _reasoning_request("gpt-6-luna"),
                reasoning=DEFAULT_REASONING_POLICY,
            )
        ]
        _ = [
            c
            async for c in provider.stream_response(
                _reasoning_request("gpt-6-luna"),
                reasoning=ReasoningPolicy.on(effort=ReasoningEffort.LOW),
            )
        ]
        _ = [
            c
            async for c in provider.stream_response(
                _reasoning_request("gpt-6-luna"),
                reasoning=ReasoningPolicy.off(),
            )
        ]
        adaptations = list(trace.reasoning_adaptations)
    finally:
        _WIRE_TRACE.set(None)

    assert sent_bodies[0]["reasoning"] == {"effort": "max", "summary": "auto"}
    assert sent_bodies[1]["reasoning"] == {"effort": "max", "summary": "auto"}
    assert sent_bodies[2]["reasoning"] == {"effort": "xhigh", "summary": "auto"}
    assert sent_bodies[3]["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert sent_bodies[4]["reasoning"] == {"effort": "low", "summary": "auto"}
    assert "reasoning" not in sent_bodies[5]
    assert [
        a.message for a in adaptations if a.message is not None and "'max'" in a.message
    ]
    assert [
        a.message
        for a in adaptations
        if a.message is not None and "'xhigh'" in a.message
    ]

    # 2. Model whose host rejects "max" with 400: RecoveryMemory learns "max"
    # is rejected and the next ADAPTIVE / ON(effort=None) request picks "xhigh".
    sent_bodies.clear()
    _ = [
        c
        async for c in provider.stream_response(
            _reasoning_request("gpt-6-reject-max"),
            reasoning=ReasoningPolicy.adaptive(),
        )
    ]
    assert sent_bodies[0]["reasoning"] == {"effort": "max", "summary": "auto"}
    assert "reasoning" not in sent_bodies[1]
    _ = [
        c
        async for c in provider.stream_response(
            _reasoning_request("gpt-6-reject-max"),
            reasoning=ReasoningPolicy.on(),
        )
    ]
    assert sent_bodies[2]["reasoning"] == {"effort": "xhigh", "summary": "auto"}


# --------------------------------------------------------------------------
# R06: closing the outer stream closes the inner generator's response now
# --------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_closing_stream_response_mid_stream_closes_the_response_before_aclose_returns() -> (
    None
):
    """R06: the inner response closes inside aclose(), before it returns."""
    import asyncio
    from typing import Any
    from unittest.mock import MagicMock

    from my_claude_code.providers.rate_limit import ProviderRateLimiter

    class _SingleSlotLimiter(ProviderRateLimiter):
        def __init__(self) -> None:
            super().__init__(rate_limit=1_000_000, rate_window=1.0, max_concurrency=1)

        async def execute_with_retry(self, fn, *args, **kwargs):
            kwargs.pop("provider_failure_override", None)
            return await fn(*args, **kwargs)

    limiter = _SingleSlotLimiter()
    provider = ChatGPTOAuthProvider(
        _provider_config(max_concurrency=1),
        rate_limiter=limiter,
        account_id="test_account_id",
    )
    parked = asyncio.Event()

    async def _raw_stream():
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        await parked.wait()

    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.headers = {}
    fake_response.aiter_raw = _raw_stream
    fake_response.aclose = AsyncMock()
    client = provider._client
    client.build_request = MagicMock(return_value=MagicMock())
    client.send = AsyncMock(return_value=fake_response)

    request = MessagesRequest(
        model="gpt-5", messages=[Message(role="user", content="hi")]
    )
    stream: Any = provider.stream_response(request, request_id="req_early_close")
    first = await anext(stream)
    assert first
    assert fake_response.aclose.await_count == 0
    assert limiter._concurrency_sem.locked() is True

    await stream.aclose()
    # No loop turn in between: the response close and the concurrency-slot
    # release already ran inside the aclose() call.
    assert fake_response.aclose.await_count == 1
    assert limiter._concurrency_sem.locked() is False
    parked.set()


@pytest.mark.asyncio
async def test_cancelling_stream_response_mid_stream_closes_the_response_and_reports_close_failure(
    monkeypatch,
) -> None:
    """R06: a failing inner close mid-stream is traced, not left to a finalizer."""
    import asyncio
    from typing import Any
    from unittest.mock import MagicMock

    import my_claude_code.core.trace as trace_module

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(
        trace_module, "trace_event", lambda **fields: events.append(fields)
    )
    parked = asyncio.Event()

    async def _raw_stream():
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        await parked.wait()

    provider = ChatGPTOAuthProvider(
        _provider_config(),
        rate_limiter=passthrough_rate_limiter(),
        account_id="test_account_id",
    )
    fake_response = MagicMock()
    fake_response.status_code = 200
    fake_response.headers = {}
    fake_response.aiter_raw = _raw_stream
    fake_response.aclose = AsyncMock(side_effect=RuntimeError("close boom"))
    client = provider._client
    client.build_request = MagicMock(return_value=MagicMock())
    client.send = AsyncMock(return_value=fake_response)

    request = MessagesRequest(
        model="gpt-5", messages=[Message(role="user", content="hi")]
    )
    stream: Any = provider.stream_response(request, request_id="req_close_fail")
    first = await anext(stream)
    assert first

    await stream.aclose()
    assert fake_response.aclose.await_count == 1
    close_failed = [
        entry for entry in events if entry.get("event") == "stream.input.close_failed"
    ]
    assert len(close_failed) == 1
    assert close_failed[0]["owner"] == "chatgpt_oauth"
    assert close_failed[0]["source"] == "provider"
    # The inner stream classifies its own close failure exactly as it classifies
    # any request failure (unchanged); the outer close reports it as the close
    # error with the GeneratorExit it was closing under preserved.
    assert close_failed[0]["close_exc_type"] == "ExecutionFailure"
    assert close_failed[0]["preserved_exc_type"] == "GeneratorExit"

    # A consumer task cancelled while parked mid-stream closes the response as
    # the inner stream unwinds, exactly once, before the task finishes.
    parked_cancel = asyncio.Event()

    async def _raw_stream_2():
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        await parked_cancel.wait()

    provider2 = ChatGPTOAuthProvider(
        _provider_config(),
        rate_limiter=passthrough_rate_limiter(),
        account_id="test_account_id",
    )
    fake_response2 = MagicMock()
    fake_response2.status_code = 200
    fake_response2.headers = {}
    fake_response2.aiter_raw = _raw_stream_2
    fake_response2.aclose = AsyncMock()
    client2 = provider2._client
    client2.build_request = MagicMock(return_value=MagicMock())
    client2.send = AsyncMock(return_value=fake_response2)
    stream2: Any = provider2.stream_response(
        MessagesRequest(model="gpt-5", messages=[Message(role="user", content="hi")]),
        request_id="req_cancel_mid",
    )
    assert await anext(stream2)
    # Drain the events the converter buffered from the one frame until the
    # next read parks on the still-open upstream, then cancel that read.
    for _ in range(50):
        pending = asyncio.create_task(anext(stream2))
        await asyncio.sleep(0.01)
        if pending.done():
            assert pending.result()
            continue
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        break
    else:  # pragma: no cover - the stream would have to end on its own
        raise AssertionError("the stream never parked on the upstream read")
    assert fake_response2.aclose.await_count == 1
    parked.set()
    parked_cancel.set()
