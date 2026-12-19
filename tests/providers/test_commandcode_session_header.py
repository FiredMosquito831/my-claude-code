"""Command Code session-identity header (8.88.0, PR-0) on all three doors.

Command Code's Provider API documents ``CommandCode-Session-Id`` on
``/v1/chat/completions``, ``/v1/responses`` and ``/v1/messages``: 1-256
printable ASCII, one stable value per conversation, required from
2026-12-23 00:00 UTC. This release sends the existing restart-stable
``mcc-aff-...`` conversation digest there on the native ``commandcode``
provider only, default ON, with ``COMMANDCODE_SESSION_IDENTITY=false`` as
the opt-out. Every other provider is untouched on and off.
"""

import hashlib
import json
import re
import uuid
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.application.model_metadata import (
    ProviderModelDeclaration,
    ProviderModelInfo,
    ResponseSurface,
)
from my_claude_code.config import settings as config_settings
from my_claude_code.config.constants import COMMANDCODE_SESSION_IDENTITY_DEFAULT
from my_claude_code.config.provider_catalog import (
    CHATGPT_OAUTH_DEFAULT_BASE,
    COMMANDCODE_DEFAULT_BASE,
)
from my_claude_code.config.settings import (
    Settings,
    configured_commandcode_session_identity,
)
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.client_family import client_family_scope
from my_claude_code.core.client_fingerprint import (
    commandcode_session_id_from_headers,
    current_commandcode_session_id,
    install_fingerprint,
)
from my_claude_code.providers.anthropic.provider import AnthropicProvider
from my_claude_code.providers.anthropic_oauth import (
    AnthropicOAuthAuth,
    AnthropicOAuthProvider,
    OAuthTokens,
)
from my_claude_code.providers.antigravity_oauth.provider import (
    AntigravityOAuthProvider,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.chatgpt_oauth.provider import ChatGPTOAuthProvider
from my_claude_code.providers.commandcode.client import CommandCodeProvider
from my_claude_code.providers.mistral import MistralProvider
from my_claude_code.providers.model_listing import set_declared_endpoints_snapshot
from my_claude_code.providers.openai_chat import (
    COMMANDCODE_CHAT_PROFILE,
    GENERIC_OPENAI_PROFILE,
    MISTRAL_CHAT_PROFILE,
    MISTRAL_VIBE_CHAT_PROFILE,
    OPENAI_CHAT_PROFILES,
    create_openai_chat_provider,
    resolve_affinity_digest,
)
from my_claude_code.providers.openai_chat import cache_affinity as cache_affinity_module
from my_claude_code.providers.openai_chat.cache_affinity import (
    COMMANDCODE_SESSION_HEADER_NAME,
    SESSION_IDENTITY_MAX_CHARS,
    SessionIdentitySpec,
    apply_session_identity_header,
    resolve_session_identity_value,
    session_identity_headers,
    valid_session_identity_value,
)
from my_claude_code.providers.openai_chat.profiles import SPECIAL_SURFACE_PROFILES
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.runtime.factory import _SPECIAL_PROVIDER_FACTORIES
from tests.providers.antigravity_fake_upstream import (
    FAKE_ACCESS_TOKEN,
    AntigravityFakeUpstream,
)
from tests.providers.support import (
    passthrough_rate_limiter,
    retrying_rate_limiter,
)

HEADER = COMMANDCODE_SESSION_HEADER_NAME
HEADER_LOWER = HEADER.lower()
DIGEST_SHAPE = re.compile(r"^mcc-aff-[0-9a-f]{32}$")
PRINTABLE_ASCII_1_TO_256 = re.compile(r"^[\x20-\x7e]{1,256}$")

DOOR_CHAT = "chat"
DOOR_RESPONSES = "responses"
DOOR_MESSAGES_NATIVE = "messages-native"
DOOR_MESSAGES_TRANSPORT = "messages-transport"
ALL_DOORS = (
    DOOR_CHAT,
    DOOR_RESPONSES,
    DOOR_MESSAGES_NATIVE,
    DOOR_MESSAGES_TRANSPORT,
)

CHAT_MODEL = "deepseek/deepseek-v4.1-flash"
NATIVE_MESSAGES_MODEL = "claude-sonnet-4-6"
ROOT_SESSION = "cc-root-session-88"

#: Recorded from a detached worktree at the v8.87.3 base commit (1fe5d6cb):
#: path, sorted lower-cased header names and sha256 of the raw body bytes for
#: the same four door requests this file builds.
OFF_BASELINE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "commandcode_session_off_baseline.json"
)


@pytest.fixture(autouse=True)
def _reset_settings_cache() -> Iterator[None]:
    config_settings.get_settings.cache_clear()
    yield
    config_settings.get_settings.cache_clear()


# ---------------------------------------------------------------- fixtures --


def _provider(rate_limiter: ProviderRateLimiter | None = None) -> CommandCodeProvider:
    return CommandCodeProvider(
        ProviderConfig(
            api_key="user_secret_commandcode_key",
            base_url=COMMANDCODE_DEFAULT_BASE,
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            retry_attempts=1,
            early_retry_attempts=1,
            commit_holdback_seconds=0,
        ),
        rate_limiter=rate_limiter
        or ProviderRateLimiter(
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            max_retries=0,
        ),
    )


def _request(
    model: str = CHAT_MODEL,
    *,
    system: str | None = None,
    messages: list[Message] | None = None,
    metadata: dict[str, Any] | None = None,
) -> MessagesRequest:
    return MessagesRequest(
        model=model,
        max_tokens=128,
        messages=(
            messages if messages is not None else [Message(role="user", content="ping")]
        ),
        system=system,
        metadata=metadata,
        stream=True,
    )


def _sse_stream(payload: bytes) -> httpx.Response:
    async def _gen() -> Any:
        yield payload

    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=_gen(),
    )


def _chat_sse(text: str = "from-chat") -> httpx.Response:
    events = [
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": CHAT_MODEL,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}],
        },
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": CHAT_MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        },
    ]
    body = (
        "".join(f"data: {json.dumps(item)}\n\n" for item in events) + "data: [DONE]\n\n"
    ).encode("utf-8")
    return _sse_stream(body)


def _responses_sse(text: str = "from-responses") -> httpx.Response:
    events = [
        {
            "type": "response.created",
            "response": {"id": "resp_1", "model": CHAT_MODEL, "status": "in_progress"},
        },
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
            },
        },
        {
            "type": "response.output_text.delta",
            "output_index": 0,
            "content_index": 0,
            "delta": text,
        },
        {
            "type": "response.completed",
            "response": {
                "id": "resp_1",
                "model": CHAT_MODEL,
                "status": "completed",
                "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            },
        },
    ]
    body = "".join(
        f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in events
    ).encode("utf-8")
    return _sse_stream(body)


def _messages_sse(text: str = "from-messages") -> httpx.Response:
    frames = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": CHAT_MODEL,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 1},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 2},
        },
        {"type": "message_stop"},
    ]
    body = "".join(
        f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in frames
    ).encode("utf-8")
    return _sse_stream(body)


def _recording_handler(
    captured: list[dict[str, Any]],
    *,
    statuses: list[int] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    """Capture every request's path, headers and raw body; answer by door."""

    remaining = list(statuses) if statuses else []

    def handler(request: httpx.Request) -> httpx.Response:
        raw = request.content
        captured.append(
            {
                "path": request.url.path,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "header_counts": {
                    name: len(request.headers.get_list(name))
                    for name in {k.lower() for k in request.headers}
                },
                "raw_body": raw,
                "json": json.loads(raw.decode("utf-8")) if raw else None,
            }
        )
        status = 200
        if remaining:
            status = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        if status != 200:
            return httpx.Response(
                status,
                headers={"content-type": "application/json"},
                json={"error": {"message": "upstream unavailable"}},
            )
        if request.url.path.endswith("/responses"):
            return _responses_sse()
        if request.url.path.endswith("/messages"):
            return _messages_sse()
        return _chat_sse()

    return handler


def _snapshot_endpoints(model_id: str, endpoints: tuple[str, ...]) -> None:
    set_declared_endpoints_snapshot(
        {
            "commandcode": (
                ProviderModelInfo(
                    model_id=model_id,
                    declared=ProviderModelDeclaration(endpoints=endpoints),
                ),
            )
        }
    )


async def _run_commandcode_door(
    door: str,
    request: MessagesRequest,
    *,
    captured: list[dict[str, Any]] | None = None,
    statuses: list[int] | None = None,
    rate_limiter: ProviderRateLimiter | None = None,
    provider: CommandCodeProvider | None = None,
) -> list[dict[str, Any]]:
    """Stream ``request`` through one of the four CommandCode door paths."""

    entries = captured if captured is not None else []
    handler = _recording_handler(entries, statuses=statuses)
    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    owner = provider if provider is not None else _provider(rate_limiter)
    try:
        if door == DOOR_CHAT:
            owner._openai._client._client = mock_http
            await _drain(owner.stream_response(request))
        elif door == DOOR_RESPONSES:
            _snapshot_endpoints(request.model, ("/responses",))
            owner._openai._responses._client = mock_http
            with client_family_scope("messages"):
                await _drain(owner.stream_response(request))
        elif door == DOOR_MESSAGES_NATIVE:
            owner._anthropic._client = mock_http
            await _drain(owner.stream_response(request))
        elif door == DOOR_MESSAGES_TRANSPORT:
            _snapshot_endpoints(
                request.model,
                ("/chat/completions", "/messages", "/responses"),
            )
            owner._openai._messages._provider._client = mock_http
            with client_family_scope("messages"):
                await _drain(owner.stream_response(request))
        else:  # pragma: no cover - a typo in a parametrization
            raise AssertionError(f"unknown door {door!r}")
    finally:
        if provider is None:
            await owner.cleanup()
        await mock_http.aclose()
    return entries


async def _drain(stream: Any) -> list[str]:
    return [chunk async for chunk in stream]


def _request_for_door(door: str, **kwargs: Any) -> MessagesRequest:
    model = NATIVE_MESSAGES_MODEL if door == DOOR_MESSAGES_NATIVE else CHAT_MODEL
    return _request(model, **kwargs)


def _set_setting(monkeypatch: pytest.MonkeyPatch, enabled: bool) -> None:
    monkeypatch.setenv("COMMANDCODE_SESSION_IDENTITY", "true" if enabled else "false")
    config_settings.get_settings.cache_clear()


# ------------------------------------------------------ the setting itself --


def test_the_setting_defaults_on_and_reads_the_documented_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("COMMANDCODE_SESSION_IDENTITY", raising=False)
    config_settings.get_settings.cache_clear()

    assert COMMANDCODE_SESSION_IDENTITY_DEFAULT is True
    assert Settings.model_validate({}).commandcode_session_identity is True
    assert configured_commandcode_session_identity() is True

    _set_setting(monkeypatch, False)
    assert (
        Settings.model_validate(
            {"COMMANDCODE_SESSION_IDENTITY": "false"}
        ).commandcode_session_identity
        is False
    )
    assert configured_commandcode_session_identity() is False

    _set_setting(monkeypatch, True)
    assert configured_commandcode_session_identity() is True


# --------------------------------------------------------- helper contracts --


def test_valid_session_identity_value_is_1_to_256_printable_ascii() -> None:
    assert valid_session_identity_value("a") == "a"
    assert valid_session_identity_value("  padded value  ") == "padded value"
    assert valid_session_identity_value("x" * 256) == "x" * 256
    assert SESSION_IDENTITY_MAX_CHARS == 256
    assert valid_session_identity_value("x" * 257) is None
    assert valid_session_identity_value("") is None
    assert valid_session_identity_value("   ") is None
    assert valid_session_identity_value("line\nbreak") is None
    assert valid_session_identity_value("tab\there") is None
    assert valid_session_identity_value("café") is None
    assert valid_session_identity_value("null\x00") is None
    assert valid_session_identity_value(None) is None
    assert valid_session_identity_value(42) is None


def test_an_inactive_or_absent_spec_returns_nothing_at_all() -> None:
    request = _request()
    assert resolve_session_identity_value(None, request) is None
    disabled = SessionIdentitySpec(enabled=lambda: False)
    assert resolve_session_identity_value(disabled, request) is None
    assert session_identity_headers(None, request) is None
    assert session_identity_headers(disabled, request) is None
    assert apply_session_identity_header({}, None, "value") is None


def test_an_existing_valid_outbound_value_is_never_overwritten() -> None:
    spec = SessionIdentitySpec()
    headers = {HEADER: "client-chosen-value", "Content-Type": "application/json"}
    assert apply_session_identity_header(headers, spec, "mcc-aff-" + "0" * 32) is None
    # Any case of the name counts as the same header.
    lowered: dict[str, str] = {HEADER_LOWER: "client-chosen-value"}
    assert apply_session_identity_header(lowered, spec, "mcc-aff-" + "0" * 32) is None


def test_an_invalid_existing_outbound_value_is_replaced() -> None:
    spec = SessionIdentitySpec()
    digest = "mcc-aff-" + "a" * 32
    headers = {HEADER: "bad\x01value", "Content-Type": "application/json"}
    updated = apply_session_identity_header(headers, spec, digest)
    assert updated == {"Content-Type": "application/json", HEADER: digest}
    assert headers[HEADER] == "bad\x01value", "the input mapping is not mutated"

    lowered: dict[str, str] = {HEADER_LOWER: "x" * 300}
    updated = apply_session_identity_header(lowered, spec, digest)
    assert updated == {HEADER: digest}, "the invalid spelling is removed"


def test_the_inbound_commandcode_header_is_captured_and_cleared() -> None:
    assert (
        commandcode_session_id_from_headers({"CommandCode-Session-Id": " abc "})
        == "abc"
    )
    assert commandcode_session_id_from_headers({HEADER_LOWER: "abc"}) == "abc"
    assert commandcode_session_id_from_headers({"x-other": "abc"}) is None
    assert commandcode_session_id_from_headers(None) is None

    install_fingerprint({HEADER: "inbound-1"})
    assert current_commandcode_session_id() == "inbound-1"
    install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
    assert current_commandcode_session_id() is None


@pytest.mark.parametrize(
    ("request_kwargs", "fingerprint"),
    [
        (
            {"model": CHAT_MODEL},
            {"x-claude-code-session-id": ROOT_SESSION},
        ),
        (
            {
                "model": CHAT_MODEL,
                "metadata": {
                    "user_id": "user_abc_account_123_session_abcdef12-3456-7890"
                },
            },
            None,
        ),
        (
            {"model": CHAT_MODEL, "metadata": {"session_id": "meta-session-7"}},
            None,
        ),
        (
            {
                "model": CHAT_MODEL,
                "system": "You are helpful.",
                "messages": [Message(role="user", content="hello there")],
            },
            None,
        ),
    ],
)
def test_the_value_is_the_existing_affinity_digest_for_each_seed(
    request_kwargs: dict[str, Any], fingerprint: dict[str, str] | None
) -> None:
    try:
        install_fingerprint(fingerprint)
        request = _request(**request_kwargs)
        expected = resolve_affinity_digest(request)
        assert expected is not None
        assert DIGEST_SHAPE.fullmatch(expected), expected
        assert len(expected) == 40

        value = resolve_session_identity_value(SessionIdentitySpec(), request)
        assert value == expected
        headers = session_identity_headers(SessionIdentitySpec(), request)
        assert headers == {HEADER: expected}
    finally:
        install_fingerprint(None)


def test_an_inbound_commandcode_header_is_preserved_when_valid_and_replaced_when_not() -> (
    None
):
    try:
        install_fingerprint(
            {"x-claude-code-session-id": ROOT_SESSION, HEADER: "Client-Id-42"}
        )
        request = _request()
        assert (
            resolve_session_identity_value(SessionIdentitySpec(), request)
            == "Client-Id-42"
        )

        install_fingerprint(
            {"x-claude-code-session-id": ROOT_SESSION, HEADER: "x" * 300}
        )
        value = resolve_session_identity_value(SessionIdentitySpec(), request)
        assert value == resolve_affinity_digest(request)

        install_fingerprint(
            {"x-claude-code-session-id": ROOT_SESSION, HEADER: "bad\x7fvalue"}
        )
        value = resolve_session_identity_value(SessionIdentitySpec(), request)
        assert value == resolve_affinity_digest(request)
    finally:
        install_fingerprint(None)


def test_no_seed_falls_back_to_one_debug_logged_uuid4_per_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fingerprint(None)
    request = _request(
        messages=[Message(role="assistant", content="no user turn, no seed")]
    )
    assert resolve_affinity_digest(request) is None

    logged: list[tuple[str, tuple[Any, ...]]] = []

    class _Recorder:
        def debug(self, message: str, *args: Any) -> None:
            logged.append((message, args))

    monkeypatch.setattr(cache_affinity_module, "logger", _Recorder())

    value = resolve_session_identity_value(SessionIdentitySpec(), request)

    assert value is not None
    parsed = uuid.UUID(value)
    assert parsed.version == 4
    assert PRINTABLE_ASCII_1_TO_256.fullmatch(value)
    assert len(logged) == 1
    assert "uuid4" in logged[0][0]

    # Resolving again for the same request is a fresh fallback value: callers
    # resolve once per outbound request, which is what the door tests prove.
    again = resolve_session_identity_value(SessionIdentitySpec(), request)
    assert again != value
    assert len(logged) == 2


# ------------------------------------------- all three doors: the identity --


@pytest.mark.asyncio
@pytest.mark.parametrize("door", ALL_DOORS)
async def test_every_door_sends_the_commandcode_session_header(door: str) -> None:
    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        request = _request_for_door(door)
        expected = resolve_affinity_digest(request)

        captured = await _run_commandcode_door(door, request)

        assert len(captured) == 1
        sent = captured[0]
        assert sent["path"].endswith(
            {
                DOOR_CHAT: "/chat/completions",
                DOOR_RESPONSES: "/responses",
                DOOR_MESSAGES_NATIVE: "/messages",
                DOOR_MESSAGES_TRANSPORT: "/messages",
            }[door]
        )
        assert sent["headers"].get(HEADER_LOWER) == expected
        assert sent["header_counts"][HEADER_LOWER] == 1
        assert "prompt_cache_key" not in sent["json"]
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
async def test_all_doors_send_the_same_value_for_one_request() -> None:
    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        request = _request()
        expected = resolve_affinity_digest(request)
        assert expected is not None

        values: dict[str, str] = {}
        for door in ALL_DOORS:
            door_request = _request_for_door(door)
            captured = await _run_commandcode_door(door, door_request)
            values[door] = captured[0]["headers"][HEADER_LOWER]

        assert set(values.values()) == {expected}
        assert DIGEST_SHAPE.fullmatch(expected)
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
async def test_two_turns_of_one_conversation_share_the_value_and_another_differs() -> (
    None
):
    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        turn_one = _request(
            system="You are helpful.",
            messages=[Message(role="user", content="first question")],
        )
        turn_two = _request(
            system="You are helpful.",
            messages=[
                Message(role="user", content="first question"),
                Message(role="assistant", content="first answer"),
                Message(role="user", content="follow-up"),
            ],
        )
        first = (await _run_commandcode_door(DOOR_CHAT, turn_one))[0]
        second = (await _run_commandcode_door(DOOR_CHAT, turn_two))[0]
        assert first["headers"][HEADER_LOWER] == second["headers"][HEADER_LOWER]

        install_fingerprint({"x-claude-code-session-id": "another-conversation"})
        other = (await _run_commandcode_door(DOOR_CHAT, turn_one))[0]
        assert other["headers"][HEADER_LOWER] != first["headers"][HEADER_LOWER]
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
async def test_opening_turn_seeds_are_stable_across_turns_without_any_header() -> None:
    install_fingerprint(None)
    turn_one = _request(
        system="System prompt text",
        messages=[Message(role="user", content="opening question")],
    )
    turn_two = _request(
        system="System prompt text",
        messages=[
            Message(role="user", content="opening question"),
            Message(role="assistant", content="opening answer"),
            Message(role="user", content="later question"),
        ],
    )
    other = _request(
        system="System prompt text",
        messages=[Message(role="user", content="a different conversation")],
    )
    first = (await _run_commandcode_door(DOOR_CHAT, turn_one))[0]
    second = (await _run_commandcode_door(DOOR_CHAT, turn_two))[0]
    third = (await _run_commandcode_door(DOOR_CHAT, other))[0]
    assert first["headers"][HEADER_LOWER] == second["headers"][HEADER_LOWER]
    assert first["headers"][HEADER_LOWER] != third["headers"][HEADER_LOWER]
    assert first["headers"][HEADER_LOWER] == resolve_affinity_digest(turn_one)


# --------------------------------------------- setting off: nothing changes --


@pytest.mark.asyncio
@pytest.mark.parametrize("door", ALL_DOORS)
async def test_setting_off_sends_no_header_and_moves_no_other_byte(
    door: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off = v8.87.3: no header, body and every other header exactly as on."""

    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        request = _request_for_door(door)

        on = (await _run_commandcode_door(door, request))[0]
        _set_setting(monkeypatch, False)
        off = (await _run_commandcode_door(door, request))[0]

        assert HEADER_LOWER in on["headers"]
        assert HEADER_LOWER not in off["headers"]
        assert on["raw_body"] == off["raw_body"]
        assert set(on["headers"]) == set(off["headers"]) | {HEADER_LOWER}
        for name, value in off["headers"].items():
            assert on["headers"][name] == value, name
        assert on["json"] == off["json"]
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
@pytest.mark.parametrize("door", ALL_DOORS)
async def test_setting_off_is_byte_identical_to_the_recorded_v873_baseline(
    door: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Off == 8.87.3 measured against the base tree; on == that plus one header."""

    baseline = json.loads(OFF_BASELINE.read_text(encoding="utf-8"))
    assert baseline["base_commit"] == "1fe5d6cb64c9ab5800cbda76953611e2f4171fc1"
    recorded = baseline["doors"][door]

    try:
        install_fingerprint({"x-claude-code-session-id": baseline["root_session"]})
        request = _request_for_door(door, system="You are helpful.")

        _set_setting(monkeypatch, False)
        off = (await _run_commandcode_door(door, request))[0]
        assert off["path"] == recorded["path"]
        assert sorted(off["headers"]) == recorded["header_names"]
        assert HEADER_LOWER not in off["headers"]
        assert hashlib.sha256(off["raw_body"]).hexdigest() == recorded["body_sha256"]

        _set_setting(monkeypatch, True)
        on = (await _run_commandcode_door(door, request))[0]
        assert sorted(on["headers"]) == sorted(
            [*recorded["header_names"], HEADER_LOWER]
        )
        assert hashlib.sha256(on["raw_body"]).hexdigest() == recorded["body_sha256"]
        assert on["headers"][HEADER_LOWER] == resolve_affinity_digest(request)
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
async def test_the_setting_is_hot_on_one_provider_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One provider instance follows the setting on the next request."""

    provider = _provider()
    captured: list[dict[str, Any]] = []
    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        request = _request()
        provider._openai._client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_recording_handler(captured))
        )
        await _drain(provider.stream_response(request))
        assert HEADER_LOWER in captured[0]["headers"]

        _set_setting(monkeypatch, False)
        provider._openai._client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_recording_handler(captured))
        )
        await _drain(provider.stream_response(request))
        assert HEADER_LOWER not in captured[1]["headers"]

        _set_setting(monkeypatch, True)
        provider._openai._client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_recording_handler(captured))
        )
        await _drain(provider.stream_response(request))
        assert HEADER_LOWER in captured[2]["headers"]
        assert (
            captured[0]["headers"][HEADER_LOWER] == captured[2]["headers"][HEADER_LOWER]
        )
    finally:
        install_fingerprint(None)
        await provider.cleanup()


# ------------------------------------------------- inbound header, no seed --


@pytest.mark.asyncio
@pytest.mark.parametrize("door", ALL_DOORS)
async def test_a_valid_inbound_commandcode_header_is_sent_on_every_door(
    door: str,
) -> None:
    try:
        install_fingerprint(
            {
                "x-claude-code-session-id": ROOT_SESSION,
                HEADER_LOWER: "Client-Session-77",
            }
        )
        sent = (await _run_commandcode_door(door, _request_for_door(door)))[0]
        assert sent["headers"][HEADER_LOWER] == "Client-Session-77"
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
async def test_an_invalid_inbound_commandcode_header_is_replaced_by_the_digest() -> (
    None
):
    try:
        install_fingerprint(
            {"x-claude-code-session-id": ROOT_SESSION, HEADER: "y" * 300}
        )
        request = _request()
        sent = (await _run_commandcode_door(DOOR_CHAT, request))[0]
        assert sent["headers"][HEADER_LOWER] == resolve_affinity_digest(request)
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
async def test_no_seed_at_all_sends_a_uuid4_and_never_omits_the_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fingerprint(None)
    request = _request(
        messages=[Message(role="assistant", content="no user turn, no seed")]
    )
    assert resolve_affinity_digest(request) is None

    logged: list[str] = []

    class _Recorder:
        def debug(self, message: str, *args: Any) -> None:
            logged.append(message)

    monkeypatch.setattr(cache_affinity_module, "logger", _Recorder())

    captured: list[dict[str, Any]] = []
    limiter = retrying_rate_limiter()
    await _run_commandcode_door(
        DOOR_CHAT,
        request,
        captured=captured,
        statuses=[500, 200],
        rate_limiter=limiter,
    )

    assert len(captured) == 2, "the 500 was not retried, so nothing was compared"
    values = [entry["headers"].get(HEADER_LOWER) for entry in captured]
    assert values[0] is not None
    assert PRINTABLE_ASCII_1_TO_256.fullmatch(values[0])
    assert uuid.UUID(values[0]).version == 4
    # The retry carries the same per-request value, logged once.
    assert values[0] == values[1]
    assert len(logged) == 1


@pytest.mark.asyncio
async def test_a_retry_keeps_the_seeded_session_identity() -> None:
    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        request = _request()
        captured: list[dict[str, Any]] = []
        await _run_commandcode_door(
            DOOR_CHAT,
            request,
            captured=captured,
            statuses=[500, 200],
            rate_limiter=retrying_rate_limiter(),
        )
        assert len(captured) == 2
        assert (
            captured[0]["headers"][HEADER_LOWER]
            == captured[1]["headers"][HEADER_LOWER]
            == resolve_affinity_digest(request)
        )
    finally:
        install_fingerprint(None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("surface", "door"),
    [
        ("chat_completions", DOOR_CHAT),
        ("responses", DOOR_RESPONSES),
        ("messages", DOOR_MESSAGES_TRANSPORT),
    ],
)
async def test_surface_probes_also_carry_the_session_header(
    surface: str, door: str
) -> None:
    del surface
    try:
        install_fingerprint({"x-claude-code-session-id": ROOT_SESSION})
        request = _request()
        expected = resolve_affinity_digest(request)
        captured: list[dict[str, Any]] = []
        provider = _provider()
        mock_http = httpx.AsyncClient(
            transport=httpx.MockTransport(_recording_handler(captured))
        )
        try:
            if door == DOOR_CHAT:
                provider._openai._client._client = mock_http
                await provider._openai._probe_surface(
                    ResponseSurface.CHAT_COMPLETIONS, request.model
                )
            elif door == DOOR_RESPONSES:
                provider._openai._responses._client = mock_http
                await provider._openai._probe_surface(
                    ResponseSurface.RESPONSES, request.model
                )
            else:
                provider._openai._messages._provider._client = mock_http
                await provider._openai._probe_surface(
                    ResponseSurface.MESSAGES, request.model
                )
        finally:
            await provider.cleanup()
            await mock_http.aclose()

        assert len(captured) == 1
        assert captured[0]["headers"].get(HEADER_LOWER) == expected
    finally:
        install_fingerprint(None)


# ---------------------------------------------- protected / other providers --


PROTECTED_PROVIDER_IDS = (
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


def test_only_the_commandcode_profile_declares_a_session_identity() -> None:
    declared = {
        provider_id
        for provider_id, profile in OPENAI_CHAT_PROFILES.items()
        if profile.session_identity is not None
    }
    declared |= {
        provider_id
        for provider_id, profile in SPECIAL_SURFACE_PROFILES.items()
        if profile.session_identity is not None
    }
    assert declared == {"commandcode"}
    assert COMMANDCODE_CHAT_PROFILE.session_identity is not None
    assert GENERIC_OPENAI_PROFILE.session_identity is None
    assert MISTRAL_CHAT_PROFILE.session_identity is None
    assert MISTRAL_VIBE_CHAT_PROFILE.session_identity is None
    for protected in PROTECTED_PROVIDER_IDS:
        profile = OPENAI_CHAT_PROFILES.get(protected)
        if profile is not None:
            assert profile.session_identity is None, protected
    # The openai alias is the ChatGPT OAuth builder (the same provider class
    # whose wire test below asserts the header absent).
    assert (
        _SPECIAL_PROVIDER_FACTORIES["openai"]
        is _SPECIAL_PROVIDER_FACTORIES["chatgpt_oauth"]
    )


async def _capture_openai_chat_profile(
    provider_id: str, *, limiter: Any = None
) -> dict[str, Any]:
    captured: list[dict[str, Any]] = []
    provider = create_openai_chat_provider(
        provider_id,
        ProviderConfig(
            api_key="sk-test-key",
            base_url="https://example.invalid/v1",
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            commit_holdback_seconds=0,
        ),
        limiter or passthrough_rate_limiter(),
    )
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    provider._client._client = mock_http
    try:
        await _drain(
            provider.stream_response(
                _request(
                    system="You are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        await mock_http.aclose()
    assert len(captured) == 1
    return captured[0]


async def _capture_mistral(provider_id: str) -> dict[str, Any]:
    captured: list[dict[str, Any]] = []
    provider = MistralProvider(
        ProviderConfig(
            api_key="test_mistral_key",
            base_url="https://api.mistral.ai/v1",
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            commit_holdback_seconds=0,
        ),
        rate_limiter=passthrough_rate_limiter(),
        provider_id=provider_id,
    )
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    provider._client._client = mock_http
    try:
        await _drain(
            provider.stream_response(
                _request(
                    system="You are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        await mock_http.aclose()
    assert len(captured) == 1
    return captured[0]


async def _capture_chatgpt_oauth() -> dict[str, Any]:
    captured: list[dict[str, Any]] = []
    provider = ChatGPTOAuthProvider(
        ProviderConfig(
            api_key="test_token",
            base_url=CHATGPT_OAUTH_DEFAULT_BASE,
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            commit_holdback_seconds=0,
        ),
        rate_limiter=passthrough_rate_limiter(),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raw = request.content
        captured.append(
            {
                "path": request.url.path,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "raw_body": raw,
                "json": json.loads(raw.decode("utf-8")) if raw else None,
            }
        )
        payload = (
            b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
            b'data: {"type":"response.completed","response":{}}\n\n'
        )

        async def _body() -> Any:
            yield payload

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_body(),
        )

    provider._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        await _drain(
            provider.stream_response(
                _request(
                    system="You are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        await provider._client.aclose()
    assert len(captured) == 1
    return captured[0]


async def _capture_anthropic(provider_id: str) -> dict[str, Any]:
    captured: list[dict[str, Any]] = []
    provider = AnthropicProvider(
        ProviderConfig(
            api_key="sk-ant-test-key",
            base_url="https://api.anthropic.com/v1",
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            commit_holdback_seconds=0,
        ),
        rate_limiter=passthrough_rate_limiter(),
        provider_id=provider_id,
    )
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    provider._messages._client = mock_http
    try:
        await _drain(
            provider.stream_response(
                _request(
                    model="claude-sonnet-4-6",
                    system="You are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        await mock_http.aclose()
    assert len(captured) == 1
    return captured[0]


async def _capture_anthropic_oauth() -> dict[str, Any]:
    captured: list[dict[str, Any]] = []
    provider = AnthropicOAuthProvider(
        ProviderConfig(
            api_key="",
            base_url="https://api.anthropic.com/v1",
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            retry_attempts=1,
            early_retry_attempts=1,
            commit_holdback_seconds=0,
        ),
        rate_limiter=passthrough_rate_limiter(),
        auth=AnthropicOAuthAuth(
            OAuthTokens(
                access_token="sk-ant-oat01-test-token",
                source="test",
                subscription_type="max",
            )
        ),
    )
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    provider._messages._client = mock_http
    cli_marker = "x-anthropic-billing-header: cc_version=2.1.258; cc_entrypoint=cli;"
    try:
        await _drain(
            provider.stream_response(
                _request(
                    model="claude-sonnet-4-6",
                    system=f"{cli_marker}\nYou are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        await mock_http.aclose()
    assert len(captured) == 1
    return captured[0]


async def _capture_antigravity() -> dict[str, Any]:
    fake = AntigravityFakeUpstream()
    provider = AntigravityOAuthProvider(
        ProviderConfig(
            api_key="",
            base_url=fake.url,
            http_read_timeout=30.0,
            http_connect_timeout=5.0,
            http_write_timeout=5.0,
        ),
        access_token=FAKE_ACCESS_TOKEN,
    )
    try:
        await _drain(
            provider.stream_response(
                _request(
                    model="gemini-3.8-flash",
                    system="You are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        fake.close()
    request = fake.last_request(":streamGenerateContent")
    raw = json.dumps(request.body, sort_keys=True).encode("utf-8")
    return {
        "path": request.path,
        "headers": dict(request.headers),
        "raw_body": raw,
        "json": request.body,
    }


PROTECTED_CAPTURERS: dict[str, Callable[[], Awaitable[dict[str, Any]]]] = {
    "chatgpt_oauth": _capture_chatgpt_oauth,
    "openai": _capture_chatgpt_oauth,
    "anthropic_oauth": _capture_anthropic_oauth,
    "antigravity_oauth": _capture_antigravity,
    "anthropic": lambda: _capture_anthropic("anthropic"),
    "opencode": lambda: _capture_openai_chat_profile("opencode"),
    "opencode_go": lambda: _capture_openai_chat_profile("opencode_go"),
    "mistral_vibe": lambda: _capture_mistral("mistral_vibe"),
    "mistral": lambda: _capture_mistral("mistral"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", sorted(PROTECTED_CAPTURERS))
async def test_a_protected_provider_receives_no_commandcode_session_header(
    provider_id: str,
) -> None:
    captured = await PROTECTED_CAPTURERS[provider_id]()
    assert HEADER_LOWER not in captured["headers"], provider_id


@pytest.mark.asyncio
async def test_the_custom_provider_family_receives_no_commandcode_session_header() -> (
    None
):
    from my_claude_code.providers.openai_chat import profile_with_cache_affinity

    captured: list[dict[str, Any]] = []
    provider = create_openai_chat_provider(
        "custom_test",
        ProviderConfig(
            api_key="sk-test-key",
            base_url="https://example.invalid/v1",
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            commit_holdback_seconds=0,
        ),
        passthrough_rate_limiter(),
        profile=profile_with_cache_affinity(GENERIC_OPENAI_PROFILE, "both"),
    )
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    provider._client._client = mock_http
    try:
        await _drain(
            provider.stream_response(
                _request(
                    system="You are helpful.",
                    messages=[Message(role="user", content="hi")],
                )
            )
        )
    finally:
        await provider.cleanup()
        await mock_http.aclose()
    assert len(captured) == 1
    assert HEADER_LOWER not in captured[0]["headers"]


# ---------------------------- every other provider: on == off, byte for byte --


VOLATILE_OTHER_PROVIDER_HEADERS: dict[str, frozenset[str]] = {
    "chatgpt_oauth": frozenset({"x-client-request-id"}),
    "opencode": frozenset({"x-opencode-request"}),
    "opencode_go": frozenset({"x-opencode-request"}),
}


async def _capture_family(provider_id: str) -> dict[str, Any]:
    if provider_id in ("opencode", "opencode_go"):
        return await _capture_openai_chat_profile(provider_id)
    if provider_id == "chatgpt_oauth":
        return await _capture_chatgpt_oauth()
    if provider_id in ("mistral", "mistral_vibe"):
        return await _capture_mistral(provider_id)
    if provider_id == "anthropic_oauth":
        return await _capture_anthropic_oauth()
    raise AssertionError(provider_id)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider_id",
    ["opencode_go", "chatgpt_oauth", "anthropic_oauth", "mistral", "mistral_vibe"],
)
async def test_every_other_provider_family_is_identical_with_the_setting_on_and_off(
    provider_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _set_setting(monkeypatch, True)
    on = await _capture_family(provider_id)
    _set_setting(monkeypatch, False)
    off = await _capture_family(provider_id)

    assert HEADER_LOWER not in on["headers"]
    assert HEADER_LOWER not in off["headers"]
    assert on["raw_body"] == off["raw_body"]
    assert set(on["headers"]) == set(off["headers"])
    volatile = VOLATILE_OTHER_PROVIDER_HEADERS.get(provider_id, frozenset())
    for name in set(on["headers"]) - volatile:
        assert on["headers"][name] == off["headers"][name], name
