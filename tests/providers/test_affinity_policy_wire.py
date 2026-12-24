"""The shared per-provider cache-affinity / session policy on the wire (8.89.0).

One policy store (``~/.mcc/cache_affinity.json``) read by the OpenAI-chat
family. Absent or ``off`` the outbound bytes are identical to v8.88.0 (proved
against a baseline captured from a detached worktree at 3ec6eccc); a stored
policy changes only the provider it names, through per-request headers and
configured body keys -- never the outbound identity baseline -- and a §4.2
protected provider is refused in code, not only in the UI.
"""

import asyncio
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.application.model_metadata import (
    ProviderModelDeclaration,
    ProviderModelInfo,
)
from my_claude_code.config.affinity_policy import (
    AffinityPolicy,
    effective_affinity_policy,
    load_affinity_policies,
    save_affinity_policies,
)
from my_claude_code.config.paths import affinity_policy_path
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG, ProviderDescriptor
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic.models import Message, MessagesRequest
from my_claude_code.core.client_family import client_family_scope
from my_claude_code.core.client_fingerprint import install_fingerprint
from my_claude_code.core.wire_capture import _WIRE_TRACE, install_wire_trace
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.model_listing import set_declared_endpoints_snapshot
from my_claude_code.providers.openai_chat import (
    CacheAffinitySpec,
    OpenAIChatProvider,
    SessionIdentitySpec,
    resolve_affinity_for_surface,
)
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.runtime.factory import _instantiate_leaf
from tests.providers.support import retrying_rate_limiter

BASELINE = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "affinity_policy_off_baseline.json"
    ).read_text(encoding="utf-8")
)
ROOT_SESSION = BASELINE["root_session"]
OPENCODE_SESSION = "ses_0123456789abABCDEFGHIJKLMN"
CHAT_MODEL = "deepseek/deepseek-v4.1-flash"
NATIVE_MESSAGES_MODEL = "claude-sonnet-4-6"
PROBE_MODEL = "probe-model"

#: The exact inbound headers the baseline capture installed.
FINGERPRINT = {
    "x-claude-code-session-id": ROOT_SESSION,
    "user-agent": "opencode/1.18.30",
    "x-opencode-session": OPENCODE_SESSION,
}

PROTECTED_PROVIDERS = (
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


def _expected_digest() -> str:
    """The digest of the baseline's conversation, computed independently."""
    return (
        "mcc-aff-"
        + hashlib.sha256(
            f"mcc:cache-affinity:v1:header:{ROOT_SESSION}".encode()
        ).hexdigest()[:32]
    )


# --------------------------------------------------------------- SSE stubs --


def _sse_stream(payload: bytes) -> httpx.Response:
    async def _gen() -> Any:
        yield payload

    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=_gen()
    )


def _chat_sse(text: str = "from-chat") -> httpx.Response:
    events = [
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}}],
        },
        {
            "id": "c1",
            "object": "chat.completion.chunk",
            "model": "m",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        },
    ]
    body = (
        "".join(f"data: {json.dumps(item)}\n\n" for item in events) + "data: [DONE]\n\n"
    ).encode()
    return _sse_stream(body)


def _responses_sse(text: str = "from-responses") -> httpx.Response:
    events = [
        {
            "type": "response.created",
            "response": {"id": "resp_1", "model": "m", "status": "in_progress"},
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
                "model": "m",
                "status": "completed",
                "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            },
        },
    ]
    body = "".join(
        f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in events
    ).encode()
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
                "model": "m",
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
    ).encode()
    return _sse_stream(body)


def _recording_handler(
    captured: list[dict[str, Any]],
    *,
    on_request: Callable[[int, httpx.Request], httpx.Response | None] | None = None,
) -> Callable[[httpx.Request], httpx.Response]:
    """Capture every request (path, headers, raw body); answer by door."""

    def handler(request: httpx.Request) -> httpx.Response:
        raw = request.content
        captured.append(
            {
                "path": request.url.path,
                "headers": {k.lower(): v for k, v in request.headers.items()},
                "header_names": sorted({k.lower() for k in request.headers}),
                "raw_body": raw,
                "json": json.loads(raw.decode("utf-8")) if raw else None,
            }
        )
        if on_request is not None:
            override = on_request(len(captured), request)
            if override is not None:
                return override
        if request.url.path.endswith("/responses"):
            return _responses_sse()
        if request.url.path.endswith("/messages"):
            return _messages_sse()
        # A chat surface probe asks non-streaming and parses a JSON answer.
        sent = json.loads(raw.decode("utf-8")) if raw else {}
        if sent.get("stream") is False:
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={
                    "id": "c1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            )
        return _chat_sse()

    return handler


# ------------------------------------------------------------ provider flow --


def _config_for(
    provider_id: str,
    *,
    early_retry_attempts: int = 1,
    holdback_seconds: float = 0.0,
) -> ProviderConfig:
    descriptor = PROVIDER_CATALOG[provider_id]
    return ProviderConfig(
        api_key="sk-contract-key-for-baseline-capture-000000",
        base_url=descriptor.default_base_url or "https://example.invalid/v1",
        rate_limit=100,
        rate_window=60,
        max_concurrency=5,
        retry_attempts=1,
        early_retry_attempts=early_retry_attempts,
        commit_holdback_seconds=holdback_seconds,
    )


def _limiter(max_retries: int = 0) -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=100,
        rate_window=60,
        max_concurrency=5,
        max_retries=max_retries,
    )


def _instantiate(
    provider_id: str,
    custom_surfaces: tuple[str, ...] = (),
    custom_mode: str = "off",
    limiter: ProviderRateLimiter | None = None,
    early_retry_attempts: int = 1,
    holdback_seconds: float = 0.0,
) -> Any:
    settings = Settings.model_validate({})
    rate_limiter = limiter or _limiter()
    if provider_id == "custom_probe":
        descriptor = ProviderDescriptor(
            provider_id="custom_probe",
            display_name="Probe Custom",
            dynamic=True,
            default_base_url="https://probe.example.invalid/v1",
            response_surfaces=custom_surfaces,
            cache_affinity=custom_mode,
        )
        config = ProviderConfig(
            api_key="sk-contract-key-for-baseline-capture-000000",
            base_url="https://probe.example.invalid/v1",
            rate_limit=100,
            rate_window=60,
            max_concurrency=5,
            retry_attempts=1,
            early_retry_attempts=1,
            commit_holdback_seconds=0,
        )
        return _instantiate_leaf(descriptor, config, settings, rate_limiter)
    return _instantiate_leaf(
        PROVIDER_CATALOG[provider_id],
        _config_for(
            provider_id,
            early_retry_attempts=early_retry_attempts,
            holdback_seconds=holdback_seconds,
        ),
        settings,
        rate_limiter,
    )


def _snapshot(provider_id: str, model_id: str, endpoints: tuple[str, ...]) -> None:
    set_declared_endpoints_snapshot(
        {
            provider_id: (
                ProviderModelInfo(
                    model_id=model_id,
                    declared=ProviderModelDeclaration(endpoints=endpoints),
                ),
            )
        }
    )


def _request(model: str) -> MessagesRequest:
    return MessagesRequest(
        model=model,
        max_tokens=128,
        messages=[Message(role="user", content="ping")],
        system="Be brief.",
        stream=True,
    )


async def _drain(stream: Any) -> list[str]:
    return [chunk async for chunk in stream]


async def _capture(
    provider_id: str,
    door: str,
    *,
    on_request: Callable[[int, httpx.Request], httpx.Response | None] | None = None,
    limiter: ProviderRateLimiter | None = None,
    custom_surfaces: tuple[str, ...] = (),
    custom_mode: str = "off",
    early_retry_attempts: int = 1,
    holdback_seconds: float = 0.0,
    preflight: bool = False,
) -> list[dict[str, Any]]:
    """Drive one provider through one door against a recording mock transport."""
    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(
            _recording_handler(captured, on_request=on_request)
        )
    )
    owner: Any = None
    install_fingerprint(FINGERPRINT)
    # Each capture starts from no declared-endpoints snapshot: a snapshot from
    # an earlier capture in the same test must not decide this door.
    set_declared_endpoints_snapshot(None)
    try:
        if provider_id == "commandcode":
            from my_claude_code.providers.commandcode.client import (
                CommandCodeProvider,
            )

            owner = CommandCodeProvider(
                _config_for(provider_id), rate_limiter=limiter or _limiter()
            )
            owner._openai._client._client = mock_http
            owner._anthropic._client = mock_http
            if door == "chat":
                _snapshot(provider_id, CHAT_MODEL, ("/chat/completions",))
                request = _request(CHAT_MODEL)
                if preflight:
                    owner.preflight_stream(request)
                await _drain(owner.stream_response(request))
            elif door == "responses":
                _snapshot(provider_id, CHAT_MODEL, ("/responses",))
                owner._openai._responses._client = mock_http
                request = _request(CHAT_MODEL)
                if preflight:
                    owner.preflight_stream(request)
                with client_family_scope("messages"):
                    await _drain(owner.stream_response(request))
            elif door == "messages-transport":
                _snapshot(
                    provider_id,
                    CHAT_MODEL,
                    ("/chat/completions", "/messages", "/responses"),
                )
                owner._openai._messages._provider._client = mock_http
                request = _request(CHAT_MODEL)
                if preflight:
                    owner.preflight_stream(request)
                with client_family_scope("messages"):
                    await _drain(owner.stream_response(request))
            else:
                request = _request(NATIVE_MESSAGES_MODEL)
                if preflight:
                    owner.preflight_stream(request)
                await _drain(owner.stream_response(request))
        else:
            owner = _instantiate(
                provider_id,
                custom_surfaces=custom_surfaces,
                custom_mode=custom_mode,
                limiter=limiter,
                early_retry_attempts=early_retry_attempts,
                holdback_seconds=holdback_seconds,
            )
            model = PROBE_MODEL
            request = _request(model)
            if door == "chat":
                if provider_id.startswith("custom_"):
                    _snapshot(provider_id, model, ("/chat/completions",))
                owner._client._client = mock_http
                if preflight:
                    owner.preflight_stream(request)
                await _drain(owner.stream_response(request))
            elif door == "responses":
                _snapshot(provider_id, model, ("/responses",))
                owner._responses._client = mock_http
                if preflight:
                    owner.preflight_stream(request)
                with client_family_scope("messages"):
                    await _drain(owner.stream_response(request))
            else:
                _snapshot(provider_id, model, ("/messages",))
                owner._messages._provider._client = mock_http
                if preflight:
                    owner.preflight_stream(request)
                with client_family_scope("messages"):
                    await _drain(owner.stream_response(request))
    finally:
        install_fingerprint(None)
        if owner is not None:
            await owner.cleanup()
        await mock_http.aclose()
    return captured


def _shape(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "path": entry["path"],
        "header_names": entry["header_names"],
        "body_sha256": hashlib.sha256(entry["raw_body"]).hexdigest(),
    }


# ---------------------------------------------------------- default-off eq --


@pytest.mark.parametrize("case", sorted(BASELINE["doors"]))
def test_with_no_policy_stored_every_captured_door_is_the_v840_baseline(
    case: str,
) -> None:
    """Default absent/off: byte-identical to the release before (v8.88.0)."""
    provider_id, door = case.split(":", 1)
    surfaced = ("chat_completions", "responses", "messages")
    custom_surfaces = surfaced if provider_id == "custom_probe" else ()
    captured = asyncio.run(_capture(provider_id, door, custom_surfaces=custom_surfaces))
    assert len(captured) == 1
    assert _shape(captured[0]) == BASELINE["doors"][case]


def test_an_absent_document_and_an_off_policy_are_the_same_nothing() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="off", header_name="X-Ignored", body_key="ignored"
            )
        }
    )
    captured = asyncio.run(_capture("groq", "chat"))
    assert _shape(captured[0]) == BASELINE["doors"]["groq:chat"]
    # A row that stores only names while the mode is off is idle: still nothing.
    assert effective_affinity_policy("groq") is None


# ----------------------------------------------------- one provider, one diff --


def test_a_stored_policy_changes_only_the_provider_it_names() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both",
                header_name="X-My-Affinity",
                body_key="my_cache_key",
                session_header="x-session-id",
            )
        }
    )
    groq = asyncio.run(_capture("groq", "chat"))[0]
    base = BASELINE["doors"]["groq:chat"]
    digest = _expected_digest()

    assert groq["path"] == base["path"]
    # Exactly two headers are added; every other declared name is kept.
    assert set(groq["header_names"]) - set(base["header_names"]) == {
        "x-my-affinity",
        "x-session-id",
    }
    assert set(base["header_names"]) <= set(groq["header_names"])
    assert groq["headers"]["x-my-affinity"] == digest
    assert groq["headers"]["x-session-id"] == digest
    body = groq["json"]
    assert body["my_cache_key"] == digest
    assert "prompt_cache_key" not in body

    # Another provider's bytes are untouched.
    deepseek = asyncio.run(_capture("deepseek", "chat"))[0]
    assert _shape(deepseek) == BASELINE["doors"]["deepseek:chat"]

    # Clearing the row restores the baseline for groq too -- and its body is
    # the policy body minus the one added key.
    save_affinity_policies({})
    restored = asyncio.run(_capture("groq", "chat"))[0]
    assert _shape(restored) == base
    stripped = {k: v for k, v in body.items() if k != "my_cache_key"}
    assert stripped == restored["json"]


@pytest.mark.parametrize(
    ("mode", "expect_header", "expect_body"),
    [
        ("off", False, False),
        ("header", True, False),
        ("body", False, True),
        ("both", True, True),
    ],
)
def test_the_mode_switches_the_header_and_the_body_field_independently(
    mode: str, expect_header: bool, expect_body: bool
) -> None:
    save_affinity_policies(
        {"groq": AffinityPolicy(mode=mode, header_name="X-Aff", body_key="aff_k")}
    )
    captured = asyncio.run(_capture("groq", "chat"))[0]
    base = BASELINE["doors"]["groq:chat"]
    digest = _expected_digest()

    assert ("x-aff" in captured["headers"]) is expect_header
    assert ("aff_k" in captured["json"]) is expect_body
    # The configured body key replaces the default one; it never adds both.
    assert "prompt_cache_key" not in captured["json"]
    if expect_header:
        assert captured["headers"]["x-aff"] == digest
    if expect_body:
        assert captured["json"]["aff_k"] == digest
    if mode == "off":
        assert _shape(captured) == base


def test_a_session_header_alone_is_sent_with_no_affinity_outputs() -> None:
    save_affinity_policies({"groq": AffinityPolicy(session_header="x-session-id")})
    captured = asyncio.run(_capture("groq", "chat"))[0]
    base = BASELINE["doors"]["groq:chat"]

    assert set(captured["header_names"]) - set(base["header_names"]) == {"x-session-id"}
    assert captured["headers"]["x-session-id"] == _expected_digest()
    assert "prompt_cache_key" not in captured["json"]
    assert "x-affinity" not in captured["headers"]


def test_custom_names_reach_the_responses_door_and_its_wire_record() -> None:
    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both",
                header_name="X-Res-Aff",
                body_key="responses_cache_key",
                session_header="x-session-id",
            )
        }
    )
    trace = install_wire_trace()
    try:
        captured = asyncio.run(_capture("inferhub", "responses"))
    finally:
        _WIRE_TRACE.set(None)

    assert len(captured) == 1
    digest = _expected_digest()
    entry = captured[0]
    assert entry["headers"]["x-res-aff"] == digest
    assert entry["headers"]["x-session-id"] == digest
    assert entry["json"]["responses_cache_key"] == digest
    assert "prompt_cache_key" not in entry["json"]
    params = trace.requests[0].params
    assert params["cache_affinity"] == {"X-Res-Aff": digest}
    assert params["responses_cache_key"] == digest
    # The default names are absent from the same surface.
    assert "x-affinity" not in entry["headers"]
    # The other surfaces of the same provider use the same policy.
    chat = asyncio.run(_capture("inferhub", "chat"))[0]
    assert chat["json"]["responses_cache_key"] == digest
    assert chat["headers"]["x-res-aff"] == digest


def test_the_messages_surface_never_gets_a_body_field_only_declared_headers() -> None:
    save_affinity_policies(
        {
            "custom_probe": AffinityPolicy(
                mode="both",
                header_name="X-Probe-Aff",
                body_key="probe_cache_key",
                session_header="x-session-id",
            )
        }
    )
    surfaces = ("chat_completions", "responses", "messages")
    chat = asyncio.run(
        _capture("custom_probe", "chat", custom_surfaces=surfaces, custom_mode="both")
    )[0]
    messages = asyncio.run(
        _capture(
            "custom_probe",
            "messages-transport",
            custom_surfaces=surfaces,
            custom_mode="both",
        )
    )[0]
    digest = _expected_digest()

    # Chat Completions accepts the body field and both headers.
    assert chat["json"]["probe_cache_key"] == digest
    assert chat["headers"]["x-probe-aff"] == digest
    assert chat["headers"]["x-session-id"] == digest
    # The Anthropic Messages door declares header + session only: a body field
    # accepted on Chat Completions is never injected into it.
    assert "probe_cache_key" not in messages["json"]
    assert "prompt_cache_key" not in messages["json"]
    assert messages["headers"]["x-probe-aff"] == digest
    assert messages["headers"]["x-session-id"] == digest
    # Removing the two headers leaves the baseline Messages body untouched.
    assert messages["json"]["messages"]
    assert all(
        key not in messages["json"]
        for key in ("prompt_cache_key", "probe_cache_key", "cache_affinity")
    )


# ---------------------------------------------------------- protected guard --


def test_surface_probes_do_not_carry_the_generic_policy() -> None:
    """A surface probe is MCC's own question, not the conversation's request."""
    from my_claude_code.application.model_metadata import ResponseSurface

    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both",
                header_name="X-Probe-Generic",
                body_key="probe_generic_key",
                session_header="x-session-id",
            )
        }
    )
    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    owner = _instantiate("inferhub")
    install_fingerprint(FINGERPRINT)
    try:
        owner._responses._client = mock_http
        owner._client._client = mock_http
        owner._messages._provider._client = mock_http
        asyncio.run(owner._responses.probe(PROBE_MODEL))
        asyncio.run(owner._messages.probe(PROBE_MODEL))
        asyncio.run(owner._probe_surface(ResponseSurface.CHAT_COMPLETIONS, PROBE_MODEL))
        asyncio.run(owner.cleanup())
    finally:
        install_fingerprint(None)
        asyncio.run(mock_http.aclose())

    assert len(captured) == 3
    for entry in captured:
        assert "x-probe-generic" not in entry["headers"]
        assert "x-session-id" not in entry["headers"]
        assert "probe_generic_key" not in (entry["json"] or {})
        assert "prompt_cache_key" not in (entry["json"] or {})


@pytest.mark.parametrize("provider_id", PROTECTED_PROVIDERS)
def test_protected_providers_never_receive_a_generic_field(
    provider_id: str, tmp_path: Path
) -> None:
    # A hand-edited document naming a protected provider is dropped at load...
    path = tmp_path / "cache_affinity.json"
    path.write_text(
        json.dumps(
            {
                "providers": {
                    provider_id: {
                        "mode": "both",
                        "header_name": "X-Generic",
                        "body_key": "generic_key",
                        "session_header": "x-generic-session",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert load_affinity_policies(path) == {}
    # ...and the code-level applier refuses the policy even when handed one.
    generic = AffinityPolicy(
        mode="both",
        header_name="X-Generic",
        body_key="generic_key",
        session_header="x-generic-session",
    )
    dedicated_affinity = CacheAffinitySpec(header_name="x-affinity")
    dedicated_session = SessionIdentitySpec(header_name="CommandCode-Session-Id")
    resolved = resolve_affinity_for_surface(
        provider_id,
        "chat_completions",
        policy=generic,
        dedicated_affinity=dedicated_affinity,
        dedicated_session=dedicated_session,
    )
    # Their own declarations stand untouched; nothing generic is added.
    assert resolved.cache_affinity is dedicated_affinity
    assert resolved.session_identity is dedicated_session
    resolved_bare = resolve_affinity_for_surface(
        provider_id,
        "responses",
        policy=generic,
        dedicated_affinity=None,
        dedicated_session=None,
    )
    assert resolved_bare.cache_affinity is None
    assert resolved_bare.session_identity is None
    # effective_affinity_policy refuses the id before any table is consulted.
    assert effective_affinity_policy(provider_id) is None


def test_protected_wire_bytes_stay_identical_when_a_row_is_smuggled_in(
    tmp_path: Path,
) -> None:
    # Write a raw row for the protected ids straight to the live config path
    # (bypassing the validator), as a hand-edited file would.
    path = affinity_policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "opencode": {"mode": "both", "session_header": "x-generic"},
                    "mistral": {"mode": "both", "header_name": "X-Generic"},
                    "commandcode": {
                        "mode": "both",
                        "header_name": "X-Generic",
                        "session_header": "x-generic",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    from my_claude_code.config.affinity_policy import reset_affinity_policy_cache

    reset_affinity_policy_cache()
    for case in (
        "opencode:chat",
        "opencode:responses",
        "mistral:chat",
        "mistral:responses",
    ):
        provider_id, door = case.split(":", 1)
        captured = asyncio.run(_capture(provider_id, door))[0]
        assert _shape(captured) == BASELINE["doors"][case], case


def test_commandcode_keeps_its_own_session_header_and_gains_configured_affinity() -> (
    None
):
    save_affinity_policies(
        {
            "commandcode": AffinityPolicy(
                mode="both", header_name="X-Cmd-Aff", body_key="cmd_cache_key"
            )
        }
    )
    digest = _expected_digest()
    chat = asyncio.run(_capture("commandcode", "chat"))[0]
    assert chat["headers"]["commandcode-session-id"] == digest
    assert chat["headers"]["x-cmd-aff"] == digest
    assert chat["json"]["cmd_cache_key"] == digest
    assert "x-generic" not in chat["headers"]

    responses = asyncio.run(_capture("commandcode", "responses"))[0]
    assert responses["headers"]["commandcode-session-id"] == digest
    assert responses["headers"]["x-cmd-aff"] == digest
    assert responses["json"]["cmd_cache_key"] == digest

    for door in ("messages-transport", "messages-native"):
        messages = asyncio.run(_capture("commandcode", door))[0]
        base = BASELINE["doors"][f"commandcode:{door}"]
        assert messages["headers"]["commandcode-session-id"] == digest
        assert messages["headers"]["x-cmd-aff"] == digest
        # The Messages protocol gets no body field: its body bytes are the
        # baseline's, header-only change.
        assert _shape(messages)["body_sha256"] == base["body_sha256"]
        assert "cmd_cache_key" not in messages["json"]
        assert "prompt_cache_key" not in messages["json"]


def test_commandcode_session_header_stays_unavailable_to_the_generic_policy(
    tmp_path: Path,
) -> None:
    # A raw hand-edited row carrying a generic session header for Command Code
    # is dropped at load, so the PR-0 header is the only one.
    path = affinity_policy_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "providers": {
                    "commandcode": {
                        "mode": "off",
                        "session_header": "x-session-id",
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    from my_claude_code.config.affinity_policy import reset_affinity_policy_cache

    reset_affinity_policy_cache()
    assert load_affinity_policies(path) == {}
    captured = asyncio.run(_capture("commandcode", "chat"))[0]
    assert _shape(captured) == BASELINE["doors"]["commandcode:chat"]
    assert "x-session-id" not in captured["headers"]


# ---------------------------------------------- once per logical request --


def test_a_chat_retry_reuses_the_policy_resolved_for_the_request() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-First", body_key="first_key"
            )
        }
    )

    def on_request(count: int, _request_obj: httpx.Request) -> httpx.Response | None:
        if count == 1:
            # The operator saves a new policy while the request is in flight.
            save_affinity_policies(
                {
                    "groq": AffinityPolicy(
                        mode="both", header_name="X-Second", body_key="second_key"
                    )
                }
            )
            return httpx.Response(
                500,
                headers={"content-type": "application/json"},
                json={"error": {"message": "upstream unavailable"}},
            )
        return None

    captured = asyncio.run(
        _capture(
            "groq",
            "chat",
            on_request=on_request,
            limiter=retrying_rate_limiter(),
        )
    )
    assert len(captured) == 2
    digest = _expected_digest()
    for entry in captured:
        assert entry["headers"]["x-first"] == digest
        assert entry["json"]["first_key"] == digest
        assert "x-second" not in entry["headers"]
        assert "second_key" not in entry["json"]


def test_an_early_retry_reuses_the_policy_resolved_for_the_request() -> None:
    """An error before commit retries the door -- under the same policy."""
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-First", body_key="first_key"
            )
        }
    )

    def on_request(count: int, _request_obj: httpx.Request) -> httpx.Response | None:
        if count == 1:
            save_affinity_policies(
                {
                    "groq": AffinityPolicy(
                        mode="both", header_name="X-Second", body_key="second_key"
                    )
                }
            )

            async def _broken():
                raise httpx.ReadError("connection reset")
                yield b""  # pragma: no cover - unreachable

            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=_broken(),
            )
        return None

    captured = asyncio.run(
        _capture(
            "groq",
            "chat",
            on_request=on_request,
            early_retry_attempts=2,
            holdback_seconds=5.0,
        )
    )
    assert len(captured) == 2
    digest = _expected_digest()
    for entry in captured:
        assert entry["headers"]["x-first"] == digest
        assert entry["json"]["first_key"] == digest
        assert "x-second" not in entry["headers"]
        assert "second_key" not in entry["json"]


def test_a_responses_retry_reuses_the_policy_resolved_for_the_request() -> None:
    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both", header_name="X-First", body_key="first_key"
            )
        }
    )

    def on_request(count: int, _request_obj: httpx.Request) -> httpx.Response | None:
        if count == 1:
            save_affinity_policies(
                {
                    "inferhub": AffinityPolicy(
                        mode="both", header_name="X-Second", body_key="second_key"
                    )
                }
            )
            return httpx.Response(
                500,
                headers={"content-type": "application/json"},
                json={"error": {"message": "upstream unavailable"}},
            )
        return None

    captured = asyncio.run(
        _capture(
            "inferhub",
            "responses",
            on_request=on_request,
            limiter=retrying_rate_limiter(),
        )
    )
    assert len(captured) == 2
    digest = _expected_digest()
    for entry in captured:
        assert entry["headers"]["x-first"] == digest
        assert entry["json"]["first_key"] == digest
        assert "x-second" not in entry["headers"]


def test_a_messages_retry_reuses_the_headers_resolved_for_the_outbound_request() -> (
    None
):
    save_affinity_policies(
        {
            "inferhub": AffinityPolicy(
                mode="both",
                header_name="X-First",
                body_key="first_key",
                session_header="x-session-id",
            )
        }
    )

    def on_request(count: int, _request_obj: httpx.Request) -> httpx.Response | None:
        if count == 1:
            save_affinity_policies(
                {
                    "inferhub": AffinityPolicy(
                        mode="both", header_name="X-Second", body_key="second_key"
                    )
                }
            )
            return httpx.Response(
                500,
                headers={"content-type": "application/json"},
                json={"error": {"message": "upstream unavailable"}},
            )
        return None

    captured = asyncio.run(
        _capture(
            "inferhub",
            "messages-transport",
            on_request=on_request,
            limiter=retrying_rate_limiter(),
        )
    )
    assert len(captured) == 2
    digest = _expected_digest()
    for entry in captured:
        assert entry["headers"]["x-first"] == digest
        assert entry["headers"]["x-session-id"] == digest
        assert "x-second" not in entry["headers"]


def test_a_chat_request_resolves_the_shared_policy_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from my_claude_code.providers.openai_chat import cache_affinity as affinity_module

    save_affinity_policies(
        {"groq": AffinityPolicy(mode="both", header_name="X-Once", body_key="once_key")}
    )
    calls: list[str] = []
    original = affinity_module.effective_affinity_policy

    def counting(provider_id: str) -> AffinityPolicy | None:
        calls.append(provider_id)
        return original(provider_id)

    monkeypatch.setattr(affinity_module, "effective_affinity_policy", counting)

    def on_request(count: int, _request_obj: httpx.Request) -> httpx.Response | None:
        if count == 1:
            return httpx.Response(
                500,
                headers={"content-type": "application/json"},
                json={"error": {"message": "upstream unavailable"}},
            )
        return None

    captured = asyncio.run(
        _capture("groq", "chat", on_request=on_request, limiter=retrying_rate_limiter())
    )
    assert len(captured) == 2
    assert calls == ["groq"]


# --------------------------------------------------------- custom provider --


def test_a_custom_provider_reads_its_mode_from_the_registry_and_names_from_the_store() -> (
    None
):
    from my_claude_code.config.provider_registry import ProviderRegistry

    registry = ProviderRegistry()
    entry = registry.add(
        display_name="Affinity Custom",
        base_url="https://affinity.example.invalid/v1",
        api_keys=("sk-custom-" + "a" * 24,),
        cache_affinity="both",
    )
    descriptor = registry.descriptor_for(entry)
    # The shared store row for this custom id carries names only (no mode).
    save_affinity_policies(
        {
            entry.provider_id: AffinityPolicy(
                header_name="X-Custom-Aff",
                body_key="custom_key",
                session_header="x-session-id",
            )
        }
    )
    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(_recording_handler(captured))
    )
    settings = Settings.model_validate({})
    install_fingerprint(FINGERPRINT)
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
            _limiter(),
        )
        assert isinstance(leaf, OpenAIChatProvider)
        leaf._client._client = mock_http
        asyncio.run(_drain(leaf.stream_response(_request(PROBE_MODEL))))
        asyncio.run(leaf.cleanup())
    finally:
        install_fingerprint(None)
        asyncio.run(mock_http.aclose())

    digest = _expected_digest()
    chat = captured[0]
    assert chat["headers"]["x-custom-aff"] == digest
    assert chat["headers"]["x-session-id"] == digest
    assert chat["json"]["custom_key"] == digest
    assert "prompt_cache_key" not in chat["json"]


# --------------------------------------------------------------- unit edges --


def test_the_chat_sdk_kwargs_list_is_accepted_by_the_installed_sdk() -> None:
    import inspect

    from openai.resources.chat.completions.completions import AsyncCompletions

    from my_claude_code.providers.openai_chat.provider import (
        CHAT_COMPLETIONS_SDK_KWARGS,
    )

    params = inspect.signature(AsyncCompletions.create).parameters
    assert not any(
        param.kind is inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    sdk_names = {name for name in params if name != "self"}
    # Every name the provider passes as a direct keyword is one the SDK takes;
    # anything else (a configured affinity body field) goes through extra_body.
    assert sdk_names >= CHAT_COMPLETIONS_SDK_KWARGS
    assert "prompt_cache_key" in CHAT_COMPLETIONS_SDK_KWARGS
    assert "extra_body" in CHAT_COMPLETIONS_SDK_KWARGS


def test_apply_cache_affinity_body_honours_the_configured_key_and_unsupported_keys() -> (
    None
):
    from my_claude_code.providers.openai_chat.cache_affinity import (
        apply_cache_affinity_body,
        cache_affinity_headers,
    )

    request = _request(PROBE_MODEL)
    install_fingerprint(FINGERPRINT)
    try:
        spec = CacheAffinitySpec(
            header_name="X-Custom", send_body_key=True, body_key="custom_key"
        )
        body: dict[str, Any] = {"model": PROBE_MODEL}
        assert apply_cache_affinity_body(body, request, spec) == _expected_digest()
        assert body["custom_key"] == _expected_digest()
        assert "prompt_cache_key" not in body
        # A client-supplied custom key wins (setdefault), and a host policy
        # refusing that key suppresses it.
        body2: dict[str, Any] = {"custom_key": "client-value"}
        apply_cache_affinity_body(body2, request, spec)
        assert body2["custom_key"] == "client-value"
        body3: dict[str, Any] = {}
        apply_cache_affinity_body(
            body3, request, spec, unsupported_body_keys=("custom_key",)
        )
        assert "custom_key" not in body3
        # The header reads the configured body key when present.
        assert cache_affinity_headers(spec, {"custom_key": "client-value"}) == {
            "X-Custom": "client-value"
        }
    finally:
        install_fingerprint(None)


def test_the_generic_session_header_value_is_the_digest_never_a_client_value() -> None:
    from my_claude_code.providers.openai_chat.cache_affinity import (
        resolve_session_identity_value,
        session_identity_headers,
    )

    request = _request(PROBE_MODEL)
    # An inbound CommandCode-Session-Id must NOT be preserved by the generic
    # session header (that is Command Code's own PR-0 header only).
    headers = {
        **FINGERPRINT,
        "commandcode-session-id": "cc-client-supplied-session",
    }
    install_fingerprint(headers)
    try:
        generic = SessionIdentitySpec(
            header_name="x-session-id",
            preserve_inbound=False,
            last_resort_uuid=False,
        )
        assert resolve_session_identity_value(generic, request) == _expected_digest()
        merged = session_identity_headers(generic, request)
        assert merged == {"x-session-id": _expected_digest()}
        # Command Code's own declaration keeps preserving the inbound value.
        cc_spec = SessionIdentitySpec(header_name="CommandCode-Session-Id")
        assert (
            resolve_session_identity_value(cc_spec, request)
            == "cc-client-supplied-session"
        )
    finally:
        install_fingerprint(None)


def test_the_generic_session_header_omits_a_value_with_no_seed() -> None:
    from my_claude_code.providers.openai_chat.cache_affinity import (
        resolve_session_identity_value,
    )

    empty = MessagesRequest.model_validate(
        {
            "model": PROBE_MODEL,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": ""}],
        }
    )
    install_fingerprint(None)
    try:
        generic = SessionIdentitySpec(
            header_name="x-session-id",
            preserve_inbound=False,
            last_resort_uuid=False,
        )
        assert resolve_session_identity_value(generic, empty) is None
    finally:
        install_fingerprint(None)
