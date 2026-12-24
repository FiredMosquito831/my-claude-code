"""F-ST-6: the ChatGPT OAuth request prologue runs on a worker thread.

The defect the expanded pass measured: ``ChatGPTOAuthProvider.stream_response``
loaded the credential (three file reads + parses, ~0.5 ms warm) and, when the
token was expiring, a simulated 1 s refresh POST, all synchronously on the
event loop -- an unrelated coroutine due in 10 ms ran 1,034 ms late. The
prologue now runs through ``asyncio.to_thread`` with identical body bytes,
identical context (purpose / refresh exit reach the credential layer through
the copied context), identical error classification, and unchanged
single-flight / lock / persistence semantics (all inside
``load_chatgpt_oauth_credentials``).
"""

import asyncio
import json
import threading
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

from my_claude_code.application.errors import ApplicationUnavailableError
from my_claude_code.config.provider_catalog import CHATGPT_OAUTH_DEFAULT_BASE
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.credential_refresh_scope import (
    background_scope,
    current_purpose,
    current_refresh_exit,
)
from my_claude_code.core.reasoning import (
    DEFAULT_REASONING_POLICY,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.chatgpt_oauth import ChatGPTOAuthProvider
from my_claude_code.providers.chatgpt_oauth import provider as provider_module
from my_claude_code.providers.chatgpt_oauth.conversion import (
    build_chatgpt_oauth_request_body,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    ChatGPTOAuthCredentials,
    ChatGPTOAuthError,
)
from tests.providers.support import passthrough_rate_limiter


def _provider_config(**overrides: Any) -> ProviderConfig:
    return ProviderConfig(
        api_key=str(overrides.get("api_key", "test_token")),
        base_url=str(overrides.get("base_url", CHATGPT_OAUTH_DEFAULT_BASE)),
        rate_limit=10,
        rate_window=60,
        max_concurrency=5,
        http_read_timeout=300.0,
        http_write_timeout=10.0,
        http_connect_timeout=60.0,
        proxy=str(overrides.get("proxy", "")),
    )


def _request() -> MessagesRequest:
    return MessagesRequest.model_validate(
        {
            "model": "gpt-5",
            "max_tokens": 128,
            "system": "be brief",
            "messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": "hi"},
                {"role": "user", "content": "list files"},
            ],
            "tools": [
                {
                    "name": "ls",
                    "description": "list the directory",
                    "input_schema": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
        }
    )


def _fake_response() -> MagicMock:
    async def _raw_stream():
        yield b'data: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        yield b'data: {"type":"response.completed","response":{}}\n\n'

    response = MagicMock()
    response.status_code = 200
    response.headers = {}
    response.aiter_raw = _raw_stream
    response.aclose = AsyncMock()
    return response


def _capture_client(provider: ChatGPTOAuthProvider) -> list[dict[str, Any]]:
    """Record every body ``stream_response`` hands to the HTTP client."""
    captured: list[dict[str, Any]] = []

    def _build_request(_method: str, _url: str, **kwargs: object) -> MagicMock:
        body = kwargs.get("json")
        if isinstance(body, dict):
            captured.append(cast(dict[str, Any], body))
        return MagicMock()

    client = provider._client
    client.build_request = MagicMock(side_effect=_build_request)
    client.send = AsyncMock(return_value=_fake_response())
    return captured


def _credentials() -> ChatGPTOAuthCredentials:
    return ChatGPTOAuthCredentials(
        access_token="test_token",
        account_id="acct_1",
        refresh_token="refresh",
        source_name="fcc-managed",
    )


@pytest.mark.asyncio
async def test_the_prologue_runs_on_a_worker_and_the_loop_stays_responsive(
    monkeypatch,
) -> None:
    provider = ChatGPTOAuthProvider(
        _provider_config(proxy="http://127.0.0.1:9"),
        rate_limiter=passthrough_rate_limiter(),
        account_id="acct_1",
    )
    loop_thread = threading.get_ident()
    started = threading.Event()
    release = threading.Event()
    seen: dict[str, object] = {}

    def slow_load(**kwargs: object) -> ChatGPTOAuthCredentials:
        seen["thread"] = threading.get_ident()
        seen["kwargs"] = kwargs
        seen["purpose"] = current_purpose()
        seen["exit"] = current_refresh_exit()
        started.set()
        assert release.wait(timeout=5.0)
        return _credentials()

    monkeypatch.setattr(provider_module, "load_chatgpt_oauth_credentials", slow_load)
    _capture_client(provider)
    chunks: list[str] = []

    async def consume() -> None:
        collected = [
            chunk
            async for chunk in provider.stream_response(_request(), request_id="r1")
        ]
        chunks.extend(collected)

    task = asyncio.create_task(consume())
    assert await asyncio.to_thread(started.wait, 5.0)
    # A 10 ms ticker keeps ticking while the credential load is blocked.
    ticks = 0
    for _ in range(5):
        await asyncio.sleep(0.01)
        ticks += 1
    assert ticks == 5
    assert not task.done()
    release.set()
    await asyncio.wait_for(task, timeout=5.0)

    assert any("hello" in chunk for chunk in chunks)
    assert seen["thread"] != loop_thread
    # The claimed purpose and the refresh exit reach the credential load
    # through the context copied into the worker thread.
    assert seen["purpose"] == "request"
    assert seen["exit"] == "http://127.0.0.1:9"
    assert seen["kwargs"] == {
        "access_token": "test_token",
        "account_id": "acct_1",
        "pinned_account_id": None,
    }


@pytest.mark.asyncio
async def test_a_background_scope_still_never_elevates_the_purpose(monkeypatch) -> None:
    provider = ChatGPTOAuthProvider(
        _provider_config(), rate_limiter=passthrough_rate_limiter()
    )
    seen: list[str] = []

    def load(**kwargs: object) -> ChatGPTOAuthCredentials:
        seen.append(current_purpose())
        return _credentials()

    monkeypatch.setattr(provider_module, "load_chatgpt_oauth_credentials", load)
    _capture_client(provider)
    with background_scope():
        _ = [c async for c in provider.stream_response(_request())]
    assert seen == ["background"]


@pytest.mark.asyncio
async def test_the_worker_built_body_is_byte_identical_to_the_direct_builder(
    monkeypatch,
) -> None:
    provider = ChatGPTOAuthProvider(
        _provider_config(), rate_limiter=passthrough_rate_limiter(), account_id="acct_1"
    )
    monkeypatch.setattr(
        provider_module,
        "load_chatgpt_oauth_credentials",
        lambda **kwargs: _credentials(),
    )
    captured = _capture_client(provider)
    _ = [c async for c in provider.stream_response(_request())]
    assert len(captured) == 1

    # The same body built synchronously by the pre-F-ST-6 prologue, on the
    # test's own thread: the exact calls stream_response made before the load
    # and the build moved to a worker.
    request = _request()
    reasoning = DEFAULT_REASONING_POLICY
    effective, unspecified = provider._effective_reasoning_for_request(
        request, reasoning, record_ultra=True
    )
    drop_reasoning_items = (
        provider._recovery_memory.responses_reasoning_item_refused_for(request.model)
    )
    if provider_module.configured_chatgpt_oauth_session_affinity():
        affinity = provider_module.derive_conversation_affinity(
            request, fallback_session_id=provider._session_id
        )
        prompt_cache_key = affinity.prompt_cache_key
    else:
        prompt_cache_key = None
    marker: dict[str, str] = {}
    expected = build_chatgpt_oauth_request_body(
        request,
        reasoning=effective,
        tool_schema_dialect=provider._tool_schema_dialect,
        wire_notes=marker,
        tool_name_max_length=provider._tool_name_max_length(),
        origin=provider._replay_origin(_credentials(), request.model),
        plaintext_replay=provider._plaintext_replay(request.model),
        **({"drop_reasoning_items": True} if drop_reasoning_items else {}),
        **(
            {"prompt_cache_key": prompt_cache_key}
            if prompt_cache_key is not None
            else {}
        ),
        **({"unspecified_effort": unspecified} if unspecified is not None else {}),
    )
    provider._apply_learned_reasoning_guard(request.model, expected)
    assert json.dumps(captured[0], separators=(",", ":"), ensure_ascii=False) == (
        json.dumps(expected, separators=(",", ":"), ensure_ascii=False)
    )


@pytest.mark.asyncio
async def test_a_credential_failure_keeps_its_error_wording(monkeypatch) -> None:
    provider = ChatGPTOAuthProvider(
        _provider_config(), rate_limiter=passthrough_rate_limiter()
    )

    def reject(**kwargs: object) -> ChatGPTOAuthCredentials:
        raise ChatGPTOAuthError(
            "No usable MCC-managed ChatGPT OAuth credentials found."
        )

    monkeypatch.setattr(provider_module, "load_chatgpt_oauth_credentials", reject)
    _capture_client(provider)
    stream = provider.stream_response(_request(), request_id="r2")
    with pytest.raises(ApplicationUnavailableError) as raised:
        await anext(stream)
    assert "No usable MCC-managed ChatGPT OAuth credentials found." in str(raised.value)
