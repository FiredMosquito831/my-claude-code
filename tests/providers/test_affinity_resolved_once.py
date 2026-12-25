"""R7b: one affinity-policy read per logical request (preflight + stream + hooks).

Before this change a typical request stat-ed ``cache_affinity.json`` twice
(preflight body build + stream start; 0.36-0.40 ms/req) and the Messages
surface header hook stat-ed it again per attempt. The resolved policy is now
passed along (preflight -> stream, and a per-request scope for surface header
hooks). There is no TTL or cache on ``current_affinity_policies``: a save
between two requests reaches the second one, and a save during one request
never changes that request's headers or body bytes.
"""

import asyncio
import hashlib
from typing import Any

import httpx
import pytest

from my_claude_code.config import affinity_policy as affinity_config
from my_claude_code.config.affinity_policy import (
    AffinityPolicy,
    save_affinity_policies,
)
from my_claude_code.core.client_fingerprint import install_fingerprint
from my_claude_code.providers.openai_chat import cache_affinity
from my_claude_code.providers.openai_chat.cache_affinity import (
    affinity_policy_scope,
    merged_affinity_headers,
    request_affinity_policy,
    reset_request_affinity_policy_state,
)
from tests.providers import test_affinity_policy_wire as wire


def _count_reads(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    real = affinity_config.current_affinity_policies
    calls = {"n": 0}

    def counting(path: Any = None) -> Any:
        calls["n"] += 1
        return real(path)

    monkeypatch.setattr(affinity_config, "current_affinity_policies", counting)
    return calls


def _store_policies() -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-Once-Aff", body_key="once_aff_key"
            ),
            "commandcode": AffinityPolicy(
                mode="both", header_name="X-Cc-Aff", body_key="cc_aff_key"
            ),
        }
    )


@pytest.mark.parametrize(
    ("provider_id", "door"),
    [
        ("groq", "chat"),
        ("commandcode", "chat"),
        ("commandcode", "responses"),
        ("commandcode", "messages-transport"),
        ("commandcode", "messages"),
    ],
)
def test_a_request_with_preflight_reads_the_store_once(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, door: str
) -> None:
    _store_policies()
    calls = _count_reads(monkeypatch)
    asyncio.run(wire._capture(provider_id, door, preflight=True))
    assert calls["n"] == 1, (provider_id, door)


@pytest.mark.parametrize(
    ("provider_id", "door"),
    [
        ("groq", "chat"),
        ("commandcode", "chat"),
        ("commandcode", "responses"),
        ("commandcode", "messages-transport"),
        ("commandcode", "messages"),
    ],
)
def test_a_direct_stream_reads_the_store_once(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, door: str
) -> None:
    _store_policies()
    calls = _count_reads(monkeypatch)
    asyncio.run(wire._capture(provider_id, door, preflight=False))
    assert calls["n"] == 1, (provider_id, door)


async def _drive(owner: Any, request: Any, captured: list[dict[str, Any]]) -> None:
    await wire._drain(owner.stream_response(request))


def test_a_save_between_preflight_and_stream_is_not_applied_to_that_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preflight resolved the policy; a save after it reaches only the next one."""

    _store_policies()
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-First-Aff", body_key="first_aff_key"
            )
        }
    )
    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(wire._recording_handler(captured))
    )
    calls = _count_reads(monkeypatch)
    install_fingerprint(wire.FINGERPRINT)
    owner = wire._instantiate("groq")
    try:
        owner._client._client = mock_http
        request = wire._request(wire.PROBE_MODEL)
        owner.preflight_stream(request)
        assert calls["n"] == 1
        # A save while the request is in flight: new names for the next one.
        save_affinity_policies(
            {
                "groq": AffinityPolicy(
                    mode="both", header_name="X-Second-Aff", body_key="second_aff_key"
                )
            }
        )
        asyncio.run(_drive(owner, request, captured))
        assert calls["n"] == 1
        assert captured[0]["headers"]["x-first-aff"]
        assert captured[0]["json"]["first_aff_key"]
        assert "x-second-aff" not in captured[0]["headers"]
        assert "second_aff_key" not in captured[0]["json"]

        # The next request (no preflight, fresh request object) reads again.
        next_request = wire._request(wire.PROBE_MODEL)
        asyncio.run(_drive(owner, next_request, captured))
        assert calls["n"] == 2
        assert captured[1]["headers"]["x-second-aff"]
        assert captured[1]["json"]["second_aff_key"]
        assert "x-first-aff" not in captured[1]["headers"]
        assert "first_aff_key" not in captured[1]["json"]
    finally:
        install_fingerprint(None)
        asyncio.run(owner.cleanup())
        asyncio.run(mock_http.aclose())


def test_same_request_object_streamed_directly_is_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No TTL / per-object cache: a direct stream always resolves the store."""

    captured: list[dict[str, Any]] = []
    mock_http = httpx.AsyncClient(
        transport=httpx.MockTransport(wire._recording_handler(captured))
    )
    calls = _count_reads(monkeypatch)
    install_fingerprint(wire.FINGERPRINT)
    owner = wire._instantiate("groq")
    try:
        owner._client._client = mock_http
        save_affinity_policies(
            {
                "groq": AffinityPolicy(
                    mode="both", header_name="X-First-Aff", body_key="first_aff_key"
                )
            }
        )
        request = wire._request(wire.PROBE_MODEL)
        asyncio.run(_drive(owner, request, captured))
        save_affinity_policies(
            {
                "groq": AffinityPolicy(
                    mode="both", header_name="X-Second-Aff", body_key="second_aff_key"
                )
            }
        )
        asyncio.run(_drive(owner, request, captured))
        assert calls["n"] == 2
        assert "x-first-aff" in captured[0]["headers"]
        assert "x-second-aff" in captured[1]["headers"]
    finally:
        install_fingerprint(None)
        asyncio.run(owner.cleanup())
        asyncio.run(mock_http.aclose())


def test_the_preflight_slot_is_consumed_and_resettable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-First-Aff", body_key="first_aff_key"
            )
        }
    )
    calls = _count_reads(monkeypatch)
    request = wire._request(wire.PROBE_MODEL)
    first = cache_affinity.remember_preflight_affinity_policy(request, "groq")
    assert calls["n"] == 1
    reset_request_affinity_policy_state()
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-Second-Aff", body_key="second_aff_key"
            )
        }
    )
    fresh = cache_affinity.take_request_affinity_policy(request, "groq")
    assert calls["n"] == 2
    assert fresh is not first


def test_the_surface_scope_answers_with_the_resolved_policy_without_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_affinity_policies(
        {
            "groq": AffinityPolicy(
                mode="both", header_name="X-Scoped-Aff", body_key="scoped_aff_key"
            )
        }
    )
    calls = _count_reads(monkeypatch)
    policy = request_affinity_policy("groq")
    assert calls["n"] == 1
    request = wire._request(wire.PROBE_MODEL)
    expected = (
        "mcc-aff-"
        + hashlib.sha256(
            b"mcc:cache-affinity:v1:messages:Be brief.\x00ping"
        ).hexdigest()[:32]
    )
    with affinity_policy_scope("groq", policy):
        save_affinity_policies(
            {
                "groq": AffinityPolicy(
                    mode="both", header_name="X-Next-Aff", body_key="next_aff_key"
                )
            }
        )
        headers = merged_affinity_headers("groq", "messages", request, {})
        assert calls["n"] == 1
        assert headers["X-Scoped-Aff"] == expected
        assert "X-Next-Aff" not in headers
    # Outside the scope the store is read again and the next policy answers.
    headers_after = merged_affinity_headers("groq", "messages", request, {})
    assert calls["n"] == 2
    assert "X-Next-Aff" in headers_after
    assert "X-Scoped-Aff" not in headers_after


@pytest.mark.parametrize(
    ("provider_id", "door"),
    [("commandcode", "messages"), ("commandcode", "messages-transport")],
)
def test_per_step_scope_headers_equal_the_resolved_policy_on_and_off(
    monkeypatch: pytest.MonkeyPatch, provider_id: str, door: str
) -> None:
    """R01 header equality, policy enabled and disabled.

    The same request captured with the policy stored and with the store empty:
    every header and body byte is identical except the one affinity header the
    resolved policy adds (the deterministic digest), and the Messages surface
    still adds no body field. The per-step scope answers with the same one
    resolved policy, so the capture is the one the whole-request scope produced
    on both sides of the change; a store read per step would also fail the
    single-read count.
    """
    save_affinity_policies({})
    disabled = asyncio.run(wire._capture(provider_id, door, preflight=True))
    _store_policies()
    calls = _count_reads(monkeypatch)
    enabled = asyncio.run(wire._capture(provider_id, door, preflight=True))
    assert calls["n"] == 1
    assert len(enabled) == len(disabled) == 1
    off_headers = {k.lower(): v for k, v in disabled[0]["headers"].items()}
    on_headers = {k.lower(): v for k, v in enabled[0]["headers"].items()}
    expected = (
        "mcc-aff-"
        + hashlib.sha256(
            ("mcc:cache-affinity:v1:header:" + str(wire.ROOT_SESSION)).encode()
        ).hexdigest()[:32]
    )
    assert on_headers.pop("x-cc-aff", None) == expected
    assert on_headers == off_headers
    assert enabled[0]["path"] == disabled[0]["path"]
    assert enabled[0]["raw_body"] == disabled[0]["raw_body"]
    assert "cc_aff_key" not in enabled[0]["json"]
