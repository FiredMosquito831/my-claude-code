"""The opt-in Vibe client claim (8.85.0): off is byte-identical, on is exact.

The Vibe CLI sends three identifying things on every model call -- a
``mistral-client-python/Mistral-Vibe/<release>`` user-agent, an ``x-affinity``
header carrying the conversation's session id, and a body ``metadata`` block
whose ``call_source`` is ``vibe_code``. 8.85.0 lets the ``mistral_vibe`` card
claim all three, behind ``MISTRAL_VIBE_CLIENT_IDENTITY`` (default ``off``).

Three things are proved here rather than asserted:

1. **Off is the shipped bytes.** ``tests/fixtures/mistral_vibe_off_baseline.json``
   was recorded from a detached worktree at ``84be9e96`` (v8.84.1, the commit
   this branch left from) with the same request, the same fake upstream and the
   same capture shape these tests use. Every header name, the user-agent value
   and the whole JSON body must still match it, for both Mistral ids.
2. **On adds exactly what was declared.** One header name (``x-affinity``, a
   name the host already receives when cache affinity is on), a different
   user-agent value, and a ``metadata`` block -- and nothing else.
3. **Studio is untouched.** With the claim on for Vibe, ``mistral`` sends the
   bytes it sends with the claim off. IV.24: two credentials, never one
   credential's bytes.

No live call of any kind is made: the upstream is ``httpx.MockTransport`` and
the package index is stubbed in every version test.
"""

import asyncio
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from my_claude_code.application.model_metadata import ResponseSurface
from my_claude_code.config import settings as config_settings
from my_claude_code.config.constants import (
    MISTRAL_VIBE_CLIENT_VERSION_FALLBACK,
    MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
    MISTRAL_VIBE_REGION_DEFAULT,
)
from my_claude_code.config.provider_catalog import (
    MISTRAL_EU_BASE,
    MISTRAL_US_BASE,
    PROVIDER_CATALOG,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.client_fingerprint import install_fingerprint
from my_claude_code.core.version import package_version
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.mistral import MistralProvider
from my_claude_code.providers.openai_chat import vibe_identity
from my_claude_code.providers.openai_chat.client_identity import (
    conversation_key_from_messages,
)
from my_claude_code.providers.openai_chat.profiles import SPECIAL_SURFACE_PROFILES
from my_claude_code.providers.openai_chat.vibe_identity import (
    MISTRAL_VIBE_CLIENT_IDENTITY,
    VERSION_SOURCE_INDEX,
    VERSION_SOURCE_OPERATOR,
    VERSION_SOURCE_PINNED,
    vibe_client_version,
    vibe_metadata_block,
    vibe_session_id,
)
from my_claude_code.providers.runtime import factory
from my_claude_code.providers.runtime.config import build_provider_config
from tests.providers.request_factory import make_messages_request
from tests.providers.support import (
    passthrough_rate_limiter,
    retrying_rate_limiter,
)

STUDIO = "mistral"
VIBE = "mistral_vibe"

STUDIO_KEY = "sk-studio-0000aaaa1111bbbb"
VIBE_KEY = "sk-vibe-9999cccc2222dddd"

#: The recorded 8.84.1 capture this file holds the claim to.
OFF_BASELINE = (
    Path(__file__).resolve().parents[1] / "fixtures" / "mistral_vibe_off_baseline.json"
)

CHAT_SSE = (
    b'data: {"id":"c1","object":"chat.completion.chunk","created":0,'
    b'"model":"fixture-model",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},'
    b'"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)

#: ``x-affinity`` as the Vibe client shapes it: a UUID.
UUID_SHAPE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

#: Every key the claim puts in the block, in the order the client emits them.
CLAIMED_KEYS = (
    "call_source",
    "host_kind",
    "version",
    "agent_entrypoint",
    "agent_version",
    "client_name",
    "client_version",
    "session_id",
    "call_type",
    "message_id",
    "os",
    "arch",
    "os_version",
)


# --------------------------------------------------------------------------
# The capture every proof below is made with
# --------------------------------------------------------------------------


def capture_chat_exchange(
    provider_id: str,
    *,
    request: Any = None,
    limiter: Any = None,
    statuses: tuple[int, ...] = (200,),
) -> list[dict[str, Any]]:
    """One streamed chat call, captured as the host receives it.

    Returns one entry per HTTP attempt: ``method``, ``url``, the lower-cased
    header map, and the parsed JSON body. A ``statuses`` sequence longer than
    one answers the first attempts with ``500`` and the last with the stream,
    so a retry can be observed from the host's side.
    """

    captured: list[dict[str, Any]] = []
    remaining = list(statuses)

    def _handler(http_request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "method": http_request.method,
                "url": str(http_request.url),
                "headers": {
                    key.lower(): value for key, value in http_request.headers.items()
                },
                "body": json.loads(http_request.content.decode("utf-8")),
            }
        )
        status = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        if status != 200:
            return httpx.Response(
                status,
                headers={"content-type": "application/json"},
                json={"error": {"message": "upstream unavailable", "type": "server"}},
            )

        async def _sse():
            yield CHAT_SSE

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(),
        )

    provider = _build_vibe_provider(provider_id)
    provider._rate_limiter = limiter or passthrough_rate_limiter()
    provider._client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(_handler)
    )
    payload = request if request is not None else make_messages_request("fixture-model")
    asyncio.run(_collect(provider, payload))
    return captured


async def _collect(provider: MistralProvider, request: Any) -> list[Any]:
    return [chunk async for chunk in provider.stream_response(request)]


def _build_vibe_provider(provider_id: str) -> MistralProvider:
    provider = factory._SPECIAL_PROVIDER_FACTORIES[provider_id](
        _config(provider_id), config_settings.get_settings(), passthrough_rate_limiter()
    )
    assert isinstance(provider, MistralProvider)
    return provider


def _config(provider_id: str) -> ProviderConfig:
    return ProviderConfig(
        api_key=VIBE_KEY if provider_id == VIBE else STUDIO_KEY,
        base_url="https://api.mistral.ai/v1",
        rate_limit=10,
        rate_window=60,
        max_concurrency=5,
    )


def _set(monkeypatch: pytest.MonkeyPatch, **values: str | None) -> None:
    """Set (or clear) environment values and rebuild the cached settings."""

    for key, value in values.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    config_settings.get_settings.cache_clear()


def _off(monkeypatch: pytest.MonkeyPatch) -> None:
    _set(monkeypatch, MISTRAL_VIBE_CLIENT_IDENTITY=None)


def _on(
    monkeypatch: pytest.MonkeyPatch, mode: str = "vibe", **extra: str | None
) -> None:
    values: dict[str, str | None] = {
        "MISTRAL_VIBE_CLIENT_IDENTITY": mode,
        "MISTRAL_VIBE_CLIENT_VERSION": "3.2.1",
        "MISTRAL_PROMPT_CACHE_AFFINITY": None,
        "MISTRAL_VIBE_METADATA_POLICY": None,
    }
    values.update(extra)
    _set(monkeypatch, **values)


@pytest.fixture(autouse=True)
def _clean_state():
    """No test inherits another's environment or cached release."""

    vibe_identity.reset_vibe_identity_state()
    config_settings.get_settings.cache_clear()
    yield
    config_settings.get_settings.cache_clear()
    vibe_identity.reset_vibe_identity_state()


@pytest.fixture
def no_index_read(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the package-index read with a recorder that must not fire."""

    calls: list[int] = []

    def _refuse() -> str:
        calls.append(1)
        raise AssertionError("the package index was read when it must not be")

    monkeypatch.setattr(vibe_identity, "_fetch_latest_version", _refuse)
    return calls


# --------------------------------------------------------------------------
# 1. Off is the shipped bytes
# --------------------------------------------------------------------------


@pytest.mark.parametrize("provider_id", [STUDIO, VIBE])
def test_off_matches_the_recorded_8_84_1_bytes(
    provider_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The claim off is the request 8.84.1 sent, byte for byte."""

    _off(monkeypatch)
    recorded = json.loads(OFF_BASELINE.read_text(encoding="utf-8"))
    expected = recorded["requests"][provider_id]
    [captured] = capture_chat_exchange(provider_id)

    assert captured["method"] == expected["method"]
    assert captured["url"] == expected["url"]
    assert sorted(captured["headers"]) == expected["header_names"]
    assert captured["headers"]["user-agent"] == expected["user_agent"]
    assert captured["body"] == expected["body"]
    assert "metadata" not in captured["body"]


@pytest.mark.parametrize("provider_id", [STUDIO, VIBE])
def test_off_reads_no_package_index(
    provider_id: str, monkeypatch: pytest.MonkeyPatch, no_index_read: list[int]
) -> None:
    """Nothing is fetched and no cache is consulted while the claim is off."""

    _off(monkeypatch)
    capture_chat_exchange(provider_id)
    assert vibe_client_version() == (
        MISTRAL_VIBE_CLIENT_VERSION_FALLBACK,
        VERSION_SOURCE_PINNED,
    )
    assert no_index_read == []


# --------------------------------------------------------------------------
# 2. On adds exactly what was declared
# --------------------------------------------------------------------------


def test_on_adds_the_user_agent_the_affinity_header_and_the_metadata_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _off(monkeypatch)
    [off] = capture_chat_exchange(VIBE)
    _on(monkeypatch)
    [on] = capture_chat_exchange(VIBE)

    # Exactly one new header name -- the one the host already knows from cache
    # affinity -- and no name disappears.
    assert set(on["headers"]) - set(off["headers"]) == {"x-affinity"}
    assert set(off["headers"]) - set(on["headers"]) == set()
    for name, value in off["headers"].items():
        # Every header but the two whose whole point is to change.
        if name in ("user-agent", "content-length"):
            continue
        assert on["headers"][name] == value, name

    assert on["headers"]["user-agent"] == "mistral-client-python/Mistral-Vibe/3.2.1"
    assert UUID_SHAPE.fullmatch(on["headers"]["x-affinity"])

    metadata = on["body"]["metadata"]
    assert tuple(metadata) == CLAIMED_KEYS
    assert metadata["call_source"] == "vibe_code"
    assert metadata["host_kind"] == "local"
    assert metadata["version"] == "3.2.1"
    assert metadata["agent_version"] == "3.2.1"
    assert metadata["client_version"] == "3.2.1"
    assert metadata["client_name"] == "vibe_rs"
    assert metadata["agent_entrypoint"] == "cli"
    assert metadata["call_type"] == "main_call"
    assert metadata["session_id"] == on["headers"]["x-affinity"]
    assert UUID_SHAPE.fullmatch(metadata["message_id"])
    assert all(isinstance(value, str) for value in metadata.values())
    # The two keys the client sends and this proxy cannot truthfully fill.
    assert "terminal_emulator" not in metadata
    assert "parent_session_id" not in metadata

    # Nothing else about the body moved.
    assert {
        key: value for key, value in on["body"].items() if key != "metadata"
    } == off["body"]


def test_studio_sends_the_same_bytes_whatever_the_claim_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """IV.24 at the wire: one credential's claim never reaches the other's."""

    _off(monkeypatch)
    [off] = capture_chat_exchange(STUDIO)
    _on(monkeypatch)
    [on] = capture_chat_exchange(STUDIO)

    assert on["headers"] == off["headers"]
    assert on["body"] == off["body"]
    assert "metadata" not in on["body"]


def test_mcc_mode_names_this_program_and_still_sends_the_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, mode="mcc")
    [captured] = capture_chat_exchange(VIBE)

    assert captured["headers"]["user-agent"] == f"my-claude-code/{package_version()}"
    assert UUID_SHAPE.fullmatch(captured["headers"]["x-affinity"])
    metadata = captured["body"]["metadata"]
    assert metadata["call_source"] == "mcc"
    assert metadata["client_name"] == "mcc"
    assert metadata["version"] == package_version()
    assert metadata["agent_entrypoint"] == "programmatic"
    assert metadata["session_id"] == captured["headers"]["x-affinity"]


# --------------------------------------------------------------------------
# 3. The affinity value: conversation-stable, retry-stable, independent
# --------------------------------------------------------------------------


def test_the_affinity_is_stable_per_conversation_and_differs_between_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch)
    try:
        install_fingerprint({"x-claude-code-session-id": "root-vibe-1"})
        [first] = capture_chat_exchange(VIBE)
        [again] = capture_chat_exchange(VIBE)
        assert first["headers"]["x-affinity"] == again["headers"]["x-affinity"]

        install_fingerprint({"x-claude-code-session-id": "root-vibe-2"})
        [other] = capture_chat_exchange(VIBE)
        assert other["headers"]["x-affinity"] != first["headers"]["x-affinity"]
    finally:
        install_fingerprint(None)


def test_the_session_id_is_a_pure_function_of_the_conversation() -> None:
    """Across processes too: a restart does not move the host's cache pod."""

    assert vibe_session_id("root-vibe-1") == vibe_session_id("root-vibe-1")
    assert vibe_session_id("root-vibe-1") != vibe_session_id("root-vibe-2")
    assert UUID_SHAPE.fullmatch(vibe_session_id("root-vibe-1"))


def test_a_retry_keeps_the_affinity_and_the_session_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two attempts for one request carry one conversation and one claim."""

    _on(monkeypatch)
    attempts = capture_chat_exchange(
        VIBE, limiter=retrying_rate_limiter(), statuses=(500, 200)
    )
    assert len(attempts) == 2, "the 500 was not retried, so nothing was compared"
    first, second = attempts
    assert first["headers"]["x-affinity"] == second["headers"]["x-affinity"]
    assert (
        first["body"]["metadata"]["session_id"]
        == second["body"]["metadata"]["session_id"]
    )


def test_the_affinity_is_sent_with_cache_affinity_off_and_prompt_cache_key_stays_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Decisions 4 and 5: the identity owns x-affinity, the setting owns the key."""

    _on(monkeypatch)
    [captured] = capture_chat_exchange(VIBE)
    assert "x-affinity" in captured["headers"]
    assert "prompt_cache_key" not in captured["body"]


def test_cache_affinity_still_writes_prompt_cache_key_and_the_claim_wins_affinity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_PROMPT_CACHE_AFFINITY="true")
    [captured] = capture_chat_exchange(VIBE)
    assert captured["body"]["prompt_cache_key"].startswith("mcc-aff-")
    # The identity is applied after the affinity headers, so its value wins.
    assert (
        captured["headers"]["x-affinity"]
        == (captured["body"]["metadata"]["session_id"])
    )
    assert captured["headers"]["x-affinity"] != captured["body"]["prompt_cache_key"]


# --------------------------------------------------------------------------
# 4. The claimed version
# --------------------------------------------------------------------------


def _write_cache(version: str, fetched_at: float) -> None:
    path = vibe_identity.mistral_vibe_version_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"version": version, "fetched_at": fetched_at}), encoding="utf-8"
    )


def test_the_operator_pin_wins_and_costs_no_read(
    monkeypatch: pytest.MonkeyPatch, no_index_read: list[int]
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION="9.9.9")
    assert vibe_client_version() == ("9.9.9", VERSION_SOURCE_OPERATOR)
    assert no_index_read == []


def test_a_fresh_cached_answer_is_used_and_not_refreshed(
    monkeypatch: pytest.MonkeyPatch, no_index_read: list[int]
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    _write_cache("3.4.0", time.time())
    assert vibe_client_version() == ("3.4.0", VERSION_SOURCE_INDEX)
    assert no_index_read == []


def test_a_stale_cached_answer_is_used_and_refreshed_behind_the_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    _write_cache("3.4.0", time.time() - 25 * 60 * 60)
    scheduled: list[int] = []
    monkeypatch.setattr(
        vibe_identity, "_schedule_version_refresh", lambda: scheduled.append(1)
    )
    assert vibe_client_version() == ("3.4.0", VERSION_SOURCE_INDEX)
    assert scheduled == [1]


def test_with_no_answer_at_all_the_pinned_release_is_used_and_a_refresh_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    scheduled: list[int] = []
    monkeypatch.setattr(
        vibe_identity, "_schedule_version_refresh", lambda: scheduled.append(1)
    )
    assert vibe_client_version() == (
        MISTRAL_VIBE_CLIENT_VERSION_FALLBACK,
        VERSION_SOURCE_PINNED,
    )
    assert scheduled == [1]


def test_the_answer_is_cached_for_a_day(monkeypatch: pytest.MonkeyPatch) -> None:
    reads: list[int] = []

    def _read() -> tuple[str, float] | None:
        reads.append(1)
        return ("3.4.0", 0.0)

    monkeypatch.setattr(vibe_identity, "_read_cached_version", _read)
    monkeypatch.setattr(vibe_identity, "_schedule_version_refresh", lambda: None)
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    assert vibe_client_version(now=1_000.0)[0] == "3.4.0"
    assert vibe_client_version(now=1_000.0 + 60.0)[0] == "3.4.0"
    assert reads == [1]
    # Past a day, the answer is read again.
    assert vibe_client_version(now=1_000.0 + 25 * 60 * 60)[0] == "3.4.0"
    assert reads == [1, 1]


def test_a_failed_read_leaves_the_last_answer_in_place(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    monkeypatch.setattr(vibe_identity, "_fetch_latest_version", lambda: "")
    # The worker is called directly: a thread would make this a race.
    vibe_identity._refresh_version_worker(vibe_identity._VERSION_GENERATION)
    assert vibe_client_version()[0] == MISTRAL_VIBE_CLIENT_VERSION_FALLBACK


def test_one_read_is_in_flight_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = threading.Event()
    started: list[int] = []

    def _blocking() -> str:
        started.append(1)
        gate.wait(5.0)
        return "3.5.0"

    monkeypatch.setattr(vibe_identity, "_fetch_latest_version", _blocking)
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    vibe_identity._schedule_version_refresh()
    vibe_identity._schedule_version_refresh()
    vibe_identity._schedule_version_refresh()
    gate.set()
    for _ in range(100):
        worker = vibe_identity._REFRESH_THREAD
        if worker is not None and not worker.is_alive():
            break
        threading.Event().wait(0.02)
    assert started == [1], "three refreshes started three reads"


def test_a_read_that_lands_after_a_reset_is_thrown_away(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_CLIENT_VERSION=None)
    monkeypatch.setattr(vibe_identity, "_fetch_latest_version", lambda: "3.5.0")
    generation = vibe_identity._VERSION_GENERATION
    vibe_identity.reset_vibe_identity_state()
    vibe_identity._refresh_version_worker(generation)
    assert vibe_identity._VERSION_CACHE is None


def test_the_version_is_the_same_in_the_user_agent_and_every_metadata_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch)
    assert vibe_client_version()[0] == "3.2.1"
    [captured] = capture_chat_exchange(VIBE)
    assert captured["headers"]["user-agent"].endswith("/3.2.1")
    metadata = captured["body"]["metadata"]
    assert {
        metadata["version"],
        metadata["agent_version"],
        metadata["client_version"],
    } == {"3.2.1"}


# --------------------------------------------------------------------------
# 5. The client-metadata policy
# --------------------------------------------------------------------------


def _request_with_metadata(client_metadata: dict[str, Any]) -> Any:
    return make_messages_request(
        "fixture-model", extra_body={"metadata": client_metadata}
    )


def test_merge_keeps_the_client_keys_and_lets_the_claim_win(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_METADATA_POLICY="merge")
    request = _request_with_metadata(
        {"call_source": "client_value", "client_only": "kept"}
    )
    [captured] = capture_chat_exchange(VIBE, request=request)
    metadata = captured["body"]["metadata"]
    assert metadata["client_only"] == "kept"
    # The claim wins on a conflict, so a client cannot erase the switch.
    assert metadata["call_source"] == "vibe_code"
    assert metadata["session_id"] == captured["headers"]["x-affinity"]


def test_block_drops_the_client_block(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, MISTRAL_VIBE_METADATA_POLICY="block")
    request = _request_with_metadata(
        {"call_source": "client_value", "client_only": "dropped"}
    )
    [captured] = capture_chat_exchange(VIBE, request=request)
    metadata = captured["body"]["metadata"]
    assert "client_only" not in metadata
    assert metadata["call_source"] == "vibe_code"


def test_replace_lets_the_client_block_win(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, MISTRAL_VIBE_METADATA_POLICY="replace")
    request = _request_with_metadata(
        {"call_source": "client_value", "client_only": "kept"}
    )
    [captured] = capture_chat_exchange(VIBE, request=request)
    assert captured["body"]["metadata"] == {
        "call_source": "client_value",
        "client_only": "kept",
    }


def test_replace_without_a_client_block_still_sends_the_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch, MISTRAL_VIBE_METADATA_POLICY="replace")
    [captured] = capture_chat_exchange(VIBE)
    assert captured["body"]["metadata"]["call_source"] == "vibe_code"


def test_the_default_policy_is_merge() -> None:
    assert MISTRAL_VIBE_METADATA_POLICY_DEFAULT == "merge"


def test_a_client_may_still_send_other_extra_body_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch)
    request = make_messages_request(
        "fixture-model",
        extra_body={"metadata": {"client_only": "kept"}, "safe_prompt": True},
    )
    [captured] = capture_chat_exchange(VIBE, request=request)
    assert captured["body"]["safe_prompt"] is True
    assert captured["body"]["metadata"]["client_only"] == "kept"


# --------------------------------------------------------------------------
# 6. The region, and what outranks what
# --------------------------------------------------------------------------


def _vibe_base_url(**values: str) -> str:
    configured = {"MISTRAL_VIBE_KEY": VIBE_KEY}
    configured.update(values)
    settings = Settings.model_validate(configured)
    return build_provider_config(PROVIDER_CATALOG[VIBE], settings).base_url


def test_the_default_region_is_the_global_host() -> None:
    assert MISTRAL_VIBE_REGION_DEFAULT == "auto"
    assert _vibe_base_url() == PROVIDER_CATALOG[VIBE].default_base_url


@pytest.mark.parametrize(
    ("region", "expected"),
    [
        ("auto", PROVIDER_CATALOG[VIBE].default_base_url),
        ("global", PROVIDER_CATALOG[VIBE].default_base_url),
        ("eu", MISTRAL_EU_BASE),
        ("us", MISTRAL_US_BASE),
        # A value nobody publishes falls back to the default host rather than
        # pointing the provider at nothing.
        ("bogus", PROVIDER_CATALOG[VIBE].default_base_url),
    ],
)
def test_the_region_names_a_host(region: str, expected: str) -> None:
    assert _vibe_base_url(MISTRAL_VIBE_REGION=region) == expected


def test_a_typed_base_url_outranks_the_region() -> None:
    typed = "https://proxy.example.invalid/v1"
    assert (
        _vibe_base_url(MISTRAL_VIBE_BASE_URL=typed, MISTRAL_VIBE_REGION="eu") == typed
    )


def test_the_region_does_not_reach_the_studio_card() -> None:
    """Studio declares no region: its host is its host."""

    assert PROVIDER_CATALOG[STUDIO].base_url_region_attr is None
    settings = Settings.model_validate(
        {"MISTRAL_API_KEY": STUDIO_KEY, "MISTRAL_VIBE_REGION": "eu"}
    )
    assert (
        build_provider_config(PROVIDER_CATALOG[STUDIO], settings).base_url
        == PROVIDER_CATALOG[STUDIO].default_base_url
    )


# --------------------------------------------------------------------------
# 7. The declaration itself
# --------------------------------------------------------------------------


def test_only_the_chat_door_carries_the_claim() -> None:
    """Decision 6: the Responses door is out of scope for the claim."""

    vibe_profile = SPECIAL_SURFACE_PROFILES[VIBE]
    assert vibe_profile.client_identity is MISTRAL_VIBE_CLIENT_IDENTITY
    assert vibe_profile.client_identity_surfaces == frozenset(
        {ResponseSurface.CHAT_COMPLETIONS}
    )
    assert SPECIAL_SURFACE_PROFILES[STUDIO].client_identity is None
    assert SPECIAL_SURFACE_PROFILES[STUDIO].client_identity_surfaces is None


def test_the_declaration_sends_no_header_while_it_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _off(monkeypatch)
    assert MISTRAL_VIBE_CLIENT_IDENTITY.is_enabled() is False
    assert MISTRAL_VIBE_CLIENT_IDENTITY.default_headers() == {}
    assert MISTRAL_VIBE_CLIENT_IDENTITY.headers_for("root-vibe-1") == {}


def test_an_unrecognised_mode_is_off_rather_than_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set(monkeypatch, MISTRAL_VIBE_CLIENT_IDENTITY="vibey")
    assert MISTRAL_VIBE_CLIENT_IDENTITY.default_headers() == {}


def test_the_metadata_block_names_the_conversation_the_header_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _on(monkeypatch)
    body = {"messages": [{"role": "user", "content": "hi"}]}
    block = vibe_metadata_block(body)
    headers = MISTRAL_VIBE_CLIENT_IDENTITY.headers_for(
        conversation_key_from_messages(body["messages"])
    )
    assert block["session_id"] == headers["x-affinity"]
