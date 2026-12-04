"""The Chat Completions ``stop`` clamp is Command Code's alone (8.85.1).

The Chat Completions schema documents ``stop`` as "up to 4 strings" (OpenAI
``create`` reference, retrieved 2026-12-04), while Anthropic's
``stop_sequences`` carries no cap. Until 8.85.1 every Chat body forwarded the
client's whole list, whatever its length.

The decision of 2026-12-04 narrowed the fix to Command Code: a client list
longer than four is cut to its first four, in the client's order, **only** on
``COMMANDCODE_CHAT_PROFILE`` (and on a host whose operator opted in with the
non-body ``stop_sequence_limit`` key in ``model_overrides.json``). Every other
provider -- built-in or custom -- keeps today's bytes exactly.

What is pinned here:

* Command Code: five, six and twenty stops become the first four; four stops
  and none build the body that was built before 8.85.1 (a literal dict, not
  another builder that shares the changed code); the drop is recorded on the
  attempt as ``stop_sequences_clamped``, counts only, never the stop text;
* every other profile (one built-in, one custom): six stops ship unchanged and
  nothing is recorded;
* Q3: a ``stop`` the operator forces through ``model_overrides.json`` is
  applied **after** the clamp and ships exactly as configured -- never
  shortened, and the clamp note is absent because the clamp is not what
  reached the wire;
* the opt-in key reaches another host's body, and the other two doors --
  Responses (no ``stop`` field at all) and native Messages (forwards all six)
  -- are untouched.
"""

import json
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI

import my_claude_code.providers.openai_chat.request_policy as request_policy_module
from my_claude_code.config.model_overrides import (
    EMPTY_MODEL_OVERRIDES,
    STOP_SEQUENCE_LIMIT_OVERRIDE,
    ModelParameterOverrides,
)
from my_claude_code.core.anthropic import (
    CHAT_STOP_SEQUENCE_LIMIT,
    CHAT_STOP_SEQUENCES_CLAMPED,
    MessagesRequest,
    stop_sequences_clamped_note,
)
from my_claude_code.core.reasoning import ReasoningPolicy
from my_claude_code.core.wire_capture import install_wire_trace
from my_claude_code.providers.anthropic_messages.request import (
    build_anthropic_messages_body,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.commandcode import CommandCodeProvider
from my_claude_code.providers.mistral import MistralProvider
from my_claude_code.providers.openai_chat import (
    COMMANDCODE_CHAT_PROFILE,
    GENERIC_OPENAI_PROFILE,
    MISTRAL_CHAT_PROFILE,
    OPENAI_CHAT_PROFILES,
    build_openai_chat_request_body,
    surface_profile_for,
)
from my_claude_code.providers.openai_chat.profiles import SPECIAL_SURFACE_PROFILES
from my_claude_code.providers.openai_chat.request_policy import (
    chat_stop_sequence_limit,
)
from my_claude_code.providers.openai_responses import build_responses_request_body
from tests.providers.support import passthrough_rate_limiter

OFF = ReasoningPolicy.off()
MODEL = "deepseek/deepseek-v4.1-flash"

FOUR = ["</a>", "</b>", "</c>", "</d>"]
SIX = [*FOUR, "</e>", "</f>"]
TWENTY = [f"</s{index}>" for index in range(20)]

#: Two operator lists, deliberately spelled differently from anything a client
#: sends here, so "the operator's value shipped" cannot pass by coincidence.
OPERATOR_SIX = ["<op-a>", "<op-b>", "<op-c>", "<op-d>", "<op-e>", "<op-f>"]
OPERATOR_FOUR = ["<op-1>", "<op-2>", "<op-3>", "<op-4>"]

NOTE_SIX = "sent the first 4 of 6 stop sequences (the Chat Completions schema documents at most 4)"

#: The body four stops build on Command Code, written out: the same body
#: ``build_base_request_body`` produced before 8.85.1 for this fixture. A
#: literal rather than another builder call, so a change anywhere in the
#: changed code path cannot make the comparison agree with itself.
FOUR_STOP_BODY: dict[str, Any] = {
    "max_tokens": 64,
    "messages": [{"content": "hello", "role": "user"}],
    "model": MODEL,
    "stop": ["</a>", "</b>", "</c>", "</d>"],
}


@pytest.fixture(autouse=True)
def _no_process_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the override table: the developer's real file can never leak in."""

    monkeypatch.setattr(
        request_policy_module,
        "current_model_overrides",
        lambda *args, **kwargs: EMPTY_MODEL_OVERRIDES,
    )


def _request(stops: list[str] | None, *, model: str = MODEL) -> MessagesRequest:
    payload: dict[str, Any] = {
        "model": model,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hello"}],
    }
    if stops is not None:
        payload["stop_sequences"] = stops
    return MessagesRequest.model_validate(payload)


def _build(
    stops: list[str] | None,
    *,
    policy: Any = COMMANDCODE_CHAT_PROFILE.request_policy,
    provider_id: str = "commandcode",
    overrides: ModelParameterOverrides = EMPTY_MODEL_OVERRIDES,
) -> dict[str, Any]:
    return build_openai_chat_request_body(
        _request(stops),
        reasoning=OFF,
        policy=policy,
        provider_id=provider_id,
        overrides=overrides,
    )


def _override_table(provider_id: str, **parameters: Any) -> ModelParameterOverrides:
    return ModelParameterOverrides(providers={provider_id: parameters})


# --------------------------------------------------------------------------
# Command Code: the clamp
# --------------------------------------------------------------------------


@pytest.mark.parametrize("stops", [SIX[:5], SIX, TWENTY], ids=["five", "six", "twenty"])
def test_a_long_client_list_on_commandcode_sends_the_first_four(
    stops: list[str],
) -> None:
    body = _build(stops)
    assert len(body["stop"]) == 4
    assert body["stop"] == stops[:4], "the client's first four, in its order"
    # Nothing but ``stop`` moved: every other key is the clamp-off body's.
    assert {key: value for key, value in body.items() if key != "stop"} == {
        key: value for key, value in FOUR_STOP_BODY.items() if key != "stop"
    }


def test_four_stops_on_commandcode_build_the_pre_change_body_exactly() -> None:
    assert _build(FOUR) == FOUR_STOP_BODY


def test_no_stop_key_without_stops() -> None:
    without = _build(None)
    assert "stop" not in without
    assert without == {
        "max_tokens": 64,
        "messages": [{"content": "hello", "role": "user"}],
        "model": MODEL,
    }


# --------------------------------------------------------------------------
# Every other profile keeps today's bytes
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("policy", "provider_id"),
    [
        (MISTRAL_CHAT_PROFILE.request_policy, "mistral"),
        (GENERIC_OPENAI_PROFILE.request_policy, "custom_invented"),
    ],
    ids=["built-in-mistral", "custom-generic"],
)
def test_another_profile_forwards_six_stops_unchanged(
    policy: Any, provider_id: str
) -> None:
    assert _build(SIX, policy=policy, provider_id=provider_id)["stop"] == SIX


def test_every_profile_but_commandcodes_declares_no_limit() -> None:
    for provider_id, profile in OPENAI_CHAT_PROFILES.items():
        assert profile.request_policy.stop_sequence_limit is None, provider_id
    for provider_id, profile in SPECIAL_SURFACE_PROFILES.items():
        if provider_id == "commandcode":
            continue
        assert profile.request_policy.stop_sequence_limit is None, provider_id
    commandcode = surface_profile_for("commandcode")
    assert commandcode is not None
    assert commandcode.request_policy.stop_sequence_limit == CHAT_STOP_SEQUENCE_LIMIT


def test_commandcodes_chat_delegate_inherits_the_limit() -> None:
    """The ``replace(...)`` profile and the special-surface profile agree."""

    provider = CommandCodeProvider(_config(), rate_limiter=passthrough_rate_limiter())
    assert provider._openai._profile.request_policy is (
        COMMANDCODE_CHAT_PROFILE.request_policy
    )
    assert (
        provider._openai._profile.request_policy.stop_sequence_limit
        == CHAT_STOP_SEQUENCE_LIMIT
    )
    assert provider._openai._provider_id == "commandcode"


# --------------------------------------------------------------------------
# Q3: operator values are applied after the clamp and are never shortened
# --------------------------------------------------------------------------


def test_an_operator_stop_list_of_six_ships_untouched_on_commandcode() -> None:
    body = _build(SIX, overrides=_override_table("commandcode", stop=OPERATOR_SIX))
    assert body["stop"] == OPERATOR_SIX


def test_an_operator_override_replaces_a_long_client_list() -> None:
    body = _build(SIX, overrides=_override_table("commandcode", stop=OPERATOR_FOUR))
    assert body["stop"] == OPERATOR_FOUR


def test_an_operator_list_of_six_is_not_itself_clamped() -> None:
    """A four-stop client plus an operator six: the operator's six ships."""

    body = _build(FOUR, overrides=_override_table("commandcode", stop=OPERATOR_SIX))
    assert body["stop"] == OPERATOR_SIX


# --------------------------------------------------------------------------
# The opt-in key for another host (the non-body override)
# --------------------------------------------------------------------------


def test_the_opt_in_key_reaches_another_host() -> None:
    table = _override_table("mistral", **{STOP_SEQUENCE_LIMIT_OVERRIDE: 4})
    body = _build(
        SIX,
        policy=MISTRAL_CHAT_PROFILE.request_policy,
        provider_id="mistral",
        overrides=table,
    )
    assert body["stop"] == FOUR


def test_the_opt_in_key_is_not_a_body_field() -> None:
    table = _override_table("mistral", **{STOP_SEQUENCE_LIMIT_OVERRIDE: 4})
    body = _build(
        FOUR,
        policy=MISTRAL_CHAT_PROFILE.request_policy,
        provider_id="mistral",
        overrides=table,
    )
    assert STOP_SEQUENCE_LIMIT_OVERRIDE not in body
    assert body["stop"] == FOUR


@pytest.mark.parametrize(
    "stated", [True, "four", 0, -3], ids=["bool", "word", "zero", "negative"]
)
def test_an_unusable_opt_in_value_is_ignored(stated: Any) -> None:
    table = _override_table("mistral", **{STOP_SEQUENCE_LIMIT_OVERRIDE: stated})
    assert table.stop_sequence_limit("mistral", "mistral/large") is None
    body = _build(
        SIX,
        policy=MISTRAL_CHAT_PROFILE.request_policy,
        provider_id="mistral",
        overrides=table,
    )
    assert body["stop"] == SIX


def test_the_limit_resolves_per_provider_and_model() -> None:
    table = _override_table("mistral", **{STOP_SEQUENCE_LIMIT_OVERRIDE: 2})
    limit = chat_stop_sequence_limit(
        MISTRAL_CHAT_PROFILE.request_policy,
        provider_id="mistral",
        model="mistral/large",
        overrides=table,
    )
    assert limit == 2
    assert (
        chat_stop_sequence_limit(
            MISTRAL_CHAT_PROFILE.request_policy,
            provider_id="mistral",
            model="mistral/small",
            overrides=_override_table("mistral"),
        )
        is None
    )


# --------------------------------------------------------------------------
# The note: present iff the clamp is what reached the wire
# --------------------------------------------------------------------------


def test_the_note_counts_only_and_never_names_a_stop() -> None:
    note = stop_sequences_clamped_note(4, 6)
    assert note == NOTE_SIX
    for stop in SIX:
        assert stop not in note


_CHAT_SSE = (
    b'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
    b'"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},'
    b'"finish_reason":null}]}\n\n'
    b'data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m",'
    b'"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    b"data: [DONE]\n\n"
)


def _config() -> ProviderConfig:
    return ProviderConfig(
        api_key="test-key",
        base_url="http://chat.invalid/v1",
        rate_limit=1_000_000,
        rate_window=60,
        commit_holdback_seconds=0.0,
        commit_holdback_chars=0,
    )


def _recording_client(sent: list[dict[str, Any]]) -> AsyncOpenAI:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_CHAT_SSE,
            request=request,
        )

    return AsyncOpenAI(
        api_key="test-key",
        base_url="http://chat.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def _send(
    name: str, stops: list[str] | None
) -> tuple[list[dict[str, Any]], dict]:
    """Send one request through the real provider chain; return wire + params."""

    limiter = passthrough_rate_limiter()
    if name == "commandcode":
        outer: Any = CommandCodeProvider(_config(), rate_limiter=limiter)
        sender = outer._openai
    else:
        outer = MistralProvider(_config(), rate_limiter=limiter)
        sender = outer
    sent: list[dict[str, Any]] = []
    sender._client = _recording_client(sent)
    trace = install_wire_trace()
    try:
        events = [
            event
            async for event in outer.stream_response(_request(stops), reasoning=OFF)
        ]
    finally:
        await outer.cleanup()
    assert any('"ok"' in event for event in events)
    return sent, trace.requests[max(trace.requests)].params


@pytest.mark.parametrize(
    ("stops", "note"),
    [
        (
            SIX[:5],
            "sent the first 4 of 5 stop sequences (the Chat Completions schema documents at most 4)",
        ),
        (SIX, NOTE_SIX),
    ],
    ids=["five", "six"],
)
@pytest.mark.asyncio
async def test_the_clamp_is_recorded_on_the_commandcode_attempt(
    stops: list[str], note: str
) -> None:
    sent, params = await _send("commandcode", stops)
    assert sent[0]["stop"] == FOUR
    assert params[CHAT_STOP_SEQUENCES_CLAMPED] == note


@pytest.mark.parametrize("stops", [None, FOUR], ids=["none", "four"])
@pytest.mark.asyncio
async def test_at_or_below_the_cap_nothing_is_recorded(
    stops: list[str] | None,
) -> None:
    sent, params = await _send("commandcode", stops)
    assert sent[0].get("stop") == stops
    assert CHAT_STOP_SEQUENCES_CLAMPED not in params


@pytest.mark.asyncio
async def test_no_note_on_a_host_whose_profile_does_not_declare_it() -> None:
    sent, params = await _send("mistral", SIX)
    assert sent[0]["stop"] == SIX
    assert CHAT_STOP_SEQUENCES_CLAMPED not in params


@pytest.mark.parametrize(
    "operator_stops", [OPERATOR_SIX, OPERATOR_FOUR], ids=["six", "four"]
)
@pytest.mark.asyncio
async def test_no_note_when_an_operator_override_replaced_stop(
    operator_stops: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _override_table("commandcode", stop=operator_stops)
    monkeypatch.setattr(
        request_policy_module,
        "current_model_overrides",
        lambda *args, **kwargs: table,
    )
    sent, params = await _send("commandcode", SIX)
    assert sent[0]["stop"] == operator_stops, "the operator's value, untouched"
    assert CHAT_STOP_SEQUENCES_CLAMPED not in params


# --------------------------------------------------------------------------
# The other two doors are not this fix's business
# --------------------------------------------------------------------------


def test_the_responses_door_never_sends_stop() -> None:
    notes: dict[str, str] = {}
    body = build_responses_request_body(_request(SIX), reasoning=OFF, wire_notes=notes)
    assert "stop" not in body
    assert CHAT_STOP_SEQUENCES_CLAMPED not in notes


def test_the_messages_door_forwards_all_six() -> None:
    body = build_anthropic_messages_body(
        _request(SIX, model="claude-invented"), reasoning=OFF
    )
    assert body["stop_sequences"] == SIX
