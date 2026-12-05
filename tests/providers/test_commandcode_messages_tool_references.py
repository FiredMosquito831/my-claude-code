"""Command Code's ``/messages`` door takes Claude Code's ``ToolSearch`` turns.

Command Code's Messages validator answers ``400 Invalid input at
messages.N.content`` for history Claude Code writes every time it uses a tool
search: a user turn whose ``tool_result`` carries ``tool_reference`` blocks,
followed by the 12-character ``"Tool loaded."`` note the client writes beside
it. On this machine 29 of 29 Messages-door failures carried a ``ToolSearch``
follow-up and 17 of 17 successes did not; a third party reproduced the trigger
live on the same door (references only -> 400 even with no trailing text,
references replaced by text -> 200).

8.85.2 normalises both, **for this host's ``/messages`` door only**:

* **T1** -- inside a ``tool_result``'s ``content`` **list**, each
  ``tool_reference`` whose ``tool_name`` is a non-empty string becomes
  ``{"type": "text", "text": "Tool <name> is loaded and can be called now."}``,
  every other inner block stays in order, and ``defer_loading`` is dropped from
  the tool definition each converted reference names (the field is forwarded
  today: ``Tool`` keeps unknown keys and the body is dumped from it);
* **T2** -- a user turn mixing ``tool_result`` blocks with other blocks is
  split, stably, into ``[all tool results, in order]`` then ``[every other
  block, in order]`` as two consecutive user messages.

What is pinned here:

* the flags are declared on ``COMMANDCODE_CHAT_PROFILE`` only -- every other
  profile, every other host and both of Command Code's other doors keep the
  body they always built (the flags-off body is compared to a literal, and the
  same fixtures were A/B'd against a detached worktree at ``c2508493``);
* the magpie reproduction shape: a clean turn whose ``tool_result`` carries
  only a reference becomes the text form, in place, with the note
  ``tool_references_converted`` and no ``tool_turns_split``;
* a mixed turn with no reference gets only ``tool_turns_split``; both shapes
  together get both notes with their own counts;
* shapes T1 must not touch: string ``content``, a single object, a reference
  list with no usable name, ``mcp_tool_reference``;
* the client's ``MessagesRequest`` is never mutated (the next turn and the
  prompt-cache prefix are built from it);
* an operator opts another host in through the non-body
  ``split_mixed_tool_turns`` / ``convert_tool_references`` keys, end to end --
  the transformed body ships and the note reaches ``params.wire``, while the
  key itself never becomes a body field;
* Command Code's native ``/messages`` delegate (``claude-*`` models) declares
  both, so the fix is not silently Chat-registry-only.
"""

import hashlib
import json
from typing import Any

import httpx
import pytest

import my_claude_code.config.model_overrides as model_overrides_module
import my_claude_code.providers.anthropic_messages.provider as messages_provider_module
from my_claude_code.config.model_overrides import (
    CONVERT_TOOL_REFERENCES_OVERRIDE,
    EMPTY_MODEL_OVERRIDES,
    SPLIT_MIXED_TOOL_TURNS_OVERRIDE,
    ModelParameterOverrides,
)
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.reasoning import ReasoningPolicy
from my_claude_code.core.wire_capture import install_wire_trace
from my_claude_code.providers.anthropic import AnthropicProvider
from my_claude_code.providers.anthropic_messages.request import (
    TOOL_REFERENCES_CONVERTED,
    TOOL_TURNS_SPLIT,
    build_anthropic_messages_body,
)
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.commandcode import CommandCodeProvider
from my_claude_code.providers.openai_chat import (
    COMMANDCODE_CHAT_PROFILE,
    GENERIC_OPENAI_PROFILE,
    OPENAI_CHAT_PROFILES,
    build_openai_chat_request_body,
    create_openai_chat_provider,
    profile_with_declared_surfaces,
)
from my_claude_code.providers.openai_chat.profiles import SPECIAL_SURFACE_PROFILES
from my_claude_code.providers.openai_responses import build_responses_request_body
from tests.providers.support import passthrough_rate_limiter

OFF = ReasoningPolicy.off()
MODEL = "deepseek/deepseek-v4.1-flash"

REFERENCE_TEXT = "Tool {} is loaded and can be called now."

TOOLS: list[dict[str, Any]] = [
    {
        "name": "ToolSearch",
        "description": "search",
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
        },
    },
    {
        "name": "WebSearch",
        "description": "web",
        "input_schema": {"type": "object", "properties": {}},
        "defer_loading": True,
    },
    {
        "name": "Bash",
        "description": "shell",
        "input_schema": {"type": "object", "properties": {}},
    },
]

#: The body the pre-8.85.2 builder produced for ``_both_shapes()``, written out
#: from a detached worktree at ``c2508493``. A literal rather than another
#: builder call, so a change anywhere in the changed code path cannot make the
#: comparison agree with itself.
PRE_CHANGE_BODY: dict[str, Any] = {
    "max_tokens": 1024,
    "messages": [
        {"content": "hello", "role": "user"},
        {
            "content": [
                {"text": "Loading.", "type": "text"},
                {
                    "id": "toolu_1",
                    "input": {"query": "select:WebSearch"},
                    "name": "ToolSearch",
                    "type": "tool_use",
                },
            ],
            "role": "assistant",
        },
        {
            "content": [
                {
                    "content": [
                        {"tool_name": "WebSearch", "type": "tool_reference"},
                        {"tool_name": "TaskStop", "type": "tool_reference"},
                    ],
                    "tool_use_id": "toolu_1",
                    "type": "tool_result",
                },
                {"text": "Tool loaded.", "type": "text"},
            ],
            "role": "user",
        },
    ],
    "model": MODEL,
    "stream": True,
    "tools": [
        {
            "description": "search",
            "input_schema": {
                "properties": {"query": {"type": "string"}},
                "type": "object",
            },
            "name": "ToolSearch",
        },
        {
            "defer_loading": True,
            "description": "web",
            "input_schema": {"properties": {}, "type": "object"},
            "name": "WebSearch",
        },
        {
            "description": "shell",
            "input_schema": {"properties": {}, "type": "object"},
            "name": "Bash",
        },
    ],
}


@pytest.fixture(autouse=True)
def _no_process_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the override table: the developer's real file can never leak in."""

    monkeypatch.setattr(
        messages_provider_module,
        "current_model_overrides",
        lambda *args, **kwargs: EMPTY_MODEL_OVERRIDES,
    )


def _tool_turn(inner: Any, trailing: str | None = None) -> list[dict[str, Any]]:
    """The Claude Code turn: user, assistant ``ToolSearch``, user result."""

    content: list[dict[str, Any]] = [
        {"type": "tool_result", "tool_use_id": "toolu_1", "content": inner}
    ]
    if trailing is not None:
        content.append({"type": "text", "text": trailing})
    return [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Loading."},
                {
                    "type": "tool_use",
                    "id": "toolu_1",
                    "name": "ToolSearch",
                    "input": {"query": "select:WebSearch"},
                },
            ],
        },
        {"role": "user", "content": content},
    ]


def _magpie_shape() -> list[dict[str, Any]]:
    """The reproduction of magpie #7833: a clean turn, references only."""

    return _tool_turn([{"type": "tool_reference", "tool_name": "WebSearch"}])


def _mixed_only() -> list[dict[str, Any]]:
    """The log's trailing-text shape with no reference anywhere."""

    return _tool_turn("ok", "Tool loaded.")


def _both_shapes() -> list[dict[str, Any]]:
    """What the 29 failing CommandCode bodies carried."""

    return _tool_turn(
        [
            {"type": "tool_reference", "tool_name": "WebSearch"},
            {"type": "tool_reference", "tool_name": "TaskStop"},
        ],
        "Tool loaded.",
    )


def _plain() -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
        {"role": "user", "content": "again"},
    ]


def _request(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    model: str = MODEL,
) -> MessagesRequest:
    return MessagesRequest.model_validate(
        {
            "model": model,
            "max_tokens": 1024,
            "messages": messages,
            "tools": tools if tools is not None else TOOLS,
        }
    )


def _build(request: MessagesRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build with both flags at their defaults, recording the wire notes."""

    notes: dict[str, Any] = {}
    body = build_anthropic_messages_body(request, reasoning=OFF, wire_notes=notes)
    return body, notes


def _on(request: MessagesRequest) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build with Command Code's two normalisations on."""

    notes: dict[str, Any] = {}
    body = build_anthropic_messages_body(
        request,
        reasoning=OFF,
        wire_notes=notes,
        split_mixed_tool_turns=True,
        convert_tool_references=True,
    )
    return body, notes


def _override_table(provider_id: str, **parameters: Any) -> ModelParameterOverrides:
    return ModelParameterOverrides(providers={provider_id: parameters})


# --------------------------------------------------------------------------
# Where the flags are declared
# --------------------------------------------------------------------------


def test_no_profile_but_commandcodes_declares_either_flag() -> None:
    for provider_id, profile in OPENAI_CHAT_PROFILES.items():
        assert profile.messages_convert_tool_references is False, provider_id
        assert profile.messages_split_mixed_tool_turns is False, provider_id
    for provider_id, profile in SPECIAL_SURFACE_PROFILES.items():
        if provider_id == "commandcode":
            continue
        assert profile.messages_convert_tool_references is False, provider_id
        assert profile.messages_split_mixed_tool_turns is False, provider_id
    commandcode = SPECIAL_SURFACE_PROFILES["commandcode"]
    assert commandcode is COMMANDCODE_CHAT_PROFILE
    assert commandcode.messages_convert_tool_references is True
    assert commandcode.messages_split_mixed_tool_turns is True


def test_commandcodes_chat_delegate_inherits_both_through_the_profile() -> None:
    provider = CommandCodeProvider(_config(), rate_limiter=passthrough_rate_limiter())
    profile = provider._openai._profile
    assert profile.messages_convert_tool_references is True
    assert profile.messages_split_mixed_tool_turns is True


def test_commandcodes_native_messages_delegate_declares_both() -> None:
    """``claude-*`` and ``/messages``-only models do not read the profile."""

    provider = CommandCodeProvider(_config(), rate_limiter=passthrough_rate_limiter())
    delegate = provider._anthropic
    assert delegate._split_mixed_tool_turns is True
    assert delegate._convert_tool_references is True


# --------------------------------------------------------------------------
# The builder: flags off, and on with nothing to do
# --------------------------------------------------------------------------


def test_flags_off_build_the_pre_change_body_exactly() -> None:
    body, notes = _build(_request(_both_shapes()))
    assert body == PRE_CHANGE_BODY
    assert notes == {}


def test_a_body_with_neither_shape_is_identical_with_the_flags_on() -> None:
    request = _request(_plain())
    off_body, off_notes = _build(request)
    on_body, on_notes = _on(_request(_plain()))
    assert on_body == off_body
    assert on_notes == off_notes == {}


# --------------------------------------------------------------------------
# T1: tool references become text
# --------------------------------------------------------------------------


def test_the_magpie_repro_reference_becomes_text_in_place() -> None:
    body, notes = _on(_request(_magpie_shape()))

    turn = body["messages"][2]
    assert turn["role"] == "user"
    assert len(turn["content"]) == 1, "a clean turn is not split"
    result = turn["content"][0]
    assert result["type"] == "tool_result"
    assert result["content"] == [
        {"type": "text", "text": REFERENCE_TEXT.format("WebSearch")}
    ]
    dumped = json.dumps(body)
    assert "tool_reference" not in dumped
    assert notes[TOOL_REFERENCES_CONVERTED] == (
        'converted 1 tool_reference block to text ("Tool <name> is loaded and '
        "can be called now.\") for this host's /messages door"
    )
    assert TOOL_TURNS_SPLIT not in notes
    # Every other message is the one that shipped before 8.85.2.
    assert body["messages"][:2] == PRE_CHANGE_BODY["messages"][:2]


def test_a_reference_sits_at_its_own_position_among_the_other_blocks() -> None:
    inner = [
        {"type": "text", "text": "before"},
        {"type": "tool_reference", "tool_name": "WebSearch"},
        {"type": "text", "text": "after"},
    ]
    body, _ = _on(_request(_tool_turn(inner)))
    result = body["messages"][2]["content"][0]
    assert result["content"] == [
        {"type": "text", "text": "before"},
        {"type": "text", "text": REFERENCE_TEXT.format("WebSearch")},
        {"type": "text", "text": "after"},
    ]


def test_an_unresolvable_reference_is_left_alone() -> None:
    inner = [
        {"type": "tool_reference", "tool_name": 7},
        {"type": "mcp_tool_reference", "tool_name": "mcp__srv__tool"},
        {"type": "tool_reference", "tool_name": ""},
        {"type": "tool_reference", "tool_name": "Bash"},
    ]
    body, notes = _on(_request(_tool_turn(inner)))
    assert body["messages"][2]["content"][0]["content"] == [
        {"type": "tool_reference", "tool_name": 7},
        {"type": "mcp_tool_reference", "tool_name": "mcp__srv__tool"},
        {"type": "tool_reference", "tool_name": ""},
        {"type": "text", "text": REFERENCE_TEXT.format("Bash")},
    ]
    assert notes[TOOL_REFERENCES_CONVERTED].startswith("converted 1 ")


@pytest.mark.parametrize(
    "inner",
    [
        "plain string",
        {"type": "text", "text": "one object"},
        [{"type": "text", "text": "ok"}, {"type": "text", "text": "still ok"}],
        None,
    ],
    ids=["string", "object", "reference-free-list", "absent"],
)
def test_result_content_without_a_usable_reference_is_untouched(
    inner: Any,
) -> None:
    messages = _tool_turn(inner)
    off_body, _ = _build(_request(messages))
    on_body, notes = _on(_request(messages))
    assert on_body == off_body
    assert notes == {}


def test_defer_loading_is_dropped_only_on_the_converted_tools() -> None:
    tools = [
        *TOOLS,
        {
            "name": "TaskStop",
            "description": "stop",
            "input_schema": {"type": "object", "properties": {}},
            "defer_loading": True,
        },
    ]
    body, _ = _on(_request(_magpie_shape(), tools=tools))
    by_name = {tool["name"]: tool for tool in body["tools"]}
    assert "defer_loading" not in by_name["WebSearch"], "its reference was converted"
    assert by_name["TaskStop"]["defer_loading"] is True, "not referenced, untouched"
    assert "defer_loading" not in by_name["Bash"], "never deferred in the first place"
    assert by_name["ToolSearch"] == PRE_CHANGE_BODY["tools"][0]


def test_the_off_body_keeps_defer_loading_everywhere() -> None:
    body, _ = _build(_request(_both_shapes()))
    by_name = {tool["name"]: tool for tool in body["tools"]}
    assert by_name["WebSearch"]["defer_loading"] is True


# --------------------------------------------------------------------------
# T2: the mixed turn is split
# --------------------------------------------------------------------------


def test_a_mixed_turn_is_split_into_a_result_message_and_a_text_message() -> None:
    off_body, _ = _build(_request(_mixed_only()))
    body, notes = _on(_request(_mixed_only()))

    messages = body["messages"]
    assert len(messages) == len(off_body["messages"]) + 1
    result_message, text_message = messages[2], messages[3]
    assert result_message == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}],
    }
    assert text_message == {
        "role": "user",
        "content": [{"type": "text", "text": "Tool loaded."}],
    }
    # Nothing added, dropped or edited: the same blocks in the same order.
    assert list(off_body["messages"][2]["content"]) == [
        *result_message["content"],
        *text_message["content"],
    ]
    assert messages[:2] == off_body["messages"][:2]
    assert notes[TOOL_TURNS_SPLIT] == (
        "split 1 mixed user turn into a tool-result message followed by a text message"
    )
    assert TOOL_REFERENCES_CONVERTED not in notes


def test_a_stable_partition_puts_every_result_first_even_interleaved() -> None:
    inner = "ok"
    messages = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}},
                {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": inner},
                {"type": "text", "text": "between"},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": inner},
                {"type": "text", "text": "after"},
            ],
        },
    ]
    body, notes = _on(_request(messages))
    result_message, text_message = body["messages"][2], body["messages"][3]
    assert [block["tool_use_id"] for block in result_message["content"]] == [
        "toolu_1",
        "toolu_2",
    ]
    assert text_message["content"] == [
        {"type": "text", "text": "between"},
        {"type": "text", "text": "after"},
    ]
    assert notes[TOOL_TURNS_SPLIT] == (
        "split 1 mixed user turn into a tool-result message followed by a text message"
    )


def test_tool_results_already_last_are_not_split() -> None:
    off_body, _ = _build(_request(_tool_turn("ok")))
    on_body, notes = _on(_request(_tool_turn("ok")))
    assert on_body == off_body
    assert notes == {}


def test_a_clean_tool_turn_with_several_results_is_not_split() -> None:
    messages = [
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}},
                {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "a"},
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "b"},
            ],
        },
    ]
    off_body, _ = _build(_request(messages))
    on_body, notes = _on(_request(messages))
    assert on_body == off_body
    assert notes == {}


def test_both_shapes_record_both_notes_with_their_own_counts() -> None:
    body, notes = _on(_request(_both_shapes()))
    assert notes[TOOL_REFERENCES_CONVERTED] == (
        'converted 2 tool_reference blocks to text ("Tool <name> is loaded and '
        "can be called now.\") for this host's /messages door"
    )
    assert notes[TOOL_TURNS_SPLIT] == (
        "split 1 mixed user turn into a tool-result message followed by a text message"
    )
    assert len(body["messages"]) == 4
    # Every message but the split turn is byte-identical to the pre-change body.
    assert body["messages"][:2] == PRE_CHANGE_BODY["messages"][:2]
    assert body["messages"][2]["content"][0]["content"] == [
        {"type": "text", "text": REFERENCE_TEXT.format("WebSearch")},
        {"type": "text", "text": REFERENCE_TEXT.format("TaskStop")},
    ]
    assert body["messages"][3] == {
        "role": "user",
        "content": [{"type": "text", "text": "Tool loaded."}],
    }


def test_two_mixed_turns_are_counted_twice() -> None:
    messages = [
        *_tool_turn("ok", "Tool loaded."),
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_2", "name": "Bash", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_2", "content": "ok"},
                {"type": "text", "text": "Tool loaded."},
            ],
        },
    ]
    _, notes = _on(_request(messages))
    assert notes[TOOL_TURNS_SPLIT] == (
        "split 2 mixed user turns into a tool-result message followed by a text message"
    )


# --------------------------------------------------------------------------
# The client's request is never mutated
# --------------------------------------------------------------------------


def test_the_client_request_keeps_its_references_and_its_mixed_turn() -> None:
    request = _request(_both_shapes())
    before = request.model_dump(exclude_none=True)
    _on(request)
    assert request.model_dump(exclude_none=True) == before
    last = request.messages[2]
    dumped = json.dumps(last.model_dump(), default=str)
    assert "tool_reference" in dumped
    assert len(request.messages) == 3, "no message was added to the client's own list"


# --------------------------------------------------------------------------
# Command Code's other two doors never see the flags
# --------------------------------------------------------------------------


def test_the_chat_and_responses_builders_take_no_such_flag() -> None:
    import inspect

    for builder in (build_openai_chat_request_body, build_responses_request_body):
        parameters = inspect.signature(builder).parameters
        assert "split_mixed_tool_turns" not in parameters
        assert "convert_tool_references" not in parameters


def test_the_chat_door_keeps_its_bytes_for_the_same_history() -> None:
    request = _request(_both_shapes())
    body = build_openai_chat_request_body(
        request,
        reasoning=OFF,
        policy=COMMANDCODE_CHAT_PROFILE.request_policy,
        provider_id="commandcode",
    )
    # The digest of this exact body, computed at a detached worktree at
    # ``c2508493`` (the commit this branch forked from). The Chat door has
    # always turned this history into a ``tool`` role message whose content is
    # the serialized inner list; it takes no flag and its bytes are unchanged.
    assert _digest(body) == (
        "d02f095dadadcd455c3e3f6e3833f1851b2c4034101bc1d8f6561977ad9a169f"
    )


def test_the_responses_door_keeps_its_bytes_for_the_same_history() -> None:
    notes: dict[str, Any] = {}
    body = build_responses_request_body(
        _request(_both_shapes()), reasoning=OFF, wire_notes=notes
    )
    # The same digest measured at ``c2508493``.
    assert _digest(body) == (
        "76d68510a9bd3efd6f561856f7930363557922cd45fa2beee189d1f5d38786ae"
    )
    assert TOOL_REFERENCES_CONVERTED not in notes
    assert TOOL_TURNS_SPLIT not in notes


def _digest(body: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(body, default=str).encode()).hexdigest()


# --------------------------------------------------------------------------
# The operator opt-in, end to end
# --------------------------------------------------------------------------


def _config() -> ProviderConfig:
    return ProviderConfig(
        api_key="test-key",
        base_url="http://messages.invalid/v1",
        rate_limit=1_000_000,
        rate_window=60,
        commit_holdback_seconds=0.0,
        commit_holdback_chars=0,
    )


_SSE_OK = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"m1","role":"assistant","content":[]}}\n\n'
    b'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"ok"}}\n\n'
    b'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


def _custom_messages_provider(provider_id: str = "custom_gw") -> Any:
    profile = profile_with_declared_surfaces(GENERIC_OPENAI_PROFILE, ("messages",))
    return create_openai_chat_provider(
        provider_id,
        _config(),
        passthrough_rate_limiter(),
        profile=profile,
    )


async def _send_messages(
    provider: Any, request: MessagesRequest, *, transport: Any = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Send one Messages request over a recording transport; return wire+params.

    ``transport`` is the Messages sender: a ``MessagesTransport`` for the
    profile-driven providers, or the ``AnthropicMessagesProvider`` itself for
    the native family. Either way the HTTP client underneath is replaced, so
    nothing leaves the machine.
    """

    sent: list[dict[str, Any]] = []

    def handler(http_request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(http_request.content))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_SSE_OK,
            request=http_request,
        )

    sender = transport if transport is not None else provider._messages
    inner = getattr(sender, "_provider", sender)
    inner._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    # A ``MessagesTransport`` exposes ``stream``; a bare
    # ``AnthropicMessagesProvider`` (the native family) exposes the same run as
    # ``stream_response``.
    stream = getattr(sender, "stream", None)
    events_source = (
        stream(request, input_tokens=10, reasoning=OFF)
        if stream is not None
        else sender.stream_response(request, input_tokens=10, reasoning=OFF)
    )
    trace = install_wire_trace()
    try:
        events = [event async for event in events_source]
    finally:
        await provider.cleanup()
    assert any("ok" in event for event in events)
    return sent, trace.requests[max(trace.requests)].params


@pytest.mark.asyncio
async def test_commandcodes_messages_door_ships_the_transformed_body() -> None:
    provider = CommandCodeProvider(_config(), rate_limiter=passthrough_rate_limiter())
    sent, params = await _send_messages(
        provider, _request(_both_shapes()), transport=provider._openai._messages
    )
    outbound = sent[0]
    assert "tool_reference" not in json.dumps(outbound)
    assert outbound["messages"][3] == {
        "role": "user",
        "content": [{"type": "text", "text": "Tool loaded."}],
    }
    assert TOOL_REFERENCES_CONVERTED in params
    assert TOOL_TURNS_SPLIT in params


@pytest.mark.asyncio
async def test_an_opt_in_key_reaches_another_host_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    table = _override_table(
        "custom_gw",
        **{
            SPLIT_MIXED_TOOL_TURNS_OVERRIDE: "on",
            CONVERT_TOOL_REFERENCES_OVERRIDE: "true",
        },
    )
    monkeypatch.setattr(
        messages_provider_module,
        "current_model_overrides",
        lambda *args, **kwargs: table,
    )
    provider = _custom_messages_provider()
    sent, params = await _send_messages(provider, _request(_both_shapes()))
    outbound = sent[0]
    assert "tool_reference" not in json.dumps(outbound)
    assert len(outbound["messages"]) == 4
    assert TOOL_REFERENCES_CONVERTED in params
    assert TOOL_TURNS_SPLIT in params
    # The operator's key is a statement about the model, never a body field.
    assert SPLIT_MIXED_TOOL_TURNS_OVERRIDE not in json.dumps(outbound)
    assert CONVERT_TOOL_REFERENCES_OVERRIDE not in json.dumps(outbound)


@pytest.mark.asyncio
async def test_without_a_key_another_host_ships_the_body_unchanged() -> None:
    provider = _custom_messages_provider()
    sent, params = await _send_messages(provider, _request(_both_shapes()))
    outbound = sent[0]
    assert outbound["messages"] == PRE_CHANGE_BODY["messages"]
    assert "tool_reference" in json.dumps(outbound)
    assert TOOL_REFERENCES_CONVERTED not in params
    assert TOOL_TURNS_SPLIT not in params


@pytest.mark.asyncio
async def test_opencode_go_ships_the_body_unchanged() -> None:
    provider = create_openai_chat_provider(
        "opencode_go", _config(), passthrough_rate_limiter()
    )
    assert provider._messages._provider._convert_tool_references is False
    assert provider._messages._provider._split_mixed_tool_turns is False
    sent, params = await _send_messages(provider, _request(_both_shapes()))
    assert sent[0]["messages"] == PRE_CHANGE_BODY["messages"]
    assert TOOL_REFERENCES_CONVERTED not in params
    assert TOOL_TURNS_SPLIT not in params


@pytest.mark.asyncio
async def test_anthropic_oauth_ships_the_body_unchanged() -> None:
    provider = AnthropicProvider(
        _config(),
        rate_limiter=passthrough_rate_limiter(),
        provider_id="anthropic_oauth",
    )
    assert provider._messages._convert_tool_references is False
    assert provider._messages._split_mixed_tool_turns is False
    sent, params = await _send_messages(provider, _request(_both_shapes()))
    assert sent[0]["messages"] == PRE_CHANGE_BODY["messages"]
    assert TOOL_REFERENCES_CONVERTED not in params
    assert TOOL_TURNS_SPLIT not in params


# --------------------------------------------------------------------------
# The typed reader
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("stated", "expected"),
    [
        ("on", True),
        ("TRUE", True),
        ("1", True),
        (True, True),
        (1, True),
        ("off", False),
        ("False", False),
        ("0", False),
        (False, False),
        (0, False),
    ],
)
def test_the_bool_reader_accepts_the_documented_spellings(
    stated: Any, expected: bool
) -> None:
    table = _override_table(
        "custom_gw",
        **{
            SPLIT_MIXED_TOOL_TURNS_OVERRIDE: stated,
            CONVERT_TOOL_REFERENCES_OVERRIDE: stated,
        },
    )
    assert table.split_mixed_tool_turns("custom_gw", "custom_gw/model") is expected
    assert table.convert_tool_references("custom_gw", "custom_gw/model") is expected


@pytest.mark.parametrize("stated", ["yes please", 2, 1.5, ["on"]], ids=str)
def test_an_unusable_opt_in_value_is_ignored(
    stated: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        model_overrides_module,
        "logger",
        _RecordingLogger(warnings),
    )
    table = _override_table("custom_gw", **{CONVERT_TOOL_REFERENCES_OVERRIDE: stated})
    assert table.convert_tool_references("custom_gw", "custom_gw/model") is None
    assert any(CONVERT_TOOL_REFERENCES_OVERRIDE in line for line in warnings)


class _RecordingLogger:
    """The module's ``logger.warning`` surface, captured without loguru sinks."""

    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def warning(self, template: str, *args: Any) -> None:
        self._lines.append(template.format(*args))


def test_an_unstated_key_is_none_not_false() -> None:
    table = _override_table("custom_gw")
    assert table.split_mixed_tool_turns("custom_gw", "custom_gw/model") is None
    assert table.convert_tool_references("custom_gw", "custom_gw/model") is None
