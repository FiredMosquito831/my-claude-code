"""Request-body policy for OpenAI-compatible chat providers."""

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Literal

from loguru import logger

from my_claude_code.application.errors import InvalidRequestError
from my_claude_code.config.model_overrides import (
    ModelParameterOverrides,
    apply_model_parameter_overrides,
    current_model_overrides,
    model_ref_for,
)
from my_claude_code.config.settings import (
    configured_default_max_output_tokens,
    configured_image_detail,
)
from my_claude_code.core.anthropic import (
    EMPTY_TOOL_CATALOGUE,
    AnthropicToOpenAIConverter,
    OpenAIToolNameCodec,
    ReasoningReplayMode,
    apply_chat_structured_output_fallback,
    build_base_request_body,
    inject_chat_system_instruction,
    render_response_format_instruction,
)
from my_claude_code.core.anthropic.conversion import OpenAIConversionError
from my_claude_code.core.anthropic.models import MessagesRequest
from my_claude_code.core.anthropic.structured_output import disables_parallel_tool_use
from my_claude_code.core.reasoning import ReasoningPolicy
from my_claude_code.providers.openai_responses import (
    ToolSchemaDialect,
    sweep_tool_catalogue,
)

MaxTokensField = Literal["max_tokens", "max_completion_tokens"]
OpenAIChatPostprocessor = Callable[
    [dict[str, Any], MessagesRequest, ReasoningPolicy], None
]
ExtraBodyValidator = Callable[[dict[str, Any]], None]
#: One host's ``reasoning_details`` extractor: a source history in,
#: ``{source message index: details}`` out. See
#: :attr:`OpenAIChatRequestPolicy.reasoning_details_source`.
ReasoningDetailsSource = Callable[[Any], dict[int, list[dict[str, Any]]]]


@dataclass(frozen=True, slots=True)
class OpenAIChatRequestPolicy:
    """Provider policy for Anthropic-to-OpenAI chat request conversion."""

    provider_name: str
    reasoning_replay: ReasoningReplayMode
    include_extra_body: bool = False
    extra_body_validator: ExtraBodyValidator | None = None
    reject_extra_body_message: str | None = None
    default_max_tokens: int | None = None
    max_tokens_field: MaxTokensField = "max_tokens"
    strip_message_names: bool = False
    unsupported_body_keys: frozenset[str] = field(default_factory=frozenset)
    normalize_n_to_one: bool = False
    # This host's own extractor for the ``reasoning_details`` replay. ``None``
    # -- every profile but ``cline``, ``zenmux`` and the OpenRouter-dialect
    # gateways -- means the body carries no such field, which is what keeps
    # every other Chat provider byte-identical to what it sent before 8.18.1.
    #
    # A **callable declared per policy** rather than a flag the builder keys on,
    # because the two copies of the extractor live in two files with no shared
    # owner (Q6: both, or neither). A flag would make the builder reach for one
    # copy and leave the other dead code, so a fix to the copy nobody called
    # would pass every test. Declared here, each policy names its own file's
    # function.
    reasoning_details_source: ReasoningDetailsSource | None = None
    # The Chat Completions schema documents ``stop`` as "up to 4 strings"
    # (OpenAI ``create`` reference, retrieved 2026-12-04). A client's longer
    # list is cut to its first ``stop_sequence_limit`` entries, in the client's
    # order, and the drop is recorded on the request as
    # ``stop_sequences_clamped``. ``None`` disables the clamp -- it is off for
    # every policy that does not set it; only the Command Code policy sets 4
    # (user decision 2026-12-04: CommandCode-only default, per-provider
    # opt-in through ``model_overrides.json``'s ``stop_sequence_limit``).
    # Only the **client's** list is clamped: :func:`apply_model_parameter_overrides`
    # runs after and a value it forces ships exactly as configured (Q3).
    stop_sequence_limit: int | None = None


def _last_resort_max_tokens(policy: OpenAIChatRequestPolicy) -> int | None:
    """Return the operator's last-resort ``max_tokens`` for this profile.

    ``policy.default_max_tokens is None`` is a profile saying it deliberately
    sends no allowance of its own; that is a property of the dialect and is not
    the operator's to change. Every other profile carries the shipped constant,
    and what it really means is "use the configured last resort" -- read here,
    per request, because the profile table is a module-level dict literal and a
    value captured at import could not follow a dashboard save.
    """

    if policy.default_max_tokens is None:
        return None
    return configured_default_max_output_tokens()


def chat_stop_sequence_limit(
    policy: OpenAIChatRequestPolicy,
    *,
    provider_id: str,
    model: str,
    overrides: ModelParameterOverrides | None = None,
) -> int | None:
    """The ``stop``-list cap this request is built with, or ``None``.

    The policy's own declaration answers for every request; an operator's
    ``stop_sequence_limit`` row for this provider/model (a non-body override
    key) takes precedence when one is stated. Read per request, so a
    ``model_overrides.json`` edit reaches the next request without a restart.
    ``None`` -- nothing declared and nothing stated, which is every policy but
    Command Code's -- means the clamp is off and the client's list ships
    unchanged.
    """
    if provider_id:
        table = overrides if overrides is not None else current_model_overrides()
        stated = table.stop_sequence_limit(
            provider_id, model_ref_for(provider_id, model)
        )
        if stated is not None:
            return stated
    return policy.stop_sequence_limit


def _clamp_client_stop_sequences(body: dict[str, Any], limit: int | None) -> None:
    """Clamp the **client's** ``stop`` list to its first ``limit`` entries.

    Q3 (decision of 2026-12-04): only input the client sent is clamped. The
    operator's own ``stop`` from ``model_overrides.json`` is applied later, by
    :func:`apply_model_parameter_overrides`, so it replaces this list wholesale
    and ships exactly as configured -- never shortened by this function.
    ``limit`` of ``None`` (every policy but Command Code's, unless an operator
    opted in) leaves the body untouched. Nothing is created: a request with no
    stops keeps no ``stop`` key, and a list at or below the limit keeps the
    identical list it carried before.
    """
    if limit is None:
        return
    stop_sequences = body.get("stop")
    if isinstance(stop_sequences, list) and len(stop_sequences) > limit:
        body["stop"] = stop_sequences[:limit]


def build_openai_chat_request_body(
    request_data: MessagesRequest,
    *,
    reasoning: ReasoningPolicy,
    policy: OpenAIChatRequestPolicy,
    postprocessors: Iterable[OpenAIChatPostprocessor] = (),
    provider_id: str = "",
    overrides: ModelParameterOverrides | None = None,
    tool_catalogue: Mapping[str, str] = EMPTY_TOOL_CATALOGUE,
    tool_schema_dialect: ToolSchemaDialect | None = None,
    accepts_documents: bool = False,
    suppress_structured_output: bool = False,
) -> dict[str, Any]:
    """Build an OpenAI-compatible chat request body from an Anthropic request.

    ``provider_id`` is the catalogue id (``nvidia_nim``), not the policy's
    ``provider_name`` log label (``NIM``); it is what the user's override file
    keys on. Passing nothing disables overrides for that caller rather than
    guessing, because a wrong id would apply somebody else's settings.

    ``overrides`` defaults to the process-wide table read from
    ``~/.mcc/model_overrides.json``; tests pass their own.

    ``tool_catalogue`` is this host's own tool spellings, empty for every host
    that has none -- which is every host this funnel has ever served but
    OpenCode's free tier. Empty leaves the encoding below exactly the encoding
    it has always done: alias what the host could not accept, rename nothing.

    ``tool_schema_dialect`` is what this host's validator is measured to
    refuse in a tool schema (the profile's ``chat_tool_schema_dialect``).
    ``None`` -- every host but Command Code -- runs no sweep, so ``tools`` is
    the converter's own list. A declared dialect sweeps after the provider
    postprocessors and before the user's overrides, and when nothing offends
    it hands back that same list of the same objects; what it does remove
    is described by :func:`chat_tool_schema_note` for the request record.
    """
    logger.debug(
        "{}_REQUEST: conversion start model={} msgs={}",
        policy.provider_name,
        request_data.model,
        len(request_data.messages),
    )
    # The replay mapping is computed **before** the build and passed *into* it,
    # because the build is the only place that knows which converted message a
    # source turn became: a synthetic tool-turn boundary, a user coalescing and
    # the image hoist all move indexes, and only object identity survives all
    # three. ``None`` for every profile that declares no extractor, which is
    # every Chat provider but ``cline``, ``zenmux`` and the OpenRouter-dialect
    # gateways -- so their bodies are byte-identical to what they sent before.
    assistant_details = (
        policy.reasoning_details_source(request_data.messages)
        if policy.reasoning_details_source is not None
        else None
    )
    chat_envelope = request_data.chat_envelope
    if (
        isinstance(chat_envelope, Mapping)
        and policy.reasoning_details_source is not None
        and "reasoning_details" not in policy.unsupported_body_keys
    ):
        raw_env_details = chat_envelope.get("reasoning_details_by_message")
        if isinstance(raw_env_details, Mapping):
            merged_details = dict(assistant_details or {})
            for raw_idx, details_val in raw_env_details.items():
                if (
                    isinstance(raw_idx, int)
                    and isinstance(details_val, list)
                    and details_val
                    and raw_idx not in merged_details
                ):
                    merged_details[raw_idx] = deepcopy(details_val)
            if merged_details:
                assistant_details = merged_details
    try:
        body = build_base_request_body(
            request_data,
            default_max_tokens=_last_resort_max_tokens(policy),
            reasoning_replay=policy.reasoning_replay,
            # Read here, in the provider layer, because ``core`` may not import
            # ``config``; read per request, because a value captured at import
            # could not follow a dashboard save. ``auto`` emits nothing.
            image_detail=configured_image_detail(),
            reasoning_by_message=assistant_details,
            accepts_documents=accepts_documents,
        )
    except OpenAIConversionError as exc:
        raise InvalidRequestError(str(exc)) from exc

    # Before every postprocessor and before the operator's overrides, so the
    # only list this can shorten is the one the client sent (Q3). The limit is
    # ``None`` for every policy but Command Code's unless an operator opted a
    # host in, which leaves every other body byte-identical. The built model is
    # what every override lookup keys on, so it is read here too.
    _clamp_client_stop_sequences(
        body,
        chat_stop_sequence_limit(
            policy,
            provider_id=provider_id,
            model=str(body.get("model") or ""),
            overrides=overrides,
        ),
    )

    request_extra = request_data.extra_body
    if isinstance(request_extra, dict) and request_extra:
        if policy.reject_extra_body_message:
            raise InvalidRequestError(policy.reject_extra_body_message)
        if policy.include_extra_body:
            extra_body = deepcopy(request_extra)
            if policy.extra_body_validator is not None:
                try:
                    policy.extra_body_validator(extra_body)
                except ValueError as exc:
                    raise InvalidRequestError(str(exc)) from exc
            body["extra_body"] = extra_body

    if isinstance(chat_envelope, Mapping):
        _apply_chat_envelope_scalars(
            body, chat_envelope, policy=policy, request_data=request_data
        )

    _apply_common_openai_chat_policy(body, policy)
    if suppress_structured_output and "response_format" in body:
        fallback = apply_chat_structured_output_fallback(body)
        if fallback is not None:
            body = fallback

    if assistant_details:
        # Written **here**, in the provider layer, and not in
        # ``build_base_request_body``: ``reasoning_details`` is a dialect field
        # and ``core/`` must not know a provider's dialect (III.5). ``core``
        # resolved the positions; this layer spells the key.
        #
        # After ``_apply_common_openai_chat_policy`` because that is the last
        # step that touches ``messages`` -- and it only strips ``name`` keys, so
        # the indexes are already final; attaching after it makes that true by
        # construction rather than by inspection.
        _attach_reasoning_details(body, assistant_details)

    for postprocess in postprocessors:
        postprocess(body, request_data, reasoning)

    if tool_schema_dialect is not None:
        tools = body.get("tools")
        if isinstance(tools, list) and tools:
            swept, _marker = sweep_chat_tool_schemas(tools, tool_schema_dialect)
            if swept is not tools:
                body["tools"] = swept

    # Last, deliberately: the user's own setting has to win over every
    # provider-specific postprocessor above, and a "force unset" can only
    # remove a key once everything that might set it has run.
    if provider_id:
        table = overrides if overrides is not None else current_model_overrides()
        apply_model_parameter_overrides(
            body,
            provider_id=provider_id,
            model_ref=model_ref_for(provider_id, str(body.get("model") or "")),
            overrides=table,
        )

    _encode_openai_tool_names(
        body,
        OpenAIToolNameCodec.from_request(request_data, catalogue=tool_catalogue),
    )

    logger.debug(
        "{}_REQUEST: conversion done model={} msgs={} tools={}",
        policy.provider_name,
        body.get("model"),
        len(body.get("messages", [])),
        len(body.get("tools", [])),
    )
    return body


#: Stands in for a tool with no ``function`` object while the shared sweep
#: walks the functions: it has no ``parameters``, so the sweep passes it back
#: by identity and the tool beside it is kept exactly as it was.
_NO_FUNCTION: Mapping[str, Any] = {}


def sweep_chat_tool_schemas(
    tools: list[Any], dialect: ToolSchemaDialect
) -> tuple[list[Any], dict[str, str]]:
    """``tools`` without what ``dialect`` refuses, and the ``params.wire`` note.

    A Chat tool is ``{"type": "function", "function": {"name", "parameters",
    ...}}``, one level deeper than a Responses tool, so the ``function``
    objects are handed to the Responses route's own
    :func:`sweep_tool_catalogue` -- the same walker over every nesting level,
    the same copy-on-write, the same ``tool_schema_pruned`` wording -- and a
    tool whose function lost a keyword is re-wrapped as a shallow copy.

    Returns ``tools`` itself, holding the very same objects, and ``{}`` when
    nothing offends, so the serialised bytes and the vendor's cached tools
    prefix cannot have moved.
    """

    functions = [
        tool["function"]
        if isinstance(tool, Mapping) and isinstance(tool.get("function"), Mapping)
        else _NO_FUNCTION
        for tool in tools
    ]
    sweep = sweep_tool_catalogue(functions, dialect)
    if sweep.tools is functions:
        return tools, {}
    swept = [
        tool if new is old else {**tool, "function": new}
        for tool, new, old in zip(tools, sweep.tools, functions, strict=True)
    ]
    return swept, sweep.wire_marker(dialect)


def chat_tool_schema_note(
    request_data: MessagesRequest, dialect: ToolSchemaDialect | None
) -> dict[str, str]:
    """What the declared Chat schema dialect takes out of this request's tools.

    The request record's half of the sweep in
    :func:`build_openai_chat_request_body`, computed from the request the
    same way ``empty_system_messages_note`` is (7.103.2): the stream runner
    records it beside every send of the body, the first and each retry,
    because none of them puts the keyword back. Pure, and the same tools and
    dialect the builder swept, so the note names exactly what left; ``{}``
    -- recording nothing -- for every host without a dialect and every
    request with nothing to remove.
    """

    if dialect is None or not request_data.tools:
        return {}
    converted = AnthropicToOpenAIConverter.convert_tools(request_data.tools)
    _swept, marker = sweep_chat_tool_schemas(converted, dialect)
    return marker


def _encode_openai_tool_names(body: dict[str, Any], codec: OpenAIToolNameCodec) -> None:
    """Encode only canonical OpenAI Chat tool-name locations."""
    if not codec.has_aliases:
        return

    tools = body.get("tools")
    if isinstance(tools, list):
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            function = tool.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if isinstance(name, str):
                function["name"] = codec.encode(name)

    messages = body.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            tool_calls = message.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if not isinstance(function, dict):
                    continue
                name = function.get("name")
                if isinstance(name, str):
                    function["name"] = codec.encode(name)

    tool_choice = body.get("tool_choice")
    if not isinstance(tool_choice, dict):
        return
    function = tool_choice.get("function")
    if not isinstance(function, dict):
        return
    name = function.get("name")
    if not isinstance(name, str):
        return
    encoded = codec.encode(name)
    if encoded == name:
        return
    body["tool_choice"] = {
        **tool_choice,
        "function": {**function, "name": encoded},
    }


def _attach_reasoning_details(
    body: dict[str, Any], assistant_details: Mapping[int, list[dict[str, Any]]]
) -> None:
    """Write each turn's replayed details onto the message that owns them.

    ``assistant_details`` is already keyed by the index into ``body["messages"]``
    -- ``build_base_request_body`` resolved it by object identity after the
    conversion and the image hoist, and shifted it for a leading system message
    -- so this is a straight write, never a search.

    An index that no longer names an assistant message is **skipped** rather
    than forced: a caller whose profile also mutates ``messages`` gets one
    request without a replay instead of a ``reasoning_details`` key on a user
    turn. Nothing in this module does that today, which is why the guard is a
    guard and not a code path.
    """

    messages = body.get("messages")
    if not isinstance(messages, list):
        return
    for index, details in assistant_details.items():
        if not 0 <= index < len(messages):
            continue
        message = messages[index]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        message["reasoning_details"] = list(details)


_CHAT_ENVELOPE_SCALAR_KEYS: tuple[str, ...] = (
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "logprobs",
    "top_logprobs",
    "service_tier",
    "store",
    "prompt_cache_key",
)


def _apply_chat_envelope_scalars(
    body: dict[str, Any],
    chat_envelope: Mapping[str, Any],
    *,
    policy: OpenAIChatRequestPolicy,
    request_data: MessagesRequest,
) -> None:
    """Replay explicit same-protocol Chat Completions fields onto ``body``."""
    for key in _CHAT_ENVELOPE_SCALAR_KEYS:
        if key in policy.unsupported_body_keys or key in body:
            continue
        value = chat_envelope.get(key)
        if value is not None:
            body[key] = deepcopy(value)
    parallel_calls = chat_envelope.get("parallel_tool_calls")
    if (
        isinstance(parallel_calls, bool)
        and "parallel_tool_calls" not in policy.unsupported_body_keys
        and "tools" in body
        and not disables_parallel_tool_use(request_data.tool_choice)
    ):
        body.setdefault("parallel_tool_calls", parallel_calls)


def _apply_common_openai_chat_policy(
    body: dict[str, Any], policy: OpenAIChatRequestPolicy
) -> None:
    if policy.strip_message_names:
        _strip_message_names(body.get("messages"))

    if "response_format" in policy.unsupported_body_keys and isinstance(
        response_format := body.get("response_format"), Mapping
    ):
        instruction = render_response_format_instruction(response_format)
        if instruction:
            inject_chat_system_instruction(body, instruction)

    for key in policy.unsupported_body_keys:
        body.pop(key, None)

    if policy.max_tokens_field == "max_completion_tokens":
        _normalize_max_completion_tokens(body)

    if policy.normalize_n_to_one and body.get("n") is not None:
        body["n"] = 1


def model_accepts_pdf_for_provider(provider_id: str, model_id: str) -> bool:
    """Return whether ``models.dev`` declares PDF input for ``(provider_id, model_id)``."""
    # Deferred: ``providers.runtime`` imports provider packages at startup.
    from my_claude_code.providers.runtime.models_dev import model_accepts_pdf

    return model_accepts_pdf(provider_id, model_id)


def _strip_message_names(messages: Any) -> None:
    if not isinstance(messages, list):
        return
    for message in messages:
        if isinstance(message, dict):
            message.pop("name", None)


def _normalize_max_completion_tokens(body: dict[str, Any]) -> None:
    if "max_completion_tokens" in body:
        body.pop("max_tokens", None)
        return
    if "max_tokens" in body and body["max_tokens"] is not None:
        body["max_completion_tokens"] = body.pop("max_tokens")
