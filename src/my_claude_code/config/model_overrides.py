"""User-set request parameters, per provider and per model.

Since 5.61.0 the proxy invents nothing: every sampling field is unset unless a
client asked for it, because a "sensible" default that cannot be switched off
is an invented limit (WORKING-NOTES 53). That left no way for a user to say
"send ``top_p: 0.95`` to this one model, which pins it" -- the only remaining
lever was editing the code.

This module is that lever. ``~/.mcc/model_overrides.json``::

    {
      "providers": {"nvidia_nim": {"top_p": 0.95}},
      "models": {"nvidia_nim/moonshotai/kimi-k3": {"top_p": 0.95,
                                                   "temperature": null}}
    }

Three states per parameter, and the middle one is the point of the file:

============  =========================================================
key absent    inherit -- provider level, then nothing at all; the body
              is left exactly as the provider built it
value `null`  **force unset** -- remove the key from the body even if a
              provider postprocessor put it there
a value       force that value
============  =========================================================

Precedence is model over provider over untouched, decided per parameter rather
than per level: a ``null`` on the model beats a value on the provider, which is
the only way to say "this provider generally, except here".

**The allow-list is a security boundary, not a convenience.** Whatever lands in
these dicts is written straight into an upstream request body, so only the
parameters named in :data:`ALLOWED_OVERRIDE_PARAMETERS` are honoured and
everything else is dropped with a log line. A typo must not be able to inject
an arbitrary key.

Two families are excluded on purpose:

* **reasoning and thinking fields** belong to the reasoning pipeline, which
  resolves effort and budget against the model's declared capability and its
  answer allowance. A raw override there would silently defeat that whole
  chain, so those fields are not overridable here at all.
* **``max_tokens``** is owned by ``application.output_tokens``, which clamps it
  to the model's published output limit, falls back when nothing published one,
  applies the operator ceiling, and leaves room in the context window. A value
  forced into the body afterwards would skip all four -- and asking a
  16,384-output model for 100k is a guaranteed upstream 400, which is exactly
  what that module exists to prevent.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self

from loguru import logger

from my_claude_code.config.atomic_json import write_json_document_atomically
from my_claude_code.config.constants import (
    PROMPT_CACHE_TTL_MAX_MINUTES,
    PROMPT_CACHE_TTL_MIN_MINUTES,
    SDK_HARNESS_IDS,
)
from my_claude_code.config.harnesses import (
    HarnessProtocol,
    harness_ids,
    harness_spec,
    normalize_inbound_protocol,
)
from my_claude_code.config.marketplace_profiles import profile_name_problem
from my_claude_code.config.paths import model_overrides_path

PROVIDERS_KEY = "providers"
MODELS_KEY = "models"
HARNESS_SURFACES_KEY = "harness_surfaces"
HARNESS_PROTOCOLS_KEY = "harness_protocols"

# Real request fields only. Adding to this list makes a parameter settable;
# nothing else about it has to change.
ALLOWED_OVERRIDE_PARAMETERS: frozenset[str] = frozenset(
    {
        "frequency_penalty",
        "min_p",
        "presence_penalty",
        "repetition_penalty",
        "seed",
        "stop",
        "temperature",
        "top_k",
        "top_p",
    }
)

#: Settable here, and deliberately **not** in
#: :data:`ALLOWED_OVERRIDE_PARAMETERS`: these are operator statements *about*
#: a model, not fields of a request body, and that list is a body-injection
#: boundary rather than a convenience. Anything named here is parsed, stored
#: and handed to the layer that owns it;
#: :func:`apply_model_parameter_overrides` never writes one into a body.
#:
#: ``response_surface`` names which wire endpoint a gateway serves this model
#: on (``chat_completions`` / ``responses`` / ``messages`` / ``unservable``).
#: The vocabulary is checked where the enum lives -- the provider layer -- not
#: here, because this module is a leaf and importing the enum would make it
#: one no longer. An unrecognised value is logged and ignored there, so the
#: resolved surface falls back to the next source rather than to nothing.
#:
#: ``reasoning_preference`` and ``max_output_tokens`` are the operator's own
#: per-model answers to two questions the request pipeline already asks: how
#: hard this model should think, and how many tokens it may emit. They are
#: spelled differently from the body fields of the same subject --
#: ``reasoning``/``reasoning_effort`` and ``max_tokens``, all of which stay in
#: :data:`OWNED_ELSEWHERE_PARAMETERS` -- precisely so that a user who types a
#: body field is still told which layer owns it instead of having a body edit
#: silently reinterpreted as a policy. The value vocabularies are checked in
#: ``application`` for the same reason ``response_surface`` is checked in the
#: provider layer: this module is a leaf and importing the enums would make it
#: one no longer.
#:
#: ``context_length`` (7.87.0) is the operator's statement of a model's context
#: window, a rung above every source the metadata ladder reads. Model rows
#: only: one provider serves models with different windows, so a provider-wide
#: number would be a statement about models nobody looked at. A positive whole
#: number forces that window; ``null`` forces it unknown, so no ladder value is
#: used and every reader sees "unknown"; absent inherits the ladder.
#:
#: ``prompt_cache_ttl`` (7.105.0) is how long the operator wants a host to keep
#: this model's prompt cache, in whole minutes from 1 to 60, on a provider row
#: or a model row -- a request choice like the reasoning word, not a model
#: fact, so a provider-wide value is meaningful. A number forces those
#: minutes, which the provider layer adapts to the lifetimes the host takes
#: (``config/prompt_cache_lifetimes.py``); ``null`` forces "from client" at
#: that level, so MCC sets no lifetime for the model even where a Model Config
#: tier asks for one; absent inherits the next level down. It never reaches a
#: body as itself: the provider writes the host's own lifetime field instead.
#:
#: ``marketplace_profile`` (7.109.0) names the marketplace selection profile
#: (``marketplace_profiles.json``) that decides the price ceiling a
#: marketplace gateway is sent for this model, on a provider row or a model
#: row -- a request choice like the lifetime above. A profile *name*, never
#: the profile: objects are refused here. A name forces that profile;
#: ``null`` forces "the marketplace decides" (no ceiling) at that level;
#: absent inherits. It never reaches a body: the provider sends the ceiling
#: as the marketplace's own request headers, and only for a provider whose
#: profile declares a marketplace.
#:
#: ``preferred_surface`` (8.32.0) names which wire endpoint a multi-door
#: gateway should try **first** (``chat_completions`` / ``responses`` /
#: ``messages`` -- never ``unservable``), on a provider row or a model row,
#: while keeping the rest of the fallback ladder intact. Unlike
#: ``response_surface`` (which pins exclusively to one door), a preference
#: leads the ladder and falls back cleanly inside the same attempt if refused.
#:
#: ``stop_sequence_limit`` (8.85.1) is the opt-in for the Chat Completions
#: ``stop`` clamp on a host other than Command Code, whose profile declares it
#: by default. A positive whole number cut a longer client list to that many
#: entries, in the client's order; the drop is recorded on the request as
#: ``stop_sequences_clamped``. Only the **client's** list is clamped -- a
#: ``stop`` from this same file is applied afterwards and ships untouched.
#: Absent or ``null`` leaves the profile's own value in charge (there is no
#: opt-out: the number is the schema's documented cap).
#:
#: ``split_mixed_tool_turns`` and ``convert_tool_references`` (8.85.2) are the
#: opt-ins for Command Code's two ``/messages`` normalisations on any other
#: host: split a user turn that mixes ``tool_result`` blocks with other blocks
#: into two consecutive user messages, and replace ``tool_reference`` blocks
#: inside a tool result with text. Each is a bool-like word or JSON boolean
#: (``"on"``/``"true"``/``"1"``, ``"off"``/``"false"``/``"0"``); absence
#: leaves the profile's own declaration in charge. Both are recorded on the
#: request (``tool_turns_split`` / ``tool_references_converted``, counts only)
#: and neither ever reaches a body as a field.
NON_BODY_OVERRIDE_PARAMETERS: frozenset[str] = frozenset(
    {
        "response_surface",
        "preferred_surface",
        "reasoning_preference",
        "max_output_tokens",
        "context_length",
        "prompt_cache_ttl",
        "marketplace_profile",
        "stop_sequence_limit",
        "split_mixed_tool_turns",
        "convert_tool_references",
    }
)

RESPONSE_SURFACE_OVERRIDE = "response_surface"
PREFERRED_SURFACE_OVERRIDE = "preferred_surface"
REASONING_PREFERENCE_OVERRIDE = "reasoning_preference"
MAX_OUTPUT_TOKENS_OVERRIDE = "max_output_tokens"
CONTEXT_LENGTH_OVERRIDE = "context_length"
PROMPT_CACHE_TTL_OVERRIDE = "prompt_cache_ttl"
MARKETPLACE_PROFILE_OVERRIDE = "marketplace_profile"
STOP_SEQUENCE_LIMIT_OVERRIDE = "stop_sequence_limit"
SPLIT_MIXED_TOOL_TURNS_OVERRIDE = "split_mixed_tool_turns"
CONVERT_TOOL_REFERENCES_OVERRIDE = "convert_tool_references"

#: Valid wire surface spellings for ``preferred_surface`` (never ``unservable``).
PREFERRED_SURFACE_VALUES: tuple[str, ...] = (
    "chat_completions",
    "responses",
    "messages",
)

#: The two non-body keys the Models page editor may write. A strict subset of
#: :data:`NON_BODY_OVERRIDE_PARAMETERS`: ``response_surface`` is written by the
#: surface machinery and its editor is not part of the parameter grid, so
#: widening the grid to the whole non-body set would newly expose it.
PREFERENCE_OVERRIDE_PARAMETERS: frozenset[str] = frozenset(
    {REASONING_PREFERENCE_OVERRIDE, MAX_OUTPUT_TOKENS_OVERRIDE}
)

# Named rather than merely absent, so a user who sets one is told why it did
# nothing instead of watching it be ignored alongside their typos.
OWNED_ELSEWHERE_PARAMETERS: dict[str, str] = {
    "include_reasoning": "the reasoning pipeline owns thinking parameters",
    "max_completion_tokens": "application.output_tokens owns the output budget",
    "max_tokens": "application.output_tokens owns the output budget",
    "reasoning": "the reasoning pipeline owns thinking parameters",
    "reasoning_content": "the reasoning pipeline owns thinking parameters",
    "reasoning_effort": "the reasoning pipeline owns thinking parameters",
    "thinking": "the reasoning pipeline owns thinking parameters",
}

# A JSON object is the one shape rejected: every allowed parameter is a scalar
# or, for ``stop``, a list of strings, and an object here would mean the user is
# describing something this file does not model.
_ALLOWED_VALUE_TYPES = (bool, int, float, str, list)

#: The text spellings a bool-like non-body flag accepts (8.85.2). A JSON
#: boolean, and the integers 0 and 1, are accepted as themselves.
_FLAG_TRUE_WORDS: frozenset[str] = frozenset({"1", "true", "on"})
_FLAG_FALSE_WORDS: frozenset[str] = frozenset({"0", "false", "off"})


@dataclass(frozen=True, slots=True)
class StatedContextLength:
    """The operator's context window for one model: a number, or ``None``.

    ``None`` is the force-unset state -- the window is unknown on every
    surface, whatever the ladder below would have said. "Nothing stated" is
    not this object at all; :meth:`ModelParameterOverrides.context_length`
    returns ``None`` for it.
    """

    value: int | None


def context_length_problem(value: object) -> str | None:
    """Why ``value`` cannot be a forced context window, or ``None`` if it can.

    ``bool`` is refused explicitly because it is an ``int`` in Python and
    ``True`` would otherwise read as a one-token window.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        return "must be a whole number of tokens"
    if value <= 0:
        return "must be greater than zero"
    return None


@dataclass(frozen=True, slots=True)
class StatedPromptCacheTtl:
    """One override row's prompt-cache lifetime: minutes, or ``None``.

    ``None`` is the force-unset state -- "from client" at this row: MCC sets
    no lifetime, whatever the levels below it would have asked for. "Nothing
    stated" is not this object at all;
    :meth:`ModelParameterOverrides.prompt_cache_ttl_rows` returns ``None``
    for it.
    """

    minutes: int | None


def prompt_cache_ttl_problem(value: object) -> str | None:
    """Why ``value`` cannot be a forced prompt-cache lifetime, or ``None``.

    Whole minutes from 1 to 60, the range Model Config offers. ``bool`` is
    refused explicitly because it is an ``int`` in Python and ``True`` would
    otherwise read as one minute; a fraction or a string is refused rather
    than rounded, exactly as an unknown setting value is.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        return (
            f"must be whole minutes from {PROMPT_CACHE_TTL_MIN_MINUTES} to "
            f"{PROMPT_CACHE_TTL_MAX_MINUTES}"
        )
    if not PROMPT_CACHE_TTL_MIN_MINUTES <= value <= PROMPT_CACHE_TTL_MAX_MINUTES:
        return (
            f"must be from {PROMPT_CACHE_TTL_MIN_MINUTES} to "
            f"{PROMPT_CACHE_TTL_MAX_MINUTES} minutes"
        )
    return None


@dataclass(frozen=True, slots=True)
class StatedMarketplaceProfile:
    """One override row's marketplace profile: a name, or ``None``.

    ``None`` is the force-unset state -- "the marketplace decides" at this
    row: no ceiling is sent, whatever the level below names. "Nothing stated"
    is not this object at all;
    :meth:`ModelParameterOverrides.marketplace_profile_rows` returns ``None``
    for it.
    """

    name: str | None


def marketplace_profile_problem(value: object) -> str | None:
    """Why ``value`` cannot name a marketplace profile, or ``None`` if it can.

    Only the name's shape is checked here; whether a profile of that name
    exists is the store's question, asked where a row is saved and again on
    every request (a row naming a deleted profile refuses the request).
    """

    return profile_name_problem(value)


def preferred_surface_problem(value: object) -> str | None:
    """Why ``value`` cannot be a ``preferred_surface``, or ``None`` if it can.

    ``unservable`` is deliberately refused here: an operator preference can
    only name a speakable wire endpoint (``chat_completions``, ``responses``,
    or ``messages``).
    """

    if not isinstance(value, str):
        return "must be a wire surface name"
    word = value.strip()
    if not word:
        return "must not be empty"
    if word not in PREFERRED_SURFACE_VALUES:
        return f"must be one of: {', '.join(PREFERRED_SURFACE_VALUES)}"
    return None


def normalize_override_key(raw: str) -> str:
    """Fold one provider id or model ref into its lookup form."""

    return raw.strip().casefold()


def model_ref_for(provider_id: str, model: str) -> str:
    """Build the ``provider/model`` ref an override's ``models`` key names.

    Providers hand over the upstream model id, which for a gateway is already
    slash-separated (``moonshotai/kimi-k3``). The guard against re-prefixing an
    id that already carries its provider is defensive: a caller that passed a
    full ref would otherwise produce ``nvidia_nim/nvidia_nim/...`` and match
    nothing, which is the hardest kind of override bug to see.
    """

    model = (model or "").strip()
    provider_id = (provider_id or "").strip()
    if not provider_id:
        return model
    if not model:
        return provider_id
    prefix = f"{normalize_override_key(provider_id)}/"
    if normalize_override_key(model).startswith(prefix):
        return model
    return f"{provider_id}/{model}"


@dataclass(frozen=True, slots=True)
class ModelParameterOverrides:
    """Resolved override table, keyed by folded provider id and model ref."""

    providers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    models: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    harness_surfaces: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    harness_protocols: Mapping[str, str] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        """Whether this table can change any request at all."""

        return (
            not self.providers
            and not self.models
            and not self.harness_surfaces
            and not self.harness_protocols
        )

    @classmethod
    def from_document(cls, document: object) -> Self:
        """Build a table from a parsed JSON document, ignoring what it cannot use."""

        if not isinstance(document, Mapping):
            logger.warning(
                "MODEL OVERRIDES: top-level JSON value is not an object; ignoring it"
            )
            return cls()
        return cls(
            providers=_parse_section(document.get(PROVIDERS_KEY), PROVIDERS_KEY),
            models=_parse_section(document.get(MODELS_KEY), MODELS_KEY),
            harness_surfaces=_parse_harness_surfaces(
                document.get(HARNESS_SURFACES_KEY)
            ),
            harness_protocols=_parse_harness_protocols(
                document.get(HARNESS_PROTOCOLS_KEY)
            ),
        )

    def resolve(self, provider_id: str, model_ref: str) -> dict[str, Any]:
        """Return the parameters to force for one model, merged per parameter.

        A ``None`` value in the result means "force unset". An absent key means
        nothing was said, which is not the same thing.
        """

        resolved = dict(self.providers.get(normalize_override_key(provider_id), {}))
        resolved.update(self.models.get(normalize_override_key(model_ref), {}))
        return resolved

    def non_body_override(
        self, name: str, provider_id: str, model_ref: str
    ) -> str | None:
        """Return one :data:`NON_BODY_OVERRIDE_PARAMETERS` value, or ``None``.

        Same per-parameter merge as :meth:`resolve` -- a model row beats the
        provider row -- and the same meaning for absence: nobody said anything,
        which is not the same as saying "the default". A ``null`` written to
        force the key off resolves to ``None`` too, which is exactly right
        here: the operator has stopped stating an opinion and the next source
        down answers instead.
        """

        if name not in NON_BODY_OVERRIDE_PARAMETERS:
            return None
        value = self.resolve(provider_id, model_ref).get(name)
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()

    def reasoning_preference(self, provider_id: str, model_ref: str) -> str | None:
        """Return the operator's per-model reasoning word, or ``None``.

        Same per-parameter merge as :meth:`resolve`, so a model row beats the
        provider row for this key alone. ``None`` is returned for all three
        ways of saying "nothing here": the key is absent, the key is ``null``
        (the operator stopped stating an opinion at this level), or the word
        is ``inherit``, which is the same statement spelled out. The caller
        then falls back to the route's own answer, which is what "inherit"
        has always meant.

        The word itself is NOT parsed here: ``ReasoningPreference`` lives in
        ``config.reasoning`` and this module deliberately imports nothing that
        could make it more than a leaf. An unknown word is rejected where it
        is turned into a policy, exactly as ``response_surface`` is.
        """

        value = self.resolve(provider_id, model_ref).get(REASONING_PREFERENCE_OVERRIDE)
        if not isinstance(value, str):
            return None
        word = value.strip().casefold()
        if not word or word == "inherit":
            return None
        return word

    def max_output_tokens(self, provider_id: str, model_ref: str) -> int | None:
        """Return the operator's per-model output cap, or ``None``.

        A cap, never a request: the caller lowers the model's published limit
        with it. ``bool`` is rejected explicitly because it is an ``int`` in
        Python and ``True`` would otherwise become a one-token allowance.
        Anything else unusable is logged once and ignored, which leaves the
        published limit in charge rather than inventing a number.
        """

        value = self.resolve(provider_id, model_ref).get(MAX_OUTPUT_TOKENS_OVERRIDE)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            logger.warning(
                "MODEL OVERRIDES: '{}' for {} is not a whole number of tokens; "
                "ignoring it",
                MAX_OUTPUT_TOKENS_OVERRIDE,
                model_ref,
            )
            return None
        if value <= 0:
            logger.warning(
                "MODEL OVERRIDES: '{}' for {} must be greater than zero; ignoring it",
                MAX_OUTPUT_TOKENS_OVERRIDE,
                model_ref,
            )
            return None
        return value

    def stop_sequence_limit(self, provider_id: str, model_ref: str) -> int | None:
        """Return the operator's per-model Chat ``stop`` cap, or ``None``.

        The opt-in for the Chat Completions clamp on a host whose profile does
        not declare one (every host but Command Code). ``None`` -- nobody
        stated one, or the value is unusable -- leaves the profile's own value
        in charge rather than inventing a number. ``bool`` is rejected
        explicitly because it is an ``int`` in Python and ``True`` would
        otherwise read as a one-entry cap.
        """

        value = self.resolve(provider_id, model_ref).get(STOP_SEQUENCE_LIMIT_OVERRIDE)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            logger.warning(
                "MODEL OVERRIDES: '{}' for {} is not a whole number of stop "
                "sequences; ignoring it",
                STOP_SEQUENCE_LIMIT_OVERRIDE,
                model_ref,
            )
            return None
        if value <= 0:
            logger.warning(
                "MODEL OVERRIDES: '{}' for {} must be greater than zero; ignoring it",
                STOP_SEQUENCE_LIMIT_OVERRIDE,
                model_ref,
            )
            return None
        return value

    def split_mixed_tool_turns(self, provider_id: str, model_ref: str) -> bool | None:
        """Return the operator's per-model mixed-turn split choice, or ``None``.

        The opt-in for Command Code's ``/messages`` turn split on a host whose
        profile does not declare it. ``None`` -- nobody stated one, or the
        value is unusable -- leaves the profile's own declaration in charge.
        """

        return self._bool_override(
            SPLIT_MIXED_TOOL_TURNS_OVERRIDE, provider_id, model_ref
        )

    def convert_tool_references(self, provider_id: str, model_ref: str) -> bool | None:
        """Return the operator's per-model ``tool_reference`` conversion choice.

        The opt-in for Command Code's ``/messages`` reference conversion on a
        host whose profile does not declare it. ``None`` -- nobody stated one,
        or the value is unusable -- leaves the profile's own declaration in
        charge.
        """

        return self._bool_override(
            CONVERT_TOOL_REFERENCES_OVERRIDE, provider_id, model_ref
        )

    def _bool_override(
        self, name: str, provider_id: str, model_ref: str
    ) -> bool | None:
        """Read one bool-like non-body flag, rejecting what is not one.

        A JSON boolean is taken as itself; the text spellings a hand-written
        file tends to use are ``on``/``true``/``1`` and ``off``/``false``/``0``
        (case-insensitive). Anything else is logged once and ignored, which
        leaves the profile's declaration in charge rather than inventing an
        answer. ``bool`` is checked before ``int`` because it is one in Python
        and ``True`` must not read as the number 1 under a different rule.
        """

        value = self.resolve(provider_id, model_ref).get(name)
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            if value in (0, 1):
                return bool(value)
        elif isinstance(value, str):
            word = value.strip().casefold()
            if word in _FLAG_TRUE_WORDS:
                return True
            if word in _FLAG_FALSE_WORDS:
                return False
        logger.warning(
            "MODEL OVERRIDES: '{}' for {} is not a boolean ('on'/'true'/'1' or "
            "'off'/'false'/'0'); ignoring it",
            name,
            model_ref,
        )
        return None

    def context_length(self, model_ref: str) -> StatedContextLength | None:
        """Return the operator's context window for one model, or ``None``.

        ``None`` means the model row says nothing, so the ladder answers.
        A :class:`StatedContextLength` whose ``value`` is ``None`` means the
        row says ``null``: the window is unknown, and no source below is
        consulted. Model rows only, and an unusable value never got past the
        parser (:func:`_parse_parameters`).
        """

        row = self.models.get(normalize_override_key(model_ref), {})
        if CONTEXT_LENGTH_OVERRIDE not in row:
            return None
        return StatedContextLength(row[CONTEXT_LENGTH_OVERRIDE])

    def prompt_cache_ttl_rows(
        self, provider_id: str, model_ref: str
    ) -> tuple[StatedPromptCacheTtl | None, StatedPromptCacheTtl | None]:
        """The model row's and the provider row's prompt-cache lifetime.

        Kept apart rather than merged as :meth:`resolve` merges, because the
        request records which row decided (``model_override`` or
        ``provider_override``) and the Models page draws each. ``None`` at a
        level means that row says nothing; a :class:`StatedPromptCacheTtl`
        whose ``minutes`` is ``None`` means the row says ``null`` -- "from
        client" there. An unusable value never got past the parser.
        """

        def stated(row: Mapping[str, Any]) -> StatedPromptCacheTtl | None:
            if PROMPT_CACHE_TTL_OVERRIDE not in row:
                return None
            return StatedPromptCacheTtl(row[PROMPT_CACHE_TTL_OVERRIDE])

        return (
            stated(self.models.get(normalize_override_key(model_ref), {})),
            stated(self.providers.get(normalize_override_key(provider_id), {})),
        )

    def preferred_surface_detail(
        self, provider_id: str, model_ref: str
    ) -> tuple[str | None, str, str | None, str | None]:
        """Return ``(effective, scope, model_value, provider_value)`` for ``preferred_surface``.

        ``scope`` is ``"model"``, ``"provider"``, or ``""`` when unset or forced
        unset (``null``) at the model row.
        """

        provider_row = self.providers.get(normalize_override_key(provider_id), {})
        model_row = self.models.get(normalize_override_key(model_ref), {})
        raw_provider = provider_row.get(PREFERRED_SURFACE_OVERRIDE)
        provider_val = (
            raw_provider.strip()
            if isinstance(raw_provider, str) and raw_provider.strip()
            else None
        )
        if PREFERRED_SURFACE_OVERRIDE in model_row:
            raw_model = model_row[PREFERRED_SURFACE_OVERRIDE]
            if raw_model is None:
                return (None, "", None, provider_val)
            if isinstance(raw_model, str) and raw_model.strip():
                model_val = raw_model.strip()
                return (model_val, "model", model_val, provider_val)
        if provider_val is not None:
            return (provider_val, "provider", None, provider_val)
        return (None, "", None, None)

    def marketplace_profile_rows(
        self, provider_id: str, model_ref: str
    ) -> tuple[StatedMarketplaceProfile | None, StatedMarketplaceProfile | None]:
        """The model row's and the provider row's marketplace profile (7.109.0).

        Kept apart for the reason :meth:`prompt_cache_ttl_rows` is: the
        request records which row decided, and the Models page draws each.
        ``None`` at a level means that row says nothing; a
        :class:`StatedMarketplaceProfile` whose ``name`` is ``None`` means the
        row says ``null`` -- "the marketplace decides" there.
        """

        def stated(row: Mapping[str, Any]) -> StatedMarketplaceProfile | None:
            if MARKETPLACE_PROFILE_OVERRIDE not in row:
                return None
            return StatedMarketplaceProfile(row[MARKETPLACE_PROFILE_OVERRIDE])

        return (
            stated(self.models.get(normalize_override_key(model_ref), {})),
            stated(self.providers.get(normalize_override_key(provider_id), {})),
        )

    def harness_surfaces_for(self, harness_id: str | None) -> Mapping[str, str]:
        """Return ``{provider_id: surface}`` preferences for one coding agent."""

        if not harness_id:
            return {}
        return self.harness_surfaces.get(normalize_override_key(harness_id), {})

    def harness_surface(self, harness_id: str | None, provider_id: str) -> str | None:
        """Return the preferred wire surface for ``(harness_id, provider_id)``, or ``None``."""

        if not harness_id or not provider_id:
            return None
        return self.harness_surfaces_for(harness_id).get(
            normalize_override_key(provider_id)
        )

    def harness_protocol(self, harness_id: str | None) -> HarnessProtocol | None:
        """Return the persisted inbound MCC protocol override for ``harness_id``, or ``None``."""

        if not harness_id:
            return None
        raw = self.harness_protocols.get(normalize_override_key(harness_id))
        if not raw:
            return None
        try:
            return normalize_inbound_protocol(raw)
        except ValueError:
            return None

    def as_document(self) -> dict[str, dict[str, Any]]:
        """Render back to the on-disk shape."""

        document: dict[str, dict[str, Any]] = {
            PROVIDERS_KEY: {key: dict(value) for key, value in self.providers.items()},
            MODELS_KEY: {key: dict(value) for key, value in self.models.items()},
        }
        if self.harness_surfaces:
            document[HARNESS_SURFACES_KEY] = {
                key: dict(value) for key, value in self.harness_surfaces.items()
            }
        if self.harness_protocols:
            document[HARNESS_PROTOCOLS_KEY] = dict(self.harness_protocols)
        return document


EMPTY_MODEL_OVERRIDES = ModelParameterOverrides()


def with_harness_protocol_row(
    overrides: ModelParameterOverrides,
    *,
    harness: str,
    protocol: HarnessProtocol | str | None,
) -> ModelParameterOverrides:
    """Return a copy of ``overrides`` with one harness's inbound protocol set or cleared."""

    folded_harness = normalize_override_key(harness)
    table = dict(overrides.harness_protocols)
    if isinstance(protocol, HarnessProtocol):
        parsed: HarnessProtocol | None = protocol
    else:
        parsed = normalize_inbound_protocol(protocol)
    if parsed is None:
        table.pop(folded_harness, None)
    else:
        table[folded_harness] = str(parsed)
    return replace(overrides, harness_protocols=table)


def _parse_harness_protocols(section: object) -> dict[str, str]:
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        logger.warning(
            "MODEL OVERRIDES: '{}' is not an object; ignoring it",
            HARNESS_PROTOCOLS_KEY,
        )
        return {}
    known = {normalize_override_key(item) for item in harness_ids()}
    parsed: dict[str, str] = {}
    for raw_harness, raw_protocol in section.items():
        harness_id = normalize_override_key(str(raw_harness))
        if not harness_id:
            continue
        if harness_id not in known:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' is not a known launchable coding agent; ignoring it",
                HARNESS_PROTOCOLS_KEY,
                harness_id,
            )
            continue
        if not isinstance(raw_protocol, str):
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' must be a protocol name string; ignoring it",
                HARNESS_PROTOCOLS_KEY,
                harness_id,
            )
            continue
        try:
            resolved = normalize_inbound_protocol(raw_protocol)
        except ValueError:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' has unknown inbound protocol {!r}; ignoring it",
                HARNESS_PROTOCOLS_KEY,
                harness_id,
                raw_protocol,
            )
            continue
        if resolved is None:
            continue
        spec = harness_spec(harness_id)
        if not spec.available or len(spec.switchable_protocols) < 2:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' does not support switching inbound protocol; ignoring it",
                HARNESS_PROTOCOLS_KEY,
                harness_id,
            )
            continue
        if resolved not in spec.switchable_protocols:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' does not support inbound protocol '{}'; ignoring it",
                HARNESS_PROTOCOLS_KEY,
                harness_id,
                resolved,
            )
            continue
        parsed[harness_id] = str(resolved)
    return parsed


def with_harness_surface_row(
    overrides: ModelParameterOverrides,
    *,
    harness: str,
    provider_id: str,
    surface: str | None,
) -> ModelParameterOverrides:
    """Return a copy of ``overrides`` with one ``(harness, provider)`` surface set or cleared."""

    folded_harness = normalize_override_key(harness)
    folded_provider = normalize_override_key(provider_id)
    table = {key: dict(row) for key, row in overrides.harness_surfaces.items()}
    row = dict(table.get(folded_harness, {}))
    cleaned = surface.strip() if isinstance(surface, str) else ""
    if cleaned:
        row[folded_provider] = cleaned
    else:
        row.pop(folded_provider, None)
    if row:
        table[folded_harness] = row
    else:
        table.pop(folded_harness, None)
    return replace(overrides, harness_surfaces=table)


def _parse_harness_surfaces(section: object) -> dict[str, dict[str, str]]:
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        logger.warning(
            "MODEL OVERRIDES: '{}' is not an object; ignoring it",
            HARNESS_SURFACES_KEY,
        )
        return {}
    known = {
        normalize_override_key(item) for item in (*harness_ids(), *SDK_HARNESS_IDS)
    }
    parsed: dict[str, dict[str, str]] = {}
    for raw_harness, raw_providers in section.items():
        harness_id = normalize_override_key(str(raw_harness))
        if not harness_id:
            continue
        if harness_id not in known:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' is not a known coding agent; ignoring it",
                HARNESS_SURFACES_KEY,
                harness_id,
            )
            continue
        if not isinstance(raw_providers, Mapping):
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' is not an object; ignoring it",
                HARNESS_SURFACES_KEY,
                harness_id,
            )
            continue
        providers_map: dict[str, str] = {}
        for raw_provider, raw_surface in raw_providers.items():
            provider_id = normalize_override_key(str(raw_provider))
            if not provider_id:
                continue
            problem = preferred_surface_problem(raw_surface)
            if problem is not None:
                logger.warning(
                    "MODEL OVERRIDES: '{}.{}.{}' {}; ignoring it",
                    HARNESS_SURFACES_KEY,
                    harness_id,
                    provider_id,
                    problem,
                )
                continue
            providers_map[provider_id] = str(raw_surface).strip()
        if providers_map:
            parsed[harness_id] = providers_map
    return parsed


def _parse_section(section: object, section_name: str) -> dict[str, dict[str, Any]]:
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        logger.warning(
            "MODEL OVERRIDES: '{}' is not an object; ignoring it", section_name
        )
        return {}
    parsed: dict[str, dict[str, Any]] = {}
    for raw_key, raw_value in section.items():
        key = normalize_override_key(str(raw_key))
        if not key:
            continue
        if not isinstance(raw_value, Mapping):
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' is not an object; ignoring it",
                section_name,
                key,
            )
            continue
        parameters = _parse_parameters(
            raw_value, f"{section_name}.{key}", model_row=section_name == MODELS_KEY
        )
        if parameters:
            parsed[key] = parameters
    return parsed


def _parse_parameters(
    raw: Mapping[Any, Any], where: str, *, model_row: bool = True
) -> dict[str, Any]:
    parameters: dict[str, Any] = {}
    for raw_name, value in raw.items():
        name = str(raw_name).strip()
        if name in OWNED_ELSEWHERE_PARAMETERS:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' is not overridable here -- {}",
                where,
                name,
                OWNED_ELSEWHERE_PARAMETERS[name],
            )
            continue
        if name not in ALLOWED_OVERRIDE_PARAMETERS | NON_BODY_OVERRIDE_PARAMETERS:
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' is not a known request parameter; ignoring it",
                where,
                name,
            )
            continue
        if value is not None and not isinstance(value, _ALLOWED_VALUE_TYPES):
            logger.warning(
                "MODEL OVERRIDES: '{}.{}' has an unsupported value type {}; ignoring it",
                where,
                name,
                type(value).__name__,
            )
            continue
        if name == CONTEXT_LENGTH_OVERRIDE:
            problem: str | None = None
            if not model_row:
                problem = "is set per model, not per provider"
            elif value is not None:
                # ``null`` is the force-unknown state and always well-formed.
                problem = context_length_problem(value)
            if problem is not None:
                logger.warning(
                    "MODEL OVERRIDES: '{}.{}' {}; ignoring it", where, name, problem
                )
                continue
        if name == PROMPT_CACHE_TTL_OVERRIDE and value is not None:
            # ``null`` is the force-"from client" state and always well-formed;
            # a provider row is as valid as a model row.
            lifetime_problem = prompt_cache_ttl_problem(value)
            if lifetime_problem is not None:
                logger.warning(
                    "MODEL OVERRIDES: '{}.{}' {}; ignoring it",
                    where,
                    name,
                    lifetime_problem,
                )
                continue
        if name == MARKETPLACE_PROFILE_OVERRIDE and value is not None:
            # ``null`` is the force-"marketplace decides" state and always
            # well-formed; a provider row is as valid as a model row.
            profile_problem = marketplace_profile_problem(value)
            if profile_problem is not None:
                logger.warning(
                    "MODEL OVERRIDES: '{}.{}' {}; ignoring it",
                    where,
                    name,
                    profile_problem,
                )
                continue
        if name == PREFERRED_SURFACE_OVERRIDE and value is not None:
            # ``null`` is the force-"Follow the client" state and always
            # well-formed; a provider row is as valid as a model row.
            surface_problem = preferred_surface_problem(value)
            if surface_problem is not None:
                logger.warning(
                    "MODEL OVERRIDES: '{}.{}' {}; ignoring it",
                    where,
                    name,
                    surface_problem,
                )
                continue
        parameters[name] = value
    return parameters


def load_model_overrides(path: Path | None = None) -> ModelParameterOverrides:
    """Read the override file, treating every failure as "no overrides".

    A malformed file must never stop the proxy from starting or from serving a
    request: the worst honest outcome is that the user's overrides do not apply
    and a log line says so.
    """

    resolved_path = path if path is not None else model_overrides_path()
    try:
        raw = resolved_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return EMPTY_MODEL_OVERRIDES
    except OSError as exc:
        logger.warning("MODEL OVERRIDES: cannot read {}: {}", resolved_path, exc)
        return EMPTY_MODEL_OVERRIDES

    if not raw.strip():
        return EMPTY_MODEL_OVERRIDES

    try:
        document = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("MODEL OVERRIDES: cannot parse {}: {}", resolved_path, exc)
        return EMPTY_MODEL_OVERRIDES

    return ModelParameterOverrides.from_document(document)


def save_model_overrides(
    overrides: ModelParameterOverrides, path: Path | None = None
) -> None:
    """Write the override file atomically and drop the cache."""

    resolved_path = path if path is not None else model_overrides_path()
    write_json_document_atomically(resolved_path, overrides.as_document())
    reset_model_overrides_cache()


# (path, mtime_ns, size) -> parsed table. Overrides are read on the request
# path, so re-parsing a JSON file per request would be a real cost; keying the
# cache on the file's own stat means an edit is picked up without a restart.
_CACHE_SIGNATURE: tuple[str, int, int] | None = None
_CACHED_OVERRIDES: ModelParameterOverrides = EMPTY_MODEL_OVERRIDES


def reset_model_overrides_cache() -> None:
    """Forget the cached table, so the next read goes back to disk."""

    global _CACHE_SIGNATURE, _CACHED_OVERRIDES
    _CACHE_SIGNATURE = None
    _CACHED_OVERRIDES = EMPTY_MODEL_OVERRIDES


def current_model_overrides(path: Path | None = None) -> ModelParameterOverrides:
    """Return the override table, re-reading only when the file has changed."""

    global _CACHE_SIGNATURE, _CACHED_OVERRIDES
    resolved_path = path if path is not None else model_overrides_path()
    try:
        stat = resolved_path.stat()
    except OSError:
        reset_model_overrides_cache()
        return EMPTY_MODEL_OVERRIDES

    signature = (str(resolved_path), stat.st_mtime_ns, stat.st_size)
    if signature != _CACHE_SIGNATURE:
        _CACHED_OVERRIDES = load_model_overrides(resolved_path)
        _CACHE_SIGNATURE = signature
    return _CACHED_OVERRIDES


def apply_model_parameter_overrides(
    body: dict[str, Any],
    *,
    provider_id: str,
    model_ref: str,
    overrides: ModelParameterOverrides,
) -> dict[str, Any]:
    """Force this model's overrides onto an already-built request body.

    Returns what was applied, so the caller can log it and a future admin page
    or request-log row can surface it. An empty return means the body was not
    touched at all -- which is the case for every request until somebody writes
    the file.
    """

    if overrides.is_empty or not provider_id:
        return {}
    applied: dict[str, Any] = {}
    for name, value in overrides.resolve(provider_id, model_ref).items():
        # The boundary, enforced rather than merely documented: a key that is
        # an operator statement about a model never becomes a field of the
        # body sent to the host.
        if name in NON_BODY_OVERRIDE_PARAMETERS:
            continue
        if value is None:
            # Only a key that was actually there counts as applied: forcing off
            # something nobody set changed nothing and should not read as an
            # override having fired.
            if name in body:
                del body[name]
                applied[name] = None
            continue
        body[name] = value
        applied[name] = value
    if applied:
        logger.debug(
            "MODEL OVERRIDES: applied {} to '{}'",
            dict(sorted(applied.items())),
            model_ref,
        )
    return applied
