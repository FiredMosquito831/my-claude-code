"""What a provider's own ``/models`` row says a model is, kept on the record (7.79.0).

One generic reader, ``declared_from_row``, runs inside every listing parser and
keeps three statements as the provider published them: the modality pair, the
model-type word and the endpoint words. The rows below are trimmed from the
real keyless listings of 2026-10-08 (OpenRouter, Nous Portal, Kilo, Novita,
Vercel, Command Code, NVIDIA NIM, OpenCode Go, HyperCharm, Cline); only keys a
parser reads were kept.

What these hold: each provider's own shape is read by the same table, a row
that says nothing yields ``None``, a malformed optional field is "not stated"
and never a failed sweep, and nothing any parser produced before this reader
existed changes. Since 7.83.0 the same reader also keeps the row's own numbers
and flags (``tests/providers/test_model_listing_provider_numbers.py``); where a
row below states one, the expected declaration here names it too.
"""

from dataclasses import replace
from typing import Any

import pytest
from openai.types import Model

from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ProviderModelDeclaration,
    ProviderModelInfo,
)
from my_claude_code.providers.anthropic.models import extract_anthropic_model_infos
from my_claude_code.providers.commandcode.models import extract_commandcode_model_infos
from my_claude_code.providers.model_listing import (
    declared_from_row,
    extract_openai_model_infos,
    extract_openrouter_tool_model_infos,
    extract_tool_capable_model_infos,
)

OPENROUTER_ROW: dict[str, Any] = {
    "id": "stepfun/step-5-preview",
    "architecture": {
        "modality": "text+image+video->text",
        "input_modalities": ["text", "image", "video"],
        "output_modalities": ["text"],
        "tokenizer": "Other",
        "instruct_type": None,
    },
    "supported_parameters": ["reasoning", "tools"],
}
#: Nous Portal publishes an empty ``architecture`` for models it has not described.
NOUS_UNDESCRIBED_ROW: dict[str, Any] = {
    "id": "anthropic/claude-sonnet-5",
    "architecture": {},
    "supported_parameters": ["tools"],
}
KILO_ROW: dict[str, Any] = {
    "id": "kilo-auto/efficient",
    "architecture": {
        "input_modalities": ["text", "image"],
        "output_modalities": ["text"],
        "tokenizer": "Other",
    },
    "supported_parameters": ["tools"],
}
NOVITA_ROWS: list[dict[str, Any]] = [
    {
        "id": "zai-org/glm-5.3-flash",
        "model_type": "chat",
        "input_modalities": ["text", "image", "video"],
        "output_modalities": ["text"],
        "endpoints": ["chat/completions", "anthropic", "responses"],
    },
    # Novita declares it chat and every kind; that stays as Novita says it.
    {
        "id": "ming-image-0.1-design",
        "model_type": "chat",
        "input_modalities": ["text", "image", "video", "audio"],
        "output_modalities": ["text", "image", "video", "audio"],
        "endpoints": None,
    },
]
VERCEL_ROWS: list[dict[str, Any]] = [
    {
        "id": "alibaba/qwen-3-14b",
        "type": "language",
        "modalities": {"input": ["text"], "output": ["text"]},
    },
    {
        "id": "bfl/flux-2-flex",
        "type": "image",
        "modalities": {"input": ["text"], "output": ["image"]},
    },
    {
        "id": "alibaba/qwen3-embedding-0.6b",
        "type": "embedding",
        "modalities": {"input": ["text"], "output": ["text"]},
    },
    {
        "id": "fish-audio/transcribe-1",
        "type": "transcription",
        "modalities": {"input": ["audio"], "output": ["text"]},
    },
]
COMMANDCODE_ROWS: list[dict[str, Any]] = [
    {
        "id": "claude-sonnet-5-5",
        "object": "model",
        "created": 1791464961,
        "owned_by": "command-code",
        "name": "Claude Sonnet 5.5",
        "context_length": 1000000,
        "supported_endpoints": ["/messages"],
    },
    {
        "id": "gpt-6-astra",
        "object": "model",
        "created": 1791464961,
        "owned_by": "command-code",
        "name": "GPT-6 Astra",
        "context_length": 1050000,
        "supported_endpoints": ["/chat/completions", "/responses"],
    },
    {
        "id": "deepseek/deepseek-v4-flash-fast",
        "object": "model",
        "created": 1791464961,
        "owned_by": "command-code",
        "name": "DeepSeek V4 Flash Fast",
        "context_length": 1000000,
        "supported_endpoints": ["/chat/completions"],
    },
]
#: Rows of lists that publish none of the three kind statements -- and nothing
#: else the reader keeps.
SILENT_ROWS: list[dict[str, Any]] = [
    {
        "id": "01-ai/yi-large",
        "object": "model",
        "created": 735790403,
        "owned_by": "01-ai",
    },
    {
        "id": "minimax-m3",
        "object": "model",
        "created": 1791464958,
        "owned_by": "opencode",
    },
    {
        "id": "cline-pass/deepseek-v4.1-flash",
        "name": "cline-pass/deepseek-v4.1-flash",
        "description": "Smarter and more efficient, with 1M context window",
        "tags": [],
    },
]
#: HyperCharm states no kind word, but its own limits (7.83.0 keeps those).
HYPERCHARM_ROW: dict[str, Any] = {
    "id": "deepseek-v4.1-flash",
    "object": "model",
    "created": 0,
    "owned_by": "hyper",
    "display_name": "DeepSeek V4.1 Flash",
    "context_window": 1048576,
    "max_output_tokens": 262144,
    "capabilities": {"vision": True},
}


def _by_id(infos: frozenset[ProviderModelInfo]) -> dict[str, ProviderModelInfo]:
    return {info.model_id: info for info in infos}


def _pair(inputs: tuple[str, ...], outputs: tuple[str, ...]) -> DeclaredModalities:
    return DeclaredModalities(inputs=inputs, outputs=outputs)


def test_the_openrouter_dialect_keeps_both_modality_lists() -> None:
    info = _by_id(
        extract_openrouter_tool_model_infos(
            {"data": [OPENROUTER_ROW]}, provider_name="T"
        )
    )["stepfun/step-5-preview"]

    assert info.declared == ProviderModelDeclaration(
        modalities=_pair(("image", "text", "video"), ("text",)),
        # 7.83.0: its parameter list names ``reasoning``.
        reasoning=True,
    )
    # Everything the dialect read before is read exactly as before.
    assert info.supports_vision is True
    assert info.supports_thinking is True


def test_a_kilo_row_is_read_by_the_same_table() -> None:
    infos = extract_tool_capable_model_infos({"data": [KILO_ROW]}, provider_name="K")

    (info,) = infos
    assert info.declared == ProviderModelDeclaration(
        modalities=_pair(("image", "text"), ("text",))
    )
    # CHANGED IN 8.18.0, deliberately. Until this release the comment here read
    # "This entry point never read vision, and still does not", and the
    # assertion pinned `None`. That was the defect, not a decision worth
    # keeping: `supports_vision` was the one field of the metadata ladder whose
    # top rung was never connected, so a provider that published
    # `input_modalities: ["text", "image"]` was answered by models.dev's bucket
    # instead -- and the Models page printed "accepts: text, image" beside
    # "reads images: no" for the same model.
    #
    # `record_with_declared` now folds the row's own pair into the record at
    # rung 1, exactly as it already folded the row's context window, output
    # limit, two prices and reasoning word. The fold is FILL, never replace, so
    # `_openrouter_accepts_images` keeps precedence where it fired; this entry
    # point passes `read_vision=False`, so nothing has fired and the fold is
    # what answers. The twin of this change is in
    # `test_model_listing_provider_numbers.py`.
    assert info.supports_vision is True


def test_an_empty_architecture_states_nothing() -> None:
    """Nous publishes ``{}`` (and sometimes ``[]`` lists) for undescribed models."""

    info = _by_id(
        extract_openrouter_tool_model_infos(
            {"data": [NOUS_UNDESCRIBED_ROW]}, provider_name="N"
        )
    )["anthropic/claude-sonnet-5"]
    assert info.declared is None

    empty_lists = {
        **NOUS_UNDESCRIBED_ROW,
        "architecture": {"input_modalities": [], "output_modalities": ["text"]},
    }
    assert declared_from_row(empty_lists) is None


def test_novita_states_all_three_and_ming_stays_as_novita_declares_it() -> None:
    infos = _by_id(
        extract_openai_model_infos({"data": NOVITA_ROWS}, provider_name="NV")
    )

    assert infos["zai-org/glm-5.3-flash"].declared == ProviderModelDeclaration(
        modalities=_pair(("image", "text", "video"), ("text",)),
        model_type="chat",
        endpoints=("anthropic", "chat/completions", "responses"),
    )
    assert infos["ming-image-0.1-design"].declared == ProviderModelDeclaration(
        modalities=_pair(
            ("audio", "image", "text", "video"), ("audio", "image", "text", "video")
        ),
        model_type="chat",
        endpoints=None,
    )


def test_novita_rows_read_through_the_sdk_objects_the_same_way() -> None:
    """Novita's list is fetched through the OpenAI SDK, whose rows are objects."""

    rows = [
        Model.model_validate(
            {"created": 0, "object": "model", "owned_by": "novita", **row}
        )
        for row in NOVITA_ROWS
    ]
    from_objects = _by_id(
        extract_openai_model_infos({"data": rows}, provider_name="NV")
    )
    from_dicts = _by_id(
        extract_openai_model_infos({"data": NOVITA_ROWS}, provider_name="NV")
    )
    assert from_objects == from_dicts


@pytest.mark.parametrize(
    ("row", "model_type", "pair"),
    [
        (VERCEL_ROWS[0], "language", (("text",), ("text",))),
        (VERCEL_ROWS[1], "image", (("text",), ("image",))),
        (VERCEL_ROWS[2], "embedding", (("text",), ("text",))),
        (VERCEL_ROWS[3], "transcription", (("audio",), ("text",))),
    ],
)
def test_vercel_states_a_type_word_and_a_modality_pair(
    row: dict[str, Any], model_type: str, pair: tuple[tuple[str, ...], ...]
) -> None:
    (info,) = extract_openai_model_infos({"data": [row]}, provider_name="V")

    assert info.declared == ProviderModelDeclaration(
        modalities=_pair(*pair), model_type=model_type
    )


def test_command_code_keeps_its_endpoint_words_and_nothing_else_moves() -> None:
    infos = _by_id(
        extract_commandcode_model_infos({"data": COMMANDCODE_ROWS}, provider_name="CC")
    )

    # 7.83.0: the row's own ``context_length`` is kept beside its endpoints.
    assert infos["claude-sonnet-5-5"].declared == ProviderModelDeclaration(
        endpoints=("/messages",), context_length=1000000
    )
    assert infos["gpt-6-astra"].declared == ProviderModelDeclaration(
        endpoints=("/chat/completions", "/responses"), context_length=1050000
    )
    assert infos["deepseek/deepseek-v4-flash-fast"].declared == (
        ProviderModelDeclaration(
            endpoints=("/chat/completions",), context_length=1000000
        )
    )
    assert replace(infos["gpt-6-astra"], declared=None) == ProviderModelInfo(
        model_id="gpt-6-astra", context_length=1050000
    )


@pytest.mark.parametrize("row", SILENT_ROWS[:2], ids=lambda row: row["id"])
def test_a_row_that_states_nothing_yields_none(row: dict[str, Any]) -> None:
    assert declared_from_row(row) is None
    (info,) = extract_openai_model_infos({"data": [row]}, provider_name="S")
    assert info.declared is None
    assert info == ProviderModelInfo(model_id=row["id"])


def test_cline_rows_under_their_own_collection_are_read_too() -> None:
    """Cline's row states no kind word and no number -- only its description,
    which 7.85.0 keeps for the Models page and nothing else reads."""

    (info,) = extract_openai_model_infos(
        {"clinePass": [SILENT_ROWS[2]]}, provider_name="C", collection_field="clinePass"
    )
    assert info.declared == ProviderModelDeclaration(
        description="Smarter and more efficient, with 1M context window"
    )
    assert replace(info, declared=None) == ProviderModelInfo(model_id=info.model_id)


def test_a_row_with_no_kind_word_states_only_its_numbers() -> None:
    declared = declared_from_row(HYPERCHARM_ROW)
    assert declared is not None
    assert (declared.modalities, declared.model_type, declared.endpoints) == (
        None,
        None,
        None,
    )


def test_an_anthropic_row_keeps_its_type_word_verbatim() -> None:
    """The Anthropic list's ``type`` is recorded as published, never interpreted."""

    (info,) = extract_anthropic_model_infos(
        {
            "data": [
                {
                    "type": "model",
                    "id": "claude-opus-5-5",
                    "display_name": "Claude Opus 5.5",
                    "created_at": "2026-06-01T00:00:00Z",
                }
            ]
        },
        provider_name="A",
    )
    assert info.declared == ProviderModelDeclaration(model_type="model")


def test_the_summary_string_is_read_only_when_no_list_pair_exists() -> None:
    assert declared_from_row(
        {"id": "a", "architecture": {"modality": "text+image->text"}}
    ) == ProviderModelDeclaration(modalities=_pair(("image", "text"), ("text",)))
    # The lists are the richer statement: they win over their own abbreviation.
    assert declared_from_row(OPENROUTER_ROW) == ProviderModelDeclaration(
        modalities=_pair(("image", "text", "video"), ("text",)), reasoning=True
    )
    for summary in ("text", "text->", "->text", "text->image->text", 7):
        assert declared_from_row({"architecture": {"modality": summary}}) is None


def test_words_are_lower_cased_deduplicated_and_sorted_and_nothing_else() -> None:
    declared = declared_from_row(
        {
            "input_modalities": ["Text", " text ", "IMAGE"],
            "output_modalities": ["text"],
            "type": " Language ",
            "supported_endpoints": ["/Responses", "/chat/completions", "/responses"],
        }
    )
    assert declared == ProviderModelDeclaration(
        modalities=_pair(("image", "text"), ("text",)),
        model_type="language",
        endpoints=("/chat/completions", "/responses"),
    )


def test_a_malformed_path_defers_to_the_next_path_that_states_it() -> None:
    declared = declared_from_row(
        {
            "architecture": {"input_modalities": [None], "output_modalities": ["text"]},
            "input_modalities": ["text"],
            "output_modalities": ["text"],
            "model_type": 42,
            "type": "chat",
            "supported_endpoint_types": "openai",
            "supported_endpoints": [],
            "endpoints": ["chat/completions"],
        }
    )
    assert declared == ProviderModelDeclaration(
        modalities=_pair(("text",), ("text",)),
        model_type="chat",
        endpoints=("chat/completions",),
    )


def _poisoned(row: dict[str, Any]) -> dict[str, Any]:
    return {
        **row,
        "architecture": {
            **(row.get("architecture") or {}),
            "input_modalities": [None, 7],
            "output_modalities": "text",
            "modality": "text->->text",
        },
        "input_modalities": {"text": True},
        "output_modalities": [],
        "modalities": ["text", "image"],
        "model_type": 42,
        "type": {"kind": "chat"},
        "reported_type": "",
        "supported_endpoint_types": "chat",
        "supported_endpoints": [None],
        "endpoints": [{"path": "/chat/completions"}],
        # 7.83.0 paths, every one in a shape the reader cannot vouch for.
        "context_length": "1M",
        "context_window": 0,
        "context_size": -1,
        "max_context_length": True,
        "top_provider": {"context_length": None, "max_completion_tokens": "64k"},
        "max_output_tokens": 0.5,
        "max_completion_tokens": [],
        "max_tokens": None,
        "pricing": {"prompt": "free", "completion": -1, "input": True, "output": {}},
        "features": "reasoning",
        "supported_features": [None],
        "tags": [{"name": "tool-use"}],
        "capabilities": {
            "reasoning": "yes",
            "function_calling": 1,
            "vision": "yes",
            "completion_chat": "yes",
        },
        "reasoning": {"mandatory": False},
        "reasoning_options": {},
        # 7.85.0 paths, likewise unreadable: a bool epoch, a list date, a number
        # where text belongs, and a list stamp nobody can read as a date.
        "created": True,
        "created_at": ["2025-01-01"],
        "released": [1765843200],
        "expiration_date": {"day": "2026-10-09"},
        "deprecated_at": True,
        "knowledge_cutoff": 2025,
        "knowledge": ["2025-04"],
        "description": 7,
    }


def test_every_declared_path_malformed_never_fails_a_sweep() -> None:
    """Optional fields nobody required must never turn into a failed sweep."""

    generic_rows = [*NOVITA_ROWS, *VERCEL_ROWS, *SILENT_ROWS[:2], HYPERCHARM_ROW]
    poisoned_generic = extract_openai_model_infos(
        {"data": [_poisoned(row) for row in generic_rows]}, provider_name="G"
    )
    assert sorted(info.model_id for info in poisoned_generic) == sorted(
        row["id"] for row in generic_rows
    )
    assert all(info.declared is None for info in poisoned_generic)

    dialect_rows = [OPENROUTER_ROW, NOUS_UNDESCRIBED_ROW, KILO_ROW]
    poisoned_dialect = extract_openrouter_tool_model_infos(
        {"data": [_poisoned(row) for row in dialect_rows]}, provider_name="O"
    )
    assert {info.model_id for info in poisoned_dialect} == {
        row["id"] for row in dialect_rows
    }
    # The dialect's own parameter list is kept as it always was, so the only
    # statement left is the one that list makes about reasoning (7.83.0).
    assert all(
        info.declared is None
        or info.declared == ProviderModelDeclaration(reasoning=True)
        for info in poisoned_dialect
    )

    # Command Code's own parser validates ``context_length`` strictly, as it
    # always has; that field stays well-formed and is the one thing kept.
    poisoned_cc = extract_commandcode_model_infos(
        {
            "data": [
                {**_poisoned(row), "context_length": row["context_length"]}
                for row in COMMANDCODE_ROWS
            ]
        },
        provider_name="CC",
    )
    assert all(
        info.declared == ProviderModelDeclaration(context_length=info.context_length)
        for info in poisoned_cc
    )


def test_an_attribute_that_raises_is_not_stated() -> None:
    class Hostile:
        id = "x"

        def __getattr__(self, name: str) -> Any:
            raise RuntimeError(name)

    assert declared_from_row(Hostile()) is None


def test_an_alias_states_what_its_row_states() -> None:
    """xAI lists aliases as their own ids; each is the same row under a name."""

    infos = _by_id(
        extract_openai_model_infos(
            {
                "models": [
                    {
                        "id": "grok-5",
                        "aliases": ["grok-5-latest"],
                        "input_modalities": ["text", "image"],
                        "output_modalities": ["text"],
                    }
                ]
            },
            provider_name="X",
            collection_field="models",
            aliases_field="aliases",
        )
    )
    assert infos["grok-5"].declared == infos["grok-5-latest"].declared
    assert infos["grok-5"].declared == ProviderModelDeclaration(
        modalities=_pair(("image", "text"), ("text",))
    )


def test_membership_filters_are_unchanged_by_the_reader() -> None:
    """chutes' required lists decide the row; the reader only reads included rows."""

    rows = [
        {
            "id": "keep",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
            "supported_features": ["tools"],
        },
        {
            "id": "drop-image-out",
            "input_modalities": ["text"],
            "output_modalities": ["image"],
            "supported_features": ["tools"],
        },
    ]
    infos = extract_openai_model_infos(
        {"data": rows},
        provider_name="CH",
        required_sequence_items=(
            ("input_modalities", "text"),
            ("output_modalities", "text"),
            ("supported_features", "tools"),
        ),
        exclude_missing_sequence_fields=True,
        tags_field="supported_features",
    )
    assert [info.model_id for info in infos] == ["keep"]


def test_mistral_capabilities_extract_vision_and_endpoint_words() -> None:
    """R2 / T4-Q5 / T4-Q6: Mistral's ``capabilities.*`` booleans feed Rung 1."""

    rows = [
        {
            "id": "codestral-latest",
            "type": "base",
            "capabilities": {
                "completion_chat": True,
                "completion_fim": True,
                "vision": False,
                "function_calling": True,
            },
        },
        {
            "id": "pixtral-large-latest",
            "type": "base",
            "capabilities": {
                "completion_chat": True,
                "vision": True,
            },
        },
        {
            "id": "mistral-ocr-latest",
            "type": "base",
            "capabilities": {
                "completion_chat": False,
                "ocr": True,
            },
        },
        {
            "id": "mistral-moderation-2603",
            "type": "base",
            "capabilities": {
                "completion_chat": False,
                "moderation": True,
            },
        },
        {
            "id": "voxtral-mini-tts-latest",
            "type": "base",
            "capabilities": {
                "completion_chat": False,
                "audio_speech": True,
            },
        },
        {
            "id": "voxtral-mini-transcribe-latest",
            "type": "base",
            "capabilities": {
                "completion_chat": False,
                "audio_transcription": True,
            },
        },
        {
            "id": "codestral-embed-2505",
            "type": "base",
            "capabilities": {
                "completion_chat": False,
                "completion_fim": False,
                "vision": False,
                "ocr": False,
            },
        },
    ]
    infos = _by_id(extract_openai_model_infos({"data": rows}, provider_name="M"))

    assert infos["codestral-latest"].supports_vision is False
    assert infos["codestral-latest"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("chat",),
        tool_calls=True,
        vision=False,
    )
    assert infos["pixtral-large-latest"].supports_vision is True
    assert infos["pixtral-large-latest"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("chat",),
        vision=True,
    )
    assert infos["mistral-ocr-latest"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("non_chat", "ocr"),
    )
    assert infos["mistral-moderation-2603"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("moderation", "non_chat"),
    )
    assert infos["voxtral-mini-tts-latest"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("audio_speech", "non_chat"),
    )
    assert infos["voxtral-mini-transcribe-latest"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("audio_transcription", "non_chat"),
    )
    assert infos["codestral-embed-2505"].supports_vision is False
    assert infos["codestral-embed-2505"].declared == ProviderModelDeclaration(
        model_type="base",
        endpoints=("non_chat",),
        vision=False,
    )


def test_mode_task_pipeline_tag_and_supported_generation_methods_are_read() -> None:
    assert declared_from_row({"id": "a", "mode": "image_generation"}) == (
        ProviderModelDeclaration(model_type="image_generation")
    )
    assert declared_from_row({"id": "b", "task": "text-to-image"}) == (
        ProviderModelDeclaration(model_type="text-to-image")
    )
    assert declared_from_row(
        {"id": "c", "pipeline_tag": "automatic-speech-recognition"}
    ) == ProviderModelDeclaration(model_type="automatic-speech-recognition")
    assert declared_from_row(
        {"id": "d", "supportedGenerationMethods": ["embedContent"]}
    ) == ProviderModelDeclaration(endpoints=("embedcontent",))
    assert declared_from_row(
        {"id": "e", "supportedGenerationMethods": ["generateContent", "predict"]}
    ) == ProviderModelDeclaration(endpoints=("generatecontent",))


@pytest.mark.parametrize(
    "row",
    [
        {
            "id": "c1",
            "supports_thinking": False,
            "supported_parameters": ["reasoning_effort"],
        },
        {
            "id": "c2",
            "thinking": False,
            "supported_parameters": ["reasoning"],
        },
        {
            "id": "c3",
            "capabilities": {"reasoning": {"supported": False}},
            "supported_parameters": ["include_reasoning"],
        },
        {
            "id": "c4",
            "think_efforts": {"support": False, "valid_efforts": ["low", "high"]},
        },
        {
            "id": "c5",
            "thinking": False,
            "reasoning": {"effort_levels": ["low", "high"]},
        },
        {
            "id": "c6",
            "supports_thinking": False,
            "reasoning_options": [{"type": "effort", "values": ["low", "high"]}],
        },
    ],
)
def test_r02_contradictory_negative_flag_with_positive_control_returns_none(
    row: dict[str, Any],
) -> None:
    (info,) = extract_openai_model_infos({"data": [row]}, provider_name="CUSTOM")
    assert info.supports_thinking is None
    if "supported_parameters" in row:
        assert info.supported_parameters == frozenset(row["supported_parameters"])


def test_r02_uncontradicted_reasoning_flags_are_preserved() -> None:
    rows = [
        {"id": "neg-only", "supports_thinking": False},
        {"id": "neg-think", "thinking": False},
        {"id": "neg-cap", "capabilities": {"reasoning": {"supported": False}}},
        {"id": "neg-te", "think_efforts": {"support": False, "valid_efforts": []}},
        {"id": "pos-only", "supports_thinking": True},
        {"id": "pos-param", "supported_parameters": ["reasoning_effort"]},
        {"id": "absent"},
    ]
    infos = _by_id(extract_openai_model_infos({"data": rows}, provider_name="CUSTOM"))
    assert infos["neg-only"].supports_thinking is False
    assert infos["neg-think"].supports_thinking is False
    assert infos["neg-cap"].supports_thinking is False
    assert infos["neg-te"].supports_thinking is False
    assert infos["pos-only"].supports_thinking is True
    assert infos["pos-param"].supports_thinking is True
    assert infos["absent"].supports_thinking is None
