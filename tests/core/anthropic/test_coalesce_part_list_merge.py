"""F-HP-3: the adjacent-user part-list merge is linear and output-identical.

``_extend_openai_user_parts`` rebuilt the growing tail text per message
(``f"{parts[-1].get('text', '')}\\n\\n{content}"``), quadratic in the run's total
text length: 2,048 one-KB part-list messages took ~570-826 ms. Text pieces now
queue and join once with the same ``"\\n\\n"`` separator.

Equivalence against the pre-change pairwise merge: 26 hand transcripts + 1,500
deterministic fuzz transcripts, comparing canonical JSON of the output, the
mutated input, and exception type/message; plus the 2,048-message growth case.
"""

import copy
import json
import random
import statistics
import time
from typing import Any

from my_claude_code.core.anthropic.conversion import (
    _coalesce_openai_user_messages,
    _openai_user_content_parts,
)

# ------------------------------------------------- pre-change reference merge --


def _reference_extend(parts: list[dict[str, Any]], contents: list[Any]) -> None:
    """``_extend_openai_user_parts`` immediately before F-HP-3, verbatim."""
    for content in contents:
        if isinstance(content, str):
            if parts and parts[-1].get("type") == "text":
                parts[-1]["text"] = f"{parts[-1].get('text', '')}\n\n{content}"
            else:
                parts.append({"type": "text", "text": content})
            continue
        other = _openai_user_content_parts(content)
        if (
            parts
            and parts[-1].get("type") == "text"
            and other
            and other[0].get("type") == "text"
        ):
            parts[-1]["text"] = (
                f"{parts[-1].get('text', '')}\n\n{other[0].get('text', '')}"
            )
            parts.extend(other[1:])
        else:
            parts.extend(other)


def _reference_merge(contents: list[Any]) -> str | list[dict[str, Any]]:
    """Pre-F-HP-3 ``_merge_openai_user_content_run`` (strings already linear)."""
    first = contents[0]
    if isinstance(first, str):
        texts = [first]
        for index, content in enumerate(contents[1:], start=1):
            if isinstance(content, str):
                texts.append(content)
                continue
            parts = [{"type": "text", "text": "\n\n".join(texts)}]
            _reference_extend(parts, contents[index:])
            return parts
        return "\n\n".join(texts)
    parts = _openai_user_content_parts(first)
    _reference_extend(parts, contents[1:])
    return parts


def _reference_coalesce(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    index = 0
    total = len(messages)
    while index < total:
        message = messages[index]
        end = index + 1
        if message.get("role") == "user":
            while end < total and messages[end].get("role") == "user":
                end += 1
        if end - index == 1:
            result.append(message)
        else:
            message["content"] = _reference_merge(
                [messages[position].get("content") for position in range(index, end)]
            )
            result.append(message)
        index = end
    return result


# ------------------------------------------------------------------- corpus --


def _text(value: Any) -> dict[str, Any]:
    return {"type": "text", "text": value}


def _hand_corpus() -> dict[str, list[dict[str, Any]]]:
    return {
        "all_strings_2": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ],
        "all_strings_unicode_empty": [
            {"role": "user", "content": ""},
            {"role": "user", "content": "héllo 🚀"},
            {"role": "user", "content": ""},
        ],
        "strings_then_text_list": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": [_text("c"), _text("d")]},
        ],
        "strings_then_image_list": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": [{"type": "image", "source": {"data": "AA"}}]},
        ],
        "string_then_empty_list": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": []},
        ],
        "text_list_then_strings": [
            {"role": "user", "content": [_text("a")]},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
        ],
        "image_list_then_strings": [
            {
                "role": "user",
                "content": [{"type": "image", "source": {"data": "AA"}}],
            },
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
        ],
        "image_text_list_then_strings": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"data": "AA"}},
                    _text("t"),
                ],
            },
            {"role": "user", "content": "b"},
        ],
        "empty_list_then_strings": [
            {"role": "user", "content": []},
            {"role": "user", "content": "b"},
        ],
        "interleaved_mixed": [
            {"role": "user", "content": [_text("a")]},
            {"role": "user", "content": "b"},
            {"role": "user", "content": "c"},
            {
                "role": "user",
                "content": [
                    _text("d"),
                    {"type": "image", "source": {"data": "AA"}},
                ],
            },
            {"role": "user", "content": "e"},
            {"role": "user", "content": [{"type": "image", "source": {"data": "BB"}}]},
            {"role": "user", "content": "f"},
            {
                "role": "user",
                "content": [
                    _text("g"),
                    {"type": "image", "source": {"data": "CC"}},
                    _text("h"),
                ],
            },
            {"role": "user", "content": "i"},
        ],
        "text_part_missing_text_key": [
            {"role": "user", "content": [{"type": "text"}]},
            {"role": "user", "content": "s"},
        ],
        "text_part_none_text": [
            {"role": "user", "content": [{"type": "text", "text": None}]},
            {"role": "user", "content": "s"},
        ],
        "text_part_int_text": [
            {"role": "user", "content": [{"type": "text", "text": 5}]},
            {"role": "user", "content": "s"},
        ],
        "later_list_text_missing_key": [
            {"role": "user", "content": [_text("a")]},
            {"role": "user", "content": [{"type": "text"}]},
            {"role": "user", "content": "s"},
        ],
        "extra_keys_on_text_parts": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "a",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "b", "x": 1}]},
            {"role": "user", "content": "c"},
        ],
        "roles_interleaved": [
            {"role": "user", "content": "u1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": [_text("u3")]},
            {"role": "user", "content": "u4"},
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u5"},
            {"role": "user", "content": "u6"},
            {"role": "user", "content": "u7"},
            {"role": "tool", "content": "t"},
            {"role": "user", "content": "u8"},
        ],
        "single_user_identity": [
            {"role": "assistant", "content": "x"},
            {"role": "user", "content": [_text("alone")]},
            {"role": "assistant", "content": "y"},
        ],
        "user_content_none": [
            {"role": "user", "content": None},
            {"role": "user", "content": "b"},
        ],
        "user_content_dict": [
            {"role": "user", "content": {"type": "text", "text": "a"}},
            {"role": "user", "content": "b"},
        ],
        "list_with_nondict_part": [
            {"role": "user", "content": ["plain"]},
            {"role": "user", "content": "b"},
        ],
        "list_with_nondict_part_single": [
            {"role": "user", "content": ["plain"]},
        ],
        "first_str_then_partlist_then_str": [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "user", "content": [_text("c")]},
            {"role": "user", "content": "d"},
        ],
        "only_non_user": [
            {"role": "assistant", "content": [_text("a")]},
            {"role": "system", "content": "s"},
        ],
        "user_no_content_key": [
            {"role": "user"},
            {"role": "user", "content": "b"},
        ],
        "text_list_two_parts_no_merge": [
            {"role": "user", "content": [_text("a"), _text("b")]},
            {"role": "user", "content": [_text("c"), _text("d")]},
        ],
        "nested_text_value": [
            {"role": "user", "content": [{"type": "text", "text": {"k": [1, 2]}}]},
            {"role": "user", "content": "s"},
        ],
    }


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=repr)


def _run_one(fn: Any, messages: list[dict[str, Any]]) -> tuple[Any, ...]:
    argument = copy.deepcopy(messages)
    try:
        result = fn(argument)
        return ("ok", _canonical(result), _canonical(argument))
    except Exception as exc:  # parity compares the exception type and message itself
        return ("exc", type(exc).__name__, str(exc))


def _assert_parity(messages: list[dict[str, Any]]) -> None:
    assert _run_one(_coalesce_openai_user_messages, messages) == _run_one(
        _reference_coalesce, messages
    )


def test_hand_cases_match_the_pre_change_merge() -> None:
    corpus = _hand_corpus()
    assert len(corpus) == 26
    for name, messages in corpus.items():
        assert _run_one(_coalesce_openai_user_messages, messages) == _run_one(
            _reference_coalesce, messages
        ), name


def test_the_rand_stream_matches_the_pre_change_merge() -> None:
    """The investigation's 1,500-transcript fuzz corpus, same seed and shapes."""
    rng = random.Random(1234)

    def rand_str() -> str:
        return rng.choice(
            ["", "a", "hello", "x" * rng.randint(0, 12), "é🚀", "\n\n", "a\n\nb"]
        )

    def rand_part() -> dict[str, Any]:
        roll = rng.random()
        if roll < 0.45:
            part: dict[str, Any] = {"type": "text"}
            if rng.random() < 0.85:
                part["text"] = rand_str()
            elif rng.random() < 0.5:
                part["text"] = rng.choice([None, 0, 7, {"a": 1}, ["x"]])
            if rng.random() < 0.15:
                part["cache_control"] = {"type": "ephemeral"}
            return part
        if roll < 0.75:
            return {
                "type": "image",
                "source": {"media_type": "image/png", "data": rand_str()},
            }
        if roll < 0.9:
            return {"type": "tool_result", "tool_use_id": "t", "content": rand_str()}
        return {
            "type": rng.choice(["thinking", "redacted_thinking", "", "Text"]),
            "text": rand_str(),
        }

    def rand_content() -> Any:
        roll = rng.random()
        if roll < 0.4:
            return rand_str()
        if roll < 0.98:
            return [rand_part() for _ in range(rng.randint(0, 4))]
        return rng.choice([None, {"type": "text", "text": "a"}, ["plain"], 5])

    for index in range(1500):
        messages: list[dict[str, Any]] = []
        for _ in range(rng.randint(1, 9)):
            role = rng.choice(["user", "user", "user", "assistant", "system", "tool"])
            message: dict[str, Any] = {"role": role, "content": rand_content()}
            if rng.random() < 0.05:
                del message["content"]
            messages.append(message)
        assert _run_one(_coalesce_openai_user_messages, messages) == _run_one(
            _reference_coalesce, messages
        ), f"fuzz_{index}"


def test_single_message_object_and_content_identity_are_preserved() -> None:
    messages = [
        {"role": "assistant", "content": "x"},
        {"role": "user", "content": [_text("alone")]},
        {"role": "assistant", "content": "y"},
    ]
    result = _coalesce_openai_user_messages(messages)
    assert result[1] is messages[1]
    assert result[1]["content"] is messages[1]["content"]


def test_the_output_is_independent_of_mutating_the_callers_original_parts() -> None:
    for fn in (_coalesce_openai_user_messages, _reference_coalesce):
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": [{"type": "image", "source": {"data": "AA"}}]},
            {"role": "user", "content": "b"},
        ]
        original_parts: Any = messages[0]["content"]
        result = fn(messages)
        original_parts[0]["source"]["data"] = "MUTATED"
        assert result[0]["content"][0]["source"]["data"] == "AA"


def test_the_2048_part_list_run_is_linear_and_identical() -> None:
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "x" * 1024}]}
        for _ in range(2048)
    ]
    new = _coalesce_openai_user_messages(copy.deepcopy(messages))
    reference = _reference_coalesce(copy.deepcopy(messages))
    assert _canonical(new) == _canonical(reference)
    assert len(new[0]["content"][0]["text"]) == 2048 * 1024 + 2 * 2047

    def timed(fn: Any) -> float:
        samples = []
        for _ in range(3):
            argument = copy.deepcopy(messages)
            started = time.perf_counter()
            fn(argument)
            samples.append((time.perf_counter() - started) * 1000)
        return statistics.median(samples)

    new_ms = timed(_coalesce_openai_user_messages)
    reference_ms = timed(_reference_coalesce)
    # The old merge is quadratic (~570-826 ms at 2,048); the lazy join ~13 ms.
    assert new_ms < reference_ms / 5, (new_ms, reference_ms)
