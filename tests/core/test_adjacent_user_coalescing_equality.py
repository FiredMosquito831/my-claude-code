"""P8: adjacent-user coalescing is linear and byte-identical.

INVESTIGATION-HOTPATH-PERFORMANCE §10.1/§7 P8: the pairwise merge rebuilt the
whole accumulated string (or deep-copied the whole part list) per adjacent
user message -- 446 ms at 2,048 messages, ~37 s at 16,384. The replacement
collects one run and joins or extends it once. These tests pin the new
function against a verbatim copy of the old one over a corpus of shapes, and
bound the time of a run the old algorithm could not finish in the same
budget.
"""

import json
import time
from copy import deepcopy
from typing import Any

from my_claude_code.core.anthropic.conversion import (
    OpenAIConversionError,
    _coalesce_openai_user_messages,
    _openai_user_content_parts,
)


def _old_merge(first: Any, second: Any) -> str | list[dict[str, Any]]:
    """The pairwise merge as it stood before 8.86.2, verbatim."""

    if isinstance(first, str) and isinstance(second, str):
        return f"{first}\n\n{second}"

    first_parts = _openai_user_content_parts(first)
    second_parts = _openai_user_content_parts(second)
    first_ends_in_text = bool(first_parts) and first_parts[-1].get("type") == "text"
    second_starts_with_text = (
        bool(second_parts) and second_parts[0].get("type") == "text"
    )
    if first_ends_in_text and second_starts_with_text:
        first_text = first_parts[-1].get("text", "")
        second_text = second_parts.pop(0).get("text", "")
        first_parts[-1]["text"] = f"{first_text}\n\n{second_text}"
    return [*first_parts, *second_parts]


def _old_coalesce(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The coalescer as it stood before 8.86.2, verbatim."""

    result: list[dict[str, Any]] = []
    for message in messages:
        if (
            message.get("role") == "user"
            and result
            and result[-1].get("role") == "user"
        ):
            previous = result[-1]
            previous["content"] = _old_merge(
                previous.get("content"), message.get("content")
            )
            continue
        result.append(message)
    return result


def _text(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def _image(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def _content_shapes(index: int) -> list[Any]:
    """Contents that exercise every branch of the merge, in rotation."""

    return [
        f"turn {index} string",
        "",
        f"turn {index}\n\nwith a separator",
        [{"type": "text", "text": f"turn {index} part list"}],
        [_text(f"turn {index} leading text"), _image(f"https://e/{index}.png")],
        [_image(f"https://e/{index}.png"), _text(f"turn {index} trailing text")],
        [
            _image(f"https://e/{index}-a.png"),
            _text(f"turn {index} middle"),
            _image(f"https://e/{index}-b.png"),
        ],
        [],
        [
            {"type": "tool_result", "tool_use_id": f"toolu_{index}", "content": "ok"},
        ],
        [
            _text(f"turn {index} before a tool result"),
            {"type": "tool_result", "tool_use_id": f"toolu_{index}", "content": "ok"},
            _text(f"turn {index} after a tool result"),
        ],
    ]


def _corpus(messages: int) -> list[dict[str, Any]]:
    """``messages`` entries: long adjacent-user runs broken by other roles."""

    corpus: list[dict[str, Any]] = []
    shapes = _content_shapes(0)
    for index in range(messages):
        shape = shapes[index % len(shapes)]
        content = deepcopy(shape) if isinstance(shape, list) else shape
        corpus.append({"role": "user", "content": content})
        # Every seventh message ends the run, so the corpus is not one run
        # only: the coalescer has to keep non-adjacent user turns apart.
        if index % 7 == 6:
            corpus.append({"role": "assistant", "content": f"answer {index}"})
    return corpus


def _assert_same(corpus: list[dict[str, Any]]) -> None:
    old_result = _old_coalesce(deepcopy(corpus))
    new_result = _coalesce_openai_user_messages(deepcopy(corpus))

    assert new_result == old_result
    # Byte-identical, not merely equal: key order and values both matter.
    assert json.dumps(new_result) == json.dumps(old_result)


def test_strings_only_runs_are_identical() -> None:
    for count in (2, 121, 1_024, 2_048):
        _assert_same(
            [{"role": "user", "content": f"message {i}"} for i in range(count)]
        )


def test_mixed_string_and_part_list_content_is_identical() -> None:
    for count in (2, 121, 1_024, 2_048):
        _assert_same(_corpus(count))


def test_tool_result_and_image_runs_are_identical() -> None:
    corpus = [
        {"role": "user", "content": [_text("before"), _image("https://e/a.png")]},
        {"role": "assistant", "content": "thinking"},
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}
            ],
        },
        {"role": "user", "content": [_text("same role after the tool result")]},
        {"role": "user", "content": "and a string"},
        {"role": "tool", "content": "tool output"},
        {"role": "user", "content": "user after tool"},
        {"role": "user", "content": [_image("https://e/b.png")]},
    ]
    _assert_same(corpus)


def test_a_lone_user_message_is_not_copied_or_changed() -> None:
    """One message is never merged, so its content object is the same one."""

    content = [_text("lone")]
    message = {"role": "user", "content": content}
    result = _coalesce_openai_user_messages([message])

    assert result == [message]
    assert result[0] is message
    assert result[0]["content"] is content


def test_an_unsupported_content_shape_raises_where_it_always_did() -> None:
    corpus = [
        {"role": "user", "content": "first"},
        {"role": "user", "content": {"not": "allowed"}},
    ]
    try:
        _old_coalesce(deepcopy(corpus))
    except OpenAIConversionError as error:
        old_error = str(error)
    else:  # pragma: no cover - the old path always refuses this shape
        raise AssertionError("the old coalescer accepted an unsupported shape")

    try:
        _coalesce_openai_user_messages(deepcopy(corpus))
    except OpenAIConversionError as error:
        assert str(error) == old_error
    else:  # pragma: no cover - the new path must refuse it too
        raise AssertionError("the new coalescer accepted an unsupported shape")


def test_an_16384_message_run_stays_linear() -> None:
    """The 16,384-message body the pairwise merge needs ~12 s for, in bounds.

    Generous on purpose (CI machines are loaded): the linear pass is
    milliseconds and the quadratic one is an order of magnitude above this
    ceiling, which is the only distinction the bound has to draw.
    """

    corpus = [{"role": "user", "content": "message " * 40} for _ in range(16_384)]
    start = time.perf_counter()
    result = _coalesce_openai_user_messages(corpus)
    elapsed = time.perf_counter() - start

    assert len(result) == 1
    assert len(result[0]["content"]) > 16_384 * 40
    assert elapsed < 5.0, f"coalescing 16,384 messages took {elapsed:.1f}s"
