"""F-ST-3b: the ledger's Task-argument buffer checks completeness instead of parsing per delta.

``StreamBlockLedger.buffer_task_args`` appended every delta to one string and
called ``json.loads`` on the whole growing buffer after each one. That is
quadratic in the size of one Task call -- 64 KB in 64-character deltas took
~41 ms on this machine, and a Task prompt is up to megabytes. The buffer now
keeps its pieces in a list, scans each delta incrementally for the point where
one top-level JSON object has closed (tracking braces, brackets, strings and
escapes), and calls ``json.loads`` once when that scan says the buffer can be
a complete object. Invalid JSON is still rejected by that single parse;
malformed or truncated input never parses early and still flushes as ``{}``
with the same warning.

Pinned here:
* the completeness scan's truth table (complete objects true; every proper
  prefix, non-object JSON, trailing junk, unterminated strings false);
* per-delta results are identical to the old ``+=`` + ``json.loads`` reference
  for every chunking, and the buffered string read back is the same;
* malformed and non-object inputs return ``None`` on every delta and flush to
  ``{}``; flush's valid path normalises ``run_in_background`` as before;
* 64 KB of Task arguments is milliseconds where the per-delta parse took ~43 ms.
"""

import hashlib
import json
import random
import time
from typing import Any

import pytest

from my_claude_code.core.anthropic.streaming.ledger import (
    StreamBlockLedger,
    ToolBlockState,
    json_object_complete,
)


def _blocks() -> StreamBlockLedger:
    blocks = StreamBlockLedger()
    blocks.tool_states[0] = ToolBlockState(block_index=0, tool_id="task_1", name="Task")
    return blocks


def _normalise(args_json: dict[str, Any]) -> dict[str, Any]:
    if args_json.get("run_in_background") is not False:
        args_json["run_in_background"] = False
    return args_json


def _old_sequence(doc: str, chunks: list[str]) -> list[dict[str, Any] | None]:
    """The pre-F-ST-3b buffer: string += delta then json.loads on every delta."""
    buffer = ""
    emitted = False
    out: list[dict[str, Any] | None] = []
    for piece in chunks:
        if emitted:
            out.append(None)
            continue
        buffer += piece
        try:
            args_json = json.loads(buffer)
        except Exception:
            out.append(None)
            continue
        if not isinstance(args_json, dict):
            out.append(None)
            continue
        out.append(_normalise(args_json))
        emitted = True
        buffer = ""
    return out


def test_incomplete_or_malformed_text_is_not_complete() -> None:
    doc = json.dumps(
        {
            "nested": {"a": [1, 2, {"b": "}"}]},
            "s": 'quote " and \\ backslash',
            "unicode": "héllo 中文 😀",
        }
    )
    complete = [
        "{}",
        doc,
        " \n\t" + doc + " \r\n",
        json.dumps({"a": '"', "b": "\\"}),
        '{"a": "\\u007d"}',
        json.dumps({"run_in_background": True}),
    ]
    for text in complete:
        assert json_object_complete(text), text
    for length in range(1, len(doc)):
        assert not json_object_complete(doc[:length]), doc[:length]
    not_complete = [
        "",
        "   ",
        "not json",
        json.dumps([1, 2]),
        json.dumps("string"),
        "42",
        "null",
        "true",
        doc + " trailing",
        doc + "{}",
        '{"a": "unterminated',
        '{"a": "\\',
        '{"a": 1,',
        "{",
    ]
    for text in not_complete:
        assert not json_object_complete(text), text


@pytest.mark.parametrize(
    "doc",
    [
        json.dumps({"description": "run", "prompt": "do it"}),
        json.dumps(
            {
                "description": 'é中😀 "q" \\',
                "prompt": {"nested": [1, {"deep": "}"}], "flag": None},
                "run_in_background": True,
            }
        ),
        json.dumps({"description": "already false", "run_in_background": False}),
        "  " + json.dumps({"description": "spaced"}) + "\n",
        json.dumps({"description": 'quote " and \\', "prompt": "pad"}),
    ],
)
def test_per_delta_results_match_the_old_string_buffer(doc: str) -> None:
    rng = random.Random(len(doc))
    chunkings: list[list[str]] = [
        [doc],
        list(doc),
        [doc[index : index + 7] for index in range(0, len(doc), 7)],
        [doc[index : index + 7] for index in range(0, len(doc), 7)] + ["", "  "],
    ]
    for _case in range(4):
        pieces: list[str] = []
        position = 0
        while position < len(doc):
            step = rng.randrange(1, 21)
            pieces.append(doc[position : position + step])
            position += step
        chunkings.append(pieces)

    expected = _old_sequence(doc, [doc])
    for chunks in chunkings:
        old_results = _old_sequence(doc, chunks)
        blocks = _blocks()
        new_results: list[dict[str, Any] | None] = []
        fed = ""
        for piece in chunks:
            result = blocks.buffer_task_args(0, piece)
            new_results.append(result)
            fed += piece
            state = blocks.tool_states[0]
            if not state.task_args_emitted:
                assert state.task_arg_buffer == fed
        assert new_results == old_results, chunks
        state = blocks.tool_states[0]
        assert state.task_args_emitted is True
        assert state.task_arg_buffer == ""
        # the same object the one-chunk run produces
        assert [r for r in new_results if r is not None] == [
            r for r in expected if r is not None
        ]
        assert blocks.buffer_task_args(0, "{}") is None


@pytest.mark.parametrize(
    "doc",
    [
        '{"broken":',
        '{"a": "unterminated',
        "not json",
        "[1, 2]",
        "42",
        '"string"',
        "null",
        "true",
        "}{",
        '{"a": "\\',
    ],
)
def test_malformed_and_non_object_inputs_never_emit(doc: str) -> None:
    for chunks in ([doc], [doc[index : index + 3] for index in range(0, len(doc), 3)]):
        blocks = _blocks()
        for piece in chunks:
            assert blocks.buffer_task_args(0, piece) is None
        state = blocks.tool_states[0]
        assert state.task_args_emitted is False
        assert state.task_arg_buffer == doc
        assert blocks.flush_task_arg_buffers() == [(0, "{}")]
        assert state.task_args_emitted is True
        assert state.task_arg_buffer == ""


def test_flush_parses_valid_buffer_and_normalises_like_before(caplog) -> None:
    blocks = _blocks()
    doc = json.dumps({"description": "x", "run_in_background": True})
    state = blocks.tool_states[0]
    state.task_arg_buffer = doc
    assert state.task_arg_buffer == doc
    expected = json.dumps(_normalise(json.loads(doc)))
    assert blocks.flush_task_arg_buffers() == [(0, expected)]
    assert state.task_args_emitted is True
    assert state.task_arg_buffer == ""
    assert blocks.flush_task_arg_buffers() == []

    bad = '{"a": '
    blocks2 = _blocks()
    blocks2.tool_states[0].task_arg_buffer = bad
    with caplog.at_level("WARNING"):
        assert blocks2.flush_task_arg_buffers() == [(0, "{}")]
    digest = hashlib.sha256(bad.encode("utf-8")).hexdigest()[:16]
    assert any(
        "Task args invalid JSON" in record.message and digest in record.message
        for record in caplog.records
    )


def test_task_arg_buffer_property_joins_parts_and_setter_resets_scan() -> None:
    state = ToolBlockState(block_index=0, tool_id="t", name="Task")
    doc = json.dumps({"prompt": "hello"})
    pieces = [doc[index : index + 5] for index in range(0, len(doc), 5)]
    state.task_arg_parts.extend(pieces[:-1])
    state.task_arg_scan.feed("".join(pieces[:-1]))
    assert state.task_arg_buffer == "".join(pieces[:-1])
    state.task_arg_buffer = ""
    assert state.task_arg_parts == []
    state.task_arg_buffer = doc
    assert state.task_arg_buffer == doc
    assert state.task_arg_scan.complete is True
    state.task_arg_buffer = ""
    assert state.task_arg_scan.complete is False


def test_64kb_of_task_arguments_is_linear() -> None:
    """Per-delta json.loads took ~43 ms here; incremental scan is ~5 ms."""
    half = (64 * 1024 - 96) // 2
    doc = json.dumps(
        {"description": "d" * half, "prompt": "p" * half, "run_in_background": True}
    )
    blocks = _blocks()
    chunks = [doc[index : index + 64] for index in range(0, len(doc), 64)]
    started = time.perf_counter()
    emitted = None
    for piece in chunks:
        result = blocks.buffer_task_args(0, piece)
        if result is not None:
            emitted = result
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert emitted is not None
    assert emitted["run_in_background"] is False
    assert len(emitted["description"]) == half
    assert elapsed_ms < 25, f"64 KB of Task args took {elapsed_ms:.1f} ms"
