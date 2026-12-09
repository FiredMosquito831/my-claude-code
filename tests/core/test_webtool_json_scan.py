"""The linear web-tool JSON scan extracts exactly what the regex extracted.

Until 8.86.3 ``HeuristicToolParser._extract_web_tool_json_calls`` ran
``(?is)\\b(?:use\\s+)?(?P<tool>WebFetch|WebSearch)\\b.*?(?P<json>\\{.*?\\})``
over the whole Chat delta buffer. Both lazy quantifiers re-walked the
unmatched run from every start position, so a delta that mentioned a tool and
then never closed a brace cost 753 ms at 16 KB and 3.54 s at 32 KB on the
event loop, once per delta (hot-path cliff 5, measured at 8.86.2).

The replacement is one forward pass: a bounded keyword search, then
``str.find`` for the first ``{`` and the first ``}`` after it. Those are the
regex's spans, not a JSON parser's: the expression ended at the FIRST ``}``,
so a nested object or a ``}`` inside a string was truncated and then rejected
by ``json.loads``. A true balanced-brace scanner would start *detecting* such
inputs and change what reaches the client, which the binding equality contract
forbids; this file's corpus pins the old spans, including those cases.
"""

import json
import random
import re
import time

from my_claude_code.core.anthropic.tools import (
    HeuristicToolParser,
    _iter_web_tool_json_candidates,
)

_OLD_WEB_TOOL_PATTERN = re.compile(
    r"(?is)\b(?:use\s+)?(?P<tool>WebFetch|WebSearch)\b.*?(?P<json>\{.*?\})"
)

_HAND_CORPUS = [
    'WebSearch {"query": "x"}',
    'WebSearch {"query": {"a": 1}}',
    'WebSearch {"query": "a}b"}',
    'WebSearch {"query": "x"} trailing {"query": "y"}',
    'plain prose WebSearch here: {"query": "x"} then more',
    'WebSearch [1,2,3] {"query": "x"}',
    'WebSearch {"query": "x"',
    'WebSearch {"query": "unterminated',
    'use WebSearch {"query": "x"}',
    'Use WebSearch {"query": "x"}',
    'USE\n\tWebSearch {"query": "x"}',
    'websearch {"query": "x"}',
    'webfetch {"url": "u"}',
    'xWebSearch {"query": "x"}',
    'WebSearcher {"query": "x"}',
    'éWebSearch {"query": "x"}',
    'WebSearch {"query": {"a": 1}} WebSearch {"query": "y"}',
    'WebSearch {} WebFetch {"url": "u"}',
    'WebFetch {"url": "http://a/b?c=d"}',
    'WebFetch {"url": {"nested": 1}}',
    'WebSearch {"query": "\\u00e9\\u4e2d"}',
    'WebSearch {"query": "x", "n": [1, {"b": 2}]}',
    'WebSearch {"query": "x"} WebFetch {"url": "u"}',
    'First WebFetch {"url": "u"} then WebSearch {"query": "q"}',
    'WebSearch {"query": "a{bc"}',
    'WebSearch {"query": "a\\"b"}',
    'WebSearch {"query": "a\\\\"}',
    'WebSearch\n{\n  "query": "line"\n}',
    "WebSearch {'query': 'x'}",
    'WebSearch {"query": "x"} [DONE]',
    "nothing here",
    "",
    '{"query": "x"} WebSearch',
    'WebSearch {"query": "x"}}',
    'WebSearch {{"query": "x"}',
    'WebSearch WebSearch WebSearch {"query": "x"}',
    'use use WebSearch {"query": "x"}',
    'use\nuse WebSearch {"query": "x"}',
    'WebFetch {"url": "u"} {"query": "q"}',
    'WebSearch {"query": "q"} {"query": "q2"} WebFetch {"url": "u2"}',
    'WebSearch {"query": "q"}\x00WebFetch {"url": "u"}',
    'WebSearch {"query": "q"} \u2028 WebFetch {"url": "u"}',
    'WebSearch\u00a0{"query": "x"}',
    'use\u2028WebSearch {"query": "x"}',
    'WebSearch {"query": ""}',
    'WebSearch {"query": null}',
    'WebSearch {"query": ["]"}',
    'WebSearch {"query": "}"}',
    'WebSearch {"query": "{"}',
    'WebFetch {"url": ""}',
    'WebFetch {"URL": "u"}',
    'WebSearch {"Query": "q"}',
    "WebSearch \x7f\x80\x9f",
    'WebSearch } { "query": "q"}',
    'WebSearch { } {"query": "q"}',
    'WebSearch }{ "query": "q"}',
    'WebSearch {\n"query": "q"\n}\n',
    "Use WebFetch to fetch the page.\n"
    '{"url": "https://e.com/a", "prompt": "Summarize"}',
    'I will use WebSearch.\n\n{"query": "DeepSeek V4"}',
    'WebSearch {"query": "' + "x" * 300 + '"}',
]

_ALPHABET = [
    "WebSearch",
    "WebFetch",
    "websearch",
    "use ",
    "use\n",
    "{",
    "}",
    "[",
    "]",
    '"',
    "'",
    "\\",
    ":",
    ",",
    " ",
    "\n",
    "\r",
    "\t",
    "a",
    "é",
    "中",
    "query",
    "url",
    "1",
    "-",
    "_",
]


def _fuzz_corpus() -> list[str]:
    rng = random.Random(20261209)
    cases = list(_HAND_CORPUS)
    for _ in range(400):
        length = rng.randrange(0, 24)
        cases.append("".join(rng.choice(_ALPHABET) for _ in range(length)))
    for _ in range(400):
        tail = "".join(
            rng.choice(["a", "{", "}", '"', "\\", " ", "\n", ":", "q", "[", "]"])
            for _ in range(rng.randrange(0, 40))
        )
        cases.append(
            rng.choice(
                ["WebSearch", "WebFetch", "use WebSearch", "XWebSearch", "websearch"]
            )
            + " "
            + tail
        )
    return cases


def _old_candidates(text: str) -> list[tuple[str, str, tuple[int, int]]]:
    return [
        (match.group("tool"), match.group("json"), match.span())
        for match in _OLD_WEB_TOOL_PATTERN.finditer(text)
    ]


def _detected(candidates: list[tuple[str, str, tuple[int, int]]]):
    """The key requirement ``_extract_web_tool_json_calls`` applies."""
    detected = []
    for tool_name, raw_json, _span in candidates:
        try:
            tool_input = json.loads(raw_json)
        except json.JSONDecodeError:
            continue
        if not isinstance(tool_input, dict):
            continue
        if tool_name == "WebFetch" and "url" not in tool_input:
            continue
        if tool_name == "WebSearch" and "query" not in tool_input:
            continue
        detected.append((tool_name, tool_input))
    return detected


def test_candidates_match_the_regex_spans_on_the_corpus() -> None:
    for text in _fuzz_corpus():
        assert list(_iter_web_tool_json_candidates(text)) == _old_candidates(text), text


def test_extracted_payloads_match_on_the_corpus() -> None:
    for text in _fuzz_corpus():
        old = _detected(_old_candidates(text))
        new = _detected(list(_iter_web_tool_json_candidates(text)))
        assert new == old, text


def test_nested_and_escaped_braces_keep_the_regex_verdict() -> None:
    """The equality contract, on the shapes a balanced scanner would change."""
    for text in (
        'WebSearch {"query": {"a": 1}}',
        'WebSearch {"query": "a}b"}',
        'WebFetch {"url": {"nested": 1}}',
        'WebSearch {"query": "x", "n": [1, {"b": 2}]}',
    ):
        old = _old_candidates(text)
        assert list(_iter_web_tool_json_candidates(text)) == old
        # Today's verdict on each of these is "no tool detected" (the first
        # `}` truncates the candidate and json.loads rejects it), and the
        # scanner keeps it.
        assert _detected(old) == []


def test_feed_matches_the_regex_extraction_on_plain_text() -> None:
    for text in _HAND_CORPUS:
        if "<|" in text or "●" in text:
            continue
        parser = HeuristicToolParser()
        parser._buffer = text
        filtered, tools = parser._extract_web_tool_json_calls()
        expected = _detected(_old_candidates(text))
        assert [(tool["name"], tool["input"]) for tool in tools] == expected, text
        assert filtered == ("" if expected else text), text


def test_the_pathological_brace_run_is_linear() -> None:
    """16-32 KB of "WebSearch" + unclosed braces: 0.75-3.5 s on the regex."""
    for kb in (16, 32):
        text = "WebSearch" + "{a" * (kb * 1024 // 2)
        started = time.perf_counter()
        assert list(_iter_web_tool_json_candidates(text)) == []
        elapsed_ms = (time.perf_counter() - started) * 1000
        assert elapsed_ms < 500, f"{kb} KB took {elapsed_ms:.0f} ms"


def test_a_held_buffer_is_scanned_linearly_per_delta() -> None:
    """The measured shape: a never-closing brace run fed delta by delta."""
    parser = HeuristicToolParser()
    chunk = "WebSearch" + "{a" * 2048
    started = time.perf_counter()
    for _ in range(4):
        parser.feed(chunk)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert elapsed_ms < 500
