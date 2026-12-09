"""L-01: ``web_fetch`` extraction runs off the event loop, with identical output.

INVESTIGATION-LOOP-BLOCKERS L-01: after the body read's last ``await`` the
handler decoded the bytes, fed ``HTMLTextParser`` and called trafilatura --
2.5-3.8 s for one 2 MiB page, 354 ms of it the parser, with no yield in
between. The work now runs in ``asyncio.to_thread``; these tests prove the
answer is byte-identical to the inline path and that the extraction function
really is on a non-loop thread.
"""

import contextlib
import re
import threading
from collections.abc import AsyncIterator, Callable

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from my_claude_code.api.web_tools import fetch_extract, outbound
from my_claude_code.api.web_tools.constants import _MAX_FETCH_CHARS
from my_claude_code.api.web_tools.parsers import HTMLTextParser
from tests.support.ddg_harness import methods

LOOPBACK = methods.LOOPBACK_EGRESS
TRAFILATURA = fetch_extract.EXTRACTOR_TRAFILATURA
BASIC = "basic"

TWO_MIB = 2 * 1024 * 1024
#: The fetch reads at most 2 MiB, so a fixture must stay under the cap or the
#: comparison would be against bytes the handler never saw.
PAGE_TARGET = TWO_MIB - 8_192


def _table_page() -> bytes:
    """A table-heavy page close to 2 MiB."""

    parts = [
        "<!DOCTYPE html><html><head><title>Big table</title></head><body><article>"
        "<h1>Rows and rows</h1><table>"
    ]
    index = 0
    size = sum(len(part) for part in parts)
    while size < PAGE_TARGET:
        row = (
            f"<tr><td>row {index}</td><td>{index * 7}</td>"
            f"<td>measured value {index} units</td></tr>"
        )
        parts.append(row)
        size += len(row)
        index += 1
    parts.append("</table></article></body></html>")
    return "".join(parts).encode("utf-8")


def _text_page() -> bytes:
    """A text-heavy page close to 2 MiB."""

    parts = [
        "<!DOCTYPE html><html><head><title>Long prose</title></head><body><article>"
    ]
    index = 0
    size = sum(len(part) for part in parts)
    while size < PAGE_TARGET:
        paragraph = (
            f"<p>Paragraph {index} explains that storage is the hinge of the "
            "transition, and that the curve bends because the operator <a "
            f'href="https://example.org/{index}">measured it</a> carefully.'
            "</p>"
        )
        parts.append(paragraph)
        size += len(paragraph)
        index += 1
    parts.append("</article></body></html>")
    return "".join(parts).encode("utf-8")


@contextlib.asynccontextmanager
async def _loopback(
    body: bytes, content_type: str = "text/html; charset=utf-8"
) -> AsyncIterator[str]:
    """Serve ``body`` at a loopback URL and yield that URL."""

    async def handle(_request: web.Request) -> web.Response:
        response = web.Response(body=body)
        response.headers["Content-Type"] = content_type
        return response

    app = web.Application()
    app.router.add_get("/{tail:.*}", handle)
    server = TestServer(app, host="127.0.0.1")
    await server.start_server()
    try:
        yield f"http://127.0.0.1:{server.port}/page"
    finally:
        await server.close()


def _reference(
    body: bytes,
    encoding: str,
    final_url: str,
    extractor: str,
    max_chars: int,
) -> tuple[dict[str, str], str, bool]:
    """The extraction exactly as the handler ran it inline before 8.86.2."""

    text = body.decode(encoding, errors="replace")
    parser = HTMLTextParser()
    parser.feed(text)
    title = parser.title or final_url
    data, extractor_used, truncated = fetch_extract.text_detail_for(
        text,
        "\n".join(parser.text_parts),
        extractor=extractor,
        max_chars=max_chars,
    )
    return (
        {
            "url": final_url,
            "title": title,
            "media_type": "text/plain",
            "data": data,
        },
        extractor_used,
        truncated,
    )


@pytest.mark.asyncio
async def test_a_two_megabyte_table_page_is_byte_identical() -> None:
    body = _table_page()
    assert PAGE_TARGET <= len(body) < TWO_MIB

    async with _loopback(body) as url:
        payload, extractor_used, truncated = await outbound._run_web_fetch_detail(
            url, LOOPBACK, extractor=TRAFILATURA, max_chars=_MAX_FETCH_CHARS
        )

    assert (payload, extractor_used, truncated) == _reference(
        body, "utf-8", url, TRAFILATURA, _MAX_FETCH_CHARS
    )
    assert payload["title"] == "Big table"
    assert payload["media_type"] == "text/plain"


@pytest.mark.asyncio
async def test_a_two_megabyte_text_page_is_byte_identical_and_truncated() -> None:
    body = _text_page()
    assert PAGE_TARGET <= len(body) < TWO_MIB

    async with _loopback(body) as url:
        payload, extractor_used, truncated = await outbound._run_web_fetch_detail(
            url, LOOPBACK, extractor=TRAFILATURA, max_chars=_MAX_FETCH_CHARS
        )

    expected, expected_extractor, expected_truncated = _reference(
        body, "utf-8", url, TRAFILATURA, _MAX_FETCH_CHARS
    )
    assert (payload, extractor_used, truncated) == (
        expected,
        expected_extractor,
        expected_truncated,
    )
    assert extractor_used == TRAFILATURA
    assert truncated is True
    assert re.search(
        rf"\[web_fetch: truncated to {_MAX_FETCH_CHARS} of \d+ characters extracted\]$",
        payload["data"],
    )


@pytest.mark.asyncio
async def test_the_basic_extractor_is_identical_too() -> None:
    body = _table_page()

    async with _loopback(body) as url:
        payload, extractor_used, truncated = await outbound._run_web_fetch_detail(
            url, LOOPBACK, extractor=BASIC, max_chars=_MAX_FETCH_CHARS
        )

    expected, expected_extractor, expected_truncated = _reference(
        body, "utf-8", url, BASIC, _MAX_FETCH_CHARS
    )
    assert (payload, extractor_used, truncated) == (
        expected,
        expected_extractor,
        expected_truncated,
    )
    assert extractor_used == BASIC


@pytest.mark.asyncio
async def test_the_extraction_runs_on_a_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parser and the extractor must not run on the event loop's thread."""

    loop_thread = threading.current_thread()
    threads: list[threading.Thread] = []

    real_text_detail_for: Callable[..., tuple[str, str, bool]] = (
        fetch_extract.text_detail_for
    )

    def record_extraction(*args, **kwargs):
        threads.append(threading.current_thread())
        return real_text_detail_for(*args, **kwargs)

    real_parser = outbound.HTMLTextParser

    class RecordingParser(real_parser):
        def feed(self, data: str) -> None:
            threads.append(threading.current_thread())
            super().feed(data)

    monkeypatch.setattr(fetch_extract, "text_detail_for", record_extraction)
    monkeypatch.setattr(outbound, "HTMLTextParser", RecordingParser)

    body = _table_page()[:200_000]
    async with _loopback(body) as url:
        payload, _extractor_used, _truncated = await outbound._run_web_fetch_detail(
            url, LOOPBACK, extractor=BASIC, max_chars=_MAX_FETCH_CHARS
        )

    assert payload["data"]
    assert threads, "neither the parser nor the extractor ran"
    assert all(thread is not loop_thread for thread in threads)
