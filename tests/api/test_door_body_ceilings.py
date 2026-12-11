"""P6: the model doors' body ceiling -- 16 MiB and 64 JSON levels.

INVESTIGATION-HOTPATH-PERFORMANCE §10.3/§10.4 and P12: there was no bound on
a model-door body. A depth-20,000 ``json.loads`` raised ``RecursionError``
inside FastAPI's parse and surfaced as a 500; a 250-deep tool schema raised in
the conversion's ``deepcopy``. The shared ingress guard refuses both -- and a
body over the 16 MiB raw-capture cap -- before parsing, in the door's own 400
envelope. Everything inside the ceilings must reach the door byte for byte,
so every existing 400/422 fixture keeps its exact body.
"""

import asyncio
import json
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from starlette.types import Message, Scope

from my_claude_code.api import inbound_body, wire_surfaces
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app
from tests.api.tool_change_bodies import (
    CLAUDE_CODE_UA,
    MARKER,
    missing_field_body,
    plain_body,
)

HEADERS = {"user-agent": CLAUDE_CODE_UA, "x-mcc-harness": "claude"}
TWO_MIB = 16 * 1024 * 1024


@pytest.fixture(scope="module")
def client():
    settings = Settings()
    settings.model = "opencode/test-model"
    app = create_test_app(settings, providers={"opencode": MagicMock()})
    with TestClient(app) as test_client:
        yield test_client


def _post_raw(client: TestClient, path: str, body: bytes) -> Any:
    return client.post(
        path,
        content=body,
        headers={**HEADERS, "content-type": "application/json"},
    )


def _anthropic_ceiling(response: Any, reason: str) -> None:
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    request_id = response.headers["request-id"]
    assert (
        response.content
        == json.dumps(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": f"body: {reason}",
                },
                "request_id": request_id,
            },
            separators=(",", ":"),
        ).encode()
    )


def _openai_ceiling(response: Any, reason: str) -> None:
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.headers["request-id"].startswith("req_")
    assert (
        response.content
        == json.dumps(
            {
                "error": {
                    "message": f"body: {reason}",
                    "type": "invalid_request_error",
                    "param": "body",
                    "code": None,
                }
            },
            separators=(",", ":"),
        ).encode()
    )


def _gemini_ceiling(response: Any, reason: str) -> None:
    assert response.status_code == 400
    assert response.headers["content-type"] == "application/json"
    assert response.headers["request-id"].startswith("req_")
    assert (
        response.content
        == json.dumps(
            {
                "error": {
                    "code": 400,
                    "message": f"body: {reason}",
                    "status": "INVALID_ARGUMENT",
                }
            },
            separators=(",", ":"),
        ).encode()
    )


ANTHROPIC_DOORS = ("/v1/messages", "/v1/messages/count_tokens")
OPENAI_DOORS = ("/v1/chat/completions", "/v1/responses")
#: The Gemini surface puts the model and the method in the path, so each
#: method a model body can arrive on is its own door path. 8.86.2's exact-path
#: membership did not cover any of them: a 250-deep ``responseSchema`` reached
#: pydantic's serialiser and answered ``Circular reference detected`` as a 500,
#: and the depth-20,000 parse error answered FastAPI's generic sentence.
GEMINI_DOORS = (
    "/v1beta/models/groq/test-model:generateContent",
    "/v1beta/models/groq/test-model:streamGenerateContent",
    "/v1beta/models/groq/test-model:countTokens",
)
ALL_DOORS = ANTHROPIC_DOORS + OPENAI_DOORS + GEMINI_DOORS


def _assert_ceiling(response: Any, path: str, reason: str) -> None:
    if path in OPENAI_DOORS:
        _openai_ceiling(response, reason)
    elif path in GEMINI_DOORS:
        _gemini_ceiling(response, reason)
    else:
        _anthropic_ceiling(response, reason)


def _deep_json(levels: int) -> bytes:
    return b"[" * levels + b"]" * levels


def test_the_ceiling_constants_are_the_documented_ones() -> None:
    assert inbound_body.MAX_MODEL_DOOR_BODY_BYTES == inbound_body.MAX_BODY_BYTES
    assert inbound_body.MAX_MODEL_DOOR_BODY_BYTES == TWO_MIB
    assert inbound_body.MAX_MODEL_DOOR_JSON_DEPTH == 64


@pytest.mark.parametrize("path", ALL_DOORS)
def test_a_body_over_16_mib_is_a_clean_400(client: TestClient, path: str) -> None:
    body = b'{"x":1}' + b" " * TWO_MIB
    assert len(body) > TWO_MIB

    _assert_ceiling(_post_raw(client, path, body), path, inbound_body._SIZE_REASON)


def test_exactly_16_mib_is_not_refused_by_the_size_ceiling(
    client: TestClient,
) -> None:
    """A body at the cap is inside the ceiling: it reaches the handler."""

    payload = json.dumps(plain_body()).encode()
    body = payload + b" " * (TWO_MIB - len(payload))
    assert len(body) == TWO_MIB

    response = _post_raw(client, "/v1/messages/count_tokens", body)

    assert response.status_code == 200
    assert set(response.json()) == {"input_tokens"}


@pytest.mark.parametrize("path", ALL_DOORS)
def test_depth_65_is_a_clean_400(client: TestClient, path: str) -> None:
    body = _deep_json(65)

    _assert_ceiling(_post_raw(client, path, body), path, inbound_body._DEPTH_REASON)


def test_depth_64_still_reaches_the_door(client: TestClient) -> None:
    """The ceiling is "deeper than 64": 64 levels are inside it."""

    inner: Any = []
    for _ in range(62):  # the object below is the 64th container
        inner = [inner]
    body = json.dumps({"x": inner}).encode()

    response = _post_raw(client, "/v1/messages", body)

    # The door's existing validation answer, not the ceiling's.
    assert response.status_code == 400
    message = response.json()["error"]["message"]
    assert inbound_body._DEPTH_REASON not in message
    assert "Field required" in message


def _gemini_schema_body(levels: int) -> bytes:
    """One ``:countTokens`` body whose ``responseSchema`` nests ``levels`` deep.

    Each level is two JSON containers (the schema object and its
    ``properties`` map), and the body adds the root plus ``contents``,
    ``contents[0]``, ``parts`` and ``parts[0]`` before it -- so a body at
    ``levels`` sits ``3 + 2 * levels`` containers deep, and 30 levels is the
    deepest one still inside the 64-level ceiling.
    """

    schema: dict[str, Any] = {"type": "object"}
    for _ in range(levels):
        schema = {"type": "object", "properties": {"n": schema}}
    return json.dumps(
        {
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {"responseSchema": schema},
        }
    ).encode()


def test_depth_64_still_reaches_the_gemini_door(client: TestClient) -> None:
    """A Gemini body inside the ceiling reaches the route, not the refusal."""

    response = _post_raw(
        client,
        "/v1beta/models/groq/test-model:countTokens",
        _gemini_schema_body(30),
    )

    assert response.status_code == 200
    assert set(response.json()) == {"totalTokens"}
    assert response.json()["totalTokens"] > 0


def test_a_depth_250_gemini_response_schema_is_a_clean_400(
    client: TestClient,
) -> None:
    """§10.3's shape on the door that had no ceiling: a 500, now the 400."""

    response = _post_raw(
        client,
        "/v1beta/models/groq/test-model:generateContent",
        _gemini_schema_body(250),
    )

    _gemini_ceiling(response, inbound_body._DEPTH_REASON)


def test_the_ceiling_guards_every_documented_model_door() -> None:
    """The ceiling's door set covers the four exact paths and the Gemini prefix."""

    for path in wire_surfaces.MODEL_DOOR_PATHS:
        assert inbound_body.is_model_door(path)
    for path in GEMINI_DOORS:
        assert inbound_body.is_model_door(path)


def test_a_deep_gemini_body_is_refused_by_the_guard_itself() -> None:
    """The ASGI guard, without a client: the prefix path is a model door."""

    body = _deep_json(65)

    _replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(
                "/v1beta/models/groq/test-model:generateContent",
                headers=((b"content-length", str(len(body)).encode()),),
            ),
            _receive_of([{"type": "http.request", "body": body, "more_body": False}]),
            path="/v1beta/models/groq/test-model:generateContent",
            method="POST",
            request_id="req_gemini_depth",
        )
    )

    assert refusal is not None
    assert refusal["error"]["code"] == 400
    assert refusal["error"]["status"] == "INVALID_ARGUMENT"
    assert inbound_body._DEPTH_REASON in refusal["error"]["message"]


def test_a_depth_250_tool_schema_is_a_clean_400(client: TestClient) -> None:
    schema: dict[str, Any] = {"type": "object"}
    for _ in range(250):
        schema = {"type": "object", "properties": {"n": schema}}
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        "tools": [{"name": "w", "input_schema": schema}],
    }

    response = _post_raw(client, "/v1/messages", json.dumps(body).encode())

    _anthropic_ceiling(response, inbound_body._DEPTH_REASON)


@pytest.mark.parametrize("path", ALL_DOORS)
def test_depth_20000_is_a_400_not_a_500(client: TestClient, path: str) -> None:
    """Today this is a RecursionError inside the door's json.loads -> 500."""

    response = _post_raw(client, path, _deep_json(20_000))

    assert response.status_code == 400
    _assert_ceiling(response, path, inbound_body._DEPTH_REASON)


def test_a_depth_20000_body_is_not_refused_on_a_non_door(client: TestClient) -> None:
    """The ceiling is the model doors' only; an admin route keeps its answers."""

    response = client.post(
        "/admin/api/something",
        content=_deep_json(200),
        headers={**HEADERS, "content-type": "application/json"},
    )

    assert response.status_code == 404


# --------------------------------------------------------------------------- #
# Existing error surfaces stay byte-identical


def test_a_missing_field_keeps_its_exact_anthropic_400(client: TestClient) -> None:
    for path in ANTHROPIC_DOORS:
        _anthropic_ceiling_body(
            _post_raw(client, path, json.dumps(missing_field_body()).encode()),
            "messages: Field required",
        )


def _anthropic_ceiling_body(response: Any, message: str) -> None:
    assert response.status_code == 400
    request_id = response.headers["request-id"]
    assert (
        response.content
        == json.dumps(
            {
                "type": "error",
                "error": {"type": "invalid_request_error", "message": message},
                "request_id": request_id,
            },
            separators=(",", ":"),
        ).encode()
    )


def test_a_missing_field_keeps_its_exact_openai_400(client: TestClient) -> None:
    body = {"model": "m", "note": f"{MARKER} note"}
    _openai_ceiling_body(
        _post_raw(client, "/v1/chat/completions", json.dumps(body).encode()),
        "messages: Field required",
    )


def _openai_ceiling_body(response: Any, message: str) -> None:
    assert response.status_code == 400
    assert (
        response.content
        == json.dumps(
            {
                "error": {
                    "message": message,
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": None,
                }
            },
            separators=(",", ":"),
        ).encode()
    )


def test_malformed_json_keeps_its_exact_400(client: TestClient) -> None:
    response = client.post(
        "/v1/messages",
        content=f'{{"model": "{MARKER}", '.encode(),
        headers={**HEADERS, "content-type": "application/json"},
    )

    _anthropic_ceiling_body(response, "body: JSON decode error")


def test_an_admin_route_keeps_fastapis_422(client: TestClient) -> None:
    response = client.get("/admin/api/requests?limit=not-a-number")

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail[0]["loc"] == ["query", "limit"]
    assert detail[0]["input"] == "not-a-number"


# --------------------------------------------------------------------------- #
# The ASGI guard itself


def _scope(
    path: str = "/v1/messages",
    *,
    method: str = "POST",
    headers: tuple[tuple[bytes, bytes], ...] = (),
) -> Scope:
    return cast(
        Scope,
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": list(headers),
            "client": None,
            "server": None,
        },
    )


def _receive_of(messages: list[Message], *, fail: str | None = None) -> Any:
    pending = list(messages)

    async def receive() -> Message:
        if fail is not None:
            raise AssertionError(fail)
        return pending.pop(0)

    return receive


def test_a_body_inside_the_ceiling_is_replayed_byte_for_byte() -> None:
    chunks: list[Message] = [
        {"type": "http.request", "body": b'{"model":', "more_body": True},
        {"type": "http.request", "body": b' "m"}', "more_body": False},
        {"type": "http.disconnect"},
    ]
    original = _receive_of(chunks)

    replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(headers=((b"transfer-encoding", b"chunked"),)),
            original,
            path="/v1/messages",
            method="POST",
            request_id="req_replay",
        )
    )

    assert refusal is None
    assert asyncio.run(replay()) == {
        "type": "http.request",
        "body": b'{"model": "m"}',
        "more_body": False,
    }
    # Once the replayed body is served, the connection's own messages flow.
    assert asyncio.run(replay()) == {"type": "http.disconnect"}


def test_a_large_deep_body_is_refused_through_the_thread_path() -> None:
    """Bodies over the inline threshold are checked on a worker thread."""

    body = _deep_json(100) + b" " * (300 * 1024)
    assert len(body) > inbound_body._DEPTH_CHECK_INLINE_BYTES

    _replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(headers=((b"content-length", str(len(body)).encode()),)),
            _receive_of([{"type": "http.request", "body": body, "more_body": False}]),
            path="/v1/messages",
            method="POST",
            request_id="req_threaded_depth",
        )
    )

    assert refusal is not None
    assert inbound_body._DEPTH_REASON in refusal["error"]["message"]


def test_a_declared_length_over_the_cap_is_refused_without_reading() -> None:
    receive = _receive_of([], fail="the guard read a body it had already refused")

    replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(headers=((b"content-length", str(TWO_MIB + 1).encode()),)),
            receive,
            path="/v1/chat/completions",
            method="POST",
            request_id="req_length",
        )
    )

    assert replay is receive
    assert refusal is not None
    assert refusal["error"]["param"] == "body"
    assert inbound_body._SIZE_REASON in refusal["error"]["message"]


def test_a_chunked_body_crossing_the_cap_is_refused() -> None:
    chunk = b"x" * (1024 * 1024)
    messages: list[Message] = [
        {"type": "http.request", "body": chunk, "more_body": True} for _ in range(17)
    ]
    messages.append({"type": "http.request", "body": b"", "more_body": False})

    _replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(headers=((b"transfer-encoding", b"chunked"),)),
            _receive_of(messages),
            path="/v1/responses",
            method="POST",
            request_id="req_chunked",
        )
    )

    assert refusal is not None
    assert inbound_body._SIZE_REASON in refusal["error"]["message"]


def test_a_request_without_body_framing_is_untouched() -> None:
    receive = _receive_of([], fail="a bodyless request must not be read")

    replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(),
            receive,
            path="/v1/messages",
            method="POST",
            request_id="req_bodyless",
        )
    )

    assert replay is receive
    assert refusal is None


@pytest.mark.parametrize(
    ("path", "method"),
    [
        ("/admin/api/requests", "POST"),
        ("/v1/models", "POST"),
        ("/v1/messages", "HEAD"),
        ("/v1/messages", "OPTIONS"),
    ],
)
def test_the_ceiling_is_only_for_model_door_posts(path: str, method: str) -> None:
    receive = _receive_of([], fail="a route outside the ceiling must not be read")

    replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(path, method=method, headers=((b"content-length", b"1"),)),
            receive,
            path=path,
            method=method,
            request_id="req_other",
        )
    )

    assert replay is receive
    assert refusal is None


def test_a_disconnect_while_reading_is_replayed_as_a_disconnect() -> None:
    messages: list[Message] = [
        {"type": "http.request", "body": b'{"a":', "more_body": True},
        {"type": "http.disconnect"},
    ]

    replay, refusal = asyncio.run(
        inbound_body.guard_model_door_body(
            _scope(headers=((b"transfer-encoding", b"chunked"),)),
            _receive_of(messages),
            path="/v1/messages",
            method="POST",
            request_id="req_gone",
        )
    )

    assert refusal is None
    assert asyncio.run(replay()) == {"type": "http.disconnect"}
