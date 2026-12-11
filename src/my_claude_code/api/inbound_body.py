"""The client's own inbound body, recorded beside the outbound one (8.8.0).

``LOG_RAW_API_PAYLOADS`` records the body MCC *sent upstream* -- and, on the
three OpenAI-shaped doors, a pydantic ``model_dump`` of the client's body with
``exclude_none=True``, which is not the client's bytes either: every explicit
``null`` it sent is gone and the key order is pydantic's. The client's octets
were stored nowhere at all. The user's decision of 2026-11-01 (question 5) is
that "raw input on both sides" must finally mean both sides, so this records
the inbound body as a second payload line, under the ``INBOUND_PAYLOAD [<id>]:``
prefix -- the same ``RAW_PAYLOAD`` marker as the outbound line, a different
word, so the Payloads box can say which side of the exchange a line belongs to.

Three properties matter and each shapes the code:

* **Only the model doors.** A dashboard poll, a static asset, a health check:
  none of them is a model request and none of them has a "prompt". Only the
  four paths a model body can arrive on are buffered.
* **Only while the setting is on.** With ``LOG_RAW_API_PAYLOADS`` off the
  middleware hands ``receive`` back untouched -- one attribute lookup per
  request and not one buffered byte -- so the equality with the previous
  release is a property of the code, not a measurement anyone has to trust.
* **A body is replayed, never consumed.** This wrapper returns every ASGI
  message unchanged after copying its chunk, so the app downstream reads
  exactly what arrived: a listener, not a reader.
"""

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any

from loguru import logger
from starlette.types import Message, Receive, Scope

from .model_door_errors import ValidationReason, model_door_validation_payload

#: The message prefix the raw sink recognises as a payload line. Kept in step
#: with ``config/logging_config._RAW_PAYLOAD_PREFIXES``.
PREFIX = "INBOUND_PAYLOAD ["

#: The four paths a model body can arrive on. The Gemini family's
#: ``/v1beta/models/<model>:<method>`` is matched by prefix, so one rule covers
#: ``:generateContent``, ``:streamGenerateContent`` and ``:countTokens``.
#: This is also the ceiling's door set -- one definition, so a door the raw
#: capture treats as a model request can never lack the ceiling.
MODEL_DOOR_PATHS: tuple[str, ...] = (
    "/v1/messages",
    "/v1/responses",
    "/v1/chat/completions",
    "/v1beta/models/",
)

#: One inbound body larger than this is recorded as a length and a digest
#: instead of being written. A model request carrying images is large, and a
#: body of megabytes inside one physical line is exactly what the reader's
#: ``LINE_LIMIT_BYTES`` has to refuse -- so the refusal is stated here, in the
#: file, where the box can explain it.
MAX_BODY_BYTES = 16 * 1024 * 1024

#: A model-door body larger than this is refused with the door's own 400
#: before it is parsed. One constant with the raw-capture cap above on
#: purpose: 16 MiB is the product's size limit for a model body, roughly ten
#: times the largest realistic request, and the ceiling exists so a body that
#: can only cause a multi-second parse (or a memory spike) never gets one.
MAX_MODEL_DOOR_BODY_BYTES = MAX_BODY_BYTES

#: The deepest JSON nesting a model-door body may carry. A real request nests
#: a handful of levels; the conversions' ``deepcopy`` and schema walks recurse
#: per level and fail far below the interpreter's recursion limit (a 250-deep
#: tool schema already raises), so the ceiling sits at 64 -- deep enough for
#: any genuine schema, shallow enough that everything below it converts.
MAX_MODEL_DOOR_JSON_DEPTH = 64

_SIZE_REASON = (
    "the request body is larger than the "
    f"{MAX_MODEL_DOOR_BODY_BYTES}-byte (16 MiB) limit"
)
_DEPTH_REASON = (
    f"the request body nests deeper than the {MAX_MODEL_DOOR_JSON_DEPTH}-level limit"
)

#: Above this size the ceiling's JSON parse runs on a worker thread. The
#: parse is 0.2-1 ms up to a quarter of a megabyte and 27 ms at the 1.5 MB
#: image body the hot path measured, so only the large bodies -- the same ones
#: this release keeps off the loop elsewhere -- pay a thread hop instead of
#: loop time.
_DEPTH_CHECK_INLINE_BYTES = 256 * 1024


def is_model_door(path: str) -> bool:
    """Whether a body arriving on this path is a model request's."""

    return path.startswith(MODEL_DOOR_PATHS)


def body_line(request_id: str, data: bytes) -> str:
    """One inbound body as one record, escaped as the raw sink escapes a line."""

    if len(data) > MAX_BODY_BYTES:
        digest = hashlib.sha256(data).hexdigest()
        return (
            f"{PREFIX}{request_id}]: OVERSIZE bytes={len(data)} sha256={digest} "
            f"(above the {MAX_BODY_BYTES // (1024 * 1024)} MB one line holds; the "
            "client's body is not shown)"
        )
    text = data.decode("utf-8", "surrogateescape")
    return (
        f"{PREFIX}{request_id}]: {text.replace(chr(13), '\\r').replace(chr(10), '\\n')}"
    )


def wrap_receive(
    receive: Callable[[], Awaitable[MutableMapping[str, Any]]],
    path: str,
    *,
    request_id: str,
    enabled: bool,
) -> Callable[[], Awaitable[MutableMapping[str, Any]]]:
    """A ``receive`` that records the inbound body while passing it through.

    Returns the caller's own function when nothing should be recorded, so the
    off case is the identity function and cannot drift from it.
    """

    if not enabled or not is_model_door(path):
        return receive

    parts: list[bytes] = []
    recorded = False

    async def watched() -> MutableMapping[str, Any]:
        nonlocal recorded
        message = await receive()
        if message.get("type") == "http.request" and not recorded:
            chunk = message.get("body", b"")
            if isinstance(chunk, bytes) and chunk:
                parts.append(chunk)
            if not message.get("more_body", False):
                recorded = True
                _record(request_id, b"".join(parts))
        return message

    return watched


def _record(request_id: str, data: bytes) -> None:
    """Write the line. Total by construction: a logging fault never fails a request."""

    if not data:
        return
    try:
        line = body_line(request_id, data)
    except Exception:  # pragma: no cover - a body that cannot be decoded
        return
    logger.debug("{}", line)


# --------------------------------------------------------------------------- #
# The model doors' body ceiling
#
# FastAPI parses a door body before any dependency runs, so a ceiling that
# needs to run "before parsing" has to sit outside the routing layer. The
# correlation middleware is that seam: it already owns the request id (every
# door's envelope can carry it) and it already wraps ``receive``. The guard
# reads the body once, checks it, and replays the same bytes to the app; every
# body inside the ceilings reaches the door exactly as before.
#
# The door set is the one above, prefix and all: the Gemini surface puts the
# model and the method in the path, and 8.86.2's exact-path membership left it
# outside the ceiling -- a 250-deep ``responseSchema`` reached pydantic's
# serialiser and answered ``Circular reference detected (depth exceeded)`` as a
# 500. One definition of "a model door" means the raw capture and the ceiling
# can no longer disagree about which paths carry a model body.


def _declares_body(scope: Scope) -> bool:
    """Whether the request's framing says a body follows.

    Without ``Content-Length`` or ``Transfer-Encoding`` there is no HTTP body
    to read, so the guard hands ``receive`` back untouched -- which is also
    what keeps the correlation tests' synthetic scopes (no body) untouched.
    """

    for name, _value in scope.get("headers", ()):
        lowered = name.lower()
        if lowered in (b"content-length", b"transfer-encoding"):
            return True
    return False


def _declared_content_length(scope: Scope) -> int | None:
    """The request's declared body length, when it is a usable integer."""

    for name, value in scope.get("headers", ()):
        if name.lower() != b"content-length":
            continue
        try:
            return int(value)
        except ValueError:
            return None
    return None


async def _read_request_body(
    receive: Receive,
) -> tuple[bytes, bool, Message | None]:
    """Read one HTTP body, stopping as soon as it crosses the size ceiling.

    Returns ``(body, oversized, terminal)``: the bytes read so far, whether
    the body crossed :data:`MAX_MODEL_DOOR_BODY_BYTES`, and a non-request ASGI
    message (a client disconnect) seen while reading.
    """

    parts: list[bytes] = []
    total = 0
    while True:
        message = await receive()
        if message.get("type") != "http.request":
            return b"".join(parts), False, message
        chunk = message.get("body", b"")
        if isinstance(chunk, bytes) and chunk:
            total += len(chunk)
            if total > MAX_MODEL_DOOR_BODY_BYTES:
                return b"".join(parts) + chunk, True, None
            parts.append(chunk)
        if not message.get("more_body", False):
            return b"".join(parts), False, None


def _replay_body(body: bytes, receive: Receive) -> Receive:
    """A ``receive`` that serves ``body`` and then the connection's own messages."""

    delivered = False

    async def replay() -> Message:
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


def _replay_disconnect(message: Message) -> Receive:
    """A ``receive`` that reports the disconnect seen while reading the body."""

    async def replay() -> Message:
        return message

    return replay


def _json_nesting_exceeds(body: bytes, limit: int) -> bool:
    """Whether ``body`` is JSON whose containers nest deeper than ``limit``.

    Parsed with the C scanner, so the check costs one parse of a body whose
    size is already capped. A body that is not JSON is not this guard's
    business -- the door's existing malformed-body answer stands -- while a
    ``RecursionError`` from the scanner *is* the too-deep answer: the
    interpreter's recursion limit is near a thousand containers, far past this
    ceiling, and today that error surfaces as a 500.
    """

    try:
        value = json.loads(body)
    except RecursionError:
        return True
    except ValueError:
        return False
    return _contains_nesting_deeper_than(value, limit)


def _contains_nesting_deeper_than(value: Any, limit: int) -> bool:
    """Whether ``value`` holds a container at the ``limit``-th nesting level.

    The recursion stops at the ceiling, so a body that parsed cannot raise
    here. Scalars add no level: a 64-container body holding only leaves is
    inside the ceiling.
    """

    if type(value) is dict:
        if limit <= 0:
            return True
        return any(
            _contains_nesting_deeper_than(item, limit - 1) for item in value.values()
        )
    if type(value) is list:
        if limit <= 0:
            return True
        return any(_contains_nesting_deeper_than(item, limit - 1) for item in value)
    return False


def _refusal(path: str, request_id: str, reason: str) -> dict[str, Any]:
    """The door's own 400 envelope for one ceiling refusal."""

    return model_door_validation_payload(
        path,
        [ValidationReason(path="body", reason=reason)],
        request_id=request_id,
    )


async def guard_model_door_body(
    scope: Scope,
    receive: Receive,
    *,
    path: str,
    method: str,
    request_id: str,
) -> tuple[Receive, dict[str, Any] | None]:
    """Apply a model door's body ceiling before FastAPI parses the body.

    A POST to a model door -- :data:`MODEL_DOOR_PATHS`, the same prefix set the
    raw capture above treats as a model request, Gemini's method-in-the-path
    surface included -- whose body is over :data:`MAX_MODEL_DOOR_BODY_BYTES`,
    or whose JSON nests deeper than :data:`MAX_MODEL_DOOR_JSON_DEPTH`, is
    answered with the door's own 400 envelope instead of being parsed. Every
    other body is replayed to the app byte for byte, and every other path or
    method is handed ``receive`` back unchanged.

    Returns ``(receive_for_app, refusal_payload)``: the payload is ``None``
    unless the request must be refused.
    """

    if method != "POST" or not is_model_door(path):
        return receive, None
    if not _declares_body(scope):
        return receive, None
    declared = _declared_content_length(scope)
    if declared is not None and declared > MAX_MODEL_DOOR_BODY_BYTES:
        return receive, _refusal(path, request_id, _SIZE_REASON)
    body, oversized, terminal = await _read_request_body(receive)
    if terminal is not None:
        return _replay_disconnect(terminal), None
    if oversized:
        return receive, _refusal(path, request_id, _SIZE_REASON)
    too_deep = (
        await asyncio.to_thread(_json_nesting_exceeds, body, MAX_MODEL_DOOR_JSON_DEPTH)
        if len(body) > _DEPTH_CHECK_INLINE_BYTES
        else _json_nesting_exceeds(body, MAX_MODEL_DOOR_JSON_DEPTH)
    )
    if too_deep:
        return receive, _refusal(path, request_id, _DEPTH_REASON)
    return _replay_body(body, receive), None
