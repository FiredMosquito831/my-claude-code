"""OpenAI-compatible media endpoints.

7.60.0: ``POST /v1/images/generations``. 7.61.0: ``POST /v1/images/edits`` --
multipart (``image`` / ``image[]``, ``mask``) or the JSON variant
(``images: [{image_url}]``).

Both route on the Image rail (``MODEL_IMAGE`` + ``MODEL_IMAGE_FALLBACKS``,
minus ``MODEL_IMAGE_PAUSED``) through the media executor -- a separate copy of
the chat executor's rules with its own health books. Every request takes a
runtime lease like the chat surfaces, so graceful shutdown drains it, and
writes one request-log row.

A non-streaming request is answered only once a model has produced the whole
answer, so any failure before that falls back invisibly. A streaming request
commits on the first forwarded event; an upstream failure after that ends the
stream with an OpenAI ``error`` event. Since 7.95.0 a streamed image or speech
request on a rail where no candidate declares a stream is served whole and
answered as one final SSE event, and a buffered answer whose client hung up
before it was sent is logged ``cancelled`` (still priced: the host billed it).

Uploads are parsed by Starlette's form parser, which spools a file to disk
above the multipart library's own threshold (user decision 10: the library
default) and writes rolled-over files from a worker thread. They are hashed
off the loop, streamed to the upstream from the spooled copy, and closed when
the request is finished with them. ``MEDIA_UPLOAD_MAX_MB`` (7.95.0, default 0 =
no limit) refuses a larger file with 413 before any provider is asked.
"""

import asyncio
import dataclasses
import functools
import hashlib
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import IO, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response
from loguru import logger
from starlette.datastructures import FormData, UploadFile

from my_claude_code.application.errors import ApplicationError
from my_claude_code.application.execution import route_execution_policy
from my_claude_code.application.litellm_model_map import LiteLLMCatalogue
from my_claude_code.application.media.capabilities import (
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.executor import (
    MediaExecutor,
    media_route_health_registry,
)
from my_claude_code.application.media.ports import (
    MediaProviderResolver,
    MediaRuntimePort,
)
from my_claude_code.application.media.rails import (
    MediaRouter,
    chat_probe_candidates,
    rail_refs,
)
from my_claude_code.application.media.request import (
    MediaChunk,
    MediaPlan,
    MediaRail,
    MediaRequest,
    MediaResponse,
    MediaUpload,
    validate_idempotency_key,
)
from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.application.openrouter_live import LiveCatalogue
from my_claude_code.application.ports import RequestRuntimeLease
from my_claude_code.config.mcp_media import (
    MCP_MEDIA_DIAGNOSTICS_HEADER,
    MCP_MEDIA_INLINE_IMAGES_HEADER,
)
from my_claude_code.config.media_overrides import (
    MediaOverridesDocument,
    current_media_overrides,
    merged_capability_overrides,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_IMAGE_VARIATION,
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    effective_surfaces_for,
)
from my_claude_code.config.model_refs import parse_model_name, parse_provider_type
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.settings import Settings
from my_claude_code.core.diagnostics import safe_exception_message
from my_claude_code.core.failures import (
    ExecutionFailure,
    FailureKind,
    failure_kind,
    find_execution_failure,
)
from my_claude_code.core.media_outputs import MediaOutputs, sse_error_frame
from my_claude_code.core.openai_common.errors import (
    openai_error_payload,
    openai_error_type_for_failure,
)
from my_claude_code.core.openai_images import (
    images_answer_events,
    parse_images_response,
    parse_images_stream,
)
from my_claude_code.core.openai_speech import (
    parse_speech_response,
    parse_speech_stream,
    speech_answer_events,
)
from my_claude_code.core.openai_transcriptions import (
    parse_transcription_response,
    parse_transcription_stream,
    wav_file_seconds,
)
from my_claude_code.core.request_log import store_from_settings_off_loop

from .dependencies import (
    get_services,
    get_settings,
    require_proxy_auth,
    resolve_provider,
)
from .media_answer_fetch import inline_url_pictures
from .media_capture import (
    MEDIA_PROTOCOL_OPENAI,
    MediaCapture,
    openai_media_protocol,
)
from .model_admin import models_dev_entry_lookup
from .ports import ApiServices
from .request_ids import get_request_id
from .response_streams import ManagedStreamingResponse, bind_response_lifetime
from .wire_surfaces import (
    AUDIO_GENERATIONS_ENDPOINT,
    AUDIO_SOUND_EFFECTS_ENDPOINT,
    AUDIO_SPEECH_ENDPOINT,
    AUDIO_TRANSCRIPTIONS_ENDPOINT,
    AUDIO_TRANSLATIONS_ENDPOINT,
    AUDIO_VOICES_ENDPOINT,
    IMAGES_EDITS_ENDPOINT,
    IMAGES_GENERATIONS_ENDPOINT,
    IMAGES_VARIATIONS_ENDPOINT,
    OCR_ENDPOINT,
)

router = APIRouter()

#: Bytes hashed per worker-thread read of an uploaded file.
_HASH_CHUNK_BYTES = 1024 * 1024
#: ``MEDIA_UPLOAD_MAX_MB``'s unit.
_BYTES_PER_MB = 1024 * 1024

Cleanup = Callable[[], Awaitable[None]]
#: How a buffered (non-streaming) answer is turned into the client's response.
#: ``_complete_response`` by default; the Video rail answers with its job.
Complete = Callable[
    [
        MediaChunk,
        AsyncIterator[MediaChunk],
        RequestRuntimeLease,
        MediaCapture,
        Callable[[MediaResponse], MediaOutputs],
    ],
    Awaitable[Response],
]


async def _nothing_to_clean() -> None:
    return None


def _error_response(
    status_code: int, message: str, kind: FailureKind | ExecutionFailure
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=openai_error_payload(
            message=message, error_type=openai_error_type_for_failure(kind)
        ),
    )


def _invalid(message: str) -> JSONResponse:
    return _error_response(400, message, FailureKind.INVALID_REQUEST)


def _failure_response(exc: BaseException) -> JSONResponse:
    """The OpenAI error envelope for whatever ended the route."""
    execution = find_execution_failure(exc)
    if execution is not None:
        return _error_response(execution.status_code, execution.message, execution)
    if isinstance(exc, ApplicationError):
        # As an ExecutionFailure, so a 404 reads as not_found_error the way
        # the chat surfaces' own mapping reads it.
        as_failure = ExecutionFailure(
            kind=exc.kind,
            status_code=exc.status_code,
            message=exc.message,
            retryable=False,
        )
        return _error_response(exc.status_code, exc.message, as_failure)
    kind = failure_kind(exc) or FailureKind.UPSTREAM
    return _error_response(502, safe_exception_message(exc), kind)


def _expired_response(message: str) -> JSONResponse:
    """A job's finished file the host no longer holds (``video_expired``)."""
    payload = openai_error_payload(message=message, error_type="not_found_error")
    payload["error"]["code"] = "video_expired"
    return JSONResponse(status_code=404, content=payload)


@dataclass(frozen=True, slots=True)
class MediaWire:
    """How the client that asked speaks: its log protocol and its error envelope.

    OpenAI's by default (``OPENAI_WIRE``). The Gemini surface (7.65.0) routes
    onto the same rails with the same functions and answers every failure in
    Google's envelope instead; nothing else about a request differs.
    """

    protocol: str
    #: ``(status, message, kind)`` -> the error answer.
    error: Callable[[int, str, FailureKind | ExecutionFailure], JSONResponse]
    #: Whatever ended the route -> the error answer.
    failure: Callable[[BaseException], JSONResponse]
    #: A job's file the host no longer holds -> the 404 answer.
    expired: Callable[[str], JSONResponse]


OPENAI_WIRE = MediaWire(
    protocol=MEDIA_PROTOCOL_OPENAI,
    error=_error_response,
    failure=_failure_response,
    expired=_expired_response,
)


def _commit_error_frames(exc: BaseException) -> Sequence[bytes]:
    execution = find_execution_failure(exc)
    kind: FailureKind | ExecutionFailure = (
        execution
        if execution is not None
        else (failure_kind(exc) or FailureKind.UPSTREAM)
    )
    return (
        sse_error_frame(
            safe_exception_message(exc), openai_error_type_for_failure(kind)
        ),
    )


def _throttle_lookup(resolver: MediaProviderResolver):
    def lookup(provider_id: str) -> float | None:
        try:
            return resolver(provider_id).throttle_remaining()
        except Exception:
            return None

    return lookup


def _executor(
    lease: RequestRuntimeLease, resolver: MediaProviderResolver
) -> MediaExecutor:
    settings = lease.settings
    return MediaExecutor(
        resolver,
        policy=route_execution_policy(settings),
        health=media_route_health_registry(settings),
        retry_first=settings.fallback_retry_first,
        provider_lookup=_throttle_lookup(resolver),
        chat_provider_resolver=lambda provider_id: resolve_provider(
            provider_id, lease=lease
        ),
    )


async def _read_json_object(request: Request) -> Mapping[str, Any] | None:
    try:
        payload = await request.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    return {str(key): value for key, value in payload.items()}


def _measure(file: IO[bytes]) -> tuple[str, int, float | None]:
    """Runs in a worker thread: SHA-256, size and WAV length of one upload."""
    digest = hashlib.sha256()
    size = 0
    file.seek(0)
    while chunk := file.read(_HASH_CHUNK_BYTES):
        digest.update(chunk)
        size += len(chunk)
    file.seek(0)
    header = file.read(_HASH_CHUNK_BYTES)
    file.seek(0)
    return digest.hexdigest(), size, wav_file_seconds(header)


async def _uploads_from_form(
    form: FormData,
) -> tuple[dict[str, Any], tuple[MediaUpload, ...]]:
    """Split a parsed form into its text fields and its measured uploads."""
    fields: dict[str, Any] = {}
    uploads: list[MediaUpload] = []
    for name, value in form.multi_items():
        if isinstance(value, UploadFile):
            sha256, size, seconds = await asyncio.to_thread(_measure, value.file)
            uploads.append(
                MediaUpload(
                    field=name,
                    filename=value.filename or name,
                    content_type=value.content_type or "application/octet-stream",
                    size=size,
                    sha256=sha256,
                    file=value.file,
                    audio_seconds=seconds,
                )
            )
            continue
        if name in fields:
            existing = fields[name]
            fields[name] = (
                [*existing, value] if isinstance(existing, list) else [existing, value]
            )
        else:
            fields[name] = value
    return fields, tuple(uploads)


def _stream_flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return value is True


def _diagnostics_asked(request: Request) -> bool:
    """Whether the caller opted into ``x-mcc-*`` diagnostics headers (Q2=(a))."""
    value = request.headers.get(MCP_MEDIA_DIAGNOSTICS_HEADER, "")
    return value.strip().lower() in {"1", "true", "yes"}


def _extract_idempotency_key(
    request: Request,
) -> tuple[str | None, JSONResponse | None]:
    """Validate optional ``Idempotency-Key`` pass-through header (Q8=(a))."""
    if "idempotency-key" not in request.headers:
        return None, None
    try:
        return validate_idempotency_key(request.headers.get("idempotency-key")), None
    except ValueError as exc:
        return None, _invalid(str(exc))


async def _attach_diagnostics_headers(
    response: Response,
    capture: MediaCapture,
    *,
    outputs: MediaOutputs | None = None,
    price: bool = True,
) -> Response:
    diag = await asyncio.to_thread(
        capture.diagnostic_headers, outputs=outputs, price=price
    )
    for key, val in diag.items():
        response.headers[key] = val
    return response


async def _serve(
    request: Request,
    services: ApiServices,
    media_request: MediaRequest,
    *,
    endpoint: str,
    cleanup: Cleanup = _nothing_to_clean,
    complete: Complete | None = None,
    wire: MediaWire = OPENAI_WIRE,
) -> Response:
    """Plan, execute and answer one media request; ``cleanup`` runs once at the end.

    ``complete`` answers a buffered request (default ``_complete_response``);
    it must release the lease and finish the capture, as the default does.
    ``wire`` is the client's protocol: the row's ``protocol`` and the
    envelope a failure before the answer is worded in.
    """
    request_id = get_request_id(request)
    diagnostics = _diagnostics_asked(request)
    media = services.media
    if media is None:
        await cleanup()
        return wire.error(
            503,
            "Media routing is not available in this server.",
            FailureKind.UNAVAILABLE,
        )
    lease: RequestRuntimeLease | None = None
    capture: MediaCapture | None = None
    one_event = False
    try:
        lease = await services.requests.acquire()
        settings = lease.settings
        # Resolve the request log before ``MediaCapture`` does: the first
        # media request of a process constructs the store, and that
        # construction belongs on a worker, not the loop (L-06/R8).
        await store_from_settings_off_loop(settings)
        capture = MediaCapture(
            settings,
            request_id=request_id,
            endpoint=endpoint,
            request=media_request,
            headers=request.headers,
            protocol=(
                openai_media_protocol(media_request.operation)
                if wire is OPENAI_WIRE
                else wire.protocol
            ),
            client_gone=request.is_disconnected,
        )
        _check_upload_sizes(settings, media_request.uploads)
        plan = MediaRouter(
            settings, probe_candidates=lambda: chat_probe_candidates(settings)
        ).plan(media_request)
        capture.set_plan(plan)
        if _answer_stream_from_whole(media_request, plan):
            # 7.95.0 (user decision 12): nothing on this rail declares a
            # stream, so the request is served whole -- its stream flags not
            # forwarded -- and answered as one final SSE event.
            plan, withheld = _whole_answer_plan(plan, media_request)
            capture.withheld(withheld)
            one_event = True
        stream = _executor(lease, media.resolver(settings)).execute(
            plan,
            request_id=request_id,
            on_attempt=capture.on_attempt,
            on_attempt_result=capture.record_attempt_result,
            commit_error_frames=_commit_error_frames,
        )
        first = await anext(stream)
    except StopAsyncIteration as exc:
        if lease is not None:
            await lease.release()
        if capture is not None:
            await capture.finish("error", error=exc)
        await cleanup()
        return wire.error(
            502, "The provider returned an empty answer.", FailureKind.UPSTREAM
        )
    except Exception as exc:
        if lease is not None:
            await lease.release()
        if capture is not None:
            await capture.finish("error", error=exc)
        await cleanup()
        return wire.failure(exc)
    except BaseException:
        if lease is not None:
            await lease.release()
        if capture is not None:
            await capture.finish("cancelled")
        await cleanup()
        raise

    if one_event:
        try:
            response = await _complete_as_one_event(
                first,
                stream,
                lease,
                capture,
                _parser_for(media_request),
                operation=media_request.operation,
            )
            if diagnostics:
                await _attach_diagnostics_headers(response, capture)
            return response
        finally:
            await cleanup()
    if not media_request.stream:
        answer = _complete_response if complete is None else complete
        try:
            response = await answer(
                first, stream, lease, capture, _parser_for(media_request)
            )
            if diagnostics:
                await _attach_diagnostics_headers(response, capture)
            return response
        finally:
            await cleanup()
    first_content_type = (
        first.content_type if isinstance(first, MediaResponse) else None
    )
    stream_media_type = (
        first_content_type
        if first_content_type and media_request.operation == MEDIA_OPERATION_SPEECH
        else "text/event-stream"
    )
    response = ManagedStreamingResponse(
        _stream_body(
            first,
            stream,
            capture,
            cleanup,
            _stream_parser_for(media_request, content_type=first_content_type),
            content_type=stream_media_type,
        ),
        media_type=stream_media_type,
    )
    if diagnostics:
        stream_outputs = (
            _with_leaf_measures(MediaOutputs(), first)
            if isinstance(first, MediaResponse)
            else None
        )
        await _attach_diagnostics_headers(
            response, capture, outputs=stream_outputs, price=False
        )
    bound = await bind_response_lifetime(response, lease.release)
    assert isinstance(bound, Response)
    return bound


@router.post(IMAGES_GENERATIONS_ENDPOINT)
async def create_image(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Generate images through the Image rail (OpenAI ``images.generate``)."""
    payload = await _read_json_object(request)
    if payload is None:
        return _invalid("The request body must be a JSON object.")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _invalid("'prompt' is required and must be a string.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        rail=MediaRail.IMAGE,
        model=str(payload.get("model") or ""),
        body={key: value for key, value in payload.items() if key != "model"},
        stream=payload.get("stream") is True,
        idempotency_key=idempotency_key,
    )
    media_request, complete = _with_inline_pictures(request, services, media_request)
    return await _serve(
        request,
        services,
        media_request,
        endpoint=IMAGES_GENERATIONS_ENDPOINT,
        complete=complete,
    )


async def _read_multipart_form(request: Request) -> FormData:
    """Parse multipart form data, normalizing mixed-case RFC 2045 media types.

    Starlette matches ``multipart/form-data`` case-sensitively inside
    ``Request.form()``; lowercasing only the type/subtype leaves the boundary
    case intact while preserving Starlette's parser limits and cleanup.
    """
    content_type = request.headers.get("content-type", "")
    if content_type.startswith("multipart/form-data"):
        return await request.form()
    head, sep, rest = content_type.partition(";")
    normalized = f"{head.lower()}{sep}{rest}".encode("latin-1")
    new_headers = [
        (key, normalized if key.lower() == b"content-type" else value)
        for key, value in request.scope["headers"]
    ]
    patched = Request({**request.scope, "headers": new_headers}, request.receive)
    return await patched.form()


@router.post(IMAGES_EDITS_ENDPOINT)
async def edit_image(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Edit images through the Image rail (OpenAI ``images.edit``)."""
    content_type = request.headers.get("content-type", "")
    if content_type.lower().startswith("multipart/form-data"):
        form = await _read_multipart_form(request)

        async def close_form() -> None:
            await form.close()

        try:
            fields, uploads = await _uploads_from_form(form)
        except BaseException:
            await close_form()
            raise
        prompt = fields.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            await close_form()
            return _invalid("'prompt' is required and must be a string.")
        if not any(upload.field.startswith("image") for upload in uploads):
            await close_form()
            return _invalid("An 'image' file is required to edit an image.")
        idempotency_key, bad_key = _extract_idempotency_key(request)
        if bad_key is not None:
            await close_form()
            return bad_key
        media_request = MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_EDIT,
            rail=MediaRail.IMAGE,
            model=str(fields.get("model") or ""),
            body={key: value for key, value in fields.items() if key != "model"},
            stream=_stream_flag(fields.get("stream")),
            uploads=uploads,
            idempotency_key=idempotency_key,
        )
        media_request, complete = _with_inline_pictures(
            request, services, media_request
        )
        return await _serve(
            request,
            services,
            media_request,
            endpoint=IMAGES_EDITS_ENDPOINT,
            cleanup=close_form,
            complete=complete,
        )
    payload = await _read_json_object(request)
    if payload is None:
        return _invalid(
            "The request body must be multipart/form-data or a JSON object."
        )
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _invalid("'prompt' is required and must be a string.")
    if not payload.get("images"):
        return _invalid("'images' is required to edit an image.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        rail=MediaRail.IMAGE,
        model=str(payload.get("model") or ""),
        body={key: value for key, value in payload.items() if key != "model"},
        stream=payload.get("stream") is True,
        idempotency_key=idempotency_key,
    )
    media_request, complete = _with_inline_pictures(request, services, media_request)
    return await _serve(
        request,
        services,
        media_request,
        endpoint=IMAGES_EDITS_ENDPOINT,
        complete=complete,
    )


@router.post(IMAGES_VARIATIONS_ENDPOINT)
async def create_image_variation(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Create image variations through the Image rail (OpenAI ``images.create_variation``)."""
    content_type = request.headers.get("content-type", "")
    if not content_type.lower().startswith("multipart/form-data"):
        return _invalid(
            "The request body must be multipart/form-data with an 'image' file."
        )
    form = await _read_multipart_form(request)

    async def close_form() -> None:
        await form.close()

    try:
        fields, uploads = await _uploads_from_form(form)
    except BaseException:
        await close_form()
        raise
    if not any(upload.field.startswith("image") for upload in uploads):
        await close_form()
        return _invalid("An 'image' file is required to create an image variation.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        await close_form()
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_VARIATION,
        rail=MediaRail.IMAGE,
        model=str(fields.get("model") or ""),
        body={key: value for key, value in fields.items() if key != "model"},
        stream=_stream_flag(fields.get("stream")),
        uploads=uploads,
        idempotency_key=idempotency_key,
    )
    media_request, complete = _with_inline_pictures(request, services, media_request)
    return await _serve(
        request,
        services,
        media_request,
        endpoint=IMAGES_VARIATIONS_ENDPOINT,
        cleanup=close_form,
        complete=complete,
    )


def _inline_pictures_asked(request: Request) -> bool:
    value = request.headers.get(MCP_MEDIA_INLINE_IMAGES_HEADER, "")
    return value.strip().lower() in {"1", "true", "yes"}


def _with_inline_pictures(
    request: Request, services: ApiServices, media_request: MediaRequest
) -> tuple[MediaRequest, Complete | None]:
    """The request and its answer step, for a client that wants bytes (7.99.0).

    ``MCP_MEDIA_INLINE_IMAGES_HEADER`` -- sent by ``mcc-mcp``, opt-in for any
    client -- asks for every picture as ``b64_json``. A picture the provider
    answered with only a link to is downloaded by MCC with the answering key,
    through its own proxy leg, by the download the Gemini image door already
    uses, and with that door's ``MEDIA_FALLBACK_ON_UNDOWNLOADABLE`` meaning:
    on, inside the attempt (a failed download falls back); off, after the
    answer committed (a failed download is this client's error). No new retry
    or fallback rule (IV.8). Without the header, or for a streamed request,
    the request and its answer are exactly what they were.
    """

    if media_request.stream or not _inline_pictures_asked(request):
        return media_request, None
    if services.requests.current_settings().media_fallback_on_undownloadable:
        return dataclasses.replace(media_request, inline_urls=True), None
    media = services.media
    if media is None:
        return media_request, None
    return media_request, _inlining_complete(media)


def _inlining_complete(media: MediaRuntimePort) -> Complete:
    """Answer a buffered images request with every picture inline."""

    async def complete(
        first: MediaChunk,
        rest: AsyncIterator[MediaChunk],
        lease: RequestRuntimeLease,
        capture: MediaCapture,
        parse: Callable[[MediaResponse], MediaOutputs],
    ) -> Response:
        try:
            try:
                async for _extra in rest:
                    pass
                if not isinstance(first, MediaResponse):
                    raise ExecutionFailure(
                        kind=FailureKind.UPSTREAM,
                        status_code=502,
                        message="The provider streamed an answer that was not asked for.",
                        retryable=False,
                    )
                answer = await inline_url_pictures(
                    media, lease.settings, capture, first
                )
                outputs: MediaOutputs = await asyncio.to_thread(parse, answer)
            finally:
                await lease.release()
        except Exception as exc:
            await capture.finish("error", error=exc)
            return _failure_response(exc)
        except BaseException:
            await capture.finish("cancelled")
            raise
        # ``success``, or ``cancelled`` if the client already hung up (7.95.0).
        await capture.finish_answered(outputs)
        return Response(
            content=answer.body,
            status_code=answer.status_code,
            media_type=answer.content_type or "application/json",
        )

    return complete


def _parse_images(response: MediaResponse) -> MediaOutputs:
    return _with_leaf_measures(parse_images_response(response.body), response)


def _with_leaf_measures(outputs: MediaOutputs, response: MediaResponse) -> MediaOutputs:
    """What the leaf measured while translating a native answer.

    Only a translated answer carries any: a Gemini native answer (token usage
    its body cannot hold, raw PCM's length, fields its surface did not take),
    and since 8.14.0 a Mistral tool answer (the chat usage block, the prose
    around the tool call, the fields a chat call has no place for). Every
    other answer comes back unchanged -- all three are empty on it.
    """
    changes: dict[str, Any] = {}
    if response.usage is not None:
        # The leaf's usage is the whole measurement; a transcript's body may
        # carry only its three counters (7.69.0: the leaf adds the audio part
        # the host itemised, which the client's answer never shows).
        measured = {str(key): value for key, value in response.usage.items()}
        merged = {**(outputs.usage or {}), **measured}
        if merged != outputs.usage:
            changes["usage"] = merged
    if outputs.audio_seconds is None and response.audio_seconds is not None:
        changes["audio_seconds"] = response.audio_seconds
    if response.not_forwarded:
        changes["not_forwarded"] = outputs.not_forwarded + response.not_forwarded
    if response.adaptations:
        changes["adaptations"] = tuple(
            dict.fromkeys([*outputs.adaptations, *response.adaptations])
        )
    if outputs.media_surface is None and response.media_surface is not None:
        changes["media_surface"] = response.media_surface
    if (
        outputs.media_surface_source is None
        and response.media_surface_source is not None
    ):
        changes["media_surface_source"] = response.media_surface_source
    if outputs.adaptation is None and response.adaptation is not None:
        changes["adaptation"] = response.adaptation
    if outputs.text is None and response.text is not None:
        # 8.14.0: prose an answer carried that its shape has no field for (a
        # chat answer's ``message.content`` around the image tool call). It
        # goes on the row's ``output_text`` and nowhere else (user decision Q3).
        changes["text"] = response.text
    return dataclasses.replace(outputs, **changes) if changes else outputs


def _parse_transcription(response: MediaResponse) -> MediaOutputs:
    return _with_leaf_measures(
        parse_transcription_response(response.body, response.content_type), response
    )


def _parse_speech(response: MediaResponse) -> MediaOutputs:
    return _with_leaf_measures(
        parse_speech_response(response.body, response.content_type), response
    )


def _parse_ocr(response: MediaResponse) -> MediaOutputs:
    text: str | None = response.text
    usage: dict[str, Any] | None = None
    pages_processed: int | None = None
    try:
        payload = json.loads(response.body)
    except ValueError, UnicodeDecodeError:
        payload = None
    if isinstance(payload, dict):
        if not text:
            raw_text = payload.get("text")
            if isinstance(raw_text, str) and raw_text:
                text = raw_text
            else:
                raw_pages = payload.get("pages")
                if isinstance(raw_pages, list):
                    parts = [
                        page.get("markdown")
                        for page in raw_pages
                        if isinstance(page, dict)
                        and isinstance(page.get("markdown"), str)
                        and page.get("markdown")
                    ]
                    if parts:
                        text = "\n\n".join(parts)
        raw_usage = payload.get("usage")
        if isinstance(raw_usage, dict):
            usage = {str(k): v for k, v in raw_usage.items()}
        raw_info = payload.get("usage_info")
        if isinstance(raw_info, dict) and isinstance(
            raw_info.get("pages_processed"), int
        ):
            pages_processed = raw_info["pages_processed"]
        elif isinstance(payload.get("pages"), list):
            pages_processed = len(payload["pages"])
    return _with_leaf_measures(
        MediaOutputs(count=1, usage=usage, text=text, pages=pages_processed),
        response,
    )


def _parser_for(media_request: MediaRequest) -> Callable[[MediaResponse], MediaOutputs]:
    """How a buffered answer is measured, by the operation's wire shape."""
    if media_request.operation in (
        MEDIA_OPERATION_SPEECH,
        MEDIA_OPERATION_MUSIC_GENERATE,
        MEDIA_OPERATION_SFX_GENERATE,
    ):
        return _parse_speech
    if media_request.operation in (
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
    ):
        return _parse_transcription
    if media_request.operation == MEDIA_OPERATION_OCR:
        return _parse_ocr
    return _parse_images


def _stream_parser_for(
    media_request: MediaRequest, *, content_type: str | None = None
) -> Callable[[bytes], MediaOutputs]:
    if media_request.operation in (
        MEDIA_OPERATION_TRANSCRIBE,
        MEDIA_OPERATION_TRANSLATE,
    ):
        return parse_transcription_stream
    if media_request.operation == MEDIA_OPERATION_SPEECH:
        base_type = (content_type or "").split(";")[0].strip().lower()
        if base_type and base_type != "text/event-stream":
            return functools.partial(parse_speech_response, content_type=content_type)
        return parse_speech_stream
    return parse_images_stream


def _collect_audio_voices(
    settings: Settings,
    cached_infos: Mapping[str, ProviderModelInfo],
    learned_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    provider_filter: str | None = None,
    model_filter: str | None = None,
    live: LiveCatalogue | None = None,
    litellm: LiteLLMCatalogue | None = None,
    models_dev_lookup: (
        Callable[[str, str], tuple[Mapping[str, Any] | None, str | None]] | None
    ) = None,
    overrides_doc: MediaOverridesDocument | None = None,
) -> dict[str, Any]:
    descriptors = get_provider_registry().all_descriptors()
    refs = list(dict.fromkeys(rail_refs(settings, MediaRail.TTS)))
    wanted_provider = (provider_filter or "").strip().casefold()
    wanted_model = (model_filter or "").strip()
    effective_overrides = (
        overrides_doc if overrides_doc is not None else current_media_overrides()
    )

    voices: list[dict[str, Any]] = []
    by_model: dict[str, list[dict[str, Any]]] = {}

    for ref in refs:
        provider_id = parse_provider_type(ref)
        model_id = parse_model_name(ref)
        if wanted_provider and provider_id.casefold() != wanted_provider:
            continue
        if wanted_model and ref != wanted_model and model_id != wanted_model:
            continue

        descriptor = descriptors.get(provider_id)
        surfaces = () if descriptor is None else descriptor.media_surfaces
        live_entry = None if live is None else live(provider_id, model_id)
        litellm_entry = None if litellm is None else litellm(provider_id, model_id)
        models_dev_entry, models_dev_as_of = (
            (None, None)
            if models_dev_lookup is None
            else models_dev_lookup(provider_id, model_id)
        )
        cap_overrides = merged_capability_overrides(
            effective_overrides, ref, (MEDIA_OPERATION_SPEECH,)
        )
        model_facts = learned_by_model.get(ref, ())
        provider_facts = learned_by_model.get(f"{provider_id}/*", ())
        combined_facts = (
            (*model_facts, *provider_facts) if provider_facts else model_facts
        )
        profile = resolve_media_capability_profile(
            ref,
            MediaCapabilityInputs(
                provider_info=cached_infos.get(ref),
                surfaces=surfaces,
                openrouter_live=live_entry,
                models_dev_entry=models_dev_entry,
                litellm_entry=litellm_entry,
                learned_facts=combined_facts,
                operator_overrides=cap_overrides,
                openrouter_live_as_of=(None if live is None else live.fetched_at),
                models_dev_as_of=models_dev_as_of,
            ),
        )
        voice_names: tuple[str, ...] = ()
        source = ""
        if profile.accepted_voices:
            voice_names = profile.accepted_voices
            prov = profile.field_provenance.get("accepted_voices")
            source = prov[0] if prov else "provider_default"
        else:
            speech_surfaces = effective_surfaces_for(surfaces, MEDIA_OPERATION_SPEECH)
            surface_voices = [
                voice
                for surface in speech_surfaces
                if surface.voices
                for voice in surface.voices
            ]
            if surface_voices:
                voice_names = tuple(dict.fromkeys(surface_voices))
                source = "provider_declared"

        model_entries: list[dict[str, Any]] = []
        for voice_id in voice_names:
            entry = {
                "id": voice_id,
                "name": voice_id,
                "provider": provider_id,
                "model_ref": ref,
                "source": source,
            }
            voices.append(entry)
            model_entries.append(entry)
        by_model[ref] = model_entries

    return {"object": "list", "voices": voices, "by_model": by_model}


@router.get(AUDIO_VOICES_ENDPOINT)
async def list_audio_voices(
    provider: str | None = None,
    model: str | None = None,
    services: ApiServices = Depends(get_services),
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    """List available TTS voices across configured ``MODEL_TTS`` / fallback models."""

    learned = services.admin.learned_facts_by_model()
    cached_infos = {
        info.model_id: info for info in services.requests.cached_prefixed_model_infos()
    }
    live = services.requests.openrouter_live_catalogue()
    litellm = services.requests.litellm_model_catalogue()
    models_dev = models_dev_entry_lookup()
    return await asyncio.to_thread(
        _collect_audio_voices,
        settings,
        cached_infos,
        learned,
        provider_filter=provider,
        model_filter=model,
        live=live,
        litellm=litellm,
        models_dev_lookup=models_dev,
    )


@router.post(AUDIO_SPEECH_ENDPOINT)
async def create_speech(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Synthesize speech through the Speech rail (OpenAI ``audio.speech``).

    The answer is the audio itself, returned with the host's own Content-Type.
    ``stream_format: "sse"`` or ``stream: true`` is routed to a surface that
    declares streaming; on a rail where none does it is served whole and
    answered as one ``speech.audio.delta`` and ``speech.audio.done`` (7.95.0).
    """
    payload = await _read_json_object(request)
    if payload is None:
        return _invalid("The request body must be a JSON object.")
    text = payload.get("input")
    if not isinstance(text, str) or not text.strip():
        return _invalid("'input' is required and must be a string.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_SPEECH,
        rail=MediaRail.TTS,
        model=str(payload.get("model") or ""),
        body={key: value for key, value in payload.items() if key != "model"},
        stream=payload.get("stream_format") == "sse" or payload.get("stream") is True,
        idempotency_key=idempotency_key,
    )
    return await _serve(
        request, services, media_request, endpoint=AUDIO_SPEECH_ENDPOINT
    )


@router.post(AUDIO_GENERATIONS_ENDPOINT)
async def create_music(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Generate music through the Music / SFX rail (``MediaRail.AUDIO_GEN``)."""
    payload = await _read_json_object(request)
    if payload is None:
        return _invalid("The request body must be a JSON object.")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return _invalid("'prompt' is required and must be a string.")
    if payload.get("stream") is True:
        return _invalid("Streaming is not supported on /v1/audio/generations.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        rail=MediaRail.AUDIO_GEN,
        model=str(payload.get("model") or ""),
        body={key: value for key, value in payload.items() if key != "model"},
        stream=False,
        idempotency_key=idempotency_key,
    )
    return await _serve(
        request, services, media_request, endpoint=AUDIO_GENERATIONS_ENDPOINT
    )


@router.post(AUDIO_SOUND_EFFECTS_ENDPOINT)
async def create_sound_effect(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Generate sound effects through the Music / SFX rail (``MediaRail.AUDIO_GEN``)."""
    payload = await _read_json_object(request)
    if payload is None:
        return _invalid("The request body must be a JSON object.")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        alt_text = payload.get("text")
        if not isinstance(alt_text, str) or not alt_text.strip():
            return _invalid("'prompt' is required and must be a string.")
        body = {key: value for key, value in payload.items() if key != "model"}
        body["prompt"] = alt_text
    else:
        body = {key: value for key, value in payload.items() if key != "model"}
    if payload.get("stream") is True:
        return _invalid("Streaming is not supported on /v1/audio/sound-effects.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_SFX_GENERATE,
        rail=MediaRail.AUDIO_GEN,
        model=str(payload.get("model") or ""),
        body=body,
        stream=False,
        idempotency_key=idempotency_key,
    )
    return await _serve(
        request, services, media_request, endpoint=AUDIO_SOUND_EFFECTS_ENDPOINT
    )


def _audio_route(operation: str, endpoint: str):
    async def handle(
        request: Request,
        services: ApiServices = Depends(get_services),
        _auth=Depends(require_proxy_auth),
    ):
        if (
            not request.headers.get("content-type", "")
            .lower()
            .startswith("multipart/form-data")
        ):
            return _invalid(
                "The request body must be multipart/form-data with a 'file'."
            )
        form = await _read_multipart_form(request)

        async def close_form() -> None:
            await form.close()

        try:
            fields, uploads = await _uploads_from_form(form)
        except BaseException:
            await close_form()
            raise
        if not any(upload.field == "file" for upload in uploads):
            await close_form()
            return _invalid("A 'file' with the audio is required.")
        idempotency_key, bad_key = _extract_idempotency_key(request)
        if bad_key is not None:
            await close_form()
            return bad_key
        media_request = MediaRequest(
            operation=operation,
            rail=MediaRail.ASR,
            model=str(fields.get("model") or ""),
            body={key: value for key, value in fields.items() if key != "model"},
            stream=_stream_flag(fields.get("stream")),
            uploads=uploads,
            idempotency_key=idempotency_key,
        )
        return await _serve(
            request, services, media_request, endpoint=endpoint, cleanup=close_form
        )

    return handle


router.add_api_route(
    AUDIO_TRANSCRIPTIONS_ENDPOINT,
    _audio_route(MEDIA_OPERATION_TRANSCRIBE, AUDIO_TRANSCRIPTIONS_ENDPOINT),
    methods=["POST"],
    summary="Transcribe audio through the Transcription rail",
)
router.add_api_route(
    AUDIO_TRANSLATIONS_ENDPOINT,
    _audio_route(MEDIA_OPERATION_TRANSLATE, AUDIO_TRANSLATIONS_ENDPOINT),
    methods=["POST"],
    summary="Translate audio to English text through the Transcription rail",
)


def _has_ocr_json_source(payload: Mapping[str, Any]) -> bool:
    doc = payload.get("document")
    if isinstance(doc, str) and doc.strip():
        return True
    if isinstance(doc, Mapping) and any(
        isinstance(doc.get(k), str) and doc.get(k, "").strip()
        for k in ("document_url", "image_url", "file_url", "url")
    ):
        return True
    for key in ("document_url", "file_url"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return True
    image_url = payload.get("image_url")
    if isinstance(image_url, str) and image_url.strip():
        return True
    if isinstance(image_url, Mapping):
        nested = image_url.get("url")
        if isinstance(nested, str) and nested.strip():
            return True
    return False


@router.post(OCR_ENDPOINT)
async def ocr_document(
    request: Request,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Extract text and markdown from documents or images through the OCR rail."""
    content_type = request.headers.get("content-type", "")
    if content_type.lower().startswith("multipart/form-data"):
        form = await _read_multipart_form(request)

        async def close_form() -> None:
            await form.close()

        try:
            fields, uploads = await _uploads_from_form(form)
        except BaseException:
            await close_form()
            raise
        if not any(upload.field in ("file", "document") for upload in uploads):
            await close_form()
            return _invalid("A 'file' with the document or image is required.")
        idempotency_key, bad_key = _extract_idempotency_key(request)
        if bad_key is not None:
            await close_form()
            return bad_key
        media_request = MediaRequest(
            operation=MEDIA_OPERATION_OCR,
            rail=MediaRail.OCR,
            model=str(fields.get("model") or ""),
            body={key: value for key, value in fields.items() if key != "model"},
            stream=False,
            uploads=uploads,
            multipart=True,
            idempotency_key=idempotency_key,
        )
        return await _serve(
            request,
            services,
            media_request,
            endpoint=OCR_ENDPOINT,
            cleanup=close_form,
        )
    payload = await _read_json_object(request)
    if payload is None:
        return _invalid(
            "The request body must be multipart/form-data or a JSON object."
        )
    if not _has_ocr_json_source(payload):
        return _invalid(
            "'document', 'document_url', or 'image_url' is required for OCR."
        )
    if payload.get("stream") is True:
        return _invalid("Streaming is not supported on /v1/ocr.")
    idempotency_key, bad_key = _extract_idempotency_key(request)
    if bad_key is not None:
        return bad_key
    media_request = MediaRequest(
        operation=MEDIA_OPERATION_OCR,
        rail=MediaRail.OCR,
        model=str(payload.get("model") or ""),
        body={key: value for key, value in payload.items() if key != "model"},
        stream=False,
        idempotency_key=idempotency_key,
    )
    return await _serve(
        request,
        services,
        media_request,
        endpoint=OCR_ENDPOINT,
    )


async def _complete_response(
    first: MediaChunk,
    stream: AsyncIterator[MediaChunk],
    lease: RequestRuntimeLease,
    capture: MediaCapture,
    parse: Callable[[MediaResponse], MediaOutputs],
) -> Response:
    """Serve a buffered answer; the lease is released before returning."""
    try:
        async for _extra in stream:
            pass
    finally:
        await lease.release()
    if not isinstance(first, MediaResponse):
        await capture.finish("error", error=RuntimeError("unexpected stream frame"))
        return _error_response(
            502,
            "The provider streamed an answer that was not asked for.",
            FailureKind.UPSTREAM,
        )
    outputs: MediaOutputs = await asyncio.to_thread(parse, first)
    # ``success``, or ``cancelled`` if the client already hung up (7.95.0).
    await capture.finish_answered(outputs)
    return Response(
        content=first.body,
        status_code=first.status_code,
        media_type=first.content_type or "application/json",
    )


#: 7.95.0: the client fields that ask for a streamed answer, per operation
#: that can be answered as one final event instead. Transcription is not
#: here: only images and speech had no streaming host at all.
_STREAM_FIELDS: dict[str, tuple[str, ...]] = {
    MEDIA_OPERATION_IMAGE_GENERATE: ("stream", "partial_images"),
    MEDIA_OPERATION_IMAGE_EDIT: ("stream", "partial_images"),
    MEDIA_OPERATION_IMAGE_VARIATION: ("stream", "partial_images"),
    MEDIA_OPERATION_SPEECH: ("stream_format", "stream"),
}


def _answer_stream_from_whole(media_request: MediaRequest, plan: MediaPlan) -> bool:
    """Whether a streamed request is to be served whole and answered as one event.

    Only an image or speech request that asked for a stream, and only when
    no candidate on its plan declares a streaming surface for the operation
    -- the requests that were refused 400 before 7.95.0. A rail with any
    candidate that declares a stream keeps today's routing exactly.
    """
    if not media_request.stream or media_request.operation not in _STREAM_FIELDS:
        return False
    descriptors = get_provider_registry().all_descriptors()
    for attempt in plan.attempts:
        descriptor = descriptors.get(attempt.resolved.provider_id)
        if descriptor is None:
            continue
        for surface in effective_surfaces_for(
            descriptor.media_surfaces, media_request.operation
        ):
            if surface.stream:
                return False
    return True


def _whole_answer_plan(
    plan: MediaPlan, media_request: MediaRequest
) -> tuple[MediaPlan, tuple[str, ...]]:
    """The plan with its stream flags removed: ``(plan, names withheld)``.

    The same candidates in the same order, asked for a whole answer; every
    other field of the client's body is forwarded as before.
    """
    fields = _STREAM_FIELDS[media_request.operation]
    whole = dataclasses.replace(
        media_request,
        stream=False,
        body={
            key: value for key, value in media_request.body.items() if key not in fields
        },
    )
    withheld = tuple(name for name in fields if name in media_request.body)
    return (
        dataclasses.replace(
            plan,
            attempts=tuple(
                dataclasses.replace(attempt, request=whole) for attempt in plan.attempts
            ),
        ),
        withheld,
    )


async def _complete_as_one_event(
    first: MediaChunk,
    stream: AsyncIterator[MediaChunk],
    lease: RequestRuntimeLease,
    capture: MediaCapture,
    parse: Callable[[MediaResponse], MediaOutputs],
    *,
    operation: str,
) -> Response:
    """A streamed request served whole, answered as SSE (7.95.0, decision 12).

    Images: one ``image_generation.completed`` (``image_edit.completed``)
    event per picture, ``b64_json`` as the host sent it. Speech: one
    ``speech.audio.delta`` with the whole audio, then ``speech.audio.done``.
    The precedent is Gemini's ``:streamGenerateContent``, answered as one
    event. The row is written before the answer is returned, like any
    buffered answer; the lease is released before returning.
    """
    try:
        async for _extra in stream:
            pass
    finally:
        await lease.release()
    if not isinstance(first, MediaResponse):
        await capture.finish("error", error=RuntimeError("unexpected stream frame"))
        return _error_response(
            502,
            "The provider streamed an answer that was not asked for.",
            FailureKind.UPSTREAM,
        )
    outputs: MediaOutputs = await asyncio.to_thread(parse, first)
    if operation == MEDIA_OPERATION_SPEECH:
        frames: bytes | None = await asyncio.to_thread(
            speech_answer_events, first.body, outputs.usage
        )
    else:
        frames = await asyncio.to_thread(
            images_answer_events,
            first.body,
            edit=operation == MEDIA_OPERATION_IMAGE_EDIT,
        )
    if frames is None:
        error = RuntimeError("the provider's answer carried no image")
        await capture.finish("error", error=error, outputs=outputs)
        return _error_response(
            502,
            "The provider answered without an image MCC could send as an event.",
            FailureKind.UPSTREAM,
        )
    await capture.finish_answered(outputs)
    return Response(content=frames, media_type="text/event-stream")


def _check_upload_sizes(settings: Settings, uploads: tuple[MediaUpload, ...]) -> None:
    """``MEDIA_UPLOAD_MAX_MB`` (7.95.0): refuse a file over it before any spend.

    Raised before the plan is made, so no provider is asked and nothing is
    charged; the row is logged ``error`` / ``invalid_request``. 0 -- the
    default -- sets no limit of MCC's own.
    """
    limit_mb = int(getattr(settings, "media_upload_max_mb", 0) or 0)
    if limit_mb <= 0:
        return
    limit = limit_mb * _BYTES_PER_MB
    for upload in uploads:
        if upload.size > limit:
            raise ExecutionFailure(
                kind=FailureKind.INVALID_REQUEST,
                status_code=413,
                message=(
                    f"The file uploaded as '{upload.field}' is "
                    f"{upload.size / _BYTES_PER_MB:.1f} MB, over "
                    f"MEDIA_UPLOAD_MAX_MB ({limit_mb} MB). Nothing was sent to "
                    "a provider. Send a smaller file, or raise "
                    "MEDIA_UPLOAD_MAX_MB on Model Config (0 = no limit)."
                ),
                retryable=False,
            )


_BINARY_STREAM_HEAD_BYTES = 4096
_SSE_ERROR_LINE_RE = re.compile(rb"^event:[ \t]*error[ \t]*$")
_SSE_LINE_BUF_MAX = 1024


class _StreamObserver:
    """Bounded stream observer for SSE error detection and post-stream metering."""

    def __init__(self, *, is_sse: bool, speech_sse: bool = False) -> None:
        self._is_sse = is_sse
        self._speech_sse = speech_sse
        self._seen = bytearray()
        self._line_buf = bytearray()
        self._ignoring_line = False
        self.saw_error_event = False

    def feed(self, data: bytes) -> None:
        if not self._is_sse:
            remaining = _BINARY_STREAM_HEAD_BYTES - len(self._seen)
            if remaining > 0:
                self._seen.extend(data[:remaining])
            return
        if not self._speech_sse:
            self._seen.extend(data)
        self._scan_sse_lines(data)

    def _handle_line(self, line: bytes) -> None:
        stripped = line.rstrip(b"\r")
        if _SSE_ERROR_LINE_RE.fullmatch(stripped):
            self.saw_error_event = True
        if self._speech_sse and (
            b"speech.audio.done" in stripped or b".done" in stripped
        ):
            self._seen.extend(stripped)
            self._seen.extend(b"\n")

    def _scan_sse_lines(self, data: bytes) -> None:
        pos = 0
        total = len(data)
        while pos < total:
            nl = data.find(b"\n", pos)
            if nl == -1:
                fragment = data[pos:]
                if not self._ignoring_line:
                    if len(self._line_buf) + len(fragment) <= _SSE_LINE_BUF_MAX:
                        self._line_buf.extend(fragment)
                    elif self._speech_sse:
                        # An oversized speech line (audio delta) is never needed
                        # for metering or ``event: error`` matching.
                        self._line_buf.clear()
                        self._ignoring_line = True
                    else:
                        self._line_buf.extend(
                            fragment[: _SSE_LINE_BUF_MAX - len(self._line_buf)]
                        )
                        self._ignoring_line = True
                break
            fragment = data[pos:nl]
            if not self._ignoring_line:
                if self._line_buf:
                    if len(self._line_buf) + len(fragment) <= _SSE_LINE_BUF_MAX:
                        self._line_buf.extend(fragment)
                        self._handle_line(bytes(self._line_buf))
                else:
                    self._handle_line(fragment)
            self._line_buf.clear()
            self._ignoring_line = False
            pos = nl + 1

    def finish(self) -> bytes:
        if self._is_sse and self._line_buf and not self._ignoring_line:
            self._handle_line(bytes(self._line_buf))
        self._line_buf.clear()
        return bytes(self._seen)


async def _stream_body(
    first: MediaChunk,
    stream: AsyncIterator[MediaChunk],
    capture: MediaCapture,
    cleanup: Cleanup,
    parse_stream: Callable[[bytes], MediaOutputs],
    *,
    content_type: str | None = None,
) -> AsyncIterator[bytes]:
    """Forward SSE frames; measure the completed images once the stream ends.

    The row is written (and the uploads closed) by a task. A stream that ends
    -- answered, or closed by an error frame -- waits for that task here,
    before the response's last chunk, as the chat path waits for its row
    (``request_capture._finalize_off_loop``): a graceful stop waits for the
    request and only then closes the log store, so it can no longer overtake
    the row. The wait is shielded, so a cancellation that lands during it
    leaves the task to finish on its own.

    A client that hangs up closes this generator with ``GeneratorExit`` or
    cancels it, and awaiting during that is unsafe: the task then runs on its
    own, and the hang-up leaves by the exception before the wait is reached.
    """
    first_response = first if isinstance(first, MediaResponse) else None
    effective_ct = (
        content_type
        if content_type is not None
        else (first_response.content_type if first_response is not None else "")
    )
    base_ct = effective_ct.split(";")[0].strip().lower()
    is_sse = base_ct == "text/event-stream"
    observer = _StreamObserver(
        is_sse=is_sse,
        speech_sse=is_sse and parse_stream is parse_speech_stream,
    )
    status = "success"
    error: BaseException | None = None
    try:
        data = first.body if isinstance(first, MediaResponse) else first
        observer.feed(data)
        yield data
        async for chunk in stream:
            data = chunk.body if isinstance(chunk, MediaResponse) else chunk
            observer.feed(data)
            yield data
    except Exception as exc:
        status, error = "error", exc
        yield _commit_error_frames(exc)[0]
    except BaseException:
        status = "cancelled"
        raise
    finally:
        seen_bytes = observer.finish()
        if status == "success" and observer.saw_error_event:
            status = "error"
        finishing = asyncio.ensure_future(
            _finish_stream(
                capture,
                status,
                error,
                seen_bytes,
                cleanup,
                parse_stream,
                first_response=first_response,
            )
        )
    try:
        await asyncio.shield(finishing)
    except Exception as exc:
        # The answer has been delivered; failing bookkeeping must not break it.
        logger.warning(
            "MEDIA: could not log the streamed request: {}", type(exc).__name__
        )


async def _finish_stream(
    capture: MediaCapture,
    status: str,
    error: BaseException | None,
    seen: bytes,
    cleanup: Cleanup,
    parse_stream: Callable[[bytes], MediaOutputs],
    *,
    first_response: MediaResponse | None = None,
) -> None:
    try:
        outputs = await asyncio.to_thread(parse_stream, seen)
        if first_response is not None:
            outputs = _with_leaf_measures(outputs, first_response)
        if status == "success":
            await capture.finish("success", outputs=outputs)
        elif status == "cancelled":
            await capture.finish("cancelled", outputs=outputs)
        else:
            await capture.finish("error", error=error, outputs=outputs)
    finally:
        await cleanup()


@router.api_route(IMAGES_GENERATIONS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_images_generations(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(AUDIO_TRANSCRIPTIONS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_audio_transcriptions(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(AUDIO_TRANSLATIONS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_audio_translations(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(AUDIO_SPEECH_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_audio_speech(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(AUDIO_VOICES_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_audio_voices(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "GET, HEAD, OPTIONS"})


@router.api_route(IMAGES_EDITS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_images_edits(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(IMAGES_VARIATIONS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_images_variations(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(OCR_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_ocr(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(AUDIO_GENERATIONS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_audio_generations(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.api_route(AUDIO_SOUND_EFFECTS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_audio_sound_effects(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})
