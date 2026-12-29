"""Inbound API bridge for opt-in chat inline audio/PDF fallback (8.102.0).

When ``CHAT_AUDIO_FALLBACK_MODE == "off"`` and ``CHAT_PDF_FALLBACK_MODE == "off"``
(both defaults), every entry point returns ``request_data`` immediately with
zero allocations, zero lookups, and zero mutation (``IV.7`` byte-identical).

Lives in ``api/`` so frozen ``application/execution.py`` and
``application/routing.py`` stay completely untouched.
"""

import io
import json
from collections.abc import Mapping, Sequence
from typing import Any

from loguru import logger

from my_claude_code.application.media.attachment_fallback import (
    AttachmentConversionOutcome,
    apply_chat_attachment_fallback,
    fallback_modes,
)
from my_claude_code.application.media.executor import MediaExecutor
from my_claude_code.application.media.rails import MediaRouter
from my_claude_code.application.media.request import (
    MediaRail,
    MediaRequest,
    MediaResponse,
    MediaUpload,
)
from my_claude_code.application.model_kinds import modality_word
from my_claude_code.config.constants import (
    CHAT_AUDIO_FALLBACK_MODE_ASR,
    CHAT_PDF_FALLBACK_MODE_OCR,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_TRANSCRIBE,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import MessagesRequest
from my_claude_code.core.media_outputs import MediaOutputs
from my_claude_code.core.media_store import sha256_hex
from my_claude_code.core.openai_chat_completions import OpenAIChatCompletionRequest

from .media_capture import MediaCapture
from .ports import ApiServices
from .request_ids import new_request_id
from .wire_surfaces import AUDIO_TRANSCRIPTIONS_ENDPOINT, OCR_ENDPOINT

_FALLBACK_PROTOCOL = "chat_attachment_fallback"


def _block_is_candidate_attachment(
    block: Any, *, check_audio: bool, check_pdf: bool
) -> bool:
    if isinstance(block, Mapping):
        btype = str(block.get("type") or "").lower()
        if check_audio and btype == "input_audio":
            return True
        if check_pdf and btype in {"document", "file"}:
            return True
        if check_pdf and btype == "image_url":
            inner = block.get("image_url")
            url_val = inner.get("url") if isinstance(inner, Mapping) else inner
            return isinstance(url_val, str) and "application/pdf" in url_val.lower()
        return False
    btype_attr = getattr(block, "type", None)
    if not isinstance(btype_attr, str):
        return False
    btype = btype_attr.lower()
    if check_audio and btype == "input_audio":
        return True
    if check_pdf and btype in {"document", "file"}:
        return True
    if check_pdf and btype == "image_url":
        inner = getattr(block, "image_url", None)
        url_val = (
            inner.get("url")
            if isinstance(inner, Mapping)
            else getattr(inner, "url", inner)
        )
        return isinstance(url_val, str) and "application/pdf" in url_val.lower()
    return False


def _messages_have_candidate_attachments(
    messages: Sequence[Any], *, check_audio: bool, check_pdf: bool
) -> bool:
    """Fast-scan raw message models/dicts before calling ``model_dump()``."""
    for msg in messages:
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if not isinstance(content, list):
            continue
        for block in content:
            if _block_is_candidate_attachment(
                block, check_audio=check_audio, check_pdf=check_pdf
            ):
                return True
    return False


def _modalities_from_declared(info: Any) -> tuple[bool, bool] | None:
    declared = getattr(info, "declared", None)
    modalities = getattr(declared, "modalities", None)
    if modalities is None:
        return None
    inputs = {modality_word(word) for word in modalities.inputs}
    return ("audio" in inputs), ("pdf" in inputs)


def _merge_modality_votes(
    votes: list[tuple[bool, bool]],
) -> tuple[bool | None, bool | None]:
    if not votes:
        return None, None
    audio_vals = {v[0] for v in votes}
    pdf_vals = {v[1] for v in votes}
    audio = next(iter(audio_vals)) if len(audio_vals) == 1 else None
    pdf = next(iter(pdf_vals)) if len(pdf_vals) == 1 else None
    return audio, pdf


def _native_input_modalities(
    services: ApiServices, model_ref: str
) -> tuple[bool | None, bool | None]:
    """Return ``(supports_audio, supports_pdf)`` for qualified or bare model names."""
    target = (model_ref or "").strip()
    if not target:
        return None, None
    target_lower = target.lower()
    has_slash = "/" in target
    try:
        infos = services.requests.cached_prefixed_model_infos()
    except Exception:
        infos = ()

    exact_votes: list[tuple[bool, bool]] = []
    tail_votes: list[tuple[bool, bool]] = []
    matched_refs: list[str] = []
    for info in infos:
        mid = info.model_id
        mid_lower = mid.lower()
        if mid == target or mid_lower == target_lower:
            pair = _modalities_from_declared(info)
            if pair is not None:
                exact_votes.append(pair)
            matched_refs.append(mid)
        elif "/" in mid:
            tail = mid.split("/", 1)[1]
            if tail.lower() == target_lower:
                pair = _modalities_from_declared(info)
                if pair is not None:
                    tail_votes.append(pair)
                matched_refs.append(mid)

    if exact_votes:
        return _merge_modality_votes(exact_votes)
    if tail_votes:
        return _merge_modality_votes(tail_votes)

    # Fall back to the metadata ladder (models.dev / OpenRouter / LiteLLM) when
    # the provider cache lacks declared modalities (including bare names matching
    # an unambiguous cached provider/model).
    try:
        lookup = services.requests.model_modalities_lookup()
    except Exception:
        return None, None

    candidates: list[str] = list(matched_refs)
    if has_slash and target not in candidates:
        candidates.append(target)
    ladder_votes: list[tuple[bool, bool]] = []
    for candidate in candidates:
        if "/" not in candidate:
            continue
        provider_id, model_id = candidate.split("/", 1)
        try:
            modalities, _tier = lookup(provider_id, model_id)
        except Exception:
            continue
        if modalities is None:
            continue
        inputs = {modality_word(word) for word in modalities.inputs}
        ladder_votes.append(("audio" in inputs, "pdf" in inputs))
    return _merge_modality_votes(ladder_votes)


def _extract_transcript_and_usage(body: bytes) -> tuple[str, dict[str, Any] | None]:
    try:
        data = json.loads(body.decode("utf-8"))
        if isinstance(data, Mapping):
            usage = data.get("usage")
            usage_dict = dict(usage) if isinstance(usage, Mapping) else None
            if isinstance(data.get("text"), str):
                return data["text"], usage_dict
            return "", usage_dict
    except ValueError, UnicodeDecodeError:
        return body.decode("utf-8", errors="replace"), None
    return "", None


def _extract_ocr_and_usage(body: bytes) -> tuple[str, dict[str, Any] | None]:
    try:
        data = json.loads(body.decode("utf-8"))
        if isinstance(data, Mapping):
            usage = data.get("usage")
            usage_dict = dict(usage) if isinstance(usage, Mapping) else None
            if isinstance(data.get("text"), str):
                return data["text"], usage_dict
            pages = data.get("pages")
            if isinstance(pages, list):
                parts = [
                    str(p.get("markdown") or p.get("text") or "")
                    for p in pages
                    if isinstance(p, Mapping)
                ]
                return "\n\n".join(part for part in parts if part), usage_dict
            return "", usage_dict
    except ValueError, UnicodeDecodeError:
        return body.decode("utf-8", errors="replace"), None
    return "", None


def _make_asr_converter(services: ApiServices, settings: Settings, *, request_id: str):
    media = services.media
    configured = bool((settings.model_asr or "").strip())
    if media is None or not configured:
        return None

    async def convert(
        raw: bytes, mime: str, filename: str
    ) -> AttachmentConversionOutcome:
        child_id = new_request_id()
        upload = MediaUpload(
            field="file",
            filename=filename,
            content_type=mime,
            size=len(raw),
            sha256=sha256_hex(raw),
            file=io.BytesIO(raw),
        )
        req = MediaRequest(
            operation=MEDIA_OPERATION_TRANSCRIBE,
            rail=MediaRail.ASR,
            model="",
            body={},
            uploads=(upload,),
        )
        capture = MediaCapture(
            settings,
            request_id=child_id,
            endpoint=AUDIO_TRANSCRIPTIONS_ENDPOINT,
            request=req,
            headers=None,
            protocol=_FALLBACK_PROTOCOL,
            parent_request_id=request_id,
        )
        try:
            plan = MediaRouter(settings).plan(req)
            capture.set_plan(plan)
            executor = MediaExecutor(media.resolver(settings))
            async for chunk in executor.execute(
                plan,
                request_id=child_id,
                on_attempt=capture.on_attempt,
                on_attempt_result=capture.record_attempt_result,
            ):
                if isinstance(chunk, MediaResponse):
                    text, usage = _extract_transcript_and_usage(chunk.body)
                    outputs = MediaOutputs(
                        text=text,
                        usage=usage,
                        media_surface=chunk.media_surface,
                        media_surface_source=chunk.media_surface_source,
                        adaptations=chunk.adaptations,
                        not_forwarded=chunk.not_forwarded,
                    )
                    await capture.finish("success", outputs=outputs)
                    if not text.strip():
                        return AttachmentConversionOutcome(status="empty", text="")
                    return AttachmentConversionOutcome(status="ok", text=text)
        except Exception as exc:
            await capture.finish("error", error=exc)
            return AttachmentConversionOutcome(status="error", text="")
        await capture.finish("error", error=RuntimeError("empty ASR response"))
        return AttachmentConversionOutcome(status="empty", text="")

    return convert


def _make_ocr_converter(services: ApiServices, settings: Settings, *, request_id: str):
    media = services.media
    configured = bool((settings.model_ocr or "").strip())
    if media is None or not configured:
        return None

    async def convert(
        raw: bytes, mime: str, filename: str
    ) -> AttachmentConversionOutcome:
        child_id = new_request_id()
        upload = MediaUpload(
            field="file",
            filename=filename,
            content_type=mime,
            size=len(raw),
            sha256=sha256_hex(raw),
            file=io.BytesIO(raw),
        )
        req = MediaRequest(
            operation=MEDIA_OPERATION_OCR,
            rail=MediaRail.OCR,
            model="",
            body={},
            uploads=(upload,),
        )
        capture = MediaCapture(
            settings,
            request_id=child_id,
            endpoint=OCR_ENDPOINT,
            request=req,
            headers=None,
            protocol=_FALLBACK_PROTOCOL,
            parent_request_id=request_id,
        )
        try:
            plan = MediaRouter(settings).plan(req)
            capture.set_plan(plan)
            executor = MediaExecutor(media.resolver(settings))
            async for chunk in executor.execute(
                plan,
                request_id=child_id,
                on_attempt=capture.on_attempt,
                on_attempt_result=capture.record_attempt_result,
            ):
                if isinstance(chunk, MediaResponse):
                    text, usage = _extract_ocr_and_usage(chunk.body)
                    outputs = MediaOutputs(
                        text=text,
                        usage=usage,
                        media_surface=chunk.media_surface,
                        media_surface_source=chunk.media_surface_source,
                        adaptations=chunk.adaptations,
                        not_forwarded=chunk.not_forwarded,
                    )
                    await capture.finish("success", outputs=outputs)
                    if not text.strip():
                        return AttachmentConversionOutcome(status="empty", text="")
                    return AttachmentConversionOutcome(status="ok", text=text)
        except Exception as exc:
            await capture.finish("error", error=exc)
            return AttachmentConversionOutcome(status="error", text="")
        await capture.finish("error", error=RuntimeError("empty OCR response"))
        return AttachmentConversionOutcome(status="empty", text="")

    return convert


async def _maybe_rewrite_attachments[T: (OpenAIChatCompletionRequest, MessagesRequest)](
    services: ApiServices,
    settings: Settings,
    request_data: T,
    *,
    request_id: str,
) -> T:
    audio_mode, pdf_mode = fallback_modes(settings)
    check_audio = audio_mode == CHAT_AUDIO_FALLBACK_MODE_ASR
    check_pdf = pdf_mode == CHAT_PDF_FALLBACK_MODE_OCR
    if not check_audio and not check_pdf:
        return request_data
    # N-B10b: fast-scan raw message objects before calling model_dump().
    if not _messages_have_candidate_attachments(
        request_data.messages, check_audio=check_audio, check_pdf=check_pdf
    ):
        return request_data
    supports_audio, supports_pdf = _native_input_modalities(
        services, request_data.model
    )
    raw_messages: list[dict[str, Any]] = [
        msg.model_dump() for msg in request_data.messages
    ]
    result = await apply_chat_attachment_fallback(
        raw_messages,
        settings=settings,
        transcribe=(
            _make_asr_converter(services, settings, request_id=request_id)
            if check_audio
            else None
        ),
        ocr=(
            _make_ocr_converter(services, settings, request_id=request_id)
            if check_pdf
            else None
        ),
        supports_native_audio=supports_audio,
        supports_native_pdf=supports_pdf,
        asr_model=(settings.model_asr or "").strip(),
        ocr_model=(settings.model_ocr or "").strip(),
    )
    if not result.changed:
        return request_data
    logger.info(
        "CHAT ATTACHMENT FALLBACK: request_id={} audio={} pdf={}",
        request_id,
        result.audio_converted,
        result.pdf_converted,
    )
    msg_cls = type(request_data.messages[0])
    rebuilt = [msg_cls.model_validate(m) for m in result.messages]
    return request_data.model_copy(update={"messages": rebuilt})


async def maybe_rewrite_chat_completion_attachments(
    services: ApiServices,
    settings: Settings,
    request_data: OpenAIChatCompletionRequest,
    *,
    request_id: str,
) -> OpenAIChatCompletionRequest:
    """Apply opt-in audio/PDF fallback on ``/v1/chat/completions`` if enabled."""
    return await _maybe_rewrite_attachments(
        services, settings, request_data, request_id=request_id
    )


async def maybe_rewrite_messages_attachments(
    services: ApiServices,
    settings: Settings,
    request_data: MessagesRequest,
    *,
    request_id: str,
) -> MessagesRequest:
    """Apply opt-in audio/PDF fallback on ``/v1/messages`` if enabled."""
    return await _maybe_rewrite_attachments(
        services, settings, request_data, request_id=request_id
    )
