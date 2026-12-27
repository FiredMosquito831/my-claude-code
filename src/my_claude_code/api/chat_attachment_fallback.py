"""Inbound API bridge for opt-in chat inline audio/PDF fallback (8.102.0).

When ``CHAT_AUDIO_FALLBACK_MODE == "off"`` and ``CHAT_PDF_FALLBACK_MODE == "off"``
(both defaults), every entry point returns ``request_data`` immediately with
zero allocations, zero lookups, and zero mutation (``IV.7`` byte-identical).

Lives in ``api/`` so frozen ``application/execution.py`` and
``application/routing.py`` stay completely untouched.
"""

import io
import json
from collections.abc import Mapping
from typing import Any

from loguru import logger

from my_claude_code.application.media.attachment_fallback import (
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
from my_claude_code.core.media_store import sha256_hex
from my_claude_code.core.openai_chat_completions import OpenAIChatCompletionRequest

from .ports import ApiServices


def _native_input_modalities(
    services: ApiServices, model_ref: str
) -> tuple[bool | None, bool | None]:
    """Return ``(supports_audio, supports_pdf)`` from cached declared info, if known."""
    if not model_ref or "/" not in model_ref:
        return None, None
    try:
        for info in services.requests.cached_prefixed_model_infos():
            if info.model_id == model_ref:
                if info.declared is None or info.declared.modalities is None:
                    return None, None
                inputs = {
                    modality_word(word) for word in info.declared.modalities.inputs
                }
                return ("audio" in inputs), ("pdf" in inputs)
    except Exception:
        return None, None
    return None, None


def _make_asr_converter(services: ApiServices, settings: Settings, *, request_id: str):
    media = services.media
    configured = bool((settings.model_asr or "").strip())
    if media is None or not configured:
        return None

    async def convert(raw: bytes, mime: str, filename: str) -> str:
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
        plan = MediaRouter(settings).plan(req)
        executor = MediaExecutor(media.resolver(settings))
        async for chunk in executor.execute(plan, request_id=request_id):
            if isinstance(chunk, MediaResponse):
                try:
                    data = json.loads(chunk.body.decode("utf-8"))
                    if isinstance(data, Mapping) and isinstance(data.get("text"), str):
                        return data["text"]
                except ValueError, UnicodeDecodeError:
                    return chunk.body.decode("utf-8", errors="replace")
        return ""

    return convert


def _make_ocr_converter(services: ApiServices, settings: Settings, *, request_id: str):
    media = services.media
    configured = bool((settings.model_ocr or "").strip())
    if media is None or not configured:
        return None

    async def convert(raw: bytes, mime: str, filename: str) -> str:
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
        plan = MediaRouter(settings).plan(req)
        executor = MediaExecutor(media.resolver(settings))
        async for chunk in executor.execute(plan, request_id=request_id):
            if isinstance(chunk, MediaResponse):
                try:
                    data = json.loads(chunk.body.decode("utf-8"))
                    if isinstance(data, Mapping):
                        if isinstance(data.get("text"), str):
                            return data["text"]
                        pages = data.get("pages")
                        if isinstance(pages, list):
                            parts = [
                                str(p.get("markdown") or p.get("text") or "")
                                for p in pages
                                if isinstance(p, Mapping)
                            ]
                            return "\n\n".join(part for part in parts if part)
                except ValueError, UnicodeDecodeError:
                    return chunk.body.decode("utf-8", errors="replace")
        return ""

    return convert


async def maybe_rewrite_chat_completion_attachments(
    services: ApiServices,
    settings: Settings,
    request_data: OpenAIChatCompletionRequest,
    *,
    request_id: str,
) -> OpenAIChatCompletionRequest:
    """Apply opt-in audio/PDF fallback on ``/v1/chat/completions`` if enabled."""
    audio_mode, pdf_mode = fallback_modes(settings)
    if (
        audio_mode != CHAT_AUDIO_FALLBACK_MODE_ASR
        and pdf_mode != CHAT_PDF_FALLBACK_MODE_OCR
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
            if audio_mode == CHAT_AUDIO_FALLBACK_MODE_ASR
            else None
        ),
        ocr=(
            _make_ocr_converter(services, settings, request_id=request_id)
            if pdf_mode == CHAT_PDF_FALLBACK_MODE_OCR
            else None
        ),
        supports_native_audio=supports_audio,
        supports_native_pdf=supports_pdf,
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


async def maybe_rewrite_messages_attachments(
    services: ApiServices,
    settings: Settings,
    request_data: MessagesRequest,
    *,
    request_id: str,
) -> MessagesRequest:
    """Apply opt-in audio/PDF fallback on ``/v1/messages`` if enabled."""
    audio_mode, pdf_mode = fallback_modes(settings)
    if (
        audio_mode != CHAT_AUDIO_FALLBACK_MODE_ASR
        and pdf_mode != CHAT_PDF_FALLBACK_MODE_OCR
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
            if audio_mode == CHAT_AUDIO_FALLBACK_MODE_ASR
            else None
        ),
        ocr=(
            _make_ocr_converter(services, settings, request_id=request_id)
            if pdf_mode == CHAT_PDF_FALLBACK_MODE_OCR
            else None
        ),
        supports_native_audio=supports_audio,
        supports_native_pdf=supports_pdf,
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
