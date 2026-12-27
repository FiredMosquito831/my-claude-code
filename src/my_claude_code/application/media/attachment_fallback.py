"""Opt-in chat attachment fallback converting inline audio/PDF blocks via media rails.

Strictly disabled by default (``CHAT_AUDIO_FALLBACK_MODE="off"`` and
``CHAT_PDF_FALLBACK_MODE="off"``): when both are ``"off"``, callers incur zero
overhead and zero mutation — outbound chat requests remain byte-identical
(``IV.7``).

When opted in:
- ``CHAT_AUDIO_FALLBACK_MODE="asr"`` transcribes inline audio blocks via
  ``MediaRail.ASR`` into labelled ``[Audio transcript: ...]`` text blocks,
  leaving native-audio models untouched.
- ``CHAT_PDF_FALLBACK_MODE="ocr"`` extracts inline PDF blocks via
  ``MediaRail.OCR`` into labelled ``[Document text: ...]`` text blocks,
  leaving native-PDF models untouched.
"""

import base64
import binascii
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from loguru import logger

from my_claude_code.config.constants import (
    CHAT_AUDIO_FALLBACK_MODE_ASR,
    CHAT_AUDIO_FALLBACK_MODE_OFF,
    CHAT_PDF_FALLBACK_MODE_OCR,
    CHAT_PDF_FALLBACK_MODE_OFF,
)
from my_claude_code.config.settings import Settings

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)

_AUDIO_FORMAT_MIME: Mapping[str, str] = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "webm": "audio/webm",
}

#: Async callback: ``(raw_bytes, mime_type, filename) -> extracted text``.
type AttachmentConverter = Callable[[bytes, str, str], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class AttachmentFallbackResult:
    """Outcome of opt-in attachment fallback rewriting."""

    messages: list[dict[str, Any]]
    audio_converted: int = 0
    pdf_converted: int = 0
    changed: bool = False


def fallback_modes(settings: Settings) -> tuple[str, str]:
    """Return ``(audio_mode, pdf_mode)`` normalized from ``settings``."""
    raw_audio = getattr(
        settings, "chat_audio_fallback_mode", CHAT_AUDIO_FALLBACK_MODE_OFF
    )
    raw_pdf = getattr(settings, "chat_pdf_fallback_mode", CHAT_PDF_FALLBACK_MODE_OFF)
    audio_mode = (
        raw_audio.strip().lower()
        if isinstance(raw_audio, str)
        else CHAT_AUDIO_FALLBACK_MODE_OFF
    )
    pdf_mode = (
        raw_pdf.strip().lower()
        if isinstance(raw_pdf, str)
        else CHAT_PDF_FALLBACK_MODE_OFF
    )
    return audio_mode, pdf_mode


def _decode_b64(data: str) -> bytes | None:
    stripped = data.strip()
    if not stripped:
        return None
    try:
        decoded = base64.b64decode(stripped, validate=False)
        return decoded if decoded else None
    except binascii.Error, ValueError:
        return None


def _decode_data_uri(url: str) -> tuple[bytes, str] | None:
    match = _DATA_URI_RE.match(url.strip())
    if match is None:
        return None
    mime = match.group(1).strip().lower()
    raw = _decode_b64(match.group(2))
    if raw is None:
        return None
    return raw, mime


def _audio_block_bytes(block: Mapping[str, Any]) -> tuple[bytes, str, str] | None:
    btype = str(block.get("type") or "").lower()
    if btype != "input_audio":
        return None
    inner = block.get("input_audio")
    if not isinstance(inner, Mapping):
        return None
    raw_data = inner.get("data")
    if not isinstance(raw_data, str):
        return None
    decoded = _decode_b64(raw_data)
    if decoded is None:
        return None
    fmt = str(inner.get("format") or "wav").strip().lower()
    mime = _AUDIO_FORMAT_MIME.get(fmt, f"audio/{fmt or 'wav'}")
    return decoded, mime, f"audio.{fmt or 'wav'}"


def _pdf_block_bytes(block: Mapping[str, Any]) -> tuple[bytes, str, str] | None:
    btype = str(block.get("type") or "").lower()
    if btype == "document":
        source = block.get("source")
        if (
            isinstance(source, Mapping)
            and str(source.get("type") or "").lower() == "base64"
            and str(source.get("media_type") or "").lower() == "application/pdf"
            and isinstance(source.get("data"), str)
        ):
            decoded = _decode_b64(source["data"])
            if decoded is not None:
                return decoded, "application/pdf", "document.pdf"
    if btype == "file":
        inner = block.get("file")
        if isinstance(inner, Mapping):
            file_data = inner.get("file_data")
            filename = str(inner.get("filename") or "document.pdf")
            if isinstance(file_data, str):
                uri = _decode_data_uri(file_data)
                if uri is not None and uri[1] == "application/pdf":
                    return uri[0], uri[1], filename
    if btype == "image_url":
        inner = block.get("image_url")
        url_val = inner.get("url") if isinstance(inner, Mapping) else inner
        if isinstance(url_val, str):
            uri = _decode_data_uri(url_val)
            if uri is not None and uri[1] == "application/pdf":
                return uri[0], uri[1], "document.pdf"
    return None


async def apply_chat_attachment_fallback(
    messages: list[dict[str, Any]],
    *,
    settings: Settings,
    transcribe: AttachmentConverter | None = None,
    ocr: AttachmentConverter | None = None,
    supports_native_audio: bool | None = None,
    supports_native_pdf: bool | None = None,
) -> AttachmentFallbackResult:
    """Convert inline audio/PDF blocks when opted in and the model lacks native support.

    When both ``CHAT_AUDIO_FALLBACK_MODE`` and ``CHAT_PDF_FALLBACK_MODE`` are
    ``"off"``, returns ``messages`` untouched with ``changed=False``.
    """

    audio_mode, pdf_mode = fallback_modes(settings)
    do_audio = (
        audio_mode == CHAT_AUDIO_FALLBACK_MODE_ASR
        and transcribe is not None
        and supports_native_audio is not True
    )
    do_pdf = (
        pdf_mode == CHAT_PDF_FALLBACK_MODE_OCR
        and ocr is not None
        and supports_native_pdf is not True
    )
    if not do_audio and not do_pdf:
        return AttachmentFallbackResult(messages=messages, changed=False)

    new_messages: list[dict[str, Any]] = []
    audio_count = 0
    pdf_count = 0
    changed = False

    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            new_messages.append(msg)
            continue
        msg_changed = False
        new_blocks: list[Any] = []
        for block in content:
            if not isinstance(block, Mapping):
                new_blocks.append(block)
                continue
            if do_audio and transcribe is not None:
                audio_info = _audio_block_bytes(block)
                if audio_info is not None:
                    raw, mime, filename = audio_info
                    try:
                        transcript = (await transcribe(raw, mime, filename)).strip()
                    except Exception as exc:
                        logger.warning(
                            "CHAT AUDIO FALLBACK: transcription failed ({}); keeping original block",
                            type(exc).__name__,
                        )
                        new_blocks.append(block)
                        continue
                    new_blocks.append(
                        {"type": "text", "text": f"[Audio transcript: {transcript}]"}
                    )
                    audio_count += 1
                    msg_changed = True
                    changed = True
                    continue
            if do_pdf and ocr is not None:
                pdf_info = _pdf_block_bytes(block)
                if pdf_info is not None:
                    raw, mime, filename = pdf_info
                    try:
                        extracted = (await ocr(raw, mime, filename)).strip()
                    except Exception as exc:
                        logger.warning(
                            "CHAT PDF FALLBACK: OCR failed ({}); keeping original block",
                            type(exc).__name__,
                        )
                        new_blocks.append(block)
                        continue
                    new_blocks.append(
                        {"type": "text", "text": f"[Document text: {extracted}]"}
                    )
                    pdf_count += 1
                    msg_changed = True
                    changed = True
                    continue
            new_blocks.append(block)
        if msg_changed:
            updated = dict(msg)
            updated["content"] = new_blocks
            new_messages.append(updated)
        else:
            new_messages.append(msg)

    return AttachmentFallbackResult(
        messages=new_messages if changed else messages,
        audio_converted=audio_count,
        pdf_converted=pdf_count,
        changed=changed,
    )
