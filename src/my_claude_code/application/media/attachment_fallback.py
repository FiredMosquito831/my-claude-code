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
- Empty, blank, or failed ASR/OCR conversions preserve the original attachment
  block verbatim (never emitting ``"[Audio transcript: ]"`` or
  ``"[Document text: ]"``).
- Repeated attachments inside the same request are converted once via a
  per-request ``(sha256_bytes, operation, model, options_key)`` dict with zero
  cross-request retention.
- Large base64 payloads (>= 16 KiB) are decoded and SHA-256 hashed off the
  event loop via ``asyncio.to_thread``.
"""

import asyncio
import base64
import binascii
import hashlib
import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from loguru import logger

from my_claude_code.config.constants import (
    CHAT_AUDIO_FALLBACK_MODE_ASR,
    CHAT_AUDIO_FALLBACK_MODE_OFF,
    CHAT_PDF_FALLBACK_MODE_OCR,
    CHAT_PDF_FALLBACK_MODE_OFF,
)
from my_claude_code.config.settings import Settings

_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)
_OFFLOAD_B64_THRESHOLD_CHARS = 16 * 1024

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


@dataclass(frozen=True, slots=True)
class AttachmentConversionOutcome:
    """Structured result of one fallback ASR/OCR conversion attempt."""

    status: Literal["ok", "empty", "error"]
    text: str = ""


#: Async callback: ``(raw_bytes, mime_type, filename) -> outcome or text``.
type AttachmentConverter = Callable[
    [bytes, str, str], Awaitable[AttachmentConversionOutcome | str]
]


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
    """Strictly decode base64 while permitting ASCII whitespace line-wrapping."""
    compact = "".join(data.split())
    if not compact:
        return None
    try:
        decoded = base64.b64decode(compact, validate=True)
        return decoded if decoded else None
    except binascii.Error, ValueError:
        return None


def _decode_b64_and_hash(data: str) -> tuple[bytes, str] | None:
    decoded = _decode_b64(data)
    if decoded is None:
        return None
    return decoded, hashlib.sha256(decoded).hexdigest()


async def _decode_and_hash_async(data: str) -> tuple[bytes, str] | None:
    if len(data) >= _OFFLOAD_B64_THRESHOLD_CHARS:
        return await asyncio.to_thread(_decode_b64_and_hash, data)
    return _decode_b64_and_hash(data)


async def _decode_data_uri_async(url: str) -> tuple[bytes, str, str] | None:
    match = _DATA_URI_RE.match(url.strip())
    if match is None:
        return None
    mime = match.group(1).strip().lower()
    decoded = await _decode_and_hash_async(match.group(2))
    if decoded is None:
        return None
    raw, digest = decoded
    return raw, digest, mime


async def _audio_block_bytes_async(
    block: Mapping[str, Any],
) -> tuple[bytes, str, str, str] | None:
    btype = str(block.get("type") or "").lower()
    if btype != "input_audio":
        return None
    inner = block.get("input_audio")
    if not isinstance(inner, Mapping):
        return None
    raw_data = inner.get("data")
    if not isinstance(raw_data, str):
        return None
    decoded = await _decode_and_hash_async(raw_data)
    if decoded is None:
        return None
    raw, digest = decoded
    fmt = str(inner.get("format") or "wav").strip().lower()
    mime = _AUDIO_FORMAT_MIME.get(fmt, f"audio/{fmt or 'wav'}")
    return raw, digest, mime, f"audio.{fmt or 'wav'}"


async def _pdf_block_bytes_async(
    block: Mapping[str, Any],
) -> tuple[bytes, str, str, str] | None:
    btype = str(block.get("type") or "").lower()
    if btype == "document":
        source = block.get("source")
        if (
            isinstance(source, Mapping)
            and str(source.get("type") or "").lower() == "base64"
            and str(source.get("media_type") or "").lower() == "application/pdf"
            and isinstance(source.get("data"), str)
        ):
            decoded = await _decode_and_hash_async(source["data"])
            if decoded is not None:
                raw, digest = decoded
                return raw, digest, "application/pdf", "document.pdf"
    if btype == "file":
        inner = block.get("file")
        if isinstance(inner, Mapping):
            file_data = inner.get("file_data")
            filename = str(inner.get("filename") or "document.pdf")
            if isinstance(file_data, str):
                uri = await _decode_data_uri_async(file_data)
                if uri is not None and uri[2] == "application/pdf":
                    return uri[0], uri[1], uri[2], filename
    if btype == "image_url":
        inner = block.get("image_url")
        url_val = inner.get("url") if isinstance(inner, Mapping) else inner
        if isinstance(url_val, str):
            uri = await _decode_data_uri_async(url_val)
            if uri is not None and uri[2] == "application/pdf":
                return uri[0], uri[1], uri[2], "document.pdf"
    return None


def _normalize_outcome(
    raw_outcome: AttachmentConversionOutcome | str,
) -> AttachmentConversionOutcome:
    if isinstance(raw_outcome, AttachmentConversionOutcome):
        text = raw_outcome.text.strip()
        if raw_outcome.status == "ok" and text:
            return AttachmentConversionOutcome(status="ok", text=text)
        return AttachmentConversionOutcome(
            status="error" if raw_outcome.status == "error" else "empty", text=""
        )
    text = raw_outcome.strip()
    if not text:
        return AttachmentConversionOutcome(status="empty", text="")
    return AttachmentConversionOutcome(status="ok", text=text)


async def apply_chat_attachment_fallback(
    messages: list[dict[str, Any]],
    *,
    settings: Settings,
    transcribe: AttachmentConverter | None = None,
    ocr: AttachmentConverter | None = None,
    supports_native_audio: bool | None = None,
    supports_native_pdf: bool | None = None,
    asr_model: str = "",
    ocr_model: str = "",
    asr_options_key: tuple[tuple[str, str], ...] = (),
    ocr_options_key: tuple[tuple[str, str], ...] = (),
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
    # Per-request dedup only: zero cross-request retention.
    dedup: dict[
        tuple[str, str, str, tuple[tuple[str, str], ...]],
        AttachmentConversionOutcome,
    ] = {}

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
                audio_info = await _audio_block_bytes_async(block)
                if audio_info is not None:
                    raw, digest, mime, filename = audio_info
                    dedup_key = (digest, "asr", asr_model, asr_options_key)
                    outcome = dedup.get(dedup_key)
                    if outcome is None:
                        try:
                            outcome = _normalize_outcome(
                                await transcribe(raw, mime, filename)
                            )
                        except Exception as exc:
                            logger.warning(
                                "CHAT AUDIO FALLBACK: transcription failed ({}); keeping original block",
                                type(exc).__name__,
                            )
                            outcome = AttachmentConversionOutcome(status="error")
                        dedup[dedup_key] = outcome
                    if outcome.status != "ok":
                        logger.warning(
                            "CHAT AUDIO FALLBACK: status={} for {}; keeping original block",
                            outcome.status,
                            filename,
                        )
                        new_blocks.append(block)
                        continue
                    new_blocks.append(
                        {"type": "text", "text": f"[Audio transcript: {outcome.text}]"}
                    )
                    audio_count += 1
                    msg_changed = True
                    changed = True
                    continue
            if do_pdf and ocr is not None:
                pdf_info = await _pdf_block_bytes_async(block)
                if pdf_info is not None:
                    raw, digest, mime, filename = pdf_info
                    dedup_key = (digest, "ocr", ocr_model, ocr_options_key)
                    outcome = dedup.get(dedup_key)
                    if outcome is None:
                        try:
                            outcome = _normalize_outcome(await ocr(raw, mime, filename))
                        except Exception as exc:
                            logger.warning(
                                "CHAT PDF FALLBACK: OCR failed ({}); keeping original block",
                                type(exc).__name__,
                            )
                            outcome = AttachmentConversionOutcome(status="error")
                        dedup[dedup_key] = outcome
                    if outcome.status != "ok":
                        logger.warning(
                            "CHAT PDF FALLBACK: status={} for {}; keeping original block",
                            outcome.status,
                            filename,
                        )
                        new_blocks.append(block)
                        continue
                    new_blocks.append(
                        {"type": "text", "text": f"[Document text: {outcome.text}]"}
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
