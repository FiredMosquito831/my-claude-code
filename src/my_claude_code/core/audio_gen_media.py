"""Pure parser/normalizer for music and SFX generation responses.

Supports binary audio responses (WAV/MP3/OGG/FLAC/etc.) as well as JSON
envelopes from:

- OpenAI-style audio generation (``{"audio": "<b64>"}``, ``{"b64_json": "<b64>"}``,
  ``{"data": [{"b64_json"|"audio"|"url": ...}]}``, ``{"url": "https://..."}``)
- OpenRouter chat/audio models (``choices[0].message.audio.data`` or content parts)
- MiniMax music generation (``{"data": {"audio": "<hex or url>"}}``)

Never performs network I/O: when a JSON response contains only a URL, it is
returned on :attr:`ParsedAudioGenAnswer.url` so the caller fetches it via the
SSRF-safe, credential-stripping downloader (``providers.media.download``).
"""

import base64
import binascii
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from my_claude_code.core.openai_speech import wav_seconds

_WAV_TYPES = frozenset({"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"})
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_DATA_URI_RE = re.compile(r"^data:([^;,]+);base64,(.+)$", re.DOTALL | re.IGNORECASE)

_FORMAT_TO_MIME: Mapping[str, str] = {
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "wav": "audio/wav",
    "ogg": "audio/ogg",
    "opus": "audio/ogg",
    "flac": "audio/flac",
    "aac": "audio/aac",
    "m4a": "audio/mp4",
    "pcm": "audio/pcm",
}


class AudioGenAnswerError(ValueError):
    """Raised when a 2xx audio-generation body cannot be normalized to audio."""


@dataclass(frozen=True, slots=True)
class ParsedAudioGenAnswer:
    """Normalized result from one music or sound-effect upstream response."""

    audio_bytes: bytes | None = None
    content_type: str = "audio/mpeg"
    url: str | None = None
    usage: dict[str, Any] | None = None
    audio_seconds: float | None = None
    text: str | None = None


def _base_type(content_type: str | None) -> str:
    if not content_type:
        return ""
    return content_type.split(";")[0].strip().lower()


def _sniff_audio_mime(data: bytes, fallback: str = "audio/mpeg") -> str:
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:3] == b"ID3" or (
        len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0
    ):
        return "audio/mpeg"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"fLaC":
        return "audio/flac"
    return fallback


def _decode_data_uri(value: str) -> tuple[bytes, str] | None:
    match = _DATA_URI_RE.match(value.strip())
    if match is None:
        return None
    mime = match.group(1).strip().lower() or "audio/mpeg"
    b64 = match.group(2).strip()
    try:
        return base64.b64decode(b64, validate=False), mime
    except binascii.Error, ValueError:
        return None


def _decode_b64_or_hex(
    value: str, *, allow_hex: bool = False, mime_hint: str | None = None
) -> tuple[bytes, str] | None:
    stripped = value.strip()
    if not stripped:
        return None
    uri = _decode_data_uri(stripped)
    if uri is not None:
        return uri
    if (
        allow_hex
        and len(stripped) >= 8
        and len(stripped) % 2 == 0
        and _HEX_RE.match(stripped)
    ):
        try:
            raw = bytes.fromhex(stripped)
            if raw:
                return raw, _sniff_audio_mime(raw, mime_hint or "audio/mpeg")
        except ValueError:
            pass
    try:
        raw = base64.b64decode(stripped, validate=True)
        if raw:
            return raw, _sniff_audio_mime(raw, mime_hint or "audio/mpeg")
    except binascii.Error, ValueError:
        pass
    return None


def _extract_usage(payload: Mapping[str, Any]) -> dict[str, Any] | None:
    raw = payload.get("usage")
    if isinstance(raw, Mapping):
        return {str(k): v for k, v in raw.items()}
    return None


def _extract_duration(
    payload: Mapping[str, Any], raw_bytes: bytes | None, mime: str
) -> float | None:
    extra = payload.get("extra_info")
    if isinstance(extra, Mapping):
        length = extra.get("audio_length")
        if (
            isinstance(length, int | float)
            and not isinstance(length, bool)
            and length > 0
        ):
            # MiniMax reports ``audio_length`` in milliseconds.
            return float(length) / 1000.0
    for key in ("duration_seconds", "duration", "audio_seconds"):
        value = payload.get(key)
        if isinstance(value, int | float) and not isinstance(value, bool) and value > 0:
            return float(value)
    if raw_bytes is not None and (mime in _WAV_TYPES or raw_bytes[:4] == b"RIFF"):
        return wav_seconds(raw_bytes)
    return None


def _mime_for_format(value: Any, fallback: str = "audio/mpeg") -> str:
    if isinstance(value, str) and value.strip():
        return _FORMAT_TO_MIME.get(value.strip().lower(), fallback)
    return fallback


def _is_http_url(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower().startswith(
        ("http://", "https://")
    )


def _parse_openrouter_choices(
    payload: Mapping[str, Any],
) -> ParsedAudioGenAnswer | None:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, Mapping):
        return None
    message = first.get("message")
    if not isinstance(message, Mapping):
        return None
    usage = _extract_usage(payload)
    text_parts: list[str] = []
    audio_block = message.get("audio")
    if isinstance(audio_block, Mapping):
        transcript = audio_block.get("transcript")
        if isinstance(transcript, str) and transcript.strip():
            text_parts.append(transcript.strip())
        raw_url = audio_block.get("url")
        if _is_http_url(raw_url):
            return ParsedAudioGenAnswer(
                url=raw_url.strip(),
                usage=usage,
                audio_seconds=_extract_duration(payload, None, "audio/mpeg"),
                text="\n".join(text_parts) or None,
            )
        raw_data = audio_block.get("data")
        if isinstance(raw_data, str):
            mime_hint = _mime_for_format(audio_block.get("format"), "audio/mpeg")
            decoded = _decode_b64_or_hex(raw_data, mime_hint=mime_hint)
            if decoded is not None:
                raw_bytes, mime = decoded
                return ParsedAudioGenAnswer(
                    audio_bytes=raw_bytes,
                    content_type=mime,
                    usage=usage,
                    audio_seconds=_extract_duration(payload, raw_bytes, mime),
                    text="\n".join(text_parts) or None,
                )
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, Mapping):
                continue
            ptype = str(part.get("type") or "").lower()
            if ptype == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
            elif ptype in {"input_audio", "output_audio", "audio"}:
                inner = (
                    part.get(ptype) if isinstance(part.get(ptype), Mapping) else part
                )
                raw_data = inner.get("data")
                if isinstance(raw_data, str):
                    mime_hint = _mime_for_format(inner.get("format"), "audio/mpeg")
                    decoded = _decode_b64_or_hex(raw_data, mime_hint=mime_hint)
                    if decoded is not None:
                        raw_bytes, mime = decoded
                        return ParsedAudioGenAnswer(
                            audio_bytes=raw_bytes,
                            content_type=mime,
                            usage=usage,
                            audio_seconds=_extract_duration(payload, raw_bytes, mime),
                            text="\n".join(text_parts) or None,
                        )
            elif ptype == "audio_url":
                inner = part.get("audio_url")
                url_val = inner.get("url") if isinstance(inner, Mapping) else inner
                if _is_http_url(url_val):
                    return ParsedAudioGenAnswer(
                        url=url_val.strip(),
                        usage=usage,
                        audio_seconds=_extract_duration(payload, None, "audio/mpeg"),
                        text="\n".join(text_parts) or None,
                    )
                if isinstance(url_val, str):
                    uri = _decode_data_uri(url_val)
                    if uri is not None:
                        raw_bytes, mime = uri
                        return ParsedAudioGenAnswer(
                            audio_bytes=raw_bytes,
                            content_type=mime,
                            usage=usage,
                            audio_seconds=_extract_duration(payload, raw_bytes, mime),
                            text="\n".join(text_parts) or None,
                        )
    return None


def parse_audio_gen_answer(
    body: bytes,
    content_type: str | None = None,
    *,
    allow_hex: bool = False,
) -> ParsedAudioGenAnswer:
    """Normalize a binary or JSON music/SFX upstream answer."""

    if not body:
        raise AudioGenAnswerError("an empty audio generation body")
    base_ct = _base_type(content_type)
    is_json = base_ct in {"application/json", "text/json"} or (
        not base_ct.startswith("audio/")
        and base_ct != "application/octet-stream"
        and body.lstrip()[:1] == b"{"
    )
    if not is_json:
        mime = base_ct if base_ct.startswith("audio/") else _sniff_audio_mime(body)
        seconds = (
            wav_seconds(body) if (mime in _WAV_TYPES or body[:4] == b"RIFF") else None
        )
        return ParsedAudioGenAnswer(
            audio_bytes=body,
            content_type=mime,
            audio_seconds=seconds,
        )

    try:
        payload = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise AudioGenAnswerError("invalid JSON in audio generation response") from exc
    if not isinstance(payload, Mapping):
        raise AudioGenAnswerError("non-object JSON in audio generation response")

    # OpenRouter chat/audio response
    or_answer = _parse_openrouter_choices(payload)
    if or_answer is not None:
        return or_answer

    usage = _extract_usage(payload)
    mime_hint = _mime_for_format(
        payload.get("format") or payload.get("output_format"), "audio/mpeg"
    )

    # MiniMax / nested {"data": {"audio": "<hex or url>"}}
    raw_data = payload.get("data")
    if isinstance(raw_data, Mapping):
        nested_audio = raw_data.get("audio") or raw_data.get("b64_json")
        if _is_http_url(nested_audio):
            return ParsedAudioGenAnswer(
                url=nested_audio.strip(),
                usage=usage,
                audio_seconds=_extract_duration(payload, None, mime_hint),
            )
        if isinstance(nested_audio, str):
            decoded = _decode_b64_or_hex(
                nested_audio, allow_hex=allow_hex, mime_hint=mime_hint
            )
            if decoded is not None:
                raw_bytes, mime = decoded
                return ParsedAudioGenAnswer(
                    audio_bytes=raw_bytes,
                    content_type=mime,
                    usage=usage,
                    audio_seconds=_extract_duration(payload, raw_bytes, mime),
                )
        nested_url = raw_data.get("url") or raw_data.get("audio_url")
        if _is_http_url(nested_url):
            return ParsedAudioGenAnswer(
                url=nested_url.strip(),
                usage=usage,
                audio_seconds=_extract_duration(payload, None, mime_hint),
            )

    # OpenAI list {"data": [{"b64_json"|"audio"|"url": ...}]}
    if isinstance(raw_data, list) and raw_data:
        first = raw_data[0]
        if isinstance(first, Mapping):
            first_mime = _mime_for_format(first.get("format"), mime_hint)
            b64_val = first.get("b64_json") or first.get("audio")
            if isinstance(b64_val, str):
                if _is_http_url(b64_val):
                    return ParsedAudioGenAnswer(
                        url=b64_val.strip(),
                        usage=usage,
                        audio_seconds=_extract_duration(payload, None, first_mime),
                    )
                decoded = _decode_b64_or_hex(
                    b64_val, allow_hex=allow_hex, mime_hint=first_mime
                )
                if decoded is not None:
                    raw_bytes, mime = decoded
                    return ParsedAudioGenAnswer(
                        audio_bytes=raw_bytes,
                        content_type=mime,
                        usage=usage,
                        audio_seconds=_extract_duration(payload, raw_bytes, mime),
                    )
            url_val = first.get("url") or first.get("audio_url")
            if _is_http_url(url_val):
                return ParsedAudioGenAnswer(
                    url=url_val.strip(),
                    usage=usage,
                    audio_seconds=_extract_duration(payload, None, first_mime),
                )

    # Top-level {"b64_json"|"audio"|"url": ...}
    for key in ("b64_json", "audio"):
        val = payload.get(key)
        if _is_http_url(val):
            return ParsedAudioGenAnswer(
                url=val.strip(),
                usage=usage,
                audio_seconds=_extract_duration(payload, None, mime_hint),
            )
        if isinstance(val, str):
            decoded = _decode_b64_or_hex(val, allow_hex=allow_hex, mime_hint=mime_hint)
            if decoded is not None:
                raw_bytes, mime = decoded
                return ParsedAudioGenAnswer(
                    audio_bytes=raw_bytes,
                    content_type=mime,
                    usage=usage,
                    audio_seconds=_extract_duration(payload, raw_bytes, mime),
                )

    for key in ("url", "audio_url"):
        val = payload.get(key)
        if _is_http_url(val):
            return ParsedAudioGenAnswer(
                url=val.strip(),
                usage=usage,
                audio_seconds=_extract_duration(payload, None, mime_hint),
            )

    raise AudioGenAnswerError("no audio payload or URL found in JSON response")
