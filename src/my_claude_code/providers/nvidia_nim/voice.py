"""NVIDIA NIM / Riva offline ASR for voice notes and media rail (provider-owned transport)."""

import asyncio
import importlib
import json
import os
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.config.constants import NIM_ASR_FUNCTION_IDS_ENV
from my_claude_code.config.env_files import env_file_override
from my_claude_code.config.media_overrides import (
    current_media_overrides,
    effective_media_override,
)
from my_claude_code.config.media_surfaces import MEDIA_OPERATION_TRANSCRIBE
from my_claude_code.config.settings import Settings
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.core.voice_remediation import voice_extra_remediation

# NVIDIA NIM Whisper / Riva model mapping: (function_id, language_code)
_NIM_ASR_MODEL_MAP: dict[str, tuple[str, str]] = {
    "nvidia/parakeet-ctc-0.6b-zh-tw": ("8473f56d-51ef-473c-bb26-efd4f5def2bf", "zh-TW"),
    "nvidia/parakeet-ctc-0.6b-zh-cn": ("9add5ef7-322e-47e0-ad7a-5653fb8d259b", "zh-CN"),
    # function-id from NVIDIA NIM API docs (parakeet-ctc-0.6b-es).
    "nvidia/parakeet-ctc-0.6b-es": ("a9eeee8f-b509-4712-b19d-194361fa5f31", "es-US"),
    "nvidia/parakeet-ctc-0.6b-vi": ("f3dff2bb-99f9-403d-a5f1-f574a757deb0", "vi-VN"),
    "nvidia/parakeet-ctc-1.1b-asr": ("1598d209-5e27-4d3c-8079-4751568b1081", "en-US"),
    "nvidia/parakeet-ctc-0.6b-asr": ("d8dd4e9b-fbf5-4fb0-9dba-8cf436c8d965", "en-US"),
    "nvidia/parakeet-1.1b-rnnt-multilingual-asr": (
        "71203149-d3b7-4460-8231-1be2543a1fca",
        "",
    ),
    "nvidia/parakeet-tdt-0.6b-v2": ("d3fe9151-442b-4204-a70d-5fcc597fd610", "en-US"),
    # Common alias without the -v2 suffix routed to the verified v2 NVCF function.
    "nvidia/parakeet-tdt-0.6b": ("d3fe9151-442b-4204-a70d-5fcc597fd610", "en-US"),
    "nvidia/canary-1b-asr": ("b0e8b4a5-217c-40b7-9b96-17d84e666317", ""),
    "openai/whisper-large-v3": ("b702f636-f60c-4a3d-a6f4-f3568c13bd7d", "multi"),
}

_RIVA_SERVER = "grpc.nvcf.nvidia.com:443"

_GRPC_STATUS_MAP: dict[str, tuple[FailureKind, int, bool]] = {
    "UNAUTHENTICATED": (FailureKind.AUTHENTICATION, 401, False),
    "PERMISSION_DENIED": (FailureKind.PERMISSION, 403, False),
    "NOT_FOUND": (FailureKind.UPSTREAM, 404, False),
    "INVALID_ARGUMENT": (FailureKind.INVALID_REQUEST, 400, False),
    "RESOURCE_EXHAUSTED": (FailureKind.RATE_LIMIT, 429, True),
    "DEADLINE_EXCEEDED": (FailureKind.TIMEOUT, 504, True),
    "UNAVAILABLE": (FailureKind.UNAVAILABLE, 503, True),
    "INTERNAL": (FailureKind.UPSTREAM, 502, True),
}


def _parse_uuid(value: str) -> str | None:
    cleaned = value.strip()
    if len(cleaned) != 36 or cleaned.count("-") != 4:
        return None
    try:
        return str(uuid.UUID(cleaned))
    except ValueError:
        return None


def _parse_function_id_entry(raw: object) -> tuple[str, str] | None:
    if isinstance(raw, str):
        parsed = _parse_uuid(raw)
        return (parsed, "") if parsed is not None else None
    if isinstance(raw, (list, tuple)) and len(raw) >= 1 and isinstance(raw[0], str):
        parsed = _parse_uuid(raw[0])
        if parsed is None:
            return None
        lang = raw[1].strip() if len(raw) >= 2 and isinstance(raw[1], str) else ""
        return parsed, lang
    if isinstance(raw, Mapping):
        fid = raw.get("function_id")
        if not isinstance(fid, str):
            return None
        parsed = _parse_uuid(fid)
        if parsed is None:
            return None
        lang_raw = raw.get("language")
        lang = lang_raw.strip() if isinstance(lang_raw, str) else ""
        return parsed, lang
    return None


def _configured_asr_function_ids() -> dict[str, tuple[str, str]]:
    raw = os.getenv(NIM_ASR_FUNCTION_IDS_ENV)
    if raw is None:
        raw = env_file_override(Settings.model_config, NIM_ASR_FUNCTION_IDS_ENV)
    if not raw or not raw.strip():
        return {}
    text = raw.strip()
    configured: dict[str, tuple[str, str]] = {}
    if text.startswith("{"):
        try:
            doc = json.loads(text)
        except ValueError:
            logger.warning(
                "Ignoring invalid JSON in {} environment variable",
                NIM_ASR_FUNCTION_IDS_ENV,
            )
            return {}
        if isinstance(doc, Mapping):
            for key, value in doc.items():
                if not isinstance(key, str) or not key.strip():
                    continue
                entry = _parse_function_id_entry(value)
                if entry is not None:
                    configured[key.strip().lower()] = entry
        return configured

    for item in text.split(","):
        slug, sep, fn_id = item.partition("=")
        if not sep or not slug.strip():
            continue
        parsed = _parse_uuid(fn_id)
        if parsed is not None:
            configured[slug.strip().lower()] = (parsed, "")
    return configured


def _resolve_riva_function_id(
    model: str,
    *,
    function_ids: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Resolve ``model`` to ``(nvcf_function_uuid, default_language)`` or raise 400."""

    cleaned = model.strip()
    if not cleaned:
        raise ExecutionFailure(
            kind=FailureKind.INVALID_REQUEST,
            status_code=400,
            message="NVIDIA NIM transcription requires a non-empty model or function id.",
            retryable=False,
        )

    if "@" in cleaned:
        slug, _, suffix = cleaned.rpartition("@")
        parsed_suffix = _parse_uuid(suffix)
        if parsed_suffix is None:
            raise ExecutionFailure(
                kind=FailureKind.INVALID_REQUEST,
                status_code=400,
                message=(
                    f"No NVIDIA NIM config found for model: {cleaned}. "
                    "Expected '<model>@<uuid>' with a valid 36-character NVCF UUID function-id."
                ),
                retryable=False,
            )
        mapped_slug = _NIM_ASR_MODEL_MAP.get(slug.strip().lower())
        default_lang = mapped_slug[1] if mapped_slug is not None else ""
        return parsed_suffix, default_lang

    lowered = cleaned.lower()
    if function_ids is not None:
        for key, value in function_ids.items():
            if isinstance(key, str) and key.strip().lower() == lowered:
                entry = _parse_function_id_entry(value)
                if entry is not None:
                    return entry
    configured = _configured_asr_function_ids()
    if lowered in configured:
        return configured[lowered]

    override = effective_media_override(
        current_media_overrides(),
        f"nvidia_nim/{cleaned}",
        MEDIA_OPERATION_TRANSCRIBE,
    )
    if not override.is_empty:
        override_fn = override.param_defaults.get("function_id")
        if isinstance(override_fn, str):
            parsed_override = _parse_uuid(override_fn)
            if parsed_override is not None:
                override_lang = override.param_defaults.get("language")
                return (
                    parsed_override,
                    override_lang.strip() if isinstance(override_lang, str) else "",
                )

    mapped = _NIM_ASR_MODEL_MAP.get(cleaned) or _NIM_ASR_MODEL_MAP.get(lowered)
    if mapped is not None:
        return mapped

    parsed_raw = _parse_uuid(cleaned)
    if parsed_raw is not None:
        return parsed_raw, ""

    raise ExecutionFailure(
        kind=FailureKind.INVALID_REQUEST,
        status_code=400,
        message=(
            f"No NVIDIA NIM config found for model: {cleaned}. "
            f"Supported models: {', '.join(_NIM_ASR_MODEL_MAP)}. "
            "Pass a valid NVCF UUID function-id (or '<model>@<uuid>'), or configure "
            f"{NIM_ASR_FUNCTION_IDS_ENV}."
        ),
        retryable=False,
    )


def _import_riva_client(riva_client_module: Any = None) -> Any:
    if riva_client_module is not None:
        return riva_client_module
    import riva.client

    return riva.client


def _sanitize_grpc_details(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = " ".join(raw.split())
    if len(cleaned) > 300:
        return f"{cleaned[:297]}..."
    return cleaned


def _map_riva_grpc_error(exc: BaseException) -> ExecutionFailure | None:
    """Translate ``grpc.RpcError`` (or duck-typed gRPC error) into ``ExecutionFailure``."""

    grpc_mod: Any = None
    try:
        grpc_mod = importlib.import_module("grpc")
    except ImportError:
        grpc_mod = None

    code_fn = getattr(exc, "code", None)
    details_fn = getattr(exc, "details", None)
    is_rpc = (grpc_mod is not None and isinstance(exc, grpc_mod.RpcError)) or (
        callable(code_fn) and callable(details_fn)
    )
    if not is_rpc or not callable(code_fn):
        return None

    raw_code = code_fn()
    code_name = (
        str(getattr(raw_code, "name", None) or raw_code).split(".")[-1].strip().upper()
    )
    kind, status_code, retryable = _GRPC_STATUS_MAP.get(
        code_name, (FailureKind.UPSTREAM, 502, False)
    )
    raw_details = details_fn() if callable(details_fn) else ""
    details = _sanitize_grpc_details(raw_details)
    suffix = f": {details}" if details else ""
    return ExecutionFailure(
        kind=kind,
        status_code=status_code,
        message=f"NVIDIA NIM Riva gRPC {code_name or 'ERROR'}{suffix}",
        retryable=retryable,
    )


def _run_riva_recognize(
    data: bytes,
    *,
    function_id: str,
    language_code: str,
    api_key: str,
    riva_client: Any,
) -> str:
    auth = riva_client.Auth(
        use_ssl=True,
        uri=_RIVA_SERVER,
        metadata_args=[
            ["function-id", function_id],
            ["authorization", f"Bearer {api_key}"],
        ],
    )
    try:
        asr_service = riva_client.ASRService(auth)
        config = riva_client.RecognitionConfig(
            language_code=language_code,
            max_alternatives=1,
            verbatim_transcripts=True,
        )
        response = asr_service.offline_recognize(data, config)
        transcript = ""
        results = getattr(response, "results", None)
        if results and results[0].alternatives:
            transcript = results[0].alternatives[0].transcript
        logger.debug("NIM transcription: {} chars", len(transcript))
        return transcript
    except Exception as exc:
        mapped = _map_riva_grpc_error(exc)
        if mapped is not None:
            raise mapped from exc
        raise
    finally:
        auth.channel.close()


def transcribe_riva_bytes(
    audio_bytes: bytes,
    *,
    model: str,
    api_key: str,
    language: str | None = None,
    riva_client_module: Any = None,
    response_format: str = "json",
) -> tuple[bytes, str]:
    """Synchronously transcribe raw audio bytes via NVIDIA NIM Riva gRPC.

    Must be invoked off the event loop (e.g. ``asyncio.to_thread``).
    Returns ``(response_body, content_type)`` in OpenAI transcription format.
    """

    cleaned_key = api_key.strip()
    if not cleaned_key:
        raise ExecutionFailure(
            kind=FailureKind.INVALID_REQUEST,
            status_code=400,
            message=(
                "NVIDIA NIM transcription requires a non-empty "
                "nvidia_nim_api_key (configure NVIDIA_NIM_API_KEY)."
            ),
            retryable=False,
        )
    normalized_format = (
        response_format.strip().lower()
        if isinstance(response_format, str) and response_format.strip()
        else "json"
    )
    if normalized_format not in {"json", "text"}:
        raise ExecutionFailure(
            kind=FailureKind.INVALID_REQUEST,
            status_code=400,
            message=(
                f"NVIDIA NIM Riva gRPC transcription does not support "
                f"response_format={response_format!r} (supported: 'json', 'text')."
            ),
            retryable=False,
        )
    function_id, default_lang = _resolve_riva_function_id(model)
    language_code = (
        language.strip()
        if isinstance(language, str) and language.strip()
        else default_lang
    )
    try:
        client_mod = _import_riva_client(riva_client_module)
    except ImportError as exc:
        raise ExecutionFailure(
            kind=FailureKind.UPSTREAM,
            status_code=501,
            message=(
                "NVIDIA NIM Riva gRPC transcription requires the voice extra. "
                f"{voice_extra_remediation('voice')}"
            ),
            retryable=False,
        ) from exc

    transcript = _run_riva_recognize(
        audio_bytes,
        function_id=function_id,
        language_code=language_code,
        api_key=cleaned_key,
        riva_client=client_mod,
    )
    if normalized_format == "text":
        return transcript.encode("utf-8"), "text/plain; charset=utf-8"
    payload = json.dumps({"text": transcript}, ensure_ascii=False).encode("utf-8")
    return payload, "application/json"


class NvidiaNimTranscriber:
    """Own configured NVIDIA NIM / Riva transcription."""

    def __init__(self, *, model: str, api_key: str) -> None:
        self._model = model
        self._key = api_key.strip()
        self._lock = asyncio.Lock()
        self._closed = False

    async def transcribe(self, file_path: Path) -> str:
        """Transcribe one audio file without blocking the event loop."""
        async with self._lock:
            if self._closed:
                raise RuntimeError("NVIDIA NIM transcriber is closed.")
            worker = asyncio.create_task(
                asyncio.to_thread(self._transcribe_sync, file_path)
            )
            try:
                return await asyncio.shield(worker)
            except asyncio.CancelledError:
                await _wait_for_thread_exit(worker)
                raise

    async def close(self) -> None:
        """Close this stateless adapter to future work."""
        self._closed = True
        async with self._lock:
            self._key = ""

    def _transcribe_sync(self, file_path: Path) -> str:
        if not self._key:
            raise ValueError(
                "NVIDIA NIM transcription requires a non-empty "
                "nvidia_nim_api_key (configure NVIDIA_NIM_API_KEY)."
            )
        try:
            function_id, language_code = _resolve_riva_function_id(self._model)
        except ExecutionFailure as exc:
            raise ValueError(exc.message) from exc
        try:
            client_mod = _import_riva_client()
        except ImportError as exc:
            raise ImportError(
                "NVIDIA NIM transcription requires the voice extra. "
                f"{voice_extra_remediation('voice')}"
            ) from exc

        data = file_path.read_bytes()
        transcript = _run_riva_recognize(
            data,
            function_id=function_id,
            language_code=language_code,
            api_key=self._key,
            riva_client=client_mod,
        )
        return transcript or "(no speech detected)"


async def _wait_for_thread_exit(worker: asyncio.Task[str]) -> None:
    """Wait through repeated caller cancellation without cancelling thread work."""
    while not worker.done():
        try:
            await asyncio.shield(asyncio.wait((worker,)))
        except asyncio.CancelledError:
            continue
    if not worker.cancelled():
        worker.exception()
