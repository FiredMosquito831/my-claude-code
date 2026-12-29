"""One media call on one credential through one address.

The media counterpart of a chat leaf provider: an ``httpx.AsyncClient`` bound to
one key and one proxy leg, with a :class:`ProviderRateLimiter` of its own built
from the same provider configuration a chat leaf gets. Its retry ladder is the
frozen limiter's ``execute_with_retry`` (5xx and transport faults retried on the
same key, a 429 re-raised at once when ``RATE_LIMIT_ROUTES_AROUND_MODEL`` is on),
and whatever survives the ladder is classified by the frozen
``classify_provider_failure`` -- so the pools above read exactly the failure a
chat leaf would have raised for the same answer.

The limiter is a fresh instance, never the chat leaf's: media owns its own
books (user decision 2026-09-26 03:38 #4).

A video create is accepted only when the host names the job: a 2xx without a
job id is raised as an upstream failure here, so the executor charges the
model and falls back exactly as for any other failed attempt.

A Gemini native answer (``generateContent``, 7.66.0) is translated here, off
the loop, before it is yielded: the audio the client named, or the transcript.
An answer with neither is raised the same way (charged, falls back).

An image request marked ``inline_urls`` (``MEDIA_FALLBACK_ON_UNDOWNLOADABLE``,
7.68.0) has its URL-only pictures downloaded here, before the answer is
yielded, and handed on as ``b64_json``. A picture that cannot be downloaded
is raised the same way: the model is charged and the next one is tried --
although the host has usually billed the picture it could not deliver.
"""

import asyncio
import dataclasses
import json
import time
from collections.abc import AsyncIterator, Callable, Mapping
from typing import Protocol
from urllib.parse import quote, urlsplit

import httpx
from loguru import logger

from my_claude_code.application.media.endpoint_ladder import (
    MediaEndpointCandidate,
    ResolvedMediaEndpointLadder,
)
from my_claude_code.application.media.planner import (
    evaluate_media_policy_cost,
    has_spending_restriction,
    precall_media_usage,
)
from my_claude_code.application.media.ports import MediaProviderPort
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaChunk,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.application.media_cost import (
    MediaRateCard,
    MediaUsage,
    split_models_dev_media_cards,
)
from my_claude_code.application.openrouter_live import is_openrouter_confirmed_free
from my_claude_code.config.constants import (
    MEDIA_APPROXIMATE_PARAM_MAPPING_DEFAULT,
    MEDIA_PARAM_RECOVERY_MODE_DEFAULT,
    MEDIA_RETRY_AMBIGUOUS_POST_DEFAULT,
)
from my_claude_code.config.credentials import mask_key_label
from my_claude_code.config.media_drivers import (
    MediaDriverSpec,
    driver_spec_for_shape,
    extract_dotted_path,
    poll_host_allowed,
)
from my_claude_code.config.media_overrides import (
    MediaOverridesDocument,
    current_media_overrides,
    effective_media_override,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_DEEPGRAM_AUDIO,
    MEDIA_SHAPE_ELEVENLABS_SFX,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_NATIVE_OCR,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MEDIA_SHAPE_GEMINI_TRANSCRIBE,
    MEDIA_SHAPE_GEMINI_TRANSLATE,
    MEDIA_SHAPE_GEMINI_TTS,
    MEDIA_SHAPE_MINIMAX_MUSIC,
    MEDIA_SHAPE_MISTRAL_IMAGE_TOOL,
    MEDIA_SHAPE_MISTRAL_OCR,
    MEDIA_SHAPE_NIM_RIVA_GRPC,
    MEDIA_SHAPE_OPENAI_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE,
    MEDIA_SHAPE_OPENROUTER_IMAGES,
    MEDIA_SHAPE_VISION_OCR_CHAT,
    MISTRAL_IMAGE_FILE_CONTENT_PATH,
    MediaSurface,
    effective_surfaces_for,
    job_path,
    media_url,
    model_path,
    surface_key,
)
from my_claude_code.config.settings import (
    Settings,
    configured_media_approximate_param_mapping,
    configured_media_param_recovery_mode,
    configured_media_retry_ambiguous_post,
)
from my_claude_code.config.system_proxy import system_proxy_for
from my_claude_code.core.audio_gen_media import (
    AudioGenAnswerError,
    parse_audio_gen_answer,
)
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.core.gemini_native_media import (
    GeminiAnswerError,
    parse_gemini_image_answer,
    speech_answer,
    transcript_answer,
)
from my_claude_code.core.media_outputs import build_adaptation_report
from my_claude_code.core.mistral_media import (
    MistralAnswerError,
    images_answer,
    parse_image_tool_answer,
)
from my_claude_code.core.ocr_media import (
    OcrAnswerError,
    parse_gemini_ocr_answer,
    parse_mistral_ocr_answer,
    parse_vision_chat_ocr_answer,
)
from my_claude_code.core.openai_images import inline_image_urls, url_only_images
from my_claude_code.core.openai_videos import UpstreamJob, normalise_status, parse_job
from my_claude_code.core.openrouter_media import (
    OpenRouterAnswerError,
    parse_openrouter_image_answer,
    parse_openrouter_images_answer,
)
from my_claude_code.core.proxy_attribution import (
    DIRECT_PROXY_LABEL,
    record_proxy,
    system_proxy_label,
)
from my_claude_code.core.upstream_ladder import note_response_head
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.failure_policy import classify_provider_failure
from my_claude_code.providers.http import error_response_headers, read_error_body
from my_claude_code.providers.nvidia_nim.voice import transcribe_riva_bytes
from my_claude_code.providers.proxy_keepalive import leg_pool_kwargs
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.raw_upstream import (
    DOOR_MEDIA,
    capture_enabled,
    emit,
    media_line,
)
from my_claude_code.providers.recovery import learned_fact_store
from my_claude_code.providers.runtime.litellm_prices import litellm_media_card
from my_claude_code.providers.runtime.models_dev import (
    model_audio_prices_tiered,
    model_prices_tiered,
)
from my_claude_code.providers.runtime.openrouter_catalogue import (
    openrouter_live_catalogue,
    openrouter_live_enabled,
    openrouter_live_media_card,
)
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .adapters import _NIM_RIVA_USED, WireBody, _audio_upload, build_wire_body
from .auth_signers import auth_headers_for_driver
from .download import (
    MAX_BUFFERED_DOWNLOAD_BYTES,
    MAX_MEDIA_REDIRECTS,
    MediaDownloadBlockedError,
    ResolveHost,
    is_same_origin,
    read_bounded_bytes,
    send_media_get,
    validate_media_download_url_async,
)
from .leases import MediaLeases, leased_stream
from .param_refusal import note_param_refusal
from .recovery import (
    apply_media_preflight,
    check_media_policy,
    persist_media_recovery_facts,
    retry_plan_on_media_failure,
)
from .translation import UPLOAD_TRANSLATABLE_OPERATIONS

#: Upstream response headers carried onto a buffered media response. Only what
#: the client or the log can use; never anything that could carry a secret.
_KEPT_HEADERS = ("content-type", "x-request-id", "request-id")

#: 8.8.0: how much of a refused media answer is recorded in the raw log. The
#: error page or JSON says why the host refused; the answer bytes themselves are
#: never written. Four kilobytes matches ``ERROR_BODY_RAW_MAX_BYTES`` above the
#: transport and is what the spec named.
_MEDIA_REFUSAL_HEAD_BYTES = 4096


#: Post-send HTTP statuses where the upstream may already have accepted and
#: billed a non-idempotent generation POST.
_AMBIGUOUS_POST_STATUSES: frozenset[int] = frozenset({500, 502, 503, 504})


def _precall_media_usage(request: MediaRequest) -> MediaUsage:
    return precall_media_usage(request)


def _estimate_media_policy_cost(
    provider_id: str,
    model_id: str,
    request: MediaRequest,
    settings: Settings | None,
) -> tuple[MediaRateCard | None, float | None]:
    """Resolve ``(card, estimated_usd)`` for opt-in media policy checks.

    Uses the exact same card assembly (including ``cross_provider``),
    confirmed-free OpenRouter check, usage builder, and fail-closed evaluator
    as ``build_media_plan`` / ``POST /admin/api/media/overrides/preview`` — and
    never skips enforcement when ``COST_ESTIMATION_ENABLED=false``.
    """

    live_on = settings is not None and openrouter_live_enabled(settings)
    litellm_on = settings is not None and bool(
        getattr(settings, "cost_source_litellm_enabled", False)
    )
    usage = precall_media_usage(request)
    confirmed_free = False
    if live_on and settings is not None and provider_id == "open_router":
        try:
            live = openrouter_live_catalogue(settings)
            entry = None if live is None else live(provider_id, model_id)
        except Exception:
            entry = None
        confirmed_free = is_openrouter_confirmed_free(entry, model_id)

    try:
        prices = model_prices_tiered(provider_id, model_id)
        audio = model_audio_prices_tiered(provider_id, model_id)
    except Exception:
        prices, audio = {}, {}
    exact, approximate = split_models_dev_media_cards(prices, audio)
    cards: list[MediaRateCard] = []
    if exact is not None:
        cards.append(exact)
    if litellm_on:
        try:
            ll_card = litellm_media_card(provider_id, model_id)
        except Exception:
            ll_card = None
        if ll_card is not None:
            cards.append(ll_card)
    if live_on:
        try:
            or_card = openrouter_live_media_card(provider_id, model_id)
        except Exception:
            or_card = None
        if or_card is not None:
            cards.append(or_card)
    if approximate is not None:
        cards.append(approximate)

    card, est, _source = evaluate_media_policy_cost(
        usage, cards, confirmed_free_openrouter=confirmed_free
    )
    return card, est


def enforce_media_policy(
    overrides: MediaOverridesDocument | None,
    attempt: MediaAttempt,
    *,
    settings: Settings | None,
) -> None:
    """Refuse before dialing when opt-in ``policy`` blocks this call.

    No-op (zero catalogue lookups) when ``policy`` is ``None`` or neither
    ``allow_paid=False`` nor ``max_cost_per_call_usd`` is configured.
    """

    if not isinstance(overrides, MediaOverridesDocument) or overrides.is_empty:
        return
    resolved_override = effective_media_override(
        overrides,
        attempt.resolved.provider_model_ref,
        attempt.request.operation,
    )
    if not has_spending_restriction(resolved_override):
        return
    card, estimated_usd = _estimate_media_policy_cost(
        attempt.resolved.provider_id,
        attempt.resolved.provider_model,
        attempt.request,
        settings,
    )
    reason = check_media_policy(
        resolved_override, card=card, estimated_usd=estimated_usd
    )
    if reason is not None:
        raise ExecutionFailure(
            kind=FailureKind.INVALID_REQUEST,
            status_code=400,
            message=reason,
            retryable=False,
        )


def is_ambiguous_post_error(error: BaseException) -> bool:
    """Whether ``error`` may arrive after the host already accepted a paid POST."""

    if isinstance(error, httpx.HTTPStatusError):
        return error.response.status_code in _AMBIGUOUS_POST_STATUSES
    return isinstance(
        error,
        (
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
            httpx.ReadError,
            httpx.WriteTimeout,
            httpx.WriteError,
        ),
    )


def no_ambiguous_post_retry(error: Exception) -> ExecutionFailure | None:
    """Override for ``execute_with_retry`` blocking retries on ambiguous POSTs.

    Returns a non-retryable ``ExecutionFailure`` only for post-send 5xx
    (500/502/503/504) or read/write/protocol failures after sending, so the
    limiter records the try and re-raises the original error without issuing a
    second billable POST. Pre-connect errors (``ConnectError``,
    ``ConnectTimeout``, ``PoolTimeout``) and ``429`` return ``None`` and keep
    existing retry behavior untouched.
    """

    if not is_ambiguous_post_error(error):
        return None
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return ExecutionFailure(
            kind=FailureKind.UPSTREAM,
            status_code=status,
            message=f"Ambiguous media POST error {status}",
            retryable=False,
        )
    return ExecutionFailure(
        kind=(
            FailureKind.TIMEOUT
            if isinstance(error, httpx.TimeoutException)
            else FailureKind.UPSTREAM
        ),
        status_code=502,
        message=f"Ambiguous media POST transport error ({type(error).__name__})",
        retryable=False,
    )


async def validate_optional_job_url(
    url: str | None,
    *,
    trusted_origin: str,
    resolve_host: ResolveHost | None = None,
    provider_id: str,
    field: str,
    driver_spec: MediaDriverSpec | None = None,
) -> str | None:
    """Validate an async job ``poll_url``/``content_url``; drop with warning if unsafe."""

    if not url:
        return None
    # Q-R2 Option A: poll_url stays strictly limited to allowed_poll_host_suffixes
    # (provider API creds may be attached same-origin); content_url accepts any
    # verified public HTTPS CDN URL (or exact trusted_origin) and is fetched with
    # full SSRF checks and all auth headers stripped cross-origin.
    is_content = field == "content_url"
    if (
        not is_content
        and driver_spec is not None
        and driver_spec.allowed_poll_host_suffixes
        and not poll_host_allowed(url, driver_spec, trusted_origin)
    ):
        logger.warning(
            "MEDIA JOB: {} returned {} outside allowed host suffixes; ignoring",
            provider_id,
            field,
        )
        return None
    try:
        await validate_media_download_url_async(
            url,
            trusted_origin=trusted_origin,
            resolve_host=resolve_host,
            require_https=is_content,
        )
    except MediaDownloadBlockedError as error:
        logger.warning(
            "MEDIA JOB: {} returned blocked {} ({}); ignoring",
            provider_id,
            field,
            error,
        )
        return None
    return url


def _resolve_surface_path(
    path: str, model: str, request_body: Mapping[str, object]
) -> str:
    """Resolve ``{model}`` (preserving ``/`` segments for bare ``{model}``) and ``{voice_id}``."""

    if path == "{model}":
        raw_segments = [
            seg for seg in model.strip("/").split("/") if seg and seg != "."
        ]
        if any(seg == ".." for seg in raw_segments):
            raise ValueError("model path must not contain traversal segments")
        resolved = "/".join(quote(seg, safe="") for seg in raw_segments)
    else:
        resolved = model_path(path, model)
    if "{voice_id}" in resolved:
        raw_voice = request_body.get("voice") or request_body.get("voice_id")
        voice = (
            raw_voice.strip()
            if isinstance(raw_voice, str) and raw_voice.strip()
            else model
        )
        resolved = resolved.replace("{voice_id}", quote(voice, safe=""))
    return resolved


def _first_http_url(value: object) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned.startswith(("http://", "https://")) else None
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                cleaned = item.strip()
                if cleaned.startswith(("http://", "https://")):
                    return cleaned
    return None


def parse_driver_job(
    body: bytes, driver_spec: MediaDriverSpec | None = None
) -> UpstreamJob | None:
    """Parse an async job answer honoring ``driver_spec`` dotted paths and ``status_map``."""

    base = parse_job(body)
    if driver_spec is None:
        return base
    try:
        payload = json.loads(body)
    except ValueError:
        return base
    if not isinstance(payload, Mapping):
        return base

    selectors = dict(driver_spec.response_extract)
    raw_id = (
        extract_dotted_path(payload, selectors["id"]) if "id" in selectors else None
    )
    job_id = (
        raw_id.strip()
        if isinstance(raw_id, str) and raw_id.strip()
        else (None if base is None else base.id)
    )

    raw_status_val = (
        extract_dotted_path(payload, selectors["status"])
        if "status" in selectors
        else None
    )
    status_raw = (
        raw_status_val.strip()
        if isinstance(raw_status_val, str) and raw_status_val.strip()
        else (None if base is None else base.status_raw)
    )
    status = (
        normalise_status(status_raw, driver_spec.status_map)
        if status_raw is not None
        else (None if base is None else base.status)
    )

    raw_poll = (
        extract_dotted_path(payload, selectors["poll_url"])
        if "poll_url" in selectors
        else None
    )
    poll_url = _first_http_url(raw_poll) or (None if base is None else base.poll_url)

    raw_content = (
        extract_dotted_path(payload, selectors["content_url"])
        if "content_url" in selectors
        else None
    )
    content_url = _first_http_url(raw_content) or (
        None if base is None else base.content_url
    )

    should_extract_error = True
    if driver_spec.error_requires_failure:
        code_val = (
            extract_dotted_path(payload, driver_spec.error_code_path)
            if driver_spec.error_code_path
            else None
        )
        nonzero_code = (
            isinstance(code_val, int | float)
            and not isinstance(code_val, bool)
            and code_val != 0
        )
        should_extract_error = status == "failed" or nonzero_code

    raw_error = (
        extract_dotted_path(payload, selectors["error"])
        if should_extract_error and "error" in selectors
        else None
    )
    error_message: str | None = None if base is None else base.error_message
    if isinstance(raw_error, str) and raw_error.strip():
        error_message = raw_error.strip()
    elif isinstance(raw_error, Mapping):
        nested_msg = raw_error.get("message")
        if isinstance(nested_msg, str) and nested_msg.strip():
            error_message = nested_msg.strip()

    progress = None if base is None else base.progress
    if "progress" in selectors:
        raw_prog = extract_dotted_path(payload, selectors["progress"])
        if isinstance(raw_prog, int | float) and not isinstance(raw_prog, bool):
            scaled = (
                round(float(raw_prog) * 100)
                if driver_spec.progress_unit == "fraction"
                else int(raw_prog)
            )
            progress = max(0, min(100, scaled))
    if status == "completed":
        progress = 100

    if base is None:
        return UpstreamJob(
            id=job_id,
            status_raw=status_raw,
            status=status,
            progress=progress,
            error_message=error_message,
            poll_url=poll_url,
            content_url=content_url,
        )
    return dataclasses.replace(
        base,
        id=job_id,
        status_raw=status_raw,
        status=status,
        progress=progress,
        error_message=error_message,
        poll_url=poll_url,
        content_url=content_url,
    )


def _deepgram_asr_answer(answer: MediaResponse, body: WireBody) -> MediaResponse:
    """Normalize a Deepgram ``POST /v1/listen`` JSON response to OpenAI transcript JSON."""

    if "application/json" not in answer.content_type.lower():
        return answer
    try:
        payload = json.loads(answer.body)
    except ValueError:
        return answer
    if not isinstance(payload, Mapping):
        return answer
    spec = driver_spec_for_shape(MEDIA_SHAPE_DEEPGRAM_AUDIO)
    selectors = dict(spec.response_extract) if spec is not None else {}
    transcript = extract_dotted_path(
        payload, selectors.get("text", "results.channels.0.alternatives.0.transcript")
    )
    duration = extract_dotted_path(
        payload, selectors.get("duration", "metadata.duration")
    )
    if not isinstance(transcript, str):
        raise ExecutionFailure(
            kind=FailureKind.UPSTREAM,
            status_code=502,
            message="Deepgram ASR response missing transcript text",
            retryable=False,
        )
    normalized: dict[str, object] = {"text": transcript}
    if isinstance(duration, int | float) and not isinstance(duration, bool):
        normalized["duration"] = float(duration)
    rendered = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    return MediaResponse(
        status_code=answer.status_code,
        content_type="application/json",
        body=rendered,
        headers={**answer.headers, "content-type": "application/json"},
        usage=answer.usage,
        audio_seconds=float(duration)
        if isinstance(duration, int | float) and not isinstance(duration, bool)
        else answer.audio_seconds,
        not_forwarded=body.not_forwarded,
        adaptations=answer.adaptations,
        media_surface=answer.media_surface,
        media_surface_source=answer.media_surface_source,
        adaptation=answer.adaptation,
    )


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower()


def same_host(url: str, base_url: str) -> bool:
    """Whether ``url`` is on the provider's own host (the only one given a key)."""

    host = _host(url)
    return bool(host) and host == _host(base_url)


def _surface_serves(surface: MediaSurface, request: MediaRequest) -> bool:
    if request.stream and not surface.stream:
        return False
    # Imagen :predict accepts text prompt only, not uploaded images.
    if surface.shape == MEDIA_SHAPE_GEMINI_PREDICT_IMAGE and request.uploads:
        return False
    # A file cannot be sent where the host documents JSON only, unless the
    # operation supports off-loop upload -> JSON data-URI encoding.
    if (
        request.uploads
        and surface.encoding == MEDIA_ENCODING_JSON
        and request.operation not in UPLOAD_TRANSLATABLE_OPERATIONS
    ):
        return False
    # A format the client NAMED and the host does not document is a
    # format this host cannot produce: skipped uncharged, never
    # transcoded (user decision 9). No list = the host judges.
    named = request.body.get("response_format")
    if surface.formats is not None and isinstance(named, str) and named:
        return named in surface.formats
    return True


def _first_servable_candidate(
    ladder: ResolvedMediaEndpointLadder,
    request: MediaRequest,
) -> MediaEndpointCandidate | None:
    """First ladder candidate (starting at ``winner``) that can serve ``request``."""

    ordered = (
        (
            ladder.winner,
            *(c for c in ladder.candidates if c is not ladder.winner),
        )
        if ladder.winner is not None
        else ladder.candidates
    )
    for candidate in ordered:
        if _surface_serves(candidate.surface, request):
            return candidate
    return None


def surfaces_serve(surfaces: tuple[MediaSurface, ...], request: MediaRequest) -> bool:
    """Whether a provider declaring ``surfaces`` can serve ``request`` at all.

    :meth:`MediaLeaf.supports`, as a function of what was declared, so a node
    that never builds a leaf (the masked refusal) answers it identically.
    """

    candidates = effective_surfaces_for(surfaces, request.operation)
    if not candidates:
        return False
    return any(_surface_serves(surface, request) for surface in candidates)


class MediaNode(MediaProviderPort, Protocol):
    """A media provider the registry can close."""

    async def cleanup(self) -> None: ...

    def leaf_for(self, key_index: int, proxy_label: str | None) -> MediaLeaf | None:
        """The leaf behind key ``key_index`` and proxy leg ``proxy_label``.

        What a pinned call on an accepted job goes out through; ``None`` when
        this node has no such key.
        """
        ...


class MediaLeaf:
    """One key, one address, one client."""

    def __init__(
        self,
        *,
        provider_id: str,
        config: ProviderConfig,
        surfaces: tuple[MediaSurface, ...],
        rate_limiter: ProviderRateLimiter,
        transport: httpx.AsyncBaseTransport | None = None,
        proxy_label: str = "",
        endpoint_ladder: Callable[
            [str, str, tuple[MediaSurface, ...]], ResolvedMediaEndpointLadder
        ]
        | None = None,
        param_recovery_mode: str = MEDIA_PARAM_RECOVERY_MODE_DEFAULT,
        approximate_param_mapping: bool = MEDIA_APPROXIMATE_PARAM_MAPPING_DEFAULT,
        retry_ambiguous_post: bool = MEDIA_RETRY_AMBIGUOUS_POST_DEFAULT,
        settings_getter: Callable[[], Settings] | None = None,
        resolve_host: ResolveHost | None = None,
    ) -> None:
        self._provider_id = provider_id
        self._config = config
        #: The leaf's one fixed way out, as the request log names it (7.79.2):
        #: a static proxy's masked address, a one-entry chain's entry, or
        #: ``direct`` for a one-entry Direct chain. Empty for a chain's leg --
        #: its pool names the rung -- and for a leaf with no proxy at all.
        self._proxy_label = proxy_label
        self._surfaces = surfaces
        self._rate_limiter = rate_limiter
        self._endpoint_ladder = endpoint_ladder
        self._param_recovery_mode = param_recovery_mode
        self._approximate_param_mapping = approximate_param_mapping
        self._retry_ambiguous_post = retry_ambiguous_post
        self._settings_getter = settings_getter
        self._resolve_host = resolve_host
        timeout = httpx.Timeout(
            config.http_read_timeout,
            connect=config.http_connect_timeout,
            read=config.http_read_timeout,
            write=config.http_write_timeout,
        )
        if transport is not None:
            # Tests hand a MockTransport; a real leaf always dials.
            self._client = httpx.AsyncClient(transport=transport, timeout=timeout)
        else:
            self._client = bound_socks_handshake(
                httpx.AsyncClient(
                    proxy=config.proxy or None,
                    timeout=timeout,
                    # A proxied chain leg's keep-alive (7.94.0); nothing
                    # otherwise.
                    **leg_pool_kwargs(config.http_keepalive_expiry),
                )
            )
        # F-MEM-3: the registry retires and closes this stack once no stream or
        # pinned job client holds a lease on it.
        self._leases = MediaLeases(self.cleanup, name=f"media:{provider_id}")

    @property
    def credential_label(self) -> str | None:
        key = self._config.api_key
        return mask_key_label(key) if key else None

    @property
    def provider_id(self) -> str:
        return self._provider_id

    @property
    def config(self) -> ProviderConfig:
        return self._config

    @property
    def surfaces(self) -> tuple[MediaSurface, ...]:
        return self._surfaces

    @property
    def rate_limiter(self) -> ProviderRateLimiter:
        return self._rate_limiter

    @property
    def resolve_host(self) -> ResolveHost | None:
        return self._resolve_host

    def leaf_for(self, key_index: int, proxy_label: str | None) -> MediaLeaf | None:
        """One key, one address: itself, for the only key it has."""
        return self if key_index == 0 else None

    def throttle_remaining(self, model: str | None = None) -> float:
        return self._rate_limiter.remaining_wait()

    def _surface(
        self, request: MediaRequest, *, model_ref: str | None = None
    ) -> MediaSurface | None:
        if self._endpoint_ladder is not None and model_ref:
            ladder = self._endpoint_ladder(model_ref, request.operation, self._surfaces)
            servable = _first_servable_candidate(ladder, request)
            if servable is not None:
                return servable.surface
        candidates = effective_surfaces_for(self._surfaces, request.operation)
        for candidate in candidates:
            if _surface_serves(candidate, request):
                return candidate
        return candidates[0] if candidates else None

    def supports(self, request: MediaRequest) -> bool:
        return surfaces_serve(self._surfaces, request)

    def preflight(self, attempt: MediaAttempt) -> None:
        """Nothing to validate before sending; the upstream judges the body."""

    async def cleanup(self) -> None:
        await self._client.aclose()

    def execute(
        self, attempt: MediaAttempt, *, request_id: str | None = None
    ) -> AsyncIterator[MediaChunk]:
        if self._proxy_label:
            record_proxy(self._dial_label())
        return leased_stream(
            self._leases, self._execute(attempt, request_id=request_id)
        )

    def _dial_label(self) -> str:
        if self._proxy_label != DIRECT_PROXY_LABEL:
            return self._proxy_label
        address = system_proxy_for(self._config.base_url)
        return system_proxy_label(address) if address else self._proxy_label

    async def _send(
        self,
        url: str,
        body: WireBody,
        stream: bool,
        auth_header: str | None = None,
        idempotency_key: str | None = None,
        driver_spec: MediaDriverSpec | None = None,
    ) -> httpx.Response:
        """POST one body; a refusal is read whole and raised as HTTPStatusError.

        The same shape the Responses transport uses, so ``classify_provider_failure``
        and every error matcher read the host's own words and real status.
        ``auth_header`` is the surface's declared key header (the bare key);
        ``None`` sends ``Authorization: Bearer`` (or ``driver_spec.auth_mode``).
        """
        headers: dict[str, str] = {}
        if self._config.api_key:
            headers.update(
                auth_headers_for_driver(
                    driver_spec,
                    self._config.api_key,
                    auth_header_override=auth_header,
                )
            )
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        if body.multipart is not None:
            headers["Content-Type"] = body.multipart.content_type
            headers["Content-Length"] = str(body.multipart.content_length)
            request = self._client.build_request(
                "POST", url, headers=headers, content=body.multipart.stream()
            )
        elif body.encoded is not None:
            headers["Content-Type"] = body.content_type or "application/json"
            request = self._client.build_request(
                "POST", url, headers=headers, content=body.encoded
            )
        else:
            headers["Content-Type"] = "application/json"
            request = self._client.build_request(
                "POST",
                url,
                headers=headers,
                content=json.dumps(body.json or {}).encode(),
            )
        return await self._checked(request, stream)

    async def request(
        self,
        method: str,
        url: str,
        *,
        auth: bool,
        stream: bool,
        params: Mapping[str, str] | None = None,
        auth_header: str | None = None,
        driver_spec: MediaDriverSpec | None = None,
        max_redirects: int = MAX_MEDIA_REDIRECTS,
        require_https: bool = False,
    ) -> httpx.Response:
        """A body-less call (GET, DELETE) on a job; refusals read like ``_send``'s.

        ``auth`` is decided by the caller and re-checked against
        ``is_same_origin(url, base_url)`` so a key is only ever sent to the
        provider's own origin. ``auth_header`` selects the header carrying the
        bare key (e.g. ``x-goog-api-key``); ``None`` sends
        ``Authorization: Bearer`` (or ``driver_spec.auth_mode``). A GET follows at
        most ``max_redirects`` (default ``MAX_MEDIA_REDIRECTS``) redirects manually
        (``follow_redirects=False``), validating every hop against SSRF rules
        and stripping all credential headers (including custom ``auth_header``)
        when crossing origin.
        """
        headers: dict[str, str] = {}
        attach_auth = (
            auth
            and bool(self._config.api_key)
            and is_same_origin(url, self._config.base_url)
        )
        if attach_auth:
            headers.update(
                auth_headers_for_driver(
                    driver_spec,
                    self._config.api_key,
                    auth_header_override=auth_header,
                )
            )
        if method.upper() == "GET":
            extra_auth = (auth_header,) if auth_header else ()
            try:
                final_request, response = await send_media_get(
                    self._client,
                    url,
                    headers=headers,
                    params=params,
                    stream=stream,
                    trusted_origin=self._config.base_url,
                    extra_auth_headers=extra_auth,
                    resolve_host=self._resolve_host,
                    max_redirects=max_redirects,
                    require_https=require_https,
                )
            except MediaDownloadBlockedError as error:
                raise ExecutionFailure(
                    kind=FailureKind.UPSTREAM,
                    status_code=502,
                    message=f"{self._provider_id} media download blocked: {error}",
                    retryable=False,
                ) from error
            return await self._finish_response(final_request, response, stream)
        request = self._client.build_request(
            method, url, headers=headers, params=dict(params) if params else None
        )
        return await self._checked(request, stream, follow_redirects=False)

    async def _checked(
        self, request: httpx.Request, stream: bool, *, follow_redirects: bool = False
    ) -> httpx.Response:
        """Send; a refusal is read whole and raised as ``HTTPStatusError``."""
        response = await self._client.send(
            request, stream=stream, follow_redirects=follow_redirects
        )
        return await self._finish_response(request, response, stream)

    async def _finish_response(
        self, request: httpx.Request, response: httpx.Response, stream: bool
    ) -> httpx.Response:
        if response.status_code >= 400:
            error = await read_error_body(response)
            await response.aclose()
            note_response_head(error.head)
            # 8.8.0: a media answer is recorded as METADATA only -- status,
            # content type, length, and the first 4 KB of a refusal. The image,
            # audio and video bytes are deliberately never written (user
            # decision 4 of 2026-11-01): one image is 1.3-1.7 MB, more than a
            # normal request's entire raw record, and the question this box
            # answers is what the host said, not what it sent.
            if capture_enabled():
                for line in media_line(
                    DOOR_MEDIA,
                    status=response.status_code,
                    content_type=response.headers.get("content-type", ""),
                    nbytes=len(error.raw),
                    refusal_head=error.raw[:_MEDIA_REFUSAL_HEAD_BYTES],
                ):
                    emit(line)
            raise httpx.HTTPStatusError(
                f"{self._provider_id} media API error {response.status_code}",
                request=request,
                response=httpx.Response(
                    response.status_code,
                    headers=error_response_headers(response.headers),
                    content=error.content,
                    request=request,
                ),
            )
        if not stream:
            await response.aread()
        return response

    def _recovery_settings(self) -> tuple[str, bool, bool]:
        if self._settings_getter is not None:
            settings = self._settings_getter()
            return (
                configured_media_param_recovery_mode(settings),
                configured_media_approximate_param_mapping(settings),
                configured_media_retry_ambiguous_post(settings),
            )
        return (
            self._param_recovery_mode,
            self._approximate_param_mapping,
            self._retry_ambiguous_post,
        )

    async def _execute(
        self, attempt: MediaAttempt, *, request_id: str | None
    ) -> AsyncIterator[MediaChunk]:
        ladder = (
            self._endpoint_ladder(
                attempt.resolved.provider_model_ref,
                attempt.request.operation,
                self._surfaces,
            )
            if self._endpoint_ladder is not None and attempt.resolved.provider_model_ref
            else None
        )
        candidates = effective_surfaces_for(self._surfaces, attempt.request.operation)
        active_surface: MediaSurface | None = None
        surface_source = "provider_default"
        is_pinned = False
        if ladder is not None and (ladder.winner is not None or ladder.candidates):
            active_candidate = _first_servable_candidate(ladder, attempt.request)
            if active_candidate is not None:
                active_surface = active_candidate.surface
                surface_source = active_candidate.source
                is_pinned = (
                    active_candidate.source == "operator"
                    and active_candidate.detail == "pinned"
                )
        if active_surface is None:
            for candidate in candidates:
                if _surface_serves(candidate, attempt.request):
                    active_surface = candidate
                    surface_source = "provider_default"
                    is_pinned = False
                    break
        if active_surface is None:
            if ladder is not None and ladder.winner is not None:
                active_surface = ladder.winner.surface
                surface_source = ladder.winner.source
                is_pinned = (
                    ladder.winner.source == "operator"
                    and ladder.winner.detail == "pinned"
                )
            else:
                active_surface = candidates[0] if candidates else None
                surface_source = "provider_default"
                is_pinned = False
        if active_surface is None:  # pragma: no cover - the gate runs first
            raise RuntimeError(
                f"{self._provider_id} declares no {attempt.request.operation} surface"
            )

        mode, approximate_mapping, retry_ambiguous_post = self._recovery_settings()
        learned_facts = learned_fact_store().all_facts()
        overrides = current_media_overrides()
        current_attempt, preflight_adaptations = apply_media_preflight(
            attempt,
            active_surface,
            mode=mode,
            approximate_mapping=approximate_mapping,
            learned_facts=learned_facts,
            overrides=overrides,
        )
        enforce_media_policy(
            overrides,
            current_attempt,
            settings=self._settings_getter()
            if self._settings_getter is not None
            else None,
        )
        adaptations: list[str] = list(preflight_adaptations)
        encoding_override: str | None = current_attempt.encoding_override
        tried_shapes: set[tuple[str, str, str]] = {
            (surface_key(active_surface), active_surface.shape, active_surface.path)
        }
        tried_encodings: set[str] = set()
        tried_param_retry = False
        switched_endpoint = False
        pending_facts: list[tuple[str, object, str, str]] = []
        stream = bool(current_attempt.request.stream)

        while True:
            if active_surface.shape == MEDIA_SHAPE_NIM_RIVA_GRPC:
                async with self._rate_limiter.concurrency_slot():
                    try:
                        (
                            riva_bytes,
                            riva_content_type,
                            riva_not_forwarded,
                        ) = await self._rate_limiter.execute_with_retry(
                            self._run_riva_asr, current_attempt
                        )
                    except Exception as error:
                        raise classify_provider_failure(
                            error,
                            provider_name=self._provider_id.upper(),
                            read_timeout_s=self._config.http_read_timeout,
                            request_id=request_id,
                            mark_rate_limited=self._rate_limiter.extend_reactive_block,
                            cooldown=self._config.rate_limit_cooldown(),
                            mark_rate_limited_enabled=not self._config.routes_around_model,
                        ) from error
                answer = MediaResponse(
                    status_code=200,
                    content_type=riva_content_type,
                    body=riva_bytes,
                    headers={"content-type": riva_content_type},
                    not_forwarded=riva_not_forwarded,
                    adaptations=tuple(dict.fromkeys(adaptations)),
                    media_surface=surface_key(active_surface),
                    media_surface_source=surface_source,
                    adaptation=build_adaptation_report(
                        tuple(dict.fromkeys(adaptations)),
                        riva_not_forwarded,
                        provenance={
                            "surface": surface_key(active_surface),
                            "surface_source": surface_source,
                        }
                        if adaptations or riva_not_forwarded
                        else None,
                    ),
                )
                if capture_enabled():
                    for line in media_line(
                        DOOR_MEDIA,
                        status=answer.status_code,
                        content_type=answer.content_type,
                        nbytes=len(answer.body),
                    ):
                        emit(line)
                yield answer
                return

            active_driver_spec = driver_spec_for_shape(active_surface.shape)
            # N-B11a: recompute inside the retry loop so endpoint switches pick up
            # the newly active driver's idempotent_submit flag.
            post_retry_override = (
                None
                if (
                    retry_ambiguous_post
                    or (
                        active_driver_spec is not None
                        and active_driver_spec.idempotent_submit
                    )
                )
                else no_ambiguous_post_retry
            )
            url = media_url(
                self._config.base_url,
                _resolve_surface_path(
                    active_surface.path,
                    current_attempt.resolved.provider_model,
                    current_attempt.request.body,
                ),
            )
            body = await build_wire_body(
                active_surface,
                current_attempt,
                encoding_override=encoding_override,
                approximate_mapping=approximate_mapping,
            )
            sent_encoding = (
                MEDIA_ENCODING_JSON if body.multipart is None else "multipart"
            )
            tried_encodings.add(sent_encoding)
            try:
                async with self._rate_limiter.concurrency_slot():
                    response = await self._rate_limiter.execute_with_retry(
                        self._send,
                        url,
                        body,
                        stream,
                        active_surface.auth_header,
                        idempotency_key=current_attempt.request.idempotency_key,
                        driver_spec=active_driver_spec,
                        provider_failure_override=post_retry_override,
                    )
            except Exception as error:
                step = retry_plan_on_media_failure(
                    error,
                    surface=active_surface,
                    is_pinned=is_pinned,
                    candidate_ladder=ladder,
                    tried_shapes=tried_shapes,
                    mode=mode,
                    approximate_mapping=approximate_mapping,
                    current_body=current_attempt.request.body,
                    attempt=current_attempt,
                    tried_encodings=tried_encodings,
                    tried_param_retry=tried_param_retry,
                    sent_encoding=sent_encoding,
                )
                if step is not None:
                    if step.kind == "endpoint":
                        switched_endpoint = True
                        active_surface = step.surface
                        surface_source = "recovery"
                        tried_shapes.add(
                            (
                                surface_key(active_surface),
                                active_surface.shape,
                                active_surface.path,
                            )
                        )
                        encoding_override = None
                    elif step.kind == "encoding":
                        encoding_override = step.encoding_override
                    elif step.kind == "param":
                        tried_param_retry = True
                    current_attempt = dataclasses.replace(
                        current_attempt,
                        request=dataclasses.replace(
                            current_attempt.request, body=step.body
                        ),
                    )
                    adaptations.extend(step.adaptations)
                    pending_facts.extend(step.learned_facts)
                    continue
                # 7.98.0: a refusal that names a request field is written
                # down for the model's published request schema -- recorded
                # only, and total, so this failure is classified, charged and
                # routed exactly as it was (user decision 6 of 2026-10-16).
                note_param_refusal(
                    error,
                    provider_id=self._provider_id,
                    model_id=current_attempt.resolved.provider_model,
                    surface=active_surface,
                    request=current_attempt.request,
                )
                raise classify_provider_failure(
                    error,
                    provider_name=self._provider_id.upper(),
                    read_timeout_s=self._config.http_read_timeout,
                    request_id=request_id,
                    mark_rate_limited=self._rate_limiter.extend_reactive_block,
                    cooldown=self._config.rate_limit_cooldown(),
                    mark_rate_limited_enabled=not self._config.routes_around_model,
                ) from error
            finally:
                body.close()

            validated_poll_url: str | None = None
            validated_content_url: str | None = None
            canonical_job: UpstreamJob | None = None
            if current_attempt.request.operation in (
                MEDIA_OPERATION_VIDEO_CREATE,
                MEDIA_OPERATION_VIDEO_EDIT,
            ):
                active_driver_spec = driver_spec_for_shape(active_surface.shape)
                accepted_job = self._require_job_id(
                    response, driver_spec=active_driver_spec
                )
                validated_poll_url = await validate_optional_job_url(
                    accepted_job.poll_url,
                    trusted_origin=self._config.base_url,
                    resolve_host=self._resolve_host,
                    provider_id=self._provider_id,
                    field="poll_url",
                    driver_spec=active_driver_spec,
                )
                validated_content_url = await validate_optional_job_url(
                    accepted_job.content_url,
                    trusted_origin=self._config.base_url,
                    resolve_host=self._resolve_host,
                    provider_id=self._provider_id,
                    field="content_url",
                    driver_spec=active_driver_spec,
                )
                canonical_job = dataclasses.replace(
                    accepted_job,
                    poll_url=validated_poll_url,
                    content_url=validated_content_url,
                )
            persist_media_recovery_facts(
                provider_id=self._provider_id,
                model_id=current_attempt.resolved.provider_model,
                operation=current_attempt.request.operation,
                active_surface=active_surface,
                switched_endpoint=switched_endpoint,
                pending_facts=pending_facts,
            )
            break

        all_adaptations = tuple(dict.fromkeys([*adaptations, *body.adaptations]))
        used_surface_key = surface_key(active_surface)
        adaptation_report = build_adaptation_report(
            all_adaptations,
            body.not_forwarded,
            provenance={
                "surface": used_surface_key,
                "surface_source": surface_source,
            }
            if all_adaptations or body.not_forwarded
            else None,
        )
        if not stream:
            answer = MediaResponse(
                status_code=response.status_code,
                content_type=response.headers.get("content-type", "application/json"),
                body=response.content,
                headers={
                    name: response.headers[name]
                    for name in _KEPT_HEADERS
                    if name in response.headers
                },
                not_forwarded=body.not_forwarded,
                adaptations=all_adaptations,
                media_surface=used_surface_key,
                media_surface_source=surface_source,
                poll_url=validated_poll_url,
                content_url=validated_content_url,
                adaptation=adaptation_report,
                job=canonical_job,
            )
            if active_surface.shape in (
                MEDIA_SHAPE_GEMINI_TTS,
                MEDIA_SHAPE_GEMINI_TRANSCRIBE,
                MEDIA_SHAPE_GEMINI_TRANSLATE,
            ):
                answer = await self._translated(
                    active_surface, current_attempt, answer, body
                )
            elif active_surface.shape in (
                MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
                MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
            ):
                answer = await self._gemini_image_answer(active_surface, answer, body)
            elif active_surface.shape == MEDIA_SHAPE_OPENROUTER_CHAT_IMAGE:
                answer = await self._openrouter_image_answer(
                    current_attempt,
                    answer,
                    body,
                    driver_spec=active_driver_spec,
                    auth_header=active_surface.auth_header,
                )
            elif active_surface.shape == MEDIA_SHAPE_OPENROUTER_IMAGES:
                answer = await self._openrouter_images_answer(
                    current_attempt,
                    answer,
                    body,
                    driver_spec=active_driver_spec,
                    auth_header=active_surface.auth_header,
                )
            elif active_surface.shape == MEDIA_SHAPE_MISTRAL_IMAGE_TOOL:
                answer = await self._mistral_image_answer(
                    current_attempt,
                    answer,
                    body,
                    request_id=request_id,
                    driver_spec=active_driver_spec,
                    auth_header=active_surface.auth_header,
                )
            elif active_surface.shape in (
                MEDIA_SHAPE_MISTRAL_OCR,
                MEDIA_SHAPE_GEMINI_NATIVE_OCR,
                MEDIA_SHAPE_VISION_OCR_CHAT,
            ):
                answer = await self._ocr_answer(active_surface, answer, body)
            elif active_surface.shape in (
                MEDIA_SHAPE_OPENAI_AUDIO_GEN,
                MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
                MEDIA_SHAPE_ELEVENLABS_SFX,
                MEDIA_SHAPE_MINIMAX_MUSIC,
            ):
                answer = await self._audio_gen_answer(
                    active_surface,
                    answer,
                    body,
                    driver_spec=active_driver_spec,
                    auth_header=active_surface.auth_header,
                )
            elif active_surface.shape == MEDIA_SHAPE_DEEPGRAM_AUDIO:
                answer = _deepgram_asr_answer(answer, body)
            elif current_attempt.request.inline_urls:
                answer = await self._inlined(
                    answer,
                    driver_spec=active_driver_spec,
                    auth_header=active_surface.auth_header,
                )
            # 8.8.0: a successful answer is a metadata line too, and never
            # the body. It is the one place that can say "the host answered
            # 200 with 1.3 MB of image/png", which is what an operator
            # asking "did the media door work" needs.
            if capture_enabled():
                for line in media_line(
                    DOOR_MEDIA,
                    status=answer.status_code,
                    content_type=answer.content_type,
                    nbytes=len(answer.body),
                ):
                    emit(line)
            yield answer
            return
        first_chunk = True
        stream_content_type = response.headers.get("content-type", "text/event-stream")
        try:
            async for raw in response.aiter_bytes():
                if not raw:
                    continue
                if first_chunk:
                    first_chunk = False
                    yield MediaResponse(
                        status_code=response.status_code,
                        content_type=stream_content_type,
                        body=raw,
                        headers={
                            name: response.headers[name]
                            for name in _KEPT_HEADERS
                            if name in response.headers
                        },
                        not_forwarded=body.not_forwarded,
                        adaptations=all_adaptations,
                        media_surface=used_surface_key,
                        media_surface_source=surface_source,
                        adaptation=adaptation_report,
                    )
                else:
                    yield raw
        finally:
            await response.aclose()

    async def _run_riva_asr(
        self, attempt: MediaAttempt
    ) -> tuple[bytes, str, tuple[str, ...]]:
        """Run NVIDIA NIM Riva gRPC offline transcription off the event loop."""

        return await asyncio.to_thread(self._run_riva_asr_sync, attempt)

    def _run_riva_asr_sync(
        self, attempt: MediaAttempt
    ) -> tuple[bytes, str, tuple[str, ...]]:
        audio = _audio_upload(attempt.request.uploads)
        notes = [name for name in attempt.request.body if name not in _NIM_RIVA_USED]
        notes.extend(
            upload.field for upload in attempt.request.uploads if upload is not audio
        )
        language = attempt.request.body.get("language")
        fmt = attempt.request.body.get("response_format")
        audio.file.seek(0)
        audio_bytes = audio.file.read()
        audio.file.seek(0)
        body, content_type = transcribe_riva_bytes(
            audio_bytes,
            model=attempt.resolved.provider_model,
            api_key=self._config.api_key or "",
            language=language if isinstance(language, str) else None,
            response_format=fmt if isinstance(fmt, str) and fmt else "json",
        )
        return body, content_type, tuple(notes)

    async def _translated(
        self,
        surface: MediaSurface,
        attempt: MediaAttempt,
        answer: MediaResponse,
        body: WireBody,
    ) -> MediaResponse:
        """A native Gemini answer as the client's audio or transcript, off the loop.

        No audio (or no transcript) in a 2xx is no answer: raised as an
        upstream failure so the model is charged and the chain moves on.
        """
        named = attempt.request.body.get("response_format")
        translate = (
            speech_answer
            if surface.shape == MEDIA_SHAPE_GEMINI_TTS
            else transcript_answer
        )
        try:
            translated = await asyncio.to_thread(
                translate,
                answer.body,
                named if isinstance(named, str) and named else None,
            )
        except GeminiAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        return MediaResponse(
            status_code=answer.status_code,
            content_type=translated.content_type,
            body=translated.body,
            headers={**answer.headers, "content-type": translated.content_type},
            usage=translated.usage,
            audio_seconds=translated.audio_seconds,
            not_forwarded=body.not_forwarded,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )

    async def _mistral_image_answer(
        self,
        attempt: MediaAttempt,
        answer: MediaResponse,
        body: WireBody,
        *,
        request_id: str | None,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> MediaResponse:
        """A chat answer carrying the ``image_generation`` tool, as an Images answer.

        The bytes are a SECOND call, made here -- inside the attempt, before
        the answer is yielded, and unconditionally (user decision Q4): a
        Mistral answer has no picture in it, so there is nothing the client
        could fall back to. The fetch is ``self.request`` on THIS leaf -- the
        key that answered the chat call, on the proxy leg that answered it,
        through this key's own retry ladder, and never another (spec §4.3,
        IV.5).

        A fetch that fails fails the attempt: the model is charged and the
        chain moves on. The message says the host produced the picture it could
        not deliver, which is the honest sentence -- the image has usually been
        billed by then.
        """

        try:
            parsed = await asyncio.to_thread(parse_image_tool_answer, answer.body)
        except MistralAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        data = parsed.inline_bytes
        if not data and parsed.file_id is not None:
            data = await self._file_bytes(
                media_url(
                    self._config.base_url,
                    job_path(MISTRAL_IMAGE_FILE_CONTENT_PATH, parsed.file_id),
                ),
                request_id=request_id,
                driver_spec=driver_spec,
                auth_header=auth_header,
            )
        if not data and parsed.url is not None:
            # A URL is a CDN's, not the provider's: ``_download`` sends the key
            # only to the provider's own host (``same_host``) and masks a
            # transport error's text, because a signed address is a credential
            # of its own. Its 429 says nothing about this key, so it is not
            # allowed to bench one -- which is exactly what ``_download``'s
            # flatten-to-502 already does.
            data = await self._download(
                parsed.url,
                driver_spec=driver_spec,
                auth_header=auth_header,
            )
        if not data:  # pragma: no cover - the parser refuses this first
            raise self._undownloadable("the answer named no picture")
        rendered = await asyncio.to_thread(
            images_answer,
            created=parsed.created if parsed.created is not None else int(time.time()),
            data=data,
        )
        return MediaResponse(
            status_code=answer.status_code,
            content_type="application/json",
            body=rendered,
            headers={**answer.headers, "content-type": "application/json"},
            usage=parsed.usage,
            not_forwarded=body.not_forwarded,
            text=parsed.text,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )

    async def _ocr_answer(
        self,
        surface: MediaSurface,
        answer: MediaResponse,
        body: WireBody,
    ) -> MediaResponse:
        """Translate a Mistral, Gemini native, or Vision-chat OCR answer off the loop."""
        if surface.shape == MEDIA_SHAPE_MISTRAL_OCR:
            parser = parse_mistral_ocr_answer
        elif surface.shape == MEDIA_SHAPE_GEMINI_NATIVE_OCR:
            parser = parse_gemini_ocr_answer
        else:
            parser = parse_vision_chat_ocr_answer
        try:
            translated = await asyncio.to_thread(parser, answer.body)
        except OcrAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        return MediaResponse(
            status_code=answer.status_code,
            content_type=translated.content_type,
            body=translated.body,
            headers={**answer.headers, "content-type": translated.content_type},
            usage=translated.usage,
            text=translated.text,
            not_forwarded=body.not_forwarded,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )

    async def _gemini_image_answer(
        self,
        surface: MediaSurface,
        answer: MediaResponse,
        body: WireBody,
    ) -> MediaResponse:
        """A Gemini native ``:generateContent`` or ``:predict`` image answer as OpenAI JSON."""
        try:
            translated = await asyncio.to_thread(
                parse_gemini_image_answer, answer.body, shape=surface.shape
            )
        except GeminiAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        return MediaResponse(
            status_code=answer.status_code,
            content_type=translated.content_type,
            body=translated.body,
            headers={**answer.headers, "content-type": translated.content_type},
            usage=translated.usage,
            text=translated.text,
            not_forwarded=body.not_forwarded,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )

    async def _openrouter_image_answer(
        self,
        attempt: MediaAttempt,
        answer: MediaResponse,
        body: WireBody,
        *,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> MediaResponse:
        """An OpenRouter Chat Completions image answer translated to OpenAI Images JSON."""
        try:
            translated = await asyncio.to_thread(
                parse_openrouter_image_answer, answer.body
            )
        except OpenRouterAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        result = MediaResponse(
            status_code=answer.status_code,
            content_type=translated.content_type,
            body=translated.body,
            headers={**answer.headers, "content-type": translated.content_type},
            usage=translated.usage,
            text=translated.text,
            not_forwarded=body.not_forwarded,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )
        if attempt.request.inline_urls:
            result = await self._inlined(
                result, driver_spec=driver_spec, auth_header=auth_header
            )
        return result

    async def _openrouter_images_answer(
        self,
        attempt: MediaAttempt,
        answer: MediaResponse,
        body: WireBody,
        *,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> MediaResponse:
        """An OpenRouter ``POST /api/v1/images`` answer normalized to OpenAI Images JSON."""
        try:
            translated = await asyncio.to_thread(
                parse_openrouter_images_answer, answer.body
            )
        except OpenRouterAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        result = MediaResponse(
            status_code=answer.status_code,
            content_type=translated.content_type,
            body=translated.body,
            headers={**answer.headers, "content-type": translated.content_type},
            usage=translated.usage,
            text=translated.text,
            not_forwarded=body.not_forwarded,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )
        if attempt.request.inline_urls:
            result = await self._inlined(
                result, driver_spec=driver_spec, auth_header=auth_header
            )
        return result

    async def _audio_gen_answer(
        self,
        surface: MediaSurface,
        answer: MediaResponse,
        body: WireBody,
        *,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> MediaResponse:
        """Normalize binary/JSON/URL music or SFX answers safely off the loop."""
        allow_hex = surface.shape == MEDIA_SHAPE_MINIMAX_MUSIC
        try:
            parsed = await asyncio.to_thread(
                parse_audio_gen_answer,
                answer.body,
                answer.content_type,
                allow_hex=allow_hex,
            )
        except AudioGenAnswerError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} answered {error}",
                retryable=False,
            ) from error
        audio_bytes = parsed.audio_bytes
        content_type = parsed.content_type
        if audio_bytes is None and parsed.url is not None:
            audio_bytes = await self._download(
                parsed.url, driver_spec=driver_spec, auth_header=auth_header
            )
            content_type = parsed.content_type or "audio/mpeg"
        if not audio_bytes:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._provider_id} produced no audio payload",
                retryable=False,
            )
        return MediaResponse(
            status_code=answer.status_code,
            content_type=content_type,
            body=audio_bytes,
            headers={**answer.headers, "content-type": content_type},
            usage=parsed.usage,
            audio_seconds=parsed.audio_seconds,
            text=parsed.text,
            not_forwarded=body.not_forwarded,
            adaptations=answer.adaptations,
            media_surface=answer.media_surface,
            media_surface_source=answer.media_surface_source,
            adaptation=answer.adaptation,
        )

    async def _file_bytes(
        self,
        url: str,
        *,
        request_id: str | None,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> bytes:
        """One file's bytes from the provider's OWN endpoint, classified.

        The same ``self.request`` the video job calls use -- this key, this
        proxy leg, this retry ladder -- and the same classification the POST
        gets, so a second call that answers 429 is a rate-limit failure that
        benches the key and routes around, exactly as a first call's 429 is
        (parity contract P2/P3). The message keeps the host's own words and
        says in front of them what the operator needs to know: the picture was
        produced, and the host has usually billed it (user decision Q4).
        """

        try:
            response = await self._rate_limiter.execute_with_retry(
                self.request,
                "GET",
                url,
                auth=True,
                stream=True,
                auth_header=auth_header,
                driver_spec=driver_spec,
            )
            try:
                return await read_bounded_bytes(
                    response, max_bytes=MAX_BUFFERED_DOWNLOAD_BYTES
                )
            finally:
                await response.aclose()
        except Exception as error:
            failure = classify_provider_failure(
                error,
                provider_name=self._provider_id.upper(),
                read_timeout_s=self._config.http_read_timeout,
                request_id=request_id,
                mark_rate_limited=self._rate_limiter.extend_reactive_block,
                cooldown=self._config.rate_limit_cooldown(),
                mark_rate_limited_enabled=not self._config.routes_around_model,
            )
            raise dataclasses.replace(
                failure,
                message=(
                    f"{self._provider_id} produced the image but it could not be "
                    f"downloaded: {failure.message}"
                ),
            ) from error

    async def _inlined(
        self,
        answer: MediaResponse,
        *,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> MediaResponse:
        """The answer with every URL-only picture downloaded and inlined.

        One download per picture, up this key's own retry ladder; the key is
        sent only to the provider's own host (a CDN URL is fetched bare), and
        httpx drops it on a redirect that leaves that host.
        """
        urls = await asyncio.to_thread(url_only_images, answer.body)
        if not urls:
            return answer
        fetched: dict[int, bytes] = {}
        for position, url in urls:
            fetched[position] = await self._download(
                url, driver_spec=driver_spec, auth_header=auth_header
            )
        body = await asyncio.to_thread(inline_image_urls, answer.body, fetched)
        return dataclasses.replace(answer, body=body)

    async def _download(
        self,
        url: str,
        *,
        driver_spec: MediaDriverSpec | None = None,
        auth_header: str | None = None,
    ) -> bytes:
        """One picture's bytes; any failure is this attempt's failure."""
        if urlsplit(url).scheme not in {"https", "http"}:
            raise self._undownloadable("the answer gave no http(s) address")
        same_origin = is_same_origin(url, self._config.base_url)
        try:
            await validate_media_download_url_async(
                url,
                trusted_origin=self._config.base_url,
                resolve_host=self._resolve_host,
                require_https=not same_origin,
            )
            response = await self._rate_limiter.execute_with_retry(
                self.request,
                "GET",
                url,
                auth=same_origin,
                stream=True,
                auth_header=auth_header if same_origin else None,
                driver_spec=driver_spec,
                require_https=not same_origin,
            )
            try:
                return await read_bounded_bytes(
                    response, max_bytes=MAX_BUFFERED_DOWNLOAD_BYTES
                )
            finally:
                await response.aclose()
        except MediaDownloadBlockedError as error:
            raise self._undownloadable(str(error)) from error
        except ExecutionFailure:
            raise
        except httpx.HTTPStatusError as error:
            raise self._undownloadable(f"HTTP {error.response.status_code}") from error
        except Exception as error:
            # The type only: a transport error's text can carry the address,
            # and a signed address is a credential of its own.
            raise self._undownloadable(type(error).__name__) from error

    def _undownloadable(self, reason: str) -> ExecutionFailure:
        return ExecutionFailure(
            kind=FailureKind.UPSTREAM,
            status_code=502,
            message=(
                f"{self._provider_id} produced the image but it could not be "
                f"downloaded: {reason}"
            ),
            retryable=False,
        )

    def _require_job_id(
        self,
        response: httpx.Response,
        *,
        driver_spec: MediaDriverSpec | None = None,
    ):
        """A video create is accepted only when the answer names the job.

        A 2xx without a string ``id`` is no job anyone can poll: raised as an
        upstream failure so the model is charged and the chain moves on --
        it is not acceptance.
        """
        job = parse_driver_job(response.content, driver_spec)
        if job is None or job.id is None:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=(
                    f"{self._provider_id} answered the video request without a "
                    "job id; not accepted"
                ),
                retryable=False,
            )
        return job
