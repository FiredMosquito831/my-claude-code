"""The request-log row for one media request.

``api/request_capture.py`` describes a ``MessagesRequest`` and cannot be reused
as-is. This is the media twin: the same ``requests`` row and the same
``request_attempts`` rows (the chain's own account of itself, from the media
executor's ledger), plus the media columns -- the operation, how many images
came back, their size and the first one's content address -- and, only when
``MEDIA_STORE_ENABLED`` is on, the files themselves.

Hashing and file writes happen on the finalize pool; the row goes to the
request log's own writer thread, which also trims the store to
``MEDIA_STORE_MAX_MB`` once a row that stored a file is committed.

Since 7.69.0 the row is also priced, once, from the same ladder a chat row
walks (``application.media_cost``): the host's own ``usage.cost``, then
models.dev, then LiteLLM when the operator turned it on, then nothing -- stored
as ``unpriced`` with no amount, never as a zero. The lookup runs on the writer
thread (``RequestRecord.pricer``), so no request waits for it.
"""

import functools
import json
import math
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from loguru import logger

from my_claude_code.api.finalize_pool import run_on_finalize_pool
from my_claude_code.api.request_pricing import price_media
from my_claude_code.application.cost import MODE_AUTO
from my_claude_code.application.execution import RouteAttemptRecord
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaPlan,
    MediaRequest,
)
from my_claude_code.application.media_cost import (
    MediaUsage,
    normalize_image_tier,
    normalize_video_resolution_tier,
    reported_audio_tokens,
    reported_image_tokens,
)
from my_claude_code.config.mcp_media import (
    MAX_ADAPTATION_HEADER_BYTES,
    X_MCC_ADAPTATION_HEADER,
    X_MCC_COST_SOURCE_HEADER,
    X_MCC_COST_USD_HEADER,
    X_MCC_ENDPOINT_USED_HEADER,
    X_MCC_MODEL_USED_HEADER,
    X_MCC_PROVIDER_USED_HEADER,
    X_MCC_SURFACE_SOURCE_HEADER,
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
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_SHAPE_OPENAI_SPEECH,
    MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_SHAPE_OPENAI_VIDEOS,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.client_fingerprint import (
    harness_from_headers,
    install_fingerprint,
)
from my_claude_code.core.credential_attribution import install_attribution
from my_claude_code.core.diagnostics import safe_exception_message
from my_claude_code.core.failures import failure_kind_name
from my_claude_code.core.image_geometry import raw_dimensions
from my_claude_code.core.media_outputs import MediaOutputs, build_adaptation_report
from my_claude_code.core.media_store import (
    MediaOutputRecord,
    media_root,
    write_media_file,
)
from my_claude_code.core.proxy_attribution import install_proxy_attribution
from my_claude_code.core.reported_cost import reported_cost_from_usage
from my_claude_code.core.request_headers import capture_headers
from my_claude_code.core.request_images import CapturedImage, capture_upload
from my_claude_code.core.request_log import (
    RequestRecord,
    RouteAttempt,
    RouteAttemptOutcome,
    RowPricer,
    store_from_settings,
)

#: The ``protocol`` a media row is logged under when the client spoke OpenAI.
#: Since 7.95.0 only an image row's: the other operations are labelled by
#: :func:`openai_media_protocol`. Rows written earlier keep the label they
#: were written with.
MEDIA_PROTOCOL_OPENAI = "openai_images"

#: 7.95.0: an OpenAI-door row's ``protocol``, by operation -- the wire-shape
#: word of the API the client spoke. A label only: nothing filters, groups or
#: rolls up on ``protocol``.
_OPENAI_PROTOCOL_BY_OPERATION: dict[str, str] = {
    MEDIA_OPERATION_IMAGE_GENERATE: MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_OPERATION_IMAGE_EDIT: MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_OPERATION_IMAGE_VARIATION: MEDIA_SHAPE_OPENAI_IMAGES,
    MEDIA_OPERATION_SPEECH: MEDIA_SHAPE_OPENAI_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE: MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_OPERATION_TRANSLATE: MEDIA_SHAPE_OPENAI_TRANSCRIPTIONS,
    MEDIA_OPERATION_VIDEO_CREATE: MEDIA_SHAPE_OPENAI_VIDEOS,
    MEDIA_OPERATION_VIDEO_EDIT: MEDIA_SHAPE_OPENAI_VIDEOS,
    MEDIA_OPERATION_OCR: MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_MUSIC_GENERATE: "audio_gen",
    MEDIA_OPERATION_SFX_GENERATE: "audio_gen",
}


def openai_media_protocol(operation: str) -> str:
    """The ``protocol`` of a row whose client spoke OpenAI's ``operation`` API."""
    return _OPENAI_PROTOCOL_BY_OPERATION.get(operation, MEDIA_PROTOCOL_OPENAI)


def media_store_cap_bytes(settings: Settings) -> int:
    """``MEDIA_STORE_MAX_MB`` in bytes; 0 (no cap) for 0 or anything below it."""
    megabytes = int(getattr(settings, "media_store_max_mb", 0) or 0)
    return max(0, megabytes) * 1024 * 1024


def _usage_int(usage: Mapping[str, Any] | None, key: str) -> int | None:
    if usage is None:
        return None
    value = usage.get(key)
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True, slots=True)
class MediaPricing:
    """How a media row may be priced: chat's cost settings, read once."""

    enabled: bool
    mode: str
    litellm_enabled: bool
    openrouter_live_enabled: bool = False


def media_pricing(settings: Settings) -> MediaPricing:
    """``COST_ESTIMATION_ENABLED`` / ``_MODE`` / ``COST_SOURCE_LITELLM_ENABLED`` / ``MODEL_METADATA_OPENROUTER_LIVE``.

    The same settings, with the same defaults, a chat request is priced under:
    a LiteLLM source switched off for chat is off for media too.
    """
    return MediaPricing(
        enabled=bool(getattr(settings, "cost_estimation_enabled", True)),
        mode=str(getattr(settings, "cost_estimation_mode", MODE_AUTO)),
        litellm_enabled=bool(getattr(settings, "cost_source_litellm_enabled", False)),
        openrouter_live_enabled=bool(
            getattr(settings, "model_metadata_openrouter_live", False)
        ),
    )


def reported_usd(usage: Mapping[str, Any] | None) -> float | None:
    """The host's own figure for this request from its usage block, or None.

    Read by the chat rules (``core.reported_cost``), BYOK decision included.
    """
    if usage is None:
        return None
    return reported_cost_from_usage(usage).total_usd


def price_media_row(
    pricing: MediaPricing,
    provider: str | None,
    model: str | None,
    usage: MediaUsage,
    reported: float | None,
) -> tuple[float | None, str | None]:
    """``(cost_usd, cost_source)`` for one media row. Synchronous; never raises.

    ``(None, None)`` when cost estimation is off -- nothing was attempted, as
    for chat -- and when pricing itself failed: a request already answered is
    never recorded differently because arithmetic about it went wrong.
    """
    if not pricing.enabled:
        return None, None
    try:
        return price_media(
            provider,
            model,
            usage,
            reported_usd=reported,
            mode=pricing.mode,
            litellm_enabled=pricing.litellm_enabled,
            openrouter_live_enabled=pricing.openrouter_live_enabled,
        )
    except Exception as exc:
        logger.debug("Media cost skipped: {}", exc)
        return None, None


class MediaCapture:
    """Collects one media request's story and writes it once, at the end."""

    def __init__(
        self,
        settings: Settings,
        *,
        request_id: str,
        endpoint: str,
        request: MediaRequest,
        headers: Mapping[str, str] | None,
        protocol: str = MEDIA_PROTOCOL_OPENAI,
        client_gone: Callable[[], Awaitable[bool]] | None = None,
        parent_request_id: str | None = None,
    ) -> None:
        self._store = store_from_settings(settings)
        self._protocol = protocol
        self._parent_request_id = parent_request_id
        # 7.95.0: asked once, by ``finish_answered``, whether the client is
        # still there to receive a buffered answer (the request's own
        # ``is_disconnected``).
        self._client_gone = client_gone
        # A buffered answer the provider produced and was paid for, whether
        # or not the client stayed for it: its units are priced either way.
        self._answered = False
        # Fields of the client's body that were not sent upstream on purpose
        # (7.95.0: the stream flags of a stream answered from a whole answer).
        self._withheld: list[str] = []
        self._pricing = media_pricing(settings)
        self._store_bytes = bool(getattr(settings, "media_store_enabled", False))
        self._store_cap = media_store_cap_bytes(settings)
        # Uploaded inputs: metadata always; a thumbnail only when media
        # storage is on (user decision 7) and image thumbnails are too.
        self._thumb_pixels = (
            int(getattr(settings, "request_log_image_max_pixels", 0) or 0)
            if self._store_bytes
            and bool(getattr(settings, "request_log_capture_images", True))
            else 0
        )
        self._request_id = request_id
        self._endpoint = endpoint
        self._request = request
        self._ts = time.time()
        self._started = time.monotonic()
        self._attempts: list[RouteAttempt] = []
        self._routed: MediaAttempt | None = None
        self._route_index: int | None = None
        self._plan: MediaPlan | None = None
        install_fingerprint(headers)
        self._harness = harness_from_headers(headers).harness
        self._headers = capture_headers(headers)
        self._credential = install_attribution()
        self._proxy = install_proxy_attribution()
        self._job_id: str | None = None
        self._finished = False
        self._last_outputs: MediaOutputs | None = None
        self._last_status: str = "success"
        self._diagnostics_outputs: MediaOutputs | None = None
        self._diagnostics_pixels_out: int | None = None

    @property
    def enabled(self) -> bool:
        return self._store is not None

    @property
    def request_id(self) -> str:
        return self._request_id

    @property
    def routed(self) -> MediaAttempt | None:
        """The attempt the chain last announced: the one that answered, on success."""
        return self._routed

    @property
    def proxy_label(self) -> str | None:
        """The exit the attempt in flight last dialled; ``None`` if it dialled none."""
        return self._proxy.label

    def set_plan(self, plan: MediaPlan) -> None:
        self._plan = plan

    def set_job(self, job_id: str) -> None:
        """The video job this request's answer created (``media_jobs``)."""
        self._job_id = job_id

    def set_diagnostics_outputs(self, outputs: MediaOutputs | None) -> None:
        """Record outputs solely for opt-in ``x-mcc-diagnostics: 1`` headers."""
        self._diagnostics_outputs = outputs

    @staticmethod
    def _ascii_header_value(raw: str) -> str:
        return "".join(ch for ch in raw if 0x20 <= ord(ch) <= 0x7E)

    @staticmethod
    def _bounded_adaptation_header(report: Mapping[str, Any]) -> str:
        encoded = json.dumps(report, ensure_ascii=True, separators=(",", ":"))
        if len(encoded.encode("ascii")) <= MAX_ADAPTATION_HEADER_BYTES:
            return encoded
        summary: dict[str, Any] = {
            "truncated": True,
            "counts": {
                bucket: len(report[bucket])
                for bucket in ("mapped", "clamped", "dropped", "defaulted")
                if isinstance(report.get(bucket), list)
            },
        }
        if isinstance(report.get("provenance"), Mapping):
            summary["provenance"] = {
                str(k): v
                for k, v in report["provenance"].items()
                if isinstance(v, str | int | float | bool) or v is None
            }
        compact = json.dumps(summary, ensure_ascii=True, separators=(",", ":"))
        if len(compact.encode("ascii")) <= MAX_ADAPTATION_HEADER_BYTES:
            return compact
        return '{"truncated":true}'

    def diagnostic_headers(
        self,
        *,
        outputs: MediaOutputs | None = None,
        status: str | None = None,
        price: bool = True,
    ) -> dict[str, str]:
        """Build safe bounded ASCII ``x-mcc-*`` headers for ``x-mcc-diagnostics: 1``.

        NEVER called unless the inbound request explicitly carried
        ``x-mcc-diagnostics: 1``. Omits ``x-mcc-cost-usd`` whenever unpriced
        (never emits ``"0"`` for unknown cost).
        """
        eff_outputs = (
            outputs
            if outputs is not None
            else (
                self._diagnostics_outputs
                if self._diagnostics_outputs is not None
                else self._last_outputs
            )
        )
        eff_status = status if status is not None else self._last_status
        headers: dict[str, str] = {}
        routed = self._routed
        provider = None if routed is None else routed.resolved.provider_id
        resolved_model = None if routed is None else routed.resolved.provider_model
        model_ref = None if routed is None else routed.resolved.provider_model_ref
        if model_ref:
            cleaned = self._ascii_header_value(model_ref)
            if cleaned:
                headers[X_MCC_MODEL_USED_HEADER] = cleaned
        if provider:
            cleaned = self._ascii_header_value(provider)
            if cleaned:
                headers[X_MCC_PROVIDER_USED_HEADER] = cleaned
        endpoint_used = (
            eff_outputs.media_surface
            if eff_outputs is not None and eff_outputs.media_surface
            else self._endpoint
        )
        if endpoint_used:
            cleaned = self._ascii_header_value(endpoint_used)
            if cleaned:
                headers[X_MCC_ENDPOINT_USED_HEADER] = cleaned
        if eff_outputs is not None and eff_outputs.media_surface_source:
            cleaned = self._ascii_header_value(eff_outputs.media_surface_source)
            if cleaned:
                headers[X_MCC_SURFACE_SOURCE_HEADER] = cleaned

        cost_usd: float | None = None
        cost_source = "unpriced"
        if price and self._pricing.enabled and eff_outputs is not None:
            usage = self._media_usage(
                eff_status, eff_outputs, pixels_out=self._diagnostics_pixels_out
            )
            priced_usd, priced_source = price_media_row(
                self._pricing,
                provider,
                resolved_model,
                usage,
                reported_usd(eff_outputs.usage),
            )
            if (
                priced_usd is not None
                and not isinstance(priced_usd, bool)
                and math.isfinite(float(priced_usd))
                and priced_source
                and priced_source != "unpriced"
            ):
                cost_usd = float(priced_usd)
                cost_source = str(priced_source)
            else:
                cost_source = "unpriced"
        headers[X_MCC_COST_SOURCE_HEADER] = self._ascii_header_value(cost_source)
        if cost_usd is not None:
            rendered = f"{cost_usd:.10f}".rstrip("0").rstrip(".") or "0"
            headers[X_MCC_COST_USD_HEADER] = rendered

        media_params = self._params(eff_outputs).get("media")
        adaptation_report = (
            media_params.get("adaptation")
            if isinstance(media_params, Mapping)
            else None
        )
        if isinstance(adaptation_report, Mapping) and adaptation_report:
            headers[X_MCC_ADAPTATION_HEADER] = self._bounded_adaptation_header(
                adaptation_report
            )
        return headers

    def withheld(self, names: tuple[str, ...]) -> None:
        """Fields of the client's body deliberately not forwarded (7.95.0).

        Logged under ``params.media.not_forwarded`` beside the ones an
        adapter could not map, so the row says what the host never saw.
        """
        self._withheld.extend(name for name in names if name not in self._withheld)

    def on_attempt(self, attempt: MediaAttempt, index: int) -> None:
        """The model the chain is about to try; the last one names the row."""
        if index != self._route_index:
            # A new attempt has dialled nothing yet, so it must not carry the
            # exit an earlier attempt's chain dialled -- the same rule, for
            # the same last-write-wins slot, as ``RequestCapture.set_routing``.
            # A chain records its own exit before every dial; a provider with
            # none is left at ``None``, exactly as a first attempt on it is.
            # Re-announcing the attempt in flight clears nothing.
            self._proxy.label = None
        self._routed = attempt
        self._route_index = index

    def record_attempt_result(self, attempt: RouteAttemptRecord) -> None:
        if not self.enabled:
            return
        self._attempts.append(
            RouteAttempt(
                attempt=attempt.attempt,
                provider=attempt.provider_id or None,
                model_ref=attempt.model_ref or None,
                outcome=RouteAttemptOutcome(attempt.outcome),
                error_kind=attempt.error_kind,
                error_message=attempt.error_message,
                duration_ms=attempt.duration_ms,
                params=None if attempt.bench is None else {"bench": attempt.bench},
                ttft_ms=attempt.ttft_ms,
            )
        )

    def _params(self, outputs: MediaOutputs | None) -> dict[str, Any]:
        params = {
            str(key): value
            for key, value in self._request.body.items()
            if key not in {"prompt", "input", "stream"}
        }
        media: dict[str, Any] = {"operation": self._request.operation}
        if self._parent_request_id is not None:
            media["parent_request_id"] = self._parent_request_id
            media["origin"] = self._protocol
        if self._request.uploads:
            media["uploads"] = [
                {
                    "field": upload.field,
                    "filename": upload.filename,
                    "content_type": upload.content_type,
                    "bytes": upload.size,
                    "sha256": upload.sha256,
                }
                for upload in self._request.uploads
            ]
        not_forwarded = list(self._request.not_forwarded)
        not_forwarded.extend(
            name for name in self._withheld if name not in not_forwarded
        )
        if outputs is not None:
            not_forwarded.extend(
                name for name in outputs.not_forwarded if name not in not_forwarded
            )
            forwarded_notes = {
                entry.removeprefix("forwarded:")
                for entry in outputs.adaptations
                if entry.startswith("forwarded:")
            }
            if forwarded_notes:
                not_forwarded = [
                    name for name in not_forwarded if name not in forwarded_notes
                ]
        if not_forwarded:
            media["not_forwarded"] = not_forwarded
        if outputs is not None:
            if outputs.adaptations:
                media["adapted"] = list(outputs.adaptations)
            if outputs.media_surface is not None:
                media["surface"] = outputs.media_surface
            if outputs.media_surface_source is not None:
                media["surface_source"] = outputs.media_surface_source
        adaptation_report = build_adaptation_report(
            () if outputs is None else outputs.adaptations,
            not_forwarded,
            provenance={
                k: v
                for k, v in (
                    ("surface", None if outputs is None else outputs.media_surface),
                    (
                        "surface_source",
                        None if outputs is None else outputs.media_surface_source,
                    ),
                )
                if v is not None
            }
            if (outputs is not None and outputs.adaptations) or not_forwarded
            else None,
            base=None if outputs is None else outputs.adaptation,
        )
        if adaptation_report is not None:
            media["adaptation"] = adaptation_report
        params["media"] = media
        return params

    def _input_audio_seconds(self, outputs: MediaOutputs | None) -> float | None:
        """What the host says it heard, else what a WAV upload's header says."""
        if outputs is not None and outputs.input_audio_seconds is not None:
            return outputs.input_audio_seconds
        stated = [
            upload.audio_seconds
            for upload in self._request.uploads
            if upload.audio_seconds is not None
        ]
        return sum(stated) if stated else None

    def _resolution_tier(self, usage: Mapping[str, Any] | None) -> str | None:
        """Exact canonical tier stated by usage or request body, never guessed."""
        operation = self._request.operation
        if operation in (MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT):
            normalizer = normalize_video_resolution_tier
        elif operation.startswith("image"):
            normalizer = normalize_image_tier
        else:
            return None
        for source in (usage, self._request.body):
            if not isinstance(source, Mapping):
                continue
            for key in ("resolution_tier", "resolution", "size"):
                tier = normalizer(source.get(key))
                if tier is not None:
                    return tier
        return None

    def _pricer(
        self,
        status: str,
        outputs: MediaOutputs | None,
        provider: str | None,
        model: str | None,
        *,
        pixels_out: int | None = None,
    ) -> RowPricer | None:
        """What prices this row on the request log's writer thread, or None.

        Everything the price depends on is measured here, on the loop, where
        it is a few dictionary reads (``pixels_out`` was measured off the loop
        on the finalize pool); the catalogue lookups run later on the writer
        thread, so no request -- and no streamed answer's finish -- waits for
        them. ``None`` when cost estimation is off: nothing is attempted, as
        for chat.
        """
        if not self._pricing.enabled:
            return None
        return functools.partial(
            price_media_row,
            self._pricing,
            provider,
            model,
            self._media_usage(status, outputs, pixels_out=pixels_out),
            reported_usd(None if outputs is None else outputs.usage),
        )

    def _media_usage(
        self,
        status: str,
        outputs: MediaOutputs | None,
        *,
        pixels_out: int | None = None,
    ) -> MediaUsage:
        """What this request measured, in every unit a price may be stated in.

        The unit quantities are taken only from a request that succeeded: a
        failed speech request still knows how many characters it was asked to
        speak, and pricing those would bill a request nobody was charged for.
        The token counters and the audio/image parts of them are the host's own.

        A buffered answer the provider finished counts as succeeded here even
        when the client had hung up before it was sent (7.95.0, user decision
        8): the row says ``cancelled``, and the provider billed it all the same.
        """
        usage = None if outputs is None else outputs.usage
        audio_in, audio_out = reported_audio_tokens(usage)
        image_tokens_in, image_tokens_out = reported_image_tokens(usage)
        operation = self._request.operation
        succeeded = (status == "success" or self._answered) and outputs is not None
        prompt = self._request.prompt
        image_inputs = (
            sum(
                1
                for upload in self._request.uploads
                if (upload.content_type or "").startswith("image/")
            )
            if self._request.uploads
            else None
        )
        return MediaUsage(
            operation=operation,
            tokens_in=_usage_int(usage, "input_tokens"),
            tokens_out=_usage_int(usage, "output_tokens"),
            input_audio_tokens=audio_in,
            output_audio_tokens=audio_out,
            input_image_tokens=image_tokens_in,
            output_image_tokens=image_tokens_out,
            images_out=(
                outputs.count
                if succeeded and outputs is not None and operation.startswith("image")
                else None
            ),
            images_in=(image_inputs if succeeded and image_inputs else None),
            pixels_out=(
                pixels_out if succeeded and operation.startswith("image") else None
            ),
            resolution_tier=(self._resolution_tier(usage) if succeeded else None),
            input_chars=(
                len(prompt)
                if succeeded and operation == MEDIA_OPERATION_SPEECH and prompt
                else None
            ),
            output_chars=(
                len(outputs.text)
                if succeeded and outputs is not None and outputs.text
                else None
            ),
            input_audio_seconds=self._input_audio_seconds(outputs)
            if succeeded
            else None,
            output_audio_seconds=(
                outputs.audio_seconds if succeeded and outputs is not None else None
            ),
            pages=(outputs.pages if succeeded and outputs is not None else None),
            requests=(1.0 if succeeded else None),
        )

    def _input_records(self) -> tuple[MediaOutputRecord, ...]:
        return tuple(
            MediaOutputRecord(
                sha256=upload.sha256,
                mime=upload.content_type or None,
                bytes=upload.size,
                stored=False,
                idx=position,
                direction="in",
            )
            for position, upload in enumerate(self._request.uploads)
        )

    def _input_thumbnails(self) -> tuple[CapturedImage, ...]:
        """Runs in a worker thread: thumbnail each uploaded image."""
        captured: list[CapturedImage] = []
        for upload in self._request.uploads:
            if not (upload.content_type or "").startswith("image/"):
                continue
            upload.file.seek(0)
            captured.append(
                capture_upload(
                    upload.file.read(),
                    sha256=upload.sha256,
                    media_type=upload.content_type,
                    max_pixels=self._thumb_pixels,
                )
            )
        return tuple(captured)

    def _write_files(
        self, outputs: MediaOutputs
    ) -> tuple[tuple[MediaOutputRecord, ...], int | None]:
        """Runs in a worker thread: store each image when the store is on and measure pixels."""
        root = None if self._store is None else media_root(self._store.db_path)
        records: list[MediaOutputRecord] = []
        measure_pixels = (
            self._request.operation.startswith("image")
            and outputs.count > 0
            and len(outputs.items) == outputs.count
        )
        total_pixels = 0
        for position, image in enumerate(outputs.items):
            if measure_pixels:
                dims = raw_dimensions(image.data)
                if dims is None:
                    measure_pixels = False
                else:
                    total_pixels += dims[0] * dims[1]
            stored = False
            if self._store_bytes and root is not None:
                try:
                    stored = write_media_file(
                        root, image.sha256, image.mime, image.data
                    )
                except OSError as exc:
                    logger.warning(
                        "MEDIA STORE: could not write {}: {}", image.sha256[:12], exc
                    )
            records.append(
                MediaOutputRecord(
                    sha256=image.sha256,
                    mime=image.mime,
                    bytes=len(image.data),
                    stored=stored,
                    idx=position,
                )
            )
        return tuple(records), (total_pixels if measure_pixels else None)

    async def finish_answered(self, outputs: MediaOutputs) -> None:
        """Write the row of a buffered answer the provider finished (7.95.0).

        ``success`` -- unless the client hung up before the answer could be
        sent (user decision 8): then ``cancelled``, with the outputs, the
        video job and any stored files kept, and priced as the success it was
        for the provider. Asked once, just before the row is written; a check
        that itself fails counts as "still there", so a broken check never
        turns an answered request into a cancelled one.
        """
        gone = False
        if self._client_gone is not None:
            try:
                gone = await self._client_gone()
            except Exception as exc:
                logger.debug(
                    "MEDIA: could not ask whether the client is still there: {}",
                    type(exc).__name__,
                )
        self._answered = True
        await self.finish("cancelled" if gone else "success", outputs=outputs)

    async def finish(
        self,
        status: Literal["success", "error", "cancelled"],
        *,
        error: BaseException | None = None,
        outputs: MediaOutputs | None = None,
    ) -> None:
        """Write the row. Idempotent: the first call wins."""
        if self._finished:
            return
        self._last_outputs = outputs
        self._last_status = status
        if self._store is None:
            return
        self._finished = True
        media_outputs: tuple[MediaOutputRecord, ...] = self._input_records()
        pixels_out: int | None = None
        # The finalize pool, like a chat row's (7.90.1): the answer waits on
        # this, and the default executor is where dashboard scans queue.
        if outputs is not None and outputs.items:
            written, pixels_out = await run_on_finalize_pool(self._write_files, outputs)
            media_outputs += written
        self._diagnostics_pixels_out = pixels_out
        thumbnails: tuple[CapturedImage, ...] = ()
        if self._thumb_pixels > 0 and self._request.uploads:
            thumbnails = await run_on_finalize_pool(self._input_thumbnails)
        image_inputs = sum(
            1
            for upload in self._request.uploads
            if (upload.content_type or "").startswith("image/")
        )
        routed = self._routed
        prompt = self._request.prompt
        usage = None if outputs is None else outputs.usage
        refs = () if self._plan is None else self._plan.model_refs()
        provider = None if routed is None else routed.resolved.provider_id
        resolved_model = None if routed is None else routed.resolved.provider_model
        record = RequestRecord(
            id=self._request_id,
            endpoint=self._endpoint,
            protocol=self._protocol,
            ts_epoch=self._ts,
            requested_model=self._request.model or None,
            provider=provider,
            resolved_model=resolved_model,
            route_attempt=self._route_index,
            route_primary_model=refs[0] if refs else None,
            route_chain=",".join(refs) if len(refs) > 1 else None,
            stream=self._request.stream,
            input_text=prompt,
            input_chars=None if prompt is None else len(prompt),
            params=self._params(outputs),
            tokens_in=_usage_int(usage, "input_tokens"),
            tokens_out=_usage_int(usage, "output_tokens"),
            duration_ms=(time.monotonic() - self._started) * 1000.0,
            status=status,
            error_kind=None if error is None else failure_kind_name(error),
            error_message=None if error is None else safe_exception_message(error),
            headers=self._headers,
            key_index=self._credential.index,
            key_label=self._credential.label,
            harness=self._harness,
            attempts=tuple(self._attempts),
            media_operation=self._request.operation,
            input_image_count=image_inputs if self._request.uploads else None,
            images=thumbnails,
            output_image_count=(
                None
                if outputs is None or not self._request.operation.startswith("image")
                else outputs.count
            ),
            output_audio_seconds=None if outputs is None else outputs.audio_seconds,
            input_audio_seconds=self._input_audio_seconds(outputs),
            media_job_id=self._job_id,
            output_text=None if outputs is None else outputs.text,
            output_chars=(
                None if outputs is None or outputs.text is None else len(outputs.text)
            ),
            media_bytes_out=None if outputs is None else outputs.bytes_total,
            media_sha_out=None if outputs is None else outputs.first_sha,
            media_outputs=media_outputs,
            media_store_max_bytes=self._store_cap,
            # Priced on the writer thread from the cached catalogues. A video
            # create is ``unpriced`` there -- its length is not known yet --
            # and priced again by the poll that reads the finished job's
            # seconds (``media_video_routes._poll``).
            pricer=self._pricer(
                status, outputs, provider, resolved_model, pixels_out=pixels_out
            ),
        )
        self._store.enqueue(record)
