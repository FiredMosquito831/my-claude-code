"""Calls on an accepted video job, pinned to the key and leg that accepted it.

A video job exists only on the provider, account and key that accepted it:
another key cannot read it, another model never had it. So a read of the job
(retrieve, content, delete) goes out through that key's own leaf -- its own
client, limiter and proxy leg -- one upstream call per client call, and never
rotates or falls back.

It is charged like a chat attempt on that key (review M7): a failure is
reported on the pool's key books (``report_failure`` -- a 401/403 lockout, a
429 bench, exhausted credits: the same charging an attempt gets) and on the
media route-health books; a success clears them. What differs, by design:

* nothing moves -- a benched key is still asked about its own job (the host
  answers 429 itself if it must), and a failure is the answer;
* the proxy leg's books are not charged: the leg is the job's address, not a
  choice this call made (documented residual).
"""

import asyncio
import contextlib
import dataclasses
import json
import threading
from collections.abc import Callable, Mapping
from urllib.parse import urlsplit

import httpx

from my_claude_code.application.media.request import MediaDownload, MediaResponse
from my_claude_code.application.route_health import RouteHealthRegistry
from my_claude_code.config.media_drivers import (
    MediaDriverSpec,
    driver_spec_for_shape,
    extract_dotted_path,
    poll_host_allowed,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_VIDEO_CONTENT,
    MEDIA_OPERATION_VIDEO_DELETE,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    MediaSurface,
    job_path,
    media_url,
    surface_for,
    surfaces_for,
)
from my_claude_code.core.failures import (
    ExecutionFailure,
    FailureKind,
    failure_kind,
    find_execution_failure,
)
from my_claude_code.core.openai_videos import UpstreamJob
from my_claude_code.providers.credential_rotation import CredentialRotationState
from my_claude_code.providers.failure_policy import classify_provider_failure
from my_claude_code.providers.http import maybe_await_aclose

from .download import (
    MAX_RESULT_ENVELOPE_BYTES,
    MAX_STREAM_DOWNLOAD_BYTES,
    MediaDownloadBlockedError,
    is_same_origin,
    iter_bounded_bytes,
    read_bounded_bytes,
    redact_url_for_log,
    validate_media_download_url_async,
)
from .leaf import MediaLeaf, parse_driver_job, validate_optional_job_url

#: Upstream response headers carried onto a buffered answer (never auth).
_KEPT_HEADERS = ("content-type", "x-request-id", "request-id")

#: What a finished file is served as when the host names no type.
DEFAULT_VIDEO_TYPE = "video/mp4"


class PinnedMediaClient:
    """One accepted job's calls, through the leaf of the key that accepted it."""

    def __init__(
        self,
        leaf: MediaLeaf,
        *,
        key_index: int,
        state: CredentialRotationState | None,
        health: RouteHealthRegistry,
        release: Callable[[], None] | None = None,
    ) -> None:
        self._leaf = leaf
        self._key_index = key_index
        self._state = state
        self._health = health
        #: F-MEM-3: the registry's lease on the node this leaf lives in. Held
        #: until ``release()``, so a rebuild never closes the stack under a job.
        self._release_lease = release
        self._release_lock = threading.Lock()
        self._released = False

    async def release(self) -> None:
        """Give the stack's lease back; safe to call more than once."""

        with self._release_lock:
            if self._released:
                return
            self._released = True
        callback = self._release_lease
        if callback is not None:
            callback()

    @property
    def key_index(self) -> int:
        return self._key_index

    @property
    def leaf(self) -> MediaLeaf:
        return self._leaf

    def _surface(
        self, operation: str, *, job_dialect: str | None = None
    ) -> MediaSurface:
        if job_dialect:
            for candidate in surfaces_for(self._leaf.surfaces, operation):
                if (
                    candidate.shape == job_dialect
                    or candidate.surface_id == job_dialect
                ):
                    return candidate
        surface = surface_for(self._leaf.surfaces, operation)
        if surface is None:
            raise ExecutionFailure(
                kind=FailureKind.INVALID_REQUEST,
                status_code=400,
                message=(f"{self._leaf.provider_id} declares no {operation} endpoint."),
                retryable=False,
            )
        return surface

    def _job_auth_header(self, *, job_dialect: str | None = None) -> str | None:
        """Auth header from the job's content/retrieve surface, if any."""

        operations = (
            MEDIA_OPERATION_VIDEO_CONTENT,
            MEDIA_OPERATION_VIDEO_RETRIEVE,
        )
        if job_dialect:
            for operation in operations:
                for candidate in surfaces_for(self._leaf.surfaces, operation):
                    if (
                        candidate.shape == job_dialect
                        or candidate.surface_id == job_dialect
                    ):
                        return candidate.auth_header
        for operation in operations:
            candidates = surfaces_for(self._leaf.surfaces, operation)
            if candidates:
                return candidates[0].auth_header
        return None

    def _target(
        self,
        surface: MediaSurface,
        upstream_id: str,
        query: Mapping[str, str] | None,
    ) -> tuple[str, dict[str, str]]:
        url = media_url(self._leaf.config.base_url, job_path(surface.path, upstream_id))
        params = {
            name: value
            for name, value in (query or {}).items()
            if name in surface.query
        }
        return url, params

    def _driver_spec_for_job(
        self, *, job_dialect: str | None = None
    ) -> MediaDriverSpec | None:
        if job_dialect:
            direct = driver_spec_for_shape(job_dialect)
            if direct is not None:
                return direct
            for candidate in surfaces_for(
                self._leaf.surfaces, MEDIA_OPERATION_VIDEO_RETRIEVE
            ):
                if candidate.surface_id == job_dialect:
                    return driver_spec_for_shape(candidate.shape)
            # Fall back across all declared surfaces (e.g. when create surface_id
            # differs from retrieve surface_id, N-B12d).
            for candidate in self._leaf.surfaces:
                if (
                    candidate.surface_id == job_dialect
                    or candidate.shape == job_dialect
                ):
                    return driver_spec_for_shape(candidate.shape)
        surface = surface_for(self._leaf.surfaces, MEDIA_OPERATION_VIDEO_RETRIEVE)
        return None if surface is None else driver_spec_for_shape(surface.shape)

    async def call(
        self,
        operation: str,
        upstream_id: str,
        *,
        model: str,
        request_id: str,
        query: Mapping[str, str] | None = None,
        job_dialect: str | None = None,
        poll_url: str | None = None,
    ) -> MediaResponse:
        driver_spec = self._driver_spec_for_job(job_dialect=job_dialect)
        if operation == MEDIA_OPERATION_VIDEO_RETRIEVE and poll_url:
            if (
                driver_spec is not None
                and driver_spec.allowed_poll_host_suffixes
                and not poll_host_allowed(
                    poll_url, driver_spec, self._leaf.config.base_url
                )
            ):
                raise ExecutionFailure(
                    kind=FailureKind.UPSTREAM,
                    status_code=502,
                    message=(
                        f"{self._leaf.provider_id} media download blocked: "
                        "poll_url host not allowed by driver"
                    ),
                    retryable=False,
                )
            try:
                await validate_media_download_url_async(
                    poll_url,
                    trusted_origin=self._leaf.config.base_url,
                    resolve_host=self._leaf.resolve_host,
                )
            except MediaDownloadBlockedError as error:
                raise ExecutionFailure(
                    kind=FailureKind.UPSTREAM,
                    status_code=502,
                    message=f"{self._leaf.provider_id} media download blocked: {error}",
                    retryable=False,
                ) from error
            url = poll_url
            params: dict[str, str] = {}
            auth = is_same_origin(poll_url, self._leaf.config.base_url)
            auth_header = (
                self._job_auth_header(job_dialect=job_dialect) if auth else None
            )
            method = "GET"
        else:
            surface = self._surface(operation, job_dialect=job_dialect)
            url, params = self._target(surface, upstream_id, query)
            auth = True
            auth_header = surface.auth_header
            method = "DELETE" if operation == MEDIA_OPERATION_VIDEO_DELETE else "GET"
        async with self._leaf.rate_limiter.concurrency_slot():
            response = await self._send(
                method,
                url,
                auth=auth,
                stream=False,
                params=params,
                model=model,
                request_id=request_id,
                auth_header=auth_header,
                driver_spec=driver_spec,
            )
        validated_poll_url: str | None = None
        validated_content_url: str | None = None
        canonical_job: UpstreamJob | None = None
        if operation == MEDIA_OPERATION_VIDEO_RETRIEVE:
            parsed = await asyncio.to_thread(
                parse_driver_job, response.content, driver_spec
            )
            if parsed is not None:
                validated_poll_url = await validate_optional_job_url(
                    parsed.poll_url,
                    trusted_origin=self._leaf.config.base_url,
                    resolve_host=self._leaf.resolve_host,
                    provider_id=self._leaf.provider_id,
                    field="poll_url",
                    driver_spec=driver_spec,
                )
                validated_content_url = await validate_optional_job_url(
                    parsed.content_url,
                    trusted_origin=self._leaf.config.base_url,
                    resolve_host=self._leaf.resolve_host,
                    provider_id=self._leaf.provider_id,
                    field="content_url",
                    driver_spec=driver_spec,
                )
                canonical_job = dataclasses.replace(
                    parsed,
                    poll_url=validated_poll_url,
                    content_url=validated_content_url,
                )
        return MediaResponse(
            status_code=response.status_code,
            content_type=response.headers.get("content-type", "application/json"),
            body=response.content,
            headers={
                name: response.headers[name]
                for name in _KEPT_HEADERS
                if name in response.headers
            },
            poll_url=validated_poll_url,
            content_url=validated_content_url,
            job=canonical_job,
        )

    def _extract_envelope_media_url(
        self, payload: object, driver_spec: MediaDriverSpec
    ) -> str | None:
        if not isinstance(payload, Mapping):
            return None
        for path in driver_spec.result_envelope_url_paths:
            value = extract_dotted_path(payload, path)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    async def download(
        self,
        *,
        operation: str | None,
        upstream_id: str,
        url: str | None,
        model: str,
        request_id: str,
        query: Mapping[str, str] | None = None,
        job_dialect: str | None = None,
        auth_header: str | None = None,
    ) -> MediaDownload:
        effective_auth_header = auth_header
        if operation is not None:
            surface = self._surface(operation, job_dialect=job_dialect)
            target, params = self._target(surface, upstream_id, query)
            auth = True
            if effective_auth_header is None:
                effective_auth_header = surface.auth_header
        elif url and urlsplit(url).scheme in {"https", "http"}:
            # A key goes only to the provider's own origin: a URL the host
            # handed out elsewhere (a storage bucket, a CDN) is fetched bare.
            target, params = url, {}
            auth = is_same_origin(url, self._leaf.config.base_url)
            if auth and effective_auth_header is None:
                effective_auth_header = self._job_auth_header(job_dialect=job_dialect)
        else:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=(
                    f"{self._leaf.provider_id} gave no address to fetch the video from."
                ),
                retryable=False,
            )
        require_https = operation is None and not is_same_origin(
            target, self._leaf.config.base_url
        )
        try:
            await validate_media_download_url_async(
                target,
                trusted_origin=self._leaf.config.base_url,
                resolve_host=self._leaf.resolve_host,
                require_https=require_https,
            )
        except MediaDownloadBlockedError as error:
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message=f"{self._leaf.provider_id} media download blocked: {error}",
                retryable=False,
            ) from error
        stack = contextlib.AsyncExitStack()
        driver_spec = self._driver_spec_for_job(job_dialect=job_dialect)
        # The slot is held for the body's whole life, as a streamed attempt
        # holds it, and freed by ``close``.
        await stack.enter_async_context(self._leaf.rate_limiter.concurrency_slot())
        try:
            if driver_spec is not None and driver_spec.content_is_result_envelope:
                # N-B8: two-step fetch (e.g. fal_queue response_url returns a JSON
                # envelope pointing to the actual media URL, never raw video bytes).
                envelope_response = await self._send(
                    "GET",
                    target,
                    auth=auth,
                    stream=True,
                    params=params,
                    model=model,
                    request_id=request_id,
                    auth_header=effective_auth_header,
                    driver_spec=driver_spec,
                    require_https=require_https,
                )
                try:
                    envelope_bytes = await read_bounded_bytes(
                        envelope_response, max_bytes=MAX_RESULT_ENVELOPE_BYTES
                    )
                except MediaDownloadBlockedError as error:
                    raise ExecutionFailure(
                        kind=FailureKind.UPSTREAM,
                        status_code=502,
                        message=(
                            f"{self._leaf.provider_id} media download blocked: {error}"
                        ),
                        retryable=False,
                    ) from error
                finally:
                    await envelope_response.aclose()
                try:
                    payload = await asyncio.to_thread(json.loads, envelope_bytes)
                except ValueError as error:
                    raise ExecutionFailure(
                        kind=FailureKind.UPSTREAM,
                        status_code=502,
                        message=(
                            f"{self._leaf.provider_id} result envelope was not valid JSON "
                            f"({redact_url_for_log(target)})."
                        ),
                        retryable=False,
                    ) from error
                media_target = self._extract_envelope_media_url(payload, driver_spec)
                if not media_target:
                    raise ExecutionFailure(
                        kind=FailureKind.UPSTREAM,
                        status_code=502,
                        message=(
                            f"{self._leaf.provider_id} result envelope contained no "
                            f"output media URL ({redact_url_for_log(target)})."
                        ),
                        retryable=False,
                    )
                step2_same_origin = is_same_origin(
                    media_target, self._leaf.config.base_url
                )
                try:
                    await validate_media_download_url_async(
                        media_target,
                        trusted_origin=self._leaf.config.base_url,
                        resolve_host=self._leaf.resolve_host,
                        require_https=not step2_same_origin,
                    )
                except MediaDownloadBlockedError as error:
                    raise ExecutionFailure(
                        kind=FailureKind.UPSTREAM,
                        status_code=502,
                        message=(
                            f"{self._leaf.provider_id} media download blocked: {error}"
                        ),
                        retryable=False,
                    ) from error
                target = media_target
                params = {}
                auth = step2_same_origin
                effective_auth_header = (
                    effective_auth_header if step2_same_origin else None
                )
                require_https = not step2_same_origin

            response = await self._send(
                "GET",
                target,
                auth=auth,
                stream=True,
                params=params,
                model=model,
                request_id=request_id,
                auth_header=effective_auth_header,
                driver_spec=driver_spec,
                require_https=require_https,
            )
        except BaseException:
            await stack.aclose()
            raise
        raw_chunks = response.aiter_bytes()
        chunks = iter_bounded_bytes(raw_chunks, max_bytes=MAX_STREAM_DOWNLOAD_BYTES)
        # Unwound last-in first-out: the bounded reader, raw reader, response, then slot.
        stack.push_async_callback(response.aclose)
        stack.push_async_callback(maybe_await_aclose, raw_chunks)
        stack.push_async_callback(maybe_await_aclose, chunks)
        return MediaDownload(
            status_code=response.status_code,
            content_type=response.headers.get("content-type") or DEFAULT_VIDEO_TYPE,
            chunks=chunks,
            close=stack.aclose,
        )

    async def _send(
        self,
        method: str,
        url: str,
        *,
        auth: bool,
        stream: bool,
        params: Mapping[str, str],
        model: str,
        request_id: str,
        auth_header: str | None = None,
        driver_spec: MediaDriverSpec | None = None,
        require_https: bool = False,
    ) -> httpx.Response:
        """One call up the attempt's own retry ladder, classified the same way."""
        leaf = self._leaf
        config = leaf.config
        limiter = leaf.rate_limiter
        try:
            response = await limiter.execute_with_retry(
                leaf.request,
                method,
                url,
                auth=auth,
                stream=stream,
                params=params,
                auth_header=auth_header,
                driver_spec=driver_spec,
                require_https=require_https,
            )
        except Exception as error:
            failure = classify_provider_failure(
                error,
                provider_name=leaf.provider_id.upper(),
                read_timeout_s=config.http_read_timeout,
                request_id=request_id,
                mark_rate_limited=limiter.extend_reactive_block,
                cooldown=config.rate_limit_cooldown(),
                mark_rate_limited_enabled=not config.routes_around_model,
            )
            await self._charge(failure, model)
            raise failure from error
        if self._state is not None:
            await self._state.report_success(self._key_index)
        self._health.record_success(f"{leaf.provider_id}/{model}")
        return response

    async def _charge(self, failure: ExecutionFailure, model: str) -> None:
        """The key books and the model books, as an attempt's failure charges them."""
        if self._state is not None:
            await self._state.report_failure(self._key_index, failure, model=model)
        kind = failure_kind(failure)
        execution = find_execution_failure(failure)
        self._health.record_failure(
            f"{self._leaf.provider_id}/{model}",
            failure_kind=kind.value if kind is not None else None,
            status_code=None if execution is None else execution.status_code,
        )
