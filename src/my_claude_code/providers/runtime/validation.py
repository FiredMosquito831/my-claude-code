"""Configured provider model validation."""

import asyncio
from collections import defaultdict
from collections.abc import Callable

import httpx
from loguru import logger

from my_claude_code.application.errors import ApplicationUnavailableError
from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.model_refs import (
    ConfiguredChatModelRef,
    configured_chat_model_refs,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.providers.base import BaseProvider
from my_claude_code.providers.model_listing import ModelListResponseError

from . import models_dev
from .model_cache import ProviderModelCache
from .offload import resolve_provider_off_loop

ProviderResolver = Callable[[str], BaseProvider]


def provider_query_failure_reason(exc: BaseException, settings: Settings) -> str:
    """Return a concise model-list query failure reason for user-facing logs."""
    if isinstance(exc, ModelListResponseError):
        return f"malformed model-list response: {exc.message}"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"query failure: HTTP {exc.response.status_code}"
    if isinstance(exc, ApplicationUnavailableError):
        return f"query failure: {exc.message}"
    if isinstance(exc, ExecutionFailure) and settings.log_api_error_tracebacks:
        return f"query failure: {exc.message}"
    if getattr(exc, "safe_message", False):
        # MCC's own credential exceptions set this. They are written to carry a
        # status code and MCC's prose but never a response body, and that text
        # is the only thing that says *why* discovery was skipped. Logging the
        # class name instead dropped exactly that: operators saw
        # "reason=query failure: AnthropicOAuthRefreshError" and could not tell
        # a rate limit from a dead credential. A marker attribute rather than
        # an import, because ``providers.runtime`` has no business importing
        # one specific provider. The result is still redacted by the caller.
        return f"query failure: {exc}"
    return f"query failure: {type(exc).__name__}"


class ConfiguredModelValidator:
    """Validate configured provider/model refs against upstream model lists."""

    def __init__(
        self,
        settings: Settings,
        provider_resolver: ProviderResolver,
        model_cache: ProviderModelCache,
    ) -> None:
        self._settings = settings
        self._provider_resolver = provider_resolver
        self._model_cache = model_cache

    async def validate_configured_models(self) -> None:
        """Fail unless every configured chat model exists upstream."""
        refs = configured_chat_model_refs(self._settings)
        refs_by_provider: dict[str, list[ConfiguredChatModelRef]] = defaultdict(list)
        for ref in refs:
            refs_by_provider[ref.provider_id].append(ref)

        failures: list[str] = []
        tasks: dict[str, asyncio.Task[frozenset[ProviderModelInfo]]] = {}
        for provider_id, provider_refs in refs_by_provider.items():
            try:
                # F-START-1b: provider construction runs in a worker thread.
                # The validator holds a generation lease for its whole run
                # (``ProviderRuntimeManager.validate_configured_models``), so a
                # cancelled validator waits for an in-flight construction to
                # land before that lease is released.
                provider = await resolve_provider_off_loop(
                    self._provider_resolver, provider_id
                )
            except Exception as exc:
                failures.extend(
                    self._format_provider_query_failures(provider_refs, exc)
                )
                continue
            tasks[provider_id] = asyncio.create_task(provider.list_model_infos())

        if tasks:
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)
            for (provider_id, _task), result in zip(
                tasks.items(), results, strict=True
            ):
                provider_refs = refs_by_provider[provider_id]
                if isinstance(result, BaseException):
                    if isinstance(result, asyncio.CancelledError):
                        raise result
                    failures.extend(
                        self._format_provider_query_failures(provider_refs, result)
                    )
                    continue
                model_ids = frozenset(info.model_id for info in result)
                # Enriched from models.dev exactly as discovery's seam
                # (``discovery.cache_enriched_model_infos``) enriches before it
                # caches -- that module imports this one, so the seam cannot
                # be called from here. Caching the raw list overwrote the
                # enriched records a sweep had already stored, so a configured
                # provider's window, limits and modalities read "unknown"
                # until the next sweep (7.97.0).
                enrichment = await models_dev.enrich_provider_model_infos(
                    result, provider_id=provider_id
                )
                self._model_cache.cache_model_infos(provider_id, enrichment.infos)
                failures.extend(
                    self._format_missing_model_failure(ref)
                    for ref in provider_refs
                    if ref.model_id not in model_ids
                )

        if failures:
            message = "Configured model validation failed:\n" + "\n".join(
                f"- {failure}" for failure in failures
            )
            raise ApplicationUnavailableError(message)

        logger.info(
            "Configured provider models validated: models={} providers={}",
            len(refs),
            len(refs_by_provider),
        )

    def _format_provider_query_failures(
        self,
        refs: list[ConfiguredChatModelRef],
        exc: BaseException,
    ) -> list[str]:
        reason = provider_query_failure_reason(exc, self._settings)
        return [self._format_model_validation_failure(ref, reason) for ref in refs]

    def _format_missing_model_failure(self, ref: ConfiguredChatModelRef) -> str:
        return self._format_model_validation_failure(ref, "missing model")

    @staticmethod
    def _format_model_validation_failure(
        ref: ConfiguredChatModelRef, problem: str
    ) -> str:
        return (
            f"sources={','.join(ref.sources)} provider={ref.provider_id} "
            f"model={ref.model_id} problem={problem}"
        )
