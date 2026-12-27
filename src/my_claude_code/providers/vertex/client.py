"""Google Vertex AI provider using the OpenAI-compatible Chat Completions API."""

from dataclasses import replace
from typing import Any

import httpx

from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.core.anthropic import ReasoningReplayMode
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.google_openai import (
    GoogleOpenAIProvider,
    VertexReasoningEncoder,
    validate_google_extra_body,
)
from my_claude_code.providers.http import maybe_await_aclose
from my_claude_code.providers.model_listing import ModelListResponseError
from my_claude_code.providers.openai_chat import (
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
)
from my_claude_code.providers.proxy_keepalive import leg_pool_kwargs
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.socks_deadline import bound_socks_handshake

from .auth import GoogleAccessTokenProvider
from .endpoint import vertex_openai_base_url, vertex_publisher_models_url
from .models import extract_vertex_model_info_page

_REQUEST_POLICY = OpenAIChatRequestPolicy(
    provider_name="VERTEX",
    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    include_extra_body=True,
    extra_body_validator=validate_google_extra_body,
)
_PROFILE = OpenAIChatProfile(_REQUEST_POLICY, VertexReasoningEncoder())


class VertexProvider(GoogleOpenAIProvider):
    """Vertex AI Gemini models with renewable ADC and native model discovery."""

    def __init__(
        self,
        config: ProviderConfig,
        *,
        project_id: str,
        location: str,
        rate_limiter: ProviderRateLimiter,
        access_token_provider: GoogleAccessTokenProvider | None = None,
    ) -> None:
        self._project_id = project_id.strip()
        self._location = location.strip().lower()
        base_url = vertex_openai_base_url(self._project_id, self._location)
        self._models_url = vertex_publisher_models_url(self._location)
        self._access_token_provider = (
            access_token_provider or GoogleAccessTokenProvider(proxy=config.proxy)
        )
        self._model_list_client = bound_socks_handshake(
            httpx.AsyncClient(
                # "" is "no proxy" everywhere in MCC, but httpx reads any
                # string as a proxy URL and refuses this one ("Unknown scheme
                # for proxy URL"), which stopped an unproxied Vertex provider
                # from being built at all. ``None`` is httpx's own default.
                proxy=config.proxy or None,
                timeout=httpx.Timeout(
                    config.http_read_timeout,
                    connect=config.http_connect_timeout,
                    read=config.http_read_timeout,
                    write=config.http_write_timeout,
                ),
                # A proxied chain leg's keep-alive (7.94.0); nothing otherwise.
                **leg_pool_kwargs(config.http_keepalive_expiry),
            )
        )
        super().__init__(
            replace(config, base_url=base_url),
            profile=_PROFILE,
            rate_limiter=rate_limiter,
            api_key_provider=self._access_token_provider,
            default_headers={"x-goog-user-project": self._project_id},
            provider_id="vertex",
        )

    async def cleanup(self) -> None:
        """Release both OpenAI-compatible and native model-list clients."""
        try:
            await super().cleanup()
        finally:
            await self._model_list_client.aclose()

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        """List Vertex publisher models and preserve row metadata."""
        infos_by_id: dict[str, ProviderModelInfo] = {}
        page_token: str | None = None
        seen_page_tokens: set[str] = set()
        while True:
            payload = await self._list_model_page(page_token)
            page_infos, page_token = extract_vertex_model_info_page(payload)
            for info in page_infos:
                infos_by_id.setdefault(info.model_id, info)
            if page_token is None:
                break
            if page_token in seen_page_tokens:
                raise ModelListResponseError(
                    "VERTEX model-list response is malformed: repeated nextPageToken"
                )
            seen_page_tokens.add(page_token)
        if not infos_by_id:
            raise ModelListResponseError(
                "VERTEX model-list response is malformed: response did not include "
                "any model ids"
            )
        return frozenset(infos_by_id.values())

    async def _list_model_page(self, page_token: str | None) -> Any:
        async def request() -> httpx.Response:
            token = await self._access_token_provider()
            response = await self._model_list_client.get(
                self._models_url,
                params={"pageToken": page_token} if page_token else None,
                headers={
                    "Authorization": f"Bearer {token}",
                    "x-goog-user-project": self._project_id,
                },
            )
            try:
                response.raise_for_status()
            except Exception:
                await maybe_await_aclose(response)
                raise
            return response

        response = await self._rate_limiter.execute_with_retry(request)
        try:
            try:
                return response.json()
            except ValueError as exc:
                raise ModelListResponseError(
                    "VERTEX model-list response is malformed: invalid JSON"
                ) from exc
        finally:
            await maybe_await_aclose(response)
