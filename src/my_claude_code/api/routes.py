"""FastAPI route handlers."""

from collections.abc import Mapping

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from loguru import logger

from my_claude_code.application.catalogue_snapshot import current_catalogue_records
from my_claude_code.application.errors import ApplicationError
from my_claude_code.application.ports import ProviderResolver, RequestRuntimeLease
from my_claude_code.application.routing import ModelRouter
from my_claude_code.config.model_overrides import current_model_overrides
from my_claude_code.config.model_refs import parse_provider_type
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic import (
    MessagesRequest,
    TokenCountRequest,
    get_token_count,
)
from my_claude_code.core.openai_chat_completions import OpenAIChatCompletionRequest
from my_claude_code.core.openai_responses import OpenAIResponsesRequest
from my_claude_code.core.trace import trace_event

from .chat_attachment_fallback import (
    maybe_rewrite_chat_completion_attachments,
    maybe_rewrite_messages_attachments,
)
from .dependencies import (
    get_services,
    get_settings,
    require_proxy_auth,
    resolve_provider,
)
from .handler_policies import try_store_from_settings_off_loop
from .handlers import (
    ChatCompletionsHandler,
    MessagesHandler,
    ResponsesHandler,
    TokenCountHandler,
)
from .model_catalog import ModelsListResponse, build_models_list_response
from .ports import ApiServices
from .request_errors import ordinary_application_error_response
from .request_ids import get_request_id
from .response_streams import bind_response_lifetime
from .wire_surfaces import CHAT_COMPLETIONS_ENDPOINT

router = APIRouter()


def _provider_resolver(lease: RequestRuntimeLease) -> ProviderResolver:
    return lambda provider_type: resolve_provider(provider_type, lease=lease)


def _model_router(services: ApiServices, lease: RequestRuntimeLease) -> ModelRouter:
    """Build a router that can see what the cached models actually accept."""

    return ModelRouter(
        lease.settings,
        vision_lookup=services.requests.cached_model_supports_vision,
        reasoning_capability_lookup=services.requests.model_reasoning_capability,
        reasoning_dialect_lookup=services.requests.model_reasoning_dialect,
        output_limit_lookup=services.requests.model_output_limit,
        context_length_lookup=services.requests.model_context_length,
        # A callable, never a table: the Models page rewrites
        # ``~/.mcc/model_overrides.json`` between any two requests and
        # ``current_model_overrides`` re-reads only when its mtime changed, so
        # a saved preference lands on the next request with no provider
        # rebuild and no restart.
        model_preferences=current_model_overrides,
    )


async def _create_messages_response(
    services: ApiServices,
    request_data: MessagesRequest,
    *,
    request_id: str,
    headers: Mapping[str, str] | None = None,
) -> object:
    lease: RequestRuntimeLease | None = None
    try:
        lease = await services.requests.acquire()
        # Resolve the request log before anything below can build it: the
        # first request of a process constructs the store (the schema scripts
        # and thirteen migrations), and that construction belongs on a
        # worker, not the loop (L-06/R8). With the store open, the handler's
        # describe adapter and ``build_capture`` find the same singleton
        # without constructing anything.
        await try_store_from_settings_off_loop(lease.settings)
        request_data = await maybe_rewrite_messages_attachments(
            services, lease.settings, request_data, request_id=request_id
        )
        handler = MessagesHandler(
            lease.settings,
            provider_resolver=_provider_resolver(lease),
            model_router=_model_router(services, lease),
            token_counter=get_token_count,
            generation_id=lease.generation_id,
        )
        response = await handler.create(
            request_data, request_id=request_id, headers=headers
        )
    except ApplicationError as exc:
        if lease is not None:
            await lease.release()
        return ordinary_application_error_response(
            exc,
            wire_api="messages",
            request_id=request_id,
        )
    except BaseException:
        if lease is not None:
            await lease.release()
        raise
    assert lease is not None
    return await bind_response_lifetime(response, lease.release)


async def _create_responses_response(
    services: ApiServices,
    request_data: OpenAIResponsesRequest,
    *,
    request_id: str,
    headers: Mapping[str, str] | None = None,
) -> object:
    lease: RequestRuntimeLease | None = None
    try:
        lease = await services.requests.acquire()
        # Resolve the request log off the loop, as ``_create_messages_response``
        # does: the first request constructs the store and must not do it here.
        await try_store_from_settings_off_loop(lease.settings)
        handler = ResponsesHandler(
            lease.settings,
            provider_resolver=_provider_resolver(lease),
            model_router=_model_router(services, lease),
            generation_id=lease.generation_id,
        )
        response = await handler.create(
            request_data, request_id=request_id, headers=headers
        )
    except ApplicationError as exc:
        if lease is not None:
            await lease.release()
        return ordinary_application_error_response(
            exc,
            wire_api="responses",
            request_id=request_id,
        )
    except BaseException:
        if lease is not None:
            await lease.release()
        raise
    assert lease is not None
    return await bind_response_lifetime(response, lease.release)


async def _create_chat_completion_response(
    services: ApiServices,
    request_data: OpenAIChatCompletionRequest,
    *,
    request_id: str,
    headers: Mapping[str, str] | None = None,
) -> object:
    lease: RequestRuntimeLease | None = None
    try:
        lease = await services.requests.acquire()
        # Resolve the request log off the loop, as ``_create_messages_response``
        # does: the first request constructs the store and must not do it here.
        await try_store_from_settings_off_loop(lease.settings)
        request_data = await maybe_rewrite_chat_completion_attachments(
            services, lease.settings, request_data, request_id=request_id
        )
        handler = ChatCompletionsHandler(
            lease.settings,
            provider_resolver=_provider_resolver(lease),
            model_router=_model_router(services, lease),
            generation_id=lease.generation_id,
        )
        response = await handler.create(
            request_data, request_id=request_id, headers=headers
        )
    except ApplicationError as exc:
        if lease is not None:
            await lease.release()
        return ordinary_application_error_response(
            exc,
            wire_api="chat_completions",
            request_id=request_id,
        )
    except BaseException:
        if lease is not None:
            await lease.release()
        raise
    assert lease is not None
    return await bind_response_lifetime(response, lease.release)


def _probe_response(allow: str) -> Response:
    return Response(status_code=204, headers={"Allow": allow})


@router.post("/v1/messages")
async def create_message(
    request: Request,
    request_data: MessagesRequest,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Create a message (JSON by default; stream=true returns Anthropic SSE)."""
    return await _create_messages_response(
        services,
        request_data,
        request_id=get_request_id(request),
        headers=request.headers,
    )


@router.api_route("/v1/messages", methods=["HEAD", "OPTIONS"])
async def probe_messages(_auth=Depends(require_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.post("/v1/responses")
async def create_response(
    request: Request,
    request_data: OpenAIResponsesRequest,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Create an OpenAI Responses-compatible response through this proxy."""
    return await _create_responses_response(
        services,
        request_data,
        request_id=get_request_id(request),
        headers=request.headers,
    )


@router.api_route("/v1/responses", methods=["HEAD", "OPTIONS"])
async def probe_responses(_auth=Depends(require_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.post(CHAT_COMPLETIONS_ENDPOINT)
async def create_chat_completion(
    request: Request,
    request_data: OpenAIChatCompletionRequest,
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Create an OpenAI Chat Completions-compatible response through this proxy."""
    return await _create_chat_completion_response(
        services,
        request_data,
        request_id=get_request_id(request),
        headers=request.headers,
    )


@router.api_route(CHAT_COMPLETIONS_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_chat_completions(_auth=Depends(require_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.post("/v1/messages/count_tokens")
async def count_tokens(
    request: Request,
    request_data: TokenCountRequest,
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    """Count tokens for a request."""
    handler = TokenCountHandler(settings, token_counter=get_token_count)
    return await handler.count(request_data, request_id=get_request_id(request))


@router.api_route("/v1/messages/count_tokens", methods=["HEAD", "OPTIONS"])
async def probe_count_tokens(_auth=Depends(require_proxy_auth)):
    return _probe_response("POST, HEAD, OPTIONS")


@router.get("/")
async def root(
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    return {
        "status": "ok",
        "provider": parse_provider_type(settings.model),
        "model": settings.model,
    }


@router.api_route("/", methods=["HEAD", "OPTIONS"])
async def probe_root():
    return _probe_response("GET, HEAD, OPTIONS")


@router.get("/health")
async def health():
    return {"status": "healthy"}


@router.api_route("/health", methods=["HEAD", "OPTIONS"])
async def probe_health():
    return _probe_response("GET, HEAD, OPTIONS")


@router.get("/v1/models", response_model=ModelsListResponse)
async def list_models(
    services: ApiServices = Depends(get_services),
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    """List the model ids this proxy advertises to compatible clients.

    Every entry carries the resolution ladder's record for it as ``metadata``
    (8.21.0). The records come from the process-wide snapshot, filled by the
    harness fan-out publisher and rebuilt here only when an input changed --
    never walked per request, because the walk costs seconds on a real
    catalogue and this handler runs on the event loop.
    """
    trace_event(stage="ingress", event="my_claude_code.api.models.list", source="api")
    records = await current_catalogue_records(settings, services.requests)
    return build_models_list_response(settings, services.requests, records=records)


@router.post("/stop")
async def stop_cli(
    services: ApiServices = Depends(get_services),
    _auth=Depends(require_proxy_auth),
):
    """Stop all CLI sessions and pending tasks."""
    result = await services.tasks.stop_all()
    if result is None:
        raise HTTPException(status_code=503, detail="Messaging system not initialized")
    if result.source is not None:
        logger.info("STOP_CLI: source={} cancelled_count=N/A", result.source)
        return {"status": "stopped", "source": result.source}

    count = result.cancelled_count or 0
    trace_event(
        stage="ingress",
        event="my_claude_code.api.cli.stop_via_messaging_workflow",
        source="api",
        cancelled_nodes=count,
    )
    logger.info("STOP_CLI: source=messaging_workflow cancelled_count={}", count)
    return {"status": "stopped", "cancelled_count": count}
