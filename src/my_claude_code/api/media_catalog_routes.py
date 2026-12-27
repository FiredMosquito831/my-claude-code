"""``GET /v1/media/models``: the media rails' models and their request fields.

7.98.0, user decision 1 of 2026-10-16: the request fields each media model
takes are published where a client can read them -- and where O's MCP tools
will -- not only on the Models page. Behind the same proxy token as every
other route, answered like ``/v1/models``, and never a chat list: a media
model stays out of ``/v1/models`` and every coding agent's catalogue.

One entry per model on any media rail, each with a JSON Schema per operation
it serves (``application/media/schemas.py``), and per rail which of its
models accept, need, refuse or say nothing about each field. Publish-only:
nothing a request sends, and no route it takes, reads any of it.
"""

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, Response

from my_claude_code.application.cost import MODE_AUTO
from my_claude_code.application.media.planner import build_media_plan
from my_claude_code.application.media.request import MediaRequest
from my_claude_code.application.media_cost import (
    MediaRateCard,
    MediaUsage,
    normalize_image_tier,
    normalize_video_resolution_tier,
    resolve_media_cost,
)
from my_claude_code.config.media_overrides import current_media_overrides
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
    MEDIA_OPERATION_VIDEO_DELETE,
    MEDIA_OPERATION_VIDEO_EDIT,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.settings import Settings
from my_claude_code.core.openai_common.errors import openai_error_payload

from .admin_media_routes import media_request_catalogue, request_schema_inputs
from .dependencies import get_services, get_settings, require_proxy_auth
from .model_admin import models_dev_entry_lookup
from .ports import ApiServices
from .request_pricing import media_rate_cards
from .wire_surfaces import (
    AUDIO_GENERATIONS_ENDPOINT,
    AUDIO_SOUND_EFFECTS_ENDPOINT,
    AUDIO_SPEECH_ENDPOINT,
    AUDIO_TRANSCRIPTIONS_ENDPOINT,
    AUDIO_TRANSLATIONS_ENDPOINT,
    AUDIO_VOICES_ENDPOINT,
    IMAGES_EDITS_ENDPOINT,
    IMAGES_GENERATIONS_ENDPOINT,
    IMAGES_VARIATIONS_ENDPOINT,
    MEDIA_MODELS_ENDPOINT,
    MEDIA_PLAN_ENDPOINT,
    OCR_ENDPOINT,
    VIDEOS_EDITS_ENDPOINT,
    VIDEOS_ENDPOINT,
)

router = APIRouter()

#: Where a client sends each routed operation (the OpenAI-shaped doors).
OPERATION_ENDPOINTS: dict[str, str] = {
    MEDIA_OPERATION_IMAGE_GENERATE: IMAGES_GENERATIONS_ENDPOINT,
    MEDIA_OPERATION_IMAGE_EDIT: IMAGES_EDITS_ENDPOINT,
    MEDIA_OPERATION_IMAGE_VARIATION: IMAGES_VARIATIONS_ENDPOINT,
    MEDIA_OPERATION_SPEECH: AUDIO_SPEECH_ENDPOINT,
    "audio_voices": AUDIO_VOICES_ENDPOINT,
    MEDIA_OPERATION_TRANSCRIBE: AUDIO_TRANSCRIPTIONS_ENDPOINT,
    MEDIA_OPERATION_TRANSLATE: AUDIO_TRANSLATIONS_ENDPOINT,
    MEDIA_OPERATION_VIDEO_CREATE: VIDEOS_ENDPOINT,
    MEDIA_OPERATION_VIDEO_EDIT: VIDEOS_EDITS_ENDPOINT,
    MEDIA_OPERATION_VIDEO_RETRIEVE: VIDEOS_ENDPOINT,
    MEDIA_OPERATION_VIDEO_DELETE: VIDEOS_ENDPOINT,
    MEDIA_OPERATION_OCR: OCR_ENDPOINT,
    MEDIA_OPERATION_MUSIC_GENERATE: AUDIO_GENERATIONS_ENDPOINT,
    MEDIA_OPERATION_SFX_GENERATE: AUDIO_SOUND_EFFECTS_ENDPOINT,
}


@router.get(MEDIA_MODELS_ENDPOINT)
async def list_media_models(
    services: ApiServices = Depends(get_services),
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    """Every media rail model, with the request fields it takes per operation."""

    # The learned facts belong to the event loop (their store is written on
    # it); they are copied here and only the copy goes to the worker.
    learned = services.admin.learned_facts_by_model()
    live = services.requests.openrouter_live_catalogue()
    litellm = services.requests.litellm_model_catalogue()
    models_dev = models_dev_entry_lookup()

    def build() -> dict[str, Any]:
        return media_request_catalogue(
            settings,
            request_schema_inputs(
                services,
                learned,
                live=live,
                litellm=litellm,
                models_dev_lookup=models_dev,
            ),
            OPERATION_ENDPOINTS,
        )

    return await asyncio.to_thread(build)


def _plan_usage(media_request: MediaRequest) -> MediaUsage:
    op = media_request.operation
    body = media_request.body
    images_out: int | None = None
    input_chars: int | None = None
    output_audio_seconds: float | None = None
    output_video_seconds: float | None = None
    pages: int | None = None
    resolution_tier: str | None = None
    if op.startswith("image"):
        raw_n = body.get("n")
        images_out = (
            raw_n
            if isinstance(raw_n, int) and not isinstance(raw_n, bool) and raw_n > 0
            else 1
        )
        for key in ("resolution_tier", "resolution", "size"):
            tier = normalize_image_tier(body.get(key))
            if tier is not None:
                resolution_tier = tier
                break
    elif op == MEDIA_OPERATION_SPEECH:
        text = body.get("input")
        if isinstance(text, str) and text:
            input_chars = len(text)
    elif op in (MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT):
        raw_sec = body.get("seconds") or body.get("duration")
        if (
            isinstance(raw_sec, int | float)
            and not isinstance(raw_sec, bool)
            and raw_sec > 0
        ):
            output_video_seconds = float(raw_sec)
        for key in ("resolution_tier", "resolution", "size"):
            tier = normalize_video_resolution_tier(body.get(key))
            if tier is not None:
                resolution_tier = tier
                break
    elif op == MEDIA_OPERATION_OCR:
        raw_pages = body.get("pages")
        pages = len(raw_pages) if isinstance(raw_pages, list) and raw_pages else 1
    elif op in (MEDIA_OPERATION_MUSIC_GENERATE, MEDIA_OPERATION_SFX_GENERATE):
        raw_dur = body.get("duration_seconds")
        if (
            isinstance(raw_dur, int | float)
            and not isinstance(raw_dur, bool)
            and raw_dur > 0
        ):
            output_audio_seconds = float(raw_dur)
    return MediaUsage(
        operation=op,
        images_out=images_out,
        input_chars=input_chars,
        output_audio_seconds=output_audio_seconds,
        output_video_seconds=output_video_seconds,
        pages=pages,
        resolution_tier=resolution_tier,
        requests=1.0,
    )


def _plan_unit_basis(operation: str) -> str:
    if operation.startswith("image"):
        return "per_image"
    if operation == MEDIA_OPERATION_SPEECH:
        return "per_character"
    if operation in (MEDIA_OPERATION_TRANSCRIBE, MEDIA_OPERATION_TRANSLATE):
        return "per_audio_second"
    if operation in (MEDIA_OPERATION_VIDEO_CREATE, MEDIA_OPERATION_VIDEO_EDIT):
        return "per_video_second"
    if operation == MEDIA_OPERATION_OCR:
        return "per_page"
    return "per_request"


def _make_plan_pricer(settings: Settings):
    enabled = bool(getattr(settings, "cost_estimation_enabled", True))
    mode = str(getattr(settings, "cost_estimation_mode", MODE_AUTO))
    litellm_enabled = bool(getattr(settings, "cost_source_litellm_enabled", False))
    openrouter_live_enabled = bool(
        getattr(settings, "model_metadata_openrouter_live", False)
    )

    def price(
        provider_id: str, model_id: str, media_request: MediaRequest
    ) -> tuple[MediaRateCard | None, float | None, str, str]:
        basis = _plan_unit_basis(media_request.operation)
        if not enabled:
            return None, None, "unpriced", basis
        cards = media_rate_cards(
            provider_id,
            model_id,
            litellm_enabled=litellm_enabled,
            openrouter_live_enabled=openrouter_live_enabled,
        )
        if not cards:
            return None, None, "unpriced", basis
        result = resolve_media_cost(
            reported_usd=None,
            usage=_plan_usage(media_request),
            cards=cards,
            mode=mode,
        )
        if (
            result.cost_usd is None
            or not result.cost_source
            or result.cost_source == "unpriced"
        ):
            return cards[0], None, "unpriced", basis
        return cards[0], float(result.cost_usd), str(result.cost_source), basis

    return price


@router.api_route(MEDIA_PLAN_ENDPOINT, methods=["HEAD", "OPTIONS"])
async def probe_media_plan(_auth=Depends(require_proxy_auth)):
    return Response(status_code=204, headers={"Allow": "POST, HEAD, OPTIONS"})


@router.post(MEDIA_PLAN_ENDPOINT)
async def plan_media_request(
    request: Request,
    services: ApiServices = Depends(get_services),
    settings: Settings = Depends(get_settings),
    _auth=Depends(require_proxy_auth),
):
    """Zero-spend dry-run plan for a media request (0 upstream network calls)."""
    try:
        payload = await request.json()
    except ValueError:
        return JSONResponse(
            status_code=400,
            content=openai_error_payload(
                message="The request body must be a JSON object.",
                error_type="invalid_request_error",
            ),
        )
    if not isinstance(payload, dict):
        return JSONResponse(
            status_code=400,
            content=openai_error_payload(
                message="The request body must be a JSON object.",
                error_type="invalid_request_error",
            ),
        )
    operation = payload.get("operation")
    if not isinstance(operation, str) or not operation.strip():
        return JSONResponse(
            status_code=400,
            content=openai_error_payload(
                message="'operation' is required and must be a string.",
                error_type="invalid_request_error",
            ),
        )
    raw_model = payload.get("model")
    model = str(raw_model).strip() if isinstance(raw_model, str) else ""
    raw_rail = payload.get("rail")
    rail = str(raw_rail).strip() if isinstance(raw_rail, str) else None
    raw_params = payload.get("params")
    if raw_params is None:
        params: dict[str, Any] = {
            str(k): v
            for k, v in payload.items()
            if k not in {"operation", "model", "rail", "params"}
        }
    elif isinstance(raw_params, dict):
        params = {str(k): v for k, v in raw_params.items()}
    else:
        return JSONResponse(
            status_code=400,
            content=openai_error_payload(
                message="'params' must be a JSON object when provided.",
                error_type="invalid_request_error",
            ),
        )

    learned = services.admin.learned_facts_by_model()
    cached_infos = {
        info.model_id: info for info in services.requests.cached_prefixed_model_infos()
    }
    descriptors = get_provider_registry().all_descriptors()
    overrides = current_media_overrides()
    pricer = _make_plan_pricer(settings)

    def build() -> dict[str, Any]:
        return build_media_plan(
            settings,
            operation=operation,
            model=model,
            params=params,
            rail_override=rail,
            learned_by_model=learned,
            descriptors=descriptors,
            cached_infos=cached_infos,
            overrides_doc=overrides,
            price_fn=pricer,
        )

    try:
        return await asyncio.to_thread(build)
    except ValueError as exc:
        return JSONResponse(
            status_code=400,
            content=openai_error_payload(
                message=str(exc),
                error_type="invalid_request_error",
            ),
        )
