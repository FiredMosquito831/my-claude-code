"""Tests for the intra-attempt media recovery ladder and learned preflight (8.62.0)."""

import asyncio
import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_overrides import (
    MediaOperationOverride,
    MediaOverridesDocument,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
    image_edit_surface,
    image_generation_surface,
    video_surfaces,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core import request_log
from my_claude_code.core.failures import ExecutionFailure
from my_claude_code.providers.base import ProviderConfig
from my_claude_code.providers.media.adapters import build_request_body
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.media.param_refusal import (
    is_media_encoding_refusal,
    is_media_surface_shaped_failure,
    note_param_refusal,
    param_refusals,
    parse_param_enum_refusal,
)
from my_claude_code.providers.media.recovery import (
    CORE_PROTECTED_PARAMS,
    LOSSLESS_STRIPPABLE_PARAMS,
    OPTIONAL_STRIPPABLE_PARAMS,
    apply_media_preflight,
)
from my_claude_code.providers.media.registry import MediaRegistry
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.recovery import (
    FACT_MEDIA_ENCODING_REFUSED,
    FACT_MEDIA_PARAM_ENUM,
    FACT_MEDIA_PARAM_REFUSED,
    learned_fact_store,
    reset_learned_fact_store,
)
from tests.api.support import create_test_app


def _limiter() -> ProviderRateLimiter:
    return ProviderRateLimiter(
        rate_limit=100,
        rate_window=1,
        max_concurrency=4,
        max_retries=0,
        backoff_base_seconds=0.0,
        backoff_max_seconds=0.0,
        backoff_jitter_seconds=0.0,
    )


def _attempt(
    operation: str,
    body: dict[str, Any],
    *,
    provider_id: str = "prov",
    model_id: str = "gpt-image-1",
) -> MediaAttempt:
    rail = (
        MediaRail.VIDEO
        if operation == MEDIA_OPERATION_VIDEO_CREATE
        else MediaRail.IMAGE
    )
    ref = f"{provider_id}/{model_id}"
    return MediaAttempt(
        request=MediaRequest(operation=operation, rail=rail, model=ref, body=body),
        resolved=ResolvedModel(
            original_model=ref,
            provider_id=provider_id,
            provider_model=model_id,
            provider_model_ref=ref,
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
    )


def test_recovery_param_sets_protect_core_inputs() -> None:
    assert "response_format" in LOSSLESS_STRIPPABLE_PARAMS
    assert "image_config" in OPTIONAL_STRIPPABLE_PARAMS
    assert CORE_PROTECTED_PARAMS.isdisjoint(LOSSLESS_STRIPPABLE_PARAMS)
    assert CORE_PROTECTED_PARAMS.isdisjoint(OPTIONAL_STRIPPABLE_PARAMS)
    assert {"model", "prompt", "input", "file", "image", "images", "document"} <= (
        CORE_PROTECTED_PARAMS
    )


@pytest.mark.parametrize(
    ("body", "sent", "renames", "expected_field", "expected_allowed"),
    [
        (
            {
                "error": {
                    "param": "size",
                    "message": "size must be one of 1024x1024, 1536x1024",
                }
            },
            {"size"},
            None,
            "size",
            ("1024x1024", "1536x1024"),
        ),
        (
            {"error": {"message": "seconds must be 4, 8, or 12"}},
            {"seconds"},
            None,
            "seconds",
            ("4", "8", "12"),
        ),
        (
            {
                "message": "duration expected one of std|pro",
                "data": {"param": "duration"},
            },
            {"seconds"},
            {"duration": "seconds"},
            "seconds",
            ("std", "pro"),
        ),
        (
            {
                "error": {
                    "param": "output_format",
                    "message": "allowed values: png, jpeg, webp",
                }
            },
            {"output_format"},
            None,
            "output_format",
            ("png", "jpeg", "webp"),
        ),
    ],
)
def test_parse_param_enum_refusal_extracts_stated_values(
    body, sent, renames, expected_field, expected_allowed
) -> None:
    (found,) = parse_param_enum_refusal(
        400, json.dumps(body).encode(), sent=sent, renames=renames
    )
    assert found.field == expected_field
    assert found.allowed == expected_allowed


def test_note_param_refusal_records_fact_media_param_enum() -> None:
    reset_learned_fact_store()
    req = httpx.Request("POST", "https://api.example/v1/images/generations")
    resp = httpx.Response(
        400,
        json={
            "error": {
                "param": "size",
                "message": "size must be one of 1024x1024, 1536x1024",
            }
        },
        request=req,
    )
    err = httpx.HTTPStatusError("400", request=req, response=resp)
    note_param_refusal(
        err,
        provider_id="prov",
        model_id="m1",
        surface=image_generation_surface(),
        request=MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="prov/m1",
            body={"prompt": "cat", "size": "512x512"},
        ),
    )
    facts = [
        f
        for f in learned_fact_store().all_facts()
        if f.fact_kind == FACT_MEDIA_PARAM_ENUM
    ]
    assert len(facts) == 1
    assert facts[0].detail == "image_generate:size"
    assert facts[0].value == ["1024x1024", "1536x1024"]


def test_lossless_mode_recovers_response_format_b64_json_and_preflights_next() -> None:
    reset_learned_fact_store()
    seen_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen_bodies.append(payload)
        if "response_format" in payload:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "response_format",
                        "message": "Unsupported parameter: 'response_format'",
                    }
                },
            )
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "AAAA"}]})

    leaf = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=(image_generation_surface(),),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(handler),
        param_recovery_mode="lossless",
    )

    async def run_once() -> MediaResponse:
        chunks = [
            chunk
            async for chunk in leaf.execute(
                _attempt(
                    MEDIA_OPERATION_IMAGE_GENERATE,
                    {"prompt": "cat", "response_format": "b64_json"},
                )
            )
        ]
        assert len(chunks) == 1
        assert isinstance(chunks[0], MediaResponse)
        return chunks[0]

    first = asyncio.run(run_once())
    assert first.status_code == 200
    assert "stripped:response_format(b64_json)" in first.adaptations
    assert len(seen_bodies) == 2
    assert "response_format" in seen_bodies[0]
    assert "response_format" not in seen_bodies[1]

    facts = learned_fact_store().all_facts()
    assert any(
        f.fact_kind == FACT_MEDIA_PARAM_REFUSED
        and f.detail == "image_generate:response_format"
        for f in facts
    )

    # Second request strips proactively in preflight: 1 upstream call.
    seen_bodies.clear()
    second = asyncio.run(run_once())
    assert second.status_code == 200
    assert len(seen_bodies) == 1
    assert "response_format" not in seen_bodies[0]
    assert "stripped:response_format(b64_json)" in second.adaptations


def test_lossless_vs_strip_optional_vs_off_for_optional_and_core_fields(
    monkeypatch, tmp_path
) -> None:
    reset_learned_fact_store()
    request_log.reset_request_log_stores()
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    registry = get_provider_registry()
    provider_id = (
        "custom_optprov"
        if "custom_optprov" in registry.all_descriptors()
        else registry.add(
            display_name="OptProv",
            base_url="https://opt.example/v1",
            api_keys=("sk-opt-" + "a" * 30,),
            media_operations=("image_generate", "video"),
        ).provider_id
    )

    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if "image_config" in payload:
            return httpx.Response(
                400,
                json={
                    "error": {"message": "image_config is not supported", "param": ""}
                },
            )
        if "response_format" in payload:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "response_format",
                        "message": "Unsupported parameter: 'response_format'",
                    }
                },
            )
        return httpx.Response(200, json={"created": 1, "data": [{"b64_json": "AAAA"}]})

    def call_with_mode(
        mode: str, body: dict[str, Any]
    ) -> tuple[int, list[dict[str, Any]]]:
        seen.clear()
        reset_learned_fact_store()
        settings = Settings.model_validate(
            {
                "MODEL_IMAGE": f"{provider_id}/img-1",
                "PROVIDER_RETRY_ATTEMPTS": "1",
                "MEDIA_PARAM_RECOVERY_MODE": mode,
            }
        )
        media = MediaRegistry(transport=httpx.MockTransport(handler))
        with TestClient(create_test_app(settings, media=media)) as client:
            resp = client.post("/v1/images/generations", json=body)
        return resp.status_code, list(seen)

    # lossless: image_config NOT stripped (400), response_format="b64_json" IS stripped (200)
    status_lossless, calls_lossless = call_with_mode(
        "lossless", {"prompt": "cube", "image_config": {"aspect_ratio": "1:1"}}
    )
    assert status_lossless == 400
    assert len(calls_lossless) == 1

    # strip_optional: image_config IS stripped and retried (200)
    status_strip, calls_strip = call_with_mode(
        "strip_optional", {"prompt": "cube", "image_config": {"aspect_ratio": "1:1"}}
    )
    assert status_strip == 200
    assert len(calls_strip) == 2
    assert "image_config" not in calls_strip[1]
    assert calls_strip[1]["prompt"] == "cube"

    # off: even response_format="b64_json" is NOT retried
    status_off, calls_off = call_with_mode(
        "off", {"prompt": "cube", "response_format": "b64_json"}
    )
    assert status_off == 400
    assert len(calls_off) == 1


def test_enum_clamping_requires_strip_optional_and_approximate_mapping() -> None:
    reset_learned_fact_store()
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if payload.get("seconds") not in (4, 8, 12):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "param": "seconds",
                        "message": "seconds must be 4, 8, or 12",
                    }
                },
            )
        return httpx.Response(200, json={"id": "vid-1", "status": "queued"})

    surface = video_surfaces()[0]
    attempt = _attempt(MEDIA_OPERATION_VIDEO_CREATE, {"prompt": "wave", "seconds": 6})

    # strip_optional without approximate_param_mapping: fails 400 (no guessing)
    leaf_strict = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=(surface,),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(handler),
        param_recovery_mode="strip_optional",
        approximate_param_mapping=False,
    )
    with pytest.raises(ExecutionFailure):
        asyncio.run(leaf_strict.execute(attempt).__anext__())
    assert len(seen) == 1

    # strip_optional + approximate_param_mapping=True: clamps 6 -> 4 (nearest) and succeeds
    seen.clear()
    reset_learned_fact_store()
    leaf_approx = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=(surface,),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(handler),
        param_recovery_mode="strip_optional",
        approximate_param_mapping=True,
    )
    chunk = asyncio.run(leaf_approx.execute(attempt).__anext__())
    assert isinstance(chunk, MediaResponse)
    assert chunk.status_code == 200
    assert len(seen) == 2
    assert seen[1]["seconds"] == 4
    assert any(a.startswith("clamped:seconds(6->4)") for a in chunk.adaptations)


def test_apply_media_preflight_injects_overrides_and_never_touches_core() -> None:
    overrides = MediaOverridesDocument(
        models={
            "prov/gpt-image-1": {
                MEDIA_OPERATION_IMAGE_GENERATE: MediaOperationOverride(
                    param_defaults={"quality": "high", "prompt": "hijack"},
                    unset_params=("style", "prompt"),
                )
            }
        }
    )
    attempt = _attempt(
        MEDIA_OPERATION_IMAGE_GENERATE,
        {"prompt": "my cat", "style": "vivid"},
    )
    updated, adaptations = apply_media_preflight(
        attempt,
        image_generation_surface(),
        mode="lossless",
        approximate_mapping=False,
        overrides=overrides,
    )
    assert updated.request.body == {"prompt": "my cat", "quality": "high"}
    assert "override:unset:style" in adaptations
    assert "override:default:quality" in adaptations


def test_is_media_encoding_refusal_symmetric_phrasings_and_syntax_exclusion() -> None:
    agnes = json.dumps(
        {
            "error": {
                "code": "invalid_request",
                "message": "This endpoint only supports Content-Type: application/json. Please send a JSON request body.",
            }
        }
    ).encode()
    assert (
        is_media_encoding_refusal(400, agnes, sent_encoding="multipart") == "multipart"
    )
    assert (
        is_media_encoding_refusal(
            400,
            b'{"error": {"message": "This endpoint only supports Content-Type: application/json."}}',
            sent_encoding="multipart",
        )
        == "multipart"
    )
    assert (
        is_media_encoding_refusal(
            400,
            b'{"error": {"message": "Please send a JSON request body."}}',
            sent_encoding="multipart",
        )
        == "multipart"
    )
    assert (
        is_media_encoding_refusal(
            400,
            b'{"error": {"message": "Content-Type must be application/json"}}',
            sent_encoding="multipart",
        )
        == "multipart"
    )
    assert (
        is_media_encoding_refusal(
            400,
            b'{"error": {"message": "does not support multipart"}}',
            sent_encoding="multipart",
        )
        == "multipart"
    )
    assert (
        is_media_encoding_refusal(
            400,
            b'{"error": {"message": "This endpoint only supports Content-Type: multipart/form-data. Please send a multipart request body."}}',
            sent_encoding="json",
        )
        == "json"
    )
    assert (
        is_media_encoding_refusal(
            400,
            b'{"error": {"message": "does not support application/json"}}',
            sent_encoding="json",
        )
        == "json"
    )
    # JSON syntax errors must NOT flip to multipart.
    for msg in (
        b'{"error": "invalid json"}',
        b'{"detail": "JSON decode error: Expecting value"}',
        b'{"message": "Unexpected token } in JSON"}',
    ):
        assert is_media_encoding_refusal(400, msg, sent_encoding="json") is None


def test_text_only_video_create_and_url_video_edit_recover_agnes_400_and_preflight() -> (
    None
):
    reset_learned_fact_store()
    seen: list[tuple[str, bytes]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ctype = request.headers.get("content-type", "")
        seen.append((ctype, request.content))
        if ctype.startswith("multipart/form-data"):
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": "invalid_request",
                        "message": "This endpoint only supports Content-Type: application/json. Please send a JSON request body.",
                    }
                },
            )
        return httpx.Response(200, json={"id": "vid-agnes-1", "status": "queued"})

    leaf = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=video_surfaces(),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(handler),
    )

    # 1) Text-only multipart video_create (uploads=()) retries as JSON on 400.
    create_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="prov/sora-2",
            body={"prompt": "ocean wave", "seconds": "8"},
            multipart=True,
        ),
        resolved=_attempt(MEDIA_OPERATION_VIDEO_CREATE, {}).resolved,
    )
    first = asyncio.run(leaf.execute(create_attempt).__anext__())
    assert isinstance(first, MediaResponse)
    assert first.status_code == 200
    assert "encoding:multipart->json" in first.adaptations
    assert len(seen) == 2
    assert seen[0][0].startswith("multipart/form-data")
    assert seen[1][0] == "application/json"
    assert json.loads(seen[1][1]) == {
        "prompt": "ocean wave",
        "seconds": 8,
        "model": "gpt-image-1",
    }
    assert any(
        f.fact_kind == FACT_MEDIA_ENCODING_REFUSED
        and f.detail == "video_create:multipart"
        for f in learned_fact_store().all_facts()
    )

    # 2) Second video_create uses preflight FACT_MEDIA_ENCODING_REFUSED -> attempt 0 is JSON (1 call).
    seen.clear()
    second = asyncio.run(leaf.execute(create_attempt).__anext__())
    assert isinstance(second, MediaResponse)
    assert len(seen) == 1
    assert seen[0][0] == "application/json"
    assert "encoding:multipart->json" in second.adaptations

    # 3) Q4=Opt A: video_edit falling back to video_create inherits video_create's learned fact!
    seen.clear()
    edit_attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_EDIT,
            rail=MediaRail.VIDEO,
            model="prov/sora-2",
            body={"prompt": "pan left", "video": "https://cdn.example/clip.mp4"},
            multipart=True,
        ),
        resolved=_attempt(MEDIA_OPERATION_VIDEO_CREATE, {}).resolved,
    )
    edited = asyncio.run(leaf.execute(edit_attempt).__anext__())
    assert isinstance(edited, MediaResponse)
    assert len(seen) == 1
    assert seen[0][0] == "application/json"
    assert json.loads(seen[0][1])["video"] == "https://cdn.example/clip.mp4"


def test_json_to_multipart_recovery_and_adapter_for_text_and_url_only_requests() -> (
    None
):
    reset_learned_fact_store()
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        ctype = request.headers.get("content-type", "")
        seen.append(ctype)
        if ctype == "application/json":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "This endpoint only supports Content-Type: multipart/form-data. Please send a multipart request body."
                    }
                },
            )
        return httpx.Response(200, json={"id": "vid-mp-1", "status": "queued"})

    leaf = MediaLeaf(
        provider_id="prov",
        config=ProviderConfig(api_key="k", base_url="https://api.example.invalid/v1"),
        surfaces=video_surfaces(),
        rate_limiter=_limiter(),
        transport=httpx.MockTransport(handler),
    )
    attempt = MediaAttempt(
        request=MediaRequest(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            rail=MediaRail.VIDEO,
            model="prov/sora-2",
            body={"prompt": "city skyline"},
            multipart=False,
        ),
        resolved=_attempt(MEDIA_OPERATION_VIDEO_CREATE, {}).resolved,
    )
    first = asyncio.run(leaf.execute(attempt).__anext__())
    assert isinstance(first, MediaResponse)
    assert first.status_code == 200
    assert "encoding:json->multipart" in first.adaptations
    assert len(seen) == 2
    assert seen[0] == "application/json"
    assert seen[1].startswith("multipart/form-data")

    # Verify build_request_body emits multipart for image_edit URL-only when forced.
    img_wire = build_request_body(
        image_edit_surface(),
        _attempt(
            MEDIA_OPERATION_IMAGE_EDIT,
            {"prompt": "recolor", "image": "https://cdn.example/a.png"},
        ),
        encoding_override=MEDIA_ENCODING_MULTIPART,
    )
    assert img_wire.multipart is not None
    assert "encoding:json->multipart" in img_wire.adaptations

    # Explicit MediaOperationOverride(encoding="multipart") overrides learned multipart refusal.
    overrides = MediaOverridesDocument(
        models={
            "prov/gpt-image-1": {
                MEDIA_OPERATION_VIDEO_CREATE: MediaOperationOverride(
                    encoding=MEDIA_ENCODING_MULTIPART
                )
            }
        }
    )
    updated, preflight_adapt = apply_media_preflight(
        attempt,
        video_surfaces()[0],
        overrides=overrides,
        learned_facts=learned_fact_store().all_facts(),
    )
    assert updated.encoding_override == MEDIA_ENCODING_MULTIPART
    assert "override:encoding:multipart" in preflight_adapt
    # Also verify JSON explicit override on build_request_body:
    json_wire = build_request_body(
        video_surfaces(encoding=MEDIA_ENCODING_JSON)[0],
        attempt,
        encoding_override=MEDIA_ENCODING_JSON,
    )
    assert json_wire.json is not None and json_wire.multipart is None


def test_model_not_found_404_is_not_surface_shaped_and_ignored_by_param_refusal() -> (
    None
):
    """M-08 & M-23: 404 model_not_found must not demote surfaces or poison params."""
    reset_learned_fact_store()
    model_missing = json.dumps(
        {
            "error": {
                "message": "model 'typo' not found",
                "code": "model_not_found",
            }
        }
    ).encode()
    assert is_media_surface_shaped_failure(404, model_missing) is False
    assert (
        is_media_surface_shaped_failure(
            404,
            json.dumps(
                {"error": {"message": "The model `foo` does not exist"}}
            ).encode(),
        )
        is False
    )
    # Route-level 404 / 405 / 501 must still return True.
    assert (
        is_media_surface_shaped_failure(404, b'{"error": {"message": "Not found"}}')
        is True
    )
    assert (
        is_media_surface_shaped_failure(
            404, b'{"error": {"message": "Unknown endpoint /v1/videos"}}'
        )
        is True
    )
    assert is_media_surface_shaped_failure(404, b"Cannot POST /v1/videos") is True
    assert is_media_surface_shaped_failure(404, b"") is True
    assert is_media_surface_shaped_failure(405, b"") is True
    assert is_media_surface_shaped_failure(501, b"") is True

    # note_param_refusal and parsers ignore model_not_found (even on 400).
    model_missing_400 = json.dumps(
        {
            "error": {
                "code": "model_not_found",
                "param": "size",
                "message": "size is required for model_not_found",
            }
        }
    ).encode()
    assert param_refusals(400, model_missing_400, sent={"prompt"}) == ()
    assert parse_param_enum_refusal(400, model_missing_400, sent={"size"}) == ()
    req = httpx.Request("POST", "https://api.example/v1/images/generations")
    resp = httpx.Response(400, content=model_missing_400, request=req)
    note_param_refusal(
        httpx.HTTPStatusError("400", request=req, response=resp),
        provider_id="prov",
        model_id="typo",
        surface=image_generation_surface(),
        request=MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="prov/typo",
            body={"prompt": "cat", "size": "1024x1024"},
        ),
    )
    assert learned_fact_store().all_facts() == ()


def test_float_enum_parsing_and_quota_phrase_guard() -> None:
    """M-23: preserve decimals in enums; never poison required params from quota/credits."""
    float_body = json.dumps(
        {
            "error": {
                "param": "speed",
                "message": "allowed: 0.25, 0.5, 1.0.",
            }
        }
    ).encode()
    (enum_hit,) = parse_param_enum_refusal(400, float_body, sent={"speed"})
    assert enum_hit.field == "speed"
    assert enum_hit.allowed == ("0.25", "0.5", "1.0")

    dotted_body = json.dumps(
        {
            "error": {
                "param": "version",
                "message": "version must be one of v1.0, v2.0. Please retry.",
            }
        }
    ).encode()
    (dotted_hit,) = parse_param_enum_refusal(400, dotted_body, sent={"version"})
    assert dotted_hit.allowed == ("v1.0", "v2.0")

    for msg in (
        "extra credits required",
        "quota exceeded; upgrade required",
        "insufficient credits for extra images",
        "billing verification required",
        "payment required",
    ):
        body = json.dumps({"error": {"param": "n", "message": msg}}).encode()
        assert param_refusals(400, body, sent={"prompt"}) == (), msg

    # Valid 'extra field ... required' must still classify as REQUIRED.
    valid_req = json.dumps(
        {"error": {"param": "mode", "message": "extra field mode is required"}}
    ).encode()
    (hit,) = param_refusals(400, valid_req, sent={"prompt"})
    assert (hit.direction, hit.field) == ("required", "mode")
