"""Tests for PR-M3+M4 (8.104.0): discovery/dry-run tools, diagnostics envelope, outputSchema & video progress."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import httpx
import mcp.types as types

from my_claude_code.config.mcp_media import (
    MCP_MEDIA_DIAGNOSTICS_HEADER,
    MCP_MEDIA_FREE_TOOLS,
    MCP_MEDIA_SERVER_NAME,
    TOOL_DESCRIBE_MEDIA_MODEL,
    TOOL_LIST_MEDIA_MODELS,
    TOOL_PLAN_MEDIA_REQUEST,
    X_MCC_ADAPTATION_HEADER,
    X_MCC_COST_SOURCE_HEADER,
    X_MCC_COST_USD_HEADER,
    X_MCC_ENDPOINT_USED_HEADER,
    X_MCC_MODEL_USED_HEADER,
    X_MCC_PROVIDER_USED_HEADER,
    X_MCC_SURFACE_SOURCE_HEADER,
)
from my_claude_code.mcp_media.client import MccAddress, MccClient
from my_claude_code.mcp_media.server import ServerState, build_server, call_tool
from my_claude_code.mcp_media.tools import derive_tools

FORBIDDEN_SCHEMA_KEYS = frozenset({"x-mcc", "$schema", "not", "const", "anyOf"})
PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"


def _catalogue() -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {
                "id": "together/FLUX.1-schnell",
                "provider": "together",
                "provider_state": "known",
                "rails": [{"rail": "image", "position": "primary", "paused": False}],
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "capabilities": {
                            "supports_mask": False,
                            "supports_streaming": False,
                            "accepted_sizes": ["1024x1024"],
                            "refused_params": ["quality"],
                            "input_modes": ["text"],
                        },
                        "provenance": "provider_declared",
                        "confidence": "high",
                        "pricing": None,
                        "request_schema": {
                            "type": "object",
                            "required": ["prompt"],
                            "properties": {
                                "model": {"const": "together/FLUX.1-schnell"},
                                "prompt": {"type": "string"},
                                "size": {
                                    "type": "string",
                                    "enum": ["1024x1024"],
                                    "default": "1024x1024",
                                },
                            },
                        },
                    }
                },
            },
            {
                "id": "openai/tts-1",
                "provider": "openai",
                "provider_state": "unknown",
                "rails": [{"rail": "tts", "position": "primary", "paused": False}],
                "operations": {
                    "speech": {
                        "endpoint": "/v1/audio/speech",
                        "capabilities": {
                            "accepted_voices": [f"voice-{i}" for i in range(50)],
                            "supports_streaming": True,
                        },
                        "request_schema": {
                            "type": "object",
                            "required": ["input"],
                            "properties": {
                                "model": {"const": "openai/tts-1"},
                                "input": {"type": "string"},
                            },
                        },
                    }
                },
            },
            {
                "id": "open_router/google/veo-3.1",
                "provider": "open_router",
                "provider_state": "known",
                "rails": [{"rail": "video", "position": "primary", "paused": False}],
                "operations": {
                    "video_create": {
                        "endpoint": "/v1/videos",
                        "capabilities": {"supports_streaming": False},
                        "request_schema": {
                            "type": "object",
                            "required": ["prompt"],
                            "properties": {
                                "model": {"const": "open_router/google/veo-3.1"},
                                "prompt": {"type": "string"},
                            },
                        },
                    }
                },
            },
        ],
        "rails": [
            {
                "rail": "image",
                "label": "Image",
                "models": ["together/FLUX.1-schnell"],
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "models": ["together/FLUX.1-schnell"],
                        "fields": {
                            "prompt": {"required_by": ["together/FLUX.1-schnell"]},
                            "size": {"accepted_by": ["together/FLUX.1-schnell"]},
                        },
                    }
                },
            },
            {
                "rail": "tts",
                "label": "Speech",
                "models": ["openai/tts-1"],
                "operations": {
                    "speech": {
                        "endpoint": "/v1/audio/speech",
                        "voices_endpoint": "/v1/audio/voices",
                        "models": ["openai/tts-1"],
                        "fields": {"input": {"required_by": ["openai/tts-1"]}},
                    }
                },
            },
            {
                "rail": "video",
                "label": "Video",
                "models": ["open_router/google/veo-3.1"],
                "operations": {
                    "video_create": {
                        "endpoint": "/v1/videos",
                        "jobs_endpoint": "/v1/videos",
                        "models": ["open_router/google/veo-3.1"],
                        "fields": {
                            "prompt": {"required_by": ["open_router/google/veo-3.1"]}
                        },
                    }
                },
            },
        ],
    }


def _state(tmp_path: Path, handler) -> ServerState:
    addr = MccAddress(
        root="http://127.0.0.1:19999",
        port_source="default",
        config_dir=str(tmp_path),
        token_set=True,
    )
    client = MccClient(
        addr,
        "fake-token",
        app_id="test",
        transport=httpx.MockTransport(handler),
    )
    cat = _catalogue()
    state = ServerState(
        app_id="test",
        address=addr,
        client=client,
        cwd=tmp_path,
        out_dir=tmp_path,
        catalogue=cat,
        tools=derive_tools(cat),
    )
    state.ready.set()
    return state


def _all_keys(node: object) -> set[str]:
    found: set[str] = set()
    if isinstance(node, dict):
        for k, v in node.items():
            found.add(str(k))
            if k == "properties" and isinstance(v, dict):
                for prop in v.values():
                    found |= _all_keys(prop)
            else:
                found |= _all_keys(v)
    elif isinstance(node, list):
        for item in node:
            found |= _all_keys(item)
    return found


def test_every_tool_declares_plain_output_schema_and_fits_64_char_limit() -> None:
    tools = derive_tools(_catalogue())
    names = [t.name for t in tools]
    for free in (
        TOOL_LIST_MEDIA_MODELS,
        TOOL_DESCRIBE_MEDIA_MODEL,
        TOOL_PLAN_MEDIA_REQUEST,
    ):
        assert free in names
        assert free in MCP_MEDIA_FREE_TOOLS
    for tool in tools:
        namespaced = f"mcp__{MCP_MEDIA_SERVER_NAME}__{tool.name}"
        assert len(namespaced) <= 64, namespaced
        out_schema = tool.definition.get("outputSchema")
        assert isinstance(out_schema, dict), tool.name
        assert out_schema.get("type") == "object", tool.name
        keys = _all_keys(out_schema)
        assert keys.isdisjoint(FORBIDDEN_SCHEMA_KEYS), (
            tool.name,
            keys & FORBIDDEN_SCHEMA_KEYS,
        )
        # Validate against official mcp Tool model.
        validated = types.Tool.model_validate(dict(tool.definition))
        assert validated.output_schema is not None


def test_empty_rails_omit_discovery_and_plan_tools() -> None:
    empty_cat = {
        "object": "list",
        "data": [],
        "rails": [{"rail": "image", "models": [], "operations": {}}],
    }
    assert [t.name for t in derive_tools(empty_cat)] == ["media_status"]
    assert [t.name for t in derive_tools(None)] == ["media_status"]


def test_list_and_describe_media_models_zero_upstream_and_bounded_voices(
    tmp_path: Path,
) -> None:
    requests: list[httpx.Request] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        requests.append(req)
        raise AssertionError("list/describe must make zero HTTP calls")

    async def _run() -> None:
        state = _state(tmp_path, _handler)
        try:
            res = await call_tool(
                state,
                TOOL_LIST_MEDIA_MODELS,
                {"rail": "tts", "catalog_only": True},
            )
            assert not res.is_error
            sc = res.structured_content
            assert sc is not None
            assert sc["count"] == 1
            assert sc["models"][0]["id"] == "openai/tts-1"
            assert sc["models"][0]["voice_count"] == 50
            assert "voice-0" not in json.dumps(sc)

            desc = await call_tool(
                state,
                TOOL_DESCRIBE_MEDIA_MODEL,
                {"model": "together/FLUX.1-schnell"},
            )
            assert not desc.is_error
            model = desc.structured_content["model"]
            assert model["id"] == "together/FLUX.1-schnell"
            assert model["learned_refusals"] == ["quality"]
            assert model["input_modes"] == ["text"]
            assert model["pricing"] is None
            op = model["operations"]["image_generate"]
            assert op["provenance"] == "provider_declared"
            assert op["parameters"]["size"]["default"] == "1024x1024"

            desc_tts = await call_tool(
                state, TOOL_DESCRIBE_MEDIA_MODEL, {"model": "openai/tts-1"}
            )
            assert desc_tts.structured_content["model"]["voice_count"] == 50
            assert len(desc_tts.structured_content["model"]["voices_sample"]) == 10
        finally:
            await state.client.aclose()

    anyio.run(_run)
    assert requests == []


def test_plan_media_request_and_diagnostics_headers_in_mcp_tools(
    tmp_path: Path,
) -> None:
    seen: list[httpx.Request] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        if req.url.path == "/v1/media/plan":
            return httpx.Response(
                200,
                json={
                    "operation": "image_generate",
                    "rail": "image",
                    "model_selected": "together/FLUX.1-schnell",
                    "provider": "together",
                    "surface": "openai_images",
                    "surface_source": "provider_default",
                    "driver_id": "openai_images",
                    "encoding": "json",
                    "input_media_transport": "multipart",
                    "translated_params": {"prompt": "hi"},
                    "adaptation_report": {
                        "mapped": [
                            {"from": "size(1024x1024)", "to": "aspect_ratio(1:1)"}
                        ],
                        "clamped": [],
                        "dropped": [],
                        "defaulted": [],
                        "provenance": {"surface": "openai_images"},
                    },
                    "policy_check": {"allowed": True, "reason": None},
                    "estimated_cost": {
                        "usd": None,
                        "source": "unpriced",
                        "unit_basis": "per_image",
                    },
                    "warnings": ["unpriced"],
                },
            )
        if req.url.path == "/v1/images/generations":
            import base64

            return httpx.Response(
                200,
                headers={
                    X_MCC_MODEL_USED_HEADER: "together/FLUX.1-schnell",
                    X_MCC_PROVIDER_USED_HEADER: "together",
                    X_MCC_ENDPOINT_USED_HEADER: "openai_images",
                    X_MCC_SURFACE_SOURCE_HEADER: "learned",
                    X_MCC_COST_SOURCE_HEADER: "unpriced",
                    X_MCC_ADAPTATION_HEADER: json.dumps(
                        {
                            "mapped": [{"from": "size", "to": "aspect_ratio"}],
                            "clamped": [],
                            "dropped": [],
                            "defaulted": [],
                            "provenance": {},
                        }
                    ),
                },
                json={"data": [{"b64_json": base64.b64encode(PNG).decode("ascii")}]},
            )
        raise AssertionError(f"unexpected path: {req.url.path}")

    async def _run() -> None:
        state = _state(tmp_path, _handler)
        try:
            plan_res = await call_tool(
                state,
                TOOL_PLAN_MEDIA_REQUEST,
                {"operation": "image_generate", "params": {"prompt": "hi"}},
            )
            assert not plan_res.is_error
            psc = plan_res.structured_content
            assert psc["ok"] is True
            assert psc["cost"] == {"usd": None, "source": "unpriced"}
            assert psc["routing"]["model_used"] == "together/FLUX.1-schnell"

            img_res = await call_tool(
                state,
                "generate_image",
                {"prompt": "hi"},
            )
            assert not img_res.is_error
            isc = img_res.structured_content
            assert isc["routing"] == {
                "model_used": "together/FLUX.1-schnell",
                "provider_used": "together",
                "endpoint_used": "openai_images",
                "surface_source": "learned",
            }
            assert isc["cost"] == {"usd": None, "source": "unpriced"}
            assert isc["adaptation_report"]["mapped"][0]["from"] == "size"
            assert X_MCC_COST_USD_HEADER not in dict(seen[-1].headers)
        finally:
            await state.client.aclose()

    anyio.run(_run)
    img_req = next(r for r in seen if r.url.path == "/v1/images/generations")
    assert img_req.headers.get(MCP_MEDIA_DIAGNOSTICS_HEADER) == "1"


def test_video_wait_emits_progress_and_fails_soft(tmp_path: Path) -> None:
    poll_count = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        if req.url.path == "/v1/videos/vid_1":
            poll_count += 1
            if poll_count == 1:
                return httpx.Response(
                    200, json={"id": "vid_1", "status": "in_progress", "progress": 45}
                )
            return httpx.Response(
                200, json={"id": "vid_1", "status": "completed", "progress": 100}
            )
        if req.url.path == "/v1/videos/vid_1/content":
            return httpx.Response(
                200, headers={"content-type": "video/mp4"}, content=b"mp4-bytes"
            )
        raise AssertionError(req.url.path)

    reported: list[tuple[float, float | None, str | None]] = []

    class _FakeSession:
        async def report_progress(
            self,
            progress: float,
            total: float | None = None,
            message: str | None = None,
        ) -> None:
            reported.append((progress, total, message))

    class _RaisingSession:
        async def report_progress(
            self,
            progress: float,
            total: float | None = None,
            message: str | None = None,
        ) -> None:
            raise RuntimeError("client vanished")

    async def _run() -> None:
        state = _state(tmp_path, _handler)
        try:
            server = build_server(state)
            handler: Any = server._request_handlers["tools/call"].handler
            ctx: Any = SimpleNamespace(
                session=_FakeSession(),
                meta=SimpleNamespace(progress_token="tok-1"),
            )
            params = types.CallToolRequestParams(
                name="get_video",
                arguments={
                    "video_id": "vid_1",
                    "wait_seconds": 5,
                    "poll_interval_seconds": 1,
                },
            )
            res: Any = await handler(ctx, params)
            assert not res.is_error
            assert any(p == 45.0 and tot == 100.0 for p, tot, _ in reported)
            assert any(p == 100.0 and tot == 100.0 for p, tot, _ in reported)

            # Fail-soft when report_progress raises!
            nonlocal poll_count
            poll_count = 0
            ctx_raise: Any = SimpleNamespace(
                session=_RaisingSession(),
                meta=SimpleNamespace(progress_token="tok-2"),
            )
            res2: Any = await handler(ctx_raise, params)
            assert not res2.is_error

            # Fail-soft when session/token absent!
            poll_count = 0
            ctx_none: Any = SimpleNamespace(session=None, meta=None)
            res3: Any = await handler(ctx_none, params)
            assert not res3.is_error
        finally:
            await state.client.aclose()

    anyio.run(_run)
