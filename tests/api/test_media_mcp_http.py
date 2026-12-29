"""Tests for PR-M5 (8.105.0): pure-FastAPI ``POST /v1/mcp/media`` & dual-era ``api/mcp_http_protocol.py``."""

import ast
import base64
import json
from collections.abc import AsyncIterator, Iterator, Mapping
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.mcp_http_protocol import (
    MCP_META_PROTOCOL_VERSION_KEY,
    MCP_PROTOCOL_VERSION_2024_11_05,
    MCP_PROTOCOL_VERSION_2025_03_26,
    MCP_PROTOCOL_VERSION_2025_06_18,
    MCP_PROTOCOL_VERSION_2025_11_25,
    MCP_PROTOCOL_VERSION_2026_07_28,
)
from my_claude_code.api.wire_surfaces import (
    MEDIA_MCP_HTTP_ENDPOINT,
    WEBSEARCH_MCP_HTTP_PATH,
)
from my_claude_code.application.media.ports import MediaJobClient, MediaProviderPort
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaChunk,
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.config.admin.manifest import FIELD_BY_KEY
from my_claude_code.config.settings import Settings
from my_claude_code.core.request_log import get_request_log_store, set_request_log_path
from my_claude_code.websearch.analytics import reset_analytics_state
from tests.api.support import create_test_app

TOKEN = "proxy-" + "m" * 24
TOGETHER_IMAGE = "together/black-forest-labs/FLUX.1-schnell"
OPENROUTER_IMAGE = "open_router/google/gemini-2.5-flash-image"
OPENROUTER_VIDEO = "open_router/google/veo-3.1"
OPENROUTER_MUSIC = "open_router/google/lyria-3"
PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01"
    b"\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
)
PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")
PNG_DATA_URI = f"data:image/png;base64,{PNG_B64}"
FAKE_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\x00" * 32


@pytest.fixture(autouse=True)
def _isolated_logs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / ".mcc"))
    set_request_log_path(tmp_path / "requests.db")
    reset_analytics_state()
    yield
    store = get_request_log_store()
    if store is not None:
        store.close()
    set_request_log_path(None)
    reset_analytics_state()


def _auth(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if extra:
        headers.update(extra)
    return headers


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "ANTHROPIC_AUTH_TOKEN": TOKEN,
        "TOGETHER_API_KEY": "tg-" + "b" * 40,
        "OPENROUTER_API_KEY": "sk-or-" + "d" * 40,
        "MODEL": "deepseek/deepseek-chat",
        "MODEL_IMAGE": TOGETHER_IMAGE,
        "MODEL_IMAGE_FALLBACKS": OPENROUTER_IMAGE,
        "MODEL_VIDEO": OPENROUTER_VIDEO,
        "MODEL_AUDIO_GEN": OPENROUTER_MUSIC,
        "MEDIA_MCP_HTTP_ENABLED": True,
        "MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES": False,
    }
    base.update(overrides)
    return Settings.model_validate(base)


class _FakeMediaProvider(MediaProviderPort):
    def __init__(self) -> None:
        self.calls: list[MediaRequest] = []

    @property
    def credential_label(self) -> str | None:
        return "fake"

    def throttle_remaining(self, model: str | None = None) -> float:
        return 0.0

    def supports(self, request: MediaRequest) -> bool:
        return True

    def preflight(self, attempt: MediaAttempt) -> None:
        return None

    async def execute(
        self, attempt: MediaAttempt, *, request_id: str | None = None
    ) -> AsyncIterator[MediaChunk]:
        request = attempt.request
        self.calls.append(request)
        if request.rail is MediaRail.IMAGE:
            body = json.dumps(
                {"created": 1700000000, "data": [{"b64_json": PNG_B64}]}
            ).encode("utf-8")
            ctype = "application/json"
            surface = "openai_images"
        elif request.rail is MediaRail.AUDIO_GEN:
            body = FAKE_MP3
            ctype = "audio/mpeg"
            surface = "openrouter_audio_gen"
        elif request.rail is MediaRail.VIDEO:
            body = json.dumps(
                {
                    "id": "up_vid_1",
                    "object": "video",
                    "status": "in_progress",
                    "progress": 10,
                }
            ).encode("utf-8")
            ctype = "application/json"
            surface = "openrouter_videos"
        else:
            body = json.dumps({"text": "ok"}).encode("utf-8")
            ctype = "application/json"
            surface = "default"
        yield MediaResponse(
            status_code=200,
            content_type=ctype,
            body=body,
            media_surface=surface,
            media_surface_source="provider_default",
        )


class _FakeVideoJobClient(MediaJobClient):
    def __init__(self) -> None:
        self.poll_count = 0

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
        self.poll_count += 1
        if self.poll_count == 1:
            payload = {"id": upstream_id, "status": "in_progress", "progress": 50}
        else:
            payload = {
                "id": upstream_id,
                "status": "completed",
                "progress": 100,
                "seconds": 4,
            }
        return MediaResponse(
            status_code=200,
            content_type="application/json",
            body=json.dumps(payload).encode("utf-8"),
        )

    async def download(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def release(self) -> None:
        return None


class _FakeMediaRuntime:
    def __init__(
        self,
        provider: MediaProviderPort,
        *,
        job_client: MediaJobClient | None = None,
    ) -> None:
        self.provider = provider
        self._job_client = job_client
        self.calls = 0

    def resolver(self, settings: Settings):
        def _resolve(_provider_id: str) -> MediaProviderPort:
            self.calls += 1
            return self.provider

        return _resolve

    def job_client(
        self, settings, provider_id, *, key_fingerprint, key_index, proxy_label
    ):
        return self._job_client

    def key_fingerprint(self, settings, provider_id, key_index):
        return "fp-fake"

    async def close(self) -> None:
        return None


def _parse_sse_events(text: str) -> list[dict[str, Any]]:
    return [
        json.loads(line[len("data:") :].strip())
        for block in text.split("\n\n")
        for line in block.splitlines()
        if line.startswith("data:")
    ]


def test_zero_mcp_sdk_imports_across_http_mcp_and_tools() -> None:
    """AST contract: zero ``mcp`` SDK imports in api/*_mcp_*.py and mcp_media/tools.py."""
    repo = Path(__file__).resolve().parents[2] / "src" / "my_claude_code"
    targets = [
        repo / "api" / "mcp_http_protocol.py",
        repo / "api" / "media_mcp_http_routes.py",
        repo / "api" / "websearch_mcp_routes.py",
        repo / "mcp_media" / "tools.py",
    ]
    for path in targets:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module)
        for mod in imported:
            assert mod != "mcp" and not mod.startswith("mcp."), f"{path}: {mod}"
            assert mod != "mcp_types" and not mod.startswith("mcp_types."), (
                f"{path}: {mod}"
            )
            assert not mod.startswith("my_claude_code.mcp_media.server"), (
                f"{path}: {mod}"
            )


def test_iii6_settings_defaults_and_manifest() -> None:
    defaults = Settings.model_validate({})
    assert defaults.media_mcp_http_enabled is False
    assert defaults.media_mcp_http_allow_local_files is False
    for key, attr in (
        ("MEDIA_MCP_HTTP_ENABLED", "media_mcp_http_enabled"),
        ("MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES", "media_mcp_http_allow_local_files"),
    ):
        spec = FIELD_BY_KEY[key]
        assert spec.section_id == "mcp_media"
        assert spec.field_type == "boolean"
        assert spec.settings_attr == attr
        assert spec.default == "false"
        assert spec.affects_providers is False
        assert len(spec.description) >= 20


def test_disabled_by_default_and_auth_required() -> None:
    app_default = create_test_app(
        Settings.model_validate({"ANTHROPIC_AUTH_TOKEN": TOKEN}),
        providers={},
    )
    with TestClient(app_default) as client:
        # Missing/bad auth -> 401.
        assert (
            client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            ).status_code
            == 401
        )
        assert (
            client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                headers={"Authorization": "Bearer wrong"},
                json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            ).status_code
            == 401
        )
        # Valid auth but MEDIA_MCP_HTTP_ENABLED=false -> 503.
        disabled = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        assert disabled.status_code == 503
        assert "MEDIA_MCP_HTTP_ENABLED=false" in disabled.json()["error"]["message"]
        assert client.head(MEDIA_MCP_HTTP_ENDPOINT, headers=_auth()).status_code == 503
        assert (
            client.options(MEDIA_MCP_HTTP_ENDPOINT, headers=_auth()).status_code == 503
        )


def test_dual_era_protocol_media_and_websearch_and_empty_rails() -> None:
    fake = _FakeMediaProvider()
    app = create_test_app(_settings(), media=_FakeMediaRuntime(fake))
    with TestClient(app) as client:
        # HEAD/OPTIONS probe when enabled.
        head = client.head(MEDIA_MCP_HTTP_ENDPOINT, headers=_auth())
        assert head.status_code == 204
        assert head.headers["allow"] == "POST, HEAD, OPTIONS"

        # Notification -> 202 empty.
        notif = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert notif.status_code == 202
        assert notif.content == b""

        # Parse / invalid request / unknown method errors.
        bad = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth({"Content-Type": "application/json"}),
            content="{broken",
        )
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == -32700
        inv = client.post(
            MEDIA_MCP_HTTP_ENDPOINT, headers=_auth(), json={"jsonrpc": "1.0"}
        )
        assert inv.status_code == 400
        assert inv.json()["error"]["code"] == -32600
        unknown = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={"jsonrpc": "2.0", "id": 9, "method": "no/such"},
        )
        assert unknown.json()["error"]["code"] == -32601

        # All 5 protocol eras negotiate cleanly on initialize.
        for ver in (
            MCP_PROTOCOL_VERSION_2024_11_05,
            MCP_PROTOCOL_VERSION_2025_03_26,
            MCP_PROTOCOL_VERSION_2025_06_18,
            MCP_PROTOCOL_VERSION_2025_11_25,
            MCP_PROTOCOL_VERSION_2026_07_28,
        ):
            res = client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                headers=_auth(),
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": ver},
                },
            )
            assert res.status_code == 200
            assert res.json()["result"]["protocolVersion"] == ver
            assert res.headers["mcp-protocol-version"] == ver

        # Legacy 2024-11-05 / 2025-03-26 omit outputSchema when explicitly negotiated.
        for legacy in (
            MCP_PROTOCOL_VERSION_2024_11_05,
            MCP_PROTOCOL_VERSION_2025_03_26,
        ):
            listed = client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                headers=_auth({"MCP-Protocol-Version": legacy}),
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            )
            assert listed.status_code == 200
            tools = listed.json()["result"]["tools"]
            assert all("outputSchema" not in t for t in tools)

        # 2025-06-18 includes outputSchema on every tool.
        listed_2025 = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth({"MCP-Protocol-Version": MCP_PROTOCOL_VERSION_2025_06_18}),
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        )
        tools_2025 = listed_2025.json()["result"]["tools"]
        names = {t["name"] for t in tools_2025}
        assert {
            "media_status",
            "list_media_models",
            "describe_media_model",
            "plan_media_request",
            "generate_image",
            "edit_image",
            "create_video",
            "get_video",
            "generate_music",
        }.issubset(names)
        assert all("outputSchema" in t for t in tools_2025)

        # 2026-07-28 stateless server/discover + params._meta (no initialize).
        disc = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        MCP_META_PROTOCOL_VERSION_KEY: MCP_PROTOCOL_VERSION_2026_07_28
                    }
                },
            },
        )
        assert disc.status_code == 200
        dres = disc.json()["result"]
        assert dres["protocolVersion"] == MCP_PROTOCOL_VERSION_2026_07_28
        assert MCP_PROTOCOL_VERSION_2026_07_28 in dres["supportedProtocolVersions"]
        assert any(t["name"] == "generate_image" for t in dres["tools"])
        assert all("outputSchema" in t for t in dres["tools"])

        # /v1/mcp/websearch also upgraded to 2025-06-18 & 2026-07-28 stateless!
        ws_init = client.post(
            WEBSEARCH_MCP_HTTP_PATH,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 10,
                "method": "initialize",
                "params": {"protocolVersion": MCP_PROTOCOL_VERSION_2025_06_18},
            },
        )
        assert ws_init.json()["result"]["protocolVersion"] == (
            MCP_PROTOCOL_VERSION_2025_06_18
        )
        ws_disc = client.post(
            WEBSEARCH_MCP_HTTP_PATH,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 11,
                "method": "server/discover",
                "params": {
                    "_meta": {
                        MCP_META_PROTOCOL_VERSION_KEY: MCP_PROTOCOL_VERSION_2026_07_28
                    }
                },
            },
        )
        assert ws_disc.status_code == 200
        assert (
            ws_disc.json()["result"]["protocolVersion"]
            == MCP_PROTOCOL_VERSION_2026_07_28
        )
        assert [t["name"] for t in ws_disc.json()["result"]["tools"]] == [
            "web_search",
            "web_fetch",
            "search_docs",
        ]

    # Empty rails omit spending tools cleanly.
    app_empty = create_test_app(
        Settings.model_validate(
            {
                "ANTHROPIC_AUTH_TOKEN": TOKEN,
                "MEDIA_MCP_HTTP_ENABLED": True,
                "MODEL": "deepseek/deepseek-chat",
            }
        ),
        providers={},
    )
    with TestClient(app_empty) as client:
        empty_tools = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth({"MCP-Protocol-Version": MCP_PROTOCOL_VERSION_2026_07_28}),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        ).json()["result"]["tools"]
        assert [t["name"] for t in empty_tools] == ["media_status"]


def test_local_files_blocked_by_default_and_data_uri_plus_ssrf_guard(
    tmp_path: Path,
) -> None:
    fake = _FakeMediaProvider()
    secret_file = tmp_path / ".mcc" / ".env"
    secret_file.parent.mkdir(parents=True, exist_ok=True)
    secret_file.write_text("SECRET=should-never-leak\n", encoding="utf-8")

    app = create_test_app(_settings(), media=_FakeMediaRuntime(fake))
    with TestClient(app) as client:
        # Reject local filesystem paths when MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false.
        for bad_path in (
            "/etc/passwd",
            r"C:\Windows\win.ini",
            str(secret_file),
            "~/.mcc/.env",
            "relative/input.png",
        ):
            resp = client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                headers=_auth(),
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "edit_image",
                        "arguments": {"prompt": "brighten", "image_paths": [bad_path]},
                    },
                },
            )
            res = resp.json()["result"]
            assert res["isError"] is True, bad_path
            assert "MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false" in res["content"][0]["text"]
            assert "should-never-leak" not in json.dumps(res)

        # Reject save_to when MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=false.
        save_resp = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {
                        "prompt": "cat",
                        "save_to": str(tmp_path / "out.png"),
                    },
                },
            },
        )
        assert save_resp.json()["result"]["isError"] is True
        assert "save_to is disabled" in save_resp.json()["result"]["content"][0]["text"]
        assert not (tmp_path / "out.png").exists()

        # SSRF-guarded: loopback/metadata http(s) URLs rejected cleanly.
        for ssrf_url in (
            "http://127.0.0.1/secret.png",
            "http://169.254.169.254/latest/meta-data/",
            "http://localhost:8082/admin/api/version",
        ):
            ssrf_res = client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                headers=_auth(),
                json={
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "edit_image",
                        "arguments": {"prompt": "x", "image_paths": [ssrf_url]},
                    },
                },
            ).json()["result"]
            assert ssrf_res["isError"] is True
            assert "SSRF guard" in ssrf_res["content"][0]["text"]

        # Corrupt data: URI returns isError=True cleanly.
        bad_uri = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {
                        "prompt": "x",
                        "image_paths": ["data:image/png;base64,!!!NOTBASE64!!!"],
                    },
                },
            },
        ).json()["result"]
        assert bad_uri["isError"] is True
        assert "Invalid base64" in bad_uri["content"][0]["text"]

        # Valid data: URI succeeds cleanly!
        ok_uri = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {
                        "prompt": "brighten",
                        "image_paths": [PNG_DATA_URI],
                    },
                },
            },
        ).json()["result"]
        assert ok_uri["isError"] is False
        assert ok_uri["structuredContent"]["ok"] is True
        assert len(ok_uri["structuredContent"]["outputs"]) == 1
        assert ok_uri["structuredContent"]["outputs"][0]["data_uri"].startswith(
            "data:image/png;base64,"
        )
        assert fake.calls[-1].uploads[0].size == len(PNG_BYTES)

        # Public https:// URL (mocked DNS + httpx.AsyncClient) succeeds cleanly!
        fake_http_resp = MagicMock()
        fake_http_resp.status_code = 200
        fake_http_resp.headers = {"content-type": "image/png"}

        async def _fake_aiter_bytes() -> AsyncIterator[bytes]:
            yield PNG_BYTES

        fake_http_resp.aiter_bytes = _fake_aiter_bytes
        fake_stream_cm = AsyncMock()
        fake_stream_cm.__aenter__.return_value = fake_http_resp
        fake_stream_cm.__aexit__.return_value = None
        fake_client = AsyncMock()
        fake_client.__aenter__.return_value = fake_client
        fake_client.stream = MagicMock(return_value=fake_stream_cm)
        with (
            patch(
                "my_claude_code.api.media_mcp_http_routes.enforce_web_fetch_egress",
                return_value=None,
            ),
            patch(
                "my_claude_code.api.media_mcp_http_routes.httpx.AsyncClient",
                return_value=fake_client,
            ),
        ):
            ok_url = client.post(
                MEDIA_MCP_HTTP_ENDPOINT,
                headers=_auth(),
                json={
                    "jsonrpc": "2.0",
                    "id": 6,
                    "method": "tools/call",
                    "params": {
                        "name": "edit_image",
                        "arguments": {
                            "prompt": "sharpen",
                            "image_paths": ["https://example.com/pic.png"],
                        },
                    },
                },
            ).json()["result"]
        assert ok_url["isError"] is False
        assert ok_url["structuredContent"]["ok"] is True

    # Even with MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=true, secret denylist still blocks ~/.mcc/.env!
    app_allow = create_test_app(
        _settings(MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES=True),
        media=_FakeMediaRuntime(fake),
    )
    with TestClient(app_allow) as client:
        denied = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "edit_image",
                    "arguments": {
                        "prompt": "leak",
                        "image_paths": [str(secret_file)],
                    },
                },
            },
        ).json()["result"]
        assert denied["isError"] is True
        assert "protected secret/config" in denied["content"][0]["text"]


def test_discovery_plan_generation_and_music_sfx_round_trip() -> None:
    fake = _FakeMediaProvider()
    app = create_test_app(_settings(), media=_FakeMediaRuntime(fake))
    with TestClient(app) as client:
        # Free tools: 0 upstream calls.
        status_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "media_status", "arguments": {}},
            },
        ).json()["result"]
        assert status_res["isError"] is False
        assert status_res["structuredContent"]["ok"] is True

        models_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "list_media_models",
                    "arguments": {"rail": "image"},
                },
            },
        ).json()["result"]
        assert models_res["isError"] is False
        assert models_res["structuredContent"]["count"] == 2
        assert models_res["structuredContent"]["models"][0]["id"] == TOGETHER_IMAGE

        desc_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "describe_media_model",
                    "arguments": {"model": TOGETHER_IMAGE},
                },
            },
        ).json()["result"]
        assert desc_res["isError"] is False
        assert desc_res["structuredContent"]["model"]["id"] == TOGETHER_IMAGE

        plan_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "plan_media_request",
                    "arguments": {
                        "operation": "image_generate",
                        "params": {"prompt": "a red cube"},
                    },
                },
            },
        ).json()["result"]
        assert plan_res["isError"] is False
        assert plan_res["structuredContent"]["plan"]["model_selected"] == TOGETHER_IMAGE
        assert fake.calls == []  # Zero upstream calls for discovery/planning!

        # Spending tools: generate_image, generate_music, generate_sound_effect.
        img_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "generate_image",
                    "arguments": {"prompt": "a blue sphere"},
                },
            },
        ).json()["result"]
        assert img_res["isError"] is False
        sc = img_res["structuredContent"]
        assert sc["ok"] is True
        assert sc["outputs"][0]["data_uri"].startswith("data:image/png;base64,")
        assert sc["routing"]["provider_used"] == "together"
        assert sc["cost"]["usd"] is None

        music_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {
                    "name": "generate_music",
                    "arguments": {"prompt": "ambient piano"},
                },
            },
        ).json()["result"]
        assert music_res["isError"] is False
        assert music_res["structuredContent"]["outputs"][0]["mime_type"] == "audio/mpeg"


def test_generate_sound_effect_round_trip() -> None:
    """When a catalogue advertises ``sfx_generate``, HTTP MCP routes it cleanly."""
    from my_claude_code.api import media_mcp_http_routes

    fake = _FakeMediaProvider()
    orig_build = media_mcp_http_routes._build_catalogue

    def _build_with_sfx(
        services: Any, settings: Settings, learned: Any
    ) -> dict[str, Any]:
        cat = orig_build(services, settings, learned)
        for rail in cat.get("rails") or ():
            if rail.get("rail") == "audio_gen":
                ops = dict(rail.get("operations") or {})
                ops["sfx_generate"] = {
                    "endpoint": "/v1/audio/sound-effects",
                    "models": [OPENROUTER_MUSIC],
                    "fields": {
                        "prompt": {
                            "accepted_by": [OPENROUTER_MUSIC],
                            "required_by": [OPENROUTER_MUSIC],
                        }
                    },
                }
                rail["operations"] = ops
        return cat

    app = create_test_app(_settings(), media=_FakeMediaRuntime(fake))
    with (
        patch.object(media_mcp_http_routes, "_build_catalogue", _build_with_sfx),
        TestClient(app) as client,
    ):
        sfx_res = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth(),
            json={
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "generate_sound_effect",
                    "arguments": {"prompt": "doorbell chime"},
                },
            },
        ).json()["result"]
    assert sfx_res["isError"] is False
    assert sfx_res["structuredContent"]["outputs"][0]["mime_type"] == "audio/mpeg"
    assert fake.calls[-1].operation == "sfx_generate"


def test_sse_video_wait_emits_progress_notifications() -> None:
    fake = _FakeMediaProvider()
    fake_job_client = _FakeVideoJobClient()
    app = create_test_app(
        _settings(),
        media=_FakeMediaRuntime(fake, job_client=fake_job_client),
    )
    with (
        patch(
            "my_claude_code.api.media_mcp_http_routes._sleep_poll",
            new=AsyncMock(return_value=None),
        ),
        TestClient(app) as client,
    ):
        resp = client.post(
            MEDIA_MCP_HTTP_ENDPOINT,
            headers=_auth({"Accept": "text/event-stream"}),
            json={
                "jsonrpc": "2.0",
                "id": 77,
                "method": "tools/call",
                "params": {
                    "name": "create_video",
                    "arguments": {
                        "prompt": "ocean waves",
                        "wait_seconds": 10,
                        "poll_interval_seconds": 1,
                    },
                    "_meta": {
                        MCP_META_PROTOCOL_VERSION_KEY: MCP_PROTOCOL_VERSION_2026_07_28,
                        "progressToken": "tok-vid-1",
                    },
                },
            },
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse_events(resp.text)
    progress_events = [e for e in events if e.get("method") == "notifications/progress"]
    assert len(progress_events) >= 2
    assert all(e["params"]["progressToken"] == "tok-vid-1" for e in progress_events)
    final_events = [e for e in events if e.get("id") == 77]
    assert len(final_events) == 1
    assert final_events[0]["result"]["isError"] is False
    assert final_events[0]["result"]["structuredContent"]["status"] == "completed"
