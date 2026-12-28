"""Tests for PR-M1+M2 (8.103.0): MCP hardening, path guards, schema fidelity & Music/SFX tools."""

import ast
import base64
import inspect
import json
import tempfile
from pathlib import Path
from typing import Any

import anyio
import httpx
import mcp.types as types
import pytest

from my_claude_code.config.admin.manifest import FIELD_BY_KEY
from my_claude_code.config.mcp_media import (
    MCC_MCP_ALLOWED_INPUT_DIRS_ENV,
    MCC_MCP_ALLOWED_OUTPUT_DIRS_ENV,
    MCP_MEDIA_FREE_TOOLS,
    MCP_MEDIA_SERVER_NAME,
    MCP_MEDIA_SPENDING_TOOLS,
    TOOL_CREATE_VIDEO,
    TOOL_GENERATE_MUSIC,
    TOOL_GENERATE_SOUND_EFFECT,
    opencode_permission_keys,
    parse_mcp_allowed_dirs,
)
from my_claude_code.config.settings import Settings
from my_claude_code.mcp_media import tools as tools_mod
from my_claude_code.mcp_media.client import MccAddress, MccClient
from my_claude_code.mcp_media.outputs import SessionLog
from my_claude_code.mcp_media.server import (
    ServerState,
    ToolFailure,
    _check_save_target,
    _local_file,
    _ocr_image_filename,
    call_tool,
    load_catalogue,
    run_tool,
)
from my_claude_code.mcp_media.tools import derive_tools
from tests.mcp_media.mcp_fake_mcc import PNG
from tests.mcp_media.test_tools import PLAIN_KEYWORDS, _field, _keywords, _schema

FAKE_MP3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + b"\xff\xfb\x90\x00" * 8
FORBIDDEN_SCHEMA_KEYWORDS = frozenset(
    {"x-mcc", "$schema", "not", "const", "anyOf", "pattern"}
)


def _first_text(result: types.CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, types.TextContent)
    return block.text


class _RouterTransport(httpx.AsyncBaseTransport):
    def __init__(self, handler) -> None:
        self._handler = handler
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await request.aread()
        self.requests.append(request)
        return self._handler(request)


def _make_state(
    tmp_path: Path,
    handler,
    *,
    allowed_input_dirs: tuple[Path, ...] = (),
    allowed_output_dirs: tuple[Path, ...] = (),
    config_dir: Path | None = None,
    home_dir: Path | None = None,
    cwd: Path | None = None,
    out_dir: Path | None = None,
) -> ServerState:
    resolved_cwd = (cwd or (tmp_path / "cwd")).resolve()
    resolved_out = (out_dir or (tmp_path / "out")).resolve()
    resolved_cfg = (config_dir or (tmp_path / "cfg")).resolve()
    resolved_home = (home_dir or (tmp_path / "home")).resolve()
    for folder in (resolved_cwd, resolved_out, resolved_cfg, resolved_home):
        folder.mkdir(parents=True, exist_ok=True)
    address = MccAddress(
        root="http://127.0.0.1:19999",
        port_source="test",
        config_dir=str(resolved_cfg),
        token_set=True,
    )
    client = MccClient(
        address,
        "fake-token",
        app_id="test_hardening",
        transport=_RouterTransport(handler),
    )
    return ServerState(
        app_id="test_hardening",
        address=address,
        client=client,
        cwd=resolved_cwd,
        out_dir=resolved_out,
        allowed_input_dirs=allowed_input_dirs,
        allowed_output_dirs=allowed_output_dirs,
        config_dir=resolved_cfg,
        home_dir=resolved_home,
    )


def _media_catalogue(
    *,
    audio_gen_models: tuple[str, ...] = ("fake_audio/lyria-test",),
    video_models: tuple[str, ...] = ("fake_vid/director",),
) -> dict[str, Any]:
    img = "fake_img/artist"
    tts = "fake_tts/speaker"
    asr = "fake_asr/whisper"
    vid = video_models[0] if video_models else ""
    ag = audio_gen_models[0] if audio_gen_models else ""
    data: list[dict[str, Any]] = [
        {
            "id": img,
            "object": "media.model",
            "provider": "fake_img",
            "operations": {
                "image_generate": {
                    "endpoint": "/v1/images/generations",
                    "request_schema": _schema(img, {"prompt": {"type": "string"}}),
                }
            },
        },
        {
            "id": tts,
            "object": "media.model",
            "provider": "fake_tts",
            "operations": {
                "speech": {
                    "endpoint": "/v1/audio/speech",
                    "request_schema": _schema(
                        tts,
                        {
                            "input": {"type": "string"},
                            "voice": {"type": "string"},
                            "speed": {
                                "type": "number",
                                "minimum": 0.25,
                                "maximum": 4.0,
                                "default": 1.0,
                            },
                        },
                    ),
                }
            },
        },
        {
            "id": asr,
            "object": "media.model",
            "provider": "fake_asr",
            "operations": {
                "transcribe": {
                    "endpoint": "/v1/audio/transcriptions",
                    "request_schema": _schema(
                        asr,
                        {
                            "file": {"type": "string"},
                            "timestamp_granularities": {
                                "type": "array",
                                "items": {
                                    "type": "string",
                                    "enum": ["word", "segment"],
                                },
                                "default": ["segment"],
                            },
                        },
                    ),
                }
            },
        },
    ]
    if video_models:
        data.append(
            {
                "id": vid,
                "object": "media.model",
                "provider": "fake_vid",
                "operations": {
                    "video_create": {
                        "endpoint": "/v1/videos",
                        "request_schema": _schema(
                            vid,
                            {
                                "prompt": {"type": "string"},
                                "first_frame": {"type": "string"},
                                "last_frame": {"type": "string"},
                                "reference_images": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                                "audios": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                },
                            },
                        ),
                    }
                },
            }
        )
    if audio_gen_models:
        data.append(
            {
                "id": ag,
                "object": "media.model",
                "provider": "fake_audio",
                "operations": {
                    "music_generate": {
                        "endpoint": "/v1/audio/generations",
                        "request_schema": _schema(
                            ag,
                            {
                                "prompt": {"type": "string"},
                                "duration_seconds": {
                                    "type": "number",
                                    "minimum": 1,
                                    "maximum": 300,
                                    "default": 30,
                                },
                                "instrumental": {"type": "boolean"},
                            },
                        ),
                    },
                    "sfx_generate": {
                        "endpoint": "/v1/audio/sound-effects",
                        "request_schema": _schema(
                            ag,
                            {
                                "prompt": {"type": "string"},
                                "duration_seconds": {
                                    "type": "number",
                                    "minimum": 0.5,
                                    "maximum": 30,
                                },
                                "loop": {"type": "boolean"},
                            },
                        ),
                    },
                },
            }
        )
    return {
        "object": "list",
        "data": data,
        "rails": [
            {
                "rail": "image",
                "label": "Image",
                "models": [img],
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "models": [img],
                        "fields": {"prompt": _field(required=(img,))},
                    }
                },
            },
            {
                "rail": "tts",
                "label": "Speech",
                "models": [tts],
                "operations": {
                    "speech": {
                        "endpoint": "/v1/audio/speech",
                        "models": [tts],
                        "fields": {
                            "input": _field(required=(tts,)),
                            "voice": _field(accepted=(tts,)),
                            "speed": _field(accepted=(tts,)),
                        },
                    }
                },
            },
            {
                "rail": "asr",
                "label": "Transcription",
                "models": [asr],
                "operations": {
                    "transcribe": {
                        "endpoint": "/v1/audio/transcriptions",
                        "models": [asr],
                        "fields": {
                            "file": _field(required=(asr,)),
                            "timestamp_granularities": _field(accepted=(asr,)),
                        },
                    }
                },
            },
            {
                "rail": "video",
                "label": "Video",
                "models": list(video_models),
                "operations": {
                    "video_create": {
                        "endpoint": "/v1/videos",
                        "models": list(video_models),
                        "fields": (
                            {
                                "prompt": _field(required=(vid,)),
                                "first_frame": _field(accepted=(vid,)),
                                "last_frame": _field(accepted=(vid,)),
                                "reference_images": _field(accepted=(vid,)),
                                "audios": _field(accepted=(vid,)),
                            }
                            if video_models
                            else {}
                        ),
                    }
                },
            },
            {
                "rail": "audio_gen",
                "label": "Music / SFX",
                "models": list(audio_gen_models),
                "operations": {
                    "music_generate": {
                        "endpoint": "/v1/audio/generations",
                        "models": list(audio_gen_models),
                        "fields": (
                            {
                                "prompt": _field(required=(ag,)),
                                "duration_seconds": _field(accepted=(ag,)),
                                "instrumental": _field(accepted=(ag,)),
                                "stream": _field(not_known=(ag,)),
                            }
                            if audio_gen_models
                            else {}
                        ),
                    },
                    "sfx_generate": {
                        "endpoint": "/v1/audio/sound-effects",
                        "models": list(audio_gen_models),
                        "fields": (
                            {
                                "prompt": _field(required=(ag,)),
                                "duration_seconds": _field(accepted=(ag,)),
                                "loop": _field(accepted=(ag,)),
                                "stream": _field(not_known=(ag,)),
                            }
                            if audio_gen_models
                            else {}
                        ),
                    },
                },
            },
        ],
    }


# ------------------------------------------------------------------ F4


def test_f4_corrupt_b64_image_returns_tool_error_not_crash(tmp_path: Path) -> None:
    cat = _media_catalogue()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/media/models":
            return httpx.Response(200, json=cat)
        return httpx.Response(200, json={"data": [{"b64_json": "!!!not-base64!!!"}]})

    async def scenario() -> None:
        state = _make_state(tmp_path, handler)
        try:
            async with anyio.create_task_group() as jobs:
                state.jobs = jobs
                await load_catalogue(state)
                res = await call_tool(state, "generate_image", {"prompt": "cat"})
                assert res.is_error is True
                assert "invalid base64 data for picture 1" in _first_text(res).lower()
        finally:
            await state.client.aclose()

    anyio.run(scenario)


def test_f4_valid_multiline_b64_image_succeeds(tmp_path: Path) -> None:
    cat = _media_catalogue()
    raw_b64 = base64.b64encode(PNG).decode("ascii")
    multiline_b64 = raw_b64[:12] + "\n" + raw_b64[12:]

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/media/models":
            return httpx.Response(200, json=cat)
        return httpx.Response(200, json={"data": [{"b64_json": multiline_b64}]})

    async def scenario() -> None:
        state = _make_state(tmp_path, handler)
        try:
            await load_catalogue(state)
            res = await call_tool(state, "generate_image", {"prompt": "cat"})
            assert res.is_error is False
            assert len(list(state.out_dir.glob("*.png"))) == 1
        finally:
            await state.client.aclose()

    anyio.run(scenario)


def test_f4_run_tool_catches_unexpected_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cat = _media_catalogue()
    from my_claude_code.mcp_media import server as mcp_server

    async def boom(_state, _tool, _args):
        raise ValueError("bad payload")

    async def scenario() -> None:
        state = _make_state(tmp_path, lambda r: httpx.Response(200, json=cat))
        try:
            await load_catalogue(state)
            tool = state.tool("generate_image")
            assert tool is not None
            fake_handlers = dict(mcp_server._HANDLERS)
            fake_handlers["generate_image"] = boom
            monkeypatch.setattr(mcp_server, "_HANDLERS", fake_handlers)
            job = mcp_server._Job()
            await run_tool(state, tool, {"prompt": "x"}, job)
            assert job.result is not None
            assert job.result.is_error is True
            assert "bad payload" in _first_text(job.result)
        finally:
            await state.client.aclose()

    anyio.run(scenario)


# ------------------------------------------------------------------ F12


@pytest.mark.parametrize(
    ("tool_name", "args", "endpoint"),
    [
        ("speak", {"input": "hello", "voice": "alloy"}, "/v1/audio/speech"),
        (TOOL_GENERATE_MUSIC, {"prompt": "jazz"}, "/v1/audio/generations"),
        (
            TOOL_GENERATE_SOUND_EFFECT,
            {"prompt": "door slam"},
            "/v1/audio/sound-effects",
        ),
    ],
)
@pytest.mark.parametrize(
    ("content_type", "body"),
    [
        ("text/html; charset=utf-8", b"<html><body>Bad Gateway</body></html>"),
        ("application/json", b'{"error":{"message":"quota exceeded"}}'),
        ("text/plain", b"upstream error"),
        ("application/octet-stream", b"<!DOCTYPE html><html>oops</html>"),
        ("application/octet-stream", b'{"error":"bad proxy"}'),
        ("audio/mpeg", b""),
    ],
)
def test_f12_audio_tools_reject_non_audio_200_without_writing_file(
    tmp_path: Path,
    tool_name: str,
    args: dict[str, Any],
    endpoint: str,
    content_type: str,
    body: bytes,
) -> None:
    cat = _media_catalogue()

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/media/models":
            return httpx.Response(200, json=cat)
        assert req.url.path == endpoint
        return httpx.Response(200, headers={"content-type": content_type}, content=body)

    async def scenario() -> None:
        state = _make_state(tmp_path, handler)
        try:
            await load_catalogue(state)
            res = await call_tool(state, tool_name, args)
            assert res.is_error is True
            assert "200" in _first_text(res)
            assert list(state.out_dir.iterdir()) == []
        finally:
            await state.client.aclose()

    anyio.run(scenario)


# ------------------------------------------------------------------ F13


@pytest.mark.parametrize(
    ("raw_id", "expected"),
    [
        ("CON", "_CON.png"),
        ("NUL.png", "_NUL.png"),
        ("com1", "_com1.png"),
        ("LPT9.jpg", "_LPT9.jpg"),
        ("a<b>c:d", "a_b_c_d.png"),
        ("../evil.png", "evil.png"),
        (r"..\..\evil.png", "evil.png"),
        ("CON. ", "_CON.png"),
    ],
)
def test_f13_ocr_image_filename_sanitizes_windows_reserved_and_invalid(
    raw_id: str, expected: str
) -> None:
    assert _ocr_image_filename({"id": raw_id}, "image/png", 0) == expected


def test_f13_ocr_image_filename_falls_back_when_empty() -> None:
    name = _ocr_image_filename({"id": "..."}, "image/png", 2)
    assert name.startswith("ocr-image-") or name.startswith("mcc-ocr-image-")
    assert name.endswith(".png")


# ------------------------------------------------------------------ F17


def test_f17_session_log_is_bounded() -> None:
    log = SessionLog(max_results=5, max_video_jobs=3)
    for idx in range(12):
        log.add("speak", f"call-{idx}")
    snap = log.snapshot()
    assert len(snap) == 5
    assert [r.summary for r in snap] == [f"call-{i}" for i in range(7, 12)]
    assert log.dropped_results == 7

    for idx in range(7):
        log.record_video_job(f"vid-{idx}", "video")
    assert list(log.video_jobs.keys()) == ["vid-4", "vid-5", "vid-6"]


# ------------------------------------------------------------------ F6


@pytest.mark.parametrize(
    "rel_path",
    [
        ".env",
        ".env.local",
        "custom_providers.json",
        "chatgpt-oauth.json",
        "auth/chatgpt-oauth.json",
        "requests.db",
        "requests.db-wal",
        "websearch.db",
        "credential_names.json",
        "proxy_chains.json",
    ],
)
def test_f6_local_file_blocks_mcc_config_secrets(tmp_path: Path, rel_path: str) -> None:
    state = _make_state(tmp_path, lambda r: httpx.Response(200))
    secret = state.config_dir / rel_path
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("TOP_SECRET=do_not_leak\n", encoding="utf-8")
    with pytest.raises(ToolFailure, match="protected secret/config"):
        _local_file(state, str(secret), "file_path")


@pytest.mark.parametrize(
    "rel_path",
    [
        ".ssh/id_rsa",
        ".aws/credentials",
        ".gnupg/secring.gpg",
        ".netrc",
        ".kube/config",
        ".config/gcloud/credentials.db",
    ],
)
def test_f6_local_file_blocks_home_secrets(tmp_path: Path, rel_path: str) -> None:
    state = _make_state(tmp_path, lambda r: httpx.Response(200))
    secret = state.home_dir / rel_path
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("SECRET_VALUE\n", encoding="utf-8")
    with pytest.raises(ToolFailure, match="protected secret/config"):
        _local_file(state, str(secret), "file_path")


def test_f6_local_file_allowed_input_dirs_enforced_with_denylist(
    tmp_path: Path,
) -> None:
    allowed = (tmp_path / "allowed_in").resolve()
    allowed.mkdir()
    ok_file = allowed / "ok.png"
    ok_file.write_bytes(PNG)
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)

    state = _make_state(
        tmp_path,
        lambda r: httpx.Response(200),
        allowed_input_dirs=(allowed,),
        config_dir=allowed,  # Denylist must still win even inside allowed_input_dirs!
    )
    assert _local_file(state, str(ok_file), "image_path") == ok_file
    with pytest.raises(ToolFailure, match="MCC_MCP_ALLOWED_INPUT_DIRS"):
        _local_file(state, str(outside), "image_path")

    env_inside_allowed = allowed / ".env"
    env_inside_allowed.write_text("KEY=secret\n", encoding="utf-8")
    with pytest.raises(ToolFailure, match="protected secret/config"):
        _local_file(state, str(env_inside_allowed), "file_path")


def test_f6_save_to_guards_escape_reserved_names_and_allows_roots(
    tmp_path: Path,
) -> None:
    project_cwd = (tmp_path / "project").resolve()
    project_cwd.mkdir()
    default_out = (tmp_path / "out").resolve()
    extra_out = (tmp_path / "extra_out").resolve()
    extra_out.mkdir()
    outside_root = (
        Path(tmp_path.anchor) / "mcc-definitely-outside-f6-test"
        if tmp_path.anchor
        else Path("/mcc-definitely-outside-f6-test")
    )

    state = _make_state(
        tmp_path,
        lambda r: httpx.Response(200),
        cwd=project_cwd,
        out_dir=default_out,
        allowed_output_dirs=(extra_out,),
    )
    # Allowed roots: default out_dir, cwd, OS temp dir, extra_out.
    assert _check_save_target(state, None)[0] == default_out
    assert _check_save_target(state, "art/hero.png") == (
        project_cwd / "art",
        "hero.png",
    )
    temp_file = Path(tempfile.gettempdir()).resolve() / "mcc_f6_ok.png"
    assert _check_save_target(state, str(temp_file))[1] == "mcc_f6_ok.png"
    assert _check_save_target(state, str(extra_out / "ok.png")) == (extra_out, "ok.png")

    # Outside path blocked (both file and directory targets).
    with pytest.raises(ToolFailure, match="outside allowed output directories"):
        _check_save_target(state, str(outside_root))
    with pytest.raises(ToolFailure, match="outside allowed output directories"):
        _check_save_target(state, str(outside_root / "escape.png"))

    # Windows reserved device names blocked.
    for bad in ("CON", "CON.png", "nul.mp3", "com1.wav"):
        if "." in bad:
            with pytest.raises(ToolFailure, match="reserved Windows device name"):
                _check_save_target(state, bad)

    # Escape via ../ out of allowed root blocked when target leaves temp/cwd/out.
    state_no_temp_escape = _make_state(
        tmp_path,
        lambda r: httpx.Response(200),
        cwd=project_cwd,
        out_dir=default_out,
    )
    # Walk up past temp root so the escape leaves tempfile.gettempdir() too.
    rel_escape = "../" * (len(project_cwd.parts) + 2) + "outside-escape/x.png"
    with pytest.raises(ToolFailure, match="outside allowed output directories"):
        _check_save_target(state_no_temp_escape, rel_escape)


def test_f6_save_target_blocks_secret_and_config_paths_even_when_allowed(
    tmp_path: Path,
) -> None:
    state = _make_state(tmp_path, lambda r: httpx.Response(200))
    cfg_dir = state.config_dir.resolve()
    ssh_dir = (state.home_dir / ".ssh").resolve()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    ssh_dir.mkdir(parents=True, exist_ok=True)
    permissive = _make_state(
        tmp_path,
        lambda r: httpx.Response(200),
        allowed_output_dirs=(cfg_dir, ssh_dir),
    )
    for target in (
        cfg_dir / ".env",
        cfg_dir / "custom_providers.json",
        cfg_dir / "openai_oauth.json",
        cfg_dir / "requests.db",
        ssh_dir / "id_rsa",
        ssh_dir,
    ):
        with pytest.raises(ToolFailure, match="protected secret/config"):
            _check_save_target(permissive, str(target))
    # Also ensure non-secret path inside allowed output dir remains permitted.
    ok_out = cfg_dir / "ok_art.png"
    assert _check_save_target(permissive, str(ok_out)) == (cfg_dir, "ok_art.png")


def test_f6_symlink_escape_blocked(tmp_path: Path) -> None:
    state = _make_state(tmp_path, lambda r: httpx.Response(200))
    secret = state.home_dir / ".ssh" / "id_rsa"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("PRIVATE KEY\n", encoding="utf-8")
    link = state.cwd / "innocent.png"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("OS does not permit unprivileged symlink creation")
    with pytest.raises(ToolFailure, match="protected secret/config"):
        _local_file(state, str(link), "image_path")

    # Output symlink pointing outside allowed roots.
    outside = Path(tmp_path.anchor) / "mcc-symlink-outside-f6"
    out_link = state.cwd / "escape_dir"
    try:
        out_link.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit unprivileged directory symlink creation")
    with pytest.raises(ToolFailure, match="outside allowed output directories"):
        _check_save_target(state, str(out_link / "evil.png"))


def test_f6_parse_mcp_allowed_dirs_preserves_windows_drive_letters() -> None:
    raw = r"C:\Users\demo\Pictures; D:\Shared\Audio, /tmp/extra"
    assert parse_mcp_allowed_dirs(raw) == (
        r"C:\Users\demo\Pictures",
        r"D:\Shared\Audio",
        "/tmp/extra",
    )


# ------------------------------------------------------------------ F9


def test_f9_schema_preserves_array_item_enum_min_max_default_and_limits() -> None:
    derived = derive_tools(_media_catalogue())
    by_name = {t.name: t for t in derived}

    transcribe_props = by_name["transcribe"].definition["inputSchema"]["properties"]
    gran = transcribe_props["timestamp_granularities"]
    assert gran["type"] == "array"
    assert gran["items"] == {"type": "string", "enum": ["word", "segment"]}
    assert gran["default"] == ["segment"]

    speak_speed = by_name["speak"].definition["inputSchema"]["properties"]["speed"]
    assert speak_speed["minimum"] == 0.25
    assert speak_speed["maximum"] == 4.0
    assert speak_speed["default"] == 1.0

    music_dur = by_name[TOOL_GENERATE_MUSIC].definition["inputSchema"]["properties"][
        "duration_seconds"
    ]
    assert music_dur["minimum"] == 1
    assert music_dur["maximum"] == 300
    assert music_dur["default"] == 30

    for tool in derived:
        namespaced = f"mcp__{MCP_MEDIA_SERVER_NAME}__{tool.name}"
        assert len(namespaced) <= 64, namespaced
        kws = _keywords(tool.definition["inputSchema"])
        assert kws <= PLAIN_KEYWORDS, (tool.name, kws - PLAIN_KEYWORDS)
        assert kws.isdisjoint(FORBIDDEN_SCHEMA_KEYWORDS), tool.name


def test_f9_zero_mcp_sdk_imports_in_tools_py() -> None:
    tree = ast.parse(Path(inspect.getfile(tools_mod)).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name != "mcp" and not alias.name.startswith("mcp.")
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "mcp" and not node.module.startswith("mcp.")


# ------------------------------------------------------------------ F19


def test_f19_video_multiframe_args_go_through_local_file_guard(tmp_path: Path) -> None:
    cat = _media_catalogue()
    seen_files: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/media/models":
            return httpx.Response(200, json=cat)
        seen_files.append(req.content.decode("latin1"))
        return httpx.Response(202, json={"id": "vid_123", "status": "queued"})

    async def scenario() -> None:
        state = _make_state(tmp_path, handler)
        try:
            await load_catalogue(state)
            tool = state.tool(TOOL_CREATE_VIDEO)
            assert tool is not None
            assert {
                "first_frame_path",
                "last_frame_path",
                "reference_image_paths",
                "reference_audio_paths",
            } <= set(tool.file_arguments)

            f1 = state.cwd / "first.png"
            f2 = state.cwd / "last.png"
            r1 = state.cwd / "ref1.png"
            a1 = state.cwd / "aud1.mp3"
            f1.write_bytes(PNG)
            f2.write_bytes(PNG)
            r1.write_bytes(PNG)
            a1.write_bytes(FAKE_MP3)

            res = await call_tool(
                state,
                TOOL_CREATE_VIDEO,
                {
                    "prompt": "pan across",
                    "first_frame_path": str(f1),
                    "last_frame_path": str(f2),
                    "reference_image_paths": [str(r1)],
                    "reference_audio_paths": [str(a1)],
                },
            )
            assert res.is_error is False
            assert len(seen_files) == 1
            for expected in ("first.png", "last.png", "ref1.png", "aud1.mp3"):
                assert expected in seen_files[0]

            # Secret guard applies to every multi-frame video arg too!
            secret = state.home_dir / ".ssh" / "id_rsa"
            secret.parent.mkdir(parents=True, exist_ok=True)
            secret.write_text("KEY\n", encoding="utf-8")
            for bad_arg, bad_val in (
                ("first_frame_path", str(secret)),
                ("last_frame_path", str(secret)),
                ("reference_image_paths", [str(secret)]),
                ("reference_audio_paths", [str(secret)]),
            ):
                blocked = await call_tool(
                    state,
                    TOOL_CREATE_VIDEO,
                    {"prompt": "steal", bad_arg: bad_val},
                )
                assert blocked.is_error is True
                assert "protected secret/config" in _first_text(blocked)
        finally:
            await state.client.aclose()

    anyio.run(scenario)


# ------------------------------------------------------------------ Music & SFX


def test_audio_gen_tools_omitted_when_rail_empty_and_round_trip_when_set(
    tmp_path: Path,
) -> None:
    empty_tools = derive_tools(_media_catalogue(audio_gen_models=()))
    empty_names = [t.name for t in empty_tools]
    assert TOOL_GENERATE_MUSIC not in empty_names
    assert TOOL_GENERATE_SOUND_EFFECT not in empty_names

    assert TOOL_GENERATE_MUSIC in MCP_MEDIA_SPENDING_TOOLS
    assert TOOL_GENERATE_SOUND_EFFECT in MCP_MEDIA_SPENDING_TOOLS
    assert TOOL_GENERATE_MUSIC not in MCP_MEDIA_FREE_TOOLS
    assert TOOL_GENERATE_SOUND_EFFECT not in MCP_MEDIA_FREE_TOOLS
    assert f"mcc_media_{TOOL_GENERATE_MUSIC}" in opencode_permission_keys()
    assert f"mcc_media_{TOOL_GENERATE_SOUND_EFFECT}" in opencode_permission_keys()

    cat = _media_catalogue()
    calls: list[tuple[str, dict[str, Any]]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/v1/media/models":
            return httpx.Response(200, json=cat)
        calls.append((req.url.path, json.loads(req.content.decode("utf-8"))))
        return httpx.Response(
            200, headers={"content-type": "audio/mpeg"}, content=FAKE_MP3
        )

    async def scenario() -> None:
        state = _make_state(tmp_path, handler)
        try:
            await load_catalogue(state)
            music_res = await call_tool(
                state,
                TOOL_GENERATE_MUSIC,
                {
                    "prompt": "ambient piano",
                    "duration_seconds": 12,
                    "instrumental": True,
                },
            )
            assert music_res.is_error is False
            assert music_res.structured_content is not None
            assert music_res.structured_content["operation"] == "music_generate"
            assert (
                Path(music_res.structured_content["paths"][0]).read_bytes() == FAKE_MP3
            )

            sfx_res = await call_tool(
                state,
                TOOL_GENERATE_SOUND_EFFECT,
                {"prompt": "thunder clap", "duration_seconds": 2.5, "loop": False},
            )
            assert sfx_res.is_error is False
            assert sfx_res.structured_content is not None
            assert sfx_res.structured_content["operation"] == "sfx_generate"
            assert Path(sfx_res.structured_content["paths"][0]).read_bytes() == FAKE_MP3
        finally:
            await state.client.aclose()

    anyio.run(scenario)
    assert calls == [
        (
            "/v1/audio/generations",
            {"prompt": "ambient piano", "duration_seconds": 12, "instrumental": True},
        ),
        (
            "/v1/audio/sound-effects",
            {"prompt": "thunder clap", "duration_seconds": 2.5, "loop": False},
        ),
    ]


# ------------------------------------------------------------------ III.6 settings


def test_iii6_allowed_dirs_settings_metadata() -> None:
    for env_key, attr in (
        (MCC_MCP_ALLOWED_INPUT_DIRS_ENV, "mcc_mcp_allowed_input_dirs"),
        (MCC_MCP_ALLOWED_OUTPUT_DIRS_ENV, "mcc_mcp_allowed_output_dirs"),
    ):
        spec = FIELD_BY_KEY[env_key]
        assert spec.section_id == "mcp_media"
        assert spec.settings_attr == attr
        assert spec.affects_providers is False
        assert spec.restart_required is False
        assert spec.default == ""
        assert len(spec.description) >= 20
        assert getattr(Settings.model_validate({}), attr) == ""
