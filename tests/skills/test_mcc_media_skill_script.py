"""Unit and fake-server integration tests for ``skills/mcc-media/scripts/``."""

import ast
import base64
import importlib.util
import io
import json
import subprocess
import sys
import threading
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_SCRIPT = REPO_ROOT / "skills" / "mcc-media" / "scripts" / "_mcc_env.py"
CLI_SCRIPT = REPO_ROOT / "skills" / "mcc-media" / "scripts" / "mcc_media.py"

PNG = b"\x89PNG\r\n\x1a\n" + b"\x08" * 32
MP3 = b"ID3\x04" + b"\x02" * 24
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x03" * 24
PDF = b"%PDF-1.4\n%skill-test\n"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class _FakeMediaServer:
    def __init__(self, token: str = "secret-tok") -> None:
        self.token = token
        self.seen: list[tuple[str, str, dict[str, str], bytes]] = []
        self.video_polls = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        assert self._server is not None
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def start(self) -> _FakeMediaServer:
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:
                return

            def _send(self, code: int, body: bytes, ctype: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _json(self, code: int, obj: object) -> None:
                self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                headers = {k.lower(): v for k, v in self.headers.items()}
                owner.seen.append((method, self.path, headers, body))
                if (
                    owner.token
                    and headers.get("authorization") != f"Bearer {owner.token}"
                ):
                    return self._json(401, {"error": {"message": "unauthorized"}})

                path_only = self.path.split("?", 1)[0]
                if method == "GET" and path_only == "/v1/media/models":
                    return self._json(
                        200,
                        {
                            "data": [
                                {
                                    "id": "fake/img",
                                    "provider": "fake",
                                    "operations": {
                                        "image_generate": {
                                            "endpoint": "/v1/images/generations",
                                            "capabilities": {
                                                "accepted_sizes": ["1024x1024"]
                                            },
                                            "request_schema": {
                                                "required": ["prompt"],
                                                "properties": {
                                                    "prompt": {"type": "string"}
                                                },
                                            },
                                        }
                                    },
                                }
                            ],
                            "rails": [
                                {
                                    "rail": "image",
                                    "label": "Image",
                                    "models": ["fake/img"],
                                    "operations": {
                                        "image_generate": {
                                            "endpoint": "/v1/images/generations",
                                            "models": ["fake/img"],
                                        }
                                    },
                                }
                            ],
                        },
                    )
                if method == "GET" and path_only == "/v1/audio/voices":
                    return self._json(
                        200,
                        {
                            "object": "list",
                            "voices": [
                                {
                                    "id": "alloy",
                                    "model_ref": "fake/tts",
                                    "source": "stated",
                                }
                            ],
                        },
                    )
                if method == "POST" and path_only in (
                    "/v1/images/generations",
                    "/v1/images/edits",
                    "/v1/images/variations",
                ):
                    return self._json(
                        200,
                        {
                            "created": 1,
                            "data": [{"b64_json": base64.b64encode(PNG).decode()}],
                        },
                    )
                if method == "POST" and path_only == "/v1/audio/speech":
                    return self._send(200, MP3, "audio/mpeg")
                if method == "POST" and path_only in (
                    "/v1/audio/transcriptions",
                    "/v1/audio/translations",
                ):
                    label = (
                        "translated" if "translations" in path_only else "transcribed"
                    )
                    return self._json(200, {"text": f"{label} text"})
                if method == "POST" and path_only in ("/v1/videos", "/v1/videos/edits"):
                    jid = "vid_edit_1" if path_only.endswith("/edits") else "vid_1"
                    return self._json(202, {"id": jid, "status": "queued"})
                if method == "GET" and path_only in (
                    "/v1/videos/vid_1",
                    "/v1/videos/vid_edit_1",
                ):
                    owner.video_polls += 1
                    return self._json(
                        200, {"id": path_only.rsplit("/", 1)[-1], "status": "completed"}
                    )
                if method == "GET" and path_only in (
                    "/v1/videos/vid_1/content",
                    "/v1/videos/vid_edit_1/content",
                ):
                    return self._send(200, MP4, "video/mp4")
                if method == "GET" and path_only == "/v1/videos":
                    return self._json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": "vid_1", "status": "completed"}],
                        },
                    )
                if method == "DELETE" and path_only == "/v1/videos/vid_1":
                    return self._json(200, {"id": "vid_1", "deleted": True})
                if method == "POST" and path_only == "/v1/ocr":
                    return self._json(
                        200,
                        {
                            "pages": [
                                {
                                    "index": 0,
                                    "markdown": "# OCR Markdown",
                                    "images": [
                                        {
                                            "id": "page0-fig1",
                                            "image_base64": "data:image/png;base64,"
                                            + base64.b64encode(PNG).decode(),
                                        }
                                    ],
                                }
                            ]
                        },
                    )
                return self._json(404, {"error": {"message": "not found"}})

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
        if self._thread is not None:
            self._thread.join(5)


def test_r14_env_precedence_legacy_fallback_and_missing_config(tmp_path: Path) -> None:
    env_mod = _load_module("_mcc_env_test", ENV_SCRIPT)
    home = tmp_path / "home"
    fcc = home / ".fcc"
    fcc.mkdir(parents=True)
    (fcc / ".env").write_text(
        "HOST=127.0.0.1\nPORT=19002\nANTHROPIC_AUTH_TOKEN=fcc-tok\n",
        encoding="utf-8",
    )

    # Legacy ~/.fcc fallback when ~/.mcc does not exist, beating inherited PORT=3000 (R14).
    cfg = env_mod.resolve_mcc_config(
        environ={"PORT": "3000", "ANTHROPIC_AUTH_TOKEN": "wrong"},
        home=home,
        cwd=tmp_path,
    )
    assert cfg.base_url == "http://127.0.0.1:19002"
    assert cfg.token == "fcc-tok"
    assert "fcc-tok" not in repr(cfg)

    # Once ~/.mcc exists, it wins over ~/.fcc.
    mcc = home / ".mcc"
    mcc.mkdir()
    (mcc / ".env").write_text(
        "MCC_BASE_URL=https://mcc.local:8443/\nANTHROPIC_AUTH_TOKEN=mcc-tok\n",
        encoding="utf-8",
    )
    cfg2 = env_mod.resolve_mcc_config(
        environ={"MCC_BASE_URL": "http://wrong.test", "PORT": "3000"},
        home=home,
        cwd=tmp_path,
    )
    assert cfg2.base_url == "https://mcc.local:8443"
    assert cfg2.token == "mcc-tok"

    # CLI flags beat .env.
    cfg3 = env_mod.resolve_mcc_config(
        base_url="http://127.0.0.1:18589/",
        token="cli-tok",
        environ={"PORT": "3000"},
        home=home,
        cwd=tmp_path,
    )
    assert cfg3.base_url == "http://127.0.0.1:18589"
    assert cfg3.token == "cli-tok"

    # Missing config fails fast with actionable message naming mcc-init and mcc-server.
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    with pytest.raises(env_mod.MccEnvError) as err:
        env_mod.resolve_mcc_config(
            environ={"PORT": "3000"}, home=empty_home, cwd=tmp_path
        )
    msg = str(err.value)
    assert "mcc-init" in msg and "mcc-server" in msg


@pytest.mark.spawns_process
@pytest.mark.local_serial
def test_skill_cli_missing_config_exits_2(tmp_path: Path) -> None:
    empty = tmp_path / "no-cfg"
    empty.mkdir()
    proc = subprocess.run(
        [sys.executable, str(CLI_SCRIPT), "--config-dir", str(empty), "models"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert "mcc-init" in proc.stderr and "mcc-server" in proc.stderr


def test_all_14_skill_subcommands_against_fake_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    cli_mod = _load_module("mcc_media_skill_test", CLI_SCRIPT)
    server = _FakeMediaServer(token="skill-secret").start()
    try:
        cfg_dir = tmp_path / "mcc"
        cfg_dir.mkdir()
        out_dir = tmp_path / "out"
        (cfg_dir / ".env").write_text(
            f"MCC_BASE_URL={server.url}\n"
            f"ANTHROPIC_AUTH_TOKEN=skill-secret\n"
            f"MCC_MEDIA_OUTPUT_DIR={out_dir}\n",
            encoding="utf-8",
        )
        img_in = tmp_path / "in.png"
        img_in.write_bytes(PNG)
        mask_in = tmp_path / "mask.png"
        mask_in.write_bytes(PNG)
        aud_in = tmp_path / "in.mp3"
        aud_in.write_bytes(MP3)
        vid_in = tmp_path / "in.mp4"
        vid_in.write_bytes(MP4)
        pdf_in = tmp_path / "in.pdf"
        pdf_in.write_bytes(PDF)

        monkeypatch.setenv("MCC_CONFIG_DIR", str(cfg_dir))
        monkeypatch.setattr("time.sleep", lambda _s: None)

        def run_cli(*argv: str) -> dict[str, Any]:
            code = cli_mod.main([*argv, "--json"])
            captured = capsys.readouterr()
            assert code == 0, captured.err
            return json.loads(captured.out)

        models = run_cli("models", "--model", "fake/img", "--op", "image_generate")
        assert models["data"][0]["id"] == "fake/img"

        voices = run_cli("voices", "--provider", "fake")
        assert voices["voices"][0]["id"] == "alloy"

        gen = run_cli("image-gen", "a kite")
        assert Path(gen["paths"][0]).read_bytes() == PNG

        edit = run_cli(
            "image-edit", "blue", "--image", str(img_in), "--mask", str(mask_in)
        )
        assert Path(edit["paths"][0]).read_bytes() == PNG

        var = run_cli("image-variation", "--image", str(img_in))
        assert Path(var["paths"][0]).read_bytes() == PNG

        spk = run_cli("speak", "hello world", "--voice", "alloy")
        assert Path(spk["path"]).read_bytes() == MP3

        trn = run_cli("transcribe", str(aud_in), "--language", "en")
        assert trn["text"] == "transcribed text"

        trl = run_cli("translate", str(aud_in))
        assert trl["text"] == "translated text"

        vcreate = run_cli(
            "video-create", "flying kite", "--wait", "--poll-interval", "1"
        )
        assert Path(vcreate["path"]).read_bytes() == MP4

        vedit = run_cli(
            "video-edit",
            "brighter",
            "--video",
            str(vid_in),
            "--wait",
            "--poll-interval",
            "1",
        )
        assert Path(vedit["path"]).read_bytes() == MP4

        vst = run_cli("video-status", "vid_1", "--wait", "--variant", "thumbnail")
        assert Path(vst["path"]).read_bytes() == MP4

        vls = run_cli("video-list", "--limit", "5", "--order", "desc")
        assert vls["data"][0]["id"] == "vid_1"

        # video-delete without --yes fails cleanly with exit 2.
        assert cli_mod.main(["video-delete", "vid_1"]) == 2
        capsys.readouterr()

        vdel = run_cli("video-delete", "vid_1", "--yes")
        assert vdel["deleted"] is True

        ocr_md = tmp_path / "ocr_out" / "doc.md"
        ocr = run_cli("ocr", str(pdf_in), "--save-to", str(ocr_md), "--save-images")
        assert ocr["text"] == "# OCR Markdown"
        assert ocr_md.read_text(encoding="utf-8") == "# OCR Markdown"
        assert (ocr_md.parent / "page0-fig1.png").read_bytes() == PNG

        # Verify X-MCC-Inline-Images: 1 was sent on all image endpoints.
        img_reqs = [
            headers
            for method, path, headers, _ in server.seen
            if method == "POST" and path.startswith("/v1/images/")
        ]
        assert len(img_reqs) == 3
        assert all(h.get("x-mcc-inline-images") == "1" for h in img_reqs)
    finally:
        server.stop()


def test_skill_scripts_python_310_ast_compatibility() -> None:
    """S1: Zero Python >=3.14-only syntax (e.g. PEP 758) in skills/mcc-media/scripts/."""

    scripts_dir = REPO_ROOT / "skills" / "mcc-media" / "scripts"
    py_files = sorted(scripts_dir.glob("*.py"))
    assert py_files
    for script in py_files:
        source = script.read_text(encoding="utf-8")
        for version in ((3, 10), (3, 11)):
            ast.parse(source, filename=str(script), feature_version=version)


def test_skill_version_matches_skill_md_and_pyproject() -> None:
    """S2 (Q5=Opt A): SKILL_VERSION in mcc_media.py stays synced with SKILL.md."""

    cli_mod = _load_module("mcc_media_skill_version_test", CLI_SCRIPT)
    skill_md = (REPO_ROOT / "skills" / "mcc-media" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    lines = skill_md.splitlines()
    closing = lines.index("---", 1)
    frontmatter = yaml.safe_load("\n".join(lines[1:closing]))
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    skill_version = cli_mod.SKILL_VERSION
    assert skill_version == frontmatter["metadata"]["version"]
    assert skill_version == pyproject["project"]["version"]


def test_skill_docs_windows_invocation_and_utf8_stdio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3: Windows python/py -3 invocation guidance & UTF-8 stdout/stderr reconfiguration."""

    skill_md = (REPO_ROOT / "skills" / "mcc-media" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    models_ref = (
        REPO_ROOT / "skills" / "mcc-media" / "references" / "models-and-capabilities.md"
    ).read_text(encoding="utf-8")
    assert "Windows" in skill_md and "py -3" in skill_md
    assert "Windows" in models_ref and "py -3" in models_ref
    for doc_path in sorted((REPO_ROOT / "skills" / "mcc-media").rglob("*.md")):
        content = doc_path.read_text(encoding="utf-8")
        assert "python3 scripts/" not in content, f"python3-only command in {doc_path}"

    cli_mod = _load_module("mcc_media_skill_utf8_test", CLI_SCRIPT)
    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    fake_out = io.TextIOWrapper(out_buf, encoding="cp1252")
    fake_err = io.TextIOWrapper(err_buf, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)

    server = _FakeMediaServer(token="utf8-tok").start()
    try:
        cfg_dir = tmp_path / "mcc"
        cfg_dir.mkdir()
        (cfg_dir / ".env").write_text(
            f"MCC_BASE_URL={server.url}\nANTHROPIC_AUTH_TOKEN=utf8-tok\n",
            encoding="utf-8",
        )
        aud_in = tmp_path / "in.mp3"
        aud_in.write_bytes(MP3)
        monkeypatch.setenv("MCC_CONFIG_DIR", str(cfg_dir))
        # Fake server returns JSON; pass non-ASCII UTF-8 via --prompt to verify
        # cp1252 stdio reconfiguration never crashes on non-ASCII output.
        code = cli_mod.main(["models", "--model", "fake/img", "--json"])
        assert code == 0
        fake_out.flush()
        assert fake_out.encoding.lower() == "utf-8"
        assert fake_err.encoding.lower() == "utf-8"
        # Directly verify non-ASCII output succeeds on the reconfigured stream.
        print("café — ✓")
        fake_out.flush()
        assert "café — ✓" in out_buf.getvalue().decode("utf-8")
    finally:
        server.stop()


def test_skill_multipart_lists_ocr_save_to_out_pages_models_and_extra_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """S4, S5, S6, S7 & image-gen/image-edit/extra_json parity."""

    cli_mod = _load_module("mcc_media_skill_parity_test", CLI_SCRIPT)
    server = _FakeMediaServer(token="parity-tok").start()
    try:
        cfg_dir = tmp_path / "mcc"
        cfg_dir.mkdir()
        out_dir = tmp_path / "out"
        (cfg_dir / ".env").write_text(
            f"MCC_BASE_URL={server.url}\n"
            f"ANTHROPIC_AUTH_TOKEN=parity-tok\n"
            f"MCC_MEDIA_OUTPUT_DIR={out_dir}\n",
            encoding="utf-8",
        )
        aud_in = tmp_path / "in.mp3"
        aud_in.write_bytes(MP3)
        img_in = tmp_path / "in.png"
        img_in.write_bytes(PNG)
        pdf_in = tmp_path / "in.pdf"
        pdf_in.write_bytes(PDF)

        monkeypatch.setenv("MCC_CONFIG_DIR", str(cfg_dir))

        # S4: repeated multipart form parts for timestamp_granularities & extra_json lists
        assert (
            cli_mod.main(
                [
                    "transcribe",
                    str(aud_in),
                    "--timestamp-granularity",
                    "word",
                    "--timestamp-granularity",
                    "segment",
                    "--extra-json",
                    '{"include": ["logprobs"], "keywords": ["alpha", "beta"]}',
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()
        _m, _p, _h, trn_body = next(
            req for req in server.seen if req[1] == "/v1/audio/transcriptions"
        )
        trn_text = trn_body.decode("latin-1")
        assert trn_text.count('name="timestamp_granularities"') == 2
        assert '["word"' not in trn_text
        assert trn_text.count('name="keywords"') == 2
        assert 'name="include"\r\n\r\nlogprobs' in trn_text

        # S5: --save-to without --save-images auto-enables include_image_base64=true
        save_to_md = tmp_path / "ocr_auto" / "auto.md"
        assert (
            cli_mod.main(["ocr", str(pdf_in), "--save-to", str(save_to_md), "--json"])
            == 0
        )
        capsys.readouterr()
        assert save_to_md.read_text(encoding="utf-8") == "# OCR Markdown"
        assert (save_to_md.parent / "page0-fig1.png").read_bytes() == PNG

        # S5 + S6: --out writes .md to exact requested path & multipart pages emit repeated parts
        out_md = tmp_path / "ocr_via_out" / "exact.md"
        assert (
            cli_mod.main(
                ["ocr", str(pdf_in), "--out", str(out_md), "--pages", "0,1", "--json"]
            )
            == 0
        )
        capsys.readouterr()
        assert out_md.read_text(encoding="utf-8") == "# OCR Markdown"
        assert (out_md.parent / "page0-fig1.png").read_bytes() == PNG
        ocr_mp_reqs = [
            body.decode("latin-1")
            for method, path, _, body in server.seen
            if method == "POST" and path == "/v1/ocr"
        ]
        assert 'name="include_image_base64"\r\n\r\ntrue' in ocr_mp_reqs[0]
        assert ocr_mp_reqs[1].count('name="pages"') == 2

        # S6: OCR JSON mode parses --pages into list[int]
        assert (
            cli_mod.main(
                [
                    "ocr",
                    "--document-url",
                    "https://example.test/doc.pdf",
                    "--pages",
                    "0,2-3",
                    "--save-images",
                    "--no-include-image-base64",
                    "--json",
                ]
            )
            == 0
        )
        captured_warn = capsys.readouterr()
        assert "warning:" in captured_warn.err.lower()
        ocr_json_req = json.loads(server.seen[-1][3].decode("utf-8"))
        assert ocr_json_req["pages"] == [0, 2, 3]
        assert ocr_json_req["include_image_base64"] is False

        # image-gen & image-edit --output-compression + --extra-json parity
        assert (
            cli_mod.main(
                [
                    "image-gen",
                    "kite",
                    "--output-compression",
                    "80",
                    "--extra-json",
                    '{"aspect_ratio": "16:9"}',
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()
        igen_body = json.loads(server.seen[-1][3].decode("utf-8"))
        assert igen_body["output_compression"] == 80
        assert igen_body["aspect_ratio"] == "16:9"

        assert (
            cli_mod.main(
                [
                    "image-edit",
                    "blue",
                    "--image",
                    str(img_in),
                    "--output-compression",
                    "75",
                    "--extra-json",
                    '{"aspect_ratio": "4:3"}',
                    "--json",
                ]
            )
            == 0
        )
        capsys.readouterr()
        iedit_body = server.seen[-1][3].decode("latin-1")
        assert 'name="output_compression"\r\n\r\n75' in iedit_body
        assert 'name="aspect_ratio"\r\n\r\n4:3' in iedit_body
    finally:
        server.stop()


def test_skill_cmd_models_buckets_by_xmcc_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """S7: _cmd_models buckets schema properties by x-mcc.state instead of dumping all keys."""

    cli_mod = _load_module("mcc_media_skill_models_s7", CLI_SCRIPT)
    catalogue_payload = {
        "data": [
            {
                "id": "fake/img",
                "provider": "fake",
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "capabilities": {"accepted_sizes": ["1024x1024"]},
                        "request_schema": {
                            "required": ["prompt"],
                            "properties": {
                                "model": {
                                    "type": "string",
                                    "x-mcc": {"state": "stated"},
                                },
                                "prompt": {
                                    "type": "string",
                                    "x-mcc": {"state": "required (stated)"},
                                },
                                "size": {
                                    "type": "string",
                                    "enum": ["1024x1024"],
                                    "x-mcc": {"state": "stated"},
                                },
                                "quality": {
                                    "type": "string",
                                    "default": "high",
                                    "x-mcc": {"state": "stated"},
                                },
                                "seed": {
                                    "type": "integer",
                                    "x-mcc": {"state": "forwarded, not known"},
                                },
                                "style": {
                                    "not": {},
                                    "x-mcc": {"state": "refused (learned)"},
                                },
                                "user": {
                                    "type": "string",
                                    "x-mcc": {"state": "not forwarded by MCC"},
                                },
                            },
                        },
                    }
                },
            }
        ],
        "rails": [],
    }

    class _FakeResp:
        def json(self) -> dict[str, Any]:
            return catalogue_payload

    class _FakeClient:
        def request(self, _method: str, _path: str) -> _FakeResp:
            return _FakeResp()

    args = cli_mod.build_parser().parse_args(["models", "--model", "fake/img"])
    cli_mod._cmd_models(_FakeClient(), args, as_json=False)
    out = capsys.readouterr().out
    assert "supported: prompt, size" in out
    assert "defaulted: quality=high" in out
    assert "not_known: seed" in out
    assert "refused: style" in out
    assert "not_forwarded: user" in out
    assert "supported: model" not in out
    assert "fields: model," not in out
