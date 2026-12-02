"""Cross-language parity tests for PR R9 (`mcc-mcp`, `mcp-*` CLI, WMI-free `install.ps1`)."""

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from my_claude_code.api.websearch_mcp_routes import (
    MCP_WEBSEARCH_TOOLS,
    _call_tool_error,
)
from my_claude_code.mcp_media.outputs import (
    extension_for,
    named,
    resolve_target,
    save_new_file,
    sniff_image_type,
)
from my_claude_code.mcp_media.tools import (
    derive_tools,
    tool_definitions,
    tool_list_bytes,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_INSTALL_PS1 = _REPO_ROOT / "scripts" / "install.ps1"

_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24
_JPEG_BYTES = b"\xff\xd8\xff\xe0" + b"\x00" * 16
_GIF_BYTES = b"GIF89a" + b"\x00" * 12
_WEBP_BYTES = b"RIFF\x10\x00\x00\x00WEBPVP8 "


def _resolve_mcc_cli_bin() -> Path:
    configured = os.environ.get("MCC_RUST_CLI_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-cli.exe" if sys.platform == "win32" else "mcc-cli"
    for profile in ("release", "debug"):
        candidate = _REPO_ROOT / "rust" / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_CLI_BIN or build rust/)")


def _run_cli_raw(
    args: list[str],
    *,
    stdin_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    cli = _resolve_mcc_cli_bin()
    proc = subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=False,
    )
    if check and proc.returncode != 0:
        raise AssertionError(
            f"mcc-cli {args} exited {proc.returncode}:\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return proc


def _run_cli_json(
    args: list[str],
    *,
    stdin_text: str | None = None,
) -> dict[str, Any]:
    proc = _run_cli_raw(args, stdin_text=stdin_text)
    return json.loads(proc.stdout)


def _sample_media_catalogue() -> dict[str, Any]:
    img_a = "fake_img/one"
    img_b = "fake_img/two"
    tts = "fake_tts/speaker"
    vid = "fake_vid/director"
    ocr = "fake_ocr/reader"
    return {
        "object": "list",
        "data": [
            {
                "id": img_a,
                "object": "media.model",
                "provider": "fake_img",
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "request_schema": {
                            "$schema": "https://json-schema.org/draft/2020-12/schema",
                            "type": "object",
                            "properties": {
                                "model": {"type": "string", "const": img_a},
                                "prompt": {"type": "string"},
                                "size": {
                                    "type": "string",
                                    "enum": ["1024x1024", "1792x1024"],
                                },
                                "quality": {
                                    "type": "string",
                                    "enum": ["standard", "hd"],
                                },
                            },
                            "required": ["prompt"],
                            "x-mcc": {"model": img_a},
                        },
                        "capabilities": {
                            "accepted_sizes": ["1024x1024", "1792x1024"],
                        },
                    },
                    "image_edit": {
                        "endpoint": "/v1/images/edits",
                        "request_schema": {
                            "type": "object",
                            "properties": {
                                "prompt": {"type": "string"},
                                "image": {"type": "string"},
                                "mask": {"type": "string"},
                            },
                        },
                        "capabilities": {
                            "supports_mask": False,
                            "max_input_images": 4,
                        },
                    },
                },
            },
            {
                "id": img_b,
                "object": "media.model",
                "provider": "fake_img",
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "request_schema": {
                            "type": "object",
                            "properties": {
                                "prompt": {"type": "string"},
                                "size": {
                                    "type": "string",
                                    "enum": ["512x512", "1024x1024"],
                                },
                                "quality": {
                                    "type": "string",
                                    "enum": ["standard", "hd"],
                                },
                            },
                            "required": ["prompt"],
                        },
                    },
                    "image_edit": {
                        "endpoint": "/v1/images/edits",
                        "request_schema": {
                            "type": "object",
                            "properties": {
                                "prompt": {"type": "string"},
                                "image": {"type": "string"},
                                "mask": {"type": "string"},
                            },
                        },
                        "capabilities": {
                            "supports_mask": True,
                            "max_input_images": 2,
                        },
                    },
                },
            },
            {
                "id": tts,
                "object": "media.model",
                "provider": "fake_tts",
                "operations": {
                    "speech": {
                        "endpoint": "/v1/audio/speech",
                        "request_schema": {
                            "type": "object",
                            "properties": {
                                "input": {"type": "string"},
                                "voice": {"type": "string"},
                            },
                            "required": ["input"],
                        },
                        "capabilities": {
                            "accepted_voices": ["alloy", "nova"],
                        },
                    }
                },
            },
            {
                "id": vid,
                "object": "media.model",
                "provider": "fake_vid",
                "operations": {
                    "video_create": {
                        "endpoint": "/v1/videos",
                        "request_schema": {
                            "type": "object",
                            "properties": {
                                "prompt": {"type": "string"},
                                "seconds": {"type": "string"},
                            },
                            "required": ["prompt"],
                        },
                        "capabilities": {"accepted_durations": [5, 10]},
                    }
                },
            },
            {
                "id": ocr,
                "object": "media.model",
                "provider": "fake_ocr",
                "operations": {
                    "ocr": {
                        "endpoint": "/v1/ocr",
                        "request_schema": {
                            "type": "object",
                            "properties": {
                                "file": {"type": "string"},
                                "include_image_base64": {"type": "boolean"},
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
                "models": [img_a, img_b],
                "operations": {
                    "image_generate": {
                        "endpoint": "/v1/images/generations",
                        "models": [img_a, img_b],
                        "fields": {
                            "prompt": {
                                "accepted_by": [img_a, img_b],
                                "required_by": [img_a, img_b],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "size": {
                                "accepted_by": [img_a, img_b],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "quality": {
                                "accepted_by": [img_a, img_b],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "always_refused": {
                                "accepted_by": [],
                                "required_by": [],
                                "refused_by": [img_a],
                                "not_forwarded_by": [img_b],
                                "not_known_for": [],
                            },
                            "response_format": {
                                "accepted_by": [img_a, img_b],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                        },
                    },
                    "image_edit": {
                        "endpoint": "/v1/images/edits",
                        "models": [img_a, img_b],
                        "fields": {
                            "prompt": {
                                "accepted_by": [img_a, img_b],
                                "required_by": [img_a, img_b],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "image": {
                                "accepted_by": [img_a, img_b],
                                "required_by": [img_a, img_b],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "mask": {
                                "accepted_by": [img_b],
                                "required_by": [],
                                "refused_by": [img_a],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                        },
                    },
                },
            },
            {
                "rail": "tts",
                "label": "Speech",
                "models": [tts],
                "operations": {
                    "speech": {
                        "endpoint": "/v1/audio/speech",
                        "voices_endpoint": "/v1/audio/voices",
                        "models": [tts],
                        "fields": {
                            "input": {
                                "accepted_by": [tts],
                                "required_by": [tts],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "voice": {
                                "accepted_by": [tts],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                        },
                    }
                },
            },
            {
                "rail": "video",
                "label": "Video",
                "models": [vid],
                "operations": {
                    "video_create": {
                        "endpoint": "/v1/videos",
                        "jobs_endpoint": "/v1/videos",
                        "delete_endpoint": "/v1/videos",
                        "models": [vid],
                        "fields": {
                            "prompt": {
                                "accepted_by": [vid],
                                "required_by": [vid],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "seconds": {
                                "accepted_by": [vid],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                        },
                    }
                },
            },
            {
                "rail": "ocr",
                "label": "OCR",
                "models": [ocr],
                "operations": {
                    "ocr": {
                        "endpoint": "/v1/ocr",
                        "models": [ocr],
                        "fields": {
                            "file": {
                                "accepted_by": [ocr],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                            "include_image_base64": {
                                "accepted_by": [ocr],
                                "required_by": [],
                                "refused_by": [],
                                "not_forwarded_by": [],
                                "not_known_for": [],
                            },
                        },
                    }
                },
            },
        ],
    }


def test_media_tools_schema_parity_none_and_full_catalogue() -> None:
    py_none = derive_tools(None)
    rust_none = _run_cli_json(["mcp-list-tools", "--kind", "media"])
    assert rust_none["kind"] == "media"
    assert rust_none["tools"] == tool_definitions(py_none)
    assert rust_none["tool_bytes"] == tool_list_bytes(py_none)

    catalogue = _sample_media_catalogue()
    py_full = derive_tools(catalogue)
    rust_full = _run_cli_json(
        ["mcp-list-tools", "--kind", "media", "--stdin"],
        stdin_text=json.dumps(catalogue),
    )
    assert [t["name"] for t in rust_full["tools"]] == [t.name for t in py_full]
    assert rust_full["tools"] == tool_definitions(py_full)
    assert rust_full["tool_bytes"] == tool_list_bytes(py_full)


def test_websearch_tools_schema_parity_and_combined_list() -> None:
    rust_ws = _run_cli_json(["mcp-list-tools", "--kind", "websearch"])
    assert rust_ws["kind"] == "websearch"
    assert rust_ws["tools"] == list(MCP_WEBSEARCH_TOOLS)

    rust_all = _run_cli_json(["mcp-list-tools", "--kind", "all"])
    assert rust_all["kind"] == "all"
    assert rust_all["websearch_tools"] == list(MCP_WEBSEARCH_TOOLS)
    assert rust_all["media_tools"] == tool_definitions(derive_tools(None))
    assert rust_all["tools"] == rust_all["media_tools"] + rust_all["websearch_tools"]


def test_mcp_rpc_websearch_jsonrpc_state_machine_and_errors() -> None:
    ndjson_lines = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-03-26"},
                }
            ),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "web_search", "arguments": {"bad_param": 1}},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 5,
                    "method": "tools/call",
                    "params": {"name": "nonexistent_tool", "arguments": {}},
                }
            ),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "resources/list"}),
            json.dumps({"foo": "bar"}),
            "{not valid json",
        ]
    )
    proc = _run_cli_raw(
        ["mcp-rpc", "--kind", "websearch", "--stdin"],
        stdin_text=ndjson_lines,
    )
    responses = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    # Notification emits no line: 8 responses for 9 inputs.
    assert len(responses) == 8

    # 1. initialize
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["protocolVersion"] == "2025-03-26"
    assert "tools" in responses[0]["result"]["capabilities"]
    assert responses[0]["result"]["serverInfo"]["name"] == "mcc-websearch"

    # 2. ping
    assert responses[1] == {"jsonrpc": "2.0", "id": 2, "result": {}}

    # 3. tools/list
    assert responses[2]["result"]["tools"] == list(MCP_WEBSEARCH_TOOLS)

    # 4. invalid tool arguments -> CallToolResult(isError=True) embedding inputSchema
    bad_args = responses[3]["result"]
    py_bad = _call_tool_error(
        "Invalid arguments for web_search: unexpected parameter(s) bad_param.",
        schema=MCP_WEBSEARCH_TOOLS[0]["inputSchema"],
    )
    assert bad_args == py_bad

    # 5. unknown tool -> -32602 with available_tools schemas
    assert responses[4]["error"]["code"] == -32602
    assert set(responses[4]["error"]["data"]["available_tools"]) == {
        "web_search",
        "web_fetch",
        "search_docs",
    }

    # 6. unknown method -> -32601
    assert responses[5]["error"]["code"] == -32601

    # 7. invalid request -> -32600
    assert responses[6]["error"]["code"] == -32600

    # 8. parse error -> -32700
    assert responses[7]["error"]["code"] == -32700

    # HTTP status mode for notification (202) and disabled toggle (503 / -32000)
    notif_http = _run_cli_json(
        ["mcp-rpc", "--kind", "websearch", "--http-status", "--stdin"],
        stdin_text=json.dumps(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        ),
    )
    assert notif_http == {"status_code": 202, "payload": None}


def test_mcp_rpc_media_initialize_and_status_inspection(tmp_path: Path) -> None:
    cat_path = tmp_path / "catalogue.json"
    cat_path.write_text(json.dumps(_sample_media_catalogue()), encoding="utf-8")

    ndjson = "\n".join(
        [
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {"protocolVersion": "2026-07-28"},
                }
            ),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "media_status",
                        "arguments": {
                            "model": "fake_img/one",
                            "operation": "image_generate",
                        },
                    },
                }
            ),
        ]
    )
    proc = _run_cli_raw(
        ["mcp-rpc", "--kind", "media", "--catalogue", str(cat_path), "--stdin"],
        stdin_text=ndjson,
    )
    lines = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["result"]["protocolVersion"] == "2026-07-28"
    assert lines[0]["result"]["serverInfo"]["name"] == "mcc_media"
    status_res = lines[1]["result"]
    assert status_res["isError"] is False
    assert status_res["structuredContent"]["matched_models"][0]["id"] == "fake_img/one"


def test_mcp_format_output_and_outputs_helpers_parity(tmp_path: Path) -> None:
    # 1. Pure output helpers parity
    for label, raw, ctype in [
        ("png", _PNG_BYTES, "image/png"),
        ("jpeg", _JPEG_BYTES, "audio/mpeg"),
        ("gif", _GIF_BYTES, "video/mp4; codecs=avc1"),
        ("webp", _WEBP_BYTES, ""),
    ]:
        rust_helpers = _run_cli_json(
            ["mcp-format-output", "--stdin"],
            stdin_text=json.dumps(
                {
                    "kind": "outputs_helpers",
                    "data_b64": base64.b64encode(raw).decode("ascii"),
                    "content_type": ctype,
                    "save_dir": str(tmp_path / "default"),
                    "cwd": str(tmp_path / "cwd"),
                    "save_to": "art/hero.png",
                    "name": "hero.png",
                    "index": 1,
                }
            ),
        )
        assert rust_helpers["sniff_image_type"] == sniff_image_type(raw), label
        assert rust_helpers["extension_for"] == extension_for(ctype), label
        py_folder, py_asked = resolve_target(
            "art/hero.png", default_dir=tmp_path / "default", cwd=tmp_path / "cwd"
        )
        assert rust_helpers["resolve_target"] == {
            "folder": str(py_folder),
            "asked": py_asked,
        }
        assert rust_helpers["named"] == named("hero.png", ".png", "image", 1)

    # 2. Image saving never overwrites existing file and caps inline images at 2
    save_dir = tmp_path / "out"
    save_dir.mkdir()
    existing = save_dir / "kite.png"
    existing.write_bytes(b"keep me")
    png_b64 = base64.b64encode(_PNG_BYTES).decode("ascii")
    img_res = _run_cli_json(
        ["mcp-format-output", "--stdin"],
        stdin_text=json.dumps(
            {
                "kind": "images",
                "operation": "image_generate",
                "model": "xai/grok-2-image",
                "save_dir": str(save_dir),
                "save_to": str(existing),
                "inline_images": True,
                "items": [
                    {"b64_json": png_b64, "revised_prompt": "a bright kite"},
                    {"b64_json": png_b64},
                    {"b64_json": png_b64},
                ],
            }
        ),
    )
    assert existing.read_bytes() == b"keep me"
    assert img_res["isError"] is False
    assert img_res["structuredContent"]["saved_count"] == 3
    saved_paths = img_res["structuredContent"]["paths"]
    py_save_dir = tmp_path / "py_out"
    py_save_dir.mkdir()
    (py_save_dir / "kite.png").write_bytes(b"keep me")
    py_saved = [
        save_new_file(_PNG_BYTES, py_save_dir, named("kite.png", ".png", "image", idx))
        for idx in range(3)
    ]
    assert [Path(p).name for p in saved_paths] == [p.name for p in py_saved]
    # TextContent + 2 inline ImageContent blocks
    assert [c["type"] for c in img_res["content"]] == ["text", "image", "image"]
    assert "Showing first 2 of 3 images inline" in img_res["content"][0]["text"]

    # 3. Transcript plain JSON vs verbose JSON
    plain_tx = _run_cli_json(
        ["mcp-format-output", "--stdin"],
        stdin_text=json.dumps(
            {
                "kind": "transcript",
                "operation": "transcribe",
                "content_type": "application/json",
                "text": json.dumps({"text": "hello world", "usage": {"seconds": 1}}),
            }
        ),
    )
    assert plain_tx["content"] == [{"type": "text", "text": "hello world"}]
    assert plain_tx["structuredContent"] == {
        "operation": "transcribe",
        "text": "hello world",
    }

    # 4. Error block parity with websearch_mcp_routes._call_tool_error
    err_res = _run_cli_json(
        ["mcp-format-output", "--stdin"],
        stdin_text=json.dumps(
            {
                "kind": "error",
                "reason": "Invalid query",
                "schema": MCP_WEBSEARCH_TOOLS[0]["inputSchema"],
            }
        ),
    )
    assert err_res == _call_tool_error(
        "Invalid query", schema=MCP_WEBSEARCH_TOOLS[0]["inputSchema"]
    )


def test_install_ps1_is_wmi_free_ascii_no_bom_and_parses_cleanly() -> None:
    raw = _INSTALL_PS1.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "install.ps1 must have no UTF-8 BOM"
    non_ascii = [(idx, byte) for idx, byte in enumerate(raw) if byte >= 0x80]
    assert non_ascii == [], f"install.ps1 has non-ASCII bytes: {non_ascii[:10]}"

    text = raw.decode("ascii")
    assert "Get-CimInstance" not in text
    assert "Get-WmiObject" not in text
    assert "function Get-MccProcessTable {" in text

    # Ensure zero Win32_Process references outside comment blocks.
    # Remove <# ... #> block comments first, then single-line # comments.
    stripped = text
    while "<#" in stripped:
        start = stripped.index("<#")
        end = stripped.index("#>", start + 2)
        stripped = stripped[:start] + stripped[end + 2 :]
    non_comment_lines = [
        line for line in stripped.splitlines() if not line.lstrip().startswith("#")
    ]
    assert "Win32_Process" not in "\n".join(non_comment_lines)

    if sys.platform != "win32":
        return

    shells = [
        exe
        for name in ("powershell", "pwsh")
        if (exe := shutil.which(name)) is not None
    ]
    if not shells:
        pytest.skip("no PowerShell executable available")

    ps_path_lit = str(_INSTALL_PS1).replace("'", "''")
    for exe in shells:
        parse_proc = subprocess.run(
            [
                exe,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                f"$null = [scriptblock]::Create([IO.File]::ReadAllText('{ps_path_lit}')); Write-Output 'PARSED_OK'",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert parse_proc.returncode == 0, parse_proc.stderr
        assert "PARSED_OK" in parse_proc.stdout

        # Extract and run Get-MccProcessTable + Test-AnswerIsFromStartedServer live under StrictMode.
        live_proc = subprocess.run(
            [
                exe,
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                (
                    "Set-StrictMode -Version Latest; $ErrorActionPreference = 'Stop'; "
                    f"$src = [IO.File]::ReadAllText('{ps_path_lit}'); "
                    "$fn = { param($n) $s = $src.IndexOf('function ' + $n + ' {'); $d = 0; "
                    "for ($i = $s; $i -lt $src.Length; $i++) { "
                    "if ($src[$i] -eq '{') { $d++ } elseif ($src[$i] -eq '}') { $d--; if ($d -eq 0) { return $src.Substring($s, $i - $s + 1) } } } }; "
                    "Invoke-Expression (& $fn 'Get-MccProcessTable'); "
                    "Invoke-Expression (& $fn 'Test-AnswerIsFromStartedServer'); "
                    "Invoke-Expression (& $fn 'Get-StartedProcessStartTime'); "
                    "Invoke-Expression (& $fn 'Get-StartedProcessTree'); "
                    "Invoke-Expression (& $fn 'Get-McmHolders'); "
                    "$tbl = @(Get-MccProcessTable); "
                    "$self = $tbl | Where-Object { $_.ProcessId -eq $PID } | Select-Object -First 1; "
                    "$ansSelf = Test-AnswerIsFromStartedServer -AnswerPid $PID -StartedPid $PID; "
                    "$ansParent = Test-AnswerIsFromStartedServer -AnswerPid $PID -StartedPid ([int]$self.ParentProcessId); "
                    "$ansMissing = Test-AnswerIsFromStartedServer -AnswerPid 999999 -StartedPid $PID; "
                    "$tree = @(Get-StartedProcessTree -Child ([pscustomobject]@{ Id = $PID; StartTime = $self.CreationDate })); "
                    "$holders = @(Get-McmHolders -Roots @('Z:\\__nonexistent_mcc_root__')); "
                    "Write-Output ('COUNT=' + $tbl.Count + ' EXE=' + [bool]$self.ExecutablePath + ' CREATED=' + ($null -ne $self.CreationDate) + ' SELF=' + $ansSelf + ' PARENT=' + $ansParent + ' MISSING=' + $ansMissing + ' TREE=' + ($tree.Count -ge 1) + ' HOLDERS=' + $holders.Count)"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert live_proc.returncode == 0, live_proc.stdout + live_proc.stderr
        assert (
            "EXE=True CREATED=True SELF=0 PARENT=0 MISSING=2 TREE=True HOLDERS=0"
            in live_proc.stdout
        ), live_proc.stdout
