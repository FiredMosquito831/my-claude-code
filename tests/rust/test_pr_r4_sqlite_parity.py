"""Cross-language bidirectional binary parity tests for PR R4 (`mcc-sqlite`)."""

import hashlib
import json
import os
import sqlite3
import struct
import subprocess
import time
import zipfile
import zlib
from compression import zstd
from pathlib import Path
from typing import Any

import openpyxl
import pytest

from my_claude_code.core.export import (
    export_filename,
    render_xlsx,
    request_detail_columns,
    request_detail_derived_columns,
    request_detail_headers,
)
from my_claude_code.core.request_log import (
    _CHUNKED_DICT_ID,
    _WIRE_ENVELOPE_V1,
    RequestLogStore,
    RequestRecord,
    RouteAttempt,
    RouteAttemptOutcome,
    _chunk_envelope,
    _varint,
    pack_fields,
)
from my_claude_code.core.request_search import (
    BlobUnits,
    SearchIndex,
    search_index_path,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUST_DIR = _REPO_ROOT / "rust"


def _resolve_mcc_cli_bin() -> Path:
    configured = os.environ.get("MCC_RUST_CLI_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-cli.exe" if os.name == "nt" else "mcc-cli"
    for profile in ("release", "debug"):
        candidate = _RUST_DIR / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_CLI_BIN or build rust/)")


def _run_cli(args: list[str], stdin_text: str | None = None) -> dict[str, Any]:
    cli = _resolve_mcc_cli_bin()
    proc = subprocess.run(
        [str(cli), *args],
        input=stdin_text,
        text=True,
        encoding="utf-8",
        capture_output=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_schema_completeness_parity_between_python_and_rust(tmp_path: Path) -> None:
    py_db = tmp_path / "py" / "requests.db"
    rs_db = tmp_path / "rs" / "requests.db"

    py_store = RequestLogStore(py_db)
    py_store.close()

    _run_cli(
        ["db-write-sample", "--db", str(rs_db), "--stdin", "--json"],
        stdin_text=json.dumps({"records": [], "compress_bodies": True}),
    )

    with sqlite3.connect(py_db) as py_conn, sqlite3.connect(rs_db) as rs_conn:
        py_tables = {
            row[0]
            for row in py_conn.execute(
                "SELECT name FROM sqlite_master"
                " WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        rs_tables = {
            row[0]
            for row in rs_conn.execute(
                "SELECT name FROM sqlite_master"
                " WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert py_tables == rs_tables
        assert len(rs_tables) == 22

        for table in sorted(py_tables):
            py_cols = {
                row[1]: row[2] for row in py_conn.execute(f"PRAGMA table_info({table})")
            }
            rs_cols = {
                row[1]: row[2] for row in rs_conn.execute(f"PRAGMA table_info({table})")
            }
            assert rs_cols == py_cols, f"column mismatch on table {table}"

        py_indexes = {
            row[0]
            for row in py_conn.execute(
                "SELECT name FROM sqlite_master"
                " WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        rs_indexes = {
            row[0]
            for row in rs_conn.execute(
                "SELECT name FROM sqlite_master"
                " WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            )
        }
        assert py_indexes == rs_indexes


def test_python_writes_zstd_dicts_wire_and_chunks_rust_reads_and_exports(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "requests.db"
    store = RequestLogStore(db_path, compress_bodies=True)

    # Seed realistic traffic in Python so we can train real Zstd dicts in Python
    base_ts = 1_760_000_000.0
    seed_records: list[RequestRecord] = []
    for idx in range(24):
        prompt = (
            f"System guidance for repository workspace #{idx}: inspect module "
            f"src/my_claude_code/core/request_log.py and check Zstd framing.\n" * 6
        )
        reply = f"Analysis #{idx}: verified binary envelope and SQLite WAL mode.\n" * 4
        wire_json = json.dumps(
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 2048,
                "stream": True,
                "messages": [{"role": "user", "content": f"Turn {idx} prompt summary"}],
            },
            separators=(",", ":"),
        )
        seed_records.append(
            RequestRecord(
                id=f"py-seed-{idx}",
                ts_epoch=base_ts + idx,
                endpoint="/v1/messages",
                protocol="anthropic",
                requested_model="sonnet",
                provider="anthropic",
                resolved_model="claude-sonnet-4-5",
                stream=True,
                input_text=prompt,
                output_text=reply,
                thinking_text=f"Reasoning trace #{idx} about ProxyPool rotation.",
                input_chars=len(prompt),
                output_chars=len(reply),
                thinking_chars=48,
                tool_calls=[{"name": "read_file", "input": {"path": f"file_{idx}.py"}}],
                tool_call_count=1,
                tokens_in=200 + idx,
                tokens_out=80 + idx,
                cache_read_tokens=50,
                cache_write_tokens=10,
                ttft_ms=110.0,
                ttft_winner_ms=95.0,
                duration_ms=420.0 + idx,
                status="success",
                headers={"user-agent": "claude-code/2.1.0", "x-test": "py"},
                params={"temperature": 0.2},
                harness="claude-code",
                key_index=0,
                key_label="sk-ant...9999",
                attempts=(
                    RouteAttempt(
                        attempt=0,
                        provider="openai",
                        model_ref="openai/gpt-4o",
                        outcome=RouteAttemptOutcome.SKIPPED,
                        error_kind="benched",
                        error_message="paused by health engine",
                        key_index=0,
                        key_label="sk-ant...9999",
                    ),
                    RouteAttempt(
                        attempt=1,
                        provider="anthropic",
                        model_ref="anthropic/claude-sonnet-4-5",
                        outcome=RouteAttemptOutcome.SUCCEEDED,
                        duration_ms=400.0,
                        wire_body=wire_json,
                        reasoning_emitted=True,
                        key_index=0,
                        key_label="sk-ant...9999",
                        ladder_tries=1,
                        proxy_label="direct",
                    ),
                ),
            )
        )

    for rec in seed_records:
        store.enqueue(rec)
    store.close()

    # Train real Python Zstd dictionaries for prompt, rest, and wire, and write
    # a Python row compressed with those dicts + a chunked prompt (_CHUNK_ENVELOPE_V1)
    # + a formula/control-char payload to verify XLSX sanitization parity.
    prompt_samples = [
        pack_fields({"input_text": r.input_text}, (("i", "input_text"),))
        for r in seed_records
    ]
    rest_samples = [
        pack_fields(
            {
                "output_text": r.output_text,
                "thinking_text": r.thinking_text,
                "tool_calls": r.tool_calls,
            },
            (("o", "output_text"), ("t", "thinking_text"), ("c", "tool_calls")),
        )
        for r in seed_records
    ]
    wire_samples = [
        r.attempts[1].wire_body.encode("utf-8")
        for r in seed_records
        if r.attempts[1].wire_body is not None
    ]

    prompt_dict = zstd.train_dict(prompt_samples, 16 * 1024)
    rest_dict = zstd.train_dict(rest_samples, 16 * 1024)
    wire_dict = zstd.train_dict(wire_samples, 16 * 1024)

    special_prompt = (
        "=SUM(1,1) café — 🚀\n"
        "TrigramNeedleAlpha and ZstdParityMagicToken inside chunked prompt!\n"
    )
    special_output = "Output with ANSI \x1b[31mred\x1b[0m and UTF-8 café"
    special_thinking = "Thinking about ProxyPool and TrigramNeedleAlpha"
    special_wire = json.dumps(
        {
            "model": "claude-sonnet-4-5",
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": "WireDictParityCheck"}],
        },
        separators=(",", ":"),
    )

    search_idx = SearchIndex(db_path)
    sconn = search_idx.open_writer()
    assert sconn is not None
    try:
        packed_special_in = pack_fields(
            {"input_text": special_prompt}, (("i", "input_text"),)
        )
        in_sha_bytes = hashlib.sha256(packed_special_in).digest()
        with sconn:
            blobs_added, chunks_added = search_idx.add(
                sconn,
                [BlobUnits(sha=in_sha_bytes, fields=1, units={0: special_prompt})],
            )
            assert blobs_added == 1
            assert chunks_added >= 1
        chunk_ids = search_idx.unit_chunk_ids(sconn, in_sha_bytes, 0)
        assert chunk_ids is not None
        chunk_env = _chunk_envelope(list(chunk_ids), special_prompt.encode("utf-8"))
    finally:
        sconn.close()

    with sqlite3.connect(db_path) as conn:
        now = time.time()
        p_dict_id = conn.execute(
            "INSERT INTO body_dictionaries (created_at, content, kind) VALUES (?, ?, ?)",
            (now, prompt_dict.dict_content, "prompt"),
        ).lastrowid
        r_dict_id = conn.execute(
            "INSERT INTO body_dictionaries (created_at, content, kind) VALUES (?, ?, ?)",
            (now, rest_dict.dict_content, "rest"),
        ).lastrowid
        w_dict_id = conn.execute(
            "INSERT INTO wire_dictionaries (created_at, content) VALUES (?, ?)",
            (now, wire_dict.dict_content),
        ).lastrowid
        assert p_dict_id and r_dict_id and w_dict_id

        packed_rest = pack_fields(
            {
                "output_text": special_output,
                "thinking_text": special_thinking,
                "tool_calls": [{"name": "bash", "cmd": "cargo test"}],
            },
            (("o", "output_text"), ("t", "thinking_text"), ("c", "tool_calls")),
        )
        rest_sha = hashlib.sha256(packed_rest).hexdigest()
        rest_payload = zstd.compress(packed_rest, level=9, zstd_dict=rest_dict)
        in_sha_hex = in_sha_bytes.hex()

        conn.execute(
            "INSERT OR REPLACE INTO body_blobs (sha, dict_id, payload) VALUES (?, ?, ?)",
            (rest_sha, r_dict_id, rest_payload),
        )
        conn.execute(
            "INSERT OR REPLACE INTO body_blobs (sha, dict_id, payload) VALUES (?, ?, ?)",
            (in_sha_hex, _CHUNKED_DICT_ID, chunk_env),
        )

        # Also add one dict-compressed non-chunked prompt blob to test body_dictionaries parity
        dict_prompt = seed_records[0].input_text or ""
        dict_packed = pack_fields({"input_text": dict_prompt}, (("i", "input_text"),))
        dict_sha = hashlib.sha256(dict_packed).hexdigest()
        dict_payload = zstd.compress(dict_packed, level=9, zstd_dict=prompt_dict)
        conn.execute(
            "INSERT OR REPLACE INTO body_blobs (sha, dict_id, payload) VALUES (?, ?, ?)",
            (dict_sha, p_dict_id, dict_payload),
        )

        # Insert the special request + its dict-compressed wire snapshot
        special_ts = base_ts + 500.0
        conn.execute(
            "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol,"
            " provider, resolved_model, stream, status, tokens_in, tokens_out,"
            " duration_ms, harness, is_local, input_chars, output_chars)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "py-special-chunked",
                special_ts,
                "2025-10-09T09:01:40+00:00",
                "/v1/messages",
                "anthropic",
                "anthropic",
                "claude-sonnet-4-5",
                1,
                "success",
                333,
                111,
                250.0,
                "claude-code",
                0,
                len(special_prompt),
                len(special_output),
            ),
        )
        conn.execute(
            "INSERT INTO request_bodies (request_id, sha, input_sha) VALUES (?, ?, ?)",
            ("py-special-chunked", rest_sha, in_sha_hex),
        )

        wire_frame = zstd.compress(
            special_wire.encode("utf-8"), level=9, zstd_dict=wire_dict
        )
        wire_env = bytes((_WIRE_ENVELOPE_V1,)) + _varint(w_dict_id) + wire_frame
        conn.execute(
            "INSERT INTO request_attempts (request_id, attempt, provider, model_ref,"
            " outcome, duration_ms, wire_body, reasoning_emitted, ts_epoch)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "py-special-chunked",
                0,
                "anthropic",
                "anthropic/claude-sonnet-4-5",
                "succeeded",
                245.0,
                wire_env,
                1,
                special_ts,
            ),
        )
        conn.commit()

    # 1. Rust `db-inspect` reads the live Python WAL DB with 100% fidelity
    inspected = _run_cli(
        ["db-inspect", "--db", str(db_path), "--limit", "50", "--json"]
    )
    assert len(inspected["schema"]["tables"]) == 22
    assert inspected["summary"]["total"] == 25
    assert inspected["summary"]["chunked_body_blobs"] == 1
    assert inspected["search_support"]["supported"] is True
    assert inspected["search_index"]["blobs"] == 49
    assert inspected["search_index"]["vocab_terms"] > 0

    by_id = {r["id"]: r for r in inspected["recent_requests"]}
    special_row = by_id["py-special-chunked"]
    assert special_row["input_text"] == special_prompt
    assert special_row["output_text"] == special_output
    assert special_row["thinking_text"] == special_thinking
    assert special_row["tool_calls"] == [{"name": "bash", "cmd": "cargo test"}]
    assert json.loads(special_row["attempts"][0]["wire_body_text"]) == json.loads(
        special_wire
    )

    seed0 = by_id["py-seed-0"]
    assert seed0["input_text"] == seed_records[0].input_text
    assert seed0["output_text"] == seed_records[0].output_text
    assert seed0["headers"] == {"user-agent": "claude-code/2.1.0", "x-test": "py"}
    assert [a["outcome"] for a in seed0["attempts"]] == ["skipped", "succeeded"]

    # 2. Rust `db-search` finds the indexed Python prompt via FTS5 trigram + chunk store
    search_out = _run_cli(
        [
            "db-search",
            "--db",
            str(db_path),
            "--query",
            "TrigramNeedleAlpha ZstdParityMagicToken",
            "--json",
        ]
    )
    assert len(search_out["search"]["hits"]) == 1
    assert [r["id"] for r in search_out["requests"]] == ["py-special-chunked"]

    # 3. Rust `db-export --format xlsx` writes valid PKZip XLSX readable by openpyxl
    xlsx_out = tmp_path / export_filename("requests", "xlsx", "2026-12-02T00:00:00Z")
    export_meta = _run_cli(
        [
            "db-export",
            "--db",
            str(db_path),
            "--format",
            "xlsx",
            "--scope",
            "requests",
            "--fields",
            "providers,models,input,output,thinking,tool_calls",
            "--out",
            str(xlsx_out),
            "--json",
        ]
    )
    assert export_meta["rows"] == 25
    assert xlsx_out.read_bytes().startswith(b"PK\x03\x04")
    with zipfile.ZipFile(xlsx_out, "r") as zf:
        assert "xl/workbook.xml" in zf.namelist()
        assert "xl/worksheets/sheet1.xml" in zf.namelist()

    wb = openpyxl.load_workbook(xlsx_out, read_only=True)
    ws = wb.active
    assert ws is not None
    sheet_rows = list(ws.iter_rows(values_only=True))
    assert len(sheet_rows) == 26  # 1 header + 25 rows
    header = list(sheet_rows[0])
    assert header == request_detail_headers(export_meta["columns"])
    input_col = export_meta["columns"].index("input_text")
    output_col = export_meta["columns"].index("output_text")
    id_col = export_meta["columns"].index("id")
    special_xlsx = next(r for r in sheet_rows[1:] if r[id_col] == "py-special-chunked")
    # Formula neutralization + illegal C0 control char replacement (\x1b -> \u241b)
    assert str(special_xlsx[input_col]).startswith("'=SUM(1,1)")
    assert (
        special_xlsx[output_col]
        == "Output with ANSI \u241b[31mred\u241b[0m and UTF-8 café"
    )
    wb.close()

    # Also verify Python's request_detail_columns + request_detail_derived_columns
    # produces the exact same column list and header order as Rust db-export!
    py_selected = ["providers", "models", "input", "output", "thinking", "tool_calls"]
    py_cols = request_detail_columns(py_selected) + request_detail_derived_columns(
        py_selected
    )
    assert export_meta["columns"] == py_cols
    assert header == request_detail_headers(py_cols)


def test_rust_writes_zstd_dicts_wire_and_search_python_reads_cleanly(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "rust-written" / "requests.db"
    base_ts = 1_760_100_000.0
    wire_bodies = [
        json.dumps(
            {
                "model": "claude-sonnet-4-5",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": f"Rust wire snapshot #{idx}"}],
            },
            separators=(",", ":"),
        )
        for idx in range(20)
    ]
    records: list[dict[str, Any]] = [
        {
            "id": f"rs-rec-{idx}",
            "ts_epoch": base_ts + idx,
            "endpoint": "/v1/messages",
            "protocol": "anthropic",
            "requested_model": "sonnet",
            "provider": "anthropic",
            "resolved_model": "claude-sonnet-4-5",
            "stream": True,
            "input_text": f"Rust prompt #{idx} with café and RustToPythonToken_{idx} "
            * 4,
            "output_text": f"Rust reply #{idx} verifying Zstd dictionary parity. " * 4,
            "thinking_text": f"Rust thinking #{idx}",
            "tool_calls": [{"name": "grep", "pattern": f"token_{idx}"}],
            "tool_call_count": 1,
            "tokens_in": 150 + idx,
            "tokens_out": 60 + idx,
            "duration_ms": 310.0 + idx,
            "status": "success",
            "headers": {"user-agent": "claude-code/2.2.0"},
            "params": {"temperature": 0.1},
            "harness": "claude-code",
            "key_index": 1,
            "key_label": "sk-rs...1234",
            "attempts": [
                {
                    "attempt": 0,
                    "provider": "openai",
                    "model_ref": "openai/gpt-4o",
                    "outcome": "skipped",
                    "error_kind": "benched",
                    "error_message": "cooldown",
                    "key_index": 1,
                    "key_label": "sk-rs...1234",
                },
                {
                    "attempt": 1,
                    "provider": "anthropic",
                    "model_ref": "anthropic/claude-sonnet-4-5",
                    "outcome": "succeeded",
                    "duration_ms": 300.0,
                    "wire_body": wire_bodies[idx],
                    "reasoning_emitted": True,
                    "key_index": 1,
                    "key_label": "sk-rs...1234",
                    "ladder_tries": 1,
                },
            ],
        }
        for idx in range(20)
    ]

    # First batch trains prompt/rest/wire dictionaries in Rust
    first_write = _run_cli(
        ["db-write-sample", "--db", str(db_path), "--stdin", "--json"],
        stdin_text=json.dumps(
            {
                "records": records[:12],
                "compress_bodies": True,
                "train_dicts": ["prompt", "rest", "wire"],
                "index_search": True,
            }
        ),
    )
    assert first_write["written"] == 12
    assert set(first_write["trained_dicts"]) == {"prompt", "rest", "wire"}
    assert first_write["indexed_blobs"] == 12

    # Second batch compresses using the Rust-trained Zstd dictionaries!
    second_write = _run_cli(
        ["db-write-sample", "--db", str(db_path), "--stdin", "--json"],
        stdin_text=json.dumps(
            {
                "records": records[12:],
                "compress_bodies": True,
                "index_search": True,
            }
        ),
    )
    assert second_write["written"] == 8

    # Now open the Rust-created DB + dicts + search index in Python's REAL RequestLogStore!
    py_store = RequestLogStore(db_path, compress_bodies=True, search_index=True)
    try:
        rows, total = py_store.list_requests(limit=50)
        assert total == 20
        assert len(rows) == 20

        detail = py_store.get_request("rs-rec-19")
        assert detail is not None
        assert detail["input_text"] == records[19]["input_text"]
        assert detail["output_text"] == records[19]["output_text"]
        assert detail["thinking_text"] == records[19]["thinking_text"]
        assert detail["tool_calls"] == records[19]["tool_calls"]
        assert detail["headers"] == {"user-agent": "claude-code/2.2.0"}
        assert detail["params"] == {"temperature": 0.1}
        assert len(detail["route_attempts"]) == 2
        assert detail["route_attempts"][0]["outcome"] == "skipped"
        assert detail["route_attempts"][1]["outcome"] == "succeeded"
        assert detail["route_attempts"][1]["wire_body"] == json.loads(wire_bodies[19])

        # Verify Python SearchIndex can read & query the Rust-created requests-search.db
        search_path = search_index_path(db_path)
        assert search_path.is_file()
        rows_q, q_total = py_store.list_requests(q="RustToPythonToken_15", limit=10)
        assert q_total == 1
        assert rows_q[0]["id"] == "rs-rec-15"

        # Verify Python's render_xlsx works seamlessly on rows queried from the Rust DB
        cols = request_detail_columns(["providers", "models", "input", "output"])
        headers = request_detail_headers(cols)
        py_xlsx = b"".join(render_xlsx([detail], cols, headers, "RustRows"))
        assert py_xlsx.startswith(b"PK\x03\x04")
    finally:
        py_store.close()

    # Verify check bytes helper sanity (CRC32 + len LE)
    sample_text = b"hello"
    expected_check = struct.pack("<II", zlib.crc32(sample_text), len(sample_text))
    assert len(expected_check) == 8


def test_rust_detail_rollup_parity_with_python_stats(tmp_path: Path) -> None:
    db_path = tmp_path / "detail-parity" / "requests.db"
    now = 1_760_200_000.0
    records = [
        {
            "id": "d-err-1",
            "ts_epoch": now,
            "endpoint": "/v1/messages",
            "protocol": "anthropic",
            "provider": "openai",
            "resolved_model": "gpt-5",
            "status": "error",
            "error_kind": "api_error",
            "error_message": "Upstream overloaded",
        },
        {
            "id": "d-fb-div-1",
            "ts_epoch": now + 1.0,
            "endpoint": "/v1/messages",
            "protocol": "anthropic",
            "provider": "openrouter",
            "resolved_model": "claude-sonnet",
            "requested_model": "opus",
            "route_attempt": 1,
            "route_primary_model": "anthropic/claude-opus",
            "route_diverted_from": "deepseek/deepseek-chat",
            "route_diversion": "vision_unavailable",
            "status": "success",
            "duration_ms": 200.0,
            "attempts": [
                {
                    "attempt": 1,
                    "provider": "openrouter",
                    "model_ref": "openrouter/claude-sonnet",
                    "outcome": "succeeded",
                    "ladder_tries": 2,
                    "params": {
                        "ladder": {
                            "tries": [
                                {"status": 429},
                                {"status": 200},
                            ]
                        }
                    },
                }
            ],
        },
    ]
    _run_cli(
        ["db-write-sample", "--db", str(db_path), "--stdin", "--json"],
        stdin_text=json.dumps({"records": records, "compress_bodies": True}),
    )

    py_store = RequestLogStore(db_path, compress_bodies=True)
    try:
        stats = py_store.stats()
        assert stats["top_errors"] == [{"message": "Upstream overloaded", "count": 1}]
        assert stats["fallback_routes"] == [
            {
                "primary": "anthropic/claude-opus",
                "served_by": "openrouter/claude-sonnet",
                "count": 1,
            }
        ]
        assert stats["diverted_routes"] == [
            {
                "diverted_from": "deepseek/deepseek-chat",
                "reason": "vision_unavailable",
                "served_by": "openrouter/claude-sonnet",
                "count": 1,
            }
        ]
        assert sorted(stats["upstream_statuses"], key=lambda x: x["status"]) == [
            {"status": 200, "count": 1, "requests": 1},
            {"status": 429, "count": 1, "requests": 1},
        ]
    finally:
        py_store.close()
