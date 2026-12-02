"""Stdlib-only helper for ``scripts/rust_test_env.ps1``.

Handles safe config cloning from a live source directory (including SQLite
``Connection.backup()`` for WAL-mode databases) and isolated ``.env`` rewriting.
Never mutates the source directory.
"""

import argparse
import fnmatch
import json
import os
import shutil
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import TypedDict

DEFAULT_ISOLATED_PORT = 8083
DEFAULT_PROXY_RUNNER_PORTS = "42000-42999"
DEFAULT_REMOTE_PORT_OFFSET = 100

SKIP_FILE_PATTERNS: tuple[str, ...] = (
    "*.pid",
    "*.lock",
    "*.sock",
    "*.socket",
    "*-wal",
    "*-shm",
    "*-journal",
    "*.tmp",
    "*.part",
)
SKIP_DIR_NAMES: frozenset[str] = frozenset({"__pycache__", ".venv", "desktop-profile"})
SQLITE_EXTENSIONS: frozenset[str] = frozenset({".db", ".sqlite", ".sqlite3"})


class SyncReport(TypedDict):
    """Structured summary produced by :func:`sync_config_dir`."""

    source_dir: str
    dest_dir: str
    port: int
    proxy_runner_ports: str
    copied_files: int
    backed_up_dbs: list[str]
    skipped_files: list[str]
    env_path: str


def _strip_quotes(raw: str) -> str:
    stripped = raw.strip()
    if len(stripped) >= 2 and (
        (stripped[0] == '"' and stripped[-1] == '"')
        or (stripped[0] == "'" and stripped[-1] == "'")
    ):
        return stripped[1:-1]
    return stripped


def offset_remote_port(
    raw: str, offset: int = DEFAULT_REMOTE_PORT_OFFSET
) -> str | None:
    """Shift a non-empty numeric ``REMOTE_PORT`` by ``offset``."""
    unquoted = _strip_quotes(raw)
    if not unquoted:
        return None
    port = int(unquoted)
    if port < 1 or port > 65535:
        raise ValueError(f"REMOTE_PORT out of range 1..65535: {port}")
    shifted = port + offset
    if shifted > 65535:
        raise ValueError(f"Offset REMOTE_PORT exceeds 65535: {shifted}")
    return str(shifted)


def rewrite_dotenv_text(
    text: str,
    *,
    port: int = DEFAULT_ISOLATED_PORT,
    proxy_runner_ports: str = DEFAULT_PROXY_RUNNER_PORTS,
    remote_port_offset: int = DEFAULT_REMOTE_PORT_OFFSET,
) -> str:
    """Rewrite isolation settings inside a ``.env`` string while preserving all else."""
    if port < 1 or port > 65535:
        raise ValueError(f"Port out of range 1..65535: {port}")

    line_ending = "\r\n" if "\r\n" in text else "\n"
    raw_lines = text.splitlines()
    out_lines: list[str] = []
    seen: set[str] = set()

    for line in raw_lines:
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            out_lines.append(line)
            continue

        key_part, val_part = line.split("=", 1)
        key = key_part.strip()
        if key == "PORT":
            seen.add("PORT")
            out_lines.append(f"PORT={port}")
        elif key == "PROXY_RUNNER_PORTS":
            seen.add("PROXY_RUNNER_PORTS")
            out_lines.append(f"PROXY_RUNNER_PORTS={proxy_runner_ports}")
        elif key == "REMOTE_PORT":
            seen.add("REMOTE_PORT")
            shifted = offset_remote_port(val_part, remote_port_offset)
            if shifted is not None:
                out_lines.append(f"REMOTE_PORT={shifted}")
            else:
                out_lines.append(line)
        elif key == "MCC_OAUTH_SHARED_WRITE_BACK":
            seen.add("MCC_OAUTH_SHARED_WRITE_BACK")
            out_lines.append("MCC_OAUTH_SHARED_WRITE_BACK=0")
        elif key == "ANTHROPIC_OAUTH_WRITE_BACK":
            seen.add("ANTHROPIC_OAUTH_WRITE_BACK")
            out_lines.append("ANTHROPIC_OAUTH_WRITE_BACK=0")
        elif key == "CHATGPT_OAUTH_WRITE_BACK":
            seen.add("CHATGPT_OAUTH_WRITE_BACK")
            out_lines.append("CHATGPT_OAUTH_WRITE_BACK=0")
        else:
            out_lines.append(line)

    required_tail = [
        ("PORT", f"PORT={port}"),
        ("PROXY_RUNNER_PORTS", f"PROXY_RUNNER_PORTS={proxy_runner_ports}"),
        ("MCC_OAUTH_SHARED_WRITE_BACK", "MCC_OAUTH_SHARED_WRITE_BACK=0"),
        ("ANTHROPIC_OAUTH_WRITE_BACK", "ANTHROPIC_OAUTH_WRITE_BACK=0"),
        ("CHATGPT_OAUTH_WRITE_BACK", "CHATGPT_OAUTH_WRITE_BACK=0"),
    ]
    for key, assignment in required_tail:
        if key not in seen:
            out_lines.append(assignment)

    return line_ending.join(out_lines) + line_ending


def should_skip_file(name: str) -> bool:
    """Return True for runtime lock, PID, socket, WAL, and temp files."""
    lowered = name.lower()
    return any(fnmatch.fnmatch(lowered, pattern) for pattern in SKIP_FILE_PATTERNS)


def backup_sqlite_database(source_db: Path, dest_db: Path) -> None:
    """Clone ``source_db`` safely using ``sqlite3.Connection.backup()``."""
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm", "-journal"):
        stale = Path(f"{dest_db}{suffix}")
        if stale.exists():
            stale.unlink()

    src_uri = f"{source_db.resolve().as_uri()}?mode=ro"
    with (
        closing(sqlite3.connect(src_uri, uri=True, timeout=30.0)) as src_conn,
        closing(sqlite3.connect(dest_db, timeout=30.0)) as dst_conn,
    ):
        src_conn.backup(dst_conn)
        dst_conn.commit()


def sync_config_dir(
    source_dir: Path,
    dest_dir: Path,
    *,
    port: int = DEFAULT_ISOLATED_PORT,
    proxy_runner_ports: str = DEFAULT_PROXY_RUNNER_PORTS,
    remote_port_offset: int = DEFAULT_REMOTE_PORT_OFFSET,
) -> SyncReport:
    """Clone ``source_dir`` into ``dest_dir`` and rewrite ``dest_dir/.env``."""
    resolved_source = source_dir.resolve()
    resolved_dest = dest_dir.resolve()
    if not resolved_source.is_dir():
        raise FileNotFoundError(
            f"Source config directory does not exist: {resolved_source}"
        )
    if resolved_source == resolved_dest or resolved_dest.is_relative_to(
        resolved_source
    ):
        raise ValueError(
            f"Destination {resolved_dest} must not overlap source {resolved_source}"
        )

    resolved_dest.mkdir(parents=True, exist_ok=True)
    copied_files = 0
    backed_up_dbs: list[str] = []
    skipped_files: list[str] = []

    for root, dirnames, filenames in os.walk(resolved_source):
        root_path = Path(root)
        rel_root = root_path.relative_to(resolved_source)
        in_logs_dir = bool(rel_root.parts) and rel_root.parts[0].lower() == "logs"
        if in_logs_dir:
            # Only primary request/search/analytics SQLite DBs in logs/ are
            # cloned; rotated text logs and nested dirs stay isolated per env.
            dirnames[:] = []
        else:
            dirnames[:] = [
                name for name in sorted(dirnames) if name.lower() not in SKIP_DIR_NAMES
            ]
        target_root = resolved_dest / rel_root
        target_root.mkdir(parents=True, exist_ok=True)

        for filename in sorted(filenames):
            src_file = root_path / filename
            rel_file = filename if rel_root == Path(".") else str(rel_root / filename)
            if should_skip_file(filename):
                skipped_files.append(rel_file)
                continue
            if in_logs_dir and (
                src_file.suffix.lower() not in SQLITE_EXTENSIONS
                or " - copy" in filename.lower()
            ):
                skipped_files.append(rel_file)
                continue

            if rel_root == Path(".") and filename == ".env":
                continue

            dst_file = target_root / filename
            if src_file.suffix.lower() in SQLITE_EXTENSIONS:
                backup_sqlite_database(src_file, dst_file)
                backed_up_dbs.append(rel_file)
            else:
                shutil.copy2(src_file, dst_file)
                copied_files += 1

    src_env = resolved_source / ".env"
    dst_env = resolved_dest / ".env"
    env_text = src_env.read_text(encoding="utf-8") if src_env.is_file() else ""
    rewritten_env = rewrite_dotenv_text(
        env_text,
        port=port,
        proxy_runner_ports=proxy_runner_ports,
        remote_port_offset=remote_port_offset,
    )
    dst_env.write_text(rewritten_env, encoding="utf-8", newline="")

    return {
        "source_dir": str(resolved_source),
        "dest_dir": str(resolved_dest),
        "port": port,
        "proxy_runner_ports": proxy_runner_ports,
        "copied_files": copied_files,
        "backed_up_dbs": backed_up_dbs,
        "skipped_files": skipped_files,
        "env_path": str(dst_env),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safe config-dir sync and .env isolation helper."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    sync_parser = subparsers.add_parser("sync", help="Clone source config dir.")
    sync_parser.add_argument("--source", type=Path, required=True)
    sync_parser.add_argument("--dest", type=Path, required=True)
    sync_parser.add_argument("--port", type=int, default=DEFAULT_ISOLATED_PORT)
    sync_parser.add_argument(
        "--proxy-runner-ports", type=str, default=DEFAULT_PROXY_RUNNER_PORTS
    )
    sync_parser.add_argument(
        "--remote-port-offset", type=int, default=DEFAULT_REMOTE_PORT_OFFSET
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "sync":
        report = sync_config_dir(
            args.source,
            args.dest,
            port=args.port,
            proxy_runner_ports=args.proxy_runner_ports,
            remote_port_offset=args.remote_port_offset,
        )
        print(json.dumps(report, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
