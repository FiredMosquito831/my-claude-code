"""RequestLogStore connections keep temp B-trees in memory (PR-IO-1)."""

from pathlib import Path

from my_claude_code.core.request_log import RequestLogStore


def test_request_log_connections_use_memory_temp_store(tmp_path: Path) -> None:
    store = RequestLogStore(tmp_path / "requests.db", max_rows=100)
    try:
        with store._connection() as conn:
            assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2
        with store._read_snapshot() as conn:
            assert conn.execute("PRAGMA temp_store").fetchone()[0] == 2
    finally:
        store.close()
