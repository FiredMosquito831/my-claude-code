"""`_mmap_size` stops stat'ing a database whose size has reached the cap (R19).

A connection used to stat the request log on every ``_connect()`` to size
``PRAGMA mmap_size``. Once the file is large enough that the answer is the
1 GiB cap, growth cannot change it, so the cap is remembered for the store's
lifetime. A smaller file still uses a fresh stat, keeping its value exact as
it grows, and a changed cap constant is never served from the old cache.
"""

from pathlib import Path

from my_claude_code.core import request_log as request_log_module
from my_claude_code.core.request_log import RequestLogStore


def test_mmap_size_tracks_growth_below_the_cap_then_caches_the_cap(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(request_log_module, "_MMAP_MAX_BYTES", 1_000_000)
    path = tmp_path / "requests.db"
    path.write_bytes(b"x" * 1000)
    store = RequestLogStore.__new__(RequestLogStore)
    store._db_path = path

    assert store._mmap_size() == 1250
    path.write_bytes(b"x" * 2000)
    assert store._mmap_size() == 2500

    path.write_bytes(b"x" * 800_000)
    assert store._mmap_size() == 1_000_000

    calls = 0
    real_stat = Path.stat

    def counting_stat(self, *args, **kwargs):
        nonlocal calls
        if self == path:
            calls += 1
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", counting_stat)
    assert store._mmap_size() == 1_000_000
    assert calls == 0


def test_a_capped_store_connects_without_statting_the_file(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(request_log_module, "_MMAP_MAX_BYTES", 4096)
    store = RequestLogStore(tmp_path / "requests.db", max_rows=10)
    try:
        store.close()
        assert store._mmap_size() == 4096

        path = store.db_path
        real_stat = Path.stat

        def refusing_stat(self, *args, **kwargs):
            if self == path:
                raise AssertionError("a capped store must not stat its database again")
            return real_stat(self, *args, **kwargs)

        monkeypatch.setattr(Path, "stat", refusing_stat)
        conn = store._connect()
        try:
            mapped = int(conn.execute("PRAGMA mmap_size").fetchone()[0])
        finally:
            conn.close()
        assert mapped in (0, 4096)
    finally:
        store.close()
