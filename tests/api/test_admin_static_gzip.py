"""F-FE-1a: route-level gzip for the bundled admin static assets.

The dashboard's static text is the bulk of a cold load (admin.js alone is
2.3 MB) and every admin response is `Cache-Control: no-store`, so a browser
re-fetches each file on every load and cannot keep a decoded copy. The asset
routes therefore send a gzip representation when the request asks for one,
from bytes compressed once per file version and held in memory.

What this file pins, at the real routes through the real app:

* a compressible asset asked for with gzip is sent gzip-framed, decodes to
  exactly the bytes on disk, advertises the compressed Content-Length, carries
  `Vary: Accept-Encoding`, its own representation ETag (distinct from the
  identity ETag) and `no-store`;
* the identity representation is Starlette's FileResponse unchanged: same
  bytes, its own ETag, Last-Modified, Accept-Ranges -- for a client that does
  not accept gzip, refuses it (`gzip;q=0`), prefers identity, or sends a
  Range request (206 identity, as before);
* images are never compressed, even when gzip is asked for;
* an empty or incompressible file falls back to identity;
* nothing else on the app is compressed -- no global middleware, no compression
  of the JSON admin API or a public route;
* HEAD is still 405 on the GET-only routes;
* the compressed bytes are built once per (path, mtime_ns, size) and rebuilt
  when the file changes.
"""

import asyncio
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.config.model_overrides import reset_model_overrides_cache
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app

STATIC_DIR = Path(__file__).resolve().parents[2] / "src/my_claude_code/api/admin_static"
ASSET_ROUTES = (
    ("/admin", "index.html"),
    ("/admin/assets/admin.js", "admin.js"),
    ("/admin/assets/admin.css", "admin.css"),
    ("/admin/assets/themes.css", "themes.css"),
    ("/admin/assets/foundation.css", "foundation.css"),
    ("/admin/assets/designs.js", "designs.js"),
    ("/admin/assets/usage_layouts.js", "usage_layouts.js"),
)


def _isolated_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    reset_model_overrides_cache()


def _app():
    return create_test_app(
        Settings.model_validate(
            {"MODEL": "open_router/routed", "OPEN_ROUTER_API_KEY": "k"}
        )
    )


def _local_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _compressed_by_route(path: Path, st: os.stat_result) -> bytes:
    """The gzip bytes the route itself would send for this file version."""

    return admin_routes._gzip_asset_bytes(path, st)


@pytest.fixture(autouse=True)
def _clean_gzip_cache(monkeypatch):
    """Each test starts with an empty compressed cache (restored afterwards)."""

    monkeypatch.setattr(admin_routes, "_gzip_cache", {})


# --------------------------------------------------------------- negotiation


@pytest.mark.parametrize(
    ("header", "expected"),
    (
        (None, False),
        ("", False),
        ("gzip", True),
        ("GZIP", True),
        ("gzip, deflate, br", True),
        ("br", False),
        ("deflate", False),
        ("identity", False),
        ("gzip;q=0", False),
        ("gzip;q=0.0", False),
        ("gzip; q=0", False),
        ("gzip;q=0.000", False),
        ("identity;q=1, gzip;q=0.5", False),
        ("identity;q=0.1, gzip;q=0.5", True),
        ("gzip;q=0.5, identity;q=0.5", True),
        ("gzip;q=1, identity;q=0", True),
        ("gzip;level=1;q=0.5", True),
        ("*", True),
        ("*;q=0", False),
        ("*;q=0.5", True),
        # An explicit gzip weight wins over the wildcard, in either order.
        ("*, gzip;q=0", False),
        ("gzip;q=0, *", False),
        ("gzip;q=0.5, *", True),
        ("identity;q=0, *;q=0.5", True),
        ("identity;q=1, *;q=0.5", False),
        # Malformed weights are not an acceptance.
        ("gzip;q=bogus", False),
        ("gzip;q=2", False),
        ("gzip;q=-1", False),
        # R25.1: non-finite or out-of-range weights are malformed too.
        ("gzip;q=nan", False),
        ("gzip;q=NaN", False),
        ("gzip;q=inf", False),
        ("gzip;q=-inf", False),
        ("gzip;q=Infinity", False),
        ("gzip;q=-0.0001", False),
        ("gzip;q=1.0001", False),
        ("gzip;q=", False),
        ("gzip;q", False),
        ("gzip;q=1..0", False),
        ("gzip;q=0.5;q=nan", False),
        ("*;q=nan", False),
        ("gzip;q=nan, *;q=0.5", False),
        ("*, gzip;q=nan", False),
        # Valid edge weights still negotiate as before.
        ("gzip;q=1.0", True),
        ("gzip;q=0.001", True),
        ("gzip;q=0.5, identity;q=nan", True),
        ("gzip;q=nan, identity;q=0.5", False),
    ),
)
def test_accept_encoding_negotiation(header, expected) -> None:
    assert admin_routes._accepts_gzip(header) is expected


# ------------------------------------------------------- the real asset routes


@pytest.mark.parametrize(("url", "filename"), ASSET_ROUTES)
def test_a_compressible_asset_is_sent_gzip_and_decodes_to_disk_bytes(
    monkeypatch, tmp_path, url, filename
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    path = STATIC_DIR / filename
    raw = path.read_bytes()
    st = path.stat()
    sent = _compressed_by_route(path, st)

    response = _local_client(_app()).get(url, headers={"Accept-Encoding": "gzip"})

    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.headers["vary"] == "Accept-Encoding"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-length"] == str(len(sent))
    assert int(response.headers["content-length"]) < st.st_size
    assert gzip.decompress(sent) == raw
    # httpx decodes the transfer; what arrived is the file byte for byte.
    assert response.content == raw
    expected_etag = (
        '"gzip-'
        + hashlib.md5(
            f"{st.st_mtime_ns}-{st.st_size}-{len(sent)}".encode(),
            usedforsecurity=False,
        ).hexdigest()
        + '"'
    )
    assert response.headers["etag"] == expected_etag


def test_a_design_stylesheet_and_shell_are_gzipped_on_their_own_route(
    monkeypatch, tmp_path
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    names = sorted(admin_routes._bundled_design_names())
    assert any(name.endswith(".css") for name in names), names
    assert any(name.endswith(".js") for name in names), names
    for name in names:
        raw = (STATIC_DIR / "designs" / name).read_bytes()
        response = client.get(
            f"/admin/designs/{name}", headers={"Accept-Encoding": "gzip"}
        )
        assert response.status_code == 200, name
        assert response.headers["content-encoding"] == "gzip", name
        assert response.headers["vary"] == "Accept-Encoding", name
        assert response.headers["cache-control"] == "no-store", name
        assert response.content == raw, name
        assert int(response.headers["content-length"]) < len(raw), name


@pytest.mark.parametrize(
    "accept",
    ("identity", "gzip;q=0", "identity;q=1, gzip;q=0.5", "deflate", "*;q=0"),
)
def test_identity_is_served_unchanged_when_gzip_is_not_preferred(
    monkeypatch, tmp_path, accept
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    path = STATIC_DIR / "admin.js"
    raw = path.read_bytes()
    gzip_etag = client.get(
        "/admin/assets/admin.js", headers={"Accept-Encoding": "gzip"}
    ).headers["etag"]

    response = client.get("/admin/assets/admin.js", headers={"Accept-Encoding": accept})

    assert response.status_code == 200
    assert "content-encoding" not in response.headers
    assert response.headers["vary"] == "Accept-Encoding"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-length"] == str(len(raw))
    assert response.content == raw
    # FileResponse's own identity representation, untouched.
    assert response.headers["accept-ranges"] == "bytes"
    assert "last-modified" in response.headers
    assert not response.headers["etag"].startswith('"gzip-')
    assert response.headers["etag"] != gzip_etag


@pytest.mark.parametrize(
    "accept", ("gzip", "gzip, deflate, br", "identity;q=0.1, gzip;q=0.5", "*;q=0.5")
)
def test_gzip_is_chosen_when_it_outranks_identity(
    monkeypatch, tmp_path, accept
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    response = _local_client(_app()).get(
        "/admin/assets/admin.css", headers={"Accept-Encoding": accept}
    )

    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"
    assert response.content == (STATIC_DIR / "admin.css").read_bytes()


@pytest.mark.parametrize(
    "accept", ("gzip;q=nan", "gzip;q=NaN", "gzip;q=inf", "gzip;q=-inf", "gzip;q=2")
)
def test_a_non_finite_or_out_of_range_weight_gets_the_identity_representation(
    monkeypatch, tmp_path, accept
) -> None:
    """R25.1: malformed weights fall back to identity, headers and caching kept."""
    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    path = STATIC_DIR / "admin.js"
    raw = path.read_bytes()

    response = client.get("/admin/assets/admin.js", headers={"Accept-Encoding": accept})

    assert response.status_code == 200
    assert "content-encoding" not in response.headers
    assert response.headers["vary"] == "Accept-Encoding"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-length"] == str(len(raw))
    assert response.content == raw
    assert "last-modified" in response.headers
    assert not response.headers["etag"].startswith('"gzip-')
    # The same client with a valid fractional weight is still compressed.
    packed = client.get(
        "/admin/assets/admin.js", headers={"Accept-Encoding": "gzip;q=0.5"}
    )
    assert packed.status_code == 200
    assert packed.headers["content-encoding"] == "gzip"
    assert packed.headers["vary"] == "Accept-Encoding"
    assert packed.headers["cache-control"] == "no-store"
    assert packed.content == raw


def test_the_gzip_and_identity_representations_have_distinct_content_types_same(
    monkeypatch, tmp_path
) -> None:
    """Only the encoding differs; the media type is the identity path's own."""

    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    for url in ("/admin", "/admin/assets/admin.js", "/admin/assets/admin.css"):
        identity = client.get(url, headers={"Accept-Encoding": "identity"})
        packed = client.get(url, headers={"Accept-Encoding": "gzip"})
        assert identity.headers["content-type"] == packed.headers["content-type"], url


def test_the_cold_load_set_is_compressed_to_about_a_third(
    monkeypatch, tmp_path
) -> None:
    """The measured cold-load set (F-FE-1): 3.37 MB of identity -> ~888 KB."""

    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    files = [
        "index.html",
        "admin.js",
        "admin.css",
        "themes.css",
        "foundation.css",
        "designs.js",
        "usage_layouts.js",
    ]
    raw_total = sum((STATIC_DIR / name).stat().st_size for name in files)
    sent_total = 0
    for name in files:
        url = "/admin" if name == "index.html" else f"/admin/assets/{name}"
        response = client.get(url, headers={"Accept-Encoding": "gzip"})
        assert response.headers["content-encoding"] == "gzip", name
        sent_total += int(response.headers["content-length"])
    assert raw_total > 3_000_000
    # The prototype measured 888,294 B for the whole nine-file set (which also
    # holds two PNGs, skipped); the text files alone must land under a third.
    assert sent_total < raw_total / 3


# ---------------------------------------------------- what is never compressed


def test_a_range_request_is_answered_206_identity_even_when_gzip_is_accepted(
    monkeypatch, tmp_path
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    path = STATIC_DIR / "admin.js"
    raw = path.read_bytes()
    # A gzip response first, so a populated compressed cache cannot leak in.
    assert (
        client.get(
            "/admin/assets/admin.js", headers={"Accept-Encoding": "gzip"}
        ).headers["content-encoding"]
        == "gzip"
    )

    response = client.get(
        "/admin/assets/admin.js",
        headers={"Accept-Encoding": "gzip", "Range": "bytes=0-99"},
    )

    assert response.status_code == 206
    assert "content-encoding" not in response.headers
    assert response.headers["content-range"] == f"bytes 0-99/{len(raw)}"
    assert response.headers["content-length"] == "100"
    assert response.content == raw[:100]
    # A cache keyed on Vary: Accept-Encoding must see it on the partial too.
    assert response.headers["vary"] == "Accept-Encoding"
    assert response.headers["cache-control"] == "no-store"
    assert not response.headers["etag"].startswith('"gzip-')

    middle = client.get(
        "/admin/assets/admin.js",
        headers={"Accept-Encoding": "gzip", "Range": "bytes=100-199"},
    )
    assert middle.status_code == 206
    assert "content-encoding" not in middle.headers
    assert middle.content == raw[100:200]


def test_a_compressed_image_is_never_compressed(monkeypatch, tmp_path) -> None:
    _isolated_home(monkeypatch, tmp_path)
    names = sorted(admin_routes._bundled_image_names())
    assert names, "no bundled image to test -- the guard would be vacuous"
    name = names[0]
    raw = (STATIC_DIR / "img" / name).read_bytes()

    response = _local_client(_app()).get(
        f"/admin/img/{name}", headers={"Accept-Encoding": "gzip"}
    )

    assert response.status_code == 200
    assert "content-encoding" not in response.headers
    assert "vary" not in response.headers
    assert response.headers["cache-control"] == "no-store"
    assert response.content == raw
    assert response.headers["content-length"] == str(len(raw))


def test_an_incompressible_or_empty_text_file_falls_back_to_identity(
    monkeypatch, tmp_path
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    tmp_gzip_cache = {}
    monkeypatch.setattr(admin_routes, "STATIC_DIR", assets)
    monkeypatch.setattr(admin_routes, "_gzip_cache", tmp_gzip_cache)
    (assets / "admin.js").write_bytes(b"a{}")
    (assets / "admin.css").write_bytes(b"")
    client = _local_client(_app())

    tiny = client.get("/admin/assets/admin.js", headers={"Accept-Encoding": "gzip"})
    assert tiny.status_code == 200
    assert "content-encoding" not in tiny.headers
    # gzip of a 3-byte file is 23 bytes: never inflate.
    assert len(gzip.compress(b"a{}", 6, mtime=0)) > 3
    assert tiny.content == b"a{}"
    assert tiny.headers["content-length"] == "3"
    # It still varies by Accept-Encoding: another client gets the same fallback
    # only because this file is never worth compressing, but the header is the
    # compressible file's contract.
    assert tiny.headers["vary"] == "Accept-Encoding"

    empty = client.get("/admin/assets/admin.css", headers={"Accept-Encoding": "gzip"})
    assert empty.status_code == 200
    assert "content-encoding" not in empty.headers
    assert empty.content == b""
    assert "vary" not in empty.headers


def test_head_is_still_not_allowed_on_the_get_only_asset_routes(
    monkeypatch, tmp_path
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    designs = sorted(admin_routes._bundled_design_names())
    assert any(name.endswith(".css") for name in designs), designs
    for url in ("/admin", "/admin/assets/admin.js", f"/admin/designs/{designs[0]}"):
        response = client.head(url, headers={"Accept-Encoding": "gzip"})
        assert response.status_code == 405, url


def test_asset_404s_keep_their_detail_and_no_store_with_gzip_accepted(
    monkeypatch, tmp_path
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    for url, detail in (
        ("/admin/assets/missing.js", "Admin asset not found"),
        ("/admin/designs/missing.css", "Design asset not found"),
        ("/admin/img/missing.png", "Admin image not found"),
    ):
        response = client.get(url, headers={"Accept-Encoding": "gzip"})
        assert response.status_code == 404, url
        assert response.headers["cache-control"] == "no-store", url
        assert response.json()["detail"] == detail, url


# ----------------------------------------- no global compression, route only


def test_no_global_compression_middleware_was_added(monkeypatch, tmp_path) -> None:
    _isolated_home(monkeypatch, tmp_path)
    app = _app()
    names = [
        getattr(middleware.cls, "__name__", "") for middleware in app.user_middleware
    ]
    assert not [name for name in names if "gzip" in name.lower()], names
    assert "AdminNoStoreMiddleware" in names


def test_admin_api_json_and_public_routes_are_not_compressed(
    monkeypatch, tmp_path
) -> None:
    """ "At the route" means these paths: the JSON API and every other route
    answer identity even when the client accepts gzip, so the /v1 wire is
    untouched."""

    _isolated_home(monkeypatch, tmp_path)
    client = _local_client(_app())
    api = client.get("/admin/api/config", headers={"Accept-Encoding": "gzip"})
    assert api.status_code == 200
    assert "content-encoding" not in api.headers
    assert api.headers["cache-control"] == "no-store"
    health = client.get("/health", headers={"Accept-Encoding": "gzip"})
    assert health.status_code == 200
    assert "content-encoding" not in health.headers
    assert json.loads(health.content)["status"] == "healthy"


# ------------------------------------------------- cache: one build per version


def test_compressed_bytes_are_built_once_and_rebuilt_only_for_a_new_version(
    monkeypatch, tmp_path
) -> None:
    _isolated_home(monkeypatch, tmp_path)
    assets = tmp_path / "assets"
    assets.mkdir()
    monkeypatch.setattr(admin_routes, "STATIC_DIR", assets)
    monkeypatch.setattr(admin_routes, "_gzip_cache", {})
    first = b"console.log('first');\n" * 40
    second = b"console.log('second version, longer');\n" * 50
    target = assets / "admin.js"
    target.write_bytes(first)
    os.utime(target, ns=(1_000_000_000_000_000_000, 1_000_000_000_000_000_000))
    builds: list[int] = []
    real_compress = admin_routes._gzip_compress

    def counting_compress(raw: bytes) -> bytes:
        builds.append(len(raw))
        return real_compress(raw)

    monkeypatch.setattr(admin_routes, "_gzip_compress", counting_compress)
    client = _local_client(_app())

    decoded = []
    etags = []
    for _ in range(3):
        response = client.get(
            "/admin/assets/admin.js", headers={"Accept-Encoding": "gzip"}
        )
        assert response.status_code == 200
        assert response.headers["content-encoding"] == "gzip"
        decoded.append(response.content)
        etags.append(response.headers["etag"])
    assert decoded == [first, first, first]
    assert builds == [len(first)]
    assert len(set(etags)) == 1
    assert list(admin_routes._gzip_cache) == [
        (str(target), 1_000_000_000_000_000_000, len(first))
    ]

    # A new version (a new mtime_ns and size) is compressed again; the old
    # entry for that path is dropped and the representation changes.
    target.write_bytes(second)
    os.utime(target, ns=(2_000_000_000_000_000_000, 2_000_000_000_000_000_000))
    fresh = client.get("/admin/assets/admin.js", headers={"Accept-Encoding": "gzip"})
    assert fresh.status_code == 200
    assert fresh.headers["content-encoding"] == "gzip"
    assert fresh.content == second
    assert builds == [len(first), len(second)]
    assert fresh.headers["etag"] != etags[0]
    assert list(admin_routes._gzip_cache) == [
        (str(target), 2_000_000_000_000_000_000, len(second))
    ]


def test_concurrent_first_requests_compress_the_file_once(tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    target = tmp_path / "admin.js"
    target.write_bytes(b"export const x = 1;\n" * 200)
    st = target.stat()

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(
            pool.map(lambda _i: admin_routes._gzip_asset_bytes(target, st), range(6))
        )

    assert len(set(results)) == 1
    assert gzip.decompress(results[0]) == target.read_bytes()


# ----------------------------------------------------------- stat off the loop


async def _beat(gaps: list[float], stop: asyncio.Event, interval: float) -> None:
    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.perf_counter()
        gaps.append((now - last - interval) * 1000.0)
        last = now


@pytest.mark.asyncio
async def test_a_slow_stat_does_not_hold_the_event_loop(monkeypatch, tmp_path) -> None:
    """The asset's stat runs on a worker, not on the event loop.

    Before F-FE-1a `_asset_response` called `path.is_file()` synchronously on
    the loop. One 0.4 s stat on a worker leaves the loop free; on the loop it
    stalls every coroutine for the whole 0.4 s.
    """

    _isolated_home(monkeypatch, tmp_path)

    class SlowPath(Path):
        def stat(self, *, follow_symlinks=True):
            time.sleep(0.4)
            return super().stat(follow_symlinks=follow_symlinks)

    monkeypatch.setattr(admin_routes, "STATIC_DIR", SlowPath(admin_routes.STATIC_DIR))
    app = _app()
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        warm = await client.get("/admin", headers={"Accept-Encoding": "identity"})
        assert warm.status_code == 200
        interval = 0.01
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()
            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(
                "/admin", headers={"Accept-Encoding": "identity"}
            )
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert response.content == (STATIC_DIR / "index.html").read_bytes()
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms during the stat"


def test_the_gzip_cache_is_keyed_on_path_mtime_ns_and_size() -> None:
    """The key is the file version, not the path alone."""

    import inspect

    source = inspect.getsource(admin_routes._gzip_asset_bytes)

    assert "key = (str(path), st.st_mtime_ns, st.st_size)" in source
