"""The Models page answer is serialised on the worker, byte for byte as before.

F-SW-1: ``GET /admin/api/model-admin`` and the three save routes that return
the page used to hand their payload dict back to FastAPI, which then ran
``jsonable_encoder`` and ``JSONResponse.render`` over it *on the event loop* --
measured at ~442 ms on a 2.78 MB synthetic payload and ~0.85-0.9 s at the real
5.5 MB. They now build the finished ``JSONResponse`` inside the worker thread.
"""

import asyncio
import json
import threading
import time
from dataclasses import dataclass
from enum import Enum, StrEnum
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.routing import serialize_response
from fastapi.testclient import TestClient

from my_claude_code.api import admin_routes
from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.model_overrides import reset_model_overrides_cache
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app, provider_manager_for_app


async def _beat(gaps: list[float], stop: asyncio.Event, interval: float) -> None:
    """A heartbeat: how much later than ``interval`` each tick woke."""

    last = time.perf_counter()
    while not stop.is_set():
        await asyncio.sleep(interval)
        now = time.perf_counter()
        gaps.append((now - last - interval) * 1000.0)
        last = now


LOCAL_ORIGIN = "http://127.0.0.1:8082"
MODELS_ENDPOINT = "/admin/api/model-admin"


def _isolated_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    for key in ("MODEL", "MODEL_VISIBILITY_ALLOW", "MODEL_VISIBILITY_DENY"):
        monkeypatch.delenv(key, raising=False)
    reset_model_overrides_cache()


def _settings() -> Settings:
    return Settings.model_validate(
        {
            "MODEL": "open_router/routed",
            "OPEN_ROUTER_API_KEY": "open-router-key",
            "PROVIDER_RETRY_ATTEMPTS": "1",
        }
    )


def _app():
    app = create_test_app(_settings())
    provider_manager_for_app(app).cache_model_infos(
        "open_router",
        {
            # A few models so the write routes have a row to act on.
            ProviderModelInfo("routed", max_output_tokens=16384),
        },
    )
    return app


def _local_client(app) -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def _synthetic_page_payload(target_bytes: int = 2_784_091) -> dict[str, Any]:
    """A JSON-native payload shaped like the real page, about ``target_bytes``."""

    providers: list[dict[str, Any]] = []
    number = 0
    size = 0
    while size < target_bytes:
        models = []
        for _ in range(20):
            number += 1
            models.append(
                {
                    "model_ref": f"provider{number}/very-long-model-identifier-{number:06d}",
                    "configured": False,
                    "visible": True,
                    "capabilities": {
                        "context_length": {
                            "value": 128000,
                            "source": "provider",
                            "raw": "128000",
                            "tier": 1,
                        },
                        "input_price": {
                            "value": "1.25",
                            "source": "models_dev",
                            "raw": "1.25",
                            "tier": 2,
                        },
                    },
                    "effective": [
                        {"parameter": f"p{index}", "action": "inherit", "value": None}
                        for index in range(9)
                    ],
                    "learned": [],
                    "reasoning_measured": None,
                }
            )
        providers.append(
            {
                "provider_id": f"provider{number}",
                "label": f"Provider {number} — modèle",
                "models": models,
                "endpoint_observations": [],
            }
        )
        size = len(json.dumps(providers, ensure_ascii=False, separators=(",", ":")))
    return {
        "providers": providers,
        "stale": False,
        "computed_at": 1.5,
        "unusual": [("tuple", "becomes", "a", "list"), 1, 2.5, True, None],
    }


async def _fastapi_default_bytes(payload: Any) -> bytes:
    """Exactly what FastAPI sends for a route handler that returns ``payload``."""

    encoded = await serialize_response(response_content=payload)
    return bytes(JSONResponse(content=encoded).body)


def test_the_payload_bytes_are_the_default_fastapi_encoding(monkeypatch, tmp_path):
    """``_models_page_response`` renders the same bytes FastAPI would have."""

    _isolated_home(monkeypatch, tmp_path)
    payload = {
        "providers": [
            {
                "provider_id": "open_router",
                "label": "OpenRouter → routed",
                "models": [
                    {
                        "model_ref": "open_router/routed",
                        "score": 0.5,
                        "price": 10,
                        "seen": None,
                        "flag": False,
                        "tuple": ("a", 1),
                    }
                ],
            }
        ],
        "stale": False,
        "computed_at": 1.25,
    }
    monkeypatch.setattr(admin_routes, "_models_page_payload", lambda _s: payload)
    services = _app().state.services

    response = admin_routes._models_page_response(services)

    expected = asyncio.run(_fastapi_default_bytes(payload))
    assert bytes(response.body) == expected
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    # A tuple in the payload is a list in both encodings, never a JSON array
    # of something else: prove the oracle actually exercised the encoder.
    assert json.loads(bytes(response.body))["providers"][0]["models"][0]["tuple"] == [
        "a",
        1,
    ]
    assert jsonable_encoder(payload) != payload


class _Colour(StrEnum):
    RED = "red"


class _Plain(Enum):
    ONE = "one"


@dataclass
class _Row:
    name: str
    size: int


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"ok": 1}, id="native"),
        pytest.param({"raw": {"_sa_table": 1, "keep": 2}}, id="sa-key-dropped"),
        pytest.param({"nested": [{"_sa_instance": "x", "a": [1, 2]}]}, id="sa-nested"),
        pytest.param({"set": {3, 1, 2}, "bytes": b"hi"}, id="set-and-bytes"),
        pytest.param(
            {"path": Path("a") / "b", "colour": _Colour.RED}, id="path-str-enum"
        ),
        pytest.param({"plain_enum": _Plain.ONE}, id="plain-enum"),
        pytest.param({"row": _Row("n", 2)}, id="dataclass"),
        pytest.param(
            {"tuple": ("x",), "text": "a _sa value stays"}, id="tuple-and-text"
        ),
    ],
)
def test_exotic_payload_values_keep_the_encoder_bytes(monkeypatch, payload):
    """The fast path falls back to ``jsonable_encoder`` wherever it would differ."""

    monkeypatch.setattr(
        admin_routes, "_models_page_payload", lambda _s: payload, raising=False
    )
    services: Any = object()

    response = admin_routes._models_page_response(services)

    expected = asyncio.run(_fastapi_default_bytes(payload))
    assert bytes(response.body) == expected
    assert response.headers["content-type"] == "application/json"


def test_every_models_route_returns_the_same_bytes_and_headers(monkeypatch, tmp_path):
    """GET and the three save routes: bytes, status and headers, as before."""

    _isolated_home(monkeypatch, tmp_path)
    payload = _synthetic_page_payload(40_000)
    monkeypatch.setattr(admin_routes, "_models_page_payload", lambda _s: payload)
    expected = asyncio.run(_fastapi_default_bytes(payload))
    client = _local_client(_app())
    headers = {"Origin": LOCAL_ORIGIN}

    responses = [
        client.get(MODELS_ENDPOINT),
        client.post(
            f"{MODELS_ENDPOINT}/overrides",
            json={"scope": "model", "key": "open_router/routed", "updates": {}},
            headers=headers,
        ),
        client.post(
            f"{MODELS_ENDPOINT}/surface",
            json={"key": "open_router/routed", "surface": ""},
            headers=headers,
        ),
        client.post(
            f"{MODELS_ENDPOINT}/preferred-surface",
            json={"scope": "model", "key": "open_router/routed", "surface": ""},
            headers=headers,
        ),
    ]
    for response in responses:
        assert response.status_code == 200, response.text
        assert response.content == expected
        assert response.headers["content-type"] == "application/json"
        assert response.headers["cache-control"] == "no-store"
        assert int(response.headers["content-length"]) == len(expected)


def test_the_payload_is_built_and_encoded_once_per_request(monkeypatch, tmp_path):
    """One snapshot: the payload function runs once and its dict is the body."""

    _isolated_home(monkeypatch, tmp_path)
    calls: list[int] = []

    def build(_services):
        calls.append(1)
        return {"call": len(calls), "items": [1, 2, 3]}

    monkeypatch.setattr(admin_routes, "_models_page_payload", build)
    response = _local_client(_app()).get(MODELS_ENDPOINT)

    assert response.status_code == 200
    assert calls == [1]
    assert response.json() == {"call": 1, "items": [1, 2, 3]}


@pytest.mark.asyncio
async def test_the_answer_is_serialised_off_the_event_loop(monkeypatch, tmp_path):
    """A 2.78 MB payload: the loop keeps beating while the answer is encoded.

    Measured on this route before the change: one ~440-540 ms loop stall.
    The heartbeat notices a stall on the loop itself, whichever thread did the
    work: running ``jsonable_encoder`` + ``JSONResponse.render`` on the loop
    again fails this bound.
    """

    _isolated_home(monkeypatch, tmp_path)
    payload = _synthetic_page_payload()
    app = _app()
    monkeypatch.setattr(admin_routes, "_models_page_payload", lambda _s: payload)
    loop_thread = threading.get_ident()
    seen_threads: list[int] = []
    original = admin_routes._models_page_response

    def tracking(services):
        seen_threads.append(threading.get_ident())
        return original(services)

    monkeypatch.setattr(admin_routes, "_models_page_response", tracking)
    interval = 0.01
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(
        transport=transport, base_url="http://127.0.0.1:8082"
    ) as client:
        # Warm the one-off first-request setup (path resolution, route imports)
        # that is not this test's subject; the measured requests are the same
        # 2.78 MB answer again. Best of three attempts: a shared CI runner can
        # deschedule the loop thread for a burst, while on-loop serialisation
        # stalls every attempt for hundreds of ms.
        assert (await client.get(MODELS_ENDPOINT)).status_code == 200
        best_gap = float("inf")
        for _ in range(3):
            gaps: list[float] = []
            stop = asyncio.Event()

            heartbeat = asyncio.create_task(_beat(gaps, stop, interval))
            await asyncio.sleep(0.05)
            response = await client.get(MODELS_ENDPOINT)
            await asyncio.sleep(0.03)
            stop.set()
            await heartbeat
            best_gap = min(best_gap, max(gaps))

    assert response.status_code == 200
    assert len(response.content) > 2_700_000
    assert seen_threads and all(thread != loop_thread for thread in seen_threads)
    assert best_gap < 250.0, f"loop stalled {best_gap:.1f} ms while answering"


def test_a_nan_value_still_fails_the_render_pass(monkeypatch, tmp_path):
    """``allow_nan=False`` is the default path's rule and stays the fast path's."""

    _isolated_home(monkeypatch, tmp_path)
    payload = {"value": float("nan")}
    monkeypatch.setattr(admin_routes, "_models_page_payload", lambda _s: payload)

    with pytest.raises(ValueError, match="Out of range float"):
        admin_routes._models_page_response(_app().state.services)


def test_the_chunked_encoder_is_byte_identical_on_random_payloads() -> None:
    """Seeded differential: chunked pieces vs the single FastAPI render pass."""

    import random

    rng = random.Random(20261224)

    def leaf(depth: int) -> Any:
        kinds = ["str", "int", "float", "bool", "none", "uni", "negzero"]
        if depth < 3:
            kinds += ["list", "tuple", "dict", "smalllist", "smalldict"]
        kind = rng.choice(kinds)
        if kind == "str":
            return "".join(
                rng.choice('ab"\\\n\t 01/') for _ in range(rng.randint(0, 12))
            )
        if kind == "uni":
            return rng.choice(["café", "中文", "😀", chr(0x2028)])
        if kind == "int":
            return rng.randint(-(10**9), 10**9)
        if kind == "float":
            return rng.choice([0.5, -1.25, 1e20, 3.14159, 10.0, -0.0])
        if kind == "negzero":
            return -0.0
        if kind == "bool":
            return rng.choice([True, False])
        if kind == "none":
            return None
        if kind in ("list", "tuple"):
            items = [leaf(depth + 1) for _ in range(rng.randint(0, 25))]
            return items if kind == "list" else tuple(items)
        if kind == "smalllist":
            return [leaf(3) for _ in range(rng.randint(0, 5))]
        return {
            str(rng.choice(["a", "b", "c", "é", "x/y"])) + str(i): leaf(depth + 1)
            for i in range(rng.randint(0, 5))
        }

    for _ in range(120):
        payload = {f"k{index}": leaf(0) for index in range(rng.randint(0, 8))}
        if rng.random() < 0.5:
            payload["providers"] = [
                {
                    "provider_id": f"p{n}",
                    "models": [{"model_ref": f"p/m{m}"} for m in range(20)],
                    "n": n,
                }
                for n in range(rng.randint(0, 4))
            ]
        assert admin_routes._models_page_json_body(payload) == asyncio.run(
            _fastapi_default_bytes(payload)
        )


def test_non_string_dict_keys_keep_the_encoder_bytes() -> None:
    """Int, bool, float and None keys are quoted the way ``json.dumps`` does."""

    payload = {
        -1: "int",
        True: "bool",
        2.5: "float",
        None: "none",
        "list": [{"a": 1}] * 20,
        "nested": {3: [1, {"b": 2}]},
    }
    assert admin_routes._models_page_json_body(payload) == asyncio.run(
        _fastapi_default_bytes(payload)
    )


def test_a_failing_payload_builder_still_answers_500_without_caching(
    monkeypatch, tmp_path
):
    """The error shape is unchanged: a builder exception is still a plain 500."""

    _isolated_home(monkeypatch, tmp_path)

    def explode(_services):
        raise RuntimeError("models page build failed")

    monkeypatch.setattr(admin_routes, "_models_page_payload", explode)
    client = TestClient(
        _app(), client=("127.0.0.1", 50000), raise_server_exceptions=False
    )

    response = client.get(MODELS_ENDPOINT)

    assert response.status_code == 500
    assert response.headers["cache-control"] == "no-store"
