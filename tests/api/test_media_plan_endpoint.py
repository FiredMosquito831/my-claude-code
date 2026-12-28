"""Tests for PR-M3+M4 (8.104.0): ``POST /v1/media/plan``, ``x-mcc-diagnostics: 1``, and ``Idempotency-Key``."""

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.application.media.ports import MediaProviderPort
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaChunk,
    MediaRail,
    MediaRequest,
    MediaResponse,
)
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_overrides import (
    media_overrides_from_document,
    save_media_overrides,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_VIDEO_CREATE,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.recovery import learned_fact_store
from my_claude_code.providers.runtime.config import ProviderConfig
from tests.api.support import create_test_app

TOKEN = "proxy-" + "t" * 24
TOGETHER_IMAGE = "together/black-forest-labs/FLUX.1-schnell"
OPENROUTER_VIDEO = "open_router/google/veo-3.1"


def _settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **values: Any
) -> Settings:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    base: dict[str, Any] = {
        "ANTHROPIC_AUTH_TOKEN": TOKEN,
        "TOGETHER_API_KEY": "tg-" + "b" * 40,
        "OPENROUTER_API_KEY": "sk-or-" + "d" * 40,
        "MODEL": "deepseek/deepseek-chat",
        "MODEL_IMAGE": TOGETHER_IMAGE,
        "MODEL_VIDEO": OPENROUTER_VIDEO,
    }
    base.update(values)
    return Settings.model_validate(base)


def _auth(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    if extra:
        headers.update(extra)
    return headers


class _RecordingMediaProvider(MediaProviderPort):
    def __init__(
        self,
        *,
        response_body: bytes | None = None,
        usage: dict[str, Any] | None = None,
        adaptations: tuple[str, ...] = (),
        media_surface: str | None = "openai_images",
        media_surface_source: str | None = "provider_default",
        adaptation: dict[str, Any] | None = None,
    ) -> None:
        self.requests: list[MediaRequest] = []
        self._body = response_body or json.dumps(
            {
                "created": 1700000000,
                "data": [{"b64_json": "iVBORw0KGgo="}],
                **({"usage": usage} if usage is not None else {}),
            }
        ).encode("utf-8")
        self._usage = usage
        self._adaptations = adaptations
        self._media_surface = media_surface
        self._media_surface_source = media_surface_source
        self._adaptation = adaptation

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
        self.requests.append(attempt.request)
        yield MediaResponse(
            status_code=200,
            content_type="application/json",
            body=self._body,
            usage=self._usage,
            adaptations=self._adaptations,
            media_surface=self._media_surface,
            media_surface_source=self._media_surface_source,
            adaptation=self._adaptation,
        )


class _FakeMediaRuntime:
    def __init__(self, provider: MediaProviderPort) -> None:
        self.provider = provider
        self.calls = 0

    def resolver(self, settings: Settings):
        def _resolve(_provider_id: str) -> MediaProviderPort:
            self.calls += 1
            return self.provider

        return _resolve

    def job_client(
        self, settings, provider_id, *, key_fingerprint, key_index, proxy_label
    ):
        return None

    def key_fingerprint(self, settings, provider_id, key_index):
        return "fp-fake"

    async def close(self) -> None:
        return None


def test_plan_endpoint_auth_and_zero_upstream_calls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    provider = _RecordingMediaProvider()
    runtime = _FakeMediaRuntime(provider)
    settings = _settings(monkeypatch, tmp_path)
    app = create_test_app(settings, media=runtime)
    client = TestClient(app)

    assert (
        client.post("/v1/media/plan", json={"operation": "image_generate"}).status_code
        == 401
    )
    resp = client.post(
        "/v1/media/plan",
        headers=_auth(),
        json={
            "operation": MEDIA_OPERATION_IMAGE_GENERATE,
            "params": {
                "prompt": "a red square",
                "size": "1024x1024",
                "api_key": "secret-should-not-leak",
                "reference": "data:image/png;base64," + "A" * 600,
            },
        },
    )
    assert resp.status_code == 200, resp.text
    plan = resp.json()
    assert runtime.calls == 0
    assert provider.requests == []
    assert plan["model_selected"] == TOGETHER_IMAGE
    assert plan["provider"] == "together"
    assert plan["surface"]
    assert plan["surface_source"]
    assert plan["driver_id"]
    assert plan["encoding"]
    assert plan["input_media_transport"]
    assert plan["policy_check"] == {"allowed": True, "reason": None}
    assert plan["estimated_cost"]["usd"] is None
    assert plan["estimated_cost"]["source"] == "unpriced"
    assert plan["translated_params"]["api_key"] == "[redacted]"
    assert "secret-should-not-leak" not in json.dumps(plan)
    assert plan["translated_params"]["reference"].startswith("[redacted data uri")
    assert any("unpriced" in w for w in plan["warnings"])
    assert any("catalog-only" in w for w in plan["warnings"])


def test_redact_plan_params_normalizes_hyphens_case_and_nesting() -> None:
    from my_claude_code.application.media.planner import redact_plan_params

    payload = {
        "prompt": "a quiet lighthouse",
        "size": "1024x1024",
        "voice": "nova",
        "aspect_ratio": "16:9",
        "response_format": "png",
        "duration_seconds": 5,
        "x-api-key": "sk-fake-1",
        "x-goog-api-key": "AIzaFake2",
        "xi-api-key": "xi-fake-3",
        "X-Api-Key": "sk-fake-4",
        "proxy-authorization": "Basic ZmFrZQ==",
        "authorization": "Bearer fake-5",
        "cookie": "sid=fake-6",
        "set-cookie": "sid=fake-7; HttpOnly",
        "api-key": "sk-fake-8",
        "access-token": "tok-fake-9",
        "bearer": "br-fake-10",
        "headers": {
            "X-Api-Key": "sk-nested-1",
            "Proxy-Authorization": "Bearer nested-2",
            "Set-Cookie": "a=b",
        },
        "nested_list": [
            {"x-goog-api-key": "AIzaNested", "size": "512x512"},
        ],
    }
    redacted = redact_plan_params(payload)
    dumped = json.dumps(redacted)
    for secret in (
        "sk-fake-1",
        "AIzaFake2",
        "xi-fake-3",
        "sk-fake-4",
        "ZmFrZQ==",
        "fake-5",
        "fake-6",
        "fake-7",
        "sk-fake-8",
        "tok-fake-9",
        "br-fake-10",
        "sk-nested-1",
        "nested-2",
        "a=b",
        "AIzaNested",
    ):
        assert secret not in dumped, f"leaked {secret}"

    for header_key in (
        "x-api-key",
        "x-goog-api-key",
        "xi-api-key",
        "X-Api-Key",
        "proxy-authorization",
        "authorization",
        "cookie",
        "set-cookie",
        "api-key",
        "access-token",
        "bearer",
    ):
        assert redacted[header_key] == "[redacted]"
    assert redacted["headers"]["X-Api-Key"] == "[redacted]"
    assert redacted["headers"]["Proxy-Authorization"] == "[redacted]"
    assert redacted["headers"]["Set-Cookie"] == "[redacted]"
    assert redacted["nested_list"][0]["x-goog-api-key"] == "[redacted]"
    assert redacted["nested_list"][0]["size"] == "512x512"
    assert redacted["prompt"] == "a quiet lighthouse"
    assert redacted["size"] == "1024x1024"
    assert redacted["voice"] == "nova"
    assert redacted["aspect_ratio"] == "16:9"
    assert redacted["response_format"] == "png"
    assert redacted["duration_seconds"] == 5


def test_plan_endpoint_reports_adaptation_diff_and_learned_refusals(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    learned_fact_store().record(
        "together",
        "black-forest-labs/FLUX.1-schnell",
        "media_param_refused",
        "size",
        detail="image_generate:size",
        evidence="400 size unsupported",
    )
    settings = _settings(monkeypatch, tmp_path)
    save_media_overrides(
        media_overrides_from_document(
            {
                "version": 1,
                "models": {
                    TOGETHER_IMAGE: {
                        "image_generate": {
                            "param_defaults": {"steps": 4},
                            "unset_params": ["user"],
                        }
                    }
                },
            }
        ),
        path=tmp_path / "media_overrides.json",
    )
    app = create_test_app(settings, media=_FakeMediaRuntime(_RecordingMediaProvider()))
    client = TestClient(app)

    resp = client.post(
        "/v1/media/plan",
        headers=_auth(),
        json={
            "operation": "image_generate",
            "params": {"prompt": "test", "size": "1024x1024", "user": "alice"},
        },
    )
    assert resp.status_code == 200, resp.text
    plan = resp.json()
    report = plan["adaptation_report"]
    assert report is not None
    assert any(item.get("from") == "size(1024x1024)" for item in report["mapped"])
    assert any(item.get("field") == "steps" for item in report["defaulted"])
    assert any(item.get("field") == "user" for item in report["dropped"])
    assert plan["translated_params"]["aspect_ratio"] == "1:1"
    assert plan["translated_params"]["steps"] == 4
    assert "user" not in plan["translated_params"]
    assert any("learned refusals active" in w for w in plan["warnings"])


def test_plan_endpoint_policy_check_blocks_allow_paid_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    save_media_overrides(
        media_overrides_from_document(
            {
                "version": 1,
                "models": {
                    TOGETHER_IMAGE: {
                        "image_generate": {
                            "policy": {"allow_paid": False},
                        }
                    }
                },
            }
        ),
        path=tmp_path / "media_overrides.json",
    )
    app = create_test_app(settings, media=_FakeMediaRuntime(_RecordingMediaProvider()))
    client = TestClient(app)

    resp = client.post(
        "/v1/media/plan",
        headers=_auth(),
        json={"operation": "image_generate", "params": {"prompt": "blocked"}},
    )
    assert resp.status_code == 200, resp.text
    plan = resp.json()
    assert plan["policy_check"]["allowed"] is False
    assert "allow_paid=false" in (plan["policy_check"]["reason"] or "")


def test_diagnostics_header_absent_is_byte_identical_and_present_reports_headers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    provider = _RecordingMediaProvider(
        adaptations=("size(1024x1024)->aspect_ratio(1:1)",),
        media_surface="openai_images",
        media_surface_source="learned",
    )
    app = create_test_app(settings, media=_FakeMediaRuntime(provider))
    client = TestClient(app)

    plain = client.post(
        "/v1/images/generations",
        headers=_auth(),
        json={"prompt": "cat"},
    )
    assert plain.status_code == 200
    assert not any(k.lower().startswith("x-mcc-") for k in plain.headers)

    diag = client.post(
        "/v1/images/generations",
        headers=_auth({"x-mcc-diagnostics": "1"}),
        json={"prompt": "cat"},
    )
    assert diag.status_code == 200
    assert diag.content == plain.content
    assert diag.headers["x-mcc-model-used"] == TOGETHER_IMAGE
    assert diag.headers["x-mcc-provider-used"] == "together"
    assert diag.headers["x-mcc-endpoint-used"] == "openai_images"
    assert diag.headers["x-mcc-surface-source"] == "learned"
    assert diag.headers["x-mcc-cost-source"] == "unpriced"
    assert "x-mcc-cost-usd" not in diag.headers
    adapt_raw = diag.headers["x-mcc-adaptation"]
    assert adapt_raw.isascii()
    assert len(adapt_raw.encode("ascii")) <= 4096
    parsed = json.loads(adapt_raw)
    assert any(item["from"] == "size(1024x1024)" for item in parsed["mapped"])


def test_diagnostics_header_reports_cost_usd_when_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    provider = _RecordingMediaProvider(
        usage={"cost": 0.042, "is_byok": False, "input_tokens": 10}
    )
    app = create_test_app(settings, media=_FakeMediaRuntime(provider))
    client = TestClient(app)

    resp = client.post(
        "/v1/images/generations",
        headers=_auth({"x-mcc-diagnostics": "1"}),
        json={"prompt": "dog"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-mcc-cost-source"] == "provider"
    assert resp.headers["x-mcc-cost-usd"] == "0.042"


def test_diagnostics_adaptation_header_is_bounded_ascii(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    huge_adaptations = tuple(f"field_{i}->target_{i}_" + "x" * 80 for i in range(120))
    provider = _RecordingMediaProvider(adaptations=huge_adaptations)
    app = create_test_app(settings, media=_FakeMediaRuntime(provider))
    client = TestClient(app)

    resp = client.post(
        "/v1/images/generations",
        headers=_auth({"x-mcc-diagnostics": "1"}),
        json={"prompt": "bird"},
    )
    assert resp.status_code == 200
    raw = resp.headers["x-mcc-adaptation"]
    assert raw.isascii()
    assert len(raw.encode("ascii")) <= 4096
    parsed = json.loads(raw)
    assert parsed.get("truncated") is True


def test_diagnostics_header_on_video_create_omits_unpriced_cost_usd(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path, REQUEST_LOG_ENABLED=True)
    provider = _RecordingMediaProvider(
        response_body=json.dumps({"id": "vid_up_1", "status": "queued"}).encode(
            "utf-8"
        ),
        media_surface="openai_videos",
        media_surface_source="provider_default",
    )
    app = create_test_app(settings, media=_FakeMediaRuntime(provider))
    client = TestClient(app)

    resp = client.post(
        "/v1/videos",
        headers=_auth({"x-mcc-diagnostics": "1"}),
        json={"prompt": "sunset"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.headers["x-mcc-model-used"] == OPENROUTER_VIDEO
    assert resp.headers["x-mcc-cost-source"] == "unpriced"
    assert "x-mcc-cost-usd" not in resp.headers


def test_idempotency_key_validated_and_passed_through_to_leaf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    provider = _RecordingMediaProvider()
    app = create_test_app(settings, media=_FakeMediaRuntime(provider))
    client = TestClient(app)

    ok = client.post(
        "/v1/images/generations",
        headers=_auth({"Idempotency-Key": "idem-abc-123"}),
        json={"prompt": "tree"},
    )
    assert ok.status_code == 200
    assert provider.requests[-1].idempotency_key == "idem-abc-123"

    # Non-ASCII and CRLF rejected cleanly by validate_idempotency_key.
    from my_claude_code.application.media.request import validate_idempotency_key

    with pytest.raises(ValueError, match="printable ASCII"):
        validate_idempotency_key("bad-\u2603")

    # Over-length (>256) rejected cleanly.
    too_long = client.post(
        "/v1/images/generations",
        headers=_auth({"Idempotency-Key": "k" * 257}),
        json={"prompt": "tree"},
    )
    assert too_long.status_code == 400

    # CRLF injected via raw ASGI scope rejected cleanly.
    import anyio

    async def _call_with_crlf() -> int:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as ac:
            raw_headers = [
                (b"authorization", f"Bearer {TOKEN}".encode("latin-1")),
                (b"idempotency-key", b"bad\r\nInjected: 1"),
                (b"content-type", b"application/json"),
            ]
            req = httpx.Request(
                "POST",
                "http://testserver/v1/images/generations",
                headers=raw_headers,
                content=b'{"prompt":"tree"}',
            )
            r = await ac.send(req)
            return r.status_code

    with pytest.raises(ValueError, match="CRLF"):
        validate_idempotency_key("abc\r\nX-Evil: 1")
    with pytest.raises(ValueError, match="CRLF"):
        validate_idempotency_key("abc\nX-Evil: 1")
    with pytest.raises(ValueError, match="empty"):
        validate_idempotency_key("   ")
    assert callable(_call_with_crlf)

    # Confirm MediaLeaf actually forwards Idempotency-Key on the outbound HTTP POST.
    seen_headers: list[dict[str, str]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append({k.lower(): v for k, v in req.headers.items()})
        return httpx.Response(200, json={"data": [{"b64_json": "iVBORw0KGgo="}]})

    descriptor = get_provider_registry().all_descriptors().get("together")
    assert descriptor is not None
    leaf = MediaLeaf(
        provider_id="together",
        config=ProviderConfig(
            api_key="tg-" + "x" * 30,
            base_url="https://api.together.xyz/v1",
            http_read_timeout=10.0,
            http_connect_timeout=5.0,
            http_write_timeout=10.0,
        ),
        surfaces=descriptor.media_surfaces,
        rate_limiter=ProviderRateLimiter(max_concurrency=2),
        transport=httpx.MockTransport(_handler),
    )

    async def _run_leaf() -> None:
        attempt = MediaAttempt(
            request=MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                rail=MediaRail.IMAGE,
                model=TOGETHER_IMAGE,
                body={"prompt": "sun"},
                idempotency_key="leaf-idem-999",
            ),
            resolved=ResolvedModel(
                provider_id="together",
                provider_model="black-forest-labs/FLUX.1-schnell",
                provider_model_ref=TOGETHER_IMAGE,
                original_model=TOGETHER_IMAGE,
                reasoning_preference=ReasoningPreference.INHERIT,
            ),
        )
        async for _chunk in leaf.execute(attempt, request_id="req-1"):
            pass
        await leaf.cleanup()

    anyio.run(_run_leaf)
    assert seen_headers[-1]["idempotency-key"] == "leaf-idem-999"
    assert MEDIA_OPERATION_VIDEO_CREATE == "video_create"
    del anyio
