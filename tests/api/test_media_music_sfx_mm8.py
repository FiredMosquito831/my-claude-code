"""Tests for PR 14 (MM-8 / PR-MR-7): Music / SFX Rail, M-29, & Opt-In Chat Fallback."""

import asyncio
import base64
import io
import json
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from my_claude_code.api.media_capture import openai_media_protocol
from my_claude_code.api.media_catalog_routes import OPERATION_ENDPOINTS
from my_claude_code.api.raw_diagnostics import door_for_row
from my_claude_code.api.wire_surfaces import (
    AUDIO_GENERATIONS_ENDPOINT,
    AUDIO_SOUND_EFFECTS_ENDPOINT,
)
from my_claude_code.application.media.attachment_fallback import (
    apply_chat_attachment_fallback,
)
from my_claude_code.application.media.request import (
    RAIL_OPERATIONS,
    RAIL_SETTINGS,
    MediaAttempt,
    MediaRail,
    MediaRequest,
)
from my_claude_code.application.media_cost import MediaRateCard, MediaUsage, unit_cost
from my_claude_code.application.model_kinds import (
    KIND_WORDS,
    LIVE_KIND_MODALITY_WORDS,
    MODEL_KINDS,
    kinds_from_modalities,
    kinds_from_words,
)
from my_claude_code.application.model_metadata import DeclaredModalities
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_drivers import MEDIA_DRIVERS
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_MUSIC_GENERATE,
    MEDIA_OPERATION_SFX_GENERATE,
    MEDIA_SHAPE_ELEVENLABS_SFX,
    MEDIA_SHAPE_MINIMAX_MUSIC,
    MEDIA_SHAPE_OPENAI_AUDIO_GEN,
    MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
    elevenlabs_sfx_surface,
    minimax_music_surface,
    music_generation_surface,
    openrouter_music_generation_surface,
    sfx_generation_surface,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.config.upstream_doors import DOOR_MEDIA
from my_claude_code.messaging.platforms.voice_flow import (
    VoiceNoteFlow,
    VoiceNoteRequest,
)
from my_claude_code.messaging.transcription import TranscriptionService
from my_claude_code.providers.media.leaf import MediaLeaf
from my_claude_code.providers.media.registry import MediaRegistry
from my_claude_code.providers.rate_limit import ProviderRateLimiter
from my_claude_code.providers.runtime.config import ProviderConfig
from tests.api.support import create_test_app

PROXY_TOKEN = "test-proxy-token-mm8"


def _make_wav_bytes(seconds: float = 0.25, rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))
    return buf.getvalue()


def _settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **overrides: Any
) -> Settings:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path / "cfg"))
    data: dict[str, Any] = {
        "PROXY_AUTH_ENABLED": True,
        "PROXY_AUTH_TOKEN": PROXY_TOKEN,
        "REQUEST_LOG_ENABLED": False,
        "COST_ESTIMATION_ENABLED": False,
    }
    data.update(overrides)
    return Settings.model_validate(data)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {PROXY_TOKEN}"}


def _config(
    base_url: str = "https://audio.example.test/v1", api_key: str = "k-test"
) -> ProviderConfig:
    return ProviderConfig(
        api_key=api_key,
        base_url=base_url,
        http_read_timeout=10.0,
        http_write_timeout=10.0,
        http_connect_timeout=10.0,
    )


def _resolved(provider_id: str, model: str) -> ResolvedModel:
    return ResolvedModel(
        original_model=f"{provider_id}/{model}",
        provider_id=provider_id,
        provider_model=model,
        provider_model_ref=f"{provider_id}/{model}",
        reasoning_preference=ReasoningPreference.INHERIT,
    )


def _collect_leaf(leaf: MediaLeaf, attempt: MediaAttempt):
    async def run():
        return [chunk async for chunk in leaf.execute(attempt)]

    return asyncio.run(run())


# ---------------------------------------------------------------------------
# Registry, catalog, protocol & classification tests
# ---------------------------------------------------------------------------


def test_audio_gen_rail_and_drivers_registered() -> None:
    assert MediaRail.AUDIO_GEN.value == "audio_gen"
    assert MediaRail.AUDIO_GEN.value in MODEL_KINDS
    assert RAIL_SETTINGS[MediaRail.AUDIO_GEN].model_env == "MODEL_AUDIO_GEN"
    assert (
        RAIL_SETTINGS[MediaRail.AUDIO_GEN].fallbacks_env == "MODEL_AUDIO_GEN_FALLBACKS"
    )
    assert RAIL_SETTINGS[MediaRail.AUDIO_GEN].paused_env == "MODEL_AUDIO_GEN_PAUSED"
    assert RAIL_OPERATIONS[MediaRail.AUDIO_GEN] == (
        MEDIA_OPERATION_MUSIC_GENERATE,
        MEDIA_OPERATION_SFX_GENERATE,
    )
    assert (
        OPERATION_ENDPOINTS[MEDIA_OPERATION_MUSIC_GENERATE]
        == AUDIO_GENERATIONS_ENDPOINT
    )
    assert (
        OPERATION_ENDPOINTS[MEDIA_OPERATION_SFX_GENERATE]
        == AUDIO_SOUND_EFFECTS_ENDPOINT
    )
    assert openai_media_protocol(MEDIA_OPERATION_MUSIC_GENERATE) == "audio_gen"
    assert openai_media_protocol(MEDIA_OPERATION_SFX_GENERATE) == "audio_gen"
    assert door_for_row({"protocol": "audio_gen"}) == DOOR_MEDIA
    for shape in (
        MEDIA_SHAPE_OPENAI_AUDIO_GEN,
        MEDIA_SHAPE_OPENROUTER_AUDIO_GEN,
        MEDIA_SHAPE_ELEVENLABS_SFX,
        MEDIA_SHAPE_MINIMAX_MUSIC,
    ):
        assert shape in MEDIA_DRIVERS
    assert MEDIA_DRIVERS[MEDIA_SHAPE_ELEVENLABS_SFX].auth_header == "xi-api-key"


def test_model_kinds_classifies_music_and_sfx_as_audio_gen() -> None:
    for word in ("music", "music_generation", "sfx", "sound_effects", "audio_gen"):
        assert word in KIND_WORDS
        assert kinds_from_words((word,)) == frozenset({MediaRail.AUDIO_GEN.value})
    for word in ("music", "sfx", "sound_effects", "audio_gen"):
        assert word in LIVE_KIND_MODALITY_WORDS
    assert kinds_from_modalities(
        DeclaredModalities(inputs=("text",), outputs=("music",))
    ) == frozenset({MediaRail.AUDIO_GEN.value})
    assert kinds_from_modalities(
        DeclaredModalities(inputs=("text",), outputs=("sfx",))
    ) == frozenset({MediaRail.AUDIO_GEN.value})
    # Plain audio output remains TTS.
    assert kinds_from_modalities(
        DeclaredModalities(inputs=("text",), outputs=("audio",))
    ) == frozenset({MediaRail.TTS.value})


# ---------------------------------------------------------------------------
# Pricing tests
# ---------------------------------------------------------------------------


def test_unit_cost_prices_music_and_sfx() -> None:
    per_sec = MediaRateCard(source="litellm", per_output_second=0.02, per_request=0.10)
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_MUSIC_GENERATE,
            output_audio_seconds=12.0,
            requests=1.0,
        ),
        per_sec,
    ) == pytest.approx(0.24)
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_SFX_GENERATE,
            output_audio_seconds=3.5,
            requests=1.0,
        ),
        per_sec,
    ) == pytest.approx(0.07)
    # Fallback to per_request (e.g. google/lyria-4: $0.10/request)
    per_req = MediaRateCard(source="openrouter_live", per_request=0.10)
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_MUSIC_GENERATE,
            output_audio_seconds=None,
            requests=1.0,
        ),
        per_req,
    ) == pytest.approx(0.10)
    # Unpriced returns None
    empty = MediaRateCard(source="none")
    assert (
        unit_cost(
            MediaUsage(
                operation=MEDIA_OPERATION_MUSIC_GENERATE,
                output_audio_seconds=5.0,
                requests=1.0,
            ),
            empty,
        )
        is None
    )


# ---------------------------------------------------------------------------
# Wire adapter + MediaLeaf E2E tests across all 4 shapes
# ---------------------------------------------------------------------------


def test_openai_audio_gen_binary_and_json_and_ssrf_block() -> None:
    wav = _make_wav_bytes(0.2)
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, headers={"content-type": "audio/wav"}, content=wav)

    leaf = MediaLeaf(
        provider_id="custom_music",
        config=_config(),
        surfaces=(music_generation_surface(), sfx_generation_surface()),
        rate_limiter=ProviderRateLimiter(rate_limit=100, rate_window=1.0),
        transport=httpx.MockTransport(handler),
    )
    req = MediaRequest(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        rail=MediaRail.AUDIO_GEN,
        model="custom_music/song-1",
        body={"prompt": "warm lo-fi beats", "duration_seconds": 10},
    )
    chunks = _collect_leaf(
        leaf, MediaAttempt(request=req, resolved=_resolved("custom_music", "song-1"))
    )
    assert len(chunks) == 1
    ans = chunks[0]
    assert ans.body == wav
    assert ans.content_type == "audio/wav"
    assert ans.audio_seconds == pytest.approx(0.2, abs=0.05)
    assert seen[0].url.path == "/v1/audio/generations"

    # SSRF block on returned private URL
    def ssrf_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"url": "http://169.254.169.254/latest/meta-data/"},
        )

    ssrf_leaf = MediaLeaf(
        provider_id="custom_music",
        config=_config(),
        surfaces=(music_generation_surface(),),
        rate_limiter=ProviderRateLimiter(rate_limit=100, rate_window=1.0),
        transport=httpx.MockTransport(ssrf_handler),
    )
    with pytest.raises(Exception, match=r"blocked|download|metadata|169"):
        _collect_leaf(
            ssrf_leaf,
            MediaAttempt(request=req, resolved=_resolved("custom_music", "song-1")),
        )


def test_openrouter_audio_gen_shape_e2e() -> None:
    wav = _make_wav_bytes(0.15)
    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "audio": {
                                "data": base64.b64encode(wav).decode("ascii"),
                                "format": "wav",
                                "transcript": "ambient pad",
                            },
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 100},
            },
        )

    leaf = MediaLeaf(
        provider_id="open_router",
        config=_config("https://openrouter.ai/api/v1"),
        surfaces=(openrouter_music_generation_surface(),),
        rate_limiter=ProviderRateLimiter(rate_limit=100, rate_window=1.0),
        transport=httpx.MockTransport(handler),
    )
    req = MediaRequest(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        rail=MediaRail.AUDIO_GEN,
        model="open_router/google/lyria-4",
        body={
            "prompt": "dreamy synthwave",
            "lyrics": "la la la",
            "output_format": "wav",
            "bpm": 110,  # unmapped on OpenRouter chat/audio -> not_forwarded
        },
    )
    ans = _collect_leaf(
        leaf,
        MediaAttempt(request=req, resolved=_resolved("open_router", "google/lyria-4")),
    )[0]
    assert captured[0]["modalities"] == ["audio", "text"]
    assert captured[0]["model"] == "google/lyria-4"
    assert "Lyrics:" in captured[0]["messages"][0]["content"]
    assert "bpm" in ans.not_forwarded
    assert ans.body == wav
    assert ans.content_type == "audio/wav"
    assert ans.text == "ambient pad"


def test_elevenlabs_sfx_shape_e2e() -> None:
    fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00fake-sfx"
    seen_headers: list[httpx.Headers] = []
    seen_body: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(req.headers)
        seen_body.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200, headers={"content-type": "audio/mpeg"}, content=fake_mp3
        )

    leaf = MediaLeaf(
        provider_id="elevenlabs",
        config=_config("https://api.elevenlabs.io/v1", api_key="xi-secret"),
        surfaces=(elevenlabs_sfx_surface(),),
        rate_limiter=ProviderRateLimiter(rate_limit=100, rate_window=1.0),
        transport=httpx.MockTransport(handler),
    )
    req = MediaRequest(
        operation=MEDIA_OPERATION_SFX_GENERATE,
        rail=MediaRail.AUDIO_GEN,
        model="elevenlabs/eleven_text_to_sound_v2",
        body={
            "prompt": "thunderclap",
            "duration_seconds": 3.0,
            "prompt_influence": 0.6,
            "loop": True,
        },
    )
    ans = _collect_leaf(
        leaf,
        MediaAttempt(
            request=req, resolved=_resolved("elevenlabs", "eleven_text_to_sound_v2")
        ),
    )[0]
    assert seen_headers[0]["xi-api-key"] == "xi-secret"
    assert seen_body[0] == {
        "text": "thunderclap",
        "duration_seconds": 3.0,
        "prompt_influence": 0.6,
        "loop": True,
    }
    assert "prompt->text" in ans.adaptations
    assert ans.adaptation is not None
    assert ans.body == fake_mp3
    assert ans.content_type == "audio/mpeg"


def test_minimax_music_hex_shape_e2e() -> None:
    fake_mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00minimax"
    seen_body: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_body.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "data": {"audio": fake_mp3.hex()},
                "extra_info": {"audio_length": 15000},
            },
        )

    leaf = MediaLeaf(
        provider_id="minimax",
        config=_config("https://api.minimax.io/v1"),
        surfaces=(minimax_music_surface(),),
        rate_limiter=ProviderRateLimiter(rate_limit=100, rate_window=1.0),
        transport=httpx.MockTransport(handler),
    )
    req = MediaRequest(
        operation=MEDIA_OPERATION_MUSIC_GENERATE,
        rail=MediaRail.AUDIO_GEN,
        model="minimax/music-01",
        body={
            "prompt": "cinematic strings",
            "instrumental": True,
            "output_format": "mp3",
        },
    )
    ans = _collect_leaf(
        leaf, MediaAttempt(request=req, resolved=_resolved("minimax", "music-01"))
    )[0]
    assert seen_body[0]["lyrics"] == "[Instrumental]"
    assert seen_body[0]["audio_setting"] == {"format": "mp3"}
    assert ans.body == fake_mp3
    assert ans.audio_seconds == pytest.approx(15.0)
    assert ans.content_type == "audio/mpeg"


def test_audio_gen_empty_rail_returns_404(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(
        monkeypatch, tmp_path, MODEL_AUDIO_GEN="", MODEL_AUDIO_GEN_FALLBACKS=""
    )
    registry = MediaRegistry(
        transport=httpx.MockTransport(lambda req: httpx.Response(500))
    )
    with TestClient(create_test_app(settings, media=registry)) as client:
        r_music = client.post(
            AUDIO_GENERATIONS_ENDPOINT,
            headers=_auth_headers(),
            json={"prompt": "jazz piano"},
        )
        assert r_music.status_code == 404
        assert "MODEL_AUDIO_GEN" in r_music.json()["error"]["message"]

        r_sfx = client.post(
            AUDIO_SOUND_EFFECTS_ENDPOINT,
            headers=_auth_headers(),
            json={"prompt": "rain on window"},
        )
        assert r_sfx.status_code == 404
        assert "MODEL_AUDIO_GEN" in r_sfx.json()["error"]["message"]


def test_audio_gen_validation_and_head_options(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _settings(monkeypatch, tmp_path)
    with TestClient(create_test_app(settings)) as client:
        assert (
            client.post(
                AUDIO_GENERATIONS_ENDPOINT, headers=_auth_headers(), json={}
            ).status_code
            == 400
        )
        assert (
            client.post(
                AUDIO_SOUND_EFFECTS_ENDPOINT, headers=_auth_headers(), json={}
            ).status_code
            == 400
        )
        assert (
            client.head(AUDIO_GENERATIONS_ENDPOINT, headers=_auth_headers()).status_code
            == 204
        )
        assert (
            client.options(
                AUDIO_SOUND_EFFECTS_ENDPOINT, headers=_auth_headers()
            ).status_code
            == 204
        )


# ---------------------------------------------------------------------------
# M-29: Whisper auto-detect + off-loop temp/stat
# ---------------------------------------------------------------------------


def test_whisper_defaults_to_autodetect_language(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    recorded_kwargs: list[dict[str, Any]] = []

    class FakePipe:
        def __call__(
            self, audio: Any, *, generate_kwargs: dict[str, Any]
        ) -> dict[str, Any]:
            recorded_kwargs.append(dict(generate_kwargs))
            return {"text": "Salut lume"}

    import my_claude_code.messaging.transcription as tr_mod

    monkeypatch.setattr(
        tr_mod, "_load_audio", lambda path: {"array": [0.0], "sampling_rate": 16000}
    )

    svc_auto = TranscriptionService(model="base", device="cpu")
    svc_auto._pipeline = FakePipe()
    assert svc_auto._transcribe_sync(tmp_path / "note.ogg") == "Salut lume"
    assert "language" not in recorded_kwargs[-1]
    assert recorded_kwargs[-1]["task"] == "transcribe"

    svc_pin = TranscriptionService(model="base", device="cpu", language="ro")
    svc_pin._pipeline = FakePipe()
    svc_pin._transcribe_sync(tmp_path / "note.ogg")
    assert recorded_kwargs[-1]["language"] == "ro"


def test_voice_flow_offloads_temp_and_stat(monkeypatch: pytest.MonkeyPatch) -> None:
    threaded_fns: list[str] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func: Any, /, *args: Any, **kwargs: Any) -> Any:
        threaded_fns.append(getattr(func, "__name__", repr(func)))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(
        "my_claude_code.messaging.platforms.voice_flow.asyncio.to_thread", spy_to_thread
    )

    class FakeTranscriber:
        async def transcribe(self, file_path: Path) -> str:
            return "hello"

        async def close(self) -> None:
            pass

    async def download_to(path: Path) -> None:
        path.write_bytes(b"RIFF0000WAVE")

    async def noop_reply(text: str) -> None:
        pass

    async def queue_send(*args: Any, **kwargs: Any) -> str:
        return "status-1"

    async def queue_delete(*args: Any, **kwargs: Any) -> None:
        pass

    async def msg_handler(incoming: Any) -> None:
        pass

    flow = VoiceNoteFlow(
        transcriber=FakeTranscriber(),
        log_raw_messaging_content=False,
        log_api_error_tracebacks=False,
    )
    req = VoiceNoteRequest(
        platform="telegram",
        chat_id="1",
        user_id="2",
        message_id="3",
        raw_event={},
        content_type="audio/ogg",
        temp_suffix=".ogg",
        status_text="Transcribing...",
        download_to=download_to,
        reply_text=noop_reply,
    )
    ok = asyncio.run(
        flow.handle(
            req,
            message_handler=msg_handler,
            queue_send_message=queue_send,
            queue_delete_messages=queue_delete,
        )
    )
    assert ok is True
    assert "_create_temp_audio_file" in threaded_fns
    assert "_validate_audio_file" in threaded_fns


# ---------------------------------------------------------------------------
# Opt-in Chat Attachment Fallback (default OFF = IV.7 byte-identical)
# ---------------------------------------------------------------------------


def test_chat_attachment_fallback_defaults_off_and_converts_when_enabled(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    s_off = _settings(monkeypatch, tmp_path)
    assert s_off.chat_audio_fallback_mode == "off"
    assert s_off.chat_pdf_fallback_mode == "off"

    audio_b64 = base64.b64encode(b"fake-wav").decode("ascii")
    pdf_b64 = base64.b64encode(b"%PDF-1.4").decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Analyze:"},
                {
                    "type": "input_audio",
                    "input_audio": {"data": audio_b64, "format": "wav"},
                },
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": pdf_b64,
                    },
                },
            ],
        }
    ]

    called = {"asr": 0, "ocr": 0}

    async def fake_asr(raw: bytes, mime: str, filename: str) -> str:
        called["asr"] += 1
        return "spoken words"

    async def fake_ocr(raw: bytes, mime: str, filename: str) -> str:
        called["ocr"] += 1
        return "pdf content"

    res_off = asyncio.run(
        apply_chat_attachment_fallback(
            messages, settings=s_off, transcribe=fake_asr, ocr=fake_ocr
        )
    )
    assert res_off.changed is False
    assert res_off.messages is messages
    assert called == {"asr": 0, "ocr": 0}

    # Native models untouched even when enabled
    s_on = _settings(
        monkeypatch,
        tmp_path,
        CHAT_AUDIO_FALLBACK_MODE="asr",
        CHAT_PDF_FALLBACK_MODE="ocr",
    )
    res_native = asyncio.run(
        apply_chat_attachment_fallback(
            messages,
            settings=s_on,
            transcribe=fake_asr,
            ocr=fake_ocr,
            supports_native_audio=True,
            supports_native_pdf=True,
        )
    )
    assert res_native.changed is False
    assert called == {"asr": 0, "ocr": 0}

    # Non-native model converts both
    res_on = asyncio.run(
        apply_chat_attachment_fallback(
            messages,
            settings=s_on,
            transcribe=fake_asr,
            ocr=fake_ocr,
            supports_native_audio=False,
            supports_native_pdf=False,
        )
    )
    assert res_on.changed is True
    assert res_on.audio_converted == 1
    assert res_on.pdf_converted == 1
    assert called == {"asr": 1, "ocr": 1}
    texts = [b["text"] for b in res_on.messages[0]["content"]]
    assert texts == [
        "Analyze:",
        "[Audio transcript: spoken words]",
        "[Document text: pdf content]",
    ]
