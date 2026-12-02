"""Cross-language parity tests for PR R7 (`mcc-media` & `mcc-cli media-*` commands)."""

import base64
import io
import json
import os
import struct
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from my_claude_code.application.litellm_model_map import (
    LiteLLMModel,
    LiteLLMStatement,
)
from my_claude_code.application.media.capabilities import (
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.endpoint_ladder import (
    MeasuredMediaEndpointEntry,
    MeasuredMediaEndpointSet,
    resolve_media_endpoint_ladder,
)
from my_claude_code.application.media.rails import (
    MediaModelNotOnRail,
    MediaRailNotConfigured,
    MediaRouter,
)
from my_claude_code.application.media.request import (
    MediaAttempt,
    MediaRail,
    MediaRequest,
    MediaUpload,
)
from my_claude_code.application.model_metadata import (
    DeclaredModalities,
    ProviderModelDeclaration,
    ProviderModelInfo,
)
from my_claude_code.application.openrouter_live import LIVE_MATCH_EXACT, LiveModel
from my_claude_code.application.routing import ResolvedModel
from my_claude_code.config.media_overrides import media_overrides_from_document
from my_claude_code.config.media_surfaces import (
    GEMINI_TTS_VOICES,
    MEDIA_ENCODING_JSON,
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_TRANSLATE,
    MEDIA_OPERATION_VIDEO_CONTENT,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_DELETE,
    MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
    MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
    MediaSurface,
    chatgpt_oauth_image_generation_surface,
    gemini_generate_content_image_surface,
    gemini_ocr_surface,
    gemini_predict_image_surface,
    gemini_speech_surface,
    gemini_transcription_surface,
    gemini_translation_surface,
    gemini_veo_lro_surfaces,
    image_edit_surface,
    image_generation_surface,
    job_path,
    mistral_image_tool_surface,
    nim_riva_asr_surface,
    ocr_surface,
    openrouter_image_generation_surface,
    speech_surface,
    transcription_surface,
    video_surfaces,
    vision_ocr_chat_surface,
)
from my_claude_code.config.reasoning import ReasoningPreference
from my_claude_code.config.settings import Settings
from my_claude_code.core.anthropic.image_downscale import resize_target
from my_claude_code.core.anthropic.image_tokens import ImageTokenFamily
from my_claude_code.core.chatgpt_oauth_media import (
    chatgpt_oauth_image_request,
    parse_chatgpt_oauth_image_answer,
)
from my_claude_code.core.gemini_api.media import (
    file_id_for_job,
    gemini_operation,
    job_id_for_file,
)
from my_claude_code.core.gemini_native_media import (
    GeminiAnswerError,
    image_generate_request,
    image_predict_request,
    parse_gemini_image_answer,
    pcm_to_wav,
    speech_answer,
    speech_request,
    transcribe_instruction,
    transcribe_request,
    transcript_answer,
    translate_request,
    veo_lro_request,
    wav_to_pcm,
)
from my_claude_code.core.image_geometry import downscale, raw_dimensions
from my_claude_code.core.media_outputs import sse_error_frame
from my_claude_code.core.mistral_media import (
    image_tool_request,
    images_answer,
    parse_image_tool_answer,
)
from my_claude_code.core.ocr_media import (
    gemini_ocr_request,
    mistral_ocr_request,
    parse_gemini_ocr_answer,
    parse_mistral_ocr_answer,
    parse_vision_chat_ocr_answer,
    vision_chat_ocr_request,
)
from my_claude_code.core.openai_images import (
    images_answer_events,
    inline_image_urls,
    parse_images_response,
    parse_images_stream,
    sniff_image_mime,
    url_only_images,
)
from my_claude_code.core.openai_speech import (
    parse_speech_response,
    parse_speech_stream,
    speech_answer_events,
    wav_seconds,
)
from my_claude_code.core.openai_transcriptions import (
    parse_transcription_response,
    parse_transcription_stream,
)
from my_claude_code.core.openai_videos import (
    normalise_status,
    parse_job,
    video_object,
)
from my_claude_code.core.openrouter_media import (
    openrouter_chat_image_request,
    parse_openrouter_image_answer,
)
from my_claude_code.core.voice_remediation import voice_extra_remediation
from my_claude_code.providers.media.adapters import build_request_body
from my_claude_code.providers.media.multipart import MultipartBody
from my_claude_code.providers.media.param_refusal import (
    is_media_encoding_refusal,
    is_media_surface_shaped_failure,
    param_refusals,
    parse_param_enum_refusal,
)
from my_claude_code.providers.media.recovery import (
    apply_media_preflight,
    retry_plan_on_media_failure,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_RUST_DIR = _REPO_ROOT / "rust"


def _resolve_mcc_cli_bin() -> Path:
    configured = os.environ.get("MCC_RUST_CLI_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-cli.exe" if sys.platform == "win32" else "mcc-cli"
    for profile in ("release", "debug"):
        candidate = _RUST_DIR / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_CLI_BIN or build rust/)")


def _run_cli(args: list[str], stdin_obj: Any) -> dict[str, Any]:
    cli = _resolve_mcc_cli_bin()
    proc = subprocess.run(
        [str(cli), *args],
        input=json.dumps(stdin_obj),
        text=True,
        encoding="utf-8",
        capture_output=True,
        timeout=30,
        check=True,
    )
    return json.loads(proc.stdout)


def _surface_dict(surface: MediaSurface) -> dict[str, Any]:
    return {
        "operation": surface.operation,
        "shape": surface.shape,
        "path": surface.path,
        "stream": surface.stream,
        "formats": list(surface.formats) if surface.formats is not None else None,
        "encoding": surface.encoding,
        "renames": [list(pair) for pair in surface.renames],
        "query": list(surface.query),
        "auth_header": surface.auth_header,
        "voices": list(surface.voices) if surface.voices is not None else None,
        "only_without_url": surface.only_without_url,
        "surface_id": surface.surface_id,
    }


def _make_image_bytes(fmt: str, width: int, height: int, mode: str = "RGB") -> bytes:
    buf = io.BytesIO()
    color = (12, 34, 56, 128) if mode == "RGBA" else (12, 34, 56)
    Image.new(mode, (width, height), color=color).save(buf, format=fmt)
    return buf.getvalue()


def _make_animated_gif(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    f1 = Image.new("RGB", (width, height), color=(255, 0, 0))
    f2 = Image.new("RGB", (width, height), color=(0, 255, 0))
    f1.save(buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


def _make_upload(
    field: str, filename: str, content_type: str, data: bytes
) -> MediaUpload:
    import hashlib

    return MediaUpload(
        field=field,
        filename=filename,
        content_type=content_type,
        size=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        file=io.BytesIO(data),
    )


def _make_attempt(
    operation: str,
    rail: MediaRail,
    provider_id: str,
    provider_model: str,
    body: dict[str, Any],
    *,
    stream: bool = False,
    uploads: tuple[MediaUpload, ...] = (),
    multipart: bool = False,
    encoding_override: str | None = None,
) -> MediaAttempt:
    ref = f"{provider_id}/{provider_model}"
    return MediaAttempt(
        request=MediaRequest(
            operation=operation,
            rail=rail,
            model=ref,
            body=body,
            stream=stream,
            uploads=uploads,
            multipart=multipart,
        ),
        resolved=ResolvedModel(
            original_model=ref,
            provider_id=provider_id,
            provider_model=provider_model,
            provider_model_ref=ref,
            reasoning_preference=ReasoningPreference.INHERIT,
        ),
        encoding_override=encoding_override,
    )


# ---------------------------------------------------------------------------
# 1. Image Sniffing, Animated GIF, Resize Geometry & WAV RIFF Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fmt", "expected_mime", "expected_sniff"),
    [
        ("PNG", "image/png", "image/png"),
        ("JPEG", "image/jpeg", "image/jpeg"),
        ("WEBP", "image/webp", "image/webp"),
        ("GIF", "image/gif", "image/gif"),
        ("BMP", "image/bmp", None),
    ],
)
def test_image_sniff_and_dimensions_parity(
    fmt: str, expected_mime: str, expected_sniff: str | None
) -> None:
    raw = _make_image_bytes(fmt, 321, 123)
    py_dims = raw_dimensions(raw)
    py_sniff = sniff_image_mime(raw)
    assert py_dims == (321, 123)
    assert py_sniff == expected_sniff

    res = _run_cli(
        ["media-inspect-image", "--stdin"],
        {
            "mode": "image",
            "data_b64": base64.b64encode(raw).decode("ascii"),
            "max_long_edge": 200,
            "family": "anthropic",
        },
    )
    assert res["format"] == fmt
    assert res["mime"] == expected_mime
    assert res["sniff_image_mime"] == py_sniff
    assert (res["width"], res["height"]) == py_dims
    assert res["animated"] is False
    assert res["exceeds_max_pixels"] is False
    assert res["resaveable"] is (fmt in {"PNG", "JPEG", "WEBP"})
    assert tuple(res["resize_target"]) == resize_target(
        321, 123, max_long_edge=200, family=ImageTokenFamily.ANTHROPIC
    )


def test_animated_gif_and_decompression_bomb_guard_parity() -> None:
    anim_gif = _make_animated_gif(64, 48)
    assert raw_dimensions(anim_gif) == (64, 48)
    anim_res = _run_cli(
        ["media-inspect-image", "--stdin"],
        {"mode": "image", "data_b64": base64.b64encode(anim_gif).decode("ascii")},
    )
    assert anim_res["format"] == "GIF"
    assert (anim_res["width"], anim_res["height"]) == (64, 48)
    assert anim_res["animated"] is True
    assert anim_res["resaveable"] is False

    # Synthetic PNG header with 10000 x 10000 = 100M pixels (> 80M MAX_SOURCE_PIXELS)
    bomb_png = (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + struct.pack(">II", 10000, 10000)
        + b"\x08\x02\x00\x00\x00"
    )
    bomb_res = _run_cli(
        ["media-inspect-image", "--stdin"],
        {"mode": "image", "data_b64": base64.b64encode(bomb_png).decode("ascii")},
    )
    assert bomb_res["exceeds_max_pixels"] is True
    assert bomb_res["width"] is None
    assert bomb_res["height"] is None


@pytest.mark.parametrize(
    ("width", "height", "edge", "family"),
    [
        (1920, 1080, 1568, ImageTokenFamily.ANTHROPIC),
        (1920, 1080, 1568, ImageTokenFamily.UNKNOWN),
        (1920, 1080, 1568, ImageTokenFamily.OPENAI_TILE),
        (3000, 1500, 1000, ImageTokenFamily.GEMINI),
        (1920, 1080, 0, ImageTokenFamily.ANTHROPIC),
        (800, 600, 1568, ImageTokenFamily.OPENAI_PATCH),
    ],
)
def test_resize_target_and_resave_plan_parity(
    width: int, height: int, edge: int, family: ImageTokenFamily
) -> None:
    expected = resize_target(width, height, max_long_edge=edge, family=family)
    res = _run_cli(
        ["media-inspect-image", "--stdin"],
        {
            "mode": "resize",
            "width": width,
            "height": height,
            "max_long_edge": edge,
            "family": family.value,
            "source_format": "PNG",
            "has_alpha": True,
            "jpeg_quality": 85,
        },
    )
    assert tuple(res["target"]) == expected
    # Alpha prevents JPEG re-encoding
    rgba_raw = _make_image_bytes("PNG", 200, 100, mode="RGBA")
    down = downscale(rgba_raw, (100, 50), jpeg_quality=85)
    assert down is not None
    assert res["resave_plan"]["mime"] == down[1]


def test_wav_riff_framing_and_voice_remediation_parity() -> None:
    pcm = b"\x01\x02\x03\x04" * 600  # 2400 bytes -> 1200 frames -> 0.05s at 24kHz
    py_wav = pcm_to_wav(pcm, 24000, 1)
    rust_pcm_to_wav = _run_cli(
        ["media-inspect-image", "--stdin"],
        {
            "mode": "pcm_to_wav",
            "data_b64": base64.b64encode(pcm).decode("ascii"),
            "sample_rate": 24000,
            "channels": 1,
        },
    )
    rust_wav = base64.b64decode(rust_pcm_to_wav["wav_b64"])
    assert rust_wav == py_wav
    assert abs(rust_pcm_to_wav["wav_seconds"] - (wav_seconds(py_wav) or 0.0)) < 1e-12

    py_samples, py_rate, py_ch = wav_to_pcm(py_wav)
    rust_wav_to_pcm = _run_cli(
        ["media-inspect-image", "--stdin"],
        {
            "mode": "wav_to_pcm",
            "data_b64": base64.b64encode(py_wav).decode("ascii"),
        },
    )
    assert rust_wav_to_pcm["ok"] is True
    assert base64.b64decode(rust_wav_to_pcm["pcm_b64"]) == py_samples
    assert rust_wav_to_pcm["sample_rate"] == py_rate
    assert rust_wav_to_pcm["channels"] == py_ch

    # WAV with an extra JUNK chunk before data
    junk = b"JUNK" + struct.pack("<I", 4) + b"\x00\x00\x00\x00"
    fmt_chunk = py_wav[12:36]
    data_chunk = py_wav[36:]
    riff_payload = b"WAVE" + fmt_chunk + junk + data_chunk
    wav_with_junk = b"RIFF" + struct.pack("<I", len(riff_payload)) + riff_payload
    with wave.open(io.BytesIO(wav_with_junk)) as reader:
        expected_secs = reader.getnframes() / reader.getframerate()
    rust_wav_info = _run_cli(
        ["media-inspect-image", "--stdin"],
        {"mode": "wav", "data_b64": base64.b64encode(wav_with_junk).decode("ascii")},
    )
    assert abs(rust_wav_info["wav_seconds"] - expected_secs) < 1e-12

    for extra in ("voice", "voice_local"):
        for platform in ("win32", "linux"):
            for editable in (True, False):
                py_msg = voice_extra_remediation(
                    extra, platform=platform, editable=editable
                )
                rust_msg = _run_cli(
                    ["media-inspect-image", "--stdin"],
                    {
                        "mode": "voice_remediation",
                        "extra": extra,
                        "platform": platform,
                        "editable": editable,
                    },
                )
                assert rust_msg["message"] == py_msg


# ---------------------------------------------------------------------------
# 2. OpenAI / Gemini / Mistral / OpenRouter / ChatGPT OAuth / OCR Payloads
# ---------------------------------------------------------------------------


def test_openai_images_speech_transcriptions_response_and_sse_parity() -> None:
    png = _make_image_bytes("PNG", 16, 16)
    png_b64 = base64.b64encode(png).decode("ascii")
    img_body = json.dumps(
        {
            "created": 1700000000,
            "size": "1024x1024",
            "quality": "high",
            "data": [
                {"b64_json": png_b64},
                {"url": "https://cdn.example.com/pic2.png"},
            ],
            "usage": {"input_tokens": 10, "output_tokens": 200, "total_tokens": 210},
        }
    ).encode("utf-8")

    py_out = parse_images_response(img_body)
    rust_out = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "openai_images", "body": img_body.decode("utf-8")},
    )
    assert rust_out["count"] == py_out.count
    assert rust_out["bytes_total"] == py_out.bytes_total
    assert rust_out["first_sha"] == py_out.first_sha
    assert rust_out["usage"] == py_out.usage

    rust_urls = subprocess.run(
        [str(_resolve_mcc_cli_bin()), "media-translate-response", "--stdin"],
        input=json.dumps(
            {"kind": "openai_images_url_only", "body": img_body.decode("utf-8")}
        ),
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(rust_urls.stdout) == [list(x) for x in url_only_images(img_body)]

    fetched_bytes = _make_image_bytes("WEBP", 8, 8)
    py_inlined = json.loads(inline_image_urls(img_body, {1: fetched_bytes}))
    rust_inlined = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "openai_images_inline",
            "body": img_body.decode("utf-8"),
            "fetched": {"1": base64.b64encode(fetched_bytes).decode("ascii")},
        },
    )
    assert rust_inlined == py_inlined

    py_events = images_answer_events(img_body, edit=True)
    assert py_events is not None
    rust_events = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "openai_images_events",
            "body": img_body.decode("utf-8"),
            "edit": True,
        },
    )
    assert parse_images_stream(py_events) == parse_images_stream(
        rust_events["events_text"].encode("utf-8")
    )
    rust_stream_parsed = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "openai_images_stream", "body": rust_events["events_text"]},
    )
    py_stream_parsed = parse_images_stream(py_events)
    assert rust_stream_parsed["count"] == py_stream_parsed.count
    assert rust_stream_parsed["first_sha"] == py_stream_parsed.first_sha
    assert rust_stream_parsed["usage"] == py_stream_parsed.usage

    # Speech WAV + SSE
    wav = pcm_to_wav(b"\x00\x00" * 12000, 24000, 1)
    py_speech = parse_speech_response(wav, "audio/wav; charset=binary")
    rust_speech = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "openai_speech",
            "body_b64": base64.b64encode(wav).decode("ascii"),
            "content_type": "audio/wav; charset=binary",
        },
    )
    assert rust_speech["count"] == py_speech.count
    assert rust_speech["first_sha"] == py_speech.first_sha
    assert abs(rust_speech["audio_seconds"] - (py_speech.audio_seconds or 0.0)) < 1e-12

    py_sp_ev = speech_answer_events(wav, {"input_tokens": 5, "output_tokens": 10})
    rust_sp_ev = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "openai_speech_events",
            "body_b64": base64.b64encode(wav).decode("ascii"),
            "usage": {"input_tokens": 5, "output_tokens": 10},
        },
    )
    py_sp_stream = parse_speech_stream(py_sp_ev)
    rust_sp_stream = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "openai_speech_stream", "body": rust_sp_ev["events_text"]},
    )
    assert rust_sp_stream["count"] == py_sp_stream.count
    assert rust_sp_stream["usage"] == py_sp_stream.usage

    # Transcriptions response & stream
    tr_body = json.dumps(
        {
            "text": "hello world",
            "duration": 3.5,
            "usage": {"type": "duration", "seconds": 3.5},
        }
    ).encode("utf-8")
    py_tr = parse_transcription_response(tr_body, "application/json")
    rust_tr = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "openai_transcription",
            "body": tr_body.decode("utf-8"),
            "content_type": "application/json",
        },
    )
    assert rust_tr["text"] == py_tr.text
    assert rust_tr["input_audio_seconds"] == py_tr.input_audio_seconds

    tr_stream = (
        b'data: {"type":"transcript.text.delta","delta":"hel"}\n\n'
        b'data: {"type":"transcript.text.delta","delta":"lo"}\n\n'
        b'data: {"type":"transcript.text.done","usage":{"type":"duration","seconds":2.0}}\n\n'
    )
    py_trs = parse_transcription_stream(tr_stream)
    rust_trs = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "openai_transcription_stream", "body": tr_stream.decode("utf-8")},
    )
    assert rust_trs["text"] == py_trs.text
    assert rust_trs["input_audio_seconds"] == py_trs.input_audio_seconds

    # SSE error frame parity
    py_err_frame = sse_error_frame("boom", "upstream_error").decode("utf-8")
    rust_err_frame = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "sse_error_frame", "message": "boom", "error_type": "upstream_error"},
    )
    assert json.loads(rust_err_frame["frame_text"].splitlines()[1][6:]) == json.loads(
        py_err_frame.splitlines()[1][6:]
    )


def test_gemini_native_mistral_openrouter_chatgpt_ocr_parity() -> None:
    pcm = b"\x10\x20" * 2400
    wav = pcm_to_wav(pcm, 24000, 1)
    gemini_tts_raw = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;codec=pcm;rate=24000",
                                    "data": base64.b64encode(pcm).decode("ascii"),
                                }
                            }
                        ]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 5,
                "candidatesTokenCount": 50,
                "totalTokenCount": 55,
                "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": 50}],
            },
        }
    ).encode("utf-8")
    py_tts = speech_answer(gemini_tts_raw, "wav")
    rust_tts = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "gemini_speech",
            "body": gemini_tts_raw.decode("utf-8"),
            "named": "wav",
        },
    )
    assert rust_tts["ok"] is True
    assert base64.b64decode(rust_tts["answer"]["body_b64"]) == py_tts.body
    assert rust_tts["answer"]["usage"] == py_tts.usage

    # Gemini transcript answer
    gemini_asr_raw = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "thinking...", "thought": True},
                            {"text": "hello "},
                            {"text": "gemini"},
                        ]
                    }
                }
            ],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3},
        }
    ).encode("utf-8")
    py_asr = transcript_answer(gemini_asr_raw, "json")
    rust_asr = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "gemini_transcript",
            "body": gemini_asr_raw.decode("utf-8"),
            "named": "json",
        },
    )
    assert rust_asr["ok"] is True
    assert rust_asr["answer"]["body_json"] == json.loads(py_asr.body.decode("utf-8"))

    # Gemini generateContent & Imagen predict image answers
    png = _make_image_bytes("PNG", 8, 8)
    png_b64 = base64.b64encode(png).decode("ascii")
    gc_img_raw = json.dumps(
        {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "caption"},
                            {"inlineData": {"mimeType": "image/png", "data": png_b64}},
                        ]
                    }
                }
            ]
        }
    ).encode("utf-8")
    py_gc_img = parse_gemini_image_answer(
        gc_img_raw, shape=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE, created=1234
    )
    rust_gc_img = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "gemini_image",
            "body": gc_img_raw.decode("utf-8"),
            "shape": MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
            "created": 1234,
        },
    )
    assert rust_gc_img["answer"]["body_json"] == json.loads(py_gc_img.body)
    assert rust_gc_img["answer"]["text"] == py_gc_img.text

    pred_raw = json.dumps({"predictions": [{"bytesBase64Encoded": png_b64}]}).encode(
        "utf-8"
    )
    py_pred = parse_gemini_image_answer(
        pred_raw, shape=MEDIA_SHAPE_GEMINI_PREDICT_IMAGE, created=5678
    )
    rust_pred = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "gemini_image",
            "body": pred_raw.decode("utf-8"),
            "shape": MEDIA_SHAPE_GEMINI_PREDICT_IMAGE,
            "created": 5678,
        },
    )
    assert rust_pred["answer"]["body_json"] == json.loads(py_pred.body)

    # Mistral tool answer
    mistral_raw = json.dumps(
        {
            "created": 999,
            "choices": [
                {
                    "message": {
                        "content": "Here is your picture.",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "image_generation",
                                    "arguments": json.dumps(
                                        {"file_id": "file_abc12345"}
                                    ),
                                }
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 7, "completion_tokens": 9},
        }
    ).encode("utf-8")
    py_mistral = parse_image_tool_answer(mistral_raw)
    rust_mistral = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "mistral_image_tool", "body": mistral_raw.decode("utf-8")},
    )
    assert rust_mistral["ok"] is True
    assert rust_mistral["answer"]["file_id"] == py_mistral.file_id
    assert rust_mistral["answer"]["text"] == py_mistral.text
    assert rust_mistral["answer"]["usage"] == py_mistral.usage
    assert rust_mistral["answer"]["created"] == py_mistral.created

    # OpenRouter chat image answer
    or_raw = json.dumps(
        {
            "created": 444,
            "choices": [
                {
                    "message": {
                        "content": "done",
                        "images": [
                            {"image_url": {"url": f"data:image/png;base64,{png_b64}"}}
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }
    ).encode("utf-8")
    py_or = parse_openrouter_image_answer(or_raw, created=444)
    rust_or = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "openrouter_image", "body": or_raw.decode("utf-8"), "created": 444},
    )
    assert rust_or["answer"]["body_json"] == json.loads(py_or.body)
    assert rust_or["answer"]["text"] == py_or.text

    # ChatGPT OAuth SSE image answer
    codex_sse = (
        f'data: {{"type":"response.output_item.done","item":{{"id":"ig_1","type":"image_generation_call","result":"{png_b64}","revised_prompt":"bright cat","size":"1024x1024"}}}}\n\n'
        f'data: {{"type":"response.completed","response":{{"status":"completed","created_at":777,"usage":{{"input_tokens":11,"output_tokens":22}},"output":[]}}}}\n\n'
        "data: [DONE]\n\n"
    ).encode()
    py_codex = parse_chatgpt_oauth_image_answer(codex_sse, created=777)
    rust_codex = _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "chatgpt_oauth_image",
            "body": codex_sse.decode("utf-8"),
            "created": 777,
        },
    )
    assert rust_codex["answer"]["body_json"] == json.loads(py_codex.body)
    assert rust_codex["answer"]["usage"] == py_codex.usage

    # OCR Mistral / Gemini / Vision Chat
    mistral_ocr_raw = json.dumps(
        {
            "model": "mistral-ocr-latest",
            "pages": [
                {"index": 0, "markdown": "# Page 1"},
                {"index": 1, "markdown": "Page 2"},
            ],
            "usage_info": {"pages_processed": 2},
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }
    ).encode("utf-8")
    py_m_ocr = parse_mistral_ocr_answer(mistral_ocr_raw)
    rust_m_ocr = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "ocr_mistral", "body": mistral_ocr_raw.decode("utf-8")},
    )
    assert rust_m_ocr["answer"]["body_json"] == json.loads(py_m_ocr.body)
    assert rust_m_ocr["answer"]["pages_processed"] == py_m_ocr.pages_processed

    gemini_ocr_raw = json.dumps(
        {
            "candidates": [{"content": {"parts": [{"text": "Extracted MD"}]}}],
            "usageMetadata": {"promptTokenCount": 50, "candidatesTokenCount": 20},
        }
    ).encode("utf-8")
    py_g_ocr = parse_gemini_ocr_answer(gemini_ocr_raw)
    rust_g_ocr = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "ocr_gemini", "body": gemini_ocr_raw.decode("utf-8")},
    )
    assert rust_g_ocr["answer"]["body_json"] == json.loads(py_g_ocr.body)

    vision_ocr_raw = json.dumps(
        {
            "choices": [
                {"message": {"content": [{"type": "text", "text": "Vision MD"}]}}
            ],
            "usage": {"prompt_tokens": 80, "completion_tokens": 15},
        }
    ).encode("utf-8")
    py_v_ocr = parse_vision_chat_ocr_answer(vision_ocr_raw)
    rust_v_ocr = _run_cli(
        ["media-translate-response", "--stdin"],
        {"kind": "ocr_vision_chat", "body": vision_ocr_raw.decode("utf-8")},
    )
    assert rust_v_ocr["answer"]["body_json"] == json.loads(py_v_ocr.body)

    # Check wav_to_pcm error parity
    with pytest.raises(GeminiAnswerError):
        wav_to_pcm(b"not a wav")
    rust_bad_wav = _run_cli(
        ["media-inspect-image", "--stdin"],
        {
            "mode": "wav_to_pcm",
            "data_b64": base64.b64encode(b"not a wav").decode("ascii"),
        },
    )
    assert rust_bad_wav["ok"] is False

    # Core request constructors parity
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {"kind": "gemini_speech", "text": "hi", "voice": "Kore"},
    ) == speech_request("hi", "Kore")
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "gemini_transcribe",
            "language": "en",
            "mime_type": "audio/wav",
            "data_b64": base64.b64encode(wav).decode("ascii"),
        },
    ) == json.loads(transcribe_request(transcribe_instruction("en"), "audio/wav", wav))
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "gemini_translate",
            "mime_type": "audio/wav",
            "data_b64": base64.b64encode(wav).decode("ascii"),
        },
    ) == json.loads(translate_request("audio/wav", wav))
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "gemini_image_generate",
            "prompt": "sun",
            "aspect_ratio": "16:9",
            "image_size": "2K",
            "input_images": [["image/png", png_b64]],
        },
    ) == image_generate_request(
        "sun", aspect_ratio="16:9", image_size="2K", input_images=[("image/png", png)]
    )
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "gemini_image_predict",
            "prompt": "moon",
            "n": 2,
            "aspect_ratio": "1:1",
        },
    ) == image_predict_request("moon", n=2, aspect_ratio="1:1")
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "gemini_veo_lro",
            "prompt": "wave",
            "params": {"durationSeconds": 8},
            "input_images": [["image/png", png_b64]],
        },
    ) == veo_lro_request(
        "wave", params={"durationSeconds": 8}, input_image=("image/png", png)
    )
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "mistral_image_tool",
            "prompt": "cat",
            "model": "mistral-large-latest",
        },
    ) == image_tool_request("cat", "mistral-large-latest", "image_generation")
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "openrouter_chat_image",
            "prompt": "cat",
            "model": "img-m",
            "image_data_uris": ["data:image/png;base64,AAAA"],
            "aspect_ratio": "1:1",
        },
    ) == openrouter_chat_image_request(
        "cat",
        "img-m",
        image_data_uris=["data:image/png;base64,AAAA"],
        aspect_ratio="1:1",
    )
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "chatgpt_oauth_image",
            "prompt": "cat",
            "model": "gpt-5.4",
            "image_urls": ["https://example.com/a.png"],
            "tool_options": {"size": "1024x1024"},
        },
    ) == chatgpt_oauth_image_request(
        "cat",
        "gpt-5.4",
        instructions="You are Codex, a coding agent. Help the user understand, modify, test, and review code in their workspace. Follow the user's instructions, use tools when needed, and communicate concise progress and verification.",
        image_urls=["https://example.com/a.png"],
        tool_options={"size": "1024x1024"},
    )
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "ocr_mistral",
            "body": {"document_url": "https://example.com/a.pdf", "pages": [0, 1]},
            "model": "mistral-ocr-latest",
        },
    ) == mistral_ocr_request(
        {"document_url": "https://example.com/a.pdf", "pages": [0, 1]},
        model="mistral-ocr-latest",
    )
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "ocr_gemini",
            "body": {
                "document_url": "https://example.com/a.pdf",
                "output_format": "json",
            },
        },
    ) == gemini_ocr_request(
        {"document_url": "https://example.com/a.pdf", "output_format": "json"}
    )
    assert _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "ocr_vision_chat",
            "body": {"image_url": "https://example.com/a.png"},
            "model": "gpt-4o",
        },
    ) == vision_chat_ocr_request(
        {"image_url": "https://example.com/a.png"}, model="gpt-4o"
    )
    assert _run_cli(
        ["media-translate-response", "--stdin"],
        {
            "kind": "mistral_images_answer",
            "created": 123,
            "body_b64": png_b64,
        },
    ) == json.loads(images_answer(created=123, data=png))


def test_adapter_build_request_body_and_multipart_parity() -> None:
    png = _make_image_bytes("PNG", 12, 12)
    png_b64 = base64.b64encode(png).decode("ascii")
    wav = pcm_to_wav(b"\x01\x02" * 400, 16000, 1)

    # 1. Multipart wire body exact byte-for-byte parity (with shared boundary)
    py_up = _make_upload("image", 'cat"\n.png', "image/png", png)
    py_mp = MultipartBody.build([("model", "gpt-image-1"), ("prompt", "fix")], (py_up,))

    async def _collect_mp() -> bytes:
        chunks = [chunk async for chunk in py_mp.stream()]
        return b"".join(chunks)

    import asyncio

    py_mp_bytes = asyncio.run(_collect_mp())
    rust_mp = _run_cli(
        ["media-translate-request", "--stdin"],
        {
            "kind": "multipart",
            "boundary_override": py_mp.boundary,
            "fields": [
                {"name": "model", "value": "gpt-image-1"},
                {"name": "prompt", "value": "fix"},
            ],
            "uploads": [
                {
                    "field": "image",
                    "filename": 'cat"\n.png',
                    "content_type": "image/png",
                    "data_b64": png_b64,
                }
            ],
        },
    )
    assert rust_mp["spec"]["content_type"] == py_mp.content_type
    assert rust_mp["spec"]["content_length"] == py_mp.content_length
    assert base64.b64decode(rust_mp["body_b64"]) == py_mp_bytes

    # 2. Adapter dispatch parity across wire shapes
    cases: list[tuple[MediaSurface, MediaAttempt, dict[str, Any]]] = [
        (
            image_generation_surface(),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaRail.IMAGE,
                "openai",
                "gpt-image-1",
                {"prompt": "robot", "size": "1024x1024"},
                stream=True,
            ),
            {},
        ),
        (
            image_edit_surface(encoding=MEDIA_ENCODING_JSON),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_EDIT,
                MediaRail.IMAGE,
                "prov",
                "edit-m",
                {"prompt": "edit"},
                uploads=(_make_upload("image", "a.png", "image/png", png),),
            ),
            {},
        ),
        (
            speech_surface(),
            _make_attempt(
                MEDIA_OPERATION_SPEECH,
                MediaRail.TTS,
                "openai",
                "tts-1",
                {"input": "hi", "voice": "alloy", "stream_format": "sse"},
            ),
            {},
        ),
        (
            transcription_surface(encoding=MEDIA_ENCODING_JSON),
            _make_attempt(
                MEDIA_OPERATION_TRANSCRIBE,
                MediaRail.ASR,
                "prov",
                "asr-1",
                {"language": "en"},
                uploads=(_make_upload("file", "a.wav", "audio/wav", wav),),
            ),
            {},
        ),
        (
            video_surfaces(
                encoding=MEDIA_ENCODING_JSON, renames=(("seconds", "duration"),)
            )[0],
            _make_attempt(
                MEDIA_OPERATION_VIDEO_CREATE,
                MediaRail.VIDEO,
                "prov",
                "vid-1",
                {"prompt": "ocean", "seconds": "8", "flag": "true"},
                multipart=True,
            ),
            {},
        ),
        (
            gemini_speech_surface(),
            _make_attempt(
                MEDIA_OPERATION_SPEECH,
                MediaRail.TTS,
                "gemini",
                "gemini-2.5-flash-tts",
                {"input": "hello", "voice": GEMINI_TTS_VOICES[0], "speed": 1.25},
            ),
            {},
        ),
        (
            gemini_transcription_surface(),
            _make_attempt(
                MEDIA_OPERATION_TRANSCRIBE,
                MediaRail.ASR,
                "gemini",
                "gemini-2.5-flash",
                {"language": "fr", "temperature": 0.2},
                uploads=(_make_upload("file", "a.wav", "audio/wav", wav),),
            ),
            {},
        ),
        (
            gemini_translation_surface(),
            _make_attempt(
                MEDIA_OPERATION_TRANSLATE,
                MediaRail.ASR,
                "gemini",
                "gemini-2.5-flash",
                {"prompt": "ignored"},
                uploads=(_make_upload("file", "a.wav", "audio/wav", wav),),
            ),
            {},
        ),
        (
            nim_riva_asr_surface(),
            _make_attempt(
                MEDIA_OPERATION_TRANSCRIBE,
                MediaRail.ASR,
                "nvidia_nim",
                "parakeet",
                {"language": "en", "temperature": 0.1},
                uploads=(_make_upload("file", "a.wav", "audio/wav", wav),),
            ),
            {},
        ),
        (
            mistral_image_tool_surface(),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaRail.IMAGE,
                "mistral",
                "mistral-large",
                {"prompt": "cat", "n": 2},
            ),
            {},
        ),
        (
            chatgpt_oauth_image_generation_surface(),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaRail.IMAGE,
                "chatgpt_oauth",
                "gpt-5.4",
                {"prompt": "cat", "size": "1024x1024", "n": 1},
            ),
            {},
        ),
        (
            openrouter_image_generation_surface(),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaRail.IMAGE,
                "openrouter",
                "img-m",
                {"prompt": "cat", "size": "1280x720"},
            ),
            {},
        ),
        (
            gemini_generate_content_image_surface(),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaRail.IMAGE,
                "gemini",
                "gemini-image",
                {"prompt": "cat", "size": "1024x1024"},
            ),
            {},
        ),
        (
            gemini_predict_image_surface(),
            _make_attempt(
                MEDIA_OPERATION_IMAGE_GENERATE,
                MediaRail.IMAGE,
                "gemini",
                "imagen",
                {"prompt": "cat", "n": 2, "size": "1792x1024"},
            ),
            {},
        ),
        (
            gemini_veo_lro_surfaces()[0],
            _make_attempt(
                MEDIA_OPERATION_VIDEO_CREATE,
                MediaRail.VIDEO,
                "gemini",
                "veo",
                {"prompt": "wave", "size": "1280x720", "seconds": "8", "seed": "42"},
            ),
            {},
        ),
        (
            ocr_surface(),
            _make_attempt(
                MEDIA_OPERATION_OCR,
                MediaRail.OCR,
                "mistral",
                "mistral-ocr",
                {
                    "document_url": "https://example.com/a.pdf",
                    "pages": "0, 1",
                    "include_image_base64": "true",
                },
                multipart=True,
            ),
            {},
        ),
        (
            gemini_ocr_surface(),
            _make_attempt(
                MEDIA_OPERATION_OCR,
                MediaRail.OCR,
                "gemini",
                "gemini-2.5-flash",
                {"prompt": "OCR it", "output_format": "json"},
                uploads=(_make_upload("file", "doc.png", "image/png", png),),
            ),
            {},
        ),
        (
            vision_ocr_chat_surface(),
            _make_attempt(
                MEDIA_OPERATION_OCR,
                MediaRail.OCR,
                "openai",
                "gpt-4o",
                {"prompt": "OCR it"},
                uploads=(
                    _make_upload("file", "doc.pdf", "application/pdf", b"%PDF-1.4"),
                ),
            ),
            {},
        ),
    ]

    for surface, attempt, extra in cases:
        py_wire = build_request_body(surface, attempt)
        uploads_payload = []
        for u in attempt.request.uploads:
            u.file.seek(0)
            raw_u = u.file.read()
            u.file.seek(0)
            uploads_payload.append(
                {
                    "field": u.field,
                    "filename": u.filename,
                    "content_type": u.content_type,
                    "data_b64": base64.b64encode(raw_u).decode("ascii"),
                }
            )
        rust_wire = _run_cli(
            ["media-translate-request", "--stdin"],
            {
                "kind": "adapter",
                "surface": _surface_dict(surface),
                "request": {
                    "operation": attempt.request.operation,
                    "provider_model": attempt.resolved.provider_model,
                    "body": dict(attempt.request.body),
                    "stream": attempt.request.stream,
                    "uploads": uploads_payload,
                    "multipart": attempt.request.multipart,
                    "encoding_override": attempt.encoding_override,
                },
                **extra,
            },
        )
        py_effective_json = (
            py_wire.json
            if py_wire.json is not None
            else (
                json.loads(py_wire.encoded.decode("utf-8"))
                if py_wire.encoded is not None
                else None
            )
        )
        assert rust_wire["json"] == py_effective_json, (
            f"json mismatch for {surface.shape}"
        )
        assert tuple(rust_wire["not_forwarded"]) == py_wire.not_forwarded
        assert tuple(rust_wire["adaptations"]) == py_wire.adaptations
        if surface.shape == nim_riva_asr_surface().shape:
            assert "Python-side" in (rust_wire.get("transport_note") or "")


# ---------------------------------------------------------------------------
# 3. Rails, Capabilities, Endpoint Ladder & Pinned Job Routing Parity
# ---------------------------------------------------------------------------


def test_rails_capabilities_endpoint_ladder_and_pinned_job_parity() -> None:
    # 1. Rail routing parity
    settings = Settings.model_construct(
        model_image="openai/gpt-image-1",
        model_image_fallbacks="gemini/imagen-3, unknown_prov/foo",
        model_image_paused="gemini/imagen-3",
    )
    router = MediaRouter(settings)
    py_plan = router.plan(
        MediaRequest(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            rail=MediaRail.IMAGE,
            model="mcc/image",
        )
    )
    rust_plan = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "rail_plan",
            "rail": "image",
            "requested_model": "mcc/image",
            "rail_config": {
                "model": settings.model_image,
                "fallbacks": settings.model_image_fallbacks,
                "paused": settings.model_image_paused,
            },
            "known_providers": ["openai", "gemini", "mistral"],
        },
    )
    assert rust_plan["ok"] is True
    assert [c["provider_model_ref"] for c in rust_plan["candidates"]] == list(
        py_plan.model_refs()
    )
    assert set(rust_plan["paused_refs"]) == set(py_plan.paused_refs)

    # Pinning a ref not on rail -> 400
    with pytest.raises(MediaModelNotOnRail):
        router.plan(
            MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                rail=MediaRail.IMAGE,
                model="mistral/mistral-large",
            )
        )
    rust_400 = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "rail_plan",
            "rail": "image",
            "requested_model": "mistral/mistral-large",
            "rail_config": {
                "model": settings.model_image,
                "fallbacks": settings.model_image_fallbacks,
            },
            "known_providers": ["openai", "gemini", "mistral"],
        },
    )
    assert rust_400["ok"] is False
    assert rust_400["status_code"] == 400

    # Empty rail -> 404
    empty_router = MediaRouter(
        Settings.model_construct(
            model_image="",
            model_image_fallbacks="",
            model_image_paused="",
        )
    )
    with pytest.raises(MediaRailNotConfigured):
        empty_router.plan(
            MediaRequest(
                operation=MEDIA_OPERATION_IMAGE_GENERATE, rail=MediaRail.IMAGE, model=""
            )
        )
    rust_404 = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "rail_plan",
            "rail": "image",
            "requested_model": "",
            "rail_config": {"model": ""},
            "known_providers": ["openai"],
        },
    )
    assert rust_404["ok"] is False
    assert rust_404["status_code"] == 404

    # 2. Capabilities + Endpoint Ladder parity
    surfaces = (
        image_generation_surface(),
        gemini_generate_content_image_surface(),
        gemini_predict_image_surface(),
    )
    row_dict = {
        "supportedGenerationMethods": ["generateContent", "predict"],
        "supported_formats": ["png", "jpeg"],
    }
    py_info = ProviderModelInfo(
        model_id="img-1",
        declared=ProviderModelDeclaration(
            modalities=DeclaredModalities(inputs=("text",), outputs=("image",)),
        ),
        supported_parameters=frozenset({"prompt", "size"}),
        published_row=json.dumps(row_dict),
    )
    py_cap = resolve_media_capability_profile(
        "gemini/img-1",
        MediaCapabilityInputs(
            provider_info=py_info,
            surfaces=surfaces,
            openrouter_live=LiveModel(
                slugs=("img-1",),
                match=LIVE_MATCH_EXACT,
                supported_parameters=frozenset({"prompt"}),
            ),
            litellm_entry=LiteLLMModel(
                modalities=LiteLLMStatement(
                    value=DeclaredModalities(inputs=("text",), outputs=("image",)),
                    key="img-1",
                    match="exact",
                ),
            ),
            provider_list_as_of="2026-10-01",
        ),
    )
    rust_cap_inputs = {
        "provider_info": {
            "modalities": {"inputs": ["text"], "outputs": ["image"]},
            "supported_parameters": ["prompt", "size"],
            "published_row": row_dict,
        },
        "surfaces": [_surface_dict(s) for s in surfaces],
        "provider_list_as_of": "2026-10-01",
    }
    rust_cap = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "capabilities",
            "target_ref": "gemini/img-1",
            "capability_inputs": rust_cap_inputs,
        },
    )
    assert set(rust_cap["operations"]) == set(py_cap.operations)
    assert rust_cap["sync_mode"] == py_cap.sync_mode
    assert rust_cap["accepted_formats"] == list(py_cap.accepted_formats or ())
    assert set(rust_cap["supported_generation_methods"]) == set(
        py_cap.supported_generation_methods
    )

    # Endpoint ladder with overrides + learned refusal + measured entry
    ov_doc_raw = {
        "models": {
            "gemini/img-1": {
                "image_generate": {
                    "preferred_surface": MEDIA_SHAPE_GEMINI_PREDICT_IMAGE
                }
            }
        }
    }
    py_overrides = media_overrides_from_document(ov_doc_raw)
    learned = [
        {
            "provider_id": "gemini",
            "model_id": "img-1",
            "fact_kind": "media_endpoint_refused",
            "detail": f"{MEDIA_OPERATION_IMAGE_GENERATE}:{MEDIA_SHAPE_GEMINI_PREDICT_IMAGE}",
            "value": True,
        }
    ]
    measured = MeasuredMediaEndpointSet(
        entries={
            (
                "gemini",
                "img-1",
                MEDIA_OPERATION_IMAGE_GENERATE,
            ): MeasuredMediaEndpointEntry(
                surface_key=MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
                measured_at="2026-10-10",
            )
        }
    )
    py_ladder = resolve_media_endpoint_ladder(
        "gemini/img-1",
        MEDIA_OPERATION_IMAGE_GENERATE,
        surfaces=surfaces,
        capability_profile=py_cap,
        overrides=py_overrides,
        learned_facts=learned,
        measured=measured,
    )
    rust_ladder = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "ladder",
            "target_ref": "gemini/img-1",
            "operation": MEDIA_OPERATION_IMAGE_GENERATE,
            "surfaces": [_surface_dict(s) for s in surfaces],
            "capability_inputs": rust_cap_inputs,
            "overrides_document": ov_doc_raw,
            "learned_facts": learned,
            "measured": [
                {
                    "provider_id": "gemini",
                    "model_id": "img-1",
                    "operation": MEDIA_OPERATION_IMAGE_GENERATE,
                    "surface_key": MEDIA_SHAPE_GEMINI_GENERATE_CONTENT_IMAGE,
                    "measured_at": "2026-10-10",
                }
            ],
        },
    )
    assert [c["surface"]["shape"] for c in rust_ladder["candidates"]] == [
        c.surface.shape for c in py_ladder.candidates
    ]
    assert [c["refused"] for c in rust_ladder["candidates"]] == [
        c.refused for c in py_ladder.candidates
    ]
    assert py_ladder.winner is not None
    assert rust_ladder["winner"]["surface"]["shape"] == py_ladder.winner.surface.shape

    # 3. PinnedMediaClient routing metadata + job_path parity
    v_surfaces = video_surfaces(
        content="videos/{id}/content",
        content_query=("variant",),
        delete="videos/{id}",
    )
    rust_pinned = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "pinned_job_target",
            "provider_id": "openai",
            "base_url": "https://api.openai.com/v1",
            "surfaces": [_surface_dict(s) for s in v_surfaces],
            "operation": MEDIA_OPERATION_VIDEO_CONTENT,
            "upstream_id": "vid_123",
            "query": {"variant": "thumbnail", "ignored": "x"},
        },
    )
    assert rust_pinned["ok"] is True
    assert rust_pinned["target"]["method"] == "GET"
    assert (
        rust_pinned["target"]["url"]
        == "https://api.openai.com/v1/videos/vid_123/content"
    )
    assert rust_pinned["target"]["query_params"] == {"variant": "thumbnail"}
    assert rust_pinned["target"]["auth"] is True

    rust_del = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "pinned_job_target",
            "provider_id": "openai",
            "base_url": "https://api.openai.com/v1",
            "surfaces": [_surface_dict(s) for s in v_surfaces],
            "operation": MEDIA_OPERATION_VIDEO_DELETE,
            "upstream_id": "vid_123",
        },
    )
    assert rust_del["target"]["method"] == "DELETE"

    # External CDN URL: auth=False
    rust_cdn = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "pinned_job_target",
            "provider_id": "openai",
            "base_url": "https://api.openai.com/v1",
            "surfaces": [_surface_dict(s) for s in v_surfaces],
            "operation": "",
            "upstream_id": "vid_123",
            "result_url": "https://cdn.otherhost.com/video.mp4",
        },
    )
    assert rust_cdn["target"]["auth"] is False

    # job_path parity for Veo
    veo_retrieve = gemini_veo_lro_surfaces()[1]
    rust_path = _run_cli(
        ["media-endpoint-ladder", "--stdin"],
        {
            "mode": "paths",
            "path": veo_retrieve.path,
            "upstream_id": "op-abc",
            "base_url": "https://generativelanguage.googleapis.com",
        },
    )
    assert rust_path["job_path"] == job_path(veo_retrieve.path, "op-abc")


# ---------------------------------------------------------------------------
# 4. Refusal Classification, Recovery & Video Job Polling State Machine Parity
# ---------------------------------------------------------------------------


def test_refusal_classification_recovery_and_video_job_parity() -> None:
    err_body = json.dumps(
        {
            "error": {
                "param": "size",
                "message": "size is not supported; size must be one of 1024x1024, 1536x1024",
            }
        }
    ).encode("utf-8")
    py_refs = param_refusals(400, err_body, sent={"size", "prompt"})
    py_enums = parse_param_enum_refusal(400, err_body, sent={"size", "prompt"})

    surface = image_generation_surface()
    attempt = _make_attempt(
        MEDIA_OPERATION_IMAGE_GENERATE,
        MediaRail.IMAGE,
        "prov",
        "m1",
        {"prompt": "cat", "size": "1792x1024"},
    )
    req = httpx.Request("POST", "https://example.com/v1/images/generations")
    resp = httpx.Response(400, content=err_body, request=req)
    http_err = httpx.HTTPStatusError("400", request=req, response=resp)
    py_step = retry_plan_on_media_failure(
        http_err,
        surface=surface,
        candidate_ladder=None,
        tried_shapes=(),
        mode="lossless",
        approximate_mapping=False,
        current_body=dict(attempt.request.body),
        attempt=attempt,
    )
    assert py_step is not None

    rust_classify = _run_cli(
        ["media-classify-refusal", "--stdin"],
        {
            "status_code": 400,
            "body": err_body.decode("utf-8"),
            "operation": MEDIA_OPERATION_IMAGE_GENERATE,
            "sent_fields": ["size", "prompt"],
            "surface": _surface_dict(surface),
            "mode": "lossless",
            "approximate_mapping": False,
            "current_body": dict(attempt.request.body),
        },
    )
    assert len(rust_classify["refusals"]) == len(py_refs)
    assert rust_classify["refusals"][0]["field"] == py_refs[0].field
    assert rust_classify["enum_refusals"][0]["allowed"] == list(py_enums[0].allowed)
    assert rust_classify["should_bench_credential"] is False
    assert rust_classify["verdict"] == "param_recovery"
    assert rust_classify["recovery_step"]["body"] == py_step.body
    assert tuple(rust_classify["recovery_step"]["adaptations"]) == py_step.adaptations

    # Surface-shaped + encoding refusal parity
    enc_body = b'{"error":{"message":"multipart/form-data is not supported, send application/json"}}'
    assert (
        is_media_encoding_refusal(400, enc_body, sent_encoding="multipart")
        == "multipart"
    )
    assert is_media_surface_shaped_failure(404, b"not found") is True

    rust_enc = _run_cli(
        ["media-classify-refusal", "--stdin"],
        {
            "status_code": 400,
            "body": enc_body.decode("utf-8"),
            "operation": MEDIA_OPERATION_IMAGE_EDIT,
            "sent_encoding": "multipart",
            "surface": _surface_dict(image_edit_surface()),
            "current_body": {"prompt": "edit"},
        },
    )
    assert rust_enc["encoding_refused"] == "multipart"
    assert rust_enc["should_bench_credential"] is False
    assert rust_enc["verdict"] == "encoding_fallback"
    assert rust_enc["recovery_step"]["encoding_override"] == "json"

    # Preflight parity
    learned = [
        {
            "provider_id": "prov",
            "model_id": "m1",
            "fact_kind": "media_param_refused",
            "detail": f"{MEDIA_OPERATION_IMAGE_GENERATE}:response_format",
            "value": True,
        }
    ]
    py_pre_attempt, py_pre_adapt = apply_media_preflight(
        _make_attempt(
            MEDIA_OPERATION_IMAGE_GENERATE,
            MediaRail.IMAGE,
            "prov",
            "m1",
            {"prompt": "cat", "response_format": "b64_json"},
        ),
        surface,
        learned_facts=learned,
    )
    rust_pre = _run_cli(
        ["media-classify-refusal", "--stdin"],
        {
            "action": "preflight",
            "provider_id": "prov",
            "model_id": "m1",
            "model_ref": "prov/m1",
            "operation": MEDIA_OPERATION_IMAGE_GENERATE,
            "body": {"prompt": "cat", "response_format": "b64_json"},
            "surface": _surface_dict(surface),
            "learned_facts": learned,
        },
    )
    assert rust_pre["body"] == dict(py_pre_attempt.request.body)
    assert tuple(rust_pre["adaptations"]) == py_pre_adapt

    # Video job polling & normalization parity
    for raw_s in (
        "pending",
        "submitted",
        "processing",
        "running",
        "succeeded",
        "cancelled",
        "weird",
    ):
        rust_s = _run_cli(
            ["media-video-job", "--stdin"],
            {"mode": "normalise_status", "raw_status": raw_s},
        )
        assert rust_s["status"] == normalise_status(raw_s)

    veo_done_body = json.dumps(
        {
            "name": "operations/op-999",
            "done": True,
            "metadata": {"progress": 100},
            "response": {
                "generateVideoResponse": {
                    "generatedSamples": [
                        {"video": {"uri": "https://storage.example/v.mp4"}}
                    ]
                }
            },
        }
    ).encode("utf-8")
    py_parsed_job = parse_job(veo_done_body)
    assert py_parsed_job is not None
    stored_job = {
        "job_id": "video_0123456789abcdef0123456789abcdef",
        "provider": "gemini",
        "model": "veo-2.0",
        "requested_model": "gemini/veo-2.0",
        "status": "queued",
        "progress": 0,
        "created_at": 1700000000,
    }
    rust_eval = _run_cli(
        ["media-video-job", "--stdin"],
        {
            "mode": "evaluate",
            "stored_job": stored_job,
            "upstream_body": veo_done_body.decode("utf-8"),
            "provider_surfaces": [_surface_dict(s) for s in gemini_veo_lro_surfaces()],
            "download_uri": "https://mcc.local/v1beta/files/video0123456789abcdef0123456789abcdef:download",
            "now_epoch": 1700000010.0,
            "elapsed_wait_seconds": 5.0,
            "wait_seconds": 30.0,
            "poll_interval_seconds": 5.0,
        },
    )
    assert rust_eval["status"] == "completed"
    assert rust_eval["is_terminal"] is True
    assert rust_eval["poll_action"] == "complete"
    assert rust_eval["content_strategy"] == "use_result_url"
    assert rust_eval["result_url"] == py_parsed_job.result_url

    py_video_obj = video_object(
        {**stored_job, "completed_at": 1700000010}, py_parsed_job
    )
    assert rust_eval["video_object"] == py_video_obj

    py_gem_op = gemini_operation(
        {**stored_job, "status": "completed"},
        download_uri="https://mcc.local/v1beta/files/video0123456789abcdef0123456789abcdef:download",
    )
    assert rust_eval["gemini_operation"] == py_gem_op

    jid = "video_0123456789abcdef0123456789abcdef"
    fid = file_id_for_job(jid)
    rust_fids = _run_cli(
        ["media-video-job", "--stdin"],
        {
            "mode": "file_id_helpers",
            "job_id": jid,
            "file_ref": f"https://mcc.local/v1beta/files/{fid}:download",
        },
    )
    assert rust_fids["file_id_for_job"] == fid
    assert rust_fids["job_id_for_file"] == job_id_for_file(
        f"https://mcc.local/v1beta/files/{fid}:download"
    )
