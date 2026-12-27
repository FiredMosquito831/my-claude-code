"""MM-3 tests: extended media pricing ladder, OCR pages, exact tiers & OpenRouter scope."""

import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from my_claude_code.api.media_capture import MediaCapture
from my_claude_code.api.request_pricing import media_rate_cards, price_media
from my_claude_code.application.cost import MODE_AUTO, SOURCE_LITELLM, RateCard
from my_claude_code.application.media.request import (
    MediaRail,
    MediaRequest,
    MediaUpload,
)
from my_claude_code.application.media_cost import (
    MediaRateCard,
    MediaUsage,
    normalize_image_tier,
    normalize_video_resolution_tier,
    reported_image_tokens,
    resolve_media_cost,
    token_cost,
    unit_cost,
)
from my_claude_code.application.openrouter_live import LIVE_SOURCE
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_EDIT,
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_OCR,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_TRANSCRIBE,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_EDIT,
)
from my_claude_code.config.settings import Settings
from my_claude_code.core.media_outputs import GeneratedMedia, MediaOutputs
from my_claude_code.providers.runtime import litellm_prices as lp
from my_claude_code.providers.runtime import openrouter_catalogue as orc


def _seed_litellm(path: Path, index: dict[str, Any]) -> None:
    lp.write_litellm_cache(index, path)
    lp.reset_litellm_model_map_cache()


def _seed_openrouter(path: Path, rows: list[dict[str, Any]]) -> None:
    orc.write_openrouter_live_cache(rows, path)
    orc.reset_openrouter_live_cache()


def _png_bytes(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ OCR (D7a)


def test_ocr_pages_priced_and_is_empty_recognizes_per_page(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _seed_litellm(
        tmp_path / "cache" / "litellm-prices.json",
        {
            "mistral/mistral-ocr-latest": {
                "litellm_provider": "mistral",
                "mode": "ocr",
                "ocr_cost_per_page": 0.004,
                "annotation_cost_per_page": 0.005,
            }
        },
    )
    card = lp.litellm_media_card("mistral", "mistral-ocr-latest")
    assert card is not None
    assert card.is_empty is False
    assert card.per_page == pytest.approx(0.004)
    assert card.per_annotation_page == pytest.approx(0.005)

    # Directly verify per_page-only card is NOT dropped as empty.
    page_only = MediaRateCard(source=SOURCE_LITELLM, per_page=0.003)
    assert page_only.is_empty is False
    assert unit_cost(MediaUsage(operation=MEDIA_OPERATION_OCR, pages=7), page_only) == (
        pytest.approx(0.021)
    )

    cost, source = price_media(
        "mistral",
        "mistral-ocr-latest",
        MediaUsage(operation=MEDIA_OPERATION_OCR, pages=5),
        reported_usd=None,
        mode=MODE_AUTO,
        litellm_enabled=True,
    )
    assert (cost, source) == (pytest.approx(0.02), SOURCE_LITELLM)

    # Missing pages or zero pages stays unpriced.
    assert price_media(
        "mistral",
        "mistral-ocr-latest",
        MediaUsage(operation=MEDIA_OPERATION_OCR, pages=None),
        reported_usd=None,
        mode=MODE_AUTO,
        litellm_enabled=True,
    ) == (None, "unpriced")
    assert price_media(
        "mistral",
        "mistral-ocr-latest",
        MediaUsage(operation=MEDIA_OPERATION_OCR, pages=0),
        reported_usd=None,
        mode=MODE_AUTO,
        litellm_enabled=True,
    ) == (None, "unpriced")


# ------------------------------------------------------ Image tiers & pixels


def test_image_tiers_exact_match_never_falls_back(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _seed_litellm(
        tmp_path / "cache" / "litellm-prices.json",
        {
            "fal_ai/vendor/img-tiered": {
                "litellm_provider": "fal_ai",
                "output_cost_per_image_0.5K": 0.04,
                "output_cost_per_image_1K": 0.08,
                "output_cost_per_image_2K": 0.12,
                "output_cost_per_image_1024": 0.30,
            }
        },
    )
    card = lp.litellm_media_card("fal_ai", "vendor/img-tiered")
    assert card is not None
    assert card.is_empty is False
    assert card.per_image_by_tier == {
        "0.5K": 0.04,
        "1K": 0.08,
        "2K": 0.12,
        "1024": 0.30,
    }
    assert normalize_image_tier("2k") == "2K"
    assert normalize_image_tier("0.5k") == "0.5K"
    assert normalize_image_tier("1024") == "1024"
    assert normalize_image_tier("1024x1024") is None

    # Exact matches succeed.
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            images_out=2,
            resolution_tier="2k",
        ),
        card,
    ) == pytest.approx(0.24)
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            images_out=1,
            resolution_tier="1024",
        ),
        card,
    ) == pytest.approx(0.30)

    # Strict: "4K" is NOT on the card and must NOT fall back to "1K" or "2K"!
    assert (
        unit_cost(
            MediaUsage(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                images_out=1,
                resolution_tier="4K",
            ),
            card,
        )
        is None
    )
    # Unstated or non-tier dimension string must NOT guess a tier!
    assert (
        unit_cost(
            MediaUsage(
                operation=MEDIA_OPERATION_IMAGE_GENERATE,
                images_out=1,
                resolution_tier="1024x1024",
            ),
            card,
        )
        is None
    )
    assert (
        unit_cost(
            MediaUsage(operation=MEDIA_OPERATION_IMAGE_GENERATE, images_out=1), card
        )
        is None
    )


def test_image_pixels_and_input_image_cost(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _seed_litellm(
        tmp_path / "cache" / "litellm-prices.json",
        {
            "acme/pix-edit": {
                "litellm_provider": "acme",
                "output_cost_per_pixel": 1e-7,
                "input_cost_per_image": 0.015,
            }
        },
    )
    card = lp.litellm_media_card("acme", "pix-edit")
    assert card is not None
    assert card.is_empty is False
    # 1024 * 1024 * 1e-7 + 2 * 0.015
    cost = unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_IMAGE_EDIT,
            images_out=1,
            images_in=2,
            pixels_out=1024 * 1024,
        ),
        card,
    )
    assert cost == pytest.approx(1024 * 1024 * 1e-7 + 0.03)
    # Output rate missing input_image rate is still fine (no failure).
    out_only = MediaRateCard(source=SOURCE_LITELLM, per_pixel=1e-7)
    assert out_only.is_empty is False
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_IMAGE_EDIT,
            images_out=1,
            images_in=3,
            pixels_out=500_000,
        ),
        out_only,
    ) == pytest.approx(0.05)


# ------------------------------------------------------ Video tiers & edit


def test_video_second_tiers_clip_tiers_and_video_edit(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _seed_litellm(
        tmp_path / "cache" / "litellm-prices.json",
        {
            "dashscope/wan-vid": {
                "litellm_provider": "dashscope",
                "output_cost_per_second_480p": 0.04,
                "output_cost_per_second_720p": 0.08,
                "output_cost_per_second_1080p": 0.16,
                "output_cost_per_second_4k": 0.50,
            },
            "fal_ai/luma/clip": {
                "litellm_provider": "fal_ai",
                "output_cost_per_video_clip": {
                    "5s": {"540p": 0.15, "720p": 0.30},
                    "10s": {"720p": 0.90},
                },
            },
            "fal_ai/vendor/flat-vid": {
                "litellm_provider": "fal_ai",
                "output_cost_per_video": 0.40,
            },
        },
    )
    assert normalize_video_resolution_tier("720P") == "720p"
    assert normalize_video_resolution_tier("4K") == "4k"
    assert normalize_video_resolution_tier("1280x720") is None

    # Exact tier match for video_create AND video_edit.
    wan = lp.litellm_media_card("alibaba", "wan-vid")
    assert wan is not None and wan.is_empty is False
    assert wan.per_second_by_tier == {
        "480p": 0.04,
        "720p": 0.08,
        "1080p": 0.16,
        "4k": 0.50,
    }
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            output_video_seconds=5.0,
            resolution_tier="720P",
        ),
        wan,
    ) == pytest.approx(0.40)
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_VIDEO_EDIT,
            output_video_seconds=4.0,
            resolution_tier="1080p",
        ),
        wan,
    ) == pytest.approx(0.64)
    # Strict: unknown tier "768p" or missing tier must NOT guess!
    assert (
        unit_cost(
            MediaUsage(
                operation=MEDIA_OPERATION_VIDEO_CREATE,
                output_video_seconds=5.0,
                resolution_tier="768p",
            ),
            wan,
        )
        is None
    )
    assert (
        unit_cost(
            MediaUsage(
                operation=MEDIA_OPERATION_VIDEO_CREATE,
                output_video_seconds=5.0,
            ),
            wan,
        )
        is None
    )

    # Video clip nested (duration, res) exact match.
    clip = lp.litellm_media_card("fal_ai", "luma/clip")
    assert clip is not None and clip.is_empty is False
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            output_video_seconds=5.0,
            resolution_tier="720p",
        ),
        clip,
    ) == pytest.approx(0.30)
    assert (
        unit_cost(
            MediaUsage(
                operation=MEDIA_OPERATION_VIDEO_CREATE,
                output_video_seconds=8.0,
                resolution_tier="720p",
            ),
            clip,
        )
        is None
    )

    # Flat per-video rate multiplies clip count (1), NOT seconds!
    flat = lp.litellm_media_card("fal_ai", "vendor/flat-vid")
    assert flat is not None and flat.is_empty is False
    assert unit_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_VIDEO_CREATE,
            output_video_seconds=8.0,
        ),
        flat,
    ) == pytest.approx(0.40)


# -------------------------------------------- Speech / Transcript / Request


def test_output_character_audio_second_and_per_request() -> None:
    tts_card = MediaRateCard(
        source=SOURCE_LITELLM,
        per_output_character=0.0005,
    )
    assert tts_card.is_empty is False
    assert unit_cost(
        MediaUsage(operation=MEDIA_OPERATION_SPEECH, output_chars=20), tts_card
    ) == pytest.approx(0.01)

    asr_card = MediaRateCard(source=SOURCE_LITELLM, per_input_audio_second=0.002)
    assert asr_card.is_empty is False
    assert unit_cost(
        MediaUsage(operation=MEDIA_OPERATION_TRANSCRIBE, input_audio_seconds=10.0),
        asr_card,
    ) == pytest.approx(0.02)

    req_card = MediaRateCard(source=LIVE_SOURCE, per_request=0.04)
    assert req_card.is_empty is False
    # Only bills when requests is explicitly positive!
    assert unit_cost(MediaUsage(operation=MEDIA_OPERATION_SPEECH), req_card) is None
    assert unit_cost(
        MediaUsage(operation=MEDIA_OPERATION_SPEECH, requests=1.0), req_card
    ) == pytest.approx(0.04)


# --------------------------------------- Image tokens & standalone sub-rates


def test_reported_image_tokens_and_token_cost_accounting() -> None:
    assert reported_image_tokens({"output_tokens_details": {"image_tokens": 1120}}) == (
        None,
        1120,
    )
    assert reported_image_tokens({"input_token_details": {"image_tokens": 258}}) == (
        258,
        None,
    )

    # Standalone image-output token rate with NO text RateCard (e.g. OpenRouter flux/recraft).
    standalone = MediaRateCard(source=LIVE_SOURCE, output_image_token_price=0.00003)
    assert standalone.is_empty is False
    assert token_cost(
        MediaUsage(operation=MEDIA_OPERATION_IMAGE_GENERATE, output_image_tokens=1000),
        standalone,
    ) == pytest.approx(0.03)

    # With a text RateCard, itemized image tokens are carved out (no double billing).
    combined = MediaRateCard(
        source=LIVE_SOURCE,
        tokens=RateCard(source=LIVE_SOURCE, input_price=1e-6, output_price=2e-6),
        output_image_token_price=3e-5,
    )
    assert token_cost(
        MediaUsage(
            operation=MEDIA_OPERATION_IMAGE_GENERATE,
            tokens_in=100,
            tokens_out=1100,
            output_image_tokens=1000,
        ),
        combined,
    ) == pytest.approx(100 * 1e-6 + 100 * 2e-6 + 1000 * 3e-5)


# ------------------------------------------------ OpenRouter scoping & units


def test_openrouter_media_card_strict_scope_and_exact_units(
    monkeypatch, tmp_path: Path
) -> None:
    cache = tmp_path / "cache" / "openrouter-models.json"
    monkeypatch.setattr(orc, "openrouter_live_cache_path", lambda: cache)
    _seed_openrouter(
        cache,
        [
            {
                "id": "google/lyria-3-clip-preview",
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["text", "audio"],
                },
                "pricing": {
                    "prompt": "0",
                    "completion": "0",
                    "request": "0.04",
                },
            },
            {
                "id": "openai/gpt-audio",
                "architecture": {
                    "input_modalities": ["text", "audio"],
                    "output_modalities": ["text", "audio"],
                },
                "pricing": {
                    "prompt": "0.0000025",
                    "completion": "0.00001",
                    "audio": "0.000032",
                    "audio_output": "0.000064",
                    "input_audio_cache": "0.000003",
                },
            },
            {
                "id": "google/gemini-2.5-flash-image",
                "architecture": {
                    "input_modalities": ["text", "image"],
                    "output_modalities": ["image", "text"],
                },
                "pricing": {
                    "prompt": "0.0000003",
                    "completion": "0.0000025",
                    "image": "0.0000003",  # ambiguous key: NEVER billed
                    "image_output": "0.00003",  # USD / output image token
                    "image_token": "0.000009",  # mixed direction: metadata only
                },
            },
        ],
    )

    # Exact-unit check (zero 1e6 multiplication corruption!).
    lyria = orc.openrouter_live_media_card(
        "open_router", "google/lyria-3-clip-preview", cache
    )
    assert lyria is not None
    assert lyria.source == LIVE_SOURCE
    assert lyria.per_request == pytest.approx(0.04)

    gpt_audio = orc.openrouter_live_media_card("open_router", "openai/gpt-audio", cache)
    assert gpt_audio is not None
    assert gpt_audio.input_audio_price == pytest.approx(0.000032)
    assert gpt_audio.output_audio_price == pytest.approx(0.000064)

    gem_img = orc.openrouter_live_media_card(
        "open_router", "google/gemini-2.5-flash-image", cache
    )
    assert gem_img is not None
    assert gem_img.output_image_token_price == pytest.approx(0.00003)
    assert gem_img.per_image is None
    assert gem_img.per_input_image is None
    assert gem_img.input_image_token_price is None

    # Metadata-only keys live on LiveModel without guessing billing direction.
    stored = orc.openrouter_live_catalogue(
        Settings.model_validate({"MODEL_METADATA_OPENROUTER_LIVE": "true"}), cache
    )
    assert stored is not None
    live_gem = stored("open_router", "google/gemini-2.5-flash-image")
    assert live_gem is not None
    assert live_gem.image_token_price == pytest.approx(0.000009)
    live_audio = stored("open_router", "openai/gpt-audio")
    assert live_audio is not None
    assert live_audio.input_audio_cache_price == pytest.approx(0.000003)

    # STRICT open_router exact-slug scope: other providers & non-exact matches -> None!
    assert orc.openrouter_live_media_card("openai", "openai/gpt-audio", cache) is None
    assert (
        orc.openrouter_live_media_card("google", "gemini-2.5-flash-image", cache)
        is None
    )
    assert orc.openrouter_live_media_card("open_router", "gpt-audio", cache) is None
    assert (
        orc.openrouter_live_media_card(
            "open_router", "google/lyria-3-clip-preview:free", cache
        )
        is None
    )

    # Toggle respected in media_rate_cards.
    assert (
        media_rate_cards(
            "open_router",
            "google/lyria-3-clip-preview",
            litellm_enabled=False,
            openrouter_live_enabled=False,
        )
        == ()
    )
    (card,) = media_rate_cards(
        "open_router",
        "google/lyria-3-clip-preview",
        litellm_enabled=False,
        openrouter_live_enabled=True,
    )
    assert (card.source, card.per_request) == (LIVE_SOURCE, 0.04)


# ------------------------------------------- Decoupling (PR-D4) & IV.16


def test_cost_source_litellm_disabled_ignores_all_new_media_rates(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _seed_litellm(
        tmp_path / "cache" / "litellm-prices.json",
        {
            "mistral/ocr-1": {
                "litellm_provider": "mistral",
                "ocr_cost_per_page": 0.003,
            },
            "fal_ai/v1": {
                "litellm_provider": "fal_ai",
                "output_cost_per_second_720p": 0.09,
            },
            "fal_ai/i1": {
                "litellm_provider": "fal_ai",
                "output_cost_per_image_2K": 0.12,
                "output_cost_per_pixel": 1e-7,
            },
        },
    )
    settings = Settings.model_validate(
        {
            "MODEL_METADATA_LITELLM_ENABLED": "true",
            "COST_SOURCE_LITELLM_ENABLED": "false",
        }
    )
    # Metadata is on, billing is off -> strictly unpriced!
    assert settings.model_metadata_litellm_enabled is True
    assert settings.cost_source_litellm_enabled is False
    assert (
        media_rate_cards(
            "mistral", "ocr-1", litellm_enabled=settings.cost_source_litellm_enabled
        )
        == ()
    )
    assert (
        media_rate_cards(
            "fal_ai", "v1", litellm_enabled=settings.cost_source_litellm_enabled
        )
        == ()
    )
    assert (
        media_rate_cards(
            "fal_ai", "i1", litellm_enabled=settings.cost_source_litellm_enabled
        )
        == ()
    )


def test_zero_negative_bool_and_non_finite_rates_are_unpriced(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    _seed_litellm(
        tmp_path / "cache" / "litellm-prices.json",
        {
            "acme/bad-rates": {
                "litellm_provider": "acme",
                "ocr_cost_per_page": 0.0,
                "output_cost_per_pixel": -1e-7,
                "output_cost_per_image_1K": True,
                "output_cost_per_second_720p": 0,
                "output_cost_per_video": -0.5,
                "input_cost_per_request": 0.0,
            }
        },
    )
    assert lp.litellm_media_card("acme", "bad-rates") is None
    bad_card = MediaRateCard(
        source=SOURCE_LITELLM,
        per_page=0.0,
        per_pixel=-1.0,
        per_image_by_tier={"1K": 0.0},
        per_second_by_tier={"720p": -0.1},
    )
    assert bad_card.is_empty is True
    res = resolve_media_cost(
        reported_usd=None,
        usage=MediaUsage(operation=MEDIA_OPERATION_OCR, pages=3),
        cards=(bad_card,),
    )
    assert res.cost_usd is None
    assert res.cost_source == "unpriced"


# ----------------------------------------- MediaCapture measured fields


def test_media_capture_populates_pixels_in_images_and_exact_tier(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    settings = Settings.model_validate(
        {
            "MCC_CONFIG_DIR": str(tmp_path),
            "COST_ESTIMATION_ENABLED": "true",
            "COST_SOURCE_LITELLM_ENABLED": "true",
        }
    )
    png = _png_bytes(64, 32)
    upload = MediaUpload(
        field="image",
        filename="in.png",
        content_type="image/png",
        size=len(png),
        sha256="a" * 64,
        file=io.BytesIO(png),
    )
    req = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_EDIT,
        rail=MediaRail.IMAGE,
        model="acme/pix",
        body={"resolution": "2k"},
        uploads=(upload,),
    )
    cap = MediaCapture(
        settings,
        request_id="req-mm3-1",
        endpoint="/v1/images/edits",
        request=req,
        headers={},
    )
    outputs = MediaOutputs(
        count=1,
        items=(GeneratedMedia(sha256="b" * 64, mime="image/png", data=png),),
        usage={"output_tokens_details": {"image_tokens": 512}},
    )
    written, pixels = cap._write_files(outputs)
    assert len(written) == 1
    assert pixels == 64 * 32

    usage = cap._media_usage("success", outputs, pixels_out=pixels)
    assert usage.images_out == 1
    assert usage.images_in == 1
    assert usage.pixels_out == 2048
    assert usage.resolution_tier == "2K"
    assert usage.output_image_tokens == 512
    assert usage.requests == 1.0

    # Failed request clears measured units & requests.
    failed = cap._media_usage("error", outputs, pixels_out=pixels)
    assert failed.images_out is None
    assert failed.images_in is None
    assert failed.pixels_out is None
    assert failed.resolution_tier is None
    assert failed.requests is None

    # Dimension string like "1024x1024" never becomes a guessed resolution tier.
    req_dim = MediaRequest(
        operation=MEDIA_OPERATION_IMAGE_GENERATE,
        rail=MediaRail.IMAGE,
        model="acme/pix",
        body={"size": "1024x1024"},
    )
    cap_dim = MediaCapture(
        settings,
        request_id="req-mm3-2",
        endpoint="/v1/images/generations",
        request=req_dim,
        headers={},
    )
    assert (
        cap_dim._media_usage("success", outputs, pixels_out=2048).resolution_tier
        is None
    )
