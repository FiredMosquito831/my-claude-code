"""Tests for PKG-5: dedicated Media Models tab, 14 capability_overrides & prefer_free_first."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from my_claude_code.config.media_overrides import (
    CAPABILITY_OVERRIDE_KEYS,
    load_media_overrides,
    reset_media_overrides_cache,
)
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app

REPO_ROOT = Path(__file__).resolve().parents[2]
ADMIN_JS = REPO_ROOT / "src" / "my_claude_code" / "api" / "admin_static" / "admin.js"
ADMIN_HTML = (
    REPO_ROOT / "src" / "my_claude_code" / "api" / "admin_static" / "index.html"
)
ADMIN_CSS = REPO_ROOT / "src" / "my_claude_code" / "api" / "admin_static" / "admin.css"


def _extract_js_func(source: str, name: str) -> str:
    marker = f"function {name}("
    start = source.find(marker)
    assert start != -1, f"{name} not found"
    brace = source.find("{", start)
    depth = 0
    for idx in range(brace, len(source)):
        if source[idx] == "{":
            depth += 1
        elif source[idx] == "}":
            depth -= 1
            if depth == 0:
                return source[start : idx + 1]
    raise AssertionError(f"Unclosed {name}")


def _extract_js_const(source: str, name: str) -> str:
    match = re.search(rf"const {name} = (\[.*?\n\]);", source, re.DOTALL)
    assert match is not None, f"const {name} not found"
    return match.group(0)


def test_media_models_tab_wiring_and_safety_bans() -> None:
    js = ADMIN_JS.read_text(encoding="utf-8")
    html = ADMIN_HTML.read_text(encoding="utf-8")
    css = ADMIN_CSS.read_text(encoding="utf-8")

    # Top-level view registered right beside Models with containerId: null.
    assert 'id: "media_models"' in js
    assert 'label: "Media Models"' in js
    assert 'id="view-media_models"' in html
    assert 'data-view="media_models"' in html
    assert 'if (activeView.id === "media_models") {' in js

    # Existing Models-page #section-media-models stays intact.
    assert 'id="section-media-models"' in html
    assert 'id="mediaModelsTable"' in html
    assert 'id="mediaProvidersTable"' in html

    # All 7 cohesive sections present in markup and SECTION_NAVIGATOR.
    for sec_id in (
        "mediaTabDiscovery",
        "mediaTabCapabilities",
        "mediaTabProtocol",
        "mediaTabOverrides",
        "mediaTabPricing",
        "mediaTabDiagnostics",
        "mediaTabRouting",
    ):
        assert f'id="{sec_id}"' in html, f"missing #{sec_id}"
        assert f'"#{sec_id}"' in js, f"missing #{sec_id} in SECTION_NAVIGATOR"

    # Auto-expand & count badge + prefer_free_first + editable preview params.
    assert '"prefer_free_first"' in js
    assert "detailsEl.open = true;" in js
    assert "badgeEl.textContent = `${count} active`;" in js
    assert "setSectionBadge(capDetails, capSummaryBadge, capCount);" in js
    assert "buildSamplePreviewParams(opSelect.value)" in js
    assert "params: sampleParams," in js

    # Hard safety bans.
    assert 'createElement("datalist")' not in js
    assert "createElement('datalist')" not in js
    assert '"hybrid"' not in js
    assert "'hybrid'" not in js
    media_start = js.index("const mediaModelsState = {")
    assert ".innerHTML" not in js[media_start:]
    assert ".outerHTML" not in js[media_start:]
    assert "insertAdjacentHTML(" not in js[media_start:]
    assert "document.write(" not in js[media_start:]

    # Key new CSS classes exist for layout/themes.
    for cls in (
        ".media-tab-workspace",
        ".media-tab-modality-strip",
        ".media-cap-grid",
        ".media-tab-rail-card",
        ".media-tab-jump-preview",
    ):
        assert cls in css, f"missing CSS rule {cls}"


def test_all_14_capability_override_keys_match_and_collect_cleanly() -> None:
    node = shutil.which("node")
    assert node is not None
    js = ADMIN_JS.read_text(encoding="utf-8")

    script = f"""
{_extract_js_const(js, "MEDIA_CAPABILITY_OVERRIDE_KEYS")}
{_extract_js_const(js, "MEDIA_CAPABILITY_LIST_SPECS")}
{_extract_js_func(js, "mediaParseCsvList")}
{_extract_js_func(js, "mediaParsePositiveNumberList")}
{_extract_js_func(js, "mediaCollectCapabilityOverrides")}
const ok = mediaCollectCapabilityOverrides({{
  sync_mode: "async_job",
  enc_json: true,
  enc_multipart: true,
  supports_streaming: "true",
  supports_mask: "false",
  max_input_images: "4",
  accepted_durations: "5, 10",
  operations: "image_generate, image_edit",
  accepted_formats: "png, webp",
  accepted_voices: "alloy, nova",
  accepted_sizes: "1024x1024",
  accepted_aspect_ratios: "1:1, 16:9",
  accepted_resolutions: "720p, 1080p",
  required_params: "prompt",
  refused_params: "seed",
}}, {{ future_key: "kept" }});
const badMax = mediaCollectCapabilityOverrides({{ max_input_images: "0" }}, {{}});
const badDur = mediaCollectCapabilityOverrides({{ accepted_durations: "5, -2" }}, {{}});
process.stdout.write(JSON.stringify({{
  keys: MEDIA_CAPABILITY_OVERRIDE_KEYS,
  ok,
  badMax,
  badDur,
}}));
"""
    proc = subprocess.run(
        [node, "-e", script], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout)
    assert set(out["keys"]) == CAPABILITY_OVERRIDE_KEYS
    assert len(out["keys"]) == 14
    collected = out["ok"]["value"]
    assert collected["sync_mode"] == "async_job"
    assert collected["accepts_encodings"] == ["json", "multipart"]
    assert collected["supports_streaming"] is True
    assert collected["supports_mask"] is False
    assert collected["max_input_images"] == 4
    assert collected["accepted_durations"] == [5, 10]
    assert collected["operations"] == ["image_generate", "image_edit"]
    assert collected["future_key"] == "kept"
    assert "error" in out["badMax"]
    assert "error" in out["badDur"]


def test_modality_filters_and_attribute_filters() -> None:
    node = shutil.which("node")
    assert node is not None
    js = ADMIN_JS.read_text(encoding="utf-8")

    script = f"""
{_extract_js_const(js, "MEDIA_TAB_MODALITIES")}
{_extract_js_func(js, "mediaRowOperations")}
{_extract_js_func(js, "mediaRowMatchesModality")}
{_extract_js_func(js, "mediaRowIsFree")}
{_extract_js_func(js, "mediaRowOverrideCount")}
{_extract_js_func(js, "mediaFilterRows")}
const rows = [
  {{
    model_ref: "together/flux:free",
    provider_id: "together",
    provider_name: "Together",
    placements: [{{ rail: "image", label: "Image" }}],
    declared: [{{ operation: "image_generate", path: "images/generations" }}],
    pricing: {{ state: "priced", label: "$0 free", usd: 0 }},
    overrides: {{ model: {{ image_generate: {{ capability_overrides: {{ supports_mask: true }} }} }} }},
    learned_facts: [{{ fact_kind: "media_param_refused" }}],
  }},
  {{
    model_ref: "open_router/google/veo-3",
    provider_id: "open_router",
    provider_name: "OpenRouter",
    placements: [{{ rail: "video", label: "Video" }}],
    declared: [{{ operation: "video_create", path: "videos" }}],
    pricing: {{ state: "unpriced", label: "unpriced" }},
    overrides: {{ model: {{}} }},
    learned_facts: [],
  }},
  {{
    model_ref: "groq/playai-tts",
    provider_id: "groq",
    provider_name: "Groq",
    placements: [{{ rail: "tts", label: "Speech" }}],
    declared: [{{ operation: "speech", path: "audio/speech" }}],
    pricing: {{ state: "priced", label: "$0.01 / 1k chars", usd: 0.01 }},
    overrides: {{ model: {{}} }},
    learned_facts: [],
  }},
  {{
    model_ref: "groq/whisper-large-v3",
    provider_id: "groq",
    provider_name: "Groq",
    placements: [{{ rail: "asr", label: "Transcription" }}],
    declared: [{{ operation: "transcribe", path: "audio/transcriptions" }}],
    pricing: {{ state: "unpriced" }},
    overrides: {{ model: {{}} }},
    learned_facts: [],
  }},
  {{
    model_ref: "mistral/mistral-ocr",
    provider_id: "mistral",
    provider_name: "Mistral",
    placements: [{{ rail: "ocr", label: "OCR" }}],
    declared: [{{ operation: "ocr", path: "ocr" }}],
    pricing: {{ state: "unpriced" }},
    overrides: {{ model: {{}} }},
    learned_facts: [],
  }},
  {{
    model_ref: "minimax/music-01",
    provider_id: "minimax",
    provider_name: "MiniMax",
    placements: [{{ rail: "audio_gen", label: "Music / SFX" }}],
    declared: [{{ operation: "music_generate", path: "music" }}],
    pricing: {{ state: "unpriced" }},
    overrides: {{ model: {{}} }},
    learned_facts: [],
  }},
  {{
    model_ref: "elevenlabs/sfx-v1",
    provider_id: "elevenlabs",
    provider_name: "ElevenLabs",
    placements: [{{ rail: "audio_gen", label: "Music / SFX" }}],
    declared: [{{ operation: "sfx_generate", path: "sfx" }}],
    pricing: {{ state: "unpriced" }},
    overrides: {{ model: {{}} }},
    learned_facts: [],
  }},
];
const byMod = {{}};
for (const [m] of MEDIA_TAB_MODALITIES) {{
  byMod[m] = mediaFilterRows(rows, {{ modality: m }}).map((r) => r.model_ref);
}}
process.stdout.write(JSON.stringify({{
  byMod,
  freeOnly: mediaFilterRows(rows, {{ freeOnly: true }}).map((r) => r.model_ref),
  overriddenOnly: mediaFilterRows(rows, {{ overriddenOnly: true }}).map((r) => r.model_ref),
  probedOnly: mediaFilterRows(rows, {{ probedOnly: true }}).map((r) => r.model_ref),
  byProvider: mediaFilterRows(rows, {{ providerFilter: "groq" }}).map((r) => r.model_ref),
  bySearch: mediaFilterRows(rows, {{ query: "veo-3" }}).map((r) => r.model_ref),
}}));
"""
    proc = subprocess.run(
        [node, "-e", script], check=True, capture_output=True, text=True
    )
    out = json.loads(proc.stdout)
    assert len(out["byMod"]["all"]) == 7
    assert out["byMod"]["image"] == ["together/flux:free"]
    assert out["byMod"]["video"] == ["open_router/google/veo-3"]
    assert out["byMod"]["tts"] == ["groq/playai-tts"]
    assert out["byMod"]["asr"] == ["groq/whisper-large-v3"]
    assert out["byMod"]["ocr"] == ["mistral/mistral-ocr"]
    assert out["byMod"]["music"] == ["minimax/music-01"]
    assert out["byMod"]["sfx"] == ["elevenlabs/sfx-v1"]
    assert out["freeOnly"] == ["together/flux:free"]
    assert out["overriddenOnly"] == ["together/flux:free"]
    assert out["probedOnly"] == ["together/flux:free"]
    assert out["byProvider"] == ["groq/playai-tts", "groq/whisper-large-v3"]
    assert out["bySearch"] == ["open_router/google/veo-3"]


def test_media_models_payload_driver_and_rail_metadata_and_14_key_roundtrip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    reset_media_overrides_cache()
    img_ref = "gemini/gemini-2.5-flash-image"
    settings = Settings.model_validate(
        {
            "GEMINI_API_KEY": "gm-" + "a" * 40,
            "MODEL_IMAGE": img_ref,
            "MODEL_IMAGE_PAUSED": img_ref,
        }
    )
    client = TestClient(create_test_app(settings), client=("127.0.0.1", 50000))

    # Save all 14 capability_overrides keys + policy.prefer_free_first.
    all_caps = {
        "operations": ["image_generate", "image_edit"],
        "sync_mode": "sync",
        "accepts_encodings": ["json"],
        "supports_streaming": False,
        "accepted_formats": ["png", "webp"],
        "accepted_voices": ["alloy"],
        "accepted_sizes": ["1024x1024"],
        "accepted_aspect_ratios": ["1:1", "16:9"],
        "accepted_resolutions": ["1k"],
        "accepted_durations": [5, 10],
        "supports_mask": True,
        "max_input_images": 3,
        "required_params": ["prompt"],
        "refused_params": ["seed"],
    }
    assert set(all_caps) == CAPABILITY_OVERRIDE_KEYS

    save_resp = client.post(
        "/admin/api/media/overrides",
        json={
            "modelRef": img_ref,
            "operation": "image_generate",
            "preferredSurface": None,
            "pinSurface": False,
            "paramDefaults": {"aspect_ratio": "1:1"},
            "unsetParams": ["response_format"],
            "capabilityOverrides": all_caps,
            "policy": {"prefer_free_first": True, "allow_paid": False},
        },
    )
    assert save_resp.status_code == 200, save_resp.text
    saved = load_media_overrides().for_model(img_ref)["image_generate"]
    assert dict(saved.capability_overrides) == all_caps
    assert saved.policy is not None
    assert saved.policy.prefer_free_first is True
    assert saved.policy.allow_paid is False

    # Verify additive metadata on rails, providers, and ladder candidates.
    resp = client.get("/admin/api/media/models")
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    img_rail = next(r for r in payload["rails"] if r["rail"] == "image")
    assert img_rail["primary"] == img_ref
    assert img_rail["paused_refs"] == [img_ref]
    gem_prov = next(p for p in payload["providers"] if p["provider_id"] == "gemini")
    assert "discovery_mode" in gem_prov
    assert "models_dev_bucket" in gem_prov
    assert "litellm_provider" in gem_prov
    row = next(m for m in payload["models"] if m["model_ref"] == img_ref)
    cand = row["endpoint_ladders"]["image_generate"]["candidates"][0]
    assert "driver_id" in cand
    assert "protocol_mode" in cand
    assert "auth_mode" in cand
    assert "input_media_transport" in cand
