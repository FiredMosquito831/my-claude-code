"""Integrity checks for Media Inspector v2 Save/Preview/Forget (PKG-1: N-C2, N-C9).

Runs pure ``node`` (no jsdom harness) to stay outside ``test_jsdom_ci_contract.py``.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from my_claude_code.config.media_overrides import (
    EMPTY_MEDIA_OVERRIDES,
    MediaOperationOverride,
    MediaPolicyOverride,
    load_media_overrides,
    reset_media_overrides_cache,
    save_media_overrides,
    with_media_override,
)
from my_claude_code.config.settings import Settings
from tests.api.support import create_test_app

REPO_ROOT = Path(__file__).resolve().parents[2]
ADMIN_JS = REPO_ROOT / "src" / "my_claude_code" / "api" / "admin_static" / "admin.js"


def _extract_js_function(source: str, func_name: str) -> str:
    marker = f"function {func_name}("
    start = source.find(marker)
    assert start != -1, f"{func_name} not found in admin.js"
    brace_start = source.find("{", start)
    assert brace_start != -1
    depth = 0
    for idx in range(brace_start, len(source)):
        ch = source[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[start : idx + 1]
    raise AssertionError(f"Unclosed brace for {func_name}")


def test_nc9_media_find_matching_fact_requires_exact_identity_and_detail() -> None:
    node = shutil.which("node")
    assert node is not None, "node is required for mediaFindMatchingFact unit test"
    source = ADMIN_JS.read_text(encoding="utf-8")
    func_src = _extract_js_function(source, "mediaFindMatchingFact")
    assert "fact_kind.toLowerCase().includes(" not in func_src

    script = f"""
{func_src}
const facts = [
  {{ provider_id: "gemini", model_id: "img-a", fact_kind: "media_input_mode_refused", detail: "image_generate:signed_url" }},
  {{ provider_id: "openai", model_id: "img-a", fact_kind: "media_param_refused", detail: "image_generate:size" }},
  {{ provider_id: "gemini", model_id: "img-b", fact_kind: "media_param_refused", detail: "image_generate:size" }},
  {{ provider_id: "gemini", model_id: "img-a", fact_kind: "media_param_refused", detail: "image_generate:size" }},
  {{ provider_id: "gemini", model_id: "*", fact_kind: "media_encoding_refused", detail: "image_generate:multipart" }},
];
const out = {{
  noSubstringOnKind: mediaFindMatchingFact(facts, "mode", {{ providerId: "gemini", modelId: "img-a" }}),
  exactMatch: mediaFindMatchingFact(facts, "size", {{ providerId: "gemini", modelId: "img-a", factKind: "media_param_refused" }}),
  wrongKind: mediaFindMatchingFact(facts, "size", {{ providerId: "gemini", modelId: "img-a", factKind: "media_encoding_refused" }}),
  providerWide: mediaFindMatchingFact(facts, "multipart", {{ providerId: "gemini", modelId: "img-a" }}),
  rawKeyMatch: mediaFindMatchingFact(facts, "ignored_label", {{ providerId: "gemini", modelId: "img-a", rawKey: "signed_url" }}),
  wrongProvider: mediaFindMatchingFact(facts, "multipart", {{ providerId: "openai", modelId: "img-a" }}),
}};
process.stdout.write(JSON.stringify(out));
"""
    proc = subprocess.run(
        [node, "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    out = json.loads(proc.stdout)
    assert out["noSubstringOnKind"] is None
    assert out["exactMatch"] == {
        "provider_id": "gemini",
        "model_id": "img-a",
        "fact_kind": "media_param_refused",
        "detail": "image_generate:size",
    }
    assert out["wrongKind"] is None
    assert out["providerWide"]["model_id"] == "*"
    assert out["rawKeyMatch"]["detail"] == "image_generate:signed_url"
    assert out["wrongProvider"] is None


def test_nc2_admin_js_preserves_hidden_fields_expands_details_and_sends_sample_params() -> (
    None
):
    source = ADMIN_JS.read_text(encoding="utf-8")
    assert "MEDIA_RENDERED_POLICY_KEYS" in source
    assert "capabilityOverrides: savedCapabilities" in source
    assert "policyExtra: cloneJsonObject(savedPolicyExtra)" in source
    assert "const capCollected = mediaCollectCapabilityOverrides(" in source
    assert "overrideBody.capabilityOverrides = capCollected.value;" in source
    assert "const policyObj = cloneJsonObject(currentSavedExtra.policyExtra);" in source
    assert "detailsEl.open = true;" in source
    assert "badgeEl.textContent = `${count} active`;" in source
    assert "buildSamplePreviewParams(opSelect.value)" in source
    assert "params: sampleParams," in source

    # Hard safety bans: datalist/"hybrid" across all of admin.js, and zero
    # HTML sinks inside the Media Inspector v2 block.
    assert 'createElement("datalist")' not in source
    assert "createElement('datalist')" not in source
    assert '"hybrid"' not in source
    assert "'hybrid'" not in source
    media_start = source.index("function mediaFindMatchingFact(")
    media_block = source[media_start:]
    assert re.search(r"\.(innerHTML|outerHTML)\s*=", media_block) is None
    assert "insertAdjacentHTML(" not in media_block
    assert "document.write(" not in media_block


def test_nc2_save_roundtrip_preserves_capability_overrides_and_prefer_free_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    reset_media_overrides_cache()
    img_ref = "gemini/gemini-2.5-flash-image"
    settings = Settings.model_validate(
        {
            "GEMINI_API_KEY": "gm-" + "a" * 40,
            "MODEL_IMAGE": img_ref,
        }
    )
    save_media_overrides(
        with_media_override(
            EMPTY_MEDIA_OVERRIDES,
            img_ref,
            "image_generate",
            MediaOperationOverride(
                capability_overrides={"max_input_images": 4, "supports_mask": True},
                policy=MediaPolicyOverride(
                    prefer_free_first=True,
                    default_style="natural",
                ),
            ),
        )
    )
    client = TestClient(create_test_app(settings), client=("127.0.0.1", 50000))
    # Simulate collectOverrideDraft() preserving hidden capabilityOverrides and policyExtra.
    resp = client.post(
        "/admin/api/media/overrides",
        json={
            "modelRef": img_ref,
            "operation": "image_generate",
            "preferredSurface": None,
            "pinSurface": False,
            "paramDefaults": {"aspect_ratio": "1:1"},
            "unsetParams": [],
            "capabilityOverrides": {"max_input_images": 4, "supports_mask": True},
            "policy": {"prefer_free_first": True, "default_style": "vivid"},
        },
    )
    assert resp.status_code == 200, resp.text
    saved = load_media_overrides().for_model(img_ref)["image_generate"]
    assert dict(saved.capability_overrides) == {
        "max_input_images": 4,
        "supports_mask": True,
    }
    assert saved.policy is not None
    assert saved.policy.prefer_free_first is True
    assert saved.policy.default_style == "vivid"
