"""Tests for MM-2+MM-5: MediaFieldValue envelope, quorum guards, new FACT_MEDIA_* facts & /voices probe."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import anyio
import httpx
from fastapi.testclient import TestClient

from my_claude_code.api.admin_media_routes import (
    MEDIA_FACT_KINDS,
    media_capability_summary,
)
from my_claude_code.api.media_mcp_http_routes import _describe_model_from_catalogue
from my_claude_code.api.model_admin import (
    FACT_KIND_LABELS,
    PAGE_TABLE_UNLISTED_FACT_KINDS,
)
from my_claude_code.application.media.capabilities import (
    FACT_MEDIA_ENCODING_REFUSED,
    FACT_MEDIA_INPUT_MODE_REFUSED,
    FACT_MEDIA_MAX_UPLOAD_BYTES,
    FACT_MEDIA_PARAM_REFUSED,
    FACT_MEDIA_PARAM_REQUIRED,
    FACT_MEDIA_VOICE_CATALOG,
    MEDIA_QUORUM_ALLOWED_FIELDS,
    MEDIA_QUORUM_FORBIDDEN_FIELDS,
    SOURCE_LEARNED,
    SOURCE_OPERATOR,
    SOURCE_PROVIDER_LIST,
    MediaCapabilityInputs,
    MediaFieldValue,
    envelope_as_payload,
    media_field_may_quorum_vote,
    resolve_media_capability_profile,
)
from my_claude_code.application.model_metadata import ProviderModelInfo
from my_claude_code.config.media_overrides import (
    MediaOperationOverride,
    MediaOverridesDocument,
    save_media_overrides,
    with_media_override,
)
from my_claude_code.config.media_surfaces import (
    MEDIA_OPERATION_IMAGE_GENERATE,
    MEDIA_OPERATION_SPEECH,
    image_generation_surface,
    speech_surface,
)
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.providers.media.media_probe import (
    MAX_VOICE_CATALOG_STORED,
    parse_voice_catalog_payload,
    probe_voice_catalog,
)
from my_claude_code.providers.recovery import (
    ALLOWED_FACT_KINDS,
    INFERRED_FACT_TTL_SECONDS,
    PROVIDER_WIDE_MODEL_ID,
    SOURCE_PROBE,
    STATED_FACT_TTL_SECONDS,
    LearnedFact,
    learned_fact_store,
    reset_learned_fact_store,
)
from my_claude_code.providers.recovery import (
    FACT_MEDIA_INPUT_MODE_REFUSED as REC_INPUT_MODE_REFUSED,
)
from my_claude_code.providers.recovery import (
    FACT_MEDIA_MAX_UPLOAD_BYTES as REC_MAX_UPLOAD_BYTES,
)
from my_claude_code.providers.recovery import (
    FACT_MEDIA_VOICE_CATALOG as REC_VOICE_CATALOG,
)
from my_claude_code.providers.recovery.facts import FACT_TTL_SECONDS
from tests.api.support import create_test_app


def test_quorum_allowed_and_forbidden_fields() -> None:
    expected_allowed = frozenset(
        {"operations", "modalities", "input_audio_price", "output_audio_price"}
    )
    assert expected_allowed == MEDIA_QUORUM_ALLOWED_FIELDS
    expected_forbidden = frozenset(
        {
            "accepted_voices",
            "required_params",
            "refused_params",
            "mode",
            "accepted_sizes",
            "accepted_aspect_ratios",
            "accepted_resolutions",
            "accepted_durations",
            "input_modes",
            "preferred_input_mode",
        }
    )
    assert expected_forbidden == MEDIA_QUORUM_FORBIDDEN_FIELDS
    assert MEDIA_QUORUM_ALLOWED_FIELDS.isdisjoint(MEDIA_QUORUM_FORBIDDEN_FIELDS)

    for allowed in MEDIA_QUORUM_ALLOWED_FIELDS:
        assert media_field_may_quorum_vote(allowed) is True, allowed
        assert media_field_may_quorum_vote(f" {allowed} ") is True

    for forbidden in expected_forbidden:
        assert media_field_may_quorum_vote(forbidden) is False, forbidden

    assert media_field_may_quorum_vote("unknown_field") is False
    assert media_field_may_quorum_vote("") is False


def test_new_media_facts_registered_ttls_and_unlisted_from_chat_page() -> None:
    assert (
        REC_MAX_UPLOAD_BYTES == FACT_MEDIA_MAX_UPLOAD_BYTES == "media_max_upload_bytes"
    )
    assert (
        REC_INPUT_MODE_REFUSED
        == FACT_MEDIA_INPUT_MODE_REFUSED
        == "media_input_mode_refused"
    )
    assert REC_VOICE_CATALOG == FACT_MEDIA_VOICE_CATALOG == "media_voice_catalog"

    for kind, expected_ttl in (
        (FACT_MEDIA_MAX_UPLOAD_BYTES, STATED_FACT_TTL_SECONDS),
        (FACT_MEDIA_INPUT_MODE_REFUSED, INFERRED_FACT_TTL_SECONDS),
        (FACT_MEDIA_VOICE_CATALOG, INFERRED_FACT_TTL_SECONDS),
    ):
        assert kind in ALLOWED_FACT_KINDS
        assert FACT_TTL_SECONDS[kind] == expected_ttl
        assert kind in FACT_KIND_LABELS
        assert kind in MEDIA_FACT_KINDS
        assert kind in PAGE_TABLE_UNLISTED_FACT_KINDS


def test_envelope_unknown_override_refused_and_json_safe() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    now_iso = now.isoformat().replace("+00:00", "Z")
    expected_7d = (now + timedelta(days=7)).isoformat().replace("+00:00", "Z")
    expected_30d = (now + timedelta(days=30)).isoformat().replace("+00:00", "Z")

    # Empty inputs -> absent fields are strictly state="unknown", value=None (never False/0/unsupported).
    empty = resolve_media_capability_profile(
        "p/empty", MediaCapabilityInputs(), now=now
    )
    for absent_field in (
        "operations",
        "sync_mode",
        "accepts_encodings",
        "supports_mask",
        "max_input_images",
        "max_upload_bytes",
        "accepted_sizes",
        "accepted_aspect_ratios",
        "accepted_resolutions",
        "accepted_durations",
        "accepted_formats",
        "accepted_voices",
        "supports_streaming",
        "supported_generation_methods",
        "supported_parameters",
        "required_params",
        "refused_params",
        "refused_input_modes",
        "refused_encodings",
    ):
        entry = empty.envelope[absent_field]
        assert isinstance(entry, MediaFieldValue)
        assert entry.state == "unknown", absent_field
        assert entry.value is None, absent_field
        assert entry.source == "none", absent_field
        assert entry.confidence == "none", absent_field

    # Explicit False from provider_list -> state="unsupported" (distinct from unknown).
    false_mask = resolve_media_capability_profile(
        "p/no-mask",
        MediaCapabilityInputs(
            provider_info=ProviderModelInfo(
                model_id="no-mask",
                published_row=json.dumps(
                    {"supports_mask": False, "max_upload_bytes": 0}
                ),
            ),
            surfaces=(image_generation_surface(),),
            provider_list_as_of=now_iso,
        ),
        now=now,
    )
    assert false_mask.supports_mask is False
    assert false_mask.envelope["supports_mask"].state == "unsupported"
    assert false_mask.envelope["supports_mask"].value is False
    assert false_mask.envelope["supports_mask"].source == SOURCE_PROVIDER_LIST
    assert false_mask.envelope["supports_mask"].confidence == "declared"
    # Zero sentinel on max_upload_bytes is rejected -> unknown, never 0.
    assert false_mask.max_upload_bytes is None
    assert false_mask.envelope["max_upload_bytes"].state == "unknown"

    # Learned facts + operator override.
    learned = [
        {
            "fact_kind": FACT_MEDIA_PARAM_REQUIRED,
            "detail": "speech:voice",
            "value": True,
            "last_confirmed_at": now_iso,
        },
        {
            "fact_kind": FACT_MEDIA_PARAM_REFUSED,
            "detail": "speech:speed",
            "value": True,
            "last_confirmed_at": now_iso,
        },
        {
            "fact_kind": FACT_MEDIA_INPUT_MODE_REFUSED,
            "detail": "speech:signed_url",
            "value": True,
            "last_confirmed_at": now_iso,
        },
        {
            "fact_kind": FACT_MEDIA_ENCODING_REFUSED,
            "detail": "speech:multipart",
            "value": True,
            "last_confirmed_at": now_iso,
        },
        {
            "fact_kind": FACT_MEDIA_MAX_UPLOAD_BYTES,
            "detail": "speech:max_upload_bytes",
            "value": 25_000_000,
            "last_confirmed_at": now_iso,
        },
        {
            "fact_kind": FACT_MEDIA_VOICE_CATALOG,
            "model_id": "*",
            "detail": "speech:voices",
            "value": ["cat-a", "cat-b"],
            "last_confirmed_at": now_iso,
        },
    ]
    prof = resolve_media_capability_profile(
        "p/tts",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3",)),),
            learned_facts=learned,
            operator_overrides={"accepted_voices": ["op-1"]},
        ),
        operations=(MEDIA_OPERATION_SPEECH,),
        now=now,
    )
    assert prof.accepted_voices == ("op-1",)
    assert prof.envelope["accepted_voices"].state == "override"
    assert prof.envelope["accepted_voices"].confidence == "explicit"
    assert prof.envelope["accepted_voices"].source == SOURCE_OPERATOR
    assert (
        prof.envelope["accepted_voices"].also[0]["raw_key"] == FACT_MEDIA_VOICE_CATALOG
    )
    assert prof.envelope["accepted_voices"].also[0]["value"] == ["cat-a", "cat-b"]

    assert prof.required_params == frozenset({"voice"})
    assert prof.envelope["required_params"].state == "known"
    assert prof.envelope["required_params"].confidence == "probed"
    assert prof.envelope["required_params"].expires_at == expected_30d

    assert prof.refused_params == frozenset({"speed"})
    assert prof.envelope["refused_params"].state == "refused"
    assert prof.envelope["refused_params"].confidence == "probed"
    assert prof.envelope["refused_params"].raw_key == FACT_MEDIA_PARAM_REFUSED
    assert prof.envelope["refused_params"].expires_at == expected_30d

    assert prof.refused_input_modes == frozenset({"signed_url"})
    assert prof.envelope["refused_input_modes"].state == "refused"
    assert prof.envelope["refused_input_modes"].confidence == "probed"
    assert prof.envelope["refused_input_modes"].raw_key == FACT_MEDIA_INPUT_MODE_REFUSED
    assert prof.envelope["refused_input_modes"].expires_at == expected_7d

    assert prof.envelope["refused_encodings"].state == "refused"
    assert prof.envelope["refused_encodings"].value == frozenset({"multipart"})
    assert prof.envelope["refused_encodings"].expires_at == expected_30d

    assert prof.max_upload_bytes == 25_000_000
    assert prof.envelope["max_upload_bytes"].state == "known"
    assert prof.envelope["max_upload_bytes"].expires_at == expected_30d

    # JSON-safe payload + summary backward compatibility.
    payload = envelope_as_payload(prof.envelope)
    round_tripped = json.loads(json.dumps(payload))
    assert round_tripped["refused_params"]["state"] == "refused"
    assert round_tripped["refused_input_modes"]["value"] == ["signed_url"]

    summary = media_capability_summary(prof)
    assert summary["max_upload_bytes"] == 25_000_000
    assert summary["refused_input_modes"] == ["signed_url"]
    assert "field_envelope" in summary
    assert "field_provenance" in summary


def test_stale_and_retired_voice_catalog_facts_ignored_and_specificity() -> None:
    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    expired_iso = (now - timedelta(days=10)).isoformat().replace("+00:00", "Z")
    fresh_iso = (now - timedelta(days=1)).isoformat().replace("+00:00", "Z")

    # Stale dict (via timestamp past 7d TTL, no explicit "stale" key) ignored -> falls back to surface.
    stale_fact = {
        "fact_kind": FACT_MEDIA_VOICE_CATALOG,
        "model_id": "*",
        "detail": "speech:voices",
        "value": ["stale-voice"],
        "last_confirmed_at": expired_iso,
    }
    prof_stale = resolve_media_capability_profile(
        "p/tts",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3",), voices=("default-v",)),),
            learned_facts=[stale_fact],
        ),
        operations=(MEDIA_OPERATION_SPEECH,),
        now=now,
    )
    assert prof_stale.accepted_voices == ("default-v",)

    # Fresh LearnedFact object works; expired LearnedFact object is ignored.
    expired_obj = LearnedFact(
        provider_id="p",
        model_id="*",
        fact_kind=FACT_MEDIA_VOICE_CATALOG,
        value=["old-obj-voice"],
        learned_at=expired_iso,
        last_confirmed_at=expired_iso,
        source=SOURCE_PROBE,
        detail="speech:voices",
    )
    fresh_wide = LearnedFact(
        provider_id="p",
        model_id="*",
        fact_kind=FACT_MEDIA_VOICE_CATALOG,
        value=["wide-1", "wide-2"],
        learned_at=fresh_iso,
        last_confirmed_at=fresh_iso,
        source=SOURCE_PROBE,
        detail="speech:voices",
    )
    fresh_model = LearnedFact(
        provider_id="p",
        model_id="tts",
        fact_kind=FACT_MEDIA_VOICE_CATALOG,
        value=["model-1"],
        learned_at=fresh_iso,
        last_confirmed_at=fresh_iso,
        source=SOURCE_PROBE,
        detail="speech:voices",
    )
    prof_wide = resolve_media_capability_profile(
        "p/tts",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3",), voices=("default-v",)),),
            learned_facts=[expired_obj, fresh_wide],
        ),
        operations=(MEDIA_OPERATION_SPEECH,),
        now=now,
    )
    assert prof_wide.accepted_voices == ("wide-1", "wide-2")
    assert prof_wide.field_provenance["accepted_voices"][0] == SOURCE_LEARNED
    assert prof_wide.envelope["accepted_voices"].raw_key == FACT_MEDIA_VOICE_CATALOG

    # Model-specific fact beats provider-wide fact.
    prof_specific = resolve_media_capability_profile(
        "p/tts",
        MediaCapabilityInputs(
            surfaces=(speech_surface(formats=("mp3",)),),
            learned_facts=[fresh_wide, fresh_model],
        ),
        operations=(MEDIA_OPERATION_SPEECH,),
        now=now,
    )
    assert prof_specific.accepted_voices == ("model-1",)

    # speech:voices must NOT leak onto image_generate.
    prof_img = resolve_media_capability_profile(
        "p/img",
        MediaCapabilityInputs(
            surfaces=(image_generation_surface(),),
            learned_facts=[fresh_wide],
        ),
        operations=(MEDIA_OPERATION_IMAGE_GENERATE,),
        now=now,
    )
    assert prof_img.accepted_voices is None


def test_parse_voice_catalog_shapes_dedup_and_truncation() -> None:
    # ElevenLabs shape
    el = parse_voice_catalog_payload(
        {
            "voices": [
                {"voice_id": "v1", "name": "Rachel"},
                {"voice_id": "v2", "name": "Domi"},
                {"voice_id": "v1", "name": "Rachel dup"},
            ]
        }
    )
    assert el == (["v1", "v2"], 2)

    # Generic array of dicts
    arr_dict = parse_voice_catalog_payload(
        [{"id": "a1"}, {"voice_id": "a2"}, {"name": "a3"}]
    )
    assert arr_dict == (["a1", "a2", "a3"], 3)

    # Array of strings
    arr_str = parse_voice_catalog_payload(["alloy", "nova", "alloy", "  "])
    assert arr_str == (["alloy", "nova"], 2)

    # OpenAI-style data envelope
    data_env = parse_voice_catalog_payload({"data": [{"id": "d1"}]})
    assert data_env == (["d1"], 1)

    # Truncation preserves honest total count
    many = [f"voice-{i}" for i in range(MAX_VOICE_CATALOG_STORED + 25)]
    stored, total = parse_voice_catalog_payload(many) or ([], 0)
    assert len(stored) == MAX_VOICE_CATALOG_STORED
    assert total == MAX_VOICE_CATALOG_STORED + 25

    # Unrecognized shape returns None
    assert parse_voice_catalog_payload({"error": "nope"}) is None


def test_probe_voice_catalog_success_unavailable_and_ssrf_block() -> None:
    def _public_dns(_host: str, _port: int) -> list[tuple[Any, ...]]:
        return [(0, 0, 0, "", ("93.184.216.34", 443))]

    async def _run() -> None:
        # 1) ElevenLabs 200 success
        transport_ok = httpx.MockTransport(
            lambda req: (
                httpx.Response(
                    200,
                    json={
                        "voices": [
                            {"voice_id": "el-1", "name": "A"},
                            {"voice_id": "el-2"},
                        ]
                    },
                )
                if req.method == "GET" and req.url.path.endswith("/voices")
                else httpx.Response(404)
            )
        )
        async with httpx.AsyncClient(transport=transport_ok) as client:
            ok = await probe_voice_catalog(
                "https://voices.example/v1",
                "xi-secret",
                auth_header="xi-api-key",
                client=client,
                resolve_host=_public_dns,
            )
        assert ok.status == "learned"
        assert ok.voice_count == 2
        assert ok.voices == ("el-1", "el-2")
        assert ok.fact is not None
        assert ok.fact.fact_kind == FACT_MEDIA_VOICE_CATALOG
        assert ok.fact.value == ["el-1", "el-2"]

        # 2) 404 / 401 / 403 -> honest "unavailable", never raises, fact=None
        for code in (404, 401, 403):
            t_unavail = httpx.MockTransport(lambda _req, c=code: httpx.Response(c))
            async with httpx.AsyncClient(transport=t_unavail) as client:
                out = await probe_voice_catalog(
                    "https://voices.example/v1",
                    "sk-key",
                    client=client,
                    resolve_host=_public_dns,
                )
            assert out.status == "unavailable", code
            assert out.http_status == code
            assert out.fact is None

        # 3) Empty list -> honest "empty", fact=None
        t_empty = httpx.MockTransport(
            lambda _req: httpx.Response(200, json={"voices": []})
        )
        async with httpx.AsyncClient(transport=t_empty) as client:
            empty = await probe_voice_catalog(
                "https://voices.example/v1",
                "sk-key",
                client=client,
                resolve_host=_public_dns,
            )
        assert empty.status == "empty"
        assert empty.fact is None

        # 4) Cross-origin redirect to metadata IP is blocked honestly
        t_ssrf = httpx.MockTransport(
            lambda _req: httpx.Response(
                302, headers={"location": "http://169.254.169.254/latest/meta-data/"}
            )
        )
        async with httpx.AsyncClient(transport=t_ssrf) as client:
            blocked = await probe_voice_catalog(
                "https://voices.example/v1",
                "sk-key",
                client=client,
                resolve_host=_public_dns,
            )
        assert blocked.status == "failed"
        assert blocked.fact is None

    anyio.run(_run)


def test_admin_media_probe_voices_option_and_audio_voices_precedence(
    monkeypatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("MCC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    reset_learned_fact_store()
    entry = get_provider_registry().add(
        display_name="CustomTTS",
        base_url="http://127.0.0.1:19999/v1",
        api_keys=("sk-tts-" + "a" * 24,),
        media_operations=["speech"],
    )
    model_ref = f"{entry.provider_id}/speech-1"
    monkeypatch.setenv("MODEL_TTS", model_ref)
    app = create_test_app()
    requests_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path.endswith("/voices"):
            return httpx.Response(
                200,
                json={"voices": [{"voice_id": "probed-1"}, {"voice_id": "probed-2"}]},
            )
        return httpx.Response(400, json={"error": {"message": "input is required"}})

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient

    def mock_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs.pop("proxy", None)
        return orig_client(transport=transport, **kwargs)

    monkeypatch.setattr(
        "my_claude_code.providers.media.media_probe.httpx.AsyncClient", mock_client
    )
    monkeypatch.setattr(
        "my_claude_code.providers.media.media_probe.bound_socks_handshake",
        lambda c: c,
    )

    client = TestClient(app, client=("127.0.0.1", 50000))

    # Default probe_voices=False leaves probe response byte-identical (no voice_catalog, no GET /voices).
    default_resp = client.post(
        "/admin/api/media/probe",
        json={"modelRef": model_ref},
    )
    assert default_resp.status_code == 200, default_resp.text
    assert "voice_catalog" not in default_resp.json()["probe"]
    assert not any(m == "GET" and p.endswith("/voices") for m, p in requests_seen)

    # With probe_voices=True, probes GET /voices and stores provider-wide FACT_MEDIA_VOICE_CATALOG.
    with_voices = client.post(
        "/admin/api/media/probe",
        json={"modelRef": model_ref, "probeVoices": True},
    )
    assert with_voices.status_code == 200, with_voices.text
    vc = with_voices.json()["probe"]["voice_catalog"]
    assert vc["status"] == "learned"
    assert vc["voice_count"] == 2
    assert any(m == "GET" and p.endswith("/voices") for m, p in requests_seen)

    stored = [
        f
        for f in learned_fact_store().all_facts()
        if f.fact_kind == FACT_MEDIA_VOICE_CATALOG
    ]
    assert len(stored) == 1
    assert stored[0].model_id == PROVIDER_WIDE_MODEL_ID
    assert stored[0].value == ["probed-1", "probed-2"]

    # /v1/audio/voices returns the probed voices when no operator override is set.
    voices_res = client.get("/v1/audio/voices")
    assert voices_res.status_code == 200, voices_res.text
    voice_ids = [v["id"] for v in voices_res.json()["voices"]]
    assert voice_ids == ["probed-1", "probed-2"]

    # Operator override still wins over probed voices.
    doc = with_media_override(
        MediaOverridesDocument(),
        model_ref,
        MEDIA_OPERATION_SPEECH,
        MediaOperationOverride(
            capability_overrides={"accepted_voices": ["override-v1"]}
        ),
    )
    save_media_overrides(doc)
    voices_override = client.get("/v1/audio/voices")
    assert voices_override.status_code == 200, voices_override.text
    assert [v["id"] for v in voices_override.json()["voices"]] == ["override-v1"]


def test_describe_media_model_bounds_envelope_voices() -> None:
    many_voices = [f"v-{i}" for i in range(40)]
    cat = {
        "data": [
            {
                "id": "p/tts-big",
                "provider": "p",
                "provider_state": "known",
                "rails": [],
                "operations": {
                    "speech": {
                        "endpoint": "/v1/audio/speech",
                        "capabilities": {
                            "accepted_voices": many_voices,
                            "field_envelope": {
                                "accepted_voices": {
                                    "value": many_voices,
                                    "state": "known",
                                    "source": "learned",
                                    "confidence": "probed",
                                    "observed_at": None,
                                    "expires_at": None,
                                    "raw_key": FACT_MEDIA_VOICE_CATALOG,
                                    "also": [],
                                }
                            },
                        },
                        "request_schema": {"properties": {}},
                    }
                },
            }
        ]
    }
    described = _describe_model_from_catalogue(cat, "p/tts-big", "")
    env_voices = described["operations"]["speech"]["capabilities"]["field_envelope"][
        "accepted_voices"
    ]
    assert len(env_voices["value"]) == 10
    assert env_voices["voice_count"] == 40
