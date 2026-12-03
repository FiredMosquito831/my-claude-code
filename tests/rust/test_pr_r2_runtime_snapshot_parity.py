"""PR R2 cross-language RuntimeSnapshot parity and lifecycle emission tests."""

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from my_claude_code.application.ports import CatalogueSnapshotInputs
from my_claude_code.config import provider_registry as registry_module
from my_claude_code.config.provider_registry import ProviderRegistry
from my_claude_code.config.settings import Settings
from my_claude_code.providers.runtime import ProviderRuntime
from my_claude_code.runtime import rust_snapshot
from my_claude_code.runtime.application import ApplicationRuntime
from my_claude_code.runtime.provider_manager import ProviderRuntimeManager
from my_claude_code.runtime.rust_snapshot import (
    RUNTIME_SNAPSHOT_SCHEMA_VERSION,
    build_runtime_snapshot,
    emit_runtime_snapshot,
    runtime_snapshot_path,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_mcc_cli_bin() -> Path:
    configured = os.environ.get("MCC_RUST_CLI_BIN", "").strip()
    if configured and Path(configured).is_file():
        return Path(configured)
    exe_name = "mcc-cli.exe" if sys.platform == "win32" else "mcc-cli"
    for profile in ("release", "debug"):
        candidate = _REPO_ROOT / "rust" / "target" / profile / exe_name
        if candidate.is_file():
            return candidate
    pytest.skip(f"{exe_name} is not built (set MCC_RUST_CLI_BIN or build rust/)")


def _run_snapshot_validate(bin_path: Path, snapshot_path: Path) -> dict:
    completed = subprocess.run(
        [
            str(bin_path),
            "snapshot-validate",
            "--path",
            str(snapshot_path),
            "--json",
        ],
        capture_output=True,
        check=True,
        timeout=20,
    )
    return json.loads(completed.stdout.decode("utf-8"))


def test_build_and_emit_runtime_snapshot_validates_with_rust_cli_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    config_dir = tmp_path / "mcc-cfg"
    config_dir.mkdir(parents=True)
    monkeypatch.setenv("MCC_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("MCC_RUST_DATA_PLANE", "1")
    monkeypatch.setenv("MCC_INTERNAL_BACKEND_PORT", "18083")
    monkeypatch.delenv("MCC_RUNTIME_SNAPSHOT_PATH", raising=False)

    registry = ProviderRegistry(config_dir / "custom_providers.json")
    registry.add(
        display_name="Acme Gateway",
        base_url="https://acme.example.invalid/v1",
        api_keys=("sk-custom-super-secret-value-9999",),
    )
    monkeypatch.setattr(registry_module, "_registry", registry)

    secret_api_key = "nvapi-raw-secret-key-should-never-leak-1234"
    inbound_token = "mcc-inbound-token-should-never-leak-5678"
    settings = Settings(
        host="127.0.0.1",
        port=8083,
        nvidia_nim_api_key=secret_api_key,
        model="nvidia_nim/meta/llama-3.3-70b-instruct",
    ).model_copy(
        update={
            "anthropic_auth_token": inbound_token,
            "model_fallbacks": "custom_acme_gateway/gpt-5",
            "model_paused": "custom_acme_gateway/gpt-5",
        }
    )

    built = build_runtime_snapshot(
        settings,
        generation_id=4,
        trigger="parity_test",
        config_dir=config_dir,
        cached_models={
            "nvidia_nim": ("meta/llama-3.3-70b-instruct",),
            "custom_acme_gateway": ("gpt-5",),
        },
        catalogue_inputs=CatalogueSnapshotInputs(
            generation_id=4,
            model_cache_revision=9,
            models_dev_generation=(111, 222),
        ),
        last_refresh_at=1760000000.5,
        catalogue_from_store=False,
        connected_provider_ids=("nvidia_nim",),
    )
    assert built["schema_version"] == RUNTIME_SNAPSHOT_SCHEMA_VERSION
    assert built["generation_id"] == 4
    assert built["port"] == 8083
    assert built["internal_backend_port"] == 18083
    assert built["rust_data_plane_enabled"] is True
    expected_token_sha256 = hashlib.sha256(inbound_token.encode("utf-8")).hexdigest()
    assert built["server"]["has_inbound_auth_token"] is True
    assert built["server"]["inbound_auth_token_sha256"] == expected_token_sha256

    empty_auth_built = build_runtime_snapshot(
        Settings(port=8083).model_copy(update={"anthropic_auth_token": "   "}),
        generation_id=1,
        trigger="empty_auth",
        config_dir=config_dir,
    )
    assert empty_auth_built["server"]["has_inbound_auth_token"] is False
    assert empty_auth_built["server"]["inbound_auth_token_sha256"] is None

    out_path = emit_runtime_snapshot(
        settings,
        generation_id=4,
        trigger="parity_test",
        config_dir=config_dir,
        cached_models={
            "nvidia_nim": ("meta/llama-3.3-70b-instruct",),
            "custom_acme_gateway": ("gpt-5",),
        },
        catalogue_inputs=CatalogueSnapshotInputs(
            generation_id=4,
            model_cache_revision=9,
            models_dev_generation=(111, 222),
        ),
        last_refresh_at=1760000000.5,
        catalogue_from_store=False,
        connected_provider_ids=("nvidia_nim",),
    )
    assert out_path is not None
    assert out_path == config_dir / "runtime_snapshot.json"
    assert out_path.is_file()

    # Verify owner-only ACL / mode bits on emitted snapshot file.
    if sys.platform == "win32":
        icacls_out = subprocess.run(
            ["icacls", str(out_path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        assert "Users:" not in icacls_out
        assert "Everyone:" not in icacls_out
    else:
        assert stat.S_IMODE(out_path.stat().st_mode) == 0o600

    # Validate with mcc-cli and verify redacted summary never exposes raw secrets.
    completed = subprocess.run(
        [
            str(bin_path),
            "snapshot-validate",
            "--path",
            str(out_path),
            "--json",
        ],
        capture_output=True,
        check=True,
        timeout=20,
    )
    raw_stdout = completed.stdout.decode("utf-8")
    assert secret_api_key not in raw_stdout
    assert "sk-custom-super-secret-value-9999" not in raw_stdout
    assert inbound_token not in raw_stdout
    assert expected_token_sha256 not in raw_stdout
    assert "inbound_auth_token_sha256" not in raw_stdout

    parsed = json.loads(raw_stdout)
    assert parsed["valid"] is True
    summary = parsed["summary"]
    assert summary["schema_version"] == 1
    assert summary["generation_id"] == 4
    assert summary["port"] == 8083
    assert summary["internal_backend_port"] == 18083
    assert summary["rust_data_plane_enabled"] is True
    assert summary["default_model"] == "nvidia_nim/meta/llama-3.3-70b-instruct"
    assert "nvidia_nim" in summary["provider_ids"]
    assert "custom_acme_gateway" in summary["provider_ids"]
    assert summary["paused_rail_count"] == 1
    assert summary["catalogue_cached_model_total"] == 2

    nim_summary = next(
        p for p in summary["providers"] if p["provider_id"] == "nvidia_nim"
    )
    assert nim_summary["credential_slots"][0]["has_secret"] is True

    custom_summary = next(
        p for p in summary["providers"] if p["provider_id"] == "custom_acme_gateway"
    )
    assert custom_summary["custom"] is True
    assert custom_summary["credential_slots"][0]["has_secret"] is True
    assert custom_summary["credential_slots"][0]["has_refresh_token"] is False


def test_runtime_snapshot_path_override_and_invalid_snapshot_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    override = tmp_path / "custom" / "snap.json"
    monkeypatch.setenv("MCC_RUNTIME_SNAPSHOT_PATH", str(override))
    assert runtime_snapshot_path(tmp_path) == override

    bad_payload = build_runtime_snapshot(
        Settings(port=8083),
        generation_id=1,
        trigger="bad",
        config_dir=tmp_path,
    )
    bad_payload["schema_version"] = 999
    override.parent.mkdir(parents=True, exist_ok=True)
    override.write_text(json.dumps(bad_payload), encoding="utf-8")

    failed = subprocess.run(
        [str(bin_path), "snapshot-validate", "--path", str(override), "--json"],
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert failed.returncode != 0


@pytest.mark.asyncio
async def test_lifecycle_emits_snapshot_on_startup_reload_and_config_apply(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bin_path = _resolve_mcc_cli_bin()
    config_dir = tmp_path / "mcc-lifecycle"
    config_dir.mkdir(parents=True)
    snap_path = config_dir / "runtime_snapshot.json"
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("MCC_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("MCC_RUNTIME_SNAPSHOT_PATH", str(snap_path))
    env_file = tmp_path / ".env"
    env_file.write_text("PORT=8083\nMODEL=nvidia_nim/test-model\n", encoding="utf-8")
    monkeypatch.setenv("MCC_ENV_FILE", str(env_file))

    settings = Settings(port=8083, model="nvidia_nim/test-model")
    manager = ProviderRuntimeManager(
        settings,
        runtime_factory=lambda s: ProviderRuntime(s, {}),
    )
    runtime = ApplicationRuntime(manager, transcriber=None)

    assert snap_path.is_file()
    startup_out = _run_snapshot_validate(bin_path, snap_path)
    assert startup_out["summary"]["generation_id"] == 1
    assert startup_out["summary"]["trigger"] == "startup"

    await runtime.reload_providers("custom_provider_changed", sweep=False)
    reload_out = _run_snapshot_validate(bin_path, snap_path)
    assert reload_out["summary"]["generation_id"] == 2
    assert reload_out["summary"]["trigger"] == "custom_provider_changed"

    apply_res = await runtime.apply_admin_config(
        {"MODEL_PAUSED": "nvidia_nim/test-model"}
    )
    assert apply_res["applied"] is True
    apply_out = _run_snapshot_validate(bin_path, snap_path)
    assert apply_out["summary"]["generation_id"] == 3
    assert apply_out["summary"]["trigger"] == "admin_apply"
    assert apply_out["summary"]["paused_rail_count"] == 1

    await runtime.close()


def test_emit_runtime_snapshot_is_non_fatal_when_write_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(_path: Path, _data: bytes) -> bool:
        raise OSError("disk full")

    monkeypatch.setattr(rust_snapshot, "write_owner_only_bytes", boom)
    result = emit_runtime_snapshot(
        Settings(port=8083),
        generation_id=1,
        trigger="failure_test",
        config_dir=tmp_path,
    )
    assert result is None


def test_runtime_snapshot_includes_settings_metadata_headers_and_harness_tiers(
    tmp_path: Path,
) -> None:
    from my_claude_code.application.catalogue_model import CatalogueModel
    from my_claude_code.application.model_metadata import ModelReasoningCapability
    from my_claude_code.core.reasoning import ReasoningEffort

    bin_path = _resolve_mcc_cli_bin()
    snap_path = tmp_path / "runtime_snapshot.json"
    record = CatalogueModel(
        gateway_id="anthropic/openai/gpt-5",
        provider_model_ref="openai/gpt-5",
        display_name="GPT-5",
        context_length=200_000,
        max_output_tokens=16_384,
        supports_vision=True,
        supports_tool_calls=True,
        reasoning=ModelReasoningCapability(
            can_reason=True,
            supports_effort_control=True,
            supports_toggle_control=False,
            supports_budget_control=False,
            supported_efforts=frozenset(
                {ReasoningEffort.LOW, ReasoningEffort.MEDIUM, ReasoningEffort.HIGH}
            ),
            mandatory=False,
            default_enabled=True,
        ),
        input_price=0.0000025,
        output_price=0.00001,
    )
    settings = Settings(port=8083).model_copy(
        update={
            "enable_tool_result_trimming": True,
            "tool_result_trim_read": "on",
            "request_log_capture_bodies": False,
            "prompt_cache_ttl": "60m",
        }
    )
    out_path = emit_runtime_snapshot(
        settings,
        generation_id=5,
        trigger="r12_test",
        config_dir=tmp_path,
        snapshot_path=snap_path,
        catalogue_records=(record,),
    )
    assert out_path == snap_path
    loaded = json.loads(snap_path.read_text(encoding="utf-8"))
    assert loaded["settings"]["enable_tool_result_trimming"] is True
    assert loaded["settings"]["tool_result_trim_read"] == "on"
    assert loaded["settings"]["request_log_capture_bodies"] is False
    assert loaded["settings"]["prompt_cache_ttl"] == "60m"
    assert "anthropic/openai/gpt-5" in loaded["models_metadata"]
    meta = loaded["models_metadata"]["anthropic/openai/gpt-5"]
    assert meta["context_length"] == 200_000
    assert meta["max_output_tokens"] == 16_384
    assert meta["supports_vision"] is True
    assert meta["reasoning"]["supported_efforts"] == ["high", "low", "medium"]

    opencode_zen = next(
        p for p in loaded["providers"] if p["provider_id"] == "opencode"
    )
    assert "user-agent" in {k.lower() for k in opencode_zen["headers"]}

    validated = _run_snapshot_validate(bin_path, snap_path)
    assert validated["summary"]["generation_id"] == 5


def test_runtime_snapshot_routes_preserve_duplicates_and_key_model_fallbacks_by_ref(
    tmp_path: Path,
) -> None:
    settings = Settings(port=8083).model_copy(
        update={
            "model": "",
            "model_fallbacks": "openai/gpt-5, openai/gpt-4o",
            "model_opus": "anthropic/claude-opus-4",
            "model_opus_fallbacks": (
                "anthropic/claude-opus-4, openai/gpt-5, openai/gpt-5, anthropic/claude-opus-4"
            ),
            "model_vision": None,
            "model_vision_fallbacks": "openai/gpt-4o",
        }
    )
    snap = build_runtime_snapshot(settings, config_dir=tmp_path)
    routes = snap["routes"]

    # Primary unset on `model` and `model_vision` must NOT activate standalone fallback rails
    assert "model" not in routes["rails"]
    assert "model_vision" not in routes["rails"]

    # Retry-twice duplicates preserved in rails["model_opus"]
    assert routes["rails"]["model_opus"] == [
        "anthropic/claude-opus-4",
        "anthropic/claude-opus-4",
        "openai/gpt-5",
        "openai/gpt-5",
        "anthropic/claude-opus-4",
    ]

    # model_fallbacks keyed by "provider/model" primary ref, NOT bare rail names
    assert "model_opus" not in routes["model_fallbacks"]
    assert routes["model_fallbacks"]["anthropic/claude-opus-4"] == [
        "anthropic/claude-opus-4",
        "openai/gpt-5",
        "openai/gpt-5",
        "anthropic/claude-opus-4",
    ]


def test_runtime_snapshot_models_metadata_exports_kind_surfaces_speed_tiers_and_1h_write(
    tmp_path: Path,
) -> None:
    from my_claude_code.application.catalogue_model import CatalogueModel

    record = CatalogueModel(
        gateway_id="anthropic/opencode/glm-4.7-free",
        provider_model_ref="opencode/glm-4.7-free",
        display_name="GLM-4.7 Free",
        is_primary_route=True,
        force_no_thinking=False,
        additional_speed_tiers=("fast", "priority"),
        service_tiers=((("name", "fast"), ("multiplier", 2.0)),),
        default_service_tier="standard",
    )

    def _row_lookup(provider_id: str, model_id: str) -> dict[str, object] | None:
        if (provider_id, model_id) == ("opencode", "glm-4.7-free"):
            return {"pricing": {"input_cache_write_1h": "0.0000075"}}
        return None

    snap = build_runtime_snapshot(
        Settings(port=8083),
        config_dir=tmp_path,
        catalogue_records=(record,),
        model_kinds={
            "opencode/glm-4.7-free": "chat",
            "openai/gpt-image-1": "image",
        },
        published_row_lookup=_row_lookup,
    )
    meta = snap["models_metadata"]
    chat_entry = meta["opencode/glm-4.7-free"]
    assert chat_entry["kind"] == "chat"
    assert chat_entry["is_primary_route"] is True
    assert chat_entry["force_no_thinking"] is False
    assert chat_entry["additional_speed_tiers"] == ["fast", "priority"]
    assert chat_entry["service_tiers"] == [{"name": "fast", "multiplier": 2.0}]
    assert chat_entry["default_service_tier"] == "standard"
    assert chat_entry["cache_write_1h_price"] == pytest.approx(7.5)
    assert len(chat_entry["declared_surfaces"]) >= 1

    image_entry = meta["openai/gpt-image-1"]
    assert image_entry["kind"] == "image"


def test_runtime_snapshot_exports_parity_settings_and_provider_policies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from my_claude_code.config import marketplace_profiles, model_overrides

    overrides_path = tmp_path / "model_overrides.json"
    overrides_path.write_text(
        json.dumps(
            {
                "version": 1,
                "providers": {
                    "openai": {
                        "preferred_surface": "responses",
                        "prompt_cache_ttl": 60,
                    }
                },
                "models": {},
                "harness_surfaces": {"OpenCode": {"ChatGPT_OAuth": "responses"}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(model_overrides, "model_overrides_path", lambda: overrides_path)

    mp_path = tmp_path / "marketplace_profiles.json"
    mp_path.write_text(
        json.dumps(
            {
                "version": 1,
                "profiles": {"tight": {"kind": "max_price", "max_input_usd": 0.5}},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        marketplace_profiles, "marketplace_profiles_path", lambda: mp_path
    )
    monkeypatch.setenv("CHATGPT_OAUTH_ACCESS_TOKEN_ROTATION", "round_robin")
    monkeypatch.setenv("CHATGPT_OAUTH_WEBSEARCH_LOCATION_COUNTRY", "DE")

    settings = Settings(port=8083).model_copy(
        update={
            "model_vision": "openai/gpt-4o",
            "model_vision_fallbacks": "anthropic/claude-sonnet-4",
            "fallback_retry_first": "rotate",
            "fallback_reasoning_answer_timeout": 12.5,
            "fallback_cooldown_step_over_floor": 7.5,
            "rate_limit_routes_around_model": True,
            "reasoning_answer_floor_max": 8192,
            "provider_rate_limit": 120,
            "provider_rate_window": 5,
            "provider_max_concurrency": 40,
            "provider_retry_attempts": 4,
        }
    )
    snap_path = tmp_path / "runtime_snapshot.json"
    out_path = emit_runtime_snapshot(
        settings,
        config_dir=tmp_path,
        snapshot_path=snap_path,
    )
    assert out_path == snap_path
    loaded = json.loads(snap_path.read_text(encoding="utf-8"))

    exported_settings = loaded["settings"]
    assert exported_settings["model_vision"] == "openai/gpt-4o"
    assert exported_settings["model_vision_fallbacks"] == "anthropic/claude-sonnet-4"
    assert exported_settings["fallback_retry_first"] == "rotate"
    assert exported_settings["fallback_reasoning_answer_timeout"] == 12.5
    assert exported_settings["reasoning_answer_floor_max"] == 8192
    assert exported_settings["web_search_country"] == "DE"
    assert exported_settings["cooldown_policy"]["step_over_floor"] == 7.5
    assert exported_settings["cooldown_policy"]["routes_around_model"] is True

    openai_prov = next(p for p in loaded["providers"] if p["provider_id"] == "openai")
    assert openai_prov["credential_rotation_policy"] == "round_robin"
    assert openai_prov["preferred_surface"] == "responses"
    assert openai_prov["provider_override_ttl"] == 60
    assert openai_prov["rate_limit"] == 120
    assert openai_prov["rate_window"] == 5
    assert openai_prov["max_concurrency"] == 40
    assert openai_prov["retry_attempts"] == 4

    assert loaded["marketplace_profiles"]["profiles"]["tight"]["max_input_usd"] == 0.5

    bin_path = _resolve_mcc_cli_bin()
    validated = _run_snapshot_validate(bin_path, snap_path)
    assert validated["summary"]["generation_id"] == 1


def test_emit_runtime_snapshot_pushes_to_internal_endpoint_and_ignores_connection_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import http.server
    import socket
    import threading

    received: list[bytes] = []

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            if self.path == "/_internal/snapshot":
                received.append(body)
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("MCC_PROXY_PORT", str(port))
        snap_path = tmp_path / "runtime_snapshot.json"
        out = emit_runtime_snapshot(
            Settings(port=8083),
            generation_id=9,
            trigger="push_test",
            config_dir=tmp_path,
            snapshot_path=snap_path,
        )
        assert out == snap_path
        assert len(received) == 1
        pushed = json.loads(received[0].decode("utf-8"))
        assert pushed["generation_id"] == 9
        assert pushed["trigger"] == "push_test"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)

    # Unused closed port must not fail or hang emit_runtime_snapshot
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    monkeypatch.setenv("MCC_PROXY_PORT", str(closed_port))
    snap_path_2 = tmp_path / "runtime_snapshot_2.json"
    out_2 = emit_runtime_snapshot(
        Settings(port=8083),
        generation_id=10,
        trigger="closed_port_test",
        config_dir=tmp_path,
        snapshot_path=snap_path_2,
    )
    assert out_2 == snap_path_2
    assert snap_path_2.is_file()
