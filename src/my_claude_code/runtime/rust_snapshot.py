"""Versioned atomic runtime snapshot builder and emitter for Rust parity/data-plane."""

import hashlib
import os
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from my_claude_code.application.ports import CatalogueSnapshotInputs
from my_claude_code.config.admin.values import ROUTE_PAUSE_KEYS
from my_claude_code.config.atomic_json import json_document_bytes
from my_claude_code.config.constants import (
    ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    ANTIGRAVITY_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
)
from my_claude_code.config.credentials import (
    mask_key_label,
    mask_proxy_label,
    parse_credential_keys,
)
from my_claude_code.config.model_overrides import current_model_overrides
from my_claude_code.config.model_refs import parse_model_ref_list
from my_claude_code.config.owner_only import write_owner_only_bytes
from my_claude_code.config.paths import config_dir_path
from my_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    ProviderDescriptor,
)
from my_claude_code.config.provider_registry import (
    CustomProviderEntry,
    get_provider_registry,
)
from my_claude_code.config.proxy_chains import ProxyChains, current_proxy_chains
from my_claude_code.config.settings import Settings
from my_claude_code.providers.anthropic_oauth.credentials import (
    load_accounts as load_anthropic_accounts,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    load_claude_code_tokens,
)
from my_claude_code.providers.antigravity_oauth.credentials import (
    load_accounts as load_antigravity_accounts,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    load_chatgpt_accounts,
)
from my_claude_code.providers.openai_chat import declared_surfaces_for

RUNTIME_SNAPSHOT_SCHEMA_VERSION = 1
RUNTIME_SNAPSHOT_FILENAME = "runtime_snapshot.json"
RUNTIME_SNAPSHOT_PATH_ENV = "MCC_RUNTIME_SNAPSHOT_PATH"
MCC_RUST_DATA_PLANE_ENV = "MCC_RUST_DATA_PLANE"
MCC_INTERNAL_BACKEND_PORT_ENV = "MCC_INTERNAL_BACKEND_PORT"

_EMIT_LOCK = threading.Lock()


def runtime_snapshot_path(config_dir: Path | None = None) -> Path:
    """Return the runtime snapshot JSON path, respecting ``MCC_RUNTIME_SNAPSHOT_PATH``."""
    override = os.environ.get(RUNTIME_SNAPSHOT_PATH_ENV, "").strip()
    if override:
        return Path(override)
    base_dir = config_dir if config_dir is not None else config_dir_path()
    return base_dir / RUNTIME_SNAPSHOT_FILENAME


def _parse_bool_env(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _parse_optional_port_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        parsed = int(raw)
    except ValueError:
        return None
    return parsed if 1 <= parsed <= 65535 else None


def _safe_proxy_chains() -> ProxyChains:
    try:
        return current_proxy_chains()
    except Exception:
        return ProxyChains()


def _safe_model_overrides_document() -> dict[str, Any]:
    try:
        return dict(current_model_overrides().as_document())
    except Exception:
        return {"providers": {}, "models": {}}


def _provider_proxy_chain_values(
    provider_id: str,
    static_proxy: str,
    chains: ProxyChains,
) -> list[str]:
    chain = chains.chains.get(provider_id)
    if chain is not None and chain.enabled:
        resolved: list[str] = []
        for entry in chain.entries:
            if entry.paused:
                continue
            if not entry.proxy:
                resolved.append("direct")
                continue
            endpoint = chains.proxies.get(entry.proxy)
            resolved.append(endpoint.url if endpoint is not None else entry.proxy)
        if resolved:
            return resolved
    return [static_proxy] if static_proxy else []


def _static_oauth_slots(
    provider_id: str,
    settings: Settings,
    descriptor: ProviderDescriptor,
) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    if provider_id == "anthropic_oauth":
        try:
            records = load_anthropic_accounts(migrate=False)
        except Exception:
            records = []
        for record in records:
            access_token = record.tokens.access_token or ""
            refresh_token = record.tokens.refresh_token or ""
            slots.append(
                {
                    "slot_index": len(slots),
                    "kind": "oauth",
                    "label": mask_key_label(access_token)
                    if access_token
                    else record.id,
                    "source": record.origin or "mcc",
                    "enabled": True,
                    "account_id": record.id,
                    "expires_at_unix_s": record.tokens.expires_at,
                    "secret": access_token or None,
                    "refresh_token": refresh_token or None,
                    "metadata": {
                        "is_shared": bool(record.is_shared),
                        "subscription_type": record.tokens.subscription_type,
                    },
                }
            )
        if not slots:
            try:
                cc_tokens = load_claude_code_tokens()
            except Exception:
                cc_tokens = None
            if cc_tokens is not None and cc_tokens.access_token:
                slots.append(
                    {
                        "slot_index": len(slots),
                        "kind": "oauth",
                        "label": mask_key_label(cc_tokens.access_token),
                        "source": "claude_code",
                        "enabled": True,
                        "account_id": None,
                        "expires_at_unix_s": cc_tokens.expires_at,
                        "secret": cc_tokens.access_token,
                        "refresh_token": cc_tokens.refresh_token or None,
                        "metadata": {
                            "is_shared": True,
                            "subscription_type": cc_tokens.subscription_type,
                        },
                    }
                )
        raw_setting = str(
            getattr(settings, descriptor.credential_attr or "", "") or ""
        ).strip()
        if (
            not slots
            and raw_setting
            and raw_setting != ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE
        ):
            slots.append(
                {
                    "slot_index": 0,
                    "kind": "oauth",
                    "label": mask_key_label(raw_setting),
                    "source": "env",
                    "enabled": True,
                    "account_id": None,
                    "expires_at_unix_s": None,
                    "secret": raw_setting,
                    "refresh_token": None,
                    "metadata": {},
                }
            )
        return slots

    if provider_id in ("chatgpt_oauth", "openai"):
        try:
            records = load_chatgpt_accounts(migrate=False)
        except Exception:
            records = []
        for record in records:
            tokens = record.tokens if isinstance(record.tokens, Mapping) else {}
            access_token = str(tokens.get("access_token") or "")
            refresh_token = str(tokens.get("refresh_token") or "")
            expires_raw = tokens.get("expires_at")
            expires_at = (
                int(expires_raw) if isinstance(expires_raw, (int, float)) else None
            )
            slots.append(
                {
                    "slot_index": len(slots),
                    "kind": "oauth",
                    "label": mask_key_label(access_token)
                    if access_token
                    else record.id,
                    "source": record.origin or "mcc",
                    "enabled": True,
                    "account_id": record.id,
                    "expires_at_unix_s": expires_at,
                    "secret": access_token or None,
                    "refresh_token": refresh_token or None,
                    "metadata": {"is_shared": bool(record.is_shared)},
                }
            )
        raw_setting = str(
            getattr(settings, descriptor.credential_attr or "", "") or ""
        ).strip()
        if (
            not slots
            and raw_setting
            and raw_setting != CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE
        ):
            slots.append(
                {
                    "slot_index": 0,
                    "kind": "oauth",
                    "label": mask_key_label(raw_setting),
                    "source": "env",
                    "enabled": True,
                    "account_id": None,
                    "expires_at_unix_s": None,
                    "secret": raw_setting,
                    "refresh_token": None,
                    "metadata": {},
                }
            )
        return slots

    if provider_id == "antigravity_oauth":
        try:
            records = load_antigravity_accounts(migrate=False)
        except Exception:
            records = []
        for record in records:
            access_token = record.tokens.access_token or ""
            refresh_token = record.tokens.refresh_token or ""
            slots.append(
                {
                    "slot_index": len(slots),
                    "kind": "oauth",
                    "label": mask_key_label(access_token)
                    if access_token
                    else record.id,
                    "source": "mcc",
                    "enabled": True,
                    "account_id": record.id,
                    "expires_at_unix_s": record.tokens.expires_at,
                    "secret": access_token or None,
                    "refresh_token": refresh_token or None,
                    "metadata": {
                        "project_id": record.tokens.project_id,
                    },
                }
            )
        raw_setting = str(
            getattr(settings, descriptor.credential_attr or "", "") or ""
        ).strip()
        if (
            not slots
            and raw_setting
            and raw_setting != ANTIGRAVITY_OAUTH_MANAGED_CREDENTIAL_REFERENCE
        ):
            slots.append(
                {
                    "slot_index": 0,
                    "kind": "oauth",
                    "label": mask_key_label(raw_setting),
                    "source": "env",
                    "enabled": True,
                    "account_id": None,
                    "expires_at_unix_s": None,
                    "secret": raw_setting,
                    "refresh_token": None,
                    "metadata": {},
                }
            )
        return slots

    return slots


def _static_provider_snapshot(
    descriptor: ProviderDescriptor,
    settings: Settings,
    *,
    chains: ProxyChains,
    cached_models: Mapping[str, Iterable[str]],
    connected_set: frozenset[str],
) -> dict[str, Any]:
    provider_id = descriptor.provider_id
    base_url = ""
    if descriptor.base_url_attr:
        base_url = str(getattr(settings, descriptor.base_url_attr, "") or "").strip()
    if not base_url:
        base_url = descriptor.default_base_url or ""

    static_proxy = ""
    if descriptor.proxy_attr:
        static_proxy = str(getattr(settings, descriptor.proxy_attr, "") or "").strip()

    if provider_id in (
        "anthropic_oauth",
        "chatgpt_oauth",
        "openai",
        "antigravity_oauth",
    ):
        credentials = _static_oauth_slots(provider_id, settings, descriptor)
    else:
        raw_cred = ""
        if descriptor.credential_attr:
            raw_cred = str(getattr(settings, descriptor.credential_attr, "") or "")
        keys = parse_credential_keys(raw_cred)
        credentials = [
            {
                "slot_index": index,
                "kind": "api_key",
                "label": mask_key_label(key),
                "source": "env",
                "enabled": True,
                "account_id": None,
                "expires_at_unix_s": None,
                "secret": key,
                "refresh_token": None,
                "metadata": {},
            }
            for index, key in enumerate(keys)
        ]
        if not credentials and descriptor.static_credential:
            credentials.append(
                {
                    "slot_index": 0,
                    "kind": "anonymous",
                    "label": "public",
                    "source": "catalog",
                    "enabled": True,
                    "account_id": None,
                    "expires_at_unix_s": None,
                    "secret": descriptor.static_credential,
                    "refresh_token": None,
                    "metadata": {},
                }
            )

    surfaces = [
        surface.value if hasattr(surface, "value") else str(surface)
        for surface in declared_surfaces_for(provider_id)
    ]
    connected = provider_id in connected_set or bool(credentials)
    if descriptor.local and base_url:
        connected = True

    return {
        "provider_id": provider_id,
        "display_name": descriptor.display_name,
        "provider_type": provider_id,
        "custom": False,
        "base_url": base_url,
        "enabled": True,
        "connected": connected,
        "models": sorted(set(cached_models.get(provider_id, ()))),
        "headers": {},
        "effective_surfaces": surfaces,
        "proxy_chain": _provider_proxy_chain_values(provider_id, static_proxy, chains),
        "credentials": credentials,
    }


def _custom_provider_snapshot(
    entry: CustomProviderEntry,
    *,
    chains: ProxyChains,
    cached_models: Mapping[str, Iterable[str]],
) -> dict[str, Any]:
    credentials = [
        {
            "slot_index": index,
            "kind": "api_key",
            "label": mask_key_label(key),
            "source": "custom_registry",
            "enabled": bool(entry.enabled),
            "account_id": None,
            "expires_at_unix_s": None,
            "secret": key,
            "refresh_token": None,
            "metadata": {},
        }
        for index, key in enumerate(entry.api_keys)
    ]
    return {
        "provider_id": entry.provider_id,
        "display_name": entry.display_name,
        "provider_type": "custom_openai",
        "custom": True,
        "base_url": entry.base_url,
        "enabled": bool(entry.enabled),
        "connected": bool(entry.enabled and entry.api_keys),
        "models": sorted(set(cached_models.get(entry.provider_id, ()))),
        "headers": {},
        "effective_surfaces": list(entry.surfaces),
        "proxy_chain": _provider_proxy_chain_values(
            entry.provider_id, entry.proxy or "", chains
        ),
        "credentials": credentials,
    }


def _routes_snapshot(settings: Settings) -> dict[str, Any]:
    rails: dict[str, list[str]] = {}
    paused_rails: dict[str, list[str]] = {}
    model_fallbacks: dict[str, list[str]] = {}

    for model_key, chain_key, paused_key in ROUTE_PAUSE_KEYS:
        rail_name = model_key.lower()
        primary = str(getattr(settings, rail_name, "") or "").strip()
        chain_refs = list(
            parse_model_ref_list(getattr(settings, chain_key.lower(), "") or "")
        )
        rail_entries = ([primary] if primary else []) + [
            ref for ref in chain_refs if ref != primary
        ]
        if rail_entries:
            rails[rail_name] = rail_entries
        if chain_refs:
            model_fallbacks[rail_name] = chain_refs
        paused_refs = list(
            parse_model_ref_list(getattr(settings, paused_key.lower(), "") or "")
        )
        if paused_refs:
            paused_rails[rail_name] = paused_refs

    return {
        "default_model": str(getattr(settings, "model", "") or ""),
        "rails": rails,
        "paused_rails": paused_rails,
        "model_fallbacks": model_fallbacks,
    }


def _proxy_chains_snapshot(chains: ProxyChains) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for scope_id, chain in sorted(chains.chains.items()):
        entries: list[dict[str, Any]] = []
        for entry in chain.entries:
            endpoint = chains.proxies.get(entry.proxy) if entry.proxy else None
            if not entry.proxy:
                label = "Direct (no proxy)"
                proxy_url = ""
                kind = "direct"
            else:
                proxy_url = endpoint.url if endpoint is not None else ""
                label = (
                    endpoint.label
                    if endpoint is not None and endpoint.label
                    else mask_proxy_label(proxy_url or entry.proxy)
                )
                kind = "proxy"
            entries.append(
                {
                    "id": str(entry.proxy),
                    "label": label,
                    "proxy_url": proxy_url,
                    "kind": kind,
                    "enabled": not bool(entry.paused),
                }
            )
        result[scope_id] = {
            "enabled": bool(chain.enabled),
            "rotation": str(chain.policy),
            "direct_fallback": bool(chain.direct_fallback),
            "entries": entries,
        }
    return result


def build_runtime_snapshot(
    settings: Settings,
    *,
    generation_id: int = 1,
    trigger: str = "startup",
    config_dir: Path | None = None,
    cached_models: Mapping[str, Iterable[str]] | None = None,
    catalogue_inputs: CatalogueSnapshotInputs | None = None,
    last_refresh_at: float | None = None,
    catalogue_from_store: bool = False,
    connected_provider_ids: Sequence[str] | None = None,
    emitted_at_unix_ms: int | None = None,
) -> dict[str, Any]:
    """Build the versioned runtime snapshot strictly offline (zero network calls)."""
    resolved_config_dir = config_dir if config_dir is not None else config_dir_path()
    port = int(settings.port)
    remote_port_raw = getattr(settings, "remote_port", None)
    remote_port = (
        int(remote_port_raw)
        if isinstance(remote_port_raw, int) and 1 <= remote_port_raw <= 65535
        else None
    )
    chains = _safe_proxy_chains()
    model_map: Mapping[str, Iterable[str]] = cached_models or {}
    connected_set = frozenset(connected_provider_ids or ())

    providers: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for provider_id, descriptor in sorted(PROVIDER_CATALOG.items()):
        seen_ids.add(provider_id)
        providers.append(
            _static_provider_snapshot(
                descriptor,
                settings,
                chains=chains,
                cached_models=model_map,
                connected_set=connected_set,
            )
        )

    try:
        custom_entries = get_provider_registry().list_custom()
    except Exception:
        custom_entries = ()
    for entry in custom_entries:
        if entry.provider_id in seen_ids:
            continue
        seen_ids.add(entry.provider_id)
        providers.append(
            _custom_provider_snapshot(
                entry,
                chains=chains,
                cached_models=model_map,
            )
        )

    models_dev_gen = (
        list(catalogue_inputs.models_dev_generation)
        if catalogue_inputs is not None
        and catalogue_inputs.models_dev_generation is not None
        else None
    )
    cached_counts = {
        provider_id: len(set(models))
        for provider_id, models in sorted(model_map.items())
    }

    inbound_token = str(getattr(settings, "anthropic_auth_token", "") or "").strip()
    inbound_token_sha256 = (
        hashlib.sha256(inbound_token.encode("utf-8")).hexdigest()
        if inbound_token
        else None
    )

    return {
        "schema_version": RUNTIME_SNAPSHOT_SCHEMA_VERSION,
        "generation_id": max(1, int(generation_id)),
        "emitted_at_unix_ms": int(
            emitted_at_unix_ms if emitted_at_unix_ms is not None else time.time() * 1000
        ),
        "trigger": str(trigger or "runtime"),
        "config_dir": str(resolved_config_dir),
        "port": port,
        "internal_backend_port": _parse_optional_port_env(
            MCC_INTERNAL_BACKEND_PORT_ENV
        ),
        "rust_data_plane_enabled": _parse_bool_env(MCC_RUST_DATA_PLANE_ENV),
        "server": {
            "host": str(settings.host),
            "port": port,
            "log_level": str(settings.log_level),
            "has_inbound_auth_token": bool(inbound_token),
            "inbound_auth_token_sha256": inbound_token_sha256,
            "proxy_runner_ports": str(
                getattr(settings, "proxy_runner_ports", "") or ""
            ),
            "remote_port": remote_port,
        },
        "routes": _routes_snapshot(settings),
        "providers": providers,
        "model_overrides": _safe_model_overrides_document(),
        "proxy_chains": _proxy_chains_snapshot(chains),
        "catalogue": {
            "model_cache_revision": int(
                catalogue_inputs.model_cache_revision
                if catalogue_inputs is not None
                else 0
            ),
            "models_dev_generation": models_dev_gen,
            "cached_model_counts": cached_counts,
            "last_refresh_at_unix_s": last_refresh_at,
            "from_store": bool(catalogue_from_store),
        },
    }


def emit_runtime_snapshot(
    settings: Settings,
    *,
    generation_id: int = 1,
    trigger: str = "startup",
    config_dir: Path | None = None,
    cached_models: Mapping[str, Iterable[str]] | None = None,
    catalogue_inputs: CatalogueSnapshotInputs | None = None,
    last_refresh_at: float | None = None,
    catalogue_from_store: bool = False,
    connected_provider_ids: Sequence[str] | None = None,
    snapshot_path: Path | None = None,
) -> Path | None:
    """Build and atomically write the owner-only runtime snapshot, never failing callers."""
    try:
        resolved_dir = config_dir if config_dir is not None else config_dir_path()
        target = (
            snapshot_path
            if snapshot_path is not None
            else runtime_snapshot_path(resolved_dir)
        )
        payload = build_runtime_snapshot(
            settings,
            generation_id=generation_id,
            trigger=trigger,
            config_dir=resolved_dir,
            cached_models=cached_models,
            catalogue_inputs=catalogue_inputs,
            last_refresh_at=last_refresh_at,
            catalogue_from_store=catalogue_from_store,
            connected_provider_ids=connected_provider_ids,
        )
        raw_bytes = json_document_bytes(payload)
        with _EMIT_LOCK:
            write_owner_only_bytes(target, raw_bytes)
        return target
    except Exception as exc:
        logger.warning(
            "Runtime snapshot emission failed (trigger={}): exc_type={}",
            trigger,
            type(exc).__name__,
        )
        return None
