"""Admin CRUD for dynamic custom OpenAI-compatible providers.

Every route here codes against ``config.provider_registry.ProviderRegistry``
directly. An earlier version of this module carried its own duck-typed mirror
of that contract because the registry landed in a parallel worktree; the two
drifted, and the mismatch made *every* create return HTTP 500 while the tests
stayed green against a fake shaped like the guess.
"""

import asyncio
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from loguru import logger
from pydantic import BaseModel

from my_claude_code.api.affinity_policy_view import cache_affinity_policy_payload
from my_claude_code.api.model_admin import provider_endpoint_summary
from my_claude_code.config.admin.route_refs import (
    PausedPair,
    updates_pausing_provider,
    updates_removing_provider,
    updates_unpausing,
)
from my_claude_code.config.affinity_policy import (
    AFFINITY_DEFAULT_BODY_KEY,
    AFFINITY_DEFAULT_HEADER_NAME,
    AffinityPolicy,
    affinity_names_policy,
    current_affinity_policies,
    normalize_affinity_policy,
    write_affinity_policy_row,
)
from my_claude_code.config.constants import (
    DEFAULT_DISCOVERY_MODE,
    DISCOVERY_MODES,
)
from my_claude_code.config.credential_names import (
    credential_fingerprint,
    custom_pool_id,
    forget_credentials,
    forget_pool,
    set_name,
)
from my_claude_code.config.media_surfaces import (
    CUSTOM_MEDIA_OPERATIONS,
    MEDIA_ENCODING_JSON,
    MEDIA_ENCODING_MULTIPART,
)
from my_claude_code.config.model_overrides import (
    ModelParameterOverrides,
    current_model_overrides,
)
from my_claude_code.config.provider_registry import (
    CUSTOM_CACHE_AFFINITY_MODES,
    CUSTOM_PROVIDER_SURFACES,
    CustomProviderEntry,
    ProviderRegistry,
    custom_provider_id,
    get_provider_registry,
    normalize_catalog_identifier,
    normalize_custom_cache_affinity,
    normalize_custom_media_encodings,
    normalize_custom_media_operations,
    normalize_custom_surfaces,
    normalize_discovery_mode,
)
from my_claude_code.config.reasoning_enum import normalize_effort_words
from my_claude_code.config.settings import Settings
from my_claude_code.core.usage.reading import READINGS
from my_claude_code.core.usage_capture import OBSERVER as USAGE_OBSERVER
from my_claude_code.providers.runtime.discovery import catalog_directory_snapshot
from my_claude_code.providers.runtime.rotating import RotatingProvider

from .admin_routes import (
    _CredentialKeyNameRequest,
    _CredentialKeyOrderRequest,
    _fingerprints,
    _key_rows,
    _mask_credential_key,
    _reordered_pool,
    require_loopback_admin,
)
from .dependencies import get_services
from .ports import ApiServices

router = APIRouter()

#: What each wire API is called on the card. The values are the registry's;
#: these are the words beside the checkboxes.
CUSTOM_PROVIDER_SURFACE_LABELS: dict[str, str] = {
    "chat_completions": "Chat Completions (/chat/completions)",
    "responses": "Responses (/responses)",
    "messages": "Messages (/messages)",
}

CUSTOM_CACHE_AFFINITY_LABELS: dict[str, str] = {
    "off": "Off (default)",
    "body": "Body only (prompt_cache_key)",
    "header": "Header only (x-affinity)",
    "both": "Both (prompt_cache_key + x-affinity)",
}

#: The media endpoints the card offers (7.67.0), in the registry's order.
#: Each is OpenAI's own path under the provider's base URL.
CUSTOM_MEDIA_OPERATION_LABELS: dict[str, str] = {
    "image_generate": "Image generation (/images/generations)",
    "image_edit": "Image edits (/images/edits)",
    "image_variation": "Image variations (/images/variations)",
    "speech": "Speech (/audio/speech)",
    "transcribe": "Transcription (/audio/transcriptions)",
    "translate": "Translation (/audio/translations)",
    "video": "Video jobs (/videos, /videos/{id})",
    "video_edit": "Video edits (/videos/edits)",
    "ocr": "OCR (/ocr)",
    "music_generate": "Music generation (/audio/generations)",
    "sfx_generate": "Sound effects (/audio/sound-effects)",
}

ROTATION_POLICIES = ("single", "round_robin", "least_used", "failover")
DEFAULT_ROTATION = "failover"
HOT_RELOAD_REASON = "custom_provider_change"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def get_custom_provider_registry() -> ProviderRegistry:
    """Return the process-wide custom provider registry singleton."""
    return get_provider_registry()


class CustomProviderCreatePayload(BaseModel):
    """Payload for registering one custom provider."""

    display_name: str
    base_url: str
    api_key: str
    credential_rotation: str = DEFAULT_ROTATION
    proxy: str | None = None
    # Which wire APIs this host serves. Absent -- every client written before
    # 7.33.0, and the card with nothing ticked beyond the default -- means Chat
    # Completions alone, which is what a custom provider has always spoken.
    surfaces: list[str] | None = None
    # The media endpoints this host serves (7.67.0). Absent or empty: none,
    # which is every custom provider before this field existed.
    media_operations: list[str] | None = None
    # Optional per-operation wire encoding (``"json"`` | ``"multipart"``)
    # for declared ``media_operations`` (8.79.0).
    media_encodings: dict[str, str] | None = None
    # Opt-in per-card worker cache affinity (``"off"`` | ``"body"`` |
    # ``"header"`` | ``"both"``). Absent or ``"off"`` keeps v8.28.0 bytes.
    cache_affinity: str | None = None
    # 8.89.0: the configurable names of the shared per-provider policy (the
    # mode above stays the registry entry's authority). Absent or empty --
    # every client written before this release -- means the defaults
    # (x-affinity, prompt_cache_key, no session header).
    cache_affinity_header_name: str | None = None
    cache_affinity_body_key: str | None = None
    cache_affinity_session_header: str | None = None
    # 8.91.0: the card's opt-in incoming client session preservation (off by
    # default; refused for the §4.2 protected providers like every generic
    # field).
    cache_affinity_incoming: bool | None = None
    # PR-D5 (Obj 1 Q3, Danube 032 parity): optional explicit catalog identifiers
    # and discovery mode. Absent keeps unambiguous host auto-match and live_listing.
    models_dev_bucket: str | None = None
    litellm_provider: str | None = None
    discovery_mode: str | None = None


class CustomProviderUpdatePayload(BaseModel):
    """Partial update for one custom provider."""

    display_name: str | None = None
    base_url: str | None = None
    proxy: str | None = None
    enabled: bool | None = None
    credential_rotation: str | None = None
    # A comma list, or a JSON list, of the effort words this host accepts.
    # An empty string forgets the learned vocabulary and restores the generic
    # OpenAI enum; ``None`` (absent) leaves it untouched.
    reasoning_effort_enum: str | list[str] | None = None
    # The wire APIs this host serves. ``None`` (absent) leaves the declaration
    # untouched; a list replaces it wholesale, which is what a checkbox group
    # submits.
    surfaces: list[str] | None = None
    # The media endpoints, the same way: absent leaves them, a list (empty
    # included) replaces them.
    media_operations: list[str] | None = None
    # Optional per-operation wire encoding map; ``None`` leaves untouched.
    media_encodings: dict[str, str] | None = None
    # Absent leaves cache affinity unchanged; a valid mode replaces it.
    cache_affinity: str | None = None
    # 8.89.0: the policy names. Absent leaves a name unchanged; an empty
    # string resets it to the default (no session header for
    # ``cache_affinity_session_header``).
    cache_affinity_header_name: str | None = None
    cache_affinity_body_key: str | None = None
    cache_affinity_session_header: str | None = None
    # 8.91.0: ``None`` leaves the incoming opt-in as it is; a boolean sets it.
    cache_affinity_incoming: bool | None = None
    # PR-D5: absent leaves untouched; null/"" clears back to automatic/default.
    models_dev_bucket: str | None = None
    litellm_provider: str | None = None
    discovery_mode: str | None = None


class CustomProviderKeyPayload(BaseModel):
    """Single API key appended to one custom provider."""

    api_key: str
    name: str = ""


class CustomProviderMediaProbePayload(BaseModel):
    """Optional target model when probing a custom provider's media dialects."""

    model: str = ""


def _validate_display_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise HTTPException(status_code=422, detail="Display name is empty")
    return name


def _validate_base_url(value: str) -> str:
    url = value.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise HTTPException(
            status_code=422,
            detail="base_url must be an http(s) URL",
        )
    return url


def _validate_api_key(value: str) -> str:
    key = value.strip()
    if not key:
        raise HTTPException(status_code=422, detail="API key is empty")
    if "," in key:
        raise HTTPException(
            status_code=422,
            detail="Paste a single API key without commas",
        )
    return key


def _validate_rotation(value: str) -> str:
    rotation = value.strip()
    if rotation not in ROTATION_POLICIES:
        raise HTTPException(
            status_code=422,
            detail=(
                "credential_rotation must be one of: " + ", ".join(ROTATION_POLICIES)
            ),
        )
    return rotation


def _normalize_proxy(value: str | None) -> str | None:
    if value is None:
        return None
    proxy = value.strip()
    if not proxy:
        return None
    parsed = urlsplit(proxy)
    if parsed.scheme not in {"http", "https", "socks5", "socks5h"}:
        raise HTTPException(
            status_code=422,
            detail="proxy must be an http(s) or socks5 URL",
        )
    return proxy


def _provider_id_for(display_name: str) -> str:
    """Return the id this display name claims, rejecting names that slug empty."""
    provider_id = custom_provider_id(display_name)
    if not provider_id:
        raise HTTPException(
            status_code=422,
            detail="Display name must contain at least one letter or digit",
        )
    return provider_id


def _validated_media_operations(value: list[str] | None) -> tuple[str, ...]:
    """The registry's own check, answered as the chat surfaces' one is."""
    try:
        return normalize_custom_media_operations(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _validated_media_encodings(
    value: dict[str, str] | None, *, operations: tuple[str, ...]
) -> dict[str, str]:
    try:
        return dict(normalize_custom_media_encodings(value, operations=operations))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _validated_cache_affinity(value: str | None) -> str:
    """Validate custom provider ``cache_affinity`` mode via the registry."""
    try:
        return normalize_custom_cache_affinity(value)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _custom_affinity_policy(entry: CustomProviderEntry) -> AffinityPolicy:
    """This custom card's effective policy: registry mode + stored names."""
    stored = current_affinity_policies().get(entry.provider_id)
    return AffinityPolicy(
        mode=entry.cache_affinity,
        header_name=(stored.header_name if stored else AFFINITY_DEFAULT_HEADER_NAME),
        body_key=stored.body_key if stored else AFFINITY_DEFAULT_BODY_KEY,
        session_header=stored.session_header if stored else None,
        incoming=stored.incoming if stored else False,
    )


def _validated_affinity_policy(
    provider_id: str,
    *,
    mode: str | None,
    header_name: str | None,
    body_key: str | None,
    session_header: str | None,
    incoming: bool | None = None,
    existing: AffinityPolicy | None = None,
) -> AffinityPolicy:
    """Validate submitted policy names with the shared validator (422 on error).

    ``None`` keeps the field as ``existing`` has it (or the default when there
    is none); an empty string resets to the default (no session header for
    ``session_header``). ``mode`` falls back to ``existing`` then ``off``.
    ``incoming`` (8.91.0) is the boolean opt-in, off by default.
    """
    resolved_mode = mode if mode is not None else (existing.mode if existing else None)
    resolved_header = (
        header_name
        if header_name is not None
        else (existing.header_name if existing else None)
    )
    resolved_body = (
        body_key if body_key is not None else (existing.body_key if existing else None)
    )
    resolved_session = (
        session_header
        if session_header is not None
        else (existing.session_header if existing else None)
    )
    resolved_incoming = (
        incoming if incoming is not None else (existing.incoming if existing else None)
    )
    try:
        return normalize_affinity_policy(
            provider_id,
            mode=resolved_mode,
            header_name=resolved_header,
            body_key=resolved_body,
            session_header=resolved_session,
            incoming=resolved_incoming,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _save_custom_affinity_policy(provider_id: str, policy: AffinityPolicy) -> None:
    """Store a custom card's configurable names (its mode lives in the registry)."""
    write_affinity_policy_row(provider_id, affinity_names_policy(policy))


def _registry_get_or_404(
    registry: ProviderRegistry, provider_id: str
) -> CustomProviderEntry:
    entry = registry.get(provider_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Unknown custom provider")
    return entry


def _serialize_entry(
    entry: CustomProviderEntry,
    cached_models: dict[str, frozenset[str]],
    *,
    overrides: ModelParameterOverrides | None = None,
    observed_by_provider: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    unlabeled_by_provider: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    if not entry.enabled:
        status = "disabled"
    elif entry.api_keys:
        status = "configured"
    else:
        status = "missing_key"
    models = sorted(cached_models.get(entry.provider_id, ()))
    observed_rows = (
        observed_by_provider.get(entry.provider_id)
        if observed_by_provider is not None
        else None
    )
    unlabeled_attempt = (
        unlabeled_by_provider.get(entry.provider_id)
        if unlabeled_by_provider is not None
        else None
    )
    endpoint_summary = provider_endpoint_summary(
        entry.provider_id,
        custom_surfaces=entry.surfaces,
        model_ids=models,
        overrides=overrides,
        observed_rows=observed_rows,
        unlabeled_attempt=unlabeled_attempt,
    )
    return {
        "provider_id": entry.provider_id,
        "display_name": entry.display_name,
        "base_url": entry.base_url,
        "key_count": len(entry.api_keys),
        "masked_keys": [_mask_credential_key(key) for key in entry.api_keys],
        "credential_rotation": entry.credential_rotation,
        "proxy": entry.proxy,
        "enabled": entry.enabled,
        "model_count": len(models),
        "status": status,
        "models": models,
        "added_at": entry.added_at,
        "reasoning_effort_enum": (
            None
            if entry.reasoning_effort_enum is None
            else list(entry.reasoning_effort_enum)
        ),
        "reasoning_field_ignored": entry.reasoning_field_ignored,
        "reasoning_probe_status": entry.reasoning_probe_status,
        "reasoning_probed_at": entry.reasoning_probed_at,
        "reasoning_dialect_label": _dialect_label(entry),
        "media_probe_status": entry.media_probe_status,
        "media_probed_at": entry.media_probed_at,
        "media_dialect_summary": entry.media_dialect_summary,
        "media_dialect_label": _media_dialect_label(entry),
        # What this host serves, and the whole vocabulary the card may offer.
        # The second is sent rather than hardcoded in the page for the same
        # reason ``editable_parameters`` is on the Models payload: adding a
        # surface must be one change here, not two.
        "surfaces": list(entry.surfaces),
        "available_surfaces": [
            {"value": value, "label": CUSTOM_PROVIDER_SURFACE_LABELS[value]}
            for value in CUSTOM_PROVIDER_SURFACES
        ],
        "auto_paused_refs": [
            {"paused_key": paused_key, "model_ref": model_ref}
            for paused_key, model_ref in entry.auto_paused_refs
        ],
        # The media endpoints it serves and the vocabulary the card offers,
        # sent for the same reason ``available_surfaces`` is.
        "media_operations": list(entry.media_operations),
        "available_media_operations": [
            {"value": value, "label": CUSTOM_MEDIA_OPERATION_LABELS[value]}
            for value in CUSTOM_MEDIA_OPERATIONS
        ],
        "media_encodings": dict(entry.media_encodings),
        "available_media_encodings": [
            {"value": "", "label": "Auto"},
            {"value": MEDIA_ENCODING_JSON, "label": "JSON"},
            {"value": MEDIA_ENCODING_MULTIPART, "label": "Multipart"},
        ],
        "cache_affinity": entry.cache_affinity,
        "available_cache_affinity_modes": [
            {"value": value, "label": CUSTOM_CACHE_AFFINITY_LABELS[value]}
            for value in CUSTOM_CACHE_AFFINITY_MODES
        ],
        # 8.89.0: the uniform cache-affinity / session block every card carries
        # (the same shape a built-in card's provider_status entry gets).
        "cache_affinity_policy": cache_affinity_policy_payload(
            entry.provider_id,
            custom=True,
            custom_surfaces=entry.surfaces,
            policy=_custom_affinity_policy(entry),
        ),
        "endpoint_summary": endpoint_summary,
        "models_dev_bucket": entry.models_dev_bucket,
        "litellm_provider": entry.litellm_provider,
        "discovery_mode": entry.discovery_mode or DEFAULT_DISCOVERY_MODE,
        "available_discovery_modes": list(DISCOVERY_MODES),
    }


def _dialect_label(entry: CustomProviderEntry) -> str:
    """One line for the card saying what the host was measured doing.

    Never the key, never the response body -- a status word, the vocabulary
    itself, and the day it was established.
    """
    when = entry.reasoning_probed_at[:10]
    suffix = f" on {when}" if when else ""
    if entry.reasoning_effort_enum:
        words = ", ".join(entry.reasoning_effort_enum)
        return f"learned {{{words}}}{suffix}"
    if entry.reasoning_field_ignored:
        return f"ignored{suffix}"
    if entry.reasoning_probe_status:
        return f"unknown ({entry.reasoning_probe_status}){suffix}"
    return "unknown (not probed)"


def _media_dialect_label(entry: CustomProviderEntry) -> str:
    """One concise line for the card saying what the media host was measured doing."""

    when = entry.media_probed_at[:10]
    suffix = f" on {when}" if when else ""
    status = entry.media_probe_status
    summary = entry.media_dialect_summary
    if status and summary:
        if summary.startswith(status):
            return f"{summary}{suffix}"
        return f"{status} ({summary}){suffix}"
    if summary:
        return f"{summary}{suffix}"
    if status:
        return f"{status}{suffix}"
    return "unknown (not probed)"


def _discovery_target(entry: CustomProviderEntry) -> str | None:
    """Return the id worth probing after a mutation, or ``None``.

    A disabled or keyless entry has no resolvable provider, so asking for its
    ``/models`` would only manufacture an error to show the user.
    """
    if entry.enabled and entry.api_keys:
        return entry.provider_id
    return None


def _invalidate_custom_usage(provider_id: str) -> None:
    """Clear stale usage readings/observations when a custom provider changes."""
    READINGS.invalidate(provider_id)
    USAGE_OBSERVER.invalidate(provider_id)


async def _reload_provider_runtime(
    services: ApiServices, *, refresh_provider_id: str | None = None
) -> dict[str, Any]:
    """Republish the provider generation after a registry mutation.

    Passing ``refresh_provider_id`` swaps the generation's blanket background
    sweep for one awaited, provider-scoped discovery -- the whole point being
    that a brand-new upstream is queried exactly once, and that its answer is
    what the response reports.
    """
    return await services.admin.reload_providers(
        reason=HOT_RELOAD_REASON, refresh_provider_id=refresh_provider_id
    )


def _attach_discovery(
    result: dict[str, Any], discovery: Mapping[str, Any]
) -> dict[str, Any]:
    """Fold one discovery outcome into a serialized entry."""
    if not discovery:
        return result
    result["discovery"] = dict(discovery)
    if not discovery.get("ok", True):
        # Kept alongside the richer block: the dashboard has surfaced
        # ``test_error`` since the card existed.
        result["test_error"] = str(discovery.get("error_type", "discovery_failed"))
    return result


_CATALOG_SOURCES = frozenset({"all", "models_dev", "litellm"})


def _compact_catalog_entry(raw: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    """Normalize one offline directory summary row for the dashboard browser."""

    if source == "models_dev":
        entry_id = str(raw.get("bucket_id") or "").strip()
        name = str(raw.get("name") or entry_id).strip() or entry_id
        base_url_raw = raw.get("api")
        base_url = (
            base_url_raw.strip()
            if isinstance(base_url_raw, str) and base_url_raw.strip()
            else None
        )
        modes = [
            str(item).strip()
            for item in (raw.get("types") or raw.get("output_modalities") or ())
            if isinstance(item, str) and item.strip()
        ]
        models_dev_bucket: str | None = entry_id or None
        litellm_provider: str | None = None
    else:
        entry_id = str(raw.get("litellm_provider") or "").strip()
        name = entry_id
        base_url = None
        modes = [
            str(item).strip()
            for item in (raw.get("modes") or raw.get("output_modalities") or ())
            if isinstance(item, str) and item.strip()
        ]
        models_dev_bucket = None
        litellm_provider = entry_id or None
    return {
        "source": source,
        "id": entry_id,
        "name": name,
        "base_url": base_url,
        "model_count": int(raw.get("model_count") or 0),
        "media_count": int(raw.get("media_count") or 0),
        "active_model_count": int(raw.get("active_model_count") or 0),
        "deprecated_count": int(raw.get("deprecated_count") or 0),
        "models_dev_bucket": models_dev_bucket,
        "litellm_provider": litellm_provider,
        "discovery_mode": source,
        "modes_summary": ", ".join(modes[:6])
        + (f" (+{len(modes) - 6})" if len(modes) > 6 else ""),
    }


@router.get("/admin/api/catalog-directory")
async def get_catalog_directory(
    request: Request,
    q: str = Query(default=""),
    source: str = Query(default="all"),
    media_only: bool = Query(default=False),
):
    """Return read-only offline directory entries from cached models.dev & LiteLLM."""
    require_loopback_admin(request)
    normalized_source = source.strip().lower() or "all"
    if normalized_source not in _CATALOG_SOURCES:
        raise HTTPException(
            status_code=422,
            detail="source must be one of: all, models_dev, litellm",
        )
    snapshot = await asyncio.to_thread(catalog_directory_snapshot)
    raw_sources = snapshot.get("sources_available")
    sources_available = {
        "models_dev": bool(
            raw_sources.get("models_dev")
            if isinstance(raw_sources, Mapping)
            else bool(snapshot.get("models_dev"))
        ),
        "litellm": bool(
            raw_sources.get("litellm")
            if isinstance(raw_sources, Mapping)
            else bool(snapshot.get("litellm"))
        ),
    }
    entries: list[dict[str, Any]] = []
    if normalized_source in {"all", "models_dev"}:
        entries.extend(
            _compact_catalog_entry(row, source="models_dev")
            for row in (snapshot.get("models_dev") or ())
            if isinstance(row, Mapping)
        )
    if normalized_source in {"all", "litellm"}:
        entries.extend(
            _compact_catalog_entry(row, source="litellm")
            for row in (snapshot.get("litellm") or ())
            if isinstance(row, Mapping)
        )

    query = q.strip().lower()
    if query:
        entries = [
            entry
            for entry in entries
            if query in entry["id"].lower()
            or query in entry["name"].lower()
            or (entry["base_url"] is not None and query in entry["base_url"].lower())
        ]
    if media_only:
        entries = [entry for entry in entries if entry["media_count"] > 0]
        entries.sort(
            key=lambda entry: (
                -entry["media_count"],
                -entry["model_count"],
                entry["name"].lower(),
                entry["id"].lower(),
                entry["source"],
            )
        )
    else:
        entries.sort(
            key=lambda entry: (
                entry["name"].lower(),
                entry["id"].lower(),
                entry["source"],
            )
        )
    return {
        "providers": entries,
        "sources_available": sources_available,
        "available_discovery_modes": list(DISCOVERY_MODES),
        "total": len(entries),
    }


@router.get("/admin/api/custom-providers")
async def list_custom_providers(
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """List every registered custom provider with cached model metadata."""
    require_loopback_admin(request)
    cached = services.admin.cached_model_ids()
    overrides = current_model_overrides()
    # 8.86.10: off the loop. On a live-size request log this reads the attempts
    # table and was measured at 22-25 s solo and 45.5 s under a load like this
    # page's own; run inline it held the event loop for the whole time (the
    # 46.2 s / 42.5 s / 21.0 s dashboard freezes, three watchdog dumps with the
    # loop's thread inside this call). The callable and its result are the
    # same; only the thread changes.
    recent_surfaces = await asyncio.to_thread(services.admin.recent_wire_surfaces)
    observed_by_provider = recent_surfaces.get("by_provider")
    unlabeled_by_provider = recent_surfaces.get("unlabeled_by_provider")
    return {
        "providers": [
            _serialize_entry(
                entry,
                cached,
                overrides=overrides,
                observed_by_provider=observed_by_provider,
                unlabeled_by_provider=unlabeled_by_provider,
            )
            for entry in registry.list_custom()
        ],
    }


@router.post("/admin/api/custom-providers")
async def create_custom_provider(
    payload: CustomProviderCreatePayload,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Register one custom provider, hot reload, and detect its models live."""
    require_loopback_admin(request)
    display_name = _validate_display_name(payload.display_name)
    base_url = _validate_base_url(payload.base_url)
    api_key = _validate_api_key(payload.api_key)
    rotation = _validate_rotation(payload.credential_rotation)
    proxy = _normalize_proxy(payload.proxy)
    media_operations = _validated_media_operations(payload.media_operations)
    media_encodings = _validated_media_encodings(
        payload.media_encodings, operations=media_operations
    )
    cache_affinity = _validated_cache_affinity(payload.cache_affinity)
    # The registry would happily allocate ``custom_acme_2`` for a second
    # provider named "Acme"; two identically-named cards are indistinguishable
    # in the dashboard, so the name is claimed exclusively here instead.
    claimed_id = _provider_id_for(display_name)
    if registry.get(claimed_id) is not None:
        raise HTTPException(
            status_code=409,
            detail=f"Custom provider '{claimed_id}' already exists",
        )
    # 8.89.0: the names of the shared policy are validated before anything is
    # created, so a refused name never leaves a half-made provider behind.
    affinity_policy = _validated_affinity_policy(
        claimed_id,
        mode=cache_affinity,
        header_name=payload.cache_affinity_header_name,
        body_key=payload.cache_affinity_body_key,
        session_header=payload.cache_affinity_session_header,
        incoming=payload.cache_affinity_incoming,
    )
    try:
        models_dev_bucket = normalize_catalog_identifier(
            payload.models_dev_bucket, field_name="models_dev_bucket"
        )
        litellm_provider = normalize_catalog_identifier(
            payload.litellm_provider, field_name="litellm_provider"
        )
        discovery_mode = normalize_discovery_mode(payload.discovery_mode)
        entry = registry.add(
            display_name=display_name,
            base_url=base_url,
            api_keys=(api_key,),
            credential_rotation=rotation,
            proxy=proxy,
            surfaces=payload.surfaces,
            media_operations=media_operations,
            media_encodings=media_encodings,
            cache_affinity=cache_affinity,
            models_dev_bucket=models_dev_bucket,
            litellm_provider=litellm_provider,
            discovery_mode=discovery_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    provider_id = entry.provider_id
    _save_custom_affinity_policy(provider_id, affinity_policy)
    _invalidate_custom_usage(provider_id)
    discovery = await _reload_provider_runtime(
        services, refresh_provider_id=_discovery_target(entry)
    )
    stored = registry.get(provider_id) or entry
    # The count and the model list both come from the catalogue the discovery
    # just filled. They used to come from a *second*, independent probe, which
    # is how a card could truthfully advertise 44 models while /v1/models, the
    # Models page and every picker held none.
    # One probe, here, while the operator is still looking at the card: what
    # this host spells ``reasoning_effort`` with is a fact about the host, and
    # asking for it costs two 16-token requests once in the provider's life.
    probe = await _probe_dialect_quietly(services, provider_id)
    stored = registry.get(provider_id) or stored
    media_probe = (
        await _probe_media_dialect_quietly(services, provider_id)
        if stored.enabled and stored.api_keys and stored.media_operations
        else {}
    )
    stored = registry.get(provider_id) or stored
    result = _serialize_entry(stored, services.admin.cached_model_ids())
    if probe:
        result["probe"] = probe
    if media_probe:
        result["media_probe"] = media_probe
    return _attach_discovery(result, discovery)


async def _probe_dialect_quietly(
    services: ApiServices, provider_id: str
) -> dict[str, Any]:
    """Probe the dialect, letting a failure cost the caller nothing.

    A create that worked must not be reported as a failure because an optional
    measurement did not come back; the card says ``unknown`` and the operator
    can press the button again.
    """
    try:
        return await services.admin.probe_custom_provider_dialect(provider_id)
    except Exception as exc:
        logger.debug("Reasoning dialect probe skipped: {}", type(exc).__name__)
        return {}


async def _probe_media_dialect_quietly(
    services: ApiServices, provider_id: str
) -> dict[str, Any]:
    """Probe enabled media dialects quietly without blocking create/update."""

    try:
        return await services.admin.probe_custom_provider_media(provider_id)
    except Exception as exc:
        logger.debug("Media dialect probe skipped: {}", type(exc).__name__)
        return {}


@router.patch("/admin/api/custom-providers/{provider_id}")
async def update_custom_provider(
    provider_id: str,
    payload: CustomProviderUpdatePayload,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Apply a partial update to one custom provider and hot reload."""
    require_loopback_admin(request)
    existing = _registry_get_or_404(registry, provider_id)

    changes: dict[str, Any] = {}
    if payload.display_name is not None:
        changes["display_name"] = _validate_display_name(payload.display_name)
    if payload.base_url is not None:
        changes["base_url"] = _validate_base_url(payload.base_url)
    if payload.credential_rotation is not None:
        changes["credential_rotation"] = _validate_rotation(payload.credential_rotation)
    if "proxy" in payload.model_fields_set:
        changes["proxy"] = _normalize_proxy(payload.proxy)
    if payload.enabled is not None:
        changes["enabled"] = payload.enabled
    if payload.surfaces is not None:
        # Validated by the registry, which owns the vocabulary; a word this
        # build does not know is a mistake worth showing rather than a silent
        # repair.
        try:
            changes["surfaces"] = normalize_custom_surfaces(payload.surfaces)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if payload.media_operations is not None:
        changes["media_operations"] = _validated_media_operations(
            payload.media_operations
        )
    if payload.media_encodings is not None:
        target_ops = changes.get("media_operations", existing.media_operations)
        changes["media_encodings"] = _validated_media_encodings(
            payload.media_encodings, operations=target_ops
        )
    if payload.cache_affinity is not None:
        changes["cache_affinity"] = _validated_cache_affinity(payload.cache_affinity)
    existing_affinity = _custom_affinity_policy(existing)
    affinity_touched = any(
        value is not None
        for value in (
            payload.cache_affinity,
            payload.cache_affinity_header_name,
            payload.cache_affinity_body_key,
            payload.cache_affinity_session_header,
            payload.cache_affinity_incoming,
        )
    )
    affinity_policy = (
        _validated_affinity_policy(
            provider_id,
            mode=changes.get("cache_affinity", existing.cache_affinity),
            header_name=payload.cache_affinity_header_name,
            body_key=payload.cache_affinity_body_key,
            session_header=payload.cache_affinity_session_header,
            incoming=payload.cache_affinity_incoming,
            existing=existing_affinity,
        )
        if affinity_touched
        else existing_affinity
    )
    if payload.reasoning_effort_enum is not None:
        words = normalize_effort_words(payload.reasoning_effort_enum)
        changes["reasoning_effort_enum"] = list(words) if words else None
        changes["reasoning_field_ignored"] = False
        changes["reasoning_probe_status"] = "edited" if words else "cleared"
        changes["reasoning_probed_at"] = _utc_now_iso()
    if "models_dev_bucket" in payload.model_fields_set:
        try:
            changes["models_dev_bucket"] = normalize_catalog_identifier(
                payload.models_dev_bucket, field_name="models_dev_bucket"
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if "litellm_provider" in payload.model_fields_set:
        try:
            changes["litellm_provider"] = normalize_catalog_identifier(
                payload.litellm_provider, field_name="litellm_provider"
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if "discovery_mode" in payload.model_fields_set:
        try:
            changes["discovery_mode"] = normalize_discovery_mode(payload.discovery_mode)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not changes and not affinity_touched:
        raise HTTPException(status_code=422, detail="No updatable fields provided")

    # The route rewrite happens before the registry changes, while the entry is
    # still resolvable, so the Settings validation inside the write sees a
    # consistent world.
    routes: dict[str, Any] = {}
    if payload.enabled is False and existing.enabled:
        routes = await _pause_routes_for(services, registry, existing)
    elif payload.enabled is True and not existing.enabled:
        routes = await _unpause_routes_for(services, registry, existing)

    try:
        if changes:
            registry.update(provider_id, **changes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown custom provider") from exc
    if affinity_touched:
        _save_custom_affinity_policy(provider_id, affinity_policy)
    stored = _registry_get_or_404(registry, provider_id)
    _invalidate_custom_usage(provider_id)
    discovery = await _reload_provider_runtime(
        services, refresh_provider_id=_discovery_target(stored)
    )
    stored = _registry_get_or_404(registry, provider_id)
    media_probe = (
        await _probe_media_dialect_quietly(services, provider_id)
        if stored.enabled
        and stored.api_keys
        and stored.media_operations
        and bool(
            {"media_operations", "media_encodings", "base_url", "proxy"} & set(changes)
        )
        else {}
    )
    stored = _registry_get_or_404(registry, provider_id)
    result = _serialize_entry(stored, services.admin.cached_model_ids())
    if routes:
        result["routes"] = routes
    if media_probe:
        result["media_probe"] = media_probe
    return _attach_discovery(result, discovery)


@router.post("/admin/api/custom-providers/{provider_id}/keys")
async def add_custom_provider_key(
    provider_id: str,
    payload: CustomProviderKeyPayload,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Append one API key to a custom provider and hot reload."""
    require_loopback_admin(request)
    entry = _registry_get_or_404(registry, provider_id)
    api_key = _validate_api_key(payload.api_key)
    keys: list[str] = list(entry.api_keys)
    if api_key in keys:
        raise HTTPException(status_code=409, detail="Key is already configured")
    keys.append(api_key)
    try:
        registry.update(provider_id, api_keys=tuple(keys))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown custom provider") from exc
    stored = _registry_get_or_404(registry, provider_id)
    _invalidate_custom_usage(provider_id)
    discovery = await _reload_provider_runtime(
        services, refresh_provider_id=_discovery_target(stored)
    )
    stored = _registry_get_or_404(registry, provider_id)
    result = _attach_discovery(
        _serialize_entry(stored, services.admin.cached_model_ids()), discovery
    )
    result["added"] = _mask_credential_key(api_key)
    result["name"] = (
        set_name(
            custom_pool_id(provider_id), credential_fingerprint(api_key), payload.name
        )
        if payload.name.strip()
        else ""
    )
    return result


@router.delete("/admin/api/custom-providers/{provider_id}/keys/{index}")
async def delete_custom_provider_key(
    provider_id: str,
    index: int,
    request: Request,
    key_id: str | None = Query(default=None, alias="id"),
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Remove one API key by index and hot reload (last key keeps the entry).

    ``id`` is the fingerprint the dashboard believed sat at ``index``; a stale
    one is refused rather than acted on, because the order is now editable.
    """
    require_loopback_admin(request)
    entry = _registry_get_or_404(registry, provider_id)
    keys: list[str] = list(entry.api_keys)
    if index < 0 or index >= len(keys):
        raise HTTPException(status_code=404, detail="Key index out of range")
    if key_id is not None and credential_fingerprint(keys[index]) != key_id:
        raise HTTPException(
            status_code=409,
            detail="The key list changed - reopen the pool and try again.",
        )
    removed = keys.pop(index)
    try:
        registry.update(provider_id, api_keys=tuple(keys))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown custom provider") from exc
    stored = _registry_get_or_404(registry, provider_id)
    _invalidate_custom_usage(provider_id)
    discovery = await _reload_provider_runtime(
        services, refresh_provider_id=_discovery_target(stored)
    )
    stored = _registry_get_or_404(registry, provider_id)
    result = _attach_discovery(
        _serialize_entry(stored, services.admin.cached_model_ids()), discovery
    )
    result["removed"] = _mask_credential_key(removed)
    forget_credentials(custom_pool_id(provider_id), [credential_fingerprint(removed)])
    return result


@router.delete("/admin/api/custom-providers/{provider_id}")
async def delete_custom_provider(
    provider_id: str,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Remove one custom provider and hot reload."""
    require_loopback_admin(request)
    _registry_get_or_404(registry, provider_id)
    # Before the entry goes, not after: the write validates the whole Settings
    # object, and a ref to a provider that has already been removed is exactly
    # the ValidationError this is here to prevent.
    removed_refs: tuple[str, ...] = ()
    route_result: dict[str, Any] = {}

    def build(settings: Settings) -> dict[str, str]:
        nonlocal removed_refs
        updates, removed_refs = updates_removing_provider(settings, provider_id)
        return updates

    # Always through ``apply_admin_config_with``: the read of the current
    # routes and the write of the new ones have to be one critical section.
    # A dry run against the settings this process happens to be holding is a
    # second source of truth, and it was wrong the first time it was tried.
    route_result = await services.admin.apply_admin_config_with(build)
    try:
        registry.remove(provider_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown custom provider") from exc
    # 8.89.0: the policy row keyed on this id is dead weight that would come
    # back to life under a new provider that happened to reuse it.
    write_affinity_policy_row(provider_id, None)
    _invalidate_custom_usage(provider_id)
    await _reload_provider_runtime(services)
    # The provider is gone, so its key names are dead weight that would come
    # back to life under a new provider that happened to reuse the id.
    forget_pool(custom_pool_id(provider_id))
    return {
        "applied": True,
        "provider_id": provider_id,
        "removed": True,
        "removed_route_refs": list(removed_refs),
        "routes": route_result,
    }


async def _pause_routes_for(
    services: ApiServices, registry: ProviderRegistry, entry: CustomProviderEntry
) -> dict[str, Any]:
    """Switch every chain entry naming ``entry`` off, and record which."""
    added: tuple[PausedPair, ...] = ()

    def build(settings: Settings) -> dict[str, str]:
        nonlocal added
        updates, added = updates_pausing_provider(settings, entry.provider_id)
        return updates

    result = await services.admin.apply_admin_config_with(build)
    if result.get("errors"):
        return {"errors": result["errors"]}
    registry.update(
        entry.provider_id,
        auto_paused_refs=tuple(entry.auto_paused_refs) + added,
    )
    return {
        "action": "paused",
        "paused": [
            {"paused_key": paused_key, "model_ref": model_ref}
            for paused_key, model_ref in added
        ],
    }


async def _unpause_routes_for(
    services: ApiServices, registry: ProviderRegistry, entry: CustomProviderEntry
) -> dict[str, Any]:
    """Lift exactly the pauses a previous disable added."""
    pairs = tuple(entry.auto_paused_refs)
    if not pairs:
        return {}

    def build(settings: Settings) -> dict[str, str]:
        return updates_unpausing(settings, pairs)

    result = await services.admin.apply_admin_config_with(build)
    if result.get("errors"):
        return {"errors": result["errors"]}
    registry.update(entry.provider_id, auto_paused_refs=())
    return {
        "action": "unpaused",
        "unpaused": [
            {"paused_key": paused_key, "model_ref": model_ref}
            for paused_key, model_ref in pairs
        ],
    }


@router.post("/admin/api/custom-providers/{provider_id}/reasoning-probe")
async def probe_custom_provider_reasoning(
    provider_id: str,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Ask this host which ``reasoning_effort`` words it takes, and store it."""
    require_loopback_admin(request)
    _registry_get_or_404(registry, provider_id)
    probe = await services.admin.probe_custom_provider_dialect(provider_id)
    stored = _registry_get_or_404(registry, provider_id)
    result = _serialize_entry(stored, services.admin.cached_model_ids())
    result["probe"] = probe
    return result


@router.post("/admin/api/custom-providers/{provider_id}/media-probe")
async def probe_custom_provider_media(
    provider_id: str,
    request: Request,
    payload: CustomProviderMediaProbePayload | None = Body(default=None),
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Probe enabled media operations for this custom host and store summary."""
    require_loopback_admin(request)
    _registry_get_or_404(registry, provider_id)
    model = payload.model.strip() if payload is not None and payload.model else ""
    probe = await services.admin.probe_custom_provider_media(provider_id, model=model)
    stored = _registry_get_or_404(registry, provider_id)
    result = _serialize_entry(stored, services.admin.cached_model_ids())
    result["probe"] = probe
    return result


@router.get("/admin/api/custom-providers/{provider_id}/keys")
async def list_custom_provider_keys(
    provider_id: str,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Per-key health for one custom pool, in the static pool's own shape.

    The static route is keyed by ``credential_env``, which a custom provider
    does not have and cannot be given -- its keys never reach ``.env`` by
    design (B15). So the pool is addressed by provider id instead, and returns
    the identical payload the key-pool component already renders.
    """
    require_loopback_admin(request)
    entry = _registry_get_or_404(registry, provider_id)
    keys = list(entry.api_keys)
    health: list[dict[str, Any] | None] = [None] * len(keys)
    try:
        async with await services.requests.acquire() as lease:
            if lease.is_provider_cached(provider_id):
                provider = lease.resolve_provider(provider_id)
                if isinstance(provider, RotatingProvider):
                    snapshots = provider.key_health()
                    for index in range(min(len(keys), len(snapshots))):
                        health[index] = snapshots[index]
    except Exception:
        # Health is informational; a listing that fails because the runtime is
        # mid-reload is worse than a listing with no badges.
        pass
    return {
        "provider_id": provider_id,
        "env_key": None,
        "source": "custom_providers.json",
        "locked": False,
        "credential_rotation": entry.credential_rotation,
        "count": len(keys),
        "keys": [_mask_credential_key(key) for key in keys],
        "health": health,
        "rows": _key_rows(custom_pool_id(provider_id), keys, health),
    }


@router.put("/admin/api/custom-providers/{provider_id}/keys/order")
async def reorder_custom_provider_keys(
    provider_id: str,
    payload: _CredentialKeyOrderRequest,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
    services: ApiServices = Depends(get_services),
):
    """Rewrite one custom pool in a new order and hot reload.

    The same write the add and delete routes already make -- the whole key
    tuple, then a runtime reload -- so a reorder costs exactly what a key edit
    costs, including resetting that pool's health.
    """

    require_loopback_admin(request)
    entry = _registry_get_or_404(registry, provider_id)
    keys = list(entry.api_keys)
    if not keys:
        raise HTTPException(status_code=404, detail="This provider has no keys")
    reordered = _reordered_pool(keys, payload.order)
    try:
        registry.update(provider_id, api_keys=tuple(reordered))
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown custom provider") from exc
    stored = _registry_get_or_404(registry, provider_id)
    _invalidate_custom_usage(provider_id)
    discovery = await _reload_provider_runtime(
        services, refresh_provider_id=_discovery_target(stored)
    )
    stored = _registry_get_or_404(registry, provider_id)
    result = _attach_discovery(
        _serialize_entry(stored, services.admin.cached_model_ids()), discovery
    )
    result["order"] = [_mask_credential_key(key) for key in reordered]
    return result


@router.put("/admin/api/custom-providers/{provider_id}/keys/{key_id}/name")
async def rename_custom_provider_key(
    provider_id: str,
    key_id: str,
    payload: _CredentialKeyNameRequest,
    request: Request,
    registry: ProviderRegistry = Depends(get_custom_provider_registry),
):
    """Name one custom-pool key. Store only: no registry write, no reload."""

    require_loopback_admin(request)
    entry = _registry_get_or_404(registry, provider_id)
    if key_id not in _fingerprints(entry.api_keys):
        raise HTTPException(status_code=404, detail="Unknown key for this provider")
    stored = set_name(custom_pool_id(provider_id), key_id, payload.name)
    return {"provider_id": provider_id, "id": key_id, "name": stored}
