"""Local admin UI routes and APIs."""

import asyncio
import dataclasses
import hashlib
import ipaddress
import json
import mimetypes
import os
import stat
import sys
import threading
import time
import zlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    HTTPException,
    Query,
    Request,
    Response,
)
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from my_claude_code.api.affinity_policy_view import cache_affinity_policy_payload
from my_claude_code.api.credential_display import credential_name_index
from my_claude_code.api.docs_content import available_documents
from my_claude_code.api.docs_render import render_document
from my_claude_code.api.marketplace_admin import marketplaces_payload
from my_claude_code.api.model_admin import (
    INHERIT_SENTINEL,
    MODEL_SCOPE,
    MODEL_VISIBILITY_BULK_LIMIT,
    PROMPT_CACHE_WRITE_1H_NOTE,
    PROVIDER_SCOPE,
    REASONING_MEASUREMENT_DAYS,
    GlobMigration,
    apply_visibility_bulk,
    apply_visibility_toggle,
    bulk_result_rows,
    hiding_pattern,
    knowledge_entry,
    migrate_exact_patterns_to_globs,
    model_knowledge_payload,
    model_refs_by_provider,
    models_dev_entry_lookup,
    override_update_problem,
    prompt_cache_gateway_models,
    prompt_cache_lifetimes_payload,
    prompt_cache_write_1h_prices,
    provider_endpoint_summary,
    render_patterns,
    request_endpoint_routing,
    speakable_surfaces,
    visibility_payload,
    with_override_row,
    with_preferred_surface_row,
    with_surface_override_row,
    with_surface_preferences,
)
from my_claude_code.api.model_catalog import settings_model_visibility
from my_claude_code.api.models_page_cache import (
    MODELS_PAGE_ENTRY,
    build_capability_half,
    capability_half_key,
    merge_moving_parts,
)
from my_claude_code.api.optimization_handlers import OPTIMIZATION_RULE_SPECS
from my_claude_code.api.route_status import config_changed_at, credential_problems
from my_claude_code.api.search_pool import run_on_search_pool
from my_claude_code.application.derived_payloads import (
    ANALYTICS_MAX_AGE_SECONDS,
    LATENCY_ALL_TIME_ENTRY,
    LATENCY_DEFAULT_ENTRY,
    REQUESTS_ROLLUP_MAX_AGE_SECONDS,
    cached_payload,
    cached_payload_async,
    cost_breakdown_cache_key,
    cost_breakdown_entry_name,
    forget_request_log_derived,
    latency_by_model_cache_key,
    latency_by_model_cache_key_from_mark,
    recent_analytics,
)
from my_claude_code.application.errors import ApplicationUnavailableError
from my_claude_code.application.media.rails import rail_refs
from my_claude_code.application.media.request import MediaRail
from my_claude_code.application.media.schemas import (
    rail_model_schemas,
    schema_inputs,
)
from my_claude_code.application.model_kinds import (
    KIND_LABELS,
    MODEL_KINDS,
    media_rail_placements,
    resolve_model_kind,
)
from my_claude_code.application.model_metadata import (
    ModelListingProvenance,
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from my_claude_code.application.release_updates import (
    get_release_status,
    get_release_status_cached,
    perform_upgrade,
)
from my_claude_code.application.search_jobs import (
    SearchAbandoned,
    SearchStopped,
    is_search,
    search_jobs,
)
from my_claude_code.config.admin.manifest import FIELD_BY_KEY
from my_claude_code.config.admin.persistence import (
    refuse_unmarked_clears,
    validate_updates,
)
from my_claude_code.config.admin.sources import is_locked_source
from my_claude_code.config.admin.values import (
    PAUSE_KEY_FOR_ROUTE,
    load_config_response,
    load_value_state,
)
from my_claude_code.config.affinity_policy import affinity_validation_payload
from my_claude_code.config.affinity_presets import (
    affinity_preset_support_labels,
    affinity_presets_payload,
)
from my_claude_code.config.claude_discovery import (
    DiscoveredSettings,
    discover_settings_files,
    native_origin,
)
from my_claude_code.config.claude_settings import (
    ClaudeSettingsError,
    ClaudeSettingsStatus,
    apply_proxy_env,
    clear_proxy_env,
    read_status,
)
from my_claude_code.config.constants import (
    ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    DISCOVERY_MODES,
)
from my_claude_code.config.credential_names import (
    credential_fingerprint,
    env_pool_id,
    forget_credentials,
    oauth_credential_id,
    oauth_pool_id,
    pool_names,
    set_name,
    websearch_pool_id,
)
from my_claude_code.config.credential_names import set_name as set_credential_name
from my_claude_code.config.credentials import (
    mask_key_label as mask_credential_label,
)
from my_claude_code.config.credentials import parse_credential_keys
from my_claude_code.config.desktop import (
    SERVER_MODES,
    WINDOW_PREFERENCES,
    DesktopState,
    load_desktop_state,
    reconcile_start_at_login,
    registration_wanted,
    resolve_auto_window,
    save_desktop_state,
    start_at_login_registered,
)
from my_claude_code.config.harnesses import (
    harness_display_name,
    rtk_capable_ids,
)
from my_claude_code.config.logging_config import log_sink_health
from my_claude_code.config.media_request_fields import load_media_request_fields
from my_claude_code.config.model_overrides import (
    current_model_overrides,
    load_model_overrides,
    normalize_override_key,
    save_model_overrides,
    with_harness_protocol_row,
    with_harness_surface_row,
)
from my_claude_code.config.model_refs import (
    configured_chat_model_refs,
    format_model_ref_list,
    parse_model_name,
    parse_model_ref_list,
    parse_provider_type,
)
from my_claude_code.config.onboarding import (
    MAX_SKIPPED as MAX_ONBOARDING_SKIPPED,
)
from my_claude_code.config.onboarding import (
    OnboardingState,
    OnboardingStep,
)
from my_claude_code.config.onboarding import (
    build_state as build_onboarding_state,
)
from my_claude_code.config.onboarding import (
    detect_agents as detect_onboarding_agents,
)
from my_claude_code.config.onboarding import (
    is_skippable_id as is_onboarding_skippable_id,
)
from my_claude_code.config.onboarding import (
    read_persisted as read_onboarding_persisted,
)
from my_claude_code.config.onboarding import (
    save_persisted as save_onboarding_persisted,
)
from my_claude_code.config.paths import (
    ConfigDirResolution,
    claude_settings_path,
    config_dir_path,
    config_dir_resolution,
    first_start_notice,
    legacy_config_dir_path,
    new_config_dir_path,
    retired_config_dir_path,
)
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.proxy_auth import proxy_auth_token
from my_claude_code.config.proxy_chains import proxy_chains_problem
from my_claude_code.config.rtk import (
    RtkError,
    RtkState,
    apply_rtk_state,
    load_rtk_state,
    read_rtk_gain,
    rtk_status,
    save_rtk_state,
)
from my_claude_code.config.server_urls import local_proxy_root_url
from my_claude_code.config.settings import Settings
from my_claude_code.config.settings import get_settings as load_settings
from my_claude_code.config.websearch_catalog import (
    WEBSEARCH_CATALOG,
    WebSearchDescriptor,
)
from my_claude_code.core.async_stacks import (
    DEFAULT_FRAME_LIMIT,
    DEFAULT_TASK_LIMIT,
)
from my_claude_code.core.chatgpt_oauth_websearch import (
    CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL,
    CHATGPT_OAUTH_WEBSEARCH_DEFAULT_REASONING_EFFORT,
    CHATGPT_OAUTH_WEBSEARCH_MODEL_SUGGESTIONS,
)
from my_claude_code.core.client_fingerprint import (
    NON_REGISTRY_HARNESS_LABELS,
)
from my_claude_code.core.credential_refresh_scope import refresh_exit
from my_claude_code.core.generation_rate import GEN_MIN_TOKENS, GEN_MIN_WINDOW_MS
from my_claude_code.core.loop_health import (
    BUSY_MARKER_HEADER,
    BUSY_MARKER_VALUE,
    loop_health,
)
from my_claude_code.core.model_visibility import ModelVisibility
from my_claude_code.core.optimization_discovery import (
    DEFAULT_SCAN_ROW_LIMIT,
    MAX_SCAN_ROW_LIMIT,
    discover_families,
)
from my_claude_code.core.request_log import (
    LOCAL_FILTER_VALUES,
    MatchedRows,
    RequestLogStore,
    reset_observed_served_models_cache,
    store_from_settings,
    store_from_settings_off_loop,
)
from my_claude_code.core.request_tasks import (
    DEFAULT_INFLIGHT_LIMIT,
    inflight_count,
    inflight_report,
)
from my_claude_code.core.stop_deadline import (
    SHUTDOWN_MARKER_HEADER,
    SHUTDOWN_MARKER_VALUE,
    SHUTDOWN_RETRY_AFTER_SECONDS,
)
from my_claude_code.core.stuck_requests import (
    DEFAULT_REQUEST_LIMIT,
    stuck_report,
)
from my_claude_code.core.success_reasons import REQUEST_STATUS_FILTER_VALUES
from my_claude_code.core.tier_refs import tier_alias_by_route_env_var
from my_claude_code.core.usage.reading import READINGS
from my_claude_code.core.usage_capture import OBSERVER as USAGE_OBSERVER
from my_claude_code.providers.anthropic_oauth.auth import (
    AnthropicOAuthAuth,
)
from my_claude_code.providers.anthropic_oauth.constants import (
    INFERENCE_SCOPE as ANTHROPIC_INFERENCE_SCOPE,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    AccountRecord as AnthropicAccountRecord,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    AnthropicOAuthRefreshError,
    AnthropicOAuthUnavailableError,
    OAuthTokens,
    claude_code_oauth_account,
    claude_credentials_path,
    load_claude_code_tokens,
    load_tokens,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    add_or_update_account as add_anthropic_oauth_account,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    is_shared_credential as is_shared_anthropic_credential,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    load_accounts as load_anthropic_oauth_accounts,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    load_tokens_for as load_anthropic_tokens_for,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    managed_store_path as anthropic_oauth_store_path,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    quarantine_managed_store as quarantine_anthropic_oauth_store,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    refresh_tokens as refresh_anthropic_oauth_tokens,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    remove_account as remove_anthropic_oauth_account,
)
from my_claude_code.providers.anthropic_oauth.credentials import (
    write_back_enabled as anthropic_write_back_enabled,
)
from my_claude_code.providers.anthropic_oauth.loopback import (
    AnthropicOAuthLoopbackUnavailableError,
    loopback_login_status,
    start_loopback_login,
)
from my_claude_code.providers.anthropic_oauth.oauth_login import (
    AnthropicOAuthLoginError,
    build_authorize_url,
    generate_pkce_verifier,
    split_pasted_code,
)
from my_claude_code.providers.anthropic_oauth.oauth_login import (
    exchange_code as exchange_anthropic_oauth_code,
)
from my_claude_code.providers.anthropic_oauth.rate_limit_headers import (
    OBSERVER as ANTHROPIC_RATE_LIMIT_OBSERVER,
)
from my_claude_code.providers.anthropic_oauth.shared import (
    FALLBACK_SLOT as ANTHROPIC_FALLBACK_SLOT,
)
from my_claude_code.providers.anthropic_oauth.shared import (
    current_platform as anthropic_shared_platform,
)
from my_claude_code.providers.chatgpt_oauth.browser_login import (
    ChatGPTOAuthBrowserUnavailableError,
    browser_login_status,
    start_browser_login,
)
from my_claude_code.providers.chatgpt_oauth.codex_catalogue import (
    latest_live_codex_catalogue,
    load_codex_catalogue,
    load_codex_models_cache,
    retired_entries,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    DEFINITIVE_REFRESH_STATUSES as CHATGPT_DEFINITIVE_REFRESH_STATUSES,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    ChatGPTAccountRecord,
    ChatGPTOAuthError,
    ChatGPTOAuthRefreshError,
    chatgpt_write_back_enabled,
    import_codex_cli_tokens,
    stored_chatgpt_plan_type,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    force_refresh_managed_chatgpt_oauth_credentials as force_refresh_chatgpt_oauth_credentials,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    load_chatgpt_accounts as load_chatgpt_oauth_accounts,
)
from my_claude_code.providers.chatgpt_oauth.credentials import (
    remove_chatgpt_account as remove_chatgpt_oauth_account,
)
from my_claude_code.providers.chatgpt_oauth.oauth_login import (
    CHATGPT_OAUTH_DEVICE_VERIFICATION_URL,
    _initiate_device_auth,
    exchange_device_auth_for_tokens,
)
from my_claude_code.providers.chatgpt_oauth.oauth_login import (
    ChatGPTOAuthLoginError as ChatGPTOAuthLoginFlowError,
)
from my_claude_code.providers.chatgpt_oauth.response_headers import (
    OBSERVER as CHATGPT_RESPONSE_OBSERVER,
)
from my_claude_code.providers.oauth_account_store import (
    CREDENTIAL_STORE_BUSY_MESSAGE,
    ORIGIN_CLAUDE_CODE,
    CredentialStoreBusy,
    CredentialStoreWriteError,
    PersistOutcome,
    PersistStatus,
)
from my_claude_code.providers.oauth_names import (
    account_name as oauth_account_name,
)
from my_claude_code.providers.oauth_ownership import (
    MODE_NATIVE as OAUTH_MODE_NATIVE,
)
from my_claude_code.providers.oauth_ownership import (
    MODE_SHARED as OAUTH_MODE_SHARED,
)
from my_claude_code.providers.oauth_ownership import (
    last_decision as oauth_last_decision,
)
from my_claude_code.providers.oauth_ownership import (
    read_only_reason as oauth_read_only_reason,
)
from my_claude_code.providers.runtime.config import masked_exit_for
from my_claude_code.websearch.errors import WebSearchError
from my_claude_code.websearch.registry import (
    search_with_logging,
    websearch_telemetry_context,
)

from .dependencies import get_services, get_settings
from .ports import ApiServices
from .web_tools.search_books import cached_search_key_books
from .web_tools.search_key_charge import no_chain_key_charge
from .web_tools.search_key_health import (
    POOL_CHAIN,
    books_health,
    books_match,
    serving_pool,
)
from .web_tools.search_providers import (
    cached_key_pool_facts,
    cached_key_pool_snapshot,
    reset_cached_pool_key,
    runtime_provider,
)

router = APIRouter()

STATIC_DIR = Path(__file__).resolve().parent / "admin_static"
LOCAL_PROVIDER_PATHS = {
    "lmstudio": "/models",
    "llamacpp": "/models",
    "ollama": "/api/tags",
}


class AdminConfigPayload(BaseModel):
    """Partial config update submitted by the admin UI.

    ``cleared`` names the settings this request means to unset -- the ones a
    person emptied on purpose ("Use default", the "Default (…)" option, a box
    they emptied). ``values`` keeps its exact meaning; the list only permits a
    blank, and a save that would blank anything else is refused whole (7.121.3).
    It is optional, and an empty list is the same as none: a page loaded before
    7.121.3 sends no list at all, which is why it is refused rather than
    trusted. A named key that is also sent with a value is saved as given.
    """

    values: dict[str, Any] = Field(default_factory=dict)
    cleared: list[str] = Field(default_factory=list)


class WebSearchKeyPayload(BaseModel):
    """Single web search credential key submitted by the admin UI."""

    key: str
    name: str = ""


class ClaudeSettingsPathPayload(BaseModel):
    """Optional target path submitted by the Claude settings admin card."""

    path: str | None = None


class OnboardingUpdatePayload(BaseModel):
    """Partial onboarding checklist update submitted by the admin UI.

    ``skipped`` (7.122.0) is the WHOLE list of optional cards hidden with "Not
    for me" when present -- the page sends the list it wants, so a card is
    hidden and shown again by the same field. Absent leaves the list alone.
    """

    dismissed: bool | None = None
    visited: list[str] | None = None
    skipped: list[str] | None = None


class DesktopUpdatePayload(BaseModel):
    """Partial desktop preference update submitted by the admin UI.

    Only these fields are accepted; anything else is ignored so a stray body
    cannot corrupt the desktop state file. ``server_mode`` is constrained to
    the ``spawn|attach|off`` enum.
    """

    tray_enabled: bool | None = None
    start_at_login: bool | None = None
    minimize_to_tray: bool | None = None
    close_to_tray: bool | None = None
    server_mode: str | None = None
    window: str | None = None


class ModelVisibilityPayload(BaseModel):
    """The two visibility pattern lists, as the free-text editor submits them.

    Both are raw comma-separated text rather than arrays: they are stored in
    two env values of exactly that shape, and round-tripping through a list
    would quietly normalise whitespace the user can see in the editor.
    """

    allow: str | None = None
    deny: str | None = None


class ModelVisibilityTogglePayload(BaseModel):
    """One model ticked on or off in the provider tree."""

    model_ref: str
    visible: bool


class RoutePausePayload(BaseModel):
    """One chain entry switched off, or back on, for one route.

    ``model_key`` names the route by its primary setting (``MODEL``,
    ``MODEL_OPUS``, ...) rather than by a tier name, because that is the
    identity the page already renders on the card and the only one that maps
    to exactly one pause list.
    """

    model_key: str
    model_ref: str
    paused: bool


class ModelVisibilityBulkPayload(BaseModel):
    """One bulk visibility gesture: a provider button or a picked selection.

    ``whole_provider`` is deliberately *not* a field. The server derives it as
    ``scope == "provider" and not model_refs``, so the rule that decides
    between one glob and N exact patterns lives where the tests do rather than
    in a client flag a stale page could get wrong.
    """

    scope: str
    action: str
    provider_id: str | None = None
    model_refs: list[str] = []


class ModelGlobMigrationPayload(BaseModel):
    """A request to fold exact deny patterns into ``provider/*`` globs.

    ``apply`` defaults to false so the same route answers "what would this do"
    and "do it": the preview and the write must be computed by one function, or
    the counts the user agreed to would not be the counts they got.
    """

    apply: bool = False


class ModelOverridePayload(BaseModel):
    """One provider or model override row, as the parameter editor submits it.

    ``updates`` carries three states per parameter: a value forces it, ``null``
    forces it unset, and the string ``"inherit"`` removes the key so the row
    inherits again. Only keys the user touched need be present.
    """

    scope: str
    key: str
    updates: dict[str, Any] = Field(default_factory=dict)


class ModelSurfacePayload(BaseModel):
    """Which endpoint one model is pinned to, as the wire surface row submits it.

    ``surface`` empty -- or the inherit sentinel the rest of the editor speaks
    -- means "unpin", and the resolver goes back to what it proved, then what
    the vendor published, then the default.
    """

    key: str
    surface: str = ""


class PreferredSurfacePayload(BaseModel):
    """Which endpoint a provider or model prefers first, while keeping fallback."""

    key: str
    surface: str = ""
    scope: str = MODEL_SCOPE


class RtkUpdatePayload(BaseModel):
    """Partial RTK integration update submitted by the admin UI.

    Keys are harness ids and values are booleans. Extra keys are accepted by
    the model and then filtered against ``rtk_capable_ids()`` in the handler:
    the allow-list is the registry, so a harness added there becomes toggleable
    without touching this model, and a stray key still cannot reach the RTK
    state file.
    """

    model_config = ConfigDict(extra="allow")

    def submitted_agents(self) -> dict[str, bool]:
        """Return only the registered harness flags this body actually set."""

        allowed = rtk_capable_ids()
        return {
            name: value
            for name, value in self.model_dump().items()
            if name in allowed and isinstance(value, bool)
        }


def _is_loopback_host(host: str | None) -> bool:
    if host is None:
        return False
    normalized = host.strip().strip("[]").lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _origin_is_local(origin: str | None) -> bool:
    if not origin:
        return True
    parsed = urlsplit(origin)
    return _is_loopback_host(parsed.hostname)


_PROXY_FORWARDING_HEADERS: tuple[str, ...] = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "true-client-ip",
    "tailscale-user-login",
    "tailscale-user-name",
    "cf-connecting-ip",
    "cf-ray",
    "via",
)


def require_loopback_admin(request: Request) -> None:
    """Allow admin access only from the physical local machine (never proxied)."""

    for header in _PROXY_FORWARDING_HEADERS:
        if header in request.headers:
            raise HTTPException(
                status_code=403,
                detail="Admin UI is local-only and rejects proxied requests",
            )

    client_host = request.client.host if request.client else None
    if not _is_loopback_host(client_host):
        raise HTTPException(status_code=403, detail="Admin UI is local-only")

    origin = request.headers.get("origin")
    if not _origin_is_local(origin):
        raise HTTPException(status_code=403, detail="Admin UI is local-only")


#: The literal a caller must send to destroy the request log. It is not a
#: secret and is not meant to be one -- everything reaching an admin route is
#: already on loopback. It exists because the only thing standing between the
#: whole request history and one line of shell was a ``window.confirm()`` in a
#: page the caller need never load, and a browser dialog is not a guard on an
#: HTTP endpoint. Spelling the intent out on the wire means no request deletes
#: the log unless deleting the log is exactly what it was written to do.
REQUEST_LOG_CLEAR_CONFIRMATION = "delete-all-request-log-rows"
# Same guard, a much smaller blast radius: the pictures and the requests
# stay, only what a vision model said about them is forgotten. Worth its own
# confirmation anyway -- every description it drops has to be paid for again.
IMAGE_DESCRIPTION_CLEAR_CONFIRMATION = "clear-all-image-descriptions"


def require_destructive_admin_confirmation(
    request: Request, confirm: str | None, expected: str
) -> None:
    """Gate a state-destroying admin route behind an explicit, deliberate call.

    Two conditions, and they fail differently on purpose:

    * ``confirm`` must equal ``expected``. A missing or wrong value is a 400,
      and the message says what to send -- this is a usability speed bump
      against replay and against a half-remembered curl, not an auth check.
    * an ``Origin`` header must be present and local. Browsers attach one to
      every non-GET request, so the dashboard satisfies this for free, while a
      bare ``curl -X DELETE`` does not send one at all. Read routes still
      accept a missing ``Origin`` (``_origin_is_local(None)`` is ``True``),
      because non-browser tooling legitimately reads the admin API; nothing
      legitimately empties the log without meaning to.
    """

    if confirm != expected:
        raise HTTPException(
            status_code=400,
            detail=(
                f"This action is irreversible and must be confirmed explicitly: "
                f"resend with ?confirm={expected}"
            ),
        )
    origin = request.headers.get("origin")
    if origin is None or not _origin_is_local(origin):
        raise HTTPException(
            status_code=403,
            detail="This action requires a local Origin header",
        )


@lru_cache(maxsize=1)
def _bundled_image_names() -> frozenset[str]:
    directory = Path(__file__).parent / "admin_static" / "img"
    if not directory.is_dir():
        return frozenset()
    return frozenset(p.name for p in directory.iterdir() if p.suffix == ".png")


@lru_cache(maxsize=1)
def _bundled_design_names() -> frozenset[str]:
    """Every design stylesheet and shell module that actually shipped.

    8.1.0. Read from the directory rather than from the registry, because a
    registry row shipping without its file is a build error either way and a
    directory listing cannot drift from what is on disk.
    """

    directory = Path(__file__).parent / "admin_static" / "designs"
    if not directory.is_dir():
        return frozenset()
    return frozenset(
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix in {".css", ".js"}
    )


# F-FE-1a: gzip for the admin static assets, at their own routes only.
#
# The dashboard's static text is the bulk of a page load (admin.js alone is
# 2.3 MB). Every admin response is `Cache-Control: no-store` (the middleware
# in `admin_cache.py`), so a browser re-fetches each file on every load and
# cannot keep a decoded copy; sending the compressed representation is the
# saving. It is deliberately NOT a global compression middleware: that would
# also wrap the /v1 streaming wire, which is byte-for-byte the providers'
# payload and not this route's to rewrite.
#
# The compressed bytes are computed once per file version -- keyed by the
# resolved path, the file's mtime_ns and its size -- on a worker thread, and
# held in memory (about 874 KB for the nine files a cold load asks for). A
# file replaced or edited gets a new key, is compressed again, and the older
# entry for that path is dropped. The identity representation stays Starlette's
# FileResponse, so Range (206), Last-Modified and its own ETag behave exactly
# as before; it is chosen for any request that must not be rewritten: a Range
# request, an Accept-Encoding that does not prefer gzip (including gzip;q=0),
# an image or other already-compressed file, or an empty one.
#
# The gzip representation carries its own ETag (distinct from FileResponse's
# identity ETag, so the two representations can never be confused), Vary:
# Accept-Encoding on both representations of a compressible file, the
# compressed Content-Length and no-store. No 304 handling is added here: the
# server never answered If-None-Match with a 304, and that is a separate
# owner-held decision.
_COMPRESSIBLE_ASSET_SUFFIXES = frozenset(
    {".html", ".css", ".js", ".svg", ".json", ".txt", ".map"}
)
_GZIP_LEVEL = 6
# (resolved path, st_mtime_ns, st_size) -> gzip-framed bytes (wbits 31).
_gzip_cache: dict[tuple[str, int, int], bytes] = {}
_gzip_cache_lock = threading.Lock()
# One build at a time: a burst of first requests for the same file compresses
# it once and every waiter reuses that result.
_gzip_build_lock = threading.Lock()


def _accepts_gzip(header: str | None) -> bool:
    """Whether ``header`` (an Accept-Encoding value) prefers gzip to identity.

    RFC 9110 content-coding negotiation, as far as one representation choice
    needs it: an explicit ``gzip`` weight wins over ``*``; a missing or
    malformed header means identity; ``gzip;q=0`` refuses gzip; ``*;q=0``
    accepts nothing and gets the identity fallback; an explicit ``identity``
    weight only turns gzip down when it is strictly higher. A weight that is
    malformed, non-finite or outside 0..1 counts as 0 (not an acceptance).
    """

    if not header:
        return False
    q_gzip: float | None = None
    q_identity: float | None = None
    q_any: float | None = None
    for part in header.split(","):
        bits = [bit.strip() for bit in part.split(";")]
        coding = bits[0].lower()
        if not coding:
            continue
        q = 1.0
        for param in bits[1:]:
            name, _, value = param.partition("=")
            if name.strip().lower() == "q":
                try:
                    q = float(value.strip())
                except ValueError:
                    q = 0.0
                # RFC 9110 q-values are 0..1. Checked as a range test, not
                # ``q < 0 or q > 1``: nan compares false with both bounds and
                # would otherwise pass through as an accepted weight (R25.1);
                # nan, inf, negatives and values above 1 are malformed here
                # and treated as q=0, i.e. not an acceptance.
                if not (q >= 0.0 and q <= 1.0):
                    q = 0.0
        if coding == "gzip":
            q_gzip = q if q_gzip is None else max(q_gzip, q)
        elif coding == "identity":
            q_identity = q if q_identity is None else max(q_identity, q)
        elif coding == "*":
            q_any = q if q_any is None else max(q_any, q)
    preferred = q_gzip if q_gzip is not None else q_any
    if preferred is None or preferred <= 0:
        return False
    return not (q_identity is not None and q_identity > preferred)


def _gzip_compress(raw: bytes) -> bytes:
    """One gzip-framed (wbits 31) compression at level 6 -- the prototype's."""

    compressor = zlib.compressobj(_GZIP_LEVEL, zlib.DEFLATED, 31)
    return compressor.compress(raw) + compressor.flush()


def _gzip_asset_bytes(path: Path, st: os.stat_result) -> bytes:
    """The cached gzip representation of one file version (thread-safe)."""

    key = (str(path), st.st_mtime_ns, st.st_size)
    with _gzip_cache_lock:
        cached = _gzip_cache.get(key)
    if cached is not None:
        return cached
    with _gzip_build_lock:
        with _gzip_cache_lock:
            cached = _gzip_cache.get(key)
        if cached is not None:
            return cached
        with open(path, "rb") as handle:
            raw = handle.read()
        compressed = _gzip_compress(raw)
        with _gzip_cache_lock:
            for old in [k for k in _gzip_cache if k[0] == key[0] and k != key]:
                del _gzip_cache[old]
            _gzip_cache[key] = compressed
        return compressed


async def _asset_response(request: Request, filename: str) -> Response:
    path = STATIC_DIR / filename
    try:
        st = await asyncio.to_thread(path.stat)
    except OSError:
        raise HTTPException(status_code=404, detail="Admin asset not found") from None
    if not stat.S_ISREG(st.st_mode):
        raise HTTPException(status_code=404, detail="Admin asset not found")
    compressible = (
        path.suffix.lower() in _COMPRESSIBLE_ASSET_SUFFIXES and st.st_size > 0
    )
    # Both representations of a compressible file vary by Accept-Encoding.
    vary = {"vary": "Accept-Encoding"} if compressible else None
    accepts_gzip = (
        compressible
        and request.headers.get("range") is None
        and _accepts_gzip(request.headers.get("accept-encoding"))
    )
    if accepts_gzip:
        compressed = await asyncio.to_thread(_gzip_asset_bytes, path, st)
        # A tiny file can be larger compressed; the identity it already sends
        # is the honest answer then.
        if len(compressed) < st.st_size:
            digest = hashlib.md5(
                f"{st.st_mtime_ns}-{st.st_size}-{len(compressed)}".encode(),
                usedforsecurity=False,
            ).hexdigest()
            return Response(
                content=compressed,
                media_type=mimetypes.guess_type(str(path))[0] or "text/plain",
                headers={
                    "content-encoding": "gzip",
                    "vary": "Accept-Encoding",
                    "etag": f'"gzip-{digest}"',
                    "cache-control": "no-store",
                },
            )
    # Identity: Starlette's FileResponse keeps Range/206, Last-Modified and its
    # own ETag; the stat already taken is passed so it is not taken twice.
    return FileResponse(path, headers=vary, stat_result=st)


@router.get("/admin", include_in_schema=False)
async def admin_page(request: Request):
    require_loopback_admin(request)
    return await _asset_response(request, "index.html")


@router.get("/admin/assets/{filename}", include_in_schema=False)
async def admin_asset(filename: str, request: Request):
    require_loopback_admin(request)
    # 8.1.0: the shared token layer (themes.css, foundation.css) and the
    # design registry (designs.js) ship beside the three originals. A design's
    # own stylesheet is served from the same directory by
    # `admin_design_asset`, which resolves it against the registry's declared
    # rows rather than joining the request path onto a filesystem path.
    if filename not in {
        "admin.css",
        "admin.js",
        "themes.css",
        "foundation.css",
        "designs.js",
        # 8.7.0: the Usage page's layout registry, the same shape as
        # `designs.js` one layer over — one declared table the page reads and
        # switches on.
        "usage_layouts.js",
    }:
        raise HTTPException(status_code=404, detail="Admin asset not found")
    return await _asset_response(request, filename)


@router.get("/admin/designs/{filename}", include_in_schema=False)
async def admin_design_asset(filename: str, request: Request):
    """Serve one design's own stylesheet or shell module.

    Names are matched against the files actually shipped under
    ``admin_static/designs``, never joined onto a path, so a crafted filename
    cannot escape the directory. A design with no ``css``/``shell`` of its own
    (``today``) has no file here, which is exactly what makes its render
    byte-identical to the base tree's.
    """

    require_loopback_admin(request)
    if filename not in _bundled_design_names():
        raise HTTPException(status_code=404, detail="Design asset not found")
    return await _asset_response(request, f"designs/{filename}")


@router.get("/admin/img/{filename}", include_in_schema=False)
async def admin_image(filename: str, request: Request):
    """Serve bundled guide screenshots.

    Names are matched against the files actually shipped rather than joined
    onto a path, so a crafted filename cannot escape the directory.
    """

    require_loopback_admin(request)
    if filename not in _bundled_image_names():
        raise HTTPException(status_code=404, detail="Admin image not found")
    return await _asset_response(request, f"img/{filename}")


@router.get("/admin/api/docs", include_in_schema=False)
async def admin_docs_index(request: Request):
    """List the curated documents that are actually bundled.

    The dashboard renders its nav from this, so a document missing from the
    wheel shows up as an absent entry rather than as a link that 404s.
    """

    require_loopback_admin(request)
    return {
        "documents": [
            {
                "slug": document.slug,
                "title": document.title,
                "summary": document.summary,
                "github_url": document.github_url,
            }
            for document in available_documents()
        ]
    }


@router.get("/admin/api/docs/{slug}", include_in_schema=False)
async def admin_document(slug: str, request: Request):
    """Serve one rendered document.

    ``slug`` is looked up in the curated table and never joined onto a
    directory path, so a crafted value cannot escape the bundle -- the same
    shape as the guide screenshots above. An unknown slug is a plain 404.
    """

    require_loopback_admin(request)
    rendered = render_document(slug)
    if rendered is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return {
        "slug": rendered.slug,
        "title": rendered.title,
        "summary": rendered.summary,
        "html": rendered.html,
        "github_url": rendered.github_url,
        "headings": [
            {"anchor": h.anchor, "text": h.text, "level": h.level}
            for h in rendered.headings
        ],
    }


def _chatgpt_oauth_websearch_credentials_ready() -> bool:
    """Return True when ChatGPT OAuth credentials exist for standalone websearch."""

    raw = str(
        load_value_state().get("CHATGPT_OAUTH_ACCESS_TOKEN", {}).get("value", "")
    ).strip()
    if raw and raw != CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE:
        return True
    try:
        return bool(load_chatgpt_oauth_accounts(migrate=False))
    except Exception:
        return False


def _chatgpt_oauth_websearch_model_suggestions() -> list[str]:
    """Return ordered Codex model suggestions for ChatGPT OAuth websearch."""

    models: list[str] = [CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL]
    seen = set(models)
    live = latest_live_codex_catalogue()
    catalogue = (
        live.catalogue
        if live is not None
        else (load_codex_models_cache() or load_codex_catalogue())
    )
    if catalogue is not None:
        for entry in catalogue.entries:
            slug = (entry.slug or "").strip()
            if slug and slug not in seen:
                seen.add(slug)
                models.append(slug)
    for seed_id in CHATGPT_OAUTH_WEBSEARCH_MODEL_SUGGESTIONS:
        if seed_id not in seen:
            seen.add(seed_id)
            models.append(seed_id)
    return models


def _chatgpt_oauth_websearch_summary(
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Return multi-account ChatGPT OAuth summary and pool health for Web Search."""

    state = load_value_state()
    raw_token = str(
        state.get("CHATGPT_OAUTH_ACCESS_TOKEN", {}).get("value", "")
    ).strip()
    explicit_token = bool(
        raw_token and raw_token != CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE
    )
    explicit_account_id = str(
        state.get("CHATGPT_OAUTH_ACCOUNT_ID", {}).get("value", "")
    ).strip()
    if settings is None:
        try:
            settings = load_settings()
        except Exception:
            settings = None

    if explicit_token:
        return {
            "ready": True,
            "credential_source": "explicit_token",
            "account_count": 1,
            "accounts_summary": [
                {
                    "account_id": explicit_account_id or "explicit",
                    "name": "Explicit token",
                    "plan_type": "",
                    "origin": "env",
                    "mode": "explicit",
                    "pool_state": "healthy",
                    "remaining_s": 0.0,
                    "reason": None,
                }
            ],
            "health": None,
            "key_health": {"pool": "default", "keys": None},
        }

    try:
        accounts = load_chatgpt_oauth_accounts(migrate=False)
    except Exception:
        accounts = []
    account_ids = tuple(record.id for record in accounts if record.id)
    health: dict[str, Any] | None = None
    key_health: dict[str, Any] = {"pool": "default", "keys": None}
    if settings is not None:
        health, key_health = _websearch_key_health(
            settings, "chatgpt_oauth", account_ids
        )
    facts = key_health.get("keys")
    accounts_summary: list[dict[str, Any]] = []
    for index, record in enumerate(accounts):
        fact = facts[index] if isinstance(facts, list) and index < len(facts) else None
        accounts_summary.append(
            {
                "account_id": record.id,
                "name": oauth_account_name("chatgpt_oauth", record.id) or record.id,
                "plan_type": stored_chatgpt_plan_type(account_id=record.id),
                "origin": record.origin,
                "mode": OAUTH_MODE_SHARED if record.is_shared else OAUTH_MODE_NATIVE,
                "pool_state": str(fact.get("state") or "healthy")
                if isinstance(fact, Mapping)
                else "healthy",
                "remaining_s": float(fact.get("remaining_s") or 0.0)
                if isinstance(fact, Mapping)
                else 0.0,
                "reason": fact.get("reason") if isinstance(fact, Mapping) else None,
            }
        )
    return {
        "ready": bool(accounts),
        "credential_source": "shared_providers_store",
        "account_count": len(accounts),
        "accounts_summary": accounts_summary,
        "health": health,
        "key_health": key_health,
    }


def _config_response() -> dict[str, Any]:
    """The config payload with the basic endpoint readouts attached.

    What a caller with no live services gets -- the test fixtures, the
    contract tests and cold tooling that ask for the payload on its own: the
    same payload ``/admin/api/config`` serves, with each provider's
    ``endpoint_summary`` and ``cache_affinity_policy`` attached from the
    defaults (no cached models, no observed surfaces). The route itself calls
    :func:`_config_response_unattached` and attaches once, with the live
    context, on a worker thread (:func:`_attach_admin_provider_status`).
    """

    payload = _config_response_unattached()
    _attach_provider_status_endpoints(payload)
    return payload


def _config_response_unattached() -> dict[str, Any]:
    """The admin config payload, plus the tier alias each route answers to.

    ``config`` is a leaf package -- it imports nothing else in this tree
    (``tests/contracts/test_import_boundaries.py``) -- so ``core.tier_refs``,
    which owns the five aliases, cannot be read from inside
    ``load_config_response``. It is joined on here instead, in the layer that
    is allowed to see both, rather than mirrored into ``config`` where the two
    copies would be free to drift.

    Runs on a worker thread. The per-provider endpoint readouts are NOT
    attached here: the route attaches them once, on a worker, through
    :func:`_attach_admin_provider_status`.
    """

    payload = load_config_response()
    # ``{"MODEL": "mcc/best", ...}``: which harness alias names each route, for
    # the Model Config rail headings. A route with no alias -- MODEL_FABLE --
    # simply is not a key here, and the page shows no alias for it.
    payload["route_tier_aliases"] = tier_alias_by_route_env_var()
    # 7.113.0: the search providers Auto never picks (Context7 answers with
    # library documentation), so the Web Search page resolves "Auto" exactly
    # as ``websearch.registry.resolve_provider_id`` does.
    payload["websearch_manual_only"] = [
        provider_id
        for provider_id, descriptor in WEBSEARCH_CATALOG.items()
        if not descriptor.auto_select
    ]
    payload["websearch_providers"] = [
        {
            "id": descriptor.provider_id,
            "label": descriptor.display_name,
            "auth_kind": descriptor.auth_kind,
            "credential_env": descriptor.credential_env,
            "auto_select": descriptor.auto_select,
        }
        for descriptor in WEBSEARCH_CATALOG.values()
    ]
    payload["websearch_auth_kinds"] = {
        provider_id: descriptor.auth_kind
        for provider_id, descriptor in WEBSEARCH_CATALOG.items()
    }
    oauth_summary = _chatgpt_oauth_websearch_summary()
    payload["websearch_oauth_ready"] = {"chatgpt_oauth": bool(oauth_summary["ready"])}
    payload["websearch_oauth_summary"] = {
        "chatgpt_oauth": {
            "ready": bool(oauth_summary["ready"]),
            "credential_source": oauth_summary["credential_source"],
            "account_count": oauth_summary["account_count"],
            "accounts_summary": oauth_summary["accounts_summary"],
            "key_health": oauth_summary["key_health"],
        }
    }
    # The refusal rules the dashboard's own cache-affinity validation mirrors
    # (8.89.0): sent once per payload rather than per provider card.
    affinity_validation = affinity_validation_payload()
    # 8.90.0: the preset rows the card controls prefill from -- pure data, once
    # per payload beside the rules, the same for every provider. Selecting one
    # only fills form fields; nothing here applies or stores a policy.
    affinity_validation["available_affinity_presets"] = affinity_presets_payload()
    affinity_validation["preset_support_labels"] = affinity_preset_support_labels()
    payload["cache_affinity_validation"] = affinity_validation
    # N-A5: serve all server-defined discovery modes on initial dashboard load
    # so Add Custom Provider shows every mode (including hybrid) before the
    # Catalog Directory modal is ever opened, without hardcoding literals in JS.
    payload["available_discovery_modes"] = list(DISCOVERY_MODES)
    return payload


def _attach_admin_provider_status(
    payload: dict[str, Any],
    services: ApiServices,
    recent_surfaces: Mapping[str, Any],
) -> None:
    """Attach every provider's endpoint readouts with the live context.

    Runs on a worker thread: ``_attach_provider_status_endpoints`` costs ~10-60
    ms warm over the configured providers (endpoint summaries 6.3-45 ms, the
    cache-affinity policy ~4.5 ms), and its inputs -- the cached model ids and
    the learned facts -- are read from the runtime here too, never on the
    event loop. Attached exactly once per request, overwriting nothing: the
    route's payload came from :func:`_config_response_unattached`.
    """

    _attach_provider_status_endpoints(
        payload,
        cached_models=services.admin.cached_model_ids(),
        observed_by_provider=recent_surfaces.get("by_provider"),
        learned=services.admin.learned_facts_by_model(),
        unlabeled_by_provider=recent_surfaces.get("unlabeled_by_provider"),
    )


def _attach_provider_status_endpoints(
    payload: Mapping[str, Any],
    *,
    cached_models: Mapping[str, frozenset[str]] | None = None,
    observed_by_provider: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    learned: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    unlabeled_by_provider: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Attach read-only/preference ``endpoint_summary`` to each ``provider_status[]`` entry."""

    statuses = payload.get("provider_status")
    if not isinstance(statuses, list):
        return
    overrides = current_model_overrides()
    cached = cached_models or {}
    observed = observed_by_provider or {}
    unlabeled = unlabeled_by_provider or {}
    # The rendered settings payload, for a protected provider's dedicated
    # setting readout on its card (8.89.0): the key's shown value, when present.
    field_values = _field_values_by_key(payload.get("fields"))
    for entry in statuses:
        if not isinstance(entry, dict):
            continue
        pid = str(entry.get("provider_id") or "")
        if not pid:
            continue
        entry["endpoint_summary"] = provider_endpoint_summary(
            pid,
            model_ids=sorted(cached.get(pid, ())),
            overrides=overrides,
            observed_rows=observed.get(pid),
            learned=learned,
            unlabeled_attempt=unlabeled.get(pid),
        )
        entry["cache_affinity_policy"] = cache_affinity_policy_payload(
            pid,
            custom=bool(entry.get("custom")),
            field_values=field_values,
        )


def _field_values_by_key(fields: object) -> dict[str, str]:
    """``{setting_key: shown value}`` from a config payload's ``fields`` list."""
    values: dict[str, str] = {}
    if not isinstance(fields, Sequence):
        return values
    for field in fields:
        if not isinstance(field, Mapping):
            continue
        key = field.get("key")
        if isinstance(key, str) and key:
            values[key] = str(field.get("value", ""))
    return values


async def _pool_key_health(
    services: ApiServices, provider_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Live pool health for the providers this generation has already built.

    Never builds one: a provider nobody has routed to yet has no bench state to
    report, and constructing it here would be a side effect of opening a page.
    """

    health: dict[str, dict[str, Any]] = {}
    # Informational only: a provider that cannot report is simply absent, and
    # the config payload must load whatever any one of them does.
    with suppress(Exception):
        async with await services.requests.acquire() as lease:
            for provider_id in provider_ids:
                if not lease.is_provider_cached(provider_id):
                    continue
                with suppress(Exception):
                    provider = lease.resolve_provider(provider_id)
                    reporter = getattr(provider, "key_health", None)
                    if callable(reporter):
                        health[provider_id] = {
                            "slots": list(reporter()),
                            # The runtime's own "can any key serve this
                            # instant": 0 when one can, else the shortest wait.
                            "wait": provider.throttle_remaining(),
                        }
    return health


async def _route_status(
    payload: Mapping[str, Any],
    services: ApiServices,
    *,
    values: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Which rail providers cannot serve now, and when settings last changed.

    One additive, read-only key on the config payload the page already loads,
    so the Model Config hints refresh whenever the page reloads its status.
    """

    provider_status = list(payload.get("provider_status") or [])
    health = await _pool_key_health(
        services, [str(entry.get("provider_id") or "") for entry in provider_status]
    )
    resolved_values = (
        values if values is not None else await asyncio.to_thread(load_value_state)
    )
    problems = await asyncio.to_thread(
        credential_problems, provider_status, resolved_values, health.get
    )
    managed = (payload.get("paths") or {}).get("managed")
    return {
        "providers": problems,
        "config_changed_at": config_changed_at(managed),
    }


@router.get("/admin/api/config")
async def get_admin_config(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    payload, recent_surfaces, values = await asyncio.gather(
        asyncio.to_thread(_config_response_unattached),
        asyncio.to_thread(services.admin.recent_wire_surfaces),
        asyncio.to_thread(load_value_state),
    )
    # Attached once, on a worker: the payload builder never attaches for this
    # route, and neither the readouts nor their inputs run on the event loop.
    await asyncio.to_thread(
        _attach_admin_provider_status, payload, services, recent_surfaces
    )
    payload["route_status"] = await _route_status(payload, services, values=values)
    return payload


@router.post("/admin/api/config/validate")
async def validate_admin_config(payload: AdminConfigPayload, request: Request):
    require_loopback_admin(request)
    updates = _filtered_values(payload.values)
    # The preview answers the request the save would answer -- a body the save
    # refuses must not read as "valid" here and then fail on Apply (7.121.3).
    refuse_unmarked_clears(updates, payload.cleared)
    return validate_updates(updates)


@router.post("/admin/api/config/apply")
async def apply_admin_config(
    payload: AdminConfigPayload,
    request: Request,
    background_tasks: BackgroundTasks,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    updates = _filtered_values(payload.values)
    # Before the config lock, the managed file's read, and every write: a
    # refused request leaves the file, its .env.previous copy and every other
    # line exactly as it found them -- the valid half of a mixed body included.
    refuse_unmarked_clears(updates, payload.cleared)
    result = await services.admin.apply_admin_config(updates)
    restart = result.get("restart")
    if isinstance(restart, dict) and restart.get("automatic"):
        background_tasks.add_task(services.admin.request_restart)
    return result


@router.get("/admin/api/status")
async def admin_status(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    return services.admin.admin_status()


@router.get("/admin/api/loop-health")
async def admin_loop_health(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """What the last gestures cost the event loop, and the busy threshold.

    A route of its own rather than the dashboard reading
    ``/admin/api/status``: that payload rebuilds the whole provider status and
    the cached-model map, which is a great deal of work for a readout, and the
    page deliberately stopped polling it when the global status header was
    removed (``test_admin_static_no_longer_fetches_global_status_header``).
    The same keys are still *on* the status payload for anything reading the
    server rather than the page.
    """

    require_loopback_admin(request)
    return services.admin.loop_health_status()


@router.get("/admin/api/tasks/stacks")
async def admin_task_stacks(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Where every in-flight request, and every task, is suspended right now.

    The on-demand half of the stuck-request watchdog: the same frames-only
    document it writes to ``logs/stuck-requests.jsonl`` when nobody is looking,
    answered while somebody is. Frames are ``file:line function`` with
    package-relative paths and nothing else -- never a local, never an
    argument, never a body, never a header.

    The second half of the answer is the one that settles a parallel stall in a
    single look: every task on the loop counted by the frame it is suspended
    on. Nine tasks under one ``file:line function`` is a lock; nine tasks under
    nine is nine sockets, and no other view distinguishes them.

    Bounded on both axes -- ``limit`` requests described in full, ``tasks``
    examined for the summary -- and it says so when it cut something. No
    database work, no provider work, no network.
    """

    require_loopback_admin(request)
    limit = _bounded_query(request, "limit", DEFAULT_REQUEST_LIMIT, 1, 500)
    tasks = _bounded_query(request, "tasks", DEFAULT_TASK_LIMIT, 1, 5_000)
    frames = _bounded_query(request, "frames", DEFAULT_FRAME_LIMIT, 1, 200)
    report = await stuck_report(
        stall_seconds=float(settings.request_watchdog_stall_seconds),
        frame_limit=frames,
        task_limit=tasks,
        request_limit=limit,
    )
    report["watchdog_enabled"] = bool(settings.request_watchdog_enabled)
    # A plain ``JSONResponse`` rather than returning the dict: FastAPI would
    # otherwise run ``jsonable_encoder`` over it, which measured 75 ms on a
    # hundred-request answer that is already nothing but str, int, float, bool,
    # None, list and dict. Serialising it twice is the single most expensive
    # thing this route could do.
    return JSONResponse(report)


def _bounded_query(
    request: Request, name: str, default: int, low: int, high: int
) -> int:
    """Read one integer query parameter, clamped. A bad value is the default."""

    raw = request.query_params.get(name)
    if raw is None:
        return default
    try:
        value = int(raw)
    except TypeError, ValueError:
        return default
    return max(low, min(high, value))


@router.get("/admin/api/providers/local-status")
async def local_provider_status(request: Request):
    """Probe every local provider at once, on one reused client.

    Three probes that used to run one after another, each with a client of its
    own -- on Windows a refused connection on a closed loopback port takes
    ~1.2 s, so three of them made this route ~3.9 s and the page waited for it.
    The config read (sync, ~7-107 ms) ran on the event loop too. Now the config
    is read on a worker, one ``httpx.AsyncClient`` per request -- the same
    ``timeout=1.5`` it always had, no cut -- is entered once and shared by the
    three probes running concurrently; they answer in the order they always
    did, with the same shapes.
    """

    require_loopback_admin(request)
    config = await asyncio.to_thread(load_config_response)
    values = {field["key"]: field["value"] for field in config["fields"]}
    async with httpx.AsyncClient(timeout=1.5) as client:
        checks = list(
            await asyncio.gather(
                *(
                    _check_local_provider(
                        client,
                        provider_id,
                        _local_provider_url(provider_id, values),
                        path,
                    )
                    for provider_id, path in LOCAL_PROVIDER_PATHS.items()
                )
            )
        )
    return {"providers": checks}


@router.post("/admin/api/providers/{provider_id}/test")
async def test_provider(
    provider_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    return await services.admin.test_provider(provider_id)


_CREDENTIAL_ENV_KEYS = frozenset(
    descriptor.credential_env
    for descriptor in PROVIDER_CATALOG.values()
    if descriptor.credential_env is not None
)


class _CredentialKeyAddRequest(BaseModel):
    key: str
    #: Optional, and honoured only when exactly one key is submitted: a paste
    #: of five keys has one name field and no way to say which key it meant.
    name: str = ""


class _CredentialKeyOrderRequest(BaseModel):
    """The pool's credential ids, in the order the operator wants them."""

    order: list[str]


class _CredentialKeyNameRequest(BaseModel):
    """One credential's display name. Empty clears it."""

    name: str = ""


def _fingerprints(keys: Iterable[str]) -> list[str]:
    return [credential_fingerprint(key) for key in keys]


def _reordered_pool(keys: Sequence[str], order: Sequence[str]) -> list[str]:
    """Return ``keys`` in ``order``, or refuse.

    The body is accepted only when it is an exact permutation of the pool's
    fingerprints -- same ids, same count, each once. Anything else means the
    browser is working from a list that has since changed, and the one thing a
    reorder must never do is drop or duplicate a key nobody asked it to touch.
    """

    identifiers = _fingerprints(keys)
    if sorted(order) != sorted(identifiers):
        raise HTTPException(
            status_code=409,
            detail=(
                "The key list changed - reopen the pool and try again."
                if len(order) != len(identifiers)
                else "The submitted order is not this pool's keys."
            ),
        )
    remaining = dict(zip(identifiers, keys, strict=True))
    return [remaining[identifier] for identifier in order]


def _key_rows(
    pool_id: str,
    keys: Sequence[str],
    health: Sequence[dict[str, Any] | None],
) -> list[dict[str, Any]]:
    """Build the structured per-key rows the dashboard renders.

    Carries **both** masks on purpose. ``masked`` is what the card has always
    shown (``first6…last4``); ``key_label`` is the mask analytics is keyed on
    (``first4…last4``). The browser needs the second to join a name to a log
    row, and guessing one from the other is not possible.
    """

    names = pool_names(pool_id)
    rows: list[dict[str, Any]] = []
    for index, key in enumerate(keys):
        identifier = credential_fingerprint(key)
        label = mask_credential_label(key)
        snapshot = health[index] if index < len(health) else None
        # A badge whose label is not this key's label belongs to whatever used
        # to sit at this position. Drop it rather than show the wrong key's
        # health: the zip below is positional and the runtime may be a rebuild
        # behind the list we just read.
        if isinstance(snapshot, Mapping):
            reported = snapshot.get("key_label")
            if reported is not None and reported != label:
                snapshot = None
        rows.append(
            {
                "index": index,
                "id": identifier,
                "masked": _mask_credential_key(key),
                "key_label": label,
                "name": names.get(identifier, ""),
                "health": snapshot,
            }
        )
    return rows


def _mask_credential_key(key: str) -> str:
    """Return a display-safe rendering of one credential key."""
    if len(key) <= 4:
        return "****"
    if len(key) <= 10:
        return f"{key[:2]}…{key[-2:]}"
    return f"{key[:6]}…{key[-4:]}"


def _credential_entry_or_404(env_key: str, *, strict: bool = False) -> dict[str, Any]:
    if env_key not in _CREDENTIAL_ENV_KEYS:
        raise HTTPException(status_code=404, detail="Unknown credential env key")
    # ``strict`` for a route that writes the pool it derives from this read: a
    # busy settings file must refuse the edit, not read as an empty pool and
    # save one key in place of all of them (7.69.7).
    return load_value_state(strict=strict).get(
        env_key, {"value": "", "source": "default"}
    )


def _require_unlocked_credential(entry: dict[str, Any]) -> None:
    if is_locked_source(entry["source"]):
        raise HTTPException(
            status_code=409,
            detail=(
                "This credential is set via the process environment and cannot "
                "be edited from the dashboard."
            ),
        )


@router.get("/admin/api/credentials/{env_key}/keys")
async def list_credential_keys(
    env_key: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """List the configured keys for one provider credential (masked)."""
    require_loopback_admin(request)
    entry = _credential_entry_or_404(env_key)
    keys = parse_credential_keys(str(entry["value"]))

    # Best-effort live key health from the rotating provider, index-aligned
    # with the configured key list.
    health: list[dict[str, Any] | None] = [None] * len(keys)
    provider_id = next(
        (
            descriptor.provider_id
            for descriptor in PROVIDER_CATALOG.values()
            if descriptor.credential_env == env_key
        ),
        None,
    )
    if provider_id is not None:
        try:
            async with await services.requests.acquire() as lease:
                if lease.is_provider_cached(provider_id):
                    provider = lease.resolve_provider(provider_id)
                    # Duck-typed rather than ``isinstance(RotatingProvider)``
                    # since 7.34.0: OpenCode Zen's provider is a split over
                    # two credentials that publishes the operator pool's rows
                    # through the same method, and an isinstance check would
                    # have silently dropped that card's health badges.
                    reporter = getattr(provider, "key_health", None)
                    if callable(reporter):
                        snapshots = reporter()
                        for i in range(min(len(keys), len(snapshots))):
                            health[i] = snapshots[i]
        except Exception:
            pass  # Health is informational only; never fail the listing.

    return {
        "env_key": env_key,
        "source": entry["source"],
        "locked": is_locked_source(entry["source"]),
        "count": len(keys),
        # ``keys`` and ``health`` stay exactly as they were: an older dashboard
        # left open across an upgrade still renders. ``rows`` is the structured
        # form everything new reads.
        "keys": [_mask_credential_key(key) for key in keys],
        "health": health,
        "rows": _key_rows(env_pool_id(env_key), keys, health),
    }


@router.put("/admin/api/credentials/{env_key}/keys/order")
async def reorder_credential_keys(
    env_key: str,
    payload: _CredentialKeyOrderRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Rewrite one pool in a new order, and apply it immediately.

    The order *is* the failover order -- ``failover`` serves the lowest healthy
    slot, ``single`` serves slot 0 and nothing else -- so this endpoint is the
    whole feature. It writes the same comma-joined value adding and removing a
    key already write, through the same ``apply_admin_config`` path, which
    means it applies hot and needs no restart. It also means it rebuilds the
    provider, so that pool's health counters start again; the dashboard says so.
    """

    require_loopback_admin(request)
    entry = _credential_entry_or_404(env_key, strict=True)
    _require_unlocked_credential(entry)

    keys = list(parse_credential_keys(str(entry["value"])))
    if not keys:
        raise HTTPException(status_code=404, detail="This credential has no keys")
    reordered = _reordered_pool(keys, payload.order)

    result = await services.admin.apply_admin_config({env_key: ",".join(reordered)})
    if not result.get("applied"):
        raise HTTPException(
            status_code=400,
            detail="; ".join(result.get("errors", [])) or "Update rejected",
        )
    return {
        "applied": True,
        "env_key": env_key,
        "count": len(reordered),
        "order": [_mask_credential_key(key) for key in reordered],
        "restart": result.get("restart"),
    }


@router.put("/admin/api/credentials/{env_key}/keys/{key_id}/name")
async def rename_credential_key(
    env_key: str,
    key_id: str,
    payload: _CredentialKeyNameRequest,
    request: Request,
):
    """Name one key. Store only.

    Deliberately does **not** call ``apply_admin_config``: a name is not
    configuration the proxy reads, and rebuilding a provider generation -- which
    would throw away every counter and bench in that pool -- to record a piece
    of display text would be an absurd price for typing a word.
    """

    require_loopback_admin(request)
    entry = _credential_entry_or_404(env_key)
    keys = parse_credential_keys(str(entry["value"]))
    if key_id not in _fingerprints(keys):
        raise HTTPException(status_code=404, detail="Unknown key for this credential")
    stored = set_name(env_pool_id(env_key), key_id, payload.name)
    return {"env_key": env_key, "id": key_id, "name": stored}


@router.post("/admin/api/credentials/{env_key}/keys")
async def add_credential_key(
    env_key: str,
    payload: _CredentialKeyAddRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Append one or more keys to a provider credential and apply immediately.

    Accepts a comma-separated list so a pool can be pasted in one go. This used
    to reject commas outright, which left pasting several keys possible only
    through the raw credential field -- a control that replaced the whole pool
    and read as "replace" next to a list that adds and removes. That field is no
    longer offered, so the capability lives here instead.
    """
    require_loopback_admin(request)
    entry = _credential_entry_or_404(env_key, strict=True)
    _require_unlocked_credential(entry)

    submitted = parse_credential_keys(payload.key)
    if not submitted:
        raise HTTPException(status_code=400, detail="Key is empty")

    keys = list(parse_credential_keys(str(entry["value"])))
    added: list[str] = []
    for candidate in submitted:
        # Skip duplicates rather than failing the batch: pasting a pool that
        # overlaps what is already configured should add the new ones.
        if candidate in keys or candidate in added:
            continue
        added.append(candidate)

    if not added:
        raise HTTPException(
            status_code=409,
            detail=(
                "Key is already configured"
                if len(submitted) == 1
                else "Every key pasted is already configured"
            ),
        )

    keys.extend(added)
    result = await services.admin.apply_admin_config({env_key: ",".join(keys)})
    if not result.get("applied"):
        raise HTTPException(
            status_code=400,
            detail="; ".join(result.get("errors", [])) or "Update rejected",
        )
    named = ""
    if len(added) == 1 and payload.name.strip():
        named = set_name(
            env_pool_id(env_key), credential_fingerprint(added[0]), payload.name
        )
    return {
        "applied": True,
        "env_key": env_key,
        "count": len(keys),
        "added": ", ".join(_mask_credential_key(key) for key in added),
        "name": named,
        "added_count": len(added),
        "skipped": len(submitted) - len(added),
        "restart": result.get("restart"),
    }


@router.delete("/admin/api/credentials/{env_key}/keys/{index}")
async def delete_credential_key(
    env_key: str,
    index: int,
    request: Request,
    key_id: str | None = Query(default=None, alias="id"),
    services: ApiServices = Depends(get_services),
):
    """Remove one key from a provider credential and apply immediately.

    ``id`` is the credential fingerprint the dashboard believed sat at
    ``index``. It is optional so a dashboard left open across the upgrade still
    works, and checked when present because the order is now editable: a second
    tab that reordered the pool underneath this one would otherwise delete a
    key the operator never pointed at.
    """
    require_loopback_admin(request)
    entry = _credential_entry_or_404(env_key, strict=True)
    _require_unlocked_credential(entry)

    keys = list(parse_credential_keys(str(entry["value"])))
    if index < 0 or index >= len(keys):
        raise HTTPException(status_code=404, detail="Key index out of range")
    if key_id is not None and credential_fingerprint(keys[index]) != key_id:
        raise HTTPException(
            status_code=409,
            detail="The key list changed - reopen the pool and try again.",
        )
    removed = keys.pop(index)

    result = await services.admin.apply_admin_config({env_key: ",".join(keys)})
    if not result.get("applied"):
        raise HTTPException(
            status_code=400,
            detail="; ".join(result.get("errors", [])) or "Update rejected",
        )
    forget_credentials(env_pool_id(env_key), [credential_fingerprint(removed)])
    return {
        "applied": True,
        "env_key": env_key,
        "count": len(keys),
        "removed": _mask_credential_key(removed),
        "restart": result.get("restart"),
    }


# --------------------------------------------------------------------- claude settings file


def _resolve_claude_settings_path(raw_path: str | None) -> Path:
    """Expand, resolve and validate a caller-supplied Claude settings path."""

    if raw_path is None:
        return claude_settings_path()

    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        raise HTTPException(status_code=400, detail="Path must be absolute")
    if path.suffix != ".json":
        raise HTTPException(status_code=400, detail="Path must point at a .json file")
    return path.resolve()


def _claude_settings_expectations(settings: Settings) -> tuple[str, str]:
    """Return the (base_url, auth_token) this proxy expects Claude Code to use."""

    return (
        local_proxy_root_url(settings),
        proxy_auth_token(settings.anthropic_auth_token),
    )


def _claude_settings_status_response(status: ClaudeSettingsStatus) -> dict[str, Any]:
    return {
        "status": status,
        "default_path": str(claude_settings_path()),
    }


async def _claude_settings_target(
    discovered: DiscoveredSettings, expected_base_url: str, expected_auth_token: str
) -> dict[str, Any]:
    """Evaluate one discovered settings file for the ``targets`` list.

    ``origin`` is the point of the list. A machine running WSL has two Claude
    Code installations and two settings files, and "my setting did not apply"
    is almost always the other one. Naming the world each file belongs to is
    what turns a list of paths into a choice a person can make.
    """

    target_status = await asyncio.to_thread(
        read_status,
        path=Path(discovered.path),
        expected_base_url=expected_base_url,
        expected_auth_token=expected_auth_token,
    )
    return {
        "path": discovered.path,
        "origin": discovered.origin,
        "origin_label": discovered.origin_label,
        "detail": discovered.detail,
        "exists": target_status.exists,
        "state": target_status.state,
        "is_default": Path(discovered.path) == claude_settings_path(),
    }


@router.get("/admin/api/claude-settings")
async def get_claude_settings(
    request: Request,
    path: str | None = None,
    settings: Settings = Depends(get_settings),
):
    require_loopback_admin(request)
    target_path = _resolve_claude_settings_path(path)
    expected_base_url, expected_auth_token = _claude_settings_expectations(settings)
    status = await asyncio.to_thread(
        read_status,
        path=target_path,
        expected_base_url=expected_base_url,
        expected_auth_token=expected_auth_token,
    )
    # Discovery crosses the WSL boundary, which can be slow when the other side
    # is stopped, so it runs off the event loop like every other probe here.
    discovered = await asyncio.to_thread(discover_settings_files)
    targets = [
        await _claude_settings_target(entry, expected_base_url, expected_auth_token)
        for entry in discovered
    ]
    response = _claude_settings_status_response(status)
    response["targets"] = targets
    response["native_origin"] = native_origin()
    return response


@router.post("/admin/api/claude-settings/apply")
async def apply_claude_settings(
    payload: ClaudeSettingsPathPayload,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    require_loopback_admin(request)
    target_path = _resolve_claude_settings_path(payload.path)
    expected_base_url, expected_auth_token = _claude_settings_expectations(settings)
    try:
        status = await asyncio.to_thread(
            apply_proxy_env,
            path=target_path,
            base_url=expected_base_url,
            auth_token=expected_auth_token,
        )
    except ClaudeSettingsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _claude_settings_status_response(status)


@router.post("/admin/api/claude-settings/unset")
async def unset_claude_settings(
    payload: ClaudeSettingsPathPayload,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    require_loopback_admin(request)
    target_path = _resolve_claude_settings_path(payload.path)
    # The expectations do not change what is removed; they keep the response
    # able to describe what a re-apply would write.
    expected_base_url, expected_auth_token = _claude_settings_expectations(settings)
    try:
        status = await asyncio.to_thread(
            clear_proxy_env,
            path=target_path,
            expected_base_url=expected_base_url,
            expected_auth_token=expected_auth_token,
        )
    except ClaudeSettingsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _claude_settings_status_response(status)


# --------------------------------------------------------------------- onboarding checklist


def _onboarding_step_response(step: OnboardingStep) -> dict[str, Any]:
    return {
        "id": step.id,
        "label": step.label,
        "description": step.description,
        "view": step.view,
        "optional": step.optional,
        "done": step.done,
        "instructions": list(step.instructions),
        "target": step.target,
        "guide_anchors": list(step.guide_anchors),
        "agents": [
            {
                "id": agent.id,
                "display_name": agent.display_name,
                "kind": agent.kind,
                "installed": agent.installed,
                "state": agent.state,
                "command": agent.command,
                "configurable": agent.configurable,
                "requests_7d": agent.requests_7d,
                "connected": agent.connected,
            }
            for agent in step.agents
        ],
        # 7.122.0, appended last so every key above serialises as before.
        "measurable": step.measurable,
    }


def _onboarding_state_response(
    state: OnboardingState, request_log: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "dismissed": state.dismissed,
        "steps": [_onboarding_step_response(step) for step in state.steps],
        "required_total": state.required_total,
        "required_done": state.required_done,
        "complete": state.complete,
        # 7.122.0, appended last: the cards hidden with "Not for me", and what
        # "Check it worked" needs to say about the newest request.
        "skipped": list(state.skipped),
        "request_log": request_log if request_log is not None else _NO_REQUEST_LOG,
    }


#: The ``request_log`` answer when nothing could be read: logging off, or the
#: store unreadable. ``last`` is ``None`` whenever there is no row to name.
_NO_REQUEST_LOG: dict[str, Any] = {"enabled": False, "total": 0, "last": None}


async def _claude_settings_configured(settings: Settings) -> bool:
    """Return whether the default Claude settings.json points at this proxy.

    Never raises: an unreadable settings file counts as "not done" rather
    than failing the whole onboarding request.
    """

    expected_base_url, expected_auth_token = _claude_settings_expectations(settings)
    try:
        status = await asyncio.to_thread(
            read_status,
            path=claude_settings_path(),
            expected_base_url=expected_base_url,
            expected_auth_token=expected_auth_token,
        )
    except ClaudeSettingsError:
        return False
    return status.state == "configured"


async def _claude_settings_configured_anywhere(settings: Settings) -> bool:
    """Whether ANY Claude Code settings file this machine has points here.

    7.122.0 (decision 2): the native file, ``CLAUDE_CONFIG_DIR``'s, and every
    WSL distribution's -- the same discovery and the same per-file reading the
    Configure Claude Code page shows (``_claude_settings_target``). Never
    raises: a world that cannot be probed, or a file that cannot be read,
    simply contributes nothing.
    """

    expected_base_url, expected_auth_token = _claude_settings_expectations(settings)
    try:
        discovered = await asyncio.to_thread(discover_settings_files)
    except Exception:
        return False
    for entry in discovered:
        try:
            status = await asyncio.to_thread(
                read_status,
                path=Path(entry.path),
                expected_base_url=expected_base_url,
                expected_auth_token=expected_auth_token,
            )
        except ClaudeSettingsError, OSError:
            continue
        if status.state == "configured":
            return True
    return False


def _onboarding_last_request(row: Mapping[str, Any]) -> dict[str, Any]:
    """The newest request, as "Check it worked" names it: never any text.

    Ids, the time and who answered for whom -- the columns a list row already
    shows. Prompt and answer bodies stay in the log.
    """

    return {
        "id": str(row.get("id") or ""),
        "ts_epoch": row.get("ts_epoch"),
        "status": row.get("status"),
        "provider": row.get("provider"),
        "resolved_model": row.get("resolved_model"),
        "requested_model": row.get("requested_model"),
        "harness": row.get("harness"),
        "optimization": row.get("optimization"),
    }


async def _onboarding_request_log(settings: Settings) -> dict[str, Any]:
    """Whether the request log is on, how many rows it holds, and the newest.

    One read, the same one this route has always made to decide whether a
    first request has landed (``list_requests(limit=1)`` is the counting
    form), so "Check it worked" costs no query of its own. Never raises.
    """

    store = await _request_log_store_or_none(settings)
    if store is None:
        return dict(_NO_REQUEST_LOG)
    try:
        rows, total = await asyncio.to_thread(store.list_requests, limit=1, offset=0)
    except Exception:
        return {"enabled": True, "total": 0, "last": None}
    last = _onboarding_last_request(rows[0]) if rows and total > 0 else None
    return {"enabled": True, "total": int(total), "last": last}


async def _onboarding_harness_usage(settings: Settings) -> dict[str, int]:
    """Return seven days of per-agent request counts, or an empty map.

    The same window and the same store the Coding agents page's
    "Requests (7d)" chip reads, so the checklist and the chip cannot disagree
    about whether an agent has ever talked to MCC. Never raises: with request
    logging switched off the step simply falls back to "is it configured".
    """

    store = await _request_log_store_or_none(settings)
    if store is None:
        return {}
    try:
        return await asyncio.to_thread(
            store.harness_usage, since=time.time() - 7 * 86_400
        )
    except Exception:
        return {}


async def _build_onboarding_state(
    settings: Settings,
) -> tuple[OnboardingState, dict[str, Any]]:
    claude_settings_configured, request_log, usage = await asyncio.gather(
        _claude_settings_configured(settings),
        _onboarding_request_log(settings),
        _onboarding_harness_usage(settings),
    )
    has_requests = request_log["total"] > 0
    # Off the event loop: the desktop probes stat a dozen directories and read
    # the registry, which is exactly what every other probe on this page does
    # in a thread.
    agents = await asyncio.to_thread(
        detect_onboarding_agents, env=os.environ, harness_requests=usage
    )
    # 7.122.0: the other settings files (CLAUDE_CONFIG_DIR's, WSL's) are read
    # only when nothing cheaper has already answered "connected" -- the step's
    # answer is the same either way, and an agent with traffic never pays for
    # a probe across the WSL boundary on the first page of every load.
    if not (
        claude_settings_configured
        or has_requests
        or any(agent.connected for agent in agents)
    ):
        claude_settings_configured = await _claude_settings_configured_anywhere(
            settings
        )
    state = build_onboarding_state(
        claude_settings_configured=claude_settings_configured,
        has_requests=has_requests,
        agents=agents,
        request_log_enabled=bool(request_log["enabled"]),
    )
    return state, request_log


@router.get("/admin/api/onboarding")
async def get_onboarding(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    require_loopback_admin(request)
    state, request_log = await _build_onboarding_state(settings)
    return _onboarding_state_response(state, request_log)


@router.post("/admin/api/onboarding")
async def update_onboarding(
    payload: OnboardingUpdatePayload,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    require_loopback_admin(request)
    if payload.skipped is not None and (
        len(payload.skipped) > MAX_ONBOARDING_SKIPPED
        or not all(is_onboarding_skippable_id(item) for item in payload.skipped)
    ):
        # The page only ever sends its own catalogue ids; anything else is a
        # stray client, refused whole rather than half-stored.
        raise HTTPException(
            status_code=422,
            detail=(
                "skipped must list at most "
                f"{MAX_ONBOARDING_SKIPPED} card ids, each a short lowercase word"
            ),
        )
    persisted = await asyncio.to_thread(read_onboarding_persisted)
    dismissed, visited = persisted.dismissed, list(persisted.visited)

    if payload.dismissed is not None:
        dismissed = payload.dismissed
    if payload.visited is not None:
        visited = sorted(set(visited) | set(payload.visited))

    await asyncio.to_thread(
        save_onboarding_persisted,
        dismissed=dismissed,
        visited=visited,
        skipped=payload.skipped,
    )
    state, request_log = await _build_onboarding_state(settings)
    return _onboarding_state_response(state, request_log)


# --------------------------------------------------------------------- config-dir status
class ConfigDirStatusPayload(BaseModel):
    """Read-only snapshot of the config-dir decision, for the Get Started banner.

    Read-only in the strongest sense: there is no companion write route. The
    only thing that ever turns ``~/.fcc`` into ``~/.mcc`` is the user running
    ``mcc-migrate`` from a shell with the server stopped, so this endpoint tells
    them where their configuration lives and what to type -- nothing more.
    """

    current_dir: str = Field(..., alias="currentDir")
    new_dir: str = Field(..., alias="newDir")
    legacy_dir: str = Field(..., alias="legacyDir")
    retired_dir: str = Field(..., alias="retiredDir")
    uses_legacy_home: bool = Field(..., alias="usesLegacyHome")
    legacy_unhealthy: bool = Field(..., alias="legacyUnhealthy")
    failed_check: str | None = Field(None, alias="failedCheck")
    notice: str = ""
    banner: str = ""
    #: The proxy chain file in this directory cannot be read or parsed: what
    #: the dashboard's red banner says, on every page (7.78.8). ``""`` while
    #: it reads, which is always on a healthy install.
    proxy_chains_problem: str = Field("", alias="proxyChainsProblem")

    model_config = ConfigDict(populate_by_name=True)


def _standing_config_dir_banner(
    resolution: ConfigDirResolution, current_dir: Path, new_home: Path
) -> str:
    """The banner that describes where files live, as a standing fact."""

    if resolution.uses_legacy_home:
        if resolution.legacy_unhealthy:
            health = resolution.legacy_health
            check = health.failed_check if health else "unknown"
            detail = health.detail if health else ""
            return (
                f"{current_dir} failed the '{check}' check ({detail}). It is "
                f"still the directory in use and nothing was moved, renamed or "
                f"created. Fix the problem in place; {new_home} is created only "
                f"by running mcc-migrate."
            )
        return (
            f"Your configuration lives in {current_dir} (the legacy directory). "
            f"Nothing needs to change -- it stays fully supported. To move it to "
            f"{new_home}: stop the server and the tray, run mcc-migrate in a "
            f"terminal, then start the server again."
        )
    # The dual-directory case: both homes exist, ~/.mcc wins, neither is
    # merged. The resolution already phrases that precisely.
    return resolution.warning


def _config_dir_status_payload() -> ConfigDirStatusPayload:
    resolution = config_dir_resolution()
    current_dir = config_dir_path()
    new_home = new_config_dir_path()
    # What this server's own first start did, if anything: the one-time
    # ~/.fcc -> ~/.mcc move, or a config home written from the shipped
    # template. It outranks the standing sentence below, because it is the
    # only one describing something that happened minutes ago rather than a
    # fact about where files have lived all along.
    banner = first_start_notice() or _standing_config_dir_banner(
        resolution, current_dir, new_home
    )
    health = resolution.legacy_health
    return ConfigDirStatusPayload(
        currentDir=str(current_dir),
        newDir=str(new_home),
        legacyDir=str(legacy_config_dir_path()),
        retiredDir=str(retired_config_dir_path()),
        usesLegacyHome=resolution.uses_legacy_home,
        legacyUnhealthy=resolution.legacy_unhealthy,
        failedCheck=health.failed_check if health else None,
        notice=resolution.notice,
        banner=banner,
        proxyChainsProblem=proxy_chains_problem(),
    )


@router.get("/admin/api/config-dir")
async def get_config_dir_status(request: Request):
    """Config-dir decision, for the informational Get Started banner."""
    require_loopback_admin(request)
    return _config_dir_status_payload().model_dump(by_alias=True)


def _known_model_providers(services: ApiServices) -> dict[str, str]:
    """The ref -> provider map the visibility write routes need.

    Both of them used to build the whole Models page for this and throw the
    rest away -- 1,189 capability ladders, a full visibility sweep and two
    aggregates over a multi-gigabyte request log, measured at 10-13 seconds on
    a copy of a real installation, to learn which provider owns a ref the
    caller had already named.

    The map is derived from the two cheap inputs the page itself starts from:
    the cached catalogue and the configured route refs. No log query, no
    capability resolution, no ``fnmatch`` pass -- and no thread, because there
    is nothing left that blocks.
    """

    settings = services.requests.current_settings()
    return model_refs_by_provider(
        services.requests.cached_prefixed_model_infos(),
        configured_chat_model_refs(settings),
    )


def _models_page_payload(services: ApiServices) -> dict[str, Any]:
    settings = services.requests.current_settings()
    # Runs on a worker thread (see the ``to_thread`` call sites), so the log
    # query never sits on the event loop, and the store it may construct is
    # built there too -- a genuinely sync caller keeps the direct path. An
    # unavailable log is not an error here: the page renders with no
    # measurement rather than not at all.
    store = store_from_settings(settings)
    measured: dict[str, dict[str, Any]] = {}
    image_estimates: dict[str, dict[str, Any]] = {}
    if store is not None:
        # Floored to the minute so two page loads a few seconds apart share
        # a cache key: the query is cached on ``since``, and a raw
        # ``time.time()`` would miss the cache on every single load.
        window = int(time.time() - REASONING_MEASUREMENT_DAYS * 86_400) // 60 * 60
        measured = {
            str(row["model_ref"]): row for row in store.reasoning_by_model(since=window)
        }
        image_estimates = {
            str(row["provider"]): row
            for row in store.image_estimate_by_provider(since=window)
        }
    # The expensive half -- the capability ladder over every model -- is
    # computed with the four moving parts left out and stored under a key made
    # of its own inputs, so a restart with an unchanged catalogue serves it
    # from a file. The four are merged back here, by the same functions the
    # one-shot build uses, on every request.
    model_infos = services.requests.cached_prefixed_model_infos()
    configured = tuple(configured_chat_model_refs(settings))
    visibility = settings_model_visibility(settings)
    overrides = current_model_overrides()
    placements = media_rail_placements(settings)
    # OpenRouter's live list (7.84.0), bound once: its file mark is part of
    # the key, so a new list or the rung switched off is a new computation.
    live = services.requests.openrouter_live_catalogue()
    # LiteLLM's map (7.85.0), bound once and only while LiteLLM pricing is on:
    # its file mark joins the key then, and the key is unchanged while it is off.
    litellm = services.requests.litellm_model_catalogue()
    payload = cached_payload(
        MODELS_PAGE_ENTRY,
        key=capability_half_key(
            model_infos,
            configured,
            visibility,
            overrides,
            placements,
            live_mark=None if live is None else live.mark,
            litellm_mark=None if litellm is None else litellm.mark,
        ),
        compute=lambda: build_capability_half(
            model_infos,
            configured,
            visibility,
            overrides,
            dialect_lookup=services.requests.model_reasoning_dialect,
            measured_days=REASONING_MEASUREMENT_DAYS,
            media_placements=placements,
            # The runtime's own kind ladder, so a row's kind here is the kind
            # `/v1/models`, the catalogues and the pickers act on (7.80.0).
            kind_modalities=services.requests.model_modalities_lookup(),
            kind_words=services.requests.model_kind_words_lookup(),
            live=live,
            litellm=litellm,
        ),
        # 5.5 MB of JSON: indented it would be 11 MB, and half the read would
        # be whitespace.
        compact=True,
        # Never stale. A reader who just wrote an override or a hide pattern
        # would otherwise be shown the payload from before their write, which
        # looks exactly like the write failing. The key covers every input, so
        # a changed one recomputes; an unchanged one -- the restart case this
        # is for -- still costs a file read.
        serve_stale=False,
    )
    # `stale` and `computed_at` describe the *capability half*, which is what
    # can be served from an earlier computation. The measurements merged in
    # below are always current.
    recent_surfaces = services.admin.recent_wire_surfaces()
    merged = merge_moving_parts(
        payload,
        measured=measured,
        image_estimates=image_estimates,
        learned=services.admin.learned_facts_by_model(),
        catalogue_refresh=services.admin.catalogue_refresh_status(),
        recent_surfaces=recent_surfaces,
    )
    # The declared prompt-cache lifetimes (7.104.0): a fact about providers,
    # joined to each model on the page. Outside the capability half, so the
    # ladder's cached and pinned output is exactly what it was. Since 7.105.0
    # it also names the gateways' Messages models and carries the Model Config
    # lifetimes each route reads, which a settings save moves.
    gateway_models = prompt_cache_gateway_models(merged)
    merged["prompt_cache_lifetimes"] = prompt_cache_lifetimes_payload(
        settings,
        configured,
        gateway_models,
    )
    # 7.111.0, appended: the 1-hour write rate each source states for every
    # model whose host takes a 1-hour lifetime, and the sentence that says
    # which one a request is priced at. Beside the cached half, like the rest
    # of the table.
    merged["prompt_cache_lifetimes"]["write_1h_prices"] = prompt_cache_write_1h_prices(
        merged, settings, gateway_models
    )
    merged["prompt_cache_lifetimes"]["write_1h_note"] = PROMPT_CACHE_WRITE_1H_NOTE
    # 7.109.0: the marketplace profile row and the read-only offers and
    # route-note rows, beside the cached half for the same reason: the market
    # snapshot moves hourly and the pinned half must not.
    merged["marketplaces"] = marketplaces_payload(merged)
    return with_surface_preferences(
        merged,
        overrides,
        observed_by_provider=recent_surfaces.get("by_provider"),
        unlabeled_by_provider=recent_surfaces.get("unlabeled_by_provider"),
        unlabeled_by_model=recent_surfaces.get("unlabeled_by_model"),
    )


def _render_json_response_body(payload: Any) -> bytes:
    """The exact body ``JSONResponse.render`` builds for a payload dict."""

    return json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=None,
        separators=(",", ":"),
    ).encode("utf-8")


#: A list or tuple with more entries than this, or holding any container, is
#: serialised item by item in ``_encode_native_json``; a shorter flat one is
#: one ``json.dumps`` call. Small enough that no single C call holds the GIL
#: for more than a few milliseconds on a multi-megabyte page.
_JSON_CHUNK_SPLIT_AT = 16


def _json_piece(value: Any) -> bytes:
    """One ``json.dumps`` call in the shape ``JSONResponse.render`` uses."""

    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        indent=None,
        separators=(",", ":"),
    ).encode("utf-8")


def _encode_native_json(payload: Any) -> bytes:
    """Serialise a JSON-native payload in a few ``json.dumps`` pieces.

    Byte-identical to one ``json.dumps(payload, ensure_ascii=False,
    allow_nan=False, separators=(",", ":"))``, because every piece uses that
    same encoder and the separators are joined the way the encoder joins them:
    a top-level dict's entries are split, and a top-level list -- the Models
    page's ``providers`` -- has each of its entries serialised on its own, so
    a C call that holds the GIL covers one provider rather than the whole
    multi-megabyte page. A dict key is quoted the way the encoder quotes it
    (strings as strings; int, float, bool and None keys as their quoted JSON
    spelling, which is what ``json.dumps`` does to non-string keys); anything
    the direct encoder cannot spell (a set, a path, an enum, a dataclass, an
    unsupported key type) raises ``TypeError`` so the caller falls back to the
    ``jsonable_encoder`` pass FastAPI runs.
    """

    if not isinstance(payload, dict) or not payload:
        return _json_piece(payload)
    pieces: list[bytes] = []
    for key, value in payload.items():
        if type(key) is str:
            key_json = _json_piece(key)
        elif key is None or type(key) in (int, bool, float):
            key_json = b'"' + _json_piece(key) + b'"'
        else:
            raise TypeError("keys must be str, int, float, bool or None")
        if isinstance(value, list | tuple) and (
            len(value) > _JSON_CHUNK_SPLIT_AT
            or any(isinstance(item, dict | list | tuple) for item in value)
        ):
            value_json = b"[" + b",".join(_json_piece(item) for item in value) + b"]"
        else:
            value_json = _json_piece(value)
        pieces.append(key_json + b":" + value_json)
    return b"{" + b",".join(pieces) + b"}"


def _models_page_json_body(payload: Any) -> bytes:
    """Encode the Models page payload exactly as FastAPI's default path would.

    FastAPI runs ``jsonable_encoder`` over a handler's returned dict and then
    ``JSONResponse.render``. For a payload that is already JSON-native that
    first pass is a no-op except for tuples (which ``json.dumps`` spells the
    same) and ``_sa``-prefixed keys (which it drops) -- so the direct encoder
    is byte-identical whenever it succeeds and no ``_sa`` key is present in
    the text (a plain byte search). Anything else -- a set, path, enum,
    dataclass, model or bytes value that raises ``TypeError``, or an ``_sa``
    marker -- takes the same encoder pass FastAPI would run. A NaN or
    infinity still raises ``ValueError`` from the encoder as the render pass
    always did.
    """

    try:
        body = _encode_native_json(payload)
    except TypeError:
        body = None
    if body is None or b'"_sa' in body:
        body = _render_json_response_body(jsonable_encoder(payload))
    return body


def _models_page_response(services: ApiServices) -> Response:
    """The Models page payload as the finished response, built on the worker.

    Runs on a worker thread (see the ``to_thread`` call sites), like the payload
    itself. Returning the payload dict would leave FastAPI to apply
    ``jsonable_encoder`` and ``JSONResponse.render`` to it on the event loop --
    measured at ~442 ms on a 2.78 MB synthetic payload (and ~0.85-0.9 s at the
    real 5.5 MB), holding the loop for that long. Both passes run here instead,
    on the exact dict just built (one snapshot), and the loop only awaits the
    finished ``Response``. The body bytes and the ``application/json`` content
    type are the ones FastAPI would have sent for the returned dict.
    """

    body = _models_page_json_body(_models_page_payload(services))
    return Response(content=body, media_type="application/json")


@router.get("/admin/api/model-admin")
async def model_admin_page(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Everything the Models page renders: tree, overrides and capabilities.

    One request rather than three: the three sections describe the same models
    and a partial refresh would show a tree and a capability panel that
    disagreed about which models exist.
    """

    require_loopback_admin(request)
    return await asyncio.to_thread(_models_page_response, services)


#: The longest model reference the knowledge route reads (7.86.0). Longer than
#: any id a provider list publishes; a longer string is not a model reference.
KNOWLEDGE_REF_MAX_CHARS = 512


def _knowledge_ref(ref: str) -> str:
    """A ``provider/model`` reference, or a 400 saying what one looks like."""

    text = ref.strip()
    provider_id, _, model_id = text.partition("/")
    if (
        not provider_id
        or not model_id.strip()
        or len(text) > KNOWLEDGE_REF_MAX_CHARS
        or any(ord(character) < 32 or ord(character) == 127 for character in text)
    ):
        raise HTTPException(
            status_code=400,
            detail="ref must be one model reference, written provider/model",
        )
    return text


def _vendor_client_row(
    info: ProviderModelInfo | None, model_id: str
) -> tuple[str, Mapping[str, Any]] | None:
    """The vendor's own client catalogue row for a model it lists, if any.

    Only a record whose listing names the vendor client as its source has
    one: Codex's ``models_cache.json`` (rung S2a) or bundled CLI/Desktop
    catalogue (rung S2b). Live S1 rows already publish via ``published_row``.
    """

    listing = None if info is None else info.listing
    if listing is None or listing.provenance != ModelListingProvenance.VENDOR_CLIENT:
        return None
    catalogue = load_codex_models_cache()
    if catalogue is not None:
        label = f"Codex cache {catalogue.version}".strip()
    else:
        catalogue = load_codex_catalogue()
        if catalogue is None:
            return None
        label = catalogue.label
    for entry in catalogue.entries:
        if entry.slug == model_id and entry.raw is not None:
            return label, entry.raw
    return None


def _iso_or_none(epoch: Any) -> str | None:
    if isinstance(epoch, bool) or not isinstance(epoch, int | float):
        return None
    try:
        return datetime.fromtimestamp(float(epoch), UTC).isoformat()
    except OverflowError, OSError, ValueError:
        return None


def _model_knowledge(services: ApiServices, model_ref: str) -> dict[str, Any] | None:
    """Everything known about one model, or ``None`` for a ref nothing lists.

    On a worker thread (the route below), like the Models page it mirrors:
    the row is built by the page's own function from the page's own inputs,
    so each ``used`` cell is the cell the page draws.
    """

    settings = services.requests.current_settings()
    catalogue = services.requests.cached_prefixed_model_infos()
    info = next((item for item in catalogue if item.model_id == model_ref), None)
    configured_refs = frozenset(
        ref.model_ref for ref in configured_chat_model_refs(settings)
    )
    if info is None and model_ref not in configured_refs:
        return None
    overrides = current_model_overrides()
    placements = media_rail_placements(settings)
    live = services.requests.openrouter_live_catalogue()
    litellm = services.requests.litellm_model_catalogue()
    learned = services.admin.learned_facts_by_model()
    entry = knowledge_entry(
        model_ref,
        info,
        visibility=settings_model_visibility(settings),
        overrides=overrides,
        configured_refs=configured_refs,
        dialect_lookup=services.requests.model_reasoning_dialect,
        media_placements=placements,
        kind_modalities=services.requests.model_modalities_lookup(),
        kind_words=services.requests.model_kind_words_lookup(),
        live=live,
        litellm=litellm,
        learned=learned,
    )
    provider_id = parse_provider_type(model_ref)
    model_id = parse_model_name(model_ref)
    answer = None if live is None else live(provider_id, model_id)
    refresh = services.admin.catalogue_refresh_status()
    # 7.98.0: a model on a media rail gets a "media request fields" row --
    # the same schemas the media row and /v1/media/models publish.
    media_rails = [rail for rail in MediaRail if model_ref in rail_refs(settings, rail)]
    media_schemas: dict[str, dict[str, Any]] | None = None
    if media_rails:
        descriptor = get_provider_registry().all_descriptors().get(provider_id)
        media_schemas = rail_model_schemas(
            model_ref,
            None if descriptor is None else descriptor.media_surfaces,
            media_rails,
            schema_inputs(
                learned,
                catalogue,
                operator=load_media_request_fields(),
                refreshed_at=refresh.get("last_refreshed_at"),
                live=live,
                litellm=litellm,
                models_dev_lookup=models_dev_entry_lookup(),
            ),
        )
    return model_knowledge_payload(
        entry,
        info,
        live=live,
        litellm=litellm,
        published_rows=services.requests.model_published_rows(
            provider_id, model_id, () if answer is None else answer.slugs
        ),
        vendor_row=_vendor_client_row(info, model_id),
        model_row=overrides.models.get(normalize_override_key(model_ref), {}),
        provider_row=overrides.providers.get(normalize_override_key(provider_id), {}),
        media_placements=placements,
        catalogue_as_of=_iso_or_none(refresh.get("last_refreshed_at")),
        # Declared data: every id the catalogue lists, as a ref and bare, is
        # a model id and never a secret, so the rows' scrubber leaves exactly
        # those values to read as themselves (7.97.0).
        catalogue_ids=frozenset(
            name
            for item in catalogue
            for name in (item.model_id, parse_model_name(item.model_id))
        ),
        media_request_schemas=media_schemas,
    )


@router.get("/admin/api/models/knowledge")
async def model_knowledge(
    request: Request,
    ref: str = "",
    services: ApiServices = Depends(get_services),
):
    """Everything known about one model, for its "Everything known" view (7.86.0).

    Every source's statement of every field beside the value the ladder used,
    and every source's own row, verbatim and scrubbed. Loaded on demand for one
    model, computed off the event loop, and never part of the Models page
    payload or its cache.
    """

    require_loopback_admin(request)
    model_ref = _knowledge_ref(ref)
    payload = await asyncio.to_thread(_model_knowledge, services, model_ref)
    if payload is None:
        raise HTTPException(
            status_code=404,
            detail=f"No model {model_ref} in the catalogue or the configured routes",
        )
    return payload


class LearnedFactForgetPayload(BaseModel):
    """What to forget: one row, one model, one provider, or everything."""

    model_config = ConfigDict(populate_by_name=True)

    provider_id: str = Field(default="", alias="providerId")
    model_id: str = Field(default="", alias="modelId")
    fact_kind: str = Field(default="", alias="factKind")
    #: 7.98.0: one row's subject within a kind (a media request field's
    #: ``"<operation>:<field>"``). Empty = every row of the kind, as before.
    detail: str = Field(default="", alias="detail")


class CapabilityProbePayload(BaseModel):
    """Which models one press of *Probe capabilities* should cover."""

    model_config = ConfigDict(populate_by_name=True)

    models: list[str] = Field(default_factory=list)


@router.post("/admin/api/model-admin/learned/forget")
async def forget_learned_facts(
    payload: LearnedFactForgetPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Forget learned facts at one of three granularities.

    Row, provider, or everything -- decided by how much of the payload is
    filled in, because they are the same operation at three scopes rather than
    three operations. An empty ``provider_id`` means all of it, which is the
    button that sits beside *Clear image descriptions*: an operator wants a
    fact gone because the deployment changed, and that is a first-class reason
    independent of staleness. The store logs one INFO line naming what went.
    """

    require_loopback_admin(request)
    detail = payload.detail.strip()
    if detail:
        # Only a press that named one row's subject passes it on, so every
        # caller from before 7.98.0 reaches the port exactly as it did.
        forgotten = services.admin.forget_learned_facts(
            payload.provider_id.strip(),
            payload.model_id.strip(),
            payload.fact_kind.strip(),
            detail,
        )
    else:
        forgotten = services.admin.forget_learned_facts(
            payload.provider_id.strip(),
            payload.model_id.strip(),
            payload.fact_kind.strip(),
        )
    answer: dict[str, Any] = {
        "forgotten": forgotten,
        "provider_id": payload.provider_id,
        "model_id": payload.model_id,
        "fact_kind": payload.fact_kind,
    }
    if detail:
        answer["detail"] = detail
    return answer


@router.post("/admin/api/providers/{provider_id}/probe")
async def probe_provider_capabilities(
    provider_id: str,
    payload: CapabilityProbePayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Measure what this host actually does, on up to 25 of its models.

    Bounded and deliberate: never on the request path, never on a timer, and
    the button states the request count before it runs.
    """

    require_loopback_admin(request)
    return await services.admin.probe_provider_capabilities(
        provider_id, tuple(payload.models)
    )


@router.post("/admin/api/model-admin/visibility/preview")
async def preview_model_visibility(
    payload: ModelVisibilityPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Show what a pattern set would hide, without saving it.

    Nothing is persisted here on purpose: the point of the preview is to answer
    "how many models does `*:free` take away" *before* the answer becomes the
    running configuration.
    """

    require_loopback_admin(request)
    settings = services.requests.current_settings()
    visibility = ModelVisibility.from_raw(payload.allow, payload.deny)
    configured = configured_chat_model_refs(settings)
    known = {info.model_id for info in services.requests.cached_prefixed_model_infos()}
    known.update(ref.model_ref for ref in configured)
    return visibility_payload(visibility, sorted(known, key=str.casefold), configured)


@router.post("/admin/api/model-admin/visibility")
async def save_model_visibility(
    payload: ModelVisibilityPayload,
    request: Request,
    background_tasks: BackgroundTasks,
    services: ApiServices = Depends(get_services),
):
    """Persist the two pattern lists through the ordinary settings path."""

    require_loopback_admin(request)
    return await _apply_visibility(
        services,
        background_tasks,
        ModelVisibility.from_raw(payload.allow, payload.deny),
    )


@router.post("/admin/api/model-admin/visibility/toggle")
async def toggle_model_visibility(
    payload: ModelVisibilityTogglePayload,
    request: Request,
    background_tasks: BackgroundTasks,
    services: ApiServices = Depends(get_services),
):
    """Tick one model on or off by writing an exact-match pattern."""

    require_loopback_admin(request)
    built: dict[str, ModelVisibility] = {}

    def build(settings: Settings) -> ModelVisibility:
        return apply_visibility_toggle(
            settings_model_visibility(settings),
            payload.model_ref,
            visible=payload.visible,
        )

    result = await _apply_visibility_with(services, background_tasks, build, built)
    result["model_ref"] = payload.model_ref
    if result.get("errors"):
        # A write that failed validation never reached the file, so claiming it
        # was honored -- which this route used to do unconditionally -- told the
        # user the opposite of what happened.
        return result
    # What the toggle actually achieved, which a user-written glob can still
    # overrule in either direction.
    updated = built["visibility"]
    result["visible"] = updated.is_visible(payload.model_ref)
    result["honored"] = result["visible"] == payload.visible
    # Which pattern, not just "a pattern": with 994 of them in the list, the
    # generic sentence this route used to justify was not actionable.
    result["hidden_by"] = hiding_pattern(updated, payload.model_ref)
    if not result["honored"]:
        result["blocked_by"] = result["hidden_by"]
    return result


@router.post("/admin/api/config/route-pause")
async def set_route_pause(
    payload: RoutePausePayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Switch one model on one route off, or back on, immediately.

    Written through ``apply_admin_config_with`` rather than by reading the
    list here and POSTing a replacement: two pause clicks landing together
    would each derive their new list from a base read before the other
    committed, and the second would silently drop the first. The read and the
    write are one critical section, exactly as a visibility edit is.

    Exactly one key is written. The commit renders the whole managed file from
    the values on disk plus this update, so an unsaved drag elsewhere on the
    page is neither saved nor lost by a pause click.
    """

    require_loopback_admin(request)
    paused_key = PAUSE_KEY_FOR_ROUTE.get(payload.model_key)
    if paused_key is None:
        raise HTTPException(status_code=400, detail=f"Not a route: {payload.model_key}")
    model_ref = payload.model_ref.strip()
    if not model_ref:
        raise HTTPException(status_code=400, detail="A pause needs a model ref.")

    field = FIELD_BY_KEY[paused_key]
    attr = field.settings_attr
    assert attr is not None
    written: dict[str, str] = {}

    def build(settings: Settings) -> dict[str, str]:
        current = list(parse_model_ref_list(getattr(settings, attr) or ""))
        if payload.paused:
            if model_ref not in current:
                current.append(model_ref)
        else:
            current = [entry for entry in current if entry != model_ref]
        written[paused_key] = format_model_ref_list(tuple(current))
        return dict(written)

    result = await services.admin.apply_admin_config_with(build)
    result["model_key"] = payload.model_key
    result["model_ref"] = model_ref
    result["paused_key"] = paused_key
    if result.get("errors"):
        # Nothing reached the file, so saying the model is paused would be the
        # opposite of what happened.
        return result
    result["paused"] = payload.paused
    result["paused_value"] = written.get(paused_key, "")
    return result


@router.post("/admin/api/model-admin/visibility/bulk")
async def bulk_model_visibility(
    payload: ModelVisibilityBulkPayload,
    request: Request,
    background_tasks: BackgroundTasks,
    services: ApiServices = Depends(get_services),
):
    """Hide, show or invert many models in one settings commit.

    One request and one commit rather than N: the per-model route re-reads the
    whole catalogue after every tick, so hiding a 317-model provider from the
    client cost 634 requests and about a gigabyte of JSON -- and, because each
    toggle derived its replacement pattern list from a base it read before the
    others committed, it was lossy as well as slow.
    """

    require_loopback_admin(request)
    if payload.scope not in {"provider", "selection"}:
        raise HTTPException(status_code=400, detail=f"Unknown scope: {payload.scope}")
    if payload.action not in {"hide", "show", "invert"}:
        raise HTTPException(status_code=400, detail=f"Unknown action: {payload.action}")
    if payload.scope == "provider" and not payload.provider_id:
        raise HTTPException(
            status_code=400, detail="A provider scope needs a provider_id."
        )
    if payload.scope == "selection" and not payload.model_refs:
        raise HTTPException(
            status_code=400, detail="A selection scope needs at least one model_ref."
        )
    if len(payload.model_refs) > MODEL_VISIBILITY_BULK_LIMIT:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{len(payload.model_refs)} refs exceeds "
                f"MODEL_VISIBILITY_BULK_LIMIT ({MODEL_VISIBILITY_BULK_LIMIT})."
            ),
        )

    whole_provider = payload.scope == "provider" and not payload.model_refs
    known = _known_model_providers(services)
    if whole_provider:
        refs = [
            ref
            for ref, provider_id in known.items()
            if provider_id == payload.provider_id
        ]
    else:
        refs = [ref for ref in payload.model_refs if ref in known]

    outcome_box: dict[str, Any] = {}
    previous_box: dict[str, list[str]] = {}

    def build(settings: Settings) -> ModelVisibility:
        base = settings_model_visibility(settings)
        previous_box["allow"] = list(base.allow)
        previous_box["deny"] = list(base.deny)
        outcome = apply_visibility_bulk(
            base,
            action=payload.action,
            refs=refs,
            provider_id=payload.provider_id,
            whole_provider=whole_provider,
        )
        outcome_box["outcome"] = outcome
        return outcome.visibility

    built: dict[str, ModelVisibility] = {}
    result = await _apply_visibility_with(services, background_tasks, build, built)
    result["action"] = payload.action
    result["scope"] = payload.scope
    result["provider_id"] = payload.provider_id
    if result.get("errors"):
        # Nothing landed, so there is nothing to report per ref and nothing to
        # undo. Saying otherwise is the bug this route was written not to have.
        return result
    outcome = outcome_box["outcome"]
    rows = bulk_result_rows(outcome.visibility, outcome.wanted)
    result["results"] = rows
    result["previous"] = previous_box
    result["removed_patterns"] = list(outcome.removed_patterns)
    result["wrote_glob"] = outcome.wrote_glob
    result["changed"] = [row["model_ref"] for row in rows if row["honored"]]
    result["honored_count"] = sum(1 for row in rows if row["honored"])
    result["unhonored_count"] = sum(1 for row in rows if not row["honored"])
    return result


@router.post("/admin/api/model-admin/visibility/migrate-globs")
async def migrate_model_visibility_globs(
    payload: ModelGlobMigrationPayload,
    request: Request,
    background_tasks: BackgroundTasks,
    services: ApiServices = Depends(get_services),
):
    """Preview, or apply, the fold of exact deny patterns into provider globs.

    Offered rather than applied: an install can reach a thousand exact patterns
    without ever having asked for one, but rewriting somebody's configuration
    on their behalf is not a thing a page does quietly. The preview proves the
    two states hide exactly the same models, and the write is undoable.
    """

    require_loopback_admin(request)
    provider_models: dict[str, list[str]] = {}
    for model_ref, provider_id in _known_model_providers(services).items():
        provider_models.setdefault(provider_id, []).append(model_ref)
    settings = services.requests.current_settings()
    base = settings_model_visibility(settings)
    if not payload.apply:
        return _glob_migration_payload(
            base, migrate_exact_patterns_to_globs(base, provider_models), {}
        )

    previous_box: dict[str, list[str]] = {}

    def build(current: Settings) -> ModelVisibility:
        # Recomputed inside the lock rather than reusing the preview: the
        # preview read the patterns outside it, and a concurrent write would
        # otherwise be lost to a fold derived from a base that predates it.
        locked = settings_model_visibility(current)
        previous_box["allow"] = list(locked.allow)
        previous_box["deny"] = list(locked.deny)
        return migrate_exact_patterns_to_globs(locked, provider_models).visibility

    built: dict[str, ModelVisibility] = {}
    result = await _apply_visibility_with(services, background_tasks, build, built)
    if result.get("errors"):
        return result
    committed = ModelVisibility(
        allow=tuple(previous_box["allow"]), deny=tuple(previous_box["deny"])
    )
    result.update(
        _glob_migration_payload(
            committed,
            migrate_exact_patterns_to_globs(committed, provider_models),
            previous_box,
        )
    )
    result["applied"] = True
    return result


def _glob_migration_payload(
    base: ModelVisibility,
    migration: GlobMigration,
    previous: Mapping[str, list[str]],
) -> dict[str, Any]:
    """The same numbers for the preview and for the write that follows it."""

    after = migration.visibility
    return {
        "providers": list(migration.providers),
        "removed_patterns": list(migration.removed_patterns),
        "added_patterns": list(migration.added_patterns),
        "hidden_before": migration.hidden_before,
        "hidden_after": migration.hidden_after,
        "identical": migration.identical,
        "pattern_count_before": len(base.allow) + len(base.deny),
        "pattern_count_after": len(after.allow) + len(after.deny),
        "previous": dict(previous),
        "applied": False,
    }


async def _apply_visibility_with(
    services: ApiServices,
    background_tasks: BackgroundTasks,
    build: Callable[[Settings], ModelVisibility],
    built: dict[str, ModelVisibility],
) -> dict[str, Any]:
    """Compute a visibility edit and write it inside one config lock.

    The read and the write have to be the same critical section: two callers
    that each read the pattern lists and then write a full replacement pair
    derived from what they read will lose one of the two edits, and a bulk
    action loses three hundred patterns rather than one.
    """

    def updates(settings: Settings) -> dict[str, str]:
        visibility = build(settings)
        built["visibility"] = visibility
        return {
            "MODEL_VISIBILITY_ALLOW": render_patterns(visibility.allow),
            "MODEL_VISIBILITY_DENY": render_patterns(visibility.deny),
        }

    result = await services.admin.apply_admin_config_with(updates)
    visibility = built.get("visibility")
    if visibility is None:
        # The runtime refused before it ever asked for the new values, so
        # there is no edit to describe.
        return result
    return _finish_visibility(services, background_tasks, result, visibility)


def _finish_visibility(
    services: ApiServices,
    background_tasks: BackgroundTasks,
    result: dict[str, Any],
    visibility: ModelVisibility,
) -> dict[str, Any]:
    restart = result.get("restart")
    if isinstance(restart, dict) and restart.get("automatic"):
        background_tasks.add_task(services.admin.request_restart)
    result["visibility"] = {
        "allow": list(visibility.allow),
        "deny": list(visibility.deny),
    }
    return result


async def _apply_visibility(
    services: ApiServices,
    background_tasks: BackgroundTasks,
    visibility: ModelVisibility,
) -> dict[str, Any]:
    """Write both pattern lists through ``apply_admin_config``.

    Deliberately not a direct write to the env file: these are two ordinary
    settings fields, and going around the manifest would skip validation, the
    locked-source check and the restart bookkeeping every other field gets.
    """

    result = await services.admin.apply_admin_config(
        {
            "MODEL_VISIBILITY_ALLOW": render_patterns(visibility.allow),
            "MODEL_VISIBILITY_DENY": render_patterns(visibility.deny),
        }
    )
    restart = result.get("restart")
    if isinstance(restart, dict) and restart.get("automatic"):
        background_tasks.add_task(services.admin.request_restart)
    result["visibility"] = {
        "allow": list(visibility.allow),
        "deny": list(visibility.deny),
    }
    return result


@router.post("/admin/api/model-admin/overrides")
async def save_model_override_row(
    payload: ModelOverridePayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Rewrite one provider or model override row and save the file."""

    require_loopback_admin(request)
    if payload.scope not in (PROVIDER_SCOPE, MODEL_SCOPE):
        raise HTTPException(
            status_code=400,
            detail=f"scope must be '{PROVIDER_SCOPE}' or '{MODEL_SCOPE}'",
        )
    if not payload.key.strip():
        raise HTTPException(status_code=400, detail="key must not be empty")
    problem = override_update_problem(payload.scope, payload.updates)
    if problem is not None:
        raise HTTPException(status_code=422, detail=problem)
    updated = with_override_row(
        current_model_overrides(),
        scope=payload.scope,
        key=payload.key,
        updates=payload.updates,
    )
    await asyncio.to_thread(save_model_overrides, updated)
    return await asyncio.to_thread(_models_page_response, services)


@router.post("/admin/api/model-admin/surface")
async def save_model_surface_override(
    payload: ModelSurfacePayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Pin one model to one of the surfaces its host declares, or unpin it.

    A route of its own rather than a key in the parameter grid, because the
    validation is one the grid could not do: whether ``responses`` is a legal
    answer for this model depends on what its *provider* declares it serves --
    a profile's declaration for a shipped provider, the registry entry's for a
    hand-configured one. A surface outside that list is refused here rather
    than written and then quietly resolved to ``unservable``.
    """

    require_loopback_admin(request)
    key = payload.key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="key must not be empty")
    provider_id = key.split("/", 1)[0]
    surface = payload.surface.strip()
    if surface == INHERIT_SENTINEL:
        surface = ""
    if surface:
        offered = [item.value for item in speakable_surfaces(provider_id)]
        if surface not in offered:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{provider_id} does not declare the {surface!r} surface. "
                    f"It serves: {offered or ['chat_completions']}."
                ),
            )
    updated = with_surface_override_row(
        current_model_overrides(), key=key, surface=surface
    )
    await asyncio.to_thread(save_model_overrides, updated)
    return await asyncio.to_thread(_models_page_response, services)


def commit_preferred_surface(
    *, scope: str, key: str, surface: str
) -> tuple[str, str, str]:
    """Validate and atomically persist one provider/model preferred wire surface."""

    clean_scope = scope.strip().lower()
    if clean_scope not in (PROVIDER_SCOPE, MODEL_SCOPE):
        raise HTTPException(
            status_code=400,
            detail=f"scope must be '{PROVIDER_SCOPE}' or '{MODEL_SCOPE}'",
        )
    clean_key = key.strip()
    if not clean_key:
        raise HTTPException(status_code=400, detail="key must not be empty")
    provider_id = (
        clean_key if clean_scope == PROVIDER_SCOPE else clean_key.split("/", 1)[0]
    )
    clean_surface = surface.strip()
    if clean_surface == INHERIT_SENTINEL:
        clean_surface = ""
    if clean_surface:
        offered = [item.value for item in speakable_surfaces(provider_id)]
        if len(offered) < 2 or clean_surface not in offered:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"{provider_id} does not declare the {clean_surface!r} surface. "
                    f"It serves: {offered or ['chat_completions']}."
                ),
            )
    with _HARNESS_SURFACE_WRITE_LOCK:
        updated = with_preferred_surface_row(
            load_model_overrides(),
            scope=clean_scope,
            key=clean_key,
            surface=clean_surface,
        )
        save_model_overrides(updated)
    return clean_scope, clean_key, clean_surface


@router.post("/admin/api/model-admin/preferred-surface")
async def save_preferred_surface_override(
    payload: PreferredSurfacePayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Set or clear ``preferred_surface`` for one provider or model.

    Leads the surface ladder without collapsing it; refused with 422 if the
    surface is ``unservable`` or not among the host's >= 2 speakable doors.
    """

    require_loopback_admin(request)
    await asyncio.to_thread(
        commit_preferred_surface,
        scope=payload.scope,
        key=payload.key,
        surface=payload.surface,
    )
    return await asyncio.to_thread(_models_page_response, services)


_HARNESS_SURFACE_WRITE_LOCK = threading.Lock()


def commit_harness_surface(harness_id: str, provider_id: str, surface: str) -> None:
    """Persist one ``(harness, provider)`` surface preference atomically."""

    with _HARNESS_SURFACE_WRITE_LOCK:
        current = load_model_overrides()
        save_model_overrides(
            with_harness_surface_row(
                current,
                harness=harness_id,
                provider_id=provider_id,
                surface=surface or None,
            )
        )


def commit_harness_inbound_protocol(harness_id: str, protocol: str) -> None:
    """Persist one launchable agent's inbound MCC protocol preference atomically."""

    with _HARNESS_SURFACE_WRITE_LOCK:
        current = load_model_overrides()
        save_model_overrides(
            with_harness_protocol_row(
                current,
                harness=harness_id,
                protocol=protocol or None,
            )
        )


@router.get("/admin/api/models")
async def models(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """The pickers' model list, built on a worker (F-SW-7).

    ``_model_options`` resolves the kind ladder for every configured,
    discovered and media-rail ref -- pure Python over the catalogue, the kind
    lookups and the live catalogues -- and used to run inline on the event
    loop. Same output, same dict, on the worker that builds every other admin
    payload.
    """

    require_loopback_admin(request)
    return await asyncio.to_thread(_model_options, services)


@router.get("/admin/api/models/status")
async def models_status(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Return structured discovery and external catalogue freshness status."""
    require_loopback_admin(request)
    status = services.admin.discovery_status()
    payload: dict[str, Any] = {"discovery_status": status}
    catalogues = status.get("catalogues") if isinstance(status, Mapping) else None
    if isinstance(catalogues, Mapping):
        payload["sources"] = {
            "models_dev": dict(catalogues.get("models_dev") or {}),
            "litellm": dict(catalogues.get("litellm") or {}),
            "openrouter_live": dict(catalogues.get("openrouter") or {}),
        }
    return payload


# --------------------------------------------------------------------- desktop tray


def _desktop_state_response(state: DesktopState) -> dict[str, Any]:
    """Build the desktop payload, including what ``auto`` resolves to here.

    Blocking: ``resolve_auto_window`` probes the filesystem for a Chromium
    binary and measures 43 ms median / 75 ms max on a developer machine, and
    it does not get cheaper on repeat because ``shutil.which`` is the cost.
    Every caller therefore hands it to a thread -- running it inline on an
    ``async def`` handler stalls the whole event loop for that long.
    """

    resolved_provider, resolved_reason = resolve_auto_window()
    return {
        "tray_enabled": state.tray_enabled,
        "start_at_login": state.start_at_login,
        # What the OS actually carries, as opposed to what the file asks for.
        # ``None`` means the answer could not be read, which is not the same as
        # "no" and is the only case where the UI keeps showing the intent.
        "start_at_login_registered": start_at_login_registered(),
        "minimize_to_tray": state.minimize_to_tray,
        "close_to_tray": state.close_to_tray,
        "server_mode": state.server_mode,
        "window": state.window,
        "window_auto_provider": resolved_provider,
        "window_auto_reason": resolved_reason,
    }


@router.get("/admin/api/desktop")
async def get_desktop(request: Request):
    """Return the persisted desktop.json state."""
    require_loopback_admin(request)
    state = await asyncio.to_thread(load_desktop_state)
    return await asyncio.to_thread(_desktop_state_response, state)


@router.get("/admin/api/desktop/autostart-options")
async def desktop_autostart_options(request: Request):
    """Return the platform-applicable autostart targets for the settings page.

    The running server detects its own world with the same ``native_origin()``
    the Claude Code discovery page uses; the dashboard renders only the options
    that make sense for that platform.
    """
    require_loopback_admin(request)
    from my_claude_code.config.claude_discovery import native_origin

    origin = native_origin()
    default_target = "tray" if origin in {"windows", "macos"} else "server"
    return {
        "origin": origin,
        "default_target": default_target,
        "targets": [default_target],
    }


@router.post("/admin/api/desktop")
async def update_desktop(payload: DesktopUpdatePayload, request: Request):
    """Update the desktop deployment preferences.

    Until 7.6.5 only the JSON file was persisted here, on the reasoning that
    the server may be running headless: the next ``mcc-desktop``/tray launch
    reconciled the file with the OS. A user who launches the app binary
    directly never runs that code, so the setting said "Start at Login" and the
    Run key stayed empty -- indefinitely.

    This route is loopback-only (``require_loopback_admin``), so the browser
    that sent the toggle is on this machine and under this user, which is
    exactly whose per-user registration is at stake. It is reconciled here,
    off the loop, best-effort, and the response reports what the OS carries
    afterwards rather than what the file asked for.
    """
    require_loopback_admin(request)
    current = await asyncio.to_thread(load_desktop_state)

    if payload.server_mode is not None and payload.server_mode not in SERVER_MODES:
        raise HTTPException(status_code=422, detail="Invalid server mode")
    if payload.window is not None and payload.window not in WINDOW_PREFERENCES:
        raise HTTPException(status_code=400, detail="Invalid window preference")

    updates: dict[str, Any] = {}
    for name in (
        "tray_enabled",
        "start_at_login",
        "minimize_to_tray",
        "close_to_tray",
        "server_mode",
        "window",
    ):
        submitted = getattr(payload, name)
        if submitted is not None:
            updates[name] = submitted
    if not updates:
        return await asyncio.to_thread(_desktop_state_response, current)

    updated = DesktopState(
        tray_enabled=updates.get("tray_enabled", current.tray_enabled),
        start_at_login=updates.get("start_at_login", current.start_at_login),
        # One button, one answer. A payload naming either spelling sets both,
        # so the state file can never hold two different opinions about what
        # the window's close button does.
        minimize_to_tray=updates.get(
            "close_to_tray", updates.get("minimize_to_tray", current.close_to_tray)
        ),
        close_to_tray=updates.get(
            "close_to_tray", updates.get("minimize_to_tray", current.close_to_tray)
        ),
        server_mode=updates.get("server_mode", current.server_mode),
        window=updates.get("window", current.window),
        # window_open and the last-applied-window-size fields are lifecycle
        # state owned by the desktop tray, not user preferences -- they are
        # never part of the admin payload, but must still be carried forward
        # here or an unrelated dashboard save would silently reset them.
        window_open=current.window_open,
        last_applied_window_width=current.last_applied_window_width,
        last_applied_window_height=current.last_applied_window_height,
    )
    await asyncio.to_thread(save_desktop_state, updated)
    # Only when the OS disagrees with what the file now asks for. Comparing
    # against the *previous state* instead would miss the case this exists for
    # -- a file that has said `start_at_login: true` since the shipped default
    # while the machine carries no registration at all -- and comparing
    # nothing at all would rewrite the Run value on a window-preference click.
    # An unreadable registration (``None``) is treated as a disagreement, so
    # the attempt is still made and its result still reported.
    if await asyncio.to_thread(start_at_login_registered) != registration_wanted(
        updated
    ):
        await asyncio.to_thread(reconcile_start_at_login, updated)
    return await asyncio.to_thread(_desktop_state_response, updated)


# --------------------------------------------------------------------- rtk token optimizer


def _rtk_state_response(state: RtkState) -> dict[str, Any]:
    return {**state.as_dict(), "agents": state.as_dict()}


@router.get("/admin/api/rtk")
async def get_rtk(request: Request):
    """Return the persisted RTK desired state plus verified binary status."""
    require_loopback_admin(request)
    status = await asyncio.to_thread(rtk_status)
    state = await asyncio.to_thread(load_rtk_state)
    return {**status, **_rtk_state_response(state)}


@router.get("/admin/api/rtk/gain")
async def get_rtk_gain(request: Request):
    """Return RTK's own token-savings report, or why it is unavailable.

    Always 200: ``read_rtk_gain`` converts every failure mode into an
    ``available: false`` payload so the dashboard never breaks on a missing or
    misbehaving RTK install.
    """
    require_loopback_admin(request)
    return await asyncio.to_thread(read_rtk_gain)


@router.post("/admin/api/rtk")
async def update_rtk(payload: RtkUpdatePayload, request: Request):
    """Update the desired RTK integration and reconcile the machine.

    Unlike the desktop endpoint, this one *does* reconcile: RTK installs hooks
    into each coding agent's global config, so persisting the flag alone would
    leave the machine out of step with the dashboard.
    """
    require_loopback_admin(request)
    current = await asyncio.to_thread(load_rtk_state)

    updates = payload.submitted_agents()
    if not updates:
        return await asyncio.to_thread(rtk_status)

    updated = RtkState({**current.as_dict(), **updates})
    try:
        await asyncio.to_thread(save_rtk_state, updated)
        await asyncio.to_thread(apply_rtk_state, updated)
    except RtkError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return await asyncio.to_thread(rtk_status)


@router.get("/admin/api/websearch/credentials/{env_key}/keys")
async def list_websearch_credential_keys(
    env_key: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    descriptor = _websearch_descriptor_for_env(env_key)
    state = load_value_state()
    entry = state.get(env_key, {"value": "", "source": "default"})
    keys = parse_credential_keys(entry["value"])
    names = pool_names(websearch_pool_id(env_key))
    health, key_health = _websearch_key_health(
        services.requests.current_settings(), descriptor.provider_id, keys
    )
    return {
        "provider_id": descriptor.provider_id,
        "env_key": env_key,
        "locked": is_locked_source(entry["source"]),
        # Unchanged, to the byte: a dashboard from before 7.29.0 still renders.
        "keys": [
            {"index": index, "key_label": mask_credential_label(key)}
            for index, key in enumerate(keys)
        ],
        # The structured form, matching the provider-pool listing's ``rows``.
        "rows": [
            {
                "index": index,
                "id": credential_fingerprint(key),
                "masked": _mask_credential_key(key),
                "key_label": mask_credential_label(key),
                "name": names.get(credential_fingerprint(key), ""),
                "health": None,
            }
            for index, key in enumerate(keys)
        ],
        # The pool that serves today's route, in the shape and the state
        # spelling the page has always read (7.113.0: the chain's books are
        # projected into it; with no chain this is the snapshot it always was).
        "health": health,
        # 7.113.0, additive: which pool that is, and why each key is benched.
        "key_health": key_health,
    }


def _websearch_key_health(
    settings: Settings, provider_id: str, keys: tuple[str, ...]
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """``health`` and ``key_health`` for one provider, from the pool that serves.

    ``key_health.keys`` is None while that pool has never served (nothing
    measured), exactly as ``health`` is.
    """

    pool = serving_pool(settings, provider_id)
    health: dict[str, Any] | None = None
    facts: list[dict[str, Any]] | None = None
    if pool == POOL_CHAIN:
        books = cached_search_key_books(provider_id)
        if books is not None and books_match(books, keys):
            health, facts = books_health(books)
    else:
        health = cached_key_pool_snapshot(provider_id)
        facts = cached_key_pool_facts(provider_id)
    return health, {"pool": pool, "keys": facts}


@router.put("/admin/api/websearch/credentials/{env_key}/keys/order")
async def reorder_websearch_credential_keys(
    env_key: str,
    payload: _CredentialKeyOrderRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Rewrite one web search pool in a new order, and apply it immediately."""

    require_loopback_admin(request)
    descriptor = _websearch_descriptor_for_env(env_key)
    keys = _editable_websearch_keys(env_key)
    if not keys:
        raise HTTPException(status_code=404, detail="This credential has no keys")
    reordered = _reordered_pool(keys, payload.order)
    result = await services.admin.apply_admin_config({env_key: ",".join(reordered)})
    return result | {
        "provider_id": descriptor.provider_id,
        "keys": _masked_keys(env_key),
    }


@router.put("/admin/api/websearch/credentials/{env_key}/keys/{key_id}/name")
async def rename_websearch_credential_key(
    env_key: str,
    key_id: str,
    payload: _CredentialKeyNameRequest,
    request: Request,
):
    """Name one web search key. Store only, like its provider-pool twin."""

    require_loopback_admin(request)
    descriptor = _websearch_descriptor_for_env(env_key)
    entry = load_value_state().get(env_key, {"value": "", "source": "default"})
    keys = parse_credential_keys(entry["value"])
    if key_id not in _fingerprints(keys):
        raise HTTPException(status_code=404, detail="Unknown key for this credential")
    stored = set_name(websearch_pool_id(env_key), key_id, payload.name)
    return {
        "provider_id": descriptor.provider_id,
        "env_key": env_key,
        "id": key_id,
        "name": stored,
    }


@router.post("/admin/api/websearch/credentials/{env_key}/keys")
async def add_websearch_credential_key(
    env_key: str,
    payload: WebSearchKeyPayload,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    descriptor = _websearch_descriptor_for_env(env_key)
    key = payload.key.strip()
    if not key or "," in key:
        raise HTTPException(
            status_code=422,
            detail="API key must be non-empty and must not contain commas",
        )
    keys = _editable_websearch_keys(env_key)
    result = await services.admin.apply_admin_config({env_key: ",".join([*keys, key])})
    named = ""
    if payload.name.strip():
        named = set_name(
            websearch_pool_id(env_key), credential_fingerprint(key), payload.name
        )
    return result | {
        "provider_id": descriptor.provider_id,
        "keys": _masked_keys(env_key),
        "name": named,
    }


@router.delete("/admin/api/websearch/credentials/{env_key}/keys/{index}")
async def delete_websearch_credential_key(
    env_key: str,
    index: int,
    request: Request,
    key_id: str | None = Query(default=None, alias="id"),
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    descriptor = _websearch_descriptor_for_env(env_key)
    keys = _editable_websearch_keys(env_key)
    if index < 0 or index >= len(keys):
        raise HTTPException(status_code=404, detail="Web search key index out of range")
    if key_id is not None and credential_fingerprint(keys[index]) != key_id:
        raise HTTPException(
            status_code=409,
            detail="The key list changed - reopen the pool and try again.",
        )
    removed = keys[index]
    del keys[index]
    result = await services.admin.apply_admin_config({env_key: ",".join(keys)})
    forget_credentials(websearch_pool_id(env_key), [credential_fingerprint(removed)])
    return result | {
        "provider_id": descriptor.provider_id,
        "keys": _masked_keys(env_key),
    }


@router.post("/admin/api/websearch/credentials/{env_key}/keys/{index}/reset")
async def reset_websearch_credential_key(
    env_key: str,
    index: int,
    request: Request,
    key_id: str | None = Query(default=None, alias="id"),
    services: ApiServices = Depends(get_services),
):
    """Put one benched web search key back in service (7.113.0).

    Resets the key in the pool that serves today's route: with the search
    chain listing the provider, its books' ``CredentialRotationState.reset_key``
    -- the model pool's own reset; otherwise the provider's ``KeyPool`` through
    the same engine restore. Nothing is written to the settings file. A pool
    that has never served has nothing to reset and says so.
    """

    require_loopback_admin(request)
    descriptor = _websearch_descriptor_for_env(env_key)
    entry = load_value_state().get(env_key, {"value": "", "source": "default"})
    keys = parse_credential_keys(entry["value"])
    if index < 0 or index >= len(keys):
        raise HTTPException(status_code=404, detail="Web search key index out of range")
    if key_id is not None and credential_fingerprint(keys[index]) != key_id:
        raise HTTPException(
            status_code=409,
            detail="The key list changed - reopen the pool and try again.",
        )
    settings = services.requests.current_settings()
    pool = serving_pool(settings, descriptor.provider_id)
    restored: bool | None = None
    if pool == POOL_CHAIN:
        books = cached_search_key_books(descriptor.provider_id)
        if books is not None and books_match(books, keys):
            restored = await books.state.reset_key(index)
    else:
        restored = reset_cached_pool_key(descriptor.provider_id, index)
    health, key_health = _websearch_key_health(settings, descriptor.provider_id, keys)
    return {
        "provider_id": descriptor.provider_id,
        "env_key": env_key,
        "index": index,
        "pool": pool,
        # None: that pool has not served this key list yet, so no key in it
        # carries any health to reset.
        "reset": restored,
        "health": health,
        "key_health": key_health,
    }


@router.get("/admin/api/websearch/providers")
async def list_websearch_providers(
    request: Request,
    response: Response,
    services: ApiServices = Depends(get_services),
):
    """Return websearch catalog status, multi-account OAuth pool summary, and key health."""

    require_loopback_admin(request)
    response.headers["Cache-Control"] = "no-store"
    settings = services.requests.current_settings()
    state = load_value_state()
    providers_out: list[dict[str, Any]] = []
    for provider_id, descriptor in WEBSEARCH_CATALOG.items():
        if descriptor.auth_kind == "oauth" and provider_id == "chatgpt_oauth":
            summary = await asyncio.to_thread(
                _chatgpt_oauth_websearch_summary, settings
            )
            enabled = bool(settings.chatgpt_oauth_websearch_enabled)
            codex_models = await asyncio.to_thread(
                _chatgpt_oauth_websearch_model_suggestions
            )
            model_val = (
                str(
                    state.get("CHATGPT_OAUTH_WEBSEARCH_MODEL", {}).get("value", "")
                ).strip()
                or CHATGPT_OAUTH_WEBSEARCH_DEFAULT_MODEL
            )
            effort_val = (
                str(
                    state.get("CHATGPT_OAUTH_WEBSEARCH_REASONING_EFFORT", {}).get(
                        "value", ""
                    )
                ).strip()
                or CHATGPT_OAUTH_WEBSEARCH_DEFAULT_REASONING_EFFORT
            )
            providers_out.append(
                {
                    "provider_id": provider_id,
                    "display_name": descriptor.display_name,
                    "auth_kind": descriptor.auth_kind,
                    "auto_select": descriptor.auto_select,
                    "supports_domains": descriptor.supports_domains,
                    "enabled": enabled,
                    "configured": bool(enabled and summary["ready"]),
                    "credential_env": None,
                    "credential_source": summary["credential_source"],
                    "account_count": summary["account_count"],
                    "accounts_summary": summary["accounts_summary"],
                    "health": summary["health"],
                    "key_health": summary["key_health"],
                    "model": model_val,
                    "reasoning_effort": effort_val,
                    "codex_models": codex_models,
                }
            )
            continue

        if descriptor.credential_env is not None:
            raw_keys = str(state.get(descriptor.credential_env, {}).get("value", ""))
            keys = parse_credential_keys(raw_keys)
            configured = bool(keys)
            if not configured and provider_id == "deepseek":
                use_inf = str(
                    state.get("DEEPSEEK_SEARCH_USE_INFERENCE_KEY", {}).get("value", "")
                ).strip().lower() in {"1", "true", "yes", "on"}
                if use_inf:
                    keys = parse_credential_keys(
                        str(state.get("DEEPSEEK_API_KEY", {}).get("value", ""))
                    )
                    configured = bool(keys)
        elif descriptor.base_url_attr is not None:
            raw_url = str(state.get("SEARXNG_BASE_URL", {}).get("value", "")).strip()
            keys = ()
            configured = bool(raw_url)
        else:
            keys = ()
            configured = True
        health, key_health = _websearch_key_health(settings, provider_id, keys)
        providers_out.append(
            {
                "provider_id": provider_id,
                "display_name": descriptor.display_name,
                "auth_kind": descriptor.auth_kind,
                "auto_select": descriptor.auto_select,
                "supports_domains": descriptor.supports_domains,
                "enabled": True,
                "configured": configured,
                "credential_env": descriptor.credential_env,
                "credential_count": len(keys),
                "health": health,
                "key_health": key_health,
            }
        )
    return {"providers": providers_out}


@router.post("/admin/api/websearch/providers/{provider_id}/test")
async def test_websearch_provider(
    provider_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    if provider_id not in WEBSEARCH_CATALOG:
        raise HTTPException(status_code=404, detail="Unknown web search provider")
    settings = services.requests.current_settings()
    started = time.perf_counter()
    try:
        provider = await runtime_provider(settings, provider_id)
        # The same key rules as a search (7.112.1): a failed test must not
        # bench a key that a real search would have left alone.
        with websearch_telemetry_context(door="admin_test", tool_kind="web_search"):
            response = await search_with_logging(
                provider,
                "web search",
                max_results=3,
                key_charge=no_chain_key_charge,
                bypass_cache=True,
            )
    except WebSearchError as error:
        return {
            "provider_id": provider_id,
            "ok": False,
            "latency_ms": _elapsed_millis(started),
            "error": _websearch_error_payload(error),
        }
    return {
        "provider_id": provider_id,
        "ok": True,
        "latency_ms": _elapsed_millis(started),
        "result_count": len(response.results),
        "titles": [item.title for item in response.results[:3]],
    }


def _websearch_descriptor_for_env(env_key: str) -> WebSearchDescriptor:
    for descriptor in WEBSEARCH_CATALOG.values():
        if descriptor.credential_env == env_key:
            return descriptor
    raise HTTPException(status_code=404, detail="Unknown web search credential")


def _editable_websearch_keys(env_key: str) -> list[str]:
    """Current parsed keys, refusing mutation when an external source owns the value.

    Only the routes that write the pool call this, so the read is strict: a
    busy settings file refuses the edit instead of reading as no keys (7.69.7).
    """

    entry = load_value_state(strict=True).get(
        env_key, {"value": "", "source": "default"}
    )
    if is_locked_source(entry["source"]):
        raise HTTPException(
            status_code=409,
            detail=f"{env_key} comes from a locked source ({entry['source']})",
        )
    return list(parse_credential_keys(entry["value"]))


def _masked_keys(env_key: str) -> list[dict[str, Any]]:
    entry = load_value_state().get(env_key, {"value": "", "source": "default"})
    return [
        {"index": index, "key_label": mask_credential_label(key)}
        for index, key in enumerate(parse_credential_keys(entry["value"]))
    ]


def _websearch_error_payload(error: WebSearchError) -> dict[str, Any]:
    return {
        "kind": error.kind,
        "message": error.message,
        "status_code": error.status_code,
    }


def _elapsed_millis(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


@router.post("/admin/api/models/refresh")
async def refresh_models(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    require_loopback_admin(request)
    # R23: an explicit Refresh models must not be answered from the
    # observed-served-models memo a background listing built earlier -- drop
    # it (with its epoch) before the provider listing runs. The route itself
    # is the operator's action; background listings keep the 60 s TTL.
    reset_observed_served_models_cache()
    result = await services.admin.refresh_models()
    return await asyncio.to_thread(_model_options, services, refresh_result=result)


def _model_options(
    services: ApiServices,
    *,
    refresh_result: ProviderModelRefreshResult | None = None,
) -> dict[str, Any]:
    settings = services.requests.current_settings()
    # Configured refs are never filtered here, unlike in `/v1/models`. A picker
    # has to be able to render the value that is actually saved; dropping a
    # hidden-but-configured ref would leave the select showing nothing while
    # the route it names keeps serving traffic. Hiding is for the hundreds of
    # models nobody chose.
    configured = {ref.model_ref for ref in configured_chat_model_refs(settings)}
    visibility = settings_model_visibility(settings)
    infos = tuple(
        info
        for info in services.requests.cached_prefixed_model_infos()
        if visibility.is_visible(info.model_id)
    )
    discovered = {info.model_id for info in infos}
    failed_provider_ids = (
        refresh_result.failed_provider_ids if refresh_result is not None else ()
    )
    # What kind each model is stated to be (7.78.2), so every picker offers
    # only its own: a chat rail chat models, the Image rail image models, and
    # so on. A ref with no entry here is of unknown kind and is offered where
    # it always was -- a chat picker lists it, a media picker under its own
    # "kind not known" group. Saved media-rail refs are included so a picker
    # can say what the value it is holding is.
    placements = media_rail_placements(settings)
    modalities = services.requests.model_modalities_lookup()
    kind_words = services.requests.model_kind_words_lookup()
    type_lookup_fn = getattr(services.requests, "models_dev_type_lookup", None)
    models_dev_type = None if type_lookup_fn is None else type_lookup_fn()
    # OpenRouter's live list, the same rung every other kind consumer reads,
    # and LiteLLM's map while LiteLLM pricing is on (7.85.0).
    live = services.requests.openrouter_live_catalogue()
    litellm = services.requests.litellm_model_catalogue()
    kinds: dict[str, list[str]] = {}
    for ref in sorted(configured | discovered | set(placements), key=str.casefold):
        kind = resolve_model_kind(
            ref,
            modalities=modalities,
            placements=placements,
            kind_words=kind_words,
            live=live,
            litellm=litellm,
            models_dev_type=models_dev_type,
        )
        if kind.kinds is not None:
            kinds[ref] = [name for name in MODEL_KINDS if name in kind.kinds]
    # Only models the provider *says* reject images. An unreported capability
    # is not a refusal, so it stays out of this list -- the routing page uses
    # it to say "this tier needs the vision adapter", which would be a lie for
    # a model that simply publishes no modality metadata.
    return {
        "models": sorted(configured | discovered, key=str.casefold),
        "failed_providers": list(failed_provider_ids),
        "blind_models": sorted(
            (info.model_id for info in infos if info.supports_vision is False),
            key=str.casefold,
        ),
        "kinds": kinds,
        "kind_labels": dict(KIND_LABELS),
    }


def _filtered_values(values: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in values.items() if key in FIELD_BY_KEY}


def _local_provider_url(provider_id: str, values: dict[str, str]) -> str:
    if provider_id == "lmstudio":
        return values.get("LM_STUDIO_BASE_URL", "")
    if provider_id == "llamacpp":
        return values.get("LLAMACPP_BASE_URL", "")
    if provider_id == "ollama":
        return values.get("OLLAMA_BASE_URL", "")
    return ""


async def _check_local_provider(
    client: httpx.AsyncClient, provider_id: str, base_url: str, path: str
) -> dict[str, Any]:
    clean_url = base_url.strip().rstrip("/")
    if not clean_url:
        return {
            "provider_id": provider_id,
            "status": "missing_url",
            "label": "Missing URL",
            "base_url": base_url,
        }

    url = f"{clean_url}{path}"
    try:
        response = await client.get(url)
        ok = 200 <= response.status_code < 300
        return {
            "provider_id": provider_id,
            "status": "reachable" if ok else "offline",
            "label": "Reachable" if ok else "Offline",
            "base_url": base_url,
            "status_code": response.status_code,
        }
    except Exception as exc:
        return {
            "provider_id": provider_id,
            "status": "offline",
            "label": "Offline",
            "base_url": base_url,
            "error_type": type(exc).__name__,
        }


class _ChatGPTOAuthInitiateResponse(BaseModel):
    device_auth_id: str
    user_code: str
    verification_url: str


class _ChatGPTOAuthBrowserInitiateResponse(BaseModel):
    authorize_url: str
    expires_in: str


@router.post("/admin/api/chatgpt-oauth/browser/initiate")
async def chatgpt_oauth_browser_initiate(
    request: Request,
    same_host_confirmed: bool = False,
):
    """Start a browser-based ChatGPT OAuth login (PKCE + local callback)."""
    require_loopback_admin(request)
    try:
        payload = await asyncio.to_thread(
            start_browser_login,
            allow_remote=same_host_confirmed,
        )
    except ChatGPTOAuthBrowserUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _ChatGPTOAuthBrowserInitiateResponse(**payload)


async def _after_oauth_mutation(
    services: ApiServices,
    provider_id: str,
    account_id: str = "",
    *,
    connected: bool | None = None,
    sync_provider: bool = True,
    refresh_models: bool = True,
) -> None:
    """Invalidate stale usage state and sync runtime discovery after OAuth edits."""
    READINGS.invalidate(provider_id, account_id)
    USAGE_OBSERVER.invalidate(provider_id, account_id)
    if not sync_provider:
        return
    sync_fn = getattr(services.admin, "sync_connected_provider", None)
    if sync_fn is None:
        return
    with suppress(ApplicationUnavailableError):
        await sync_fn(provider_id, connected=connected, refresh=refresh_models)


def _oauth_store_http_error(
    exc: CredentialStoreBusy | CredentialStoreWriteError,
) -> HTTPException:
    """Map credential-store contention/failure onto the API contract (R18).

    Contention is 409 Conflict (another sign-in or refresh holds the store
    lock / it was compromised); a retryable write failure is 503 Service
    Unavailable; a permanent failure keeps the 500 an unexpected write error
    has always produced. The mutation was NOT persisted, and the message says
    so -- the caller must never treat any of these as success.
    """

    if isinstance(exc, CredentialStoreBusy):
        return HTTPException(
            status_code=409, detail=str(exc) or CREDENTIAL_STORE_BUSY_MESSAGE
        )
    if exc.retryable:
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=500, detail=str(exc))


def _explicit_outcome(result: Any) -> PersistOutcome[Any]:
    """The typed outcome an explicit credential-store mutation must return.

    Raises the honest HTTP error for a contention or a write failure and
    returns the outcome for a persisted mutation or a valid no-op, so the
    caller can only reach its success path when the store really changed.
    """

    if not isinstance(result, PersistOutcome):
        raise HTTPException(
            status_code=500, detail="Unexpected credential store result."
        )
    if result.status is PersistStatus.CONTENTION:
        raise HTTPException(
            status_code=409,
            detail=result.detail or CREDENTIAL_STORE_BUSY_MESSAGE,
        )
    if result.status is PersistStatus.RETRYABLE:
        raise HTTPException(
            status_code=503,
            detail=result.detail
            or "The credential store could not be written — please try again.",
        )
    if result.status is PersistStatus.PERMANENT:
        raise HTTPException(
            status_code=500,
            detail=result.detail or "The credential store could not be written.",
        )
    return result


@router.post("/admin/api/chatgpt-oauth/browser/status")
async def chatgpt_oauth_browser_status(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Poll the status of the in-flight browser OAuth login."""
    require_loopback_admin(request)
    result = await asyncio.to_thread(browser_login_status)
    if isinstance(result, Mapping) and result.get("status") == "complete":
        await _after_oauth_mutation(
            services,
            "chatgpt_oauth",
            str(result.get("account_id") or ""),
            connected=True,
        )
    return result


class _ChatGPTOAuthExchangeRequest(BaseModel):
    device_auth_id: str
    user_code: str


class _ChatGPTOAuthExchangeResponse(BaseModel):
    status: str
    credential_reference: str = ""
    account_id: str = ""
    message: str = ""


@router.post("/admin/api/chatgpt-oauth/initiate")
async def chatgpt_oauth_initiate(request: Request):
    """Start a ChatGPT/Codex OAuth device-auth flow from the admin UI."""
    require_loopback_admin(request)
    try:
        device_auth_id, user_code, _interval_ms = await asyncio.to_thread(
            _initiate_device_auth
        )
    except ChatGPTOAuthLoginFlowError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _ChatGPTOAuthInitiateResponse(
        device_auth_id=device_auth_id,
        user_code=user_code,
        verification_url=CHATGPT_OAUTH_DEVICE_VERIFICATION_URL,
    )


@router.post("/admin/api/chatgpt-oauth/exchange")
async def chatgpt_oauth_exchange(
    payload: _ChatGPTOAuthExchangeRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Poll for ChatGPT/Codex OAuth completion and return tokens."""
    require_loopback_admin(request)
    try:
        tokens = await asyncio.to_thread(
            exchange_device_auth_for_tokens,
            payload.device_auth_id,
            payload.user_code,
            timeout_seconds=8.0,
        )
    except ChatGPTOAuthLoginFlowError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (CredentialStoreBusy, CredentialStoreWriteError) as exc:
        # R18: the credential was not persisted; nothing below may report it
        # as saved and the account caches are not told it is connected.
        raise _oauth_store_http_error(exc) from exc

    if tokens is None:
        return _ChatGPTOAuthExchangeResponse(
            status="pending",
            message="Waiting for authorization. Open the verification URL and enter the code.",
        )
    account_id = str(tokens.get("account_id", "") or "")
    await _after_oauth_mutation(services, "chatgpt_oauth", account_id, connected=True)
    return _ChatGPTOAuthExchangeResponse(
        status="complete",
        credential_reference=CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        account_id=account_id,
        message="Login successful. Credentials saved to MCC's private store.",
    )


class _ChatGPTOAuthImportCodexResponse(BaseModel):
    status: str
    credential_reference: str = ""
    account_id: str = ""
    message: str = ""


@router.post("/admin/api/chatgpt-oauth/import-codex")
async def chatgpt_oauth_import_codex(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Import ChatGPT/Codex OAuth tokens from an existing Codex CLI install."""
    require_loopback_admin(request)
    try:
        credentials = await asyncio.to_thread(import_codex_cli_tokens)
    except ChatGPTOAuthError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (CredentialStoreBusy, CredentialStoreWriteError) as exc:
        # R18: the import did not persist; say busy/failed, never "Imported".
        raise _oauth_store_http_error(exc) from exc

    await _after_oauth_mutation(
        services,
        "chatgpt_oauth",
        str(credentials.account_id or ""),
        connected=True,
    )
    return _ChatGPTOAuthImportCodexResponse(
        status="complete",
        credential_reference=CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        account_id=credentials.account_id,
        message=(
            "Imported Codex's credential as a shared account. MCC follows "
            "Codex's own auth.json and renews it only once it has expired."
        ),
    )


# The literal the card prints wherever a rate-limit window has no observed
# value. "You hit your 5-hour limit" is a claim MCC may only repeat from a
# header Anthropic actually sent; where no response has carried one, the honest
# answer is that nobody has measured, and it is spelled the same way every time
# so nothing downstream has to guess whether a blank meant zero.
NOT_YET_OBSERVED = "not yet observed"


class _AnthropicOAuthSourceInfo(BaseModel):
    available: bool
    masked_token: str = ""
    expires_at: int | None = None
    subscription_type: str | None = None
    # Parsed away by every release before 6.36.0, and both are exactly what
    # the card needs: one says whether a refresh can still save this
    # credential, the other names the plan's rate-limit tier.
    refresh_token_expires_at: int | None = None
    rate_limit_tier: str | None = None
    scopes: list[str] = []
    has_inference_scope: bool = False
    source: str = ""
    #: 7.69.1. ``shared`` -- Claude Code's file is the truth and MCC only
    #: steps in once the token has expired -- or ``native`` -- MCC signed it
    #: in and owns it. Empty when there is no credential.
    mode: str = ""
    #: Why MCC may not renew a shared credential itself (``write-back-off``,
    #: ``macos``, ``not-writable``, ``no-file``); empty when it may.
    read_only_reason: str = ""
    #: The last ownership decision's stable code and when it was made.
    last_decision: str = ""
    last_decision_at: float | None = None
    #: A token MCC rotated whose write-back has not landed yet (amber).
    pending_write_back: bool = False


class _AnthropicOAuthWindows(BaseModel):
    """Anthropic's unified rate-limit headers, as last received.

    Every field is either a string Anthropic sent or :data:`NOT_YET_OBSERVED`.
    Nothing here is computed from a clock.
    """

    observed: bool = False
    observed_at: float | None = None
    status: str = NOT_YET_OBSERVED
    reset: str = NOT_YET_OBSERVED
    five_hour_utilization: str = NOT_YET_OBSERVED
    five_hour_reset: str = NOT_YET_OBSERVED
    weekly_utilization: str = NOT_YET_OBSERVED
    weekly_reset: str = NOT_YET_OBSERVED
    overage_status: str = NOT_YET_OBSERVED
    overage_reset: str = NOT_YET_OBSERVED
    usage_limit: str = NOT_YET_OBSERVED


class _AnthropicOAuthAccountInfo(_AnthropicOAuthSourceInfo):
    """One stored account's row on the card.

    Everything the single-account card showed, plus the four things that only
    mean something once there are two: which account this is, what the
    operator calls it, which file it came from, and whether a refresh of it is
    written back there. The **windows are this account's own**, because a
    5-hour utilisation belongs to the subscription that observed it.
    """

    account_id: str = ""
    name: str = ""
    origin: str = ""
    origin_path: str = ""
    write_back: bool = False
    write_back_effective: bool = False
    ordinal: int = 1
    windows: _AnthropicOAuthWindows = _AnthropicOAuthWindows()


class _AnthropicOAuthSourcesResponse(BaseModel):
    claude_code: _AnthropicOAuthSourceInfo
    #: Deprecated alias for ``accounts[0]``, kept for one release so an older
    #: cached dashboard bundle does not render a blank card against a newer
    #: server. ``admin.js`` reads ``accounts``.
    mcc: _AnthropicOAuthSourceInfo
    accounts: list[_AnthropicOAuthAccountInfo] = []
    windows: _AnthropicOAuthWindows = _AnthropicOAuthWindows()


def _anthropic_oauth_source_info(
    tokens: OAuthTokens | None,
) -> _AnthropicOAuthSourceInfo:
    if tokens is None:
        return _AnthropicOAuthSourceInfo(available=False)
    return _AnthropicOAuthSourceInfo(
        available=True,
        masked_token=mask_credential_label(tokens.access_token),
        expires_at=tokens.expires_at,
        subscription_type=tokens.subscription_type,
        refresh_token_expires_at=tokens.refresh_token_expires_at,
        rate_limit_tier=tokens.rate_limit_tier,
        scopes=list(tokens.scopes),
        # Offset 183645139 of Claude Code 2.1.258: this is the scope its own
        # gate reads before it will send an inference request at all.
        has_inference_scope=ANTHROPIC_INFERENCE_SCOPE in tokens.scopes,
        source=tokens.source,
    )


def _anthropic_oauth_account_info(
    record: AnthropicAccountRecord,
) -> _AnthropicOAuthAccountInfo:
    """One account row. Never a token, never a raw email field."""
    base = _anthropic_oauth_source_info(record.tokens).model_dump()
    # The ownership fields live on the base model too (the fallback row carries
    # them), so they replace the base's empty defaults rather than repeat them.
    base.update(
        _anthropic_oauth_ownership(
            shared=record.is_shared,
            slot=record.id,
            target=Path(record.origin_path) if record.origin_path else None,
            account_write_back=record.write_back,
            pending=record.pending_write_back,
        )
    )
    return _AnthropicOAuthAccountInfo(
        **base,
        account_id=record.id,
        # The operator's own word for this account. Defaulted from the email
        # the token response carries, which is why it is a *name* in
        # ``credential_names.json`` and not an identity field on this payload:
        # it can be changed, cleared, and is never a request dimension.
        name=oauth_account_name("anthropic_oauth", record.id),
        origin=record.origin,
        origin_path=record.origin_path,
        write_back=record.write_back,
        write_back_effective=(
            record.write_back
            and record.owns_a_source_file
            and anthropic_write_back_enabled()
        ),
        ordinal=record.ordinal,
        windows=_anthropic_oauth_windows(account_id=record.id),
    )


def _anthropic_oauth_ownership(
    *,
    shared: bool,
    slot: str,
    target: Path | None,
    account_write_back: bool,
    pending: bool,
) -> dict[str, Any]:
    """The four ownership fields one card row carries (7.69.1)."""
    decision = oauth_last_decision("anthropic_oauth", slot)
    return {
        "mode": OAUTH_MODE_SHARED if shared else OAUTH_MODE_NATIVE,
        "read_only_reason": (
            oauth_read_only_reason(
                target=target,
                write_back_on=anthropic_write_back_enabled(),
                account_write_back=account_write_back,
                platform=anthropic_shared_platform(),
            )
            or ""
        )
        if shared
        else "",
        "last_decision": decision[0] if decision else "",
        "last_decision_at": decision[1] if decision else None,
        "pending_write_back": pending,
    }


def _anthropic_oauth_windows(account_id: str = "") -> _AnthropicOAuthWindows:
    """Report the last observed rate-limit headers, or that there are none."""
    snapshot = ANTHROPIC_RATE_LIMIT_OBSERVER.latest_for(account_id)
    if snapshot is None:
        return _AnthropicOAuthWindows()
    values = snapshot.values

    def read(name: str) -> str:
        return values.get(name, NOT_YET_OBSERVED)

    return _AnthropicOAuthWindows(
        observed=True,
        observed_at=snapshot.observed_at,
        status=read("anthropic-ratelimit-unified-status"),
        reset=read("anthropic-ratelimit-unified-reset"),
        five_hour_utilization=read("anthropic-ratelimit-unified-5h-utilization"),
        five_hour_reset=read("anthropic-ratelimit-unified-5h-reset"),
        weekly_utilization=read("anthropic-ratelimit-unified-7d-utilization"),
        weekly_reset=read("anthropic-ratelimit-unified-7d-reset"),
        overage_status=read("anthropic-ratelimit-unified-overage-status"),
        overage_reset=read("anthropic-ratelimit-unified-overage-reset"),
        usage_limit=read("anthropic-usage-limit"),
    )


@router.get("/admin/api/anthropic-oauth/sources")
async def anthropic_oauth_sources(request: Request):
    """Report which Claude subscription credential sources are available.

    Never reads or returns a raw token: only masked labels and expiry.
    """
    require_loopback_admin(request)
    claude_code_tokens = await asyncio.to_thread(load_claude_code_tokens)
    records = await asyncio.to_thread(load_anthropic_oauth_accounts)
    accounts = [_anthropic_oauth_account_info(record) for record in records]
    claude_code = _anthropic_oauth_source_info(claude_code_tokens)
    if claude_code.available:
        # The automatic fallback is SHARED even though it has no record.
        claude_code = claude_code.model_copy(
            update=_anthropic_oauth_ownership(
                shared=True,
                slot=ANTHROPIC_FALLBACK_SLOT,
                target=claude_credentials_path(),
                account_write_back=True,
                pending=False,
            )
        )
    return _AnthropicOAuthSourcesResponse(
        claude_code=claude_code,
        mcc=(
            _anthropic_oauth_source_info(records[0].tokens)
            if records
            else _AnthropicOAuthSourceInfo(available=False)
        ),
        accounts=accounts,
        windows=_anthropic_oauth_windows(),
    )


class _ChatGPTOAuthWindows(BaseModel):
    """Codex's own response headers, as last received.

    Every field is either a string OpenAI sent on a real response or
    :data:`NOT_YET_OBSERVED`. Nothing here is computed, inferred from a 429, or
    carried forward past the next response.
    """

    observed: bool = False
    observed_at: float | None = None
    primary_used_percent: str = NOT_YET_OBSERVED
    primary_window_minutes: str = NOT_YET_OBSERVED
    primary_reset_at: str = NOT_YET_OBSERVED
    secondary_used_percent: str = NOT_YET_OBSERVED
    secondary_window_minutes: str = NOT_YET_OBSERVED
    secondary_reset_at: str = NOT_YET_OBSERVED
    credits_balance: str = NOT_YET_OBSERVED
    credits_unlimited: str = NOT_YET_OBSERVED
    #: OpenAI's own boolean for "this account has credits at all", which the
    #: observer has allow-listed since it was written and this payload dropped
    #: until 8.4.0 (D3 in ``specs/INVESTIGATION-USAGE-AND-CREDITS.md`` §2.2).
    #: Separate from ``credits_balance`` on purpose: an account can have
    #: ``has_credits: false`` and a balance string of ``"0"``, and "nothing
    #: left" and "this plan never has credits" are different answers.
    credits_has_credits: str = NOT_YET_OBSERVED
    limit_name: str = NOT_YET_OBSERVED
    rate_limit_reached_type: str = NOT_YET_OBSERVED
    upstream_model: str = NOT_YET_OBSERVED
    models_etag: str = NOT_YET_OBSERVED


class _ChatGPTOAuthCatalogue(BaseModel):
    """Which vendor catalogue rung S1/S2a/S2b found, if any."""

    available: bool = False
    version: str = ""
    model_count: int = 0
    #: File name or endpoint label only. The full path is a local detail the
    #: card does not need and would only make the readout longer.
    source_name: str = ""
    source_label: str = ""
    retired_model_ids: list[str] = []


class _ChatGPTOAuthAccountInfo(BaseModel):
    """One stored ChatGPT account's row on the card.

    ``plan_type`` is still decoded locally from the stored id_token, exactly
    as it always was. ``name`` is the operator's word for this account --
    seeded from the id_token's ``email`` claim, stored in
    ``credential_names.json``, changeable and clearable. The raw claim itself
    is **not** on this payload, and ``sub`` is still never read at all.
    """

    account_id: str = ""
    name: str = ""
    plan_type: str = ""
    origin: str = ""
    origin_path: str = ""
    write_back: bool = False
    write_back_effective: bool = False
    ordinal: int = 1
    expires_at: int | None = None
    windows: _ChatGPTOAuthWindows = _ChatGPTOAuthWindows()
    #: 7.69.1: see ``_AnthropicOAuthSourceInfo``.
    mode: str = ""
    read_only_reason: str = ""
    last_decision: str = ""
    last_decision_at: float | None = None
    pending_write_back: bool = False


class _ChatGPTOAuthAccountActionResponse(BaseModel):
    status: str
    account_id: str = ""
    expires_at: int | None = None
    message: str = ""


class _ChatGPTOAuthStatusResponse(BaseModel):
    #: Decoded locally out of the stored ID token's claims -- no network call
    #: and no token refresh. Empty means unknown, which applies no plan filter
    #: at all. The token itself and ``sub`` are never read out here.
    plan_type: str = ""
    catalogue: _ChatGPTOAuthCatalogue = _ChatGPTOAuthCatalogue()
    windows: _ChatGPTOAuthWindows = _ChatGPTOAuthWindows()
    accounts: list[_ChatGPTOAuthAccountInfo] = []


def _chatgpt_oauth_accounts() -> list[_ChatGPTOAuthAccountInfo]:
    """One row per stored ChatGPT account. Never a token."""
    return [
        _ChatGPTOAuthAccountInfo(
            account_id=record.id,
            name=oauth_account_name("chatgpt_oauth", record.id),
            plan_type=stored_chatgpt_plan_type(account_id=record.id),
            origin=record.origin,
            origin_path=record.origin_path,
            write_back=record.write_back,
            write_back_effective=(
                record.write_back
                and record.owns_a_source_file
                and chatgpt_write_back_enabled()
            ),
            ordinal=record.ordinal,
            expires_at=record.tokens.get("expires_at"),
            windows=_chatgpt_oauth_windows(account_id=record.id),
            **_chatgpt_oauth_ownership(record.id, record.is_shared, record),
        )
        for record in load_chatgpt_oauth_accounts(migrate=False)
    ]


def _chatgpt_oauth_ownership(
    slot: str, shared: bool, record: ChatGPTAccountRecord
) -> dict[str, Any]:
    """The ownership fields of one ChatGPT row (7.69.1)."""
    decision = oauth_last_decision("chatgpt_oauth", slot)
    return {
        "mode": OAUTH_MODE_SHARED if shared else OAUTH_MODE_NATIVE,
        "read_only_reason": (
            oauth_read_only_reason(
                target=Path(record.origin_path),
                write_back_on=chatgpt_write_back_enabled(),
                account_write_back=record.write_back,
                platform="codex",
            )
            or ""
        )
        if shared
        else "",
        "last_decision": decision[0] if decision else "",
        "last_decision_at": decision[1] if decision else None,
        "pending_write_back": record.pending_write_back,
    }


def _chatgpt_oauth_windows(account_id: str = "") -> _ChatGPTOAuthWindows:
    """Report the last observed Codex response headers, or that there are none."""
    snapshot = CHATGPT_RESPONSE_OBSERVER.latest_for(account_id)
    if snapshot is None:
        return _ChatGPTOAuthWindows()
    values = snapshot.values

    def read(name: str) -> str:
        return values.get(name, NOT_YET_OBSERVED)

    return _ChatGPTOAuthWindows(
        observed=True,
        observed_at=snapshot.observed_at,
        primary_used_percent=read("x-codex-primary-used-percent"),
        primary_window_minutes=read("x-codex-primary-window-minutes"),
        primary_reset_at=read("x-codex-primary-reset-at"),
        secondary_used_percent=read("x-codex-secondary-used-percent"),
        secondary_window_minutes=read("x-codex-secondary-window-minutes"),
        secondary_reset_at=read("x-codex-secondary-reset-at"),
        credits_balance=read("x-codex-credits-balance"),
        credits_unlimited=read("x-codex-credits-unlimited"),
        credits_has_credits=read("x-codex-credits-has-credits"),
        limit_name=read("x-codex-limit-name"),
        rate_limit_reached_type=read("x-codex-rate-limit-reached-type"),
        upstream_model=read("openai-model"),
        models_etag=read("x-models-etag"),
    )


def _chatgpt_oauth_catalogue() -> _ChatGPTOAuthCatalogue:
    live = latest_live_codex_catalogue()
    if live is not None:
        return _ChatGPTOAuthCatalogue(
            available=True,
            version=live.catalogue.version,
            model_count=len(live.catalogue.entries),
            source_name="codex/models",
            source_label=f"Live Codex API {live.catalogue.version}".strip(),
            retired_model_ids=[entry.slug for entry in retired_entries(live.catalogue)],
        )
    cached = load_codex_models_cache()
    if cached is not None:
        return _ChatGPTOAuthCatalogue(
            available=True,
            version=cached.version,
            model_count=len(cached.entries),
            source_name=Path(cached.source_path).name,
            source_label=f"Codex cache {cached.version}".strip(),
            retired_model_ids=[entry.slug for entry in retired_entries(cached)],
        )
    catalogue = load_codex_catalogue()
    if catalogue is None:
        return _ChatGPTOAuthCatalogue()
    return _ChatGPTOAuthCatalogue(
        available=True,
        version=catalogue.version,
        model_count=len(catalogue.entries),
        source_name=Path(catalogue.source_path).name,
        source_label=catalogue.label,
        retired_model_ids=[entry.slug for entry in retired_entries(catalogue)],
    )


@router.get("/admin/api/chatgpt-oauth/status")
async def chatgpt_oauth_status(request: Request):
    """Report what MCC knows about this ChatGPT subscription, offline.

    Nothing here contacts OpenAI. The plan comes from the stored ID token's
    claims, decoded locally; the catalogue comes from local caches/files (any
    cached live Codex API snapshot, ``$CODEX_HOME/models_cache.json``, or the
    installed Codex CLI/Desktop bundle); the windows are headers a real
    response already carried. No token, no ``sub`` and no ``email`` is read
    out.
    """
    require_loopback_admin(request)
    plan_type = await asyncio.to_thread(stored_chatgpt_plan_type)
    catalogue = await asyncio.to_thread(_chatgpt_oauth_catalogue)
    accounts = await asyncio.to_thread(_chatgpt_oauth_accounts)
    return _ChatGPTOAuthStatusResponse(
        plan_type=plan_type,
        catalogue=catalogue,
        windows=_chatgpt_oauth_windows(),
        accounts=accounts,
    )


class _AnthropicOAuthImportResponse(BaseModel):
    status: str
    credential_reference: str = ""
    subscription_type: str | None = None
    message: str = ""


@router.post("/admin/api/anthropic-oauth/import-claude-code")
async def anthropic_oauth_import_claude_code(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Copy Claude Code's own OAuth credential into MCC's private store.

    Read-only against ``~/.claude/.credentials.json``: this only reads that
    file and writes MCC's own managed store. Claude Code's file is never
    written to and never refreshed in place.
    """
    require_loopback_admin(request)
    tokens = await asyncio.to_thread(load_claude_code_tokens)
    if tokens is None:
        detail = f"No Claude Code credential found at {claude_credentials_path()}"
        if sys.platform == "darwin":
            # Claude Code on macOS stores the credential in the login keychain
            # rather than that file ("secure storage (keychain/credentials
            # file)", 2.1.260), so the file being absent is the *expected*
            # case there and the bare message reads as a bug. Reading the
            # keychain is out of scope for this release; naming it is not.
            detail += (
                ". On macOS, Claude Code usually keeps it in the login "
                "keychain instead, which MCC cannot read -- sign in with "
                "'Sign in with Anthropic' above instead of importing."
            )
        raise HTTPException(status_code=400, detail=detail)
    # Claude Code's *credential* file carries no identity at all, so without
    # this the imported account has no name until its first refresh brings the
    # ``account`` object back. ``~/.claude.json`` has it immediately, and is
    # read strictly read-only, only the ``oauthAccount`` block, only here.
    identity = await asyncio.to_thread(claude_code_oauth_account)
    uuid = identity.get("accountUuid", "")
    email = identity.get("emailAddress", "")
    # Carrying the uuid onto the credential is what makes the imported
    # account's id the *same* id its first refresh will report, so the refresh
    # updates it in place instead of appending a second copy of it.
    identified = (
        dataclasses.replace(tokens, account_uuid=uuid, account_email=email or None)
        if uuid or email
        else tokens
    )
    # R18 (owner Q15): an explicit import. A refused store lock is a 409 (or
    # a write failure a 503/500) and never reaches the success response or
    # the connected-cache update below.
    outcome = _explicit_outcome(
        await asyncio.to_thread(
            lambda: add_anthropic_oauth_account(
                identified,
                origin=ORIGIN_CLAUDE_CODE,
                origin_path=str(claude_credentials_path()),
                write_back=True,
                default_email=email,
                adopt_origin=True,
                explicit=True,
            )
        )
    )
    record = outcome.record
    if record is None:
        raise HTTPException(
            status_code=500, detail="The credential store returned no record."
        )
    await _after_oauth_mutation(services, "anthropic_oauth", record.id, connected=True)
    return _AnthropicOAuthImportResponse(
        status="complete",
        credential_reference=ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        subscription_type=tokens.subscription_type,
        message=(
            "Imported Claude Code's credential as shared account "
            f"{record.id}. MCC follows Claude Code's own file, leaves "
            "renewing it to Claude Code, and steps in only once it has "
            "expired -- writing the new token back for both."
        ),
    )


class _AnthropicOAuthInitiateResponse(BaseModel):
    authorize_url: str
    verifier: str


@router.post("/admin/api/anthropic-oauth/initiate")
async def anthropic_oauth_initiate(request: Request):
    """Start a Claude subscription OAuth login (PKCE, paste-code flow)."""
    require_loopback_admin(request)
    verifier = generate_pkce_verifier()
    return _AnthropicOAuthInitiateResponse(
        authorize_url=build_authorize_url(verifier),
        verifier=verifier,
    )


class _AnthropicOAuthCompleteRequest(BaseModel):
    pasted_code: str
    verifier: str


class _AnthropicOAuthCompleteResponse(BaseModel):
    status: str
    credential_reference: str = ""
    subscription_type: str | None = None
    message: str = ""


@router.post("/admin/api/anthropic-oauth/complete")
async def anthropic_oauth_complete(
    payload: _AnthropicOAuthCompleteRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Finish a Claude subscription OAuth login with the pasted code."""
    require_loopback_admin(request)
    code, state = split_pasted_code(payload.pasted_code)
    try:
        tokens = await exchange_anthropic_oauth_code(code, payload.verifier, state)
    except AnthropicOAuthLoginError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (CredentialStoreBusy, CredentialStoreWriteError) as exc:
        # R18: the sign-in could not be persisted; never "Signed in. Credential
        # stored" for a credential that is not in the store.
        raise _oauth_store_http_error(exc) from exc
    await _after_oauth_mutation(
        services,
        "anthropic_oauth",
        str(getattr(tokens, "account_uuid", "") or ""),
        connected=True,
    )
    return _AnthropicOAuthCompleteResponse(
        status="complete",
        credential_reference=ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        subscription_type=tokens.subscription_type,
        message="Signed in. Credential stored in MCC's private store.",
    )


class _AnthropicOAuthLoopbackInitiateResponse(BaseModel):
    authorize_url: str
    redirect_uri: str


@router.post("/admin/api/anthropic-oauth/loopback/initiate")
async def anthropic_oauth_loopback_initiate(
    request: Request,
    same_host_confirmed: bool = False,
):
    """Start a Claude subscription sign-in that completes without pasting.

    A callback server binds an ephemeral port on ``127.0.0.1`` and catches
    Anthropic's redirect, exactly as Claude Code's own ``http://localhost:
    <port>/callback`` flow does. The paste flow stays as the fallback.

    ``same_host_confirmed`` is the caller asserting that the browser really
    shares this process's loopback namespace -- the same guard, and the same
    503, as the ChatGPT browser login, because under WSL or over SSH
    "localhost" means two different things and the callback silently never
    arrives.
    """
    require_loopback_admin(request)
    try:
        started = await asyncio.to_thread(
            start_loopback_login,
            allow_remote=same_host_confirmed,
        )
    except AnthropicOAuthLoopbackUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _AnthropicOAuthLoopbackInitiateResponse(**started)


class _AnthropicOAuthLoopbackStatusResponse(BaseModel):
    status: str
    credential_reference: str = ""
    subscription_type: str = ""
    message: str = ""


@router.post("/admin/api/anthropic-oauth/loopback/status")
async def anthropic_oauth_loopback_status(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Poll the in-flight loopback sign-in."""
    require_loopback_admin(request)
    result = await loopback_login_status()
    if result["status"] == "complete":
        await _after_oauth_mutation(services, "anthropic_oauth", "", connected=True)
    return _AnthropicOAuthLoopbackStatusResponse(
        status=result["status"],
        credential_reference=(
            ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE
            if result["status"] == "complete"
            else ""
        ),
        subscription_type=result.get("subscription_type", ""),
        message=result.get("message", ""),
    )


class _AnthropicOAuthRefreshResponse(BaseModel):
    status: str
    credential_reference: str = ""
    expires_at: int | None = None
    subscription_type: str | None = None
    message: str = ""


def _anthropic_tokens_or_none(account_id: str) -> OAuthTokens | None:
    """The credential a shared row holds right now, or ``None``."""
    if account_id:
        return load_anthropic_tokens_for(account_id)
    try:
        return load_tokens()
    except AnthropicOAuthUnavailableError:
        return None


def _oauth_refresh_exit(services: ApiServices, provider_id: str) -> str:
    """Where an operator's Refresh leaves from: the provider's chain exit.

    7.79.2 (C-4): a token refresh goes through the proxy chain like the
    provider's requests do, and the card's Refresh button is a token
    refresh. The exit is the one the Providers card's probes use
    (:func:`~my_claude_code.providers.runtime.config.masked_exit_for`, the
    same single read real requests are built from): the chain's first
    usable proxy, this computer's address only once every proxy is
    unhealthy and Direct fallback is on, and -- with no chain -- the
    provider's own ``<PROVIDER>_PROXY`` or this computer, as before. When
    nothing may carry it, the button answers 503 with the reason and the
    setting, and nothing is sent.
    """

    settings = services.requests.current_settings()
    descriptor = PROVIDER_CATALOG.get(provider_id)
    attr = descriptor.proxy_attr if descriptor is not None else None
    static = str(getattr(settings, attr, "") or "") if attr else ""
    exit_ = masked_exit_for(
        provider_id,
        static,
        settings,
        name=descriptor.display_name if descriptor is not None else provider_id,
    )
    if exit_.refused:
        raise HTTPException(status_code=503, detail=exit_.refused)
    return exit_.proxy or ""


async def _reread_shared_anthropic(
    account_id: str, *, proxy: str = ""
) -> _AnthropicOAuthRefreshResponse:
    """Rule 12: "Re-read from Claude Code" on a shared row.

    Re-reads and adopts Claude Code's file. Only when the token has expired
    and the file is unchanged does it take the locked refresh, as
    ``purpose="operator"``. It never POSTs while the token is valid.

    ``proxy`` is where that POST leaves from (7.79.2): the provider's
    chain exit, ``""`` for this computer's own address.
    """
    auth = (
        AnthropicOAuthAuth(account_id=account_id, proxy=proxy)
        if proxy
        else AnthropicOAuthAuth(account_id=account_id)
    )
    try:
        before = await asyncio.to_thread(_anthropic_tokens_or_none, account_id)
        served = await auth.current_tokens(purpose="operator")
    except AnthropicOAuthRefreshError as exc:
        raise HTTPException(
            status_code=401 if exc.definitive else 503,
            detail=str(exc),
        ) from exc
    except AnthropicOAuthUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _AnthropicOAuthRefreshResponse(
        status="complete",
        credential_reference=ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        expires_at=served.expires_at,
        subscription_type=served.subscription_type,
        message=(
            "Renewed the expired credential under Claude Code's lock and "
            "wrote it back to Claude Code's file."
            if before is not None
            and served.refresh_token != before.refresh_token
            and served.access_token != before.access_token
            and before.is_expired()
            else "Re-read the credential from Claude Code. MCC renews a "
            "shared credential only once it has expired."
        ),
    )


@router.post("/admin/api/anthropic-oauth/refresh")
async def anthropic_oauth_refresh(
    request: Request, services: ApiServices = Depends(get_services)
):
    """Refresh the stored Claude subscription credential, now, on demand.

    Before 6.43.0 there was no control for this at all: the card could say the
    access token expired days ago and offer nothing to do about it.

    The two failure classes are reported apart, because they call for opposite
    actions. A *transient* failure (a 429 from a rate-limited token endpoint,
    a 5xx, a transport error) is a 503 here and the credential is untouched --
    wait and try again. A *definitive* rejection is a 401 and the store has
    already been set aside by then -- sign in again or import.
    """
    require_loopback_admin(request)
    try:
        tokens = await asyncio.to_thread(load_tokens)
    except AnthropicOAuthUnavailableError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    exit_proxy = _oauth_refresh_exit(services, "anthropic_oauth")
    if await asyncio.to_thread(is_shared_anthropic_credential, tokens, ""):
        response = await _reread_shared_anthropic("", proxy=exit_proxy)
        await _after_oauth_mutation(
            services, "anthropic_oauth", "", connected=True, refresh_models=False
        )
        return response
    if not tokens.has_refresh_token:
        raise HTTPException(
            status_code=400,
            detail=(
                "The stored credential has no refresh token, so it cannot be "
                "renewed. Sign in again, or import your Claude Code credential."
            ),
        )
    try:
        refreshed = (
            await refresh_anthropic_oauth_tokens(tokens, proxy=exit_proxy)
            if exit_proxy
            else await refresh_anthropic_oauth_tokens(tokens)
        )
    except AnthropicOAuthRefreshError as exc:
        # 401 tells the dashboard "this credential is finished"; 503 tells it
        # "Anthropic could not answer, the credential is fine". Any other
        # mapping loses the distinction the whole 6.43.0 change is about.
        raise HTTPException(
            status_code=401 if exc.definitive else 503,
            detail=str(exc),
        ) from exc
    await _after_oauth_mutation(
        services, "anthropic_oauth", "", connected=True, refresh_models=False
    )
    return _AnthropicOAuthRefreshResponse(
        status="complete",
        credential_reference=ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        expires_at=refreshed.expires_at,
        subscription_type=refreshed.subscription_type,
        message="Refreshed the Claude subscription credential.",
    )


class _AnthropicOAuthDisconnectResponse(BaseModel):
    status: str
    quarantined_as: str = ""
    message: str = ""


@router.post("/admin/api/anthropic-oauth/disconnect")
async def anthropic_oauth_disconnect(
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Set MCC's own Claude subscription credential aside.

    The store is renamed to ``anthropic_oauth.json.dead-<epoch>``, never
    deleted: the same rule a definitive refresh rejection follows, so that the
    evidence survives for whoever investigates later.

    Claude Code's own ``~/.claude/.credentials.json`` is not touched -- so
    after disconnecting, MCC falls back to it if it is healthy, which is
    usually what the operator wanted. Nothing needs restarting: the provider
    notices the store is gone on its next request.

    ``ANTHROPIC_OAUTH_ACCESS_TOKEN`` is left alone deliberately. It holds a
    non-secret sentinel that ``Settings`` back-fills from the store's mere
    existence, so removing the store is already enough to clear it on the next
    settings load; writing the env file here would fight that validator.
    """
    require_loopback_admin(request)
    quarantined = await asyncio.to_thread(quarantine_anthropic_oauth_store)
    has_fallback = await asyncio.to_thread(load_claude_code_tokens) is not None
    await _after_oauth_mutation(services, "anthropic_oauth", "", connected=has_fallback)
    if quarantined is None:
        return _AnthropicOAuthDisconnectResponse(
            status="complete",
            message="There was no MCC-owned credential to disconnect.",
        )
    return _AnthropicOAuthDisconnectResponse(
        status="complete",
        quarantined_as=quarantined.name,
        message=(
            f"Disconnected. The credential was kept as {quarantined.name} "
            "rather than deleted."
        ),
    )


# ------------------------------------------------------- per-account OAuth routes
#
# The old paths above act on the **primary** account and keep working, so a
# bookmarked request and an older dashboard bundle both still do what they did.
# These name the account, which is the only thing that can be right once there
# is more than one of them.


class _OAuthAccountNameRequest(BaseModel):
    name: str = ""


class _OAuthAccountNameResponse(BaseModel):
    status: str
    account_id: str
    name: str


@router.post("/admin/api/anthropic-oauth/accounts/{account_id}/refresh")
async def anthropic_oauth_account_refresh(
    account_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Refresh **one** Claude account, now, on demand.

    The status mapping is the 6.43.0 one, unchanged and for the same reason:
    a *transient* failure is a 503 and the credential is untouched, a
    *definitive* rejection is a 401 and that account has already been retired
    by the time this returns. The other accounts are not involved either way.
    """
    require_loopback_admin(request)
    tokens = await asyncio.to_thread(load_anthropic_tokens_for, account_id)
    if tokens is None:
        raise HTTPException(
            status_code=404, detail=f"No stored Claude account {account_id}."
        )
    exit_proxy = _oauth_refresh_exit(services, "anthropic_oauth")
    if await asyncio.to_thread(is_shared_anthropic_credential, tokens, account_id):
        response = await _reread_shared_anthropic(account_id, proxy=exit_proxy)
        await _after_oauth_mutation(
            services,
            "anthropic_oauth",
            account_id,
            connected=True,
            refresh_models=False,
        )
        return response
    if not tokens.has_refresh_token:
        raise HTTPException(
            status_code=400,
            detail=(
                "That account has no refresh token, so it cannot be renewed. "
                "Sign in again, or import your Claude Code credential."
            ),
        )
    try:
        refreshed = (
            await refresh_anthropic_oauth_tokens(
                tokens, account_id=account_id, proxy=exit_proxy
            )
            if exit_proxy
            else await refresh_anthropic_oauth_tokens(tokens, account_id=account_id)
        )
    except AnthropicOAuthRefreshError as exc:
        raise HTTPException(
            status_code=401 if exc.definitive else 503,
            detail=str(exc),
        ) from exc
    await _after_oauth_mutation(
        services,
        "anthropic_oauth",
        account_id,
        connected=True,
        refresh_models=False,
    )
    return _AnthropicOAuthRefreshResponse(
        status="complete",
        credential_reference=ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
        expires_at=refreshed.expires_at,
        subscription_type=refreshed.subscription_type,
        message="Refreshed that Claude subscription account.",
    )


@router.post("/admin/api/anthropic-oauth/accounts/{account_id}/disconnect")
async def anthropic_oauth_account_disconnect(
    account_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Disconnect **one** Claude account. The others keep serving.

    The removed record is written to ``anthropic_oauth.json.dead-<epoch>``,
    never deleted -- the same promise the whole-store disconnect keeps.
    """
    require_loopback_admin(request)
    # R18 (owner Q15): 409 when the store lock is busy and nothing was removed;
    # 404 only for "that account is not stored"; 503/500 for a write failure.
    outcome = _explicit_outcome(
        await asyncio.to_thread(
            remove_anthropic_oauth_account, account_id, explicit=True
        )
    )
    if outcome.status is PersistStatus.NO_OP:
        raise HTTPException(
            status_code=404, detail=f"No stored Claude account {account_id}."
        )
    still_connected = bool(await asyncio.to_thread(load_anthropic_oauth_accounts)) or (
        await asyncio.to_thread(load_claude_code_tokens) is not None
    )
    await _after_oauth_mutation(
        services, "anthropic_oauth", account_id, connected=still_connected
    )
    return _AnthropicOAuthDisconnectResponse(
        status="complete",
        quarantined_as=f"{anthropic_oauth_store_path().name}.dead-*",
        message=(
            "Disconnected that account. Its credential was kept in a "
            "'.dead-' file rather than deleted."
        ),
    )


@router.put("/admin/api/anthropic-oauth/accounts/{account_id}/name")
async def anthropic_oauth_account_name(
    account_id: str,
    payload: _OAuthAccountNameRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Name one Claude account.

    A thin wrapper over the 7.29.0 naming store and **deliberately nothing
    else**: naming a credential must not rebuild the provider generation, or
    renaming a key would cost every in-flight request its provider.
    """
    require_loopback_admin(request)
    stored = await asyncio.to_thread(
        set_credential_name,
        oauth_pool_id("anthropic_oauth"),
        oauth_credential_id(account_id),
        payload.name,
    )
    await _after_oauth_mutation(
        services, "anthropic_oauth", account_id, sync_provider=False
    )
    return _OAuthAccountNameResponse(
        status="complete", account_id=account_id, name=stored
    )


@router.post("/admin/api/chatgpt-oauth/accounts/{account_id}/refresh")
async def chatgpt_oauth_account_refresh(
    account_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Refresh **one** ChatGPT account, now, on demand.

    The ChatGPT card had no refresh control at all before 7.30.0 -- it could
    say the credential was stale and offer nothing to do about it. The status
    mapping mirrors the Anthropic one exactly, so the two cards cannot drift.
    """
    require_loopback_admin(request)
    exit_proxy = _oauth_refresh_exit(services, "chatgpt_oauth")
    try:
        # "Re-read from Codex" on a shared row: re-reads first, POSTs only
        # once the token has expired (rule 12). A native row refreshes now.
        # ``to_thread`` copies this context, so the exit reaches the POST.
        with refresh_exit(exit_proxy):
            credentials = await asyncio.to_thread(
                force_refresh_chatgpt_oauth_credentials,
                account_id,
                purpose="operator",
            )
    except ChatGPTOAuthRefreshError as exc:
        raise HTTPException(
            status_code=(
                401 if exc.status_code in CHATGPT_DEFINITIVE_REFRESH_STATUSES else 503
            ),
            detail=str(exc),
        ) from exc
    except ChatGPTOAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    resolved_account_id = credentials.account_id or account_id
    await _after_oauth_mutation(
        services,
        "chatgpt_oauth",
        resolved_account_id,
        connected=True,
        refresh_models=False,
    )
    return _ChatGPTOAuthAccountActionResponse(
        status="complete",
        account_id=resolved_account_id,
        expires_at=credentials.expires_at,
        message="Refreshed that ChatGPT account.",
    )


@router.post("/admin/api/chatgpt-oauth/accounts/{account_id}/disconnect")
async def chatgpt_oauth_account_disconnect(
    account_id: str,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Disconnect **one** ChatGPT account. The file survives the others."""
    require_loopback_admin(request)
    # R18 (owner Q15): see the Anthropic twin -- busy is 409, missing is 404.
    outcome = _explicit_outcome(
        await asyncio.to_thread(remove_chatgpt_oauth_account, account_id, explicit=True)
    )
    if outcome.status is PersistStatus.NO_OP:
        raise HTTPException(
            status_code=404, detail=f"No stored ChatGPT account {account_id}."
        )
    still_connected = bool(
        await asyncio.to_thread(load_chatgpt_oauth_accounts, migrate=False)
    )
    await _after_oauth_mutation(
        services, "chatgpt_oauth", account_id, connected=still_connected
    )
    return _ChatGPTOAuthAccountActionResponse(
        status="complete",
        account_id=account_id,
        message="Disconnected that ChatGPT account.",
    )


@router.put("/admin/api/chatgpt-oauth/accounts/{account_id}/name")
async def chatgpt_oauth_account_name(
    account_id: str,
    payload: _OAuthAccountNameRequest,
    request: Request,
    services: ApiServices = Depends(get_services),
):
    """Name one ChatGPT account. See the Anthropic twin."""
    require_loopback_admin(request)
    stored = await asyncio.to_thread(
        set_credential_name,
        oauth_pool_id("chatgpt_oauth"),
        oauth_credential_id(account_id),
        payload.name,
    )
    await _after_oauth_mutation(
        services, "chatgpt_oauth", account_id, sync_provider=False
    )
    return _OAuthAccountNameResponse(
        status="complete", account_id=account_id, name=stored
    )


# --------------------------------------------------------------------- requests log


async def _request_log_store_or_none(
    settings: Settings,
) -> RequestLogStore | None:
    """Resolve the shared store for a request-log route, off the event loop.

    The first such route of a process is what constructs the store, and
    ``_init_db`` -- the schema scripts and thirteen migrations -- runs on
    whichever thread calls ``store_from_settings``. Awaiting the off-loop
    facade keeps that off the loop, so a dashboard page load that happens to
    be first does not stall every request in flight (L-06). The sync twin
    stays for callers already running on a worker thread.
    """
    return await store_from_settings_off_loop(settings)


def _validate_request_log_status(status: str | None) -> None:
    """Reject an unknown status, including an unknown sub-label.

    The three original values are unchanged and still mean exactly what they
    meant; ``cancelled:<sub-label>`` and ``success:<sub-label>`` are added
    beside them, so every saved link and every scripted export keeps working,
    ``status=cancelled`` still selects all four and ``status=success`` every
    success.
    """

    if status is not None and status not in REQUEST_STATUS_FILTER_VALUES:
        raise HTTPException(status_code=422, detail="Invalid status filter")


def _validate_request_log_local(local: str | None) -> None:
    """Reject an unknown ``local`` value instead of silently showing everything.

    Absent means ``all``: the API default is unchanged, so exports, curl users
    and the Guide's examples still see every row. Only the dashboard asks for
    ``hide``.
    """
    if local is not None and local not in LOCAL_FILTER_VALUES:
        raise HTTPException(status_code=422, detail="Invalid local filter")


async def answer_from_search[T](
    request: Request,
    store: RequestLogStore,
    filters: dict[str, Any],
    compute: Callable[[MatchedRows], T],
    *,
    settled: Callable[[T, float], bool] | None = None,
) -> T:
    """One answer for a free-text search, from the search's one pass (7.91.1).

    Every request-log read carrying a search comes here instead of to a worker
    of its own: the search is read once on the search pool
    (``application.search_jobs``), and ``compute`` -- the same store method
    the route always called -- runs over the rows that pass matched. Nothing
    of it touches the default executor, and the request waits on a future,
    not on a thread.
    """

    try:
        return await search_jobs().answer(
            store,
            filters,
            compute,
            run=run_on_search_pool,
            disconnected=request.is_disconnected,
            settled=settled,
        )
    except SearchStopped:
        raise HTTPException(
            status_code=503,
            detail="The server is stopping; this search was not finished.",
            headers={
                "retry-after": str(SHUTDOWN_RETRY_AFTER_SECONDS),
                SHUTDOWN_MARKER_HEADER: SHUTDOWN_MARKER_VALUE,
            },
        ) from None
    except SearchAbandoned:
        # The client is gone; this only reaches the access log.
        raise HTTPException(
            status_code=503,
            detail="The search was stopped: the client disconnected.",
        ) from None


def _harness_labels(harness_ids: Iterable[str]) -> dict[str, str]:
    """Display names for exactly the harness ids in one payload.

    Two vocabularies meet here and only this layer can see both. ``config``
    owns the registry of agents MCC can launch; ``core`` owns the ids its
    fingerprinter invents for clients that are no such thing -- a bare SDK, a
    curl one-liner, ``unknown``. Neither package may import the other, so the
    union is resolved at the boundary that already imports both.
    """
    return {
        harness_id: NON_REGISTRY_HARNESS_LABELS.get(harness_id)
        or harness_display_name(harness_id)
        for harness_id in harness_ids
    }


@router.get("/admin/api/requests")
async def list_request_log(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Page through the persisted request log (newest first).

    A free-text ``q`` gets the page **without** the count. The two are wildly
    different queries against the same predicate: measured on a 4.5 GB log, the
    25-row page is 0.06 s because it walks the timestamp index backwards and
    stops at 25 matches, and the ``COUNT(*)`` over that predicate is 383.66 s
    because it has to decompress a stored body for every row in the log.

    ``total`` is then ``null`` and ``total_deferred`` is ``true``; the count
    arrives from ``GET /admin/api/requests/count``, which the dashboard fires
    beside this and does not wait for. ``has_more`` carries the one thing the
    pager needed the total for.

    Every other filter -- provider, model, status, key, the time window --
    counts as it always has: those predicates are index-served and the count
    was never the slow part. Page membership and ordering are unchanged in
    both cases.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {
            "enabled": False,
            "rows": [],
            "total": 0,
            "limit": limit,
            "offset": offset,
        }
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    include_total = not (q or "").strip()
    if is_search(q):
        filters: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "status": status,
            "endpoint": endpoint,
            "key": key,
            "since": since,
            "until": until,
            "q": q,
            "local": local,
            "harness": harness,
            "session": session,
            "folder": folder,
            "exit": exit,
        }
        page_size = max(1, min(limit, 500))

        def page(matched: MatchedRows) -> tuple[list[dict[str, Any]], int | None, bool]:
            return store.list_requests_page(
                limit=limit,
                offset=offset,
                **filters,
                include_total=include_total,
                include_exits=True,
                include_wire_surfaces=True,
                matched=matched,
            )

        def page_is_final(
            answer: tuple[list[dict[str, Any]], int | None, bool], read_to: float
        ) -> bool:
            # A full page with a row after it, every row of it newer than the
            # point the search has read back to: no row still to be found can
            # come before any of them, so this is the page the finished search
            # gives. Answered while the pass is still reading older rows.
            rows, _total, has_more = answer
            return (
                len(rows) == page_size
                and has_more
                and float(rows[-1]["ts_epoch"]) > read_to
            )

        rows, total, has_more = await answer_from_search(
            request, store, filters, page, settled=page_is_final
        )
    else:
        # SQLite work is synchronous; run it off the event loop so analytics
        # queries cannot stall proxy traffic.
        rows, total, has_more = await asyncio.to_thread(
            store.list_requests_page,
            limit=limit,
            offset=offset,
            provider=provider,
            model=model,
            status=status,
            endpoint=endpoint,
            key=key,
            since=since,
            until=until,
            q=q,
            local=local,
            harness=harness,
            session=session,
            folder=folder,
            exit=exit,
            include_total=include_total,
            # 7.88.0: each row gains ``exit`` -- the exit its answering attempt
            # went out through and every exit it tried -- for the table's Exit
            # column. Added beside every existing key, never instead of one.
            include_exits=True,
            include_wire_surfaces=True,
        )
    for row in rows:
        attempt_surfaces = row.pop("_attempt_surfaces", None)
        row["endpoint_routing"] = request_endpoint_routing(
            row, attempt_surfaces=attempt_surfaces
        )
    return {
        "enabled": True,
        "capture_bodies": bool(settings.request_log_capture_bodies),
        "rows": rows,
        "total": total,
        "total_deferred": total is None,
        "has_more": has_more,
        "limit": limit,
        "offset": offset,
        # The table renders a name instead of a mask when the operator gave the
        # key one; the store cannot say which, so the index rides along.
        "key_names": credential_name_index(),
        # Whether the writer thread is alive and how many rows it has lost
        # (8.86.1). Additive: every existing key above is untouched, and the
        # page shows nothing unless there is something wrong. ``log_sink``
        # (8.86.13) is the file sink's own drop counters -- the bounded buffer
        # that replaced loguru's blocking queue -- and nests beside the
        # writer's, so every existing key keeps its meaning.
        "request_log": {**store.writer_health(), "log_sink": log_sink_health()},
    }


@router.get("/admin/api/requests/count")
async def count_request_log(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """How many rows match these filters. The half the page no longer waits for.

    Same predicate as ``/admin/api/requests``, so the number that arrives is
    the number that page was counting. It is slow for a free-text ``q`` by
    nature -- that is the whole reason it is a separate request.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False, "total": 0}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    if is_search(q):
        filters: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "status": status,
            "endpoint": endpoint,
            "key": key,
            "since": since,
            "until": until,
            "q": q,
            "local": local,
            "harness": harness,
            "session": session,
            "folder": folder,
            "exit": exit,
        }
        total = await answer_from_search(
            request,
            store,
            filters,
            lambda matched: store.count_requests(**filters, matched=matched),
        )
        return {"enabled": True, "total": total}
    total = await asyncio.to_thread(
        store.count_requests,
        provider=provider,
        model=model,
        status=status,
        endpoint=endpoint,
        key=key,
        since=since,
        until=until,
        q=q,
        local=local,
        harness=harness,
        session=session,
        folder=folder,
        exit=exit,
    )
    return {"enabled": True, "total": total}


@router.get("/admin/api/requests/search-progress")
async def request_search_progress(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """How far a free-text search has read, for the page's progress line (7.91.2).

    The count and the cards of a search wait for its one pass to end -- up to
    minutes over all time -- and until 7.91.2 the page said "counting…" for
    all of it. This reads the pass the page's own requests are waiting for,
    asked with the same filters: ``read`` rows of ``total`` (the rows in the
    window, newest first) and ``searched_back_to``, the time of the oldest row
    read. It never starts a search, never waits for one and is not one of its
    waiters, so asking keeps nothing running. ``searching`` is false while no
    such search exists -- before the page's requests have started it, or for
    a box with no search in it.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False, "searching": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    if not is_search(q):
        return {"enabled": True, "searching": False}
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since,
        "until": until,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }
    # The window's row count is a plain read with no search in it, so it runs
    # where every other plain read runs.
    progress = await search_jobs().progress(store, filters, run=asyncio.to_thread)
    if progress is None:
        return {"enabled": True, "searching": False}
    return {"enabled": True, "searching": True, **progress}


@router.get("/admin/api/requests/ttft")
async def request_log_ttft(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Overall p50/p95 time-to-first-token for the same filters as ``stats``.

    Its own route, beside the cost and latency panels and for the same reason:
    it is an exact scan of ``requests.ttft_ms``, measured at 0.69-0.99 s over
    331,086 rows on a 4.5 GB log, and the rollup-served ``stats()`` answers in
    about a tenth of a second. Folding it in would slow the most-used page on
    exactly the install that has no filter at all.

    ``measured`` is part of the answer, not a detail: a window whose rows all
    predate ttft instrumentation returns ``null`` percentiles and ``0`` here,
    which a reader can tell from "the requests were instant".
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since,
        "until": until,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }
    result = await _recent_analytics_answer(
        request,
        store,
        "ttft",
        filters,
        lambda matched: store.ttft_percentiles(**filters, matched=matched),
    )
    rollup_backed = (
        False
        if is_search(q)
        else await asyncio.to_thread(store.panel_rollup_backed, "ttft", **filters)
    )
    return {"enabled": True, "rollup_backed": rollup_backed, **result}


@router.get("/admin/api/requests/no-answer")
async def request_log_no_answer(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """How many successes carried no answer, split into the two shapes.

    Its own route rather than a key of ``stats`` -- where the cancelled
    breakdown lives -- because it has to read every success in the window,
    and nothing it reads is indexed: 0.3 s for a day and 5.2 s all time on an
    8.4 GB log, against the ~0.1 s the rollup-served stats cost. The
    dashboard asks for it off the paint path, like the TTFT and cost panels.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since,
        "until": until,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }
    result = await _recent_analytics_answer(
        request,
        store,
        "no-answer",
        filters,
        lambda matched: store.no_answer_breakdown(**filters, matched=matched),
    )
    rollup_backed = (
        False
        if is_search(q)
        else await asyncio.to_thread(store.panel_rollup_backed, "no_answer", **filters)
    )
    return {"enabled": True, "rollup_backed": rollup_backed, **result}


@router.get("/admin/api/requests/origin")
async def request_log_origin(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Requests by folder and by session, for the same filters as ``stats``.

    Its own route, off the paint path like the cost, latency and TTFT panels:
    neither value is a rollup dimension, so this is a row query, and the
    rollup-served ``stats`` stays exactly the payload it was.

    Sessions are listed flat -- see ``RequestLogStore.origin_breakdown`` for
    why subagents are counted under a session rather than grouped under a
    parent.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since,
        "until": until,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }
    result = await _recent_analytics_answer(
        request,
        store,
        "origin",
        filters,
        lambda matched: store.origin_breakdown(**filters, matched=matched),
    )
    rollup_backed = (
        False
        if is_search(q)
        else await asyncio.to_thread(store.panel_rollup_backed, "origin", **filters)
    )
    return {"enabled": True, "rollup_backed": rollup_backed, **result}


@router.get("/admin/api/requests/stats")
async def request_log_stats(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Aggregate request analytics over an optional epoch-second window.

    The payload carries ``served_from``: ``"rollup"`` when it came from the
    pre-aggregated stats tables, ``"rows"`` when it was computed by scanning
    the request log -- which a free-text ``q`` always forces, and which is
    also the answer until the one-time rollup backfill has finished. A
    rollup-served window is snapped outward to whole UTC hours, reported as
    ``window.snapped_since`` / ``window.snapped_until``.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since,
        "until": until,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }

    def compute(matched: MatchedRows | None) -> dict[str, Any]:
        answer = store.stats(**filters, matched=matched)
        # Uptime over the same window, so a flat stretch in the series can be
        # read as "no traffic" or "no server" instead of being ambiguous.
        answer["coverage"] = store.coverage(since=since, until=until)
        # Beside the Cancelled counter rather than inside it: ``stats()``'s own
        # payload is answered by the rollup whenever it can be, and a cancelled
        # sub-label is deliberately not a rollup dimension. Decorating the
        # result here keeps every existing key of the stats answer exactly as
        # it was and adds one.
        answer["cancelled_breakdown"] = store.cancelled_breakdown(
            **filters, matched=matched
        )
        return answer

    result = await _recent_analytics_answer(request, store, "stats", filters, compute)
    result["enabled"] = True
    result["capture_bodies"] = bool(settings.request_log_capture_bodies)
    # Resolved here and shipped with the numbers, because the store cannot do
    # it: ``core`` may not import ``config``, so the harness registry is out of
    # its reach. Sending the labels beside the breakdown also means the
    # dashboard never has to carry a copy of the registry to render a name.
    result["harness_labels"] = _harness_labels(
        row["key"] for row in result.get("by_harness", [])
    )
    # Beside the numbers for the same reason the harness labels are: ``core``
    # may not import ``config``, so the store cannot resolve a name, and the
    # dashboard should not have to hold a copy of the pools to render one.
    result["key_names"] = credential_name_index()
    # Lets the dashboard say "these totals have stopped rising" when the table
    # is at its cap, instead of leaving the plateau unexplained.
    result["retained_rows_max"] = int(settings.request_log_max_rows)
    return result


async def _recent_analytics_answer(
    request: Request,
    store: RequestLogStore,
    name: str,
    filters: dict[str, Any],
    compute: Callable[[MatchedRows | None], dict[str, Any]],
) -> dict[str, Any]:
    """One Analytics answer, at most ``ANALYTICS_MAX_AGE_SECONDS`` old.

    The page asked for these on every reload, and every reload of every tab
    ran the scans again: 0.5 to 3.2 s of SQLite each on a 10 GB log. Served from
    memory for up to a minute (the user's limit, 2026-10-01) with the
    ``computed_at`` they were computed at, which the page shows as "as of". On
    a worker thread, like every query here.

    A free-text search (7.91.1) is kept the same way, but a second ask for one
    still being computed never parks a worker beside the first: it waits on
    the search's own pass (``answer_from_search``) and is computed from the
    rows that pass read.

    R21: ``answer_async`` awaits the computation on the event loop -- the
    leader's scan runs on the derived-payload executor, a follower holds no
    worker thread, and a follower past its wait bound gets a valid older
    answer (marked stale, refreshing) or the honest "computing" status, never
    a duplicate scan.
    """

    key = (name, *(filters[field] for field in sorted(filters)))
    if not is_search(filters.get("q")):
        return await recent_analytics().answer_async(store, key, lambda: compute(None))
    kept = recent_analytics().recent(store, key)
    if kept is not None:
        return kept
    payload = await answer_from_search(request, store, filters, compute)
    return recent_analytics().keep(store, key, payload)


@router.get("/admin/api/requests/cost")
async def request_log_cost(
    request: Request,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """What the filtered traffic cost, per provider, model, harness and day.

    Served apart from ``/admin/api/requests/stats`` because it is computed
    apart: the stats rollup counts integers over nine dimensions, and putting a
    currency in it would mean a versioned rebuild of every bucket on every
    installation for a number that is read on a page rather than on the hot
    path.

    Reported and estimated amounts arrive as two numbers and are never merged
    into one column inside a table row, and every sum ships with the count of
    rows that were actually priced -- a partial total has to be readable as
    one. ``totals`` additionally carries ``total_usd``, the window's whole cost
    with both halves still named beside it: the two halves are disjoint sets of
    rows, so the total counts no row twice, and every consumer prints the same
    number because it is summed in SQL rather than added by a caller.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    filters: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "status": status,
        "endpoint": endpoint,
        "key": key,
        "since": since,
        "until": until,
        "q": q,
        "local": local,
        "harness": harness,
        "session": session,
        "folder": folder,
        "exit": exit,
    }

    def compute() -> dict[str, Any]:
        return store.cost_breakdown(**filters)

    entry_name = cost_breakdown_entry_name(**filters)
    if is_search(q):
        # 7.91.1: from the search's one pass, on the search pool, never on
        # the default executor. A search is a filter, so never stored.
        cost_rollup_backed = False
        result = await answer_from_search(
            request,
            store,
            filters,
            lambda matched: store.cost_breakdown(**filters, matched=matched),
        )
        result["stale"] = False
    elif entry_name is None:
        # A filtered question is asked once and moved on from; it is answered
        # the way it always was.
        cost_rollup_backed = await asyncio.to_thread(
            store.panel_rollup_backed, "cost", **filters
        )
        result = await asyncio.to_thread(compute)
        result["stale"] = False
    else:
        cost_rollup_backed = await asyncio.to_thread(
            store.panel_rollup_backed, "cost", **filters
        )
        # The unfiltered breakdown is what the page opens with, and it is the
        # twelve seconds a restart used to cost. Answered from the stored
        # payload whenever the log has not changed under it -- and answered
        # *immediately* even when it has, marked stale, with the recomputation
        # behind it.
        key_for_entry = await asyncio.to_thread(
            cost_breakdown_cache_key, store, **filters
        )
        # The key moves on every insert, so without a minimum age a busy log
        # kept one thread recomputing these thirteen seconds of scans back to
        # back. Rollup-backed answers refresh at most every 60 s; raw fallbacks
        # stay capped at ANALYTICS_MAX_AGE_SECONDS (900 s).
        # R21: awaited on the loop -- the scan runs on the derived-payload
        # executor and a cold follower never parks a default-executor worker.
        result = await cached_payload_async(
            entry_name,
            key=key_for_entry,
            compute=compute,
            min_age_seconds=(
                REQUESTS_ROLLUP_MAX_AGE_SECONDS
                if cost_rollup_backed
                else ANALYTICS_MAX_AGE_SECONDS
            ),
        )
    result["enabled"] = True
    result["rollup_backed"] = cost_rollup_backed
    # Whether costing is on at all, and under which rules. A page showing an
    # empty cost card has to be able to say *why* it is empty: nothing priced,
    # or nothing asked to price.
    result["cost_estimation_enabled"] = bool(settings.cost_estimation_enabled)
    result["cost_estimation_mode"] = str(settings.cost_estimation_mode)
    result["cost_source_litellm_enabled"] = bool(settings.cost_source_litellm_enabled)
    result["harness_labels"] = _harness_labels(
        row["key"] for row in result.get("by_harness", [])
    )
    return result


@router.get("/admin/api/requests/lifetime")
async def request_log_lifetime(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """All-time counters, which retention never prunes.

    ``/admin/api/requests/stats`` aggregates the ``requests`` table, and that
    table is capped at ``REQUEST_LOG_MAX_ROWS``. Once the cap is reached its
    sums stop growing. These come from a separate rollup that is only added to.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    result = await asyncio.to_thread(store.lifetime)
    result["enabled"] = True
    result["retained_rows_max"] = int(settings.request_log_max_rows)
    # What the log costs, which was invisible until now. Nothing is capped or
    # pruned on the strength of it; it is a readout, and it rides on this
    # endpoint because this is the panel about the log as a whole and it
    # already answers in 30 ms.
    result["storage"] = await asyncio.to_thread(store.storage_footprint)
    return result


@router.get("/admin/api/requests/optimization-stats")
async def request_log_optimization_stats(
    request: Request,
    since: float | None = None,
    until: float | None = None,
    settings: Settings = Depends(get_settings),
):
    """Per-rule fire counts and tokens avoided, for the Token Optimizer page.

    Every rule the proxy can apply appears here, including one that has never
    matched: a rule missing from the list is indistinguishable from a rule that
    does not exist, and "this has never fired" is a thing a reader needs told.
    A rule that has never fired carries ``requests: 0`` and
    ``tokens_saved: null`` -- the count is a real zero, the saving is unknown,
    and the two are not the same claim.

    ``enabled`` is the rule's live setting, so the state beside a number is the
    state that produced it. The figures themselves may be up to a minute old --
    the same limit the other Analytics panels carry -- and ``computed_at`` says
    when they were computed.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    specs = [
        {
            "rule": spec.rule,
            "label": spec.label,
            "description": spec.description,
            "answer": spec.answer,
            "env_key": spec.env_key,
            "enabled": bool(getattr(settings, spec.settings_attr)),
        }
        for spec in OPTIMIZATION_RULE_SPECS
    ]
    if store is None:
        return {"enabled": False, "rules": specs}
    # An all-time answer costs 2.0-3.3 s of SQLite, and the Token Optimizer
    # page asks for it on every open. Served through the same minute-long
    # in-memory cache as the stats, cost and origin panels, so a repeat is
    # answered from memory and says when it was computed. A different window
    # is a different question and runs its own query.
    filters: dict[str, Any] = {"since": since, "until": until}
    result = await _recent_analytics_answer(
        request,
        store,
        "optimization-stats",
        filters,
        lambda _matched: store.optimization_stats(since=since, until=until),
    )
    if result.get("computing") is True:
        # R21 option A: the scan is still running and there is no older answer
        # to serve. Report that status as it is; merging the rule registry in
        # with zero counts would claim every rule "never fired" with nothing
        # behind the claim.
        result["enabled"] = True
        return result
    measured = {row["rule"]: row for row in result.get("rules", [])}
    merged: list[dict[str, Any]] = []
    for spec in specs:
        row = measured.pop(spec["rule"], None)
        if row is None:
            merged.append(
                {
                    **spec,
                    "requests": 0,
                    # Not 0: nothing was measured, so nothing is claimed.
                    "tokens_saved": None,
                    "tokens_reported": 0,
                    "first_ts": None,
                    "last_ts": None,
                    "daily": [],
                }
            )
            continue
        merged.append({**spec, **row})
    # Rules retired since the rows were written still hold real savings. They
    # are reported, flagged as no longer present, and never silently dropped.
    merged.extend(
        {
            "label": row["rule"],
            "description": "This rule is no longer part of the proxy.",
            "answer": None,
            "env_key": None,
            "enabled": None,
            "retired": True,
            **row,
        }
        for row in measured.values()
    )
    result["rules"] = merged
    result["enabled"] = True
    return result


@router.get("/admin/api/requests/discover-optimizations")
async def request_log_discover_optimizations(
    request: Request,
    row_limit: int = DEFAULT_SCAN_ROW_LIMIT,
    since: float | None = None,
    until: float | None = None,
    min_requests: int = 2,
    family_limit: int = 50,
    settings: Settings = Depends(get_settings),
):
    """Cluster logged requests into recurring prompt families, on demand.

    Answers "which repeated request shapes are we paying for, and which are
    already answered locally" -- the drift the hand-maintained optimization
    rule list cannot report on itself. Purely observational: it proposes
    nothing and changes nothing about how any request is answered.

    Deliberately not cached and not scheduled. Every call is a fresh
    decompressing scan a human asked for, bounded by ``row_limit`` so the
    default returns in seconds on a large log; the ``scanned`` block in the
    response states what the bound actually covered.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    if row_limit > MAX_SCAN_ROW_LIMIT:
        raise HTTPException(
            status_code=422,
            detail=f"row_limit must not exceed {MAX_SCAN_ROW_LIMIT}",
        )
    # A decompressing scan of thousands of rows is seconds of blocking CPU;
    # on the event loop it would stall every proxied request for that long.
    result = await asyncio.to_thread(
        discover_families,
        store,
        row_limit=row_limit,
        since=since,
        until=until,
        min_requests=min_requests,
        family_limit=family_limit,
    )
    result["enabled"] = True
    result["capture_bodies"] = bool(settings.request_log_capture_bodies)
    return result


def _poll_busy_headers() -> dict[str, str]:
    """``x-mcc-busy: 1`` while the event loop is late, for the dashboard's polls.

    The same marker ``/health`` carries, on the two routes the page polls on a
    timer. The page waits twice as long before its next poll while it is
    present. Additive: a reader that does not know it sees the same answer.
    """

    if loop_health().snapshot().busy:
        return {BUSY_MARKER_HEADER: BUSY_MARKER_VALUE}
    return {}


@router.get("/admin/api/requests/pulse")
async def request_log_pulse(
    request: Request,
    response: Response,
    provider: str | None = None,
    model: str | None = None,
    status: str | None = None,
    endpoint: str | None = None,
    key: str | None = None,
    since: float | None = None,
    until: float | None = None,
    q: str | None = None,
    local: str | None = None,
    harness: str | None = None,
    session: str | None = None,
    folder: str | None = None,
    exit: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Cheap heartbeat for auto-refresh: row count and latest timestamp only.

    Polling this instead of ``/admin/api/requests/stats`` lets an idle
    dashboard detect "nothing changed" without paying for percentiles,
    breakdowns, or series buckets on every tick.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False}
    _validate_request_log_status(status)
    _validate_request_log_local(local)
    if is_search(q):
        filters: dict[str, Any] = {
            "provider": provider,
            "model": model,
            "status": status,
            "endpoint": endpoint,
            "key": key,
            "since": since,
            "until": until,
            "q": q,
            "local": local,
            "harness": harness,
            "session": session,
            "folder": folder,
            "exit": exit,
        }
        # 7.91.1: the search's one pass, and after it only the rows written
        # since -- not a full pass on every auto-refresh tick.
        result = await answer_from_search(
            request,
            store,
            filters,
            lambda matched: store.pulse(**filters, matched=matched),
        )
    else:
        result = await asyncio.to_thread(
            store.pulse,
            provider=provider,
            model=model,
            status=status,
            endpoint=endpoint,
            key=key,
            since=since,
            until=until,
            q=q,
            local=local,
            harness=harness,
            session=session,
            folder=folder,
            exit=exit,
        )
    result["enabled"] = True
    # How many requests are being served right now: one ``len`` under the
    # registry's lock, no query. ``None`` when the in-flight view is off. The
    # page's change detection compares ``total`` and ``last_ts`` only, so a
    # moving count never triggers a table refresh on its own.
    result["in_flight"] = inflight_count()
    # The writer's own state (8.86.1): a live auto-refreshing page is exactly
    # where a writer that stopped should become visible, and this payload is
    # already being polled. ``total``/``last_ts`` above are untouched. The
    # file sink's drop counters ride in the same object (8.86.13).
    result["request_log"] = {**store.writer_health(), "log_sink": log_sink_health()}
    response.headers.update(_poll_busy_headers())
    return result


@router.get("/admin/api/requests/in-flight")
async def request_log_in_flight(request: Request):
    """The requests this server is serving right now, oldest first.

    Read from the in-memory registry the capture fills on arrival and empties
    at finalize -- no database, no provider, no stack walk, so it is cheap
    enough to poll every few seconds and keeps working with the request log
    switched off. Counts, labels and phase stamps only: never a prompt, a
    reply, a header or a key (the key and proxy labels are the masked ones
    the attribution slots carry). ``limit`` bounds the rows described;
    ``total`` always counts them all. ``{"enabled": false}`` when
    ``REQUEST_INFLIGHT_ENABLED`` is off, the same shape ``pulse`` uses for a
    disabled log.
    """

    require_loopback_admin(request)
    limit = _bounded_query(request, "limit", DEFAULT_INFLIGHT_LIMIT, 1, 1_000)
    # ``JSONResponse`` directly, as ``/admin/api/tasks/stacks`` does: the
    # report is already nothing but JSON-native values, and FastAPI's encoder
    # pass would be the most expensive thing this route did.
    return JSONResponse(inflight_report(limit=limit), headers=_poll_busy_headers())


def _latency_window(days: int, since: float | None) -> tuple[float | None, str | None]:
    """Resolve the latency window, and which document it may be stored under.

    ``since`` is what the Analytics view sends: it has a window selector of
    its own and the panel must answer the same question as the cards above it.
    ``days`` is what the Models page sends -- nothing at all, in fact, because
    its default *is* the window the reasoning chips already measure over, and
    the two agreeing by construction is the point. ``days`` of zero or less
    means all time, which is the Analytics view's own opening selection.

    Only those two openings are stored on disk. A window a reader picked by
    hand is answered live, exactly as the cost breakdown decides it.
    """

    if since is not None:
        return (since, None)
    if days <= 0:
        return (None, LATENCY_ALL_TIME_ENTRY)
    window_days = min(days, 365)
    # Floored to the minute so two page loads seconds apart share a key --
    # the same reason the Models page floors its own reasoning window.
    return (
        float(int(time.time() - window_days * 86_400) // 60 * 60),
        LATENCY_DEFAULT_ENTRY if window_days == REASONING_MEASUREMENT_DAYS else None,
    )


def _latency_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The denominators a latency card may never be read without.

    ``attempts`` is every attempt in the window; ``ttft_measured`` is how many
    of them carry a first-token time at all. Every row written before 7.4.0
    carries none and there is no backfill, so a card that showed only the
    percentiles would imply it had measured hundreds of thousands of attempts
    when it had measured twelve.
    """

    return {
        "models": len({str(row["model_ref"]) for row in rows}),
        "attempts": sum(int(row["attempts"] or 0) for row in rows),
        "ttft_measured": sum(int(row["ttft_measured"] or 0) for row in rows),
        # The two minimums every generation rate in the page is decided by.
        # Declared once in ``core.generation_rate`` -- the same constants the
        # SQL applies per attempt -- and handed to the page with the data, so
        # the dashboard cannot hold a second, drifting copy (7.122.2).
        "generation_min_window_ms": GEN_MIN_WINDOW_MS,
        "generation_min_tokens": GEN_MIN_TOKENS,
        # PR-IO-2: preserve honest percentile provenance from rollups vs raw.
        "p50_source": (
            "histogram"
            if any(row.get("p50_source") == "histogram" for row in rows)
            else (
                "sampled"
                if any(row.get("p50_source") == "sampled" for row in rows)
                else "exact"
            )
        ),
    }


@router.get("/admin/api/requests/latency")
async def request_log_latency(
    request: Request,
    days: int = REASONING_MEASUREMENT_DAYS,
    since: float | None = None,
    settings: Settings = Depends(get_settings),
):
    """Per model and outcome: how long it took to say anything.

    Asked of ``request_attempts`` rather than of the rollup, because a model
    that *failed* never reaches a ``requests`` row and summing its latency
    into the rollup's buckets would file its time under the model that rescued
    the request. Failed attempts are their own outcome group here for the same
    reason -- "quick when it works, a minute when it does not" is the fact the
    question is about.

    Declared above ``/admin/api/requests/{request_id}`` and it has to stay
    there: FastAPI matches in declaration order, so the path-parameter route
    would otherwise answer this one with a 404 for a request id of "latency".

    Measured at 3.3 s cold on a 4.5 GB log whose every attempt row predates
    the measurement, so the two windows the dashboard opens with are kept on
    disk the way the cost breakdown is: answered instantly from the stored
    document, marked ``stale`` while a fresh one is computed off the request
    path. The all-time document (F-DB-6a) starts a recomputation at most once a
    minute: its key is the log's data mark, which moves on every insert, and a
    changed key younger than ``ANALYTICS_MAX_AGE_SECONDS`` is served as it
    stands with ``stale: true`` and ``refreshing: false`` -- ``computed_at``
    says when it was computed, so the answer's freshness is visible and never
    more than a minute behind a recomputation. A derived document is computed
    with ``fresh=True``, past the store's five-second cache: its key carries
    the data mark, so rows from an older mark must never be filed under a newer
    key. A window a reader picked by hand is answered live and keeps the
    five-second cache.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    window, entry = _latency_window(days, since)
    if store is None:
        return {
            "enabled": False,
            "rows": [],
            "window_since": window,
            **_latency_totals([]),
        }

    # R21: the data mark the derived document is keyed on is read inside the
    # SAME read snapshot as the rows (snapshot_mark), so the stored key names
    # the snapshot its rows were computed from -- never a mark read beside it.
    snapshot_mark: list[str] = []

    def compute(*, fresh: bool = False) -> dict[str, Any]:
        if fresh:
            rows = store.latency_by_model(
                since=window, fresh=True, snapshot_mark=snapshot_mark
            )
        else:
            rows = store.latency_by_model(since=window, fresh=fresh)
        return {"rows": rows, **_latency_totals(rows)}

    latency_rollup_backed = await asyncio.to_thread(
        store.panel_rollup_backed, "latency", since=window
    )
    if entry is None:
        result = await asyncio.to_thread(compute)
        result["stale"] = False
    else:
        key = await asyncio.to_thread(latency_by_model_cache_key, store, since=window)
        # PR-IO-2 (6A): stop using min_age_seconds=0.0 on LATENCY_DEFAULT_ENTRY
        # when un-backed. Raw fallbacks share ANALYTICS_MAX_AGE_SECONDS (900 s);
        # rollup-backed reads (< 10 ms) refresh at most every 60 s.
        result = await cached_payload_async(
            entry,
            key=key,
            compute=lambda: compute(fresh=True),
            key_of=lambda _payload: (
                latency_by_model_cache_key_from_mark(snapshot_mark[-1], since=window)
                if snapshot_mark
                else key
            ),
            min_age_seconds=(
                REQUESTS_ROLLUP_MAX_AGE_SECONDS
                if latency_rollup_backed
                else ANALYTICS_MAX_AGE_SECONDS
            ),
        )
    result["enabled"] = True
    result["rollup_backed"] = latency_rollup_backed
    result["window_since"] = window
    return result


@router.get("/admin/api/requests/in-loop")
async def request_log_in_loop(
    request: Request,
    days: int = REASONING_MEASUREMENT_DAYS,
    since: float | None = None,
    settings: Settings = Depends(get_settings),
):
    """Per model: how many in-loop turns ended with text and no tool call.

    The Models page's "it said it would keep reading and stopped" counter, and
    it is fetched beside the page rather than folded into it -- the same
    decision ``/admin/api/requests/latency`` records, for the same reason: the
    page's payload is digested against a pinned equality baseline, and a
    readout that changes with every logged request has no business moving it.
    ``loadModelsView`` asks for both at once, so the extra call costs no wall
    clock, and a failure leaves the page intact with one chip missing.

    Declared above ``/admin/api/requests/{request_id}``, like its siblings: a
    request id of "in-loop" would otherwise be answered by the detail route.

    The derivation is :meth:`RequestLogStore.in_loop_text_only_by_model`'s, and
    the answer carries its own denominators -- a count of stops with no count
    of the turns they came out of cannot say whether a model stops often or
    was simply never in a loop.
    """

    require_loopback_admin(request)
    window_days = max(1, min(int(days), 90))
    window = (
        since
        if since is not None
        else int(time.time() - window_days * 86_400) // 60 * 60
    )
    result: dict[str, Any] = {
        "enabled": False,
        "days": window_days,
        "window_since": float(window),
        "rows": [],
        "models": 0,
        "in_loop_turns": 0,
        "text_only_turns": 0,
        "unmeasured_turns": 0,
    }
    store = await _request_log_store_or_none(settings)
    if store is None:
        return result
    rows = await asyncio.to_thread(store.in_loop_text_only_by_model, since=window)
    result["rows"] = rows
    result["enabled"] = True
    result["models"] = len(rows)
    result["in_loop_turns"] = sum(int(row["in_loop_turns"]) for row in rows)
    result["text_only_turns"] = sum(int(row["text_only_turns"]) for row in rows)
    result["unmeasured_turns"] = sum(int(row["unmeasured_turns"]) for row in rows)
    return result


@router.get("/admin/api/requests/harness-usage")
async def request_log_harness_usage(
    request: Request,
    days: int = 7,
    settings: Settings = Depends(get_settings),
):
    """Which coding agents have been talking to this proxy lately.

    Declared above ``/admin/api/requests/{request_id}``, and it has to stay
    there: FastAPI matches routes in declaration order, so the path-parameter
    route would otherwise swallow this one and answer 404 for a request id of
    "harness-usage".

    A disabled store answers ``enabled: False`` with an empty body rather than
    a 404 or a 500, like its siblings -- the card is an optional read, and a
    dashboard that has request logging switched off should render it empty
    instead of showing an error the user cannot act on.
    """
    require_loopback_admin(request)
    window_days = max(1, min(int(days), 90))
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False, "days": window_days, "counts": {}, "labels": {}}
    since = time.time() - window_days * 86_400
    counts = await asyncio.to_thread(store.harness_usage, since=since)
    return {
        "enabled": True,
        "days": window_days,
        "counts": counts,
        "labels": _harness_labels(counts),
    }


@router.get("/admin/api/tool-catalogues/requests")
async def request_log_tool_carriers(
    request: Request,
    name: str,
    limit: int = 25,
    settings: Settings = Depends(get_settings),
):
    """Which logged requests carried a tool of this name, newest first.

    Answered from the tool-catalogue tables the writer fills since 7.40.0, so
    a request logged before then is never listed: its tools were not recorded.
    Names and hashes only -- a tool's definition is never part of the answer.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False, "name": name, "rows": []}
    result = await asyncio.to_thread(store.requests_carrying_tool, name, limit=limit)
    return {"enabled": True, **result}


#: Why the folder backfill cannot run, in the words the Request log card shows.
_ORIGIN_BACKFILL_LOG_OFF = "The request log is off, so there are no rows to fill in."
_ORIGIN_BACKFILL_FOLDER_OFF = (
    "Folder capture is off (REQUEST_LOG_CAPTURE_FOLDER=false), so older rows "
    "are not given one either."
)


@router.get("/admin/api/requests/origin-backfill")
async def origin_backfill_status(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """What the explicit folder backfill has done. No database walk.

    Declared before ``/admin/api/requests/{request_id}``, which would otherwise
    read ``origin-backfill`` as a request id.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {"enabled": False, "reason": _ORIGIN_BACKFILL_LOG_OFF}
    if not settings.request_log_capture_folder:
        return {"enabled": False, "reason": _ORIGIN_BACKFILL_FOLDER_OFF}
    status = await asyncio.to_thread(store.origin_backfill_status)
    return {"enabled": True, **status}


@router.post("/admin/api/requests/origin-backfill")
async def start_origin_backfill(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Fill ``project_dir`` for older rows from their stored prompts, once asked.

    Never automatic. It only fills a NULL folder on a row of a harness whose
    prompt names one, on the request log's writer thread between requests, and
    a second press continues an interrupted walk. It deletes nothing and
    overwrites nothing that was already recorded, and it refuses when the
    operator has turned folder capture off: a setting that keeps new rows empty
    must keep old rows empty too.
    """
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        raise HTTPException(status_code=409, detail=_ORIGIN_BACKFILL_LOG_OFF)
    if not settings.request_log_capture_folder:
        raise HTTPException(status_code=409, detail=_ORIGIN_BACKFILL_FOLDER_OFF)
    status = await asyncio.to_thread(store.request_origin_backfill)
    return {"enabled": True, **status}


#: How long a search-index coverage count is reused (7.92.0; five minutes
#: since 8.86.8). It is a status metric -- how much of the log a search
#: answers without reading stored bodies -- and a value a few minutes old is
#: the same value to whoever reads it. The page asks for it every time the
#: Requests view opens and every two seconds while a build runs, so the floor
#: is what stops a status line from costing a full count per visit: since
#: 8.86.7 one count on the owner's log takes about 3 s and reads about
#: 0.43 GB, and the 30 s floor this used to have re-ran the whole count on
#: every visit half a minute apart, and every 30 s for the length of a build
#: (~14 MB/s of disk reads for a number that had not moved). A count is also
#: reused for ``SEARCH_COVERAGE_AGE_FACTOR`` times as long as it took, which
#: matters on a log where one takes tens of seconds: a 28 s count on a
#: 550,000-row log is held 280 s by that factor alone. A finished build still
#: forces the next answer to be counted (``fresh_after`` below), so the line
#: after a build is exact; during one, the percentage and ETA come from the
#: live status, so only the trailing coverage phrase waits on this window.
SEARCH_COVERAGE_MAX_AGE_SECONDS = 300.0
SEARCH_COVERAGE_AGE_FACTOR = 10.0
#: ``(started_monotonic, started_wall, future, epoch)`` per store id.
_search_coverage: dict[int, tuple[float, float, asyncio.Future[Any], int]] = {}
#: Invalidation epoch for the cached counts (S1, owner Q24): Clear log bumps
#: it, so a count started before the clear is fenced off -- its entry no
#: longer matches the current epoch and cannot be reused, and its late
#: failure cannot pop an entry created after the clear.
_search_coverage_epoch = 0


def _invalidate_search_coverage(store: RequestLogStore | None) -> None:
    """Drop the cached coverage count for ``store`` and fence off counts in flight (S1).

    Clear log removes every request row, so a count of the rows the index
    covered describes a log that no longer exists. Bumping the epoch makes
    any count that was already running when the clear committed unusable and
    keeps its outcome (a result or a failure) from replacing what the next
    count establishes. Ordinary background reads keep the five-minute reuse.
    """

    global _search_coverage_epoch
    _search_coverage_epoch += 1
    if store is not None:
        _search_coverage.pop(id(store), None)


def _discard_search_coverage_entry(store_id: int, future: asyncio.Future[Any]) -> None:
    """Forget ``store_id``'s entry only while it is still ``future``.

    A count started before an invalidation that fails later must not pop the
    entry a newer count stored in its place.
    """

    entry = _search_coverage.get(store_id)
    if entry is not None and entry[2] is future:
        _search_coverage.pop(store_id, None)


def _last_search_coverage(store: RequestLogStore) -> dict[str, int] | None:
    """The last finished coverage count, however old; None if there is none.

    For the Build and Pause answers: the page paints the line from them and,
    once paused, asks nothing more, so the line keeps what the index covers
    without a button press waiting for a count.
    """

    entry = _search_coverage.get(id(store))
    if entry is None or entry[3] != _search_coverage_epoch:
        return None
    future = entry[2]
    if not future.done() or future.cancelled() or future.exception() is not None:
        return None
    return future.result()[0]


def _timed_coverage(store: RequestLogStore) -> tuple[dict[str, int] | None, float]:
    started = time.perf_counter()
    coverage = store.search_index_coverage()
    return coverage, time.perf_counter() - started


async def _search_index_coverage(
    store: RequestLogStore, *, fresh_after: float | None = None
) -> dict[str, int] | None:
    """The index's coverage, counted again only once the last count is old enough.

    On the search pool, never the default executor: it is a read of every
    row, like a search's. Callers that arrive while a count runs share it.
    ``fresh_after`` (a wall-clock time, the build's finish) makes a count
    that started before it too old: the page stops asking once a build is
    done, so the first answer after that must already be the final count.
    A count from before an invalidation (a different epoch) is never reused.
    """

    now = time.monotonic()
    epoch = _search_coverage_epoch
    store_id = id(store)
    entry = _search_coverage.get(store_id)
    if entry is not None and entry[3] != epoch:
        # Started before Clear log: fenced off, counted again below.
        _search_coverage.pop(store_id, None)
        entry = None
    if entry is not None:
        started, started_wall, future, _entry_epoch = entry
        reuse = not future.done()
        if not reuse and not future.cancelled() and future.exception() is None:
            _coverage, seconds = future.result()
            max_age = max(
                SEARCH_COVERAGE_MAX_AGE_SECONDS, SEARCH_COVERAGE_AGE_FACTOR * seconds
            )
            reuse = now - started < max_age and (
                fresh_after is None or started_wall >= fresh_after
            )
        if reuse:
            try:
                return (await asyncio.shield(future))[0]
            except Exception:
                _discard_search_coverage_entry(store_id, future)
                return None
    future = run_on_search_pool(_timed_coverage, store)
    # Checked before storing: no await between capturing the epoch and this
    # line, and an epoch that moved means the count this entry would carry
    # was launched for log contents that were invalidated since.
    if _search_coverage_epoch == epoch:
        _search_coverage[store_id] = (now, time.time(), future, epoch)
    try:
        return (await asyncio.shield(future))[0]
    except Exception:
        # A count that failed (the log busy, the index unreadable) says
        # nothing; the page shows the build state without it.
        _discard_search_coverage_entry(store_id, future)
        return None


@router.get("/admin/api/requests/search-index")
async def search_index_status(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """What the request log's search index covers, and the build if one runs (7.92.0).

    Declared before ``/admin/api/requests/{request_id}``, which would otherwise
    read ``search-index`` as a request id. ``coverage`` is how many requests a
    search answers without reading their stored bodies, of all of them.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        return {
            "enabled": False,
            "available": False,
            "reason": _ORIGIN_BACKFILL_LOG_OFF,
        }
    status = await asyncio.to_thread(store.search_index_status)
    finished = status.get("finished_at") if status.get("state") == "done" else None
    coverage = (
        await _search_index_coverage(
            store, fresh_after=float(finished) if finished else None
        )
        if status.get("available")
        else None
    )
    return {"enabled": True, **status, "coverage": coverage}


@router.post("/admin/api/requests/search-index/build")
async def start_search_index_build(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Index every request already logged, so searches stop reading their bodies.

    Never automatic (new requests are indexed as they are written). It runs on
    the request log's writer thread between requests and between searches, in
    small steps, and continues after a pause or a restart from where it
    stopped. It changes nothing in the log itself: the index is a file of its
    own beside it.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        raise HTTPException(status_code=409, detail=_ORIGIN_BACKFILL_LOG_OFF)
    status = await asyncio.to_thread(store.request_search_index_build)
    if not status.get("available"):
        raise HTTPException(status_code=409, detail=status.get("reason"))
    coverage = _last_search_coverage(store)
    _search_coverage.pop(id(store), None)
    return {"enabled": True, **status, "coverage": coverage}


@router.post("/admin/api/requests/search-index/pause")
async def pause_search_index_build(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Pause a running build; "Build search index" continues it."""

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        raise HTTPException(status_code=409, detail=_ORIGIN_BACKFILL_LOG_OFF)
    status = await asyncio.to_thread(store.pause_search_index_build)
    return {"enabled": True, **status, "coverage": _last_search_coverage(store)}


@router.post("/admin/api/requests/history-conversion/pause")
async def pause_history_conversion(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Pause the background conversion of the request log's history (7.93.0).

    It runs by itself between requests (storing prompts as chunks, handing
    freed space back to the disk); a pause holds across restarts until
    Continue. Nothing converted so far changes. Declared before
    ``/admin/api/requests/{request_id}``.
    """

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        raise HTTPException(status_code=409, detail=_ORIGIN_BACKFILL_LOG_OFF)
    return await asyncio.to_thread(store.pause_history_conversion)


@router.post("/admin/api/requests/history-conversion/continue")
async def continue_history_conversion(
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Continue a paused history conversion from where it stopped (7.93.0)."""

    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    if store is None:
        raise HTTPException(status_code=409, detail=_ORIGIN_BACKFILL_LOG_OFF)
    return await asyncio.to_thread(store.continue_history_conversion)


@router.get("/admin/api/requests/{request_id}")
async def get_request_log_entry(
    request_id: str,
    request: Request,
    settings: Settings = Depends(get_settings),
):
    """Return one request log row with full (uncapped) bodies."""
    require_loopback_admin(request)
    store = await _request_log_store_or_none(settings)
    row = (
        await asyncio.to_thread(store.get_request, request_id)
        if store is not None
        else None
    )
    if row is None:
        raise HTTPException(status_code=404, detail="Request log entry not found")
    row["endpoint_routing"] = request_endpoint_routing(row)
    return row


@router.delete("/admin/api/requests")
async def clear_request_log(
    request: Request,
    confirm: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Delete every persisted request log row. Irreversible; see the guard."""
    require_loopback_admin(request)
    require_destructive_admin_confirmation(
        request, confirm, REQUEST_LOG_CLEAR_CONFIRMATION
    )
    store = await _request_log_store_or_none(settings)
    cleared = await asyncio.to_thread(store.clear) if store is not None else 0
    # The cached Analytics answers describe rows that no longer exist.
    recent_analytics().clear()
    forget_request_log_derived()
    # So do the rows a search matched; one still waited for reads again.
    if store is not None:
        search_jobs().forget(store)
    # S1 (owner Q24): the cached search-index coverage count described the
    # previous rows; drop it and fence off a count already running
    # (coordinated with the R23 memo reset inside store.clear()).
    _invalidate_search_coverage(store)
    return {"cleared": cleared}


@router.delete("/admin/api/requests/image-descriptions")
async def clear_image_descriptions(
    request: Request,
    confirm: str | None = None,
    settings: Settings = Depends(get_settings),
):
    """Forget every description describe mode has cached. Keeps the pictures.

    The cache key is the image's own content, so a description never goes
    stale on its own and nothing here is routine maintenance. It exists for
    the two cases where an operator genuinely wants them gone: a better vision
    model has been configured and the old descriptions no longer represent
    what it would say, or a bad one wrote nonsense into the log. The next
    request carrying an already-seen image pays for a fresh description.
    """
    require_loopback_admin(request)
    require_destructive_admin_confirmation(
        request, confirm, IMAGE_DESCRIPTION_CLEAR_CONFIRMATION
    )
    store = await _request_log_store_or_none(settings)
    cleared = (
        await asyncio.to_thread(store.clear_image_descriptions)
        if store is not None
        else 0
    )
    return {"cleared": cleared}


@router.get("/admin/api/version")
async def read_version(request: Request):
    """Running version now, plus the latest published release when it is known.

    Answers from the release cache without waiting on the network (F-SW-5).
    The first call of a process, or one after the cache's 6-hour TTL, used to
    await a GitHub fetch -- 2.37 s in the dead-proxy probe -- while also doing
    the running-version metadata lookup, the desktop-app receipt read and the
    settings read on the event loop. Those reads now run on a worker, the
    answer is built from the cache as it stands, and a stale cache starts one
    background refresh. ``latest`` is null until a release has actually been
    fetched; the running version is never reported as the latest.
    """

    require_loopback_admin(request)
    status = await get_release_status_cached()
    return status.as_dict()


@router.post("/admin/api/version/check")
async def check_version(request: Request):
    """Re-query the release feed, bypassing the cached result."""
    require_loopback_admin(request)
    status = await get_release_status(force=True)
    return status.as_dict()


@router.post("/admin/api/version/upgrade")
async def upgrade_version(
    request: Request,
    background_tasks: BackgroundTasks,
    services: ApiServices = Depends(get_services),
):
    """Install the latest release, then restart into the new process.

    The response is committed before the background restart request runs, so
    the dashboard can enter its reconnect state instead of losing the request
    which initiated the update.

    ``no_restart`` in the body says the caller owns the restart. Only the
    desktop app sends it, and only because it is the process watching: it has a
    ten-second tick, a health probe and a spawn, and it starts the new server
    itself on the first tick after the installer finishes. Without it the
    update helper restarts, which is what a dashboard in a browser tab still
    needs. Read defensively -- an absent, null or non-boolean value means the
    old behaviour, because a body that cannot be understood must not silently
    leave a machine with no server.
    """
    require_loopback_admin(request)
    body: Any = {}
    with suppress(ValueError, UnicodeDecodeError):
        body = await request.json()
    no_restart = bool(body.get("no_restart")) if isinstance(body, dict) else False
    result = await perform_upgrade(no_restart=no_restart)
    payload = result.as_dict()
    payload["restart_required"] = result.ok
    payload["automatic_restart"] = result.ok
    if result.ok:
        background_tasks.add_task(services.admin.request_process_restart)
    return payload
