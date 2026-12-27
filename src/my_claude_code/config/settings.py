"""Flat application settings schema loaded by Pydantic Settings."""

import os
from functools import lru_cache
from itertools import pairwise
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from pydantic import (
    AliasChoices,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from .constants import (
    ADMIN_DENSITY_DEFAULT,
    ADMIN_DENSITY_VALUES,
    ADMIN_DESIGN_DEFAULT,
    ADMIN_DESIGN_VALUES,
    ADMIN_MODE_DEFAULT,
    ADMIN_MODE_VALUES,
    ADMIN_THEME_DEFAULT,
    ADMIN_THEME_VALUES,
    ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
    ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    ANTIGRAVITY_CLIENT_IDENTITY_DEFAULT,
    ANTIGRAVITY_CLIENT_PROFILE_DEFAULT,
    ANTIGRAVITY_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    CATALOGUE_FETCH_TIMEOUT_SECONDS,
    CHAT_AUDIO_FALLBACK_MODE_DEFAULT,
    CHAT_AUDIO_FALLBACK_MODES,
    CHAT_PDF_FALLBACK_MODE_DEFAULT,
    CHAT_PDF_FALLBACK_MODES,
    CHAT_STRUCTURED_REASONING_DEFAULT,
    CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE,
    CHATGPT_OAUTH_SERVICE_TIER_ALIASES,
    CHATGPT_OAUTH_SERVICE_TIER_DEFAULT,
    CHATGPT_OAUTH_SERVICE_TIER_VALUES,
    CHATGPT_OAUTH_SESSION_AFFINITY_DEFAULT,
    CHATGPT_OAUTH_WEBSEARCH_ENABLED_DEFAULT,
    COMMANDCODE_SESSION_IDENTITY_DEFAULT,
    COST_ESTIMATION_MODE_DEFAULT,
    COST_SOURCE_LITELLM_ENABLED_DEFAULT,
    CREDENTIAL_LOCKOUT_TIERS_DEFAULT,
    CREDENTIAL_MODEL_BENCH_ESCALATION_DEFAULT,
    DESCRIBE_CONCURRENCY_DEFAULT,
    DESCRIBE_CONCURRENCY_MAX,
    DESCRIBE_CONCURRENCY_MIN,
    DESKTOP_ACTIVATION_POLL_SECONDS_DEFAULT,
    DESKTOP_ADMIN_REQUEST_TIMEOUT_DEFAULT,
    DESKTOP_BUSY_GRACE_SECONDS_DEFAULT,
    DESKTOP_FOREIGN_GRACE_SECONDS_DEFAULT,
    DESKTOP_HEALTH_CHECK_INTERVAL_DEFAULT,
    DESKTOP_HEALTH_FAILURE_THRESHOLD_DEFAULT,
    DESKTOP_HEALTH_POLL_SECONDS_DEFAULT,
    DESKTOP_HEALTH_PROBE_TIMEOUT_DEFAULT,
    DESKTOP_HEALTH_PROBE_TIMEOUTS_DEFAULT,
    DESKTOP_RECONNECT_RESTATUS_SECONDS_DEFAULT,
    DESKTOP_SERVER_START_RETRIES_DEFAULT,
    DESKTOP_SERVER_START_TIMEOUT_DEFAULT,
    DESKTOP_START_BACKOFF_SECONDS_DEFAULT,
    DESKTOP_STATUS_WALL_SECONDS_DEFAULT,
    DESKTOP_TICK_SECONDS_DEFAULT,
    DESKTOP_WINDOW_HEIGHT_DEFAULT,
    DESKTOP_WINDOW_WIDTH_DEFAULT,
    FACT_TTL_SECONDS_MAX,
    FACT_TTL_SECONDS_MIN,
    FAILURE_KIND_NAMES,
    FALLBACK_ATTEMPT_SHARE_FLOOR_DEFAULT,
    FALLBACK_BEHAVIOR_DEFAULT,
    FALLBACK_BENCH_ENABLED_DEFAULT,
    FALLBACK_COOLDOWN_STEP_OVER_FLOOR_DEFAULT,
    FALLBACK_EJECT_AFTER_FAILURES_DEFAULT,
    FALLBACK_EJECT_FAILURE_RATE_DEFAULT,
    FALLBACK_EJECT_MIN_SAMPLES_DEFAULT,
    FALLBACK_EJECT_SECONDS_DEFAULT,
    FALLBACK_EJECT_WINDOW_DEFAULT,
    FALLBACK_END_CLEANLY_AFTER_COMMIT_DEFAULT,
    FALLBACK_FIRST_TOKEN_TIMEOUT_DEFAULT,
    FALLBACK_ON_REASONING_ONLY_DEFAULT,
    FALLBACK_REASONING_ANSWER_TIMEOUT_DEFAULT,
    FALLBACK_RESUME_AFTER_COMMIT_DEFAULT,
    FALLBACK_RETRY_FIRST_DEFAULT,
    FALLBACK_SKIP_KINDS_DEFAULT,
    FALLBACK_STALL_TIMEOUT_DEFAULT,
    FALLBACK_TOTAL_TIMEOUT_DEFAULT,
    HEALTH_BUSY_LAG_MS_DEFAULT,
    HEALTH_HEARTBEAT_INTERVAL_MS_DEFAULT,
    HTTP_CONNECT_TIMEOUT_DEFAULT,
    IMAGE_DETAIL_DEFAULT,
    IMAGE_DETAIL_NAMES,
    IMAGE_JPEG_QUALITY_DEFAULT,
    IMAGE_MAX_LONG_EDGE_DEFAULT,
    INFERRED_FACT_TTL_SECONDS_DEFAULT,
    LITELLM_CACHE_TTL_SECONDS_DEFAULT,
    LITELLM_CACHE_TTL_SECONDS_MAX,
    LITELLM_CACHE_TTL_SECONDS_MIN,
    LITELLM_FETCH_TIMEOUT_SECONDS_DEFAULT,
    LITELLM_FETCH_TIMEOUT_SECONDS_MAX,
    LITELLM_FETCH_TIMEOUT_SECONDS_MIN,
    MARKETPLACE_PUBLIC_MARKET_DEFAULT,
    MAX_OUTPUT_TOKENS_CEILING,
    MAX_OUTPUT_TOKENS_CONTEXT_FLOOR,
    MAX_OUTPUT_TOKENS_CONTEXT_MARGIN,
    MAX_OUTPUT_TOKENS_FLOOR,
    MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT,
    MCC_MCP_ALLOWED_INPUT_DIRS_DEFAULT,
    MCC_MCP_ALLOWED_OUTPUT_DIRS_DEFAULT,
    MCP_MEDIA_APPS_DEFAULT,
    MEDIA_APPROXIMATE_PARAM_MAPPING_DEFAULT,
    MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES_DEFAULT,
    MEDIA_MCP_HTTP_ENABLED_DEFAULT,
    MEDIA_PARAM_RECOVERY_MODE_DEFAULT,
    MEDIA_PARAM_RECOVERY_MODES,
    MEDIA_RETRY_AMBIGUOUS_POST_DEFAULT,
    MEDIA_UPLOAD_MAX_MB_DEFAULT,
    MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT,
    MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT,
    MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
    MISTRAL_VIBE_REGION_DEFAULT,
    MODEL_DISCOVERY_CATALOG_SUPPLEMENT_DEFAULT,
    MODEL_DISCOVERY_REFRESH_SECONDS_DEFAULT,
    MODEL_METADATA_LITELLM_ENABLED_DEFAULT,
    MODEL_METADATA_OPENROUTER_LIVE_DEFAULT,
    MODEL_PROBE_NEW_MODELS_DEFAULT,
    MODEL_VISIBILITY_ALLOW_DEFAULT,
    MODEL_VISIBILITY_DENY_DEFAULT,
    MODELS_DEV_CACHE_TTL_SECONDS_DEFAULT,
    MODELS_DEV_CACHE_TTL_SECONDS_MAX,
    MODELS_DEV_CACHE_TTL_SECONDS_MIN,
    MODELS_DEV_FETCH_TIMEOUT_SECONDS_DEFAULT,
    MODELS_DEV_FETCH_TIMEOUT_SECONDS_MAX,
    MODELS_DEV_FETCH_TIMEOUT_SECONDS_MIN,
    OPENCODE_CLIENT_AI_SDK_VERSION_DEFAULT,
    OPENCODE_CLIENT_IDENTITY_CHOICES,
    OPENCODE_CLIENT_IDENTITY_DEFAULT,
    OPENCODE_CLIENT_RUNTIME_DEFAULT,
    OPENCODE_CLIENT_VERSION_DEFAULT,
    OPENCODE_FREE_TIER_CREDENTIAL_DEFAULT,
    OPENCODE_FREE_TIER_MODELS_DEFAULT,
    PROMPT_CACHE_TTL_DEFAULT,
    PROMPT_CACHE_TTL_TIER_DEFAULT,
    PROVIDER_RATE_LIMIT_DEFAULT,
    PROVIDER_RATE_WINDOW_DEFAULT,
    PROVIDER_RETRY_ATTEMPTS_DEFAULT,
    PROVIDER_RETRY_BACKOFF_BASE_SECONDS_DEFAULT,
    PROVIDER_RETRY_BACKOFF_JITTER_SECONDS_DEFAULT,
    PROVIDER_RETRY_BACKOFF_MAX_SECONDS_DEFAULT,
    PROXY_CANDIDATE_BULK_MAX_DEFAULT,
    PROXY_CANDIDATE_BULK_MAX_MAX,
    PROXY_CANDIDATE_BULK_MAX_MIN,
    PROXY_CANDIDATES_MAX_DEFAULT,
    PROXY_CANDIDATES_MAX_MAX,
    PROXY_CANDIDATES_MAX_MIN,
    PROXY_CHAIN_MAX_ENTRIES_DEFAULT,
    PROXY_CHECK_CONFIRM_ATTEMPTS_DEFAULT,
    PROXY_CHECK_CONFIRM_ATTEMPTS_MAX,
    PROXY_CHECK_CONFIRM_ATTEMPTS_MIN,
    PROXY_CHECK_CONFIRM_SPACING_SECONDS_DEFAULT,
    PROXY_CHECK_CONFIRM_SPACING_SECONDS_MAX,
    PROXY_CHECK_CONFIRM_SPACING_SECONDS_MIN,
    PROXY_CHECK_ENABLED_DEFAULT,
    PROXY_CHECK_EXIT_IP_URL_DEFAULT,
    PROXY_CHECK_INTERVAL_MINUTES_DEFAULT,
    PROXY_CHECK_INTERVAL_MINUTES_MAX,
    PROXY_CHECK_INTERVAL_MINUTES_MIN,
    PROXY_CHECK_LINK_GUARD_DEFAULT,
    PROXY_CHECK_MAX_CONCURRENCY_DEFAULT,
    PROXY_CHECK_MAX_CONCURRENCY_MAX,
    PROXY_CHECK_MAX_CONCURRENCY_MIN,
    PROXY_CHECK_SLOW_MS_DEFAULT,
    PROXY_CHECK_SLOW_MS_MAX,
    PROXY_CHECK_SLOW_MS_MIN,
    PROXY_CHECK_TIMEOUT_SECONDS_DEFAULT,
    PROXY_CHECK_TIMEOUT_SECONDS_MAX,
    PROXY_CHECK_TIMEOUT_SECONDS_MIN,
    PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT,
    PROXY_CONNECT_TIMEOUT_SECONDS_MAX,
    PROXY_CONNECT_TIMEOUT_SECONDS_MIN,
    PROXY_COOLDOWN_MAX_SECONDS_DEFAULT,
    PROXY_COOLDOWN_MAX_SECONDS_MAX,
    PROXY_COOLDOWN_MAX_SECONDS_MIN,
    PROXY_COOLDOWN_SECONDS_DEFAULT,
    PROXY_COOLDOWN_SECONDS_MAX,
    PROXY_COOLDOWN_SECONDS_MIN,
    PROXY_FEED_MAX_DEFAULT,
    PROXY_FEED_MAX_MAX,
    PROXY_FEED_MAX_MIN,
    PROXY_FEED_REFRESH_ENABLED_DEFAULT,
    PROXY_FEED_REFRESH_MINUTES_DEFAULT,
    PROXY_FEED_REFRESH_MINUTES_MAX,
    PROXY_FEED_REFRESH_MINUTES_MIN,
    PROXY_FEED_TIMEOUT_SECONDS_DEFAULT,
    PROXY_FEED_TIMEOUT_SECONDS_MAX,
    PROXY_FEED_TIMEOUT_SECONDS_MIN,
    PROXY_FETCH_CHECK_DEPTH_DEFAULT,
    PROXY_FETCH_CHECK_DEPTH_NAMES,
    PROXY_FETCH_CONCURRENCY_MODE_DEFAULT,
    PROXY_FETCH_CONCURRENCY_MODE_NAMES,
    PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_DEFAULT,
    PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_MAX,
    PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_MIN,
    PROXY_FETCH_PERSIST_INTERVAL_SECONDS_DEFAULT,
    PROXY_FETCH_PERSIST_INTERVAL_SECONDS_MAX,
    PROXY_FETCH_PERSIST_INTERVAL_SECONDS_MIN,
    PROXY_FETCH_TEST_CONCURRENCY_DEFAULT,
    PROXY_FETCH_TEST_CONCURRENCY_MAX,
    PROXY_FETCH_TEST_CONCURRENCY_MIN,
    PROXY_HEALTH_REPROBE_ENABLED_DEFAULT,
    PROXY_KEEPALIVE_SECONDS_DEFAULT,
    PROXY_KEEPALIVE_SECONDS_MAX,
    PROXY_KEEPALIVE_SECONDS_MIN,
    PROXY_MAX_LIVE_FAILURES_DEFAULT,
    PROXY_MAX_LIVE_FAILURES_MAX,
    PROXY_MAX_LIVE_FAILURES_MIN,
    PROXY_MAX_OPEN_LEGS_DEFAULT,
    PROXY_MAX_OPEN_LEGS_MAX,
    PROXY_MAX_OPEN_LEGS_MIN,
    PROXY_MAX_SWITCHES_PER_REQUEST_DEFAULT,
    PROXY_MAX_SWITCHES_PER_REQUEST_MAX,
    PROXY_MAX_SWITCHES_PER_REQUEST_MIN,
    PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_DEFAULT,
    PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_MAX,
    PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_MIN,
    PROXY_ORDER_RESORT_MINUTES_DEFAULT,
    PROXY_ORDER_RESORT_MINUTES_MAX,
    PROXY_ORDER_RESORT_MINUTES_MIN,
    PROXY_REACHABILITY_TIERS_DEFAULT,
    PROXY_RUNNER_PORTS_DEFAULT,
    RATE_LIMIT_COOLDOWN_MAX_SECONDS_DEFAULT,
    RATE_LIMIT_COOLDOWN_MODE_DEFAULT,
    RATE_LIMIT_COOLDOWN_MODE_NAMES,
    RATE_LIMIT_COOLDOWN_SECONDS_DEFAULT,
    RATE_LIMIT_ROUTES_AROUND_MODEL_DEFAULT,
    RC_ALLOWED_DIRS_DEFAULT,
    RC_CLOUDFLARE_BINARY_DEFAULT,
    RC_CLOUDFLARE_PUBLIC_HOSTNAME_DEFAULT,
    RC_CLOUDFLARE_TUNNEL_TOKEN_DEFAULT,
    RC_ENABLED_DEFAULT,
    RC_MAX_SESSIONS_DEFAULT,
    RC_MESSAGING_ALERTS_DEFAULT,
    RC_PERMISSION_MODE_DEFAULT,
    RC_PERMISSION_MODE_VALUES,
    RC_SESSION_SECRET_DEFAULT,
    RC_TAILSCALE_BINARY_DEFAULT,
    RC_TAILSCALE_HOSTNAME_DEFAULT,
    RC_TUNNEL_MODE_DEFAULT,
    RC_TUNNEL_MODE_VALUES,
    REASONING_ADAPTIVE_CHOICES,
    REASONING_ADAPTIVE_DEFAULT,
    REASONING_ANSWER_FLOOR_MAX,
    REASONING_EFFORT_BUDGET_RATIOS_DEFAULT,
    REQUEST_LOG_COMPRESSION_LEVEL_DEFAULT,
    REQUEST_LOG_IMAGE_MAX_PIXELS_DEFAULT,
    REQUEST_LOG_LADDER_BODY_MAX_CHARS_DEFAULT,
    REQUEST_LOG_MAX_ROWS_DEFAULT,
    REQUEST_LOG_QUEUE_MAX_SIZE_DEFAULT,
    REQUEST_LOG_TEXT_MAX_CHARS_DEFAULT,
    REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS_DEFAULT,
    REQUEST_LOG_WIRE_BODY_MAX_CHARS_DEFAULT,
    REQUEST_WATCHDOG_ENABLED_DEFAULT,
    REQUEST_WATCHDOG_INTERVAL_SECONDS_DEFAULT,
    REQUEST_WATCHDOG_LOG_MAX_MB_DEFAULT,
    REQUEST_WATCHDOG_STALL_SECONDS_DEFAULT,
    RESPONSES_CARRIER_REPLAY_DEFAULT,
    RESPONSES_PARALLEL_TOOL_CALLS_DEFAULT,
    RESPONSES_PLAINTEXT_REPLAY_DEFAULT,
    SERVER_GRACEFUL_SHUTDOWN_SECONDS_DEFAULT,
    SERVER_PORT_TAKEOVER_CHOICES,
    SERVER_PORT_TAKEOVER_DEFAULT,
    SERVER_STALE_SERVER_ACTION_CHOICES,
    SERVER_STALE_SERVER_ACTION_DEFAULT,
    SERVER_STALE_SESSION_SECONDS_DEFAULT,
    STATED_FACT_TTL_SECONDS_DEFAULT,
    STREAM_COMMIT_HOLDBACK_CHARS_DEFAULT,
    STREAM_COMMIT_HOLDBACK_SECONDS_DEFAULT,
    STREAM_EARLY_RETRY_ATTEMPTS_DEFAULT,
    STREAM_KEEPALIVE_IDLE_SECONDS_DEFAULT,
    STREAM_KEEPALIVE_INTERVAL_SECONDS_DEFAULT,
    STREAM_KEEPALIVE_MAX_SECONDS_DEFAULT,
    STREAM_KEEPALIVE_MODE_DEFAULT,
    STREAM_KEEPALIVE_MODE_NAMES,
    STREAM_MIDSTREAM_RECOVERY_ATTEMPTS_DEFAULT,
    TOOL_RESULT_IMAGE_DELIVERY_DEFAULT,
    TOOL_RESULT_IMAGE_DELIVERY_NAMES,
    TOOL_RESULT_TRIM_KEEP_HEAD_CHARS_DEFAULT,
    TOOL_RESULT_TRIM_KEEP_TAIL_CHARS_DEFAULT,
    TOOL_RESULT_TRIM_PROTECT_RECENT_DEFAULT,
    TOOL_RESULT_TRIM_THRESHOLD_CHARS_DEFAULT,
    TRIM_MODE_NAMES,
    USAGE_AUTO_REFRESH_SECONDS_DEFAULT,
    USAGE_LAYOUT_DEFAULT,
    USAGE_LAYOUT_VALUES,
    VISION_ADAPTER_MODE_DEFAULT,
    VISION_ADAPTER_MODE_NAMES,
    WEB_FETCH_EXTRACTOR_DEFAULT,
    WEB_FETCH_EXTRACTOR_NAMES,
    WEB_SEARCH_CACHE_TTL_SECONDS_DEFAULT,
    WEB_SEARCH_CHAIN_DEFAULT,
    WEB_SEARCH_CHAIN_SKIP_KINDS_DEFAULT,
    WEB_SEARCH_CHAT_ENABLED_DEFAULT,
    WEB_SEARCH_DOOR_MODE_DEFAULT,
    WEB_SEARCH_DOOR_MODE_VALUES,
    WEB_SEARCH_ENABLED_DEFAULT,
    WEB_SEARCH_FALLBACK_ON_EMPTY_DEFAULT,
    WEB_SEARCH_GEMINI_ENABLED_DEFAULT,
    WEB_SEARCH_QUOTA_COOLDOWN_SECONDS_DEFAULT,
    WEB_SEARCH_TOOL_LOOP_MAX_STEPS_DEFAULT,
    WEBSEARCH_LEGACY_MIN_INTERVAL_SECONDS_DEFAULT,
    WITHHELD_FACT_TTL_SECONDS_DEFAULT,
)
from .env_files import (
    ANTHROPIC_AUTH_TOKEN_ENV,
    LazyEnvFiles,
    env_file_override,
)
from .limits import LIMIT_RANGES
from .model_refs import (
    format_model_ref_list,
    parse_model_ref_chain,
    parse_model_ref_list,
)
from .nim import NimSettings
from .paths import (
    anthropic_oauth_managed_store_path,
    antigravity_oauth_store_path,
    chatgpt_oauth_auth_path,
)
from .prompt_cache_lifetimes import normalize_prompt_cache_ttl
from .provider_registry import get_provider_registry
from .reasoning import ReasoningPreference
from .websearch_catalog import (
    LEGACY_WEB_SEARCH_FALLBACK_POLICIES,
    LEGACY_WEB_SEARCH_PROVIDER_CHOICES,
    SUPPORTED_WEBSEARCH_PROVIDER_IDS,
    WEBSEARCH_CATALOG,
    configured_auto_select_websearch_providers,
    resolve_legacy_websearch_route,
)

# Settings fields whose validators read a blank value as "not set" rather than
# as a broken value. The admin layer needs the same list: writing ``KEY=`` is
# how the dashboard masks a repo ``.env`` entry without inventing a value, and
# it is only safe for a field that actually accepts the empty string.
BLANK_MEANS_UNSET_FIELDS: tuple[str, ...] = (
    "telegram_bot_token",
    "allowed_telegram_user_id",
    "discord_bot_token",
    "allowed_discord_channels",
    "model_mythos",
    "model_fable",
    "model_opus",
    "model_sonnet",
    "model_haiku",
    "model_vision",
    "model_image",
    "model_tts",
    "model_asr",
    "model_video",
    "model_fallbacks",
    "model_mythos_fallbacks",
    "model_fable_fallbacks",
    "model_opus_fallbacks",
    "model_sonnet_fallbacks",
    "model_haiku_fallbacks",
    "model_vision_fallbacks",
    "model_image_fallbacks",
    "model_tts_fallbacks",
    "model_asr_fallbacks",
    "model_video_fallbacks",
    "model_paused",
    "model_mythos_paused",
    "model_fable_paused",
    "model_opus_paused",
    "model_sonnet_paused",
    "model_haiku_paused",
    "model_vision_paused",
    "model_image_paused",
    "model_tts_paused",
    "model_asr_paused",
    "model_video_paused",
    "web_search_chain_paused",
    "ollama_search_api_key",
    "exa_api_key",
    "tavily_api_key",
    "brave_search_api_key",
    "jina_api_key",
    "serper_api_key",
    "firecrawl_api_key",
    "linkup_api_key",
    "perplexity_search_api_key",
    "parallel_api_key",
    "searchapi_api_key",
    "serpapi_api_key",
    "context7_api_key",
    "deepseek_search_api_key",
    "searxng_base_url",
    "chatgpt_oauth_service_tier",
)


def parse_lockout_tiers(value: str) -> tuple[float, ...]:
    """Turn a comma-separated auth lockout ladder into seconds.

    Each entry is one step of the bench a credential earns for a 401/403, so
    every one has to be a positive number and there has to be at least one --
    an empty or zero ladder would silently mean "a rejected key is never
    benched", which is the opposite of what configuring it says.
    """
    parts = [part.strip() for part in (value or "").split(",")]
    kept = [part for part in parts if part]
    if not kept:
        raise ValueError("needs at least one duration in seconds")
    tiers: list[float] = []
    for part in kept:
        try:
            seconds = float(part)
        except ValueError as exc:
            raise ValueError(f"{part!r} is not a number of seconds") from exc
        if seconds <= 0:
            raise ValueError(f"{part!r} must be greater than 0")
        tiers.append(seconds)
    return tuple(tiers)


def parse_port_range(value: str) -> tuple[int, int]:
    """``"41000-41999"`` -> ``(41000, 41999)``: the runner sources' loopback ports.

    Both ends included, both unprivileged (1024 or more) and the first no
    larger than the last; a single port (``"41000"``) is a range of one.
    """
    text = (value or "").strip()
    first, separator, last = text.partition("-")
    try:
        low = int(first.strip())
        high = int(last.strip()) if separator else low
    except ValueError as exc:
        raise ValueError(f"{text!r} is not 'first-last', e.g. 41000-41999") from exc
    if not 1024 <= low <= high <= 65535:
        raise ValueError(
            f"{text!r} must be ports from 1024 to 65535, the first no larger "
            "than the last"
        )
    return low, high


def _require_provider_prefixed_model_ref(model_ref: str) -> None:
    """Raise when a model ref is not a `provider/model` for a known provider."""

    # ``configurable_ids``, not ``supported_ids``: a custom provider the
    # operator disabled is still a provider this install knows about, and a
    # route that names it must stay loadable so the disable can be undone.
    # Whether it can be *built* is the runtime's question, asked per attempt.
    supported_ids = get_provider_registry().configurable_ids()
    if "/" not in model_ref:
        raise ValueError(
            f"Model must be prefixed with provider type. "
            f"Valid providers: {', '.join(supported_ids)}. "
            f"Format: provider_type/model/name"
        )
    provider = model_ref.split("/", 1)[0]
    if provider not in supported_ids:
        supported = ", ".join(f"'{p}'" for p in supported_ids)
        raise ValueError(f"Invalid provider: '{provider}'. Supported: {supported}")


def _canonical_model_ref_text(model_refs: tuple[str, ...]) -> str | None:
    """Validate parsed refs and render them back; ``None`` when there are none."""

    if not model_refs:
        return None
    for model_ref in model_refs:
        _require_provider_prefixed_model_ref(model_ref)
    return format_model_ref_list(model_refs)


#: The one chain entry that is not a catalogue provider: the old DuckDuckGo
#: HTML scraper, the last hop of today's ``legacy`` fallback policy.
WEB_SEARCH_CHAIN_LEGACY_ENTRY = "legacy"


def _canonical_web_search_chain_text(entries: tuple[str, ...]) -> str | None:
    """Validate web search chain entries and render them back.

    ``None`` when there are none. A ``:`` is refused on its own sentence:
    per-entry profiles (``exa:deep``) are not part of this version, and
    refusing the separator now is what lets them be added later without a
    migration of anyone's ``.env``.
    """

    if not entries:
        return None
    allowed = (*SUPPORTED_WEBSEARCH_PROVIDER_IDS, WEB_SEARCH_CHAIN_LEGACY_ENTRY)
    for entry in entries:
        if ":" in entry:
            raise ValueError(
                f"web search chain entry {entry!r}: per-entry settings "
                "(provider:profile) are not supported; list provider ids only"
            )
        if entry not in allowed:
            raise ValueError(
                f"unknown web search chain entry {entry!r}; expected one of "
                f"{', '.join(allowed)}"
            )
    return format_model_ref_list(entries)


def _first_present(data: dict[str, Any], *keys: str) -> tuple[bool, Any]:
    for key in keys:
        if key in data:
            return True, data[key]
    return False, None


def _credential_mapping_from_settings_data(
    data: dict[str, Any],
) -> dict[str, str | None]:
    values: dict[str, str | None] = {}
    for descriptor in WEBSEARCH_CATALOG.values():
        if descriptor.credential_env is not None:
            for key in (
                descriptor.credential_env,
                descriptor.settings_attr or "",
            ):
                if key and key in data and isinstance(data[key], str):
                    values[descriptor.credential_env] = data[key]
                    break
        elif descriptor.base_url_attr is not None:
            for key in ("SEARXNG_BASE_URL", descriptor.base_url_attr):
                if key in data and isinstance(data[key], str):
                    values["SEARXNG_BASE_URL"] = data[key]
                    break
    return values


class _LegacyWebSearchCompatSource(PydanticBaseSettingsSource):
    """Read retired ``WEB_SEARCH_PROVIDER`` / ``WEB_SEARCH_FALLBACK_POLICY`` read-only."""

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        dotenv_vars: dict[str, Any],
    ) -> None:
        super().__init__(settings_cls)
        self._dotenv_vars = dotenv_vars

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for env_key in ("WEB_SEARCH_PROVIDER", "WEB_SEARCH_FALLBACK_POLICY"):
            if env_key in os.environ:
                out[env_key] = os.environ[env_key]
            else:
                lower = env_key.lower()
                if lower in self._dotenv_vars and self._dotenv_vars[lower] is not None:
                    out[env_key] = self._dotenv_vars[lower]
                elif (
                    env_key in self._dotenv_vars
                    and self._dotenv_vars[env_key] is not None
                ):
                    out[env_key] = self._dotenv_vars[env_key]
        return out


def _no_ceiling_when_zero(value: int | None) -> int | None:
    """Read the output ceiling's 0 sentinel: "let every model's own limit stand".

    Shared by the field validator and by the range clamp, because the clamp
    can produce a 0 the field validator never saw.
    """

    return None if value == 0 else value


def _off_when_zero(value: int | None) -> int | None:
    """Read a bound's 0 sentinel as "off", for the keys whose floor *is* 0.

    Every one of these has the shape :func:`_no_ceiling_when_zero` documents:
    the range clamp in :meth:`Settings.keep_limits_inside_their_usable_range`
    lands on the minimum, ``setattr`` does not re-run a field validator, and
    for these keys the minimum is the sentinel rather than a value. So each
    one is re-applied after the clamp as well as before it.
    """

    return None if value == 0 else value


def parse_effort_budget_ratios(value: str) -> tuple[float, ...]:
    """Turn ``REASONING_EFFORT_BUDGET_RATIOS`` into six shares of the allowance.

    One share per :class:`ReasoningEffort`, in declaration order. The rules are
    the arithmetic's, not taste:

    * exactly six, because a missing effort has no budget to be priced at;
    * strictly between 0 and 1, because ``budget_for_effort`` multiplies the
      allowance by the ratio and Anthropic requires the thinking budget to stay
      strictly below ``max_tokens``;
    * non-decreasing, because ``effort_for_budget`` inverts the table by
      picking the strongest effort that fits. Nothing compares one ratio to
      another at runtime, so an out-of-order set makes that inversion able to
      return an effort whose budget does not actually fit.
    """

    parts = [part.strip() for part in (value or "").split(",")]
    kept = [part for part in parts if part]
    expected = 6
    if len(kept) != expected:
        raise ValueError(
            f"needs exactly {expected} ratios (minimal, low, medium, high, "
            f"xhigh, max); got {len(kept)}"
        )
    ratios: list[float] = []
    for part in kept:
        try:
            ratio = float(part)
        except ValueError as exc:
            raise ValueError(f"{part!r} is not a number") from exc
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"{part!r} must be greater than 0 and less than 1")
        ratios.append(ratio)
    for earlier, later in pairwise(ratios):
        if later < earlier:
            raise ValueError(
                f"ratios must not decrease: {earlier} is followed by {later}"
            )
    return tuple(ratios)


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # ==================== OpenRouter Config ====================
    open_router_api_key: str = Field(default="", validation_alias="OPENROUTER_API_KEY")

    # ==================== Mistral La Plateforme ====================
    mistral_api_key: str = Field(default="", validation_alias="MISTRAL_API_KEY")
    mistral_base_url: str = Field(default="", validation_alias="MISTRAL_BASE_URL")

    # ==================== Mistral Vibe (subscription) ====================
    mistral_vibe_api_key: str = Field(default="", validation_alias="MISTRAL_VIBE_KEY")
    mistral_vibe_base_url: str = Field(
        default="", validation_alias="MISTRAL_VIBE_BASE_URL"
    )
    # Which client ``mistral_vibe`` claims to be (8.85.0): ``off`` (default),
    # ``vibe`` or ``mcc``. Hot: read per request by
    # ``providers/openai_chat/vibe_identity.py``.
    mistral_vibe_client_identity: str = Field(
        default=MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT,
        validation_alias="MISTRAL_VIBE_CLIENT_IDENTITY",
    )
    # The Vibe release the claim names. Empty -- the default -- reads the
    # latest published release from the package index at most once a day and
    # falls back to ``MISTRAL_VIBE_CLIENT_VERSION_FALLBACK``.
    mistral_vibe_client_version: str = Field(
        default="", validation_alias="MISTRAL_VIBE_CLIENT_VERSION"
    )
    # What happens to a client's own body ``metadata`` while the claim is on:
    # ``merge`` (default), ``block`` or ``replace``.
    mistral_vibe_metadata_policy: str = Field(
        default=MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
        validation_alias="MISTRAL_VIBE_METADATA_POLICY",
    )
    # Which Mistral host the Vibe card dials when no Base URL is set:
    # ``auto`` (default), ``global``, ``eu`` or ``us``.
    mistral_vibe_region: str = Field(
        default=MISTRAL_VIBE_REGION_DEFAULT,
        validation_alias="MISTRAL_VIBE_REGION",
    )
    mistral_prompt_cache_affinity: bool = Field(
        default=MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT,
        validation_alias="MISTRAL_PROMPT_CACHE_AFFINITY",
    )

    # ==================== Mistral Codestral (codestral.mistral.ai) ====================
    codestral_api_key: str = Field(default="", validation_alias="CODESTRAL_API_KEY")

    # ==================== DeepSeek Config ====================
    deepseek_api_key: str = Field(default="", validation_alias="DEEPSEEK_API_KEY")

    # ==================== Kimi Config ====================
    kimi_api_key: str = Field(default="", validation_alias="KIMI_API_KEY")

    # ==================== Kimi For Coding Config ====================
    kimi_coding_api_key: str = Field(default="", validation_alias="KIMI_CODING_API_KEY")

    # ==================== ChatGPT OAuth (experimental) Config ====================
    chatgpt_oauth_access_token: str = Field(
        default="", validation_alias="CHATGPT_OAUTH_ACCESS_TOKEN"
    )
    chatgpt_oauth_account_id: str = Field(
        default="", validation_alias="CHATGPT_OAUTH_ACCOUNT_ID"
    )
    chatgpt_oauth_base_url: str = Field(
        default="", validation_alias="CHATGPT_OAUTH_BASE_URL"
    )
    # Whether a refresh of an account MCC **imported** is written back to the
    # file it came from. Default on, for imported accounts only: an account
    # MCC signed in itself has no source file to own, and nothing here ever
    # touches one. Off here means MCC keeps the refreshed token to itself and
    # the other client goes on managing its own.
    chatgpt_oauth_write_back: bool = Field(
        default=True, validation_alias="CHATGPT_OAUTH_WRITE_BACK"
    )
    # Whether ChatGPT OAuth / ``openai`` requests use per-conversation cache
    # affinity (session-id / thread-id / x-client-request-id /
    # prompt_cache_key <= 64 chars) and account-fenced x-codex-turn-state
    # echo (8.28.0; default ``True`` since 8.36.0). Set ``false`` to keep
    # v8.27.0 wire bytes identical.
    chatgpt_oauth_session_affinity: bool = Field(
        default=CHATGPT_OAUTH_SESSION_AFFINITY_DEFAULT,
        validation_alias="CHATGPT_OAUTH_SESSION_AFFINITY",
    )
    # Opt-in service tier for ChatGPT OAuth / ``openai`` requests (8.42.0).
    # Blank/unset (default) omits ``service_tier`` so request bodies stay
    # byte-identical; ``priority`` (with ``fast`` normalized to ``priority``)
    # sets ``service_tier`` when the inbound request did not supply one.
    chatgpt_oauth_service_tier: str | None = Field(
        default=CHATGPT_OAUTH_SERVICE_TIER_DEFAULT,
        validation_alias="CHATGPT_OAUTH_SERVICE_TIER",
    )
    anthropic_oauth_write_back: bool = Field(
        default=True, validation_alias="ANTHROPIC_OAUTH_WRITE_BACK"
    )

    # ============ Google Antigravity (OAuth) ============
    # Empty for most setups: the credential lives in MCC's own store once the
    # provider can sign in (the next release). Until then this field exists so
    # the card has a control and a raw token can be pasted.
    antigravity_oauth_access_token: str = Field(
        default="", validation_alias="ANTIGRAVITY_OAUTH_ACCESS_TOKEN"
    )
    # The upstream base URL. Production hosts come from
    # ``providers/antigravity_oauth/constants.py``; this override is what a
    # scratch proof points at a loopback fake, and what an operator would use
    # if a host moves.
    antigravity_oauth_base_url: str = Field(
        default="", validation_alias="ANTIGRAVITY_OAUTH_BASE_URL"
    )
    antigravity_oauth_proxy: str = Field(
        default="", validation_alias="ANTIGRAVITY_OAUTH_PROXY"
    )
    # What the request claims to be. ``antigravity`` (default) is Google's own
    # CLI identity and is shown as such on the card; ``mcc`` presents MCC's own
    # name and is expected to be refused -- see docs/OAUTH-PROVIDERS.md.
    antigravity_client_identity: str = Field(
        default=ANTIGRAVITY_CLIENT_IDENTITY_DEFAULT,
        validation_alias="ANTIGRAVITY_CLIENT_IDENTITY",
    )
    # ``cli`` (default) or ``ide``. A second declared profile, never the
    # default and never measured by MCC.
    antigravity_client_profile: str = Field(
        default=ANTIGRAVITY_CLIENT_PROFILE_DEFAULT,
        validation_alias="ANTIGRAVITY_CLIENT_PROFILE",
    )
    # Empty means the dated constant in the provider package. P2a gains the
    # release feed; P1 never fetches a version.
    antigravity_client_version: str = Field(
        default="", validation_alias="ANTIGRAVITY_CLIENT_VERSION"
    )

    # ==================== Wafer Config ====================
    wafer_api_key: str = Field(default="", validation_alias="WAFER_API_KEY")

    # ==================== MiniMax Config ====================
    minimax_api_key: str = Field(default="", validation_alias="MINIMAX_API_KEY")

    # ==================== OpenCode Zen / OpenCode Go ====================
    # Same key from opencode.ai/auth; zen uses prefix ``opencode/``, Go uses ``opencode_go/``.
    opencode_api_key: str = Field(default="", validation_alias="OPENCODE_API_KEY")
    # Which client MCC presents itself as to both OpenCode hosts, and which
    # OpenCode release its user-agent names. See
    # ``providers/openai_chat/opencode_identity.py`` for what is on the wire.
    opencode_client_identity: str = Field(
        default=OPENCODE_CLIENT_IDENTITY_DEFAULT,
        validation_alias="OPENCODE_CLIENT_IDENTITY",
    )
    opencode_client_version: str = Field(
        default=OPENCODE_CLIENT_VERSION_DEFAULT,
        validation_alias="OPENCODE_CLIENT_VERSION",
    )
    # The other two user-agent segments the real client's ai-sdk transport
    # appends. Empty means "send the pinned segment"; neither can be read off
    # this machine, which is why unlike the release above they have no disk
    # lookup behind them.
    opencode_client_ai_sdk_version: str = Field(
        default=OPENCODE_CLIENT_AI_SDK_VERSION_DEFAULT,
        validation_alias="OPENCODE_CLIENT_AI_SDK_VERSION",
    )
    opencode_client_runtime: str = Field(
        default=OPENCODE_CLIENT_RUNTIME_DEFAULT,
        validation_alias="OPENCODE_CLIENT_RUNTIME",
    )
    # Which Zen/Go models are on the free tier without saying so in their id,
    # and therefore need OpenCode's own tool-name spellings on the wire. See
    # ``providers/openai_chat/opencode_catalogue.py``.
    opencode_free_tier_models: str = Field(
        default=OPENCODE_FREE_TIER_MODELS_DEFAULT,
        validation_alias="OPENCODE_FREE_TIER_MODELS",
    )
    # Which credential those same free models are fetched with. The limiter is
    # per key, so this is the difference between spending the operator's free
    # allowance and spending OpenCode's shared anonymous one. See
    # ``providers/runtime/opencode_credentials.py``.
    opencode_free_tier_credential: str = Field(
        default=OPENCODE_FREE_TIER_CREDENTIAL_DEFAULT,
        validation_alias="OPENCODE_FREE_TIER_CREDENTIAL",
    )

    # ==================== Vercel AI Gateway ====================
    vercel_ai_gateway_api_key: str = Field(
        default="", validation_alias="AI_GATEWAY_API_KEY"
    )

    # ==================== Hugging Face Inference Providers ====================
    huggingface_api_key: str = Field(default="", validation_alias="HUGGINGFACE_API_KEY")

    # ==================== Cohere Compatibility API ====================
    cohere_api_key: str = Field(default="", validation_alias="COHERE_API_KEY")

    # ==================== GitHub Models ====================
    github_models_token: str = Field(default="", validation_alias="GITHUB_MODELS_TOKEN")

    # ==================== SambaNova Cloud ====================
    sambanova_api_key: str = Field(default="", validation_alias="SAMBANOVA_API_KEY")

    # ==================== Z.ai Config ====================
    zai_api_key: str = Field(default="", validation_alias="ZAI_API_KEY")

    # ==================== Fireworks AI Config ====================
    fireworks_api_key: str = Field(default="", validation_alias="FIREWORKS_API_KEY")

    # ==================== Novita AI Config ====================
    novita_api_key: str = Field(default="", validation_alias="NOVITA_API_KEY")

    # ==================== Anthropic (Claude API) Config ====================
    # A Claude Console API key, billed per token. Distinct from
    # ``ANTHROPIC_AUTH_TOKEN``, which is the token clients present to MCC.
    anthropic_api_key: str = Field(default="", validation_alias="ANTHROPIC_API_KEY")
    # Deliberately NOT ``ANTHROPIC_BASE_URL``: that variable points Claude Code
    # at MCC, so reading it here would make the proxy dial itself and loop.
    anthropic_base_url: str = Field(
        default="", validation_alias="ANTHROPIC_UPSTREAM_BASE_URL"
    )

    # ============ Anthropic Claude subscription (OAuth) ============
    # Optional: the credential is normally discovered from MCC's own store or
    # from ~/.claude/.credentials.json, so this stays empty for most setups.
    anthropic_oauth_access_token: str = Field(
        default="", validation_alias="ANTHROPIC_OAUTH_ACCESS_TOKEN"
    )
    anthropic_oauth_base_url: str = Field(
        default="", validation_alias="ANTHROPIC_OAUTH_UPSTREAM_BASE_URL"
    )
    # Refuse any request that did not come from one of Anthropic's own
    # clients -- the Claude Code CLI or the Claude Agent SDK. Turning this off
    # routes every other harness onto the subscription credential, which is
    # the case Anthropic's policy names explicitly. See
    # docs/ANTHROPIC-SUBSCRIPTION.md.
    anthropic_oauth_require_claude_code: bool = Field(
        default=True, validation_alias="ANTHROPIC_OAUTH_REQUIRE_CLAUDE_CODE"
    )

    # ==================== Nous Portal Config ====================
    nous_api_key: str = Field(default="", validation_alias="NOUS_API_KEY")

    # ==================== Kilo AI Gateway Config ====================
    kilo_api_key: str = Field(default="", validation_alias="KILO_API_KEY")

    # ==================== Command Code Provider API ====================
    commandcode_api_key: str = Field(default="", validation_alias="COMMANDCODE_API_KEY")
    # Whether Command Code requests carry a per-conversation session id in the
    # CommandCode-Session-Id header on all three Provider API doors (8.88.0).
    # Default ``True``: the vendor requires one from 2026-12-23 00:00 UTC on
    # /v1/chat/completions, /v1/responses and /v1/messages. Set ``false`` to
    # send v8.87.3's bytes exactly, with no such header.
    commandcode_session_identity: bool = Field(
        default=COMMANDCODE_SESSION_IDENTITY_DEFAULT,
        validation_alias="COMMANDCODE_SESSION_IDENTITY",
    )

    # ==================== Cline Config ====================
    cline_api_key: str = Field(default="", validation_alias="CLINE_API_KEY")

    # ==================== Alibaba Cloud Model Studio Config ====================
    # Four separate providers because both the plan and the region change the
    # credential: a Coding Plan key is ``sk-sp-`` prefixed and rejected by the
    # pay-per-token endpoints, and a key issued in one region is not valid in
    # the other. Base URLs are overridable for workspace-scoped or US regions.
    alibaba_api_key: str = Field(default="", validation_alias="ALIBABA_API_KEY")
    alibaba_base_url: str = Field(default="", validation_alias="ALIBABA_BASE_URL")
    alibaba_cn_api_key: str = Field(default="", validation_alias="ALIBABA_CN_API_KEY")
    alibaba_cn_base_url: str = Field(default="", validation_alias="ALIBABA_CN_BASE_URL")
    alibaba_coding_api_key: str = Field(
        default="", validation_alias="ALIBABA_CODING_API_KEY"
    )
    alibaba_coding_base_url: str = Field(
        default="", validation_alias="ALIBABA_CODING_BASE_URL"
    )
    alibaba_coding_cn_api_key: str = Field(
        default="", validation_alias="ALIBABA_CODING_CN_API_KEY"
    )
    alibaba_coding_cn_base_url: str = Field(
        default="", validation_alias="ALIBABA_CODING_CN_BASE_URL"
    )

    # ==================== Cloudflare Workers AI Config ====================
    cloudflare_api_token: str = Field(
        default="", validation_alias="CLOUDFLARE_API_TOKEN"
    )
    cloudflare_account_id: str = Field(
        default="", validation_alias="CLOUDFLARE_ACCOUNT_ID"
    )

    # ==================== Google Gemini (Google AI Studio) ====================
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")

    # ==================== Google Vertex AI ====================
    # Authentication uses Application Default Credentials (ADC); there is no
    # API key. ``vertex_project_id`` and ``vertex_location`` select the endpoint.
    vertex_project_id: str = Field(default="", validation_alias="VERTEX_PROJECT_ID")
    vertex_location: str = Field(default="global", validation_alias="VERTEX_LOCATION")
    vertex_base_url: str = Field(default="", validation_alias="VERTEX_BASE_URL")

    # ==================== Groq (OpenAI-compatible) ====================
    groq_api_key: str = Field(default="", validation_alias="GROQ_API_KEY")

    # ==================== Cerebras Inference (OpenAI-compatible) ====================
    cerebras_api_key: str = Field(default="", validation_alias="CEREBRAS_API_KEY")

    # ==================== Ollama Cloud ====================
    ollama_api_key: str = Field(default="", validation_alias="OLLAMA_API_KEY")

    # ==================== Azure OpenAI (v1 API) ====================
    # The endpoint is per-resource, so there is no default base URL to ship:
    # AZURE_OPENAI_BASE_URL must name your own resource. ``model`` is the
    # deployment name you chose in Azure, not the underlying model name.
    azure_openai_api_key: str = Field(
        default="", validation_alias="AZURE_OPENAI_API_KEY"
    )
    azure_openai_base_url: str = Field(
        default="", validation_alias="AZURE_OPENAI_BASE_URL"
    )

    # ==================== Amazon Bedrock Mantle ====================
    bedrock_api_key: str = Field(
        default="", validation_alias="AWS_BEARER_TOKEN_BEDROCK"
    )
    bedrock_base_url: str = Field(
        default="https://bedrock-mantle.us-east-1.api.aws/v1",
        validation_alias="BEDROCK_BASE_URL",
    )

    # ==================== TokenRouter Config ====================
    tokenrouter_api_key: str = Field(default="", validation_alias="TOKENROUTER_API_KEY")
    tokenrouter_base_url: str = Field(
        default="https://api.tokenrouter.com/v1",
        validation_alias="TOKENROUTER_BASE_URL",
    )

    # ==================== NaraRoute Config ====================
    nararoute_api_key: str = Field(default="", validation_alias="NARAROUTE_API_KEY")
    nararoute_base_url: str = Field(
        default="https://router.bynara.id/v1",
        validation_alias="NARAROUTE_BASE_URL",
    )

    # ==================== HyperCharm Config ====================
    hypercharm_api_key: str = Field(default="", validation_alias="HYPERCHARM_API_KEY")
    hypercharm_base_url: str = Field(
        default="https://hyper.charm.land/v1",
        validation_alias="HYPERCHARM_BASE_URL",
    )

    # ==================== B.AI Config ====================
    bai_api_key: str = Field(default="", validation_alias="BAI_API_KEY")
    bai_base_url: str = Field(
        default="https://api.b.ai/v1",
        validation_alias="BAI_BASE_URL",
    )

    # ==================== InferHub Config (7.109.0) ====================
    inferhub_api_key: str = Field(default="", validation_alias="INFERHUB_API_KEY")
    inferhub_base_url: str = Field(
        default="https://api.inferhub.dev/v1",
        validation_alias="INFERHUB_BASE_URL",
    )
    # Where the market snapshot is read: InferHub's management API.
    inferhub_market_base_url: str = Field(
        default="https://inferhub.dev/api",
        validation_alias="INFERHUB_MARKET_BASE_URL",
    )
    # Whether the keyless public market pages (min/max asks, speed, cache hit
    # rate, the platform cap) are read for the snapshot while InferHub has a
    # key. Off: only the keyed list's own price levels are used.
    marketplace_public_market: bool = Field(
        default=MARKETPLACE_PUBLIC_MARKET_DEFAULT,
        validation_alias="MARKETPLACE_PUBLIC_MARKET",
    )

    # ==================== QwenCloud Token Plan (OpenAI-compatible) ====================
    qwencloud_api_key: str = Field(default="", validation_alias="QWENCLOUD_API_KEY")

    # ==================== QwenCloud Coding Plan (OpenAI-compatible) ====================
    qwencloud_coding_api_key: str = Field(
        default="", validation_alias="QWENCLOUD_CODING_API_KEY"
    )

    # ==================== Agnes AI (OpenAI-compatible) ====================
    agnes_api_key: str = Field(default="", validation_alias="AGNES_API_KEY")
    agnes_base_url: str = Field(
        default="https://apihub.agnes-ai.com/v1",
        validation_alias="AGNES_BASE_URL",
    )

    # ==================== ZenMux (OpenAI-compatible) ====================
    zenmux_api_key: str = Field(default="", validation_alias="ZENMUX_API_KEY")

    # ==================== W&B Inference (OpenAI-compatible) ====================
    wandb_api_key: str = Field(default="", validation_alias="WANDB_API_KEY")

    # ==================== xAI (Grok) ====================
    xai_api_key: str = Field(default="", validation_alias="XAI_API_KEY")

    # ==================== Together AI ====================
    together_api_key: str = Field(default="", validation_alias="TOGETHER_API_KEY")

    # ==================== DeepInfra ====================
    deepinfra_api_key: str = Field(default="", validation_alias="DEEPINFRA_API_KEY")

    # ==================== SiliconFlow ====================
    siliconflow_api_key: str = Field(default="", validation_alias="SILICONFLOW_API_KEY")

    # ==================== Nebius Token Factory ====================
    nebius_api_key: str = Field(default="", validation_alias="NEBIUS_API_KEY")

    # ==================== Chutes ====================
    chutes_api_key: str = Field(default="", validation_alias="CHUTES_API_KEY")

    # ==================== Featherless AI ====================
    featherless_api_key: str = Field(default="", validation_alias="FEATHERLESS_API_KEY")

    # ==================== Messaging Platform Selection ====================
    # Valid: "telegram" | "discord" | "none"
    messaging_platform: str = Field(
        default="discord", validation_alias="MESSAGING_PLATFORM"
    )
    messaging_rate_limit: int = Field(
        default=1, validation_alias="MESSAGING_RATE_LIMIT"
    )
    messaging_rate_window: float = Field(
        default=1.0, validation_alias="MESSAGING_RATE_WINDOW"
    )

    # ==================== NVIDIA NIM Config ====================
    nvidia_nim_api_key: str = ""

    # ==================== LM Studio Config ====================
    lm_studio_base_url: str = Field(
        default="http://localhost:1234/v1",
        validation_alias="LM_STUDIO_BASE_URL",
    )

    # ==================== Llama.cpp Config ====================
    llamacpp_base_url: str = Field(
        default="http://localhost:8080/v1",
        validation_alias="LLAMACPP_BASE_URL",
    )

    # ==================== Ollama Config ====================
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        validation_alias="OLLAMA_BASE_URL",
    )

    # ==================== Model ====================
    # All Claude model requests are mapped to this single model (fallback)
    # Format: provider_type/model/name
    model: str = "nvidia_nim/nvidia/nemotron-3-super-120b-a12b"

    # Per-model overrides (optional, falls back to MODEL)
    # Each can use a different provider
    # The Mythos route is alias ``mcc/cyber``.
    #
    # The CODE default of all five stays unset, and that is load-bearing: an
    # unset (blank OR absent) override collapses onto MODEL. Since 7.78.0 a
    # FRESH install's first start writes OpenCode Zen's free model
    # (``constants.FRESH_INSTALL_ROUTE_MODEL``, no key needed) into the
    # Mythos, Fable, Opus and Sonnet lines of the ``.env`` it creates -- the
    # user's decision of 2026-10-06. It is written there and not defaulted
    # here because a ``.env`` is never back-filled: an install first started
    # before 7.2.0 has no ``MODEL_MYTHOS`` line at all, and a default here
    # would silently repoint its Mythos route. Haiku was not named and keeps
    # following MODEL on a fresh install too.
    model_mythos: str | None = Field(default=None, validation_alias="MODEL_MYTHOS")
    model_fable: str | None = Field(default=None, validation_alias="MODEL_FABLE")
    model_opus: str | None = Field(default=None, validation_alias="MODEL_OPUS")
    model_sonnet: str | None = Field(default=None, validation_alias="MODEL_SONNET")
    model_haiku: str | None = Field(default=None, validation_alias="MODEL_HAIKU")

    # Ordered fallback chains, comma-separated `provider/model` refs. A route
    # uses its own chain when it has its own primary override, otherwise the
    # root MODEL chain; the two are never merged, so what a route will try is
    # exactly the primary plus the chain sitting next to it.
    model_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_FALLBACKS"
    )
    model_mythos_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_MYTHOS_FALLBACKS"
    )
    model_fable_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_FABLE_FALLBACKS"
    )
    model_opus_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_OPUS_FALLBACKS"
    )
    model_sonnet_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_SONNET_FALLBACKS"
    )
    model_haiku_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_HAIKU_FALLBACKS"
    )

    # Vision adapter: serves requests carrying images when the model a route
    # resolved to is known not to accept them.
    model_vision: str | None = Field(default=None, validation_alias="MODEL_VISION")
    # The adapter is a route like any other, so it gets the same safety net:
    # one unreachable vision model must not lose every image on the machine.
    model_vision_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_VISION_FALLBACKS"
    )
    # The Image rail (7.60.0): `POST /v1/images/generations` routes here.
    # A media rail, never a chat tier -- nothing on it is advertised to a
    # coding agent or accepted on /v1/messages. Empty means the endpoint
    # answers "no model configured" rather than borrowing a chat model.
    model_image: str | None = Field(default=None, validation_alias="MODEL_IMAGE")
    model_image_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_IMAGE_FALLBACKS"
    )
    # The Speech rail (7.62.0): `POST /v1/audio/speech` routes here. A media
    # rail like the Image rail -- never a chat tier.
    model_tts: str | None = Field(default=None, validation_alias="MODEL_TTS")
    model_tts_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_TTS_FALLBACKS"
    )
    # The Transcription rail (7.63.0): `POST /v1/audio/transcriptions` and
    # `/v1/audio/translations` route here. A media rail, never a chat tier.
    model_asr: str | None = Field(default=None, validation_alias="MODEL_ASR")
    model_asr_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_ASR_FALLBACKS"
    )
    # The Video rail (7.64.0): `POST /v1/videos` routes here until a provider
    # accepts the job; the job then stays on that provider and key.
    model_video: str | None = Field(default=None, validation_alias="MODEL_VIDEO")
    model_video_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_VIDEO_FALLBACKS"
    )
    # The OCR rail (8.64.0): `POST /v1/ocr` routes here. A media rail, never
    # a chat tier -- nothing on it is offered to coding agents.
    model_ocr: str | None = Field(default=None, validation_alias="MODEL_OCR")
    model_ocr_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_OCR_FALLBACKS"
    )
    # The Music / SFX rail (8.102.0): `POST /v1/audio/generations` and
    # `/v1/audio/sound-effects` route here. A media rail, never a chat tier.
    model_audio_gen: str | None = Field(
        default=None, validation_alias="MODEL_AUDIO_GEN"
    )
    model_audio_gen_fallbacks: str | None = Field(
        default=None, validation_alias="MODEL_AUDIO_GEN_FALLBACKS"
    )
    # Opt-in chat inline attachment fallback (8.102.0). Default "off" so
    # chat requests stay byte-identical (IV.7).
    chat_audio_fallback_mode: Literal["off", "asr"] = Field(
        default=CHAT_AUDIO_FALLBACK_MODE_DEFAULT,
        validation_alias="CHAT_AUDIO_FALLBACK_MODE",
    )
    chat_pdf_fallback_mode: Literal["off", "ocr"] = Field(
        default=CHAT_PDF_FALLBACK_MODE_DEFAULT,
        validation_alias="CHAT_PDF_FALLBACK_MODE",
    )

    # ==================== Paused route entries ====================
    # Comma-separated `provider/model` refs the operator has switched off for
    # ONE route. Pausing is not hiding: a paused ref keeps its place in the
    # chain and still gets a row in the request log, it is simply never
    # attempted, so no budget and no attempt is spent on it. The scope is the
    # route, not the model -- the same ref paused on Opus keeps serving Sonnet.
    model_paused: str | None = Field(default=None, validation_alias="MODEL_PAUSED")
    model_mythos_paused: str | None = Field(
        default=None, validation_alias="MODEL_MYTHOS_PAUSED"
    )
    model_fable_paused: str | None = Field(
        default=None, validation_alias="MODEL_FABLE_PAUSED"
    )
    model_opus_paused: str | None = Field(
        default=None, validation_alias="MODEL_OPUS_PAUSED"
    )
    model_sonnet_paused: str | None = Field(
        default=None, validation_alias="MODEL_SONNET_PAUSED"
    )
    model_haiku_paused: str | None = Field(
        default=None, validation_alias="MODEL_HAIKU_PAUSED"
    )
    model_vision_paused: str | None = Field(
        default=None, validation_alias="MODEL_VISION_PAUSED"
    )
    model_image_paused: str | None = Field(
        default=None, validation_alias="MODEL_IMAGE_PAUSED"
    )
    model_tts_paused: str | None = Field(
        default=None, validation_alias="MODEL_TTS_PAUSED"
    )
    model_asr_paused: str | None = Field(
        default=None, validation_alias="MODEL_ASR_PAUSED"
    )
    model_video_paused: str | None = Field(
        default=None, validation_alias="MODEL_VIDEO_PAUSED"
    )
    model_ocr_paused: str | None = Field(
        default=None, validation_alias="MODEL_OCR_PAUSED"
    )
    model_audio_gen_paused: str | None = Field(
        default=None, validation_alias="MODEL_AUDIO_GEN_PAUSED"
    )
    # The largest file a media request may upload, in MB (7.95.0). 0 sets no
    # limit of MCC's own; above 0, a larger upload is refused 413 before any
    # provider is asked, so nothing is spent on it.
    media_upload_max_mb: int = Field(
        default=MEDIA_UPLOAD_MAX_MB_DEFAULT, validation_alias="MEDIA_UPLOAD_MAX_MB"
    )

    # ==================== Coding agent tier aliases ====================
    # Whether the five tier names (mcc/best, mcc/good, mcc/medium, mcc/cheap,
    # mcc/vision) are emitted into every coding agent's generated catalogue.
    # They are protocol names for MCC's own routes, exactly as Claude Code's
    # claude-* aliases are, so MODEL_VISIBILITY_* never filters them; this
    # switch is the supported way to remove them from an already-long picker.
    # Turning it off does not stop the router resolving one that a client sends
    # anyway -- an id that used to work must keep working.
    harness_tier_aliases: bool = Field(
        default=True, validation_alias="HARNESS_TIER_ALIASES"
    )
    # ==================== Media MCP server (7.99.0) ====================
    # The apps MCC registers its media server (``mcc-mcp``) with, as a comma
    # list of app ids (``config/mcp_media.py``). Written by each Coding agents
    # card's Add / Remove MCP server button; empty registers it nowhere, so
    # every generated document and launch line is exactly what it was before.
    mcp_media_apps: str = Field(
        default=MCP_MEDIA_APPS_DEFAULT, validation_alias="MCP_MEDIA_APPS"
    )
    # Extra allowed directories for stdio ``mcc-mcp`` reads and ``save_to``
    # writes (8.103.0). Empty keeps normal reads (with the secret/config
    # denylist always enforced) and default ``save_to`` roots (``out_dir``,
    # ``cwd``, OS temp dir).
    mcc_mcp_allowed_input_dirs: str = Field(
        default=MCC_MCP_ALLOWED_INPUT_DIRS_DEFAULT,
        validation_alias="MCC_MCP_ALLOWED_INPUT_DIRS",
    )
    mcc_mcp_allowed_output_dirs: str = Field(
        default=MCC_MCP_ALLOWED_OUTPUT_DIRS_DEFAULT,
        validation_alias="MCC_MCP_ALLOWED_OUTPUT_DIRS",
    )
    # Opt-in pure-FastAPI Streamable HTTP MCP endpoint ``POST /v1/mcp/media``
    # (8.105.0, Q3=(a)/Q6=(a)). Disabled by default; local host file paths are
    # refused over HTTP unless explicitly enabled.
    media_mcp_http_enabled: bool = Field(
        default=MEDIA_MCP_HTTP_ENABLED_DEFAULT,
        validation_alias="MEDIA_MCP_HTTP_ENABLED",
    )
    media_mcp_http_allow_local_files: bool = Field(
        default=MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES_DEFAULT,
        validation_alias="MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES",
    )

    # ==================== Model visibility ====================
    # Comma-separated globs matched case-insensitively against the full
    # `provider/model` ref. Empty allow means "list everything"; deny is
    # applied after allow and wins. These hide models from `/v1/models` and
    # from the Admin pickers only -- routing never consults them, so a hidden
    # model named in MODEL or a fallback chain still serves requests.
    model_visibility_allow: str = Field(
        default=MODEL_VISIBILITY_ALLOW_DEFAULT,
        validation_alias="MODEL_VISIBILITY_ALLOW",
    )
    model_visibility_deny: str = Field(
        default=MODEL_VISIBILITY_DENY_DEFAULT,
        validation_alias="MODEL_VISIBILITY_DENY",
    )

    # ==================== Output tokens ====================
    # What one request may ask the routed model to generate. The model's own
    # published limit governs whenever a source has one; these only cover
    # the cases where it does not, or where the operator wants a hard stop.
    #
    # Used only when nothing published an output limit for the routed model.
    # A fallback for a missing client value, never a cap on a present one:
    # capping an explicit request against a number nobody published would be an
    # invented limit.
    #
    # Optional since 6.47.0: 0 sends no ``max_tokens`` at all, which is what an
    # operator on a provider that sizes its own answers wants. It is the same
    # "0 is off" its four neighbours already use.
    max_output_tokens_unknown_default: int | None = Field(
        default=MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT,
        validation_alias="MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT",
    )
    # The smallest allowance a request is sent with, applied after the model's
    # own published limit has had its say and before the context-headroom
    # bound, so it can raise a small ask to something workable but can never
    # ask a model for more than it can emit or more than the context can hold.
    # 0 applies no minimum.
    max_output_tokens_floor: int | None = Field(
        default=MAX_OUTPUT_TOKENS_FLOOR,
        validation_alias="MAX_OUTPUT_TOKENS_FLOOR",
    )
    # An absolute head on one answer, shipped set because a thinking turn now
    # asks for the routed model's own maximum rather than for the client's
    # answer-sized ask. It never raises a model above its own published limit,
    # and 0 lifts it entirely.
    max_output_tokens_ceiling: int | None = Field(
        default=MAX_OUTPUT_TOKENS_CEILING,
        validation_alias="MAX_OUTPUT_TOKENS_CEILING",
    )
    # Tokens reserved for the prompt when the model's output limit is large
    # enough to swallow its own context window.
    max_output_tokens_context_margin: int = Field(
        default=MAX_OUTPUT_TOKENS_CONTEXT_MARGIN,
        validation_alias="MAX_OUTPUT_TOKENS_CONTEXT_MARGIN",
    )
    # Smallest budget that bounding by remaining context may produce. Below it
    # the request is sent unmodified so the provider names the real context
    # error, rather than succeeding with a max_tokens too small to answer with.
    max_output_tokens_context_floor: int = Field(
        default=MAX_OUTPUT_TOKENS_CONTEXT_FLOOR,
        validation_alias="MAX_OUTPUT_TOKENS_CONTEXT_FLOOR",
    )
    # Most tokens ever held back from the output allowance for the visible
    # answer when thinking is on. Applied as
    # min(this, effective_output // 2), so it never starves a small model.
    reasoning_answer_floor_max: int = Field(
        default=REASONING_ANSWER_FLOOR_MAX,
        validation_alias="REASONING_ANSWER_FLOOR_MAX",
    )
    # The per-profile last resort, reached only when nothing published a limit
    # for the routed model *and* the client sent no max_tokens. It has no
    # knowledge of the model, so it is a fallback and never a cap; 0 sends no
    # max_tokens at all and leaves the provider's own default in charge.
    anthropic_default_max_output_tokens: int | None = Field(
        default=ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS,
        validation_alias="ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS",
    )
    # Share of one request's output allowance each named reasoning effort may
    # spend on thinking, in ReasoningEffort declaration order. A ladder rather
    # than six knobs, for the same reason CREDENTIAL_LOCKOUT_TIERS is one
    # field: the values only mean anything in relation to each other.
    reasoning_effort_budget_ratios: str = Field(
        default=REASONING_EFFORT_BUDGET_RATIOS_DEFAULT,
        validation_alias="REASONING_EFFORT_BUDGET_RATIOS",
    )

    # ==================== Fallback timing ====================
    # A chain can only rescue a request while nothing has been sent to the
    # client, so a stalled model has to be declared stalled inside that window.
    # Without a deadline the only thing that ends a silent attempt is the
    # transport read timeout, minutes later and long past any use.
    #
    # Seconds to wait for a model's first output before giving the next model
    # on the chain a turn. Nothing has been streamed yet, so this is invisible
    # to the client. 0 disables it.
    fallback_first_token_timeout: float = Field(
        default=FALLBACK_FIRST_TOKEN_TIMEOUT_DEFAULT,
        validation_alias="FALLBACK_FIRST_TOKEN_TIMEOUT",
    )
    # Whole-request budget covering every attempt, retry and recovery. This is
    # the backstop for a stream that already committed and then stalled: no
    # chain can replace it, but it should still end. 0 disables it.
    fallback_total_timeout: float = Field(
        default=FALLBACK_TOTAL_TIMEOUT_DEFAULT,
        validation_alias="FALLBACK_TOTAL_TIMEOUT",
    )
    fallback_stall_timeout: float = Field(
        default=FALLBACK_STALL_TIMEOUT_DEFAULT,
        validation_alias="FALLBACK_STALL_TIMEOUT",
    )
    # Smallest first-token allowance the equal-share division may produce. The
    # share is what stops one model draining the budget, but on a long chain it
    # shrank below the deadline the operator had configured and silently
    # replaced it: 600s over eight models is 75s, and the log said so. With
    # this floor the number in the box is the number a silent model gets.
    # 0 restores pure equal-share.
    fallback_attempt_share_floor: float = Field(
        default=FALLBACK_ATTEMPT_SHARE_FLOOR_DEFAULT,
        validation_alias="FALLBACK_ATTEMPT_SHARE_FLOOR",
    )

    # Comma-separated FailureKind values. Empty means "fall back on every
    # failure", which is the literal reading of what a chain is for; the
    # default excludes only a malformed request, which no model can serve.
    # ``quota`` is deliberately not in the default: an account out of credits
    # says nothing about the request, and the next key or the next model may
    # well answer it.
    fallback_skip_kinds: str = Field(
        default=FALLBACK_SKIP_KINDS_DEFAULT,
        validation_alias="FALLBACK_SKIP_KINDS",
    )

    # Whether the route-level bench runs at all. When on, the configured eject
    # mode (consecutive or rate-based), the provider rate-limit skip and the
    # kind-aware bench durations all apply to the models on a route. When off,
    # every model in the chain is tried on every request.
    #
    # It shipped off in 5.58.0-5.60.0, on from 5.61.0, and off again here.
    # What changed the answer is what feeds it: the bench counted every
    # failure, including request-shaped ones, so a prompt larger than any
    # model's context ejected the whole chain and the request was answered by
    # whichever model was left holding the 400. Benching now counts only
    # model-shaped failures (see ``failure_counts_toward_bench``), but a guard
    # that removes capacity is opt-in rather than something an install
    # inherits.
    #
    # A default only applies where the key is unset: an install whose managed
    # .env already carries FALLBACK_BENCH_ENABLED=true keeps benching on until
    # the line is removed (the field's "set here" chip says so).
    fallback_bench_enabled: bool = Field(
        default=FALLBACK_BENCH_ENABLED_DEFAULT,
        validation_alias="FALLBACK_BENCH_ENABLED",
    )
    fallback_eject_after_failures: int = Field(
        default=FALLBACK_EJECT_AFTER_FAILURES_DEFAULT,
        validation_alias="FALLBACK_EJECT_AFTER_FAILURES",
    )
    fallback_eject_seconds: float = Field(
        default=FALLBACK_EJECT_SECONDS_DEFAULT,
        validation_alias="FALLBACK_EJECT_SECONDS",
    )

    # Eject mode. ``rate_based`` (default) benches a model when the failure
    # rate over the last ``fallback_eject_window`` requests crosses
    # ``fallback_eject_failure_rate`` (with at least
    # ``fallback_eject_min_samples`` observed so the rate is meaningful),
    # for ``fallback_eject_seconds``. ``legacy`` preserves the historical
    # consecutive-count behavior keyed on ``FALLBACK_EJECT_AFTER_FAILURES``
    # and ``FALLBACK_EJECT_SECONDS``.
    fallback_behavior: str = Field(
        default=FALLBACK_BEHAVIOR_DEFAULT,
        validation_alias="FALLBACK_BEHAVIOR",
    )
    # Window size (in requests) for the rate-based eject math.
    fallback_eject_window: int = Field(
        default=FALLBACK_EJECT_WINDOW_DEFAULT,
        validation_alias="FALLBACK_EJECT_WINDOW",
    )
    # Failure-rate threshold (0.0-1.0) for rate-based eject.
    fallback_eject_failure_rate: float = Field(
        default=FALLBACK_EJECT_FAILURE_RATE_DEFAULT,
        validation_alias="FALLBACK_EJECT_FAILURE_RATE",
    )
    # Minimum number of requests observed before the rate is evaluated.
    # Prevents a single failure on a low-traffic model from tripping it.
    fallback_eject_min_samples: int = Field(
        default=FALLBACK_EJECT_MIN_SAMPLES_DEFAULT,
        validation_alias="FALLBACK_EJECT_MIN_SAMPLES",
    )
    # Whether the chain retries a failed primary once before falling back.
    # ``skip`` (default) moves on immediately; ``retry_once`` gives the
    # primary one more chance for transient errors (timeouts, 5xx, 429)
    # before falling through. Applies only to position 0 (the primary);
    # already-failed fallbacks are not retried.
    fallback_retry_first: str = Field(
        default=FALLBACK_RETRY_FIRST_DEFAULT,
        validation_alias="FALLBACK_RETRY_FIRST",
    )

    # How many times one model is retried on a 429 or 5xx before the chain
    # moves on. Each retry waits longer than the last, so this is the delay a
    # healthy fallback waits behind.
    provider_retry_attempts: int = Field(
        default=PROVIDER_RETRY_ATTEMPTS_DEFAULT,
        validation_alias="PROVIDER_RETRY_ATTEMPTS",
    )
    # Retries inside one provider before the failure reaches routing at all.
    stream_early_retry_attempts: int = Field(
        default=STREAM_EARLY_RETRY_ATTEMPTS_DEFAULT,
        validation_alias="STREAM_EARLY_RETRY_ATTEMPTS",
    )
    # After output has started and the connection drops, how many times the same
    # model is asked to finish. No chain can help here, so this bounds how long
    # a dying stream may hold a request.
    stream_midstream_recovery_attempts: int = Field(
        default=STREAM_MIDSTREAM_RECOVERY_ATTEMPTS_DEFAULT,
        validation_alias="STREAM_MIDSTREAM_RECOVERY_ATTEMPTS",
    )
    # How long the first output is held before it commits. Raising it widens the
    # window in which a failure can still fall back invisibly, at the cost of
    # exactly that much time-to-first-token. 0 commits immediately, which
    # disables invisible recovery entirely.
    fallback_reasoning_answer_timeout: float = Field(
        default=FALLBACK_REASONING_ANSWER_TIMEOUT_DEFAULT,
        validation_alias="FALLBACK_REASONING_ANSWER_TIMEOUT",
        description=(
            "Seconds a model may think before the route stops waiting for it "
            "to start answering."
        ),
    )
    fallback_on_reasoning_only: bool = Field(
        default=FALLBACK_ON_REASONING_ONLY_DEFAULT,
        validation_alias="FALLBACK_ON_REASONING_ONLY",
        description=(
            "Treat a stream that has emitted only reasoning as uncommitted, so "
            "a model that thinks without ever answering falls back."
        ),
    )
    # A Gemini-shaped image request whose provider answered with a URL: MCC
    # must download the picture before it can answer (7.68.0). Off, the
    # download happens after the answer committed and a failure is the
    # client's error; on, it happens inside the attempt, so a failure falls
    # back to the next model -- which may bill a second picture.
    media_fallback_on_undownloadable: bool = Field(
        default=False,
        validation_alias="MEDIA_FALLBACK_ON_UNDOWNLOADABLE",
        description=(
            "Try the next model when a generated image cannot be downloaded, "
            "instead of returning the error."
        ),
    )
    media_param_recovery_mode: Literal["lossless", "strip_optional", "off"] = Field(
        default=MEDIA_PARAM_RECOVERY_MODE_DEFAULT,
        validation_alias="MEDIA_PARAM_RECOVERY_MODE",
        description=(
            "How media requests recover from upstream parameter refusals: "
            "lossless (default), strip_optional, or off."
        ),
    )
    media_approximate_param_mapping: bool = Field(
        default=MEDIA_APPROXIMATE_PARAM_MAPPING_DEFAULT,
        validation_alias="MEDIA_APPROXIMATE_PARAM_MAPPING",
        description=(
            "Allow approximate pixel-size to aspect-ratio rounding and "
            "nearest-enum clamping on media requests."
        ),
    )
    media_retry_ambiguous_post: bool = Field(
        default=MEDIA_RETRY_AMBIGUOUS_POST_DEFAULT,
        validation_alias="MEDIA_RETRY_AMBIGUOUS_POST",
        description=(
            "Retry ambiguous post-send 5xx or read-timeout failures on "
            "non-idempotent paid media generation POST requests. Off "
            "(default) prevents double-billing while keeping pre-connect, "
            "429, and idempotent GET/DELETE retries."
        ),
    )
    fallback_end_cleanly_after_commit: bool = Field(
        default=FALLBACK_END_CLEANLY_AFTER_COMMIT_DEFAULT,
        validation_alias="FALLBACK_END_CLEANLY_AFTER_COMMIT",
        description=(
            "End a stream that has already reached the client as a valid, "
            "truncated message when it fails, instead of an API error."
        ),
    )
    fallback_resume_after_commit: bool = Field(
        default=FALLBACK_RESUME_AFTER_COMMIT_DEFAULT,
        validation_alias="FALLBACK_RESUME_AFTER_COMMIT",
        description=(
            "Ask the next model on the route to finish an answer whose model "
            "died mid-stream, instead of only ending the message early."
        ),
    )
    stream_commit_holdback_seconds: float = Field(
        default=STREAM_COMMIT_HOLDBACK_SECONDS_DEFAULT,
        validation_alias="STREAM_COMMIT_HOLDBACK_SECONDS",
    )
    stream_commit_holdback_chars: int = Field(
        default=STREAM_COMMIT_HOLDBACK_CHARS_DEFAULT,
        validation_alias="STREAM_COMMIT_HOLDBACK_CHARS",
        description=(
            "Visible characters that must arrive before output commits, on "
            "top of the holdback seconds. 0 uses the clock alone."
        ),
    )
    stream_keepalive_idle_seconds: float = Field(
        default=STREAM_KEEPALIVE_IDLE_SECONDS_DEFAULT,
        validation_alias="STREAM_KEEPALIVE_IDLE_SECONDS",
        description=(
            "Seconds a streaming response may be silent before MCC writes a "
            "keepalive frame to the client. 0 never writes one."
        ),
    )
    stream_keepalive_interval_seconds: float = Field(
        default=STREAM_KEEPALIVE_INTERVAL_SECONDS_DEFAULT,
        validation_alias="STREAM_KEEPALIVE_INTERVAL_SECONDS",
        description="Seconds between keepalive frames while the silence lasts.",
    )
    stream_keepalive_max_seconds: float = Field(
        default=STREAM_KEEPALIVE_MAX_SECONDS_DEFAULT,
        validation_alias="STREAM_KEEPALIVE_MAX_SECONDS",
        description=(
            "Longest stretch of silence MCC keeps alive; after it the client's "
            "own idle timer runs as if keepalives did not exist. 0 = no cap."
        ),
    )
    stream_keepalive_mode: str = Field(
        default=STREAM_KEEPALIVE_MODE_DEFAULT,
        validation_alias="STREAM_KEEPALIVE_MODE",
        description=(
            "What the keepalive is on /v1/messages: ping (Anthropic's ping "
            "event), or frames (an empty delta of the model's own open text "
            "or tool-call block, falling back to ping anywhere else)."
        ),
    )
    # How often every usable provider's /models is re-read in the background.
    # Unrelated to CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY, which is a
    # Claude Code variable MCC writes and never reads.
    model_discovery_refresh_seconds: float = Field(
        default=MODEL_DISCOVERY_REFRESH_SECONDS_DEFAULT,
        validation_alias="MODEL_DISCOVERY_REFRESH_SECONDS",
        description=(
            "Seconds between background provider catalogue refreshes. "
            "0 turns the refresh off."
        ),
    )
    # Whether catalog-only models from models.dev and LiteLLM are appended
    # beside live provider listings (PR-D5, Obj 1 Q1=(a)). Off by default so
    # /v1/models, /v1beta/models and agent catalogues remain byte-identical.
    model_discovery_catalog_supplement: bool = Field(
        default=MODEL_DISCOVERY_CATALOG_SUPPLEMENT_DEFAULT,
        validation_alias="MODEL_DISCOVERY_CATALOG_SUPPLEMENT",
        description=(
            "Merge catalog-only models from models.dev and LiteLLM beside live "
            "provider listings, tagged as catalog-only (unverified on your key)."
        ),
    )
    # Whether the sweep probes models it has just discovered. Off in v1.
    model_probe_new_models: bool = Field(
        default=MODEL_PROBE_NEW_MODELS_DEFAULT,
        validation_alias="MODEL_PROBE_NEW_MODELS",
        description=(
            "Whether a model that appears in a background sweep is probed "
            "without anyone asking."
        ),
    )
    # Applied only when a rate-limited provider sends no Retry-After header.
    rate_limit_cooldown_seconds: float = Field(
        default=RATE_LIMIT_COOLDOWN_SECONDS_DEFAULT,
        validation_alias="RATE_LIMIT_COOLDOWN_SECONDS",
    )
    # The ceiling on a wait a provider published in a header. Hard-coded at
    # 3600 until 7.22.0; the default keeps that number, 0 removes the ceiling.
    rate_limit_cooldown_max_seconds: float = Field(
        default=RATE_LIMIT_COOLDOWN_MAX_SECONDS_DEFAULT,
        validation_alias="RATE_LIMIT_COOLDOWN_MAX_SECONDS",
    )
    # Whether a 429 is answered by the host's own wait, by the operator's
    # number, or by nothing at all. ``provider`` is 7.21.0 behaviour exactly.
    rate_limit_cooldown_mode: str = Field(
        default=RATE_LIMIT_COOLDOWN_MODE_DEFAULT,
        validation_alias="RATE_LIMIT_COOLDOWN_MODE",
    )
    # 8.6.0: how often the Usage page re-reads the providers whose own usage
    # route MCC can read, while the page is open and its tab is visible. 0
    # leaves the page on demand only, which is how 8.5.0 shipped.
    usage_auto_refresh_seconds: float = Field(
        default=USAGE_AUTO_REFRESH_SECONDS_DEFAULT,
        validation_alias="USAGE_AUTO_REFRESH_SECONDS",
        description=(
            "Seconds between automatic usage re-reads for the providers whose "
            "own usage route MCC can read, while the Usage page is open and "
            "its tab is visible. The poller stops while the tab is hidden, "
            "obeys a provider's own Retry-After, and backs off per provider "
            "on repeated failures. 0 turns it off and leaves the page on "
            "demand only."
        ),
    )
    # 8.7.0 (USAGE-LAYOUTS): which of the five Usage page layouts the page
    # draws. A VIEW over one payload -- no route, no payload field and no
    # poller behaviour depends on it -- so it applies without a restart and
    # without a reload.
    #
    # An unknown word falls back to the default with one log line rather than
    # refusing to start: a `.env` naming a layout a later release removed must
    # still serve a page. The admin save path refuses a bad value before it is
    # written, which is where a reader can act on it.
    usage_layout: str = Field(
        default=USAGE_LAYOUT_DEFAULT,
        validation_alias="USAGE_LAYOUT",
        description=(
            "Which layout the Usage page draws: one_screen (the default, one "
            "compact row per provider that expands in place), ledger_rows "
            "(one table row per provider), meter_board (headline figures over "
            "full-width bands of meters), dial_cards (a card per provider "
            "leading with one ring), or master_detail (a provider list beside "
            "a full inspector). Every layout shows every configured provider "
            "and the same figures; only the arrangement changes."
        ),
    )
    # The escalating bench for a key the provider keeps rejecting with
    # 401/403. Comma-separated seconds, walked by consecutive auth failures
    # and clamped at the last entry. Nothing else moves a key's health.
    credential_lockout_tiers: str = Field(
        default=CREDENTIAL_LOCKOUT_TIERS_DEFAULT,
        validation_alias="CREDENTIAL_LOCKOUT_TIERS",
    )
    # What a 429 means for the key that met it. False (the default) is 6.19.0
    # and follows the chain order: retry the same model on the same key per
    # PROVIDER_RETRY_ATTEMPTS, block that key, rotate to the next key, then the
    # next chain entry. True routes around the model: the (key, model) pair is
    # benched, the executor prefers a later model on the same provider, and
    # nothing sleeps or rotates.
    rate_limit_routes_around_model: bool = Field(
        default=RATE_LIMIT_ROUTES_AROUND_MODEL_DEFAULT,
        validation_alias="RATE_LIMIT_ROUTES_AROUND_MODEL",
    )
    # A 429 benches the (key, model) pair, not the key. This many distinct
    # models rate-limited on one key at once means the limit is the key's
    # after all, and the key is benched. 1 never scopes; 0 never escalates.
    credential_model_bench_escalation: int = Field(
        default=CREDENTIAL_MODEL_BENCH_ESCALATION_DEFAULT,
        validation_alias="CREDENTIAL_MODEL_BENCH_ESCALATION",
        ge=0,
    )
    # The install-wide ceiling on how far one request may walk a provider's
    # proxy chain. Each chain also carries its own number on its card; the
    # smaller of the two is what a request actually spends.
    proxy_max_switches_per_request: int = Field(
        default=PROXY_MAX_SWITCHES_PER_REQUEST_DEFAULT,
        validation_alias="PROXY_MAX_SWITCHES_PER_REQUEST",
        ge=PROXY_MAX_SWITCHES_PER_REQUEST_MIN,
        le=PROXY_MAX_SWITCHES_PER_REQUEST_MAX,
    )
    # Whether a background loop re-measures the addresses in every chain. Off,
    # and it stays off unless the operator asks for it: an install that never
    # opens the Proxying page makes no outbound request it was not asked to.
    proxy_check_enabled: bool = Field(
        default=PROXY_CHECK_ENABLED_DEFAULT,
        validation_alias="PROXY_CHECK_ENABLED",
    )
    # The operator's own ceiling on chain length. 0 is unlimited and is what
    # ships; a longer chain is refused at the API with a message rather than
    # quietly truncated.
    proxy_chain_max_entries: int = Field(
        default=PROXY_CHAIN_MAX_ENTRIES_DEFAULT,
        validation_alias="PROXY_CHAIN_MAX_ENTRIES",
        ge=0,
    )
    # How many of a chain's legs may hold an open HTTP client at once.
    proxy_max_open_legs: int = Field(
        default=PROXY_MAX_OPEN_LEGS_DEFAULT,
        validation_alias="PROXY_MAX_OPEN_LEGS",
        ge=PROXY_MAX_OPEN_LEGS_MIN,
        le=PROXY_MAX_OPEN_LEGS_MAX,
    )
    # How many addresses may fail live inside one request before it goes
    # Direct. 0 removes the bound.
    proxy_max_live_failures: int = Field(
        default=PROXY_MAX_LIVE_FAILURES_DEFAULT,
        validation_alias="PROXY_MAX_LIVE_FAILURES",
        ge=PROXY_MAX_LIVE_FAILURES_MIN,
        le=PROXY_MAX_LIVE_FAILURES_MAX,
    )
    # The connect timeout of a proxied leg's HTTP client, and since 7.36.1 the
    # bound on that leg's SOCKS5 handshake too -- establishing the connection,
    # in other words, rather than the TCP dial alone. Proxied legs only: an
    # unproxied client keeps HTTP_CONNECT_TIMEOUT.
    proxy_connect_timeout_seconds: float = Field(
        default=PROXY_CONNECT_TIMEOUT_SECONDS_DEFAULT,
        validation_alias="PROXY_CONNECT_TIMEOUT_SECONDS",
        ge=PROXY_CONNECT_TIMEOUT_SECONDS_MIN,
        le=PROXY_CONNECT_TIMEOUT_SECONDS_MAX,
    )
    # How long a proxied leg's HTTP clients keep an idle connection for the
    # next request (7.94.0). 0 says nothing and leaves the library's own 5 s.
    # Proxied chain legs only, like the connect timeout above.
    proxy_keepalive_seconds: float = Field(
        default=PROXY_KEEPALIVE_SECONDS_DEFAULT,
        validation_alias="PROXY_KEEPALIVE_SECONDS",
        ge=PROXY_KEEPALIVE_SECONDS_MIN,
        le=PROXY_KEEPALIVE_SECONDS_MAX,
    )
    # Whether the health re-prober re-tests benched addresses so they can come
    # back. On: a bench expiring is "due for a re-check", never "usable again".
    proxy_health_reprobe_enabled: bool = Field(
        default=PROXY_HEALTH_REPROBE_ENABLED_DEFAULT,
        validation_alias="PROXY_HEALTH_REPROBE_ENABLED",
    )
    proxy_check_interval_minutes: int = Field(
        default=PROXY_CHECK_INTERVAL_MINUTES_DEFAULT,
        validation_alias="PROXY_CHECK_INTERVAL_MINUTES",
        ge=PROXY_CHECK_INTERVAL_MINUTES_MIN,
        le=PROXY_CHECK_INTERVAL_MINUTES_MAX,
    )
    # The operator's own "what is my address" URL, asked through each proxy.
    # Empty ships no default host on purpose: this is the one leg of the check
    # that contacts somebody the operator did not already choose to talk to.
    proxy_check_exit_ip_url: str = Field(
        default=PROXY_CHECK_EXIT_IP_URL_DEFAULT,
        validation_alias="PROXY_CHECK_EXIT_IP_URL",
    )
    # The loopback ports WireGuard runner sources (7.108.0) are given, once
    # per source and then kept. Read when a source is imported or its ports
    # are picked again; a running tunnel keeps the ports it has.
    proxy_runner_ports: str = Field(
        default=PROXY_RUNNER_PORTS_DEFAULT,
        validation_alias="PROXY_RUNNER_PORTS",
    )
    # Whether the named proxy feeds are re-read on a timer. Off, and it is only
    # half the consent: which feeds may be read at all is chosen on the
    # Proxying page and is empty until somebody ticks one.
    proxy_feed_refresh_enabled: bool = Field(
        default=PROXY_FEED_REFRESH_ENABLED_DEFAULT,
        validation_alias="PROXY_FEED_REFRESH_ENABLED",
    )
    proxy_feed_refresh_minutes: int = Field(
        default=PROXY_FEED_REFRESH_MINUTES_DEFAULT,
        validation_alias="PROXY_FEED_REFRESH_MINUTES",
        ge=PROXY_FEED_REFRESH_MINUTES_MIN,
        le=PROXY_FEED_REFRESH_MINUTES_MAX,
    )
    # How many of the addresses a fetch offers are tested and kept. 0 is
    # unlimited and is what ships: chains have been unlimited since 7.19.0, so
    # a ceiling on the offer would be the tool inventing one.
    proxy_candidates_max: int = Field(
        default=PROXY_CANDIDATES_MAX_DEFAULT,
        validation_alias="PROXY_CANDIDATES_MAX",
        ge=PROXY_CANDIDATES_MAX_MIN,
        le=PROXY_CANDIDATES_MAX_MAX,
    )
    # How many addresses one fetch tests at once. The Test and Add buttons keep
    # their own, much smaller, bound: this sweep is hundreds of addresses with
    # nobody watching a single row.
    proxy_fetch_test_concurrency: int = Field(
        default=PROXY_FETCH_TEST_CONCURRENCY_DEFAULT,
        validation_alias="PROXY_FETCH_TEST_CONCURRENCY",
        ge=PROXY_FETCH_TEST_CONCURRENCY_MIN,
        le=PROXY_FETCH_TEST_CONCURRENCY_MAX,
    )
    # Whether the number above is a count of addresses or a percentage of
    # however many the feeds offered. ``fixed`` is 7.21.0 behaviour exactly.
    proxy_fetch_concurrency_mode: str = Field(
        default=PROXY_FETCH_CONCURRENCY_MODE_DEFAULT,
        validation_alias="PROXY_FETCH_CONCURRENCY_MODE",
    )
    # How far a fetch sweep's test of one address goes. ``tls`` finishes the
    # handshake through the tunnel and sends no request; ``request`` is the
    # 7.22.1 check. Add, Test and "Add all working" always use ``request``.
    proxy_fetch_check_depth: str = Field(
        default=PROXY_FETCH_CHECK_DEPTH_DEFAULT,
        validation_alias="PROXY_FETCH_CHECK_DEPTH",
    )
    # The TCP step's own ceiling during a fetch sweep. The HTTPS leg that
    # follows keeps PROXY_CHECK_TIMEOUT_SECONDS.
    proxy_fetch_connect_timeout_seconds: float = Field(
        default=PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_DEFAULT,
        validation_alias="PROXY_FETCH_CONNECT_TIMEOUT_SECONDS",
        ge=PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_MIN,
        le=PROXY_FETCH_CONNECT_TIMEOUT_SECONDS_MAX,
    )
    # How long any single leg of an address check may take. Ten seconds is what
    # every release up to 7.23.0 used; the setting exposes that number, it does
    # not change it.
    proxy_check_timeout_seconds: float = Field(
        default=PROXY_CHECK_TIMEOUT_SECONDS_DEFAULT,
        validation_alias="PROXY_CHECK_TIMEOUT_SECONDS",
        ge=PROXY_CHECK_TIMEOUT_SECONDS_MIN,
        le=PROXY_CHECK_TIMEOUT_SECONDS_MAX,
    )
    # How hard a check tries before it calls an address dead: the fetch's
    # confirm rounds after its screen, and the total tries the re-prober,
    # "Test all" and "Add all working" give an address (1 there = pre-7.53.0).
    # The single-row Test is always one try.
    proxy_check_confirm_attempts: int = Field(
        default=PROXY_CHECK_CONFIRM_ATTEMPTS_DEFAULT,
        validation_alias="PROXY_CHECK_CONFIRM_ATTEMPTS",
        ge=PROXY_CHECK_CONFIRM_ATTEMPTS_MIN,
        le=PROXY_CHECK_CONFIRM_ATTEMPTS_MAX,
    )
    # Seconds between those tries.
    proxy_check_confirm_spacing_seconds: float = Field(
        default=PROXY_CHECK_CONFIRM_SPACING_SECONDS_DEFAULT,
        validation_alias="PROXY_CHECK_CONFIRM_SPACING_SECONDS",
        ge=PROXY_CHECK_CONFIRM_SPACING_SECONDS_MIN,
        le=PROXY_CHECK_CONFIRM_SPACING_SECONDS_MAX,
    )
    # Setup time above which a working address is labelled "slow". A label,
    # never a verdict: a slow address is kept and selectable.
    proxy_check_slow_ms: int = Field(
        default=PROXY_CHECK_SLOW_MS_DEFAULT,
        validation_alias="PROXY_CHECK_SLOW_MS",
        ge=PROXY_CHECK_SLOW_MS_MIN,
        le=PROXY_CHECK_SLOW_MS_MAX,
    )
    # Whether a fetch pauses, marking nothing dead, while this machine's own
    # connection to the destination host is failing.
    proxy_check_link_guard: bool = Field(
        default=PROXY_CHECK_LINK_GUARD_DEFAULT,
        validation_alias="PROXY_CHECK_LINK_GUARD",
    )
    # The shortest time between two automatic speed orders written into one
    # chain ("Keep the fastest healthy proxy first"). A stability choice.
    proxy_order_resort_minutes: int = Field(
        default=PROXY_ORDER_RESORT_MINUTES_DEFAULT,
        validation_alias="PROXY_ORDER_RESORT_MINUTES",
        ge=PROXY_ORDER_RESORT_MINUTES_MIN,
        le=PROXY_ORDER_RESORT_MINUTES_MAX,
    )
    # The half-life, in minutes, of an address's standing in the speed order
    # since a real request last succeeded through it (7.94.0). 0 is the speed
    # order exactly as 7.56.0 wrote it.
    proxy_order_recency_half_life_minutes: int = Field(
        default=PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_DEFAULT,
        validation_alias="PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES",
        ge=PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_MIN,
        le=PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES_MAX,
    )
    # How many addresses a check sweep has in flight. Not the fetch sweep --
    # this paces the background health re-probe and the operator's own Add.
    proxy_check_max_concurrency: int = Field(
        default=PROXY_CHECK_MAX_CONCURRENCY_DEFAULT,
        validation_alias="PROXY_CHECK_MAX_CONCURRENCY",
        ge=PROXY_CHECK_MAX_CONCURRENCY_MIN,
        le=PROXY_CHECK_MAX_CONCURRENCY_MAX,
    )
    # How long one feed has to answer before it is written off for that pass.
    proxy_feed_timeout_seconds: float = Field(
        default=PROXY_FEED_TIMEOUT_SECONDS_DEFAULT,
        validation_alias="PROXY_FEED_TIMEOUT_SECONDS",
        ge=PROXY_FEED_TIMEOUT_SECONDS_MIN,
        le=PROXY_FEED_TIMEOUT_SECONDS_MAX,
    )
    # How many feed URLs the store will hold.
    proxy_feed_max: int = Field(
        default=PROXY_FEED_MAX_DEFAULT,
        validation_alias="PROXY_FEED_MAX",
        ge=PROXY_FEED_MAX_MIN,
        le=PROXY_FEED_MAX_MAX,
    )
    # How many addresses one bulk Add or Discard may carry.
    proxy_candidate_bulk_max: int = Field(
        default=PROXY_CANDIDATE_BULK_MAX_DEFAULT,
        validation_alias="PROXY_CANDIDATE_BULK_MAX",
        ge=PROXY_CANDIDATE_BULK_MAX_MIN,
        le=PROXY_CANDIDATE_BULK_MAX_MAX,
    )
    # The longest a proven address may sit unwritten while a fetch runs.
    proxy_fetch_persist_interval_seconds: float = Field(
        default=PROXY_FETCH_PERSIST_INTERVAL_SECONDS_DEFAULT,
        validation_alias="PROXY_FETCH_PERSIST_INTERVAL_SECONDS",
        ge=PROXY_FETCH_PERSIST_INTERVAL_SECONDS_MIN,
        le=PROXY_FETCH_PERSIST_INTERVAL_SECONDS_MAX,
    )
    # How long an address sits out after the upstream answered with a failure
    # class the operator armed and published no wait of its own. The address
    # equivalent of RATE_LIMIT_COOLDOWN_SECONDS, and 0 reads the same way:
    # nothing is benched unless the provider timed the bench itself.
    proxy_cooldown_seconds: float = Field(
        default=PROXY_COOLDOWN_SECONDS_DEFAULT,
        validation_alias="PROXY_COOLDOWN_SECONDS",
        ge=PROXY_COOLDOWN_SECONDS_MIN,
        le=PROXY_COOLDOWN_SECONDS_MAX,
    )
    # The ceiling on a wait the provider did publish for an address, so a
    # hostile or mistaken Retry-After cannot hold one out of the chain for a
    # day.
    proxy_cooldown_max_seconds: float = Field(
        default=PROXY_COOLDOWN_MAX_SECONDS_DEFAULT,
        validation_alias="PROXY_COOLDOWN_MAX_SECONDS",
        ge=PROXY_COOLDOWN_MAX_SECONDS_MIN,
        le=PROXY_COOLDOWN_MAX_SECONDS_MAX,
    )
    # The escalating re-probe ladder for an address that would not carry a
    # request at all. Comma-separated seconds, one step per consecutive
    # failure, clamped at the last entry -- the same shape and the same rules
    # as CREDENTIAL_LOCKOUT_TIERS, for the connection instead of the key.
    proxy_reachability_tiers: str = Field(
        default=PROXY_REACHABILITY_TIERS_DEFAULT,
        validation_alias="PROXY_REACHABILITY_TIERS",
    )
    # Backoff between a provider's own retries of a 429 or 5xx.
    provider_retry_backoff_base_seconds: float = Field(
        default=PROVIDER_RETRY_BACKOFF_BASE_SECONDS_DEFAULT,
        validation_alias="PROVIDER_RETRY_BACKOFF_BASE_SECONDS",
    )
    provider_retry_backoff_max_seconds: float = Field(
        default=PROVIDER_RETRY_BACKOFF_MAX_SECONDS_DEFAULT,
        validation_alias="PROVIDER_RETRY_BACKOFF_MAX_SECONDS",
    )
    provider_retry_backoff_jitter_seconds: float = Field(
        default=PROVIDER_RETRY_BACKOFF_JITTER_SECONDS_DEFAULT,
        validation_alias="PROVIDER_RETRY_BACKOFF_JITTER_SECONDS",
    )
    # Shortest cooldown worth routing a model around rather than waiting out.
    fallback_cooldown_step_over_floor: float = Field(
        default=FALLBACK_COOLDOWN_STEP_OVER_FLOOR_DEFAULT,
        validation_alias="FALLBACK_COOLDOWN_STEP_OVER_FLOOR",
    )
    # Longest text stored per field; longer text is truncated, which also bounds
    # what content search can ever find.
    request_log_text_max_chars: int = Field(
        default=REQUEST_LOG_TEXT_MAX_CHARS_DEFAULT,
        validation_alias="REQUEST_LOG_TEXT_MAX_CHARS",
    )
    # zstd level for request bodies written from now on; stored rows keep
    # theirs, and reading never depends on it. Applied on Save, no restart.
    request_log_compression_level: int = Field(
        default=REQUEST_LOG_COMPRESSION_LEVEL_DEFAULT,
        validation_alias="REQUEST_LOG_COMPRESSION_LEVEL",
    )
    # Pending writes held in memory. When this fills, records are dropped.
    request_log_queue_max_size: int = Field(
        default=REQUEST_LOG_QUEUE_MAX_SIZE_DEFAULT,
        validation_alias="REQUEST_LOG_QUEUE_MAX_SIZE",
    )

    # ==================== Per-Provider Proxy ====================
    nvidia_nim_proxy: str = Field(default="", validation_alias="NVIDIA_NIM_PROXY")
    open_router_proxy: str = Field(default="", validation_alias="OPENROUTER_PROXY")
    mistral_proxy: str = Field(default="", validation_alias="MISTRAL_PROXY")
    mistral_vibe_proxy: str = Field(default="", validation_alias="MISTRAL_VIBE_PROXY")
    codestral_proxy: str = Field(default="", validation_alias="CODESTRAL_PROXY")
    lmstudio_proxy: str = Field(default="", validation_alias="LMSTUDIO_PROXY")
    llamacpp_proxy: str = Field(default="", validation_alias="LLAMACPP_PROXY")
    kimi_proxy: str = Field(default="", validation_alias="KIMI_PROXY")
    kimi_coding_proxy: str = Field(default="", validation_alias="KIMI_CODING_PROXY")
    chatgpt_oauth_proxy: str = Field(default="", validation_alias="CHATGPT_OAUTH_PROXY")
    wafer_proxy: str = Field(default="", validation_alias="WAFER_PROXY")
    minimax_proxy: str = Field(default="", validation_alias="MINIMAX_PROXY")
    opencode_proxy: str = Field(default="", validation_alias="OPENCODE_PROXY")
    opencode_go_proxy: str = Field(default="", validation_alias="OPENCODE_GO_PROXY")
    vercel_ai_gateway_proxy: str = Field(
        default="", validation_alias="VERCEL_AI_GATEWAY_PROXY"
    )
    huggingface_proxy: str = Field(default="", validation_alias="HUGGINGFACE_PROXY")
    cohere_proxy: str = Field(default="", validation_alias="COHERE_PROXY")
    github_models_proxy: str = Field(default="", validation_alias="GITHUB_MODELS_PROXY")
    sambanova_proxy: str = Field(default="", validation_alias="SAMBANOVA_PROXY")
    zai_proxy: str = Field(default="", validation_alias="ZAI_PROXY")
    fireworks_proxy: str = Field(default="", validation_alias="FIREWORKS_PROXY")
    novita_proxy: str = Field(default="", validation_alias="NOVITA_PROXY")
    nous_proxy: str = Field(default="", validation_alias="NOUS_PROXY")
    kilo_proxy: str = Field(default="", validation_alias="KILO_PROXY")
    anthropic_proxy: str = Field(default="", validation_alias="ANTHROPIC_PROXY")
    anthropic_oauth_proxy: str = Field(
        default="", validation_alias="ANTHROPIC_OAUTH_PROXY"
    )
    commandcode_proxy: str = Field(default="", validation_alias="COMMANDCODE_PROXY")
    cline_proxy: str = Field(default="", validation_alias="CLINE_PROXY")
    alibaba_proxy: str = Field(default="", validation_alias="ALIBABA_PROXY")
    alibaba_cn_proxy: str = Field(default="", validation_alias="ALIBABA_CN_PROXY")
    alibaba_coding_proxy: str = Field(
        default="", validation_alias="ALIBABA_CODING_PROXY"
    )
    alibaba_coding_cn_proxy: str = Field(
        default="", validation_alias="ALIBABA_CODING_CN_PROXY"
    )
    cloudflare_proxy: str = Field(default="", validation_alias="CLOUDFLARE_PROXY")
    deepseek_proxy: str = Field(default="", validation_alias="DEEPSEEK_PROXY")
    azure_openai_proxy: str = Field(default="", validation_alias="AZURE_OPENAI_PROXY")
    gemini_proxy: str = Field(default="", validation_alias="GEMINI_PROXY")
    vertex_proxy: str = Field(default="", validation_alias="VERTEX_PROXY")
    openai_proxy: str = Field(default="", validation_alias="OPENAI_PROXY")
    groq_proxy: str = Field(default="", validation_alias="GROQ_PROXY")
    cerebras_proxy: str = Field(default="", validation_alias="CEREBRAS_PROXY")
    ollama_cloud_proxy: str = Field(default="", validation_alias="OLLAMA_CLOUD_PROXY")
    qwencloud_proxy: str = Field(default="", validation_alias="QWENCLOUD_PROXY")
    qwencloud_coding_proxy: str = Field(
        default="", validation_alias="QWENCLOUD_CODING_PROXY"
    )
    agnes_proxy: str = Field(default="", validation_alias="AGNES_PROXY")
    zenmux_proxy: str = Field(default="", validation_alias="ZENMUX_PROXY")
    wandb_proxy: str = Field(default="", validation_alias="WANDB_PROXY")
    bedrock_proxy: str = Field(default="", validation_alias="BEDROCK_PROXY")
    tokenrouter_proxy: str = Field(default="", validation_alias="TOKENROUTER_PROXY")
    nararoute_proxy: str = Field(default="", validation_alias="NARAROUTE_PROXY")
    hypercharm_proxy: str = Field(default="", validation_alias="HYPERCHARM_PROXY")
    bai_proxy: str = Field(default="", validation_alias="BAI_PROXY")
    inferhub_proxy: str = Field(default="", validation_alias="INFERHUB_PROXY")
    xai_proxy: str = Field(default="", validation_alias="XAI_PROXY")
    together_proxy: str = Field(default="", validation_alias="TOGETHER_PROXY")
    deepinfra_proxy: str = Field(default="", validation_alias="DEEPINFRA_PROXY")
    siliconflow_proxy: str = Field(default="", validation_alias="SILICONFLOW_PROXY")
    nebius_proxy: str = Field(default="", validation_alias="NEBIUS_PROXY")
    chutes_proxy: str = Field(default="", validation_alias="CHUTES_PROXY")
    featherless_proxy: str = Field(default="", validation_alias="FEATHERLESS_PROXY")

    # ==================== Provider Rate Limiting ====================
    provider_rate_limit: int = Field(
        default=PROVIDER_RATE_LIMIT_DEFAULT, validation_alias="PROVIDER_RATE_LIMIT"
    )
    provider_rate_window: int = Field(
        default=PROVIDER_RATE_WINDOW_DEFAULT, validation_alias="PROVIDER_RATE_WINDOW"
    )
    provider_max_concurrency: int = Field(
        default=300, validation_alias="PROVIDER_MAX_CONCURRENCY"
    )
    reasoning_policy: ReasoningPreference = Field(
        default=ReasoningPreference.CLIENT,
        validation_alias="REASONING_POLICY",
    )
    reasoning_adaptive: str = Field(
        default=REASONING_ADAPTIVE_DEFAULT,
        validation_alias="REASONING_ADAPTIVE",
    )
    reasoning_mythos: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_MYTHOS",
    )
    reasoning_fable: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_FABLE",
    )
    reasoning_opus: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_OPUS",
    )
    reasoning_sonnet: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_SONNET",
    )
    reasoning_haiku: ReasoningPreference = Field(
        default=ReasoningPreference.INHERIT,
        validation_alias="REASONING_HAIKU",
    )
    # How long a host should keep the prompt cache when MCC chooses (7.104.0):
    # ``client`` (the global default) chooses nothing, ``inherit`` (each
    # tier's default) defers to the global, minutes 1-60 are adapted to the
    # destination host's own lifetimes. Same tiers as ``REASONING_<TIER>``.
    prompt_cache_ttl: str = Field(
        default=PROMPT_CACHE_TTL_DEFAULT,
        validation_alias="PROMPT_CACHE_TTL",
    )
    prompt_cache_ttl_mythos: str = Field(
        default=PROMPT_CACHE_TTL_TIER_DEFAULT,
        validation_alias="PROMPT_CACHE_TTL_MYTHOS",
    )
    prompt_cache_ttl_fable: str = Field(
        default=PROMPT_CACHE_TTL_TIER_DEFAULT,
        validation_alias="PROMPT_CACHE_TTL_FABLE",
    )
    prompt_cache_ttl_opus: str = Field(
        default=PROMPT_CACHE_TTL_TIER_DEFAULT,
        validation_alias="PROMPT_CACHE_TTL_OPUS",
    )
    prompt_cache_ttl_sonnet: str = Field(
        default=PROMPT_CACHE_TTL_TIER_DEFAULT,
        validation_alias="PROMPT_CACHE_TTL_SONNET",
    )
    prompt_cache_ttl_haiku: str = Field(
        default=PROMPT_CACHE_TTL_TIER_DEFAULT,
        validation_alias="PROMPT_CACHE_TTL_HAIKU",
    )
    # Whether a Responses body asks the host for parallel tool calls (8.15.0).
    # One value for every Responses door -- the ChatGPT subscription and the
    # shared transport OpenCode Zen/Go are served on -- because the field is a
    # property of the protocol rather than of a host. Read where the body is
    # built, so a save applies to the next request with no restart and no
    # provider rebuild. True ships by the user's decision (2026-11-08); false
    # reproduces every byte v8.14.3 sent.
    responses_parallel_tool_calls: bool = Field(
        default=RESPONSES_PARALLEL_TOOL_CALLS_DEFAULT,
        validation_alias="RESPONSES_PARALLEL_TOOL_CALLS",
    )
    # Whether a Responses body carries the host's own opaque reasoning item back
    # to it on the next turn (8.16.0). One value for every Responses door, for
    # the same reason the field above is: it is a property of the protocol, not
    # of a host. Read where the body is built, so a save applies to the next
    # request with no restart and no provider rebuild.
    #
    # False ships by the user's decision (2026-11-09, Q2): IV.7 requires that
    # with no new preference set the bodies are byte-identical, and the flip is
    # its own PR behind four gates. False reproduces every byte v8.15.1 sent.
    responses_carrier_replay: bool = Field(
        default=RESPONSES_CARRIER_REPLAY_DEFAULT,
        validation_alias="RESPONSES_CARRIER_REPLAY",
    )
    # Whether a Responses body replays an earlier turn's *readable* reasoning as
    # a summary-only ``reasoning`` item (8.17.0). A separate field from the one
    # above on purpose: they are two mechanisms with two failure modes and two
    # pieces of evidence, and "everything is toggleable" means one switch each.
    # Read where the body is built, so a save applies to the next request with
    # no restart and no provider rebuild.
    #
    # True ships by the user's ROUND 9 decision (2026-11-09, "nothing is lost",
    # "all toggleable"): a feature that defaults off does nothing. False
    # reproduces every byte v8.16.3 sent.
    responses_plaintext_replay: bool = Field(
        default=RESPONSES_PLAINTEXT_REPLAY_DEFAULT,
        validation_alias="RESPONSES_PLAINTEXT_REPLAY",
    )
    # Whether the response direction applies the *wider* reasoning-detail rules
    # on a Chat host that declares ``structured_reasoning_details`` (8.20.0).
    # The declaration is per-host data and lives on the profile; this is the
    # operator's switch, and it is the one IV.7's opt-in rule applies to.
    # Read where the delta is handled, so a save applies to the next request
    # with no restart and no provider rebuild.
    #
    # False ships by the user's Q7 decision (2026-11-11, "both new settings
    # OFF"). Off is v8.19.0 byte for byte: the OpenRouter-dialect gateways keep
    # the narrow rules they have always run, and every profile that declares
    # nothing keeps producing no events at all. That is why this gate selects
    # wide-versus-narrow rather than run-versus-not.
    chat_structured_reasoning: bool = Field(
        default=CHAT_STRUCTURED_REASONING_DEFAULT,
        validation_alias="CHAT_STRUCTURED_REASONING",
    )

    # ==================== HTTP Client Timeouts ====================
    http_read_timeout: float = Field(
        default=300.0, validation_alias="HTTP_READ_TIMEOUT"
    )
    http_write_timeout: float = Field(
        default=60.0, validation_alias="HTTP_WRITE_TIMEOUT"
    )
    http_connect_timeout: float = Field(
        default=HTTP_CONNECT_TIMEOUT_DEFAULT,
        validation_alias="HTTP_CONNECT_TIMEOUT",
    )

    # ==================== Optimizations ====================
    enable_title_generation_skip: bool = True
    enable_suggestion_mode_skip: bool = True
    # Answer a client harness's tiny startup "Say OK" reachability probe
    # locally instead of spending a real upstream call. The reply echoes the
    # routed model, so a routing substitution is still detected; upstream
    # liveness is proven by the run's first real request.
    enable_probe_auto_response: bool = True

    # ==================== Tool-Result Images =================================
    # An image a tool handed back -- a screenshot, a Read of a PNG -- is nested
    # inside the tool result. No OpenAI-format chat message can carry one
    # there, so before it is sent it is either moved into a following user
    # message or replaced by a sentence. This chooses which.
    tool_result_image_delivery: str = Field(
        default=TOOL_RESULT_IMAGE_DELIVERY_DEFAULT,
        validation_alias="TOOL_RESULT_IMAGE_DELIVERY",
    )

    # ==================== Outbound Image Size ================================
    # Shrink an oversized picture before it is sent, once per attempt, on the
    # deep copy the router already takes -- so every dialect converter is
    # handed pre-shrunk data and the client's own request is never mutated.
    # On by default, to the budget Anthropic itself resizes to: token-neutral
    # on three of the four billing families because they already do this
    # server-side, and a real 41% saving on the fourth (OpenAI's patch-billed
    # models), which is also the one case where the model genuinely sees less.
    # 0 sends what the client sent.
    image_max_long_edge: int = Field(
        default=IMAGE_MAX_LONG_EDGE_DEFAULT,
        validation_alias="IMAGE_MAX_LONG_EDGE",
    )
    # Re-encode a resized image as JPEG at this quality. 0 -- the default --
    # never changes the format, because these are screenshots of text and code
    # and that is the worst case for JPEG ringing. Skipped for any image with
    # an alpha channel whatever this says.
    image_jpeg_quality: int = Field(
        default=IMAGE_JPEG_QUALITY_DEFAULT,
        validation_alias="IMAGE_JPEG_QUALITY",
    )
    # OpenAI's per-image fidelity knob. `auto` emits no field at all, which is
    # unchanged behaviour; it is meaningless outside the OpenAI dialects and is
    # not emitted there.
    image_detail: str = Field(
        default=IMAGE_DETAIL_DEFAULT,
        validation_alias="IMAGE_DETAIL",
    )

    # ==================== Vision Adapter Mode ================================
    # What happens when a request carries an image and the model its route
    # picked is published as unable to read one. `route` diverts the whole
    # request to MODEL_VISION; `describe` asks MODEL_VISION what the picture
    # shows and lets the route's own model answer with that text in hand.
    vision_adapter_mode: str = Field(
        default=VISION_ADAPTER_MODE_DEFAULT,
        validation_alias="VISION_ADAPTER_MODE",
    )
    # How many images of one request describe mode has in flight at once.
    describe_concurrency: int = Field(
        default=DESCRIBE_CONCURRENCY_DEFAULT,
        validation_alias="DESCRIBE_CONCURRENCY",
        ge=DESCRIBE_CONCURRENCY_MIN,
        le=DESCRIBE_CONCURRENCY_MAX,
    )

    # ==================== Catalogue caches and learned facts ================
    # How long the models.dev catalogue on disk counts as fresh, and how long
    # one fetch of it may take. Neither is on the request path.
    models_dev_cache_ttl_seconds: int = Field(
        default=MODELS_DEV_CACHE_TTL_SECONDS_DEFAULT,
        validation_alias="MODELS_DEV_CACHE_TTL_SECONDS",
        ge=MODELS_DEV_CACHE_TTL_SECONDS_MIN,
        le=MODELS_DEV_CACHE_TTL_SECONDS_MAX,
    )
    models_dev_fetch_timeout_seconds: float = Field(
        default=MODELS_DEV_FETCH_TIMEOUT_SECONDS_DEFAULT,
        validation_alias="MODELS_DEV_FETCH_TIMEOUT_SECONDS",
        ge=MODELS_DEV_FETCH_TIMEOUT_SECONDS_MIN,
        le=MODELS_DEV_FETCH_TIMEOUT_SECONDS_MAX,
    )
    # The same pair for the LiteLLM price table, which is what a request is
    # costed against when the host reported no price of its own.
    litellm_cache_ttl_seconds: int = Field(
        default=LITELLM_CACHE_TTL_SECONDS_DEFAULT,
        validation_alias="LITELLM_CACHE_TTL_SECONDS",
        ge=LITELLM_CACHE_TTL_SECONDS_MIN,
        le=LITELLM_CACHE_TTL_SECONDS_MAX,
    )
    litellm_fetch_timeout_seconds: float = Field(
        default=LITELLM_FETCH_TIMEOUT_SECONDS_DEFAULT,
        validation_alias="LITELLM_FETCH_TIMEOUT_SECONDS",
        ge=LITELLM_FETCH_TIMEOUT_SECONDS_MIN,
        le=LITELLM_FETCH_TIMEOUT_SECONDS_MAX,
    )
    # OpenRouter's own live model list as a rung for every provider (7.84.0):
    # fetched at the models.dev cadence through the OpenRouter proxy chain,
    # read by the Models page, the kind lists and the agent catalogues. Off:
    # no fetch, and every output is what it was before the rung existed.
    model_metadata_openrouter_live: bool = Field(
        default=MODEL_METADATA_OPENROUTER_LIVE_DEFAULT,
        validation_alias="MODEL_METADATA_OPENROUTER_LIVE",
    )
    # LiteLLM's model map as a decoupled metadata rung (Obj 1 Q2): on by
    # default, sharing the single litellm-prices.json download with billing.
    # Turning billing off while this stays on NEVER alters request pricing.
    model_metadata_litellm_enabled: bool = Field(
        default=MODEL_METADATA_LITELLM_ENABLED_DEFAULT,
        validation_alias="MODEL_METADATA_LITELLM_ENABLED",
    )
    # How long each evidence class of a learned fact stays applicable. Read per
    # fact, so a change here applies without a restart.
    stated_fact_ttl_seconds: float = Field(
        default=STATED_FACT_TTL_SECONDS_DEFAULT,
        validation_alias="STATED_FACT_TTL_SECONDS",
        ge=FACT_TTL_SECONDS_MIN,
        le=FACT_TTL_SECONDS_MAX,
    )
    inferred_fact_ttl_seconds: float = Field(
        default=INFERRED_FACT_TTL_SECONDS_DEFAULT,
        validation_alias="INFERRED_FACT_TTL_SECONDS",
        ge=FACT_TTL_SECONDS_MIN,
        le=FACT_TTL_SECONDS_MAX,
    )
    withheld_fact_ttl_seconds: float = Field(
        default=WITHHELD_FACT_TTL_SECONDS_DEFAULT,
        validation_alias="WITHHELD_FACT_TTL_SECONDS",
        ge=FACT_TTL_SECONDS_MIN,
        le=FACT_TTL_SECONDS_MAX,
    )

    # ==================== Tool-Result Trimming (Read / Grep / Glob) ==========
    # Off by default, and deliberately so: this layer is the only thing in the
    # proxy that changes what the model is allowed to see. A fresh install must
    # produce a byte-identical request, which is what the master switch below
    # guarantees -- it beats every per-rule mode, so there is one way to turn
    # the whole layer off and no partial states.
    enable_tool_result_trimming: bool = Field(
        default=False, validation_alias="ENABLE_TOOL_RESULT_TRIMMING"
    )
    # Each rule is off / observe / on. `observe` is the safety story: it records
    # what the rule would have removed from real traffic while changing nothing
    # on the wire, so a rule can be watched before it is trusted.
    tool_result_trim_read: str = Field(
        default="off", validation_alias="TOOL_RESULT_TRIM_READ"
    )
    tool_result_trim_grep: str = Field(
        default="off", validation_alias="TOOL_RESULT_TRIM_GREP"
    )
    tool_result_trim_glob: str = Field(
        default="off", validation_alias="TOOL_RESULT_TRIM_GLOB"
    )
    # Longest a single tool result may be before a rule considers it at all.
    # See config/constants.py for the measured distribution behind the default.
    tool_result_trim_threshold_chars: int = Field(
        default=TOOL_RESULT_TRIM_THRESHOLD_CHARS_DEFAULT,
        validation_alias="TOOL_RESULT_TRIM_THRESHOLD_CHARS",
    )
    # Kept from the start and the end of a trimmed body. The head carries the
    # path and opening line numbers, the tail carries the last matches; only the
    # middle can be replaced by a marker without costing the ability to navigate
    # what is left.
    tool_result_trim_keep_head_chars: int = Field(
        default=TOOL_RESULT_TRIM_KEEP_HEAD_CHARS_DEFAULT,
        validation_alias="TOOL_RESULT_TRIM_KEEP_HEAD_CHARS",
    )
    tool_result_trim_keep_tail_chars: int = Field(
        default=TOOL_RESULT_TRIM_KEEP_TAIL_CHARS_DEFAULT,
        validation_alias="TOOL_RESULT_TRIM_KEEP_TAIL_CHARS",
    )
    # How many of the newest attributable results are never touched.
    tool_result_trim_protect_recent_results: int = Field(
        default=TOOL_RESULT_TRIM_PROTECT_RECENT_DEFAULT,
        validation_alias="TOOL_RESULT_TRIM_PROTECT_RECENT_RESULTS",
    )

    # ==================== Local web server tools (web_search / web_fetch) ====================
    # On by default to match the shipped env template (env.example) and the
    # dashboard manifest. These tools perform outbound HTTP from the proxy, so
    # operators who do not want that can set ENABLE_WEB_SERVER_TOOLS=false.
    enable_web_server_tools: bool = Field(
        default=True, validation_alias="ENABLE_WEB_SERVER_TOOLS"
    )
    # Comma-separated URL schemes allowed for web_fetch (default: http,https).
    web_fetch_allowed_schemes: str = Field(
        default="http,https", validation_alias="WEB_FETCH_ALLOWED_SCHEMES"
    )
    # When true, skip private/loopback/link-local IP blocking for web_fetch (lab only).
    web_fetch_allow_private_networks: bool = Field(
        default=True, validation_alias="WEB_FETCH_ALLOW_PRIVATE_NETWORKS"
    )
    # What web_fetch makes of an HTML page's text (7.120.0): "trafilatura" --
    # main content as markdown with links and tables, imported on the first
    # fetch that needs it -- or "basic", every text node one per line, the
    # bytes every release before this one returned (the escape hatch).
    web_fetch_extractor: str = Field(
        default=WEB_FETCH_EXTRACTOR_DEFAULT,
        validation_alias="WEB_FETCH_EXTRACTOR",
    )

    # ==================== Web Search Providers ====================
    # Master kill switch for web search across all doors (8.77.0).
    # Keeps web_fetch enabled when ENABLE_WEB_SERVER_TOOLS=true.
    web_search_enabled: bool = Field(
        default=WEB_SEARCH_ENABLED_DEFAULT,
        validation_alias="WEB_SEARCH_ENABLED",
    )
    # Ordered search chain (7.112.0; default "ddgs,legacy" since 8.77.0):
    # provider ids from the catalogue plus "legacy", comma-separated, a repeat
    # tried again at its place. Its keys follow the model providers' key, 429,
    # lockout and retry rules.
    web_search_chain: str | None = Field(
        default=WEB_SEARCH_CHAIN_DEFAULT, validation_alias="WEB_SEARCH_CHAIN"
    )
    # Entries of WEB_SEARCH_CHAIN that are paused (a set: every occurrence).
    web_search_chain_paused: str | None = Field(
        default=None, validation_alias="WEB_SEARCH_CHAIN_PAUSED"
    )
    # Comma-separated FailureKind values that end WEB_SEARCH_CHAIN without
    # trying the next service (decoupled from LLM FALLBACK_SKIP_KINDS, 8.33.0).
    web_search_chain_skip_kinds: str = Field(
        default=WEB_SEARCH_CHAIN_SKIP_KINDS_DEFAULT,
        validation_alias="WEB_SEARCH_CHAIN_SKIP_KINDS",
    )
    # Dedicated cooldown duration in seconds when a search key reports
    # exhausted credits/quota (402 / 432 / 433 / search quota refusal, 8.33.0).
    web_search_quota_cooldown_seconds: float = Field(
        default=WEB_SEARCH_QUOTA_COOLDOWN_SECONDS_DEFAULT,
        validation_alias="WEB_SEARCH_QUOTA_COOLDOWN_SECONDS",
    )
    # Whether an HTTP 200 search response with 0 results advances to the next
    # fallback entry in WEB_SEARCH_CHAIN or an auto/fallback route (8.33.0).
    web_search_fallback_on_empty: bool = Field(
        default=WEB_SEARCH_FALLBACK_ON_EMPTY_DEFAULT,
        validation_alias="WEB_SEARCH_FALLBACK_ON_EMPTY",
    )
    # The least time, in seconds, between two requests of the keyless
    # DuckDuckGo hop (the "legacy" route entry, 7.119.0). 0 sends them back to
    # back, as before; read per request, so a save applies to the next search.
    websearch_legacy_min_interval_seconds: float = Field(
        default=WEBSEARCH_LEGACY_MIN_INTERVAL_SECONDS_DEFAULT,
        validation_alias="WEBSEARCH_LEGACY_MIN_INTERVAL_SECONDS",
    )
    # Short-TTL in-memory deduplication cache for identical DuckDuckGo (ddgs
    # and legacy) searches; 0 disables.
    web_search_cache_ttl_seconds: int = Field(
        default=WEB_SEARCH_CACHE_TTL_SECONDS_DEFAULT,
        validation_alias="WEB_SEARCH_CACHE_TTL_SECONDS",
    )
    # One optional credential per provider; comma-separate multiple keys for rotation.
    ollama_search_api_key: str | None = Field(
        default=None, validation_alias="OLLAMA_SEARCH_API_KEY"
    )
    exa_api_key: str | None = Field(default=None, validation_alias="EXA_API_KEY")
    tavily_api_key: str | None = Field(default=None, validation_alias="TAVILY_API_KEY")
    brave_search_api_key: str | None = Field(
        default=None, validation_alias="BRAVE_SEARCH_API_KEY"
    )
    jina_api_key: str | None = Field(default=None, validation_alias="JINA_API_KEY")
    serper_api_key: str | None = Field(default=None, validation_alias="SERPER_API_KEY")
    firecrawl_api_key: str | None = Field(
        default=None, validation_alias="FIRECRAWL_API_KEY"
    )
    linkup_api_key: str | None = Field(default=None, validation_alias="LINKUP_API_KEY")
    perplexity_search_api_key: str | None = Field(
        default=None, validation_alias="PERPLEXITY_SEARCH_API_KEY"
    )
    parallel_api_key: str | None = Field(
        default=None, validation_alias="PARALLEL_API_KEY"
    )
    searchapi_api_key: str | None = Field(
        default=None, validation_alias="SEARCHAPI_API_KEY"
    )
    serpapi_api_key: str | None = Field(
        default=None, validation_alias="SERPAPI_API_KEY"
    )
    # Context7 (7.113.0): library documentation as a search provider; keys
    # start with ``ctx7sk``. Never chosen by Auto (see the catalogue entry).
    context7_api_key: str | None = Field(
        default=None, validation_alias="CONTEXT7_API_KEY"
    )
    # DeepSeek standalone Web Search (8.25.0): separate from DEEPSEEK_API_KEY
    # by default ($0.75/1k calls; never chosen by Auto).
    deepseek_search_api_key: str | None = Field(
        default=None, validation_alias="DEEPSEEK_SEARCH_API_KEY"
    )
    # Base URL of a self-hosted SearXNG instance (format=json must be enabled).
    searxng_base_url: str | None = Field(
        default=None, validation_alias="SEARXNG_BASE_URL"
    )
    # Web search usage analytics (SQLite under ~/.mcc/logs/).
    websearch_log_enabled: bool = Field(
        default=True, validation_alias="WEBSEARCH_LOG_ENABLED"
    )
    websearch_log_max_rows: int = Field(
        default=500000, validation_alias="WEBSEARCH_LOG_MAX_ROWS"
    )
    # Persist complete normalized provider inputs/outputs for Admin drill-down.
    # Disable for hashes/lengths only when searches may contain sensitive content.
    websearch_log_capture_content: bool = Field(
        default=True, validation_alias="WEBSEARCH_LOG_CAPTURE_CONTENT"
    )
    websearch_log_content_max_chars: int = Field(
        default=2_000_000,
        ge=512,
        validation_alias="WEBSEARCH_LOG_CONTENT_MAX_CHARS",
    )
    # Rich digest for the proxy-fulfilled web_search text block: per-result
    # excerpt character cap and the optional provider answer lead.
    websearch_digest_chars: int = Field(
        default=600, validation_alias="WEBSEARCH_DIGEST_CHARS"
    )
    # Cap for the provider's extracted page text, which is far longer than a
    # snippet and only present when an operator opts into it (EXA_CONTENTS,
    # TAVILY_INCLUDE_RAW_CONTENT, FIRECRAWL_SCRAPE_FORMAT, ...). Separate from
    # the snippet cap so turning content on is not trimmed back to snippet size.
    websearch_digest_content_chars: int = Field(
        default=4000, ge=0, validation_alias="WEBSEARCH_DIGEST_CONTENT_CHARS"
    )
    websearch_digest_answer: bool = Field(
        default=True, validation_alias="WEBSEARCH_DIGEST_ANSWER"
    )
    web_search_responses_enabled: bool = Field(
        default=True, validation_alias="WEB_SEARCH_RESPONSES_ENABLED"
    )
    web_search_anthropic_multi_tool_enabled: bool = Field(
        default=True, validation_alias="WEB_SEARCH_ANTHROPIC_MULTI_TOOL_ENABLED"
    )
    web_search_gemini_enabled: bool = Field(
        default=WEB_SEARCH_GEMINI_ENABLED_DEFAULT,
        validation_alias="WEB_SEARCH_GEMINI_ENABLED",
    )
    web_search_chat_enabled: bool = Field(
        default=WEB_SEARCH_CHAT_ENABLED_DEFAULT,
        validation_alias="WEB_SEARCH_CHAT_ENABLED",
    )
    web_search_door_mode: str = Field(
        default=WEB_SEARCH_DOOR_MODE_DEFAULT, validation_alias="WEB_SEARCH_DOOR_MODE"
    )
    web_search_tool_loop_max_steps: int = Field(
        default=WEB_SEARCH_TOOL_LOOP_MAX_STEPS_DEFAULT,
        validation_alias="WEB_SEARCH_TOOL_LOOP_MAX_STEPS",
    )
    web_search_mcp_http_enabled: bool = Field(
        default=True, validation_alias="WEB_SEARCH_MCP_HTTP_ENABLED"
    )
    chatgpt_oauth_websearch_enabled: bool = Field(
        default=CHATGPT_OAUTH_WEBSEARCH_ENABLED_DEFAULT,
        validation_alias="CHATGPT_OAUTH_WEBSEARCH_ENABLED",
    )

    # ==================== Debug / diagnostic logging (avoid sensitive content) ====================
    # Minimum log level for the JSON file sink (DEBUG, INFO, WARNING, ERROR, CRITICAL).
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")
    # How many rotated ``server.*.log`` files to keep. The current log file is
    # never counted and never deleted; only the oldest rotated files beyond this
    # cap are removed, both when a new rotation happens and at startup. ``0``
    # keeps every rotated file. Defaults to 10 because an unbounded rotation is
    # what produced a 17 GB ``logs/`` on an earlier install.
    # Bounded on the field, not only clamped in ``configure_logging``: a
    # negative value there quietly became "keep all", and an absurd one
    # disabled the sweep's own safety guard. 100,000 is the point beyond which
    # the sweep refuses to act at all, so the setting cannot reach it.
    server_log_retain_files: int = Field(
        default=10, ge=0, le=100_000, validation_alias="SERVER_LOG_RETAIN_FILES"
    )
    # When false (default), API and SSE helpers log only metadata (counts, lengths, ids).
    log_raw_api_payloads: bool = Field(
        default=False, validation_alias="LOG_RAW_API_PAYLOADS"
    )
    log_raw_sse_events: bool = Field(
        default=False, validation_alias="LOG_RAW_SSE_EVENTS"
    )
    # When true, write the provider's own response bytes to
    # logs/raw-diagnostics.log as they arrive from the transport, one
    # ``RAW_UPSTREAM`` line per chunk, before anything parses or re-encodes
    # them. The provider's refusal bodies are recorded whole, and a media
    # answer is recorded as metadata only (status, content type, length, and
    # the first 4 KB of a refusal) -- never the image, audio or video bytes.
    log_raw_upstream_bytes: bool = Field(
        default=False, validation_alias="LOG_RAW_UPSTREAM_BYTES"
    )
    # When false (default), unhandled exceptions log only type + route metadata (no message/traceback).
    log_api_error_tracebacks: bool = Field(
        default=False, validation_alias="LOG_API_ERROR_TRACEBACKS"
    )
    # When false (default), messaging logs omit text/transcription previews (metadata only).
    log_raw_messaging_content: bool = Field(
        default=False, validation_alias="LOG_RAW_MESSAGING_CONTENT"
    )
    # When true, log full Claude CLI stderr, non-JSON lines, and parser error text.
    log_raw_cli_diagnostics: bool = Field(
        default=False, validation_alias="LOG_RAW_CLI_DIAGNOSTICS"
    )
    # When true, log exception text / CLI error strings in messaging (may leak user content).
    log_messaging_error_details: bool = Field(
        default=False, validation_alias="LOG_MESSAGING_ERROR_DETAILS"
    )
    debug_platform_edits: bool = Field(
        default=False, validation_alias="DEBUG_PLATFORM_EDITS"
    )
    debug_subagent_stack: bool = Field(
        default=False, validation_alias="DEBUG_SUBAGENT_STACK"
    )

    # ==================== Request Analytics Log ====================
    # Persistent per-request log (SQLite at ~/.mcc/logs/requests.db) feeding the
    # admin Requests/Analytics tab. Writes are non-blocking (background writer).
    request_log_enabled: bool = Field(
        default=True, validation_alias="REQUEST_LOG_ENABLED"
    )
    # When false, store only body lengths + SHA-256 hashes instead of raw text.
    request_log_capture_bodies: bool = Field(
        default=True, validation_alias="REQUEST_LOG_CAPTURE_BODIES"
    )
    # Store the working directory the agent reported (read from Claude Code's
    # environment block, or a launcher header). Local log only.
    request_log_capture_folder: bool = Field(
        default=True, validation_alias="REQUEST_LOG_CAPTURE_FOLDER"
    )
    # Store the conversation and subagent ids the client sent
    # (``x-claude-code-session-id`` / ``x-claude-code-agent-id``). Local log
    # only: nothing new is sent upstream.
    request_log_capture_session: bool = Field(
        default=True, validation_alias="REQUEST_LOG_CAPTURE_SESSION"
    )
    # The live in-flight view (``GET /admin/api/requests/in-flight``): which
    # requests this server is serving right now, from memory, before any row
    # exists. Independent of the request log: no database work at all.
    request_inflight_enabled: bool = Field(
        default=True, validation_alias="REQUEST_INFLIGHT_ENABLED"
    )
    # Retention cap; oldest rows are pruned periodically past this many rows.
    request_log_max_rows: int = Field(
        default=REQUEST_LOG_MAX_ROWS_DEFAULT,
        validation_alias="REQUEST_LOG_MAX_ROWS",
    )
    # Store request/response text zstd-compressed in a side table instead of
    # inline. Bodies are ~99% of the bytes, so this is roughly 9x less disk for
    # the same retention. Rows written before it was enabled are still read.
    request_log_compress_bodies: bool = Field(
        default=True, validation_alias="REQUEST_LOG_COMPRESS_BODIES"
    )
    # Keep a thumbnail of every image a request carried, so the request detail
    # can show what the model was actually looking at. Counts and sizes are
    # recorded either way; this only decides whether pixels are stored.
    request_log_capture_images: bool = Field(
        default=True, validation_alias="REQUEST_LOG_CAPTURE_IMAGES"
    )
    # Keep the media a media endpoint GENERATED (7.60.0), content-addressed
    # under the config dir's media/ folder. Off by default: metadata (hash,
    # bytes, type, counts) is recorded either way; only the bytes are opt-in.
    media_store_enabled: bool = Field(
        default=False, validation_alias="MEDIA_STORE_ENABLED"
    )
    # How many MB of those files may be kept (7.68.0). 0 keeps every file until
    # its request row is pruned; above 0 the oldest stored files are deleted
    # once their total passes the cap. Rows and metadata stay either way.
    media_store_max_mb: int = Field(default=0, validation_alias="MEDIA_STORE_MAX_MB")
    request_log_image_max_pixels: int = Field(
        default=REQUEST_LOG_IMAGE_MAX_PIXELS_DEFAULT,
        validation_alias="REQUEST_LOG_IMAGE_MAX_PIXELS",
    )
    # Bounds the message/tool structure stored beside the knobs; the knobs
    # themselves are always stored whole (core/wire_capture.py).
    request_log_wire_body_max_chars: int = Field(
        default=REQUEST_LOG_WIRE_BODY_MAX_CHARS_DEFAULT,
        validation_alias="REQUEST_LOG_WIRE_BODY_MAX_CHARS",
    )
    # The largest tool call's arguments, in characters, that the reply tally
    # records as ordinary; above it the call is recorded as over the bound and
    # its arguments are not parsed. Nothing is ever truncated, refused or
    # re-sent -- the client still receives every byte. 0 disables the bound.
    request_log_tool_argument_max_chars: int = Field(
        default=REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS_DEFAULT,
        validation_alias="REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS",
    )
    # Bounds each upstream error body stored per try in the retry ladder.
    # 60 tries at the default is 48 KB worst case, against the 8,000-char wire
    # body already stored once per attempt.
    request_log_ladder_body_max_chars: int = Field(
        default=REQUEST_LOG_LADDER_BODY_MAX_CHARS_DEFAULT,
        validation_alias="REQUEST_LOG_LADDER_BODY_MAX_CHARS",
    )

    # ==================== Cost estimation ====================
    # Off by default is the wrong default here and on by default is the right
    # one: the ladder reads catalogues MCC already fetches, the arithmetic is
    # four multiplications at the commit, and a request nobody can price is
    # stored as NULL rather than as a guess. The cost of being wrong is a dash
    # in a column; the cost of being off is a product that cannot answer the
    # first question anyone asks it.
    cost_estimation_enabled: bool = Field(
        default=True, validation_alias="COST_ESTIMATION_ENABLED"
    )
    # ``auto`` walks the whole ladder. ``reported_only`` stores a host's own
    # figure or nothing, which is the strictest reading of "never guess".
    # ``computed_only`` skips the host and always computes, which is how a
    # provider's own billing gets audited against a published price.
    cost_estimation_mode: str = Field(
        default=COST_ESTIMATION_MODE_DEFAULT,
        validation_alias="COST_ESTIMATION_MODE",
    )
    # The second price source (on by default per USER DECISIONS 2026-12-26,
    # Obj 1 Q2; decoupled from MODEL_METADATA_LITELLM_ENABLED, sharing the
    # single cached litellm-prices.json download). Adds the widest published
    # table and the only published reasoning rate.
    cost_source_litellm_enabled: bool = Field(
        default=COST_SOURCE_LITELLM_ENABLED_DEFAULT,
        validation_alias="COST_SOURCE_LITELLM_ENABLED",
    )

    # ==================== Dashboard appearance ====================
    # 8.1.0 (specs/DESIGN-REVAMP-OPTIONS.md §13.2.3). The MACHINE/ACCOUNT
    # default for the dashboard's four appearance axes. The browser keeps its
    # own per-viewer choice and that one wins; these exist so a machine, or a
    # shared account, can decide what a fresh browser opens on. Changing them
    # alters no request path and no provider: they are read by the page only.
    #
    # `design` names a row of the registry (api/admin_static/designs.js), and
    # `today` is the one row 8.1.0 ships — zero CSS, the current rendering.
    # `theme` is the colour FAMILY and `mode` is light/dark; every family has
    # both forms, so choosing one never has to change the other (§13.4).
    # `density` is "design" (whatever the row declares), or a fixed override.
    admin_design: str = Field(
        default=ADMIN_DESIGN_DEFAULT,
        validation_alias="ADMIN_DESIGN",
    )
    admin_theme: str = Field(
        default=ADMIN_THEME_DEFAULT,
        validation_alias="ADMIN_THEME",
    )
    admin_mode: str = Field(
        default=ADMIN_MODE_DEFAULT,
        validation_alias="ADMIN_MODE",
    )
    admin_density: str = Field(
        default=ADMIN_DENSITY_DEFAULT,
        validation_alias="ADMIN_DENSITY",
    )

    # ==================== NIM Settings ====================
    nim: NimSettings = Field(default_factory=NimSettings)

    # ==================== Voice Note Transcription ====================
    voice_note_enabled: bool = Field(
        default=False, validation_alias="VOICE_NOTE_ENABLED"
    )
    # Device: "cpu" | "cuda" | "nvidia_nim"
    # - "cpu"/"cuda": local Whisper (requires voice_local extra: uv sync --extra voice_local)
    # - "nvidia_nim": NVIDIA NIM Whisper API (requires voice extra: uv sync --extra voice)
    whisper_device: str = Field(default="nvidia_nim", validation_alias="WHISPER_DEVICE")
    # Whisper model ID or short name (for local Whisper) or NVIDIA NIM model (for nvidia_nim)
    # Local Whisper: "tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"
    # NVIDIA NIM: "nvidia/parakeet-ctc-1.1b-asr", "openai/whisper-large-v3", etc.
    whisper_model: str = Field(
        default="openai/whisper-large-v3", validation_alias="WHISPER_MODEL"
    )
    # ==================== Bot Wrapper Config ====================
    telegram_bot_token: str | None = None
    allowed_telegram_user_id: str | None = None
    telegram_proxy_url: str = Field(default="", validation_alias="TELEGRAM_PROXY_URL")
    discord_bot_token: str | None = Field(
        default=None, validation_alias="DISCORD_BOT_TOKEN"
    )
    allowed_discord_channels: str | None = Field(
        default=None, validation_alias="ALLOWED_DISCORD_CHANNELS"
    )
    allowed_dir: str = ""
    max_message_log_entries_per_chat: int | None = Field(
        default=None, validation_alias="MAX_MESSAGE_LOG_ENTRIES_PER_CHAT"
    )

    # ==================== Remote Control (/rc) ====================
    rc_enabled: bool = Field(default=RC_ENABLED_DEFAULT, validation_alias="RC_ENABLED")
    rc_permission_mode: str = Field(
        default=RC_PERMISSION_MODE_DEFAULT, validation_alias="RC_PERMISSION_MODE"
    )
    rc_allowed_dirs: str = Field(
        default=RC_ALLOWED_DIRS_DEFAULT, validation_alias="RC_ALLOWED_DIRS"
    )
    rc_max_sessions: int = Field(
        default=RC_MAX_SESSIONS_DEFAULT, validation_alias="RC_MAX_SESSIONS"
    )
    rc_tunnel_mode: str = Field(
        default=RC_TUNNEL_MODE_DEFAULT, validation_alias="RC_TUNNEL_MODE"
    )
    rc_tailscale_binary: str = Field(
        default=RC_TAILSCALE_BINARY_DEFAULT, validation_alias="RC_TAILSCALE_BINARY"
    )
    rc_tailscale_hostname: str = Field(
        default=RC_TAILSCALE_HOSTNAME_DEFAULT, validation_alias="RC_TAILSCALE_HOSTNAME"
    )
    rc_cloudflare_binary: str = Field(
        default=RC_CLOUDFLARE_BINARY_DEFAULT, validation_alias="RC_CLOUDFLARE_BINARY"
    )
    rc_cloudflare_tunnel_token: str = Field(
        default=RC_CLOUDFLARE_TUNNEL_TOKEN_DEFAULT,
        validation_alias="RC_CLOUDFLARE_TUNNEL_TOKEN",
    )
    rc_cloudflare_public_hostname: str = Field(
        default=RC_CLOUDFLARE_PUBLIC_HOSTNAME_DEFAULT,
        validation_alias="RC_CLOUDFLARE_PUBLIC_HOSTNAME",
    )
    rc_session_secret: str = Field(
        default=RC_SESSION_SECRET_DEFAULT, validation_alias="RC_SESSION_SECRET"
    )
    rc_messaging_alerts: bool = Field(
        default=RC_MESSAGING_ALERTS_DEFAULT, validation_alias="RC_MESSAGING_ALERTS"
    )

    # ==================== Server ====================
    # Loopback by default since 6.65.0: the shipped configuration must be
    # safe on a network the machine did not choose. Exposing the proxy is
    # HOST=0.0.0.0 plus an ANTHROPIC_AUTH_TOKEN, and the startup guard in
    # ``config.proxy_auth`` refuses the first half without the second.
    host: str = "127.0.0.1"
    port: int = 8082
    # ``FCC_OPEN_BROWSER`` was the last surviving legacy alias on any field; it
    # was removed in 7.0.0 together with the rest of the ``FCC_*`` surface. A
    # managed ``.env`` still carrying the old key is rewritten once on the first
    # 7.x start (``config.legacy_env_rewrite``), so no configured value is lost.
    open_admin_browser: bool = Field(
        default=True,
        validation_alias=AliasChoices("MCC_OPEN_BROWSER"),
    )
    # Optional proxy bearer token protecting public API endpoints.
    # Set via env `ANTHROPIC_AUTH_TOKEN`. When empty, no auth is required.
    anthropic_auth_token: str = Field(
        default="", validation_alias="ANTHROPIC_AUTH_TOKEN"
    )
    # Seconds a stop may take, end to end: the connection drain, the streaming
    # response cleanup, the provider-generation drain and the ASGI lifespan all
    # share this one deadline (core/stop_deadline.py), and the process
    # hard-exits a few seconds past it. New requests are refused with 503 from
    # the instant the stop is requested, so they cannot extend it. A bounded,
    # configurable field surfaced through the Limits manifest. The floor is 1s
    # because uvicorn treats 0 as an immediate, no-drain shutdown rather than
    # waiting indefinitely for in-flight work to drain.
    server_graceful_shutdown_seconds: float = Field(
        default=SERVER_GRACEFUL_SHUTDOWN_SECONDS_DEFAULT,
        validation_alias="SERVER_GRACEFUL_SHUTDOWN_SECONDS",
    )
    # What to do when the configured port is already held at start. See
    # ``cli/port_takeover.py``: the holder is identified by process, never by
    # what it answers over HTTP, because a starting MCC, a draining MCC and a
    # wedged MCC all answer differently and none of them answers "I am MCC".
    server_port_takeover: str = Field(
        default=SERVER_PORT_TAKEOVER_DEFAULT,
        validation_alias="SERVER_PORT_TAKEOVER",
    )
    # How long another server's session heartbeat must have been silent before
    # this install is willing to call it stale. See
    # ``core/server_inventory.py``; silence alone is never enough on its own.
    server_stale_session_seconds: float = Field(
        default=SERVER_STALE_SESSION_SECONDS_DEFAULT,
        validation_alias="SERVER_STALE_SESSION_SECONDS",
    )
    # What to do about other My Claude Code servers found at start, and about
    # one holding a launcher an install wants to replace. ``report`` is the
    # default and stops nothing; see ``constants.py`` for why.
    server_stale_server_action: str = Field(
        default=SERVER_STALE_SERVER_ACTION_DEFAULT,
        validation_alias="SERVER_STALE_SERVER_ACTION",
    )
    # Seconds an ``mcc-<agent>`` launcher waits for the server to build a
    # harness catalogue document that is not on disk yet. Read by the launcher
    # process, not by the server: it is the budget for one cold-start
    # GET /admin/api/catalogue-models. The steady state reads the file the
    # server maintains and never spends it.
    catalogue_fetch_timeout_seconds: float = Field(
        default=CATALOGUE_FETCH_TIMEOUT_SECONDS,
        validation_alias="CATALOGUE_FETCH_TIMEOUT_SECONDS",
    )

    # ==================== Desktop (mcc-desktop) ====================
    # mcc-desktop is a SEPARATE PROCESS from the server. It calls
    # get_settings() once, at launch, so a change made here in the dashboard
    # applies to the next mcc-desktop start, not to a tray already running.
    #
    # Tight poll used while waiting for a freshly spawned mcc-server child to
    # become healthy.
    desktop_health_check_interval: float = Field(
        default=DESKTOP_HEALTH_CHECK_INTERVAL_DEFAULT,
        validation_alias="DESKTOP_HEALTH_CHECK_INTERVAL",
    )
    # How long to wait for a spawned mcc-server child to become healthy
    # before reporting a start failure.
    desktop_server_start_timeout: float = Field(
        default=DESKTOP_SERVER_START_TIMEOUT_DEFAULT,
        validation_alias="DESKTOP_SERVER_START_TIMEOUT",
    )
    # How many further attempts follow the first one when the spawned server
    # has not answered within that timeout. The desktop window keeps the
    # startup page up for (retries + 1) x the timeout before it says anything
    # went wrong, and it keeps probing even then.
    desktop_server_start_retries: int = Field(
        default=DESKTOP_SERVER_START_RETRIES_DEFAULT,
        validation_alias="DESKTOP_SERVER_START_RETRIES",
    )
    # Timeout for one loopback call to the server's admin API.
    desktop_admin_request_timeout: float = Field(
        default=DESKTOP_ADMIN_REQUEST_TIMEOUT_DEFAULT,
        validation_alias="DESKTOP_ADMIN_REQUEST_TIMEOUT",
    )
    # How often the tray polls for another instance's "show my window" signal.
    desktop_activation_poll_seconds: float = Field(
        default=DESKTOP_ACTIVATION_POLL_SECONDS_DEFAULT,
        validation_alias="DESKTOP_ACTIVATION_POLL_SECONDS",
    )
    # How often the tray's background thread probes the running server once
    # it is up (the ongoing health monitor, distinct from the startup poll).
    desktop_health_poll_seconds: float = Field(
        default=DESKTOP_HEALTH_POLL_SECONDS_DEFAULT,
        validation_alias="DESKTOP_HEALTH_POLL_SECONDS",
    )
    # Consecutive failed health probes before the tray reports an outage.
    # Debounces a self-update restart so it is not read as the server dying.
    desktop_health_failure_threshold: int = Field(
        default=DESKTOP_HEALTH_FAILURE_THRESHOLD_DEFAULT,
        validation_alias="DESKTOP_HEALTH_FAILURE_THRESHOLD",
    )
    # How often a client that is waiting out a server restart re-reads the
    # whole status document, rather than only re-probing /health. Probing one
    # URL forever cannot notice that the port has gone free and nothing is
    # going to start a server on it.
    desktop_reconnect_restatus_seconds: float = Field(
        default=DESKTOP_RECONNECT_RESTATUS_SECONDS_DEFAULT,
        validation_alias="DESKTOP_RECONNECT_RESTATUS_SECONDS",
    )
    # How often the server measures its own event loop, in milliseconds, and
    # how late that measurement has to be before /health says "busy" rather
    # than only "healthy". The beat is the instrument; the lag threshold is
    # what a reader is told about. See core/loop_health.py.
    health_heartbeat_interval_ms: int = Field(
        default=HEALTH_HEARTBEAT_INTERVAL_MS_DEFAULT,
        validation_alias="HEALTH_HEARTBEAT_INTERVAL_MS",
    )
    health_busy_lag_ms: int = Field(
        default=HEALTH_BUSY_LAG_MS_DEFAULT,
        validation_alias="HEALTH_BUSY_LAG_MS",
    )
    # The stuck-request watchdog: whether it runs, how still a request has to
    # be before it is written down, how often the check happens, and how large
    # the file it writes may grow. It never ends, cancels, retries or alters a
    # request -- it only observes. See runtime/stall_watchdog.py.
    request_watchdog_enabled: bool = Field(
        default=REQUEST_WATCHDOG_ENABLED_DEFAULT,
        validation_alias="REQUEST_WATCHDOG_ENABLED",
    )
    request_watchdog_stall_seconds: int = Field(
        default=REQUEST_WATCHDOG_STALL_SECONDS_DEFAULT,
        validation_alias="REQUEST_WATCHDOG_STALL_SECONDS",
    )
    request_watchdog_interval_seconds: int = Field(
        default=REQUEST_WATCHDOG_INTERVAL_SECONDS_DEFAULT,
        validation_alias="REQUEST_WATCHDOG_INTERVAL_SECONDS",
    )
    request_watchdog_log_max_mb: int = Field(
        default=REQUEST_WATCHDOG_LOG_MAX_MB_DEFAULT,
        validation_alias="REQUEST_WATCHDOG_LOG_MAX_MB",
    )
    # The desktop app's lifecycle tick: how often it probes the server and,
    # when the server is dead, how often it starts one. Decision Q4: ten
    # seconds, forever, with no attempt cap -- so the window never parks on a
    # page that needs clicking.
    desktop_tick_seconds: float = Field(
        default=DESKTOP_TICK_SECONDS_DEFAULT,
        validation_alias="DESKTOP_TICK_SECONDS",
    )
    # The shortest gap between two starts. Equal to the tick by default.
    desktop_start_backoff_seconds: float = Field(
        default=DESKTOP_START_BACKOFF_SECONDS_DEFAULT,
        validation_alias="DESKTOP_START_BACKOFF_SECONDS",
    )
    # How long one /health probe may take, in every process that makes one.
    desktop_health_probe_timeout: float = Field(
        default=DESKTOP_HEALTH_PROBE_TIMEOUT_DEFAULT,
        validation_alias="DESKTOP_HEALTH_PROBE_TIMEOUT",
    )
    # The escalating /health timeouts the desktop app uses once it has seen
    # the server answer: one per consecutive failed probe, the last repeating.
    # Seconds, comma-separated. Empty restores the single
    # DESKTOP_HEALTH_PROBE_TIMEOUT for every probe.
    desktop_health_probe_timeouts: str = Field(
        default=DESKTOP_HEALTH_PROBE_TIMEOUTS_DEFAULT,
        validation_alias="DESKTOP_HEALTH_PROBE_TIMEOUTS",
    )
    # How long the desktop app leaves a server of its own alone after it last
    # answered, whatever a later probe says. A busy server is not an absent
    # one; 0 restores the pre-7.26.0 behaviour exactly.
    desktop_busy_grace_seconds: float = Field(
        default=DESKTOP_BUSY_GRACE_SECONDS_DEFAULT,
        validation_alias="DESKTOP_BUSY_GRACE_SECONDS",
    )
    # How long an unidentifiable port holder is given before it is treated as
    # a genuine conflict rather than as our own server starting.
    desktop_foreign_grace_seconds: float = Field(
        default=DESKTOP_FOREIGN_GRACE_SECONDS_DEFAULT,
        validation_alias="DESKTOP_FOREIGN_GRACE_SECONDS",
    )
    # How long the desktop app may wait for one --print-status.
    desktop_status_wall_seconds: float = Field(
        default=DESKTOP_STATUS_WALL_SECONDS_DEFAULT,
        validation_alias="DESKTOP_STATUS_WALL_SECONDS",
    )
    # Whether the server brings a stale desktop app up to the pinned release
    # after it becomes ready. Default on: the app updating itself is the only
    # way the pin reaches a machine whose owner never runs an install command,
    # and that is exactly how one user ran a fifteen-release-old window.
    desktop_shell_auto_update: bool = Field(
        default=True,
        validation_alias="DESKTOP_SHELL_AUTO_UPDATE",
    )
    # Desktop window size, in CSS pixels, for the app-mode/embedded window.
    desktop_window_width: int = Field(
        default=DESKTOP_WINDOW_WIDTH_DEFAULT, validation_alias="DESKTOP_WINDOW_WIDTH"
    )
    desktop_window_height: int = Field(
        default=DESKTOP_WINDOW_HEIGHT_DEFAULT,
        validation_alias="DESKTOP_WINDOW_HEIGHT",
    )
    # Explicit path to a Chromium-family binary (Chrome/Edge/Brave/Chromium).
    # When set, it takes precedence over the built-in candidate search; when
    # it points at something that does not exist, mcc-desktop logs a warning
    # and falls through to the search rather than failing to open a window.
    desktop_browser_path: str = Field(
        default="", validation_alias="DESKTOP_BROWSER_PATH"
    )

    # Handle empty strings for optional string fields
    @field_validator(*BLANK_MEANS_UNSET_FIELDS, mode="before")
    @classmethod
    def parse_optional_str(cls, v: Any) -> Any:
        if v == "":
            return None
        return v

    @field_validator("max_message_log_entries_per_chat", mode="before")
    @classmethod
    def parse_optional_log_cap(cls, v: Any) -> Any:
        if v == "" or v is None:
            return None
        return v

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.upper()
        if upper not in valid:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(valid)}, got {v!r}")
        return upper

    @field_validator("reasoning_policy")
    @classmethod
    def validate_root_reasoning_policy(
        cls, value: ReasoningPreference
    ) -> ReasoningPreference:
        if value is ReasoningPreference.INHERIT:
            raise ValueError("REASONING_POLICY cannot inherit")
        return value

    @field_validator("reasoning_adaptive", mode="before")
    @classmethod
    def validate_reasoning_adaptive(cls, value: object) -> str:
        """``client``, ``on``, or ``off``; blank defaults to ``client``."""
        if value is None:
            return REASONING_ADAPTIVE_DEFAULT
        normalized = str(value).strip().lower()
        if not normalized:
            return REASONING_ADAPTIVE_DEFAULT
        if normalized not in REASONING_ADAPTIVE_CHOICES:
            raise ValueError(
                f"REASONING_ADAPTIVE must be 'client', 'on', or 'off', got {value!r}"
            )
        return normalized

    @field_validator("prompt_cache_ttl", mode="before")
    @classmethod
    def validate_prompt_cache_ttl(cls, value: object) -> str:
        """``client`` or whole minutes 1-60; blank is ``client``."""
        return normalize_prompt_cache_ttl(value, tier=False)

    @field_validator("chatgpt_oauth_service_tier", mode="before")
    @classmethod
    def validate_chatgpt_oauth_service_tier(cls, value: object) -> str | None:
        """Blank/unset is ``None``; ``fast`` aliases to ``priority``."""
        if value is None:
            return None
        normalized = str(value).strip().lower()
        if not normalized:
            return None
        normalized = CHATGPT_OAUTH_SERVICE_TIER_ALIASES.get(normalized, normalized)
        if normalized not in CHATGPT_OAUTH_SERVICE_TIER_VALUES:
            allowed = ", ".join(
                (
                    *CHATGPT_OAUTH_SERVICE_TIER_VALUES,
                    *CHATGPT_OAUTH_SERVICE_TIER_ALIASES,
                )
            )
            raise ValueError(
                f"CHATGPT_OAUTH_SERVICE_TIER must be blank or one of ({allowed}), "
                f"got {value!r}"
            )
        return normalized

    @field_validator(
        "prompt_cache_ttl_mythos",
        "prompt_cache_ttl_fable",
        "prompt_cache_ttl_opus",
        "prompt_cache_ttl_sonnet",
        "prompt_cache_ttl_haiku",
        mode="before",
    )
    @classmethod
    def validate_tier_prompt_cache_ttl(cls, value: object) -> str:
        """``inherit``, ``client`` or whole minutes 1-60; blank is ``inherit``."""
        return normalize_prompt_cache_ttl(value, tier=True)

    @field_validator("server_port_takeover")
    @classmethod
    def validate_server_port_takeover(cls, value: str) -> str:
        """Refuse an unknown policy rather than silently taking a port.

        Every other choice field in this file clamps or warns, because a bad
        value there costs an answer. A bad value here would decide whether
        another program on this machine keeps running, so it is the one place
        that would rather not start at all.
        """

        normalised = (value or "").strip().lower()
        if normalised in SERVER_PORT_TAKEOVER_CHOICES:
            return normalised
        raise ValueError(
            "SERVER_PORT_TAKEOVER must be one of "
            f"{', '.join(SERVER_PORT_TAKEOVER_CHOICES)}, got {value!r}"
        )

    @field_validator("server_stale_server_action")
    @classmethod
    def validate_server_stale_server_action(cls, value: str) -> str:
        """Refuse an unknown action rather than guessing at one.

        Same reasoning as the port takeover above, and more so: a typo that
        silently fell through to ``stop`` would stop a server somebody is
        using. There are two words; neither of them is worth guessing.
        """

        normalised = (value or "").strip().lower()
        if normalised in SERVER_STALE_SERVER_ACTION_CHOICES:
            return normalised
        raise ValueError(
            "SERVER_STALE_SERVER_ACTION must be one of "
            f"{', '.join(SERVER_STALE_SERVER_ACTION_CHOICES)}, got {value!r}"
        )

    @field_validator("whisper_device")
    @classmethod
    def validate_whisper_device(cls, v: str) -> str:
        if v not in ("cpu", "cuda", "nvidia_nim"):
            raise ValueError(
                f"whisper_device must be 'cpu', 'cuda', or 'nvidia_nim', got {v!r}"
            )
        return v

    @field_validator("messaging_platform")
    @classmethod
    def validate_messaging_platform(cls, v: str) -> str:
        if v not in ("telegram", "discord", "none"):
            raise ValueError(
                f"messaging_platform must be 'telegram', 'discord', or 'none', got {v!r}"
            )
        return v

    @field_validator(
        "admin_design", "admin_theme", "admin_mode", "admin_density", mode="before"
    )
    @classmethod
    def validate_dashboard_appearance(cls, v: object, info: ValidationInfo) -> str:
        """One vocabulary per axis, refused rather than silently defaulted.

        The dashboard refuses an unknown value client-side before it is saved;
        this is the server's half of the same rule, so a hand-edited ``.env``
        naming a design that does not exist fails loudly at start instead of
        rendering an unstyled page. Case and surrounding space are folded,
        because the template and a human disagree about both.
        """

        vocabularies: dict[str, tuple[str, ...]] = {
            "admin_design": ADMIN_DESIGN_VALUES,
            "admin_theme": ADMIN_THEME_VALUES,
            "admin_mode": ADMIN_MODE_VALUES,
            "admin_density": ADMIN_DENSITY_VALUES,
        }
        allowed = vocabularies[info.field_name or ""]
        value = str(v if v is not None else "").strip().lower()
        if value not in allowed:
            raise ValueError(
                f"{info.field_name} must be one of {', '.join(allowed)}, got {v!r}"
            )
        return value

    @field_validator("usage_layout", mode="before")
    @classmethod
    def fold_usage_layout(cls, v: object) -> str:
        """Fold case and surrounding space before the vocabulary check.

        The template and a human disagree about both, and the page reads this
        word against its own registry: an un-folded ``One_Screen`` would fail
        the page's lookup and silently draw the fallback while the dashboard
        showed the raw string. The vocabulary itself is enforced by
        :meth:`normalise_usage_layout`, which falls back with one log line
        rather than refusing to start the server (see ``USAGE_LAYOUT_VALUES``'s
        comment in ``constants.py``).
        """

        return str(v if v is not None else "").strip().lower()

    @model_validator(mode="after")
    def normalise_usage_layout(self) -> Settings:
        """An unknown Usage layout falls back to the default, named once.

        A layout is a VIEW over one payload and nothing else -- no route, no
        payload field, no poller behaviour depends on it -- so a `.env` naming
        one a later release removed must still serve a page rather than refuse
        to start the server. The admin save path refuses a bad value before it
        is written, which is where a reader can act on it.

        One line per process, the same shape as :func:`_log_ignored_fcc_env_names_once`:
        a watcher restarting a server with a stale value must not fill the log.
        """

        global _USAGE_LAYOUT_FALLBACK_LOGGED
        if self.usage_layout in USAGE_LAYOUT_VALUES:
            return self
        if not _USAGE_LAYOUT_FALLBACK_LOGGED:
            _USAGE_LAYOUT_FALLBACK_LOGGED = True
            logger.warning(
                "USAGE_LAYOUT={!r} is not one of {}; the Usage page will draw "
                "{!r} instead. Set one of those five values on Limits & "
                "Resilience, or clear the line to use the default.",
                self.usage_layout,
                ", ".join(USAGE_LAYOUT_VALUES),
                USAGE_LAYOUT_DEFAULT,
            )
        self.usage_layout = USAGE_LAYOUT_DEFAULT
        return self

    @field_validator("messaging_rate_limit")
    @classmethod
    def validate_messaging_rate_limit(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("messaging_rate_limit must be > 0")
        return v

    @field_validator("messaging_rate_window")
    @classmethod
    def validate_messaging_rate_window(cls, v: float) -> float:
        if v <= 0:
            raise ValueError("messaging_rate_window must be > 0")
        return float(v)

    @model_validator(mode="before")
    @classmethod
    def resolve_legacy_websearch_compat(cls, data: Any) -> Any:
        """Translate retired ``WEB_SEARCH_PROVIDER`` / ``WEB_SEARCH_FALLBACK_POLICY``."""
        if not isinstance(data, dict):
            return data

        has_provider, raw_provider = _first_present(
            data, "WEB_SEARCH_PROVIDER", "web_search_provider"
        )
        has_policy, raw_policy = _first_present(
            data, "WEB_SEARCH_FALLBACK_POLICY", "web_search_fallback_policy"
        )
        if not has_provider and not has_policy:
            return data

        out = dict(data)
        provider_val: str | None = None
        if has_provider and raw_provider is not None:
            normalized_provider = str(raw_provider).strip().lower()
            if normalized_provider:
                if normalized_provider not in LEGACY_WEB_SEARCH_PROVIDER_CHOICES:
                    raise ValueError(
                        "web_search_provider must be 'auto', 'off', 'disabled', or one of "
                        f"{SUPPORTED_WEBSEARCH_PROVIDER_IDS}, got {raw_provider!r}"
                    )
                provider_val = normalized_provider

        policy_val: str | None = None
        if has_policy and raw_policy is not None:
            normalized_policy = str(raw_policy).strip().lower()
            if normalized_policy:
                if normalized_policy not in LEGACY_WEB_SEARCH_FALLBACK_POLICIES:
                    raise ValueError(
                        "web_search_fallback_policy must be 'auto', 'none', 'ddgs', "
                        f"or 'legacy', got {raw_policy!r}"
                    )
                policy_val = normalized_policy

        has_enabled, raw_enabled = _first_present(
            out, "WEB_SEARCH_ENABLED", "web_search_enabled"
        )
        if (
            not has_enabled or raw_enabled is None or str(raw_enabled).strip() == ""
        ) and provider_val == "disabled":
            out["WEB_SEARCH_ENABLED"] = False

        has_chain, raw_chain = _first_present(
            out, "WEB_SEARCH_CHAIN", "web_search_chain"
        )
        if (not has_chain or raw_chain is None) and (
            provider_val is not None or policy_val is not None
        ):
            configured = configured_auto_select_websearch_providers(
                _credential_mapping_from_settings_data(out)
            )
            _enabled, resolved_chain = resolve_legacy_websearch_route(
                provider_val,
                policy_val,
                configured_auto_select=configured,
            )
            out.pop("web_search_chain", None)
            out["WEB_SEARCH_CHAIN"] = resolved_chain

        return out

    @field_validator("web_search_chain")
    @classmethod
    def validate_web_search_chain(cls, v: str | None) -> str | None:
        """Every entry a catalogue provider id or ``legacy``; repeats kept."""
        if v is None:
            return None
        entries = parse_model_ref_chain(v.lower())
        if not entries:
            return ""
        return _canonical_web_search_chain_text(entries)

    @field_validator("web_search_chain_paused")
    @classmethod
    def validate_web_search_chain_paused(cls, v: str | None) -> str | None:
        """A pause names an entry, so an entry named twice is stored once."""
        if v is None:
            return None
        return _canonical_web_search_chain_text(parse_model_ref_list(v.lower()))

    @field_validator("web_search_door_mode")
    @classmethod
    def validate_web_search_door_mode(cls, v: str) -> str:
        value = v.strip().lower()
        if value not in WEB_SEARCH_DOOR_MODE_VALUES:
            raise ValueError(
                "web_search_door_mode must be 'local', 'passthrough', or 'auto', "
                f"got {v!r}"
            )
        return value

    @field_validator("web_fetch_allowed_schemes")
    @classmethod
    def validate_web_fetch_allowed_schemes(cls, v: str) -> str:
        schemes = [part.strip().lower() for part in v.split(",") if part.strip()]
        if not schemes:
            raise ValueError("web_fetch_allowed_schemes must list at least one scheme")
        for scheme in schemes:
            if not scheme.isascii() or not scheme.isalpha():
                raise ValueError(
                    f"Invalid URL scheme in web_fetch_allowed_schemes: {scheme!r}"
                )
        return ",".join(schemes)

    @field_validator("web_fetch_extractor")
    @classmethod
    def validate_web_fetch_extractor(cls, v: str) -> str:
        """Reject an unknown extractor rather than quietly pick one.

        A blank value is the admin form clearing a select, not a typo, so it
        falls back to the shipped default the way the other choice fields do.
        """
        value = str(v).strip().lower()
        if not value:
            return WEB_FETCH_EXTRACTOR_DEFAULT
        if value not in WEB_FETCH_EXTRACTOR_NAMES:
            raise ValueError(
                "WEB_FETCH_EXTRACTOR must be one of "
                f"{', '.join(sorted(WEB_FETCH_EXTRACTOR_NAMES))}, got {v!r}"
            )
        return value

    @staticmethod
    def _validate_skip_kinds(v: str, *, field_name: str) -> str:
        """Reject an unknown FailureKind at load rather than ignoring it at runtime."""
        kinds = [part.strip().lower() for part in (v or "").split(",")]
        kept = [kind for kind in kinds if kind]
        known = FAILURE_KIND_NAMES
        unknown = [kind for kind in kept if kind not in known]
        if unknown:
            raise ValueError(
                f"Unknown {field_name}: {', '.join(unknown)}. "
                f"Known kinds: {', '.join(sorted(known))}"
            )
        return ",".join(dict.fromkeys(kept))

    @field_validator("fallback_skip_kinds")
    @classmethod
    def validate_fallback_skip_kinds(cls, v: str) -> str:
        """Reject an unknown kind at load rather than ignoring it at runtime.

        A typo here fails open -- the kind never matches, so the route falls
        back on everything and the setting silently does nothing. Refusing the
        value is the difference between a config error and a setting that looks
        applied for months.
        """
        return cls._validate_skip_kinds(v, field_name="fallback_skip_kinds")

    @field_validator("web_search_chain_skip_kinds")
    @classmethod
    def validate_web_search_chain_skip_kinds(cls, v: str) -> str:
        """Reject an unknown FailureKind in WEB_SEARCH_CHAIN_SKIP_KINDS."""
        return cls._validate_skip_kinds(v, field_name="web_search_chain_skip_kinds")

    @field_validator("credential_lockout_tiers")
    @classmethod
    def validate_credential_lockout_tiers(cls, v: str) -> str:
        """Reject a ladder that cannot be walked, at load rather than at 401.

        Stored as the operator typed it so the admin form round-trips the same
        string it showed; :func:`parse_lockout_tiers` turns it into seconds
        where it is used. A ladder is not a range, so it has no LIMIT_RANGES
        entry to clamp it -- this is the check that stands in for one.
        """
        try:
            parse_lockout_tiers(v)
        except ValueError as exc:
            raise ValueError(f"CREDENTIAL_LOCKOUT_TIERS: {exc}") from exc
        return v

    @field_validator("proxy_reachability_tiers")
    @classmethod
    def validate_proxy_reachability_tiers(cls, v: str) -> str:
        """The same check as the credential ladder, for the connection.

        Rejected at load rather than at the first dead proxy, and stored
        exactly as typed so the admin form round-trips the string it showed.
        An empty ladder would silently mean "a dead address is never benched",
        which is the opposite of what configuring it says.
        """
        try:
            parse_lockout_tiers(v)
        except ValueError as exc:
            raise ValueError(f"PROXY_REACHABILITY_TIERS: {exc}") from exc
        return v

    @field_validator("proxy_runner_ports")
    @classmethod
    def validate_proxy_runner_ports(cls, v: str) -> str:
        """Rejected at load, not at the first import, and kept as typed."""
        try:
            parse_port_range(v)
        except ValueError as exc:
            raise ValueError(f"PROXY_RUNNER_PORTS: {exc}") from exc
        return v.strip()

    @field_validator("rate_limit_cooldown_mode")
    @classmethod
    def validate_rate_limit_cooldown_mode(cls, v: str) -> str:
        """Reject an unknown cooldown mode rather than guess at it.

        A blank value is the admin UI clearing the field, not a typo, so it
        falls back to the default the same way every other select does.
        """
        mode = str(v).strip().lower()
        if not mode:
            return RATE_LIMIT_COOLDOWN_MODE_DEFAULT
        if mode not in RATE_LIMIT_COOLDOWN_MODE_NAMES:
            raise ValueError(
                f"Unknown rate-limit cooldown mode: {v!r}. Known modes: "
                f"{', '.join(RATE_LIMIT_COOLDOWN_MODE_NAMES)}"
            )
        return mode

    @field_validator("proxy_fetch_concurrency_mode")
    @classmethod
    def validate_proxy_fetch_concurrency_mode(cls, v: str) -> str:
        """Reject an unknown concurrency mode rather than guess at it.

        A blank value is the admin UI clearing the field, not a typo, so it
        falls back to the default the same way every other select does.
        """
        mode = str(v).strip().lower()
        if not mode:
            return PROXY_FETCH_CONCURRENCY_MODE_DEFAULT
        if mode not in PROXY_FETCH_CONCURRENCY_MODE_NAMES:
            raise ValueError(
                f"Unknown proxy fetch concurrency mode: {v!r}. Known modes: "
                f"{', '.join(PROXY_FETCH_CONCURRENCY_MODE_NAMES)}"
            )
        return mode

    @field_validator("proxy_fetch_check_depth")
    @classmethod
    def validate_proxy_fetch_check_depth(cls, v: str) -> str:
        """Reject an unknown check depth rather than guess at it.

        Guessing here would be the one kind of guess this setting must not
        make: a typo silently resolving to ``request`` would send a thousand
        requests to a provider from a thousand addresses, which is exactly what
        the default exists to stop.
        """
        depth = str(v).strip().lower()
        if not depth:
            return PROXY_FETCH_CHECK_DEPTH_DEFAULT
        if depth not in PROXY_FETCH_CHECK_DEPTH_NAMES:
            raise ValueError(
                f"Unknown proxy fetch check depth: {v!r}. Known depths: "
                f"{', '.join(PROXY_FETCH_CHECK_DEPTH_NAMES)}"
            )
        return depth

    @field_validator("vision_adapter_mode")
    @classmethod
    def validate_vision_adapter_mode(cls, v: str) -> str:
        """Reject an unknown adapter mode rather than guess at it.

        A blank value is the admin UI clearing the field, not a typo, so it
        falls back to the default the same way every other select does.
        """
        mode = str(v).strip().lower()
        if not mode:
            return VISION_ADAPTER_MODE_DEFAULT
        if mode not in VISION_ADAPTER_MODE_NAMES:
            raise ValueError(
                f"Unknown vision adapter mode: {v!r}. Known modes: "
                f"{', '.join(sorted(VISION_ADAPTER_MODE_NAMES))}"
            )
        return mode

    @field_validator("opencode_client_identity")
    @classmethod
    def validate_opencode_client_identity(cls, v: str) -> str:
        """Reject an unknown identity rather than quietly pick one.

        Blank is not a typo -- the admin form writes ``KEY=`` for a cleared
        field -- so it falls back to the shipped default, the same way the
        other choice fields in this file do.
        """
        mode = str(v).strip().lower()
        if not mode:
            return OPENCODE_CLIENT_IDENTITY_DEFAULT
        if mode not in OPENCODE_CLIENT_IDENTITY_CHOICES:
            raise ValueError(
                "OPENCODE_CLIENT_IDENTITY must be one of "
                f"{', '.join(OPENCODE_CLIENT_IDENTITY_CHOICES)}, got {v!r}"
            )
        return mode

    @field_validator("opencode_free_tier_models")
    @classmethod
    def validate_opencode_free_tier_models(cls, v: str) -> str:
        """Normalise the roster to a deduplicated, lower-cased CSV.

        Model ids are compared case-insensitively against a model name the
        router already lower-cased, so normalising once here is cheaper than
        normalising on every request -- and it makes the stored value and the
        value the dashboard shows back the same string.
        """
        names = [part.strip().lower() for part in str(v or "").split(",")]
        return ",".join(dict.fromkeys(name for name in names if name))

    @field_validator("stream_keepalive_mode")
    @classmethod
    def validate_stream_keepalive_mode(cls, v: str) -> str:
        """Reject an unknown keepalive mode rather than guess at it.

        Blank falls back to the default, as every other select does: the admin
        UI writes ``KEY=`` for a cleared field, which is not a typo.
        """
        mode = str(v).strip().lower()
        if not mode:
            return STREAM_KEEPALIVE_MODE_DEFAULT
        if mode not in STREAM_KEEPALIVE_MODE_NAMES:
            raise ValueError(
                f"Unknown stream keepalive mode: {v!r}. Known modes: "
                f"{', '.join(sorted(STREAM_KEEPALIVE_MODE_NAMES))}"
            )
        return mode

    @field_validator("tool_result_image_delivery")
    @classmethod
    def validate_tool_result_image_delivery(cls, v: str) -> str:
        """Reject an unknown delivery mode rather than guess at it.

        A blank value is not a typo -- the admin UI writes ``KEY=`` for a
        cleared field -- so it falls back to the default the same way a blank
        numeric limit does.
        """
        mode = str(v).strip().lower()
        if not mode:
            return TOOL_RESULT_IMAGE_DELIVERY_DEFAULT
        if mode not in TOOL_RESULT_IMAGE_DELIVERY_NAMES:
            raise ValueError(
                f"Unknown tool-result image delivery mode: {v!r}. Known modes: "
                f"{', '.join(sorted(TOOL_RESULT_IMAGE_DELIVERY_NAMES))}"
            )
        return mode

    @field_validator("image_detail")
    @classmethod
    def validate_image_detail(cls, v: str) -> str:
        """Reject an unknown image detail rather than guess at it.

        Blank falls back to the default the same way every other select does:
        the admin UI writes ``KEY=`` for a cleared field, which is not a typo.
        """
        detail = str(v).strip().lower()
        if not detail:
            return IMAGE_DETAIL_DEFAULT
        if detail not in IMAGE_DETAIL_NAMES:
            raise ValueError(
                f"Unknown image detail: {v!r}. Known values: "
                f"{', '.join(sorted(IMAGE_DETAIL_NAMES))}"
            )
        return detail

    @field_validator(
        "tool_result_trim_read",
        "tool_result_trim_grep",
        "tool_result_trim_glob",
    )
    @classmethod
    def validate_trim_mode(cls, v: str, info: Any) -> str:
        """Reject an unknown mode rather than guess at it.

        Guessing here would mean either trimming when the operator asked for
        something else, or silently doing nothing when they asked to trim. A
        typo has to be loud in both directions. A blank value is not a typo --
        the admin UI writes ``KEY=`` for a cleared field -- so it falls back to
        the field default the same way a blank numeric limit does.
        """
        mode = str(v).strip().lower()
        if not mode:
            return str(cls.model_fields[info.field_name].default)
        if mode not in TRIM_MODE_NAMES:
            raise ValueError(
                f"Unknown trim mode: {v!r}. Known modes: "
                f"{', '.join(sorted(TRIM_MODE_NAMES))}"
            )
        return mode

    @field_validator("rc_permission_mode")
    @classmethod
    def validate_rc_permission_mode(cls, v: str) -> str:
        """Validate Remote Control permission mode (ask, auto_edits, or yolo)."""
        mode = str(v).strip().lower()
        if not mode:
            return RC_PERMISSION_MODE_DEFAULT
        if mode not in RC_PERMISSION_MODE_VALUES:
            raise ValueError(
                f"Unknown RC_PERMISSION_MODE: {v!r}. Known modes: "
                f"{', '.join(RC_PERMISSION_MODE_VALUES)}"
            )
        return mode

    @field_validator("rc_tunnel_mode")
    @classmethod
    def validate_rc_tunnel_mode(cls, v: str) -> str:
        """Validate Remote Control tunnel mode."""
        mode = str(v).strip().lower()
        if not mode:
            return RC_TUNNEL_MODE_DEFAULT
        if mode not in RC_TUNNEL_MODE_VALUES:
            raise ValueError(
                f"Unknown RC_TUNNEL_MODE: {v!r}. Known modes: "
                f"{', '.join(RC_TUNNEL_MODE_VALUES)}"
            )
        return mode

    @field_validator("media_param_recovery_mode", mode="before")
    @classmethod
    def validate_media_param_recovery_mode(cls, v: object) -> str:
        """Validate media parameter recovery mode."""
        if v is None:
            return MEDIA_PARAM_RECOVERY_MODE_DEFAULT
        mode = str(v).strip().lower()
        if not mode:
            return MEDIA_PARAM_RECOVERY_MODE_DEFAULT
        if mode not in MEDIA_PARAM_RECOVERY_MODES:
            raise ValueError(
                f"Unknown MEDIA_PARAM_RECOVERY_MODE: {v!r}. Known modes: "
                f"{', '.join(MEDIA_PARAM_RECOVERY_MODES)}"
            )
        return mode

    @field_validator("chat_audio_fallback_mode", mode="before")
    @classmethod
    def validate_chat_audio_fallback_mode(cls, v: object) -> str:
        """Validate opt-in chat inline audio fallback mode."""
        if v is None:
            return CHAT_AUDIO_FALLBACK_MODE_DEFAULT
        mode = str(v).strip().lower()
        if not mode:
            return CHAT_AUDIO_FALLBACK_MODE_DEFAULT
        if mode not in CHAT_AUDIO_FALLBACK_MODES:
            raise ValueError(
                f"Unknown CHAT_AUDIO_FALLBACK_MODE: {v!r}. Known modes: "
                f"{', '.join(CHAT_AUDIO_FALLBACK_MODES)}"
            )
        return mode

    @field_validator("chat_pdf_fallback_mode", mode="before")
    @classmethod
    def validate_chat_pdf_fallback_mode(cls, v: object) -> str:
        """Validate opt-in chat inline PDF fallback mode."""
        if v is None:
            return CHAT_PDF_FALLBACK_MODE_DEFAULT
        mode = str(v).strip().lower()
        if not mode:
            return CHAT_PDF_FALLBACK_MODE_DEFAULT
        if mode not in CHAT_PDF_FALLBACK_MODES:
            raise ValueError(
                f"Unknown CHAT_PDF_FALLBACK_MODE: {v!r}. Known modes: "
                f"{', '.join(CHAT_PDF_FALLBACK_MODES)}"
            )
        return mode

    @field_validator(
        "model",
        "model_mythos",
        "model_fable",
        "model_opus",
        "model_sonnet",
        "model_haiku",
        "model_vision",
        "model_image",
        "model_tts",
        "model_asr",
        "model_video",
    )
    @classmethod
    def validate_model_format(cls, v: str | None) -> str | None:
        if v is None:
            return None
        _require_provider_prefixed_model_ref(v)
        return v

    @field_validator(
        "model_fallbacks",
        "model_mythos_fallbacks",
        "model_fable_fallbacks",
        "model_opus_fallbacks",
        "model_sonnet_fallbacks",
        "model_haiku_fallbacks",
        "model_vision_fallbacks",
        "model_image_fallbacks",
        "model_tts_fallbacks",
        "model_asr_fallbacks",
        "model_video_fallbacks",
    )
    @classmethod
    def validate_model_fallback_chain(cls, v: str | None) -> str | None:
        """Validate every chain entry and store the chain in canonical form.

        A repeated entry is kept (7.82.0): a model listed twice is tried twice.
        """
        if v is None:
            return None
        return _canonical_model_ref_text(parse_model_ref_chain(v))

    @field_validator(
        "model_paused",
        "model_mythos_paused",
        "model_fable_paused",
        "model_opus_paused",
        "model_sonnet_paused",
        "model_haiku_paused",
        "model_vision_paused",
        "model_image_paused",
        "model_tts_paused",
        "model_asr_paused",
        "model_video_paused",
    )
    @classmethod
    def validate_model_pause_list(cls, v: str | None) -> str | None:
        """Validate every paused ref and store the list in canonical form.

        A pause names a ref, so a ref named twice is stored once.
        """
        if v is None:
            return None
        return _canonical_model_ref_text(parse_model_ref_list(v))

    @field_validator(*LIMIT_RANGES, mode="before")
    @classmethod
    def blank_limit_falls_back_to_its_default(cls, value: object, info: Any) -> object:
        """Treat an empty value as "not set" rather than as a broken number.

        The admin UI writes ``KEY=`` for a cleared field and a hand-edited file
        can hold the same thing. Refusing to parse it stopped the server from
        starting over a setting the user was trying to stop specifying.
        """
        if isinstance(value, str) and not value.strip():
            return cls.model_fields[info.field_name].default
        return value

    @field_validator("max_output_tokens_ceiling", mode="after")
    @classmethod
    def a_zero_ceiling_means_no_ceiling(cls, value: int | None) -> int | None:
        """0 is how an operator says "let every model's own limit stand".

        The field ships set (131,072), so "leave it blank" now resolves to the
        default rather than to None -- see
        :meth:`blank_limit_falls_back_to_its_default` directly above. A
        sentinel is the only remaining way out, and 0 is the one this file
        already uses for "this bound is off" (config/limits.py).
        """
        return _no_ceiling_when_zero(value)

    @field_validator("max_output_tokens_floor", mode="after")
    @classmethod
    def a_zero_floor_means_no_minimum(cls, value: int | None) -> int | None:
        """0 is how an operator says "raise nothing", i.e. 6.46.0's behaviour.

        The field ships set (8,192), so blank resolves to the default rather
        than to off -- the same edge :meth:`a_zero_ceiling_means_no_ceiling`
        documents. 0 is the way out.
        """
        return _off_when_zero(value)

    @field_validator("max_output_tokens_unknown_default", mode="after")
    @classmethod
    def a_zero_unknown_default_sends_no_max_tokens(
        cls, value: int | None
    ) -> int | None:
        """0 is how an operator says "send no max_tokens when nobody knows".

        ``_fall_back_when_unknown`` already no-ops on ``None``, so the sentinel
        is the whole change: the request goes out without a ``max_tokens`` and
        the provider's own default sizes the answer.
        """
        return _off_when_zero(value)

    @field_validator("anthropic_default_max_output_tokens", mode="after")
    @classmethod
    def a_zero_profile_default_sends_no_max_tokens(
        cls, value: int | None
    ) -> int | None:
        """0 is how an operator says "never supply a last-resort max_tokens"."""
        return _off_when_zero(value)

    @field_validator("reasoning_effort_budget_ratios", mode="before")
    @classmethod
    def validate_reasoning_effort_budget_ratios(cls, v: Any) -> Any:
        """Reject a ladder the arithmetic cannot walk, at load rather than at 400.

        Stored as the operator typed it so the admin form round-trips the same
        string it showed; :func:`parse_effort_budget_ratios` turns it into
        floats where it is used. A ladder is not a range, so it has no
        LIMIT_RANGES entry to clamp it -- this is the check that stands in for
        one. Blank restores the shipped default, because ``text`` fields are
        blank-tolerant on the admin write path (config/admin/values.py) and a
        cleared box must not stop the server from starting.
        """
        if v is None or (isinstance(v, str) and not v.strip()):
            return REASONING_EFFORT_BUDGET_RATIOS_DEFAULT
        if not isinstance(v, str):
            return v
        try:
            parse_effort_budget_ratios(v)
        except ValueError as exc:
            raise ValueError(f"REASONING_EFFORT_BUDGET_RATIOS: {exc}") from exc
        return v

    @model_validator(mode="after")
    def keep_limits_inside_their_usable_range(self) -> Settings:
        """Clamp a limit rather than refuse to start.

        A value outside its range is always a mistake, but the two ways to
        answer a mistake are not equal: the admin UI rejects it up front with
        the range quoted, while a file edited by hand is only discovered at
        boot -- and a proxy that will not start is worse than one running with
        a sane number and a warning saying so.
        """
        for attr, limit in LIMIT_RANGES.items():
            value = getattr(self, attr)
            if value is None:
                # An optional limit that is simply not set, e.g. the output
                # ceiling. Nothing to keep inside a range.
                continue
            clamped = limit.clamp(value)
            if clamped == value:
                continue
            coerced = type(value)(clamped)
            logger.warning(
                "{} is outside its usable range ({} to {}); using {}",
                attr.upper(),
                limit.minimum,
                limit.maximum,
                coerced,
            )
            setattr(self, attr, coerced)
        # The clamp above can land on 0 from below (a negative typed by hand),
        # and 0 is the sentinel, not a value: a ceiling of 0 would cap every
        # answer at nothing. Re-applied here because the field validator ran
        # before the clamp, not after it.
        self.max_output_tokens_ceiling = _no_ceiling_when_zero(
            self.max_output_tokens_ceiling
        )
        # Same shape, same reason, for the three keys added in 6.47.0 whose
        # range floor is also their sentinel.
        self.max_output_tokens_floor = _off_when_zero(self.max_output_tokens_floor)
        self.max_output_tokens_unknown_default = _off_when_zero(
            self.max_output_tokens_unknown_default
        )
        self.anthropic_default_max_output_tokens = _off_when_zero(
            self.anthropic_default_max_output_tokens
        )
        return self

    @model_validator(mode="after")
    def warn_when_the_output_floor_is_above_the_ceiling(self) -> Settings:
        """Say the floor is inert rather than refuse to start.

        The ceiling is applied after the floor and clamps unconditionally, so
        a floor above it simply never survives to the wire. That is a
        configuration mistake worth naming, but a value typed on the dashboard
        must never become an outage -- so this logs and returns.
        """

        floor = self.max_output_tokens_floor
        ceiling = self.max_output_tokens_ceiling
        if floor is None or ceiling is None or floor <= ceiling:
            return self
        logger.warning(
            "MAX_OUTPUT_TOKENS_FLOOR ({}) is above MAX_OUTPUT_TOKENS_CEILING"
            " ({}). The ceiling is applied last and lowers unconditionally, so"
            " the floor is inert: every request resolves to {} or less. Lower"
            " the floor or raise the ceiling.",
            floor,
            ceiling,
            ceiling,
        )
        return self

    @model_validator(mode="after")
    def reference_managed_chatgpt_oauth_credentials(self) -> Settings:
        """Mark FCC-owned OAuth credentials without loading secrets into Settings."""
        if self.chatgpt_oauth_access_token.strip():
            return self
        if chatgpt_oauth_auth_path().is_file():
            self.chatgpt_oauth_access_token = CHATGPT_OAUTH_MANAGED_CREDENTIAL_REFERENCE
        return self

    @model_validator(mode="after")
    def reference_managed_anthropic_oauth_credentials(self) -> Settings:
        """Mark an FCC-owned Claude subscription credential without loading secrets."""
        if self.anthropic_oauth_access_token.strip():
            return self
        if anthropic_oauth_managed_store_path().is_file():
            self.anthropic_oauth_access_token = (
                ANTHROPIC_OAUTH_MANAGED_CREDENTIAL_REFERENCE
            )
        return self

    @model_validator(mode="after")
    def reference_managed_antigravity_oauth_credentials(self) -> Settings:
        """Mark an MCC-owned Antigravity credential without loading a secret.

        Exactly the ChatGPT/Anthropic sentinel rule: a signed-in machine's card
        must not read "Not signed in" because the credential lives in the store
        rather than in the setting.
        """
        if self.antigravity_oauth_access_token.strip():
            return self
        if antigravity_oauth_store_path().is_file():
            self.antigravity_oauth_access_token = (
                ANTIGRAVITY_OAUTH_MANAGED_CREDENTIAL_REFERENCE
            )
        return self

    @model_validator(mode="after")
    def check_nvidia_nim_api_key(self) -> Settings:
        if (
            self.voice_note_enabled
            and self.whisper_device == "nvidia_nim"
            and not self.nvidia_nim_api_key.strip()
        ):
            raise ValueError(
                "NVIDIA_NIM_API_KEY is required when WHISPER_DEVICE is 'nvidia_nim'. "
                "Set it in your .env file."
            )
        return self

    @model_validator(mode="after")
    def prefer_dotenv_anthropic_auth_token(self) -> Settings:
        """Let explicit .env auth config override stale shell/client tokens."""
        dotenv_value = env_file_override(self.model_config, ANTHROPIC_AUTH_TOKEN_ENV)
        if dotenv_value is not None:
            self.anthropic_auth_token = dotenv_value
        _log_ignored_fcc_env_names_once()
        return self

    # Not a Field: it is derived from the resolved config directory, and a Field
    # would make ``tests/contracts/test_every_setting_has_an_admin_field.py``
    # demand an admin surface for it. ``store_from_settings`` reads it directly.
    @property
    def request_log_path(self) -> Path:
        """The request log database path under the resolved config directory."""

        from .paths import request_log_path

        return request_log_path()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        dotenv_vars = getattr(dotenv_settings, "env_vars", None) or {}
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _LegacyWebSearchCompatSource(settings_cls, dotenv_vars),
            file_secret_settings,
        )

    model_config = SettingsConfigDict(
        env_file=LazyEnvFiles(),
        env_file_encoding="utf-8",
        extra="ignore",
        # The single biggest cost of starting this server, removed by one key.
        #
        # pydantic-settings' default dotenv behaviour is to fold every variable
        # in the file into the model, including ones no field claims, so that a
        # model with ``extra="allow"`` can see them. Working out which ones
        # nothing claims means, for every variable in the file, walking every
        # field and asking whether its annotation is "complex" -- O(variables x
        # fields). On this user's configuration that is 280 x 355 = 99,376
        # annotation inspections, and it cost **5.9 of the 6.7 seconds** every
        # ``Settings()`` took. Every process pays it: the server at startup,
        # and ``mcc-desktop --print-status`` on every pass of the desktop
        # ladder, which is why merely deciding whether to start a server took
        # ten seconds.
        #
        # ``only_existing`` says: take the variables the model actually
        # declares and stop. That is exactly what ``extra="ignore"`` above
        # already does with the result -- the extras were computed at that
        # price and then discarded -- so nothing observable changes. Measured
        # on a size-realistic 47 KB, 280-key ``.env``: 5.96s -> 0.81s.
        dotenv_filtering="only_existing",
    )


_LEGACY_FCC_ENV_LOGGED = False

#: 8.7.0: ``normalise_usage_layout`` has already said its one line.
_USAGE_LAYOUT_FALLBACK_LOGGED = False


def _log_ignored_fcc_env_names_once() -> None:
    """Log one line per process naming every ``FCC_*`` env name still exported.

    7.0.0 removed the ``FCC_*`` alias surface: nothing reads these names any
    more. A ``.env`` that still carries them is rewritten once
    (``config.legacy_env_rewrite``), but a variable exported by a shell profile, a
    service unit or a shortcut is outside this process's reach -- so the one
    thing left to do is say, loudly, that it is being ignored and what to
    rename it to. Silence here is how a user spends an afternoon wondering why
    a setting stopped taking effect.
    """

    import os

    global _LEGACY_FCC_ENV_LOGGED
    if _LEGACY_FCC_ENV_LOGGED:
        return
    _LEGACY_FCC_ENV_LOGGED = True
    legacy = sorted(name for name in os.environ if name.startswith("FCC_"))
    if not legacy:
        return
    logger.warning(
        "Ignoring {} legacy FCC_* environment variable(s): {}. The FCC_* names "
        "were removed in 7.0.0; rename each one to its MCC_* equivalent (for "
        "example FCC_OPEN_BROWSER -> MCC_OPEN_BROWSER) wherever it is exported.",
        len(legacy),
        ", ".join(legacy),
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def configured_image_detail() -> str:
    """Return the operator's OpenAI ``detail`` value, read per request.

    Read here rather than captured at import for the same reason
    :func:`configured_default_max_output_tokens` is: a value captured once
    could not follow a dashboard save. ``auto`` -- the default -- means the
    converter emits no ``detail`` key at all, which is what OpenAI applies
    anyway and what every release before 6.53.0 sent.
    """
    settings = get_settings()
    return str(getattr(settings, "image_detail", IMAGE_DETAIL_DEFAULT) or "auto")


def configured_opencode_client_identity() -> str:
    """Which client identity the operator asked MCC to present to OpenCode.

    Read here, in the settings layer, and per request rather than captured
    when the profile table is built: ``providers/openai_chat/profiles.py``
    is a module-level dict literal, so a value baked in at import could not
    follow a dashboard save.
    """
    settings = get_settings()
    return str(
        getattr(settings, "opencode_client_identity", OPENCODE_CLIENT_IDENTITY_DEFAULT)
        or OPENCODE_CLIENT_IDENTITY_DEFAULT
    )


def configured_opencode_client_version() -> str:
    """The OpenCode release the operator pinned, or ``""`` for auto.

    Empty is the default and means "read it off this machine"; the provider
    layer owns that lookup, because it is the layer allowed to touch disk.
    """
    settings = get_settings()
    return str(getattr(settings, "opencode_client_version", "") or "")


def configured_opencode_client_ai_sdk_version() -> str:
    """The ``ai-sdk/provider-utils`` version the operator pinned, or ``""``."""
    settings = get_settings()
    return str(getattr(settings, "opencode_client_ai_sdk_version", "") or "")


def configured_opencode_client_runtime() -> str:
    """The ``<runtime>/<version>`` the operator pinned, or ``""``."""
    settings = get_settings()
    return str(getattr(settings, "opencode_client_runtime", "") or "")


def configured_reasoning_adaptive() -> str:
    """Whether adaptive extended thinking is forced on, forced off, or from client.

    Read per request so a dashboard save takes effect on the very next request
    without restarting the server. Returns ``"client"`` (the shipped default),
    ``"on"``, or ``"off"``.
    """
    settings = get_settings()
    value = (
        str(
            getattr(settings, "reasoning_adaptive", REASONING_ADAPTIVE_DEFAULT)
            or REASONING_ADAPTIVE_DEFAULT
        )
        .strip()
        .lower()
    )
    if value in REASONING_ADAPTIVE_CHOICES:
        return value
    return REASONING_ADAPTIVE_DEFAULT


def configured_responses_parallel_tool_calls() -> bool:
    """Whether a Responses body asks its host for parallel tool calls (8.15.0).

    Read per request, at the moment the body is built, for the same reason the
    OpenCode identity above is: a value captured when a provider was
    constructed could not follow a dashboard save, and this setting needs no
    restart. Both Responses senders call this and hand the answer to
    :func:`~my_claude_code.providers.openai_responses.conversion.
    build_responses_request_body`, whose own keyword default stays ``False``
    so a caller that says nothing keeps the bytes every release before 8.15.0
    sent.

    ``getattr`` with the shipped default rather than a bare attribute read:
    the settings object is rebuilt from the environment on every admin save
    (``get_settings.cache_clear``), and a field this module no longer declared
    would otherwise turn every Responses request into an ``AttributeError``
    on the request path.
    """
    settings = get_settings()
    return bool(
        getattr(
            settings,
            "responses_parallel_tool_calls",
            RESPONSES_PARALLEL_TOOL_CALLS_DEFAULT,
        )
    )


def configured_chatgpt_oauth_session_affinity() -> bool:
    """Whether ChatGPT OAuth derives per-conversation cache affinity (8.28.0).

    Read per request so a dashboard toggle takes effect on the very next
    request without restarting the server or rebuilding providers. Defaults to
    ``True`` (``CHATGPT_OAUTH_SESSION_AFFINITY_DEFAULT``) since 8.36.0; set
    ``false`` to preserve v8.27.0 wire headers and bodies byte-for-byte.
    """
    settings = get_settings()
    return bool(
        getattr(
            settings,
            "chatgpt_oauth_session_affinity",
            CHATGPT_OAUTH_SESSION_AFFINITY_DEFAULT,
        )
    )


def configured_chatgpt_oauth_service_tier() -> str | None:
    """Optional service tier for ChatGPT OAuth / ``openai`` requests (8.42.0).

    Read per request so a dashboard save applies on the next request without
    restarting the server. Defaults to ``None`` (omitted from wire bodies).
    """
    settings = get_settings()
    value = getattr(
        settings,
        "chatgpt_oauth_service_tier",
        CHATGPT_OAUTH_SERVICE_TIER_DEFAULT,
    )
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    if not normalized:
        return None
    return CHATGPT_OAUTH_SERVICE_TIER_ALIASES.get(normalized, normalized)


def configured_mistral_prompt_cache_affinity() -> bool:
    """Whether built-in Mistral Studio/Vibe derive prompt cache affinity (8.29.0).

    Read per request so a dashboard toggle takes effect on the very next
    request without restarting the server or rebuilding providers. Applies to
    ``mistral`` and ``mistral_vibe`` on ``api.mistral.ai`` while keeping
    ``mistral_codestral`` OFF. Defaults to ``False``
    (``MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT``) so v8.28.0 wire headers and
    bodies stay byte-identical until opted in.
    """
    settings = get_settings()
    return bool(
        getattr(
            settings,
            "mistral_prompt_cache_affinity",
            MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT,
        )
    )


def configured_commandcode_session_identity() -> bool:
    """Whether Command Code sends its session-identity header (8.88.0).

    Read per request so a dashboard toggle takes effect on the very next
    request without restarting the server or rebuilding providers. Defaults
    to ``True`` (``COMMANDCODE_SESSION_IDENTITY_DEFAULT``): the vendor requires
    ``CommandCode-Session-Id`` on all three Provider API doors from
    2026-12-23 00:00 UTC. Set ``false`` to keep v8.87.3 outbound headers and
    bodies byte-for-byte.
    """
    settings = get_settings()
    return bool(
        getattr(
            settings,
            "commandcode_session_identity",
            COMMANDCODE_SESSION_IDENTITY_DEFAULT,
        )
    )


def configured_mistral_vibe_client_identity() -> str:
    """Which client identity ``mistral_vibe`` presents, normalised (8.85.0).

    Read per request, in the settings layer, for the reason
    :func:`configured_opencode_client_identity` states: ``profiles.py`` is a
    module-level literal and a value baked in at import could not follow a
    dashboard save. ``off`` is the default, so an install that never touches
    the card sends exactly the bytes 8.84.1 sent.
    """
    settings = get_settings()
    return str(
        getattr(
            settings,
            "mistral_vibe_client_identity",
            MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT,
        )
        or MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT
    )


def configured_mistral_vibe_client_version() -> str:
    """The Vibe release the operator pinned, or ``""`` for auto (8.85.0).

    Empty is the default and means "the latest published release"; the provider
    layer owns that read, because it is the layer allowed to touch the network
    and the config directory.
    """
    settings = get_settings()
    return str(getattr(settings, "mistral_vibe_client_version", "") or "")


def configured_mistral_vibe_metadata_policy() -> str:
    """What happens to a client's own body ``metadata``, normalised (8.85.0).

    ``merge`` -- the default -- keeps the client's keys and lets the Vibe claim
    win a conflict. Read per request; the value only means anything while the
    identity above is not ``off``.
    """
    settings = get_settings()
    return str(
        getattr(
            settings,
            "mistral_vibe_metadata_policy",
            MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
        )
        or MISTRAL_VIBE_METADATA_POLICY_DEFAULT
    )


def configured_responses_carrier_replay() -> bool:
    """Whether a Responses body carries the host's own reasoning item back (8.16.0).

    Read per request, at the moment the body is built, for the same reason
    :func:`configured_responses_parallel_tool_calls` is: a value captured when
    a provider was constructed could not follow a dashboard save, and this
    setting needs no restart. Both Responses senders call this and hand the
    answer to their body builder, which turns it into a
    :class:`~my_claude_code.core.openai_responses.carrier.ReplayOrigin` -- the
    origin *is* the switch: ``None`` means the carrier pass never runs, so the
    body is byte-identical to every release before 8.16.0.

    ``getattr`` with the shipped default rather than a bare attribute read:
    the settings object is rebuilt from the environment on every admin save
    (``get_settings.cache_clear``), and a field this module no longer declared
    would otherwise turn every Responses request into an ``AttributeError``
    on the request path.
    """

    settings = get_settings()
    return bool(
        getattr(
            settings,
            "responses_carrier_replay",
            RESPONSES_CARRIER_REPLAY_DEFAULT,
        )
    )


def configured_responses_plaintext_replay() -> bool:
    """Whether a Responses body replays readable reasoning as a summary (8.17.0).

    Read per request, at the moment the body is built, for the same reason
    :func:`configured_responses_carrier_replay` is: a value captured when a
    provider was constructed could not follow a dashboard save, and this
    setting needs no restart. Both Responses senders call this and hand the
    answer to their body builder, whose own keyword default stays ``False`` so
    a caller that says nothing keeps the bytes every release before 8.17.0
    sent.

    A separate setting from the carrier's, and not folded into it: the carrier
    decides whether MCC hands the *host's own opaque item* back, this one
    decides whether MCC sends *text a model wrote*. They have different failure
    modes, different evidence, and an operator whose host refuses a summary
    item must be able to turn this off while keeping carriers.

    The learned refusal is applied by the senders, not here -- they hold the
    memory -- so a host that refused a replayed ``reasoning`` item stops
    receiving either kind of item from one place.

    ``getattr`` with the shipped default rather than a bare attribute read:
    the settings object is rebuilt from the environment on every admin save
    (``get_settings.cache_clear``), and a field this module no longer declared
    would otherwise turn every Responses request into an ``AttributeError``
    on the request path.
    """

    settings = get_settings()
    return bool(
        getattr(
            settings,
            "responses_plaintext_replay",
            RESPONSES_PLAINTEXT_REPLAY_DEFAULT,
        )
    )


def configured_chat_structured_reasoning() -> bool:
    """Whether the wider reasoning-detail rules run on a Chat host (8.20.0).

    Read per delta, for the reason :func:`configured_responses_carrier_replay`
    is read per request: a value captured when a provider was constructed could
    not follow a dashboard save, and this setting needs no restart.

    The *declaration* this gate governs is per-host data and lives on the
    profile (``OpenAIChatProfile.structured_reasoning_details``); this is the
    operator's switch, and the two are deliberately separate homes (IV.6).

    Off -- the shipped default, by the user's Q7 decision -- is v8.19.0 byte for
    byte: the OpenRouter-dialect gateways keep the narrow rules they have always
    run, and every profile that declares nothing keeps producing no events at
    all. On adds the three wider rules: a detail carrying a ``signature`` is
    preserved as a ``redacted_thinking`` block, a detail with no text and no
    marker is preserved, and a ``summary`` detail that also carries text emits
    both.

    ``getattr`` with the shipped default rather than a bare attribute read:
    the settings object is rebuilt from the environment on every admin save
    (``get_settings.cache_clear``), and a field this module no longer declared
    would otherwise turn every Chat delta into an ``AttributeError`` on the
    request path.
    """

    settings = get_settings()
    return bool(
        getattr(
            settings,
            "chat_structured_reasoning",
            CHAT_STRUCTURED_REASONING_DEFAULT,
        )
    )


def configured_opencode_free_tier_models() -> tuple[str, ...]:
    """The operator's extra roster of free-tier OpenCode models.

    Read per request, for the reason
    :func:`configured_opencode_client_identity` states: the profile table is a
    module-level dict literal and cannot follow a dashboard save.
    """
    settings = get_settings()
    raw = str(getattr(settings, "opencode_free_tier_models", "") or "")
    names = (part.strip().lower() for part in raw.split(","))
    return tuple(dict.fromkeys(name for name in names if name))


def configured_opencode_free_tier_credential() -> str:
    """Which credential free Zen models are fetched with, normalised.

    Read per request rather than captured when the provider is built, so the
    dashboard's Save moves the very next free-model request instead of waiting
    for a restart. Anything that is not the opt-out reads as the default, for
    the reason a typo in a rotation policy reads as ``single``: an unusable
    value must never be the difference between a served request and a 429.
    """

    settings = get_settings()
    raw = str(getattr(settings, "opencode_free_tier_credential", "") or "")
    mode = raw.strip().lower()
    return mode if mode in ("public", "key") else OPENCODE_FREE_TIER_CREDENTIAL_DEFAULT


def configured_default_max_output_tokens() -> int | None:
    """The operator's last-resort per-profile ``max_tokens``, or ``None``.

    Read per request rather than captured when the profile table is built:
    ``providers/openai_chat/profiles.py`` is a module-level dict literal, so a
    value baked in at import would need a restart to change, and the dashboard
    applies configuration without one. ``get_settings`` is cached, so this is a
    dict lookup.
    """

    return get_settings().anthropic_default_max_output_tokens


def configured_media_param_recovery_mode(settings: Settings | None = None) -> str:
    """Normalized ``MEDIA_PARAM_RECOVERY_MODE`` (``lossless``, ``strip_optional``, ``off``)."""

    resolved = settings if settings is not None else get_settings()
    raw = str(
        getattr(
            resolved,
            "media_param_recovery_mode",
            MEDIA_PARAM_RECOVERY_MODE_DEFAULT,
        )
        or MEDIA_PARAM_RECOVERY_MODE_DEFAULT
    )
    mode = raw.strip().lower()
    return (
        mode
        if mode in MEDIA_PARAM_RECOVERY_MODES
        else MEDIA_PARAM_RECOVERY_MODE_DEFAULT
    )


def configured_media_approximate_param_mapping(
    settings: Settings | None = None,
) -> bool:
    """Whether ``MEDIA_APPROXIMATE_PARAM_MAPPING`` allows non-exact mappings."""

    resolved = settings if settings is not None else get_settings()
    return bool(
        getattr(
            resolved,
            "media_approximate_param_mapping",
            MEDIA_APPROXIMATE_PARAM_MAPPING_DEFAULT,
        )
    )


def configured_media_retry_ambiguous_post(
    settings: Settings | None = None,
) -> bool:
    """Whether ``MEDIA_RETRY_AMBIGUOUS_POST`` permits retrying ambiguous POSTs."""

    resolved = settings if settings is not None else get_settings()
    return bool(
        getattr(
            resolved,
            "media_retry_ambiguous_post",
            MEDIA_RETRY_AMBIGUOUS_POST_DEFAULT,
        )
    )
