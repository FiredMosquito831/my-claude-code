"""Single owner for application startup, shutdown, and runtime operations."""

import asyncio
import inspect
import logging
import os
import traceback
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from typing import Any

from loguru import logger

import my_claude_code.cli.managed as cli_managed
import my_claude_code.messaging.session as messaging_session
import my_claude_code.messaging.workflow as messaging_workflow_module
from my_claude_code.api.admin_proxy_routes import republish_chains
from my_claude_code.api.finalize_pool import close_finalize_pool
from my_claude_code.api.request_pricing import (
    backfill_pricer,
    set_published_row_lookup,
)
from my_claude_code.api.search_pool import close_search_pool
from my_claude_code.application.errors import ApplicationUnavailableError
from my_claude_code.application.media.capabilities import (
    MediaCapabilityInputs,
    resolve_media_capability_profile,
)
from my_claude_code.application.media.endpoint_ladder import (
    resolve_media_endpoint_ladder,
)
from my_claude_code.application.media.rails import rail_refs
from my_claude_code.application.media.request import RAIL_OPERATIONS, MediaRail
from my_claude_code.application.model_metadata import ProviderModelRefreshResult
from my_claude_code.application.ports import StopResult
from my_claude_code.application.proxy_check import (
    arm_refusals_from_store,
    check_targets,
)
from my_claude_code.application.proxy_fetch import recover_fetch_job
from my_claude_code.application.proxy_health_store import (
    arm_health_from_store,
    install_listener,
    remove_listener,
)
from my_claude_code.application.proxy_runner_state import RUNNERS
from my_claude_code.application.proxy_speed_store import load_speed
from my_claude_code.application.proxy_vendor_sources import SOURCE_SCHEDULE
from my_claude_code.config.admin.manifest import update_affects_providers
from my_claude_code.config.admin.persistence import (
    PreparedAdminUpdate,
    commit_prepared_admin_update,
    prepare_admin_update,
)
from my_claude_code.config.admin.status import provider_config_status
from my_claude_code.config.admin.values import ROUTE_PAUSE_KEYS, load_value_state
from my_claude_code.config.env_files import (
    ANTHROPIC_AUTH_TOKEN_ENV,
    process_env_key_is_effective,
)
from my_claude_code.config.logging_config import (
    configure_raw_diagnostics,
    set_third_party_verbosity,
)
from my_claude_code.config.media_overrides import (
    current_media_overrides,
    merged_capability_overrides,
)
from my_claude_code.config.media_surfaces import (
    CUSTOM_MEDIA_VIDEO,
    MEDIA_OPERATION_SPEECH,
    MEDIA_OPERATION_VIDEO_CONTENT,
    MEDIA_OPERATION_VIDEO_CREATE,
    MEDIA_OPERATION_VIDEO_DELETE,
    MEDIA_OPERATION_VIDEO_RETRIEVE,
    effective_surfaces_for,
)
from my_claude_code.config.model_refs import (
    parse_model_name,
    parse_model_ref_list,
    parse_provider_type,
)
from my_claude_code.config.paths import messaging_state_dir_path, usage_cache_path
from my_claude_code.config.provider_registry import get_provider_registry
from my_claude_code.config.proxy_chains import (
    current_proxy_chains,
    migrate_proxy_feeds,
    settle_proxy_chains,
)
from my_claude_code.config.server_urls import local_admin_url, local_proxy_root_url
from my_claude_code.config.settings import Settings, get_settings, parse_lockout_tiers
from my_claude_code.core import request_tasks
from my_claude_code.core.anthropic import close_token_pool
from my_claude_code.core.diagnostics import redact_sensitive_error_text
from my_claude_code.core.loop_health import loop_health
from my_claude_code.core.proxy_rotation import configure_proxy_rotation
from my_claude_code.core.request_log import (
    reset_request_log_stores,
    retune_request_log_store,
    set_cost_backfill_pricer,
    store_from_settings,
)
from my_claude_code.core.startup_state import startup_state
from my_claude_code.core.usage.cache import arm_usage_cache, flush_usage_cache
from my_claude_code.messaging.platforms import factory as messaging_platform_factory
from my_claude_code.messaging.platforms.factory import MessagingPlatformOptions
from my_claude_code.messaging.platforms.ports import (
    MessagingPlatformComponents,
    MessagingRuntime,
    OutboundMessenger,
)
from my_claude_code.messaging.voice import Transcriber
from my_claude_code.providers.chatgpt_oauth.provider import (
    CHATGPT_OAUTH_PROVIDER_ID,
    WITHHELD_MODEL_IDS,
)
from my_claude_code.providers.google_openai.signature_cache import (
    GOOGLE_THOUGHT_SIGNATURES,
)
from my_claude_code.providers.media.media_probe import (
    MediaProbeOutcome,
    probe_media_operation_dialect,
    probe_voice_catalog,
    summarize_media_outcomes,
)
from my_claude_code.providers.media.registry import MEDIA_REGISTRY
from my_claude_code.providers.openai_sdk import ensure_openai_sdk
from my_claude_code.providers.recovery import (
    FACT_MODEL_WITHHELD,
    PROVIDER_WIDE_MODEL_ID,
    SOURCE_PROBE,
    LearnedFactStore,
    learned_fact_store,
)
from my_claude_code.providers.runtime.capability_probes import (
    ALL_PROBES,
    DEFAULT_PROBES,
    MAX_MODELS_PER_PROBE_RUN,
    PROBE_FACT_KINDS,
    probe_model_capabilities,
)
from my_claude_code.providers.runtime.config import (
    MaskedExit,
    masked_exit_for,
    provider_credential,
)
from my_claude_code.providers.runtime.discovery import (
    cache_enriched_model_infos,
    list_model_infos_with_fallback,
)
from my_claude_code.providers.runtime.identity_probe import (
    probe_client_identity,
)
from my_claude_code.providers.runtime.marketplace_account import read_marketplace
from my_claude_code.providers.runtime.models_dev import models_dev_entry_lookup
from my_claude_code.providers.runtime.opencode_credentials import (
    probe_credential,
    probe_fallback_credential,
)
from my_claude_code.providers.runtime.reasoning_probe import (
    ReasoningProbeOutcome,
    probe_reasoning_dialect,
)
from my_claude_code.websearch.analytics import retune_shared_store

from .discovery_timer import ProviderDiscoveryTimer, resolve_refresh_interval
from .loop_heartbeat import LoopHeartbeat
from .provider_manager import ProviderRuntimeManager
from .proxy_check_timer import ProxyCheckTimer, ProxyHealthTimer
from .proxy_feed_timer import ProxyFeedTimer
from .proxy_order import ProxyOrderTimer
from .proxy_runners import ProxyRunnerSupervisor
from .proxy_source_timer import ProxySourceTimer
from .remote.hub import RemoteRuntimeHub
from .stall_watchdog import StallWatchdog
from .usage_timer import UsageRefreshTimer

RestartCallback = Callable[[], Awaitable[None] | None]

#: The OpenAI SDK import is owned by one single flight
#: (``providers.openai_sdk.ensure_openai_sdk``) shared with the request-path
#: warmup thread and the discovery sweep. Before F-START-1a this start ran a
#: second, independent ``import openai`` on its own worker thread beside the
#: warmup thread and the sweep's import on the event loop -- which is how the
#: concurrent-import ``KeyError``/``_DeadlockError`` race happened. The loop
#: awaits the shared single flight here; the import itself runs on a worker.


async def _flush_request_log() -> None:
    """Flush and close the request log on a thread of its own (7.91.1).

    Not the default executor: until 7.91.1 the dashboard's searches filled it
    with scans minutes long, and a stop's flush queued behind them. Nothing
    else ever runs on this thread, so the flush starts the moment it is asked
    for, bounded by the store's own close timeout.
    """

    flusher = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mcc-log-flush")
    try:
        await asyncio.get_running_loop().run_in_executor(
            flusher, reset_request_log_stores
        )
    finally:
        flusher.shutdown(wait=False)


async def best_effort(
    name: str,
    awaitable: Awaitable[Any],
    *,
    log_verbose_errors: bool = False,
) -> bool:
    """Run one cleanup step and report whether it completed.

    The lifecycle owner intentionally applies no generic timeout here. Cancelling
    an arbitrary cleanup at a deadline can abandon a half-closed SDK, thread, or
    provider resource; resource-specific cleanup or the process supervisor owns
    any force-termination deadline.
    """
    try:
        await awaitable
    except Exception as exc:
        if log_verbose_errors:
            logger.warning(
                "Shutdown step failed: {}: {}: {}",
                name,
                type(exc).__name__,
                exc,
            )
        else:
            logger.warning(
                "Shutdown step failed: {}: exc_type={}",
                name,
                type(exc).__name__,
            )
        return False
    return True


def warn_if_process_auth_token(settings: Settings) -> None:
    """Warn when server auth was implicitly inherited from the shell."""
    model_config = getattr(settings, "model_config", Settings.model_config)
    if process_env_key_is_effective(model_config, ANTHROPIC_AUTH_TOKEN_ENV):
        logger.warning(
            "ANTHROPIC_AUTH_TOKEN is set in the process environment but not in "
            "a configured .env file. The proxy will require that token. Add "
            "ANTHROPIC_AUTH_TOKEN= to .env to disable proxy auth, or set the "
            "same token in .env to make server auth explicit."
        )


def startup_failure_message(settings: Settings, exc: Exception) -> str:
    """Return the existing concise ASGI startup failure message."""
    if isinstance(exc, ApplicationUnavailableError):
        return exc.message.strip() or "Server startup failed."
    if settings.log_api_error_tracebacks:
        return f"{type(exc).__name__}: {exc}"
    return f"Server startup failed: exc_type={type(exc).__name__}"


def _withheld_sink(store: LearnedFactStore) -> Callable[[str], None]:
    """Write one newly withheld model id through to the durable store."""

    def remember(model_id: str) -> None:
        store.record(
            CHATGPT_OAUTH_PROVIDER_ID,
            model_id,
            FACT_MODEL_WITHHELD,
            True,
            evidence="the backend refused this model id by name",
        )

    return remember


def _config_gesture(updates: Mapping[str, Any]) -> str:
    """What to call this settings write in a busy ``/health`` answer.

    One short sentence an operator can act on, built from the keys being
    written and never from their values -- a settings update can carry an API
    key, and the busy answer is served to anything that can reach the port.
    """

    keys = [str(key) for key in updates]
    if not keys:
        return "a settings change is being applied"
    if len(keys) == 1:
        return f"the setting {keys[0]} is being applied"
    return f"{len(keys)} settings are being applied"


def _log_pause_changes(previous: Settings, current: Settings, gesture: str) -> None:
    """Log one INFO line per rail whose pause list actually changed.

    A pause, a resume, a chain save that drops or adds a paused entry, and a
    tier-rail change all funnel through here -- this is the one place every
    ``ROUTE_PAUSE_KEYS`` rail's committed value is compared against what it
    was a moment ago. Nothing is logged when a rail's pause list is unchanged,
    which is the common case: most admin applies touch no pause list at all.

    Model refs are not secrets (fix F3 / decision 5), so they are logged in
    full; nothing else about the update is.
    """

    pid = os.getpid()
    for model_key, _chain_key, paused_key in ROUTE_PAUSE_KEYS:
        before = set(parse_model_ref_list(getattr(previous, paused_key.lower(), "")))
        after = set(parse_model_ref_list(getattr(current, paused_key.lower(), "")))
        if before == after:
            continue
        added = sorted(after - before)
        removed = sorted(before - after)
        logger.info(
            "PAUSE: rail {} changed (added={}, removed={}) pid={} via {}.",
            model_key,
            added,
            removed,
            pid,
            gesture,
        )


class ApplicationRuntime:
    """Own every process-lifetime resource used by one server instance."""

    def __init__(
        self,
        provider_manager: ProviderRuntimeManager,
        *,
        transcriber: Transcriber | None,
        restart_callback: RestartCallback | None = None,
        process_restart_callback: RestartCallback | None = None,
        remote_hub: RemoteRuntimeHub | None = None,
    ) -> None:
        self.provider_manager = provider_manager
        self._transcriber = transcriber
        self._restart_callback = restart_callback
        self._process_restart_callback = process_restart_callback
        self._remote_hub = remote_hub
        self._config_lock = asyncio.Lock()
        self._pending_fields: list[str] = []
        self._messaging_runtime: MessagingRuntime | None = None
        self._messaging_outbound: OutboundMessenger | None = None
        self._messaging_platform_name: str = ""
        self._messaging_workflow: messaging_workflow_module.MessagingWorkflow | None = (
            None
        )
        self._cli_manager: cli_managed.ManagedClaudeSessionManager | None = None
        self._started = False
        self._closed = False
        # The configured-model probe, which runs behind readiness. Held so the
        # shutdown can cancel it rather than leave a network call outliving the
        # provider generation it is using.
        self._validation_task: asyncio.Task[None] | None = None
        # The desktop-app pin check, which also runs behind readiness. Held
        # for the same reason: the shutdown cancels it rather than leaving a
        # file read outliving the runtime that started it.
        self._shell_pin_task: asyncio.Task[None] | None = None
        # The loop-lag monitor. One sleep and one subtraction, ten times a
        # second, and the only thing in this process that can tell a server
        # that is busy from a server that is gone.
        self._loop_heartbeat: LoopHeartbeat | None = None
        # The stuck-request watchdog. One sleep and a tuple comparison per
        # in-flight request, and the only thing in this process that can say
        # which await a request that has gone quiet is parked on. It observes
        # and never intervenes -- see runtime/stall_watchdog.py.
        self._stall_watchdog: StallWatchdog | None = None
        self._provider_manager_closed = False
        self._close_lock = asyncio.Lock()
        # The durable store of what every host has taught this proxy about
        # itself, and the loop that keeps the catalogues current. Both are
        # owned here rather than in ``runtime.asgi``, which owns lifespan only.
        self._learned_facts = learned_fact_store()
        self._discovery_timer = ProviderDiscoveryTimer(
            self.provider_manager.refresh_model_list_cache_periodic,
            lambda: self.settings.model_discovery_refresh_seconds,
            retry_providers=self.provider_manager.refresh_providers,
        )
        self.provider_manager.set_discovery_result_listener(
            self._discovery_timer.record_sweep_result
        )
        self._usage_timer = UsageRefreshTimer(lambda: self.settings)
        # The optional proxy checker. Off unless the operator asked for it, and
        # entirely out of band: it writes the store and the two ledgers, and it
        # constructs no provider and republishes no generation.
        self._proxy_check_timer = ProxyCheckTimer(
            self._proxy_check_targets,
            lambda: self.settings.proxy_check_interval_minutes,
            lambda: self.settings.proxy_check_enabled,
            lambda: self.settings.proxy_check_exit_ip_url,
        )
        # The optional feed refresh. Off unless the operator asked for it, and
        # a pass over zero enabled feeds is a pass that makes no request at
        # all -- which is what every install has until somebody ticks a feed.
        # It writes the candidate list and nothing else: no chain, no provider,
        # no generation.
        self._proxy_feed_timer = ProxyFeedTimer(
            lambda: self.settings.proxy_feed_refresh_minutes,
            lambda: self.settings.proxy_feed_refresh_enabled,
            # The live Settings, because a pass has to pick a destination to
            # test against and that depends on which providers are configured
            # right now. A pass with nowhere to test does nothing at all --
            # storing addresses it could not measure is exactly what 7.21.0
            # removed from the button, and a timer is the last place to keep it.
            settings=lambda: self.settings,
        )
        # The health re-prober, and the writer that makes a bench survive a
        # restart. On by default, unlike the two above, because it is not a new
        # conversation: it re-tests only addresses that have already failed on
        # this operator's own traffic, only in chains they switched on, and
        # only against provider hosts they already route to. Its other half --
        # writing the bench into the store -- runs whether probing is on or
        # off, because a file write is not an outbound request.
        self._proxy_health_timer = ProxyHealthTimer(
            lambda: self.settings,
            lambda: self.settings.proxy_health_reprobe_enabled,
        )
        # "Keep the fastest healthy proxy first" (7.56.0). Runs always and
        # does nothing for a chain whose switch is off -- every chain stored
        # before 7.56.0 until its operator turns it on. It makes no request:
        # it reads the ledgers the checks and live traffic already fill, and a
        # new order is written through the chain save's own scoped republish,
        # so only that chain's provider is rebuilt.
        self._proxy_order_timer = ProxyOrderTimer(
            lambda: self.settings,
            lambda provider_ids: republish_chains(self, provider_ids),
        )
        # A vendor source's list on the schedule its operator chose (7.91.0).
        # Every source starts with none, so on start this reads the store once
        # on a worker thread, finds nothing due and ends; a source save that
        # switches a schedule on re-arms it through ``SOURCE_SCHEDULE``.
        self._proxy_source_timer = ProxySourceTimer(
            lambda: self.settings,
            lambda provider_ids: republish_chains(self, provider_ids),
        )
        # The WireGuard runners (7.108.0). Nothing runs unless the operator
        # imported a WireGuard file and pressed Start: after readiness, on a
        # worker thread, this starts the runners left switched on; the
        # shutdown stops every one, bounded, before the process exits.
        self._proxy_runners = ProxyRunnerSupervisor()
        self._runner_start_task: asyncio.Task[list[str]] | None = None

    @property
    def settings(self) -> Settings:
        return self.provider_manager.current_settings()

    @property
    def configured_model_validation_task(self) -> asyncio.Task[None] | None:
        """The configured-model probe that runs behind readiness, if started."""

        return self._validation_task

    @property
    def is_closed(self) -> bool:
        """Whether this runtime released its complete ownership graph."""
        return self._closed

    @property
    def messaging_outbound(self) -> OutboundMessenger | None:
        """Active Telegram/Discord outbound messenger when messaging is running."""
        return self._messaging_outbound

    def rc_messaging_targets(self) -> tuple[OutboundMessenger | None, list[str]]:
        """Return ``(outbound, chat_or_channel_ids)`` for opt-in /rc alerts."""

        outbound = self._messaging_outbound
        if outbound is None:
            return (None, [])
        platform = self._messaging_platform_name
        if platform == "telegram":
            raw = (self.settings.allowed_telegram_user_id or "").strip()
        elif platform == "discord":
            raw = (self.settings.allowed_discord_channels or "").strip()
        else:
            raw = ""
        targets = (
            [part.strip() for part in raw.split(",") if part.strip()] if raw else []
        )
        return (outbound, targets)

    async def start(self) -> None:
        if self._started:
            return
        logger.info("Starting Claude Code Proxy...")
        state = startup_state()
        prewarm_task: asyncio.Task[None] | None = None
        try:
            # First of everything, and deliberately: the instrument that
            # measures how long the rest of this start holds the loop has to be
            # running before the rest of this start runs. It is one task, one
            # sleep and one subtraction; it cannot fail and it waits for
            # nothing.
            self._start_loop_heartbeat()
            # Beside the beat, and for the same reason: an instrument that is
            # started late cannot describe what happened before it. It watches
            # requests, and a request can arrive the instant the listener is up.
            self._start_stall_watchdog()
            warn_if_process_auth_token(self.settings)
            # Start the single-owner OpenAI SDK import concurrently on a
            # worker thread so it overlaps with disk/store startup work, and
            # await completion before finalizing readiness (install_listener).
            # F-START-1a: one owner, never a second concurrent importer. The
            # closure (``openai.resources``) is awaited only when this
            # configuration has a provider a sweep will build -- a config with
            # no such provider skips it (lazy where unneeded; the warmup
            # thread prewarms only the parent ``openai`` package).
            state.mark("prewarm")
            prewarm_task = asyncio.create_task(self._prewarm_sdk_import())
            state.mark("learned-facts")
            self._load_learned_facts()
            # 8.19.0: the Google thought-signature cache, read here for the
            # same reason the learned facts are -- a provider built during the
            # sweep below restores its signatures on construction, and one
            # built before this line would start empty and fall back to the
            # skip-validator sentinel for every tool loop that spans the
            # restart. A cache, so every failure inside it is a decline.
            state.mark("google-signatures")
            GOOGLE_THOUGHT_SIGNATURES.enable_persistence()
            await asyncio.to_thread(arm_usage_cache, usage_cache_path())
            # Before the first provider is built (the catalogue refresh below
            # builds them), and on a worker thread: one read of the proxy
            # chain file, given a few hundred milliseconds if it will not
            # read, so a scanner holding it at boot is not mistaken for a
            # broken file. A file that stays unreadable is said in this log,
            # and a provider whose chain has Direct fallback off is refused
            # rather than built to dial from this computer (7.78.8).
            settled_chains = await asyncio.to_thread(settle_proxy_chains)
            # The single most expensive stage on a real config -- it probes
            # every configured provider over the network. It used to run
            # before the listener existed, which is most of why a start looked
            # like a free port for twenty seconds.
            # Before the sweep, and on a worker thread: one file read that
            # makes the first Models page and the first /v1/models answerable
            # without waiting for twelve gateways. The sweep below runs behind
            # readiness exactly as it did, and overwrites what it learns.
            state.mark("stored-catalogue")
            await asyncio.to_thread(self.provider_manager.load_stored_catalogue)
            # 7.111.0: where a request that wrote 1-hour cache entries may read
            # its provider's own list row (a 1-hour write price). A reference,
            # no I/O: nothing reads it until such a request is priced.
            set_published_row_lookup(self.provider_manager.model_published_row)
            state.mark("catalogue")
            self.provider_manager.start_model_list_refresh()
            state.mark("rediscovery")
            self._discovery_timer.start()
            self._usage_timer.start()
            # Before the first request, and cheap: one file read that re-arms
            # the refusals a previous run measured. The interception ledger is
            # process-lifetime state and the store is durable, so without this
            # a restart would quietly re-admit every address already found
            # terminating TLS.
            # First, and before either store is read: the engine in ``core``
            # is handed the operator's ladder and cooldown pair, exactly as
            # 7.22.0 hands the credential pool its ``RateLimitCooldown``.
            # ``core`` may not import ``config``, so the policy is built here,
            # where ``Settings`` is, and passed in. Ordering matters -- the
            # re-arm below clamps each stored bench to the ladder's own
            # window, so the ladder has to be the new one by then.
            configure_proxy_rotation(
                cooldown_seconds=self.settings.proxy_cooldown_seconds,
                cooldown_max_seconds=self.settings.proxy_cooldown_max_seconds,
                reachability_tiers=parse_lockout_tiers(
                    self.settings.proxy_reachability_tiers
                ),
            )
            state.mark("proxy-refusals")
            await asyncio.gather(
                asyncio.to_thread(arm_refusals_from_store, settled_chains),
                asyncio.to_thread(arm_health_from_store, settled_chains),
                asyncio.to_thread(load_speed),
                asyncio.to_thread(recover_fetch_job),
            )
            await prewarm_task
            install_listener()
            self._proxy_check_timer.start()
            self._proxy_health_timer.start()
            self._proxy_order_timer.start()
            # Before the feed timer reads the store, and before the Proxying
            # page can be opened: an install upgrading from 7.17.1 still names
            # its feeds by the ids of the seven this product used to ship, and
            # this converts them to the custom entries that mean the same
            # thing. One write, once -- a store already converted comes back
            # with nothing to do. See ``config.proxy_feed_legacy``.
            state.mark("proxy-feeds")
            await asyncio.to_thread(migrate_proxy_feeds, store=settled_chains)
            self._proxy_feed_timer.start()
            SOURCE_SCHEDULE.attach(self._proxy_source_timer.rearm)
            self._proxy_source_timer.start()
            state.mark("messaging")
            await self._start_messaging_if_configured()
            # One read of the models.dev cache, on a worker thread, and that is
            # the whole of it: registering a pricer is what lets the request log
            # price the requests it logged before anything priced anything. The
            # walk itself runs on the log's own writer thread, in its idle time,
            # and a process that gets no pricer simply never backfills.
            state.mark("cost-backfill")
            await asyncio.to_thread(self._register_cost_backfill_pricer)
            # Off the readiness path, and the single largest thing on it: this
            # asks every configured provider, over the network, whether the
            # models named in the configuration exist. It is best-effort -- it
            # logs and returns, it never refuses to start -- so making the
            # server wait for it only ever delayed the first request by however
            # slow the slowest provider was that morning. Measured at 3.6s on a
            # scratch config and around 9s on the reporter's.
            state.mark("configured-models")
            self._validation_task = asyncio.create_task(
                self._validate_configured_models_best_effort()
            )
            logging.getLogger("uvicorn.error").info(
                "Admin UI: %s (local-only)",
                local_admin_url(self.settings),
            )
            # Behind readiness and off the loop: one receipt read on a worker
            # thread, so a stale desktop app is named in the log the moment the
            # server is up rather than only when somebody opens the dashboard.
            # BUG-0's symptom was silence -- the wheel updated itself fifteen
            # times while the window did not, and nothing anywhere said so.
            self._shell_pin_task = asyncio.create_task(self._report_stale_desktop_app())
            # Behind readiness and off the loop, like the pin check above: the
            # runners the operator left switched on (none on an install with
            # no WireGuard source, which reads one file and does nothing).
            RUNNERS.attach(self._proxy_runners)
            self._runner_start_task = asyncio.create_task(
                asyncio.to_thread(self._proxy_runners.start_enabled)
            )
            if self._remote_hub is not None:
                state.mark("remote-sidecars")
                await best_effort(
                    "remote_hub.reconcile_sidecars",
                    self._remote_hub.reconcile_surviving_sidecars(),
                    log_verbose_errors=self.settings.log_api_error_tracebacks,
                )
            self._started = True
        except asyncio.CancelledError:
            if prewarm_task is not None and not prewarm_task.done():
                prewarm_task.cancel()
                with suppress(BaseException):
                    await prewarm_task
            await self.close()
            raise
        except Exception as exc:
            if prewarm_task is not None and not prewarm_task.done():
                prewarm_task.cancel()
                with suppress(BaseException):
                    await prewarm_task
            logger.error(
                "Startup failed:\n{}",
                startup_failure_message(self.settings, exc),
            )
            await self.close()
            raise

    async def _prewarm_sdk_import(self) -> None:
        """Await the single-owner OpenAI SDK closure when providers will be built.

        F-START-1a: the closure (``openai`` + ``openai.resources.models`` and
        the resource tree it pulls) is imported once, off the event loop, and
        readiness waits for it so the startup sweep's provider construction
        and the first request never import it themselves. A configuration
        whose settings name no provider a sweep would query skips the closure
        entirely -- lazy where unneeded; the request-path warmup thread has
        already prewarmed only the parent ``openai`` package.
        """

        if not self.provider_manager.has_discoverable_providers():
            return
        await ensure_openai_sdk()

    async def close(self) -> bool:
        async with self._close_lock:
            if self._closed:
                return True
            logger.info("Shutdown requested, cleaning up...")
            self._closed = await self._close_owned_resources()
            if self._closed:
                self._started = False
                logger.info("Server shut down cleanly")
            else:
                logger.warning(
                    "Server shutdown incomplete; owned resources remain for retry"
                )
            return self._closed

    async def apply_admin_config(
        self,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Apply one validated config update without splitting runtime ownership."""
        async with self._config_lock:
            return await self._apply_admin_config_locked(updates)

    async def apply_admin_config_with(
        self,
        build: Callable[[Settings], Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Apply an update computed *inside* the config lock.

        A caller that reads the current settings, derives a replacement value
        and then calls :meth:`apply_admin_config` has already lost: two such
        callers read the same base and each write a full replacement derived
        from it, so the second commit silently drops the first one's edit. The
        atomic ``os.replace`` behind the write does not help -- the staleness is
        baked into the values before the file is ever touched.

        ``build`` receives the settings as they are at commit time, under the
        same lock, so a read-modify-write is one indivisible step.
        """
        async with self._config_lock:
            return await self._apply_admin_config_locked(build(self.settings))

    async def _apply_admin_config_locked(
        self,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        # Named, not moved. Measured on a 52-provider scratch config with the
        # reporting machine's 995 visibility patterns: a one-key pause costs
        # 2.1 s and a resume 2.3 s, all of it a ``Settings`` rebuild and a
        # 51 KB managed-file render on the loop. 7.27.0 does not change that --
        # the 2026-09-11 measurements rejected ``asyncio.to_thread`` for it,
        # because the work holds the GIL and a worker thread stalls the loop
        # just as hard -- so the honest thing this release can do is let
        # ``/health`` say which gesture the loop is inside. The fix is a
        # follow-up with its own release.
        with loop_health().working(_config_gesture(updates)):
            return await self._apply_admin_config_prepared(updates)

    async def _apply_admin_config_prepared(
        self,
        updates: Mapping[str, Any],
    ) -> dict[str, Any]:
        prepared = prepare_admin_update(
            updates, messaging_running=self._messaging_workflow is not None
        )
        if not prepared.valid:
            return prepared.applied_response()
        assert prepared.settings is not None
        gesture = _config_gesture(updates)

        if prepared.pending_fields:
            previous = self.settings
            result = self._commit_admin_update(prepared)
            _log_pause_changes(previous, prepared.settings, gesture)
            restart = self._restart_metadata(
                prepared.pending_fields,
                prepared.settings,
            )
            result["restart"] = restart
            self._pending_fields = (
                [] if restart["automatic"] else list(prepared.pending_fields)
            )
            return result

        result: dict[str, Any] = {}
        previous = self.settings

        def commit() -> None:
            result.update(self._commit_admin_update(prepared))

        # A routing-only write -- a pause is the whole of it today -- cannot
        # change a provider client or its catalogue, so it must not pay for a
        # rebuild of every provider and a full /models sweep. The generation
        # swap itself is kept: it costs under a millisecond and it is what
        # makes the new paused set visible to the very next plan.
        await self.provider_manager.replace(
            prepared.settings,
            commit=commit,
            reason="admin_apply",
            background_refresh=update_affects_providers(updates),
        )
        await self._apply_live_settings(previous, prepared.settings)
        _log_pause_changes(previous, prepared.settings, gesture)
        self._pending_fields = []
        result["restart"] = self._restart_metadata((), prepared.settings)
        return result

    async def _apply_live_settings(self, previous: Settings, current: Settings) -> None:
        """Move what this runtime built at start onto a saved configuration.

        The generation swap above is what makes most fields hot: a provider,
        its pool and its limiter are built from the new settings, and every
        request handler is built per request from its lease. What it cannot
        reach is what ``start`` built once and kept -- the loop-lag monitor,
        the stall watchdog, the three settings-driven loops, the proxy
        engine's ladder and the two shared log stores. Each is moved here, in
        place, and only when a value it reads actually changed.

        Nothing here interrupts a request. The monitors and loops are
        observers; a loop asleep is re-armed, a loop mid-pass is left to finish
        it; the stores keep their writer and every queued record; and a proxy
        bench already running keeps its record, re-armed by the engine's own
        ladder rule rather than cleared.
        """

        def changed(*attrs: str) -> bool:
            return any(getattr(previous, a) != getattr(current, a) for a in attrs)

        retune_request_log_store(current)
        retune_shared_store(current)
        if self._remote_hub is not None:
            self._remote_hub.update_settings(current)
        set_third_party_verbosity(bool(current.log_raw_api_payloads))
        if changed(
            "log_raw_sse_events",
            "log_raw_api_payloads",
            "log_raw_cli_diagnostics",
            "log_raw_upstream_bytes",
            "server_log_retain_files",
        ):
            # 7.113.4: the raw settings decide whether raw-diagnostics.log exists
            # at all, and each one applies on Save. No path is passed: the
            # composition root adopted it, and a save may arrive without one. A
            # build that never adopted a path (an embedded harness, a unit test)
            # answers False and does nothing.
            configure_raw_diagnostics(
                sse=current.log_raw_sse_events,
                payloads=current.log_raw_api_payloads,
                cli=current.log_raw_cli_diagnostics,
                upstream=current.log_raw_upstream_bytes,
                retain_files=current.server_log_retain_files,
            )
        if changed(
            "proxy_cooldown_seconds",
            "proxy_cooldown_max_seconds",
            "proxy_reachability_tiers",
        ):
            # The engine's own entry point, called again: the ladder re-arms
            # benches already on the books by its own rule (``set_tiers``) and
            # the cooldown pair is updated in place, which is the object every
            # engine already reads. ``core/proxy_rotation.py`` is unchanged.
            configure_proxy_rotation(
                cooldown_seconds=current.proxy_cooldown_seconds,
                cooldown_max_seconds=current.proxy_cooldown_max_seconds,
                reachability_tiers=parse_lockout_tiers(
                    current.proxy_reachability_tiers
                ),
            )
        if not self._started:
            # ``start`` reads every one of these itself.
            return
        if changed("health_heartbeat_interval_ms", "health_busy_lag_ms"):
            interval = self._configure_loop_health(current)
            if self._loop_heartbeat is not None:
                self._loop_heartbeat.set_interval(interval)
        if changed(
            "request_watchdog_enabled",
            "request_watchdog_interval_seconds",
            "request_inflight_enabled",
        ):
            await self._rearm_stall_watchdog(current)
        if changed("model_discovery_refresh_seconds"):
            self._discovery_timer.rearm()
        if changed("usage_auto_refresh_seconds"):
            self._usage_timer.rearm()
        if changed("model_metadata_openrouter_live"):
            # Switched on: fetch OpenRouter's live list now if none is stored,
            # rather than waiting out the next sweep (7.84.0). Off needs
            # nothing: the rung reads the setting on every listing.
            self.provider_manager.schedule_openrouter_live_refresh(current)
        if changed("cost_source_litellm_enabled", "model_metadata_litellm_enabled"):
            # Either toggle switched on: fetch the single shared LiteLLM table
            # now if none is fresh on disk, rather than waiting out the next
            # sweep (7.97.0; decoupled in Obj 1 Q2).
            self.provider_manager.schedule_litellm_refresh(current)
        if changed("proxy_check_enabled", "proxy_check_interval_minutes"):
            self._proxy_check_timer.rearm()
        if changed("proxy_feed_refresh_enabled", "proxy_feed_refresh_minutes"):
            self._proxy_feed_timer.rearm()

    @staticmethod
    def _configure_loop_health(settings: Settings) -> float:
        """Push the two loop-health numbers into the record; return the beat."""

        interval = max(10, int(settings.health_heartbeat_interval_ms)) / 1000.0
        loop_health().configure(
            interval_seconds=interval,
            busy_lag_seconds=max(0, int(settings.health_busy_lag_ms)) / 1000.0,
        )
        return interval

    async def _rearm_stall_watchdog(self, settings: Settings) -> None:
        """Start, stop or re-time the watchdog to match a saved configuration."""

        watchdog = self._stall_watchdog
        if settings.request_watchdog_enabled and watchdog is None:
            self._start_stall_watchdog()
            return
        request_tasks.configure(
            enabled=bool(settings.request_watchdog_enabled),
            inflight=bool(getattr(settings, "request_inflight_enabled", True)),
        )
        if watchdog is None:
            return
        if not settings.request_watchdog_enabled:
            self._stall_watchdog = None
            await watchdog.close()
            return
        watchdog.set_interval(settings.request_watchdog_interval_seconds)

    def cached_model_ids(self) -> dict[str, frozenset[str]]:
        """Return cached discovered model ids per provider for admin display."""
        return self.provider_manager.cached_model_ids()

    async def reload_providers(
        self,
        reason: str,
        *,
        refresh_provider_id: str | None = None,
        sweep: bool = True,
        rebuild_provider_ids: frozenset[str] | None = None,
    ) -> dict[str, Any]:
        """Republish the provider generation after a non-Settings mutation.

        Custom provider registry entries live outside Settings; the mutation is
        already persisted by the caller, so the commit boundary is a no-op and
        only the provider runtime needs a fresh generation.

        ``refresh_provider_id`` names the one provider the caller just changed.
        It replaces the generation's blanket background sweep with a single
        scoped, awaited discovery, and returns what that discovery found -- so
        the caller reports the catalogue, not a second independent probe.

        ``sweep=False`` says the opposite thing about the same sweep: the
        mutation did not change any provider's *catalogue*, so nothing needs
        re-querying at all. A proxy chain is the case it exists for -- a chain
        edit changes the address a provider dials from, not the models that
        provider has -- and until 7.27.0 every chain save fired the blanket
        ``/models`` sweep of *every* configured provider, measured on the
        reporting machine at 1.6-9.7 s of held event loop per call and fired
        three or more times by one bulk add. The generation is still replaced,
        so the new chain is what routes the instant the save returns; only the
        sweep it never needed is gone.

        ``rebuild_provider_ids`` names the providers whose build-time inputs
        the mutation changed (7.55.0). ``None`` -- every caller but the proxy
        chain routes -- rebuilds every provider, as it always did. A set keeps
        every other provider's already-built object, pool and benches included;
        see ``ProviderRuntimeManager.replace``.
        """
        async with self._config_lock:
            await self.provider_manager.replace(
                self.settings,
                commit=lambda: None,
                reason=reason,
                background_refresh=sweep and refresh_provider_id is None,
                rebuild_provider_ids=rebuild_provider_ids,
            )
            if refresh_provider_id is None:
                return {}
            result = await self.provider_manager.refresh_provider_models(
                refresh_provider_id
            )
            failure = result.failure_for(refresh_provider_id)
            if failure is not None:
                return {
                    "provider_id": refresh_provider_id,
                    "ok": False,
                    "model_count": 0,
                    "error_type": failure.error_type,
                    "message": failure.message,
                }
            cached = self.provider_manager.cached_model_ids()
            return {
                "provider_id": refresh_provider_id,
                "ok": True,
                "model_count": len(cached.get(refresh_provider_id, frozenset())),
            }

    def admin_status(self) -> dict[str, Any]:
        settings = self.settings
        return {
            "status": "running",
            "host": settings.host,
            "port": settings.port,
            "model": settings.model,
            "provider": parse_provider_type(settings.model),
            "pending_fields": list(self._pending_fields),
            "provider_status": provider_config_status(load_value_state()),
            "cached_models": {
                provider_id: sorted(model_ids)
                for provider_id, model_ids in self.provider_manager.cached_model_ids().items()
            },
            # What the long gestures actually cost the event loop, newest
            # first. ``/health`` says "busy, because <gesture>" while a hold is
            # happening; this says how late the loop was for each of the last
            # gestures once they are over, so the follow-up table in the perf
            # specs is reproducible from the dashboard rather than only from a
            # harness. Additive: every existing key above is untouched.
            "loop_health": self.loop_health_status(),
        }

    def loop_health_status(self) -> dict[str, Any]:
        """What the last gestures cost the loop, newest first.

        ``/health`` says "busy, because <gesture>" while a hold is happening;
        this says how late the loop was for each of the last gestures once they
        are over, so the follow-up tables in the perf specs are reproducible
        from the dashboard rather than only from a harness.
        """

        record = loop_health()
        return {
            "busy_lag_ms": round(record.busy_lag_seconds * 1000.0),
            "gestures": [
                gesture.as_body_fields()
                for gesture in reversed(record.recent_gestures())
            ],
        }

    async def test_provider(self, provider_id: str) -> dict[str, Any]:
        lease = await self.provider_manager.acquire()
        try:
            provider = lease.resolve_provider(provider_id)
            infos = await list_model_infos_with_fallback(provider)
        except Exception as exc:
            # The class name alone reads as "application error" to the person
            # who pressed the button, while the message it was raised with
            # already says what to do ("AZURE_OPENAI_API_KEY is not set. Get a
            # key at ..."). Send both, redacted the same way logged errors are.
            return {
                "provider_id": provider_id,
                "ok": False,
                "error_type": type(exc).__name__,
                "message": redact_sensitive_error_text(str(exc).strip()),
            }
        finally:
            await lease.release()
        cached = await cache_enriched_model_infos(
            provider_id, infos, self.provider_manager.cache_model_infos
        )
        # ``cache_model_infos`` schedules the catalogue walk rather than holding
        # the loop for it (8.86.12), so the button's answer waits for that walk:
        # a person who just pressed Test and opens a CLI must find the model in
        # its picker, not a catalogue from before their click.
        await self.provider_manager.await_catalogue_publication()
        return {
            "provider_id": provider_id,
            "ok": True,
            "models": sorted(info.model_id for info in cached),
        }

    async def probe_custom_provider_dialect(self, provider_id: str) -> dict[str, Any]:
        """Learn one custom host's effort vocabulary and store what it said.

        Runs against a model the catalogue already discovered, so the probe
        never invents a model id, and stores the answer on the registry entry
        where the factory reads it. An ``unknown`` outcome is stored too: the
        card should be able to say "asked, and the host answered 401" rather
        than looking as though nobody ever asked.
        """
        registry = get_provider_registry()
        entry = registry.get(provider_id)
        if entry is None:
            return {
                "provider_id": provider_id,
                "status": "unknown",
                "detail": "unknown provider",
            }
        models = sorted(self.cached_model_ids().get(provider_id, frozenset()))
        key = entry.api_keys[0] if entry.api_keys else ""
        # Through the provider's chain, as its real requests go -- a host this
        # operator only reaches through proxies must not see this computer's
        # address because a card button asked it something.
        exit_ = masked_exit_for(
            provider_id, entry.proxy, self.settings, name=entry.display_name
        )
        if exit_.refused:
            # Nothing was sent, so nothing is stored: the last measurement
            # stays on the card rather than being overwritten by a non-answer.
            return {
                "provider_id": provider_id,
                "status": "not_sent",
                "detail": exit_.refused,
                "model": models[0] if models else "",
            }
        probe_model = models[0] if models else ""
        outcome: ReasoningProbeOutcome = await probe_reasoning_dialect(
            entry.base_url,
            key,
            probe_model,
            proxy=exit_.proxy,
        )
        registry.update(
            provider_id,
            reasoning_effort_enum=(
                list(outcome.effort_enum) if outcome.status == "learned" else None
            ),
            reasoning_field_ignored=outcome.field_ignored,
            reasoning_probe_status=outcome.status,
            reasoning_probed_at=outcome.probed_at,
        )
        if outcome.status == "learned" and outcome.effort_enum and probe_model:
            evidence = f"probe {outcome.detail}" if outcome.detail else "probe"
            memory = self._learned_facts.memory_for(provider_id)
            memory.record_effort_enum(
                probe_model, outcome.effort_enum, evidence=evidence
            )
            await self._learned_facts.flush_async()
        # The vocabulary is read when a provider is *built*, so the generation
        # has to be replaced before the next request can spell the new word.
        # Republish only -- explicitly no discovery sweep. A create already
        # queried this host's ``/models`` exactly once (A1.3), and a probe that
        # quietly made it twice would put that invariant back the way it was.
        async with self._config_lock:
            await self.provider_manager.replace(
                self.settings,
                commit=lambda: None,
                reason="reasoning_dialect_probe",
                background_refresh=False,
            )
        payload = outcome.as_payload()
        payload["provider_id"] = provider_id
        payload["model"] = probe_model
        if exit_.label is not None:
            payload["proxy_exit"] = exit_.label
        return payload

    def _media_operations_for_ref(
        self,
        model_ref: str,
        surfaces: tuple[Any, ...],
        requested_ops: tuple[str, ...],
    ) -> tuple[str, ...]:
        """Resolve candidate media operations for probing ``model_ref``."""

        if requested_ops:
            normalized: list[str] = []
            for raw_op in requested_ops:
                op = (
                    MEDIA_OPERATION_VIDEO_CREATE
                    if raw_op == CUSTOM_MEDIA_VIDEO
                    else raw_op.strip()
                )
                if op and op not in normalized:
                    normalized.append(op)
            return tuple(normalized)

        placed_ops: list[str] = []
        for rail in MediaRail:
            if model_ref in rail_refs(self.settings, rail):
                for op in RAIL_OPERATIONS[rail]:
                    if op not in placed_ops and effective_surfaces_for(surfaces, op):
                        placed_ops.append(op)
        if placed_ops:
            return tuple(placed_ops)

        non_routed_job_ops = {
            MEDIA_OPERATION_VIDEO_RETRIEVE,
            MEDIA_OPERATION_VIDEO_CONTENT,
            MEDIA_OPERATION_VIDEO_DELETE,
        }
        fallback_ops: list[str] = []
        for surface in surfaces:
            if (
                surface.operation not in non_routed_job_ops
                and surface.operation not in fallback_ops
            ):
                fallback_ops.append(surface.operation)
        return tuple(fallback_ops)

    async def _record_media_probe_outcomes(
        self,
        provider_id: str,
        model_id: str,
        outcomes: tuple[MediaProbeOutcome, ...],
    ) -> int:
        """Persist learned media facts from probe outcomes into ``learned_facts.json``."""

        recorded = 0
        for outcome in outcomes:
            for fact in outcome.facts:
                self._learned_facts.record(
                    provider_id,
                    model_id,
                    fact.fact_kind,
                    fact.value,
                    source=SOURCE_PROBE,
                    detail=fact.detail,
                    evidence=fact.evidence,
                )
                recorded += 1
        if recorded:
            # R02: await the durable flush without blocking the event loop.
            await self._learned_facts.flush_async()
        return recorded

    async def probe_media_model_dialects(
        self,
        model_ref: str,
        operations: tuple[str, ...] = (),
        *,
        probe_voices: bool = False,
    ) -> dict[str, Any]:
        """Probe surface, encoding, and parameter dialects for one media model ref."""

        cleaned_ref = model_ref.strip()
        provider_id = parse_provider_type(cleaned_ref)
        model_id = parse_model_name(cleaned_ref)
        now_iso = datetime.now(UTC).isoformat()
        target = self._probe_target(provider_id)
        if target is None:
            return {
                "model_ref": cleaned_ref,
                "provider_id": provider_id,
                "model_id": model_id,
                "status": "unknown",
                "detail": "not configured",
                "operations": [],
                "results": [],
                "learned_count": 0,
                "probed_at": now_iso,
            }
        base_url, api_key, exit_ = target
        if exit_.refused:
            return {
                "model_ref": cleaned_ref,
                "provider_id": provider_id,
                "model_id": model_id,
                "status": "not_sent",
                "detail": exit_.refused,
                "operations": [],
                "results": [],
                "learned_count": 0,
                "probed_at": now_iso,
            }
        descriptor = get_provider_registry().all_descriptors().get(provider_id)
        surfaces = () if descriptor is None else descriptor.media_surfaces
        ops = self._media_operations_for_ref(cleaned_ref, surfaces, operations)
        if not ops or not surfaces or not model_id:
            return {
                "model_ref": cleaned_ref,
                "provider_id": provider_id,
                "model_id": model_id,
                "status": "unknown",
                "detail": "no media surfaces declared"
                if model_id
                else "not configured",
                "operations": list(ops),
                "results": [],
                "learned_count": 0,
                "probed_at": now_iso,
            }

        records = {
            info.model_id: info
            for info in self.provider_manager.cached_prefixed_model_infos()
        }
        learned_by_model = self.learned_facts_by_model()
        learned_rows = tuple(learned_by_model.get(cleaned_ref, ())) + tuple(
            learned_by_model.get(f"{provider_id}/*", ())
        )
        live = self.provider_manager.openrouter_live_catalogue()
        litellm = self.provider_manager.litellm_model_catalogue()
        live_entry = None if live is None else live(provider_id, model_id)
        litellm_entry = None if litellm is None else litellm(provider_id, model_id)
        models_dev_entry, models_dev_as_of = models_dev_entry_lookup()(
            provider_id, model_id
        )
        overrides = current_media_overrides()
        cap_overrides = merged_capability_overrides(overrides, cleaned_ref, ops)
        cap_profile = resolve_media_capability_profile(
            cleaned_ref,
            MediaCapabilityInputs(
                provider_info=records.get(cleaned_ref),
                surfaces=surfaces,
                openrouter_live=live_entry,
                models_dev_entry=models_dev_entry,
                litellm_entry=litellm_entry,
                learned_facts=learned_rows,
                operator_overrides=cap_overrides,
                openrouter_live_as_of=(None if live is None else live.fetched_at),
                models_dev_as_of=models_dev_as_of,
            ),
        )
        outcomes: list[MediaProbeOutcome] = []
        for op in ops:
            ladder = resolve_media_endpoint_ladder(
                cleaned_ref,
                op,
                surfaces=surfaces,
                capability_profile=cap_profile,
                overrides=overrides,
                learned_facts=learned_rows,
            )
            candidate_surfaces = tuple(
                candidate.surface for candidate in ladder.candidates
            ) or effective_surfaces_for(surfaces, op)
            outcome = await probe_media_operation_dialect(
                base_url,
                api_key,
                model_id,
                op,
                candidate_surfaces,
                proxy=exit_.proxy,
            )
            outcomes.append(outcome)
            if outcome.status == "unprobeable":
                break

        outcome_tuple = tuple(outcomes)
        learned_count = await self._record_media_probe_outcomes(
            provider_id, model_id, outcome_tuple
        )
        statuses = [o.status for o in outcome_tuple]
        if "learned" in statuses:
            overall_status = "learned"
        elif "confirmed" in statuses:
            overall_status = "confirmed"
        elif "unprobeable" in statuses:
            overall_status = "unprobeable"
        elif "ignored" in statuses:
            overall_status = "ignored"
        else:
            overall_status = "unknown"

        summary = summarize_media_outcomes(outcome_tuple)
        payload: dict[str, Any] = {
            "model_ref": cleaned_ref,
            "provider_id": provider_id,
            "model_id": model_id,
            "status": overall_status,
            "detail": summary,
            "operations": list(ops),
            "results": [o.as_payload() for o in outcome_tuple],
            "learned_count": learned_count,
            "probed_at": outcome_tuple[-1].probed_at if outcome_tuple else now_iso,
        }
        if exit_.label is not None:
            payload["proxy_exit"] = exit_.label
        if probe_voices:
            speech_surfaces = effective_surfaces_for(surfaces, MEDIA_OPERATION_SPEECH)
            voice_auth_header = (
                speech_surfaces[0].auth_header if speech_surfaces else None
            )
            voice_outcome = await probe_voice_catalog(
                base_url,
                api_key,
                auth_header=voice_auth_header,
                proxy=exit_.proxy,
            )
            if voice_outcome.fact is not None:
                self._learned_facts.record(
                    provider_id,
                    PROVIDER_WIDE_MODEL_ID,
                    voice_outcome.fact.fact_kind,
                    voice_outcome.fact.value,
                    source=SOURCE_PROBE,
                    detail=voice_outcome.fact.detail,
                    evidence=voice_outcome.fact.evidence,
                )
                await self._learned_facts.flush_async()
                payload["learned_count"] = learned_count + 1
            payload["voice_catalog"] = voice_outcome.as_payload()
        return payload

    async def probe_custom_provider_media(
        self, provider_id: str, model: str = ""
    ) -> dict[str, Any]:
        """Probe enabled media operations for one custom provider and store summary."""

        registry = get_provider_registry()
        entry = registry.get(provider_id)
        now_iso = datetime.now(UTC).isoformat()
        if entry is None:
            return {
                "provider_id": provider_id,
                "status": "unknown",
                "detail": "unknown provider",
                "results": [],
                "probed_at": now_iso,
            }
        if not entry.media_operations:
            return {
                "provider_id": provider_id,
                "status": "unknown",
                "detail": "no media operations configured",
                "results": [],
                "probed_at": now_iso,
            }
        ops = tuple(
            MEDIA_OPERATION_VIDEO_CREATE if op == CUSTOM_MEDIA_VIDEO else op
            for op in entry.media_operations
        )
        chosen_model = model.strip()
        if not chosen_model:
            rail_models: list[str] = []
            prefix = f"{provider_id}/"
            for rail in MediaRail:
                for ref in rail_refs(self.settings, rail):
                    if ref.startswith(prefix):
                        mid = ref[len(prefix) :].strip()
                        if mid and mid not in rail_models:
                            rail_models.append(mid)
            cached = sorted(self.cached_model_ids().get(provider_id, frozenset()))
            chosen_model = (
                rail_models[0] if rail_models else (cached[0] if cached else "")
            )

        exit_ = masked_exit_for(
            provider_id, entry.proxy, self.settings, name=entry.display_name
        )
        if exit_.refused:
            return {
                "provider_id": provider_id,
                "status": "not_sent",
                "detail": exit_.refused,
                "model": chosen_model,
                "results": [],
                "probed_at": now_iso,
            }
        if not chosen_model:
            return {
                "provider_id": provider_id,
                "status": "unknown",
                "detail": "not configured",
                "model": "",
                "results": [],
                "probed_at": now_iso,
            }

        probe = await self.probe_media_model_dialects(
            f"{provider_id}/{chosen_model}",
            operations=ops,
        )
        registry.update(
            provider_id,
            media_probe_status=probe["status"],
            media_probed_at=probe["probed_at"],
            media_dialect_summary=probe["detail"],
        )
        return {
            **probe,
            "provider_id": provider_id,
            "model": chosen_model,
        }

    async def probe_provider_capabilities(
        self, provider_id: str, models: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        """Measure what one provider's host actually does, and store it.

        Bounded on purpose. A gateway listing 400 models behind one button
        press is 400-1200 upstream requests, so at most
        :data:`MAX_MODELS_PER_PROBE_RUN` models are probed per press and the
        count is stated before it runs. Nothing here ever touches the request
        path: this is reached only from the provider card.

        A host that answers 401/402/403 before it validates a body has told us
        nothing about the model, so it is recorded as unprobeable with its
        status code and no verdict is guessed at.
        """

        target = self._probe_target(provider_id)
        if target is None:
            return {
                "provider_id": provider_id,
                "status": "unknown",
                "detail": "not configured",
                "results": [],
            }
        base_url, api_key, exit_ = target
        if exit_.refused:
            # Not one request: the chain allows no exit and Direct fallback is
            # off, so every probe would have left from this computer's address.
            return {
                "provider_id": provider_id,
                "status": "not_sent",
                "detail": exit_.refused,
                "results": [],
            }
        proxy = exit_.proxy
        known = sorted(self.cached_model_ids().get(provider_id, frozenset()))
        chosen = [model for model in models if model] or known
        chosen = chosen[:MAX_MODELS_PER_PROBE_RUN]
        probes = ALL_PROBES if self.settings.model_probe_new_models else DEFAULT_PROBES
        results: list[dict[str, Any]] = []
        unprobeable = ""
        for model in chosen:
            # Per model, not per press: a probe of a free Zen model is exactly
            # the request its free tier meters, so under
            # ``OPENCODE_FREE_TIER_CREDENTIAL=public`` it is spent out of the
            # shared bucket. Identity for every other provider and every paid
            # model, so nothing else here moves.
            outcomes = await probe_model_capabilities(
                base_url,
                probe_credential(provider_id, model, api_key),
                model,
                probes=probes,
                proxy=proxy,
            )
            for outcome in outcomes:
                results.append(outcome.as_payload())
                if outcome.detail.startswith("unprobeable"):
                    unprobeable = outcome.detail
                if outcome.status != "learned":
                    continue
                kind = PROBE_FACT_KINDS.get(outcome.probe)
                if kind is None:
                    continue
                self._learned_facts.record(
                    provider_id,
                    model,
                    kind,
                    outcome.value,
                    source=SOURCE_PROBE,
                    evidence=outcome.detail,
                )
            if unprobeable:
                # Every further model would get the same non-answer from the
                # same credential and cost another request to find out.
                break
        # Whether this host acts on who is calling. Two requests, and only
        # for a provider whose profile declares an identity -- which is
        # what keeps the press the same size for the other nineteen.
        identity = (
            None
            if unprobeable or not chosen
            else await probe_client_identity(
                provider_id, base_url, api_key, chosen[0], proxy=proxy
            )
        )
        if identity is not None:
            results.append(identity.as_payload())
        # R02: await the durable flush without blocking the event loop; the
        # payload below is unchanged.
        await self._learned_facts.flush_async()
        payload: dict[str, Any] = {
            "provider_id": provider_id,
            "status": "unprobeable" if unprobeable else "probed",
            "detail": unprobeable,
            "models": chosen,
            "probes": list(probes),
            "results": results,
        }
        if exit_.label is not None:
            payload["proxy_exit"] = exit_.label
        return payload

    def _probe_target(self, provider_id: str) -> tuple[str, str, MaskedExit] | None:
        """Resolve one provider's base URL, credential and exit, registry-first.

        No per-provider branch: a custom provider carries its own base URL and
        keys on its registry entry, and every other provider is described by
        its catalogue descriptor plus the credential ``provider_credential``
        already reads out of settings for discovery.

        The exit is the provider's chain when it has one -- the probes send real
        model requests, so they leave through the same proxies the provider's
        real requests do -- and otherwise exactly the static proxy this always
        returned.
        """

        registry = get_provider_registry()
        entry = registry.get(provider_id)
        if entry is not None:
            key = entry.api_keys[0] if entry.api_keys else ""
            if entry.base_url and key:
                return (
                    entry.base_url,
                    key,
                    masked_exit_for(
                        provider_id,
                        entry.proxy,
                        self.settings,
                        name=entry.display_name,
                    ),
                )
            return None
        descriptor = registry.all_descriptors().get(provider_id)
        if descriptor is None:
            return None
        base_url = descriptor.default_base_url or ""
        if descriptor.base_url_attr:
            configured = getattr(self.settings, descriptor.base_url_attr, "")
            if isinstance(configured, str) and configured.strip():
                base_url = configured.strip()
        credential = probe_fallback_credential(
            provider_id, provider_credential(descriptor, self.settings)
        )
        if not base_url or not credential:
            return None
        proxy = None
        if descriptor.proxy_attr:
            value = getattr(self.settings, descriptor.proxy_attr, None)
            proxy = value if isinstance(value, str) and value.strip() else None
        return (
            base_url,
            credential,
            masked_exit_for(
                provider_id, proxy, self.settings, name=descriptor.display_name
            ),
        )

    def learned_facts_by_model(self) -> dict[str, list[dict[str, Any]]]:
        """Every stored fact, grouped by ``provider/model`` for the page."""

        now = datetime.now(UTC)
        grouped: dict[str, list[dict[str, Any]]] = {}
        for fact in self._learned_facts.all_facts():
            row = fact.as_row()
            row["age_seconds"] = fact.age_seconds(now)
            row["ttl_seconds"] = fact.ttl_seconds
            row["stale"] = fact.is_stale(now)
            row["retired"] = fact.retired
            row["detail"] = fact.detail
            grouped.setdefault(f"{fact.provider_id}/{fact.model_id}", []).append(row)
        return grouped

    def recent_wire_surfaces(self) -> dict[str, Any]:
        """Recent wire-surface telemetry per model and provider."""

        store = store_from_settings(self.settings)
        if store is None:
            return {"by_model": {}, "by_provider": {}}
        return store.recent_wire_surfaces()

    def forget_learned_facts(
        self,
        provider_id: str,
        model_id: str = "",
        fact_kind: str = "",
        detail: str = "",
    ) -> int:
        """Forget one row, one model, one provider, or everything.

        ``detail`` (7.98.0) is honoured only beside a ``fact_kind``: one media
        request field's row among the several a kind can hold for a model.
        Empty forgets every row of the kind, as before.
        """

        if not provider_id:
            return self._learned_facts.forget_all()
        if not model_id:
            return self._learned_facts.forget_provider(provider_id)
        return self._learned_facts.forget(
            provider_id,
            model_id,
            fact_kind,
            detail if fact_kind and detail else None,
        )

    def catalogue_refresh_status(self) -> dict[str, Any]:
        """When the background sweep last ran, and when it is next due."""

        interval = resolve_refresh_interval(
            self.settings.model_discovery_refresh_seconds
        )
        snapshot = self.provider_manager.discovery_status_snapshot()
        retry_queue = self._discovery_timer.pending_retries()
        providers = snapshot["providers"]
        for provider_id, due_at in retry_queue.items():
            entry = providers.setdefault(
                provider_id,
                {
                    "state": "failed",
                    "model_count": 0,
                    "error_type": "",
                    "message": "",
                    "status_code": None,
                    "updated_at": None,
                },
            )
            entry["next_retry_at"] = due_at
        return {
            "enabled": interval > 0,
            "interval_seconds": interval,
            "configured_seconds": self.settings.model_discovery_refresh_seconds,
            "last_refreshed_at": self.provider_manager.last_catalogue_refresh_at,
            "next_refresh_at": self._discovery_timer.next_refresh_at,
            "running": self._discovery_timer.running,
            # Two different questions the readout has to keep apart: whether a
            # sweep is happening right now, and whether the catalogue on show
            # is one this process swept or one it read from disk. Without the
            # second, "last refreshed 40 min ago" reads as a sweep that never
            # happened in this process.
            "refreshing": self.provider_manager.refresh_in_flight,
            "from_stored_catalogue": self.provider_manager.catalogue_from_store,
            "providers": providers,
            "failed_providers": snapshot["failed_providers"],
            "retry_queue": retry_queue,
            "catalogues": snapshot["catalogues"],
        }

    def discovery_status(self) -> dict[str, Any]:
        """Structured model & external catalogue discovery freshness status."""

        return self.catalogue_refresh_status()

    async def sync_connected_provider(
        self,
        provider_id: str,
        *,
        connected: bool | None = None,
        rebuild: bool = True,
        refresh: bool = True,
    ) -> ProviderModelRefreshResult:
        """Rebuild and synchronize one OAuth provider after an account mutation."""

        async with self._config_lock:
            is_connected = (
                self.provider_manager.is_provider_connected(provider_id)
                if connected is None
                else connected
            )
            if rebuild:
                await self.provider_manager.replace(
                    self.settings,
                    commit=lambda: None,
                    reason=f"oauth:{provider_id}",
                    background_refresh=False,
                    rebuild_provider_ids=frozenset({provider_id}),
                )
            if not is_connected:
                return await self.provider_manager.connected_provider_changed(
                    provider_id, connected=False
                )
            if refresh:
                return await self.provider_manager.connected_provider_changed(
                    provider_id, connected=True
                )
            return ProviderModelRefreshResult()

    async def refresh_models(self) -> ProviderModelRefreshResult:
        # Deliberately not named again here: ``refresh_model_list_cache``
        # already declares "every provider's model list is being refreshed" for
        # exactly this call, and a second frame around it put the same sweep in
        # the Server responsiveness readout twice under two names.
        return await self.provider_manager.refresh_model_list_cache()

    async def marketplace_reads(
        self,
        provider_id: str,
        reads: tuple[str, ...],
        params: Mapping[str, Mapping[str, str]] | None = None,
    ) -> dict[str, Any]:
        """The marketplace page's reads for one provider (7.110.0).

        ``"snapshot"`` among ``reads`` rebuilds the market snapshot now (the
        page's Refresh; the same build the hourly sweep starts, awaited);
        every other name is a keyed read ``config/marketplace_reads.py``
        declares. Nothing is read without a key, and nothing here is on a
        request path.
        """
        answer: dict[str, Any] = {}
        if "snapshot" in reads:
            with loop_health().working("the marketplace snapshot is being rebuilt"):
                answer[
                    "snapshot_built"
                ] = await self.provider_manager.refresh_market_snapshot_now(
                    self.settings
                )
        keyed = tuple(name for name in reads if name != "snapshot")
        if keyed:
            answer.update(
                await read_marketplace(self.settings, provider_id, keyed, params)
            )
        return answer

    async def request_restart(self) -> None:
        callback = self._restart_callback
        if callback is None:
            return
        result = callback()
        if inspect.isawaitable(result):
            await result

    async def request_process_restart(self) -> None:
        """Close this process and relaunch the installed server executable.

        Distinct from :meth:`request_restart`, which rebuilds the ASGI app in
        the current interpreter for configuration changes. A package update has
        replaced code on disk, so only a new process can import it.
        """
        callback = self._process_restart_callback
        if callback is None:
            return
        result = callback()
        if inspect.isawaitable(result):
            await result

    async def stop_all(self) -> StopResult | None:
        if self._messaging_workflow is not None:
            outcome = await self._messaging_workflow.stop_all_tasks()
            return StopResult(cancelled_count=outcome.cancelled_count)
        if self._cli_manager is not None:
            await self._cli_manager.stop_all()
            return StopResult(source="cli_manager")
        return None

    def _commit_admin_update(
        self,
        prepared: PreparedAdminUpdate,
    ) -> dict[str, Any]:
        result = commit_prepared_admin_update(prepared)
        get_settings.cache_clear()
        return result

    def _restart_metadata(
        self,
        fields: tuple[str, ...],
        settings: Settings,
    ) -> dict[str, Any]:
        automatic = bool(fields and self._restart_callback is not None)
        return {
            "required": bool(fields),
            "automatic": automatic,
            "admin_url": local_admin_url(settings) if automatic else None,
            "fields": list(fields),
        }

    def _proxy_check_targets(self) -> dict[str, str]:
        """Which addresses the background checker should measure, and against what.

        Read from the store on every tick rather than captured once: a chain
        edited while the server runs takes effect at the next sweep, and an
        address removed from the last chain that named it stops being asked
        about at all.
        """

        return check_targets(self.settings, current_proxy_chains())

    def _register_cost_backfill_pricer(self) -> None:
        """Hand the request log the real pricing ladder, or nothing.

        ``core`` may not import the ladder and must not carry a second copy of
        it, so the composition root injects it -- the same shape as the
        request-log path. Nothing is registered when cost estimation is off, or
        when the models.dev catalogue is not on disk yet: the backfill records
        "nobody publishes a rate for this" permanently, and a cold cache is not
        grounds for recording it about the whole log.
        """
        if not bool(getattr(self.settings, "cost_estimation_enabled", True)):
            set_cost_backfill_pricer(None)
            return
        set_cost_backfill_pricer(
            backfill_pricer(
                litellm_enabled=bool(
                    getattr(self.settings, "cost_source_litellm_enabled", False)
                )
            )
        )

    async def _validate_configured_models_best_effort(self) -> None:
        """Probe every configured model, and never let the result stop a start.

        Since 6.59.0 this runs as a task behind readiness rather than in front
        of it, so an exception here has nowhere to propagate to: an unretrieved
        task exception would be a warning on the console at interpreter exit
        and nothing else. Everything is caught and named instead. That is not a
        widening of the contract -- the method was already "best effort", and
        the server has always continued past a failed probe -- it is what
        makes the contract true now that nobody is awaiting it.
        """

        try:
            await self.provider_manager.validate_configured_models()
        except asyncio.CancelledError:
            raise
        except ApplicationUnavailableError as exc:
            logger.warning(
                "Configured provider model validation failed during startup; "
                "server will continue and requests will fail at provider resolution "
                "when config is incomplete. {}",
                exc.message,
            )
        except Exception as exc:
            logger.warning(
                "Configured provider model validation raised during startup; "
                "the server is already serving and continues. exc_type={}",
                type(exc).__name__,
            )

    async def _start_messaging_if_configured(self) -> None:
        try:
            components = messaging_platform_factory.create_messaging_components(
                self.settings.messaging_platform,
                self._messaging_options(),
            )
            if components is not None:
                await self._start_messaging_workflow(components)
        except ImportError as exc:
            cleaned = await self._cleanup_messaging()
            if self.settings.log_api_error_tracebacks:
                logger.warning("Messaging module import error: {}", exc)
            else:
                logger.warning(
                    "Messaging module import error: exc_type={}",
                    type(exc).__name__,
                )
            if not cleaned:
                raise RuntimeError("Messaging startup cleanup incomplete") from exc
        except Exception as exc:
            cleaned = await self._cleanup_messaging()
            if self.settings.log_api_error_tracebacks:
                logger.error("Failed to start messaging platform: {}", exc)
                logger.error(traceback.format_exc())
            else:
                logger.error(
                    "Failed to start messaging platform: exc_type={}",
                    type(exc).__name__,
                )
            if not cleaned:
                raise RuntimeError("Messaging startup cleanup incomplete") from exc

    def _messaging_options(self) -> MessagingPlatformOptions:
        settings = self.settings
        return MessagingPlatformOptions(
            telegram_bot_token=settings.telegram_bot_token,
            allowed_telegram_user_id=settings.allowed_telegram_user_id,
            telegram_proxy_url=settings.telegram_proxy_url,
            discord_bot_token=settings.discord_bot_token,
            allowed_discord_channels=settings.allowed_discord_channels,
            transcriber=self._transcriber,
            messaging_rate_limit=settings.messaging_rate_limit,
            messaging_rate_window=settings.messaging_rate_window,
            log_raw_messaging_content=settings.log_raw_messaging_content,
            log_messaging_error_details=settings.log_messaging_error_details,
            log_api_error_tracebacks=settings.log_api_error_tracebacks,
        )

    async def _start_messaging_workflow(
        self,
        components: MessagingPlatformComponents,
    ) -> None:
        settings = self.settings
        self._messaging_runtime = components.runtime
        self._messaging_outbound = components.outbound
        self._messaging_platform_name = components.name
        workspace = (
            os.path.abspath(settings.allowed_dir)
            if settings.allowed_dir
            else os.getcwd()
        )
        os.makedirs(workspace, exist_ok=True)
        data_path = os.path.abspath(messaging_state_dir_path())
        os.makedirs(data_path, exist_ok=True)
        allowed_dirs = [workspace] if settings.allowed_dir else []

        self._cli_manager = cli_managed.ManagedClaudeSessionManager(
            workspace_path=workspace,
            proxy_root_url=local_proxy_root_url(settings),
            allowed_dirs=allowed_dirs,
            auth_token=settings.anthropic_auth_token,
            log_raw_cli_diagnostics=settings.log_raw_cli_diagnostics,
            log_messaging_error_details=settings.log_messaging_error_details,
        )
        session_store = messaging_session.SessionStore(
            storage_path=os.path.join(data_path, "sessions.json"),
            managed_message_cap=settings.max_message_log_entries_per_chat,
        )
        workflow = messaging_workflow_module.MessagingWorkflow(
            platform_name=components.name,
            outbound=components.outbound,
            voice_cancellation=components.voice_cancellation,
            cli_manager=self._cli_manager,
            session_store=session_store,
            debug_platform_edits=settings.debug_platform_edits,
            debug_subagent_stack=settings.debug_subagent_stack,
            log_raw_cli_diagnostics=settings.log_raw_cli_diagnostics,
            log_messaging_error_details=settings.log_messaging_error_details,
        )
        self._messaging_workflow = workflow
        workflow.restore()
        components.runtime.on_message(workflow.handle_message)
        await components.runtime.start()
        await workflow.repair_restored_statuses()
        if components.startup_notice is not None:
            await workflow.publish_startup_notice(components.startup_notice)
        logger.info("{} platform started with messaging workflow", components.name)

    def _load_learned_facts(self) -> None:
        """Read the durable store and seed the process-wide shapes from it.

        The withheld-model set is a module singleton rather than provider
        state, because a provider instance is rebuilt on every config apply
        while the backend's opinion of a model id is not; loading it is
        therefore a separate step from handing out a recovery memory.
        """

        self._learned_facts.enable_persistence()
        WITHHELD_MODEL_IDS.load(
            self._learned_facts.withheld_model_ids(CHATGPT_OAUTH_PROVIDER_ID)
        )
        WITHHELD_MODEL_IDS.sink = _withheld_sink(self._learned_facts)

    async def _report_stale_desktop_app(self) -> None:
        """Say once, in the log, when the installed desktop app is not the pin.

        Best effort in the strongest sense: it reads one JSON receipt on a
        worker thread and logs. It never downloads, never writes, and never
        raises into the startup path -- an unreadable receipt is not a reason a
        server does not start.

        The import is function-local because
        ``tests/contracts/test_desktop_shell_not_on_the_server_path.py`` pins
        that building the ASGI app has not imported the fetcher; running behind
        readiness is not building the app.
        """

        try:
            from my_claude_code.config.desktop_shell import (
                desktop_shell_update_report,
            )

            report = await asyncio.to_thread(desktop_shell_update_report)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("Desktop app pin check failed: {}", type(exc).__name__)
            return
        if not report.get("shell_update_available"):
            return
        logger.info(
            "The My Claude Code desktop app on this machine is {} and this "
            "release pins {}. It updates the next time you restart the app.",
            report.get("shell_installed_tag"),
            report.get("shell_pinned_tag"),
        )

    def _start_loop_heartbeat(self) -> None:
        """Adopt the operator's two numbers and start the beat.

        Called at the top of ``start``. The record itself is process-wide (it
        is read by the ASGI gate, which has no runtime in hand), so the numbers
        are pushed into it here rather than read from ``Settings`` per answer --
        ``core`` may not import ``config``, and a health answer may not resolve
        configuration.
        """

        interval = self._configure_loop_health(self.settings)
        heartbeat = LoopHeartbeat(interval_seconds=interval)
        heartbeat.start()
        self._loop_heartbeat = heartbeat

    def _start_stall_watchdog(self) -> None:
        """Adopt the operator's four numbers and start watching.

        The registry in ``core`` is told whether to track requests at all from
        here, for the same reason the loop-health record is: ``core`` may not
        import ``config``, and a request path may not resolve configuration.
        The registry has two readers -- this watchdog and the in-flight view --
        and it tracks requests while either is switched on. Switching both off
        empties it, so a server the operator told not to watch holds nothing.
        """

        settings = self.settings
        request_tasks.configure(
            enabled=bool(settings.request_watchdog_enabled),
            inflight=bool(getattr(settings, "request_inflight_enabled", True)),
        )
        if not settings.request_watchdog_enabled:
            return
        watchdog = StallWatchdog(
            stall_seconds=lambda: float(self.settings.request_watchdog_stall_seconds),
            interval_seconds=settings.request_watchdog_interval_seconds,
            log_max_bytes=lambda: (
                int(self.settings.request_watchdog_log_max_mb) * 1024 * 1024
            ),
            retain_files=lambda: int(self.settings.server_log_retain_files),
        )
        watchdog.start()
        self._stall_watchdog = watchdog

    async def _close_owned_resources(self) -> bool:
        heartbeat = self._loop_heartbeat
        self._loop_heartbeat = None
        if heartbeat is not None:
            await heartbeat.close()
        # Before anything that could take time: it is one cancel and one await
        # of a task that is asleep, so it always settles well inside the stop
        # deadline, and a watchdog still sweeping a registry being torn down
        # would report a shutdown as a stall.
        watchdog = self._stall_watchdog
        self._stall_watchdog = None
        if watchdog is not None:
            await watchdog.close()
        request_tasks.reset()
        # 7.111.0: the provider manager below is closing; nothing may read its
        # rows through the pricing lookup afterwards.
        set_published_row_lookup(None)
        # Cancelled before the provider manager closes, so a probe in flight is
        # abandoned rather than racing the shutdown that asked for it. Same
        # reason as the discovery timer below, and for the same task shape.
        for task in (self._validation_task, self._shell_pin_task):
            if task is not None and not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
        # Cancelled before the provider manager closes, so a sweep in flight
        # is abandoned rather than racing the shutdown that asked for it.
        await self._discovery_timer.close()
        await self._usage_timer.close()
        await self._proxy_check_timer.close()
        await self._proxy_feed_timer.close()
        await self._proxy_health_timer.close()
        await self._proxy_order_timer.close()
        SOURCE_SCHEDULE.detach()
        await self._proxy_source_timer.close()
        # The WireGuard runners (7.108.0): no more button presses reach the
        # supervisor, a start still in flight finishes, then every runner is
        # stopped -- graceful, then its exact process tree, each step bounded.
        RUNNERS.detach()
        start_task, self._runner_start_task = self._runner_start_task, None
        if start_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await start_task
        await best_effort(
            "proxy_runners.stop",
            asyncio.to_thread(self._proxy_runners.stop_all),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        remove_listener()
        await best_effort(
            "learned_facts.flush",
            self._learned_facts.close(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        await best_effort(
            "usage_cache.flush",
            asyncio.to_thread(flush_usage_cache),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        # 8.19.0: the Google thought-signature cache's own final write, beside
        # the learned facts' and for the same reason -- a signature captured
        # in the last few seconds before shutdown must not be lost to a
        # debounce that never fired. Never raises into the shutdown path.
        await best_effort(
            "google_signatures.flush",
            GOOGLE_THOUGHT_SIGNATURES.close(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        # Before the flush, so a row whose finalize was still running reaches
        # the store; bounded on its own, never queued behind a dashboard scan.
        await best_effort(
            "finalize_pool.close",
            close_finalize_pool(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        # The token pool's own retirement, beside the finalize pool's. A count
        # holds nothing that must survive, so this cancels what is queued and
        # leaves a running one to finish on its own.
        await best_effort(
            "token_pool.close",
            close_token_pool(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        # Every free-text search stopped where it is (an interrupt, a
        # millisecond), before the log it reads is closed.
        await best_effort(
            "search_pool.close",
            close_search_pool(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        await best_effort(
            "request_log.flush",
            _flush_request_log(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        if self._remote_hub is not None:
            await best_effort(
                "remote_hub.close",
                self._remote_hub.close(),
                log_verbose_errors=self.settings.log_api_error_tracebacks,
            )
        if not await self._cleanup_messaging():
            return False
        if not await self._cleanup_transcriber():
            return False
        if self._provider_manager_closed:
            return True
        verbose = self.settings.log_api_error_tracebacks
        await best_effort(
            "media_registry.close",
            MEDIA_REGISTRY.close(),
            log_verbose_errors=verbose,
        )
        self._provider_manager_closed = await best_effort(
            "provider_manager.close",
            self.provider_manager.close(),
            log_verbose_errors=verbose,
        )
        return self._provider_manager_closed

    async def _cleanup_messaging(self) -> bool:
        verbose = self.settings.log_api_error_tracebacks
        workflow = self._messaging_workflow
        runtime = self._messaging_runtime
        cli_manager = self._cli_manager

        if runtime is not None:
            quiesced = await best_effort(
                "messaging_runtime.quiesce",
                runtime.quiesce(),
                log_verbose_errors=verbose,
            )
            if not quiesced:
                # Delivery must remain available until ingress is known stopped.
                # Retaining the graph lets the next close retry this exact gate.
                return False

        if workflow is not None:
            closed = await best_effort(
                "messaging_workflow.close",
                workflow.close(),
                log_verbose_errors=verbose,
            )
            if not closed:
                # Active workflow tasks may still need delivery, transcription,
                # CLI sessions, and providers while a later close retries drain.
                return False
            if self._messaging_workflow is workflow:
                self._messaging_workflow = None
            if self._cli_manager is cli_manager:
                self._cli_manager = None
        elif cli_manager is not None:
            drained = await best_effort(
                "cli_manager.stop_all",
                cli_manager.stop_all(),
                log_verbose_errors=verbose,
            )
            if not drained:
                return False
            if self._cli_manager is cli_manager:
                self._cli_manager = None

        if runtime is not None:
            closed = await best_effort(
                "messaging_runtime.close",
                runtime.close(),
                log_verbose_errors=verbose,
            )
            if not closed:
                return False
            if self._messaging_runtime is runtime:
                self._messaging_runtime = None
                self._messaging_outbound = None
                self._messaging_platform_name = ""
        return True

    async def _cleanup_transcriber(self) -> bool:
        transcriber = self._transcriber
        if transcriber is None:
            return True
        closed = await best_effort(
            "transcriber.close",
            transcriber.close(),
            log_verbose_errors=self.settings.log_api_error_tracebacks,
        )
        if closed and self._transcriber is transcriber:
            self._transcriber = None
        return closed
