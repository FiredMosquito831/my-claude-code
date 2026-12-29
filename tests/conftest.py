import asyncio
import contextlib
import logging
import os
import threading
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from loguru import logger as loguru_logger

from my_claude_code.config import logging_config
from my_claude_code.config.logging_config import InterceptHandler
from my_claude_code.config.settings import Settings
from tests.providers.support import passthrough_rate_limiter

# Any test whose subject is the Windows autostart registration takes the
# ``fake_winreg`` fixture. It lives in one place rather than beside its tests so
# that both files driving ``set_start_at_login`` share the same fake;
# ``tests/cli/test_desktop_rtk.py`` not having one is what deleted the
# developer's real ``Run`` value, twice.
from tests.support.fake_winreg import fake_winreg  # noqa: F401  (shared fixture)

# The hermeticity guard. Importing its fixtures and hook implementations here is
# what installs them for the whole suite: ``isolate_the_machine`` gives every
# test its own HOME/APPDATA, ``isolate_the_network`` fails a test that resolved
# or connected to a host that is not this machine (the network gate; the
# 2026-10-21 audit found opencode.ai x49 and integrate.api.nvidia.com x25),
# ``hermetic_marker_gates`` projects the opt-in
# markers into the process-wide interceptors, ``pytest_configure`` installs
# those interceptors, ``pytest_runtest_setup`` opens the opt-in gates before any
# fixture of any scope is built, and ``pytest_runtest_teardown`` fails a test
# that resolved the developer's real config directory. ``isolate_the_machine`` is bound before
# any fixture defined below, on purpose: autouse fixtures run in collection
# order and every one of those resolves a path that must already be redirected.
# See ``tests/support/hermetic.py`` and ``tests/README.md``.
from tests.support.hermetic import (  # noqa: F401  (re-exported fixtures/hooks)
    hermetic_marker_gates,
    isolate_the_machine,
    isolate_the_network,
    pytest_configure,
    pytest_runtest_setup,
    pytest_runtest_teardown,
)
from tests.support.hermetic import under_real_config_dir as _under_real_home
from tests.support.install_jobs import join_leftover_install_jobs

# Set mock environment BEFORE any imports that use Settings
os.environ.setdefault("NVIDIA_NIM_API_KEY", "test_key")
os.environ.setdefault("MODEL", "nvidia_nim/test-model")
os.environ["PTB_TIMEDELTA"] = "1"
# Ensure tests don't pick up a server API key from the repo .env
# (tests expect endpoints to be unauthenticated by default)
os.environ["ANTHROPIC_AUTH_TOKEN"] = ""

Settings.model_config = {**Settings.model_config, "env_file": None}


@pytest.fixture(autouse=True)
def _isolate_from_dotenv(monkeypatch):
    """Prevent Pydantic BaseSettings from reading the .env file during tests."""
    monkeypatch.setattr(
        Settings, "model_config", {**Settings.model_config, "env_file": None}
    )


@pytest.fixture(autouse=True)
def _reset_stop_deadline():
    """No test may inherit another test's "the server is stopping" state.

    The stop deadline is process-wide on purpose -- the supervisor sets it once
    and the ASGI gate, the provider drain and the response cleanup all read the
    same clock -- so a test that requests a stop would otherwise make every
    later test in the same worker refuse its own provider leases.
    """
    from my_claude_code.core.stop_deadline import stop_deadline

    stop_deadline().clear()
    yield
    stop_deadline().clear()


@pytest.fixture(autouse=True)
def _reset_affinity_policy_cache():
    """8.89.0: the shared cache-affinity policy table is process-wide on purpose.

    It is read on the request path and re-parsed only when the file's own stat
    changes (like ``model_overrides.json``), so a test that saved a policy
    would otherwise leave the parsed table for the next test that happens to
    point at the same path.
    """
    from my_claude_code.config.affinity_policy import reset_affinity_policy_cache

    reset_affinity_policy_cache()
    yield
    reset_affinity_policy_cache()


@pytest.fixture(autouse=True)
def _reset_request_affinity_policy_state():
    """R7b: the per-task preflight/scope affinity slots must not outlive a test."""
    from my_claude_code.providers.openai_chat.cache_affinity import (
        reset_request_affinity_policy_state,
    )

    reset_request_affinity_policy_state()
    yield
    reset_request_affinity_policy_state()


@pytest.fixture(autouse=True)
def _reset_google_thought_signatures():
    """8.19.0: the Google signature cache is process-wide, on purpose.

    One store serves every provider instance, the way ``learned_facts.json``
    does, so a signature captured by one test would otherwise be replayed by
    the next one -- which is exactly what happened in CI: a later Gemini test
    expecting the skip-validator sentinel received the signature an earlier
    test had cached. The store is memory-only between tests (``reset`` also
    drops the path, so nothing writes to the developer's home), and a test that
    wants persistence calls ``enable_persistence`` itself.
    """
    from my_claude_code.providers.google_openai.signature_cache import (
        GOOGLE_THOUGHT_SIGNATURES,
    )

    GOOGLE_THOUGHT_SIGNATURES.reset()
    yield
    GOOGLE_THOUGHT_SIGNATURES.reset()


@pytest.fixture(autouse=True)
def _reset_seen_settings_files():
    """7.69.7: the settings-save reader remembers which files held settings.

    A file it has seen holding settings that is suddenly missing or empty is
    retried and refused rather than read as a fresh install, so no test may
    inherit another test's memory of a path.
    """
    from my_claude_code.config.admin.env_io import forget_seen_settings_files

    forget_seen_settings_files()
    yield
    forget_seen_settings_files()


@pytest.fixture(autouse=True)
def _reset_search_dedup_cache():
    """8.75.0: the short-TTL search dedup cache is process-wide.

    Reset between tests so one test's ddgs/legacy response is never served to an
    unrelated test that reuses the same sample query.
    """
    from my_claude_code.core.websearch.cache import reset_search_dedup_cache

    reset_search_dedup_cache()
    yield
    reset_search_dedup_cache()


@pytest.fixture(autouse=True)
def _reset_websearch_telemetry_context():
    """Ensure websearch telemetry ContextVars never leak across tests."""
    from my_claude_code.websearch.errors import reset_last_http_status
    from my_claude_code.websearch.registry import reset_telemetry_contextvars

    reset_telemetry_contextvars()
    reset_last_http_status()
    yield
    reset_telemetry_contextvars()
    reset_last_http_status()


@pytest.fixture(autouse=True)
def _reset_listener_state():
    """7.69.2: two process-wide facts about the listening socket.

    The composition root replaces ``IocpProactor.accept`` on Windows, class-wide,
    and the listener guard publishes whether the socket is open for the session
    row. No test may inherit either: a test of CPython's own accept loop must
    see CPython's, and a session row must not report another test's listener.
    """
    from my_claude_code.core.request_log import set_server_listening
    from my_claude_code.runtime.windows_accept import uninstall_keep_accepting

    uninstall_keep_accepting()
    set_server_listening(None)
    yield
    uninstall_keep_accepting()
    set_server_listening(None)


@pytest.fixture(autouse=True)
def _reset_old_server_cleanup_world():
    """7.72.0: a server's own start stops old servers of its port and folder.

    That start-time cleanup reads the machine through one process-wide seam
    (``cli.rescue.set_cleanup_world_factory``). No test may reach the real
    process table, socket table or stop path through it: every test gets an
    inert machine -- nothing listed, nothing alive -- whose stop raises a
    ``HermeticityViolation``; a test of the cleanup supplies its own machine.
    """
    from my_claude_code.cli import rescue
    from tests.support.token_host_block import HermeticityViolation

    def refuse(chain: Any) -> bool:
        raise HermeticityViolation(
            f"a test reached the real old-server stop path for {chain!r}"
        )

    def inert(_request_log_path: Path) -> rescue.CleanupWorld:
        return rescue.CleanupWorld(
            listening=lambda: frozenset(),
            processes=lambda: [],
            sessions=lambda: [],
            alive=lambda _pid: False,
            stop_chain=refuse,
            info=lambda _message: None,
            warning=lambda _message: None,
            console=lambda _message: None,
            stopping=lambda: False,
        )

    rescue.set_cleanup_world_factory(inert)
    yield
    rescue.set_cleanup_world_factory(None)


@pytest.fixture(autouse=True)
def _isolate_oauth_ownership_state():
    """7.69.1: the shared-credential module keeps two process-wide flags.

    The one-time migration is switched OFF by default -- a test that is about
    the migration turns it back on with ``reset_migration_flag()`` -- and the
    once-per-token decision cache starts empty, so no test inherits another's
    "already said that".
    """
    from my_claude_code.providers.anthropic_oauth import shared as oauth_shared

    oauth_shared._MIGRATION_DONE = True
    oauth_shared.reset_once_cache()
    yield
    oauth_shared._MIGRATION_DONE = True
    oauth_shared.reset_once_cache()


@pytest.fixture(autouse=True)
def _reset_request_task_registry():
    """No test may inherit another test's in-flight requests.

    The registry the stuck-request watchdog reads is process-wide for the same
    reason the stop deadline is: one dictionary is read by a background task,
    by an admin route and by whichever task is serving a request, and none of
    them has a runtime in hand. A capture built and never finalized -- which a
    great many unit tests do deliberately -- would otherwise be counted as
    in-flight by every later test in the same worker.
    """

    from my_claude_code.core import request_tasks

    request_tasks.reset()
    yield
    request_tasks.reset()


@pytest.fixture(autouse=True)
def _reset_rejected_client_tracker():
    """No test may inherit another test's rejected-401-client memory.

    ``RejectedClientTracker`` is process-wide for the same reason
    ``core.request_tasks`` is above: a test that rejects a client with a bad
    proxy token must not have that client already "seen" because an earlier
    test in the same worker rejected one that happens to hash the same way,
    and must not leave its own clients behind for the next test either.
    """

    from my_claude_code.api.rejected_client_log import rejected_client_tracker

    rejected_client_tracker().reset()
    yield
    rejected_client_tracker().reset()


@pytest.fixture(autouse=True)
def _reset_rejected_request_tracker():
    """No test may inherit another test's refused-body client memory.

    ``RejectedRequestTracker`` (RESUMED-SESSION-422) is process-wide like the
    401 tracker above: a test whose refusal must log a WARNING must not find
    its client already "seen" because an earlier test in the same worker sent
    a bad body from the same test client.
    """

    from my_claude_code.api.rejected_request_log import rejected_request_tracker

    rejected_request_tracker().reset()
    yield
    rejected_request_tracker().reset()


@pytest.fixture(autouse=True)
def _reset_agent_install_jobs():
    """7.102.0: the Install button's runner keeps one job and two caches.

    One install at a time is process-wide on purpose, so a test that starts a
    job must not leave it "running" for the next one, and a cached
    ``--version`` or Node.js reading from one test's fake PATH must not answer
    for another's.
    """

    from my_claude_code.application import agent_installer

    agent_installer.reset_for_tests()
    yield
    # A job a test started and did not wait for must not finish in the next
    # test: its ``_finish`` resolves the config directory, and between two
    # tests HOME is the real one (three Windows suite runs leaked that way).
    # This runs before ``isolate_the_machine`` puts HOME back.
    still_running = join_leftover_install_jobs()
    agent_installer.reset_for_tests()
    assert not still_running, (
        f"install job thread(s) still running after the test: {still_running}"
    )


@pytest.fixture(autouse=True)
def _isolate_opencode_client_version():
    """No test may inherit another test's reading of the machine.

    The OpenCode version behind the outbound user-agent is cached process-wide
    for an hour, because it is read off disk and does not change between two
    requests. A test that pins it would otherwise pin it for whatever ran next.
    """
    from my_claude_code.providers.openai_chat import opencode_identity

    opencode_identity.reset_version_cache()
    yield
    opencode_identity.reset_version_cache()


@pytest.fixture(autouse=True)
def _isolate_mistral_vibe_client_version():
    """No test may inherit another test's reading of the Vibe release.

    The release behind the opt-in Vibe claim is cached process-wide for a day
    and the refresh runs on a background thread. A test that pins it, or that
    starts a refresh, must not hand either to whatever runs next -- the
    generation bump in ``reset_vibe_identity_state`` also makes a read still in
    flight unable to write its answer into the next test.
    """
    from my_claude_code.providers.openai_chat import vibe_identity

    vibe_identity.reset_vibe_identity_state()
    yield
    vibe_identity.reset_vibe_identity_state()


@pytest.fixture(autouse=True)
def _isolate_codex_catalogue_state(monkeypatch):
    """No test may inherit another test's Codex live cache, binary memo, or CODEX_HOME."""
    from my_claude_code.providers.chatgpt_oauth import codex_catalogue

    monkeypatch.delenv("CODEX_HOME", raising=False)
    codex_catalogue.clear_codex_catalogue_cache()
    codex_catalogue.clear_codex_models_live_cache()
    yield
    codex_catalogue.clear_codex_catalogue_cache()
    codex_catalogue.clear_codex_models_live_cache()


@pytest.fixture(autouse=True)
def _isolate_learned_facts():
    """No test may inherit another test's learned facts.

    The store is a process-wide singleton on purpose -- a provider instance is
    rebuilt on every config apply while what the host said about itself is not
    -- and it hands the *same* memory to every provider built with the same
    catalogue id. That is exactly the behaviour the feature wants and exactly
    the behaviour that makes two tests constructing "the same" provider share
    a table of refusals.
    """
    from my_claude_code.providers.chatgpt_oauth.provider import WITHHELD_MODEL_IDS
    from my_claude_code.providers.recovery import store as learned_store

    learned_store.reset_learned_fact_store()
    WITHHELD_MODEL_IDS.clear()
    WITHHELD_MODEL_IDS.sink = None
    yield
    learned_store.reset_learned_fact_store()
    WITHHELD_MODEL_IDS.clear()
    WITHHELD_MODEL_IDS.sink = None


@pytest.fixture(autouse=True)
def _reset_declared_endpoints_snapshot():
    """No test may inherit another test's cached ``declared.endpoints`` snapshot."""
    from my_claude_code.providers.model_listing import (
        reset_declared_endpoints_snapshot,
    )

    reset_declared_endpoints_snapshot()
    yield
    reset_declared_endpoints_snapshot()


@pytest.fixture(autouse=True)
def _reset_client_family():
    """No test may inherit the inbound client family another test installed.

    7.114.0's surface ladder reads a per-request slot
    (``core.client_family``); the executor sets and resets it around a stream,
    but a test that leaves a stream half-consumed can leave the slot set for
    the rest of its worker's context, which would make a later resolution
    order itself for the wrong client.
    """
    from my_claude_code.core.client_family import reset_client_family

    reset_client_family()
    yield
    reset_client_family()


@pytest.fixture(autouse=True)
def _no_first_start_side_effects(monkeypatch):
    """``serve()`` initialises the config home; no unit test may really do it.

    Since 6.65.0 the first thing ``cli.commands.serve`` does is create the
    config directory, move a legacy ``~/.fcc`` into place and write a
    ``.env``. Every ``serve()`` unit test would therefore migrate its
    hermetic home -- and the liveness probe inside the migration knocks on
    the port the ``Settings`` default names, which on a developer machine
    is their own running server. ``tests/cli/test_first_start.py`` exercises
    the real function directly, against a home of its own.
    """

    from my_claude_code.cli import commands

    monkeypatch.setattr(commands, "ensure_config_home_or_exit", lambda: "")


@pytest.fixture(autouse=True)
def _isolate_server_log(monkeypatch, tmp_path):
    """Keep ``logs/server.log`` out of any config directory a test resolves.

    Since 6.65.0 the 6.30.0 refusal appends itself to the server log before
    the composition root exists, so a unit test of the startup guard writes
    a file where previously it wrote none. ``LOG_FILE`` is the same override
    the composition root already honours, and pointing it at ``tmp_path``
    keeps every such write inside the test that made it.
    """

    monkeypatch.setenv("LOG_FILE", str(tmp_path / "server.log"))


@pytest.fixture(scope="session", autouse=True)
def _real_request_log_close():
    """For the whole run, a request log ``close()`` returns once its writer has ended.

    Every ``close()`` -- a test's own, ``reset_request_log_stores()``'s, the
    app's at shutdown, a module-scoped fixture's -- would otherwise return
    after its bound with rows still queued, and the read that follows finds
    none (W-TESTS-2, 2026-10-31; tests/support/request_log_writes.py). Yields
    the real ``close()`` for the tests whose subject is its own bound.
    """
    from my_claude_code.core.request_log import RequestLogStore
    from tests.support.request_log_writes import close_then_join

    real_close = RequestLogStore.close
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(RequestLogStore, "close", close_then_join(real_close))
        yield real_close


@pytest.fixture(autouse=True)
def _isolate_request_log(monkeypatch, tmp_path, request, _real_request_log_close):
    """Keep request-log writes out of the real ~/.fcc directory during tests."""
    from my_claude_code.core import request_log
    from tests.support.request_log_writes import CLOSE_BOUND_MARKER

    request_log.set_request_log_path(tmp_path / "requests.db")
    if request.node.get_closest_marker(CLOSE_BOUND_MARKER) is not None:
        monkeypatch.setattr(
            request_log.RequestLogStore, "close", _real_request_log_close
        )
    # The historical cost backfill runs only when a pricer is registered, and
    # the registration is process-wide. A test that registers one must not
    # leave the next test's store quietly rewriting its rows -- the house rule
    # for a singleton is that a test never inherits another test's copy of it.
    request_log.set_cost_backfill_pricer(None)
    # 7.111.0: the provider-row lookup a 1-hour write price may read is
    # process-wide too, registered by the composition root.
    from my_claude_code.api import request_pricing

    request_pricing.set_published_row_lookup(None)
    yield
    request_log.set_request_log_path(None)
    request_log.set_cost_backfill_pricer(None)
    request_pricing.set_published_row_lookup(None)
    request_log.reset_request_log_stores()


@pytest.fixture(autouse=True)
def _reset_derived_refresh_state():
    """Forget any in-flight derived-payload refresh between tests.

    ``application.derived_payloads`` keeps one process-wide set of the entries
    currently being recomputed, so that a page polling three times does not
    start three twelve-second recomputations of the same answer. It is a
    singleton, and the house rule for a singleton is that a test never inherits
    another test's copy of it. The minute-long in-memory Analytics answers
    (7.69.4) are the same kind of singleton and are forgotten the same way.
    """
    from my_claude_code.application import derived_payloads

    with derived_payloads._refresh_lock:
        derived_payloads._refreshing.clear()
    derived_payloads.recent_analytics().clear()
    yield
    with derived_payloads._refresh_lock:
        derived_payloads._refreshing.clear()
    derived_payloads.recent_analytics().clear()


@pytest.fixture(autouse=True)
def _reset_search_jobs():
    """Stop and forget every free-text search between tests (7.91.1).

    ``application.search_jobs`` keeps one process-wide registry of searches and
    the rows each matched; a test never inherits another test's searches, and
    a pass a test left running is interrupted rather than left on the pool.
    """
    from my_claude_code.application.search_jobs import search_jobs

    search_jobs().stop_all()
    yield
    search_jobs().stop_all()


@pytest.fixture
def no_prompt_chunk_store(monkeypatch):
    """The history conversion's prompt chunk part (7.93.0) does nothing here.

    For tests of the conversion's earlier parts and of the search index's
    build: they read ``body_blobs`` payloads as zstd frames, or count what
    only "Build search index" indexes, and the chunk part would change both.
    The part closes at once, as it does on a log without a search index;
    ``tests/core/test_request_log_prompt_chunks.py`` covers it.
    """
    from my_claude_code.core.request_log import RequestLogStore

    def skip(self, conn, *, tail=False):
        if tail:
            return False
        return self._skip_chunks_phase(conn, "off in this test")

    monkeypatch.setattr(RequestLogStore, "_convert_chunks_step", skip)


@pytest.fixture(autouse=True)
def _reset_search_index_coverage():
    """Forget the search index's cached coverage counts between tests (7.92.0).

    ``api.admin_routes`` keeps one count per log store for half a minute; a
    test must never read a count another test's store left behind.
    """
    from my_claude_code.api import admin_routes

    admin_routes._search_coverage.clear()
    yield
    admin_routes._search_coverage.clear()


@pytest.fixture(autouse=True)
def _isolate_websearch_analytics(monkeypatch, tmp_path):
    """Keep the web-search analytics database out of the real config directory.

    ``WebSearchAnalytics`` defaults to ``<config dir>/logs/websearch.db`` and
    creates that directory on construction. The request log has been isolated
    since forever; this store never was, so on a machine with no redirected
    HOME the suite wrote a real ``websearch.db`` into the developer's config
    directory -- and on a machine with neither config directory it *created*
    one, which then wins resolution over the legacy home for good.
    """
    from my_claude_code.websearch import analytics

    real_default = analytics.default_websearch_db_path

    def redirect_only_if_it_would_hit_the_real_home() -> Path:
        # Evaluated lazily, so a test that patches ``Path.home`` itself (and
        # then asserts on ``default_websearch_db_path()``) still sees its own
        # answer; only an unredirected resolution is diverted.
        path = real_default()
        return tmp_path / "websearch.db" if _under_real_home(path) else path

    monkeypatch.setattr(
        analytics,
        "default_websearch_db_path",
        redirect_only_if_it_would_hit_the_real_home,
    )
    analytics.reset_analytics_state()
    yield
    analytics.reset_analytics_state()


@pytest.fixture(autouse=True)
def _isolate_messaging_state_dir(monkeypatch, tmp_path):
    """Keep ``<config dir>/agent_workspace`` out of the real config directory.

    ``ApplicationRuntime._start_messaging_workflow`` calls ``os.makedirs`` on
    it, so a test that composes the runtime created a real directory tree --
    including, on a machine with no config directory yet, the ``~/.mcc`` that
    then outranks a legacy ``~/.fcc`` for good. Redirected lazily so a test that
    points the config dir somewhere itself still gets its own answer.
    """
    from my_claude_code.runtime import application

    real_default = application.messaging_state_dir_path

    def redirect_only_if_it_would_hit_the_real_home() -> Path:
        path = real_default()
        return tmp_path / "agent_workspace" if _under_real_home(path) else path

    monkeypatch.setattr(
        application,
        "messaging_state_dir_path",
        redirect_only_if_it_would_hit_the_real_home,
    )
    yield


@pytest.fixture(autouse=True)
def _isolate_harness_tiers(monkeypatch, tmp_path):
    """No test may read the developer's own per-agent tier overrides.

    The file is read on the request path, so a real one on the machine running
    the suite would silently move which model a tier resolves to and make a
    routing test pass or fail for a reason that is not in the repository.
    """
    from my_claude_code.config import harness_tiers

    monkeypatch.setattr(
        harness_tiers, "harness_tiers_path", lambda: tmp_path / "harness_tiers.json"
    )
    harness_tiers.reset_harness_tiers_cache()
    yield
    harness_tiers.reset_harness_tiers_cache()


@pytest.fixture(autouse=True)
def _reset_catalogue_snapshot():
    """No test may serve another test's resolved catalogue (8.21.0).

    The resolved-catalogue snapshot is process state on purpose -- one process
    resolves one catalogue -- but a test session builds many runtimes, and two
    of them can agree on every key component. Cleared either side of every
    test, so a tuple one test's fixture produced can never answer another
    test's ``/v1/models``. The API layer's memo of the wire shape derived from
    one snapshot goes with it.
    """
    from my_claude_code.api import model_catalog
    from my_claude_code.application import catalogue_snapshot

    catalogue_snapshot.reset_catalogue_snapshot()
    model_catalog.reset_model_metadata_index()
    yield
    catalogue_snapshot.reset_catalogue_snapshot()
    model_catalog.reset_model_metadata_index()


@pytest.fixture(autouse=True)
def _reset_proxy_chain_not_routing():
    """No test may inherit another's "Saved -- not routing yet" (7.78.8).

    The Proxying page remembers, per provider, a chain save whose provider
    rebuild failed, until a rebuild of that provider succeeds. It is process
    state on purpose -- the card must keep saying it across page loads -- so a
    test that makes a rebuild fail would otherwise leave every later test's
    card saying it too.
    """
    from my_claude_code.api import admin_proxy_routes

    admin_proxy_routes._NOT_ROUTING.clear()
    yield
    admin_proxy_routes._NOT_ROUTING.clear()


@pytest.fixture(autouse=True)
def _isolate_desktop_shell(monkeypatch, tmp_path):
    """No test may download the desktop shell, or install one at the developer.

    ``ShellWindow.create()`` is the first link of the ``auto`` window chain and
    it *fetches* -- a real 1.5 MB archive, from the real GitHub release, on the
    first call. Any test that builds a window with no preference would therefore
    reach the network, take a second to do it, and fail on an offline CI runner.
    Both halves are closed here: the install directory is redirected under
    ``tmp_path``, and the shell is switched off, so the chain behaves as it did
    before 6.44.0 unless a test deliberately turns it on.
    """
    from my_claude_code.config import desktop_shell

    monkeypatch.setenv(
        desktop_shell.DESKTOP_SHELL_DIR_ENV, str(tmp_path / "desktop-shell-bin")
    )
    monkeypatch.setenv(desktop_shell.DESKTOP_SHELL_ENABLED_ENV, "off")


@pytest.fixture(autouse=True)
def _isolate_client_fingerprint():
    """The mirrored client fingerprint must not survive from one test to the next.

    ``install_fingerprint`` writes a ContextVar that the Anthropic subscription
    provider reads to reproduce the caller's own headers upstream. Anything that
    builds a request capture sets it as a side effect, and under xdist the next
    test on that worker inherits it -- which is how a fixture user-agent from an
    unrelated capture test made ``test_oauth_headers_are_the_claude_code_set``
    fail on a particular shard order and pass on every other. The leak was always
    there; it only became reachable when a second suite started capturing. Clear
    it around every test rather than asking each new one to remember.
    """
    from my_claude_code.core.client_fingerprint import install_fingerprint

    install_fingerprint(None)
    yield
    install_fingerprint(None)


@pytest.fixture(autouse=True)
def _reset_ephemeral_sensitive_values():
    """8.91.0: a forwarded incoming session id must not redact the next test.

    ``core.diagnostics`` holds the literal values registered for redaction in
    the current request context (the raw client id the opt-in incoming policy
    forwards). Registered only while an incoming policy resolves one, but a
    test on the same context would otherwise inherit it and have its wire text
    redacted.
    """
    from my_claude_code.core.diagnostics import reset_sensitive_values

    reset_sensitive_values()
    yield
    reset_sensitive_values()


@pytest.fixture(autouse=True)
def _isolate_chatgpt_turn_state_cache():
    """Cached ``x-codex-turn-state`` values must not leak between tests."""
    from my_claude_code.providers.chatgpt_oauth.affinity import (
        clear_chatgpt_turn_state_cache,
    )

    clear_chatgpt_turn_state_cache()
    yield
    clear_chatgpt_turn_state_cache()


@pytest.fixture(autouse=True)
def _isolate_route_health():
    """Benches must not survive from one test into the next.

    The registry is deliberately shared across requests -- three consecutive
    failures cannot be observed by three registries that each start empty --
    which makes it process state, and process state leaks between tests.
    """
    from my_claude_code.application import execution

    execution.reset_route_health_registries()
    yield
    execution.reset_route_health_registries()


@pytest.fixture(autouse=True)
def _isolate_search_chain_books():
    """The web search chain keeps its own key books and benches (7.112.0)."""
    from my_claude_code.api.web_tools import search_books

    search_books.reset_search_books()
    yield
    search_books.reset_search_books()


@pytest.fixture(autouse=True)
def _isolate_legacy_search_pacing():
    """The keyless DuckDuckGo hop remembers its last request's start (7.119.0)."""
    from my_claude_code.api.web_tools import duckduckgo_lite

    duckduckgo_lite.reset_pacing()
    yield
    duckduckgo_lite.reset_pacing()


@pytest.fixture(autouse=True)
def _isolate_media_books():
    """Media keeps its own route, key and proxy books (7.60.0); reset them too."""
    from my_claude_code.application.media import executor as media_executor
    from my_claude_code.providers.media import proxy_pool, registry

    media_executor.reset_media_route_health_registries()
    proxy_pool.reset_media_proxy_books()
    registry.MEDIA_REGISTRY.forget()
    yield
    media_executor.reset_media_route_health_registries()
    proxy_pool.reset_media_proxy_books()
    registry.MEDIA_REGISTRY.forget()


@pytest.fixture(autouse=True)
def _isolate_marketplace(monkeypatch):
    """7.109.0: the marketplace profile store, the parsed market snapshot and
    the snapshot's network reads.

    The store and the snapshot are read through stat-keyed process caches, so
    no test may inherit another's parse; and the snapshot refresher reaches a
    provider host, so no test reaches it unless it supplies its own fetch.
    """
    from my_claude_code.application.marketplace import reset_market_snapshot_cache
    from my_claude_code.config.marketplace_profiles import (
        reset_marketplace_profiles_cache,
    )
    from my_claude_code.providers.runtime import marketplace_market
    from tests.support.token_host_block import HermeticityViolation

    async def refuse(url: str, **_kwargs: Any) -> Any:
        raise HermeticityViolation(f"a test reached the market snapshot fetch: {url}")

    monkeypatch.setattr(marketplace_market, "fetch_marketplace_source", refuse)
    reset_marketplace_profiles_cache()
    reset_market_snapshot_cache()
    yield
    reset_marketplace_profiles_cache()
    reset_market_snapshot_cache()


@pytest.fixture(autouse=True)
def _isolate_marketplace_page(monkeypatch):
    """7.110.0: the InferHub page's keyed reads and its process memory.

    The account reads reach a provider host, so no test reaches them unless
    it supplies its own fetch; what the page last read and the last snapshot
    it saw are process-wide, so no test inherits another's.
    """
    from my_claude_code.api.marketplace_page import (
        reset_account_memory,
        reset_market_memory,
    )
    from my_claude_code.providers.runtime import marketplace_account
    from tests.support.token_host_block import HermeticityViolation

    async def refuse(url: str, **_kwargs: Any) -> Any:
        raise HermeticityViolation(f"a test reached the marketplace page read: {url}")

    monkeypatch.setattr(marketplace_account, "fetch_marketplace_json", refuse)
    reset_account_memory()
    reset_market_memory()
    yield
    reset_account_memory()
    reset_market_memory()


@pytest.fixture(autouse=True)
def _isolate_exit_memory():
    """What a ticked chain remembers about its exits (7.81.0) is process-wide.

    On purpose -- it has to outlive a provider rebuild -- which makes it process
    state, and a spent exit one test remembered would be skipped in the next.
    """
    from my_claude_code.core.proxy_exit_memory import EXIT_MEMORY, MEDIA_EXIT_MEMORY

    EXIT_MEMORY.clear()
    MEDIA_EXIT_MEMORY.clear()
    yield
    EXIT_MEMORY.clear()
    MEDIA_EXIT_MEMORY.clear()


@pytest.fixture(autouse=True)
def _reset_config_dir_cache():
    """Forget the cached config-directory decision before each test.

    ``config_dir_resolution()`` caches the resolved directory for the life of
    the process; tests that redirect ``HOME``/``USERPROFILE`` to a ``tmp_path``
    would otherwise keep using a directory resolved by an earlier test.
    """
    from my_claude_code.config import paths

    paths.reset_config_dir_cache()
    yield
    paths.reset_config_dir_cache()


@pytest.fixture(autouse=True)
def _reset_image_geometry_cache():
    """Forget memoised image dimensions between tests.

    ``core.image_geometry`` memoises width/height per image for the life of the
    process, because Claude Code re-sends the same screenshot on every turn of
    a conversation and re-parsing its header every time is pure cost. That memo
    is a process-wide singleton, so a test that asserts on the hit/miss
    counters -- or one that reuses a fixture image another test already
    measured -- would otherwise read the previous test's state.
    """
    from my_claude_code.core import image_geometry

    image_geometry.reset_image_geometry_cache()
    yield
    image_geometry.reset_image_geometry_cache()


@pytest.fixture(autouse=True)
def _reset_image_downscale_cache():
    """Forget memoised image shrinks, and their byte bound, between tests.

    ``core.anthropic.image_downscale`` keeps each finished shrink for the life
    of the process, so the second rung of a fallback chain -- and the next turn
    of a conversation -- reuses the first one's bytes instead of resizing the
    same screenshot again. That memo and the bound it has learned are a
    process-wide singleton: a test asserting on its counters, or on how much
    work a chain did, would otherwise read an earlier test's entries.
    """
    from my_claude_code.core.anthropic import image_downscale

    image_downscale.reset_image_downscale_cache()
    yield
    image_downscale.reset_image_downscale_cache()


@pytest.fixture(autouse=True)
def _reset_process_settings_cache():
    """Forget the process-wide ``Settings`` between tests.

    ``get_settings()`` is memoized for the life of the process and cleared
    when a configuration is applied. Since 6.62.0 the web-tools path reads it
    instead of building a fresh ``Settings`` per request, so a test that sets
    an environment variable and then drives a web search would otherwise be
    answered from whatever the previous test's environment produced.
    """
    from my_claude_code.config.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _reset_models_dev_payload_cache():
    """Forget the parsed models.dev payload between tests.

    Since 6.62.0 the 4.9 MB cache file is parsed once per on-disk generation
    and every index shape is built from that one parse. The memo is keyed by
    ``(path, mtime_ns, size)``, but two tests can write different payloads to
    the same ``tmp_path`` within one filesystem timestamp tick, so the memo is
    dropped between tests rather than trusted to notice.
    """
    from my_claude_code.providers.runtime import models_dev

    models_dev.reset_models_dev_payload_cache()
    yield
    models_dev.reset_models_dev_payload_cache()


@pytest.fixture(autouse=True)
def _reset_normalize_candidates_cache():
    """Forget memoised model-id match keys between tests.

    ``core.model_ids.normalize_candidates`` is an ``lru_cache`` over a pure
    function, so nothing it returns can go stale -- but a test that asserts on
    its ``cache_info`` needs to start from zero.
    """
    from my_claude_code.core import model_ids

    model_ids.normalize_candidates.cache_clear()
    yield
    model_ids.normalize_candidates.cache_clear()


@pytest.fixture(autouse=True)
def _reset_credential_digests():
    """Forget the configured-credential digests between tests.

    ``core.wire_capture`` holds sha256 digests of the credentials the running
    generation was configured with, so a value equal to one of them is redacted
    under any key. The set is process-wide and is installed whenever a provider
    generation is published, so a test that publishes one would otherwise leave
    the next test redacting strings it never configured.
    """
    from my_claude_code.core import wire_capture

    wire_capture.reset_credential_digests()
    wire_capture.set_reasoning_suppressed(False)
    yield
    wire_capture.reset_credential_digests()
    wire_capture.set_reasoning_suppressed(False)


@pytest.fixture(autouse=True)
def _isolate_proxy_fetch_status(monkeypatch, tmp_path):
    """No test may write the real config directory's fetch-status file.

    A fetch job became durable in 7.22.1 -- it has to be, or a server restarted
    mid-sweep reports ``running`` for ever about a job nothing is doing -- and
    that means ``start_fetch`` writes a document beside the operator's own
    stores. Every test that starts one would otherwise write the developer's,
    and inherit whatever the last one left.
    """
    from my_claude_code.application import proxy_fetch

    path = tmp_path / "fcc-config" / "proxy_fetch_status.json"
    monkeypatch.setattr(proxy_fetch, "proxy_fetch_status_path", lambda: path)
    proxy_fetch.reset_fetch_job()
    yield path
    proxy_fetch.reset_fetch_job()


@pytest.fixture(autouse=True)
def _isolate_proxy_speed(monkeypatch, tmp_path):
    """No test may write the real speed ledger, or see another test's samples.

    The ledger is process-wide (7.54.0) and every check, fetch and logged
    request feeds it, so without this one test's measurements would rank the
    next test's addresses -- and a flush would write the developer's file.
    """
    from my_claude_code.application import proxy_speed_store
    from my_claude_code.core.proxy_speed import PROXY_SPEED

    path = tmp_path / "fcc-config" / "proxy_speed.json"
    monkeypatch.setattr(proxy_speed_store, "proxy_speed_path", lambda: path)
    PROXY_SPEED.reset()
    yield path
    PROXY_SPEED.reset()


@pytest.fixture(autouse=True)
def _isolate_proxy_sources(monkeypatch, tmp_path):
    """No test may read or write the real ``proxy_sources.json`` (7.89.0).

    It holds a source's login, so a test that scans or edits a source would
    otherwise write the developer's file. The two process-wide registries the
    same release added are reset with it: the Direct readouts a card shows and
    the ledger labels each built provider dials under -- one test's builds
    must never put another test's provider in a republish.
    """
    from my_claude_code.application.proxy_check import reset_direct_exits
    from my_claude_code.application.proxy_runner_state import reset_runner_state
    from my_claude_code.application.proxy_vendor_sources import (
        reset_vendor_source_state,
    )
    from my_claude_code.application.tor_control import reset_tor_control_state
    from my_claude_code.config import proxy_runner_bins, proxy_sources
    from my_claude_code.config.proxy_chains import reset_built_chain_labels

    path = tmp_path / "fcc-config" / "proxy_sources.json"
    monkeypatch.setattr(proxy_sources, "proxy_sources_path", lambda: path)
    proxy_sources.reset_proxy_sources_cache()
    reset_direct_exits()
    reset_built_chain_labels()
    # 7.90.0: a Tor card's last reading and the 10 s NEWNYM guard.
    reset_tor_control_state()
    # 7.91.0: the schedule hook a runtime attaches, and fetches in flight.
    reset_vendor_source_state()
    # 7.108.0: no supervisor attached, no runner readings; and the pinned
    # wireproxy download can never reach GitHub from a test -- a test that
    # exercises it hands install_wireproxy() its own loopback downloader.
    reset_runner_state()

    def _no_download(url: str, timeout: float) -> bytes:
        raise proxy_runner_bins.RunnerBinaryError(
            f"tests may not download {url}: pass a downloader"
        )

    monkeypatch.setattr(proxy_runner_bins, "_download", _no_download)
    monkeypatch.delenv(proxy_runner_bins.WIREPROXY_BASE_URL_ENV, raising=False)
    yield path
    proxy_sources.reset_proxy_sources_cache()
    reset_direct_exits()
    reset_built_chain_labels()
    reset_tor_control_state()
    reset_vendor_source_state()
    reset_runner_state()


@pytest.fixture(autouse=True)
def _isolate_models_dev_refresh(monkeypatch):
    """No test may download the models.dev index in the background.

    Enriching a listing with no fresh models.dev cache -- every listing in a
    hermetic home -- schedules a fire-and-forget refresh of
    ``models.dev/api.json``, and the network gate found 14 tests doing that
    lookup (2026-10-24). The refresh only ever writes the cache a later read
    uses, and offline it fails silently, so the schedule is recorded and
    nothing is fetched. The fetch and refresh themselves stay real:
    ``tests/providers/test_models_dev.py`` drives them over doubled clients.
    """
    from my_claude_code.providers.runtime import models_dev

    scheduled: list[object] = []
    monkeypatch.setattr(models_dev, "schedule_models_dev_refresh", scheduled.append)
    yield scheduled


class _OfflineListing:
    """A shipped provider as an offline machine's sweep meets it."""

    def __init__(self, provider_id: str, provider: object) -> None:
        self.provider_id = provider_id
        self.provider = provider

    async def list_model_infos(self) -> frozenset[Any]:
        import httpx

        raise httpx.ConnectError(
            f"tests never list {self.provider_id}'s models over the network "
            f"({type(self.provider).__name__}); see _isolate_model_sweeps"
        )


def _lists_over_the_network(provider: object) -> bool:
    """A shipped provider whose listing nobody in the test replaced."""

    module = type(provider).__module__
    if not module.startswith("my_claude_code."):
        return False  # a test double: it answers for itself
    overridden = vars(provider) if hasattr(provider, "__dict__") else {}
    return "list_model_infos" not in overridden and "list_model_ids" not in overridden


@pytest.fixture(autouse=True)
def _isolate_model_sweeps(monkeypatch, request):
    """No catalogue sweep may list a real provider's models over the network.

    A runtime built from ``Settings()`` -- ``create_test_app()``, every
    ``ProviderRuntimeManager(settings)`` -- holds real providers: NVIDIA NIM
    (the suite's ``NVIDIA_NIM_API_KEY=test_key``), OpenCode's ``public``
    credential, and whatever key a dashboard-apply test writes. Its start-up
    sweep and the sweep after every apply then asked each of them for its
    model list: the network gate found ``integrate.api.nvidia.com`` and
    ``opencode.ai`` looked up from ~70 tests, and ``api.cerebras.ai`` & co.
    from the apply tests (2026-10-24). So the sweeps' and the start-up
    validator's provider resolver hands back, for a shipped provider nobody
    stubbed, one whose listing fails as an offline machine's does
    (``httpx.ConnectError``); the sweep records the failure exactly as it would
    offline. Test doubles, and providers whose listing a test replaced, are
    untouched. A test whose subject is a real provider's listing through a
    sweep, over a fake it serves, marks itself ``real_model_sweep``.
    """

    if request.node.get_closest_marker("real_model_sweep") is not None:
        yield
        return
    from my_claude_code.providers.runtime import discovery, validation

    def offline(resolve: Any) -> Any:
        def resolved(provider_id: str) -> Any:
            provider = resolve(provider_id)
            if _lists_over_the_network(provider):
                return _OfflineListing(provider_id, provider)
            return provider

        return resolved

    for owner in (
        discovery.ProviderModelDiscovery,
        validation.ConfiguredModelValidator,
    ):
        real_init = owner.__init__

        def init(self, settings, provider_resolver, *args, _real=real_init, **kwargs):
            _real(self, settings, offline(provider_resolver), *args, **kwargs)

        monkeypatch.setattr(owner, "__init__", init)
    yield


@pytest.fixture(autouse=True)
def _isolate_openrouter_live(monkeypatch, tmp_path):
    """No test may download OpenRouter's live list or read the developer's copy.

    7.84.0 fetches ``openrouter.ai/api/v1/models`` in the background after a
    catalogue sweep when no copy is stored -- which, in a hermetic home, is
    every test that runs a sweep. The store is redirected under ``tmp_path``
    (the same directory models.dev's cache is) and the one network call
    refuses, so a sweep's fetch fails silently exactly as it does offline. A
    test of the fetch itself puts the real function back, by the reference it
    imported.
    """
    from my_claude_code.providers.runtime import openrouter_catalogue

    config_dir = tmp_path / "fcc-config"
    monkeypatch.setattr(openrouter_catalogue, "config_dir_path", lambda: config_dir)

    async def _never(*_args, **_kwargs):
        raise OSError("tests never download OpenRouter's live model list")

    monkeypatch.setattr(openrouter_catalogue, "fetch_openrouter_live", _never)
    openrouter_catalogue.reset_openrouter_live_cache()
    yield
    openrouter_catalogue.reset_openrouter_live_cache()


@pytest.fixture(autouse=True)
def _isolate_litellm_prices(monkeypatch):
    """No test may download LiteLLM's price table.

    7.97.0 fetches the table in the background after a catalogue sweep while
    ``COST_SOURCE_LITELLM_ENABLED`` is on and no fresh copy is stored -- which,
    in a hermetic home, is every such test that runs a sweep. The one network
    call answers as an offline fetch does (``None``). The store itself is left
    where ``litellm_cache_path()`` puts it -- under the hermetic home, or under
    the ``MCC_CONFIG_DIR`` a test sets, where the pricing tests seed it. A
    test of the fetch itself puts the real function back, by the reference it
    imported.
    """
    from my_claude_code.providers.runtime import litellm_prices

    async def _offline(*_args, **_kwargs):
        return None

    monkeypatch.setattr(litellm_prices, "fetch_litellm_prices", _offline)
    yield


@pytest.fixture(autouse=True)
def _reset_display_fact_memos():
    """Forget 7.85.0's two process-wide memos between tests.

    models.dev's display-fact answers and LiteLLM's parsed map are each keyed by
    the file they came from (path and mtime, or mtime_ns and size); like the
    models.dev payload above, they are dropped between tests rather than
    trusted to notice two payloads written within one timestamp tick.
    """
    from my_claude_code.providers.runtime import discovery, litellm_prices, models_dev

    models_dev.reset_display_fact_cache()
    litellm_prices.reset_litellm_model_map_cache()
    discovery.reset_catalog_directory_cache()
    yield
    models_dev.reset_display_fact_cache()
    litellm_prices.reset_litellm_model_map_cache()
    discovery.reset_catalog_directory_cache()


@pytest.fixture(autouse=True)
def _isolate_provider_registry(monkeypatch, tmp_path):
    """Keep custom provider registry state out of the real ~/.fcc directory."""
    from my_claude_code.config import provider_registry
    from my_claude_code.providers.runtime import models_dev

    config_dir = tmp_path / "fcc-config"
    monkeypatch.setattr(provider_registry, "config_dir_path", lambda: config_dir)
    monkeypatch.setattr(models_dev, "config_dir_path", lambda: config_dir)
    provider_registry.reset_provider_registry()
    yield
    provider_registry.reset_provider_registry()


@pytest.fixture
def provider_config():
    from my_claude_code.providers.base import ProviderConfig

    return ProviderConfig(
        api_key="test_key",
        base_url="https://test.api.nvidia.com/v1",
        rate_limit=10,
        rate_window=60,
    )


@pytest.fixture
def nim_provider(provider_config):
    from my_claude_code.config.nim import NimSettings
    from my_claude_code.providers.nvidia_nim import NvidiaNimProvider

    return NvidiaNimProvider(
        provider_config,
        nim_settings=NimSettings(),
        rate_limiter=passthrough_rate_limiter(),
    )


@pytest.fixture
def open_router_provider(provider_config):
    from my_claude_code.providers.open_router import OpenRouterProvider

    return OpenRouterProvider(provider_config, rate_limiter=passthrough_rate_limiter())


@pytest.fixture
def lmstudio_provider(provider_config):
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.lmstudio import LMStudioProvider

    lmstudio_config = ProviderConfig(
        api_key="lm-studio",
        base_url="http://localhost:1234/v1",
        rate_limit=provider_config.rate_limit,
        rate_window=provider_config.rate_window,
    )
    return LMStudioProvider(lmstudio_config, rate_limiter=passthrough_rate_limiter())


@pytest.fixture
def llamacpp_provider(provider_config):
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.openai_chat import create_openai_chat_provider

    llamacpp_config = ProviderConfig(
        api_key="llamacpp",
        base_url="http://localhost:8080/v1",
        rate_limit=10,
        rate_window=60,
    )
    return create_openai_chat_provider(
        "llamacpp",
        llamacpp_config,
        passthrough_rate_limiter(),
    )


@pytest.fixture
def mock_cli_session():
    from my_claude_code.messaging.managed_protocols import (
        ManagedClaudeSessionProtocol,
    )

    session = MagicMock(spec=ManagedClaudeSessionProtocol)
    session.start_task = MagicMock()  # This will return an async generator
    session.is_busy = False
    return session


@pytest.fixture
def mock_cli_manager():
    from my_claude_code.messaging.managed_protocols import (
        ManagedClaudeSessionManagerProtocol,
    )

    manager = MagicMock(spec=ManagedClaudeSessionManagerProtocol)
    manager.get_or_create_session = AsyncMock()
    manager.register_real_session_id = AsyncMock(return_value=True)
    manager.stop_all = AsyncMock()
    manager.remove_session = AsyncMock(return_value=True)
    manager.get_stats = MagicMock(return_value={"active_sessions": 0})
    return manager


@pytest.fixture
def mock_platform():
    from my_claude_code.messaging.platforms.ports import OutboundMessenger

    platform = MagicMock(spec=OutboundMessenger)
    platform.send_message = AsyncMock(return_value="msg_123")
    platform.edit_message = AsyncMock()
    platform.delete_message = AsyncMock()
    platform.queue_send_message = AsyncMock(return_value="msg_123")
    platform.queue_edit_message = AsyncMock()
    platform.queue_delete_messages = AsyncMock()
    platform.cancel_pending_voice = AsyncMock(return_value=None)
    platform.cancel_all_pending_voices = AsyncMock(return_value=())
    platform.cancel_pending_voices_in_scope = AsyncMock(return_value=())

    def _fire_and_forget(task):
        if asyncio.iscoroutine(task):
            # Create a task to avoid "coroutine was never awaited" warning
            return asyncio.create_task(task)
        return None

    platform.fire_and_forget = MagicMock(side_effect=_fire_and_forget)
    return platform


@pytest.fixture
def mock_session_store():
    from my_claude_code.messaging.session import SessionStore

    store = MagicMock(spec=SessionStore)
    store.save_tree = MagicMock()
    store.get_tree = MagicMock(return_value=None)
    store.register_node = MagicMock()
    store.record_message_id = MagicMock()
    store.get_tracked_message_ids_for_chat = MagicMock(return_value=[])
    store.forget_tracked_message_ids = MagicMock()
    store.clear_scope = MagicMock()
    return store


@pytest.fixture
def incoming_message_factory():
    _valid_keys = frozenset(
        {
            "text",
            "chat_id",
            "user_id",
            "message_id",
            "platform",
            "reply_to_message_id",
            "message_thread_id",
            "username",
            "timestamp",
            "raw_event",
            "status_message_id",
        }
    )

    def _create(**kwargs):
        from my_claude_code.messaging.models import IncomingMessage

        defaults: dict[str, Any] = {
            "text": "hello",
            "chat_id": "chat_1",
            "user_id": "user_1",
            "message_id": "msg_1",
            "platform": "telegram",
        }
        defaults.update(kwargs)
        if "timestamp" in defaults and isinstance(defaults["timestamp"], str):
            from datetime import datetime

            defaults["timestamp"] = datetime.fromisoformat(defaults["timestamp"])
        filtered = {k: v for k, v in defaults.items() if k in _valid_keys}
        return IncomingMessage(**filtered)

    return _create


#: ``logging_config``'s module state, which ``configure_logging`` keeps between
#: calls to decide whether it is configuring the process or adjusting it, and
#: which ``configure_raw_diagnostics`` (7.113.4) keeps for the raw file.
_LOGGING_CONFIG_GLOBALS = (
    "_configured",
    "_current_path",
    "_current_level",
    "_current_verbose",
    "_sink_id",
    "_active_sink",
    "_raw_path",
    "_raw_flags",
    "_raw_sink_id",
    "_raw_sink",
)


class _ProcessLogging:
    """What ``configure_logging`` takes over, as it was before a test ran.

    ``configure_logging`` is the server's composition-root call. It owns the
    process's logging from then on: every loguru sink removed, an
    ``InterceptHandler`` as the root logger's only handler, the root logger at
    DEBUG, the noisy third-party loggers re-levelled, and a file sink with its
    own writer thread. Nothing undoes that, because a server never needs it
    undone -- so a test that runs it (``tests/core/test_trace.py``, the
    logging-config tests, and ``build_asgi_app`` in
    ``tests/api/test_app_lifespan_and_errors.py``) handed all of it to every
    later test in the same xdist worker, which is to say to most of the
    suite: on CI those tests ran in the job's first two minutes, on every
    worker.

    That inherited state is half of the deadlock that hung the pytest job at
    99% (see ``_propagate_loguru_to_caplog``), and it also sent every
    library's DEBUG record through loguru into a file in a finished test's
    directory for the rest of the run. Noted before the test's first phase --
    see ``pytest_runtest_protocol`` below -- so the snapshot holds the
    session's own handlers and none of pytest's per-phase capture handlers;
    put back by ``_restore_process_logging``.
    """

    def __init__(self) -> None:
        root = logging.getLogger()
        self.root_handlers = list(root.handlers)
        self.root_level = root.level
        self.third_party_levels = {
            name: logging.getLogger(name).level
            for name in logging_config._THIRD_PARTY_LOGGERS
        }
        self.module_state = {
            name: getattr(logging_config, name) for name in _LOGGING_CONFIG_GLOBALS
        }

    def restore(self) -> None:
        sink_id = logging_config._sink_id
        if sink_id is not None and sink_id != self.module_state["_sink_id"]:
            # Stops the sink's writer thread and closes its file. Loguru ids
            # are never reused, so a different id is a sink this test added.
            with contextlib.suppress(ValueError):  # the test removed it itself
                loguru_logger.remove(sink_id)
        raw_sink_id = logging_config._raw_sink_id
        if raw_sink_id is not None and raw_sink_id != self.module_state["_raw_sink_id"]:
            # The same, for the raw-diagnostics sink a test turned on.
            with contextlib.suppress(ValueError):
                loguru_logger.remove(raw_sink_id)
        root = logging.getLogger()
        # pytest's capture handlers for the phase now running (teardown) stay:
        # pytest takes them off again on its way out of the phase.
        in_progress = [
            handler
            for handler in root.handlers
            if handler not in self.root_handlers
            and not isinstance(handler, InterceptHandler)
        ]
        wanted = [*self.root_handlers, *in_progress]
        if root.handlers != wanted:
            root.handlers = wanted
        if root.level != self.root_level:
            root.setLevel(self.root_level)
        for name, level in self.third_party_levels.items():
            if logging.getLogger(name).level != level:
                logging.getLogger(name).setLevel(level)
        for name, value in self.module_state.items():
            setattr(logging_config, name, value)


_LOGGING_AT_START = pytest.StashKey[_ProcessLogging]()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item: pytest.Item) -> Generator[None, object, object]:
    """Note the process's logging before any phase of the test touches it."""
    item.stash[_LOGGING_AT_START] = _ProcessLogging()
    return (yield)


@pytest.fixture(autouse=True)
def _restore_process_logging(request: pytest.FixtureRequest):
    """No test may inherit another test's ``configure_logging``.

    Restored in teardown rather than after the protocol so that it runs inside
    the window ``faulthandler_timeout`` watches: removing a file sink joins its
    writer thread. Defined immediately before ``_propagate_loguru_to_caplog``
    so it is torn down immediately after it.
    """

    yield
    started_with = request.node.stash.get(_LOGGING_AT_START, None)
    if started_with is not None:
        started_with.restore()


def _hand_to_stdlib_handlers(
    py_logger: logging.Logger, record: logging.LogRecord
) -> None:
    """``Logger.handle`` for a record that came from loguru, minus loguru.

    The one handler skipped is ``InterceptHandler``: it would hand the record
    straight back to loguru, and it does so holding its own stdlib lock -- the
    opposite order to this bridge, which runs inside a loguru sink while loguru
    holds that sink's lock. See ``_propagate_loguru_to_caplog``.
    """

    if py_logger.disabled:
        return
    filtered = py_logger.filter(record)
    if not filtered:
        return
    if isinstance(filtered, logging.LogRecord):
        record = filtered
    node: logging.Logger | None = py_logger
    while node is not None:
        for handler in node.handlers:
            if isinstance(handler, InterceptHandler):
                continue
            if record.levelno >= handler.level:
                handler.handle(record)
        node = node.parent if node.propagate else None


@pytest.fixture(autouse=True)
def _propagate_loguru_to_caplog():
    """Route loguru logs to stdlib logging so pytest caplog captures them.

    The bridge must never write back into loguru. It runs inside a loguru sink,
    holding that sink's lock, and ``InterceptHandler`` -- which
    ``configure_logging`` makes the root logger's handler -- takes its own lock
    and then calls loguru, which needs the bridge's lock. With a thread logging
    through loguru and another through stdlib at the same moment, each held
    the lock the other wanted, forever:

    * thread 1: ``logger.debug`` -> this bridge (holds the bridge sink's
      lock) -> ``logging.Handler.handle`` waits for InterceptHandler's lock;
    * thread 2: Pillow's ``logging.debug`` -> InterceptHandler (holds its
      lock) -> ``logger.log`` waits for the bridge sink's lock.

    That is the pytest job that stopped at 99% and was cancelled by its
    15-minute limit eleven times between 2026-10-01 and 2026-10-02, each time
    inside ``test_threads_sharing_the_memo_get_the_uncached_bytes``. A record
    that came from loguru has no business going back into loguru, so the
    bridge delivers it to every stdlib handler except that one -- which also
    ends the "Logging error in Loguru Handler" traceback loguru printed for
    every record while the bridge re-entered itself.
    """

    class _PropagateHandler:
        def write(self, message):
            record = message.record
            level = min(record["level"].no, logging.CRITICAL)
            py_logger = logging.getLogger(record["name"])
            if not py_logger.isEnabledFor(level):
                return
            _hand_to_stdlib_handlers(
                py_logger,
                py_logger.makeRecord(
                    py_logger.name,
                    level,
                    record["file"].path,
                    record["line"],
                    record["message"],
                    (),
                    None,
                    record["function"],
                ),
            )

    handler_id = loguru_logger.add(_PropagateHandler(), format="{message}")
    yield
    with contextlib.suppress(ValueError):
        loguru_logger.remove(
            handler_id
        )  # Handler already removed (e.g. by configure_logging)


@pytest.fixture(scope="session", autouse=True)
def _no_fcc_threads_leak_at_session_end():
    """Fail loudly if any FCC-owned background thread survives the whole run.

    The request-log and web-search stores each start a daemon writer thread.
    Daemon threads cannot prevent interpreter exit, but a store that is never
    closed keeps its queue, sqlite connection and any held records alive for the
    rest of the process -- which under xdist accumulates per-worker and reads as
    a memory leak with "processes that won't die". Every test is responsible
    for closing what it constructs (the autouse request-log fixture already
    resets the shared registry); this guard makes forgetting an error at the
    session boundary instead of a 64 GB surprise hours into a run.
    """
    from my_claude_code.core import request_log
    from my_claude_code.websearch import analytics

    request_log.reset_request_log_stores()
    analytics.reset_analytics_state()
    yield
    request_log.reset_request_log_stores()
    analytics.reset_analytics_state()

    fcc_writer_threads = [
        thread.name
        for thread in threading.enumerate()
        if thread is not threading.current_thread()
        and (
            thread.name.startswith("fcc-request-log-writer")
            or thread.name.startswith("websearch-log-writer")
            or thread.name.startswith("chatgpt-oauth-callback")
            or thread.name.startswith("fcc-open-admin-browser")
        )
    ]
    assert not fcc_writer_threads, (
        "FCC background threads leaked past the session: "
        f"{fcc_writer_threads}. Close every store/thread a test creates."
    )
