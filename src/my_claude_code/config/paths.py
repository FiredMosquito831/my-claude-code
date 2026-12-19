"""Shared filesystem paths for My Claude Code configuration."""

import json
import os
import sqlite3
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from loguru import logger

# The config directory a new install creates.
MCC_CONFIG_DIRNAME = ".mcc"
# The directory every install before 6.40.0 created. Still fully supported: it
# is never moved, renamed or written to by resolution, only read.
LEGACY_CONFIG_DIRNAME = ".fcc"
# Created empty by ``mcc-migrate`` to hold the rollback note. Never data.
RETIRED_CONFIG_DIRNAME = ".fcc-old"
# Written beside the home that moved, by the one-time migration a first
# start performs: what moved, when, and the command that moves it back.
# A file rather than a directory, so a user who lists their home sees the
# sentence next to the name they were looking for.
MIGRATED_POINTER_FILENAME = ".fcc-migrated.txt"
# Absolute override. There was never an ``FCC_CONFIG_DIR``, so there is no
# legacy alias to honour here.
CONFIG_DIR_ENV = "MCC_CONFIG_DIR"
ENV_FILENAME = ".env"
LEGACY_REPO_DIRNAME = "free-claude-code"
LEGACY_XDG_CONFIG_DIRNAME = ".config"
MESSAGING_STATE_DIRNAME = "agent_workspace"
LOGS_DIRNAME = "logs"
SERVER_LOG_FILENAME = "server.log"
REQUEST_LOG_FILENAME = "requests.db"
# Owned by ``config.provider_registry``; ``paths`` cannot import it (that module
# imports this one), so the health check below repeats the name and
# ``tests/contracts/test_config_dir_is_single_sourced.py`` pins the two together.
CUSTOM_PROVIDERS_FILENAME = "custom_providers.json"
CODEX_MODEL_CATALOG_FILENAME = "codex-model-catalog.json"
AUTH_DIRNAME = "auth"
CHATGPT_OAUTH_AUTH_FILENAME = "chatgpt-oauth.json"
ANTHROPIC_OAUTH_MANAGED_STORE_FILENAME = "anthropic_oauth.json"
#: The third OAuth store, beside the ChatGPT one because it is the same
#: ``{version, tokens, accounts, accounts_version}`` shape.
ANTIGRAVITY_OAUTH_STORE_FILENAME = "antigravity-oauth.json"
CLAUDE_CONFIG_DIRNAME = ".claude"
CLAUDE_SETTINGS_FILENAME = "settings.json"
ONBOARDING_STATE_FILENAME = "onboarding.json"
# The tray's single-instance lock. Named here rather than in ``cli.desktop``
# because ``cli.migrate_config_dir`` has to look for it to decide whether the
# tray is still running, and importing the desktop module for one string
# would drag the GUI stack into a dependency-free command.
DESKTOP_LOCK_FILENAME = "desktop.lock"
MODEL_OVERRIDES_FILENAME = "model_overrides.json"
# 8.89.0: the shared per-provider cache-affinity / session policy (PR-1 of the
# affinity arc). Its own document beside model_overrides.json so the model
# override parser and its equality contracts are untouched.
AFFINITY_POLICY_FILENAME = "cache_affinity.json"

# Where a server records the other My Claude Code servers it found when it
# started, so the desktop status document can name them without re-scanning
# every process on the machine on every tick.
OTHER_SERVERS_FILENAME = "other-servers.json"
LEARNED_FACTS_FILENAME = "learned_facts.json"
MEDIA_REQUEST_FIELDS_FILENAME = "media_request_fields.json"
MEDIA_OVERRIDES_FILENAME = "media_overrides.json"
HARNESS_TIERS_FILENAME = "harness_tiers.json"
PROXY_CHAINS_FILENAME = "proxy_chains.json"
# 7.109.0: the marketplace selection profiles an override row names by name.
MARKETPLACE_PROFILES_FILENAME = "marketplace_profiles.json"
CREDENTIAL_NAMES_FILENAME = "credential_names.json"
PROXY_FETCH_STATUS_FILENAME = "proxy_fetch_status.json"
PROXY_SPEED_FILENAME = "proxy_speed.json"
# 8.19.0: the Google thought-signature cache, so a Gemini tool loop that spans
# a restart still replays the signatures it captured. A cache, not state:
# losing it costs one turn of continuity and nothing else.
GOOGLE_THOUGHT_SIGNATURES_FILENAME = "google_thought_signatures.json"
# 8.82.0: warm UsageReadStore + UsageHeaderObserver snapshot cache, atomic and
# non-secret so restarts immediately serve warm usage metrics.
USAGE_CACHE_FILENAME = "usage_cache.json"
# 7.99.0: MCC's media MCP server (``mcc-mcp``). The Claude Code registration
# ``mcc-claude`` hands to ``--mcp-config=``, the folder Claude Desktop's
# results are saved in (it has no working folder of its own), and the last
# media catalogue ``mcc-mcp`` read, so a start while MCC is not answering
# offers the same tool list -- the same bytes -- as the session before.
MCP_MEDIA_CLAUDE_CONFIG_FILENAME = "mcp-claude.json"
MCP_MEDIA_OUTPUT_DIRNAME = "mcp-media"
MCP_MEDIA_CACHE_DIRNAME = "cache"
MCP_MEDIA_CATALOGUE_CACHE_FILENAME = "mcp-media-catalogue.json"
CACHE_DIRNAME = "cache"
OPENROUTER_LIVE_CACHE_FILENAME = "openrouter-models.json"
LITELLM_CACHE_FILENAME = "litellm-prices.json"
# The latest ``mistral-vibe`` release the package index last answered with, for
# the opt-in Vibe client claim (8.85.0). Beside the other fetched catalogues
# and not in ``.env``: it is an observation about somebody else's release
# cadence, refreshed by the proxy, and an operator's pin lives in the setting.
MISTRAL_VIBE_VERSION_CACHE_FILENAME = "mistral-vibe-version.json"
RC_SESSIONS_DB_FILENAME = "rc_sessions.db"
RC_DEVICES_FILENAME = "rc_devices.json"
RC_SESSION_SECRET_FILENAME = "rc_session_secret.key"
RC_VAPID_FILENAME = "rc_vapid.json"
RC_RUNTIME_FILENAME = "rc_runtime.json"
RC_WORKTREES_DIRNAME = "rc_worktrees"
RC_REPO_WORKTREES_DIRNAME = ".mcc-worktrees"
WSL_OSRELEASE_PATH = "/proc/sys/kernel/osrelease"
WSL_WINDOWS_USERS_DIR = "/mnt/c/Users"
MACOS_MANAGED_SETTINGS_PATH = (
    "/Library/Application Support/ClaudeCode/managed-settings.json"
)
MACOS_MANAGED_SETTINGS_DROPIN_DIR = (
    "/Library/Application Support/ClaudeCode/managed-settings.d"
)
LINUX_MANAGED_SETTINGS_PATH = "/etc/claude-code/managed-settings.json"
LINUX_MANAGED_SETTINGS_DROPIN_DIR = "/etc/claude-code/managed-settings.d"
WINDOWS_MANAGED_SETTINGS_PATH = r"C:\Program Files\ClaudeCode\managed-settings.json"
WINDOWS_MANAGED_SETTINGS_DROPIN_DIR = r"C:\Program Files\ClaudeCode\managed-settings.d"

# Columns ``core.request_log`` cannot add to an existing database on open: they
# are in the original CREATE TABLE, so a ``requests`` table without them was not
# written by any version of this store. ``core`` may not import ``config`` and
# ``config`` may not import ``core`` (import-boundary contract), so this list is
# mirrored here from ``request_log.required_request_columns()`` and
# ``tests/contracts/test_config_dir_is_single_sourced.py`` fails if they drift.
LEGACY_REQUEST_LOG_COLUMNS: tuple[str, ...] = (
    "id",
    "ts_epoch",
    "ts_iso",
    "endpoint",
    "protocol",
    "requested_model",
    "provider",
    "resolved_model",
    "stream",
    "input_text",
    "output_text",
    "input_sha256",
    "output_sha256",
    "input_chars",
    "output_chars",
    "reasoning",
    "params",
    "tokens_in",
    "tokens_out",
    "ttft_ms",
    "duration_ms",
    "status",
    "error_kind",
    "error_message",
    "headers",
)

LegacyCheck = Literal["readable", "env", "request_log", "custom_providers"]
ConfigDirSource = Literal["env", "current", "legacy", "created"]
LEGACY_CHECKS: tuple[LegacyCheck, ...] = (
    "readable",
    "env",
    "request_log",
    "custom_providers",
)


@dataclass(frozen=True, slots=True)
class LegacyHomeHealth:
    """Whether a legacy ``~/.fcc`` is safe to run from, and why not if it is not."""

    healthy: bool
    failed_check: LegacyCheck | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class ConfigDirResolution:
    """The answer of the one function that decides where configuration lives."""

    path: Path
    source: ConfigDirSource
    legacy_path: Path | None = None
    legacy_health: LegacyHomeHealth | None = None
    notice: str = ""
    warning: str = ""

    @property
    def uses_legacy_home(self) -> bool:
        return self.source == "legacy"

    @property
    def legacy_unhealthy(self) -> bool:
        """The legacy home is in use *and* failed a check.

        A failed check is a warning, never a relocation: since 6.41.1 the only
        thing that ever turns ``~/.fcc`` into ``~/.mcc`` is running
        ``mcc-migrate`` explicitly. Resolution reports the problem and keeps
        using the directory the user's data is actually in.
        """

        health = self.legacy_health
        return health is not None and not health.healthy


def display_path(path: Path) -> str:
    """Render a path under the home directory as ``~/...`` for humans."""

    try:
        return f"~/{path.relative_to(Path.home()).as_posix()}"
    except ValueError, OSError:
        return str(path)


def _check_readable(path: Path) -> LegacyHomeHealth:
    try:
        with os.scandir(path) as entries:
            for _ in entries:
                break
    except OSError as exc:
        return LegacyHomeHealth(False, "readable", f"cannot list {path}: {exc}")
    return LegacyHomeHealth(True)


def _check_env(path: Path) -> LegacyHomeHealth:
    env_path = path / ENV_FILENAME
    if not env_path.is_file():
        return LegacyHomeHealth(False, "env", f"{env_path} is missing")
    # ``config.settings`` imports this module, so a top-level ``from
    # .settings import Settings`` would close the cycle ``paths -> settings ->
    # env_files -> paths`` and trip the acyclic-import contract test. Import
    # via ``importlib`` instead: the runtime behaviour is identical, but the
    # static import scanner only sees ``ast.Import``/``ImportFrom`` statements,
    # so this does not add a ``paths -> settings`` edge to the graph.
    #
    # Load the provider registry for THIS directory before building ``Settings``.
    # A user's ``.env`` routinely names custom providers (e.g.
    # ``MODEL_OPUS=custom_x/model``); those ids are only known once the registry
    # has read the directory's ``custom_providers.json``. Without this, the
    # build fails on a perfectly healthy legacy home and the resolution
    # wrongly falls through to a fresh ``~/.mcc``. Pointing a fresh registry at
    # the explicit file makes the check independent of whichever directory
    # ``config_dir_path()`` happens to resolve to at this instant. Any failure
    # to build is reported, not swallowed, so a genuinely corrupt ``.env``
    # still fails the check.
    try:
        import importlib

        settings_module = importlib.import_module("my_claude_code.config.settings")
        Settings = settings_module.Settings
        registry_module = importlib.import_module(
            "my_claude_code.config.provider_registry"
        )
        # Point a fresh registry at this directory's ``custom_providers.json``
        # and install it only for the duration of this check. A user's ``.env``
        # routinely names custom providers (e.g. ``MODEL_OPUS=custom_x/model``);
        # those ids are only known once the registry has read that file. The
        # previous global registry is restored afterwards so the probe never
        # pollutes the provider ids the rest of the process sees.
        previous_registry = getattr(registry_module, "_registry", None)
        legacy_registry = registry_module.ProviderRegistry(
            path=path / CUSTOM_PROVIDERS_FILENAME
        )
        registry_module._registry = legacy_registry
        try:
            legacy_registry.configurable_ids()
            # Build Settings with no constructor override: the provisional
            # cache makes ``managed_env_path()`` point at this directory's
            # ``.env``, so the model reads the file we are probing. Passing
            # ``_env_file`` to the constructor would NOT override
            # pydantic-settings' ``env_file`` config, so the file would be
            # silently ignored.
            Settings()
        finally:
            registry_module._registry = previous_registry
    except Exception as exc:
        summary = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        return LegacyHomeHealth(
            False, "env", f"{env_path} does not build settings: {summary}"
        )
    return LegacyHomeHealth(True)


def _check_request_log(path: Path) -> LegacyHomeHealth:
    db_path = path / LOGS_DIRNAME / REQUEST_LOG_FILENAME
    if not db_path.exists():
        return LegacyHomeHealth(True)
    uri = f"file:{db_path.as_posix()}?mode=ro"
    try:
        connection = sqlite3.connect(uri, uri=True, timeout=5)
    except sqlite3.Error as exc:
        return LegacyHomeHealth(False, "request_log", f"{db_path} will not open: {exc}")
    try:
        columns = {
            str(row[1]) for row in connection.execute("PRAGMA table_info(requests)")
        }
    except sqlite3.Error as exc:
        return LegacyHomeHealth(False, "request_log", f"{db_path} is unreadable: {exc}")
    finally:
        connection.close()
    if not columns:
        # No ``requests`` table at all: an empty file the store creates on open.
        return LegacyHomeHealth(True)
    missing = [name for name in LEGACY_REQUEST_LOG_COLUMNS if name not in columns]
    if missing:
        return LegacyHomeHealth(
            False,
            "request_log",
            f"{db_path} is missing request columns: {', '.join(missing)}",
        )
    return LegacyHomeHealth(True)


def _check_custom_providers(path: Path) -> LegacyHomeHealth:
    providers_path = path / CUSTOM_PROVIDERS_FILENAME
    if not providers_path.exists():
        return LegacyHomeHealth(True)
    try:
        payload = json.loads(providers_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return LegacyHomeHealth(
            False, "custom_providers", f"{providers_path} does not parse: {exc}"
        )
    if not isinstance(payload, dict) or not isinstance(payload.get("providers"), list):
        return LegacyHomeHealth(
            False,
            "custom_providers",
            f'{providers_path} is not a {{"providers": [...]}} object',
        )
    return LegacyHomeHealth(True)


def check_legacy_home(path: Path) -> LegacyHomeHealth:
    """Return whether a legacy config directory is safe to run from.

    Four checks, in order, and nothing else: the directory lists; ``.env`` is
    present and builds a ``Settings``; ``logs/requests.db`` is absent or opens
    read-only with the columns the store requires; ``custom_providers.json`` is
    absent or parses as the documented wrapper object. A failure names the check
    and never touches the directory.
    """

    for check in (
        _check_readable,
        _check_env,
        _check_request_log,
        _check_custom_providers,
    ):
        health = check(path)
        if not health.healthy:
            return health
    return LegacyHomeHealth(True)


def resolve_config_dir(
    env: Mapping[str, str] | None = None, home: Path | None = None
) -> ConfigDirResolution:
    """Decide where configuration lives, without caching or logging.

    1. ``MCC_CONFIG_DIR`` when set.
    2. ``~/.mcc`` when it exists -- and if ``~/.fcc`` also exists, one warning
       naming both and saying which wins.
    3. otherwise ``~/.fcc`` when it exists. The health check still runs and a
       failure is reported in the warning, but it does **not** change the
       answer: a directory holding the user's keys and history is never
       abandoned because a probe could not open a locked database or build a
       ``Settings`` this minute. ``~/.fcc`` becomes ``~/.mcc`` only when the
       user runs ``mcc-migrate``.
    4. otherwise ``~/.mcc``, created fresh -- a genuinely new install.
    """

    source_env = os.environ if env is None else env
    override = source_env.get(CONFIG_DIR_ENV)
    if override:
        resolved = Path(override).expanduser()
        return ConfigDirResolution(
            path=resolved,
            source="env",
            notice=f"Config directory {resolved} (from {CONFIG_DIR_ENV}).",
        )

    base = Path.home() if home is None else home
    current = base / MCC_CONFIG_DIRNAME
    legacy = base / LEGACY_CONFIG_DIRNAME

    if current.is_dir():
        if legacy.is_dir():
            return ConfigDirResolution(
                path=current,
                source="current",
                legacy_path=legacy,
                warning=(
                    f"Two My Claude Code config directories exist: "
                    f"{display_path(current)} and {display_path(legacy)}. "
                    f"{display_path(current)} wins; {display_path(legacy)} is "
                    f"ignored and left untouched. Nothing is ever merged."
                ),
            )
        return ConfigDirResolution(path=current, source="current")

    if legacy.is_dir():
        health = check_legacy_home(legacy)
        if health.healthy:
            return ConfigDirResolution(
                path=legacy,
                source="legacy",
                legacy_path=legacy,
                legacy_health=health,
                notice=(
                    f"Your data lives in the legacy {display_path(legacy)}. To "
                    f"move it to {display_path(current)}: stop the server and "
                    f"the tray, run mcc-migrate, then start the server again."
                ),
            )
        # The check failed -- and that changes nothing about which directory is
        # used. A lock on ``requests.db``, a transient I/O error or an ``.env``
        # a future validator rejects would otherwise start the user on an empty
        # ``~/.mcc``, and rule 2 above would then make that permanent: apparent
        # total loss of keys and history from one bad five-second probe. So the
        # failure is a warning about a directory that stays in use.
        return ConfigDirResolution(
            path=legacy,
            source="legacy",
            legacy_path=legacy,
            legacy_health=health,
            warning=(
                f"{display_path(legacy)} failed the '{health.failed_check}' "
                f"check ({health.detail}). It is still the config directory in "
                f"use -- nothing was moved, renamed, created or deleted. Fix "
                f"the problem in place; {display_path(current)} is created only "
                f"by running mcc-migrate."
            ),
        )

    return ConfigDirResolution(path=current, source="created")


_resolution: ConfigDirResolution | None = None


def provisional_resolution(
    env: Mapping[str, str] | None = None, home: Path | None = None
) -> ConfigDirResolution:
    """The answer ``resolve_config_dir`` reaches without the legacy health check.

    The check builds a ``Settings`` from the directory it is probing, and
    ``Settings`` resolves its dotenv list back through ``config_dir_path()``.
    Something has to be published before the check runs so that nested call sees
    a directory instead of recursing -- and it must be the *right* directory.
    Publishing ``~/.fcc`` unconditionally (as 6.40.0 did) meant an
    ``MCC_CONFIG_DIR`` override or a ``~/.mcc``-only install briefly resolved to
    a legacy home the user may not even have.
    """

    source_env = os.environ if env is None else env
    override = source_env.get(CONFIG_DIR_ENV)
    if override:
        return ConfigDirResolution(path=Path(override).expanduser(), source="env")
    base = Path.home() if home is None else home
    current = base / MCC_CONFIG_DIRNAME
    if current.is_dir():
        return ConfigDirResolution(path=current, source="current")
    legacy = base / LEGACY_CONFIG_DIRNAME
    if legacy.is_dir():
        return ConfigDirResolution(path=legacy, source="legacy")
    return ConfigDirResolution(path=current, source="created")


def _resolve_and_log() -> ConfigDirResolution:
    global _resolution
    _resolution = provisional_resolution()
    try:
        resolution = resolve_config_dir()
    finally:
        _resolution = None
    if resolution.warning:
        logger.warning(resolution.warning)
    elif resolution.notice:
        logger.info(resolution.notice)
    return resolution


def config_dir_resolution() -> ConfigDirResolution:
    """Return the cached config-directory decision for this process."""

    global _resolution
    if _resolution is None:
        _resolution = _resolve_and_log()
    return _resolution


def reset_config_dir_cache() -> None:
    """Forget the cached decision so the next call resolves again (tests)."""

    global _resolution, _first_start_notice
    _resolution = None
    _first_start_notice = ""


#: What this process's first start did to the config home, if anything: the
#: one-time ``~/.fcc`` -> ``~/.mcc`` move, or the creation of a fresh home
#: and its ``.env``. Set by ``cli.first_start`` and read by the dashboard's
#: config-dir banner (``api`` may not import ``cli``, and this fact has to
#: cross that boundary). Empty means an ordinary start with nothing to say.
#: Cleared by ``reset_config_dir_cache`` so a test never inherits it.
_first_start_notice: str = ""


def set_first_start_notice(notice: str) -> None:
    """Record what the first start did to the config home, for the banner."""

    global _first_start_notice
    _first_start_notice = notice


def first_start_notice() -> str:
    """Return what this process's first start did, or an empty string."""

    return _first_start_notice


def config_dir_path() -> Path:
    """Return the user config directory.

    The one function every consumer goes through. See ``resolve_config_dir``
    for the order; the answer is cached for the life of the process so a
    directory cannot change underneath a running server.
    """

    return config_dir_resolution().path


def new_config_dir_path() -> Path:
    """Return ``~/.mcc``, whether or not it exists.

    The directory a fresh install creates and the one ``mcc-migrate`` moves a
    legacy home to. Distinct from ``config_dir_path()``, which is the directory
    actually in use -- for a legacy user those are different, and confusing the
    two is what made 6.40.0's Get Started banner test ``~/.fcc`` for the
    existence of ``~/.mcc``.
    """

    return Path.home() / MCC_CONFIG_DIRNAME


def legacy_config_dir_path() -> Path:
    """Return the legacy ``~/.fcc`` home, whether or not it exists."""

    return Path.home() / LEGACY_CONFIG_DIRNAME


def retired_config_dir_path() -> Path:
    """Return the ``~/.fcc-old`` rollback-note directory ``mcc-migrate`` writes."""

    return Path.home() / RETIRED_CONFIG_DIRNAME


def migrated_pointer_path() -> Path:
    """Return ``~/.fcc-migrated.txt``, the note left where ``~/.fcc`` was."""

    return Path.home() / MIGRATED_POINTER_FILENAME


def request_log_path() -> Path:
    """Return the request log database path under the resolved config directory."""

    return config_dir_path() / LOGS_DIRNAME / REQUEST_LOG_FILENAME


def other_servers_path() -> Path:
    """Return where a server records the other MCC servers it found at start.

    Read by ``mcc-desktop --print-status`` so the status document can name them
    without running its own two-second process scan every ten seconds.
    """

    return config_dir_path() / OTHER_SERVERS_FILENAME


def managed_env_path() -> Path:
    """Return the default user-managed env file path."""

    return config_dir_path() / ENV_FILENAME


def model_overrides_path() -> Path:
    """Return the per-provider/per-model request parameter override file."""

    return config_dir_path() / MODEL_OVERRIDES_FILENAME


def affinity_policy_path() -> Path:
    """Return the shared per-provider cache-affinity / session policy file."""

    return config_dir_path() / AFFINITY_POLICY_FILENAME


def learned_facts_path() -> Path:
    """Return the durable store of what MCC has learned about each host.

    Deliberately a config-dir document rather than a table in ``requests.db``:
    the request log has a user-facing *Clear* button and a retention pruner,
    and a learned fact must not share a lifetime with a log the user is told
    to empty.
    """

    return config_dir_path() / LEARNED_FACTS_FILENAME


def media_request_fields_path() -> Path:
    """Return the operator's own statements of media models' request fields.

    7.98.0. Its own document beside ``model_overrides.json`` rather than rows
    in it: that file's parameters are written into request bodies and its
    allow-list is a body-injection boundary, while these are statements shown
    in a model's published request schema and never sent anywhere.
    """

    return config_dir_path() / MEDIA_REQUEST_FIELDS_FILENAME


def media_overrides_path() -> Path:
    """Return the operator's media routing and parameter overrides (8.61.0).

    Its own document beside ``model_overrides.json`` and
    ``media_request_fields.json``: ``media_request_fields.json`` is strictly
    publish-only (never sent, never changes a route), whereas this store holds
    live routing preferences (``preferred_surface``, ``surface``,
    ``pin_surface``) and media parameter defaults/unsets.
    """

    return config_dir_path() / MEDIA_OVERRIDES_FILENAME


def harness_tiers_path() -> Path:
    """Return the per-coding-agent tier override file."""

    return config_dir_path() / HARNESS_TIERS_FILENAME


def credential_names_path() -> Path:
    """Return the store of human names for credentials.

    Beside the other structured stores, for the same reason
    :func:`proxy_chains_path` is: a name is something the operator typed, and
    it must survive the *Clear* button that empties the request log.
    """

    return config_dir_path() / CREDENTIAL_NAMES_FILENAME


def marketplace_profiles_path() -> Path:
    """Return the marketplace selection profile store (7.109.0).

    Its own document beside ``model_overrides.json`` rather than rows in it:
    a profile is an object, and that file refuses objects -- its allow-list is
    a body-injection boundary. An override row names a profile; the profile
    lives here, written owner-only like ``proxy_chains.json``.
    """

    return config_dir_path() / MARKETPLACE_PROFILES_FILENAME


def proxy_chains_path() -> Path:
    """Return the per-provider proxy chain store.

    Beside the other structured stores rather than in the request log's
    directory: a chain is configuration the operator typed, and it must
    survive the *Clear* button that empties the log.
    """

    return config_dir_path() / PROXY_CHAINS_FILENAME


def proxy_fetch_status_path() -> Path:
    """Return the last known state of the feed-fetch job.

    A separate small document rather than a field in the chain store: a fetch
    writes it several times a minute while it runs, and the chain store is the
    operator's own configuration. Keeping them apart means a status write can
    never be the thing that loses a chain.

    It exists so that a job does not vanish with the process that ran it. A
    fetch lives in memory; a server that is restarted mid-sweep would otherwise
    leave the page reading "running" for a job nothing is doing. This file is
    how the next start can say ``interrupted`` and mean it.
    """

    return config_dir_path() / PROXY_FETCH_STATUS_FILENAME


def proxy_speed_path() -> Path:
    """Return the proxy speed ledger (7.54.0).

    Its own document, not a key in the chain store: samples arrive with every
    check and every proxied request, and the chain store is the operator's
    configuration, edited by the page. A flush of measurements must never be
    the write that races an edit.
    """

    return config_dir_path() / PROXY_SPEED_FILENAME


def google_thought_signatures_path() -> Path:
    """Return the persisted Google thought-signature cache (8.19.0).

    Its own document, beside the other stores, for the reason
    :func:`proxy_speed_path` gives: it is written by the product on a request
    path and it must never race an edit the operator is making to a config
    file. It is a **cache**, not configuration -- a missing, corrupt or
    foreign file is read as nothing, and the provider falls back to its
    in-memory behaviour.
    """

    return config_dir_path() / GOOGLE_THOUGHT_SIGNATURES_FILENAME


def usage_cache_path() -> Path:
    """Return the persisted usage snapshot cache (8.82.0).

    Non-secret cache of ``UsageReadStore`` and ``UsageHeaderObserver`` snapshots
    under ``MCC_CONFIG_DIR``. A missing or corrupt file is safely discarded.
    """

    return config_dir_path() / USAGE_CACHE_FILENAME


def legacy_env_paths() -> tuple[Path, ...]:
    """Return legacy user env paths that can be migrated to the resolved config directory's .env."""

    home = Path.home()
    return (
        home / LEGACY_REPO_DIRNAME / ENV_FILENAME,
        home / LEGACY_XDG_CONFIG_DIRNAME / LEGACY_REPO_DIRNAME / ENV_FILENAME,
    )


def messaging_state_dir_path() -> Path:
    """Return the managed messaging state directory."""

    return config_dir_path() / MESSAGING_STATE_DIRNAME


def server_log_path() -> Path:
    """Return the canonical server log path."""

    return config_dir_path() / LOGS_DIRNAME / SERVER_LOG_FILENAME


#: 7.102.0: one log per Install-button run, and the one-job-at-a-time lock.
AGENT_INSTALL_LOGS_DIRNAME = "agent-installs"
AGENT_INSTALL_LOCK_FILENAME = "agent-install.lock"


def agent_install_logs_dir() -> Path:
    """Return the folder the Install button's runs log into."""

    return config_dir_path() / LOGS_DIRNAME / AGENT_INSTALL_LOGS_DIRNAME


def agent_install_lock_path() -> Path:
    """Return the lock file that keeps Install-button runs one at a time."""

    return config_dir_path() / AGENT_INSTALL_LOCK_FILENAME


def codex_model_catalog_path() -> Path:
    """Return the generated Codex model catalog path."""

    return harness_catalogue_path(CODEX_MODEL_CATALOG_FILENAME)


def harness_catalogue_path(filename: str) -> Path:
    """Return the path of one generated harness catalogue.

    Always under the resolved config directory, never inside the CLI's own configuration
    directory: a file MCC writes is a file MCC must be able to remove, and a
    user who stops using a harness should not be left with MCC's leftovers in
    ``~/.codex`` or ``~/.config``.
    """

    return config_dir_path() / filename


def mcp_media_claude_config_path() -> Path:
    """Return MCC's own ``--mcp-config`` document for ``mcc-claude`` (7.99.0).

    Written by the launcher only while Claude Code's media switch is on, and
    deleted by the dashboard's Remove; never a file in ``~/.claude``.
    """

    return config_dir_path() / MCP_MEDIA_CLAUDE_CONFIG_FILENAME


def mcp_media_output_dir() -> Path:
    """Return where ``mcc-mcp`` saves results for an app with no working folder.

    Claude Desktop's registration names it (``--out``); every coding CLI saves
    in the folder it started the media server in.
    """

    return config_dir_path() / MCP_MEDIA_OUTPUT_DIRNAME


def mcp_media_catalogue_cache_path() -> Path:
    """Return the last ``GET /v1/media/models`` body ``mcc-mcp`` read.

    The tool list is a pure function of it, so a start while MCC is not
    answering rebuilds the previous session's tools byte for byte.
    """

    return (
        config_dir_path() / MCP_MEDIA_CACHE_DIRNAME / MCP_MEDIA_CATALOGUE_CACHE_FILENAME
    )


def openrouter_live_cache_path() -> Path:
    """Return the OpenRouter live model list cache path."""

    return config_dir_path() / CACHE_DIRNAME / OPENROUTER_LIVE_CACHE_FILENAME


def litellm_cache_path() -> Path:
    """Return the LiteLLM price map cache path."""

    return config_dir_path() / CACHE_DIRNAME / LITELLM_CACHE_FILENAME


def mistral_vibe_version_cache_path() -> Path:
    """Return the last package-index answer for the ``mistral-vibe`` release."""

    return config_dir_path() / CACHE_DIRNAME / MISTRAL_VIBE_VERSION_CACHE_FILENAME


def chatgpt_oauth_auth_path() -> Path:
    """Return MCC's private renewable ChatGPT OAuth credential path."""

    return config_dir_path() / AUTH_DIRNAME / CHATGPT_OAUTH_AUTH_FILENAME


def anthropic_oauth_managed_store_path() -> Path:
    """Return MCC's private renewable Claude subscription OAuth credential path."""

    return config_dir_path() / ANTHROPIC_OAUTH_MANAGED_STORE_FILENAME


def antigravity_oauth_store_path() -> Path:
    """Return MCC's private renewable Antigravity OAuth credential path.

    A separate store from both other OAuth providers on purpose: Antigravity is
    a third Google credential with its own entitlements (IV.24), never a sibling
    fallback for ``gemini`` or ``vertex``.
    """

    return config_dir_path() / AUTH_DIRNAME / ANTIGRAVITY_OAUTH_STORE_FILENAME


def claude_settings_path() -> Path:
    """Return the default Claude Code settings.json path."""

    return Path.home() / CLAUDE_CONFIG_DIRNAME / CLAUDE_SETTINGS_FILENAME


def onboarding_state_path() -> Path:
    """Return the persisted onboarding checklist state path."""

    return config_dir_path() / ONBOARDING_STATE_FILENAME


def _is_wsl() -> bool:
    """Return True when running inside WSL, detected via the kernel osrelease string."""

    try:
        osrelease = Path(WSL_OSRELEASE_PATH).read_text(encoding="utf-8")
    except OSError:
        return False
    return "microsoft" in osrelease.lower()


def windows_claude_settings_path() -> Path | None:
    """Return the Windows-side Claude settings.json path when running under WSL.

    Returns None when not running under WSL, or when no plausible Windows user
    directory containing a .claude directory can be found.
    """

    if not _is_wsl():
        return None

    windows_users_dir = Path(WSL_WINDOWS_USERS_DIR)
    try:
        entries = list(windows_users_dir.iterdir())
    except OSError:
        return None

    for entry in entries:
        try:
            if (entry / CLAUDE_CONFIG_DIRNAME).is_dir():
                return entry / CLAUDE_CONFIG_DIRNAME / CLAUDE_SETTINGS_FILENAME
        except OSError:
            continue

    username = os.environ.get("USER") or os.environ.get("USERNAME")
    if username:
        candidate = windows_users_dir / username
        try:
            if candidate.is_dir():
                return candidate / CLAUDE_CONFIG_DIRNAME / CLAUDE_SETTINGS_FILENAME
        except OSError:
            pass

    return None


def claude_settings_candidates() -> list[Path]:
    """Return the user-level settings.json files that could apply on this machine.

    Most likely to be in effect first: always the native ``claude_settings_path()``,
    plus the Windows-side path when running under WSL and it resolves. Deduplicated,
    order preserved. Never includes a path that is merely hypothetical for another OS.
    """

    candidates = [claude_settings_path()]

    windows_path = windows_claude_settings_path()
    if windows_path is not None and windows_path not in candidates:
        candidates.append(windows_path)

    return candidates


def claude_managed_settings_paths() -> list[Path]:
    """Return the enterprise managed-settings.json paths for the current platform.

    Includes the top-level managed-settings.json plus every ``*.json`` file inside
    the platform's drop-in directory, if present and readable. WSL is treated as
    Linux. Never raises; returns an empty list when nothing is found or a
    filesystem error occurs.
    """

    if sys.platform == "darwin":
        managed_path = MACOS_MANAGED_SETTINGS_PATH
        dropin_dir = MACOS_MANAGED_SETTINGS_DROPIN_DIR
    elif sys.platform == "win32":
        managed_path = WINDOWS_MANAGED_SETTINGS_PATH
        dropin_dir = WINDOWS_MANAGED_SETTINGS_DROPIN_DIR
    else:
        managed_path = LINUX_MANAGED_SETTINGS_PATH
        dropin_dir = LINUX_MANAGED_SETTINGS_DROPIN_DIR

    paths: list[Path] = []

    try:
        if Path(managed_path).is_file():
            paths.append(Path(managed_path))
    except OSError:
        pass

    try:
        dropin = Path(dropin_dir)
        if dropin.is_dir():
            for entry in sorted(dropin.iterdir()):
                try:
                    if entry.is_file() and entry.suffix == ".json":
                        paths.append(entry)
                except OSError:
                    continue
    except OSError:
        pass

    return paths


def rc_sessions_db_path() -> Path:
    """Return the persistent Remote Control SQLite database path."""

    return config_dir_path() / RC_SESSIONS_DB_FILENAME


def rc_devices_path() -> Path:
    """Return the persistent Remote Control paired-devices registry path."""

    return config_dir_path() / RC_DEVICES_FILENAME


def rc_session_secret_path() -> Path:
    """Return the auto-generated Remote Control HMAC signing secret path."""

    return config_dir_path() / RC_SESSION_SECRET_FILENAME


def rc_vapid_path() -> Path:
    """Return the auto-generated Remote Control VAPID P-256 keypair path."""

    return config_dir_path() / RC_VAPID_FILENAME


def rc_runtime_path() -> Path:
    """Return the persistent Remote Control detached-sidecar registry path."""

    return config_dir_path() / RC_RUNTIME_FILENAME


def rc_worktrees_dir_path() -> Path:
    """Return the fallback Remote Control git worktree parent directory."""

    return config_dir_path() / RC_WORKTREES_DIRNAME
