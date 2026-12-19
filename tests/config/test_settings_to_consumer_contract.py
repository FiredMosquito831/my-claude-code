"""A setting the form can edit must reach the code that acts on it.

Each of these knobs replaced a hardcoded literal. A literal that becomes a
`Settings` field and a manifest entry but never reaches its consumer is worse
than the literal was: the dashboard shows a number, saving it restarts the
server, and nothing changes. One test per hop, from `Settings` to the object
that reads the value.
"""

import io
from typing import Any
from unittest.mock import patch

import pytest
from fastapi import Response
from fastapi.testclient import TestClient

from my_claude_code.api import gemini_media_routes, media_routes
from my_claude_code.api.media_capture import MediaCapture
from my_claude_code.application.execution import route_execution_policy
from my_claude_code.application.media.request import (
    MediaRail,
    MediaRequest,
    MediaUpload,
)
from my_claude_code.cli.harnesses.catalogue_client import fetch_catalogue_models
from my_claude_code.config.limits import range_for
from my_claude_code.config.provider_catalog import PROVIDER_CATALOG
from my_claude_code.config.settings import (
    Settings,
    parse_effort_budget_ratios,
    parse_lockout_tiers,
)
from my_claude_code.core.credential_rotation import PROVIDER_TUNING
from my_claude_code.core.failures import ExecutionFailure, FailureKind
from my_claude_code.core.media_outputs import MediaOutputs
from my_claude_code.core.rate_limit import (
    MAX_HOST_STATED_COOLDOWN_SECONDS,
    MAX_RATE_LIMIT_COOLDOWN_SECONDS,
)
from my_claude_code.core.request_log import RequestLogStore, RequestRecord
from my_claude_code.providers.nvidia_nim import NvidiaNimProvider
from my_claude_code.providers.runtime.config import build_provider_config
from my_claude_code.providers.runtime.factory import create_provider
from my_claude_code.providers.runtime.rotating import RotatingProvider
from tests.api.support import create_test_app


def _settings(**overrides) -> Settings:
    return Settings(**overrides)


def _fixed(settings: Settings):
    """A stand-in for the cached accessor the provider layer calls."""

    def read() -> Settings:
        return settings

    return read


def test_the_tier_alias_switch_reaches_the_catalogue_builder() -> None:
    """HARNESS_TIER_ALIASES is the one new field, and it has one consumer.

    A master switch that becomes a field and a manifest entry but never reaches
    the builder is worse than no switch: the dashboard offers to shorten every
    coding agent's picker, saving it says it applied, and thirteen pickers stay
    exactly as long as they were.
    """

    from my_claude_code.application.catalogue_model import build_catalogue_models
    from my_claude_code.application.model_metadata import ProviderModelInfo
    from tests.application.test_catalogue_model import FakeRuntime

    def refs(enabled: bool) -> set[str]:
        settings = _settings(model="nvidia_nim/one", HARNESS_TIER_ALIASES=enabled)
        runtime = FakeRuntime(
            settings=settings,
            cached_infos=(ProviderModelInfo("nvidia_nim/one"),),
        )
        return {
            model.provider_model_ref
            for model in build_catalogue_models(settings, runtime)
        }

    assert "mcc/best" in refs(True)
    assert "mcc/best" not in refs(False)


def test_the_backoff_and_lockout_settings_reach_the_provider_config() -> None:
    config = build_provider_config(
        PROVIDER_CATALOG["nvidia_nim"],
        _settings(
            nvidia_nim_api_key="k1",
            PROVIDER_RETRY_BACKOFF_BASE_SECONDS=3.5,
            PROVIDER_RETRY_BACKOFF_MAX_SECONDS=99.0,
            PROVIDER_RETRY_BACKOFF_JITTER_SECONDS=0.25,
            CREDENTIAL_LOCKOUT_TIERS="1,2,3",
        ),
    )

    assert config.retry_backoff_base_seconds == 3.5
    assert config.retry_backoff_max_seconds == 99.0
    assert config.retry_backoff_jitter_seconds == 0.25
    assert config.lockout_tiers == (1.0, 2.0, 3.0)


def test_the_backoff_settings_reach_the_limiter_that_schedules_retries() -> None:
    provider = create_provider(
        "nvidia_nim",
        _settings(
            nvidia_nim_api_key="k1",
            PROVIDER_RETRY_BACKOFF_BASE_SECONDS=3.5,
            PROVIDER_RETRY_BACKOFF_MAX_SECONDS=99.0,
            PROVIDER_RETRY_BACKOFF_JITTER_SECONDS=0.25,
        ),
    )

    assert isinstance(provider, NvidiaNimProvider)
    limiter = provider._rate_limiter
    assert limiter._backoff_base_seconds == 3.5
    assert limiter._backoff_max_seconds == 99.0
    assert limiter._backoff_jitter_seconds == 0.25


@pytest.mark.asyncio
async def test_the_lockout_ladder_and_429_window_reach_the_credential_pool() -> None:
    provider = create_provider(
        "nvidia_nim",
        _settings(
            nvidia_nim_api_key="k1,k2",
            NVIDIA_NIM_API_KEY_ROTATION="round_robin",
            CREDENTIAL_LOCKOUT_TIERS="11,22",
            RATE_LIMIT_COOLDOWN_SECONDS=44.0,
        ),
    )

    assert isinstance(provider, RotatingProvider)
    tuning = provider._state._engine.tuning
    assert tuning.lockout_tiers == (11.0, 22.0)
    assert tuning.rate_limit_seconds == 44.0


def test_the_step_over_floor_reaches_the_route_policy() -> None:
    policy = route_execution_policy(_settings(FALLBACK_COOLDOWN_STEP_OVER_FLOOR=12.0))
    assert policy.cooldown_step_over_floor == 12.0


def test_the_attempt_share_floor_reaches_the_route_policy() -> None:
    """The one hop between the operator's number and the code that divides.

    A setting nothing reads looks identical to a setting that works, right up
    until a silent model is cut at 75s again.
    """
    policy = route_execution_policy(_settings(FALLBACK_ATTEMPT_SHARE_FLOOR=210.0))
    assert policy.attempt_share_floor == 210.0

    # Ships 3600 since 6.68.0. Still nothing to floor out of the box --
    # FALLBACK_TOTAL_TIMEOUT ships at 0, so there is no budget to divide --
    # but the number an operator inherits when they do set a budget is an
    # hour-wide floor rather than an equal split.
    assert route_execution_policy(_settings()).attempt_share_floor == 3600.0
    assert (
        route_execution_policy(
            _settings(FALLBACK_ATTEMPT_SHARE_FLOOR=0.0)
        ).attempt_share_floor
        == 0.0
    )


def test_the_429_bench_is_capped_by_the_bound_that_admits_a_stated_reset() -> None:
    """A hostile number cannot bench a key past a day, and no longer past an hour.

    Until 7.6.3 this pinned the pool's cap to the *header* bound, because a
    header was the only place MCC read a reset from. A host that publishes its
    reset in JSON instead -- the OpenCode free tier states the seconds to the
    next UTC midnight -- now reaches the pool with a value already capped at
    :data:`MAX_HOST_STATED_COOLDOWN_SECONDS` by the reader, and an hour here
    would clamp it back one line later and re-create the defect.

    The two bounds still both apply, in the place each belongs: a header is
    capped at an hour where it is parsed, a body-stated reset at a day. The
    pool's job is only to refuse a number that got past both.
    """
    assert PROVIDER_TUNING.rate_limit_max_seconds == MAX_HOST_STATED_COOLDOWN_SECONDS
    assert MAX_RATE_LIMIT_COOLDOWN_SECONDS < MAX_HOST_STATED_COOLDOWN_SECONDS


def test_a_removed_env_key_is_ignored_rather_than_fatal() -> None:
    """An existing ``.env`` still carrying CREDENTIAL_CIRCUIT_THRESHOLD must start.

    The breaker it configured is gone. ``Settings`` is declared with
    ``extra="ignore"``, so the stale line is inert -- but the whole point of
    removing a key is that nobody has to edit a file for the upgrade, so this
    is pinned rather than assumed.
    """
    with patch.dict("os.environ", {"CREDENTIAL_CIRCUIT_THRESHOLD": "3"}, clear=False):
        settings = _settings()
    assert not hasattr(settings, "credential_circuit_threshold")


@pytest.mark.parametrize("value", ["", "0", "-5", "abc", "300,nope", "300,0"])
def test_a_lockout_ladder_that_cannot_be_walked_is_refused(value: str) -> None:
    with pytest.raises(ValueError):
        parse_lockout_tiers(value)


def test_a_bad_lockout_ladder_is_refused_at_load() -> None:
    with pytest.raises(ValueError, match="CREDENTIAL_LOCKOUT_TIERS"):
        _settings(CREDENTIAL_LOCKOUT_TIERS="300,nope")


def test_quota_is_a_skip_kind_an_operator_can_choose_but_never_inherits() -> None:
    """The new kind round-trips settings -> policy, and is absent by default.

    An account out of credits ends nothing by default: the next key, then the
    next model, is exactly what a chain is for. An operator who wants the old
    abort can still ask for it, and the validator has to accept the name.
    """
    default = route_execution_policy(_settings())
    assert FailureKind.QUOTA not in default.skip_kinds

    chosen = route_execution_policy(_settings(FALLBACK_SKIP_KINDS="quota"))
    assert chosen.skip_kinds == frozenset({FailureKind.QUOTA})


def test_the_catalogue_fetch_budget_reaches_the_launcher_socket() -> None:
    """The dashboard number has to be the number urlopen is handed.

    This one is easy to get wrong because the consumer is not the server: the
    launchers run as their own processes, so nothing about a running server
    proves the field arrives. It shipped as a hardcoded 1.5 s borrowed from the
    health preflight, which failed every OpenCode launch on a real install.
    """

    settings = _settings(CATALOGUE_FETCH_TIMEOUT_SECONDS=37.5)
    timeouts: list[float] = []

    def fake_urlopen(request, *, timeout: float):
        timeouts.append(timeout)
        raise TimeoutError("stop here; the budget is the whole claim")

    with (
        patch(
            "my_claude_code.cli.harnesses.catalogue_client.get_settings",
            return_value=settings,
        ),
        patch(
            "my_claude_code.cli.harnesses.catalogue_client.urlopen",
            side_effect=fake_urlopen,
        ),
        pytest.raises(TimeoutError),
    ):
        fetch_catalogue_models("http://127.0.0.1:8082", "token")

    assert timeouts == [37.5]


def test_the_catalogue_fetch_budget_is_clamped_to_a_usable_floor() -> None:
    """``urlopen(timeout=0)`` fails before it connects, so 0 must be unreachable.

    Every other deadline in this product treats 0 as "no limit". This one
    cannot: a 0 here would mean "never build a missing catalogue", which is the
    deadlock the setting exists to end. The range's floor is what stops it.
    """

    bounds = range_for("catalogue_fetch_timeout_seconds")
    assert bounds is not None
    assert bounds.minimum > 0
    assert (
        _settings(CATALOGUE_FETCH_TIMEOUT_SECONDS=0).catalogue_fetch_timeout_seconds
        == bounds.minimum
    )


# --------------------------------------------------------------------------- #
# ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS (6.47.0)
# --------------------------------------------------------------------------- #


def _profile_body(**overrides):
    """Build one OpenAI-dialect body through a profile that carries a default."""

    from my_claude_code.core.anthropic.models import Message, MessagesRequest
    from my_claude_code.core.reasoning import ReasoningPolicy
    from my_claude_code.providers.openai_chat.profiles import OPENAI_CHAT_PROFILES
    from my_claude_code.providers.openai_chat.request_policy import (
        build_openai_chat_request_body,
    )

    profile = OPENAI_CHAT_PROFILES["kimi"]
    assert profile.request_policy.default_max_tokens is not None
    request = MessagesRequest(
        model="kimi-k2",
        messages=[Message(role="user", content="hi")],
    )
    with patch.dict("os.environ", overrides, clear=False):
        from my_claude_code.config.settings import get_settings

        get_settings.cache_clear()
        try:
            return build_openai_chat_request_body(
                request,
                reasoning=ReasoningPolicy.off(),
                policy=profile.request_policy,
            )
        finally:
            get_settings.cache_clear()


def test_the_last_resort_output_default_reaches_a_provider_profile() -> None:
    """The 81,920 in ~25 profile literals is now one operator-settable number.

    Read per request rather than captured when the profile table is built, so
    a dashboard save takes effect without a restart. This is the hop that
    proves it: the profile still says "I want a last resort", and the number it
    gets comes from Settings.
    """

    assert (
        _profile_body(ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS="4096")["max_tokens"] == 4096
    )


def test_a_zero_last_resort_output_default_sends_no_max_tokens() -> None:
    assert "max_tokens" not in _profile_body(ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS="0")


def test_the_shipped_last_resort_output_default_is_unchanged() -> None:
    from my_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS

    assert _settings(_env_file=None).anthropic_default_max_output_tokens == (
        ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
    )


# --------------------------------------------------------------------------- #
# REASONING_EFFORT_BUDGET_RATIOS (6.47.0)
# --------------------------------------------------------------------------- #


def test_the_shipped_ratios_are_todays_table_element_for_element() -> None:
    """The setting's default has to be exactly what the code used before it.

    Asserted elementwise rather than as a string so a reordering shows up as
    the effort it belongs to.
    """

    from my_claude_code.application.reasoning_budget import EFFORT_BUDGET_RATIOS
    from my_claude_code.core.reasoning import ReasoningEffort

    shipped = parse_effort_budget_ratios(
        _settings(_env_file=None).reasoning_effort_budget_ratios
    )
    assert len(shipped) == len(tuple(ReasoningEffort))
    for effort, ratio in zip(tuple(ReasoningEffort), shipped, strict=True):
        assert EFFORT_BUDGET_RATIOS[effort] == pytest.approx(ratio)


def test_the_operators_ratios_reach_the_budget_arithmetic() -> None:
    """One knob, one consumer: budget_for_effort's only dereference."""

    from my_claude_code.application.reasoning_budget import (
        budget_for_effort,
        effort_budget_ratios,
    )
    from my_claude_code.config.settings import get_settings
    from my_claude_code.core.reasoning import ReasoningEffort

    with patch.dict(
        "os.environ",
        {"REASONING_EFFORT_BUDGET_RATIOS": "0.10,0.10,0.10,0.10,0.10,0.10"},
        clear=False,
    ):
        get_settings.cache_clear()
        try:
            assert effort_budget_ratios()[ReasoningEffort.HIGH] == pytest.approx(0.10)
            # 100,000 * 0.10, well clear of both the answer floor and the
            # 1,024-token minimum, so the ratio is what decides.
            assert budget_for_effort(ReasoningEffort.HIGH, 100_000) == 10_000
        finally:
            get_settings.cache_clear()


@pytest.mark.parametrize(
    "value",
    [
        "0.10,0.20,0.50,0.80,0.95",
        "0.10,0.20,0.50,0.80,0.95,0.95,0.95",
        "0,0.20,0.50,0.80,0.95,0.95",
        "0.10,0.20,0.50,0.80,0.95,1",
        "0.10,0.20,0.50,0.80,0.95,1.5",
        "0.10,0.20,0.50,0.80,0.95,-0.1",
        "0.10,0.20,0.50,0.80,0.95,nope",
    ],
)
def test_a_ratio_ladder_that_cannot_be_walked_is_refused(value: str) -> None:
    with pytest.raises(ValueError):
        parse_effort_budget_ratios(value)


def test_a_decreasing_ratio_ladder_names_the_offending_pair() -> None:
    """effort_for_budget inverts the table, so order is arithmetic, not taste."""

    with pytest.raises(ValueError, match=r"0\.8 is followed by 0\.3"):
        parse_effort_budget_ratios("0.10,0.20,0.50,0.80,0.30,0.95")


def test_a_bad_ratio_ladder_is_refused_at_load() -> None:
    with pytest.raises(ValueError, match="REASONING_EFFORT_BUDGET_RATIOS"):
        _settings(_env_file=None, REASONING_EFFORT_BUDGET_RATIOS="0.5,0.5")


def test_a_cleared_ratio_ladder_restores_the_shipped_default() -> None:
    """``text`` fields are blank-tolerant on the admin write path, so blank has
    to be a value the server can start on."""

    from my_claude_code.config.constants import REASONING_EFFORT_BUDGET_RATIOS_DEFAULT

    resolved = _settings(_env_file=None, REASONING_EFFORT_BUDGET_RATIOS="")
    assert resolved.reasoning_effort_budget_ratios == (
        REASONING_EFFORT_BUDGET_RATIOS_DEFAULT
    )


# --------------------------------------------------------------------------- #
# MAX_OUTPUT_TOKENS_FLOOR above MAX_OUTPUT_TOKENS_CEILING (6.47.0)
# --------------------------------------------------------------------------- #


def test_a_floor_above_the_ceiling_warns_and_does_not_refuse_to_start(caplog) -> None:
    """A number typed on the dashboard must never become an outage.

    The ceiling is applied after the floor and lowers unconditionally, so the
    contradiction resolves itself; what it cannot do is explain itself, which
    is what the warning is for.
    """

    with caplog.at_level("WARNING"):
        resolved = _settings(
            _env_file=None,
            MAX_OUTPUT_TOKENS_FLOOR="65536",
            MAX_OUTPUT_TOKENS_CEILING="8192",
        )
    assert resolved.max_output_tokens_floor == 65_536
    assert resolved.max_output_tokens_ceiling == 8_192
    assert "MAX_OUTPUT_TOKENS_FLOOR" in caplog.text
    assert "inert" in caplog.text


def test_a_floor_under_the_ceiling_says_nothing(caplog) -> None:
    with caplog.at_level("WARNING"):
        _settings(_env_file=None, MAX_OUTPUT_TOKENS_FLOOR="8192")
    assert "inert" not in caplog.text


def test_a_lifted_ceiling_leaves_the_floor_alone(caplog) -> None:
    """0 on the ceiling is "no ceiling", which no floor can contradict."""

    with caplog.at_level("WARNING"):
        resolved = _settings(
            _env_file=None,
            MAX_OUTPUT_TOKENS_FLOOR="65536",
            MAX_OUTPUT_TOKENS_CEILING="0",
        )
    assert resolved.max_output_tokens_ceiling is None
    assert "inert" not in caplog.text


def test_the_opencode_client_identity_reaches_the_outbound_header_set() -> None:
    """The switch on the OpenCode card must change what leaves the process.

    Asserted through the settings accessor the provider layer actually calls,
    not by reading the field back: a field that validates and is never read is
    the failure mode this file exists to catch.
    """
    from my_claude_code.config import settings as settings_module
    from my_claude_code.providers.openai_chat.opencode_identity import (
        opencode_constant_headers,
    )

    for choice, expected in (("opencode", "opencode/"), ("mcc", "my-claude-code/")):
        chosen = _settings(OPENCODE_CLIENT_IDENTITY=choice)
        original = settings_module.get_settings
        settings_module.get_settings = _fixed(chosen)
        try:
            headers = opencode_constant_headers()
        finally:
            settings_module.get_settings = original
            settings_module.get_settings.cache_clear()
        assert headers["User-Agent"].startswith(expected)


def test_the_opencode_client_version_pin_reaches_the_user_agent() -> None:
    from my_claude_code.config import settings as settings_module
    from my_claude_code.providers.openai_chat.opencode_identity import (
        opencode_client_version,
    )

    chosen = _settings(OPENCODE_CLIENT_VERSION="9.9.9")
    original = settings_module.get_settings
    settings_module.get_settings = _fixed(chosen)
    try:
        assert opencode_client_version() == ("9.9.9", "operator")
    finally:
        settings_module.get_settings = original
        settings_module.get_settings.cache_clear()


def _run_survey(action: str) -> tuple[list[float], list[object]]:
    """Run the supervisor's start-time survey under one action, capturing it.

    A function rather than a loop body so each closure binds its own lists;
    ruff's B023 is right that a closure over a loop variable is a trap.
    """

    from my_claude_code.cli import commands

    settings = _settings(
        SERVER_STALE_SERVER_ACTION=action,
        SERVER_STALE_SESSION_SECONDS=1234.0,
    )
    budgets: list[float] = []
    stopped: list[object] = []

    def fake_observe(**kwargs):
        budgets.append(kwargs["stale_after_seconds"])
        return []

    def fake_stop(observations, **_kwargs):
        stopped.append(observations)
        return []

    with (
        patch.object(commands, "observe_servers", fake_observe),
        patch.object(commands, "stop_stale_servers", fake_stop),
        patch.object(commands, "report_servers", lambda *a, **k: None),
        patch.object(commands, "write_survey", lambda *a, **k: None),
        patch.object(commands, "threading") as threads,
    ):
        commands._survey_other_servers(settings)
        # The survey runs on a daemon thread; call the target directly so the
        # assertion is about the work, not about thread scheduling.
        threads.Thread.assert_called_once()
        assert threads.Thread.call_args.kwargs["daemon"] is True
        threads.Thread.call_args.kwargs["target"]()
    return budgets, stopped


def test_the_stale_session_budget_reaches_the_start_time_survey() -> None:
    """The dashboard number has to be the number the classifier is handed."""

    budgets, _ = _run_survey("report")
    assert budgets == [1234.0]


def test_report_is_the_default_and_stops_nothing() -> None:
    """The binding rule of 2026-09-11: MCC does not stop somebody's server.

    The consumer is a background thread in the supervisor, so nothing about a
    running server proves the field arrives -- and the cost of it not arriving
    is a server stopped when the operator never asked for one to be.
    """

    from my_claude_code.config.constants import SERVER_STALE_SERVER_ACTION_DEFAULT

    assert SERVER_STALE_SERVER_ACTION_DEFAULT == "report"
    _, stopped = _run_survey("report")
    assert stopped == []


def test_stop_is_what_turns_the_sweep_on() -> None:
    _, stopped = _run_survey("stop")
    assert len(stopped) == 1


def test_the_proxy_switch_bound_reaches_the_pool_that_spends_it(
    tmp_path, monkeypatch
) -> None:
    """A ceiling that stopped at the manifest would be worse than a literal.

    The dashboard would offer to bound how far one request walks a proxy chain,
    saving it would restart the server, and every chain would keep spending
    whatever its own card said. This is the hop that was missing in the release
    that shipped the page: a ``Settings`` field with no consumer, which is why
    the setting could not ship until there was a runtime to read it.
    """

    from my_claude_code.config.proxy_chains import (
        ProxyChain,
        ProxyChainEntry,
        ProxyChains,
        ProxyEndpoint,
        reset_proxy_chains_cache,
        save_proxy_chains,
    )
    from my_claude_code.providers.runtime.proxy_rotating import ProxyRotatingProvider

    path = tmp_path / "proxy_chains.json"
    monkeypatch.setattr(
        "my_claude_code.config.proxy_chains.proxy_chains_path", lambda: path
    )
    reset_proxy_chains_cache()
    save_proxy_chains(
        ProxyChains(
            proxies={
                "px_a": ProxyEndpoint(url="http://198.51.100.9:8080"),
                "px_b": ProxyEndpoint(url="http://198.51.100.10:8080"),
            },
            chains={
                "nvidia_nim": ProxyChain(
                    enabled=True,
                    entries=(
                        ProxyChainEntry(proxy="px_a"),
                        ProxyChainEntry(proxy="px_b"),
                        ProxyChainEntry(proxy=""),
                    ),
                    # The card asks for the maximum the range allows.
                    max_switches=5,
                )
            },
        ),
        path,
    )
    try:
        provider = create_provider(
            "nvidia_nim",
            Settings.model_validate(
                {"nvidia_nim_api_key": "k1", "PROXY_MAX_SWITCHES_PER_REQUEST": 1}
            ),
        )
        assert isinstance(provider, ProxyRotatingProvider)
        assert provider._max_switches == 1
    finally:
        reset_proxy_chains_cache()


# ---------------------------------------------------------------------------
# 7.24.0: six literals became settings. Each pair below is the promise that
# nothing moved -- the setting's shipped default IS the number the code used
# before it was settable -- read from the module that still holds that number
# rather than restated here, so the two cannot drift.
# ---------------------------------------------------------------------------


def test_the_promoted_proxy_knobs_default_to_what_the_code_already_used() -> None:
    from my_claude_code.api import admin_proxy_routes
    from my_claude_code.application import proxy_check, proxy_fetch, proxy_ingest

    settings = Settings.model_validate({})
    assert settings.proxy_check_timeout_seconds == (
        proxy_check.PROXY_CHECK_TIMEOUT_SECONDS
    )
    assert settings.proxy_check_max_concurrency == (
        proxy_check.PROXY_CHECK_MAX_CONCURRENCY
    )
    assert settings.proxy_feed_timeout_seconds == proxy_ingest.FEED_TIMEOUT_SECONDS
    assert settings.proxy_feed_max == admin_proxy_routes.PROXY_FEED_MAX
    assert settings.proxy_candidate_bulk_max == (
        admin_proxy_routes.PROXY_CANDIDATE_BULK_MAX
    )
    assert settings.proxy_fetch_persist_interval_seconds == (
        proxy_fetch.FETCH_PERSIST_INTERVAL_SECONDS
    )


def test_the_promoted_proxy_knobs_still_ship_the_7_23_0_literals() -> None:
    """The literal, written out once, so a change of default cannot be silent.

    The test above pins setting-to-module; this one pins module-to-history. A
    single edit that moved both would pass the first and fail this.
    """

    settings = Settings.model_validate({})
    assert settings.proxy_check_timeout_seconds == 10.0
    assert settings.proxy_check_max_concurrency == 4
    assert settings.proxy_feed_timeout_seconds == 15.0
    assert settings.proxy_feed_max == 20
    assert settings.proxy_candidate_bulk_max == 100
    assert settings.proxy_fetch_persist_interval_seconds == 5.0


def test_the_fetch_persist_interval_reaches_the_sweep() -> None:
    """The setting has to arrive at the loop that decides when to write."""

    import inspect

    from my_claude_code.application.proxy_fetch import run_fetch_pass, start_fetch

    for func in (run_fetch_pass, start_fetch):
        params = inspect.signature(func).parameters
        assert "persist_interval" in params, f"{func.__name__} cannot be told"
        assert "feed_timeout" in params, f"{func.__name__} cannot be told"

    source = inspect.getsource(run_fetch_pass)
    assert "waited >= persist_interval" in source, (
        "run_fetch_pass reads the module constant again instead of the value "
        "it was handed, so the setting would be a number that does nothing"
    )


def test_the_proxy_ladder_and_cooldown_pair_reach_the_engine() -> None:
    """7.32.0's three, plumbed the way 7.22.0 plumbed the credential pool.

    ``core`` may not import ``config``, and ``providers/runtime/proxy_rotating``
    -- which holds the imported reference to ``PROXY_TUNING`` and hands it to
    every engine it builds -- is invariant for this release. So the policy is
    built where ``Settings`` is and passed in, and the engine's own object is
    what moves. A field that never reached it would be a form that offers a
    ladder and benches on the old one.
    """

    from my_claude_code.core.proxy_rotation import (
        PROXY_COOLDOWN_MAX_SECONDS,
        PROXY_COOLDOWN_SECONDS_DEFAULT,
        PROXY_REACHABILITY,
        PROXY_REACHABILITY_TIERS,
        PROXY_TUNING,
        configure_proxy_rotation,
    )

    settings = _settings(
        PROXY_COOLDOWN_SECONDS=11.0,
        PROXY_COOLDOWN_MAX_SECONDS=22.0,
        PROXY_REACHABILITY_TIERS="5,10,20",
    )
    try:
        configure_proxy_rotation(
            cooldown_seconds=settings.proxy_cooldown_seconds,
            cooldown_max_seconds=settings.proxy_cooldown_max_seconds,
            reachability_tiers=parse_lockout_tiers(settings.proxy_reachability_tiers),
        )
        assert PROXY_TUNING.rate_limit_seconds == 11.0
        assert PROXY_TUNING.rate_limit_max_seconds == 22.0
        assert PROXY_TUNING.lockout_tiers == (5.0, 10.0, 20.0)
        assert PROXY_REACHABILITY.tiers == (5.0, 10.0, 20.0)
    finally:
        configure_proxy_rotation()
    assert PROXY_TUNING.rate_limit_seconds == PROXY_COOLDOWN_SECONDS_DEFAULT
    assert PROXY_TUNING.rate_limit_max_seconds == PROXY_COOLDOWN_MAX_SECONDS
    assert PROXY_REACHABILITY.tiers == PROXY_REACHABILITY_TIERS


def test_the_startup_path_is_what_calls_configure_proxy_rotation() -> None:
    """A function nobody calls is a setting that does nothing.

    Pinned on the source rather than by running startup: the call sits inside
    the readiness sequence, and its *ordering* is the load-bearing part -- the
    ladder has to be the operator's before the durable bench store is re-armed
    against it.
    """

    import inspect

    from my_claude_code.runtime import application

    source = inspect.getsource(application)
    assert "configure_proxy_rotation(" in source
    assert source.index("configure_proxy_rotation(\n") < source.index(
        "to_thread(arm_health_from_store"
    )


def test_the_catalogue_clocks_reach_their_readers() -> None:
    """Each accessor asks ``Settings`` rather than its module constant."""

    from my_claude_code.providers.runtime import litellm_prices, models_dev

    settings = _settings(
        MODELS_DEV_CACHE_TTL_SECONDS=111,
        MODELS_DEV_FETCH_TIMEOUT_SECONDS=12.0,
        LITELLM_CACHE_TTL_SECONDS=222,
        LITELLM_FETCH_TIMEOUT_SECONDS=13.0,
    )
    with patch.object(models_dev, "get_settings", _fixed(settings)):
        assert models_dev.models_dev_cache_ttl_seconds() == 111.0
        assert models_dev.models_dev_fetch_timeout_seconds() == 12.0
    with patch.object(litellm_prices, "get_settings", _fixed(settings)):
        assert litellm_prices.litellm_cache_ttl_seconds() == 222.0
        assert litellm_prices.litellm_fetch_timeout_seconds() == 13.0


def test_the_learned_fact_clocks_reach_the_store_per_fact() -> None:
    """Hot, not restart-required: the answer is asked for each fact."""

    from my_claude_code.providers.recovery import facts

    settings = _settings(
        STATED_FACT_TTL_SECONDS=100.0,
        INFERRED_FACT_TTL_SECONDS=200.0,
        WITHHELD_FACT_TTL_SECONDS=300.0,
    )
    with patch.object(facts, "get_settings", _fixed(settings)):
        assert facts.fact_ttl_seconds(facts.FACT_OUTPUT_CAP) == 100.0
        assert facts.fact_ttl_seconds(facts.FACT_RESPONSE_SURFACE) == 200.0
        assert facts.fact_ttl_seconds(facts.FACT_MODEL_WITHHELD) == 300.0
        # An unknown kind keeps the weaker of the two clocks, as it always did.
        assert facts.fact_ttl_seconds("not-a-kind") == 200.0

    # And the fact object itself reads through the same function, so a store
    # walking its rows sees the change on the next row rather than on restart.
    fact = facts.LearnedFact(
        provider_id="p",
        model_id="m",
        fact_kind=facts.FACT_OUTPUT_CAP,
        value=1,
        learned_at="2026-01-01T00:00:00+00:00",
        last_confirmed_at="2026-01-01T00:00:00+00:00",
        source=facts.SOURCE_REJECTION,
    )
    with patch.object(facts, "get_settings", _fixed(settings)):
        assert fact.ttl_seconds == 100.0


def test_describe_concurrency_reaches_the_adapter() -> None:
    """Built once, in the handler's constructor, from the handler's settings."""

    import inspect

    from my_claude_code.api.handlers import messages

    source = inspect.getsource(messages)
    assert "concurrency=settings.describe_concurrency" in source

    from my_claude_code.application.vision_describe import VisionDescribeAdapter

    # And the adapter really takes it, rather than reading the module constant
    # after being handed a number: the parameter is what the body uses.
    parameters = inspect.signature(VisionDescribeAdapter.__init__).parameters
    assert "concurrency" in parameters
    body = inspect.getsource(VisionDescribeAdapter.__init__)
    assert "self._concurrency = max(1, concurrency)" in body


def test_the_confirm_settings_reach_every_checker() -> None:
    """7.53.0's four settings arrive at the fetch, the routes and the re-prober."""

    import inspect

    from my_claude_code.api import admin_proxy_routes
    from my_claude_code.application.proxy_check import check_endpoints
    from my_claude_code.application.proxy_fetch import run_fetch_pass, start_fetch
    from my_claude_code.runtime import proxy_check_timer, proxy_feed_timer

    settings = Settings.model_validate({})
    assert settings.proxy_check_confirm_attempts == 3
    assert settings.proxy_check_confirm_spacing_seconds == 30.0
    assert settings.proxy_check_slow_ms == 3000
    assert settings.proxy_check_link_guard is True

    for func in (run_fetch_pass, start_fetch):
        params = inspect.signature(func).parameters
        for name in (
            "confirm_attempts",
            "confirm_spacing",
            "confirm_connect_timeout",
            "slow_ms",
            "link_guard",
        ):
            assert name in params, f"{func.__name__} cannot be told {name}"
    params = inspect.signature(check_endpoints).parameters
    assert "attempts" in params and "spacing" in params

    for module in (admin_proxy_routes, proxy_feed_timer):
        source = inspect.getsource(module)
        for attr in (
            "proxy_check_confirm_attempts",
            "proxy_check_confirm_spacing_seconds",
            "proxy_check_slow_ms",
            "proxy_check_link_guard",
            "proxy_connect_timeout_seconds",
        ):
            assert f"settings.{attr}" in source, f"{module.__name__} never reads {attr}"
    timer = inspect.getsource(proxy_check_timer)
    assert '"proxy_check_confirm_attempts"' in timer
    assert '"proxy_check_confirm_spacing_seconds"' in timer


def test_the_resort_interval_reaches_the_speed_order_writer() -> None:
    """7.56.0's PROXY_ORDER_RESORT_MINUTES: default 30, bounds 5-1440, read."""

    import inspect

    from pydantic import ValidationError

    from my_claude_code.api import admin_proxy_routes
    from my_claude_code.runtime import application as runtime_application

    assert Settings.model_validate({}).proxy_order_resort_minutes == 30
    assert (
        Settings.model_validate(
            {"PROXY_ORDER_RESORT_MINUTES": 90}
        ).proxy_order_resort_minutes
        == 90
    )
    for bad in (4, 1441):
        with pytest.raises(ValidationError):
            Settings.model_validate({"PROXY_ORDER_RESORT_MINUTES": bad})
    writer = inspect.getsource(admin_proxy_routes.commit_speed_order)
    assert '"proxy_order_resort_minutes"' in writer
    assert "resort_minutes=resort_minutes" in writer
    # The loop is handed the live Settings on every tick, not a snapshot.
    assert "ProxyOrderTimer(" in inspect.getsource(runtime_application)
    assert "lambda: self.settings" in inspect.getsource(
        runtime_application.ApplicationRuntime.__init__
    )


def test_the_proxy_keepalive_reaches_a_proxied_leg_and_nothing_else() -> None:
    """7.94.0's PROXY_KEEPALIVE_SECONDS: default 0, bounds 0-3600, read."""

    from pydantic import ValidationError

    from my_claude_code.providers.base import (
        ProviderConfig,
        ProxyChainPlan,
        ProxyLeg,
    )
    from my_claude_code.providers.runtime.factory import _create_single_provider

    assert Settings.model_validate({}).proxy_keepalive_seconds == 0.0
    for bad in (-1, 3601):
        with pytest.raises(ValidationError):
            Settings.model_validate({"PROXY_KEEPALIVE_SECONDS": bad})
    plan = ProxyChainPlan(
        legs=(
            ProxyLeg(url="http://203.0.113.7:8080", label="203.0.113.7:8080"),
            ProxyLeg(url="", label=""),
        ),
        policy="failover",
        on=frozenset(),
        scope="provider",
        max_switches=2,
    )
    chained = ProviderConfig(
        api_key="k", base_url="http://up.test/v1", proxy_chain=plan
    )
    for value, expected in ((None, None), (0, None), (60, 60.0)):
        env: dict[str, object] = {"nvidia_nim_api_key": "k"}
        if value is not None:
            env["PROXY_KEEPALIVE_SECONDS"] = value
        settings = Settings.model_validate(env)
        pool: Any = _create_single_provider(
            PROVIDER_CATALOG["nvidia_nim"], chained, settings
        )
        assert pool._pool.get(0)._config.http_keepalive_expiry == expected
        # The chain's Direct entry and its Direct fallback: never.
        assert pool._pool.get(1).leaf._config.http_keepalive_expiry is None
        assert pool._pool.get(2).leaf._config.http_keepalive_expiry is None
        # A provider with no chain, and a single fixed proxy: never.
        for config in (
            ProviderConfig(api_key="k", base_url="http://up.test/v1"),
            ProviderConfig(
                api_key="k",
                base_url="http://up.test/v1",
                proxy="http://203.0.113.9:8080",
            ),
        ):
            single: Any = _create_single_provider(
                PROVIDER_CATALOG["nvidia_nim"], config, settings
            )
            leaf = getattr(single, "leaf", single)
            assert leaf._config.http_keepalive_expiry is None


def test_the_recency_half_life_reaches_the_speed_order_writer_only() -> None:
    """7.94.0's PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES: default 0, 0-1440, read."""

    import inspect

    from pydantic import ValidationError

    from my_claude_code.api import admin_proxy_routes

    assert Settings.model_validate({}).proxy_order_recency_half_life_minutes == 0
    assert (
        Settings.model_validate(
            {"PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES": 10}
        ).proxy_order_recency_half_life_minutes
        == 10
    )
    for bad in (-1, 1441):
        with pytest.raises(ValidationError):
            Settings.model_validate({"PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES": bad})
    writer = inspect.getsource(admin_proxy_routes.commit_speed_order)
    assert '"proxy_order_recency_half_life_minutes"' in writer
    assert "recency_half_life_seconds=recency_half_life_seconds" in writer
    # The page's speed readout and "Pause all but the fastest" never read it.
    for reader in (
        admin_proxy_routes.commit_pause_all_but_fastest,
        admin_proxy_routes._speed,
    ):
        assert "recency" not in inspect.getsource(reader)


@pytest.mark.asyncio
@pytest.mark.parametrize(("value", "held"), [("0", 0), ("5", 5 * 1024 * 1024)])
async def test_the_media_store_cap_reaches_the_row_the_writer_trims_by(
    monkeypatch, value: str, held: int
) -> None:
    """7.68.0's MEDIA_STORE_MAX_MB: the capture hands it to the writer, in bytes."""

    written: list[RequestRecord] = []
    monkeypatch.setattr(RequestLogStore, "enqueue", lambda _store, r: written.append(r))
    settings = Settings.model_validate({"MEDIA_STORE_MAX_MB": value})
    capture = MediaCapture(
        settings,
        request_id="req-cap",
        endpoint="/v1/images/generations",
        request=MediaRequest(
            operation="image_generate", rail=MediaRail.IMAGE, model=""
        ),
        headers={},
    )
    await capture.finish("success", outputs=MediaOutputs())
    (record,) = written
    assert record.media_store_max_bytes == held


@pytest.mark.parametrize(("value", "refused"), [("0", False), ("1", True)])
def test_the_upload_limit_reaches_the_media_upload_check(
    value: str, refused: bool
) -> None:
    """7.95.0's MEDIA_UPLOAD_MAX_MB: read per request by every media door."""

    settings = Settings.model_validate({"MEDIA_UPLOAD_MAX_MB": value})
    upload = MediaUpload(
        field="file",
        filename="clip.wav",
        content_type="audio/wav",
        size=2 * 1024 * 1024,
        sha256="0" * 64,
        file=io.BytesIO(),
    )
    if not refused:
        media_routes._check_upload_sizes(settings, (upload,))
        return
    with pytest.raises(ExecutionFailure) as raised:
        media_routes._check_upload_sizes(settings, (upload,))
    assert raised.value.status_code == 413
    assert "MEDIA_UPLOAD_MAX_MB (1 MB)" in raised.value.message


@pytest.mark.parametrize(("value", "inline"), [(None, False), ("true", True)])
def test_the_undownloadable_switch_reaches_the_gemini_image_request(
    monkeypatch, value: str | None, inline: bool
) -> None:
    """7.68.0's MEDIA_FALLBACK_ON_UNDOWNLOADABLE: read per request by the IMAGE branch."""

    built: list[MediaRequest] = []

    async def serve(_request: Any, _services: Any, media_request: MediaRequest, **_):
        built.append(media_request)
        return Response(status_code=204)

    monkeypatch.setattr(gemini_media_routes, "_serve", serve)
    values = {} if value is None else {"MEDIA_FALLBACK_ON_UNDOWNLOADABLE": value}
    body = {
        "contents": [{"role": "user", "parts": [{"text": "a kite"}]}],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }
    with TestClient(create_test_app(Settings.model_validate(values))) as client:
        image = client.post("/v1beta/models/m:generateContent", json=body)
        speech = client.post(
            "/v1beta/models/m:generateContent",
            json={**body, "generationConfig": {"responseModalities": ["AUDIO"]}},
        )
    assert (image.status_code, speech.status_code) == (204, 204)
    assert [request.inline_urls for request in built] == [inline, False]


@pytest.mark.parametrize(("value", "bound"), [(None, True), ("false", False)])
def test_the_openrouter_live_switch_reaches_the_runtime_rung(
    value: str | None, bound: bool
) -> None:
    """7.84.0's MODEL_METADATA_OPENROUTER_LIVE: read from the generation's settings."""

    from my_claude_code.providers.runtime.openrouter_catalogue import (
        openrouter_live_cache_path,
        write_openrouter_live_cache,
    )
    from my_claude_code.runtime.provider_manager import ProviderRuntimeManager

    write_openrouter_live_cache(
        [{"id": "acme/model", "supported_parameters": []}],
        openrouter_live_cache_path(),
    )
    values = {} if value is None else {"MODEL_METADATA_OPENROUTER_LIVE": value}
    manager = ProviderRuntimeManager(Settings.model_validate(values))
    assert (manager.openrouter_live_catalogue() is not None) is bound


@pytest.mark.parametrize(("value", "ttl"), [(None, None), ("30", "1h"), ("3", "5m")])
def test_the_prompt_cache_lifetime_reaches_the_anthropic_body(
    value: str | None, ttl: str | None
) -> None:
    """7.104.0's PROMPT_CACHE_TTL_OPUS: Settings -> the door's stamp -> the body.

    The door stamps the route's ask (``stamp_prompt_cache_ask``, called by all
    four doors), the first-party Anthropic provider adapts it to the host's
    lifetimes, and the builder writes it. Nothing set writes nothing.
    """

    from my_claude_code.application.prompt_cache import stamp_prompt_cache_ask
    from my_claude_code.config.prompt_cache_lifetimes import prompt_cache_family_for
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
    from my_claude_code.providers.anthropic_messages.provider import (
        AnthropicMessagesProvider,
    )
    from my_claude_code.providers.anthropic_messages.request import (
        build_anthropic_messages_body,
    )
    from my_claude_code.providers.base import ProviderConfig
    from tests.providers.support import passthrough_rate_limiter

    values = {} if value is None else {"PROMPT_CACHE_TTL_OPUS": value}
    request = MessagesRequest.model_validate(
        {
            "model": "claude-opus-5-5",
            "max_tokens": 100,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "hi",
                            "cache_control": {"type": "ephemeral", "ttl": "1h"},
                        }
                    ],
                }
            ],
        }
    )
    stamp_prompt_cache_ask(Settings.model_validate(values), request)
    provider = AnthropicMessagesProvider(
        ProviderConfig(api_key="sk-ant-api03-test", base_url="https://x.invalid/v1"),
        provider_name="ANTHROPIC",
        rate_limiter=passthrough_rate_limiter(),
        provider_id="anthropic",
        prompt_cache_family=prompt_cache_family_for("anthropic"),
    )
    body = build_anthropic_messages_body(
        request,
        reasoning=DEFAULT_REASONING_POLICY,
        prompt_cache=provider._prompt_cache_choice(request),
    )

    marker = body["messages"][0]["content"][0]["cache_control"]
    assert marker["ttl"] == (ttl or "1h")
    assert (request.prompt_cache_ask is None) is (value is None)


@pytest.mark.parametrize("value", [None, "true", "false"])
def test_the_parallel_tool_calls_setting_reaches_both_responses_senders(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.15.0's RESPONSES_PARALLEL_TOOL_CALLS, from ``Settings`` to the wire.

    Two senders, one value: the ChatGPT subscription's own builder and the
    shared Responses transport OpenCode Zen/Go are served on. A setting that
    reached one of them would leave half the Responses traffic on the old
    hard-coded ``false`` -- and the dashboard would say otherwise.

    Read through ``get_settings`` and the cache the admin save clears, which
    is the hop that makes the setting hot: the value is resolved when the body
    is built, not when the provider was constructed.
    """

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.chatgpt_oauth.conversion import (
        build_chatgpt_oauth_request_body,
    )
    from my_claude_code.providers.openai_chat import (
        OPENAI_CHAT_PROFILES,
        create_openai_chat_provider,
    )
    from tests.providers.support import passthrough_rate_limiter

    expected = True if value is None else value == "true"
    if value is None:
        monkeypatch.delenv("RESPONSES_PARALLEL_TOOL_CALLS", raising=False)
    else:
        monkeypatch.setenv("RESPONSES_PARALLEL_TOOL_CALLS", value)
    config_settings.get_settings.cache_clear()
    try:
        request = MessagesRequest.model_validate(
            {
                "model": "gpt-5.6-terra",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        chatgpt = build_chatgpt_oauth_request_body(
            request, reasoning=DEFAULT_REASONING_POLICY
        )
        provider = create_openai_chat_provider(
            "opencode",
            ProviderConfig(api_key="sk-test", base_url="https://opencode.ai/zen/v1"),
            passthrough_rate_limiter(),
            profile=OPENAI_CHAT_PROFILES["opencode"],
        )
        shared, _headers = provider._responses.build_body(
            request, reasoning=DEFAULT_REASONING_POLICY, max_output_tokens=64
        )
    finally:
        config_settings.get_settings.cache_clear()

    assert chatgpt["parallel_tool_calls"] is expected
    assert shared["parallel_tool_calls"] is expected


@pytest.mark.parametrize("value", [None, "true", "false"])
def test_the_carrier_replay_setting_reaches_both_responses_senders(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.16.0's RESPONSES_CARRIER_REPLAY, from ``Settings`` to the wire.

    Two senders, one value, and the value *is* the switch: the setting decides
    whether an origin is built at all, and the origin decides whether the
    builder runs a carrier pass. So the observable is the ``reasoning`` item
    the body carries -- present with the setting on and the history carrying a
    matching envelope, absent with it off.

    The setting is read by the *provider* (``_replay_origin`` /
    ``replay_origin``), immediately before the body is built, not by the pure
    builders -- which is what makes it hot: a dashboard save reaches the next
    request with no restart and no provider rebuild. Both readers are exercised
    here, and the shared transport's is followed all the way to the body.
    """

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.openai_responses import (
        ReplayOrigin,
        connection_id,
        encode_carrier,
    )
    from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.chatgpt_oauth.provider import ChatGPTOAuthProvider
    from my_claude_code.providers.openai_chat import create_openai_chat_provider
    from my_claude_code.providers.openai_chat.profiles import OPENAI_CHAT_PROFILES
    from tests.providers.support import passthrough_rate_limiter

    # 8.16.2 flipped the shipped default to on, so "unset" now means on. The
    # three cases stay: unset (the default), explicit true, explicit false.
    expected = True if value is None else value == "true"
    if value is None:
        monkeypatch.delenv("RESPONSES_CARRIER_REPLAY", raising=False)
    else:
        monkeypatch.setenv("RESPONSES_CARRIER_REPLAY", value)
    config_settings.get_settings.cache_clear()
    try:
        shared_origin = ReplayOrigin(
            provider="opencode",
            protocol="responses",
            endpoint="https://opencode.ai/zen/v1",
            connection=connection_id("sk-test"),
            model="gpt-5.6-terra",
        )
        item = {
            "id": "rs_1",
            "type": "reasoning",
            "status": "completed",
            "summary": [],
            "content": [],
            "encrypted_content": "opaque-payload",
        }
        carrier = encode_carrier(shared_origin, item)
        assert carrier is not None

        request = MessagesRequest.model_validate(
            {
                "model": "gpt-5.6-terra",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": [{"type": "redacted_thinking", "data": carrier}],
                    },
                    {"role": "user", "content": "again"},
                ],
            }
        )
        provider = create_openai_chat_provider(
            "opencode",
            ProviderConfig(api_key="sk-test", base_url="https://opencode.ai/zen/v1"),
            passthrough_rate_limiter(),
            profile=OPENAI_CHAT_PROFILES["opencode"],
        )
        shared, _headers = provider._responses.build_body(
            request,
            reasoning=DEFAULT_REASONING_POLICY,
            max_output_tokens=64,
        )
        chatgpt = ChatGPTOAuthProvider(
            ProviderConfig(
                api_key="test_token",
                base_url="https://chatgpt.com/backend-api",
                rate_limit=10,
                rate_window=60,
                max_concurrency=5,
            ),
            rate_limiter=passthrough_rate_limiter(),
        )
        chatgpt_origin = chatgpt._replay_origin(None, "gpt-5.6-terra")
    finally:
        config_settings.get_settings.cache_clear()

    shared_kinds = [entry.get("type") for entry in shared["input"]]
    assert ("reasoning" in shared_kinds) is expected
    assert (chatgpt_origin is not None) is expected


@pytest.mark.parametrize("value", [None, "true", "false"])
def test_the_plaintext_replay_setting_reaches_both_responses_senders(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.17.0's RESPONSES_PLAINTEXT_REPLAY, from ``Settings`` to the wire.

    Two senders, one value, and the value decides whether the plaintext pass
    runs at all. The observable is the summary-only ``reasoning`` item the body
    carries -- present with the setting on and the history carrying readable
    text, absent with it off -- on **both** Responses doors.

    The setting is read by the *provider* (``_plaintext_replay`` /
    ``plaintext_replay``), immediately before the body is built, not by the pure
    builders -- which is what makes it hot: a dashboard save reaches the next
    request with no restart and no provider rebuild. Both readers are exercised
    here, and the shared transport's is followed all the way to the body.

    The three cases stay as the carrier's do: unset (the shipped default, which
    is on), explicit true, explicit false.
    """

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.reasoning import DEFAULT_REASONING_POLICY
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.chatgpt_oauth.provider import ChatGPTOAuthProvider
    from my_claude_code.providers.openai_chat import create_openai_chat_provider
    from my_claude_code.providers.openai_chat.profiles import OPENAI_CHAT_PROFILES
    from tests.providers.support import passthrough_rate_limiter

    # 8.17.0 ships the default on, so "unset" now means on.
    expected = True if value is None else value == "true"
    if value is None:
        monkeypatch.delenv("RESPONSES_PLAINTEXT_REPLAY", raising=False)
    else:
        monkeypatch.setenv("RESPONSES_PLAINTEXT_REPLAY", value)
    config_settings.get_settings.cache_clear()
    try:
        request = MessagesRequest.model_validate(
            {
                "model": "gpt-5.6-terra",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "thinking",
                                "thinking": "a readable plan",
                                "signature": "sig",
                            }
                        ],
                    },
                    {"role": "user", "content": "again"},
                ],
            }
        )
        provider = create_openai_chat_provider(
            "opencode",
            ProviderConfig(api_key="sk-test", base_url="https://opencode.ai/zen/v1"),
            passthrough_rate_limiter(),
            profile=OPENAI_CHAT_PROFILES["opencode"],
        )
        shared, _headers = provider._responses.build_body(
            request,
            reasoning=DEFAULT_REASONING_POLICY,
            max_output_tokens=64,
        )
        chatgpt = ChatGPTOAuthProvider(
            ProviderConfig(
                api_key="test_token",
                base_url="https://chatgpt.com/backend-api",
                rate_limit=10,
                rate_window=60,
                max_concurrency=5,
            ),
            rate_limiter=passthrough_rate_limiter(),
        )
        chatgpt_plaintext = chatgpt._plaintext_replay("gpt-5.6-terra")
        shared_plaintext = provider._responses.plaintext_replay("gpt-5.6-terra")
    finally:
        config_settings.get_settings.cache_clear()

    shared_items = [
        entry for entry in shared["input"] if entry.get("type") == "reasoning"
    ]
    assert bool(shared_items) is expected
    assert chatgpt_plaintext is expected
    assert shared_plaintext is expected
    if expected:
        # The item is the summary shape, on the real sender's real body.
        assert shared_items == [
            {
                "type": "reasoning",
                "summary": [{"type": "summary_text", "text": "a readable plan"}],
            }
        ]
    else:
        import json

        assert "a readable plan" not in json.dumps(shared)


@pytest.mark.parametrize("value", [None, "true", "false"])
def test_the_structured_reasoning_setting_reaches_the_chat_hook(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.20.0's CHAT_STRUCTURED_REASONING, from ``Settings`` to the stream.

    The setting is read by the *provider hook*, per delta, so a dashboard save
    reaches the next request with no restart and no provider rebuild. The
    observable is the ``redacted_thinking`` block a signature-bearing detail
    produces: present with the setting on, absent with it off. The profile
    declaration that decides whether the hook runs at all is a separate fact,
    pinned in ``tests/contracts/test_structured_reasoning_stream.py``.

    The three cases are the carrier's: unset (the shipped default, which is
    off), explicit true, explicit false.
    """

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.streaming import AnthropicStreamLedger
    from my_claude_code.providers.openai_chat.reasoning_details import (
        iter_reasoning_detail_events,
    )

    expected = value == "true"
    if value is None:
        monkeypatch.delenv("CHAT_STRUCTURED_REASONING", raising=False)
    else:
        monkeypatch.setenv("CHAT_STRUCTURED_REASONING", value)
    config_settings.get_settings.cache_clear()
    try:
        detail = {"type": "reasoning.text", "text": "plan", "signature": "SIG"}
        ledger = AnthropicStreamLedger("msg_contract", "m")
        events = list(
            iter_reasoning_detail_events(
                {"reasoning_details": [detail]},
                ledger,
                native_reasoning=None,
                structured=config_settings.configured_chat_structured_reasoning(),
            )
        )
    finally:
        config_settings.get_settings.cache_clear()

    assert ("redacted_thinking" in "".join(events)) is expected
    # The readable text reaches the client exactly once either way.
    assert "plan" in "".join(events)


def test_the_tool_argument_bound_reaches_the_reply_tally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """8.20.1's REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS, from ``Settings`` to the tally.

    The bound is read once per request and rides the wire trace into every
    reply tally started under it -- so a dashboard save reaches the next
    request with no restart, and ``core`` still imports no ``config``. The
    observable is the class a call of a fixed size is given: over the bound
    with a small one, ordinary with a large one.
    """

    from my_claude_code.api import request_capture as request_capture_module
    from my_claude_code.core.anthropic.models import Message, MessagesRequest
    from my_claude_code.core.wire_capture import start_response_shape

    # The store is the only thing standing between this test and a database;
    # ``enabled`` is "a store was resolved", so a stand-in is enough.
    monkeypatch.setattr(
        request_capture_module, "store_from_settings", lambda settings: object()
    )
    # ``Settings(field=…)`` kwargs are silently dropped behind the alias, so
    # the env name is what this builds from (III.3).
    settings = Settings.model_validate({"REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS": "32"})
    capture = request_capture_module.build_capture(
        settings,
        MessagesRequest(
            model="m",
            max_tokens=16,
            messages=[Message(role="user", content="hi")],
        ),
        request_id="req-bound",
        endpoint="/v1/messages",
        protocol="anthropic",
    )
    assert capture.enabled

    shape = start_response_shape()
    assert shape is not None
    shape.note_tool_call("Bash", "x" * 33)

    entry = shape.payload()["tool_calls"]["largest"][0]
    assert entry["class"] == "over_bound"
    assert entry["parsed"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "true", "false"])
async def test_the_chatgpt_oauth_session_affinity_setting_reaches_the_wire(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.28.0's CHATGPT_OAUTH_SESSION_AFFINITY, from ``Settings`` to the wire."""
    import json

    import httpx

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.client_fingerprint import install_fingerprint
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.chatgpt_oauth.provider import ChatGPTOAuthProvider
    from tests.providers.support import passthrough_rate_limiter

    expected = True if value is None else value == "true"
    if value is None:
        monkeypatch.delenv("CHATGPT_OAUTH_SESSION_AFFINITY", raising=False)
    else:
        monkeypatch.setenv("CHATGPT_OAUTH_SESSION_AFFINITY", value)
    config_settings.get_settings.cache_clear()
    captured: list[tuple[dict[str, str], dict[str, object]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (dict(request.headers), json.loads(request.content.decode("utf-8")))
        )

        async def _sse() -> Any:
            yield b'data: {"type":"response.completed","response":{}}\n\n'

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(),
        )

    try:
        provider = ChatGPTOAuthProvider(
            ProviderConfig(
                api_key="test_token",
                base_url="https://chatgpt.com/backend-api",
                rate_limit=10,
                rate_window=60,
                max_concurrency=5,
            ),
            rate_limiter=passthrough_rate_limiter(),
        )
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        install_fingerprint({"x-claude-code-session-id": "contract-root-session"})
        request = MessagesRequest.model_validate(
            {
                "model": "gpt-5.6-terra",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        _ = [chunk async for chunk in provider.stream_response(request)]
    finally:
        install_fingerprint(None)
        config_settings.get_settings.cache_clear()

    assert len(captured) == 1
    headers, body = captured[0]
    assert ("prompt_cache_key" in body) is expected
    assert ("thread-id" in headers) is expected
    assert ("x-client-request-id" in headers) is expected
    assert (headers["session-id"] != provider._session_id) is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("provider_id", ["mistral", "mistral_vibe"])
@pytest.mark.parametrize("value", [None, "true", "false"])
async def test_the_mistral_prompt_cache_affinity_setting_reaches_the_wire(
    provider_id: str, value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.29.0's MISTRAL_PROMPT_CACHE_AFFINITY, from ``Settings`` to the wire."""
    import json

    import httpx

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.client_fingerprint import install_fingerprint
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.mistral import MistralProvider
    from tests.providers.support import passthrough_rate_limiter

    expected = value == "true"
    if value is None:
        monkeypatch.delenv("MISTRAL_PROMPT_CACHE_AFFINITY", raising=False)
    else:
        monkeypatch.setenv("MISTRAL_PROMPT_CACHE_AFFINITY", value)
    config_settings.get_settings.cache_clear()
    captured: list[tuple[dict[str, str], dict[str, object]]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            (
                {k.lower(): v for k, v in request.headers.items()},
                json.loads(request.content.decode("utf-8")),
            )
        )

        async def _sse() -> Any:
            yield (
                b'data: {"id":"c1","object":"chat.completion.chunk",'
                b'"created":0,"model":"devstral-small-latest",'
                b'"choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},'
                b'"finish_reason":"stop"}]}\n\n'
                b"data: [DONE]\n\n"
            )

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(),
        )

    try:
        provider = MistralProvider(
            ProviderConfig(
                api_key="test_mistral_key",
                base_url="https://api.mistral.ai/v1",
                rate_limit=10,
                rate_window=60,
                max_concurrency=5,
            ),
            rate_limiter=passthrough_rate_limiter(),
            provider_id=provider_id,
        )
        provider._client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(_handler)
        )
        install_fingerprint({"x-claude-code-session-id": "contract-mistral-root"})
        request = MessagesRequest.model_validate(
            {
                "model": "devstral-small-latest",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        _ = [chunk async for chunk in provider.stream_response(request)]
    finally:
        install_fingerprint(None)
        config_settings.get_settings.cache_clear()

    assert len(captured) == 1
    headers, body = captured[0]
    assert ("prompt_cache_key" in body) is expected
    assert ("x-affinity" in headers) is expected
    if expected:
        assert body["prompt_cache_key"] == headers["x-affinity"]
        assert str(body["prompt_cache_key"]).startswith("mcc-aff-")
        assert len(str(body["prompt_cache_key"])) == 40


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("value", "expected_tier"),
    [
        (None, None),
        ("", None),
        ("priority", "priority"),
        ("fast", "priority"),
    ],
)
async def test_the_chatgpt_oauth_service_tier_setting_reaches_the_wire(
    value: str | None, expected_tier: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.42.0's CHATGPT_OAUTH_SERVICE_TIER, from ``Settings`` to the wire."""
    import json

    import httpx

    from my_claude_code.config import settings as config_settings
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.chatgpt_oauth.provider import ChatGPTOAuthProvider
    from tests.providers.support import passthrough_rate_limiter

    if value is None:
        monkeypatch.delenv("CHATGPT_OAUTH_SERVICE_TIER", raising=False)
    else:
        monkeypatch.setenv("CHATGPT_OAUTH_SERVICE_TIER", value)
    config_settings.get_settings.cache_clear()
    captured: list[dict[str, object]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))

        async def _sse() -> Any:
            yield b'data: {"type":"response.completed","response":{}}\n\n'

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(),
        )

    try:
        provider = ChatGPTOAuthProvider(
            ProviderConfig(
                api_key="test_token",
                base_url="https://chatgpt.com/backend-api",
                rate_limit=10,
                rate_window=60,
                max_concurrency=5,
            ),
            rate_limiter=passthrough_rate_limiter(),
        )
        provider._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        request = MessagesRequest.model_validate(
            {
                "model": "gpt-6-luna",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        _ = [chunk async for chunk in provider.stream_response(request)]
    finally:
        monkeypatch.delenv("CHATGPT_OAUTH_SERVICE_TIER", raising=False)
        config_settings.get_settings.cache_clear()

    assert len(captured) == 1
    assert captured[0].get("service_tier") == expected_tier


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "true", "false"])
async def test_the_commandcode_session_identity_setting_reaches_the_wire(
    value: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """8.88.0's COMMANDCODE_SESSION_IDENTITY, from ``Settings`` to all 3 doors."""
    import json

    import httpx

    from my_claude_code.application.model_metadata import (
        ProviderModelDeclaration,
        ProviderModelInfo,
    )
    from my_claude_code.config import settings as config_settings
    from my_claude_code.config.provider_catalog import COMMANDCODE_DEFAULT_BASE
    from my_claude_code.core.anthropic.models import MessagesRequest
    from my_claude_code.core.client_family import client_family_scope
    from my_claude_code.core.client_fingerprint import install_fingerprint
    from my_claude_code.providers.base import ProviderConfig
    from my_claude_code.providers.commandcode.client import CommandCodeProvider
    from my_claude_code.providers.model_listing import set_declared_endpoints_snapshot
    from tests.providers.support import passthrough_rate_limiter

    expected = True if value is None else value == "true"
    if value is None:
        monkeypatch.delenv("COMMANDCODE_SESSION_IDENTITY", raising=False)
    else:
        monkeypatch.setenv("COMMANDCODE_SESSION_IDENTITY", value)
    config_settings.get_settings.cache_clear()

    def _sse(body: bytes) -> httpx.Response:
        async def _gen() -> Any:
            yield body

        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_gen(),
        )

    def _chat_sse() -> httpx.Response:
        events = [
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": "deepseek/deepseek-v4.1-flash",
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "content": "ok"}}
                ],
            },
            {
                "id": "c1",
                "object": "chat.completion.chunk",
                "model": "deepseek/deepseek-v4.1-flash",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
            },
        ]
        text = (
            "".join(f"data: {json.dumps(item)}\n\n" for item in events)
            + "data: [DONE]\n\n"
        )
        return _sse(text.encode("utf-8"))

    def _responses_sse() -> httpx.Response:
        events = [
            {
                "type": "response.created",
                "response": {
                    "id": "resp_1",
                    "model": "deepseek/deepseek-v4.1-flash",
                    "status": "in_progress",
                },
            },
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                },
            },
            {
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "ok",
            },
            {
                "type": "response.completed",
                "response": {
                    "id": "resp_1",
                    "model": "deepseek/deepseek-v4.1-flash",
                    "status": "completed",
                    "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
                },
            },
        ]
        text = "".join(
            f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in events
        )
        return _sse(text.encode("utf-8"))

    def _messages_sse() -> httpx.Response:
        frames = [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": "claude-sonnet-4-6",
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 3, "output_tokens": 1},
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "ok"},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
            {"type": "message_stop"},
        ]
        text = "".join(
            f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in frames
        )
        return _sse(text.encode("utf-8"))

    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(
            {
                "path": request.url.path,
                "headers": {k.lower(): v for k, v in request.headers.items()},
            }
        )
        if request.url.path.endswith("/responses"):
            return _responses_sse()
        if request.url.path.endswith("/messages"):
            return _messages_sse()
        return _chat_sse()

    def _provider() -> CommandCodeProvider:
        return CommandCodeProvider(
            ProviderConfig(
                api_key="test_commandcode_key",
                base_url=COMMANDCODE_DEFAULT_BASE,
                rate_limit=10,
                rate_window=60,
                max_concurrency=5,
                retry_attempts=1,
                early_retry_attempts=1,
                commit_holdback_seconds=0,
            ),
            rate_limiter=passthrough_rate_limiter(),
        )

    def _request(model: str) -> MessagesRequest:
        return MessagesRequest.model_validate(
            {
                "model": model,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )

    try:
        install_fingerprint({"x-claude-code-session-id": "contract-cc-root"})
        # Door 1: Chat Completions (no declared endpoints -> Chat).
        provider = _provider()
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        provider._openai._client._client = mock_http
        _ = [
            chunk
            async for chunk in provider.stream_response(
                _request("deepseek/deepseek-v4.1-flash")
            )
        ]
        await provider.cleanup()
        await mock_http.aclose()
        # Door 2: Responses (the model's published endpoint).
        set_declared_endpoints_snapshot(
            {
                "commandcode": (
                    ProviderModelInfo(
                        model_id="deepseek/deepseek-v4.1-flash",
                        declared=ProviderModelDeclaration(endpoints=("/responses",)),
                    ),
                )
            }
        )
        provider = _provider()
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        provider._openai._responses._client = mock_http
        with client_family_scope("messages"):
            _ = [
                chunk
                async for chunk in provider.stream_response(
                    _request("deepseek/deepseek-v4.1-flash")
                )
            ]
        await provider.cleanup()
        await mock_http.aclose()
        # Door 3: Messages (the native claude-* delegate).
        provider = _provider()
        mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        provider._anthropic._client = mock_http
        _ = [
            chunk
            async for chunk in provider.stream_response(_request("claude-sonnet-4-6"))
        ]
        await provider.cleanup()
        await mock_http.aclose()
    finally:
        install_fingerprint(None)
        set_declared_endpoints_snapshot(None)
        config_settings.get_settings.cache_clear()

    assert [entry["path"] for entry in captured] == [
        "/provider/v1/chat/completions",
        "/provider/v1/responses",
        "/provider/v1/messages",
    ]
    values = [entry["headers"].get("commandcode-session-id") for entry in captured]
    assert all(item is not None for item in values) is expected
    if expected:
        assert len(set(values)) == 1
        assert values[0].startswith("mcc-aff-")
        assert len(values[0]) == 40
    else:
        assert all(item is None for item in values)
