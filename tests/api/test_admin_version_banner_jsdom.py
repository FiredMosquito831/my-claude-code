"""R11 / owner Q14: the update banner appears on its own once the server's
background release refresh lands, and the automatic re-reads stay bounded.

Scenario: ``MCC_JSDOM_SCENARIO=version_banner`` (``admin_jsdom_version_banner.mjs``)
run through ``tests/api/admin_jsdom_harness.mjs``.

``test_jsdom_ci_contract.py`` finds the modules that drive a jsdom harness by
looking for the harness's own file name in them, so ``tests/api/admin_jsdom_version_banner.mjs``
is spelled out here: that is what puts this module in the ``jsdom`` CI job
rather than in the pytest job's ignore list hole. The file also reads
``MCC_CI`` (through ``_run`` and the phrase below), which is the switch that
turns a missing node or jsdom into a failure instead of a skip on CI.

What is proved, on a manual clock with the version routes stubbed and no real
time passing:

* the first read is still cache-first; while ``latest`` is unknown the page
  says "Checking for the latest release…" -- never "up to date" -- and the
  update button stays off;
* a later automatic re-read of ``GET /admin/api/version`` -- after the
  background refresh landed -- paints "Update available: v9.0.0" with no
  reload and no click;
* the re-reads are bounded: short first delays, backoff capped at 5 s, ten
  reads at most, and they stop the moment a result or an error is known
  (none in the next ten minutes, and none after the bound with the feed still
  cold); the six-hour release-cache TTL re-arms exactly one fresh read;
* a hidden tab sends no version read; a non-leader tab sends none either; a
  tab that becomes the polling tab again re-reads at once;
* a failed manual check says "Could not check for updates: ..." and never
  "Already up to date"; "Already up to date" survives only for a check that
  established a latest release with nothing newer;
* the upgrade reconnect's cold answer (same version, ``latest: null``) paints
  no out-of-date banner and no up-to-date claim; a later automatic re-read may
  show the newer release.
"""

import pytest

from tests.api.test_admin_static_jsdom import _run

pytestmark = pytest.mark.xdist_group("admin_static_jsdom")


@pytest.fixture(scope="module")
def version_banner() -> dict:
    return _run(MCC_JSDOM_SCENARIO="version_banner")


def test_version_banner_runs_clean(version_banner) -> None:
    assert version_banner["fatal"] is None
    assert version_banner["scriptErrors"] == []
    assert version_banner["consoleErrors"] == []
    assert version_banner["clockErrors"] == []


def test_version_banner_appears_when_the_background_refresh_lands(
    version_banner,
) -> None:
    cold = version_banner["cold"]
    # Cache-first first read came back `latest: null`: explicit checking state,
    # never a false "up to date", update button off.
    assert "Checking for the latest release" in cold["banner"]
    assert "Update available" not in cold["banner"]
    assert "up to date" not in cold["banner"].lower()
    assert "Checking for the latest release" in cold["panel"]
    assert cold["updateDisabled"] is True
    # The initial read plus the first automatic probe of the same endpoint.
    assert cold["gets"] == 2

    landed = version_banner["landed"]
    # No reload, no click: the page's own re-read landed the answer.
    assert "Update available: v9.0.0" in landed["banner"]
    assert "Update now" in landed["banner"]
    assert landed["updateDisabled"] is False
    assert "Latestv9.0.0" in landed["panel"]
    assert landed["newGets"] == 1
    [probe] = landed["gets"]
    assert probe["url"] == "/admin/api/version"
    assert probe["latest"] == "9.0.0"


def test_version_poller_is_bounded_and_stops_once_known(version_banner) -> None:
    # Once the result is known there is not one further read in ten minutes.
    assert version_banner["afterKnown"]["newGets"] == 0
    # The six-hour release-cache TTL re-arms one fresh read -- and only then.
    rearm = version_banner["ttlRearm"]
    assert rearm["newGets"] == 1
    six_hours_ms = 6 * 60 * 60 * 1000
    assert six_hours_ms <= rearm["firstAfterMs"] <= six_hours_ms + 10_000
    assert "Update available: v9.0.0" in rearm["banner"]
    assert version_banner["ttlRearmStopped"]["newGets"] == 0
    # The feed comes back cold: the bounded schedule runs, backs off (short
    # first delays, capped at 5 s) and then stops for good -- never a forever
    # poll, and nothing after the bound.
    bounded = version_banner["unknownBounded"]
    assert bounded["newGets"] == 10
    gaps = bounded["gaps"]
    assert gaps[0] == 2000 and gaps[1] == 3000
    assert max(gaps) == 5000
    assert gaps == sorted(gaps)
    assert "Checking for the latest release" in bounded["banner"]
    assert version_banner["unknownStopped"]["newGets"] == 0


def test_version_poller_pauses_hidden_and_for_leader(version_banner) -> None:
    # A hidden tab sends nothing...
    assert version_banner["hidden"]["newGets"] == 0
    # ...and a tab that is shown again, as the polling tab, catches up at once.
    assert version_banner["shown"]["newGets"] == 1
    # A non-leader tab sends nothing (within the leader's lease)...
    assert version_banner["nonLeader"]["newGets"] == 0
    # ...and when the leader resigns it re-reads at once.
    assert version_banner["leaderAgain"]["newGets"] == 1
    [again] = version_banner["leaderAgain"]["gets"]
    assert again["url"] == "/admin/api/version"


def test_check_for_updates_does_not_say_up_to_date_on_error(version_banner) -> None:
    messages = version_banner["messages"]
    failed = messages["failed"]
    assert failed["message"] == "Could not check for updates: Could not reach GitHub"
    assert "Already up to date" not in failed["message"]
    assert "Could not check for updates: Could not reach GitHub" in failed["panel"]
    assert failed["updateDisabled"] is True
    # A check that came back with no latest has not established "up to date".
    cold = messages["cold"]
    assert cold["message"] == "Could not check for updates."
    assert "Already up to date" not in cold["message"]
    # Only a check that reported a latest release with nothing newer says it.
    current = messages["current"]
    assert current["message"] == "Already up to date"
    assert current["updateDisabled"] is True
    newer = messages["newer"]
    assert newer["message"] == "Update available: v9.0.0"
    assert newer["updateDisabled"] is False


def test_upgrade_reconnect_does_not_false_report_current(version_banner) -> None:
    reconnect = version_banner["upgradeReconnect"]
    assert reconnect["upgraded"] is True
    assert "Updated and restarted on v8.0.1" in reconnect["message"]
    # The new process answered cold (current = 8.0.1, latest: null): no
    # out-of-date banner and no up-to-date claim -- an explicit checking state.
    lowered = reconnect["banner"].lower()
    assert "update available" not in lowered
    assert "already up to date" not in lowered
    assert "up to date" not in lowered
    assert "Checking for the latest release" in reconnect["banner"]
    assert "Currentv8.0.1" in reconnect["panel"]
    assert "Latest—" in reconnect["panel"]
    # The reconnect loop polled until the new version answered.
    reachable = [entry["current"] for entry in reconnect["gets"]]
    assert reachable[:2] == ["8.0.0", "8.0.1"]

    # A later automatic re-read may -- and does -- show a newer release.
    later = version_banner["upgradeLater"]
    assert "Update available: v9.0.0" in later["banner"]
    assert later["updateDisabled"] is False
    assert "Updated and restarted on v8.0.1" in later["message"]


def test_a_stopped_poller_is_not_rearmed_by_an_in_flight_tick(
    version_banner,
) -> None:
    """PR557-C3: Check clicked while a recheck tick is in flight.

    ``stop()`` only cleared the timer; the in-flight tick used to reschedule
    from ``intervalMs()`` after its answer, so a 2 s timer re-armed during the
    manual check and a stray GET fired. With the paused flag the tick honours
    the stop, and the normal restart after the check re-arms the schedule.
    """

    stopped = version_banner["stopDuringInFlight"]
    assert stopped["getsInFlight"] == 1
    assert stopped["checkDone"] is False
    assert stopped["strayWhileCheckPending"] == 0
    assert stopped["message"] == "Update available: v9.0.0"
    assert "Update available: v9.0.0" in stopped["banner"]
    assert stopped["restartGets"] >= 1


_ZERO_CLAIMS = [
    "No provider activity in this range.",
    "No harness activity in this range.",
    "No per-key data yet.",
    "No errors in this range.",
    "No upstream retries recorded in this range.",
    "No request fell back to another model in this window.",
    "No request was diverted to a vision model in this window.",
    "No optimization rules are registered.",
    "No provider traffic recorded yet.",
]


def test_computing_payload_sub_tables_say_counting_not_zero_state(
    version_banner,
) -> None:
    """PR557-C4: option-A payloads paint the computing state, not zero claims."""

    computing = version_banner["computingPayload"]
    for table in computing["tables"].values():
        assert "Still counting this breakdown" in table
        for claim in _ZERO_CLAIMS:
            assert claim not in table
    assert "counting" in computing["cards"]
    assert "0.0%" not in computing["cards"]
    assert "Still counting the optimisation rules" in computing["rules"]
    assert "No optimization rules are registered." not in computing["rules"]
    assert "Still counting cache effectiveness" in computing["cache"]
    assert "No provider traffic recorded yet." not in computing["cache"]
    assert "still being computed" in computing["kpis"]
    assert "Still computing the optimiser ledger" in computing["scope"]

    zero = version_banner["zeroState"]
    assert (
        "No provider activity in this range." in zero["tables"]["reqProviderBreakdown"]
    )
    assert "No harness activity in this range." in zero["tables"]["reqHarnessBreakdown"]
    assert "No per-key data yet." in zero["tables"]["reqKeyBreakdown"]
    assert "No errors in this range." in zero["tables"]["reqTopErrors"]
    assert (
        "No upstream retries recorded in this range."
        in zero["tables"]["reqUpstreamStatuses"]
    )
    assert (
        "No request fell back to another model in this window."
        in zero["tables"]["reqFallbackRoutes"]
    )
    assert (
        "No request was diverted to a vision model in this window."
        in zero["tables"]["reqDivertedRoutes"]
    )
    assert "No optimization rules are registered." in zero["rules"]
    assert "No provider traffic recorded yet." in zero["cache"]
