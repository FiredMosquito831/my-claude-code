/**
 * R11 / owner Q14: the update banner appears on its own once the server's
 * background release refresh lands, the automatic re-reads are bounded and
 * stop once a result or an error is known, a hidden tab and a non-leader tab
 * send no version read, a failed manual check never says "Already up to date",
 * and the reconnect after an upgrade never paints a false out-of-date banner.
 *
 * Scenario: MCC_JSDOM_SCENARIO=version_banner (this file). Every timer runs on
 * a manual clock, no real time passes, and `/admin/api/version`,
 * `/admin/api/version/check` and `/admin/api/version/upgrade` are answered by
 * this scenario while every other route goes to the main harness's own stub.
 * Every version request is recorded with its full URL, method and clock time.
 */
import { ChannelBus, ManualClock, installVisibility } from "./admin_jsdom_pause_polls.mjs";

const START = Date.UTC(2026, 9, 1, 9, 0, 0);
const clone = (value) =>
  value === undefined ? undefined : JSON.parse(JSON.stringify(value));
const POLL_CHANNEL_NAME = "mcc-admin-polls";

export function prepareVersionBannerScenario({ window, ROUTES }) {
  const clock = new ManualClock(START);
  const bus = new ChannelBus(clock);
  clock.install(window, "tab");
  window.BroadcastChannel = bus.classFor("tab");
  const setHidden = installVisibility(window);

  // The page's load() waits on claude-settings; the main payload's shape makes
  // the last step of load() throw (see admin_jsdom_pause_polls.mjs).
  ROUTES["/admin/api/claude-settings"] = {
    status: { state: "unset" },
    targets: [],
    default_path: "",
  };

  const VERSION = {
    // What GET /admin/api/version answers when its scripted queue is empty:
    // "unknown" is the cache-first cold answer (latest: null, no error).
    mode: "unknown",
    current: "8.0.0",
    queue: [],
    check: null,
    upgrade: null,
    gets: [],
    // Phase J (PR557-C3): a pending promise a version GET or POST /check waits
    // on, so a tick can be in flight when a manual check starts.
    holdGet: null,
    holdCheck: null,
  };

  const respond = (status, data, busy) => ({
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? "OK" : "Internal Server Error",
    headers: {
      get: (name) =>
        String(name).toLowerCase() === "x-mcc-busy" && busy ? "1" : null,
    },
    json: async () => clone(data),
    text: async () => JSON.stringify(data),
  });

  const aborted = (signal) =>
    new Promise((_resolve, reject) => {
      if (!signal) return;
      const fail = () => {
        const error = new Error("The operation was aborted.");
        error.name = "AbortError";
        reject(error);
      };
      if (signal.aborted) fail();
      else signal.addEventListener("abort", fail);
    });

  const original = window.fetch;

  function versionPayload() {
    if (VERSION.queue.length) return VERSION.queue.shift();
    if (VERSION.mode === "unknown") {
      return {
        current: VERSION.current,
        latest: null,
        update_available: false,
        checked_at: null,
      };
    }
    return {
      current: VERSION.current,
      latest: "9.0.0",
      update_available: true,
      checked_at: START / 1000 + Math.round(clock.elapsed() / 1000),
    };
  }

  async function answer(url, path, method, body, options) {
    if (path === "/admin/api/version" && method === "GET") {
      const payload = versionPayload();
      VERSION.gets.push({
        t: clock.elapsed(),
        url: String(url),
        current: payload.current,
        latest: payload.latest ?? null,
        error: payload.error || null,
      });
      if (VERSION.holdGet) await VERSION.holdGet;
      return respond(200, payload, false);
    }
    if (path === "/admin/api/version/check" && method === "POST") {
      if (VERSION.holdCheck) await VERSION.holdCheck;
      return respond(200, clone(VERSION.check), false);
    }
    if (path === "/admin/api/version/upgrade" && method === "POST") {
      return respond(200, clone(VERSION.upgrade), false);
    }
    const response = await original(url, options);
    const data = await response.json();
    return respond(response.status || 200, data, false);
  }

  window.fetch = async function fetchStub(url, options = {}) {
    const full = String(url);
    const path = full.split("?")[0];
    const method = String(options.method || "GET").toUpperCase();
    let body = null;
    if (options.body) {
      try {
        body = JSON.parse(options.body);
      } catch {
        body = String(options.body);
      }
    }
    const response = await Promise.race([
      answer(full, path, method, body, options),
      aborted(options.signal),
    ]);
    return response;
  };

  const text = (id) =>
    (window.document.getElementById(id)?.textContent || "")
      .replace(/\s+/g, " ")
      .trim();
  const bannerText = () => text("versionBanners");
  const panelText = () => text("versionDetails");
  const messageText = () => text("messageArea");
  const updateDisabled = () =>
    Boolean(window.document.getElementById("versionUpdateButton")?.disabled);
  const getsSince = (mark) => VERSION.gets.slice(mark);
  const deferred = () => {
    let resolve;
    const promise = new Promise((done) => {
      resolve = done;
    });
    return { promise, resolve };
  };

  async function run(scriptErrors, consoleErrors) {
    const out = {};

    // ---- phase A: cold start. The first read is cache-first (latest: null);
    // the page says it is still checking, never that it is up to date, and the
    // update button is off while unknown.
    await clock.advance(2500);
    out.cold = {
      banner: bannerText(),
      panel: panelText(),
      updateDisabled: updateDisabled(),
      gets: VERSION.gets.length,
    };

    // ---- phase B: the server's background refresh lands on a later re-read.
    // The banner appears with no reload and no click.
    const markB = VERSION.gets.length;
    VERSION.mode = "known";
    await clock.advance(4000);
    const afterB = bannerText();
    out.landed = {
      banner: afterB,
      panel: panelText(),
      updateDisabled: updateDisabled(),
      newGets: getsSince(markB).length,
      gets: getsSince(markB),
    };

    // ---- phase C: a conclusive result stops the re-reads (no poll in the
    // next ten minutes).
    const markC = VERSION.gets.length;
    await clock.advance(600000);
    out.afterKnown = { newGets: getsSince(markC).length };

    // ---- phase D: the six-hour release-cache TTL re-arms one fresh read;
    // with the feed known again it lands and the re-reads stop again.
    VERSION.queue.push({
      current: "8.0.0",
      latest: "9.0.0",
      update_available: true,
      checked_at: 1790000000,
    });
    const markD = VERSION.gets.length;
    await clock.advance(6 * 60 * 60 * 1000 + 3000);
    const dGets = getsSince(markD);
    out.ttlRearm = {
      newGets: dGets.length,
      firstAfterMs: dGets.length ? dGets[0].t : null,
      banner: bannerText(),
    };
    const markD2 = VERSION.gets.length;
    await clock.advance(600000);
    out.ttlRearmStopped = { newGets: getsSince(markD2).length };

    // ---- phase E: the TTL read answers cold (still unknown): the bounded
    // schedule runs (ten reads at most, short first delays, backoff capped at
    // 5 s) and then stops for good -- never a forever poll.
    VERSION.mode = "unknown";
    const markE = VERSION.gets.length;
    await clock.advance(6 * 60 * 60 * 1000 + 120000);
    const eGets = getsSince(markE);
    out.unknownBounded = {
      newGets: eGets.length,
      gaps: eGets.slice(1).map((entry, index) => entry.t - eGets[index].t),
      banner: bannerText(),
    };
    const markE2 = VERSION.gets.length;
    await clock.advance(600000);
    out.unknownStopped = { newGets: getsSince(markE2).length };

    // ---- phase F: hidden tab sends nothing; a visible leader re-reads at
    // once (the manual check below returns the cold answer, re-arming the
    // schedule, and the tab is hidden immediately after it).
    VERSION.check = {
      current: "8.0.0",
      latest: null,
      update_available: false,
      checked_at: null,
    };
    await window.eval("checkForUpdates(document.getElementById('versionCheckButton'))");
    out.checkUnknownMessage = messageText();
    const markHidden = VERSION.gets.length;
    setHidden(true);
    await clock.advance(30000);
    out.hidden = { newGets: getsSince(markHidden).length };
    setHidden(false);
    await clock.advance(1500);
    out.shown = { newGets: getsSince(markHidden).length, gets: getsSince(markHidden) };

    // ---- phase G: a non-leader tab sends nothing; when the leader resigns
    // this tab takes over and re-reads at once (within the lease window).
    const channel = bus.members.find(
      (member) => member.owner === "tab" && member.name === POLL_CHANNEL_NAME,
    );
    channel.deliver({
      type: "claim",
      id: "zz-other-tab",
      at: 9000000000000 + clock.elapsed(),
      usage: false,
    });
    const markNoLead = VERSION.gets.length;
    await clock.advance(3000);
    out.nonLeader = {
      newGets: getsSince(markNoLead).length,
    };
    channel.deliver({ type: "resign", id: "zz-other-tab" });
    await clock.advance(500);
    out.leaderAgain = {
      newGets: getsSince(markNoLead).length,
      gets: getsSince(markNoLead),
    };

    // ---- phase H: the manual check never claims "Already up to date" unless
    // it actually established it.
    const messages = {};
    const checks = {
      failed: {
        error: "Could not reach GitHub",
        current: "8.0.0",
        latest: null,
        update_available: false,
      },
      cold: { current: "8.0.0", latest: null, update_available: false },
      current: {
        current: "8.0.0",
        latest: "8.0.0",
        update_available: false,
        checked_at: 1790000000,
      },
      newer: {
        current: "8.0.0",
        latest: "9.0.0",
        update_available: true,
        checked_at: 1790000000,
      },
    };
    for (const [label, payload] of Object.entries(checks)) {
      VERSION.mode = "unknown";
      VERSION.check = payload;
      await window.eval("checkForUpdates(document.getElementById('versionCheckButton'))");
      messages[label] = {
        message: messageText(),
        banner: bannerText(),
        panel: panelText(),
        updateDisabled: updateDisabled(),
      };
    }

    // ---- phase I: the reconnect after an upgrade. The old server answers,
    // then the new process answers cold (current = the installed version,
    // latest: null). That must not paint an out-of-date banner or claim the
    // page is up to date; a later automatic re-read may show a newer release.
    VERSION.mode = "unknown";
    VERSION.current = "8.0.0";
    VERSION.queue = [
      { current: "8.0.0", latest: null, update_available: false },
      {
        current: "8.0.1",
        latest: null,
        update_available: false,
        checked_at: null,
        dashboard_reconnect_timeout_seconds: 120,
      },
    ];
    VERSION.upgrade = {
      ok: true,
      installed_version: "8.0.1",
      message: "Update installed; restarting...",
      log: [],
    };
    const markerBeforeUpgrade = VERSION.gets.length;
    let upgraded = false;
    const upgradePromise = window
      .eval(
        "runVersionUpgrade(document.getElementById('versionUpdateButton'))",
      )
      .then(() => {
        upgraded = true;
      });
    for (let step = 0; step < 200 && !upgraded; step += 1) {
      await clock.advance(250);
    }
    await upgradePromise;
    VERSION.current = "8.0.1";
    out.upgradeReconnect = {
      upgraded,
      message: messageText(),
      banner: bannerText(),
      panel: panelText(),
      gets: VERSION.gets.slice(markerBeforeUpgrade),
    };
    VERSION.mode = "known";
    await clock.advance(4000);
    out.upgradeLater = {
      banner: bannerText(),
      panel: panelText(),
      message: messageText(),
      updateDisabled: updateDisabled(),
    };

    // ---- phase J (PR557-C3): a recheck tick already in flight when the user
    // clicks Check must not re-arm a timer behind the manual action. The
    // check's own stop() must survive the in-flight tick's reschedule: no
    // stray GET may fire while the check is pending. Afterwards the normal
    // restart (trackVersionState) re-arms the bounded schedule.
    VERSION.mode = "unknown";
    VERSION.check = { current: "8.0.0", latest: null, update_available: false };
    await window.eval("checkForUpdates(document.getElementById('versionCheckButton'))");
    const markJ = VERSION.gets.length;
    const holdGet = deferred();
    VERSION.holdGet = holdGet.promise;
    await clock.advance(1000); // the bounded schedule's first recheck is due
    const getsInFlight = VERSION.gets.length - markJ;
    const holdCheck = deferred();
    VERSION.holdCheck = holdCheck.promise;
    VERSION.check = {
      current: "8.0.0",
      latest: "9.0.0",
      update_available: true,
      checked_at: 1790000000,
    };
    let checkDone = false;
    const checkPromise = window
      .eval("checkForUpdates(document.getElementById('versionCheckButton'))")
      .then(() => {
        checkDone = true;
      });
    const markReleased = VERSION.gets.length;
    holdGet.resolve(); // the in-flight recheck GET answers (generation mismatch)
    VERSION.holdGet = null;
    await clock.advance(15000); // the check is still pending: no stray GET
    out.stopDuringInFlight = {
      getsInFlight,
      strayWhileCheckPending: VERSION.gets.length - markReleased,
      checkDone,
    };
    holdCheck.resolve();
    VERSION.holdCheck = null;
    await checkPromise;
    out.stopDuringInFlight.message = messageText();
    out.stopDuringInFlight.banner = bannerText();
    // Normal restart re-arms: a cold check answer leaves the state unknown,
    // so trackVersionState restarts the bounded schedule and a read arrives.
    VERSION.mode = "unknown";
    VERSION.check = { current: "8.0.0", latest: null, update_available: false };
    await window.eval("checkForUpdates(document.getElementById('versionCheckButton'))");
    const markRestart = VERSION.gets.length;
    await clock.advance(1500);
    out.stopDuringInFlight.restartGets = VERSION.gets.length - markRestart;

    // ---- phase K (PR557-C4): the option-A computing payload paints the
    // computing state in every sub-table, never a zero-state claim; a real
    // zero state still shows the zero message.
    const COMPUTING = {
      enabled: true,
      computing: true,
      refreshing: true,
      stale: true,
      computed_at: null,
      counting: true,
    };
    const ZERO = {
      enabled: true,
      total: 0,
      success: 0,
      error: 0,
      cancelled: 0,
      by_provider: [],
      by_model: [],
      by_key: [],
      by_harness: [],
      top_errors: [],
      upstream_statuses: [],
      fallback_routes: [],
      diverted_routes: [],
      series: [],
      harness_labels: {},
    };
    const containerText = (id) =>
      (window.document.getElementById(id)?.textContent || "")
        .replace(/\s+/g, " ")
        .trim();
    const subTables = [
      "reqProviderBreakdown",
      "reqHarnessBreakdown",
      "reqKeyBreakdown",
      "reqTopErrors",
      "reqUpstreamStatuses",
      "reqFallbackRoutes",
      "reqDivertedRoutes",
    ];
    const textOf = (ids) =>
      Object.fromEntries(ids.map((id) => [id, containerText(id)]));
    ROUTES["/admin/api/requests/stats"] = COMPUTING;
    ROUTES["/admin/api/requests/optimization-stats"] = { ...COMPUTING };
    await window.eval("loadRequestsView()");
    await window.eval("loadOptimizerView({ force: true })");
    out.computingPayload = {
      tables: textOf(subTables),
      cards: containerText("reqStatsCards"),
      rules: containerText("optRules"),
      cache: containerText("optCache"),
      kpis: containerText("optKpis"),
      scope: containerText("optLedgerScope"),
    };
    ROUTES["/admin/api/requests/stats"] = ZERO;
    ROUTES["/admin/api/requests/optimization-stats"] = {
      enabled: true,
      series_days: 14,
      total_requests: 0,
      answered_locally: 0,
      tokens_saved: 0,
      rules: [],
    };
    await window.eval("loadRequestsView()");
    await window.eval("loadOptimizerView({ force: true })");
    out.zeroState = {
      tables: textOf(subTables),
      rules: containerText("optRules"),
      cache: containerText("optCache"),
    };

    out.messages = messages;
    out.scriptErrors = [...scriptErrors];
    out.consoleErrors = [...consoleErrors];
    out.clockErrors = clock.errors;
    return out;
  }

  // The harness passes the error sinks to run(); this closure keeps the same
  // signature as the other scenarios.
  return {
    run: (errors) => run(errors.scriptErrors, errors.consoleErrors),
    setHidden,
  };
}
