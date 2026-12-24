/**
 * The adaptive-polling scenario (F-FE-2): the dashboard's own timers on a
 * manual clock, one tab, a manual visibility state and a one-member
 * BroadcastChannel stand-in.
 *
 * F-FE-2a (proxy fetch watcher): the sweep status is read through
 * `createPoller` -- 1.5 s cadence while running, nothing while the tab is
 * hidden and an immediate read when it is shown again, a held answer never
 * overlapped, an error or a busy answer doubles the wait up to the cap and a
 * clean answer resets it, and a poll whose payload is byte-identical to the
 * last rendered one skips the whole `renderProxying()` rebuild -- while the
 * request the page sends is the same GET it always sent.
 *
 * Every request is recorded with its full URL, method, clock time, how many
 * of that route this tab had out at once, and how it ended.
 */
import { JSDOM, VirtualConsole } from "jsdom";
import {
  ChannelBus,
  ManualClock,
  deferred,
  installVisibility,
  prepareTabWindow,
} from "./admin_jsdom_pause_polls.mjs";

const START = Date.UTC(2026, 9, 1, 9, 0, 0);
const clone = (value) => (value === undefined ? value : JSON.parse(JSON.stringify(value)));

export function prepareAdaptivePollScenario({ window, html, script, ROUTES }) {
  const clock = new ManualClock(START);
  const bus = new ChannelBus(clock);
  const LOG = [];
  const STATUS = "/admin/api/proxy-chains/ingest/status";
  const INFLIGHT = "/admin/api/requests/in-flight";
  const BACKFILL = "/admin/api/requests/origin-backfill";
  const SEARCH_INDEX = "/admin/api/requests/search-index";
  const AGENT_INSTALLS = "/admin/api/agent-installs";
  const AGENT_JOB = "/admin/api/agent-installs/jobs/job-1";

  /* A one-member channel, as a real browser has: the tab leads itself, and
   * hiding it resigns so showing it claims and kicks the pollers at once. */
  clock.install(window, "tab");
  window.BroadcastChannel = bus.classFor("tab");
  const setHidden = installVisibility(window);

  // The page's load() waits on claude-settings; the main payload's shape
  // makes the last step of load() throw (see admin_jsdom_pause_polls.mjs).
  ROUTES["/admin/api/claude-settings"] = {
    status: { state: "unset" },
    targets: [],
    default_path: "",
  };
  const proxyBase = clone(ROUTES["/admin/api/proxy-chains"]);

  const SERVER = {
    fetch: {
      job: "fetch_adaptive",
      state: "running",
      provider: "nvidia_nim",
      provider_name: "NVIDIA NIM",
      detail: "",
      at: "2026-10-01T09:00:00Z",
      elapsed_seconds: 0,
      stopping: false,
      feeds_total: 2,
      feeds_read: 2,
      feeds: [],
      total: 100,
      tested: 0,
      working: 0,
      slow: 0,
      flaky: 0,
      dead: 0,
      confirmed_dead: 0,
      refused: 0,
      offered: 0,
      corroborated: 0,
      persisted: 0,
      confirming: 0,
      confirm_attempts: 0,
      concurrency: 0,
      concurrency_mode: "",
      concurrency_requested: 0,
      concurrency_summary: "",
      concurrency_note: "",
      check_depth: "tls",
      paused: false,
      pause_detail: "",
    },
    statusHold: null,
    statusFail: null,
    holds: new Map(),
    fails: new Map(),
    busy: false,
    inflightRows: 0,
    modelsAlt: false,
    backfill: {
      enabled: true,
      running: true,
      scanned: 1500,
      filled: 1421,
      started_at: 1790000000,
      finished_at: null,
      error: null,
      completed_at: null,
      through_rowid: 1500,
      harnesses: ["claude"],
    },
    searchIndex: {
      enabled: true,
      available: true,
      state: "running",
      percent: 12.5,
      eta_seconds: 600,
      coverage: { rows: 480, covered: 60 },
    },
    agentJob: { running: true, polls: 0 },
  };

  const statusPayload = () => {
    const body = clone(proxyBase);
    body.fetch = clone(SERVER.fetch);
    return body;
  };

  const inflightAnswer = (url) => {
    const limit = Number(new URL(url, "http://127.0.0.1").searchParams.get("limit")) || 200;
    const rows = Array.from({ length: Math.min(SERVER.inflightRows, limit) }, (_, index) => ({
      id: `req_${String(index + 1).padStart(4, "0")}`,
      started_at: START / 1000 + index,
      started_at_mono: 1000 + index,
      elapsed_ms: 2000,
      endpoint: "/v1/messages",
      protocol: "anthropic",
      stream: true,
      harness: "claude",
      requested_model: "claude-fable-5.1",
      tier: "fable",
      tier_source: "model",
      attempt_index: 0,
      provider: "p1",
      model_ref: "p1/f2-bunny",
      phase: "streaming",
      phase_since: 1000 + index,
      phase_elapsed_ms: 1000,
      describe_hops: 0,
      observed: true,
      last_chunk_age_s: 0.5,
      waited_s: 0,
    }));
    return {
      enabled: true,
      total: SERVER.inflightRows,
      shown: rows.length,
      truncated: rows.length < SERVER.inflightRows,
      reaped: 0,
      now_mono: 5000,
      rows,
    };
  };

  const respond = (status, data, busy) => ({
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? "OK" : "Internal Server Error",
    headers: {
      get: (name) => (String(name).toLowerCase() === "x-mcc-busy" && busy ? "1" : null),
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

  async function answer(url, path, method, body, options) {
    const hold = SERVER.statusHold;
    if (hold && path === STATUS) await hold.promise;
    const pathHold = SERVER.holds.get(path);
    if (pathHold) await pathHold.promise;
    if (path === STATUS) {
      if (SERVER.statusFail) return respond(500, { detail: SERVER.statusFail }, false);
      return respond(200, statusPayload(), SERVER.busy);
    }
    if (path === INFLIGHT) return respond(200, inflightAnswer(url), SERVER.busy);
    const pathFail = SERVER.fails.get(path);
    if (pathFail) return respond(500, { detail: pathFail }, false);
    if (path === "/admin/api/requests/origin-backfill") {
      if (method === "POST") SERVER.backfill.running = true;
      return respond(200, clone(SERVER.backfill), false);
    }
    if (path === "/admin/api/requests/search-index") {
      return respond(200, clone(SERVER.searchIndex), false);
    }
    if (path === "/admin/api/requests/search-index/build") {
      SERVER.searchIndex.state = "running";
      return respond(200, clone(SERVER.searchIndex), false);
    }
    if (path === "/admin/api/requests/search-index/pause") {
      SERVER.searchIndex.state = "paused";
      return respond(200, clone(SERVER.searchIndex), false);
    }
    if (path === "/admin/api/model-admin") {
      const response = await original(url, options);
      const data = await response.json();
      if (SERVER.modelsAlt && Array.isArray(data.providers)) {
        // F-FE-2d: a second payload with different provider ids and refs, so
        // the lookup index is proven to rebuild when modelsState.data changes.
        data.providers = data.providers.map((provider) => ({
          ...provider,
          provider_id: `alt-${provider.provider_id}`,
          models: (provider.models || []).map((model) => ({
            ...model,
            model_ref: `alt-${model.model_ref}`,
          })),
        }));
      }
      return respond(200, data, false);
    }
    if (path === "/admin/api/agent-installs") {
      return respond(
        200,
        {
          agents: [],
          job: SERVER.agentJob.running
            ? { target: "gemini_cli", job_id: "job-1", stage: "running" }
            : null,
        },
        false,
      );
    }
    if (path === "/admin/api/agent-installs/jobs/job-1") {
      SERVER.agentJob.polls += 1;
      const running = SERVER.agentJob.running;
      return respond(
        200,
        {
          job_id: "job-1",
          target: "gemini_cli",
          stage: running ? "running" : "done",
          running,
          lines: [`poll ${SERVER.agentJob.polls}`],
          cursor: SERVER.agentJob.polls,
          result: running ? null : { status: "done", message: "installed" },
          log_path: "C:/scratch/agent-installs/job-1.log",
        },
        false,
      );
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
    const entry = {
      tab: "tab",
      t: clock.elapsed(),
      url: full,
      path,
      method,
      body,
      end: null,
      outcome: "pending",
    };
    entry.concurrent =
      LOG.filter(
        (other) => other.tab === "tab" && other.path === path && other.outcome === "pending",
      ).length + 1;
    LOG.push(entry);
    try {
      const response = await Promise.race([
        answer(full, path, method, body, options),
        aborted(options.signal),
      ]);
      entry.outcome = response.ok ? "ok" : `http ${response.status}`;
      entry.busy = Boolean(
        response.headers &&
          typeof response.headers.get === "function" &&
          response.headers.get("x-mcc-busy") === "1",
      );
      return response;
    } catch (error) {
      entry.outcome = error && error.name === "AbortError" ? "aborted" : "error";
      throw error;
    } finally {
      entry.end = clock.elapsed();
    }
  };

  const since = (mark, path) =>
    LOG.slice(mark).filter((entry) => (path ? entry.path === path : true));
  const brief = (entries) =>
    entries.map((entry) => ({
      t: entry.t,
      end: entry.end,
      method: entry.method,
      url: entry.url,
      concurrent: entry.concurrent,
      outcome: entry.outcome,
      busy: Boolean(entry.busy),
    }));
  const nav = (view) =>
    window.document.querySelector(`.nav-link[data-view="${view}"]`).click();

  async function run({ scriptErrors, consoleErrors }) {
    const out = {};
    await clock.advance(2500);
    out.loadUrls = since(0).map((entry) => `${entry.method} ${entry.url}`);

    /* ---------------------------------------- F-FE-2a: proxy fetch watcher */
    window.eval(`
      window.__renderProxyingCalls = 0;
      window.__origRenderProxying = renderProxying;
      renderProxying = function (...args) {
        window.__renderProxyingCalls += 1;
        return window.__origRenderProxying.apply(this, args);
      };
    `);
    nav("proxying");
    await clock.advance(250);
    const rendersAfterLoad = window.__renderProxyingCalls;
    out.proxyAttach = {
      statusRequests: since(0, STATUS).map((entry) => entry.url),
      renderedOnce: rendersAfterLoad,
    };

    // Steady progress, then a status payload that does not change: the poller
    // asks on its 1.5 s cadence and the page is NOT rebuilt.
    window.__renderProxyingCalls = 0;
    let mark = LOG.length;
    await clock.advance(6000);
    const steady = since(mark, STATUS);
    out.proxySteady = {
      requests: brief(steady),
      gaps: steady.slice(1).map((entry, index) => entry.t - steady[index].t),
      renders: window.__renderProxyingCalls,
    };

    // The counter moves: the next poll rebuilds once, with the new numbers.
    SERVER.fetch.tested = 40;
    SERVER.fetch.working = 2;
    window.__renderProxyingCalls = 0;
    mark = LOG.length;
    await clock.advance(1500);
    const moved = since(mark, STATUS);
    out.proxyChanged = {
      requests: moved.length,
      renders: window.__renderProxyingCalls,
      line: window.eval("proxyFetchSentence()"),
    };

    // The sweep ends: one more rebuild, the line announces the end, and the
    // watcher stops asking (nothing more over the next 6 s).
    SERVER.fetch.state = "done";
    SERVER.fetch.tested = SERVER.fetch.total;
    window.__renderProxyingCalls = 0;
    mark = LOG.length;
    await clock.advance(1500);
    const ended = since(mark, STATUS);
    const afterEndMark = LOG.length;
    const rendersAtEnd = window.__renderProxyingCalls;
    await clock.advance(6000);
    out.proxyEnded = {
      endPolls: ended.length,
      renders: rendersAtEnd,
      quietAfterEnd: since(afterEndMark, STATUS).length,
      line: window.eval("proxyFetchSentence()"),
    };

    // A reload re-attaches (the view is left and entered again while the
    // server says the sweep is running): same GET, timer back with it.
    SERVER.fetch.state = "running";
    SERVER.fetch.tested = 50;
    SERVER.fetch.working = 3;
    nav("limits");
    await clock.advance(100);
    nav("proxying");
    await clock.advance(300);
    mark = LOG.length;
    await clock.advance(1600);
    out.proxyReattach = {
      statusRequests: since(mark, STATUS).length,
    };

    // Hidden: nothing is asked. Shown: one immediate read (within a tick of
    // the visibility event), then the 1.5 s cadence again.
    setHidden(true);
    mark = LOG.length;
    await clock.advance(7000);
    const hiddenPolls = since(mark, STATUS).length;
    const shownAt = clock.elapsed();
    setHidden(false);
    await clock.advance(50);
    const firstAfterShow = since(mark, STATUS).find((entry) => entry.t >= shownAt);
    out.proxyHidden = {
      hiddenPolls,
      shownAt,
      firstAfterShow: firstAfterShow ? firstAfterShow.t - shownAt : null,
    };
    await clock.advance(1600);

    // A held answer (under the 5 s give-up): never overlapped. The poller is
    // armed again by a re-attach.
    SERVER.fetch.tested = 60;
    const hold = deferred();
    SERVER.statusHold = hold;
    mark = LOG.length;
    await clock.advance(4000);
    const heldPolls = since(mark, STATUS);
    const heldMaxConcurrent = Math.max(0, ...heldPolls.map((entry) => entry.concurrent));
    const heldPending = heldPolls.filter((entry) => entry.outcome === "pending").length;
    hold.resolve();
    SERVER.statusHold = null;
    await clock.advance(1700);
    out.proxyHeld = {
      requests: brief(heldPolls),
      maxConcurrent: heldMaxConcurrent,
      pendingWhileHeld: heldPending,
      totalRequests: since(mark, STATUS).length,
    };

    // Errors double the wait (1.5 s -> 3 s, 6 s, 12 s...), capped at 60 s;
    // a clean answer puts it back on 1.5 s.
    SERVER.fetch.tested = 70;
    await clock.advance(1600); // let the cadence settle before marking
    SERVER.statusFail = "simulated 500";
    mark = LOG.length + 0;
    const failStart = clock.elapsed();
    await clock.advance(23000);
    const failing = since(mark, STATUS);
    out.proxyErrors = {
      starts: failing.map((entry) => entry.t - failStart),
      outcomes: failing.map((entry) => entry.outcome),
      busy: null,
    };
    SERVER.statusFail = null;
    const cleanMark = LOG.length;
    const cleanStart = clock.elapsed();
    await clock.advance(28000);
    const clean = since(cleanMark, STATUS);
    out.proxyErrors.recovery = {
      starts: clean.map((entry) => entry.t - cleanStart),
      outcomes: clean.map((entry) => entry.outcome),
    };

    // A busy answer (x-mcc-busy: 1) is treated like a failure for backoff,
    // and resets on the first clean answer.
    SERVER.fetch.tested = 80;
    await clock.advance(1600);
    SERVER.busy = true;
    const busyMark = LOG.length;
    const busyStart = clock.elapsed();
    await clock.advance(23000);
    const busyPolls = since(busyMark, STATUS);
    SERVER.busy = false;
    const calmMark = LOG.length;
    const calmStart = clock.elapsed();
    await clock.advance(30000);
    const calmPolls = since(calmMark, STATUS);
    out.proxyErrors.busy = {
      starts: busyPolls.map((entry) => entry.t - busyStart),
      busy: busyPolls.map((entry) => Boolean(entry.busy)),
      calmStarts: calmPolls.map((entry) => entry.t - calmStart),
      calmBusy: calmPolls.map((entry) => Boolean(entry.busy)),
    };

    // Finish the sweep so nothing keeps polling while the scenario ends.
    SERVER.fetch.state = "done";
    SERVER.fetch.tested = SERVER.fetch.total;
    await clock.advance(16000);
    out.proxyFinal = { state: window.eval("proxyFetchSentence()") };

    /* ------------------------- F-FE-2b: backfill / search-index / agent-install */
    // Analytics view: both status lines arm their 2 s follow-up.
    nav("requests");
    await clock.advance(400);
    out.jobsAttach = {
      initialBackfill: since(0, BACKFILL).length,
      initialSearch: since(0, SEARCH_INDEX).length,
    };
    mark = LOG.length;
    await clock.advance(8000);
    const backfillCadence = since(mark, BACKFILL);
    const searchCadence = since(mark, SEARCH_INDEX);
    out.jobsCadence = {
      backfill: brief(backfillCadence),
      backfillGaps: backfillCadence
        .slice(1)
        .map((entry, index) => entry.t - backfillCadence[index].t),
      search: brief(searchCadence),
      searchGaps: searchCadence
        .slice(1)
        .map((entry, index) => entry.t - searchCadence[index].t),
    };

    // Hidden for 7 s: neither status line asks anything. Shown: each comes
    // back at once (within 50 ms), then the 2 s cadence again.
    setHidden(true);
    mark = LOG.length;
    await clock.advance(7000);
    const jobsHidden = {
      backfill: since(mark, BACKFILL).length,
      search: since(mark, SEARCH_INDEX).length,
    };
    const jobsShownAt = clock.elapsed();
    setHidden(false);
    await clock.advance(50);
    const afterShowBackfill = since(mark, BACKFILL).find(
      (entry) => entry.t >= jobsShownAt,
    );
    const afterShowSearch = since(mark, SEARCH_INDEX).find(
      (entry) => entry.t >= jobsShownAt,
    );
    out.jobsHidden = {
      hidden: jobsHidden,
      backfillShownMs: afterShowBackfill ? afterShowBackfill.t - jobsShownAt : null,
      searchShownMs: afterShowSearch ? afterShowSearch.t - jobsShownAt : null,
    };
    await clock.advance(4100);

    // Another view on screen: both chains pause (no request, no repaint) and
    // nothing is lost -- returning to Analytics re-reads them at once.
    nav("limits");
    await clock.advance(150);
    mark = LOG.length;
    const offViewAt = clock.elapsed();
    await clock.advance(8000);
    const offView = {
      backfill: since(mark, BACKFILL).length,
      search: since(mark, SEARCH_INDEX).length,
    };
    nav("requests");
    await clock.advance(100);
    const backBackfill = since(mark, BACKFILL).filter((entry) => entry.t >= offViewAt);
    const backSearch = since(mark, SEARCH_INDEX).filter((entry) => entry.t >= offViewAt);
    out.jobsOffView = {
      paused: offView,
      // One read each when the view returns, then the 2 s chain again.
      onReturn: { backfill: backBackfill.length, search: backSearch.length },
    };
    await clock.advance(6000);

    // A held backfill answer: never overlapped -- including by the view's own
    // reload asking for the status while the poll-driven read is still out.
    const backfillHold = deferred();
    SERVER.holds.set(BACKFILL, backfillHold);
    mark = LOG.length;
    await clock.advance(2000);
    nav("models");
    await clock.advance(60);
    nav("requests");
    await clock.advance(3940);
    const heldBackfill = since(mark, BACKFILL);
    const heldBackfillBrief = brief(heldBackfill);
    const heldBackfillPending = heldBackfill.filter((entry) => entry.outcome === "pending").length;
    backfillHold.resolve();
    SERVER.holds.delete(BACKFILL);
    await clock.advance(4200);
    const afterBackfillHold = since(mark, BACKFILL);
    out.jobsBackfillHeld = {
      whileHeld: heldBackfillBrief,
      maxConcurrent: Math.max(0, ...afterBackfillHold.map((entry) => entry.concurrent)),
      pendingWhileHeld: heldBackfillPending,
      total: afterBackfillHold.length,
    };

    // The same for the search-index chain.
    const searchHold = deferred();
    SERVER.holds.set(SEARCH_INDEX, searchHold);
    mark = LOG.length;
    await clock.advance(6000);
    const heldSearch = since(mark, SEARCH_INDEX);
    const heldSearchBrief = brief(heldSearch);
    const heldSearchPending = heldSearch.filter((entry) => entry.outcome === "pending").length;
    searchHold.resolve();
    SERVER.holds.delete(SEARCH_INDEX);
    await clock.advance(4200);
    const afterSearchHold = since(mark, SEARCH_INDEX);
    out.jobsSearchHeld = {
      whileHeld: heldSearchBrief,
      maxConcurrent: Math.max(0, ...afterSearchHold.map((entry) => entry.concurrent)),
      pendingWhileHeld: heldSearchPending,
      total: afterSearchHold.length,
    };

    // Both jobs finish: the chains stop, and a hidden or off-view tab was
    // never asked. (State read off the painted lines.)
    SERVER.backfill.running = false;
    SERVER.backfill.finished_at = 1790000099;
    SERVER.backfill.scanned = 1700;
    SERVER.backfill.filled = 1600;
    SERVER.searchIndex.state = "done";
    SERVER.searchIndex.percent = 100;
    await clock.advance(8000);
    const jobsDoneMark = LOG.length;
    await clock.advance(6000);
    out.jobsDone = {
      backfillLine: window.document.getElementById("originBackfillStatus").textContent,
      searchLine: window.document.getElementById("reqSearchIndexText").textContent,
      quietAfter: {
        backfill: since(jobsDoneMark, BACKFILL).length,
        search: since(jobsDoneMark, SEARCH_INDEX).length,
      },
    };

    // Agent install: the Coding agents view finds a running job and follows
    // it at 1 s.
    SERVER.agentJob.running = true;
    SERVER.agentJob.polls = 0;
    nav("coding_agents");
    await clock.advance(400);
    out.agentAttach = {
      jobReads: since(0, AGENT_JOB).length,
    };
    mark = LOG.length;
    await clock.advance(5000);
    const agentCadence = since(mark, AGENT_JOB);
    out.agentCadence = {
      reads: brief(agentCadence),
      gaps: agentCadence
        .slice(1)
        .map((entry, index) => entry.t - agentCadence[index].t),
    };

    // Hidden: nothing. Shown: one read at once.
    setHidden(true);
    mark = LOG.length;
    await clock.advance(6000);
    const agentHidden = since(mark, AGENT_JOB).length;
    const agentShownAt = clock.elapsed();
    setHidden(false);
    await clock.advance(50);
    const agentAfterShow = since(mark, AGENT_JOB).find((entry) => entry.t >= agentShownAt);
    out.agentHidden = {
      hidden: agentHidden,
      shownMs: agentAfterShow ? agentAfterShow.t - agentShownAt : null,
    };
    await clock.advance(2100);

    // Another view: paused, then the return reads it at once.
    nav("models");
    await clock.advance(150);
    mark = LOG.length;
    const agentOffAt = clock.elapsed();
    await clock.advance(5000);
    const agentOff = since(mark, AGENT_JOB).length;
    nav("coding_agents");
    await clock.advance(150);
    const agentBack = since(mark, AGENT_JOB).filter((entry) => entry.t >= agentOffAt);
    out.agentOffView = {
      paused: agentOff,
      onReturn: agentBack.length,
      returnConcurrent: Math.max(0, ...agentBack.map((entry) => entry.concurrent)),
    };

    // A held job read: never overlapped; the next one is 1 s after the answer.
    const agentHold = deferred();
    SERVER.holds.set(AGENT_JOB, agentHold);
    mark = LOG.length;
    await clock.advance(3500);
    const heldAgent = since(mark, AGENT_JOB);
    const heldAgentBrief = brief(heldAgent);
    const heldAgentPending = heldAgent.filter((entry) => entry.outcome === "pending").length;
    agentHold.resolve();
    SERVER.holds.delete(AGENT_JOB);
    await clock.advance(2400);
    const afterAgentHold = since(mark, AGENT_JOB);
    out.agentHeld = {
      whileHeld: heldAgentBrief,
      maxConcurrent: Math.max(0, ...afterAgentHold.map((entry) => entry.concurrent)),
      pendingWhileHeld: heldAgentPending,
      total: afterAgentHold.length,
      gapAfterResolve: afterAgentHold.length >= 2
        ? afterAgentHold[1].t - heldAgent[0].end
        : null,
    };

    // A failed job read retries after 3 s (the existing retry), and a done
    // job ends the chain.
    SERVER.fails.set(AGENT_JOB, "simulated 500");
    await clock.advance(1200);
    const agentFailMark = LOG.length;
    const agentFailStart = clock.elapsed() - 1200;
    await clock.advance(10000);
    const agentFailPolls = since(agentFailMark, AGENT_JOB);
    out.agentError = {
      starts: agentFailPolls.map((entry) => entry.t - agentFailStart),
      outcomes: agentFailPolls.map((entry) => entry.outcome),
    };
    SERVER.fails.delete(AGENT_JOB);
    await clock.advance(4000);
    SERVER.agentJob.running = false;
    await clock.advance(1600);
    const agentDoneMark = LOG.length;
    await clock.advance(4000);
    out.agentDone = {
      quietAfter: since(agentDoneMark, AGENT_JOB).length,
    };

    /* ------------------------------ F-FE-2c: idle-aware in-flight poll */
    // Count every tickInflightTimers() call (the 1 Hz ticker's and the
    // render paths') so the idle ticker's DOM work is observable.
    window.eval(`
      window.__tickCalls = 0;
      window.__origTickInflightTimers = tickInflightTimers;
      tickInflightTimers = function (...args) {
        window.__tickCalls += 1;
        return window.__origTickInflightTimers.apply(this, args);
      };
    `);
    // Back on Analytics with the default 3 s interval and nothing in flight:
    // the panel's poller stretches 3 s -> 6 s -> 10 s -> 10 s.
    SERVER.inflightRows = 0;
    nav("requests");
    await clock.advance(300);
    window.__tickCalls = 0;
    mark = LOG.length;
    await clock.advance(36000);
    const idleInflight = since(mark, INFLIGHT);
    out.inflightIdle = {
      requests: brief(idleInflight),
      gaps: idleInflight.slice(1).map((entry, index) => entry.t - idleInflight[index].t),
      urls: [...new Set(idleInflight.map((entry) => entry.url))],
      tickCalls: window.__tickCalls,
    };

    // Rows appear: back on the chosen 3 s immediately, and it stays there
    // while any row is active.
    SERVER.inflightRows = 3;
    window.__tickCalls = 0;
    mark = LOG.length;
    await clock.advance(13000);
    const activeInflight = since(mark, INFLIGHT);
    out.inflightActive = {
      requests: brief(activeInflight),
      gaps: activeInflight.slice(1).map((entry, index) => entry.t - activeInflight[index].t),
      tickCalls: window.__tickCalls,
    };

    // Nothing in flight again: 3 s -> 6 s -> 10 s once more.
    SERVER.inflightRows = 0;
    window.__tickCalls = 0;
    mark = LOG.length;
    await clock.advance(26000);
    const idleAgain = since(mark, INFLIGHT);
    out.inflightIdleAgain = {
      requests: brief(idleAgain),
      gaps: idleAgain.slice(1).map((entry, index) => entry.t - idleAgain[index].t),
      tickCalls: window.__tickCalls,
    };
    // A second of nothing in flight between polls: the 1 Hz ticker does no
    // DOM work at all (0 calls; the finishing rows are long gone).
    const tickMark = window.__tickCalls;
    await clock.advance(1000);
    out.inflightIdleAgain.tickCallsInQuietSecond = window.__tickCalls - tickMark;

    // Hidden: 0 requests. Shown: one at once, then the idle cadence.
    setHidden(true);
    mark = LOG.length;
    await clock.advance(12000);
    const inflightHidden = since(mark, INFLIGHT).length;
    const inflightShownAt = clock.elapsed();
    setHidden(false);
    await clock.advance(50);
    const inflightAfterShow = since(mark, INFLIGHT).find(
      (entry) => entry.t >= inflightShownAt,
    );
    out.inflightHidden = {
      hidden: inflightHidden,
      shownMs: inflightAfterShow ? inflightAfterShow.t - inflightShownAt : null,
    };
    await clock.advance(4000);

    // Off the Requests view the badge keeps its 10 s even with nothing in
    // flight (the idle stretch is the panel's, not the badge's).
    nav("limits");
    await clock.advance(100);
    mark = LOG.length;
    await clock.advance(31000);
    const badgeIdle = since(mark, INFLIGHT);
    out.inflightBadgeIdle = {
      requests: brief(badgeIdle),
      gaps: badgeIdle.slice(1).map((entry, index) => entry.t - badgeIdle[index].t),
      urls: [...new Set(badgeIdle.map((entry) => entry.url))],
    };

    /* ------------------------- F-FE-2d: Models ref/provider lookup index */
    nav("models");
    await clock.advance(400);
    const measureModels = () =>
      window.eval(`(() => {
        const ids = Array.from(document.querySelectorAll(".models-provider")).map(
          (node) => node.dataset.provider,
        );
        const pairs = [];
        ids.forEach((id) => {
          modelsRefsFor(modelsProviderEntry(id)).forEach((ref) => pairs.push([ref, id]));
        });
        const badOf = pairs.filter(([ref, id]) => modelsProviderOf(ref) !== id).length;
        const badEntry = ids.filter((id) => {
          const entry = modelsProviderEntry(id);
          return !entry || entry.provider_id !== id;
        }).length;
        const hiddenBrute = pairs.filter(([ref, id]) => {
          const entry = modelsProviderEntry(id);
          const model = (entry.models || []).find((m) => m.model_ref === ref);
          return Boolean(model && !model.visible);
        }).length;
        clearModelsSelection();
        setModelsSelection(pairs.map(([ref]) => ref), true);
        const summary = modelsSelectionSummary();
        const visibility = modelsSelectionVisibility();
        const bar = (document.getElementById("modelsBulkBar").textContent || "")
          .replace(/\\s+/g, " ")
          .trim();
        clearModelsSelection();
        return {
          ids,
          refs: pairs.length,
          badOf,
          badEntry,
          missingProvider: modelsProviderEntry("no-such-provider") === null,
          missingRef: modelsProviderOf("no-such-ref") === null,
          summary,
          visibility,
          hiddenBrute,
          shownBrute: pairs.length - hiddenBrute,
          bar,
          barAfterClear: document.getElementById("modelsBulkBar").hidden,
        };
      })()`);
    out.models = measureModels();
    SERVER.modelsAlt = true;
    window.eval("loadModelsView(true)");
    await clock.advance(400);
    out.modelsAfterReload = measureModels();

    /* ------------------------------ F-FE-2e: fitStatValues, batched */
    // jsdom has no layout, so the probe replaces computed style and the two
    // width readings with a model whose figure width scales with its size:
    // scrollWidth = ceil(widthAtBase * size / base). The batched pass must
    // reach exactly the sizes the single-element loop (kept here as the
    // reference) reaches, including the 11 px floor, the note, and a stale
    // inline size that has to be cleared before the base size is read.
    out.fitStat = window.eval(`(() => {
      const realGCS = window.getComputedStyle;
      const specs = [
        { text: "123", base: 18, box: 100, widthAtBase: 80 },
        { text: "4,050.2926 ms", base: 18, box: 100, widthAtBase: 116 },
        { text: "123,456,789,012,345", base: 18, box: 118, widthAtBase: 220 },
        { text: "tiny", base: 12, box: 100, widthAtBase: 200 },
        { text: "—", base: 18, box: 100, widthAtBase: 300, note: true },
        { text: "stale", base: 18, box: 100, widthAtBase: 101, stale: "10px" },
      ];
      const computed = (el) => {
        if (el.__probeBase == null) return null;
        const size = parseFloat(el.style.fontSize) || el.__probeBase;
        return { fontSize: size + "px" };
      };
      const make = (spec) => {
        const el = document.createElement("strong");
        el.textContent = spec.text;
        if (spec.note) el.className = "stat-value-note";
        el.__probeBase = spec.base;
        el.__widthAtBase = spec.widthAtBase;
        el.__floor = 11;
        if (spec.stale) el.style.fontSize = spec.stale;
        Object.defineProperty(el, "scrollWidth", {
          configurable: true,
          get: () => {
            const size = parseFloat(el.style.fontSize) || spec.base;
            return Math.ceil(spec.widthAtBase * size / spec.base);
          },
        });
        Object.defineProperty(el, "clientWidth", {
          configurable: true,
          get: () => spec.box,
        });
        return el;
      };
      const reference = (el, spec) => {
        if (el.style.fontSize) el.style.fontSize = "";
        let size = parseFloat(el.style.fontSize) || spec.base;
        const fits = () => Math.ceil(spec.widthAtBase * size / spec.base) <= spec.box + 1;
        while (!fits() && size > 11) {
          size -= 1;
          el.style.fontSize = size + "px";
        }
        return el.style.fontSize;
      };
      let gcsCalls = 0;
      window.getComputedStyle = function (el, ...rest) {
        const probe = computed(el);
        if (probe) {
          gcsCalls += 1;
          return probe;
        }
        return realGCS.call(window, el, ...rest);
      };
      try {
        const container = document.createElement("div");
        const batch = specs.map((spec) => {
          const el = make(spec);
          container.appendChild(el);
          return el;
        });
        fitStatValues(container);
        const batched = batch.map((el) => el.style.fontSize);
        const callsForBatch = gcsCalls;
        // The single-element path, on fresh copies of the same figures.
        const singles = specs.map((spec) => {
          const el = make(spec);
          fitStatValue(el);
          return el.style.fontSize;
        });
        const expected = specs.map((spec) => {
          const el = make(spec);
          return reference(el, spec);
        });
        // A second pass over the already-fitted band changes nothing.
        fitStatValues(container);
        const secondPass = batch.map((el) => el.style.fontSize);
        return {
          batched,
          singles,
          expected,
          secondPass,
          callsForBatch,
          figures: specs.filter((spec) => !spec.note).length,
        };
      } finally {
        window.getComputedStyle = realGCS;
      }
    })()`);

    out.scriptErrors = [...scriptErrors];
    out.consoleErrors = [...consoleErrors];
    out.clockErrors = clock.errors;
    out.totalRequests = LOG.length;
    return out;
  }

  return { run, setHidden };
}
