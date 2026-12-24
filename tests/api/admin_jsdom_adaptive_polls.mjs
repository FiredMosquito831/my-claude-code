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
    busy: false,
    inflightRows: 0,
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
    if (path === STATUS) {
      if (SERVER.statusFail) return respond(500, { detail: SERVER.statusFail }, false);
      return respond(200, statusPayload(), SERVER.busy);
    }
    if (path === INFLIGHT) return respond(200, inflightAnswer(url), SERVER.busy);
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

    out.scriptErrors = [...scriptErrors];
    out.consoleErrors = [...consoleErrors];
    out.clockErrors = clock.errors;
    out.totalRequests = LOG.length;
    return out;
  }

  return { run, setHidden };
}
