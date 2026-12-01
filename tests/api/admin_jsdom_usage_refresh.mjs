/**
 * The Usage page's automatic refresh (8.6.0), proved in jsdom
 * (MCC_JSDOM_SCENARIO=usage_refresh).
 *
 * The user's instruction: "i want the usage per configured provider to be read
 * and updated every 30 seconds (and have the timer configurable in limits and
 * resilience". This scenario measures the three decisions that make a
 * 30-second default safe, driving the PRODUCT's own functions rather than a
 * simulation of them:
 *
 *  1. `cadence` — whether the poller runs at all, and its interval, come from
 *     the SERVER's `auto_refresh_seconds`. 30 -> 30000 ms; 0 -> off; the page
 *     not being the active view -> off.
 *  2. `due` — which providers one pass may ask. Only configured ones, only
 *     ones whose declared read this release can perform, and only ones whose
 *     own `next_read_in_seconds` has elapsed. A provider cooling down after a
 *     429 is skipped while the others are still due.
 *  3. `poll` — one real pass: exactly one `POST /admin/api/usage/read` per due
 *     provider, each carrying exactly that provider's id, plus the one
 *     `GET /admin/api/usage` that refreshes the page's own view.
 *  4. `hidden` — a pass while the tab is hidden asks nothing at all, and one
 *     on becoming visible refreshes once. That is the difference between a
 *     few hundred requests a day and tens of thousands.
 *  5. `off` — with the setting at 0 nothing polls, and the page is exactly
 *     8.5.0's: a Read now button and no timer.
 *
 * Prints nothing itself: `run()` returns the measurements and the harness
 * prints them as one JSON object.
 */

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** One provider's row, as `GET /admin/api/usage` answers it. */
function row(overrides) {
  return {
    provider_id: "deepseek",
    display_name: "DeepSeek",
    mechanisms: ["response-header", "provider-endpoint"],
    source: "response-header",
    detail: "the x-ratelimit response headers",
    state: "measured",
    observed_at: null,
    status_code: null,
    values: {},
    readable: true,
    endpoint: {
      host: "https://api.deepseek.com",
      path: "/user/balance",
      provenance: "vendor-doc",
      reads: "the account's balance, per currency",
      credential: "api-key-env",
      credential_env: "DEEPSEEK_API_KEY",
    },
    fetched_at: 1793600000,
    reading: null,
    attempted_at: null,
    read_error: "",
    not_sent: false,
    retry_at: null,
    retry_in_seconds: null,
    interval_seconds: 30,
    consecutive_failures: 0,
    next_read_in_seconds: null,
    ...overrides,
  };
}

export function prepareUsageRefreshScenario({ window, ROUTES, fetchBodies, fetchUrls }) {
  const doc = window.document;
  // Install a lightweight BroadcastChannel bus BEFORE admin.js evaluates so
  // pollLeadership wires up its cross-tab channel and we can verify U10 sync.
  const busMembers = [];
  class ScenarioBroadcastChannel {
    constructor(name) {
      this.name = String(name);
      this.onmessage = null;
      this.closed = false;
      busMembers.push(this);
    }
    postMessage(data) {
      if (this.closed) return;
      const copy = JSON.parse(JSON.stringify(data));
      for (const member of busMembers) {
        if (member === this || member.closed || member.name !== this.name) continue;
        queueMicrotask(() => {
          if (!member.closed && typeof member.onmessage === "function") {
            member.onmessage({ data: JSON.parse(JSON.stringify(copy)) });
          }
        });
      }
    }
    close() {
      this.closed = true;
    }
  }
  window.BroadcastChannel = ScenarioBroadcastChannel;
  const flat = (node) =>
    node ? String(node.textContent || "").replace(/\s+/g, " ").trim() : "";

  async function waitFor(probe, timeout = 4000) {
    const started = Date.now();
    while (Date.now() - started < timeout) {
      if (probe()) return true;
      await wait(25);
    }
    return false;
  }

  /** Open every provider row's detail (8.7.0's `one_screen` expansion). */
  const openAllRows = () => {
    doc.querySelectorAll(".usage-srow-button").forEach((button) => {
      if (button.getAttribute("aria-expanded") !== "true") button.click();
    });
  };

  async function run({ scriptErrors, consoleErrors }) {
    const out = { scenarioFatal: null, scriptErrors, consoleErrors };
    if (typeof window.usageHarness !== "function") {
      out.scenarioFatal = "window.usageHarness is absent: the page never drew";
      return out;
    }
    const PAGE = window.usageHarness();
    const ready = await waitFor(() => PAGE.state.config !== null, 20000);
    if (!ready) {
      out.scenarioFatal = "the config payload never landed";
      return out;
    }
    await wait(200);

    // Four configured providers: two readable and due, one readable but
    // cooling down after a 429, one with no read this release builds. And a
    // fifth that the server knows about but this install has not configured.
    PAGE.state.config = PAGE.state.config || {};
    PAGE.state.config.provider_status = [
      { provider_id: "deepseek", display_name: "DeepSeek", kind: "remote", status: "configured", key_count: 1 },
      { provider_id: "open_router", display_name: "OpenRouter", kind: "remote", status: "configured", key_count: 1 },
      { provider_id: "kimi", display_name: "Kimi (Moonshot)", kind: "remote", status: "configured", key_count: 1 },
      { provider_id: "kimi_coding", display_name: "Kimi Coding", kind: "remote", status: "configured", key_count: 1 },
    ];

    const providers = [
      row({ provider_id: "deepseek", display_name: "DeepSeek", next_read_in_seconds: null }),
      row({ provider_id: "open_router", display_name: "OpenRouter", next_read_in_seconds: null }),
      row({
        provider_id: "kimi",
        display_name: "Kimi (Moonshot)",
        state: "failed",
        read_error: "the provider is rate-limiting usage reads",
        retry_at: 1793600600,
        retry_in_seconds: 600,
        next_read_in_seconds: 600,
      }),
      row({
        provider_id: "kimi_coding",
        display_name: "Kimi Coding",
        readable: false,
        endpoint: null,
        mechanisms: ["provider-endpoint"],
        state: "not_measured",
      }),
      // Not configured on this install: the page must never ask it.
      row({ provider_id: "nous_portal", display_name: "Nous Portal", next_read_in_seconds: null }),
    ];

    const usagePayload = (autoRefreshSeconds) => ({
      observed_at: Math.floor(Date.now() / 1000),
      stale_after_seconds: 1800,
      minimum_interval_seconds: 1800,
      auto_refresh_seconds: autoRefreshSeconds,
      read_interval_seconds: autoRefreshSeconds || 1800,
      providers,
    });

    /** The same envelope over a different provider list, for the sub-runs. */
    const usagePayloadWith = (rows) => ({
      observed_at: Math.floor(Date.now() / 1000),
      stale_after_seconds: 1800,
      minimum_interval_seconds: 1800,
      auto_refresh_seconds: 30,
      read_interval_seconds: 30,
      providers: rows,
    });

    ROUTES["/admin/api/usage"] = usagePayload(30);
    ROUTES["/admin/api/usage/read"] = {
      provider_id: "deepseek",
      requested: true,
      refusal: "",
      message: "",
      attempted_at: Math.floor(Date.now() / 1000),
      next_read_in_seconds: 30,
      retry_in_seconds: null,
      consecutive_failures: 0,
      status_code: 200,
      state: "measured",
      fetched_at: Math.floor(Date.now() / 1000),
      reading: null,
      read_error: "",
      not_sent: false,
    };

    // Open the page the way a reader does, so the payload and the poller's
    // arming both happen through the product's own path.
    const link = doc.querySelector('.nav-link[data-view="usage"]');
    if (link) link.click();
    window.setActiveView("usage");
    PAGE.rememberUsageCaptured(ROUTES["/admin/api/usage"]);
    PAGE.paintUsageView();
    await wait(80);

    // ── 1. the cadence, from the server's number ─────────────────────────
    out.cadence = {
      enabledAt30: PAGE.usageAutoRefreshEnabled(),
      msAt30: PAGE.usageAutoRefreshMs(),
      activeView: PAGE.state.activeView,
    };

    // ── 2. who one pass may ask ──────────────────────────────────────────
    out.due = {
      dueNow: PAGE.usageDueProviders(),
      // The cooling-down provider, the unreadable one and the unconfigured one
      // are all absent above; this states each exclusion in one place.
      excluded: {
        coolingDown: !PAGE.usageDueProviders().includes("kimi"),
        noReadableRoute: !PAGE.usageDueProviders().includes("kimi_coding"),
        notConfigured: !PAGE.usageDueProviders().includes("nous_portal"),
      },
    };

    // ── 3. one real pass: one POST per due provider ──────────────────────
    const bodiesBefore = fetchBodies.length;
    const urlsBefore = fetchUrls.length;
    const outcome = await PAGE.pollUsageReads();
    await wait(80);
    out.poll = {
      clean: outcome.clean,
      posts: fetchBodies
        .slice(bodiesBefore)
        .filter((entry) => entry.path === "/admin/api/usage/read")
        .map((entry) => entry.body && entry.body.provider_id),
      gets: fetchUrls
        .slice(urlsBefore)
        .filter((url) => String(url).startsWith("/admin/api/usage"))
        .map((url) => String(url).split("?")[0]),
    };

    // ── 4. a failing provider does not slow the others ───────────────────
    // The user's requirement is explicit: back off PER PROVIDER, not globally.
    // The per-provider half is the server's (`next_read_in_seconds`); the risk
    // this measures is the page's own poller doubling every wait because one
    // provider failed. A pass with a provider at 3 consecutive failures must
    // still ask the healthy one.
    // The route answers the same rows, so the pass's own `GET` refresh cannot
    // swap the payload out from under the measurement: what is being measured
    // is the poller's decision, not a race with its own resync.
    const healthPayload = usagePayloadWith([
      row({
        provider_id: "deepseek",
        state: "failed",
        read_error: "the host answered HTTP 500",
        consecutive_failures: 3,
        next_read_in_seconds: 240,
      }),
      row({ provider_id: "open_router", next_read_in_seconds: null }),
    ]);
    ROUTES["/admin/api/usage"] = healthPayload;
    PAGE.rememberUsageCaptured(healthPayload);
    PAGE.paintUsageView();
    await wait(60);
    const dueBefore = PAGE.usageDueProviders();
    const failingBodies = fetchBodies.length;
    const failingOutcome = await PAGE.pollUsageReads();
    await wait(80);
    out.perProviderBackoff = {
      dueBefore,
      asked: fetchBodies
        .slice(failingBodies)
        .filter((entry) => entry.path === "/admin/api/usage/read")
        .map((entry) => entry.body && entry.body.provider_id),
      clean: failingOutcome.clean,
    };
    // Back to the four-provider world for the sections that follow.
    ROUTES["/admin/api/usage"] = usagePayload(30);

    // ── 5. a hidden tab asks nothing ─────────────────────────────────────
    // jsdom's visibilityState is a getter on `document`; overriding it is how
    // the real condition is reproduced rather than simulated by skipping the
    // call.
    const descriptor = Object.getOwnPropertyDescriptor(doc, "visibilityState");
    Object.defineProperty(doc, "visibilityState", {
      configurable: true,
      get: () => "hidden",
    });
    const hiddenBodies = fetchBodies.length;
    const hiddenOutcome = await PAGE.pollUsageReads();
    await wait(60);
    out.hidden = {
      clean: hiddenOutcome.clean,
      asked: fetchBodies
        .slice(hiddenBodies)
        .filter((entry) => entry.path === "/admin/api/usage/read").length,
    };
    if (descriptor) Object.defineProperty(doc, "visibilityState", descriptor);
    else delete doc.visibilityState;

    // ── 5. with the setting at 0 nothing polls ───────────────────────────
    PAGE.rememberUsageCaptured(usagePayload(0));
    PAGE.paintUsageView();
    await wait(60);
    out.off = {
      enabled: PAGE.usageAutoRefreshEnabled(),
      ms: PAGE.usageAutoRefreshMs(),
      due: PAGE.usageDueProviders(),
      // The control is still there, and it is the only way to ask. Since
      // 8.7.0 a provider's Read now lives inside its row's expansion (the row
      // is 44 px and the detail is one press away), so the scenario opens the
      // rows before counting — otherwise it would measure the collapsed state
      // and report the control as missing rather than one press in.
      readNowButtons: (() => {
        openAllRows();
        return doc.querySelectorAll("#usageLayoutRoot .usage-read-button").length;
      })(),
      buttonText: (() => {
        const button = doc.querySelector("#usageLayoutRoot .usage-read-button");
        return button ? flat(button) : null;
      })(),
    };

    // ── 6. U5: bounded concurrency on visible pollUsageReads ────────────
    out.concurrency = await (async () => {
      PAGE.state.config.provider_status = [
        { provider_id: "deepseek", display_name: "DeepSeek", kind: "remote", status: "configured", key_count: 1 },
        { provider_id: "open_router", display_name: "OpenRouter", kind: "remote", status: "configured", key_count: 1 },
        { provider_id: "commandcode", display_name: "Command Code", kind: "remote", status: "configured", key_count: 1 },
      ];
      const threeDue = usagePayloadWith([
        row({ provider_id: "deepseek", display_name: "DeepSeek", next_read_in_seconds: null }),
        row({ provider_id: "open_router", display_name: "OpenRouter", next_read_in_seconds: null }),
        row({ provider_id: "commandcode", display_name: "Command Code", next_read_in_seconds: null }),
      ]);
      ROUTES["/admin/api/usage"] = threeDue;
      PAGE.rememberUsageCaptured(threeDue);
      window.setActiveView("usage");
      const baseFetch = window.fetch;
      let activeReads = 0;
      let peakConcurrent = 0;
      const resolvers = [];
      const askedOrder = [];
      window.fetch = async (url, opts) => {
        const target = String(url).split("?")[0];
        if (target === "/admin/api/usage/read") {
          activeReads += 1;
          peakConcurrent = Math.max(peakConcurrent, activeReads);
          const body = opts && opts.body ? JSON.parse(opts.body) : {};
          askedOrder.push(body.provider_id);
          await new Promise((resolve) => resolvers.push(resolve));
          activeReads -= 1;
          return {
            ok: true,
            status: 200,
            statusText: "OK",
            headers: new Map(),
            json: async () => ({
              ...ROUTES["/admin/api/usage/read"],
              provider_id: body.provider_id,
            }),
          };
        }
        return baseFetch(url, opts);
      };
      const passPromise = PAGE.pollUsageReads();
      const gotThree = await waitFor(() => resolvers.length === 3, 1200);
      const peakWhileHeld = peakConcurrent;
      let drainTimer = null;
      if (!gotThree) {
        drainTimer = window.setInterval(() => {
          while (resolvers.length) resolvers.shift()();
        }, 20);
      }
      while (resolvers.length) resolvers.shift()();
      await passPromise;
      if (drainTimer != null) window.clearInterval(drainTimer);
      window.fetch = baseFetch;
      return { peakConcurrent: peakWhileHeld, askedOrder };
    })();

    // ── 7. U3 + U11 + IV.22: foreground staleness catch-up & mutation invalidation ─
    out.foregroundCatchUp = await (async () => {
      const zeroPayload = {
        observed_at: Math.floor(Date.now() / 1000),
        stale_after_seconds: 1800,
        minimum_interval_seconds: 1800,
        auto_refresh_seconds: 0,
        read_interval_seconds: 1800,
        providers: [
          row({ provider_id: "deepseek", display_name: "DeepSeek", next_read_in_seconds: null }),
        ],
        coverage: [
          {
            provider_id: "deepseek",
            display_name: "DeepSeek",
            credentials: 1,
            state: "measured",
            stage: "read",
            recognised: "",
            sentence: "",
            readable: true,
            mechanisms: ["provider-endpoint"],
            detail: "",
            needs_credential: "",
            reading: null,
            fetched_at: Math.floor(Date.now() / 1000),
            observed_at: Math.floor(Date.now() / 1000),
            attempted_at: Math.floor(Date.now() / 1000),
            read_error: "",
            not_sent: false,
            retry_in_seconds: null,
            next_read_in_seconds: null,
            consecutive_failures: 0,
            interval_seconds: 1800,
            values: {},
            endpoint: null,
          },
        ],
        sources: {
          anthropic_oauth: {
            observed_at: Math.floor(Date.now() / 1000),
            status_code: 200,
            values: { "anthropic-ratelimit-unified-5h-utilization": "44.0" },
            accounts: {},
          },
        },
      };
      ROUTES["/admin/api/usage"] = zeroPayload;
      PAGE.usageSources.anthropic_oauth = { state: "pending", payload: null, error: "" };
      PAGE.rememberUsageCaptured(zeroPayload);
      window.setActiveView("providers");
      await wait(40);
      const urlsBeforeInvalidate = fetchUrls.length;
      PAGE.invalidateUsageSnapshot();
      await wait(40);
      const fetchesWhileAway = fetchUrls.slice(urlsBeforeInvalidate);

      // Returning to Usage while invalidated immediately triggers 1 GET /admin/api/usage
      // even when auto_refresh_seconds === 0, and hydrates usageSources from payload.sources.
      window.setActiveView("usage");
      await waitFor(() => !PAGE.usageCaptured.invalidated && !PAGE.usageCaptured.inFlight, 2000);
      await wait(40);
      const fetchesOnReturn = fetchUrls
        .slice(urlsBeforeInvalidate + fetchesWhileAway.length)
        .filter((u) => String(u).startsWith("/admin/api/usage"));

      // Hidden tab must still make ZERO usage requests even when invalidated / loaded / refreshed.
      Object.defineProperty(doc, "visibilityState", {
        configurable: true,
        get: () => "hidden",
      });
      const hiddenStart = fetchUrls.length;
      PAGE.invalidateUsageSnapshot();
      await PAGE.loadUsageCaptured();
      await PAGE.pollUsageReads();
      const hiddenFetches = fetchUrls
        .slice(hiddenStart)
        .filter((u) => String(u).startsWith("/admin/api/usage"));

      // Returning visible while invalidated catches up even with auto_refresh_seconds === 0.
      Object.defineProperty(doc, "visibilityState", {
        configurable: true,
        get: () => "visible",
      });
      const visibleStart = fetchUrls.length;
      doc.dispatchEvent(new window.Event("visibilitychange"));
      await waitFor(() => !PAGE.usageCaptured.invalidated && !PAGE.usageCaptured.inFlight, 2000);
      await wait(40);
      const fetchesOnVisible = fetchUrls
        .slice(visibleStart)
        .filter((u) => String(u).startsWith("/admin/api/usage"));

      return {
        fetchesWhileAway,
        fetchesOnReturn,
        hiddenFetches,
        fetchesOnVisible,
        hydratedAnthropicState: PAGE.usageSources.anthropic_oauth.state,
      };
    })();

    // ── 8. U10: BroadcastChannel snapshot sync across tabs ──────────────
    out.broadcastSync = await (async () => {
      const peer = new ScenarioBroadcastChannel("mcc-admin-polls");
      const received = [];
      peer.onmessage = (event) => {
        if (event && event.data) received.push(event.data);
      };
      const beforeBroadcastUrls = fetchUrls.length;
      const incomingPayload = usagePayloadWith([
        row({
          provider_id: "deepseek",
          display_name: "DeepSeek",
          state: "measured",
          reading: {
            fetched_at: Math.floor(Date.now() / 1000),
            plan: "team-broadcast",
            available: true,
            unavailable_reason: "",
            windows: [],
            balances: [
              { id: "total_balance-USD", label: "Balance (USD)", amount: "77.77", currency: "USD", kind: "available" },
            ],
            notes: [],
          },
        }),
      ]);
      // Simulate leader tab on another view ("requests"): leadingUsage() must stay true
      peer.postMessage({ type: "claim", id: "other-tab", at: Date.now() + 10000, usage: false });
      await wait(20);
      const leadingUsageWhenOtherOnRequests = PAGE.pollLeadership.leadingUsage();

      // Simulate leader broadcasting a fresh usage snapshot to this visible Usage tab
      peer.postMessage({
        type: "usage_snapshot",
        id: "other-tab",
        payload: incomingPayload,
        loadedAt: Date.now(),
        invalidated: false,
      });
      await wait(40);
      const domAfterReceive = flat(doc.getElementById("usageLayoutRoot"));
      const fetchesOnReceive = fetchUrls
        .slice(beforeBroadcastUrls)
        .filter((u) => String(u).startsWith("/admin/api/usage"));

      // Trigger local rememberUsageReadAnswer -> must emit usage_snapshot broadcast
      const countBeforeSend = received.length;
      PAGE.rememberUsageReadAnswer("deepseek", {
        ...ROUTES["/admin/api/usage/read"],
        provider_id: "deepseek",
        state: "measured",
      });
      await wait(20);
      const emittedTypes = received.slice(countBeforeSend).map((m) => m.type);
      peer.close();
      return {
        leadingUsageWhenOtherOnRequests,
        adoptedFromBroadcast: domAfterReceive.includes("77.77"),
        fetchesOnReceive,
        emittedTypes,
      };
    })();

    return out;
  }

  return { run };
}
