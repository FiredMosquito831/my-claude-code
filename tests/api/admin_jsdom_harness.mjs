/**
 * Run the real admin.js against a real payload in jsdom, and report what
 * rendered.
 *
 * There is no browser here and no layout engine: this proves the script
 * evaluates, the views wire up, and each view renders the number of sections
 * it claims. It proves nothing about spacing, overflow, contrast, breakpoints
 * or anything else that needs boxes to have sizes.
 *
 * Usage: node admin_jsdom_harness.mjs <admin_static_dir>
 * Prints one JSON object on stdout.
 *
 * ONE AT A TIME. Two of these running against the same tree produced roughly
 * three hundred spurious "script error" lines: they share the page's
 * localStorage shim only by accident, but they do share the machine, and a
 * run starved of CPU misses its own debounce windows -- every timing-sensitive
 * capture then reads a page that has not caught up yet, and reports it as a
 * failure of the page. So the second run refuses instead of producing
 * nonsense. Set MCC_JSDOM_ALLOW_CONCURRENT=1 if you genuinely want both.
 */
import {
  existsSync,
  readFileSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "node:fs";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { JSDOM, VirtualConsole } from "jsdom";

const startedAt = Date.now();

const dir = process.argv[2];
if (!dir) {
  console.error("usage: admin_jsdom_harness.mjs <admin_static_dir>");
  process.exit(2);
}

/* ------------------------------------------------------------------- lock */
const LOCK_PATH = fileURLToPath(new URL("./.admin_jsdom.lock", import.meta.url));
// A lock older than this belonged to a run that was killed (Ctrl-C, a pytest
// timeout, a reboot). Nothing is served by making the next run fail too.
const LOCK_STALE_MS = Number(process.env.MCC_JSDOM_LOCK_STALE_MS || 1_800_000);
let lockHeld = false;

if (process.env.MCC_JSDOM_ALLOW_CONCURRENT !== "1") {
  for (let attempt = 0; attempt < 2 && !lockHeld; attempt += 1) {
    try {
      writeFileSync(LOCK_PATH, `${process.pid} ${new Date().toISOString()}\n`, {
        flag: "wx",
      });
      lockHeld = true;
    } catch (error) {
      if (error.code !== "EEXIST") throw error;
      let ageMs = LOCK_STALE_MS + 1;
      try {
        ageMs = Date.now() - statSync(LOCK_PATH).mtimeMs;
      } catch {
        /* vanished between the failed create and the stat: try again */
        ageMs = LOCK_STALE_MS + 1;
      }
      if (ageMs > LOCK_STALE_MS) {
        try {
          unlinkSync(LOCK_PATH);
        } catch {
          /* someone else cleared it first, which is the same outcome */
        }
        continue;
      }
      console.error(
        "another jsdom harness run is already holding " +
          LOCK_PATH +
          ". Two concurrent runs report each other's missed debounce windows " +
          "as page failures, so this one refuses. Wait for it, or set " +
          "MCC_JSDOM_ALLOW_CONCURRENT=1.",
      );
      process.exit(3);
    }
  }
}

process.on("exit", () => {
  if (!lockHeld) return;
  try {
    unlinkSync(LOCK_PATH);
  } catch {
    /* nothing left to release */
  }
});

const html = readFileSync(join(dir, "index.html"), "utf8");
const script = readFileSync(join(dir, "admin.js"), "utf8");
/* 8.1.0: the design registry is its own file, loaded before admin.js by
   index.html, so the loader finds `ADMIN_DESIGNS` already declared. jsdom
   runs scripts it is handed rather than fetching <script src>, so the harness
   hands it over first. The two are concatenated into ONE eval rather than
   evaluated separately: two classic <script> tags share one global scope, so
   a top-level `const` in the first is visible to the second — and an
   indirect `eval` does not reproduce that (its `let`/`const` declarations go
   into an eval-private environment). A tree without the file (the BASE tree)
   contributes nothing, which keeps the base-written DOM baseline comparable. */
const designsScript = existsSync(join(dir, "designs.js"))
  ? readFileSync(join(dir, "designs.js"), "utf8")
  : "";
/* 8.7.0: the Usage layout registry, loaded the same way and for the same
   reason. index.html declares it as its own <script> BEFORE admin.js, so a
   tree that has it hands it over in the same one eval — a tree without it (the
   BASE tree) contributes nothing, which keeps the base-written DOM baseline
   comparable. */
const usageLayoutsScript = existsSync(join(dir, "usage_layouts.js"))
  ? readFileSync(join(dir, "usage_layouts.js"), "utf8")
  : "";
const scriptSource = [usageLayoutsScript, designsScript, script]
  .filter(Boolean)
  .join("\n");

/* ------------------------------------------------------------------ payload
   Shaped like the real API, including the awkward cases: a provider that
   reports no cache figures, a locally answered family, a rule that has never
   fired, and RTK absent. */
const FIELDS = [
  {
    key: "ENABLE_TOOL_RESULT_TRIMMING",
    label: "Trim large tool results",
    section: "optimizer",
    type: "boolean",
    value: "false",
    default: "false",
    description: "Master switch.",
  },
  ...["READ", "GREP", "GLOB"].map((tool) => ({
    key: `TOOL_RESULT_TRIM_${tool}`,
    label: `${tool} results`,
    section: "optimizer",
    type: "select",
    value: "off",
    default: "off",
    options: [
      { value: "off", label: "Off" },
      { value: "observe", label: "Observe" },
      { value: "on", label: "On" },
    ],
  })),
  ...[
    ["TOOL_RESULT_TRIM_THRESHOLD_CHARS", "20000"],
    ["TOOL_RESULT_TRIM_KEEP_HEAD_CHARS", "4000"],
    ["TOOL_RESULT_TRIM_KEEP_TAIL_CHARS", "4000"],
    ["TOOL_RESULT_TRIM_PROTECT_RECENT_RESULTS", "2"],
  ].map(([key, value]) => ({
    key,
    label: key,
    section: "optimizer",
    type: "number",
    value,
    default: value,
  })),
  ...["ENABLE_TITLE_GENERATION_SKIP", "ENABLE_SUGGESTION_MODE_SKIP"].map((key) => ({
    key,
    label: key,
    section: "optimizer",
    type: "boolean",
    value: "true",
    default: "true",
  })),
  {
    key: "REQUEST_LOG_MAX_ROWS",
    label: "Retained rows",
    section: "request_log",
    type: "number",
    value: "200000",
    default: "200000",
  },
  /* Nobody ever set this one: `value` is empty and `set` is false. It has to
     load showing its default and count as no change -- the bug was that it
     displayed the first option ("false"), disagreed with dataset.original, and
     every Save wrote that value. */
  {
    key: "FALLBACK_BENCH_ENABLED",
    label: "Bench failures",
    section: "benching",
    type: "select",
    value: "",
    default: "true",
    set: false,
    source: "default",
    options: [
      { value: "false", label: "false" },
      { value: "true", label: "true" },
    ],
  },
  /* Set from the dashboard, and to something other than the default: this is
     the field that gets a "Use default" button. */
  {
    key: "LOG_LEVEL",
    label: "Log level",
    section: "diagnostics",
    type: "select",
    value: "DEBUG",
    default: "INFO",
    set: true,
    source: "managed_env",
    options: [
      { value: "INFO", label: "INFO" },
      { value: "DEBUG", label: "DEBUG" },
    ],
  },
  {
    key: "MODEL",
    label: "Default Model",
    section: "models",
    type: "text",
    value: "p1/m1",
    default: "",
  },
  /* 7.99.0: the list the Add / Remove MCP server buttons write, drawn at the
     foot of the Coding agents page; two agents have the server. */
  {
    key: "MCP_MEDIA_APPS",
    label: "Agents with the media server",
    section: "mcp_media",
    type: "text",
    value: "codex,claude_desktop",
    default: "",
    description: "Comma-separated app ids that get MCC's media MCP server.",
  },
  /* Routes the deadline calculator divides the budget between. Opus is the
     longest chain (10), Sonnet 3, Haiku 1, and Fable is empty on both halves
     so the "a route with no model of its own is skipped" branch is exercised
     -- it falls back to MODEL, and counting it would double-count Default.
     Vision's primary is markup, which must render as text. */
  ...[
    ["MODEL_FALLBACKS", "", "model_chain"],
    // Mythos (7.2.0) carries a primary and a one-entry chain, so the new rail
    // is exercised as a configured route rather than as an empty one.
    ["MODEL_MYTHOS", "p1/y0", "optional_model"],
    ["MODEL_MYTHOS_FALLBACKS", "p1/y1", "model_chain"],
    ["MODEL_FABLE", "", "optional_model"],
    ["MODEL_FABLE_FALLBACKS", "", "model_chain"],
    ["MODEL_OPUS", "p1/o0", "optional_model"],
    [
      "MODEL_OPUS_FALLBACKS",
      "p1/o1,p1/o2,p1/o3,p1/o4,p1/o5,p1/o6,p1/o7,p1/o8,p1/o9",
      "model_chain",
    ],
    ["MODEL_SONNET", "p1/s0", "optional_model"],
    ["MODEL_SONNET_FALLBACKS", "p1/s1,p1/s2", "model_chain"],
    ["MODEL_HAIKU", "p1/h0", "optional_model"],
    ["MODEL_HAIKU_FALLBACKS", "", "model_chain"],
    ["MODEL_VISION", "<img src=x onerror=boom()>", "optional_model"],
    ["MODEL_VISION_FALLBACKS", "", "model_chain"],
    ["VISION_ADAPTER_MODE", "route", "select"],
    // The Image rail (7.60.0): a media rail drawn as its own card.
    ["MODEL_IMAGE", "p1/i0", "optional_model"],
    ["MODEL_IMAGE_FALLBACKS", "", "model_chain"],
    ["MODEL_TTS", "p1/t0", "optional_model"],
    ["MODEL_TTS_FALLBACKS", "", "model_chain"],
    ["MODEL_ASR", "p1/a0", "optional_model"],
    ["MODEL_ASR_FALLBACKS", "", "model_chain"],
    ["MODEL_VIDEO", "p1/v0", "optional_model"],
    ["MODEL_VIDEO_FALLBACKS", "", "model_chain"],
    ["MODEL_OCR", "", "optional_model"],
    ["MODEL_OCR_FALLBACKS", "", "model_chain"],
    ["MODEL_AUDIO_GEN", "", "optional_model"],
    ["MODEL_AUDIO_GEN_FALLBACKS", "", "model_chain"],
    ["CHAT_AUDIO_FALLBACK_MODE", "off", "select"],
    ["CHAT_PDF_FALLBACK_MODE", "off", "select"],
    // 7.95.0: the upload limit every media rail shares, drawn in its own card.
    ["MEDIA_UPLOAD_MAX_MB", "0", "number"],
    // The pause lists. Written by the Pause button rather than typed, so they
    // are never rendered as controls -- but they are in the payload, which is
    // where the page reads which rows are switched off.
    ["MODEL_PAUSED", "", "text"],
    ["MODEL_MYTHOS_PAUSED", "", "text"],
    ["MODEL_FABLE_PAUSED", "", "text"],
    ["MODEL_OPUS_PAUSED", "", "text"],
    ["MODEL_SONNET_PAUSED", "", "text"],
    ["MODEL_HAIKU_PAUSED", "", "text"],
    ["MODEL_VISION_PAUSED", "", "text"],
    ["MODEL_IMAGE_PAUSED", "", "text"],
    ["MODEL_TTS_PAUSED", "", "text"],
    ["MODEL_ASR_PAUSED", "", "text"],
    ["MODEL_VIDEO_PAUSED", "", "text"],
    ["MODEL_OCR_PAUSED", "", "text"],
    ["MODEL_AUDIO_GEN_PAUSED", "", "text"],
  ].map(([key, value, type]) => ({
    key,
    label: key,
    section: "models",
    ...(key === "VISION_ADAPTER_MODE"
      ? {
          options: [
            { value: "route", label: "Send the request to the vision model" },
            { value: "describe", label: "Describe the image, keep the model" },
          ],
          description: "What the adapter does with an image it has taken.",
        }
      : {}),
    // The real control types the manifest declares, so the route rails the
    // drag operates on are the ones the dashboard actually renders.
    type,
    value,
    default: "",
  })),
  /* The Limits & Resilience payload. Realistic numbers, because the
     calculator's arithmetic is asserted against hand-computed values. */
  ...[
    ["MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT", "budgets", "32768", "0 to 1048576"],
    [
      "MAX_OUTPUT_TOKENS_CEILING",
      "budgets",
      "131072",
      "0 to 1048576 (0 lifts the ceiling entirely)",
    ],
    ["MAX_OUTPUT_TOKENS_CONTEXT_MARGIN", "budgets", "1024", "0 to 1048576"],
    ["MAX_OUTPUT_TOKENS_CONTEXT_FLOOR", "budgets", "1024", "0 to 1048576"],
    ["REASONING_ANSWER_FLOOR_MAX", "budgets", "8192", "0 to 1048576"],
    [
      "FALLBACK_FIRST_TOKEN_TIMEOUT",
      "deadlines",
      "120",
      "0 to 3600 (0 waits indefinitely for the first token)",
    ],
    /* Deliberately 0 in the loaded payload: every arithmetic assertion below
       was written against the pure equal share, and keeping it that way makes
       them a live proof that the 0 escape hatch reproduces the pre-6.10.0
       calculator exactly. The floor's own behaviour is driven at (c). */
    [
      "FALLBACK_ATTEMPT_SHARE_FLOOR",
      "deadlines",
      "0",
      "0 to 3600 (0 divides the budget equally with no floor)",
    ],
    ["FALLBACK_TOTAL_TIMEOUT", "deadlines", "600", "0 to 86400"],
    ["FALLBACK_STALL_TIMEOUT", "deadlines", "120", "0 to 3600"],
    ["FALLBACK_REASONING_ANSWER_TIMEOUT", "deadlines", "300", "0 to 3600"],
    ["STREAM_COMMIT_HOLDBACK_SECONDS", "deadlines", "0", "0 to 60"],
    ["HTTP_READ_TIMEOUT", "deadlines", "300", "1 to 3600"],
    ["HTTP_WRITE_TIMEOUT", "deadlines", "60", "1 to 3600"],
    ["HTTP_CONNECT_TIMEOUT", "deadlines", "60", "1 to 600"],
    ["SERVER_GRACEFUL_SHUTDOWN_SECONDS", "deadlines", "20", "1 to 600"],
    ["STREAM_KEEPALIVE_IDLE_SECONDS", "stream_keepalive", "30", "0 to 3600"],
    ["STREAM_KEEPALIVE_INTERVAL_SECONDS", "stream_keepalive", "20", "1 to 3600"],
    ["STREAM_KEEPALIVE_MAX_SECONDS", "stream_keepalive", "300", "0 to 86400"],
    ["FALLBACK_EJECT_WINDOW", "benching", "10", "1 to 1000"],
    ["FALLBACK_EJECT_FAILURE_RATE", "benching", "0.5", "0 to 1"],
    ["FALLBACK_EJECT_MIN_SAMPLES", "benching", "8", "1 to 1000"],
    ["FALLBACK_EJECT_AFTER_FAILURES", "benching", "3", "0 to 100"],
    ["FALLBACK_EJECT_SECONDS", "benching", "30", "0 to 86400"],
    ["FALLBACK_COOLDOWN_STEP_OVER_FLOOR", "benching", "5", "0 to 3600"],
    ["PROVIDER_RETRY_ATTEMPTS", "provider_retries", "2", "0 to 10"],
    ["RATE_LIMIT_COOLDOWN_SECONDS", "credential_health", "60", "0 to 86400"],
  ].map(([key, section, value, rangeHint]) => ({
    key,
    label: key,
    section,
    type: "number",
    value,
    default: value || "0",
    range_hint: rangeHint,
    description: `What ${key} decides.`,
  })),
  // The nine storage fields now live on Analytics, and the desktop card now
  // lives on Providers: both moves are asserted, so both need a payload.
  ...[
    ["REQUEST_LOG_ENABLED", "boolean", "true"],
    ["REQUEST_LOG_CAPTURE_BODIES", "boolean", "true"],
    ["REQUEST_LOG_COMPRESS_BODIES", "boolean", "true"],
    ["REQUEST_LOG_CAPTURE_IMAGES", "boolean", "true"],
    ["REQUEST_LOG_IMAGE_MAX_PIXELS", "number", "4000000"],
    ["REQUEST_LOG_TEXT_MAX_CHARS", "number", "2000000"],
    ["REQUEST_LOG_COMPRESSION_LEVEL", "number", "6"],
    ["REQUEST_LOG_QUEUE_MAX_SIZE", "number", "10000"],
  ].map(([key, type, value]) => ({
    key,
    label: key,
    section: "request_log",
    type,
    value,
    default: value,
  })),
  ...["DESKTOP_HEALTH_POLL_SECONDS", "DESKTOP_WINDOW_WIDTH"].map((key) => ({
    key,
    label: key,
    section: "desktop",
    type: "number",
    value: "10",
    default: "10",
  })),
  {
    key: "FALLBACK_RETRY_FIRST",
    label: "Retry the first model once",
    section: "benching",
    type: "boolean",
    value: "false",
    default: "false",
  },
  {
    key: "FALLBACK_BEHAVIOR",
    label: "Eject mode",
    section: "benching",
    type: "select",
    value: "rate_based",
    default: "rate_based",
    set: true,
    source: "managed_env",
    options: [
      { value: "rate_based", label: "rate_based" },
      { value: "legacy", label: "legacy" },
    ],
  },
  // 7.47.0: what the keepalive is on /v1/messages. The card's Claude Code
  // line follows it.
  {
    key: "STREAM_KEEPALIVE_MODE",
    label: "Keepalive mode",
    section: "stream_keepalive",
    type: "select",
    value: "ping",
    default: "ping",
    options: [
      { value: "ping", label: "ping" },
      { value: "frames", label: "frames" },
    ],
  },
  {
    key: "CREDENTIAL_LOCKOUT_TIERS",
    label: "Lockout ladder",
    section: "credential_health",
    type: "text",
    value: "300,3600,86400",
    default: "300,3600,86400",
  },
  {
    key: "RATE_LIMIT_COOLDOWN_MAX_SECONDS",
    label: "Longest cooldown a provider may ask for",
    section: "credential_health",
    type: "number",
    value: "3600",
    default: "3600",
    range_hint: "0 to 86400",
    description: "The ceiling on a wait a provider asks for in a header.",
    // Both cooldown fields carry `advanced` in the shipped manifest, which is
    // exactly why a reader could not find them beside the lockout ladder.
    // Flagged here so the harness proves they render anyway.
    advanced: true,
  },
  {
    key: "RATE_LIMIT_COOLDOWN_MODE",
    label: "What a 429 costs the key",
    section: "credential_health",
    advanced: true,
    type: "select",
    value: "provider",
    default: "provider",
    options: [
      { value: "provider", label: "Wait as long as the provider asked" },
      { value: "fixed", label: "Always the cooldown above" },
      { value: "off", label: "Never pause -- keep trying" },
    ],
    description: "What a 429 costs the key that met it.",
  },
  {
    key: "PROXY_FETCH_TEST_CONCURRENCY",
    label: "Addresses tested at once by a fetch",
    section: "credential_health",
    type: "number",
    value: "100",
    default: "100",
    range_hint: "4 to 500",
    description: "How many addresses a fetch tests at once.",
  },
  // 7.94.0: the two proxy speed settings, as the manifest ships them (label,
  // help, inline bounds, advanced). The Python side compares what renders
  // with config/admin/manifest.py, so this copy cannot drift from it.
  {
    key: "PROXY_KEEPALIVE_SECONDS",
    label: "Keep idle proxy connections open (seconds)",
    section: "credential_health",
    type: "number",
    value: "",
    default: "0",
    minimum: 0,
    maximum: 3600,
    advanced: true,
    description:
      "How long a connection through a proxy address stays open while " +
      "idle, so the next request through the same address reuses it. " +
      "0 -- what ships -- leaves the HTTP library's own 5 seconds: a " +
      "request more than five seconds after the last one through that " +
      "address dials the proxy and runs the tunnel and TLS handshakes " +
      "again, which through a free proxy has measured 2.8 to 52 " +
      "seconds. 60 is recommended when your chains use proxies: " +
      "requests up to a minute apart then skip the handshake. That " +
      "holds for Chat Completions, Responses and Messages streams " +
      "and for any request that is not streamed (a Chat Completions " +
      "stream closed its connection at [DONE] and paid the handshake " +
      "every time until 7.111.1). Only the " +
      "proxy entries of a chain with two or more entries are affected; " +
      "a provider with no chain, a single fixed proxy, a Direct entry " +
      "and the Direct fallback keep exactly what they had. Applies to " +
      "requests after Save. A proxy that silently drops idle " +
      "connections can make the first request after a pause fail on " +
      "that address, and the chain moves on as for any dropped " +
      "connection.",
  },
  {
    key: "PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES",
    label: "Prefer recently proven proxies (half-life, minutes)",
    section: "credential_health",
    type: "number",
    value: "",
    default: "0",
    minimum: 0,
    maximum: 1440,
    advanced: true,
    description:
      "0 -- what ships -- orders a chain by measured speed only, " +
      "exactly as before. A number makes an address that has not " +
      "carried a successful request for that many minutes rank as if " +
      "it were twice as slow, for two half-lives four times, counted " +
      "from the most recently proven address of the same chain. A " +
      "successful request is one the provider answered, or that " +
      "produced a first token, through that address; a health check " +
      "alone never counts. It changes only the order MCC writes with " +
      "'Keep the fastest healthy proxy first' on, or on 'Sort by speed " +
      "now' -- which addresses are healthy, benched or skipped, and how " +
      "a request moves between them, are untouched. Live requests are " +
      "measured only while the request log is on (it is by default). " +
      "10 is a good start.",
  },
  {
    key: "PROXY_FETCH_CONCURRENCY_MODE",
    label: "How that number is read",
    section: "credential_health",
    type: "select",
    value: "fixed",
    default: "fixed",
    options: [
      { value: "fixed", label: "A count of addresses" },
      { value: "percent", label: "A percentage of what the feeds offered" },
    ],
    description: "Whether the number above is a count or a percentage.",
  },
  {
    key: "PROXY_FETCH_CHECK_DEPTH",
    label: "How far a fetch tests each address",
    section: "credential_health",
    type: "select",
    value: "tls",
    default: "tls",
    options: [
      { value: "tls", label: "Tunnel and verify the certificate" },
      { value: "request", label: "Tunnel and send an HTTPS request" },
    ],
    description: "How far a fetch sweep's test of one address goes.",
  },
  // Server responsiveness. Two fields, one of them advanced, exactly as the
  // manifest declares them: the Limits rail links to `#section-loop_health`
  // in static markup, so a fixture that omits the section renders a card that
  // is not there and leaves the rail pointing at nothing.
  {
    key: "HEALTH_BUSY_LAG_MS",
    label: "Busy threshold",
    section: "loop_health",
    type: "number",
    value: "500",
    default: "500",
    description: "How late the loop has to be before /health says it is busy.",
  },
  {
    key: "HEALTH_HEARTBEAT_INTERVAL_MS",
    label: "Loop check interval",
    section: "loop_health",
    type: "number",
    value: "100",
    default: "100",
    advanced: true,
    description: "How often the server measures its own event-loop lag.",
  },
];

/* The OpenCode Zen card. Two fields, because the credential toggle is only
   meaningful beside the key it is an alternative to spending: 7.34.0 sends
   free Zen models on OpenCode's shared `public` credential, and the operator
   has to be able to find the switch and read why. */
FIELDS.push(
  {
    key: "OPENCODE_API_KEY",
    label: "OpenCode Zen API Key",
    section: "providers",
    provider: "opencode",
    type: "text",
    value: "",
    default: "",
    description: "The key paid OpenCode Zen models are fetched with.",
  },
  {
    key: "OPENCODE_FREE_TIER_CREDENTIAL",
    label: "OpenCode free-tier credential",
    section: "providers",
    provider: "opencode",
    type: "select",
    value: "",
    default: "public",
    options: [
      { value: "public", label: "Use OpenCode's shared anonymous credential (default)" },
      { value: "key", label: "Use my own key for everything" },
    ],
    description:
      "Which credential free OpenCode Zen models are fetched with. Free models are " +
      "metered per credential, not per address. public -- the default -- uses " +
      "OpenCode's shared anonymous credential exactly as the OpenCode CLI does when " +
      "no key is configured, so your own key's free allowance is not spent; key uses " +
      "your key for everything. Paid Zen models always use your key.",
  },
);

const SECTIONS = [
  { id: "providers", label: "Providers", description: "" },
  { id: "models", label: "Model Routing", description: "Where each tier sends." },
  { id: "optimizer", label: "Tool-result trimming", description: "" },
  { id: "budgets", label: "Output & thinking budgets", description: "How big an answer." },
  { id: "deadlines", label: "Deadlines", description: "How long a model may hold it." },
  {
    id: "stream_keepalive",
    label: "Stream keepalive",
    description: "What a silent stream is sent.",
  },
  { id: "benching", label: "Chain benching", description: "When to stop trying a model." },
  {
    id: "provider_retries",
    label: "Provider retries & throughput",
    description: "How hard one model is retried.",
  },
  {
    id: "credential_health",
    label: "Credential health",
    description: "What a key's failures cost it.",
  },
  {
    id: "loop_health",
    label: "Server responsiveness",
    description: "How the server measures whether it is keeping up.",
  },
  { id: "request_log", label: "Request log storage", description: "What the log keeps." },
  { id: "diagnostics", label: "Diagnostics", description: "Logging flags." },
  { id: "desktop", label: "Desktop", description: "Tray and window timing." },
  // 7.99.0: the one setting the Coding agents page owns.
  {
    id: "mcp_media",
    label: "MCC media server (MCP)",
    description: "Which coding agents get MCC's media server.",
  },
];

/* 7.99.0: the MCC media server card and each card's Add / Remove MCP server
   button, as /admin/api/mcp-media answers it. One app of each kind the
   cards can show: off (Claude Code, OpenCode), on (Codex), on but not yet
   written (Claude Desktop, unconfigured), and three with no button. The POST
   to /admin/api/mcp-media/apps is answered from this same document, flipped
   (see the fetch stub), as the real route answers with its refreshed state. */
const MCP_MEDIA_STATE = {
  server_name: "mcc_media",
  command: "C:\\Users\\dev\\.local\\bin\\mcc-mcp.exe",
  installed: true,
  apps_value: "codex,claude_desktop",
  apps: [
    { app_id: "claude", display_name: "Claude Code", support: "button", on: false,
      asks: "Claude Code asks before it runs an MCP tool you have not allowed.",
      note: "Takes effect at the next mcc-claude launch.", pending: "" },
    { app_id: "codex", display_name: "Codex CLI", support: "button", on: true,
      asks: "Codex asks before each media tool that spends money.",
      note: "Takes effect at the next mcc-codex launch.", pending: "" },
    { app_id: "opencode", display_name: "OpenCode", support: "button", on: false,
      asks: "MCC's own config layer sets its ask for the tools that spend money.",
      note: "Takes effect at the next mcc-opencode launch.", pending: "" },
    { app_id: "claude_desktop", display_name: "Claude Desktop", support: "button",
      on: true, asks: "Claude Desktop asks before each tool.",
      note: "Relaunch Claude Desktop once to load it.",
      pending: "Not written yet: press Configure on the Claude Desktop card." },
    { app_id: "kimi_code", display_name: "Kimi Code", support: "not_measured",
      on: false, asks: "", note: "Speaks MCP; not measured on an installed copy yet.",
      pending: "" },
    { app_id: "pi", display_name: "Pi", support: "extension_later", on: false,
      asks: "", note: "Pi has no MCP client.", pending: "" },
    { app_id: "aider", display_name: "Aider", support: "no_mcp", on: false, asks: "",
      note: "Aider has no MCP client, so there is nothing to add.", pending: "" },
  ],
  tools: ["media_status", "generate_image", "edit_image", "speak", "create_video", "get_video"],
  tool_bytes: 11795,
  rails: [
    { rail: "image", label: "Image", models: ["p1/i0"], tools: ["generate_image", "edit_image"] },
    { rail: "tts", label: "Speech", models: ["p1/t0"], tools: ["speak"] },
    { rail: "asr", label: "Transcription", models: [], tools: [] },
    { rail: "video", label: "Video", models: ["p1/v0"], tools: ["create_video", "get_video"] },
  ],
  claude_desktop_state: "installed",
  claude_desktop_out_dir: "C:\\Users\\dev\\.mcc\\mcp-media",
  copy_line: "\"C:\\\\Users\\\\dev\\\\.local\\\\bin\\\\mcc-mcp.exe\" --app <your-app>",
  copy_json: "{\n  \"mcpServers\": {\n    \"mcc_media\": {}\n  }\n}",
};

const daily = (n) =>
  Array.from({ length: n }, (_, i) => ({
    bucket: `2026-08-${String(i + 1).padStart(2, "0")}`,
    requests: 10 + i,
    tokens_saved: (10 + i) * 100,
  }));

/* Three providers of 45 models each: deliberately above MODELS_PAGE_SIZE so
   the 40-row page and its "Show 5 more of 5" button are exercised, with one
   provider partly hidden by a *:free deny, one configured route, one measured
   reasoning badge and one host dialect. */
const modelsFor = (providerId, hiddenTail) =>
  Array.from({ length: 45 }, (_, index) => ({
    model_ref: `${providerId}/model-${String(index).padStart(2, "0")}${
      index % 5 === 0 ? ":free" : ""
    }`,
    visible: !(hiddenTail && index % 5 === 0),
    // What dictates the row's state, which the row reports permanently.
    hidden_by: hiddenTail && index % 5 === 0 ? "*:free" : "",
    configured: providerId === "alpha" && index === 0,
    // 7.78.2: what kind each row is stated to be. Two image rows and one chat
    // row in "alpha"; every other row has no stated kind.
    kind:
      providerId === "alpha" && (index === 2 || index === 3)
        ? {
            kinds: ["image"],
            labels: ["Image"],
            source: "models_dev",
            source_label: "models.dev modalities",
            tier: "models.dev bucket, exact id",
            approximate: false,
          }
        : providerId === "alpha" && index === 4
          ? {
              kinds: ["chat"],
              labels: ["Chat"],
              source: "models_dev",
              source_label: "models.dev modalities",
              tier: null,
              approximate: false,
            }
          : { kinds: null, labels: [], source: null, source_label: null, tier: null, approximate: false },
    has_metadata: true,
    override: index === 1 ? { temperature: 0.1 } : {},
    effective:
      index === 1
        ? [{ parameter: "temperature", action: "value", value: 0.1 }]
        : [],
    capabilities: {
      max_output_tokens: { value: 40960, source: "provider", source_label: "" },
      supports_vision: { value: true, source: "provider", source_label: "" },
      // The 6.74.0 wire-surface row, on a model whose host serves more than
      // one door -- which is what makes the 7.33.0 override control appear.
      response_surface:
        index === 6
          ? {
              value: "chat_completions",
              source: "default",
              source_label: "this provider's only surface",
              approximate: false,
              reference: false,
              tier: null,
              tier_label: null,
              note: "",
              label: "chat_completions (default)",
              offered: [
                {
                  value: "chat_completions",
                  label: "Chat Completions (/chat/completions)",
                },
                { value: "responses", label: "Responses (/responses)" },
              ],
              override: "",
            }
          : null,
    },
    // One fresh fact, one stale one, and one probe verdict that contradicts
    // the catalogue -- the three states the Learned column has to draw.
    learned:
      index === 3
        ? [
            {
              fact_kind: "output_cap",
              fact_label: "output cap",
              value: 4096,
              detail: "",
              source: "rejection",
              source_label: "the host's own rejection",
              learned_at: "2026-09-01T00:00:00Z",
              last_confirmed_at: "2026-09-06T00:00:00Z",
              age_seconds: 86400,
              stale: false,
              retired: false,
              hits: 3,
              evidence: "max_completion_tokens must be <= 4096",
              field: "max_output_tokens",
              agrees: false,
            },
          ]
        : index === 4
          ? [
              {
                fact_kind: "reasoning_field_rejected",
                fact_label: "reasoning field refused",
                value: true,
                detail: "reasoning_effort",
                source: "rejection",
                source_label: "the host's own rejection",
                learned_at: "2026-07-01T00:00:00Z",
                last_confirmed_at: "2026-07-02T00:00:00Z",
                age_seconds: 5_000_000,
                stale: true,
                retired: false,
                hits: 1,
                evidence: "unknown field reasoning_effort",
              },
            ]
          : [],
    // 8.86.0: one row with every key the Models chip reads, including the
    // cross-tab and the median answer length; every other row unmeasured, so
    // "no chip" stays a fact this page can prove.
    reasoning_measured:
      index === 2
        ? {
            attempts: 12,
            requested: 10,
            returned: 6,
            unmeasured: 2,
            withheld: 1,
            no_thinking: 2,
            asked_and_returned: 6,
            asked_and_nothing: 4,
            median_tokens_out: 812,
          }
        : null,
    reasoning_dialect:
      index === 3 ? { known: true, style: "effort", origin: "stated" } : null,
    /* The five shapes the preference control has to draw, one per row:
       ordinary, mandatory (Off withdrawn), cannot reason (control off),
       unknown vocabulary (every rung, unverified), and a host that parses no
       effort field. Row 6 also carries a stored value the catalogue no longer
       offers, which must be kept and badged rather than rewritten. */
    preferences: PREFERENCES_FOR(index),
  }));

const PREFERENCE_SHAPES = {
  0: { options: [
        { value: "client", label: "From client", available: true, reason: null },
        { value: "off", label: "Off", available: true, reason: null },
        { value: "adaptive", label: "Adaptive", available: false, reason: "no adaptive channel" },
        { value: "low", label: "Low", available: true, reason: null },
        { value: "high", label: "High", available: true, reason: null },
      ], capability_known: true, can_reason: true },
  1: { options: [
        { value: "client", label: "From client", available: true, reason: null },
        { value: "off", label: "Off", available: false, reason: "this model cannot run with thinking disabled" },
        { value: "high", label: "High", available: true, reason: null },
      ], capability_known: true, can_reason: true },
  2: { options: [
        { value: "client", label: "From client", available: false, reason: "this model does not reason" },
      ], capability_known: false, can_reason: false },
  3: { options: ["client", "off", "adaptive", "minimal", "low", "medium", "high", "xhigh", "max"].map(
        (value) => ({ value, label: value, available: true, reason: "unverified -- will be clamped" }),
      ), capability_known: false, can_reason: true },
  4: { options: [
        { value: "client", label: "From client", available: true, reason: null },
        { value: "high", label: "High", available: true, reason: "a level has no effect on this host -- nothing is sent" },
      ], capability_known: true, can_reason: true },
};

const PREFERENCES_FOR = (index) => ({
  reasoning_preference: {
    ...(PREFERENCE_SHAPES[index] || PREFERENCE_SHAPES[0]),
    state: index === 6 ? "value" : "inherit",
    value: index === 6 ? "xhigh" : null,
  },
  max_output_tokens: {
    state: "inherit",
    value: null,
    limit: index === 5 ? null : 40960,
    limit_source_label: "models.dev",
    limit_tier_label: "models.dev bucket, exact id",
    note: index === 5
      ? "Nothing publishes an output limit for this model, so your number becomes the limit."
      : "A cap, not a request: a client asking for fewer tokens still gets fewer.",
  },
});

const MODEL_ADMIN_PAGE = {
  measured_days: 7,
  source_labels: {},
  fact_labels: {},
  learned_source_labels: {},
  kind_labels: { chat: "Chat", image: "Image", tts: "Speech", asr: "Transcription", video: "Video" },
  catalogue_refresh: {
    enabled: true,
    interval_seconds: 3600,
    configured_seconds: 3600,
    last_refreshed_at: Date.now() / 1000 - 720,
    next_refresh_at: Date.now() / 1000 + 2880,
    running: true,
  },
  providers: ["alpha", "beta", "gamma"].map((providerId) => ({
    provider_id: providerId,
    model_count: 45,
    hidden_count: providerId === "beta" ? 9 : 0,
    override: {},
    preferences: {
      reasoning_preference: {
        state: "inherit",
        value: null,
        options: ["off", "client", "adaptive", "minimal", "low", "medium", "high", "xhigh", "max"].map(
          (value) => ({ value, label: value, available: true, reason: null }),
        ),
        capability_known: false,
        note: "each model clamps this to what it accepts",
      },
      max_output_tokens: {
        state: "inherit",
        value: null,
        limit: null,
        limit_source_label: null,
        limit_tier_label: null,
        note: "A cap for every model under this provider.",
      },
    },
    models: modelsFor(providerId, providerId === "beta"),
  })),
  overrides: {
    editable_parameters: ["temperature"],
    preference_parameters: { reasoning_preference: "enum", max_output_tokens: "integer" },
    owned_elsewhere: {},
  },
  visibility: {
    allow_raw: "",
    deny_raw: "*:free",
    hide_only_notice: "Hiding is display-only; a hidden model still resolves.",
    hidden_route_refs: [],
  },
};

/* Mutated by the driving block below so one harness run can exercise a clean
   result, a partly-overruled one and a refused write. */
const BULK_RESULT = {
  action: "hide",
  scope: "provider",
  provider_id: "alpha",
  wrote_glob: "alpha/*",
  removed_patterns: [],
  previous: { allow: [], deny: ["*:free"] },
  honored_count: 45,
  unhonored_count: 0,
  changed: [],
  results: [],
  visibility: { allow: [], deny: ["alpha/*"] },
};

/* 7.67.0: the Models page's media rows, as /admin/api/media/models answers.
   One row of each shape the section has to say something different about:
   a served primary, a fallback whose provider declares nothing for the rail,
   a paused ref the MEDIA books have benched, and a provider with no key. */
const MEDIA_DECLARED_TOGETHER = [
  {
    operation: "image_generate",
    label: "image generate",
    path: "images/generations",
    stream: false,
    formats: null,
  },
  {
    operation: "speech",
    label: "speech",
    path: "audio/speech",
    stream: false,
    formats: ["mp3", "wav", "raw"],
  },
];
const MEDIA_DECLARED_GROQ = [
  { operation: "speech", label: "speech", path: "audio/speech", stream: false, formats: null },
  {
    operation: "transcribe",
    label: "transcribe",
    path: "audio/transcriptions",
    stream: false,
    formats: null,
  },
];
const MEDIA_MODELS = {
  bench_enabled: true,
  rails: [
    { rail: "image", label: "Image", model_env: "MODEL_IMAGE", operations: [], refs: [] },
    { rail: "tts", label: "Speech", model_env: "MODEL_TTS", operations: [], refs: [] },
    { rail: "asr", label: "Transcription", model_env: "MODEL_ASR", operations: [], refs: [] },
    { rail: "video", label: "Video", model_env: "MODEL_VIDEO", operations: [], refs: [] },
    { rail: "ocr", label: "OCR", model_env: "MODEL_OCR", operations: [], refs: [] },
    { rail: "audio_gen", label: "Music / SFX", model_env: "MODEL_AUDIO_GEN", operations: [], refs: [] },
  ],
  models: [
    {
      model_ref: "together/flux-schnell",
      provider_id: "together",
      provider_name: "Together AI",
      model_id: "flux-schnell",
      custom: false,
      provider_state: "known",
      placements: [
        { rail: "image", label: "Image", position: "primary", index: 0, paused: false, served: true },
      ],
      declared: MEDIA_DECLARED_TOGETHER,
      modalities: { output: ["image"], tier: "models.dev bucket, exact id", approximate: false },
      health: { benched: false },
      key: { status: "configured", label: "Configured", key_count: 2 },
    },
    {
      model_ref: "groq/not-an-image-model",
      provider_id: "groq",
      provider_name: "Groq",
      model_id: "not-an-image-model",
      custom: false,
      provider_state: "known",
      placements: [
        { rail: "image", label: "Image", position: "fallback 1", index: 1, paused: false, served: false },
      ],
      declared: MEDIA_DECLARED_GROQ,
      modalities: { output: null, tier: null, approximate: false },
      health: { benched: false },
      key: { status: "configured", label: "Configured", key_count: 1 },
    },
    {
      model_ref: "groq/playai-tts",
      provider_id: "groq",
      provider_name: "Groq",
      model_id: "playai-tts",
      custom: false,
      provider_state: "known",
      placements: [
        { rail: "tts", label: "Speech", position: "primary", index: 0, paused: true, served: true },
        // 7.82.0: the same model listed again on its own rail.
        { rail: "tts", label: "Speech", position: "fallback 1", index: 1, paused: true, served: true },
      ],
      declared: MEDIA_DECLARED_GROQ,
      modalities: { output: ["audio"], tier: "cross-provider, exact id", approximate: true },
      health: {
        benched: true,
        reason: "benched: 3 consecutive failures (last: 500 upstream), 42 s left",
        remaining_seconds: 42,
      },
      key: { status: "configured", label: "Configured", key_count: 1 },
    },
    {
      model_ref: "deepinfra/whisper-large-v3",
      provider_id: "deepinfra",
      provider_name: "DeepInfra",
      model_id: "whisper-large-v3",
      custom: false,
      provider_state: "known",
      placements: [
        { rail: "asr", label: "Transcription", position: "primary", index: 0, paused: false, served: true },
      ],
      declared: [
        {
          operation: "transcribe",
          label: "transcribe",
          path: "audio/transcriptions",
          stream: false,
          formats: null,
        },
      ],
      modalities: { output: ["text"], tier: "models.dev bucket, exact id", approximate: false },
      health: { benched: false },
      key: { status: "missing_key", label: "Missing key", key_count: 0 },
    },
  ],
  providers: [
    {
      provider_id: "together",
      display_name: "Together AI",
      custom: false,
      enabled: true,
      declared: MEDIA_DECLARED_TOGETHER,
      rails: ["Image", "Speech", "Transcription"],
      key: { status: "configured", label: "Configured", key_count: 2 },
    },
    {
      provider_id: "custom_acme",
      display_name: "Acme",
      custom: true,
      enabled: true,
      declared: [MEDIA_DECLARED_GROQ[0]],
      rails: ["Speech"],
      key: { status: "configured", label: "Configured", key_count: 2 },
    },
  ],
};

/* The Analytics page's Media card, as /admin/api/analytics/media answers. The
   Speech rail's seconds and the Video rail's bytes were measured by no row,
   and the Transcription rail had no traffic: three kinds of "not measured"
   that must each read as a dash, never as 0. */
const MEDIA_UNMEASURED = {
  images_out: null,
  images_out_measured: 0,
  audio_seconds_out: null,
  audio_seconds_out_measured: 0,
  audio_seconds_in: null,
  audio_seconds_in_measured: 0,
  video_seconds: null,
  video_seconds_measured: 0,
  bytes_out: null,
  bytes_out_measured: 0,
  cost_usd: null,
  cost_usd_measured: 0,
  cost_reported_usd: null,
  cost_reported_usd_measured: 0,
  cost_estimated_usd: null,
  cost_estimated_usd_measured: 0,
  avg_duration_ms: null,
  median_duration_ms: null,
};
const MEDIA_COUNTS_ZERO = {
  requests: 0,
  succeeded: 0,
  failed: 0,
  cancelled: 0,
  video_jobs: 0,
  duration_count: 0,
};
const MEDIA_ANALYTICS = {
  enabled: true,
  window: { since: null, until: null },
  total: 7,
  rails: [
    {
      ...MEDIA_COUNTS_ZERO,
      ...MEDIA_UNMEASURED,
      rail: "image",
      group: "image",
      label: "Image",
      requests: 3,
      succeeded: 2,
      failed: 1,
      duration_count: 3,
      images_out: 3,
      images_out_measured: 2,
      bytes_out: 1500,
      bytes_out_measured: 2,
      avg_duration_ms: 500,
      median_duration_ms: 400,
      /* 7.69.0: one row the host priced, one MCC estimated, one unpriced. */
      cost_usd: 0.12,
      cost_usd_measured: 2,
      cost_reported_usd: 0.04,
      cost_reported_usd_measured: 1,
      cost_estimated_usd: 0.08,
      cost_estimated_usd_measured: 1,
      cost_unpriced: 1,
    },
    {
      ...MEDIA_COUNTS_ZERO,
      ...MEDIA_UNMEASURED,
      rail: "tts",
      group: "tts",
      label: "Speech",
      requests: 2,
      succeeded: 1,
      cancelled: 1,
      duration_count: 1,
      bytes_out: 2048,
      bytes_out_measured: 1,
      avg_duration_ms: 300,
      median_duration_ms: 300,
      cost_unpriced: 2,
    },
    { ...MEDIA_COUNTS_ZERO, ...MEDIA_UNMEASURED, rail: "asr", group: "asr", label: "Transcription" },
    {
      ...MEDIA_COUNTS_ZERO,
      ...MEDIA_UNMEASURED,
      rail: "video",
      group: "video",
      label: "Video",
      requests: 2,
      succeeded: 1,
      failed: 1,
      video_jobs: 1,
      duration_count: 2,
      video_seconds: 8,
      video_seconds_measured: 1,
      avg_duration_ms: 1075,
      median_duration_ms: 1075,
    },
  ],
  models: [
    {
      ...MEDIA_COUNTS_ZERO,
      ...MEDIA_UNMEASURED,
      rail: "image",
      group: "image",
      label: "Image",
      provider: "together",
      provider_name: "Together AI",
      model: "flux",
      requests: 2,
      succeeded: 1,
      failed: 1,
      images_out: 2,
      images_out_measured: 1,
      bytes_out: 1000,
      median_duration_ms: 250,
      avg_duration_ms: 250,
      cost_usd: 0.08,
      cost_usd_measured: 2,
      cost_estimated_usd: 0.08,
      cost_estimated_usd_measured: 2,
      cost_unpriced: 0,
    },
    {
      ...MEDIA_COUNTS_ZERO,
      ...MEDIA_UNMEASURED,
      rail: "video",
      group: "video",
      label: "Video",
      provider: "open_router",
      provider_name: "OpenRouter",
      model: "veo",
      requests: 2,
      succeeded: 1,
      failed: 1,
      video_jobs: 1,
      video_seconds: 8,
      median_duration_ms: 1075,
      avg_duration_ms: 1075,
    },
  ],
  jobs: [
    {
      provider: "open_router",
      provider_name: "OpenRouter",
      model: "veo",
      states: { completed: 1, in_progress: 1, unknown: 1 },
      total: 3,
    },
  ],
  job_states: { completed: 1, in_progress: 1, unknown: 1 },
};

const ROUTES = {
  "/admin/api/media/models": MEDIA_MODELS,
  // 7.92.0: the search index line under the Requests filters.
  "/admin/api/requests/search-index": {
    enabled: true,
    available: true,
    state: "idle",
    percent: null,
    eta_seconds: null,
    coverage: { rows: 480, covered: 480 },
  },
  "/admin/api/analytics/media": MEDIA_ANALYTICS,
  /* Two credential pools for the key manager: one whose keys hold live
     (key, model) 429 benches, and one plain healthy pool that must render
     exactly as it did before model benches existed. */
  "/admin/api/credentials/SCOPED_API_KEY/keys": {
    count: 2,
    locked: false,
    keys: ["nvap...ubCk", "nvap...9fQt"],
    rows: [
      {
        index: 0,
        id: "sha256:1111111111111111",
        masked: "nvap...ubCk",
        key_label: "nvap\u2026ubCk",
        name: "",
        health: null,
      },
      {
        index: 1,
        id: "sha256:2222222222222222",
        masked: "nvap...9fQt",
        key_label: "nvap\u20269fQt",
        name: "",
        health: null,
      },
    ],
    health: [
      {
        index: 0,
        state: "HEALTHY",
        request_count: 12,
        failure_count: 5,
        cooldown_remaining: 0,
        lockout_remaining: 0,
        model_benches: [
          { model: "moonshotai/kimi-k3", remaining: 58.4 },
          { model: "nvidia/nemotron-3-ultra", remaining: 30.0 },
          { model: "minimaxai/minimax-m2", remaining: 12.0 },
          { model: "openai/gpt-oss-120b", remaining: 4.0 },
        ],
      },
      {
        index: 1,
        state: "COOLDOWN",
        request_count: 3,
        failure_count: 3,
        cooldown_remaining: 45,
        lockout_remaining: 0,
        model_benches: [{ model: "moonshotai/kimi-k3", remaining: 45.0 }],
      },
    ],
  },
  /* A pool benched for money rather than for a throttle. Waiting does not
     clear it, so the badge has to say so on the row. */
  "/admin/api/credentials/CREDITS_API_KEY/keys": {
    count: 1,
    locked: false,
    keys: ["cc...9fQt"],
    rows: [
      {
        index: 0,
        id: "sha256:3333333333333333",
        masked: "cc...9fQt",
        key_label: "cc\u20269fQt",
        name: "",
        health: null,
      },
    ],
    health: [
      {
        index: 0,
        state: "COOLDOWN",
        request_count: 4,
        failure_count: 4,
        cooldown_remaining: 55,
        lockout_remaining: 0,
        cooldown_reason: "credits exhausted",
        model_benches: [],
      },
    ],
  },
  "/admin/api/credentials/PLAIN_API_KEY/keys": {
    count: 1,
    locked: false,
    keys: ["nvap...2vLm"],
    rows: [
      {
        index: 0,
        id: "sha256:4444444444444444",
        masked: "nvap...2vLm",
        key_label: "nvap\u20262vLm",
        name: "",
        health: null,
      },
    ],
    health: [
      {
        index: 0,
        state: "HEALTHY",
        request_count: 7,
        failure_count: 0,
        cooldown_remaining: 0,
        lockout_remaining: 0,
        model_benches: [],
      },
    ],
  },
  /* Three keys, the middle one named. The rail, the name boxes, the Move
     buttons at the ends and the status line are all read off this one. */
  "/admin/api/credentials/NAMED_API_KEY/keys": {
    count: 3,
    locked: false,
    keys: ["sk-one...1111", "sk-two...2222", "sk-thr...3333"],
    health: [null, null, null],
    rows: [
      {
        index: 0,
        id: "sha256:aaaaaaaaaaaaaaaa",
        masked: "sk-one...1111",
        key_label: "sk-o\u20261111",
        name: "",
        health: null,
      },
      {
        index: 1,
        id: "sha256:bbbbbbbbbbbbbbbb",
        masked: "sk-two...2222",
        key_label: "sk-t\u20262222",
        name: "Personal <b>card</b>",
        health: null,
      },
      {
        index: 2,
        id: "sha256:cccccccccccccccc",
        masked: "sk-thr...3333",
        key_label: "sk-t\u20263333",
        name: "",
        health: null,
      },
    ],
  },
  /* The web-search pool's own listing, in the same shape and with the same
     two named/unnamed cases, so the shared rail can be rendered for all
     three pool types from one harness run. */
  "/admin/api/websearch/credentials/TAVILY_API_KEY/keys": {
    locked: false,
    keys: ["tvly-o...1111", "tvly-t...2222"],
    health: { keys: [] },
    rows: [
      {
        index: 0,
        id: "sha256:dddddddddddddddd",
        masked: "tvly-o...1111",
        key_label: "tvly…1111",
        name: "",
      },
      {
        index: 1,
        id: "sha256:eeeeeeeeeeeeeeee",
        masked: "tvly-t...2222",
        key_label: "tvly…2222",
        name: "tavily production europe west billing",
      },
    ],
  },
  "/admin/api/config": {
    fields: FIELDS,
    sections: SECTIONS,
    provider_status: [],
    paths: { managed: "/tmp/.env" },
    /* Which harness alias names each global route, exactly as the API joins it
       on from core/tier_refs.py. MODEL_FABLE is absent on purpose: it is a
       Claude alias, not a tier, and `mcc/best` follows MODEL. */
    route_tier_aliases: {
      MODEL: "mcc/best",
      MODEL_MYTHOS: "mcc/cyber",
      MODEL_OPUS: "mcc/good",
      MODEL_SONNET: "mcc/medium",
      MODEL_HAIKU: "mcc/cheap",
      MODEL_VISION: "mcc/vision",
    },
  },
  "/admin/api/onboarding": { dismissed: true, complete: true, steps: [] },
  "/admin/api/mcp-media": MCP_MEDIA_STATE,
  "/admin/api/skills": {
    skill: { name: "mcc-media", version: "8.74.0", files: ["SKILL.md"], total_bytes: 512 },
    targets: [],
  },
  "/admin/api/providers/local-status": { providers: [] },
  "/admin/api/config/validate": { valid: true, errors: [] },
  "/admin/api/version": {
    current: "5.47.1",
    latest: "5.47.1",
    update_available: false,
    checked_at: 1790000000,
  },
  "/admin/api/desktop": { available: false },
  "/admin/api/rtk": {
    installed: false,
    claude: false,
    codex: true,
    pi: false,
    agents: { claude: false, codex: true, pi: false },
  },
  // One of each shape the Coding agents page has to render: an installed
  // harness with a materialised catalogue carrying CLI defaults, a
  // not-installed one whose catalogue was never written, and one whose model
  // list never touches disk.
  "/admin/api/harnesses": {
    harnesses: [
      {
        id: "claude",
        display_name: "Claude Code",
        binary: "claude",
        installed: true,
        binary_path: "/usr/local/bin/claude",
        install_hint: "Install Claude Code with: npm install -g @anthropic-ai/claude-code",
        command: "mcc-claude",
        commands: ["mcc-claude", "mcc-claude-old"],
        command_lines: [
          { command: "mcc-claude", help: "Launch Claude Code through the proxy", kind: "primary" },
          { command: "mcc-claude --discover-models", help: "Also enable the model picker from the catalog", kind: "flag" },
          { command: "mcc-claude-old", help: "Legacy launcher: full proxy environment", kind: "flag" },
          { command: "fcc-claude", help: "Legacy alias for mcc-claude", kind: "legacy" },
          { command: "mcc-rtk enable claude", help: "Wrap Claude Code's shell tool with the token optimizer", kind: "rtk" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Anthropic's Claude Code, pointed here with two environment variables.",
        rtk_agent: true,
        rtk_enabled: false,
        catalogue: null,
      },
      {
        id: "codex",
        display_name: "Codex CLI",
        binary: "codex",
        installed: true,
        binary_path: "/usr/local/bin/codex",
        install_hint: "Install Codex with: npm install -g @openai/codex",
        command: "mcc-codex",
        commands: ["mcc-codex"],
        command_lines: [
          { command: "mcc-codex", help: "Launch Codex through the proxy", kind: "primary" },
          { command: 'mcc-codex exec "<prompt>"', help: "Run Codex non-interactively on one prompt", kind: "flag" },
          { command: "fcc-codex", help: "Legacy alias for mcc-codex", kind: "legacy" },
        ],
        protocol: "openai_responses",
        protocol_label: "OpenAI Responses (POST /v1/responses)",
        summary: "OpenAI's Codex CLI, configured with ephemeral -c assignments.",
        rtk_agent: true,
        rtk_enabled: true,
        catalogue: {
          format: "codex",
          config_env_var: null,
          delivery: "file",
          path: "/home/u/.fcc/codex-model-catalog.json",
          exists: true,
          updated_at: "2026-09-01T09:12:44Z",
          model_count: 12,
          defaulted_model_count: 3,
        },
      },
      {
        id: "pi",
        display_name: "Pi",
        binary: "pi",
        installed: false,
        binary_path: null,
        install_hint: "Install Pi with: curl -fsSL https://pi.dev/install.sh | sh",
        command: "mcc-pi",
        commands: ["mcc-pi"],
        command_lines: [
          { command: "mcc-pi", help: "Launch Pi through the proxy", kind: "primary" },
          { command: "fcc-pi", help: "Legacy alias for mcc-pi", kind: "legacy" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "The Pi coding agent, registered process-locally by a bundled extension.",
        rtk_agent: true,
        rtk_enabled: false,
        catalogue: {
          format: "pi",
          config_env_var: null,
          delivery: "process_local",
          path: null,
          exists: true,
          updated_at: null,
          model_count: null,
          defaulted_model_count: null,
        },
      },
      {
        id: "opencode",
        display_name: "OpenCode",
        binary: "opencode",
        installed: true,
        binary_path: "/usr/local/bin/opencode",
        install_hint: "Install OpenCode with: npm install -g opencode-ai",
        command: "mcc-opencode",
        commands: ["mcc-opencode"],
        command_lines: [
          { command: "mcc-opencode", help: "Launch OpenCode through the proxy", kind: "primary" },
          { command: 'mcc-opencode run "<prompt>"', help: "Run OpenCode non-interactively on one prompt", kind: "flag" },
          { command: "mcc-opencode models mcc", help: "List the models MCC published", kind: "flag" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "OpenCode, pointed at an MCC-owned config file through its own OPENCODE_CONFIG variable.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "opencode",
          config_env_var: "OPENCODE_CONFIG",
          delivery: "file",
          path: "/home/u/.fcc/opencode-config.json",
          exists: false,
          updated_at: null,
          model_count: null,
          defaulted_model_count: null,
          defaulted_record_in_document: true,
        },
      },
      {
        id: "kilo",
        display_name: "Kilo CLI",
        binary: "kilo",
        installed: false,
        binary_path: null,
        install_hint: "Install Kilo CLI with: npm install -g @kilocode/cli",
        command: "mcc-kilo",
        commands: ["mcc-kilo"],
        command_lines: [
          { command: "mcc-kilo", help: "Launch Kilo CLI through the proxy", kind: "primary" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Kilo CLI, a fork of OpenCode that reads the same config schema.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "kilo",
          config_env_var: "KILO_CONFIG",
          delivery: "file",
          path: "/home/u/.fcc/kilo-config.json",
          exists: true,
          updated_at: "2026-09-02T09:12:44Z",
          model_count: 82,
          // Kilo's validator refuses unknown root keys, so the generated file
          // carries no ``_mcc_defaulted`` block to count.
          defaulted_model_count: null,
          defaulted_record_in_document: false,
        },
      },
      {
        id: "commandcode_cli",
        display_name: "Command Code",
        binary: "command-code",
        installed: true,
        binary_path: "/usr/local/bin/command-code",
        install_hint: "Install Command Code with: npm install -g command-code",
        command: "mcc-commandcode",
        commands: ["mcc-commandcode"],
        command_lines: [
          { command: "mcc-commandcode", help: "Launch Command Code through the proxy", kind: "primary" },
          { command: 'mcc-commandcode -p "<prompt>"', help: "Run one prompt non-interactively", kind: "flag" },
          { command: "mcc-commandcode --list-models", help: "List every model Command Code can see", kind: "flag" },
          { command: "mcc-commandcode --disconnect", help: "Remove MCC's provider.mcc key and exit", kind: "flag" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Command Code, which reads one providers.json and no override file.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "commandcode",
          config_env_var: null,
          merged_key: "provider.mcc",
          delivery: "merge",
          path: "/home/u/.commandcode/providers.json",
          exists: true,
          updated_at: "2026-09-02T07:31:02Z",
          model_count: 9,
          defaulted_model_count: 2,
        },
      },
      {
        id: "kimi_code",
        display_name: "Kimi Code",
        binary: "kimi",
        installed: true,
        binary_path: "/home/u/.local/bin/kimi",
        install_hint: "Install Kimi Code with: uv tool install kimi-cli (or: pipx install kimi-cli)",
        command: "mcc-kimi",
        commands: ["mcc-kimi"],
        command_lines: [
          { command: "mcc-kimi", help: "Launch Kimi Code through the proxy", kind: "primary" },
          { command: "mcc-kimi -m mcc/<provider>/<model>", help: "Start on one specific MCC-routed model", kind: "flag" },
          { command: 'mcc-kimi --print -p "<prompt>"', help: "Run one prompt non-interactively", kind: "flag" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Kimi Code, pointed at an MCC-owned config.toml through its own --config-file flag.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "kimi",
          config_env_var: null,
          config_flag: "--config-file",
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/kimi-code-config.toml",
          exists: true,
          updated_at: "2026-09-02T09:04:11Z",
          model_count: 7,
          defaulted_model_count: 1,
        },
      },
      {
        id: "qwen_code",
        display_name: "Qwen Code",
        binary: "qwen",
        installed: true,
        binary_path: "/home/u/.local/bin/qwen",
        install_hint: "Install Qwen Code with: npm install -g @qwen-code/qwen-code",
        command: "mcc-qwen",
        commands: ["mcc-qwen"],
        command_lines: [
          { command: "mcc-qwen", help: "Launch Qwen Code through the proxy", kind: "primary" },
          { command: 'mcc-qwen "<prompt>"', help: "Run one prompt non-interactively", kind: "flag" },
          { command: "mcc-qwen -m anthropic/<provider>/<model>", help: "Start on one specific MCC-routed model", kind: "flag" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Qwen Code, pointed at an MCC-owned settings document through its own QWEN_CODE_SYSTEM_SETTINGS_PATH variable.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "qwen",
          config_env_var: "QWEN_CODE_SYSTEM_SETTINGS_PATH",
          config_flag: null,
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/qwen-code-settings.json",
          exists: true,
          updated_at: "2026-09-02T09:05:11Z",
          model_count: 7,
          defaulted_model_count: 3,
        },
      },
      {
        id: "crush",
        display_name: "Crush",
        binary: "crush",
        installed: false,
        binary_path: null,
        install_hint: "Install Crush with: npm install -g @charmland/crush (or: brew install charmbracelet/tap/crush)",
        command: "mcc-crush",
        commands: ["mcc-crush"],
        command_lines: [
          { command: "mcc-crush", help: "Launch Crush through the proxy", kind: "primary" },
          { command: 'mcc-crush run "<prompt>"', help: "Run one prompt non-interactively and exit", kind: "flag" },
          { command: "mcc-crush models", help: "List every model Crush can see", kind: "flag" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Crush, pointed at an MCC-owned crush.json through its own CRUSH_GLOBAL_CONFIG variable.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "crush",
          config_env_var: "CRUSH_GLOBAL_CONFIG",
          config_flag: null,
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/crush/crush.json",
          exists: false,
          updated_at: null,
          model_count: 0,
          defaulted_model_count: 0,
        },
      },
      {
        id: "cline_cli",
        display_name: "Cline",
        binary: "cline",
        installed: true,
        binary_path: "/usr/local/bin/cline",
        install_hint: "Install Cline with: npm install -g cline",
        command: "mcc-cline",
        commands: ["mcc-cline"],
        command_lines: [
          { command: "mcc-cline", help: "Launch Cline through the proxy", kind: "primary" },
          { command: 'mcc-cline "<prompt>"', help: "Run one prompt non-interactively", kind: "flag" },
          { command: "mcc-cline -m anthropic/<provider>/<model>", help: "Start on one specific MCC-routed model", kind: "flag" },
        ],
        protocol: "openai_chat_completions",
        protocol_label: "OpenAI Chat Completions (POST /v1/chat/completions)",
        summary: "Cline, pointed at a configuration directory this proxy owns through its own --config flag.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "cline",
          config_env_var: null,
          config_flag: "--config",
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/cline/data/settings/providers.json",
          exists: true,
          updated_at: "2026-09-02T10:11:12Z",
          model_count: 6,
          defaulted_model_count: 2,
        },
      },
      {
        id: "goose",
        display_name: "Goose",
        binary: "goose",
        installed: false,
        binary_path: null,
        install_hint: "Install Goose from https://github.com/block/goose/releases",
        command: "mcc-goose",
        commands: ["mcc-goose"],
        command_lines: [
          { command: "mcc-goose", help: "Launch Goose through the proxy", kind: "primary" },
          { command: 'mcc-goose run -t "<prompt>" --no-session', help: "Run one prompt non-interactively", kind: "flag" },
          { command: "mcc-goose info -v", help: "Show the provider, model and context limit this launch resolved", kind: "flag" },
        ],
        protocol: "openai_chat_completions",
        protocol_label: "OpenAI Chat Completions (POST /v1/chat/completions)",
        summary: "Goose, pointed here with six environment variables and no file at all.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: null,
      },
      {
        id: "aider",
        display_name: "Aider",
        binary: "aider",
        installed: true,
        binary_path: "/home/u/.local/bin/aider",
        install_hint: "Install Aider with: uv tool install aider-chat",
        command: "mcc-aider",
        commands: ["mcc-aider"],
        command_lines: [
          { command: "mcc-aider", help: "Launch Aider through the proxy", kind: "primary" },
          { command: 'mcc-aider --message "<prompt>"', help: "Run one prompt non-interactively", kind: "flag" },
          { command: "mcc-aider --list-models openai/anthropic", help: "List every MCC-routed model Aider can see", kind: "flag" },
        ],
        protocol: "openai_chat_completions",
        protocol_label: "OpenAI Chat Completions (POST /v1/chat/completions)",
        summary: "Aider, pointed at a metadata file and a settings file this proxy owns.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "aider",
          config_env_var: null,
          config_flag: "--model-metadata-file",
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/aider-model-metadata.json",
          exists: true,
          updated_at: "2026-09-02T10:12:13Z",
          model_count: 6,
          defaulted_model_count: 1,
        },
      },
      {
        id: "droid",
        display_name: "Droid",
        binary: "droid",
        installed: false,
        binary_path: null,
        install_hint: "Install Droid with: curl -fsSL https://app.factory.ai/cli | sh",
        command: "mcc-droid",
        commands: ["mcc-droid"],
        command_lines: [
          { command: "mcc-droid", help: "Launch Droid through the proxy", kind: "primary" },
          { command: 'mcc-droid exec "<prompt>"', help: "Run one prompt non-interactively", kind: "flag" },
          { command: "mcc-droid doctor", help: "Show the configuration and auth state of this launch", kind: "flag" },
        ],
        protocol: "anthropic_messages",
        protocol_label: "Anthropic Messages (POST /v1/messages)",
        summary: "Factory's Droid, pointed at a runtime settings overlay this proxy owns through --settings.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "droid",
          config_env_var: null,
          config_flag: "--settings",
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/droid-settings.json",
          exists: false,
          updated_at: null,
          model_count: 0,
          defaulted_model_count: 0,
        },
      },
      {
        id: "gemini_cli",
        display_name: "Gemini CLI",
        binary: "gemini",
        installed: true,
        binary_path: "/usr/local/bin/gemini",
        install_hint: "Install Gemini CLI with: npm install -g @google/gemini-cli",
        command: "mcc-gemini",
        commands: ["mcc-gemini"],
        command_lines: [
          { command: "mcc-gemini", help: "Launch Gemini CLI through the proxy", kind: "primary" },
          { command: 'mcc-gemini -p "<prompt>"', help: "Run one prompt non-interactively and exit", kind: "flag" },
          { command: 'mcc-gemini --skip-trust -p "<prompt>"', help: "Gemini CLI refuses a headless run in an untrusted folder", kind: "flag" },
        ],
        protocol: "gemini",
        protocol_label: "Google Gemini (POST /v1beta/models/{model}:generateContent)",
        summary: "Gemini CLI, pointed at an MCC-owned settings document.",
        available: true,
        unavailable_reason: "",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: {
          format: "gemini_cli",
          config_env_var: "GEMINI_CLI_SYSTEM_SETTINGS_PATH",
          config_flag: null,
          merged_key: null,
          delivery: "file",
          path: "/home/u/.fcc/gemini-cli-settings.json",
          exists: true,
          updated_at: "2026-09-02T11:25:00Z",
          model_count: 2,
          defaulted_model_count: 2,
        },
      },
      {
        id: "antigravity",
        display_name: "Antigravity",
        binary: "agy",
        installed: false,
        binary_path: null,
        install_hint: "Install Antigravity from https://antigravity.google",
        command: "",
        commands: [],
        command_lines: [],
        protocol: "gemini",
        protocol_label: "Google Gemini (POST /v1beta/models/{model}:generateContent)",
        summary: "Google's Antigravity CLI speaks a private protocol behind a Google login.",
        available: false,
        unavailable_reason:
          "Antigravity is locked to Google auth -- verified 2026-09-02 against agy 1.0.14.",
        rtk_agent: false,
        rtk_enabled: false,
        catalogue: null,
      },
    ],
  },
  "/admin/api/rtk/gain": {
    available: false,
    reason: "not_installed",
    detail: "No RTK binary was found.",
  },
  "/admin/api/claude/settings": { configured: false },
  "/admin/api/claude/config": { entries: [], values: {}, path: "", parsed: true },
  "/admin/api/providers/custom": { providers: [] },
  "/admin/api/custom-providers/custom_acme/keys": {
    provider_id: "custom_acme",
    env_key: null,
    source: "custom_providers.json",
    locked: false,
    credential_rotation: "failover",
    count: 2,
    keys: ["sk-acm\u2026bbbb", "sk-acm\u2026dddd"],
    health: [
      {
        state: "HEALTHY",
        request_count: 12,
        failure_count: 0,
        cooldown_remaining: 0,
        lockout_remaining: 0,
        model_benches: [],
        index: 0,
        key_label: "sk-acm\u2026bbbb",
      },
      {
        state: "HEALTHY",
        request_count: 4,
        failure_count: 1,
        cooldown_remaining: 0,
        lockout_remaining: 0,
        model_benches: [{ model: "m1", remaining: 42 }],
        index: 1,
        key_label: "sk-acm\u2026dddd",
      },
    ],
    /* `rows` carries the id and the name, which is what turns a custom
       card's key list into a rail. Without it the card renders the
       pre-7.29.0 shape and the shared-rail guards below would pass
       vacuously. The second name is a long one on purpose: 37 characters
       is what set the row's minimum width before 7.34.1. */
    rows: [
      {
        index: 0,
        id: "sha256:1111111111111111",
        masked: "sk-acm\u2026bbbb",
        key_label: "sk-acm\u2026bbbb",
        name: "",
      },
      {
        index: 1,
        id: "sha256:2222222222222222",
        masked: "sk-acm\u2026dddd",
        key_label: "sk-acm\u2026dddd",
        name: "acme production europe west billing",
      },
    ],
  },
  "/admin/api/custom-providers": {
    providers: [
      {
        provider_id: "custom_acme",
        display_name: "Acme",
        base_url: "https://api.acme.example/v1",
        key_count: 2,
        masked_keys: ["sk-acm\u2026bbbb", "sk-acm\u2026dddd"],
        reasoning_effort_enum: ["low", "high", "max"],
        reasoning_field_ignored: false,
        reasoning_probe_status: "learned",
        reasoning_probed_at: "2026-09-01T10:00:00+00:00",
        reasoning_dialect_label: "learned {low, high, max} on 2026-09-01",
        auto_paused_refs: [],
        credential_rotation: "failover",
        proxy: null,
        enabled: true,
        model_count: 0,
        status: "configured",
        models: [],
        added_at: "2026-01-01T00:00:00Z",
        // This host was told it serves two doors, which is what puts a second
        // clause on the card's details line and two ticked boxes in its form.
        surfaces: ["chat_completions", "responses"],
        available_surfaces: [
          {
            value: "chat_completions",
            label: "Chat Completions (/chat/completions)",
          },
          { value: "responses", label: "Responses (/responses)" },
          { value: "messages", label: "Messages (/messages)" },
        ],
        // 7.67.0: and one media endpoint, which puts a media clause on the
        // same line and one ticked box in the Media endpoints group.
        media_operations: ["speech"],
        available_media_operations: [
          { value: "image_generate", label: "Image generation (/images/generations)" },
          { value: "image_edit", label: "Image edits (/images/edits)" },
          { value: "speech", label: "Speech (/audio/speech)" },
          { value: "transcribe", label: "Transcription (/audio/transcriptions)" },
          { value: "translate", label: "Translation (/audio/translations)" },
          { value: "video", label: "Video jobs (/videos, /videos/{id})" },
        ],
      },
      {
        provider_id: "custom_bad_ai",
        display_name: "Bad AI",
        base_url: "https://bad.example/v1",
        key_count: 1,
        masked_keys: ["sk-bad\u2026dddd"],
        credential_rotation: "failover",
        proxy: null,
        enabled: true,
        model_count: 0,
        status: "configured",
        models: [],
        added_at: "2026-01-01T00:00:00Z",
      },
    ],
  },
  "/admin/api/providers/custom_acme/test": {
    provider_id: "custom_acme",
    ok: true,
    models: ["m1", "m2", "m3"],
  },
  /* 8.10.1: the Dialog Provider's own Detect models / Refresh models answer.
     This is deliberately the ONLY place these two models come from: the shared
     `/admin/api/models` route stays empty, because seeding it moved the Models
     page's digest and the design-system baseline is compared against it. A
     provider that has answered two models is what the face has to show, and
     the provider's own route is the honest way to say so. */
  "/admin/api/providers/dialog_provider/test": {
    provider_id: "dialog_provider",
    ok: true,
    models: ["one", "two"],
  },
  /* The Server responsiveness card reads this: what the last gestures
     cost the event loop. Two entries, one of them over the busy
     threshold, so both the ordinary row and the late one are rendered. */
  "/admin/api/loop-health": {
    busy_lag_ms: 500,
    gestures: [
      {
        reason: "the model catalogue is being refreshed",
        max_lag_ms: 2755,
        duration_ms: 4700,
        finished_at: "2026-09-19T12:15:00.000+00:00",
      },
      {
        reason: "a route is being paused",
        max_lag_ms: 84,
        duration_ms: 121,
        finished_at: "2026-09-19T12:14:00.000+00:00",
      },
    ],
  },
  "/admin/api/models": { models: [] },
  "/admin/api/model-admin": MODEL_ADMIN_PAGE,
  "/admin/api/model-admin/visibility/bulk": BULK_RESULT,
  "/admin/api/model-admin/visibility/toggle": {
    visible: false,
    honored: true,
    visibility: { allow: [], deny: [] },
  },
  "/admin/api/model-admin/visibility": { visibility: { allow: [], deny: [] } },
  "/admin/api/model-admin/visibility/migrate-globs": {
    providers: ["beta"],
    removed_patterns: ["beta/model-00:free", "beta/model-05:free"],
    added_patterns: ["beta/*"],
    hidden_before: 9,
    hidden_after: 9,
    identical: true,
    pattern_count_before: 3,
    pattern_count_after: 2,
    previous: { allow: [], deny: ["*:free"] },
    applied: false,
  },
  "/admin/api/requests/optimization-stats": {
    enabled: true,
    series_days: 14,
    total_requests: 157906,
    answered_locally: 3252,
    tokens_saved: 15300000,
    window: { since: null, until: null },
    rules: [
      {
        rule: "title_generation_skip",
        label: "Title generation skip",
        description: "Claude Code asking a model to name your session.",
        answer: "Conversation",
        env_key: "ENABLE_TITLE_GENERATION_SKIP",
        enabled: true,
        requests: 3122,
        tokens_saved: 14300000,
        tokens_reported: 3122,
        daily: daily(14),
      },
      {
        rule: "suggestion_mode_skip",
        label: "Suggestion mode skip",
        description: "The suggested next message Claude Code offers you.",
        answer: "",
        env_key: "ENABLE_SUGGESTION_MODE_SKIP",
        enabled: true,
        // Registered, never fired: a real zero count, an unknown saving.
        requests: 0,
        tokens_saved: null,
        tokens_reported: 0,
        daily: [],
      },
    ],
  },
  "/admin/api/requests/stats": {
    enabled: true,
    total: 157906,
    by_provider: [
      {
        key: "nous_portal",
        requests: 106434,
        tokens_in: 3900,
        cache_read_tokens: 96100,
        cache_write_tokens: 0,
        cache_reported: 106434,
        errors: 0,
      },
      {
        key: "chatgpt_oauth",
        requests: 9736,
        tokens_in: 5000,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        // Reports nothing: must render an em dash, never 0.0%.
        cache_reported: 0,
        errors: 0,
      },
      {
        key: "local:title_generation_skip",
        requests: 3122,
        tokens_in: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        cache_reported: 0,
        errors: 0,
      },
    ],
    by_model: [],
    by_key: [],
    // Same shape as by_provider, with the display names alongside: the page
    // is not allowed to carry a registry of its own.
    by_harness: [
      {
        key: "opencode",
        requests: 90210,
        errors: 41,
        tokens_in: 3900,
        tokens_out: 12400,
        cache_read_tokens: 96100,
        cache_write_tokens: 0,
        avg_duration_ms: 2410,
      },
      {
        key: "claude",
        requests: 61003,
        errors: 0,
        tokens_in: 1200,
        tokens_out: 8800,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        avg_duration_ms: 1880,
      },
      {
        key: "unknown",
        requests: 6693,
        errors: 12,
        tokens_in: 0,
        tokens_out: 0,
        cache_read_tokens: 0,
        cache_write_tokens: 0,
        avg_duration_ms: null,
      },
    ],
    harness_labels: {
      opencode: "OpenCode",
      claude: "Claude Code",
      unknown: "Unknown",
    },
    series: [],
    top_errors: [],
    fallback_routes: [],
    diverted_routes: [],
    recovery: { early_retries: 41, midstream_recoveries: 7, salvages: 3 },
    coverage: {},
  },
  /* The Docs page. The html here is what the *server* produced -- the point
     of the assertions below is that the page places it and wires the two
     link lists beside it, never that it parsed anything. */
  "/admin/api/docs": {
    documents: [
      {
        slug: "readme",
        title: "README",
        summary: "What MCC is.",
        github_url: "https://github.com/FiredMosquito831/my-claude-code/blob/main/README.md",
      },
      {
        slug: "usage",
        title: "Usage",
        summary: "Running the server.",
        github_url: "https://github.com/FiredMosquito831/my-claude-code/blob/main/docs/USAGE.md",
      },
    ],
  },
  "/admin/api/docs/readme": {
    slug: "readme",
    title: "README",
    summary: "What MCC is.",
    github_url: "https://github.com/FiredMosquito831/my-claude-code/blob/main/README.md",
    html:
      '<h2 id="install">Install</h2><p>Text.</p>' +
      '<h3 id="windows">Windows</h3>' +
      '<table class="guide-table"><tbody><tr><td>1</td></tr></tbody></table>' +
      '<a href="#doc-usage">see usage</a>' +
      '<pre><code>long line</code></pre>',
    headings: [
      { anchor: "install", text: "Install", level: 2 },
      { anchor: "windows", text: "Windows", level: 3 },
    ],
  },
  "/admin/api/requests": {
    total: 480,
    rows: [
      { id: "req-explicit", harness: "opencode",
        ts_iso: "2026-09-02T10:00:00Z",
        endpoint: "/v1/messages",
        protocol: "anthropic_messages",
        provider: "nous_portal",
        key_label: "NOUS_API_KEY",
        requested_model: "claude-sonnet-4",
        resolved_model: "hermes-4-405b",
        status: "success",
        tokens_in: 120,
        tokens_out: 340,
        ttft_ms: 410,
        duration_ms: 2100,
      },
      { id: "req-ua", harness: "claude",
        ts_iso: "2026-09-02T10:00:00Z",
        endpoint: "/v1/messages",
        protocol: "anthropic_messages",
        provider: "nous_portal",
        key_label: "NOUS_API_KEY",
        requested_model: "claude-sonnet-4",
        resolved_model: "hermes-4-405b",
        status: "success",
        tokens_in: 120,
        tokens_out: 340,
        ttft_ms: 410,
        duration_ms: 2100,
      },
      { id: "req-none", harness: "unknown",
        ts_iso: "2026-09-02T10:00:00Z",
        endpoint: "/v1/messages",
        protocol: "anthropic_messages",
        provider: "nous_portal",
        key_label: "NOUS_API_KEY",
        requested_model: "claude-sonnet-4",
        resolved_model: "hermes-4-405b",
        status: "success",
        tokens_in: 120,
        tokens_out: 340,
        ttft_ms: 410,
        duration_ms: 2100,
      },
    ],
  },
  // The launcher stated what it is: the modal has to say so rather than
  // present an inference as a fact.
  "/admin/api/requests/req-explicit": {
    id: "req-explicit",
    harness: "opencode",
    // 7.47.0: frames mode ran and sent four empty deltas.
    keepalive_frames: 4,
    headers: {
      "x-mcc-harness": "opencode",
      "user-agent": "opencode/1.18.26",
    },
        ts_iso: "2026-09-02T10:00:00Z",
        endpoint: "/v1/messages",
        protocol: "anthropic_messages",
        provider: "nous_portal",
        key_label: "NOUS_API_KEY",
        requested_model: "claude-sonnet-4",
        resolved_model: "hermes-4-405b",
        status: "success",
        tokens_in: 120,
        tokens_out: 340,
        ttft_ms: 410,
        duration_ms: 2100,
  },
  // No header: the id was inferred from the user-agent, version and all.
  "/admin/api/requests/req-ua": {
    id: "req-ua",
    harness: "claude",
    // Frames mode ran and was never needed: a fact, so it is shown.
    keepalive_frames: 0,
    headers: { "user-agent": "claude-cli/2.0.14 (external, cli)" },
        ts_iso: "2026-09-02T10:00:00Z",
        endpoint: "/v1/messages",
        protocol: "anthropic_messages",
        provider: "nous_portal",
        key_label: "NOUS_API_KEY",
        requested_model: "claude-sonnet-4",
        resolved_model: "hermes-4-405b",
        status: "success",
        tokens_in: 120,
        tokens_out: 340,
        ttft_ms: 410,
        duration_ms: 2100,
  },
  // Nothing identified itself at all.
  "/admin/api/requests/req-none": {
    id: "req-none",
    harness: "unknown",
    headers: { "user-agent": "python-httpx" },
        ts_iso: "2026-09-02T10:00:00Z",
        endpoint: "/v1/messages",
        protocol: "anthropic_messages",
        provider: "nous_portal",
        key_label: "NOUS_API_KEY",
        requested_model: "claude-sonnet-4",
        resolved_model: "hermes-4-405b",
        status: "success",
        tokens_in: 120,
        tokens_out: 340,
        ttft_ms: 410,
        duration_ms: 2100,
  },
  // Every agent's tier state. `codex` overrides Best -- the state the card has
  // to render as a rail -- and every other agent follows the global chain,
  // which on this fixture has all five tiers collapsed onto MODEL.
  "/admin/api/harness-tiers": {
    tiers: [
      { id: "best", label: "Best", ref: "mcc/best", route_label: "Default", env_var: "MODEL", inherits_default: false,
        global: { primary: "nvidia_nim/one", fallbacks: ["open_router/two"], paused: [], paused_label: "MODEL_PAUSED", source: "global" } },
      { id: "good", label: "Good", ref: "mcc/good", route_label: "Opus", env_var: "MODEL_OPUS", inherits_default: true,
        global: { primary: "nvidia_nim/one", fallbacks: [], paused: [], paused_label: "MODEL_PAUSED", source: "global" } },
      { id: "medium", label: "Medium", ref: "mcc/medium", route_label: "Sonnet", env_var: "MODEL_SONNET", inherits_default: true,
        global: { primary: "nvidia_nim/one", fallbacks: [], paused: [], paused_label: "MODEL_PAUSED", source: "global" } },
      { id: "cheap", label: "Cheap", ref: "mcc/cheap", route_label: "Haiku", env_var: "MODEL_HAIKU", inherits_default: true,
        global: { primary: "nvidia_nim/one", fallbacks: [], paused: [], paused_label: "MODEL_PAUSED", source: "global" } },
      { id: "vision", label: "Vision", ref: "mcc/vision", route_label: "Vision", env_var: "MODEL_VISION", inherits_default: true,
        global: { primary: "nvidia_nim/one", fallbacks: [], paused: [], paused_label: "MODEL_PAUSED", source: "global" } },
    ],
    harnesses: {},
  },
  // The Proxying page. One provider that already has a chain of two proxies
  // plus Direct, and one subscription-login provider that has none -- the two
  // states the card has to render differently.
  "/admin/api/proxy-chains": {
    vocabulary: {
      policies: [
        { id: "single", help: "Always the first entry that is not paused." },
        { id: "round_robin", help: "Spreads requests across every healthy entry. This is the one that multiplies a per-address allowance." },
        { id: "least_used", help: "Picks the entry with the fewest requests so far." },
        { id: "failover", help: "Pins to the first healthy entry and moves only after a failure you selected. Four proxies still use one address until it fails." },
      ],
      default_policy: "failover",
      kinds: [
        { id: "invalid_request", state: "selectable", reason: "The request body is the problem." },
        { id: "model_rejected", state: "selectable", reason: "The model does not exist on that endpoint." },
        { id: "context_length", state: "selectable", reason: "A larger context window is the fix." },
        { id: "authentication", state: "refused", reason: "A new address does not fix a rejected key." },
        { id: "permission", state: "refused", reason: "A new address does not fix a refused scope." },
        { id: "quota", state: "recommended", reason: "" },
        { id: "rate_limit", state: "recommended", reason: "" },
        { id: "overloaded", state: "selectable", reason: "The provider is busy." },
        { id: "timeout", state: "recommended", reason: "" },
        { id: "upstream", state: "selectable", reason: "A fault on the provider's side." },
        { id: "unavailable", state: "selectable", reason: "A dead or refused connection." },
      ],
      default_kinds: ["quota", "rate_limit", "timeout"],
      scopes: ["provider", "credential"],
      max_entries: 12,
      switch_bound: { min: 1, max: 5, default: 2 },
      tls_intercepted: "intercepted",
      // The shipped answer: nothing is measuring these addresses until an
      // operator says so, and no exit-IP URL is named.
      checker: { enabled: false, interval_minutes: 30, exit_ip_configured: false },
      /* The readers this install ships. MCC ships no feed, so this is the
         whole of what the Add form can offer: formats, never sources. All
         seven, because the picker offers all seven and a fixture with two
         could not catch one being dropped from the list. */
      parsers: [
        { id: "proxyscrape", label: "JSON: proxies[] with ip_data", shape: "JSON with per-address metadata under a \"proxies\" key." },
        { id: "databay", label: "JSON: data[] with \"iso\" and \"ssl\"", shape: "JSON with per-address metadata under a \"data\" key." },
        { id: "geonode", label: "JSON: data[] with \"protocols\" and \"anonymityLevel\"", shape: "JSON with per-address metadata under a \"data\" key." },
        { id: "hproxy", label: "JSON array with \"protocols\" and \"alive\"", shape: "A plain JSON array of addresses." },
        { id: "proxifly", label: "JSON array with \"https\" and \"geolocation\"", shape: "A plain JSON array of addresses." },
        { id: "monosans", label: "JSON array with \"host\" and seconds", shape: "A plain JSON array of addresses keyed by \"host\"." },
        { id: "lines", label: "Plain text: one ip:port per line", shape: "Plain ip:port lines with # for a comment, read as http." },
      ],
      feed_name_max_length: 60,
      max_feeds: 20,
      /* What a press of Fetch is about to do, in the operator's own numbers.
         `candidates_max: 0` is the shipped default and means UNLIMITED -- it
         is here as 0 on purpose, because `Number(x) || 60` cannot tell 0 from
         absent and that exact mistake put a retired cap back on this page four
         times in 7.19.0. */
      fetch: {
        concurrency: 100,
        concurrency_mode: "fixed",
        check_depth: "tls",
        connect_timeout_seconds: 5.0,
        check_timeout_seconds: 10.0,
        candidates_max: 0,
      },
    },
    /* Feeds the OPERATOR added, because from 7.18.0 MCC ships none. This array
       was once missing from the fixture entirely, which is why nothing caught
       the page counting its own ticks -- the feed panel rendered empty in
       every test, so no test could press Fetch. It now carries the three
       states a row can be in, for the same reason: a form with no fixture rows
       is untested by construction.

       1. `fd_custom01` -- a feed somebody typed on this install, switched on.
       2. `databay`     -- one converted from a pre-7.18.0 built-in. It keeps
                           the id the old store used, which is what makes a
                           migrated row recognisable in the file itself.
       3. `fd_broken03` -- a feed whose parser this install does not ship
                           (`readable: false`). A hand-edited store, or a
                           reader retired in a later release. The row must ask
                           for a format rather than silently offering nothing,
                           and it must NOT be counted by the Fetch button. */
    feeds: [
      {
        id: "fd_custom01",
        name: "My mirror",
        url: "https://lists.example.com/socks5.json",
        parser: "proxifly",
        parser_shape: "A plain JSON array of addresses, each with one protocol, an https flag, an anonymity level and a country.",
        readable: true,
        observed: "A trial read found 214 addresses.",
        tls_strict: false,
        enabled: true,
      },
      {
        id: "databay",
        name: "Databay (TLS-strict)",
        url: "https://databay.com/api/v1/proxy-list?protocol=socks5&ssl=strict&limit=300",
        parser: "databay",
        parser_shape: 'JSON with per-address metadata under a "data" key: protocol, country as an ISO code, an SSL flag, latency, uptime and a last-checked time.',
        readable: true,
        observed: "JSON whose own ssl=strict filter selects for a tunnel that leaves the destination's certificate checkable.",
        tls_strict: true,
        enabled: false,
      },
      {
        id: "fd_broken03",
        name: "A list in a format MCC stopped reading",
        url: "https://lists.example.com/mystery.txt",
        parser: "",
        parser_shape: "",
        readable: false,
        observed: "",
        tls_strict: false,
        enabled: true,
      },
    ],
    /* Addresses on offer. This array was `[]`, which is the same shape of hole
       the missing `feeds` array was: with no candidate in the fixture no test
       could tick one, so a selection feature would have been untested by
       construction. Six is enough to prove every axis the page sorts and
       filters on -- feeds agreeing, scheme, latency, and an address the
       checker has already refused. */
    candidates: [
      {
        proxy: "px_cand0001", label: "203.0.113.21:8080", scheme: "http",
        source_count: 4,
        sources: [
          { id: "proxyscrape", name: "ProxyScrape" },
          { id: "hproxy", name: "HProxy" },
          { id: "databay", name: "Databay (TLS-strict)" },
          { id: "geonode", name: "Geonode" },
        ],
        country: "DE", anonymity: "elite", https_ok: true,
        latency_ms: 210, uptime_pct: 96, last_check: { at: "2026-09-17T12:00:00Z", ok: true, latency_ms: 190, tls: "strict", detail: "", exit_ip: "", depth: "tls" }, refused: false, working: true, checked_for: "nvidia_nim", checked_for_name: "NVIDIA NIM", untested: false,
      },
      {
        proxy: "px_cand0002", label: "203.0.113.22:1080", scheme: "socks5h",
        source_count: 2,
        sources: [
          { id: "proxyscrape", name: "ProxyScrape" },
          { id: "geonode", name: "Geonode" },
        ],
        country: "NL", anonymity: "anonymous", https_ok: true,
        latency_ms: 480, uptime_pct: 81, last_check: { at: "2026-09-17T12:00:00Z", ok: true, latency_ms: 420, tls: "strict", detail: "", exit_ip: "", depth: "tls" }, refused: false, working: true, checked_for: "nvidia_nim", checked_for_name: "NVIDIA NIM", untested: false,
      },
      {
        // The one the checker will catch terminating TLS when it is added.
        proxy: "px_cand0003", label: "203.0.113.23:3128", scheme: "http",
        source_count: 1,
        sources: [{ id: "proxyscrape", name: "ProxyScrape" }],
        country: "US", anonymity: "transparent", https_ok: false,
        latency_ms: 1200, uptime_pct: 40, last_check: { at: "2026-09-17T12:00:00Z", ok: true, latency_ms: 980, tls: "strict", detail: "", exit_ip: "", depth: "tls" }, refused: false, working: true, checked_for: "nvidia_nim", checked_for_name: "NVIDIA NIM", untested: false,
      },
      {
        // The one that simply will not answer: added, benched, routed around.
        proxy: "px_cand0004", label: "203.0.113.24:1080", scheme: "socks5h",
        source_count: 1,
        sources: [{ id: "hproxy", name: "HProxy" }],
        country: "", anonymity: "", https_ok: false,
        latency_ms: null, uptime_pct: null, last_check: null, refused: false, working: false, checked_for: "", checked_for_name: "", untested: true,
      },
      {
        proxy: "px_cand0005", label: "203.0.113.25:8080", scheme: "http",
        source_count: 3,
        sources: [
          { id: "proxyscrape", name: "ProxyScrape" },
          { id: "databay", name: "Databay (TLS-strict)" },
          { id: "geonode", name: "Geonode" },
        ],
        country: "FR", anonymity: "elite", https_ok: true,
        latency_ms: 95, uptime_pct: 99, last_check: { at: "2026-09-17T12:00:00Z", ok: true, latency_ms: 88, tls: "strict", detail: "", exit_ip: "", depth: "request" }, refused: false, working: true, checked_for: "nvidia_nim", checked_for_name: "NVIDIA NIM", untested: false,
      },
      {
        // Already refused by an earlier check, and still listed: an operator
        // whose offer list got shorter has to be able to see why.
        proxy: "px_cand0006", label: "203.0.113.26:8080", scheme: "http",
        source_count: 2,
        sources: [
          { id: "proxyscrape", name: "ProxyScrape" },
          { id: "hproxy", name: "HProxy" },
        ],
        country: "SG", anonymity: "elite", https_ok: true,
        latency_ms: 300, uptime_pct: 70,
        last_check: {
          at: new Date(Date.now() - 900000).toISOString(), ok: false,
          latency_ms: 77, tls: "intercepted",
          detail: "this proxy breaks certificate validation -- MCC will not route through it",
          exit_ip: "",
        },
        refused: true,
        // Refused, and therefore NOT on the offer any more since 7.21.0. It is
        // in the fixture because a store that already held one has to render
        // without the page assuming every row is working.
        working: false,
        checked_for: "nvidia_nim",
        checked_for_name: "NVIDIA NIM",
        untested: false,
      },
    ],
    /* The durably-refused addresses, which are counted by a fetch and, since
       7.35.1, listed. They are NOT candidates -- the store keeps them so a
       later sweep does not offer them again -- so they arrive on their own
       key, carrying only what a person needs to recognise one: what it was,
       why it was refused, and when. Nothing here is a handle an Add gesture
       reads, and the tests check that no such gesture appears beside them. */
    refused_addresses: [
      {
        proxy: "px_ref0001",
        label: "198.51.100.70:8080",
        scheme: "http",
        reason:
          "this proxy breaks certificate validation -- MCC will not route through it",
        at: new Date(Date.now() - 1800000).toISOString(),
        checked_for: "nvidia_nim",
        checked_for_name: "NVIDIA NIM",
      },
      {
        proxy: "px_ref0002",
        label: "198.51.100.71:1080",
        scheme: "socks5h",
        reason:
          "this proxy breaks certificate validation -- MCC will not route through it",
        at: new Date(Date.now() - 7200000).toISOString(),
        checked_for: "nvidia_nim",
        checked_for_name: "NVIDIA NIM",
      },
    ],
    // Addresses in a chain that got there by passing a check. It is what tells
    // "every address that passed is already in a chain" apart from "you
    // discarded them", and the page must read it as a number, not truthiness.
    chained_passing: 1,
    // The chain file cannot be read (7.78.8): the red banner's sentence. Sent
    // only while it is true; here so the banner is seen rendering it.
    store_problem:
      "C:/Users/u/.mcc/proxy_chains.json cannot be parsed: it is not valid JSON (Expecting value: line 1 column 1 (char 0)). Refused until it can be read, never sent from this computer's address: nvidia_nim. MCC does not rewrite the file and saves on the Proxying page are refused while it cannot be read: fix or remove it, then restart MCC.",
    providers: [
      {
        provider_id: "nvidia_nim",
        display_name: "NVIDIA NIM",
        group: "inference",
        custom: false,
        oauth: false,
        key_count: 2,
        env_var: "NVIDIA_NIM_PROXY",
        // A destination to test an address against. Without one no provider is
        // offered as a destination at all, which is a real state of this page
        // and the reason the second provider below deliberately has none.
        base_url: "https://integrate.api.nvidia.com/v1",
        inherited_label: "203.0.113.7:1080",
        inherited_scheme: "socks5h",
        chain: {
          enabled: true,
          policy: "failover",
          scope: "provider",
          max_switches: 2,
          on: ["quota", "rate_limit", "timeout"],
          oauth_acknowledged: false,
          entries: [
            { proxy: "px_aaaa1111", paused: false, direct: false, label: "203.0.113.7:1080", scheme: "socks5h", source: "manual", source_count: 1,
              refused: false,
              last_check: { at: new Date(Date.now() - 120000).toISOString(), ok: true, latency_ms: 412, tls: "strict", detail: "", exit_ip: "" },
              health: { state: "healthy", checked: true, requests: 9, successes: 8, failures: 1, cooldown_remaining: 0, refused: false, reason: null } },
            { proxy: "px_bbbb2222", paused: false, direct: false, label: "198.51.100.9:8080", scheme: "http", source: "manual", source_count: 1,
              refused: false,
              last_check: { at: new Date(Date.now() - 600000).toISOString(), ok: false, latency_ms: null, tls: "unknown", detail: "198.51.100.9:8080 refused the connection", exit_ip: "" },
              health: { state: "unreachable", checked: true, requests: 3, successes: 0, failures: 3, cooldown_remaining: 300, refused: false, reason: "ConnectTimeout -- benched 300s" } },
            // The address the checker caught terminating TLS. Still on the
            // card, struck through and refused: an operator whose chain got
            // shorter has to be able to see why.
            { proxy: "px_cccc3333", paused: false, direct: false, label: "192.0.2.44:3128", scheme: "http", source: "manual", source_count: 1,
              refused: true,
              last_check: { at: new Date(Date.now() - 300000).toISOString(), ok: false, latency_ms: 88, tls: "intercepted", detail: "this proxy breaks certificate validation -- MCC will not route through it", exit_ip: "" },
              health: { state: "intercepted", checked: true, requests: 0, successes: 0, failures: 1, cooldown_remaining: 0, refused: true, reason: "this proxy breaks certificate validation -- MCC will not route through it" } },
            { proxy: "", paused: false, direct: true, label: "", scheme: "", source: "", source_count: 0,
              refused: false, last_check: null,
              health: { state: "unknown", checked: false, requests: 0, successes: 0, failures: 0, cooldown_remaining: 0, refused: false, reason: null } },
          ],
        },
        /* How this provider routes right now (7.78.8), each the server's own
           sentence, rendered as given. The server sends a key only when it has
           something to say; both are here so the card is seen rendering each. */
        refusal:
          "Not sent: NVIDIA NIM's proxy chain has no usable entry (all 3 entries are paused) and Direct fallback is off, so this request would have gone out from this computer's own address. Resume or add an entry, or switch Direct fallback on: Proxying page -> NVIDIA NIM -> \"Fall back to this machine's own address\".",
        not_routing:
          "Saved -- not routing yet: the provider could not be rebuilt (RuntimeError: boom). Requests still go the way they went before this save. Restart MCC, or press Save again.",
        // 7.79.2: where a Direct dial to this provider really leaves from.
        system_proxy: "corp-proxy.test:3128",
      },
      {
        provider_id: "chatgpt_oauth",
        display_name: "ChatGPT (OAuth)",
        group: "subscription",
        custom: false,
        oauth: true,
        key_count: 1,
        env_var: "CHATGPT_OAUTH_PROXY",
        // No https base URL, so there is nothing to verify a stranger's tunnel
        // against and this provider is not offered as a destination. The page
        // has to say why rather than silently dropping it from the picker.
        base_url: "",
        inherited_label: "",
        inherited_scheme: "",
        chain: null,
      },
    ],
  },
  "/admin/api/desktop-apps": {
    apps: [
      { id: "codex_desktop", display_name: "Codex desktop",
        summary: "Codex desktop and CLI share one config document.",
        status: "servable", doc_url: "https://example.invalid/codex",
        unavailable_reason: "", protocol: "openai_chat_completions",
        base_url: "http://127.0.0.1:8082/v1", token_form: "env_name_field",
        token_reference: "", token_env_var: "MCC_AUTH_TOKEN",
        attribution_header: "http_headers", restart_required: true,
        open_command: "codex", notes: ["Codex has no UI for picking a model."],
        instruction_fields: [], owned_key: "model_providers.mcc",
        display_path: "~/.codex/config.toml", sidecar_path: "",
        overwrites: ["model_provider", "model"], sets_default_model: true,
        probe: { state: "configured", document_path: "/home/u/.codex/config.toml",
          document_exists: true, error: "", token_env_present: true,
          restorable: true },
        // 7.100.0: MCC's media server in the app's own file, not added yet.
        mcp: { state: "absent", key: "mcp_servers.mcc_media",
          display_path: "~/.codex/config.toml",
          document_path: "/home/u/.codex/config.toml", document_exists: true,
          backup_path: "", error: "", managed_by: "", fallback: false,
          installed: true, ask_map: "",
          asks: "Codex asks before each media tool that spends money: none of them is marked read-only.",
          note: "The Codex CLI reads this file too, so plain codex gets the server as well." } },
      { id: "opencode_desktop", display_name: "OpenCode desktop",
        summary: "OpenCode expands {env:...} references.",
        status: "servable", doc_url: "https://example.invalid/opencode",
        unavailable_reason: "", protocol: "openai_chat_completions",
        base_url: "http://127.0.0.1:8082/v1", token_form: "env_reference",
        token_reference: "{env:MCC_AUTH_TOKEN}", token_env_var: "MCC_AUTH_TOKEN",
        attribution_header: "headers", restart_required: true,
        open_command: "opencode", notes: [], instruction_fields: [],
        owned_key: "provider.mcc", display_path: "%APPDATA%/opencode/opencode.json",
        sidecar_path: "", overwrites: [], sets_default_model: false,
        probe: { state: "drifted", document_path: "/home/u/opencode.json",
          document_exists: true, error: "", token_env_present: false,
          restorable: false },
        mcp: { state: "added", key: "mcp.mcc_media",
          display_path: "~/.config/opencode/opencode.json",
          document_path: "/home/u/opencode.json", document_exists: true,
          backup_path: "/home/u/opencode.json.mcc-backup", error: "",
          managed_by: "", fallback: false, installed: true, ask_map: "permission",
          asks: "OpenCode does not ask before a tool by default, so MCC also sets OpenCode's own ask for the media tools that spend money, in the same file.",
          note: "" } },
      { id: "goose_desktop", display_name: "Goose desktop",
        summary: "MCC owns a whole file and names it in config.yaml.",
        status: "servable", doc_url: "https://example.invalid/goose",
        unavailable_reason: "", protocol: "openai_chat_completions",
        base_url: "http://127.0.0.1:8082", token_form: "env_only",
        token_reference: "", token_env_var: "MCC_AUTH_TOKEN",
        attribution_header: "", restart_required: true, open_command: "goose",
        notes: ["Goose ignores API keys written into config.yaml."],
        instruction_fields: [], owned_key: "",
        display_path: "%APPDATA%/Block/goose/config/config.yaml",
        sidecar_path: "%APPDATA%/Block/goose/config/custom_providers/mcc.json",
        overwrites: ["GOOSE_PROVIDER"], sets_default_model: false,
        probe: { state: "installed", document_path: "/home/u/config.yaml",
          document_exists: false, error: "", token_env_present: false,
          restorable: false } },
      { id: "crush_desktop", display_name: "Crush",
        summary: "Charm's Crush expands $VAR.", status: "servable",
        doc_url: "https://example.invalid/crush", unavailable_reason: "",
        protocol: "openai_chat_completions", base_url: "http://127.0.0.1:8082/v1",
        token_form: "env_reference", token_reference: "$MCC_AUTH_TOKEN",
        token_env_var: "MCC_AUTH_TOKEN", attribution_header: "extra_headers",
        restart_required: true, open_command: "crush", notes: [],
        instruction_fields: [], owned_key: "providers.mcc",
        display_path: "~/.config/crush/crush.json", sidecar_path: "",
        overwrites: [], sets_default_model: false,
        probe: { state: "not_installed", document_path: "/home/u/crush.json",
          document_exists: false, error: "", token_env_present: false,
          restorable: false } },
      // Servable since 6.56.0, against the configuration library Anthropic's
      // MDM page documents. MCC owns a whole document there and merges one
      // foreign key of _meta.json.
      { id: "claude_desktop", display_name: "Claude Desktop",
        summary: "Claude Desktop has a native gateway mode.",
        status: "servable", doc_url: "https://example.invalid/claude",
        unavailable_reason: "", protocol: "anthropic_messages",
        base_url: "http://127.0.0.1:8082", token_form: "mcc_owned_file",
        token_reference: "", token_env_var: "",
        attribution_header: "inferenceCustomHeaders", restart_required: true,
        open_command: "",
        notes: ["Relaunch Claude Desktop to load it."],
        instruction_fields: [
          { label: "Inference provider", value: "Gateway" },
          { label: "Gateway base URL", value: "http://127.0.0.1:8082" },
          { label: "Gateway auth scheme", value: "Bearer" },
          { label: "Credential kind", value: "Static API key" },
          { label: "Custom headers", value: "x-mcc-harness: claude_desktop" },
        ],
        owned_key: 'entries[id == "mcc-9c2f"]',
        display_path: "%LOCALAPPDATA%/Claude-3p/configLibrary/_meta.json",
        sidecar_path: "%LOCALAPPDATA%/Claude-3p/configLibrary/mcc-9c2f.json",
        sidecar_keys: [
          "inferenceProvider", "inferenceGatewayBaseUrl",
          "inferenceGatewayApiKey", "inferenceCredentialKind",
          "modelDiscoveryEnabled", "inferenceCustomHeaders",
        ],
        managed_source_labels: [
          "Machine policy (HKLM\\SOFTWARE\\Policies\\Claude)",
        ],
        overwrites: ["appliedId"], sets_default_model: false,
        probe: { state: "configured",
          document_path: "/home/u/Claude-3p/configLibrary/_meta.json",
          document_exists: true, error: "", token_env_present: false,
          restorable: true, managed_by: "", managed_keys: [] },
        // The fallback below MCC's own document (decision 9).
        mcp: { state: "absent", key: "mcpServers.mcc_media",
          display_path: "%LOCALAPPDATA%\\Claude-3p\\claude_desktop_config.json",
          document_path: "/home/u/Claude-3p/claude_desktop_config.json",
          document_exists: true, backup_path: "", error: "", managed_by: "",
          fallback: true, installed: true, ask_map: "",
          asks: "Claude Desktop asks before each tool: MCC writes no tool policy.",
          note: "Fallback, 60 s tool limit there. Use it only if, after a relaunch, the media tools from MCC's own document did not show up." } },
      // A machine whose organisation manages the app: the card has no button
      // at all, and says what is enforcing that.
      { id: "roo_code", display_name: "Roo Code (VS Code)",
        summary: "Roo Code publishes an import hook.",
        status: "servable", doc_url: "https://example.invalid/roo",
        unavailable_reason: "", protocol: "openai_chat_completions",
        base_url: "http://127.0.0.1:8082/v1", token_form: "mcc_owned_file",
        token_reference: "", token_env_var: "", attribution_header: "",
        restart_required: false, open_command: "code", notes: [],
        instruction_fields: [], owned_key: "roo-cline.autoImportSettingsPath",
        display_path: "%APPDATA%/Code/User/settings.json",
        sidecar_path: "<MCC config dir>/roo-code-settings.json",
        sidecar_keys: [], managed_source_labels: ["Device policy"],
        overwrites: ["roo-cline.autoImportSettingsPath"],
        sets_default_model: false,
        probe: { state: "managed", document_path: "/home/u/settings.json",
          document_exists: false, error: "", token_env_present: false,
          restorable: false,
          managed_by: "Machine policy (HKLM\\SOFTWARE\\Policies\\Claude)",
          managed_keys: ["inferenceProvider"] },
        mcp_note: "MCP server: not measured yet. This app speaks MCP, but where it keeps its MCP servers has not been measured on an installed copy (2026-10-18), so MCC does not write it." },
      // 6.84.0's two new probe states, and the demotion that goes with them.
      // A file MCC wrote whose credential cannot resolve is not configured,
      // and keys that vanished with nobody pressing Undo are the application
      // removing them -- both used to be reported as something else.
      { id: "goose_unresolved", display_name: "Goose desktop (second machine)",
        summary: "Written, and the keyring entry is not there.",
        status: "servable", doc_url: "https://example.invalid/goose",
        unavailable_reason: "", instructions_reason: "",
        protocol: "openai_chat_completions", base_url: "http://127.0.0.1:8082",
        token_form: "env_only", token_reference: "",
        token_env_var: "MCC_AUTH_TOKEN", attribution_header: "",
        restart_required: true, open_command: "goose", notes: [],
        instruction_fields: [], owned_key: "",
        display_path: "%APPDATA%/Block/goose/config/config.yaml",
        sidecar_path: "%APPDATA%/Block/goose/config/custom_providers/mcc.json",
        sidecar_keys: [], managed_source_labels: [],
        overwrites: ["GOOSE_PROVIDER"], sets_default_model: false,
        probe: { state: "credential_unresolved",
          document_path: "/home/u/config.yaml", document_exists: true,
          error: "", token_env_present: false, restorable: true } },
      { id: "codex_removed", display_name: "Codex desktop (second machine)",
        summary: "The application rewrote its own configuration.",
        status: "servable", doc_url: "https://example.invalid/codex",
        unavailable_reason: "", instructions_reason: "",
        protocol: "openai_chat_completions",
        base_url: "http://127.0.0.1:8082/v1",
        token_form: "literal_in_app_file", token_reference: "",
        token_env_var: "", attribution_header: "http_headers",
        restart_required: true, open_command: "codex", notes: [],
        instruction_fields: [], owned_key: "model_providers.mcc",
        display_path: "~/.codex/config.toml", sidecar_path: "",
        sidecar_keys: [], managed_source_labels: [],
        overwrites: ["model_provider", "model"], sets_default_model: true,
        probe: { state: "removed_by_app",
          document_path: "/home/u/.codex/config.toml", document_exists: true,
          error: "", token_env_present: false, restorable: true },
        // An mcc_media entry the user wrote: no button, and the card says why.
        mcp: { state: "foreign", key: "mcp_servers.mcc_media",
          display_path: "~/.codex/config.toml",
          document_path: "/home/u/.codex/config.toml", document_exists: true,
          backup_path: "", error: "", managed_by: "", fallback: false,
          installed: true, ask_map: "", asks: "", note: "" } },
      { id: "antigravity", display_name: "Antigravity (agy CLI)",
        summary: "The endpoint and the key are environment variables.",
        status: "instructions_only", doc_url: "https://example.invalid/agy",
        unavailable_reason: "",
        instructions_reason: "2026-09-12: demoted from a Configure button. agy takes its key from GEMINI_API_KEY and its endpoint from GOOGLE_GEMINI_BASE_URL, and MCC never sets a user-scope variable.",
        protocol: "gemini", base_url: "http://127.0.0.1:8082/v1beta",
        token_form: "env_only", token_reference: "",
        token_env_var: "GEMINI_API_KEY", attribution_header: "",
        restart_required: true, open_command: "agy",
        notes: ["The Antigravity IDE lists custom endpoints as unsupported."],
        instruction_fields: [
          { label: "~/.gemini/antigravity-cli/settings.json",
            value: '{"modelProvider": "gemini"}' },
          { label: "GEMINI_API_KEY", value: "your MCC proxy token" },
          { label: "GOOGLE_GEMINI_BASE_URL", value: "http://127.0.0.1:8082" },
        ],
        owned_key: "", display_path: "~/.gemini/antigravity-cli/settings.json",
        sidecar_path: "", sidecar_keys: [], managed_source_labels: [],
        overwrites: ["modelProvider"], sets_default_model: false,
        probe: { state: "installed",
          document_path: "/home/u/.gemini/antigravity-cli/settings.json",
          document_exists: false, error: "", token_env_present: false,
          restorable: false } },
      { id: "warp", display_name: "Warp",
        summary: "Rejects loopback and private addresses.",
        status: "not_routable", doc_url: "https://example.invalid/warp",
        unavailable_reason: "Warp rejects 127.0.0.1 and private IP ranges outright. Verified 2026-09-07.",
        protocol: "openai_chat_completions", base_url: "http://127.0.0.1:8082/v1",
        token_form: "env_reference", token_reference: "", token_env_var: "",
        attribution_header: "", restart_required: true, open_command: "",
        notes: [], instruction_fields: [], owned_key: "", display_path: "",
        sidecar_path: "", overwrites: [], sets_default_model: false,
        probe: { state: "not_routable", document_path: "", document_exists: false,
          error: "", token_env_present: false, restorable: false } },
    ],
  },
  // 7.100.0: what Add MCP server would write into Codex's own config.toml.
  "/admin/api/desktop-apps/codex_desktop/mcp/plan": {
    add: true,
    document_path: "/home/u/.codex/config.toml",
    diff: "--- a/config.toml\n+++ b/config.toml\n@@ -2,0 +3,4 @@\n+\n+[mcp_servers.mcc_media]\n+command = \"C:\\\\MCC\\\\Scripts\\\\mcc-mcp.exe\"\n+args = [\"--app\", \"codex_desktop\"]\n",
    no_op: false, creates_file: false, removes_file: false,
    backup_path: "/home/u/.codex/config.toml.mcc-backup", backup_exists: false,
    ask_keys: [],
  },
  "/admin/api/desktop-apps/codex_desktop/plan": {
    document_path: "/home/u/.codex/config.toml",
    diff: "--- a/config.toml\n+++ b/config.toml\n+[model_providers.mcc]\n+base_url = \"http://127.0.0.1:8082/v1\"\n+env_key = \"MCC_AUTH_TOKEN\"\n",
    sidecar_path: "", sidecar_diff: "",
    overwritten_keys: ["model_provider", "model"], no_op: false,
    actions: ["Restart Codex desktop to pick this up."],
  },
  "/admin/api/requests/harness-usage": {
    enabled: true,
    days: 7,
    counts: { opencode: 12480, claude: 3120, codex: 0 },
    labels: { opencode: "OpenCode", claude: "Claude Code", codex: "Codex CLI" },
  },
  "/admin/api/requests/lifetime": {
    enabled: true,
    by_model: [],
    by_provider: [],
    requests: 333838,
    first_day: "2026-08-01",
    last_day: "2026-09-12",
    // What the log costs: a readout, never a cap.
    storage: {
      rows: 333838,
      bytes: 4502450176,
      bytes_by_file: { database: 4501643264, wal: 774144, shm: 32768 },
      path: "/home/user/.mcc/logs/requests.db",
      // 7.74.0: the background history conversion, part-way through.
      history: { state: "converting", phase: "bodies", percent: 42, returned_bytes: 0 },
    },
  },
  // 7.43.0: requests by folder and by session. Fake paths and ids; one
  // session with two folders so the "+1" form renders, one with none.
  "/admin/api/requests/origin": {
    enabled: true,
    by_folder: [
      {
        key: "C:\\Users\\devuser\\Projects\\demo",
        short: "Projects\\demo \u00b7 #76b11b",
        requests: 9, errors: 1, tokens_in: 900, tokens_out: 90,
        sessions: 2, last_ts: 1790000000,
      },
      {
        key: "D:\\work\\games\\Phone games",
        short: "games\\Phone games \u00b7 #8fa073",
        requests: 3, errors: 0, tokens_in: 30, tokens_out: 3,
        sessions: 1, last_ts: 1789990000,
      },
    ],
    by_folder_truncated: false,
    by_session: [
      {
        key: "0f3c2a1b-6d5e-4f70-9a8b-1c2d3e4f5a6b", short: "0f3c2a1b",
        requests: 9, errors: 1, tokens_out: 90, subagent_requests: 5,
        subagents: 2, folders: 2,
        folder: "C:\\Users\\devuser\\Projects\\demo",
        folder_short: "Projects\\demo \u00b7 #76b11b", last_ts: 1790000000,
      },
      {
        key: "c4d5e6f7-0819-4a2b-9c3d-4e5f60718293", short: "c4d5e6f7",
        requests: 3, errors: 0, tokens_out: 3, subagent_requests: 0,
        subagents: 0, folders: 0, folder: null, folder_short: null,
        last_ts: 1789990000,
      },
    ],
    by_session_truncated: true,
  },
  "/admin/api/requests/cost": {
    enabled: true,
    cost_estimation_enabled: true,
    cost_estimation_mode: "auto",
    cost_source_litellm_enabled: false,
    // Every sum ships its denominator: 179,897 of 333,838 priced.
    // `total_usd` is the window's whole cost, summed by the server beside the
    // two halves (SPEC ADDENDUM ROUND 4 §4); the Analytics tile prints it, so a
    // fixture without it could not be rendered.
    totals: {
      reported_usd: 1.5,
      estimated_usd: 240.25,
      total_usd: 241.75,
      priced: 179897,
      requests: 333838,
    },
    by_source: [{ key: "models_dev", cost_usd: 240.25, requests: 179877 }],
    by_provider: [],
    by_model: [],
    by_harness: [],
    by_day: [],
    harness_labels: {},
  },
  /* Per-model latency, with the awkward cases on purpose: one model measured
     on both outcomes (so the failed group cannot be merged into the answered
     one), one model whose thousands of attempts carry no measurement at all
     (every row written before 7.4.0), and a `sampled` p50 source so the note
     has to say the percentiles are close rather than exact. */
  "/admin/api/requests/latency": {
    enabled: true,
    window_since: null,
    models: 2,
    attempts: 4431,
    ttft_measured: 14,
    // The two minimums every rate on the page is decided by, exactly as the
    // server declares them (core/generation_rate.py). The dashboard keeps no
    // copy of its own, so a payload without these suppresses every rate.
    generation_min_window_ms: 500,
    generation_min_tokens: 8,
    p50_source: "sampled",
    stale: true,
    computed_at: 1788500000,
    rows: [
      {
        model_ref: "beta/model-07",
        outcome: "failed",
        attempts: 4416,
        ttft_measured: 0,
        avg_ttft_ms: null,
        avg_first_reasoning_ms: null,
        avg_generating_ms: null,
        tokens_out: null,
        gen_rate: null,
        gen_measured: 0,
        gen_clock_measured: 0,
        throughput: null,
        throughput_measured: 0,
        p50_ttft_ms: null,
        p95_ttft_ms: null,
        p50_source: "sampled",
      },
      {
        model_ref: "alpha/model-02",
        outcome: "succeeded",
        attempts: 12,
        ttft_measured: 12,
        avg_ttft_ms: 340.0,
        avg_first_reasoning_ms: 520.0,
        avg_generating_ms: 1600.0,
        tokens_out: 4080,
        // 4,080 tokens over 16.0 s of measured generation: every attempt
        // carries a window, so the group rate is a rate.
        gen_rate: 255.0,
        gen_measured: 12,
        gen_clock_measured: 12,
        // The same tokens over the whole 24.0 s those attempts took.
        throughput: 170.0,
        throughput_measured: 12,
        p50_ttft_ms: 312.0,
        p95_ttft_ms: 1400.0,
        p50_source: "sampled",
      },
      {
        model_ref: "alpha/model-02",
        outcome: "failed",
        attempts: 3,
        ttft_measured: 2,
        avg_ttft_ms: 9100.0,
        avg_first_reasoning_ms: null,
        avg_generating_ms: 41000.0,
        tokens_out: null,
        gen_rate: null,
        gen_measured: 0,
        gen_clock_measured: 0,
        throughput: null,
        throughput_measured: 0,
        p50_ttft_ms: 9000.0,
        p95_ttft_ms: 12000.0,
        p50_source: "sampled",
      },
      {
        // Every attempt has a clock and every one is shorter than the
        // minimum: "not measured — shorter than the timing window", not a
        // number and not a dash.
        model_ref: "gamma/model-03",
        outcome: "succeeded",
        attempts: 5,
        ttft_measured: 5,
        avg_ttft_ms: 210.0,
        avg_first_reasoning_ms: null,
        avg_generating_ms: 40.0,
        tokens_out: 120,
        gen_rate: null,
        gen_measured: 0,
        gen_clock_measured: 5,
        throughput: 41.2,
        throughput_measured: 5,
        p50_ttft_ms: 205.0,
        p95_ttft_ms: 260.0,
        p50_source: "sampled",
      },
      {
        // Written before 7.122.2: no window at all, so no generation rate --
        // but the throughput is a fact the row can still support.
        model_ref: "delta/model-04",
        outcome: "succeeded",
        attempts: 9,
        ttft_measured: 9,
        avg_ttft_ms: 380.0,
        avg_first_reasoning_ms: null,
        avg_generating_ms: 900.0,
        tokens_out: 900,
        gen_rate: null,
        gen_measured: 0,
        gen_clock_measured: 0,
        throughput: 22.5,
        throughput_measured: 9,
        p50_ttft_ms: 370.0,
        p95_ttft_ms: 900.0,
        p50_source: "sampled",
      },
    ],
  },
  /* The fallback request the whole feature is about: two models that did not
     answer, one that did in 300 ms, and a fourth that was benched out before
     the request began. The request waited 4,712 ms; the winner took 300. */
  /* The worked example from the investigation, as a fixture: a first frame at
     16.7 s, then 296.7 s of nothing, then the client's 300 s idle watchdog.
     `output_chars` is 0 -- MCC had committed a response and gone quiet, which
     is neither "the user pressed Esc" nor "nothing ever arrived". */
  /* 7.57.0: a success that carried reasoning and nothing else, and the
     breakdown route the Analytics panel and the Success rate card read. */
  "/admin/api/requests/no-answer": {
    enabled: true,
    successes: 116679,
    total: 201,
    counts: { thought_only: 199, empty: 2 },
    selected: null,
  },
  "/admin/api/requests/req-thought": {
    id: "req-thought",
    harness: "claude",
    headers: {},
    ts_iso: "2026-09-20T05:25:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "custom_agnes",
    key_label: "AGNES_API_KEY",
    requested_model: "claude-fable-5.1",
    resolved_model: "custom_agnes/agnes-3.0-flash",
    status: "success",
    cancel_reason: null,
    success_reason: "thought_only",
    tokens_in: 120,
    tokens_out: 4200,
    ttft_ms: 900,
    duration_ms: 185000,
    output_chars: 0,
    thinking_chars: 18800,
    tool_call_count: null,
  },
  /* 7.103.0: the four answers to "did it think". Anthropic thinking with its
     text withheld (Claude 5's default display): no visible chars, a signed
     empty block, the host's reported thinking tokens. */
  "/admin/api/requests/req-withheld": {
    id: "req-withheld",
    harness: "claude",
    headers: {},
    ts_iso: "2026-10-20T13:20:24Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "anthropic_oauth",
    requested_model: "claude-haiku-5-5",
    resolved_model: "claude-haiku-5-5",
    status: "success",
    tokens_in: 12,
    tokens_out: 600,
    output_chars: 17,
    thinking_chars: 0,
    reasoning_tokens: 511,
    route_attempts: [
      {
        attempt: 0,
        model_ref: "anthropic_oauth/claude-haiku-5-5",
        outcome: "succeeded",
        params: {
          response_shape: {
            fields: {
              thinking: { deltas: 1, chars: 0 },
              signature: { deltas: 1, chars: 2872 },
              content: { deltas: 1, chars: 17 },
            },
            chunks: 9,
            finish_reason: "end_turn",
            usage: true,
            usage_keys: ["output_tokens", "output_tokens_details"],
            first_chunk_ms: 900,
            reasoning: {
              reported_tokens: 511,
              thinking_blocks: 1,
              withheld_thinking_blocks: 1,
            },
          },
        },
      },
    ],
  },
  /* A Responses host that reasoned and returned only encrypted content. */
  "/admin/api/requests/req-encrypted": {
    id: "req-encrypted",
    harness: "claude",
    headers: {},
    ts_iso: "2026-10-20T13:21:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "opencode",
    requested_model: "claude-sonnet-5",
    resolved_model: "muse-spark-1.3-contributor-free",
    status: "success",
    tokens_in: 12,
    tokens_out: 80,
    output_chars: 40,
    thinking_chars: 0,
    reasoning_tokens: null,
    route_attempts: [
      {
        attempt: 0,
        model_ref: "opencode/muse-spark-1.3-contributor-free",
        outcome: "succeeded",
        params: {
          response_shape: {
            fields: { content: { deltas: 3, chars: 40 } },
            chunks: 12,
            finish_reason: "completed",
            usage: true,
            usage_keys: ["input_tokens", "output_tokens"],
            first_chunk_ms: 400,
            reasoning: {
              encrypted_only_items: 1,
              reasoning_items: 1,
              summary_parts: 0,
              summary_parts_with_text: 0,
            },
          },
        },
      },
    ],
  },
  /* The host reported 0 reasoning tokens. */
  "/admin/api/requests/req-did-not-think": {
    id: "req-did-not-think",
    harness: "claude",
    headers: {},
    ts_iso: "2026-10-20T13:22:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "anthropic_oauth",
    requested_model: "claude-haiku-5-5",
    resolved_model: "claude-haiku-5-5",
    status: "success",
    tokens_in: 12,
    tokens_out: 30,
    output_chars: 60,
    thinking_chars: 0,
    reasoning_tokens: 0,
  },
  /* Nothing measured: no shape, no reported count. */
  "/admin/api/requests/req-unmeasured": {
    id: "req-unmeasured",
    harness: "claude",
    headers: {},
    ts_iso: "2026-10-20T13:23:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "custom_agnes",
    requested_model: "claude-sonnet-5",
    resolved_model: "custom_agnes/agnes-3.0-flash",
    status: "success",
    tokens_in: 12,
    tokens_out: 30,
    output_chars: 60,
    thinking_chars: 0,
    reasoning_tokens: null,
  },
  "/admin/api/requests/req-cancelled": {
    id: "req-cancelled",
    harness: "claude",
    headers: {},
    ts_iso: "2026-09-20T05:22:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "custom_agnes",
    key_label: "AGNES_API_KEY",
    requested_model: "claude-fable-5.1",
    resolved_model: "custom_agnes/agnes-3.0-flash",
    status: "cancelled",
    cancel_reason: "committed_then_silent",
    tokens_in: 120,
    tokens_out: null,
    ttft_ms: 16700,
    ttft_winner_ms: 16700,
    duration_ms: 313400,
    output_chars: 0,
    thinking_chars: 0,
    route_attempt: 1,
    route_attempts: [
      {
        attempt: 0,
        provider: "custom_agnes",
        model_ref: "custom_agnes/agnes-3.0-pro",
        outcome: "failed",
        duration_ms: 3000,
        ttft_ms: null,
        first_reasoning_ms: null,
        tokens_out: null,
        error_kind: "upstream_status",
        error_message: "503 from the host",
        params: null,
        wire_body: null,
        reasoning_emitted: null,
        key_index: 0,
        key_label: "AGNES_API_KEY",
      },
      {
        attempt: 1,
        provider: "custom_agnes",
        model_ref: "custom_agnes/agnes-3.0-flash",
        // Stored as `failed`, because from the route's point of view this
        // model did not answer -- but `interrupted` is what actually ended it.
        outcome: "failed",
        duration_ms: 310000,
        ttft_ms: 16700,
        first_reasoning_ms: null,
        tokens_out: null,
        error_kind: "interrupted",
        error_message: "client cancelled before the stream finished",
        params: null,
        wire_body: null,
        reasoning_emitted: null,
        key_index: 0,
        key_label: "AGNES_API_KEY",
      },
    ],
    input_images: [],
  },
  "/admin/api/requests/req-fallback": {
    id: "req-fallback",
    harness: "claude",
    headers: {},
    ts_iso: "2026-09-13T10:00:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "commandcode",
    key_label: "CC_API_KEY",
    requested_model: "claude-sonnet-4",
    resolved_model: "commandcode/kimi-k3",
    status: "success",
    tokens_in: 120,
    tokens_out: 340,
    ttft_ms: 4712,
    ttft_winner_ms: 300,
    // The whole request, predecessors included -- deliberately NOT the
    // winner's 2,100 ms, so a throughput computed from the request's duration
    // is visibly a different number from the generation rate.
    duration_ms: 6812,
    // The two minimums, as the server hands them over with the row.
    generation_min_window_ms: 500,
    generation_min_tokens: 8,
    route_attempt: 2,
    route_attempts: [
      {
        attempt: 0,
        provider: "commandcode",
        model_ref: "commandcode/alpha-one",
        outcome: "failed",
        duration_ms: 3000,
        ttft_ms: null,
        first_reasoning_ms: null,
        tokens_out: null,
        error_kind: "upstream_timeout",
        error_message: "no first token in 3s",
        params: null,
        wire_body: null,
        reasoning_emitted: null,
        key_index: 0,
        key_label: "CC_API_KEY",
      },
      {
        attempt: 1,
        provider: "commandcode",
        model_ref: "commandcode/beta-two",
        outcome: "failed",
        duration_ms: 1500,
        ttft_ms: 1412,
        first_reasoning_ms: null,
        tokens_out: null,
        error_kind: "upstream_status",
        error_message: "503 from the host",
        params: null,
        wire_body: null,
        reasoning_emitted: null,
        key_index: 0,
        key_label: "CC_API_KEY",
      },
      {
        attempt: 2,
        provider: "commandcode",
        model_ref: "commandcode/kimi-k3",
        outcome: "succeeded",
        duration_ms: 2100,
        ttft_ms: 300,
        first_reasoning_ms: 460,
        tokens_out: 340,
        // The measured generation window: first delta at 500 ms into the
        // attempt, last at 1,900 ms. 340 tokens over 1.4 s is 242.9 tok/s --
        // and NOT 188.9, which is what the retired `duration - ttft`
        // arithmetic printed for the same attempt.
        gen_first_ms: 500,
        gen_last_ms: 1900,
        error_kind: null,
        error_message: null,
        params: null,
        wire_body: null,
        reasoning_emitted: 1,
        key_index: 0,
        key_label: "CC_API_KEY",
      },
      {
        attempt: 3,
        provider: "commandcode",
        model_ref: "commandcode/benched-four",
        outcome: "skipped",
        duration_ms: null,
        ttft_ms: null,
        first_reasoning_ms: null,
        tokens_out: null,
        error_kind: null,
        error_message: null,
        params: {
          bench: {
            mode: "rate_based",
            window: 20,
            rate: 0.5,
            failures: 12,
            last_kind: "upstream_status",
            last_status: 429,
            remaining_seconds: 240,
            since: 600,
          },
        },
        wire_body: null,
        reasoning_emitted: null,
        key_index: 0,
        key_label: "CC_API_KEY",
      },
    ],
  },
  "/admin/api/requests/pulse": { enabled: true, total: 0, latest: null },
  "/admin/api/websearch/analytics/stats": { enabled: false },
  "/admin/api/websearch/analytics": { enabled: false, rows: [], total: 0 },
};

/* A fresh install: logging never turned on, no requests, no RTK. The page has
   to say so rather than print a wall of zeros. Selected with EMPTY=1. */
if (process.env.EMPTY === "1") {
  ROUTES["/admin/api/requests/optimization-stats"] = {
    enabled: false,
    rules: [
      {
        rule: "title_generation_skip",
        label: "Title generation skip",
        description: "Claude Code asking a model to name your session.",
        answer: "Conversation",
        env_key: "ENABLE_TITLE_GENERATION_SKIP",
        enabled: true,
      },
      {
        rule: "suggestion_mode_skip",
        label: "Suggestion mode skip",
        description: "The suggested next message Claude Code offers you.",
        answer: "",
        env_key: "ENABLE_SUGGESTION_MODE_SKIP",
        enabled: true,
      },
    ],
  };
  ROUTES["/admin/api/requests/stats"] = { enabled: false };
  ROUTES["/admin/api/requests/harness-usage"] = { enabled: false, counts: {}, labels: {} };
  ROUTES["/admin/api/rtk"] = { installed: false };
  ROUTES["/admin/api/harnesses"] = { harnesses: [] };
  ROUTES["/admin/api/rtk/gain"] = {
    available: false,
    reason: "not_installed",
    detail: "No RTK binary was found.",
  };
}

/* The key listing sends each row its own health; the older positional
   `health` array is still sent beside it. Mirror that here rather than
   duplicating the objects, so a stub can never disagree with itself. */
for (const path of [
  "/admin/api/credentials/SCOPED_API_KEY/keys",
  "/admin/api/credentials/CREDITS_API_KEY/keys",
  "/admin/api/credentials/PLAIN_API_KEY/keys",
]) {
  ROUTES[path].rows.forEach((row, index) => {
    row.health = ROUTES[path].health[index] || null;
  });
}

function routeFor(url) {
  const path = String(url).split("?")[0];
  if (Object.prototype.hasOwnProperty.call(ROUTES, path)) return ROUTES[path];
  return {};
}

const virtualConsole = new VirtualConsole();
const consoleErrors = [];
virtualConsole.on("jsdomError", (error) => consoleErrors.push(String(error.message)));
virtualConsole.on("error", (...args) => consoleErrors.push(args.map(String).join(" ")));

const dom = new JSDOM(html, {
  url: "http://127.0.0.1:8080/admin",
  runScripts: "outside-only",
  pretendToBeVisual: true,
  virtualConsole,
});
const { window } = dom;

// Mandatory stubs. The two Observers are not optional -- the script constructs
// them at eval time and jsdom does not provide them.
class NoopObserver {
  observe() {}
  unobserve() {}
  disconnect() {}
  takeRecords() {
    return [];
  }
}
window.IntersectionObserver = NoopObserver;
window.ResizeObserver = NoopObserver;
/* A 2D context that does nothing but answer every call.
 *
 * Not cosmetic: jsdom's getContext() returns null, and prepareCanvas() calls
 * ctx.setTransform() on it -- so `renderReqModelChart` threw and took the rest
 * of loadRequestsView() down with it. Everything after the two charts (the
 * filter datalists, all six breakdown panels and the request table itself) was
 * silently never rendered, and no test could see any of it. */
function stubCanvasContext() {
  const written = new Map();
  return new Proxy(
    {},
    {
      get(_target, prop) {
        if (written.has(prop)) return written.get(prop);
        if (prop === "measureText") return () => ({ width: 0 });
        if (prop === "createLinearGradient" || prop === "createRadialGradient") {
          return () => ({ addColorStop() {} });
        }
        return () => {};
      },
      set(_target, prop, value) {
        written.set(prop, value);
        return true;
      },
    },
  );
}
window.HTMLCanvasElement.prototype.getContext = function getContext() {
  if (!this._stubContext) this._stubContext = stubCanvasContext();
  return this._stubContext;
};
window.MutationObserver = window.MutationObserver || NoopObserver;
window.scrollTo = () => {};
// jsdom ships no clipboard, and addCopyButton returns without appending a
// button when writeText is missing -- so without this stub the copy controls
// the Coding agents page is built around would be invisible to every test.
if (!window.navigator.clipboard) {
  Object.defineProperty(window.navigator, "clipboard", {
    configurable: true,
    value: { writeText: () => Promise.resolve() },
  });
}
window.matchMedia =
  window.matchMedia ||
  ((query) => ({
    matches: false,
    media: query,
    addEventListener() {},
    removeEventListener() {},
    addListener() {},
    removeListener() {},
    onchange: null,
    dispatchEvent: () => false,
  }));
if (!window.requestAnimationFrame) {
  window.requestAnimationFrame = (fn) => window.setTimeout(() => fn(Date.now()), 0);
  window.cancelAnimationFrame = (id) => window.clearTimeout(id);
}
// jsdom has no layout engine and does not implement scrollIntoView, so the
// real one would throw where the page scrolls to a Guide anchor. Recording
// the calls is also the only way to prove a Guide link *did* scroll, which is
// half of what that link is for.
const scrolledTo = [];
window.Element.prototype.scrollIntoView = function scrollIntoViewStub() {
  scrolledTo.push(this.id || this.className || this.tagName);
};
const fetchCalls = [];
/* The in-flight registry, emulated: `INFLIGHT.rows` is the server's list,
   oldest first, and the answer honours `limit` the way the route does --
   `total` counts every row, `rows` carries at most `limit`. */
const INFLIGHT = { enabled: true, rows: [] };
const inflightUrls = [];
function inflightAnswer(url) {
  if (!INFLIGHT.enabled) return { enabled: false };
  const limit = Number(new URL(url, "http://127.0.0.1").searchParams.get("limit")) || 200;
  const rows = INFLIGHT.rows.slice(0, limit);
  return {
    enabled: true,
    total: INFLIGHT.rows.length,
    shown: rows.length,
    truncated: rows.length < INFLIGHT.rows.length,
    reaped: 0,
    now_mono: 5000,
    rows,
  };
}
// The pause write is emulated in the fetch stub below, so the seven lists have
// to live somewhere the stub can read and update between calls.
const PAUSE_KEY_BY_MODEL = {
  MODEL: "MODEL_PAUSED",
  MODEL_MYTHOS: "MODEL_MYTHOS_PAUSED",
  MODEL_FABLE: "MODEL_FABLE_PAUSED",
  MODEL_OPUS: "MODEL_OPUS_PAUSED",
  MODEL_SONNET: "MODEL_SONNET_PAUSED",
  MODEL_HAIKU: "MODEL_HAIKU_PAUSED",
  MODEL_VISION: "MODEL_VISION_PAUSED",
  MODEL_IMAGE: "MODEL_IMAGE_PAUSED",
  MODEL_TTS: "MODEL_TTS_PAUSED",
  MODEL_ASR: "MODEL_ASR_PAUSED",
  MODEL_VIDEO: "MODEL_VIDEO_PAUSED",
  MODEL_OCR: "MODEL_OCR_PAUSED",
  MODEL_AUDIO_GEN: "MODEL_AUDIO_GEN_PAUSED",
};
const pausedByKey = new Map();
const fetchUrls = [];
const fetchBodies = [];
/* The server's one undo point for the candidate list, emulated. It is the
   whole reason a selection can be sent in several batches and still be undone
   as one gesture: the first batch mints the token and keeps the document as it
   was, and every batch carrying that token back extends the same point. */
const PROXY_UNDO = { token: "", before: null, after: null };

/* The fetch job, as the server would hold it. Idle until something presses
   Fetch, which is what a fresh server process reports and what the page has to
   render as "no fetch has run" rather than as "0 of 0". */
const PROXY_FETCH = {
  job: "",
  state: "idle",
  provider: "",
  detail: "",
  at: "2026-09-17T12:00:00Z",
  elapsed_seconds: 0,
  stopping: false,
  feeds_total: 0,
  feeds_read: 0,
  total: 0,
  tested: 0,
  working: 0,
  dead: 0,
  refused: 0,
  offered: 0,
  corroborated: 0,
  persisted: 0,
  concurrency: 0,
  concurrency_mode: "",
  concurrency_requested: 0,
  concurrency_summary: "",
  concurrency_note: "",
  check_depth: "",
  feeds: [],
};

/* One step of the sweep per status poll, so the progress line the page prints
   is driven by numbers that actually move. Two hundred addresses a step, and
   the one that finishes the run puts the tested-and-working addresses on the
   offer list -- which is the whole change: an address is offered because it
   passed, not because a list published it. */
function proxyFetchStatePayload(advance) {
  const state = ROUTES["/admin/api/proxy-chains"];
  if (advance && PROXY_FETCH.state === "running") {
    PROXY_FETCH.tested = Math.min(PROXY_FETCH.total, PROXY_FETCH.tested + 200);
    PROXY_FETCH.working = Math.round(PROXY_FETCH.tested * 0.05);
    PROXY_FETCH.refused = PROXY_FETCH.tested >= 200 ? 2 : 0;
    PROXY_FETCH.dead =
      PROXY_FETCH.tested - PROXY_FETCH.working - PROXY_FETCH.refused;
    PROXY_FETCH.elapsed_seconds += 1.5;
    /* The server resolves the pace once the lists are in and reports it every
       poll, so the page prints what is happening rather than what is set. */
    PROXY_FETCH.concurrency = 96;
    PROXY_FETCH.concurrency_mode = "percent";
    PROXY_FETCH.concurrency_requested = 6;
    PROXY_FETCH.concurrency_summary = "testing 96 at a time (6% of 1,592)";
    PROXY_FETCH.check_depth = "tls";
    if (PROXY_FETCH.tested >= PROXY_FETCH.total) PROXY_FETCH.state = "done";
  }
  return JSON.parse(
    JSON.stringify({
      ...state,
      fetch: { ...PROXY_FETCH, provider_name: "NVIDIA NIM" },
    }),
  );
}

/* 7.89.0 (PR-S3): what a scan of this computer answers -- three listeners,
   one of them asking for a login. Masked as the real route masks it. */
const PROXY_SOURCES_FIXTURE = {
  sources: [
    {
      id: "src_local",
      kind: "local",
      built: true,
      name: "This computer",
      enabled: true,
      added_at: "2026-10-09T10:00:00Z",
      scanned_at: new Date().toISOString(),
      listeners: [
        {
          port: 1080, protocol: "socks5", auth: "userpass", answering: true,
          note: "", usually: "ssh -D, or another SOCKS5 server you run",
          sees: "With ssh -D your VPS provider sees the destinations; your ISP sees only SSH.",
          tor: false, proxy: "px_local1080", label: "Local SOCKS5 · 127.0.0.1:1080",
          scheme: "socks5h", offered: true, chained: [], secret_set: false,
          secret_label: "", last_check: null,
        },
        {
          port: 9050, protocol: "socks5", auth: "none", answering: true,
          note: "", usually: "Tor",
          sees: "Tor's first relay sees your address and its exit sees the destination's name; no single relay sees both.",
          tor: true, proxy: "px_local9050", label: "Local SOCKS5 · 127.0.0.1:9050",
          scheme: "socks5h", offered: true, chained: ["nvidia_nim"], secret_set: false,
          secret_label: "", last_check: null,
        },
        {
          port: 40000, protocol: "socks5", auth: "none", answering: true,
          note: "", usually: "Cloudflare WARP in proxy mode", sees: "Cloudflare sees your address and the destination.",
          tor: false, proxy: "px_local40000", label: "Local SOCKS5 · 127.0.0.1:40000",
          scheme: "socks5h", offered: true, chained: [], secret_set: false,
          secret_label: "", last_check: null,
        },
      ],
    },
  ],
  scan_ports: [],
  kinds: [{ id: "local", available: true }],
  sees: "Any exit -- a proxy, a VPN, WARP or Tor -- sees which host you contact.",
  terms: "Spreading requests over many exits can conflict with a provider's terms.",
  tor_line: "The Tor Project asks people not to push heavy or automated traffic through its volunteer exits.",
  unreadable: "",
};

// 7.90.0: what the server answers for a tor the user runs, built from the
// form the page sent, so a test sees its own ports come back.
function torSourceFixture(sent) {
  const ports = sent.tor.socks_ports;
  return {
    id: "src_tor",
    kind: "tor",
    built: true,
    name: "Tor",
    enabled: true,
    added_at: new Date().toISOString(),
    control_port: sent.tor.control_port,
    auth: sent.tor.auth,
    secret_set: sent.tor.auth === "password" && Boolean(sent.tor.password),
    ports: ports.map((port) => ({
      port,
      proxy: `px_tor${port}`,
      label: `Tor · 127.0.0.1:${port}`,
      offered: true,
      chained: [],
      last_check: null,
    })),
    torrc:
      [
        "# My Claude Code: one SocksPort per identity, and the control port",
        ...ports.map((port) => `SocksPort 127.0.0.1:${port}`),
        `ControlPort 127.0.0.1:${sent.tor.control_port}`,
        "CookieAuthentication 1",
      ].join("\n") + "\n",
    sees: "Tor's first relay sees your address and its exit sees the destination's name; no single relay sees both.",
  };
}
let torNewnymPresses = 0;

/* 7.91.0: the presets the vendor forms prefill from -- a subset of the real
   GET /admin/api/proxy-sources/presets answer, copied from presets_document()
   -- and the masked card a vendor PUT answers, built from the form the page
   sent so a test sees its own fields come back (never a password, a login or
   a download link: the real route sends none, and neither does this). */
const VENDOR_REFUSAL =
  "Bright Data's residential and mobile zones need Bright Data's own " +
  "certificate authority installed on this computer so it can decrypt your " +
  "traffic (TLS interception). MCC never weakens certificate checking, so it " +
  "refuses them -- use a datacenter or ISP zone, which Bright Data does not " +
  "list as needing it.";
let vendorPresetGets = 0;
const VENDOR_PRESETS_FIXTURE = {
  "presets": [
    {
      "id": "nordvpn",
      "kind": "account",
      "name": "NordVPN",
      "scheme": "socks5h",
      "port": 1080,
      "hosts": [
        "nl.socks.nordhold.net",
        "se.socks.nordhold.net",
        "us.socks.nordhold.net"
      ],
      "host": "",
      "alternative": "",
      "credentials": "Service credentials, not your login: Nord Account -> Set up NordVPN manually -> service credentials (an e-mailed code confirms).",
      "in_tunnel": false,
      "reader": "nordvpn_servers",
      "list_url": "https://api.nordvpn.com/v1/servers?filters[servers_technologies][identifier]=socks&limit=200",
      "template": "",
      "minutes": 0,
      "minutes_max": 0,
      "doc": "https://support.nordvpn.com/hc/en-us/articles/20195967385745",
      "observed": "2026-10-06",
      "evidence": "V",
      "note": "SOCKS5 servers exist in the Netherlands, Sweden and the United States only (71 listed on 2026-09-25); at most 10 connections at once per account. Nord also documents an HTTPS proxy on port 89: it is untested with MCC (an httpx user reported a TLS error through it), so it is not offered."
    },
    {
      "id": "mullvad",
      "kind": "account",
      "name": "Mullvad (inside its tunnel)",
      "scheme": "socks5h",
      "port": 1080,
      "hosts": [
        "10.64.0.1"
      ],
      "host": "",
      "alternative": "",
      "credentials": "None: Mullvad's SOCKS5 proxies take no login.",
      "in_tunnel": true,
      "reader": "",
      "list_url": "",
      "template": "",
      "minutes": 0,
      "minutes_max": 0,
      "doc": "https://mullvad.net/en/help/socks5-proxy",
      "observed": "2026-10-06",
      "evidence": "V",
      "note": "Answers only while the Mullvad app's WireGuard tunnel is connected. 10.64.0.1 is the server you are connected to; each other server's proxy is <country>-<city>-wg-socks5-<number>.relays.mullvad.net (e.g. nl-ams-wg-socks5-001.relays.mullvad.net), reachable from any Mullvad server -- add the ones you want, one per line."
    },
    {
      "id": "brightdata",
      "kind": "gateway",
      "name": "Bright Data",
      "scheme": "socks5h",
      "port": 22228,
      "hosts": [],
      "host": "brd.superproxy.io",
      "alternative": "HTTP proxy on port 44445 (22225 and 33335 retired 2026-09-25)",
      "credentials": "Your customer id (brd-customer-<id>), the zone's name and the zone's password, from the zone's Access parameters.",
      "in_tunnel": false,
      "reader": "",
      "list_url": "",
      "template": "brightdata",
      "minutes": 0,
      "minutes_max": 0,
      "doc": "https://docs.brightdata.com/proxy-networks/socks5",
      "observed": "2026-10-06",
      "evidence": "V",
      "note": "SOCKS5 takes host names only (socks5h). Each unique session id gets its own address. Datacenter and ISP zones only: residential and mobile zones need Bright Data's certificate installed, which MCC refuses.",
      "zone_types": [
        "datacenter",
        "isp",
        "residential",
        "mobile"
      ],
      "zones_refused": [
        "residential",
        "mobile"
      ],
      "refusal": "Bright Data's residential and mobile zones need Bright Data's own certificate authority installed on this computer so it can decrypt your traffic (TLS interception). MCC never weakens certificate checking, so it refuses them -- use a datacenter or ISP zone, which Bright Data does not list as needing it."
    },
    {
      "id": "oxylabs",
      "kind": "gateway",
      "name": "Oxylabs",
      "scheme": "socks5h",
      "port": 7777,
      "hosts": [],
      "host": "pr.oxylabs.io",
      "alternative": "",
      "credentials": "Your Oxylabs proxy user name and password.",
      "in_tunnel": false,
      "reader": "",
      "list_url": "",
      "template": "oxylabs",
      "minutes": 30,
      "minutes_max": 1440,
      "doc": "https://developers.oxylabs.io/products/proxies/residential-proxies/session-control",
      "observed": "2026-10-06",
      "evidence": "V",
      "note": "A session keeps its address for its session time or until it is idle 60 s, whichever comes first; 30 minutes or more keeps a quiet thinking pause from changing the address mid-answer."
    },
    {
      "id": "webshare",
      "kind": "list",
      "name": "Webshare",
      "scheme": "socks5h",
      "port": 0,
      "hosts": [],
      "host": "",
      "alternative": "the same ports answer HTTP (unverified)",
      "credentials": "Paste your list (ip:port:username:password, one per line), or the list's download link from your Webshare dashboard -- the link carries your token, so MCC keeps it like a password.",
      "in_tunnel": false,
      "reader": "webshare_list",
      "list_url": "https://proxy.webshare.io/api/v2/proxy/list/download/YOUR-TOKEN/-/any/username/direct/-/",
      "template": "",
      "minutes": 0,
      "minutes_max": 0,
      "doc": "https://apidocs.webshare.io/proxy-list/download",
      "observed": "2026-10-06",
      "evidence": "CS",
      "note": "The free plan has 10 datacenter proxies and 1 GB a month, shared with other users, and some sites block them (Webshare's own words, page dated 2024-10-04)."
    }
  ],
  "readers": [
    "nordvpn_servers",
    "webshare_list"
  ],
  "templates": [
    "brightdata",
    "oxylabs",
    "iproyal",
    "decodo"
  ]
};

function vendorSourceFixture(sent, previous) {
  const kind = sent.kind || (previous && previous.kind);
  const key = kind === "list" ? "proxy_list" : kind;
  const block = sent[key] || {};
  const id = previous ? previous.id : `src_v_${kind}`;
  const name = block.name || (previous && previous.name) || kind;
  const base = {
    id, kind, built: true, name, enabled: true, added_at: new Date().toISOString(),
    preset: block.preset || "", vendor: name,
    doc: (VENDOR_PRESETS_FIXTURE.presets.find((item) => item.id === block.preset) || {}).doc || "",
    observed: "2026-10-06",
    sees: "The company running it also sees your real address, so it knows you talked to this provider.",
  };
  const offer = (label, extra) => ({
    proxy: `px_${label.replace(/[^a-z0-9]+/gi, "").slice(-12)}`,
    label, offered: true, chained: [], last_check: null, ...extra,
  });
  if (kind === "account") {
    const hosts = String(block.hosts || "").split(/[\s,;]+/).filter(Boolean);
    const login = Boolean(block.username) || Boolean(previous && previous.secret_set);
    return {
      ...base,
      scheme: block.scheme, port: block.port, hosts_typed: hosts, in_tunnel: false,
      secret_set: login, secret_label: login ? "serv…ce-1" : "",
      offers: hosts.map((host) => offer(`${name} · ${host}`, { host, port: block.port, typed: true, country: "", city: "" })),
      host_list: block.list_url || (previous && previous.host_list)
        ? {
            parser: "nordvpn_servers", url_host: "https://api.nordvpn.com",
            countries: block.countries || [], found: [], listed: 0,
            via: block.fetch_via || "", refresh_hours: block.refresh_hours || 0,
            fetched_at: "", ok: false, note: "",
          }
        : undefined,
    };
  }
  if (kind === "gateway") {
    const count = Number(block.count) || 1;
    const sessions = Array.from({ length: count }, (_, index) =>
      `${block.renew ? "renew" : "first"}${String(index + 1).padStart(3, "0")}`,
    );
    return {
      ...base,
      host: block.host, port: block.port, scheme: block.scheme, zone: block.zone || "",
      zone_type: block.zone_type || "", country: block.country || "",
      minutes: block.minutes || 0, count, secret_set: true, secret_label: "acme…user",
      offers: sessions.map((session) => offer(`${name} · session ${session}`, { session })),
    };
  }
  return {
    ...base,
    parser: "webshare_list", scheme: block.scheme,
    url_set: Boolean(block.url) || Boolean(previous && previous.url_set),
    url_host: "https://proxy.webshare.io",
    fetch: { via: block.fetch_via || "", refresh_hours: block.refresh_hours || 0, fetched_at: "", ok: false, note: "" },
    offers: [],
  };
}

// Pause-route fault injection. Null means the route behaves normally.
let pauseRefusal = null;
let pauseHttpFailure = null;
let pauseGate = null;
// Apply-route fault injection (7.69.7): the 503 a refused save answers with,
// carrying the server's sentence in `detail`. Null: the route as normal.
let applyHttpFailure = null;
// POST and GET share /admin/api/custom-providers, so the create response is
// emulated rather than routed. It starts as the failure shape because the
// contract under test is that a failed discovery cannot render as a healthy
// card.
let customCreateResult = {
  provider_id: "custom_bad_ai",
  display_name: "Bad AI",
  model_count: 0,
  models: [],
  test_error: "PermissionDeniedError",
  discovery: {
    provider_id: "custom_bad_ai",
    ok: false,
    model_count: 0,
    error_type: "PermissionDeniedError",
    message: "query failure: PermissionDeniedError",
  },
};
// Held open by the cost-panel block below: the whole point of taking the cost
// breakdown out of the Analytics `Promise.all` is that a slow cost answer must
// not delay the paint, and a stub that resolves instantly cannot show that.
const slowRoutes = new Map();
window.fetch = async (url, options = {}) => {
  // 7.45.0: the in-flight panel polls on its own timer for the whole run.
  // Its calls are recorded apart, so no other capture's "which calls did this
  // gesture make" window can catch a poll that merely happened to land in it.
  if (String(url).startsWith("/admin/api/requests/in-flight")) {
    inflightUrls.push(String(url));
    const answer = inflightAnswer(String(url));
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(JSON.stringify(answer)),
      text: async () => JSON.stringify(answer),
    };
  }
  fetchCalls.push(String(url).split("?")[0]);
  const gate = slowRoutes.get(String(url).split("?")[0]);
  if (gate) await gate;
  // The query string is the whole point for the analytics filters: which
  // filter went out, and whether the page reset to offset 0.
  fetchUrls.push(String(url));
  if (options && options.body) {
    // The method is recorded because order and verb are the claim in the feed
    // flow: a save (PUT) has to precede the read (POST), or the read asks
    // about a selection the store was never told.
    const method = String((options && options.method) || "GET").toUpperCase();
    try {
      fetchBodies.push({
        path: String(url).split("?")[0],
        method,
        body: JSON.parse(options.body),
      });
    } catch {
      fetchBodies.push({ path: String(url).split("?")[0], method, body: null });
    }
  }
  let body = routeFor(url);
  if (
    String(url).split("?")[0] === "/admin/api/custom-providers" &&
    (options.method || "GET").toUpperCase() === "POST"
  ) {
    body = customCreateResult;
  }
  /* 7.99.0: one card's Add / Remove MCP server. The route answers with the
     whole refreshed state, so the stub flips that app in the same document
     the GET serves and returns it, with the route's one-line message. */
  if (
    String(url).split("?")[0] === "/admin/api/mcp-media/apps" &&
    (options.method || "GET").toUpperCase() === "POST"
  ) {
    const sent = JSON.parse(options.body);
    const next = JSON.parse(JSON.stringify(ROUTES["/admin/api/mcp-media"]));
    next.apps = next.apps.map((app) =>
      app.app_id === sent.app ? { ...app, on: Boolean(sent.add) } : app,
    );
    next.apps_value = next.apps
      .filter((app) => app.on)
      .map((app) => app.app_id)
      .join(",");
    next.message = `${sent.add ? "Added to" : "Removed from"} ${sent.app}.`;
    ROUTES["/admin/api/mcp-media"] = next;
    body = next;
  }
  /* 7.100.0: Add / Remove MCP server on a Desktop apps card. The route
     writes the app's own file and answers what it did; the stub flips that
     card's media state in the list the GET serves. */
  const desktopMcpWrite = String(url)
    .split("?")[0]
    .match(/^\/admin\/api\/desktop-apps\/([^/]+)\/mcp$/);
  if (desktopMcpWrite && (options.method || "GET").toUpperCase() === "POST") {
    const sent = JSON.parse(options.body);
    const listing = ROUTES["/admin/api/desktop-apps"];
    const card = listing.apps.find((app) => app.id === desktopMcpWrite[1]);
    if (card && card.mcp) {
      card.mcp = {
        ...card.mcp,
        state: sent.add ? "added" : "absent",
        backup_path: `${card.mcp.document_path}.mcc-backup`,
      };
    }
    body = {
      changed: true,
      add: Boolean(sent.add),
      document_path: card && card.mcp ? card.mcp.document_path : "",
      backup_path: card && card.mcp ? card.mcp.backup_path : "",
      created_file: false,
      removed_file: false,
      mcp: card ? card.mcp : null,
    };
  }
  /* The feed routes, emulated against the same document the page reads back,
     because that is the whole point of the pair: the save writes `enabled` on
     the store and the ingest REFUSES when nothing is enabled -- which is
     exactly what the real route does, and exactly what the page used to walk
     into by counting its own ticks. */
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/feeds/detect") {
    /* Detection: one read of a URL the operator typed, proposing a format.
       The stub answers the way the route does -- a proposal plus every trial,
       and a plain refusal for a URL that is not https, so the page's own
       validation and the server's cannot drift apart. */
    const sent = JSON.parse(options.body);
    const target = String((sent && sent.url) || "");
    if (!/^https:\/\/.+/.test(target)) {
      const error = new Error("Give an https URL to read.");
      error.status = 422;
      throw error;
    }
    const unreadable = target.includes("mystery");
    return {
      ok: true,
      status: 200,
      json: async () => ({
        detection: unreadable
          ? {
              ok: true,
              parser: "",
              count: 0,
              detail:
                "The URL answered, but none of the formats MCC reads " +
                "recognised it. Pick one anyway if you know what this list is.",
              trials: [],
            }
          : {
              ok: true,
              parser: "geonode",
              count: 137,
              detail:
                'JSON with per-address metadata under a "data" key. A trial ' +
                "read found 137 addresses.",
              trials: [
                { parser: "geonode", label: "JSON: data[] with \"protocols\" and \"anonymityLevel\"", shape: "", count: 137 },
                { parser: "lines", label: "Plain text: one ip:port per line", shape: "", count: 2 },
              ],
            },
      }),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/feeds") {
    /* The feed list write: add, edit, enable and remove, all one PUT that
       REPLACES the list. The stub mirrors that rather than merging, because
       "remove" is expressed by a row being absent and a merging stub could
       never fail a page that forgot to send one. Ids are minted for new rows,
       exactly as the store does, so the page's next render addresses them. */
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const previous = new Map((state.feeds || []).map((feed) => [feed.id, feed]));
    let minted = 0;
    state.feeds = (sent.feeds || []).map((row) => {
      const before = previous.get(row.id) || {};
      minted += row.id ? 0 : 1;
      return {
        ...before,
        id: row.id || `fd_new${minted}`,
        name: row.name,
        url: row.url,
        parser: row.parser,
        parser_shape: before.parser_shape || "",
        readable: Boolean(row.parser),
        observed: before.observed || "",
        tls_strict: Boolean(before.tls_strict),
        enabled: Boolean(row.enabled),
      };
    });
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(JSON.stringify(state)),
      text: async () => "",
    };
  }
  /* The fetch JOB. Since 7.21.0 a fetch reads the lists and then TESTS every
     address they offered, which for hundreds of addresses is minutes -- so the
     press starts a job and the page asks after it. The stub below walks a job
     through the states a real one does, one step per status poll, so the page's
     progress line, its Stop, and its re-attach after a reload are all driven by
     something that actually changes rather than by a fixed payload. */
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/ingest/status") {
    return {
      ok: true,
      status: 200,
      json: async () => proxyFetchStatePayload(true),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/ingest/stop") {
    if (PROXY_FETCH.state === "running") {
      PROXY_FETCH.state = "stopped";
      PROXY_FETCH.stopping = false;
      // Stopping KEEPS what already passed. The offer list is not cleared.
      PROXY_FETCH.total = PROXY_FETCH.tested;
    }
    return {
      ok: true,
      status: 200,
      json: async () => proxyFetchStatePayload(false),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/ingest") {
    const state = ROUTES["/admin/api/proxy-chains"];
    // `readable` as well as `enabled`, exactly as `enabled_feed_ids` does: a
    // feed whose reader this install does not ship has nothing to do with the
    // body it would fetch, so it is not one of the feeds a pass reads.
    const on = (state.feeds || []).filter((feed) => feed.enabled && feed.readable);
    if (!on.length) {
      // The real 422. A page that presses this with nothing saved deserves to
      // see the same refusal the server gives.
      const error = new Error(
        "No feeds are switched on, so there is nothing to read. MCC ships " +
          "none of its own -- add a list above and switch it on, and it " +
          "contacts nobody until you do.",
      );
      error.status = 422;
      throw error;
    }
    if (PROXY_FETCH.state === "running") {
      // One sweep at a time. The real route answers 409 naming the one that is
      // already going, and a page that quietly started a second would double
      // the outbound load on strangers' machines for nothing.
      const error = new Error(
        `A fetch is already running (${PROXY_FETCH.job}). One at a time.`,
      );
      error.status = 409;
      throw error;
    }
    PROXY_FETCH.job = `fetch_${Date.now().toString(16)}`;
    PROXY_FETCH.state = "running";
    PROXY_FETCH.stopping = false;
    PROXY_FETCH.feeds_total = on.length;
    PROXY_FETCH.feeds_read = on.length;
    PROXY_FETCH.feeds = on.map((feed) => ({
      id: feed.id,
      name: feed.name,
      ok: true,
      count: 40,
      detail: "",
    }));
    PROXY_FETCH.total = 834;
    PROXY_FETCH.tested = 0;
    PROXY_FETCH.working = 0;
    PROXY_FETCH.dead = 0;
    PROXY_FETCH.refused = 0;
    PROXY_FETCH.offered = 834;
    PROXY_FETCH.corroborated = 3;
    PROXY_FETCH.provider = JSON.parse(options.body || "{}").provider || "";
    return {
      ok: true,
      status: 200,
      json: async () => proxyFetchStatePayload(false),
      text: async () => "",
    };
  }
  /* The candidate bulk route, emulated against the same document the page
     reads back, because that is what makes a bulk add testable at all: the
     addresses that land have to leave the offer list and appear in the chain,
     or the "one repaint" claim is untested.

     Three outcomes on purpose, which is the point of the whole feature: one
     address answers, one breaks certificate validation and is refused, one
     does not answer and is added benched. A partial result is the normal case
     here and the page has to read as if it were. */
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/candidates/bulk") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const asked = sent.proxies || [];
    if (!PROXY_UNDO.token || PROXY_UNDO.token !== sent.undo_token) {
      PROXY_UNDO.token = `undo_${Date.now().toString(16)}`;
      PROXY_UNDO.before = JSON.parse(JSON.stringify(state));
    }
    const provider = state.providers.find(
      (entry) => entry.provider_id === sent.provider,
    );
    const results = [];
    asked.forEach((proxyId) => {
      const candidate = (state.candidates || []).find(
        (item) => item.proxy === proxyId,
      );
      if (!candidate) {
        results.push({ proxy: proxyId, label: "", outcome: "gone", detail: "" });
        return;
      }
      if (sent.action === "discard") {
        state.candidates = state.candidates.filter((item) => item.proxy !== proxyId);
        results.push({
          proxy: proxyId, label: candidate.label, outcome: "discarded", detail: "",
        });
        return;
      }
      const chain = provider && provider.chain;
      if (!chain || chain.entries.length >= (state.vocabulary.max_entries || 12)) {
        results.push({
          proxy: proxyId, label: candidate.label, outcome: "full", detail: "",
        });
        return;
      }
      if (proxyId === "px_cand0003") {
        candidate.refused = true;
        candidate.last_check = {
          at: new Date().toISOString(), ok: false, latency_ms: 88,
          tls: "intercepted",
          detail:
            "this proxy breaks certificate validation -- MCC will not route through it",
          exit_ip: "",
        };
        results.push({
          proxy: proxyId,
          label: candidate.label,
          outcome: "refused",
          detail:
            `${candidate.label} breaks certificate validation: its tunnel ` +
            "presented a certificate this machine does not trust.",
        });
        return;
      }
      const answered = proxyId !== "px_cand0004";
      state.candidates = state.candidates.filter((item) => item.proxy !== proxyId);
      chain.entries.push({
        proxy: proxyId, paused: false, direct: false, label: candidate.label,
        scheme: candidate.scheme, source: "feed",
        source_count: candidate.source_count, refused: false,
        last_check: {
          at: new Date().toISOString(), ok: answered,
          latency_ms: answered ? 305 : null,
          tls: answered ? "strict" : "unknown",
          detail: answered ? "" : "no answer", exit_ip: "",
        },
        health: {
          state: "unknown", checked: false, requests: 0, successes: 0,
          failures: 0, cooldown_remaining: 0, refused: false, reason: null,
        },
      });
      results.push({
        proxy: proxyId,
        label: candidate.label,
        outcome: answered ? "added" : "benched",
        detail: answered ? "" : "no answer",
        latency_ms: answered ? 305 : null,
      });
    });
    const counts = {};
    results.forEach((row) => {
      counts[row.outcome] = (counts[row.outcome] || 0) + 1;
    });
    PROXY_UNDO.after = JSON.parse(JSON.stringify(state));
    return {
      ok: true,
      status: 200,
      json: async () =>
        JSON.parse(
          JSON.stringify({
            ...state,
            bulk: {
              action: sent.action,
              provider: sent.provider || "",
              results,
              counts,
              undo_token: PROXY_UNDO.token,
            },
          }),
        ),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/candidates/undo") {
    const sent = JSON.parse(options.body);
    if (!PROXY_UNDO.before || sent.token !== PROXY_UNDO.token) {
      const error = new Error("There is nothing to undo any more.");
      error.status = 422;
      throw error;
    }
    const before = PROXY_UNDO.before;
    const state = ROUTES["/admin/api/proxy-chains"];
    state.candidates = JSON.parse(JSON.stringify(before.candidates));
    state.providers = JSON.parse(JSON.stringify(before.providers));
    PROXY_UNDO.token = "";
    PROXY_UNDO.before = null;
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(JSON.stringify(state)),
      text: async () => "",
    };
  }
  // The checker's route, emulated against the same document the page reads
  // back: a check writes `last_check` on the store, so the card that was
  // tested has to re-render from a payload that carries the new verdict rather
  // than from the one it was holding.
  /* 7.56.0 "Keep the fastest healthy proxy first": the switch, "Sort by
     speed now" and "Pause all but the fastest N", emulated against the same
     document the page reads back, the way the real routes answer. */
  /* 7.81.0 "Forget exit memory": the route drops what is remembered for the
     provider; emulated the same way, on the document the page reads back. */
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/forget") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find((item) => item.provider_id === sent.provider);
    let dropped = 0;
    for (const entry of provider.chain.entries) {
      if (Array.isArray(entry.memory)) dropped += entry.memory.length;
      delete entry.memory;
    }
    const answer = JSON.parse(JSON.stringify(state));
    answer.forgotten = { provider: sent.provider, remembered: dropped };
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  /* 7.89.0 (PR-S2/S3): the new Proxying routes, emulated on the document the
     page reads back, the way the real routes answer. */
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/keep-one-per-exit") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find((item) => item.provider_id === sent.provider);
    const kept = [];
    const paused = [];
    (provider.chain.exit_groups || []).forEach((group) => {
      const live = group.entries.filter((item) => !item.paused);
      if (live.length < 2) return;
      kept.push(live[0].label);
      live.slice(1).forEach((item) => {
        provider.chain.entries[item.index - 1].paused = true;
        item.paused = true;
        paused.push(item.label);
      });
    });
    const answer = JSON.parse(JSON.stringify(state));
    answer.kept_one_per_exit = { provider: sent.provider, kept, paused };
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/direct-exit") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find((item) => item.provider_id === sent.provider);
    provider.direct_exit = {
      at: new Date().toISOString(),
      host: "integrate.api.nvidia.com",
      ip: "185.159.157.13",
      country: "NL",
      asn: "",
      warp: "off",
      via: "provider",
    };
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(JSON.stringify(state)),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-sources/tor/status") {
    const state = ROUTES["/admin/api/proxy-chains"];
    const tor = state.sources.sources.find((source) => source.kind === "tor");
    tor.status = {
      at: new Date().toISOString(),
      ok: true,
      sentence:
        "Tor 0.4.8.13 · circuit established · logged in with the cookie (SAFECOOKIE).",
      version: "0.4.8.13",
      auth_method: "SAFECOOKIE",
      circuit_established: true,
      bootstrap: 100,
      socks_listeners: [tor.ports[0].port, tor.ports[1].port],
    };
    const answer = JSON.parse(JSON.stringify(state));
    answer.tor_result = {
      action: "status", source: "src_tor", ok: true, sentence: tor.status.sentence,
    };
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-sources/tor/newnym") {
    const state = ROUTES["/admin/api/proxy-chains"];
    const tor = state.sources.sources.find((source) => source.kind === "tor");
    torNewnymPresses += 1;
    let result;
    if (torNewnymPresses === 1) {
      tor.newnym = { at: new Date().toISOString(), wait_seconds: 10 };
      result = {
        action: "newnym", accepted: true, wait_seconds: 10, refused_locally: false,
        sentence:
          "Tor accepted: new requests on every one of its SOCKS ports get new " +
          "circuits, so new exits. A connection still open keeps its exit until it closes.",
      };
    } else {
      tor.newnym.wait_seconds = 7;
      result = {
        action: "newnym", accepted: false, wait_seconds: 7, refused_locally: true,
        sentence:
          "Tor allows one new identity per 10 seconds: try again in 7 s. Nothing was sent.",
      };
    }
    const answer = JSON.parse(JSON.stringify(state));
    answer.tor_result = { ...result, source: "src_tor" };
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  if (
    String(url).split("?")[0] === "/admin/api/proxy-sources" &&
    String((options && options.method) || "GET").toUpperCase() === "PUT" &&
    (JSON.parse(options.body).kind === "tor" ||
      JSON.parse(options.body).source === "src_tor")
  ) {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    if (!state.sources) {
      state.sources = JSON.parse(JSON.stringify(PROXY_SOURCES_FIXTURE));
      state.sources.sources = [];
    }
    state.sources.sources = state.sources.sources.filter((source) => source.kind !== "tor");
    if (!sent.remove) state.sources.sources.push(torSourceFixture(sent));
    const answer = JSON.parse(JSON.stringify(state));
    if (!sent.remove) {
      answer.tor_result = {
        action: "saved",
        source: "src_tor",
        sentence:
          "Saved. Paste the torrc lines into your tor's torrc, restart tor, then press Check Tor.",
      };
    }
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  /* 7.91.0: the vendor routes -- presets (data only), a vendor PUT that
     answers the masked card the real route would, and Fetch now -- emulated
     on the document the page reads back. A Bright Data residential zone is
     refused with the server's sentence, as the real route refuses it. */
  if (String(url).split("?")[0] === "/admin/api/proxy-sources/presets") {
    vendorPresetGets += 1;
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(JSON.stringify(VENDOR_PRESETS_FIXTURE)),
      text: async () => "",
    };
  }
  if (
    String(url).split("?")[0] === "/admin/api/proxy-sources" &&
    String((options && options.method) || "GET").toUpperCase() === "PUT" &&
    (["account", "gateway", "list"].includes(JSON.parse(options.body).kind) ||
      String(JSON.parse(options.body).source).startsWith("src_v_"))
  ) {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    if (!state.sources) {
      state.sources = JSON.parse(JSON.stringify(PROXY_SOURCES_FIXTURE));
      state.sources.sources = [];
    }
    if (sent.gateway && sent.gateway.zone_type === "residential") {
      return {
        ok: false,
        status: 422,
        statusText: "Unprocessable Entity",
        json: async () => ({ detail: VENDOR_REFUSAL }),
        text: async () => VENDOR_REFUSAL,
      };
    }
    const previous = state.sources.sources.find((source) => source.id === sent.source);
    state.sources.sources = state.sources.sources.filter(
      (source) => source.id !== sent.source,
    );
    const answer = { source_result: null };
    if (!sent.remove) {
      const built = vendorSourceFixture(sent, previous);
      state.sources.sources.push(built);
      answer.source_result = {
        action: "saved",
        source: built.id,
        kind: built.kind,
        offered: built.offers.length,
        sentence: built.offers.length
          ? `Saved: ${built.offers.length} on offer. Nothing was contacted.`
          : "Saved. Nothing is on offer yet: press Fetch now to read the list from the vendor.",
      };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({ ...JSON.parse(JSON.stringify(state)), ...answer }),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-sources/fetch") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const source = state.sources.sources.find((item) => item.id === sent.source);
    const fetch = {
      via: "", refresh_hours: 0, fetched_at: new Date().toISOString(), ok: true,
      note: source.kind === "list" ? "Fetched: 2 proxies." : "Fetched: 2 SOCKS5 servers (NL); 2 kept for NL.",
    };
    if (source.kind === "list") {
      source.fetch = fetch;
      source.offers = ["198.51.100.10:6540", "198.51.100.11:6541"].map((address, index) => ({
        host: address.split(":")[0], port: Number(address.split(":")[1]), login: true,
        proxy: `px_list${index}`, label: `${source.name} · ${address}`,
        offered: true, chained: [], last_check: null,
      }));
    } else {
      Object.assign(source.host_list, fetch);
      source.offers = ["socks-nl1.nordvpn.com", "socks-nl2.nordvpn.com"].map((host, index) => ({
        host, port: 1080, typed: false, country: "NL", city: "Amsterdam",
        proxy: `px_nord${index}`, label: `${source.name} · ${host}`,
        offered: true, chained: [], last_check: null,
      }));
    }
    const answer = JSON.parse(JSON.stringify(state));
    answer.fetch_result = {
      source: source.id, ok: true, offered: source.offers.length, sentence: fetch.note,
    };
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-sources/scan") {
    const state = ROUTES["/admin/api/proxy-chains"];
    state.sources = JSON.parse(JSON.stringify(PROXY_SOURCES_FIXTURE));
    const answer = JSON.parse(JSON.stringify(state));
    answer.scan = {
      ports: [1080, 8888, 9050, 9052, 9150, 25344, 40000],
      answering: [1080, 9050, 40000],
      offered: [1080, 9050, 40000],
    };
    return { ok: true, status: 200, json: async () => answer, text: async () => "" };
  }
  if (
    String(url).split("?")[0] === "/admin/api/proxy-sources" &&
    String((options && options.method) || "GET").toUpperCase() === "PUT"
  ) {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    if (sent.remove) {
      delete state.sources;
    } else {
      (sent.credentials || []).forEach((login) => {
        const row = state.sources.sources[0].listeners.find(
          (item) => item.port === login.port,
        );
        row.secret_set = !login.clear;
        row.secret_label = login.clear ? "" : "me-u…ser1";
      });
    }
    return {
      ok: true,
      status: 200,
      json: async () => JSON.parse(JSON.stringify(state)),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/order") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find((item) => item.provider_id === sent.provider);
    provider.chain.order_by_speed = Boolean(sent.order_by_speed);
    return { ok: true, status: 200, json: async () => JSON.parse(JSON.stringify(state)), text: async () => "" };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/sort") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find((item) => item.provider_id === sent.provider);
    const entries = provider.chain.entries;
    const oldFirst = entries[0].label;
    // The emulated measurement: the second address is the fastest healthy one.
    [entries[0], entries[1]] = [entries[1], entries[0]];
    const sorted = {
      provider: sent.provider,
      written: true,
      changed: true,
      reason: "sorted by speed on request",
      old_first: oldFirst,
      old_rank: 4000,
      new_first: entries[0].label,
      new_rank: 900,
    };
    return { ok: true, status: 200, json: async () => ({ ...JSON.parse(JSON.stringify(state)), sorted }), text: async () => "" };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/pause-fastest") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find((item) => item.provider_id === sent.provider);
    const addresses = provider.chain.entries.filter((entry) => entry.proxy && !entry.direct);
    const kept = addresses.slice(0, sent.keep).map((entry) => entry.label);
    const paused = [];
    addresses.slice(sent.keep).forEach((entry) => {
      if (!entry.paused) paused.push(entry.label);
      entry.paused = true;
    });
    const result = { provider: sent.provider, keep: sent.keep, kept, paused };
    return { ok: true, status: 200, json: async () => ({ ...JSON.parse(JSON.stringify(state)), paused: result }), text: async () => "" };
  }
  if (String(url).split("?")[0] === "/admin/api/proxy-chains/check") {
    const sent = JSON.parse(options.body);
    const state = ROUTES["/admin/api/proxy-chains"];
    const provider = state.providers.find(
      (entry) => entry.provider_id === sent.provider,
    );
    const checked = {};
    const entries = ((provider && provider.chain && provider.chain.entries) || [])
      .filter((entry) => entry.proxy && (!sent.proxy || entry.proxy === sent.proxy));
    entries.forEach((entry) => {
      // Two outcomes, both real: the first address relays honestly and the
      // one already marked intercepted still does what it did.
      const intercepted = entry.proxy === "px_cccc3333";
      const record = intercepted
        ? {
            at: new Date().toISOString(),
            ok: false,
            latency_ms: 91,
            tls: "intercepted",
            detail:
              "this proxy breaks certificate validation -- MCC will not route through it",
            exit_ip: "",
          }
        : {
            at: new Date().toISOString(),
            ok: true,
            latency_ms: 377,
            tls: "strict",
            detail: "",
            exit_ip: "",
          };
      entry.last_check = record;
      entry.refused = intercepted;
      entry.health = { ...entry.health, refused: intercepted };
      if (intercepted) entry.health.state = "intercepted";
      checked[entry.proxy] = { ...record, label: entry.label };
    });
    return {
      ok: true,
      status: 200,
      json: async () => ({ ...state, checked }),
      text: async () => "",
    };
  }
  if (String(url).split("?")[0] === "/admin/api/harness-tiers") {
    // A real enough server: the write lands in the same document the next GET
    // (and the card's own re-render) reads back, so "Override then Revert"
    // exercises two states rather than one payload twice.
    const state = ROUTES["/admin/api/harness-tiers"];
    if ((options.method || "GET").toUpperCase() === "POST") {
      const sent = JSON.parse(options.body);
      const agent = state.harnesses[sent.harness] || {};
      const globalChain = (state.tiers.find((tier) => tier.id === sent.tier) || {}).global || {};
      if (sent.override) {
        agent[sent.tier] = {
          override: true,
          model: sent.model || "",
          fallbacks: sent.fallbacks || [],
          paused: sent.paused || [],
          resolved: {
            primary: sent.model || globalChain.primary,
            fallbacks: sent.fallbacks || [],
            paused: sent.paused || [],
            paused_label: `harness_tiers.json:${sent.harness}.${sent.tier}.paused`,
            source: "override",
          },
        };
      } else {
        agent[sent.tier] = {
          override: false,
          model: "",
          fallbacks: [],
          paused: [],
          resolved: { ...globalChain, source: "global" },
        };
      }
      state.harnesses[sent.harness] = agent;
    }
    body = state;
  }
  if (applyHttpFailure && String(url).split("?")[0] === "/admin/api/config/apply") {
    return {
      ok: false,
      status: 503,
      statusText: "Service Unavailable",
      json: async () => ({ detail: applyHttpFailure }),
      text: async () => applyHttpFailure,
    };
  }
  if (String(url).split("?")[0] === "/admin/api/config/route-pause") {
    // Held open on request, so the in-flight state of the row's own toggle is
    // observable rather than inferred from the order of two awaits.
    if (pauseGate) await pauseGate;
    // A refusal the server states in the response body: applied is false and
    // nothing reached the file, so the row must go back to what it was.
    if (pauseRefusal) {
      return {
        ok: true,
        status: 200,
        json: async () => ({ applied: false, errors: [pauseRefusal] }),
        text: async () => "",
      };
    }
    // A transport-level failure: `api()` throws, so this is the catch path.
    if (pauseHttpFailure) {
      return {
        ok: false,
        status: 500,
        statusText: "Internal Server Error",
        json: async () => ({ detail: pauseHttpFailure }),
        text: async () => pauseHttpFailure,
      };
    }
    // Emulated rather than routed: the response has to reflect the request,
    // because the page patches its own state from it instead of refetching
    // the whole config payload.
    const request = JSON.parse(options.body);
    const key = PAUSE_KEY_BY_MODEL[request.model_key];
    const held = pausedByKey.get(key) || [];
    const next = request.paused
      ? held.includes(request.model_ref)
        ? held
        : [...held, request.model_ref]
      : held.filter((ref) => ref !== request.model_ref);
    pausedByKey.set(key, next);
    body = {
      applied: true,
      errors: [],
      model_key: request.model_key,
      model_ref: request.model_ref,
      paused_key: key,
      paused: request.paused,
      paused_value: next.join(","),
    };
  }
  return {
    ok: true,
    status: 200,
    json: async () => body,
    text: async () => JSON.stringify(body),
  };
};

/* MCC_JSDOM_SCENARIO=pause_polls runs the pause-button and polling scenario
   (admin_jsdom_pause_polls.mjs) instead of the capture below: same payload,
   same stub, but every timer on a manual clock. Prepared here, before the
   script is evaluated, because the clock has to own every timer it arms. */
let scenario = null;
if (process.env.MCC_JSDOM_SCENARIO === "pause_polls") {
  const { preparePausePollScenario } = await import("./admin_jsdom_pause_polls.mjs");
  scenario = preparePausePollScenario({ window, html, script: scriptSource, ROUTES });
}
/* MCC_JSDOM_SCENARIO=adaptive_polls (F-FE-2): the proxy fetch watcher and the
   background-job pollers on a manual clock -- hidden and off-view pauses,
   non-overlap, error backoff, the digest skip and the idle-aware in-flight
   cadence (admin_jsdom_adaptive_polls.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "adaptive_polls") {
  const { prepareAdaptivePollScenario } = await import(
    "./admin_jsdom_adaptive_polls.mjs"
  );
  scenario = prepareAdaptivePollScenario({ window, html, script: scriptSource, ROUTES });
}
/* MCC_JSDOM_SCENARIO=search_page (7.91.2): the Requests page's half of the
   search stopgap -- a saved search restored but not run, the progress line,
   aborted superseded loads -- on a manual clock (admin_jsdom_search_page.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "search_page") {
  const { prepareSearchPageScenario } = await import("./admin_jsdom_search_page.mjs");
  scenario = prepareSearchPageScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=models_fields (7.101.0): the Models page's one table per
   model -- every field with its value, its source and, under each override
   control, the default it replaces -- on a payload of its own, plus the Save
   body byte for byte (admin_jsdom_models_fields.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "models_fields") {
  const { prepareModelsFieldsScenario } = await import("./admin_jsdom_models_fields.mjs");
  scenario = prepareModelsFieldsScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=agent_installs (7.102.0): the Coding agents page's
   Install buttons -- which cards get one, the copy button beside it, the plan
   in words, the progress lines and the failure panel
   (admin_jsdom_agent_installs.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "agent_installs") {
  const { prepareAgentInstallsScenario } = await import("./admin_jsdom_agent_installs.mjs");
  scenario = prepareAgentInstallsScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=prompt_cache (7.104.0): Model Config's "Prompt cache
   lifetime" subheading under Reasoning, its Save, and the Models page's
   read-only "prompt cache lifetimes" row (admin_jsdom_prompt_cache.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "prompt_cache") {
  const { preparePromptCacheScenario } = await import("./admin_jsdom_prompt_cache.mjs");
  scenario = preparePromptCacheScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=marketplaces (7.110.0): the InferHub page -- sidebar
   link, every block from the server's own payloads, the editor's checks,
   one assignment write path, the ladder's ceiling line, NULL as a dash, the
   no-key state (admin_jsdom_marketplaces.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "marketplaces") {
  const { prepareMarketplacesScenario } = await import("./admin_jsdom_marketplaces.mjs");
  scenario = prepareMarketplacesScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=websearch_chain (7.113.0): the Web Search page with no
   chain (its DOM, for the base-tree equality), the Search chain card, key
   health words and Reset, the Context7 card, the Analytics tries ladder
   (admin_jsdom_websearch_chain.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "websearch_chain") {
  const { prepareWebSearchChainScenario } = await import("./admin_jsdom_websearch_chain.mjs");
  scenario = prepareWebSearchChainScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=coding_agents_filter (7.113.3): the Coding agents page's
   filter box -- one query narrowing the CLI agents and the desktop apps,
   cleared back to the same markup, no request per keystroke, third-party text
   never reaching markup -- and the empty-query DOM the BASE tree drew for the
   equality baseline (admin_jsdom_coding_agents_filter.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "coding_agents_filter") {
  const { prepareCodingAgentsFilterScenario } = await import(
    "./admin_jsdom_coding_agents_filter.mjs"
  );
  scenario = prepareCodingAgentsFilterScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=in_loop_chip (7.115.1): the Models page's in-loop chip --
   the count fetched beside the page, the measured zero, the unmeasured tail,
   the tooltip's own words, and the page intact when the endpoint fails
   (admin_jsdom_in_loop_chip.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "in_loop_chip") {
  const { prepareInLoopChipScenario } = await import(
    "./admin_jsdom_in_loop_chip.mjs"
  );
  scenario = prepareInLoopChipScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=preferred_surface (8.32.0): Models-page preferred wire
   surface controls (model + provider scope), Q10 discovered list, Q9 refusal
   line, and Q11 single-door omission (admin_jsdom_preferred_surface.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "preferred_surface") {
  const { preparePreferredSurfaceScenario } = await import(
    "./admin_jsdom_preferred_surface.mjs"
  );
  scenario = preparePreferredSurfaceScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=harness_surfaces (8.35.0): Coding-agents card Surfaces it
   uses controls, Q11 >=2-door filter, Q8 attribution note, and DOM XSS safety. */
if (process.env.MCC_JSDOM_SCENARIO === "harness_surfaces") {
  const { prepareHarnessSurfacesScenario } = await import(
    "./admin_jsdom_harness_surfaces.mjs"
  );
  scenario = prepareHarnessSurfacesScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=endpoint_readouts (v8.48.0): Provider card face summaries,
   overlay Endpoints panels + synchronized Preferred wire endpoint selector,
   custom 1-door details, and Models page un-gated readouts + last_used. */
if (process.env.MCC_JSDOM_SCENARIO === "endpoint_readouts") {
  const { prepareEndpointReadoutsScenario } = await import(
    "./admin_jsdom_endpoint_readouts.mjs"
  );
  scenario = prepareEndpointReadoutsScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=sdk_harnesses_and_speaks (v8.49.0, PR 12): Coding agents
   Speaks row, native-protocol compatibility hint, Q8 all-doors dropdown, and
   non-registry SDK client cards. */
if (process.env.MCC_JSDOM_SCENARIO === "sdk_harnesses_and_speaks") {
  const { prepareSdkHarnessesAndSpeaksScenario } = await import(
    "./admin_jsdom_sdk_speaks.mjs"
  );
  scenario = prepareSdkHarnessesAndSpeaksScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=inbound_protocol_switch (v8.50.0, PR 13): Coding agents
   per-harness inbound MCC endpoint selector (.agent-inbound-protocol-select). */
if (process.env.MCC_JSDOM_SCENARIO === "inbound_protocol_switch") {
  const { prepareInboundProtocolSwitchScenario } = await import(
    "./admin_jsdom_inbound_protocol.mjs"
  );
  scenario = prepareInboundProtocolSwitchScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=remote_control (v8.53.0, PR 16): Remote Control (/rc) view. */
if (process.env.MCC_JSDOM_SCENARIO === "remote_control") {
  const { prepareRemoteControlScenario } = await import(
    "./admin_jsdom_remote_control.mjs"
  );
  scenario = prepareRemoteControlScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=ux_views (7.122.3): every view's DOM digests, for the
   base-tree equality of the UX pass -- the same scenario runs on the base
   tree and here (admin_jsdom_ux_views.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "ux_views") {
  const { prepareUxViewsScenario } = await import("./admin_jsdom_ux_views.mjs");
  scenario = prepareUxViewsScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=ux_pass (7.122.3): the dashboard UX pass -- the
   Analytics canvas's order and its four charts, the LINKFIX rotation links,
   the curated Web Search find box, the "default value" chip, the footer on
   views with no settings, the view titles, and every wording fix in §4
   (admin_jsdom_ux_pass.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "ux_pass") {
  const { prepareUxPassScenario } = await import("./admin_jsdom_ux_pass.mjs");
  scenario = prepareUxPassScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=not_yet_card (7.118.1): the Coding agents page's "not
   yet" card -- the registry's own payload under the additive `not_yet` key,
   the card's dated text and its absent controls, the find box still reaching
   it, and the DOM the BASE tree (16bc7b23) drew for the equality baseline
   (admin_jsdom_not_yet_card.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "not_yet_card") {
  const { prepareNotYetCardScenario } = await import(
    "./admin_jsdom_not_yet_card.mjs"
  );
  scenario = prepareNotYetCardScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=raw_diagnostics (7.121.0): the request detail's raw
   diagnostics -- four collapsed boxes in four honest states from the server's
   own reader, Raw | Normalized each from its own source and remembered, payload
   pretty-print, Copy, paging, the per-request export picker, and the card DOM
   the BASE tree (53d78dab) drew for the equality baseline
   (admin_jsdom_raw_diagnostics.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "raw_diagnostics") {
  const { prepareRawDiagnosticsScenario } = await import(
    "./admin_jsdom_raw_diagnostics.mjs"
  );
  scenario = prepareRawDiagnosticsScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=select_blank (7.121.1): every saved value shown -- an
   option outside today's list becomes its own marked, selected option, and a
   number the box cannot hold is shown as marked text -- a footer that reads
   "No changes" on load, an Apply that posts nothing until something is
   really edited, the one-key body a single edit produces, and the per-view /
   per-control DOM the BASE tree (f6de93ad) drew for the equality baseline
   (admin_jsdom_select_blank.mjs). The payload is the server's own
   /admin/api/config answer for a scratch .env. */
if (process.env.MCC_JSDOM_SCENARIO === "select_blank") {
  const { prepareSelectBlankScenario } = await import(
    "./admin_jsdom_select_blank.mjs"
  );
  scenario = prepareSelectBlankScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=get_started (7.122.0): the redesigned Get Started --
   four essentials in four states, nine status cards, the collapsed filterable
   niche list, the collapsed read-only advanced section (current values, never
   suggested ones), the raw-log warning, "Not for me" and Show hidden through
   the server's skipped list, Dismiss and its Undo, every Open button landing
   on the element it names, zero setting writes, and every view's DOM for the
   BASE tree equality baseline (admin_jsdom_get_started.mjs). The payloads are
   the server's own answers, written by the Python test. */
if (process.env.MCC_JSDOM_SCENARIO === "get_started") {
  const { prepareGetStartedScenario } = await import(
    "./admin_jsdom_get_started.mjs"
  );
  scenario = prepareGetStartedScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=design_system (8.1.0): the design-system foundation --
   the per-page section navigator on every page that has one, its buttons and
   their landing targets, the folded topbar rails, the theme family x mode
   resolution and the legacy migration, the Appearance card's storage layers,
   and every view's DOM with the two new features taken out (the base-written
   equality baseline; admin_jsdom_design_system.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "design_system") {
  const { prepareDesignSystemScenario } = await import(
    "./admin_jsdom_design_system.mjs"
  );
  scenario = prepareDesignSystemScenario({ window, ROUTES });
}

/* MCC_JSDOM_SCENARIO=design_shell (8.2.0): the design SHELL loader — the
   today -> hybrid -> today round trip, the palette and the g-keys, two switches
   under load, and the one-line failure path. It needs the admin_static
   directory because it evaluates the REAL designs/hybrid.js: jsdom cannot
   import an ES module from a path with no server behind it, so the loader's
   module transport is replaced and the real module source is evaluated in the
   page. Everything the loader does around that — serialisation, generations,
   teardown, the failure path — is the product's own code. */
if (process.env.MCC_JSDOM_SCENARIO === "design_shell") {
  const { prepareDesignShellScenario } = await import(
    "./admin_jsdom_design_shell.mjs"
  );
  scenario = prepareDesignShellScenario({ window, ROUTES, staticDir: dir });
}

/* MCC_JSDOM_SCENARIO=usage_page (8.3.0): the Usage page -- where its nav entry
   sits, that opening it adds NO request, the four honest states on both
   subscription cards, who is on the page and who is not, the two blocks a card
   keeps apart, and the longest realistic values. It is handed the two fetch
   RECORDERS rather than a copy, because "opening this page asked for nothing"
   is only worth asserting against the stub that answers every request. */
/* MCC_JSDOM_SCENARIO=usage_views (8.3.0): every view's DOM, for the base-tree
   equality of the Usage page -- the same scenario runs on the base tree and
   here, so the proof that only one page was added is a comparison rather than
   a claim (admin_jsdom_usage_views.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "usage_views") {
  const { prepareUsageViewsScenario } = await import(
    "./admin_jsdom_usage_views.mjs"
  );
  scenario = prepareUsageViewsScenario({ window, ROUTES });
}
if (process.env.MCC_JSDOM_SCENARIO === "usage_page") {
  const { prepareUsagePageScenario } = await import(
    "./admin_jsdom_usage_page.mjs"
  );
  scenario = prepareUsagePageScenario({
    window,
    ROUTES,
    fetchCalls,
    fetchUrls,
    VIEW_GROUPS: window.VIEW_GROUPS,
  });
}
/* MCC_JSDOM_SCENARIO=usage_reads (8.5.0): the on-demand read -- the button and
   its countdown, one press sending exactly one POST with exactly one provider
   id, a second press inside the interval asking for nothing, the deadline a 429
   produces, the two blocks a reading is drawn in, and the states it can be in.
   It is handed the fetch BODY recorder because "which provider id went out" is
   a question about the body, not about the URL. */
if (process.env.MCC_JSDOM_SCENARIO === "usage_reads") {
  const { prepareUsageReadsScenario } = await import(
    "./admin_jsdom_usage_reads.mjs"
  );
  scenario = prepareUsageReadsScenario({ window, ROUTES, fetchBodies });
}
/* MCC_JSDOM_SCENARIO=usage_layouts (8.7.0): the five Usage page layouts over
   ONE payload (PR-USAGE-LAYOUTS-SPEC §5) — the registry and its five rows,
   every provider and every fixture figure present in all five, one_screen's
   one-row-at-a-time expansion, the no-cap fixture rendering no percentage
   anywhere, the eight coverage states, the formatters the compaction depends
   on (read from the product), the refresh picker and its one apply value, and
   the page-level Refresh now (admin_jsdom_usage_layouts.mjs). It is handed the
   fetch BODY recorder because the picker's proof is "one apply with this one
   key", which is a question about the body. */
if (process.env.MCC_JSDOM_SCENARIO === "usage_layouts") {
  const { prepareUsageLayoutsScenario } = await import(
    "./admin_jsdom_usage_layouts.mjs"
  );
  scenario = prepareUsageLayoutsScenario({ window, ROUTES, fetchBodies });
}
/* MCC_JSDOM_SCENARIO=usage_non_commandcode (8.11.1): every provider's rendered
   block per layout, for SPEC §9.1's "every other provider keeps its money
   exactly as it is today". The SAME file runs on the base tree and on the
   branch — that is what makes it a comparison between two trees rather than
   between two fixtures — so it names nothing this release added. */
if (process.env.MCC_JSDOM_SCENARIO === "usage_non_commandcode") {
  const { prepareUsageNonCommandCodeScenario } = await import(
    "./admin_jsdom_usage_non_commandcode.mjs"
  );
  scenario = prepareUsageNonCommandCodeScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=usage_refresh (8.6.0): the automatic refresh -- the
   cadence the SERVER reports, which providers one pass may ask, one real pass
   sending exactly one POST per due provider, a hidden tab asking nothing, and
   the setting at 0 leaving the page on its Read now button alone. */
if (process.env.MCC_JSDOM_SCENARIO === "usage_refresh") {
  const { prepareUsageRefreshScenario } = await import(
    "./admin_jsdom_usage_refresh.mjs"
  );
  scenario = prepareUsageRefreshScenario({ window, ROUTES, fetchBodies, fetchUrls });
}
/* MCC_JSDOM_SCENARIO=range_windows (RANGE): every fetched URL for each of the
   five existing period values, on the Analytics toolbar AND in the export
   dialog, as the state machine drives them. The same scenario runs on the BASE
   tree and on this branch and the Python test diffs the two lists, so
   "byte-identical where untouched" is a comparison rather than a claim. It
   also captures the two new shapes, which is where the boundary table's live
   half comes from. */
if (process.env.MCC_JSDOM_SCENARIO === "range_windows") {
  const { prepareRangeWindowsScenario } = await import(
    "./admin_jsdom_range_windows.mjs"
  );
  scenario = prepareRangeWindowsScenario({ window, ROUTES, fetchUrls });
}
/* MCC_JSDOM_SCENARIO=cache_affinity (8.89.0): the shared per-provider cache
   affinity & session control on the built-in overlay and the custom form
   (admin_jsdom_cache_affinity.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "cache_affinity") {
  const { prepareCacheAffinityScenario } = await import(
    "./admin_jsdom_cache_affinity.mjs"
  );
  scenario = prepareCacheAffinityScenario({ window, ROUTES });
}
/* MCC_JSDOM_SCENARIO=version_banner (R11): the update banner's bounded,
 * visibility-aware, leader-only automatic re-reads on a manual clock, the
 * honest failed manual check and the upgrade reconnect
 * (admin_jsdom_version_banner.mjs). */
if (process.env.MCC_JSDOM_SCENARIO === "version_banner") {
  const { prepareVersionBannerScenario } = await import(
    "./admin_jsdom_version_banner.mjs"
  );
  scenario = prepareVersionBannerScenario({ window, ROUTES });
}

const scriptErrors = [];
window.addEventListener("error", (event) => scriptErrors.push(String(event.message)));
window.addEventListener("unhandledrejection", (event) =>
  scriptErrors.push(String(event.reason)),
);

/* RANGE: freeze the clock, but only when a scenario asks for it.
 *
 * Four of the five period values resolve `now - N`, so a URL diff between the
 * base tree and this branch would otherwise be a diff of two clocks -- it
 * would move on every run and prove nothing. `MCC_JSDOM_NOW_MS` pins `Date.now`
 * (and the no-argument `new Date()`, which is the same instant) for the whole
 * eval. `setTimeout` is deliberately NOT frozen to the virtual clock: the page
 * debounces on it, and a timer that never fires would hang the harness rather
 * than prove anything. Nothing else in the page reads a clock for a request.
 *
 * Unset, this block does nothing at all, so every other scenario is untouched.
 */
const FROZEN_NOW_MS = Number(process.env.MCC_JSDOM_NOW_MS || 0);
if (FROZEN_NOW_MS > 0) {
  const RealDate = window.Date;
  const frozen = FROZEN_NOW_MS;
  function FrozenDate(...args) {
    if (args.length === 0) return new RealDate(frozen);
    return new RealDate(...args);
  }
  FrozenDate.prototype = RealDate.prototype;
  Object.setPrototypeOf(FrozenDate, RealDate);
  FrozenDate.now = () => frozen;
  FrozenDate.parse = RealDate.parse;
  FrozenDate.UTC = RealDate.UTC;
  window.Date = FrozenDate;
}

try {
  window.eval(scriptSource);
} catch (error) {
  console.log(
    JSON.stringify({ fatal: `eval threw: ${error && error.stack}` }, null, 2),
  );
  process.exit(0);
}

const bootImmediate = !scenario
  ? {
      navButtonsBeforeFetch: window.document.querySelectorAll(
        "#sectionNav .nav-link",
      ).length,
      firstFetchesBeforeResolve: fetchCalls.slice(),
    }
  : null;

window.document.dispatchEvent(
  new window.Event("DOMContentLoaded", { bubbles: true }),
);

if (scenario) {
  const result = await scenario.run({ scriptErrors, consoleErrors });
  result.fatal = null;
  result.harnessWallMs = Date.now() - startedAt;
  /* Exit only once the answer has left the process. A pipe to the test is
     asynchronous on Linux: `console.log` then `process.exit` cut the
     models_fields scenario's ~190 KB answer at the 64 KB pipe buffer on CI,
     while Windows, whose pipes are synchronous, printed it whole. */
  await new Promise((resolve) => process.stdout.write(`${JSON.stringify(result)}\n`, resolve));
  process.exit(0);
}

await new Promise((resolve) => setTimeout(resolve, 900));

const doc = window.document;
const navLinks = Array.from(doc.querySelectorAll(".nav-link"));
const views = {};
for (const link of navLinks) {
  link.click();
  await new Promise((resolve) => setTimeout(resolve, 120));
  const id = link.dataset.view;
  const view = doc.querySelector(`.admin-view[data-view="${id}"]`);
  views[id] = {
    label: link.textContent,
    exists: Boolean(view),
    hidden: view ? Boolean(view.hidden) : null,
    sections: view ? view.querySelectorAll(".settings-section").length : 0,
    fieldInputs: view ? view.querySelectorAll("[data-key]").length : 0,
    text: view ? (view.textContent || "").replace(/\s+/g, " ").trim().length : 0,
  };
}

// --------------------------------------------------------------- proxying
// The Proxying cards, and the three gestures that change one without a save:
// reorder, the recommended-set reset, and a per-entry pause. The refused chips
// are checked for being genuinely inert rather than merely styled as such.
const proxyingView = doc.querySelector('.admin-view[data-view="proxying"]');
const proxyCards = proxyingView
  ? Array.from(proxyingView.querySelectorAll(".proxy-card"))
  : [];
// Re-queried on every call, never held: each gesture re-renders the whole
// list, so a card captured before one is a detached node whose contents never
// change again -- which would make every assertion after a click vacuous.
const proxyCardFor = (id) =>
  proxyingView
    ? proxyingView.querySelector(`.proxy-card[data-provider="${id}"]`)
    : null;
const proxyEntryLabels = (card) =>
  Array.from(card.querySelectorAll(".proxy-entry-label")).map((node) =>
    node.textContent.trim(),
  );
const proxyChipState = (card) =>
  Array.from(card.querySelectorAll(".proxy-chip")).map((chip) => ({
    id: chip.textContent.trim(),
    on: chip.getAttribute("aria-pressed") === "true",
    disabled: Boolean(chip.disabled),
  }));
const proxyButton = (card, text) =>
  Array.from(card.querySelectorAll("button")).find(
    (button) => button.textContent.trim() === text,
  ) || null;

const proxying = { present: Boolean(proxyingView), cards: proxyCards.length };
const withChain = proxyCardFor("nvidia_nim");
if (withChain) {
  proxying.honesty = (
    doc.querySelector("#proxyingHonesty")?.textContent || ""
  )
    .replace(/\s+/g, " ")
    .trim();
  proxying.order = proxyEntryLabels(withChain);
  proxying.chips = proxyChipState(withChain);
  proxying.policyHelp = (
    withChain.querySelector(".proxy-policy-help")?.textContent || ""
  ).trim();
  proxying.inherited = (
    withChain.querySelector(".proxy-inherited")?.textContent || ""
  )
    .replace(/\s+/g, " ")
    .trim();
  // 7.78.8: the card's routing notes, and the red banner above every page.
  proxying.routingNotes = Array.from(
    withChain.querySelectorAll(".proxy-routing-note"),
  ).map((note) => ({ cls: note.className, text: note.textContent.trim() }));
  proxying.routingNotesOnTheOtherCard = (
    proxyCardFor("chatgpt_oauth")?.querySelectorAll(".proxy-routing-note") || []
  ).length;
  // 7.79.2: the "What <provider> can see" box on both cards.
  const visibility = (card) => {
    const box = card?.querySelector(".proxy-visibility");
    if (!box) return null;
    return {
      title: (box.querySelector(".proxy-visibility-title")?.textContent || "").trim(),
      lines: Array.from(box.querySelectorAll(".proxy-visibility-line")).map(
        (line) => ({
          cls: line.className,
          text: line.textContent.replace(/\s+/g, " ").trim(),
        }),
      ),
    };
  };
  proxying.visibility = visibility(withChain);
  proxying.visibilityOnTheOtherCard = visibility(proxyCardFor("chatgpt_oauth"));
  const storeBanner = doc.querySelector("#proxyStoreBanner");
  proxying.storeBanner = {
    present: Boolean(storeBanner),
    hidden: storeBanner ? storeBanner.hidden : null,
    title: (storeBanner?.querySelector(".proxy-store-banner-title")?.textContent || "").trim(),
    text: (storeBanner?.querySelector(".proxy-store-banner-text")?.textContent || "").trim(),
  };

  // The checker's own surfaces, read before anything on the card is clicked.
  proxying.checkerNote = (doc.querySelector("#proxyingChecker")?.textContent || "")
    .replace(/\s+/g, " ")
    .trim();
  proxying.checkReadouts = Array.from(
    withChain.querySelectorAll(".proxy-entry-check"),
  ).map((node) => ({
    text: node.textContent.trim(),
    title: node.getAttribute("title") || "",
  }));
  proxying.refusedRows = Array.from(
    withChain.querySelectorAll(".proxy-entry-refused .proxy-entry-label"),
  ).map((node) => node.textContent.trim());
  // Only a saved address can be tested, so the Direct rung has no button.
  proxying.testButtons = Array.from(withChain.querySelectorAll(".proxy-entry")).map(
    (row) => Boolean(proxyButton(row, "Check now")),
  );
  proxying.testAll = (proxyButton(withChain, "Test all (3)") || {}).textContent || "";

  // A refused chip must not toggle when clicked, not merely look refused.
  const refused = Array.from(withChain.querySelectorAll(".proxy-chip")).find(
    (chip) => chip.disabled,
  );
  if (refused) refused.click();
  proxying.chipsAfterRefusedClick = proxyChipState(proxyCardFor("nvidia_nim"));

  const firstRow = proxyCardFor("nvidia_nim").querySelector(".proxy-entry");
  const down = proxyButton(firstRow, "Move down");
  if (down) down.click();
  proxying.orderAfterMoveDown = proxyEntryLabels(proxyCardFor("nvidia_nim"));
  proxying.announcementAfterMove = (
    doc.querySelector("#proxyingStatus")?.textContent || ""
  )
    .replace(/\s+/g, " ")
    .trim();

  // Live per-entry health, measured by the running pools. Read before the
  // pause below, which overwrites the first row's state word with "paused".
  proxying.entryStates = Array.from(
    withChain.querySelectorAll(".proxy-entry-state"),
  ).map((node) => ({
    text: node.textContent.trim(),
    className: node.className,
    title: node.getAttribute("title") || "",
  }));

  const reset = proxyButton(proxyCardFor("nvidia_nim"), "Recommended set");
  if (reset) reset.click();
  proxying.chipsAfterReset = proxyChipState(proxyCardFor("nvidia_nim"));

  const pause = proxyButton(proxyCardFor("nvidia_nim"), "Pause");
  if (pause) pause.click();
  proxying.pausedRows = Array.from(
    proxyCardFor("nvidia_nim").querySelectorAll(".proxy-entry-paused"),
  ).length;

  const save = proxyButton(proxyCardFor("nvidia_nim"), "Save");
  if (save) save.click();
  await new Promise((resolve) => setTimeout(resolve, 120));
  proxying.saved =
    fetchBodies.filter((entry) => entry.path === "/admin/api/proxy-chains").pop() ||
    null;

  // Drive the Test button on one row, and then on the row the checker has
  // already refused. Two outcomes, and the second is the one that matters:
  // the announcement has to say what a refusal means rather than reporting a
  // failed request.
  const rows = Array.from(proxyCardFor("nvidia_nim").querySelectorAll(".proxy-entry"));
  const testable = rows.find((row) => proxyButton(row, "Check now"));
  if (testable) {
    proxyButton(testable, "Check now").click();
    await new Promise((resolve) => setTimeout(resolve, 150));
    proxying.checkPost =
      fetchBodies
        .filter((entry) => entry.path === "/admin/api/proxy-chains/check")
        .pop() || null;
    proxying.readoutsAfterTest = Array.from(
      proxyCardFor("nvidia_nim").querySelectorAll(".proxy-entry-check"),
    ).map((node) => node.textContent.trim());
    proxying.announcementAfterTest = (
      doc.querySelector("#proxyingStatus")?.textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim();
  }

  const refusedRow = Array.from(
    proxyCardFor("nvidia_nim").querySelectorAll(".proxy-entry"),
  ).find((row) => (row.textContent || "").includes("192.0.2.44:3128"));
  if (refusedRow && proxyButton(refusedRow, "Check now")) {
    proxyButton(refusedRow, "Check now").click();
    await new Promise((resolve) => setTimeout(resolve, 150));
    proxying.announcementAfterRefusedTest = (
      doc.querySelector("#proxyingStatus")?.textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim();
    proxying.refusedRowsAfterTest = Array.from(
      proxyCardFor("nvidia_nim").querySelectorAll(
        ".proxy-entry-refused .proxy-entry-label",
      ),
    ).map((node) => node.textContent.trim());
  }
}

/* The feed switches, driven the way an operator drives them.

   This block exists because its absence shipped a defect: ticking a box
   changes only this page's copy of the feed list, while the ingest route reads
   the store. With no test pressing Fetch after a tick, nothing caught that the
   button offered to "Fetch 7 feeds now" from a server that had been told about
   none -- and the server, correctly, answered that no feeds were switched on.
   So: read the labels before, tick one, read them again, press Fetch, and
   record every request it made and in what order. */
{
  const feedPanel = doc.querySelector("#proxyingFeeds");
  const feedBoxes = Array.from(
    feedPanel?.querySelectorAll(".proxy-feed input[type=checkbox]") || [],
  );
  const fetchButton = () =>
    Array.from(feedPanel?.querySelectorAll("button") || []).find((node) =>
      (node.textContent || "").toLowerCase().includes("fetch"),
    );
  const saveButton = () =>
    Array.from(feedPanel?.querySelectorAll("button") || []).find((node) =>
      (node.textContent || "").includes("Save feed list"),
    );
  const buttonNamed = (text) =>
    Array.from(feedPanel?.querySelectorAll("button") || []).find(
      (node) => (node.textContent || "").trim() === text,
    );
  const unsavedNote = () =>
    (feedPanel?.querySelector(".proxy-feed-unsaved")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim();

  proxying.feeds = {
    count: feedBoxes.length,
    anyTicked: feedBoxes.some((box) => box.checked),
    fetchLabel: (fetchButton() || {}).textContent || "",
    fetchDisabled: Boolean((fetchButton() || {}).disabled),
    saveDisabled: Boolean((saveButton() || {}).disabled),
    unsaved: unsavedNote(),
    // A row whose format MCC has no reader for: its switch must be dead and
    // the row must say why, rather than looking like a feed that works and
    // offers nothing.
    unreadableDisabled: feedBoxes
      .map((box, index) => [index, box])
      .filter(([, box]) => box.disabled)
      .map(([index]) => index),
    warnings: Array.from(
      feedPanel?.querySelectorAll(".proxy-feed-warning") || [],
    ).map((node) => node.textContent.trim()),
    // The URLs are rendered in full. A feed URL is a public list the operator
    // typed; unlike a proxy URL it carries no password and hiding it would
    // leave them unable to tell two lists apart.
    urls: Array.from(feedPanel?.querySelectorAll(".proxy-feed-url") || []).map(
      (node) => node.textContent.trim(),
    ),
  };

  const liveBoxes = () =>
    Array.from(
      doc.querySelectorAll("#proxyingFeeds .proxy-feed input[type=checkbox]"),
    );
  // Tick a row that is OFF and readable, so the change is a real change. The
  // block used to tick index 0, which from 7.18.0 is already on -- a "tick"
  // that changes nothing cannot catch a button counting the wrong thing.
  const target = liveBoxes().find((box) => !box.checked && !box.disabled);
  if (target) {
    target.checked = true;
    target.dispatchEvent(new window.Event("change", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 60));

    proxying.feedsAfterTick = {
      fetchLabel: (fetchButton() || {}).textContent || "",
      fetchDisabled: Boolean((fetchButton() || {}).disabled),
      saveDisabled: Boolean((saveButton() || {}).disabled),
      unsaved: unsavedNote(),
    };

    const bodiesBefore = fetchBodies.length;
    // Order comes from `fetchUrls`, not `fetchBodies`: the ingest POST carries
    // no body, so a body-only recorder cannot see it at all -- and "did the
    // save happen before the read" is precisely a question about order.
    const urlsBefore = fetchUrls.length;
    const press = fetchButton();
    if (press) {
      press.click();
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    proxying.feedFetchCalls = fetchUrls
      .slice(urlsBefore)
      .map((url) => String(url).split("?")[0])
      .filter((path) => path.startsWith("/admin/api/proxy-chains"));
    // The save's body, which has to carry the tick that was never stored.
    proxying.feedSaveBody =
      fetchBodies
        .slice(bodiesBefore)
        .filter((entry) => entry.path === "/admin/api/proxy-chains/feeds")
        .pop() || null;
    proxying.feedsAfterFetch = {
      fetchLabel: (fetchButton() || {}).textContent || "",
      unsaved: unsavedNote(),
      saveDisabled: Boolean((saveButton() || {}).disabled),
    };
  }

  /* ------------------------------------------- the fetch job: 7.21.0
     A fetch now tests every address the lists offered and keeps only what
     passed, which for hundreds of addresses is minutes of work. So the press
     starts a job, the page shows what it is doing, and it can be stopped.
     Everything below is read off what is RENDERED, and visibility is asserted
     rather than presence: a progress line in a hidden panel is not a progress
     line. */
  {
    const candidatePanel = () => doc.querySelector("#proxyingCandidates");
    const progressBox = () => candidatePanel()?.querySelector(".proxy-fetch-progress");
    const progressLine = () =>
      (progressBox()?.querySelector(".proxy-fetch-line")?.textContent || "")
        .replace(/\s+/g, " ")
        .trim();
    const stopButton = () => progressBox()?.querySelector(".proxy-fetch-stop");
    /* Visible WITHIN its view, which is the question worth asking here: the
       harness drives every view of a single-page dashboard, so all but one are
       `hidden` at any moment and "is the proxying view on screen" is not what
       this is about. Everything between the node and the view has to be
       showing -- a progress line inside a collapsed panel is not a progress
       line, and that is the failure this would otherwise miss. */
    const visible = (node) => {
      let cursor = node;
      while (cursor && !(cursor.classList || { contains: () => false }).contains("admin-view")) {
        if (cursor.hidden) return false;
        cursor = cursor.parentElement;
      }
      return Boolean(node);
    };

    // The press above started the job. Its first render is before any status
    // poll, so this is what the operator sees the instant they press.
    proxying.fetchStarted = {
      visible: visible(progressBox()),
      line: progressLine(),
      stopVisible: visible(stopButton()),
      refetchDisabled: Boolean((fetchButton() || {}).disabled),
      job: PROXY_FETCH.job,
    };

    // A second press while one is running must be refused by the SERVER, not
    // merely hidden by a disabled button. Called directly, past the button.
    let secondStatus = 0;
    try {
      await window.fetch("/admin/api/proxy-chains/ingest", {
        method: "POST",
        body: JSON.stringify({ provider: "nvidia_nim" }),
      });
    } catch (error) {
      secondStatus = error.status || 0;
    }
    proxying.fetchSecondPress = secondStatus;

    // Two polls of the status route: the numbers have to MOVE.
    await new Promise((resolve) => setTimeout(resolve, 1700));
    const after_one = progressLine();
    await new Promise((resolve) => setTimeout(resolve, 1700));
    proxying.fetchProgress = {
      afterOnePoll: after_one,
      afterTwoPolls: progressLine(),
      moved: after_one !== progressLine(),
    };

    // Stop, mid-run. What has already passed has to survive it.
    const testedBeforeStop = PROXY_FETCH.tested;
    const workingBeforeStop = PROXY_FETCH.working;
    const stop = stopButton();
    if (stop) {
      stop.click();
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    proxying.fetchStopped = {
      state: PROXY_FETCH.state,
      line: progressLine(),
      stopVisible: visible(stopButton()),
      testedKept: PROXY_FETCH.tested === testedBeforeStop,
      workingKept: PROXY_FETCH.working === workingBeforeStop,
      // The offer list is untouched by stopping: the addresses that passed are
      // still there to be used.
      offered: candidatePanel()?.querySelectorAll(".proxy-candidate[data-proxy]")
        .length,
    };

    /* Re-attach. Leaving the view and coming back runs `loadProxying()` again
       -- byte for byte the path a browser reload takes -- so a sweep that is
       still going has to be picked up from the server rather than forgotten.
       The job is put back into `running` first, because that is the state a
       reload mid-sweep actually finds. */
    PROXY_FETCH.state = "running";
    PROXY_FETCH.stopping = false;
    PROXY_FETCH.total = 834;
    /* And wound back to the start of the sweep, which is what makes this
       block deterministic rather than nearly deterministic. The fake server
       flips the job to "done" the moment `tested` reaches `total`, and it
       advances 200 per poll -- so with the counter left where the stop above
       put it, one or two polls inside the 1.8 seconds below could finish the
       run, take the Stop button away, and fail an assertion about re-attaching
       for a reason that has nothing to do with re-attaching. From zero it
       takes five polls, which is far outside the window. */
    PROXY_FETCH.tested = 0;
    const navTo = (id) => {
      const link = doc.querySelector(`.nav-link[data-view="${id}"]`);
      if (link) link.click();
    };
    // Put the view back afterwards: every block after this one reads a page
    // that was left where it found it.
    const wasActive =
      doc.querySelector(".admin-view.active")?.dataset.view || "get_started";
    navTo("models");
    await new Promise((resolve) => setTimeout(resolve, 60));
    navTo("proxying");
    await new Promise((resolve) => setTimeout(resolve, 120));
    const reattachedLine = progressLine();
    await new Promise((resolve) => setTimeout(resolve, 1700));
    proxying.fetchReattached = {
      visible: visible(progressBox()),
      line: reattachedLine,
      stopVisible: visible(stopButton()),
      // And the timer came back with it: the line moves again without another
      // press.
      stillPolling: progressLine() !== reattachedLine,
    };

    // Let it finish so the rest of the harness is not racing a poll.
    PROXY_FETCH.state = "done";
    PROXY_FETCH.tested = PROXY_FETCH.total;
    await new Promise((resolve) => setTimeout(resolve, 1700));
    proxying.fetchFinished = { line: progressLine(), state: PROXY_FETCH.state };
    navTo(wasActive);
    await new Promise((resolve) => setTimeout(resolve, 60));
  }

  /* "Add all working": one press to use what the fetch found. It is the bulk
     add with the working addresses in it -- the same route, the same repaint,
     the same undo -- which is what 6.24.0 is about. */
  {
    const bar = () => doc.querySelector("#proxyingCandidates .proxy-candidate-bar");
    const allButton = () => bar()?.querySelector(".proxy-candidate-all");
    proxying.addAllWorking = {
      visible: Boolean(allButton()) && !allButton().hidden,
      label: (allButton()?.textContent || "").replace(/\s+/g, " ").trim(),
      disabled: Boolean((allButton() || {}).disabled),
    };
  }

  /* What MCC itself measured, on the row. Every other field on a candidate is
     a claim some list published; this one is the reason the row is there. */
  {
    const measured = Array.from(
      doc.querySelectorAll("#proxyingCandidates .proxy-candidate-measured"),
    ).map((node) => ({
      text: (node.textContent || "").trim(),
      className: node.className,
    }));
    proxying.candidateMeasured = measured;
  }

  /* 7.53.0: a fetch confirms before it calls an address dead, and slow is not
     dead. Each status shape the server now sends is handed to the page through
     its own status read -- `readProxyFetchStatus()`, the poll's path -- with
     only that one route answered differently, and the sentence is then read
     off the page's own `proxyFetchSentence()`. `proxyState` is a lexical
     binding of the evaluated script and not reachable from here, which is why
     the state goes in by the route rather than by assignment. The real route
     is read once more at the end, so the blocks below find the page as the
     sweep above left it. Running shapes go first: the page announces a
     running-to-finished change, and ending on finished-to-finished keeps the
     live region as the sweep above left it too. */
  {
    const statusRoute = "/admin/api/proxy-chains/ingest/status";
    const realFetch = window.fetch;
    const sentence = async (fetch) => {
      window.fetch = async (url, options) => {
        if (String(url).split("?")[0] !== statusRoute) return realFetch(url, options);
        const body = { ...proxyFetchStatePayload(false), fetch };
        return {
          ok: true,
          status: 200,
          json: async () => JSON.parse(JSON.stringify(body)),
          text: async () => "",
        };
      };
      try {
        await window.eval("readProxyFetchStatus")();
      } finally {
        window.fetch = realFetch;
      }
      return String(window.eval("proxyFetchSentence()")).replace(/\s+/g, " ").trim();
    };
    const base = {
      job: "fetch_confirm",
      provider: "nvidia_nim",
      provider_name: "NVIDIA NIM",
      feeds_total: 2,
      feeds_read: 2,
      feeds: [],
    };
    const confirmShapes = {
      done: {
        ...base,
        state: "done",
        tested: 1000,
        total: 1000,
        working: 328,
        slow: 190,
        flaky: 12,
        dead: 607,
        confirmed_dead: 540,
        refused: 65,
        confirm_attempts: 3,
      },
      // No flaky passes and no dial refusals: neither part is printed.
      doneQuiet: {
        ...base,
        state: "done",
        tested: 10,
        total: 10,
        working: 5,
        slow: 1,
        flaky: 0,
        dead: 5,
        confirmed_dead: 5,
        refused: 0,
        confirm_attempts: 3,
      },
      // A status written by an older server: no confirm stage, old words.
      legacy: {
        ...base,
        state: "done",
        tested: 20,
        total: 20,
        working: 4,
        dead: 15,
        refused: 1,
      },
      running: {
        ...base,
        state: "running",
        tested: 1000,
        total: 1000,
        working: 300,
        slow: 150,
        flaky: 0,
        dead: 20,
        confirmed_dead: 0,
        refused: 60,
        persisted: 300,
        confirming: 612,
        confirm_attempt: 2,
        confirm_attempts: 3,
      },
      paused: {
        ...base,
        state: "running",
        tested: 400,
        total: 1000,
        working: 90,
        slow: 10,
        flaky: 0,
        dead: 0,
        confirmed_dead: 0,
        refused: 3,
        persisted: 90,
        confirming: 0,
        confirm_attempts: 3,
        paused: true,
        pause_detail: "your own connection to opencode.ai is failing -- paused",
      },
    };
    proxying.fetchConfirm = {};
    for (const key of ["running", "paused", "done", "doneQuiet", "legacy"]) {
      proxying.fetchConfirm[key] = await sentence(confirmShapes[key]);
    }
    // Back to what the fake server holds: the sweep above, finished.
    await window.eval("readProxyFetchStatus")();

    // The candidate row, built by the page's own builder.
    const chipOf = (candidate) => {
      const row = window.eval("proxyCandidateRow")(candidate);
      const chip = row.querySelector(".proxy-state-chip");
      return chip
        ? { text: chip.textContent.trim(), className: chip.className, title: chip.title }
        : null;
    };
    const candidate = (proxy, extra) => ({
      proxy,
      label: proxy.replace(/^http:\/\//, ""),
      scheme: "http",
      working: true,
      sources: [{ name: "feed-a" }],
      checked_for_name: "NVIDIA NIM",
      ...extra,
    });
    proxying.candidateStateChips = {
      working: chipOf(candidate("http://10.0.0.1:8080", { state: "working" })),
      slow: chipOf(
        candidate("http://10.0.0.2:8080", {
          state: "slow",
          last_check: {
            ok: true,
            depth: "tls",
            connect_ms: 1200,
            tunnel_ms: 900,
            tls_ms: 1400,
            state: "slow",
          },
        }),
      ),
      flaky: chipOf(
        candidate("http://10.0.0.3:8080", {
          state: "flaky",
          last_check: { ok: true, depth: "tls", tries: 4, state: "flaky" },
        }),
      ),
      none: chipOf(candidate("http://10.0.0.4:8080", { state: "" })),
      absent: chipOf(candidate("http://10.0.0.5:8080", {})),
    };

    // The chain entry's health word, from the page's own function.
    const health = (entry) => window.eval("proxyEntryHealth")(entry);
    const at = "2026-09-25T14:05:00Z";
    const stamp = new Date(Date.parse(at));
    const unhealthy = {
      state: "unreachable",
      cooldown_remaining: 3540,
      due_for_recheck: false,
      reason: "no answer",
    };
    proxying.unhealthyRound = {
      expectedClock: `${String(stamp.getHours()).padStart(2, "0")}:${String(
        stamp.getMinutes(),
      ).padStart(2, "0")}`,
      withTries: health({
        health: unhealthy,
        last_check: { ok: false, tls: "unknown", tries: 3, at },
      }).text,
      dueWithTries: health({
        health: { ...unhealthy, due_for_recheck: true, cooldown_remaining: 0 },
        last_check: { ok: false, tls: "unknown", tries: 3, at },
      }).text,
      withoutTries: health({
        health: unhealthy,
        last_check: { ok: false, tls: "unknown", at },
      }).text,
      intercepted: health({
        health: unhealthy,
        last_check: { ok: false, tls: "intercepted", tries: 3, at },
      }).text,
    };
  }

  /* The Add form, which is the whole of what a FRESH install sees: MCC ships
     no lists, so without this block the release's main surface would be
     untested by construction -- the same hole the missing `feeds` array was.
     Detection proposes and the operator decides, so both halves are driven:
     press Detect and read where the picker moved, then move it back. */
  {
    const nameInput = feedPanel?.querySelectorAll(".proxy-feed-input")[0];
    const urlInput = feedPanel?.querySelectorAll(".proxy-feed-input")[1];
    const picker = () => feedPanel?.querySelector(".proxy-feed-select");
    const detectNote = () =>
      (feedPanel?.querySelector(".proxy-feed-detection")?.textContent || "")
        .replace(/\s+/g, " ")
        .trim();

    proxying.feedAddForm = {
      hasName: Boolean(nameInput),
      hasUrl: Boolean(urlInput),
      // The picker is ALWAYS rendered, before any detection has run. That is
      // the binding decision: detection never decides silently.
      pickerOptions: Array.from(picker()?.options || []).map(
        (option) => option.value,
      ),
      pickerValue: (picker() || {}).value || "",
      detectDisabled: Boolean((buttonNamed("Detect format") || {}).disabled),
      addDisabled: Boolean((buttonNamed("Add to list") || {}).disabled),
      note: detectNote(),
    };

    if (nameInput && urlInput) {
      nameInput.value = "A list I found";
      nameInput.dispatchEvent(new window.Event("input", { bubbles: true }));
      urlInput.value = "https://lists.example.com/fresh.json";
      urlInput.dispatchEvent(new window.Event("input", { bubbles: true }));
      await new Promise((resolve) => setTimeout(resolve, 40));

      const detect = buttonNamed("Detect format");
      if (detect) detect.click();
      await new Promise((resolve) => setTimeout(resolve, 160));
      proxying.feedDetect = {
        request:
          fetchBodies
            .filter(
              (entry) =>
                entry.path === "/admin/api/proxy-chains/feeds/detect",
            )
            .pop() || null,
        pickerValue: (picker() || {}).value || "",
        note: detectNote(),
        // Still exactly one picker, still offering every reader: a detection
        // that "succeeded" must not collapse the choice.
        pickerOptions: Array.from(picker()?.options || []).map(
          (option) => option.value,
        ),
      };

      // The override. The operator moves the picker off the proposal, and
      // THAT is what must end up in the saved row.
      const chooser = picker();
      if (chooser) {
        chooser.value = "monosans";
        chooser.dispatchEvent(new window.Event("change", { bubbles: true }));
        await new Promise((resolve) => setTimeout(resolve, 40));
      }
      proxying.feedOverride = {
        pickerValue: (picker() || {}).value || "",
        note: detectNote(),
      };

      const add = buttonNamed("Add to list");
      if (add) add.click();
      await new Promise((resolve) => setTimeout(resolve, 60));
      proxying.feedAfterAdd = {
        rows: Array.from(
          feedPanel?.querySelectorAll(".proxy-feed-name") || [],
        ).map((node) => node.textContent.trim()),
        // Added switched OFF: adding a list and reading it are separate acts.
        ticked: Array.from(
          feedPanel?.querySelectorAll(".proxy-feed input[type=checkbox]") || [],
        ).map((box) => box.checked),
        saveDisabled: Boolean((saveButton() || {}).disabled),
        // The form is cleared, so a second add cannot silently repeat the
        // first.
        urlValue:
          (feedPanel?.querySelectorAll(".proxy-feed-input")[1] || {}).value || "",
      };

      const saveNow = saveButton();
      if (saveNow) saveNow.click();
      await new Promise((resolve) => setTimeout(resolve, 140));
      proxying.feedSaveAfterAdd =
        fetchBodies
          .filter((entry) => entry.path === "/admin/api/proxy-chains/feeds")
          .pop() || null;
    }
  }

  /* Removing a row. The addresses that row already offered must survive it:
     they are independent facts with their own test results, and often the
     reason the list was added at all. */
  {
    const before = Array.from(
      feedPanel?.querySelectorAll(".proxy-feed-name") || [],
    ).map((node) => node.textContent.trim());
    const remove = feedPanel?.querySelector(".proxy-feed-remove");
    if (remove) remove.click();
    await new Promise((resolve) => setTimeout(resolve, 60));
    proxying.feedRemoval = {
      before,
      after: Array.from(
        doc.querySelectorAll("#proxyingFeeds .proxy-feed-name"),
      ).map((node) => node.textContent.trim()),
      candidatesStillShown: doc.querySelectorAll(
        "#proxyingCandidates .proxy-candidate",
      ).length,
      announcement: (doc.querySelector("#proxyingStatus")?.textContent || "")
        .replace(/\s+/g, " ")
        .trim(),
    };
  }

}

/* The candidate list, driven the way an operator with 1,572 addresses drives
   it: filter, select all of what is left, choose ONE destination, press once.

   Everything here is a gesture a person makes, not a function call. The point
   of the block is that a selection feature with no fixture rows is untested by
   construction -- which is exactly the hole the missing `feeds` array left, and
   why `candidates: []` was the first thing fixed. */
{
  // On the page, the way an operator is: Escape means "drop this selection"
  // only while the Proxying view is the one being looked at.
  const proxyLink = navLinks.find((link) => link.dataset.view === "proxying");
  if (proxyLink) {
    proxyLink.click();
    await new Promise((resolve) => setTimeout(resolve, 120));
  }
  const candidatePanel = () => doc.querySelector("#proxyingCandidates");
  const candidateRows = () =>
    Array.from(candidatePanel().querySelectorAll(".proxy-candidate[data-proxy]"));
  const candidateLabels = () =>
    candidateRows().map((row) =>
      row.querySelector(".proxy-candidate-label").textContent.trim(),
    );
  const candidateBox = (row) => row.querySelector("input.proxy-candidate-select");
  const barButton = (text) =>
    Array.from(candidatePanel().querySelectorAll(".proxy-candidate-bar button")).find(
      (node) => (node.textContent || "").startsWith(text),
    ) || null;
  const control = (labelText) =>
    Array.from(candidatePanel().querySelectorAll(".proxy-candidate-control")).find(
      (node) => (node.textContent || "").includes(labelText),
    );
  const statusText = () =>
    (doc.querySelector("#proxyingStatus")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim();
  const proxySelectedProxies = () =>
    candidateRows()
      .filter((row) => candidateBox(row).checked)
      .map((row) => row.dataset.proxy);

  proxying.candidates = {
    rows: candidateRows().length,
    // Sorted by feeds agreeing out of the box: the one field on a row that is
    // evidence rather than a claim copied from one publisher.
    order: candidateLabels(),
    selectAll: Boolean(candidatePanel().querySelector(".proxy-candidate-select-all")),
    // One destination for the whole selection, and no picker on any row.
    perRowPickers: candidatePanel().querySelectorAll(
      ".proxy-candidate[data-proxy] select",
    ).length,
    destinations: Array.from(
      candidatePanel().querySelectorAll(".proxy-candidate-bar select option"),
    ).map((option) => option.textContent),
    note: (candidatePanel().querySelector(".proxy-candidate-note")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
    countLine: (
      candidatePanel().querySelector(".proxy-candidate-count")?.textContent || ""
    ).trim(),
    capacity: (
      candidatePanel().querySelector(".proxy-candidate-capacity")?.textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim(),
  };

  // Sort by latency, then filter by scheme: the list under the controls
  // repaints and the controls themselves are left alone.
  const sortSelect = control("Sort by").querySelector("select");
  sortSelect.value = "latency";
  sortSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  proxying.candidates.orderByLatency = candidateLabels();

  const schemeSelect = control("Scheme").querySelector("select");
  schemeSelect.value = "socks5h";
  schemeSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  proxying.candidates.socksOnly = candidateLabels();

  // Select all, while a filter is on: it means every address the filter
  // matches, which is what the operator is looking at.
  const selectAllBox = () =>
    candidatePanel().querySelector("input.proxy-candidate-select-all");
  selectAllBox().checked = true;
  selectAllBox().dispatchEvent(new window.Event("change", { bubbles: true }));
  proxying.candidates.selectedWhileFiltered = (
    candidatePanel().querySelector(".proxy-candidate-count")?.textContent || ""
  ).trim();

  schemeSelect.value = "";
  schemeSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  // Dropping the filter does not drop the selection made under it.
  proxying.candidates.selectedAfterFilterCleared = (
    candidatePanel().querySelector(".proxy-candidate-count")?.textContent || ""
  ).trim();

  // Escape drops it, with no modal open.
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
  );
  proxying.candidates.afterEscape = (
    candidatePanel().querySelector(".proxy-candidate-count")?.textContent || ""
  ).trim();

  /* Shift+click a range, pointer-style. The box is never ticked by hand first:
     dispatching `click` on a checkbox runs its activation behaviour, which
     toggles `checked` BEFORE the listeners see it, so a hand-set tick arrives
     at the handler inverted. That cost a confused half hour. */
  const rowsNow = candidateRows();
  candidateBox(rowsNow[0]).dispatchEvent(
    new window.MouseEvent("click", { bubbles: true }),
  );
  candidateBox(rowsNow[2]).dispatchEvent(
    new window.MouseEvent("click", { bubbles: true, shiftKey: true }),
  );
  proxying.candidates.afterShiftClick = candidateRows()
    .filter((row) => candidateBox(row).checked)
    .map((row) => row.dataset.proxy);

  // And the same range with the keyboard, which WCAG 2.2 requires rather than
  // suggests: Escape first, then Shift+ArrowDown from the first row.
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
  );
  const first = candidateBox(candidateRows()[0]);
  first.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  first.dispatchEvent(
    new window.KeyboardEvent("keydown", {
      key: "ArrowDown",
      shiftKey: true,
      bubbles: true,
    }),
  );
  proxying.candidates.afterShiftArrow = candidateRows()
    .filter((row) => candidateBox(row).checked)
    .map((row) => row.dataset.proxy);

  // Now the write. Select the three that produce the three outcomes -- one
  // answers, one breaks certificate validation, one does not answer -- and
  // press once.
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
  );
  ["px_cand0001", "px_cand0003", "px_cand0004"].forEach((proxyId) => {
    const row = candidateRows().find((node) => node.dataset.proxy === proxyId);
    candidateBox(row).dispatchEvent(
      new window.MouseEvent("click", { bubbles: true }),
    );
  });
  proxying.candidates.addLabel = (barButton("Test and add") || {}).textContent || "";
  const urlsBeforeAdd = fetchUrls.length;
  barButton("Test and add").click();
  await new Promise((resolve) => setTimeout(resolve, 250));

  proxying.candidates.addCalls = fetchUrls
    .slice(urlsBeforeAdd)
    .map((url) => String(url).split("?")[0])
    .filter((path) => path.startsWith("/admin/api/proxy-chains"));
  proxying.candidates.addBody =
    fetchBodies
      .filter((entry) => entry.path === "/admin/api/proxy-chains/candidates/bulk")
      .pop() || null;
  proxying.candidates.summary = statusText();
  proxying.candidates.outcomes = candidateRows().map((row) => ({
    proxy: row.dataset.proxy,
    outcome: (row.querySelector(".proxy-candidate-outcome")?.textContent || "").trim(),
    // The standing verdict beside it. A row the checker has just refused
    // carries the badge rather than two near-identical phrases.
    badge: (
      row.querySelector(".proxy-entry-state-intercepted")?.textContent || ""
    ).trim(),
    refused: row.classList.contains("proxy-candidate-refused"),
  }));
  proxying.candidates.chainAfterAdd = proxyEntryLabels(proxyCardFor("nvidia_nim"));
  proxying.candidates.rowsAfterAdd = candidateRows().length;

  // The panel's Undo, which is the one on the page: a status region that stays
  // put, not a toast that vanished before the summary could be read.
  const undo = Array.from(
    doc.querySelectorAll("#proxyingStatus button"),
  ).find((node) => (node.textContent || "").startsWith("Undo"));
  proxying.candidates.undoOffered = Boolean(undo);
  if (undo) {
    undo.click();
    await new Promise((resolve) => setTimeout(resolve, 200));
    proxying.candidates.rowsAfterUndo = candidateRows().length;
    proxying.candidates.chainAfterUndo = proxyEntryLabels(proxyCardFor("nvidia_nim"));
    proxying.candidates.undoSentence = statusText();
  }

  /* What the selection holds after a bulk add is exactly what did NOT land:
     the addresses that went into the chain left the offer list, and left the
     selection with it. Read it here, then drop it, so the discard below is
     unambiguously about the one address it ticks. */
  proxying.candidates.selectionAfterAdd = proxySelectedProxies();
  proxying.candidates.stored = window.localStorage.getItem(
    "mcc.proxying.candidates.v1",
  );
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
  );

  // Discard: the other half of "same for remove", and it touches no chain.
  const doomed = candidateRows().find(
    (row) => row.dataset.proxy === "px_cand0002",
  );
  candidateBox(doomed).dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  barButton("Discard").click();
  await new Promise((resolve) => setTimeout(resolve, 200));
  proxying.candidates.afterDiscard = {
    rows: candidateRows().length,
    labels: candidateLabels(),
    sentence: statusText(),
    chain: proxyEntryLabels(proxyCardFor("nvidia_nim")).length,
  };
}

/* 7.35.1: the refused addresses, and the sentence an emptied offer list gets.

   Both are about the same failure -- a panel reporting a number with nothing
   behind it, or reporting the wrong reason for an empty list -- so they are
   driven together, as gestures, on the page the operator is looking at. */
{
  const panel = () => doc.querySelector("#proxyingCandidates");
  const toggle = () => panel().querySelector(".proxy-refused-toggle");
  const rows = () => Array.from(panel().querySelectorAll(".proxy-refused-row"));
  const read = () => ({
    label: (panel().querySelector(".proxy-refused-label")?.textContent || "").trim(),
    labels: rows().map((row) =>
      (row.querySelector(".proxy-refused-label")?.textContent || "").trim(),
    ),
    reasons: rows().map((row) =>
      (row.querySelector(".proxy-refused-reason")?.textContent || "").trim(),
    ),
    whens: rows().map((row) =>
      (row.querySelector(".proxy-refused-when")?.textContent || "").trim(),
    ),
    // The read-only claim, measured rather than asserted in prose: anything
    // that could be pressed or ticked inside these rows would be a way into a
    // chain for an address the server refuses.
    controls: panel().querySelectorAll(
      ".proxy-refused button, .proxy-refused input, .proxy-refused select, .proxy-refused a",
    ).length,
  });

  proxying.refusedList = {
    collapsed: {
      toggle: (toggle()?.textContent || "").trim(),
      expanded: toggle()?.getAttribute("aria-expanded"),
      rows: rows().length,
    },
  };
  toggle().click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  proxying.refusedList.expanded = {
    toggle: (panel().querySelector(".proxy-refused-toggle")?.textContent || "").trim(),
    ariaExpanded: panel()
      .querySelector(".proxy-refused-toggle")
      .getAttribute("aria-expanded"),
    note: (panel().querySelector(".proxy-refused-note")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
    ...read(),
  };
  // And it folds away again, remembering the choice with the other filters.
  panel().querySelector(".proxy-refused-toggle").click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  proxying.refusedList.reCollapsed = { rows: rows().length };
  panel().querySelector(".proxy-refused-toggle").click();
  await new Promise((resolve) => setTimeout(resolve, 60));

  /* The empty-offer sentence. Three states that used to share one sentence:
     nothing passed; everything that passed is in a chain; everything that
     passed was discarded. */
  const emptySentence = () =>
    (panel().querySelector("p.field-description")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim();
  /* The page is reloaded through its own load path rather than by reaching
     into its state: the server is what decides all three of these, and a test
     that set the page's variables directly would not prove the payload carries
     what the sentence needs. */
  const state = ROUTES["/admin/api/proxy-chains"];
  const savedCandidates = state.candidates;
  const savedWorking = PROXY_FETCH.working;
  const savedState = PROXY_FETCH.state;
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await new Promise((resolve) => setTimeout(resolve, 80));
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await new Promise((resolve) => setTimeout(resolve, 160));
  };

  state.candidates = [];
  state.chained_passing = 1;
  PROXY_FETCH.state = "done";
  PROXY_FETCH.working = 5;
  await reload();
  proxying.emptyOffer = {
    allInAChain: emptySentence(),
    // The progress line above it must not still be claiming things about rows
    // that are not there.
    progressLine: (panel().querySelector(".proxy-fetch-line")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
  };

  state.chained_passing = 0;
  await reload();
  proxying.emptyOffer.allDiscarded = emptySentence();

  PROXY_FETCH.working = 0;
  await reload();
  proxying.emptyOffer.nonePassed = emptySentence();
  // The refused rows are reachable from the empty panel too, which is exactly
  // the state an operator reaches them in. The toggle's own memory survived
  // three reloads, so it is still open.
  proxying.emptyOffer.refusedToggle = (toggle()?.textContent || "").trim();

  state.candidates = savedCandidates;
  state.chained_passing = 1;
  PROXY_FETCH.working = savedWorking;
  PROXY_FETCH.state = savedState;
  await reload();
}

/* 7.54.0: MCC's own speed measurements on the candidate list and the chain
   card -- sort by measured setup, the max-setup filter, "Select the fastest
   N", and the feed's number labelled as the feed's. Driven through the page's
   own load path and controls, then put back exactly as it was. */
{
  const state = ROUTES["/admin/api/proxy-chains"];
  const savedCandidates = state.candidates;
  const panel = () => doc.querySelector("#proxyingCandidates");
  const rows = () =>
    Array.from(panel().querySelectorAll(".proxy-candidate[data-proxy]"));
  const labels = () =>
    rows().map((row) => row.querySelector(".proxy-candidate-label").textContent.trim());
  const control = (text) =>
    Array.from(panel().querySelectorAll(".proxy-candidate-control")).find((node) =>
      (node.textContent || "").includes(text),
    );
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await new Promise((resolve) => setTimeout(resolve, 80));
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await new Promise((resolve) => setTimeout(resolve, 160));
  };
  const speed = (setup, ok, samples, rank, stateWord) => ({
    setup_ms: setup,
    success_rate: (ok + 1) / (samples + 2),
    successes: ok,
    samples,
    live_samples: 0,
    ttft_factor: 1.0,
    expected_ms: rank,
    rank_key: rank,
    state: stateWord,
  });
  const row = (id, label, feedLatency, measured) => ({
    proxy: id,
    label,
    scheme: "http",
    source_count: 1,
    sources: [{ id: "f", name: "Feed" }],
    country: "",
    anonymity: "",
    https_ok: true,
    latency_ms: feedLatency,
    feed_latency_ms: feedLatency,
    uptime_pct: null,
    last_check: { at: "2026-09-25T12:00:00Z", ok: true, tls: "strict", depth: "tls" },
    refused: false,
    working: true,
    state: "working",
    checked_for: "nvidia_nim",
    checked_for_name: "NVIDIA NIM",
    untested: false,
    speed: measured,
  });
  // The feed's order (fastest claim first) is the opposite of MCC's.
  state.candidates = [
    row("px_spd1", "192.0.2.1:8080", 50, speed(4200, 3, 3, 4200 + 3000, "slow")),
    row("px_spd2", "192.0.2.2:8080", 90, speed(800, 4, 4, 800 + 1600, "working")),
    row("px_spd3", "192.0.2.3:8080", 120, speed(300, 1, 4, 300 + 20000, "flaky")),
    row("px_spd4", "192.0.2.4:8080", 150, speed(1500, 5, 5, 1500 + 1400, "working")),
    row("px_spd5", "192.0.2.5:8080", 10, speed(null, 0, 0, null, "untested")),
  ];
  // A chain entry with a speed readout, on the card the page already draws.
  const nim = (state.providers || []).find((item) => item.provider_id === "nvidia_nim");
  const entry = nim && nim.chain && (nim.chain.entries || []).find((item) => !item.direct);
  const savedSpeed = entry ? entry.speed : undefined;
  if (entry) {
    entry.speed = {
      ...speed(1200, 4, 5, 1800, "working"),
      live_samples: 7,
      ttft_factor: 1.4,
    };
  }
  await reload();

  const sortSelect = control("Sort by").querySelector("select");
  const options = Array.from(sortSelect.options).map((option) => ({
    value: option.value,
    text: option.textContent,
  }));
  const choose = (value) => {
    sortSelect.value = value;
    sortSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  };
  const speedSort = {
    options,
    speedCells: rows().map((node) =>
      (node.querySelector(".proxy-candidate-speed")?.textContent || "").trim(),
    ),
  };
  choose("setup");
  speedSort.bySetup = labels();
  choose("rate");
  speedSort.byRate = labels();
  choose("rank");
  speedSort.byRank = labels();
  choose("latency");
  speedSort.byFeed = labels();
  speedSort.feedLabel = options.find((option) => option.value === "latency")?.text || "";

  choose("setup");
  const maxBox = panel().querySelector("input.proxy-candidate-max-setup");
  maxBox.value = "1600";
  maxBox.dispatchEvent(new window.Event("input", { bubbles: true }));
  speedSort.maxSetup1600 = labels();
  const hideFlaky = panel().querySelector("input.proxy-candidate-hide-flaky");
  hideFlaky.checked = true;
  hideFlaky.dispatchEvent(new window.Event("change", { bubbles: true }));
  speedSort.maxSetupNoFlaky = labels();
  hideFlaky.checked = false;
  hideFlaky.dispatchEvent(new window.Event("change", { bubbles: true }));
  maxBox.value = "";
  maxBox.dispatchEvent(new window.Event("input", { bubbles: true }));
  speedSort.maxSetupCleared = labels().length;
  const hideSlow = panel().querySelector("input.proxy-candidate-hide-slow");
  hideSlow.checked = true;
  hideSlow.dispatchEvent(new window.Event("change", { bubbles: true }));
  speedSort.hideSlow = labels();
  hideSlow.checked = false;
  hideSlow.dispatchEvent(new window.Event("change", { bubbles: true }));

  const urlsBefore = fetchUrls.length;
  const nBox = panel().querySelector("input.proxy-candidate-fastest-n");
  nBox.value = "2";
  nBox.dispatchEvent(new window.Event("input", { bubbles: true }));
  panel().querySelector(".proxy-candidate-fastest-button").click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  speedSort.fastest = {
    selected: rows()
      .filter((node) => node.querySelector("input.proxy-candidate-select").checked)
      .map((node) => node.dataset.proxy)
      .sort(),
    count: (panel().querySelector(".proxy-candidate-count")?.textContent || "").trim(),
    // Selecting is not adding: nothing may have been sent anywhere.
    writes: fetchUrls
      .slice(urlsBefore)
      .map((url) => String(url).split("?")[0])
      .filter((path) => path.startsWith("/admin/api/proxy-chains/")),
    announcement: (doc.querySelector("#proxyingStatus")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
  };

  const card = proxyCardFor("nvidia_nim");
  const cell = card ? card.querySelector(".proxy-entry-speed") : null;
  speedSort.entry = cell
    ? {
        text: cell.textContent.replace(/\s+/g, " ").trim(),
        title: cell.title,
        chip: cell.querySelector(".proxy-state-chip")?.className || "",
      }
    : null;
  proxying.speedSort = speedSort;

  // Put everything back: the selection, the controls, the fixture.
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  nBox.value = "10";
  nBox.dispatchEvent(new window.Event("input", { bubbles: true }));
  choose("sources");
  state.candidates = savedCandidates;
  if (entry) {
    if (savedSpeed === undefined) delete entry.speed;
    else entry.speed = savedSpeed;
  }
  await reload();
}

/* 7.56.0: "Keep the fastest healthy proxy first" on the chain card. The
   fixture's NVIDIA chain carries no `order_by_speed` key -- a chain stored
   before the switch existed -- so it must read OFF; the click is one write of
   the flag and moves nothing; "Sort by speed now" and "Pause all but the
   fastest N" write only when pressed. The fixture is put back afterwards. */
{
  const state = ROUTES["/admin/api/proxy-chains"];
  const nim = state.providers.find((item) => item.provider_id === "nvidia_nim");
  const savedChain = JSON.parse(JSON.stringify(nim.chain));
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await new Promise((resolve) => setTimeout(resolve, 80));
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await new Promise((resolve) => setTimeout(resolve, 160));
  };
  const renderFrom = fetchBodies.length;
  await reload();
  const card = () => proxyCardFor("nvidia_nim");
  const orderWrites = (since) =>
    fetchBodies
      .slice(since)
      .filter((entry) =>
        [
          "/admin/api/proxy-chains",
          "/admin/api/proxy-chains/order",
          "/admin/api/proxy-chains/sort",
          "/admin/api/proxy-chains/pause-fastest",
        ].includes(entry.path),
      )
      .map((entry) => ({ path: entry.path, method: entry.method, body: entry.body }));
  const status = () =>
    (doc.querySelector("#proxyingStatus")?.textContent || "").replace(/\s+/g, " ").trim();
  const noteText = () => (card().querySelector(".proxy-order-note")?.textContent || "").trim();
  const order = {};

  const input = card().querySelector("input.proxy-order-input");
  order.existing = {
    present: Boolean(input),
    hasKey: Object.prototype.hasOwnProperty.call(nim.chain, "order_by_speed"),
    checked: input ? input.checked : null,
    disabled: input ? input.disabled : null,
    label: (card().querySelector(".proxy-order-switch")?.textContent || "").trim(),
    note: noteText(),
    labelsBefore: proxyEntryLabels(card()),
  };
  // Rendering, and pressing nothing, wrote nothing.
  order.writesOnRender = orderWrites(renderFrom);

  let since = fetchBodies.length;
  input.checked = true;
  input.dispatchEvent(new window.Event("change", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 60));
  order.switchedOn = {
    writes: orderWrites(since),
    checked: card().querySelector("input.proxy-order-input")?.checked,
    labelsAfter: proxyEntryLabels(card()),
    announcement: status(),
    note: noteText(),
  };

  since = fetchBodies.length;
  const sortNow = card().querySelector("button.proxy-order-sort-now");
  order.sortNow = { present: Boolean(sortNow), text: sortNow ? sortNow.textContent : "" };
  sortNow.click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  order.sortNow.writes = orderWrites(since);
  order.sortNow.labelsAfter = proxyEntryLabels(card());
  order.sortNow.announcement = status();

  since = fetchBodies.length;
  const keep = card().querySelector("input.proxy-order-keep-n");
  const pause = card().querySelector("button.proxy-order-pause-n");
  order.pause = { defaultText: pause ? pause.textContent : "", defaultKeep: keep ? keep.value : "" };
  keep.value = "1";
  keep.dispatchEvent(new window.Event("input", { bubbles: true }));
  order.pause.text = card().querySelector("button.proxy-order-pause-n").textContent;
  // Typing a number is not pressing the button.
  order.pause.writesBeforeClick = orderWrites(since);
  card().querySelector("button.proxy-order-pause-n").click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  order.pause.writes = orderWrites(since);
  order.pause.pausedRows = Array.from(card().querySelectorAll(".proxy-entry"))
    .filter((row) => row.classList.contains("proxy-entry-paused"))
    .map((row) => row.querySelector(".proxy-entry-label").textContent.trim());
  order.pause.resumeButtons = Array.from(card().querySelectorAll(".proxy-entry button"))
    .filter((button) => button.textContent === "Resume").length;
  order.pause.announcement = status();

  // round_robin: the switch is there, off and disabled, and says why.
  const policy = card().querySelector("select.proxy-policy");
  policy.value = "round_robin";
  policy.dispatchEvent(new window.Event("change", { bubbles: true }));
  const rr = card().querySelector("input.proxy-order-input");
  order.roundRobin = {
    checked: rr ? rr.checked : null,
    disabled: rr ? rr.disabled : null,
    note: noteText(),
  };
  proxying.speedOrder = order;

  nim.chain = savedChain;
  await reload();
}

/* 7.81.0: "Keep trying exits until one answers". The fixture's NVIDIA chain
   carries no `until_served` key -- a chain stored before the box existed -- so
   since 7.81.1 it reads ticked and offers Forget; switched off (`false`) it
   reads unticked and offers none. Ticked, with one remembered exit, the entry
   says so in its own cell and Forget posts the provider only. The fixture is
   put back afterwards. */
{
  const state = ROUTES["/admin/api/proxy-chains"];
  const nim = state.providers.find((item) => item.provider_id === "nvidia_nim");
  const savedChain = JSON.parse(JSON.stringify(nim.chain));
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await new Promise((resolve) => setTimeout(resolve, 80));
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await new Promise((resolve) => setTimeout(resolve, 160));
  };
  const card = () => proxyCardFor("nvidia_nim");
  const box = () => card().querySelector("input.proxy-until-served-input");
  const forgetButton = () => card().querySelector("button.proxy-forget-memory");
  const chips = () =>
    Array.from(card().querySelectorAll(".proxy-entry")).map((row) => {
      const chip = row.querySelector(".proxy-entry-memory");
      return chip ? { text: chip.textContent, title: chip.title } : null;
    });
  const served = {};
  await reload();
  served.existing = {
    hasKey: Object.prototype.hasOwnProperty.call(nim.chain, "until_served"),
    present: Boolean(box()),
    checked: box() ? box().checked : null,
    label: (card().querySelector(".proxy-until-served")?.textContent || "").trim(),
    title: card().querySelector(".proxy-until-served")?.title || "",
    forget: Boolean(forgetButton()),
    chips: chips(),
  };

  nim.chain.until_served = false;
  await reload();
  served.off = {
    checked: box() ? box().checked : null,
    title: card().querySelector(".proxy-until-served")?.title || "",
    forget: Boolean(forgetButton()),
  };

  nim.chain.until_served = true;
  const until = new Date(Date.now() + 290000).toISOString();
  nim.chain.entries[0].memory = [
    {
      rail: "chat",
      state: "spent",
      reason: "rate_limit",
      remaining_s: 290.0,
      until,
      stated_wait: 300.0,
      credential: "nvap…6789",
    },
  ];
  await reload();
  served.ticked = {
    checked: box() ? box().checked : null,
    title: card().querySelector(".proxy-until-served")?.title || "",
    forget: forgetButton() ? forgetButton().textContent : "",
    forgetTitle: forgetButton() ? forgetButton().title : "",
    chips: chips(),
    untilClock: window.clockTime(Date.parse(until) / 1000),
  };

  const since = fetchBodies.length;
  forgetButton().click();
  await new Promise((resolve) => setTimeout(resolve, 80));
  served.forgot = {
    writes: fetchBodies
      .slice(since)
      .filter((entry) => entry.path.startsWith("/admin/api/proxy-chains"))
      .map((entry) => ({ path: entry.path, method: entry.method, body: entry.body })),
    chips: chips(),
    forget: forgetButton() ? forgetButton().textContent : "",
    announcement: (doc.querySelector("#proxyingStatus")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
  };

  // Unticking is part of the draft and goes out with Save, always named.
  box().checked = false;
  box().dispatchEvent(new window.Event("change", { bubbles: true }));
  const saveFrom = fetchBodies.length;
  proxyButton(card(), "Save").click();
  await new Promise((resolve) => setTimeout(resolve, 120));
  served.saved =
    fetchBodies
      .slice(saveFrom)
      .filter((entry) => entry.path === "/admin/api/proxy-chains")
      .pop() || null;
  proxying.untilServed = served;

  nim.chain = savedChain;
  await reload();
}

/* 7.89.0: PR-S1's told-apart label, PR-S2's exit identity (the one-click
   trace, exit groups, Keep one per exit, the Direct readout) and PR-S3's
   Sources section (a scan, an offer added through the bulk add, a login).
   Every fixture change is put back afterwards. */
{
  const state = ROUTES["/admin/api/proxy-chains"];
  const nim = state.providers.find((item) => item.provider_id === "nvidia_nim");
  const savedChain = JSON.parse(JSON.stringify(nim.chain));
  const savedChecker = JSON.parse(JSON.stringify(state.vocabulary.checker));
  const savedApply = ROUTES["/admin/api/config/apply"];
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await new Promise((resolve) => setTimeout(resolve, 80));
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await new Promise((resolve) => setTimeout(resolve, 160));
  };
  const card = () => proxyCardFor("nvidia_nim");
  const text = (node) => (node ? node.textContent.replace(/\s+/g, " ").trim() : "");
  const out = {};

  await reload();
  out.before = {
    groups: Boolean(card().querySelector(".proxy-exit-groups")),
    direct: Boolean(card().querySelector(".proxy-direct-exit")),
    identity: text(doc.querySelector("#proxyingExitIdentity")),
    identityButton: text(doc.querySelector("#proxyingExitIdentity button")),
    sourcesStatus: text(doc.querySelector(".proxy-sources-status")),
    scan: text(doc.querySelector("button.proxy-sources-scan")),
    sourceRows: doc.querySelectorAll(".proxy-source-row").length,
    sourcesHeading: text(doc.querySelector("#proxyingSourcesTitle")),
  };

  // One click turns the provider's own trace on, through the settings route.
  ROUTES["/admin/api/config/apply"] = {
    applied: true, valid: true, errors: [], warnings: [], pending_fields: [],
    restart: { required: false, automatic: false, admin_url: null, fields: [] },
  };
  let since = fetchBodies.length;
  doc.querySelector("#proxyingExitIdentity button").click();
  await new Promise((resolve) => setTimeout(resolve, 200));
  out.applied = fetchBodies
    .slice(since)
    .filter((entry) => entry.path === "/admin/api/config/apply")
    .map((entry) => entry.body);

  // The trace on: a told-apart label, exit identity on the rows, a group.
  state.vocabulary.checker.exit_ip_configured = true;
  state.vocabulary.checker.exit_ip_mode = "provider";
  const record = (ip, extra = {}) => ({
    at: new Date().toISOString(), ok: true, latency_ms: 120, tls: "strict",
    detail: "", exit_ip: ip, depth: "request", exit_via: "provider", ...extra,
  });
  const entries = nim.chain.entries;
  entries[0].label = "203.0.113.7:1080#1a2b";
  entries[0].label_disambiguated = true;
  entries[0].last_check = record("104.28.1.2", { exit_country: "NL", exit_warp: "on" });
  entries[1].last_check = record("104.28.1.2", { exit_country: "NL", exit_warp: "on" });
  entries[1].paused = false;
  nim.chain.exit_groups = [
    {
      exit_ip: "104.28.1.2", country: "NL", warp: "on", direct: false,
      entries: [
        { index: 1, proxy: entries[0].proxy, label: entries[0].label, paused: false },
        { index: 2, proxy: entries[1].proxy, label: entries[1].label, paused: false },
      ],
    },
  ];
  await reload();
  out.on = {
    identity: text(doc.querySelector("#proxyingExitIdentity")),
    checker: text(doc.querySelector("#proxyingChecker")),
    labelTitle: card().querySelector(".proxy-entry-label")?.title || "",
    readout: text(card().querySelector(".proxy-entry-check")),
    readoutTitle: card().querySelector(".proxy-entry-check")?.title || "",
    groups: text(card().querySelector(".proxy-exit-groups")),
    keep: text(card().querySelector("button.proxy-keep-one-per-exit")),
    direct: text(card().querySelector(".proxy-direct-exit")),
  };

  since = fetchBodies.length;
  card().querySelector("button.proxy-keep-one-per-exit").click();
  await new Promise((resolve) => setTimeout(resolve, 120));
  out.kept = {
    posts: fetchBodies
      .slice(since)
      .filter((entry) => entry.path.startsWith("/admin/api/proxy-chains"))
      .map((entry) => ({ path: entry.path, body: entry.body })),
    paused: Array.from(card().querySelectorAll(".proxy-entry")).map((row) =>
      row.classList.contains("proxy-entry-paused"),
    ),
    announcement: text(doc.querySelector("#proxyingStatus")),
  };

  since = fetchBodies.length;
  card().querySelector("button.proxy-direct-exit-check").click();
  await new Promise((resolve) => setTimeout(resolve, 120));
  out.direct = {
    posts: fetchBodies
      .slice(since)
      .filter((entry) => entry.path.startsWith("/admin/api/proxy-chains"))
      .map((entry) => ({ path: entry.path, body: entry.body })),
    line: text(card().querySelector(".proxy-direct-exit-line")),
  };

  // Sources: scan, add an offer to a chain, give a listener its login.
  since = fetchBodies.length;
  doc.querySelector("button.proxy-sources-scan").click();
  await new Promise((resolve) => setTimeout(resolve, 160));
  const rows = () => Array.from(doc.querySelectorAll(".proxy-source-row"));
  out.scanned = {
    posts: fetchBodies.slice(since).map((entry) => entry.path),
    status: text(doc.querySelector(".proxy-sources-status")),
    rows: rows().map((row) => ({
      port: row.dataset.port,
      name: text(row.querySelector(".proxy-source-name")),
      usually: text(row.querySelector(".proxy-source-usually")),
      state: text(row.querySelector(".proxy-source-state")),
      add: Boolean(row.querySelector("button.proxy-source-add")),
      login: Boolean(row.querySelector(".proxy-source-login")),
      sees: text(row.querySelector(".proxy-source-sees")),
    })),
    announcement: text(doc.querySelector("#proxyingStatus")),
    rescan: text(doc.querySelector("button.proxy-sources-scan")),
  };

  since = fetchBodies.length;
  const tor = rows().find((row) => row.dataset.port === "9050");
  tor.querySelector("select.proxy-source-provider").value = "nvidia_nim";
  tor.querySelector("button.proxy-source-add").click();
  await new Promise((resolve) => setTimeout(resolve, 200));
  out.added = fetchBodies
    .slice(since)
    .filter((entry) => entry.path === "/admin/api/proxy-chains/candidates/bulk")
    .map((entry) => entry.body);

  since = fetchBodies.length;
  const first = rows().find((row) => row.dataset.port === "1080");
  first.querySelector("input.proxy-source-username").value = "me-user1";
  first.querySelector("input.proxy-source-password").value = "pw-secret-9";
  first.querySelector("button.proxy-source-login-save").click();
  await new Promise((resolve) => setTimeout(resolve, 160));
  const after = rows().find((row) => row.dataset.port === "1080");
  out.login = {
    puts: fetchBodies
      .slice(since)
      .filter((entry) => entry.path === "/admin/api/proxy-sources")
      .map((entry) => ({ method: entry.method, body: entry.body })),
    state: text(after.querySelector(".proxy-source-state")),
    pageHasPassword: doc.body.innerHTML.includes("pw-secret-9"),
    passwordField: after.querySelector("input.proxy-source-password")?.value || "",
  };
  proxying.sourcesAndExits = out;

  delete state.sources;
  delete nim.direct_exit;
  nim.chain = savedChain;
  state.vocabulary.checker = savedChecker;
  ROUTES["/admin/api/config/apply"] = savedApply;
  await reload();
}

/* 7.90.0: a tor the user runs -- the form, the card with its torrc lines and
   status, New Tor identity twice (the second refused with the seconds left),
   and every port added to a chain through the one bulk add. */
{
  const state = ROUTES["/admin/api/proxy-chains"];
  const text = (node) => (node ? node.textContent.replace(/\s+/g, " ").trim() : "");
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await wait(80);
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await wait(160);
  };
  const block = () => doc.querySelector(".proxy-tor");
  const card = () => doc.querySelector(".proxy-tor-source");
  // The announcement's lead sentence (the panel also holds a Dismiss button).
  const status = () => text(doc.querySelector("#proxyingStatus p"));
  const out = {};

  await reload();
  out.empty = {
    title: text(block() && block().querySelector(".proxy-tor-title")),
    intro: text(block() && block().querySelector(".proxy-tor-intro")),
    form: Boolean(block() && block().querySelector(".proxy-tor-form")),
    cancel: Boolean(block() && block().querySelector(".proxy-tor-cancel")),
    cards: doc.querySelectorAll(".proxy-tor-source").length,
    sourceRows: doc.querySelectorAll(".proxy-source-row").length,
    localStatus: text(doc.querySelector(".proxy-sources-status")),
    oneEntry: text(doc.querySelector("#proxyingOneEntry")),
  };

  let since = fetchBodies.length;
  block().querySelector("input.proxy-tor-socks").value = "19250, abc";
  block().querySelector("input.proxy-tor-control").value = "19260";
  block().querySelector("button.proxy-tor-save").click();
  await wait(80);
  out.badForm = {
    puts: fetchBodies.slice(since).filter((entry) => entry.path === "/admin/api/proxy-sources")
      .length,
    announcement: status(),
  };

  since = fetchBodies.length;
  const form = block().querySelector(".proxy-tor-form");
  form.querySelector("input.proxy-tor-socks").value = "19250, 19251 19252";
  form.querySelector("input.proxy-tor-control").value = "19260";
  const auth = form.querySelector("select.proxy-tor-auth");
  out.passwordHiddenAtFirst = form.querySelector("input.proxy-tor-password").hidden;
  auth.value = "password";
  auth.dispatchEvent(new window.Event("change"));
  out.passwordShown = !form.querySelector("input.proxy-tor-password").hidden;
  form.querySelector("input.proxy-tor-password").value = "tor-pw-secret-1";
  form.querySelector("button.proxy-tor-save").click();
  await wait(160);
  out.saved = {
    puts: fetchBodies
      .slice(since)
      .filter((entry) => entry.path === "/admin/api/proxy-sources")
      .map((entry) => ({ method: entry.method, body: entry.body })),
    pageHasPassword: doc.body.innerHTML.includes("tor-pw-secret-1"),
    name: text(card() && card().querySelector(".proxy-tor-name")),
    login: text(card() && card().querySelector(".proxy-tor-login")),
    status: text(card() && card().querySelector(".proxy-tor-status")),
    ports: Array.from(card().querySelectorAll(".proxy-tor-port")).map((row) => ({
      port: row.dataset.port,
      name: text(row.querySelector(".proxy-tor-port-name")),
      state: text(row.querySelector(".proxy-tor-port-state")),
      add: Boolean(row.querySelector("button.proxy-tor-add")),
    })),
    addAll: text(card().querySelector("button.proxy-tor-add-all-button")),
    torrc: (card().querySelector("pre.proxy-tor-torrc") || {}).textContent || "",
    copy: text(card().querySelector("button.proxy-tor-copy")),
    sees: text(card().querySelector(".proxy-tor-sees")),
    buttons: Array.from(card().querySelectorAll(".proxy-tor-actions button")).map(text),
    newnymTitle: card().querySelector("button.proxy-tor-newnym").title,
    another: text(block().querySelector("button.proxy-tor-another")),
    form: Boolean(block().querySelector(".proxy-tor-form")),
    announcement: status(),
  };

  since = fetchBodies.length;
  card().querySelector("button.proxy-tor-check").click();
  await wait(160);
  out.checked = {
    posts: fetchBodies.slice(since).map((entry) => ({ path: entry.path, body: entry.body })),
    status: text(card().querySelector(".proxy-tor-status")),
    ports: Array.from(card().querySelectorAll(".proxy-tor-port-state")).map(text),
    announcement: status(),
  };

  since = fetchBodies.length;
  card().querySelector("button.proxy-tor-newnym").click();
  await wait(160);
  out.newnym = {
    posts: fetchBodies.slice(since).map((entry) => ({ path: entry.path, body: entry.body })),
    note: text(card().querySelector(".proxy-tor-newnym-note")),
    announcement: status(),
  };
  card().querySelector("button.proxy-tor-newnym").click();
  await wait(160);
  out.again = {
    note: text(card().querySelector(".proxy-tor-newnym-note")),
    announcement: status(),
  };

  since = fetchBodies.length;
  card().querySelector(".proxy-tor-add-all select.proxy-tor-provider").value = "nvidia_nim";
  card().querySelector("button.proxy-tor-add-all-button").click();
  await wait(200);
  out.addedAll = fetchBodies
    .slice(since)
    .filter((entry) => entry.path === "/admin/api/proxy-chains/candidates/bulk")
    .map((entry) => entry.body);

  since = fetchBodies.length;
  card().querySelector("button.proxy-tor-edit").click();
  await wait(60);
  out.editing = {
    socks: (block().querySelector("input.proxy-tor-socks") || {}).value || "",
    control: (block().querySelector("input.proxy-tor-control") || {}).value || "",
    auth: (block().querySelector("select.proxy-tor-auth") || {}).value || "",
    passwordPlaceholder:
      (block().querySelector("input.proxy-tor-password") || {}).placeholder || "",
    cancel: Boolean(block().querySelector("button.proxy-tor-cancel")),
  };
  block().querySelector("button.proxy-tor-cancel").click();
  await wait(60);
  since = fetchBodies.length;
  card().querySelector("button.proxy-tor-remove").click();
  await wait(160);
  out.removed = {
    puts: fetchBodies
      .slice(since)
      .filter((entry) => entry.path === "/admin/api/proxy-sources")
      .map((entry) => entry.body),
    cards: doc.querySelectorAll(".proxy-tor-source").length,
    form: Boolean(block().querySelector(".proxy-tor-form")),
  };
  proxying.tor = out;

  delete state.sources;
  torNewnymPresses = 0;
  await reload();
}

/* 7.91.0: VPN accounts, gateways and proxy lists -- each form prefilled from
   a preset (asked for once, when a form first opens), saved once, its card
   with its offers and buttons, Fetch now, New sessions, Add all through the
   one bulk add, the Bright Data residential refusal, and removal. No
   password, login or download link may stay on the page after a save. */
{
  const state = ROUTES["/admin/api/proxy-chains"];
  const text = (node) => (node ? node.textContent.replace(/\s+/g, " ").trim() : "");
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const reload = async () => {
    navLinks.find((link) => link.dataset.view === "providers").click();
    await wait(80);
    navLinks.find((link) => link.dataset.view === "proxying").click();
    await wait(160);
  };
  const block = (kind) => doc.querySelector(`.proxy-vendor[data-kind="${kind}"]`);
  const form = (kind) => block(kind).querySelector(".proxy-vendor-form");
  const field = (kind, name) => form(kind).querySelector(`.${name}`);
  const card = (kind) => block(kind).querySelector(".proxy-vendor-source");
  const status = () => text(doc.querySelector("#proxyingStatus p"));
  // The markup, and every field's live value (which innerHTML omits).
  const vendorPageHolds = (secret) =>
    doc.body.innerHTML.includes(secret) ||
    Array.from(doc.querySelectorAll("input, textarea")).some((input) =>
      String(input.value || "").includes(secret),
    );
  const puts = (since) =>
    fetchBodies
      .slice(since)
      .filter((entry) => entry.path === "/admin/api/proxy-sources")
      .map((entry) => entry.body);
  const out = {};

  await reload();
  out.empty = {
    titles: ["account", "gateway", "list"].map((kind) =>
      text(block(kind) && block(kind).querySelector(".proxy-vendor-title")),
    ),
    adds: ["account", "gateway", "list"].map((kind) =>
      text(block(kind) && block(kind).querySelector("button.proxy-vendor-add")),
    ),
    cards: doc.querySelectorAll(".proxy-vendor-source").length,
    presetGets: vendorPresetGets,
    terms: Array.from(doc.querySelectorAll(".proxy-sources-terms")).map(text),
  };

  // A VPN account: the NordVPN preset prefills, the operator adds a login.
  block("account").querySelector("button.proxy-vendor-add").click();
  await wait(120);
  out.accountForm = {
    presetGets: vendorPresetGets,
    preset: field("account", "proxy-vendor-preset").value,
    choices: Array.from(field("account", "proxy-vendor-preset").options).map((o) => o.textContent),
    hosts: field("account", "proxy-vendor-hosts").value,
    scheme: field("account", "proxy-vendor-scheme").value,
    port: field("account", "proxy-vendor-port").value,
    listUrl: field("account", "proxy-vendor-list-url").value,
    note: text(form("account").querySelector(".proxy-vendor-preset-text")),
    doc: (form("account").querySelector(".proxy-vendor-doc a") || {}).href || "",
    passwordType: field("account", "proxy-vendor-password").type,
  };
  let since = fetchBodies.length;
  field("account", "proxy-vendor-username").value = "service-user-1";
  field("account", "proxy-vendor-password").value = "nord-secret-pass-7";
  field("account", "proxy-vendor-countries").value = "nl, SE";
  form("account").querySelector("button.proxy-vendor-save").click();
  await wait(160);
  out.accountSaved = {
    puts: puts(since),
    pageHasPassword: vendorPageHolds("nord-secret-pass-7"),
    pageHasUser: vendorPageHolds("service-user-1"),
    head: text(card("account").querySelector(".proxy-vendor-head")),
    status: text(card("account").querySelector(".proxy-vendor-status")),
    offers: Array.from(card("account").querySelectorAll(".proxy-vendor-offer-name")).map(text),
    buttons: Array.from(card("account").querySelectorAll(".proxy-vendor-actions button")).map(text),
    form: Boolean(block("account").querySelector(".proxy-vendor-form")),
    announcement: status(),
  };

  since = fetchBodies.length;
  card("account").querySelector("button.proxy-vendor-fetch").click();
  await wait(160);
  out.accountFetched = {
    posts: fetchBodies
      .slice(since)
      .map((entry) => ({ path: entry.path, body: entry.body })),
    offers: Array.from(card("account").querySelectorAll(".proxy-vendor-offer-name")).map(text),
    states: Array.from(card("account").querySelectorAll(".proxy-vendor-offer-state")).map(text),
    status: text(card("account").querySelector(".proxy-vendor-status")),
    announcement: status(),
  };

  // A gateway: Bright Data residential is refused; Oxylabs is saved with 3.
  block("gateway").querySelector("button.proxy-vendor-add").click();
  await wait(120);
  out.gatewayForm = {
    presetGets: vendorPresetGets,
    preset: field("gateway", "proxy-vendor-preset").value,
    choices: Array.from(field("gateway", "proxy-vendor-preset").options).map((o) => o.textContent),
    host: field("gateway", "proxy-vendor-host").value,
    port: field("gateway", "proxy-vendor-port").value,
    zoneTypes: Array.from(field("gateway", "proxy-vendor-zone-type").options).map((o) => o.textContent),
  };
  since = fetchBodies.length;
  field("gateway", "proxy-vendor-username").value = "hl_customer";
  field("gateway", "proxy-vendor-password").value = "zone-secret-pass-3";
  field("gateway", "proxy-vendor-zone").value = "res_zone";
  field("gateway", "proxy-vendor-zone-type").value = "residential";
  form("gateway").querySelector("button.proxy-vendor-save").click();
  await wait(160);
  out.gatewayRefused = {
    puts: puts(since).length,
    announcement: status(),
    formStillOpen: Boolean(form("gateway")),
  };
  const pick = field("gateway", "proxy-vendor-preset");
  pick.value = "oxylabs";
  pick.dispatchEvent(new window.Event("change"));
  out.oxylabsForm = {
    host: field("gateway", "proxy-vendor-host").value,
    port: field("gateway", "proxy-vendor-port").value,
    minutes: field("gateway", "proxy-vendor-minutes").value,
    zone: Boolean(form("gateway").querySelector(".proxy-vendor-zone")),
  };
  since = fetchBodies.length;
  field("gateway", "proxy-vendor-username").value = "acme-user";
  field("gateway", "proxy-vendor-password").value = "oxy-secret-pass-5";
  field("gateway", "proxy-vendor-count").value = "3";
  form("gateway").querySelector("button.proxy-vendor-save").click();
  await wait(160);
  out.gatewaySaved = {
    puts: puts(since),
    pageHasPassword: vendorPageHolds("oxy-secret-pass-5"),
    head: text(card("gateway").querySelector(".proxy-vendor-head")),
    offers: Array.from(card("gateway").querySelectorAll(".proxy-vendor-offer-name")).map(text),
    buttons: Array.from(card("gateway").querySelectorAll(".proxy-vendor-actions button")).map(text),
    addAll: text(card("gateway").querySelector("button.proxy-vendor-add-all-button")),
  };

  since = fetchBodies.length;
  card("gateway").querySelector(".proxy-vendor-add-all select").value = "nvidia_nim";
  card("gateway").querySelector("button.proxy-vendor-add-all-button").click();
  await wait(200);
  out.gatewayAddedAll = fetchBodies
    .slice(since)
    .filter((entry) => entry.path === "/admin/api/proxy-chains/candidates/bulk")
    .map((entry) => entry.body);

  since = fetchBodies.length;
  card("gateway").querySelector("button.proxy-vendor-renew").click();
  await wait(160);
  out.gatewayRenewed = {
    puts: puts(since),
    offers: Array.from(card("gateway").querySelectorAll(".proxy-vendor-offer-name")).map(text),
  };

  // A proxy list: Webshare, by its download link (a token: never shown).
  block("list").querySelector("button.proxy-vendor-add").click();
  await wait(120);
  out.listForm = {
    preset: field("list", "proxy-vendor-preset").value,
    urlType: field("list", "proxy-vendor-list-url").type,
    refresh: Array.from(field("list", "proxy-vendor-refresh").options).map((o) => o.textContent),
    refreshValue: field("list", "proxy-vendor-refresh").value,
    via: Array.from(field("list", "proxy-vendor-via").options).map((o) => o.textContent),
  };
  since = fetchBodies.length;
  field("list", "proxy-vendor-list-url").value =
    "https://proxy.webshare.io/api/v2/proxy/list/download/JSDOM-TOKEN-77/-/any/username/direct/-/";
  form("list").querySelector("button.proxy-vendor-save").click();
  await wait(160);
  out.listSaved = {
    puts: puts(since),
    pageHasToken: vendorPageHolds("JSDOM-TOKEN-77"),
    head: text(card("list").querySelector(".proxy-vendor-head")),
    none: text(card("list").querySelector(".proxy-vendor-none")),
    announcement: status(),
  };
  since = fetchBodies.length;
  card("list").querySelector("button.proxy-vendor-fetch").click();
  await wait(160);
  out.listFetched = {
    posts: fetchBodies.slice(since).map((entry) => ({ path: entry.path, body: entry.body })),
    offers: Array.from(card("list").querySelectorAll(".proxy-vendor-offer-name")).map(text),
    announcement: status(),
  };

  since = fetchBodies.length;
  card("gateway").querySelector("button.proxy-vendor-remove").click();
  await wait(160);
  out.removed = {
    puts: puts(since),
    gatewayCards: block("gateway").querySelectorAll(".proxy-vendor-source").length,
    presetGets: vendorPresetGets,
  };
  proxying.vendors = out;

  delete state.sources;
  await reload();
}

/* The card's own bulk remove: tick two entries, press once, and the draft is
   shorter without anything having been written. */
{
  const card = proxyCardFor("nvidia_nim");
  const boxes = Array.from(card.querySelectorAll("input.proxy-entry-select"));
  proxying.entrySelectBoxes = boxes.length;
  if (boxes.length >= 2) {
    const before = proxyEntryLabels(proxyCardFor("nvidia_nim")).length;
    boxes[0].checked = true;
    boxes[0].dispatchEvent(new window.Event("change", { bubbles: true }));
    const later = Array.from(
      proxyCardFor("nvidia_nim").querySelectorAll("input.proxy-entry-select"),
    );
    later[1].checked = true;
    later[1].dispatchEvent(new window.Event("change", { bubbles: true }));
    const removeMany = Array.from(
      proxyCardFor("nvidia_nim").querySelectorAll("button"),
    ).find((node) => (node.textContent || "").startsWith("Remove 2 selected"));
    proxying.entryBulkRemoveOffered = Boolean(removeMany);
    if (removeMany) removeMany.click();
    proxying.entriesAfterBulkRemove = {
      before,
      after: proxyEntryLabels(proxyCardFor("nvidia_nim")).length,
      sentence: (doc.querySelector("#proxyingStatus")?.textContent || "")
        .replace(/\s+/g, " ")
        .trim(),
    };
  }
}

// The subscription-login card: its rail is inert until the acknowledgement.
const oauthCard = proxyCardFor("chatgpt_oauth");
proxying.oauth = oauthCard
  ? {
      note: (oauthCard.querySelector(".proxy-oauth-note p")?.textContent || "")
        .replace(/\s+/g, " ")
        .trim(),
      acknowledged: Boolean(
        oauthCard.querySelector(".proxy-oauth-ack")?.checked,
      ),
    }
  : null;

const docsView = doc.querySelector('.admin-view[data-view="docs"]');
const docs = docsView
  ? {
      present: true,
      docLinks: Array.from(docsView.querySelectorAll("#docsList a")).map((a) =>
        a.textContent.trim(),
      ),
      currentDoc: (docsView.querySelector("#docsList a[aria-current]") || {})
        .textContent,
      headingLinks: Array.from(docsView.querySelectorAll("#docsHeadings a")).map(
        (a) => `${a.className}:${a.textContent.trim()}`,
      ),
      title: (doc.getElementById("docsTitle") || {}).textContent || "",
      githubHref: (doc.getElementById("docsGithub") || {}).getAttribute
        ? doc.getElementById("docsGithub").getAttribute("href")
        : null,
      statusHidden: (doc.getElementById("docsStatus") || {}).hidden,
      // Every table must sit in its own scroll box or a wide one pushes the
      // whole page sideways.
      tables: docsView.querySelectorAll("#docsContent table").length,
      scrollBoxes: docsView.querySelectorAll("#docsContent .docs-scroll").length,
      unwrappedTables: docsView.querySelectorAll(
        "#docsContent > table, #docsContent > * > table:not(.docs-scroll > table)",
      ).length,
      anchorIds: Array.from(docsView.querySelectorAll("#docsContent [id]")).map(
        (el) => el.id,
      ),
      crossLinks: docsView.querySelectorAll('#docsContent a[href^="#doc-"]').length,
      contentLength: (docsView.querySelector("#docsContent") || { textContent: "" })
        .textContent.length,
    }
  : { present: false };

const requestsView = doc.querySelector('.admin-view[data-view="requests"]');
const requestCards = requestsView
  ? Array.from(
      requestsView.querySelectorAll("#reqStatsCards .requests-card"),
    ).map((card) =>
      Array.from(card.children).map((el) => el.textContent.trim()),
    )
  : [];

const optimizer = doc.querySelector('.admin-view[data-view="optimizer"]');
// `> table >` matters: the per-rule <details> holds a nested table, and an
// unscoped selector reports its rows as extra rule rows.
const rowsOf = (id) =>
  optimizer
    ? Array.from(
        optimizer.querySelectorAll(`#${id} > table > tbody > tr`),
      ).map((tr) => Array.from(tr.children).map((td) => td.textContent.trim().slice(0, 70)))
    : [];
const cacheRows = rowsOf("optCache");
const ruleRows = rowsOf("optRules");

/* ------------------------------------------------- unset fields and defaults
   Read before anything on this page is clicked: these describe the state the
   form loaded in, and "loaded clean" is half of what is being proved. */
const limitsView = doc.querySelector('.admin-view[data-view="limits"]');
// The wrapper carries data-key too, so ask for the control element by name:
// the shared dirty machinery only ever looks at input/select/textarea.
const CONTROL_SELECTOR = (key) =>
  `select[data-key="${key}"], input[data-key="${key}"], textarea[data-key="${key}"]`;
const controlIn = (key) =>
  limitsView ? limitsView.querySelector(CONTROL_SELECTOR(key)) : null;
const describeControl = (control) =>
  control
    ? {
        tag: control.tagName.toLowerCase(),
        value: control.value,
        original: control.dataset.original,
        defaultAttr: control.dataset.default,
        optionValues: Array.from(control.options || []).map((item) => item.value),
        firstOptionLabel: control.options ? control.options[0].textContent : null,
      }
    : null;
const rowIn = (key) =>
  limitsView ? limitsView.querySelector(`.field[data-key="${key}"]`) : null;
const metaTextIn = (key) => {
  const row = rowIn(key);
  const meta = row ? row.querySelector(".field-default") : null;
  return meta ? meta.textContent.trim() : null;
};

/* The OpenCode Zen card's credential toggle. Read off the Providers view
   rather than Limits, because the whole point of 7.34.0's switch is that an
   operator finds it on the card whose key it decides the spending of. */
const providersView = doc.querySelector('.admin-view[data-view="providers"]');
/* USER 2026-11-02: a provider's settings are in its dialog, built on open.
   The Zen card is pressed the way a reader presses it, and the reading below
   is taken from the dialog's body. */
const opencodeCard = providersView
  ? Array.from(providersView.querySelectorAll(".pv-card")).find(
      (card) => card.dataset.provider === "opencode",
    )
  : null;
if (opencodeCard) opencodeCard.click();
const opencodeDetail = doc.getElementById("providerDetailBody");
const opencodeCredentialControl = opencodeDetail
  ? opencodeDetail.querySelector('select[data-key="OPENCODE_FREE_TIER_CREDENTIAL"]')
  : null;
const opencodeCredentialRow = opencodeDetail
  ? opencodeDetail.querySelector('.field[data-key="OPENCODE_FREE_TIER_CREDENTIAL"]')
  : null;
const opencodeCredential = opencodeCredentialControl
  ? {
      tag: opencodeCredentialControl.tagName.toLowerCase(),
      value: opencodeCredentialControl.value,
      original: opencodeCredentialControl.dataset.original,
      optionValues: Array.from(opencodeCredentialControl.options).map(
        (item) => item.value,
      ),
      optionLabels: Array.from(opencodeCredentialControl.options).map((item) =>
        item.textContent.trim(),
      ),
      help: opencodeCredentialRow
        ? (opencodeCredentialRow.textContent || "").replace(/\s+/g, " ").trim()
        : "",
      // The key it is an alternative to spending is in the same dialog.
      cardHasApiKey: Boolean(
        opencodeDetail.querySelector('[data-key="OPENCODE_API_KEY"]'),
      ),
    }
  : null;
if (opencodeCard) {
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
}

const unsetSelect = describeControl(controlIn("FALLBACK_BENCH_ENABLED"));
const setSelect = describeControl(controlIn("LOG_LEVEL"));
const booleanControl = describeControl(
  doc.querySelector(CONTROL_SELECTOR("ENABLE_TOOL_RESULT_TRIMMING")),
);
const fieldDefaults = {
  FALLBACK_BENCH_ENABLED: metaTextIn("FALLBACK_BENCH_ENABLED"),
  LOG_LEVEL: metaTextIn("LOG_LEVEL"),
};
const resetButtons = {
  FALLBACK_BENCH_ENABLED: Boolean(
    rowIn("FALLBACK_BENCH_ENABLED")?.querySelector(".field-reset"),
  ),
  LOG_LEVEL: Boolean(rowIn("LOG_LEVEL")?.querySelector(".field-reset")),
};
const dirtyOnLoad = (doc.getElementById("dirtyState") || {}).textContent || null;

/* "Use default" has to submit the empty value -- that is what tells the server
   to drop the line rather than to store a second copy of the default. The
   control is put back afterwards so the counter below still starts at zero. */
let useDefault = null;
const resetButton = rowIn("LOG_LEVEL")?.querySelector(".field-reset");
if (resetButton) {
  const select = controlIn("LOG_LEVEL");
  resetButton.click();
  useDefault = {
    value: select.value,
    dirty: (doc.getElementById("dirtyState") || {}).textContent || null,
  };
  select.value = select.dataset.original;
  select.dispatchEvent(new window.Event("change", { bubbles: true }));
}

// Snapshot the KPIs BEFORE anything is clicked: they describe the state the
// page loaded in, and a toggle below deliberately changes that state.
const kpiText = optimizer
  ? Array.from(optimizer.querySelectorAll(".opt-kpi")).map((kpi) =>
      (kpi.textContent || "").replace(/\s+/g, " ").trim(),
    )
  : [];
const segDisabledWhileMasterOff = optimizer
  ? Array.from(optimizer.querySelectorAll("[data-opt-seg] .opt-seg button")).every(
      (button) => button.disabled,
    )
  : null;

/* -------------------------------------------------- limits & resilience
   Snapshot the six cards, the calculator's arithmetic and the derived
   readouts, then drive the two mode switches and one deadline edit. */
const textOf = (root, selector) => {
  const el = root ? root.querySelector(selector) : null;
  return el ? (el.textContent || "").replace(/\s+/g, " ").trim() : null;
};
const benchGroupsNow = () =>
  limitsView
    ? Array.from(limitsView.querySelectorAll("[data-bench-mode]")).map((group) => ({
        mode: group.dataset.benchMode,
        inert: group.classList.contains("is-inert"),
        disabled: Array.from(group.querySelectorAll("input, select, textarea")).every(
          (el) => el.disabled,
        ),
        note: textOf(group, ".bench-group-note"),
      }))
    : [];
const calcRowsNow = () =>
  limitsView
    ? Array.from(limitsView.querySelectorAll("#calcTable tr")).map((tr) =>
        Array.from(tr.children).map((cell) => cell.textContent.trim()),
      )
    : [];
const hintOf = (key) => textOf(rowIn(key), ".field-hint");
// The sentence the credential-health card paints under its fields. It is the
// only place the page states, in words, what a 429 costs a key -- so it has
// to follow the mode rather than keep describing the 7.21.0 rule.
const cooldownRuleNow = () => {
  const card = doc.getElementById("section-credential_health");
  const paragraphs = card
    ? Array.from(card.querySelectorAll("p.field-description"))
    : [];
  const last = paragraphs[paragraphs.length - 1];
  return last ? (last.textContent || "").replace(/\s+/g, " ").trim() : null;
};
const tocLinks = Array.from(doc.querySelectorAll("#limitsToc a")).map((a) =>
  a.getAttribute("href"),
);
const calcWarningEl = limitsView ? limitsView.querySelector("#calcWarning") : null;

const limits = {
  cardIds: limitsView
    ? Array.from(limitsView.querySelectorAll(".settings-section")).map((el) => el.id)
    : [],
  cardTitles: limitsView
    ? Array.from(limitsView.querySelectorAll(".settings-section .section-heading h3")).map(
        (el) => el.textContent.trim(),
      )
    : [],
  cardDescriptions: limitsView
    ? Array.from(limitsView.querySelectorAll(".settings-section .section-heading p")).map(
        (el) => el.textContent.trim(),
      )
    : [],
  /* A card whose every field is behind "Show advanced" renders a heading, a
     description and nothing else. That is the failure this counts. */
  cardVisibleFields: limitsView
    ? Array.from(limitsView.querySelectorAll(".settings-section")).map(
        (el) => el.querySelectorAll(".field:not(.advanced-field)").length,
      )
    : [],
  calcHeadline: textOf(limitsView, "#calcHeadline"),
  calcFormula: textOf(limitsView, "#calcFormula"),
  calcWarning: textOf(limitsView, "#calcWarning"),
  calcWarningHidden: calcWarningEl ? calcWarningEl.hidden : null,
  calcRows: calcRowsNow(),
  calcTableHtml: limitsView
    ? (limitsView.querySelector("#calcTable") || { innerHTML: "" }).innerHTML
    : "",
  benchGroups: benchGroupsNow(),
  hints: {
    FALLBACK_EJECT_WINDOW: hintOf("FALLBACK_EJECT_WINDOW"),
    FALLBACK_EJECT_MIN_SAMPLES: hintOf("FALLBACK_EJECT_MIN_SAMPLES"),
    FALLBACK_EJECT_AFTER_FAILURES: hintOf("FALLBACK_EJECT_AFTER_FAILURES"),
    FALLBACK_EJECT_SECONDS: hintOf("FALLBACK_EJECT_SECONDS"),
    CREDENTIAL_LOCKOUT_TIERS: hintOf("CREDENTIAL_LOCKOUT_TIERS"),
  },
  cooldownRule: cooldownRuleNow(),
  cooldownModeOptions: Array.from(
    (controlIn("RATE_LIMIT_COOLDOWN_MODE") || { options: [] }).options,
  ).map((option) => option.value),
  cooldownMaxRange: textOf(rowIn("RATE_LIMIT_COOLDOWN_MAX_SECONDS"), ".field-range"),
  /* 7.22.2's two fetch selects, on the page they belong to. Every env var is
     configurable on the dashboard, and a select that never rendered would be a
     setting only a .env file can reach. */
  fetchConcurrencyModeOptions: Array.from(
    (controlIn("PROXY_FETCH_CONCURRENCY_MODE") || { options: [] }).options,
  ).map((option) => option.value),
  fetchCheckDepthOptions: Array.from(
    (controlIn("PROXY_FETCH_CHECK_DEPTH") || { options: [] }).options,
  ).map((option) => option.value),
  fetchConcurrencyRange: textOf(
    rowIn("PROXY_FETCH_TEST_CONCURRENCY"),
    ".field-range",
  ),
  /* 7.94.0's two proxy settings, beside the other proxy tunables on
     Credential health: each with its label, range, help and a number input. */
  proxySpeedFields: Object.fromEntries(
    ["PROXY_KEEPALIVE_SECONDS", "PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES"].map(
      (key) => {
        const row = rowIn(key);
        const control = controlIn(key);
        return [
          key,
          row
            ? {
                card: row.closest(".settings-section")
                  ? row.closest(".settings-section").id
                  : null,
                label: textOf(row, "label span"),
                advancedTag: textOf(row, ".advanced-tag"),
                range: textOf(row, ".field-range"),
                help: textOf(row, ".field-description"),
                inputType: control ? control.getAttribute("type") : null,
                min: control ? control.getAttribute("min") : null,
                max: control ? control.getAttribute("max") : null,
                describedBy: control
                  ? control.getAttribute("aria-describedby")
                  : null,
              }
            : null,
        ];
      },
    ),
  ),
  ranges: {
    count: limitsView ? limitsView.querySelectorAll(".field-range").length : 0,
    FALLBACK_FIRST_TOKEN_TIMEOUT: textOf(
      rowIn("FALLBACK_FIRST_TOKEN_TIMEOUT"),
      ".field-range",
    ),
    describedBy: controlIn("FALLBACK_FIRST_TOKEN_TIMEOUT")
      ? controlIn("FALLBACK_FIRST_TOKEN_TIMEOUT").getAttribute("aria-describedby")
      : null,
  },
  crosslinks: limitsView ? limitsView.querySelectorAll(".bench-crosslink").length : 0,
  crosslinkText: textOf(limitsView, ".bench-crosslink"),
  skipKindsOnLimits: limitsView
    ? limitsView.querySelectorAll('[data-key="FALLBACK_SKIP_KINDS"]').length
    : 0,
  tocLinks,
  deadLinks: tocLinks.filter((href) => !doc.querySelector(href)).length,
  requestLogCards: requestsView
    ? Array.from(requestsView.querySelectorAll(".settings-section")).map((el) => ({
        id: el.id,
        fields: el.querySelectorAll(".field").length,
      }))
    : [],
  desktopCardView: doc.getElementById("section-desktop")
    ? doc.getElementById("section-desktop").closest(".admin-view").dataset.view
    : null,
};

// (a) switch to legacy: the rate_based knobs go inert, and the counter must
// read one setting -- the mode -- not one plus the knobs it just disabled.
const modeSelect = controlIn("FALLBACK_BEHAVIOR");
if (modeSelect) {
  modeSelect.value = "legacy";
  modeSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  limits.afterLegacy = {
    benchGroups: benchGroupsNow(),
    dirty: (doc.getElementById("dirtyState") || {}).textContent || null,
    windowStillInDom: Boolean(controlIn("FALLBACK_EJECT_WINDOW")),
    windowValue: controlIn("FALLBACK_EJECT_WINDOW")
      ? controlIn("FALLBACK_EJECT_WINDOW").value
      : null,
    submitted: Object.keys(window.eval("changedValues()")),
  };
}

// (b) benching off: both groups inert, whatever the mode says.
const benchSelect = controlIn("FALLBACK_BENCH_ENABLED");
if (benchSelect) {
  benchSelect.value = "false";
  benchSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  limits.afterBenchOff = { benchGroups: benchGroupsNow() };
}

// (b1) the 429 cooldown mode. The card's rule sentence is the only place the
// page says what a 429 costs a key, so it has to follow the select rather
// than keep describing the mode the operator just turned off.
const cooldownModeSelect = controlIn("RATE_LIMIT_COOLDOWN_MODE");
if (cooldownModeSelect) {
  cooldownModeSelect.value = "fixed";
  cooldownModeSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  limits.afterCooldownFixed = { cooldownRule: cooldownRuleNow() };
  cooldownModeSelect.value = "off";
  cooldownModeSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  limits.afterCooldownOff = { cooldownRule: cooldownRuleNow() };
  cooldownModeSelect.value = "provider";
  cooldownModeSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
}

// (b2) the master switch renders twice on purpose -- once on Limits, where it
// gates the card, and once on Model Config, beside the routes it applies to.
// They are one manifest field and one saved key, so editing either has to be
// the same edit: the twin follows, the Limits card re-gates itself, and the
// dirty counter stays at one because it counts keys, not controls.
const benchOnModelConfig = doc.getElementById(
  "field-FALLBACK_BENCH_ENABLED-model-config",
);
if (benchOnModelConfig && benchSelect) {
  benchOnModelConfig.value = "true";
  benchOnModelConfig.dispatchEvent(new window.Event("change", { bubbles: true }));
  // Nothing is dispatched on the Limits control here on purpose: the mirror
  // has to notify it, or the two cards disagree about whether the feature is
  // on. A browser drive found exactly that -- the value copied across and the
  // Limits card stayed live.
  limits.benchMirror = {
    controls: doc.querySelectorAll(
      'select[data-key="FALLBACK_BENCH_ENABLED"]',
    ).length,
    onModelConfig: benchOnModelConfig.value,
    onLimits: benchSelect.value,
    submitted: Object.keys(window.eval("changedValues()")),
    benchGroups: benchGroupsNow(),
    crosslink: textOf(
      doc.querySelector(".route-bench"),
      ".bench-crosslink",
    ),
    label: textOf(doc.querySelector(".route-bench"), ".route-tier"),
    markup: doc.querySelector(".route-bench")
      ? doc.querySelector(".route-bench").innerHTML.includes("<script")
      : null,
  };
  // Back to where (b) left it so nothing below sees a different world.
  benchOnModelConfig.value = "false";
  benchOnModelConfig.dispatchEvent(new window.Event("change", { bubbles: true }));
}

// (c) raise the silent-attempt floor above the equal share. 600 over ten
// models is 60s, so a 180s floor binds: the share becomes 180, the first-token
// deadline caps the allowance back to 120, and ten models at 180 want 1,800s
// of a 600s budget -- which is the trade the warning has to state out loud.
const floorInput = controlIn("FALLBACK_ATTEMPT_SHARE_FLOOR");
if (floorInput) {
  floorInput.value = "180";
  floorInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  limits.afterFloorRaised = {
    calcHeadline: textOf(limitsView, "#calcHeadline"),
    calcFormula: textOf(limitsView, "#calcFormula"),
    calcWarning: textOf(limitsView, "#calcWarning"),
    calcWarningHidden: calcWarningEl ? calcWarningEl.hidden : null,
    calcRows: calcRowsNow(),
  };
  floorInput.value = floorInput.dataset.original;
  floorInput.dispatchEvent(new window.Event("input", { bubbles: true }));
}

// (d) raise the total budget: the calculator recomputes without a reload.
const totalInput = controlIn("FALLBACK_TOTAL_TIMEOUT");
if (totalInput) {
  totalInput.value = "1200";
  totalInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  limits.calcHeadlineAfterEdit = textOf(limitsView, "#calcHeadline");
  limits.calcRowsAfterEdit = calcRowsNow();
}

// (e) clear a deadline entirely. A field nobody has set renders blank with its
// default in the placeholder, and the server is applying that default -- so a
// calculator that read the blank as "no limit" would describe a machine that
// does not exist. This is the state every install starts the share floor in.
const firstInput = controlIn("FALLBACK_FIRST_TOKEN_TIMEOUT");
if (firstInput) {
  firstInput.value = "";
  firstInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  limits.afterFirstTokenCleared = {
    calcHeadline: textOf(limitsView, "#calcHeadline"),
    calcFormula: textOf(limitsView, "#calcFormula"),
  };
  firstInput.value = firstInput.dataset.original;
  firstInput.dispatchEvent(new window.Event("input", { bubbles: true }));
}

// (f) the shipped state since 6.16.0: every deadline 0. The card must say so
// rather than printing "0 s" or NaN, and none of the warnings that describe a
// budget being carved up may fire, because there is no budget.
if (firstInput && totalInput && floorInput) {
  [firstInput, totalInput, floorInput].forEach((control) => {
    control.value = "0";
    control.dispatchEvent(new window.Event("input", { bubbles: true }));
  });
  limits.afterAllDeadlinesZeroed = {
    calcHeadline: textOf(limitsView, "#calcHeadline"),
    calcFormula: textOf(limitsView, "#calcFormula"),
    calcWarning: textOf(limitsView, "#calcWarning"),
    calcWarningHidden: calcWarningEl ? calcWarningEl.hidden : null,
    calcRows: calcRowsNow(),
  };
  [firstInput, totalInput, floorInput].forEach((control) => {
    control.value = control.dataset.original;
    control.dispatchEvent(new window.Event("input", { bubbles: true }));
  });
}

// (g) six models against a 1800s budget with a 600s floor: 6 x 600 = 3600s of
// demand the budget cannot meet, which is the trade the warning must state.
// Three models fit exactly, and it must stay quiet for those.
if (firstInput && totalInput && floorInput) {
  const driveChain = (models) => {
    // Model Config lives in another view, so this one is not scoped to
    // limitsView -- the calculator reads it off the document the same way.
    const chain = doc.querySelector(CONTROL_SELECTOR("MODEL_OPUS_FALLBACKS"));
    if (!chain) return null;
    chain.value = Array.from({ length: models - 1 }, (_v, i) => `p/m${i}`).join(",");
    chain.dispatchEvent(new window.Event("input", { bubbles: true }));
    firstInput.value = "600";
    totalInput.value = "1800";
    floorInput.value = "600";
    [firstInput, totalInput, floorInput].forEach((control) =>
      control.dispatchEvent(new window.Event("input", { bubbles: true })),
    );
    const seen = {
      calcWarning: textOf(limitsView, "#calcWarning"),
      calcWarningHidden: calcWarningEl ? calcWarningEl.hidden : null,
    };
    chain.value = chain.dataset.original;
    chain.dispatchEvent(new window.Event("input", { bubbles: true }));
    return seen;
  };
  limits.floorAgainstBudget = { six: driveChain(6), three: driveChain(3) };
  [firstInput, totalInput, floorInput].forEach((control) => {
    control.value = control.dataset.original;
    control.dispatchEvent(new window.Event("input", { bubbles: true }));
  });
}

/* (h) The Stream keepalive card's "which clock fires first" warning. The
   loaded payload has every watched deadline at or under the client's 300 s
   floor (120 / 120 / 300), so it starts hidden; a stall deadline of 0 -- no
   limit -- outlasts the client and shows it; 120 hides it again. Keepalive
   off changes the line under it. Nothing here may touch any setting. */
{
  const watchdogNow = () => {
    const card = doc.getElementById("watchdogCard");
    return {
      present: Boolean(card),
      hidden: card ? card.hidden : null,
      inKeepaliveSection: Boolean(
        card && card.closest("#section-stream_keepalive"),
      ),
      lead: textOf(limitsView, "#watchdogLead"),
      items: card
        ? Array.from(card.querySelectorAll("#watchdogList li")).map((li) =>
            li.textContent.trim(),
          )
        : [],
      keepalive: textOf(limitsView, "#watchdogKeepalive"),
      html: card ? card.innerHTML : "",
    };
  };
  const stallInput = controlIn("FALLBACK_STALL_TIMEOUT");
  const idleInput = controlIn("STREAM_KEEPALIVE_IDLE_SECONDS");
  const drive = (control, value) => {
    control.value = value;
    control.dispatchEvent(new window.Event("input", { bubbles: true }));
  };
  limits.watchdog = { loaded: watchdogNow() };
  if (stallInput && idleInput) {
    drive(stallInput, "0");
    limits.watchdog.stallZero = watchdogNow();
    const modeSelect = controlIn("STREAM_KEEPALIVE_MODE");
    if (modeSelect) {
      drive(modeSelect, "frames");
      limits.watchdog.framesMode = watchdogNow();
      drive(modeSelect, modeSelect.dataset.original);
    }
    drive(idleInput, "0");
    limits.watchdog.keepaliveOff = watchdogNow();
    drive(idleInput, idleInput.dataset.original);
    drive(stallInput, "120");
    limits.watchdog.stallBackTo120 = watchdogNow();
    drive(stallInput, stallInput.dataset.original);
    // The card only reads: with both controls back where they were loaded,
    // nothing it could have written is pending.
    limits.watchdog.pendingAfter = Object.keys(window.eval("changedValues()")).filter(
      (key) =>
        key.startsWith("STREAM_KEEPALIVE_") ||
        [
          "FALLBACK_FIRST_TOKEN_TIMEOUT",
          "FALLBACK_STALL_TIMEOUT",
          "FALLBACK_REASONING_ANSWER_TIMEOUT",
        ].includes(key),
    );
  }
}

/* The loop-lag readout on Limits & Resilience. Rendered by the
   loop_health section renderer and filled by loadLoopLag() when the view
   is opened, so it is read after a nav click and a settle rather than
   from the initial paint. */
{
  const link = doc.querySelector('.nav-link[data-view="limits"]');
  if (link) link.click();
  await new Promise((resolve) => setTimeout(resolve, 80));
  const readout = doc.querySelector("#loopLagReadout");
  limits.loopLag = {
    present: Boolean(readout),
    rows: readout
      ? Array.from(readout.querySelectorAll("tbody tr")).map((row) => ({
          reason: row.children[0].textContent.trim(),
          lag: row.children[1].textContent.trim(),
          took: row.children[2].textContent.trim(),
          overBudget: row.classList.contains("calc-over-budget"),
        }))
      : [],
  };
}

// Every control the drive touched goes back to what it loaded with: the
// optimizer's own dirty assertion below counts from zero.
[modeSelect, benchSelect, floorInput, totalInput, firstInput].forEach((control) => {
  if (!control) return;
  control.value = control.dataset.original;
  control.dispatchEvent(new window.Event("change", { bubbles: true }));
});

// The dirty counter must count settings, not widgets: the visible switch and
// the hidden manifest input are one setting.
let dirtyAfterToggle = null;
const masterButton = optimizer ? optimizer.querySelector(".opt-switch") : null;
if (masterButton) {
  masterButton.click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  dirtyAfterToggle = (doc.getElementById("dirtyState") || {}).textContent || null;
}

/* ------------------------------------------------- request detail (wire pane)
   The modal's renderers are driven directly with fixture rows rather than
   through openRequestDetail(), because the point here is what each stored
   shape renders as: a degraded body, an unmeasured attempt, a legacy
   truncated body, a benched-out pool, and gating disagreeing with the wire. */
function driveDetail(row) {
  window.eval(
    `renderWireRequest(${JSON.stringify(row)});` +
      `renderRequestChain(${JSON.stringify(row)});` +
      // 8.13.0: the "Reasoning adaptation" row lives in the modal's meta
      // list, not in the wire pane, so a test that only drives the wire
      // renderers cannot see it. Rendering the meta list here is the same
      // call openRequestDetail() makes, with the same fixture row.
      `renderRequestMeta(${JSON.stringify(row)});`,
  );
  const wire = doc.getElementById("reqDetailWire");
  const chain = doc.getElementById("reqDetailChain");
  const meta = doc.getElementById("reqDetailMeta");
  return {
    metaText: (meta.textContent || "").replace(/\s+/g, " ").trim(),
    hidden: wire.hidden,
    text: (wire.textContent || "").replace(/\s+/g, " ").trim(),
    knobs: Array.from(wire.querySelectorAll(".req-wire-knobs dd")).map(
      (dd) => dd.textContent,
    ),
    knobKeys: Array.from(wire.querySelectorAll(".req-wire-knobs dt")).map(
      (dt) => dt.textContent,
    ),
    reasoningBadge: textOf(wire, ".req-wire-reasoning"),
    contradictions: wire.querySelectorAll(".req-wire-contradiction").length,
    pre: wire.querySelector("pre") ? wire.querySelector("pre").textContent : null,
    unmeasured: wire.querySelectorAll(".req-wire-unmeasured").length,
    shapePanes: wire.querySelectorAll(".req-shape-pane").length,
    shapeTerms: Array.from(wire.querySelectorAll(".req-shape-grid dt")).map(
      (dt) => dt.textContent,
    ),
    shapeValues: Array.from(wire.querySelectorAll(".req-shape-grid dd")).map(
      (dd) => dd.textContent,
    ),
    shapeEmpty: textOf(wire, ".req-shape-empty"),
    chainKeys: Array.from(chain.querySelectorAll(".req-chain-key")).map(
      (el) => el.textContent,
    ),
    chainHidden: chain.hidden,
    ladderSummaries: Array.from(chain.querySelectorAll(".req-chain-summary")).map(
      (el) => el.textContent,
    ),
    ladderRootCauses: Array.from(chain.querySelectorAll(".req-chain-rootcause")).map(
      (el) => el.textContent,
    ),
    chainReasons: Array.from(chain.querySelectorAll(".req-chain-reason")).map(
      (el) => (el.textContent || "").replace(/\s+/g, " ").trim(),
    ),
    benchReasons: Array.from(chain.querySelectorAll(".req-chain-bench")).map(
      (el) => el.textContent,
    ),
    truncations: Array.from(chain.querySelectorAll(".req-chain-truncated")).map(
      (el) => el.textContent,
    ),
    continuations: Array.from(chain.querySelectorAll(".req-chain-continued")).map(
      (el) => el.textContent,
    ),
    ladderTries: Array.from(chain.querySelectorAll(".req-chain-try")).map((el) =>
      (el.textContent || "").replace(/\s+/g, " ").trim(),
    ),
    ladderDecisions: Array.from(chain.querySelectorAll(".req-chain-decisions li")).map(
      (el) => el.textContent,
    ),
    ladderBodies: Array.from(chain.querySelectorAll(".req-chain-try-body pre")).map(
      (el) => el.textContent,
    ),
    ladderHeads: Array.from(chain.querySelectorAll(".req-chain-try-head pre")).map(
      (el) => el.textContent,
    ),
    ladderHeadLabels: Array.from(
      chain.querySelectorAll(".req-chain-try-head summary"),
    ).map((el) => el.textContent),
    dialTitles: Array.from(chain.querySelectorAll(".req-chain-dials-title")).map(
      (el) => el.textContent,
    ),
    dials: Array.from(chain.querySelectorAll(".req-chain-dial")).map(
      (el) => el.textContent,
    ),
    dialClasses: Array.from(chain.querySelectorAll(".req-chain-dial")).map(
      (el) => el.className,
    ),
    endedCells: Array.from(chain.querySelectorAll(".req-chain-metric"))
      .filter(
        (cell) =>
          (cell.querySelector(".req-chain-metric-label") || {}).textContent === "ended",
      )
      .map((cell) => ({
        value: cell.querySelector(".req-chain-metric-value").textContent,
        title: cell.title,
      })),
    traceLines: Array.from(chain.querySelectorAll(".req-chain-traceid")).map((el) => ({
      text: (el.textContent || "").replace(/\s+/g, " ").trim(),
      code: el.querySelector("code") ? el.querySelector("code").textContent : null,
      button: el.querySelector("button")
        ? el.querySelector("button").getAttribute("aria-label")
        : null,
      title: el.title,
    })),
  };
}

const degradedBody = {
  model: "z-ai/glm-5.3-flash",
  reasoning_effort: "max",
  temperature: 0.7,
  messages: { _degraded: "list", _count: 40, _chars: 1200 },
  tools: { _degraded: "names", _count: 59, _names: ["Read", "Bash"] },
  _degraded: ["messages", "tools"],
  _original_chars: 41000,
  _limit: 8000,
};

const detailAttempt = (extra) =>
  Object.assign(
    {
      attempt: 0,
      provider: "commandcode",
      model_ref: "commandcode/z-ai/glm-5.3-flash",
      outcome: "succeeded",
      duration_ms: 900,
      params: null,
      wire_body: null,
      reasoning_emitted: null,
      key_index: null,
      key_label: null,
    },
    extra,
  );

const requestDetail = {
  // The reply's shape, opposite the body that asked for it. The first row is
  // the live symptom the pane exists for: a reasoning field went out and no
  // reasoning delta came back.
  responseShape: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "glm-5.3-flash" },
        reasoning_emitted: 1,
        params: {
          wire: { model: "glm-5.3-flash" },
          response_shape: {
            fields: { content: { deltas: 7, chars: 135 } },
            chunks: 9,
            finish_reason: "stop",
            usage: true,
            usage_keys: ["completion_tokens", "prompt_tokens"],
            first_chunk_ms: 14700,
          },
        },
      }),
    ],
  }),
  responseShapeAbsent: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({ wire_body: { model: "m" }, reasoning_emitted: 0 }),
    ],
  }),
  // 8.20.1: a reply that carried two tool calls, one of them the degenerate
  // shape this release exists for -- 483,120 characters of arguments, never
  // parsed. The pane names the tool; it never shows an argument.
  responseShapeToolCalls: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "glm-5.3-flash" },
        reasoning_emitted: 0,
        params: {
          wire: { model: "glm-5.3-flash" },
          response_shape: {
            fields: { content: { deltas: 2, chars: 40 } },
            chunks: 6,
            finish_reason: "tool_use",
            usage: true,
            usage_keys: ["input_tokens", "output_tokens"],
            tool_calls: {
              calls: 2,
              parsed: 1,
              max_chars: 483120,
              over_bound: 1,
              unparseable: 0,
              not_an_object: 0,
              largest: [
                {
                  name: "ToolSearch",
                  chars: 483120,
                  parsed: null,
                  class: "over_bound",
                },
                { name: "Read", chars: 228, parsed: true, class: null },
              ],
            },
          },
        },
      }),
    ],
  }),
  degraded: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: degradedBody,
        reasoning_emitted: 1,
        params: {
          wire: {
            model: "z-ai/glm-5.3-flash",
            max_tokens: 16384,
            tools: 59,
            temperature: 0.7,
            top_p: 0.9,
            reasoning: { reasoning_effort: "max" },
          },
        },
      }),
    ],
  }),
  unmeasured: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [detailAttempt({})],
  }),
  contradiction: driveDetail({
    reasoning_adaptation: "REASONING EFFORT CLAMPED: ...",
    reasoning_adaptation_kind: "clamped",
    route_attempts: [detailAttempt({ wire_body: { model: "m" }, reasoning_emitted: 0 })],
  }),
  /* The live Go shape that made the badge lie: ``thinking`` was suppressed on
     a tool follow-up, so no ``_REASONING_KEYS`` field went out and
     ``reasoning_emitted`` is 0 -- but the client's own ``output_config``
     effort did go out, and the request detail said "no reasoning instruction
     sent (model default applies)". 4,434 of 16,783 Messages-door requests on
     the live log. The badge must name the field that carried it, because this
     body never carried a thinking block. */
  outputConfigOnly: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "deepseek-v4.1-flash", output_config: { effort: "max" } },
        reasoning_emitted: 0,
        params: {
          wire: {
            model: "deepseek-v4.1-flash",
            max_tokens: 65000,
            output_config: { effort: "max" },
          },
        },
      }),
    ],
  }),
  /* The other 12,349: thinking AND output_config both went out. The reasoning
     keys win, so this reads exactly as it did before the change. */
  outputConfigWithThinking: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "deepseek-v4.1-flash" },
        reasoning_emitted: 1,
        params: {
          wire: {
            model: "deepseek-v4.1-flash",
            max_tokens: 65000,
            reasoning: { thinking: { type: "enabled", budget_tokens: 48616 } },
            output_config: { effort: "max" },
          },
        },
      }),
    ],
  }),
  /* An explicitly disabled effort is the provider's way of saying reasoning
     was not requested -- the same rule ``_looks_enabled`` applies in Python.
     It must not turn "nothing sent" into "sent". */
  outputConfigDisabled: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "m", output_config: { effort: "none" } },
        reasoning_emitted: 0,
        params: { wire: { model: "m", output_config: { effort: "none" } } },
      }),
    ],
  }),
  /* A measured body that carried neither a reasoning key nor an effort. This
     is the IV.16 guard at its narrowest: the snapshot exists, it was read, and
     it says nothing was sent. */
  measuredNothing: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "m" },
        reasoning_emitted: 0,
        params: { wire: { model: "m", max_tokens: 4096 } },
      }),
    ],
  }),
  /* 8.13.0, the per-door adaptive matrix seen from the page. Three doors, the
     same ADAPTIVE policy, three different bodies -- and the badge must name
     what each one actually sent. Before 8.13.0 the Chat door's body carried no
     reasoning key at all, so its badge read "no reasoning instruction sent"
     for a request the user had set to Adaptive. */
  adaptiveMessages: driveDetail({
    reasoning: "control=adaptive",
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: { model: "deepseek-v4.1-flash" },
        reasoning_emitted: 1,
        params: {
          wire: {
            model: "deepseek-v4.1-flash",
            max_tokens: 65000,
            reasoning: { thinking: { type: "adaptive" } },
          },
        },
      }),
    ],
  }),
  adaptiveResponses: driveDetail({
    reasoning: "control=adaptive",
    reasoning_adaptation:
      "REASONING ADAPTIVE SUBSTITUTED: 'gpt-x' has no adaptive channel on the " +
      "Responses door; sending effort 'medium' via `reasoning.effort` -- the " +
      "endpoint's own default rung -- because a host that can only be told a " +
      "level cannot be told to choose one",
    reasoning_adaptation_kind: "substituted",
    route_attempts: [
      detailAttempt({
        wire_body: { model: "gpt-x" },
        reasoning_emitted: 1,
        params: {
          wire: {
            model: "gpt-x",
            reasoning: { reasoning: { effort: "medium", summary: "auto" } },
          },
        },
      }),
    ],
  }),
  adaptiveChat: driveDetail({
    reasoning: "control=adaptive",
    reasoning_adaptation:
      "REASONING ADAPTIVE SUBSTITUTED: 'deepseek-v4.1-flash' has no adaptive " +
      "channel; sending effort 'max' via `reasoning_effort` -- its highest " +
      "published rung -- because a host that can only be told a level cannot " +
      "be told to choose one. Adaptive asks to let the host think as much as " +
      "it decides it needs.",
    reasoning_adaptation_kind: "substituted",
    route_attempts: [
      detailAttempt({
        wire_body: { model: "deepseek-v4.1-flash" },
        reasoning_emitted: 1,
        params: {
          wire: {
            model: "deepseek-v4.1-flash",
            max_tokens: 65000,
            reasoning: { reasoning_effort: "max" },
          },
        },
      }),
    ],
  }),
  suppressed: driveDetail({
    reasoning_adaptation: "REASONING SUPPRESSED: ...",
    reasoning_adaptation_kind: "suppressed",
    route_attempts: [detailAttempt({ wire_body: { model: "m" }, reasoning_emitted: 0 })],
  }),
  unkinded: driveDetail({
    reasoning_adaptation: "REASONING LEVEL DROPPED: ...",
    reasoning_adaptation_kind: null,
    route_attempts: [detailAttempt({ wire_body: { model: "m" }, reasoning_emitted: 0 })],
  }),
  /* Nothing was asked of the wire and nothing arrived on it: the row and the
     body agree, and a badge here would flag correct behaviour. */
  nothingSent: driveDetail({
    reasoning_adaptation: "NO REASONING INSTRUCTION SENT: ...",
    reasoning_adaptation_kind: "nothing_sent",
    route_attempts: [detailAttempt({ wire_body: { model: "m" }, reasoning_emitted: 0 })],
  }),
  /* A thinking attempt whose output allowance was raised to the routed
     model's own published limit. params.wire.max_tokens carries the "to";
     params.output_widened_from is the "from", and it is only ever present
     when the raise actually happened. */
  widened: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        reasoning_emitted: 1,
        params: {
          output_widened_from: 64000,
          wire: {
            model: "MiniMaxAI/MiniMax-M3",
            max_tokens: 131072,
            reasoning: { reasoning_effort: "max" },
          },
        },
      }),
    ],
  }),
  /* A body from a dialect whose knobs the pane was never taught by name. Every
     one of these was already being captured and stored; none of them reached
     the screen while the block rendered a hard-coded list. */
  unusualKnobs: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        reasoning_emitted: 1,
        params: {
          wire: {
            model: "deepseek-ai/DeepSeek-V4",
            max_tokens: 32768,
            tools: 12,
            temperature: 0.6,
            top_k: 40,
            repetition_penalty: 1.05,
            reasoning: { reasoning_effort: "high" },
            min_p: 0.05,
            parallel_tool_calls: false,
            response_format: { type: "json_object" },
            tool_choice: "auto",
            "extra_body.chat_template_kwargs": { thinking: true },
          },
        },
      }),
    ],
  }),
  /* The same outcome as written by a pre-6.6.0 server, which had one value for
     both meanings. Stored rows are never migrated, so this shape is still on
     disk on every upgraded install. */
  legacyDropped: driveDetail({
    reasoning_adaptation: "REASONING LEVEL DROPPED: ...",
    reasoning_adaptation_kind: "dropped",
    route_attempts: [detailAttempt({ wire_body: { model: "m" }, reasoning_emitted: 0 })],
  }),
  legacyTruncated: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        wire_body: {
          _truncated: true,
          _limit: 8000,
          _original_chars: 41000,
          _preview: '{"messages": [{"role": "us',
        },
      }),
    ],
  }),
  /* The defect this whole panel exists for: one attempt, fifteen upstream
     tries, and a database row that recorded one status on one key. */
  ladder: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "upstream",
        error_message: "Upstream provider NIM returned HTTP 502.",
        duration_ms: 107534.16,
        key_index: 2,
        key_label: "cc...dd",
        params: {
          ladder: {
            tries: [
              {
                source: "upstream",
                key_index: 0,
                key_label: "aa...bb",
                status: 429,
                upstream_ms: 410,
                waited_ms: 2700,
                body: '{"detail":"Too many requests"}',
              },
              {
                source: "upstream",
                key_index: 2,
                key_label: "cc...dd",
                status: 502,
                upstream_ms: 830,
                retry_after: 12,
                /* 7.20.0: the head of a reply whose Content-Encoding did not
                   describe its bytes. Recorded only on that row, so every
                   other try here renders exactly as it did before. */
                response_head: {
                  status: 502,
                  content_type: "text/html",
                  content_encoding: "gzip",
                  content_length: 0,
                  server: "cloudflare",
                  cf_ray: "a3c9a1dc-ORD",
                  retry_after: "25517",
                  body_head_hex: "3c68746d6c3e",
                  decode_error: "Error -3 while decompressing data",
                },
              },
              { source: "limiter_wait", waited_ms: 51900 },
            ],
            summary: {
              tries: 2,
              statuses_by_code: { 429: 1, 502: 1 },
              keys: 2,
              time_upstream_ms: 1240,
              time_sleeping_ms: 2700,
              time_limiter_ms: 51900,
              tries_dropped: 0,
            },
            credentials: [
              {
                key_index: 0,
                key_label: "aa...bb",
                class: "rate_limit",
                benched_for_s: 60,
                status: 429,
                retry_after: null,
                reason: "429, no Retry-After -- operator cooldown 60s",
              },
              {
                key_index: 2,
                key_label: "cc...dd",
                class: null,
                benched_for_s: null,
                status: 502,
                retry_after: null,
                reason: "502 is not credential-shaped",
              },
            ],
            root_cause:
              "2 tries across 2 keys: 1×429, 1×502 — 2s of the 107s were MCC backoff sleeps",
          },
        },
      }),
    ],
  }),
  /* One try, nothing hidden: no headline, no root cause, no try list -- and
     with a single attempt the whole panel stays hidden, as before. */
  singleTry: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        params: {
          ladder: {
            tries: [{ source: "upstream", key_index: 0, status: 200 }],
            summary: {
              tries: 1,
              statuses_by_code: {},
              keys: 1,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [],
            root_cause: "",
          },
        },
      }),
    ],
  }),
  /* One upstream try and one diagnostic probe: the routed-around 429. The
     gate used to read summary.tries alone, so precisely the case an operator
     asks about -- "why did my request go somewhere else?" -- showed no
     ladder at all. */
  /* 7.45.1: every proxy dial on the ladder. The 09-16 shape on attempt 0 --
     a 429 on the first address, a dead second one, and a third dial that
     never finished -- and a fallback that went out through one address and
     was answered. */
  proxyDials: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "interrupted",
        error_message: "The client went away.",
        key_index: 0,
        key_label: "aa...bb",
        params: {
          ladder: {
            tries: [
              { source: "upstream", key_index: 0, status: 429, upstream_ms: 3800 },
              { source: "upstream", key_index: 0, kind: "ConnectTimeout", upstream_ms: 10000 },
            ],
            summary: {
              tries: 2,
              statuses_by_code: { 429: 1, ConnectTimeout: 1 },
              keys: 1,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [],
            root_cause: "",
            dials: [
              {
                at_try: 0,
                proxy: "173.249.24.121:1080",
                connect_ms: 41.5,
                handshake_ms: 310.2,
                verdict_ms: 3800,
                outcome: "switched",
                switch_ms: 12.4,
                reason: "429",
              },
              {
                at_try: 1,
                proxy: "45.77.244.108:1080",
                connect_ms: 88,
                verdict_ms: 10000,
                outcome: "switched",
                switch_ms: 3,
                reason: "ConnectTimeout",
              },
              {
                at_try: 2,
                proxy: "direct",
                outcome: "dialing",
                elapsed_ms: 2820000,
              },
            ],
          },
        },
      }),
      detailAttempt({
        attempt: 1,
        outcome: "succeeded",
        key_index: 0,
        key_label: "aa...bb",
        params: {
          ladder: {
            tries: [{ source: "upstream", key_index: 0, upstream_ms: 900 }],
            summary: {
              tries: 1,
              statuses_by_code: {},
              keys: 1,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [],
            root_cause: "",
            dials: [{ at_try: 0, proxy: "10.0.0.9:3128", verdict_ms: 900, outcome: "answered" }],
          },
        },
      }),
    ],
  }),
  /* One attempt, one try, one dial: the panel used to stay hidden for this
     shape, and the dial is the only place the address is shown per attempt. */
  proxyOneDial: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        params: {
          ladder: {
            tries: [{ source: "upstream", key_index: 0, status: 429, upstream_ms: 3800 }],
            summary: {
              tries: 1,
              statuses_by_code: { 429: 1 },
              keys: 1,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [],
            root_cause: "",
            dials: [
              {
                at_try: 0,
                proxy: "173.249.24.121:1080",
                verdict_ms: 3800,
                outcome: "failed",
                idle_ms: 2820000,
                reason: "429",
              },
            ],
          },
        },
      }),
    ],
  }),
  /* 7.81.0: a ticked chain's dials carry what MCC now remembers about each
     exit, the attempt says how many exits it skipped from memory, and an
     attempt that dialled nothing at all because every exit was remembered
     still says so. */
  proxyExitMemory: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "unavailable",
        error_message: "Every exit this request could use in Zen's proxy chain refused or failed it: tried 2.",
        params: {
          ladder: {
            tries: [
              { source: "upstream", key_index: 0, status: 429, upstream_ms: 1200, proxy: "203.0.113.1:1080" },
              { source: "upstream", key_index: 0, status: 403, upstream_ms: 900, proxy: "203.0.113.2:1080" },
            ],
            summary: {
              tries: 2,
              statuses_by_code: { 429: 1, 403: 1 },
              keys: 1,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [],
            root_cause: "Every exit this request could use in Zen's proxy chain refused or failed it: tried 2.",
            dials: [
              {
                at_try: 0,
                proxy: "203.0.113.1:1080",
                verdict_ms: 1200,
                outcome: "switched",
                switch_ms: 4,
                reason: "429",
                memory: "remembered spent until 14:05:12 UTC (stated 412 s)",
              },
              {
                at_try: 1,
                proxy: "203.0.113.2:1080",
                verdict_ms: 900,
                outcome: "failed",
                idle_ms: 10,
                reason: "403",
                memory: "remembered blocked for its country until 14:05:12 UTC (300 s)",
              },
            ],
            exits_skipped_by_memory: 4,
            exits_exhausted: "Every exit this request could use in Zen's proxy chain refused or failed it: tried 2.",
          },
        },
      }),
      detailAttempt({
        attempt: 1,
        outcome: "failed",
        error_kind: "unavailable",
        error_message: "No exit in Zen's proxy chain can carry a request right now.",
        params: {
          ladder: {
            tries: [],
            summary: {
              tries: 0,
              statuses_by_code: {},
              keys: 0,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [],
            root_cause: "No exit in Zen's proxy chain can carry a request right now.",
            exits_skipped_by_memory: 3,
            exits_exhausted: "No exit in Zen's proxy chain can carry a request right now.",
          },
        },
      }),
    ],
  }),
  singleTryWithProbe: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "rate_limit",
        error_message: "Rate limited.",
        key_index: 0,
        key_label: "aa...bb",
        params: {
          ladder: {
            tries: [
              {
                source: "upstream",
                key_index: 0,
                key_label: "aa...bb",
                status: 429,
                upstream_ms: 210,
              },
              {
                source: "probe",
                key_index: 0,
                key_label: "aa...bb",
                status: 200,
                upstream_ms: 240,
              },
            ],
            summary: {
              tries: 1,
              probes: 1,
              statuses_by_code: { 429: 1 },
              keys: 1,
              time_upstream_ms: 450,
              time_sleeping_ms: 0,
              time_limiter_ms: 0,
              tries_dropped: 0,
            },
            credentials: [
              {
                key_index: 0,
                key_label: "aa...bb",
                class: "rate_limit",
                benched_for_s: null,
                model: "moonshotai/kimi-k3",
                model_benched_for_s: 60,
                status: 429,
                retry_after: null,
                reason: "429, no Retry-After -- moonshotai/kimi-k3 benched 60s on this key",
              },
            ],
            root_cause: "",
          },
        },
      }),
    ],
  }),
  /* A stream that had already reached the client and then stalled. One
     attempt, no ladder: the panel used to hide itself in exactly this shape,
     which is the only place the truncation is ever said. */
  truncated: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "timeout",
        error_message:
          "Provider 'commandcode/z-ai/glm-5.3-flash' stopped producing output for 180s.",
        params: {
          truncated_after_commit: {
            chars: 1333,
            blocks: 1,
            reason: "timeout",
            stop_reason_sent: "max_tokens",
            ended_cleanly: true,
          },
        },
      }),
    ],
  }),
  /* The one case that still errors: the stream stopped mid tool-call. */
  truncatedTool: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "timeout",
        error_message: "Provider stopped producing output for 180s.",
        params: {
          truncated_after_commit: {
            chars: 902,
            blocks: 2,
            reason: "incomplete_tool_use",
            stop_reason_sent: null,
            ended_cleanly: false,
          },
        },
      }),
    ],
  }),
  /* A message one model started and another finished. There is no seam in the
     stream itself, so this row is the only place the model change is said. */
  continued: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "timeout",
        error_message:
          "Provider 'commandcode/z-ai/glm-5.3-flash' stopped producing output for 180s.",
      }),
      detailAttempt({
        attempt: 1,
        model_ref: "commandcode/Qwen/Qwen3.8-Flash",
        outcome: "succeeded",
        error_kind: null,
        error_message: null,
        params: {
          continuation: {
            resumed_from_model: "commandcode/z-ai/glm-5.3-flash",
            prefix_chars: 1333,
            continued_chars: 412,
            dropped_overlap_chars: 0,
            accepted: true,
          },
        },
      }),
    ],
  }),
  /* The continuation ran but said nothing usable; the reader got the short
     message instead, and the row has to say so rather than claim a rescue. */
  continuedUnusable: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "timeout",
        error_message: "Provider stopped producing output for 180s.",
      }),
      detailAttempt({
        attempt: 1,
        model_ref: "commandcode/Qwen/Qwen3.8-Flash",
        outcome: "failed",
        error_kind: "timeout",
        error_message: "Provider stopped producing output for 180s.",
        params: {
          continuation: {
            resumed_from_model: "commandcode/z-ai/glm-5.3-flash",
            prefix_chars: 1333,
            continued_chars: 0,
            dropped_overlap_chars: 0,
            accepted: false,
          },
        },
      }),
    ],
  }),
  benched: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({ key_index: 0, key_label: "ab...cd" }),
      detailAttempt({
        attempt: 1,
        outcome: "failed",
        key_index: -1,
        key_label: "(no key available)",
      }),
    ],
  }),
  /* A model the chain removed before the request began. The row must say WHY
     -- which mode decided, on what evidence, and how long is left -- not the
     one fixed sentence about consecutive failures every skip used to get. */
  benchReason: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "skipped",
        duration_ms: null,
        error_kind: "ejected",
        error_message:
          "benched: 5 upstream errors in the last 10 attempts (rate_based >= 50%), 22 s left",
        params: {
          bench: {
            mode: "rate_based",
            failures: 5,
            window: 10,
            rate: 0.5,
            last_kind: "upstream",
            last_status: 502,
            remaining_seconds: 22.0,
            since: 8.0,
          },
        },
      }),
      detailAttempt({ attempt: 1, model_ref: "commandcode/kimi-k3" }),
    ],
  }),
  /* 7.105.2: Command Code passed on only `invalid request error trace_id: …`.
     The server parsed the id into params.gateway_trace_id; the row says the
     gateway gave no reason, the host's text stays verbatim, the id copies. */
  gatewayNoReason: driveDetail(gatewayDetailRow()),
  /* The same route refusing WITH a reason: no key, so nothing changes. */
  gatewayWithReason: driveDetail({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        model_ref: "commandcode/deepseek/deepseek-v4.1-flash",
        outcome: "failed",
        error_kind: "model_rejected",
        error_message:
          "Upstream provider COMMANDCODE returned HTTP 400.\n" +
          "Category: invalid_request_error\n" +
          "Mapped message: This model rejected the request.\n\nUpstream error:\n" +
          '{"message":"Invalid schema for function \'Artifact\': is not a \\"regex\\"' +
          ' (request_id: 1b2c3d4e-0000-4000-8000-123456789abc)","type":"invalid_request_error"}',
        params: { ladder: { tries: [], credentials: [], summary: null, root_cause: "" } },
      }),
      detailAttempt({ attempt: 1, model_ref: "custom_agnes/agnes-3.0-flash" }),
    ],
  }),
};

function gatewayDetailRow() {
  return {
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        model_ref: "commandcode/deepseek/deepseek-v4.1-flash",
        outcome: "failed",
        error_kind: "model_rejected",
        error_message:
          "Upstream provider COMMANDCODE returned HTTP 400.\n" +
          "Category: invalid_request_error\n" +
          "Mapped message: This model rejected the request.\n\nUpstream error:\n" +
          '{"message":"{\\"message\\":\\"invalid request error trace_id: ' +
          'b5162a9f0c1d4e2f8a7b6c5d4e3f2a1b\\",\\"type\\":\\"invalid_request_error\\"}\\n",' +
          '"type":"invalid_request_error"}',
        params: { gateway_trace_id: "b5162a9f0c1d4e2f8a7b6c5d4e3f2a1b" },
      }),
      detailAttempt({ attempt: 1, model_ref: "custom_agnes/agnes-3.0-flash" }),
    ],
  };
}

// Click the trace id's Copy button and read what reached the clipboard.
requestDetail.gatewayCopied = await (async () => {
  driveDetail(gatewayDetailRow());
  const clipboard = window.navigator.clipboard;
  const original = clipboard.writeText;
  const written = [];
  clipboard.writeText = (text) => {
    written.push(text);
    return Promise.resolve();
  };
  const button = doc.querySelector("#reqDetailChain .req-chain-traceid button");
  if (button) button.click();
  await new Promise((resolve) => setTimeout(resolve, 20));
  clipboard.writeText = original;
  return { written, label: button ? button.textContent : null };
})();

/* ------------------------------------------------- Models page dialect panel
   Driven directly, because the panel's whole job is to say WHERE a dialect
   came from -- and the three origins cannot all be reached from one fixture
   catalogue. */
function drivePanel(dialect) {
  const node = window.eval(`buildDialectPanel(${JSON.stringify(dialect)})`);
  if (!node) return null;
  return {
    subhead: (node.querySelector(".models-subhead").textContent || "").trim(),
    origin: node.querySelector(".models-dialect-origin")
      ? node.querySelector(".models-dialect-origin").textContent
      : null,
    notes: Array.from(node.querySelectorAll(".models-empty-note")).map((el) =>
      (el.textContent || "").replace(/\s+/g, " ").trim(),
    ),
  };
}

const dialectPanels = {
  default: drivePanel({
    known: true,
    effort_field: "reasoning_effort",
    effort_values: ["high", "low", "medium", "minimal"],
    toggle: false,
    toggle_field: null,
    budget: false,
    budget_field: null,
    off: false,
    adaptive: false,
    origin: "default",
    origin_label: "default OpenAI dialect",
    learned_rejections: [],
  }),
  declared: drivePanel({
    known: true,
    effort_field: null,
    effort_values: null,
    toggle: true,
    toggle_field: "chat_template_kwargs.thinking",
    budget: true,
    budget_field: "reasoning_budget",
    off: true,
    adaptive: false,
    origin: "declared",
    origin_label: "declared by this provider",
    learned_rejections: [],
  }),
  learned: drivePanel({
    known: true,
    effort_field: null,
    effort_values: null,
    toggle: false,
    toggle_field: null,
    budget: false,
    budget_field: null,
    off: false,
    adaptive: false,
    origin: "learned",
    origin_label: "learned from the host's own rejection",
    learned_rejections: [{ field: "reasoning_effort", since: "2026-08-29" }],
  }),
  unknown: drivePanel({ known: false }),
};

// ------------------------------------------------------------------ models
const settle = () => new Promise((resolve) => setTimeout(resolve, 140));
const modelsLink = navLinks.find((link) => link.dataset.view === "models");
const models = { present: Boolean(modelsLink) };
if (modelsLink) {
  modelsLink.click();
  await settle();
  const view = doc.querySelector('.admin-view[data-view="models"]');
  const tree = doc.getElementById("modelsTree");
  const bar = doc.getElementById("modelsBulkBar");
  const panel = doc.getElementById("modelsBulkResult");
  const rows = () => Array.from(tree.querySelectorAll(".models-model-row"));
  const boxes = () => Array.from(tree.querySelectorAll("input.models-select"));
  const flat = (el) => (el.textContent || "").replace(/\s+/g, " ").trim();
  const click = async (el, init) => {
    el.dispatchEvent(new window.MouseEvent("click", { bubbles: true, ...init }));
    await settle();
  };

  models.providerCount = tree.querySelectorAll(".models-provider").length;
  models.collapsedBodies = Array.from(
    tree.querySelectorAll(".models-provider-body"),
  ).filter((body) => body.hidden).length;
  models.rowsWhileCollapsed = rows().length;
  models.viewNodesCollapsed = view.querySelectorAll("*").length;
  models.stickyHeads = tree.querySelectorAll(".models-provider-head").length;
  models.facets = Array.from(doc.querySelectorAll(".models-facet")).map((chip) => [
    flat(chip),
    chip.getAttribute("aria-pressed"),
  ]);

  const firstToggle = tree.querySelector(".models-provider-toggle");
  await click(firstToggle);
  models.rowsAfterOpen = rows().length;
  // 7.78.2: a row whose stated kind is not chat says so.
  models.kindChips = Array.from(tree.querySelectorAll(".models-chip-kind")).map(flat);
  models.moreLabel = flat(tree.querySelector(".models-more"));
  models.selectBoxes = boxes().length;
  models.visibilityReadouts = tree.querySelectorAll(".models-visible-state").length;
  // The row's second checkbox is gone: there is one control and one readout.
  models.readoutInputs = tree.querySelectorAll(
    ".models-visible-state input",
  ).length;
  models.readoutWords = Array.from(
    new Set(
      Array.from(tree.querySelectorAll(".models-visible-word")).map(flat),
    ),
  ).sort();
  models.measuredBadges = tree.querySelectorAll(".models-chip-measured").length;
  models.measuredChips = Array.from(
    tree.querySelectorAll(".models-chip-measured"),
  ).map((chip) => ({ text: flat(chip), title: chip.title || "" }));
  // The Learned column: one chip per stored fact, the stale one marked as
  // such and the disagreement marked as such, plus the refresh readout.
  models.learnedChips = tree.querySelectorAll(".models-chip-learned").length;
  models.learnedStaleChips = tree.querySelectorAll(
    ".models-chip-learned-stale",
  ).length;
  models.learnedDisagreeChips = tree.querySelectorAll(
    ".models-chip-learned-disagree",
  ).length;
  models.learnedFacet = Array.from(doc.querySelectorAll(".models-facet"))
    .map(flat)
    .filter((label) => label.startsWith("Learned"));
  models.refreshReadout = flat(doc.getElementById("modelsRefreshReadout"));

  // --- plain click, then a shift-click range
  await click(boxes()[0]);
  models.afterOneClick = flat(bar);
  await click(boxes()[8], { shiftKey: true });
  models.afterShiftClick = tree.querySelectorAll(".models-model-row.is-selected")
    .length;
  models.barSentence = flat(bar);
  models.barHidden = bar.hidden;

  // --- provider checkbox is tri-state
  const selectAll = tree.querySelector("input.models-select-all");
  models.indeterminateWhenPartial = selectAll.indeterminate;
  selectAll.checked = true;
  selectAll.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();
  models.selectAllChecked = selectAll.checked;
  models.selectAllIndeterminate = selectAll.indeterminate;
  models.selectedAfterSelectAll = flat(bar);
  // 45 of 45 alpha models: the whole-provider glob is offered, not taken.
  const promote = Array.from(bar.querySelectorAll("button")).find((button) =>
    flat(button).startsWith("Hide all as one pattern"),
  );
  models.promoteOffer = promote ? flat(promote) : "";

  // --- a selection survives a filter rebuild
  const filter = doc.getElementById("modelsFilter");
  filter.value = "mo";
  filter.dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 320));
  models.barAfterTyping = flat(bar);
  filter.value = "";
  filter.dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 320));

  // --- Escape clears
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
  );
  await settle();
  models.barHiddenAfterEscape = bar.hidden;

  // --- Shift+ArrowDown extends, Shift+ArrowUp shrinks
  const openToggle = tree.querySelector(".models-provider-toggle");
  if (tree.querySelector(".models-provider-body").hidden) await click(openToggle);
  await click(boxes()[2]);
  const arrow = (key) =>
    doc.activeElement && doc.activeElement.dispatchEvent(
      new window.KeyboardEvent("keydown", { key, shiftKey: true, bubbles: true }),
    );
  boxes()[2].focus();
  arrow("ArrowDown");
  await settle();
  arrow("ArrowDown");
  await settle();
  models.afterArrowDown = tree.querySelectorAll(".models-model-row.is-selected")
    .length;
  arrow("ArrowUp");
  await settle();
  models.afterArrowUp = tree.querySelectorAll(".models-model-row.is-selected")
    .length;

  // --- pointer drag across five rows
  window.eval("clearModelsSelection()");
  await settle();
  const cells = Array.from(tree.querySelectorAll(".models-select-cell"));
  const press = (el, init) =>
    el.dispatchEvent(
      new window.MouseEvent("pointerdown", { bubbles: true, button: 0, ...init }),
    );
  press(cells[10]);
  for (let index = 10; index < 15; index += 1) {
    rows()[index].dispatchEvent(
      new window.MouseEvent("pointerover", { bubbles: true }),
    );
  }
  doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true }));
  await settle();
  models.afterDrag = tree.querySelectorAll(".models-model-row.is-selected").length;

  // --- a drag that starts outside the gutter selects nothing
  window.eval("clearModelsSelection()");
  await settle();
  rows()[20]
    .querySelector(".models-ref")
    .dispatchEvent(
      new window.MouseEvent("pointerdown", { bubbles: true, button: 0 }),
    );
  for (let index = 20; index < 25; index += 1) {
    rows()[index].dispatchEvent(
      new window.MouseEvent("pointerover", { bubbles: true }),
    );
  }
  doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true }));
  await settle();
  models.afterNonGutterDrag = tree.querySelectorAll(
    ".models-model-row.is-selected",
  ).length;
  window.eval("clearModelsSelection()");
  await settle();

  // --- the readout, driven directly: three states, no control in any of them
  const readout = (model) =>
    window.eval(`buildModelsVisibilityState(${JSON.stringify(model)})`);
  const shownState = readout({ model_ref: "beta/a", visible: true, hidden_by: "" });
  const ownState = readout({ model_ref: "beta/b", visible: false, hidden_by: "" });
  const globState = readout({
    model_ref: "beta/c:free",
    visible: false,
    hidden_by: "*:free",
  });
  models.readoutShown = flat(shownState);
  models.readoutOwnHidden = flat(ownState);
  models.readoutGlobHidden = flat(globState);
  models.readoutGlobPattern = flat(
    globState.querySelector(".models-blocked-pattern"),
  );
  models.readoutGlobIsButton =
    globState.querySelector(".models-blocked-pattern").tagName;
  models.readoutGlobAria = globState
    .querySelector(".models-blocked-pattern")
    .getAttribute("aria-label");
  models.readoutsHaveNoInput =
    [shownState, ownState, globState].every(
      (node) => node.querySelectorAll("input").length === 0,
    );
  // Clicking the pattern offers the one edit that would free the row.
  const patternButton = globState.querySelector(".models-blocked-pattern");
  await click(patternButton);
  models.patternOffer = flat(patternButton);

  // --- one row, through the one write path there is
  const soloRef = rows()[1].dataset.ref;
  models.soloWordBefore = flat(rows()[1].querySelector(".models-visible-word"));
  BULK_RESULT.action = "hide";
  BULK_RESULT.scope = "selection";
  BULK_RESULT.provider_id = null;
  BULK_RESULT.wrote_glob = null;
  BULK_RESULT.removed_patterns = [];
  BULK_RESULT.honored_count = 1;
  BULK_RESULT.unhonored_count = 0;
  BULK_RESULT.results = [
    { model_ref: soloRef, visible: false, honored: true, hidden_by: "" },
  ];
  BULK_RESULT.visibility = { allow: [], deny: ["*:free", soloRef] };
  await click(boxes()[1]);
  models.soloBarLabels = Array.from(bar.querySelectorAll("button")).map(flat);
  fetchCalls.length = 0;
  fetchBodies.length = 0;
  const hideOne = Array.from(bar.querySelectorAll("button")).find((button) =>
    flat(button).startsWith("Hide 1 selected"),
  );
  if (hideOne) await click(hideOne);
  models.soloBulkCalls = fetchCalls.filter((path) =>
    path.endsWith("/visibility/bulk"),
  ).length;
  models.soloToggleCalls = fetchCalls.filter((path) =>
    path.endsWith("/visibility/toggle"),
  ).length;
  models.soloRefetches = fetchCalls.filter(
    (path) => path === "/admin/api/model-admin",
  ).length;
  models.soloBody = fetchBodies.find((entry) =>
    entry.path.endsWith("/visibility/bulk"),
  );
  const soloRow = rows().find((row) => row.dataset.ref === soloRef);
  models.soloWordAfter = flat(soloRow.querySelector(".models-visible-word"));
  models.soloHeadAfter = flat(
    tree.querySelector('.models-provider[data-provider="alpha"] .models-chip-hidden'),
  );

  // --- a single write a glob overrules leaves the explanation in the row
  const blockedRef = rows()[2].dataset.ref;
  BULK_RESULT.honored_count = 0;
  BULK_RESULT.unhonored_count = 1;
  BULK_RESULT.results = [
    {
      model_ref: blockedRef,
      visible: false,
      honored: false,
      blocked_by: "*:free",
      hidden_by: "*:free",
    },
  ];
  window.eval("clearModelsSelection()");
  await settle();
  await click(boxes()[2]);
  const hideBlocked = Array.from(bar.querySelectorAll("button")).find((button) =>
    flat(button).startsWith("Hide 1 selected"),
  );
  if (hideBlocked) await click(hideBlocked);
  const blockedRow = rows().find((row) => row.dataset.ref === blockedRef);
  models.blockedRowText = flat(blockedRow.querySelector(".models-visible-state"));
  models.blockedRowPattern = flat(
    blockedRow.querySelector(".models-blocked-pattern"),
  );
  // Dismiss the panel: the row keeps saying it, which the toast never did.
  const dismiss = Array.from(panel.querySelectorAll("button")).find(
    (button) => flat(button) === "Dismiss",
  );
  if (dismiss) await click(dismiss);
  models.blockedRowSurvivesDismiss = flat(
    blockedRow.querySelector(".models-blocked-pattern"),
  );

  // --- the migration is previewed, and the preview is not a write
  fetchBodies.length = 0;
  await click(doc.getElementById("modelsMigrateGlobs"));
  models.migrateBody = fetchBodies.find((entry) =>
    entry.path.endsWith("/visibility/migrate-globs"),
  );
  models.migrateText = flat(panel);
  models.migrateOffersWrite = Array.from(panel.querySelectorAll("button")).some(
    (button) => flat(button).startsWith("Write the"),
  );

  BULK_RESULT.action = "hide";
  BULK_RESULT.scope = "provider";
  BULK_RESULT.provider_id = "alpha";
  BULK_RESULT.wrote_glob = "alpha/*";
  BULK_RESULT.visibility = { allow: [], deny: ["alpha/*"] };
  window.eval("clearModelsSelection()");
  await settle();

  // --- Hide all: one request, no refs, no refetch
  BULK_RESULT.results = MODEL_ADMIN_PAGE.providers[0].models.map((model) => ({
    model_ref: model.model_ref,
    visible: false,
    honored: true,
    hidden_by: "alpha/*",
  }));
  BULK_RESULT.honored_count = BULK_RESULT.results.length;
  BULK_RESULT.unhonored_count = 0;
  fetchCalls.length = 0;
  fetchBodies.length = 0;
  const hideAll = Array.from(
    tree.querySelectorAll(".models-provider-bulk button"),
  ).find((button) => flat(button) === "Hide all");
  await click(hideAll);
  // 45 models is under the 200-row confirm step, so this lands directly.
  models.bulkCalls = fetchCalls.filter((path) => path.endsWith("/visibility/bulk"))
    .length;
  models.catalogueRefetches = fetchCalls.filter(
    (path) => path === "/admin/api/model-admin",
  ).length;
  models.bulkBody = fetchBodies.find((entry) =>
    entry.path.endsWith("/visibility/bulk"),
  );
  models.resultText = flat(panel);
  models.hasUndo = Array.from(panel.querySelectorAll("button")).some(
    (button) => flat(button) === "Undo",
  );

  // --- a partly overruled result names the pattern once
  BULK_RESULT.results = MODEL_ADMIN_PAGE.providers[0].models.map((model, index) => ({
    model_ref: model.model_ref,
    visible: index < 12,
    honored: index >= 12,
    blocked_by: index < 12 ? "*:free" : undefined,
  }));
  BULK_RESULT.honored_count = 33;
  BULK_RESULT.unhonored_count = 12;
  const showAll = Array.from(
    tree.querySelectorAll(".models-provider-bulk button"),
  ).find((button) => flat(button) === "Show all");
  await click(showAll);
  models.partialText = flat(panel);
  models.patternMentions = (models.partialText.match(/\*:free/g) || []).length;

  // --- undo posts the previous pair and then goes away
  fetchBodies.length = 0;
  const undo = Array.from(panel.querySelectorAll("button")).find(
    (button) => flat(button) === "Undo",
  );
  if (undo) await click(undo);
  models.undoBody = fetchBodies.find(
    (entry) => entry.path === "/admin/api/model-admin/visibility",
  );
  models.undoGoneAfterUse = !Array.from(panel.querySelectorAll("button")).some(
    (button) => flat(button) === "Undo",
  );

  // --- a filtered Hide all sends the refs it can see
  filter.value = "model-1";
  filter.dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 320));
  fetchBodies.length = 0;
  const narrowedHide = Array.from(
    tree.querySelectorAll(".models-provider-bulk button"),
  ).find((button) => flat(button) === "Hide all");
  await click(narrowedHide);
  models.filteredBody = fetchBodies.find((entry) =>
    entry.path.endsWith("/visibility/bulk"),
  );
  filter.value = "";
  filter.dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 320));

  // --- facets
  const hiddenFacet = Array.from(doc.querySelectorAll(".models-facet")).find(
    (chip) => flat(chip).startsWith("Hidden"),
  );
  await click(hiddenFacet);
  models.hiddenFacetSummary = flat(doc.getElementById("modelsTreeSummary"));
  const overridden = Array.from(doc.querySelectorAll(".models-facet")).find(
    (chip) => flat(chip).startsWith("Overridden"),
  );
  await click(overridden);
  models.overriddenSummary = flat(doc.getElementById("modelsTreeSummary"));
  const all = Array.from(doc.querySelectorAll(".models-facet")).find(
    (chip) => flat(chip).startsWith("All"),
  );
  await click(all);

  // --- select all matches across providers
  filter.value = "model-01";
  filter.dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 320));
  const selectMatches = doc.querySelector(".models-select-matches");
  models.selectMatchesLabel = selectMatches ? flat(selectMatches) : "";
  if (selectMatches) await click(selectMatches);
  models.crossProviderSelection = flat(bar);
  filter.value = "";
  filter.dispatchEvent(new window.Event("input", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 320));
  window.eval("clearModelsSelection()");
  await settle();

  models.toggledByHidden =
    bar.hasAttribute("hidden") && panel.getAttribute("style") === null;
  const modelSummary = tree.querySelector(".models-model > summary");
  if (modelSummary) modelSummary.click();
  await settle();
  models.openBodies = tree.querySelectorAll(".models-readouts").length;
  models.viewNodesOneProviderOpen = view.querySelectorAll("*").length;

  /* --- the two preference controls, drawn per capability shape.
     Built directly rather than by opening six rows: the editor is a pure
     function of (scope, key, row, editable, preferences), and what is under
     test is the drawing rule, not the disclosure. Since 7.101.0 each one is a
     row of the model's one table, its default under its control. */
  const describeEditor = (scope, key, row, preferences, editable = []) => {
    const form = window.eval("buildOverrideEditor")(
      scope,
      key,
      row,
      editable,
      preferences,
    );
    const rowFor = (field) => form.querySelector(`tr[data-field="${field}"]`);
    const reasoningRow = rowFor("reasoning_preference");
    const outputRow = rowFor("max_output_tokens");
    const select = reasoningRow
      ? reasoningRow.querySelector("select.models-override-value")
      : null;
    const number = outputRow ? outputRow.querySelector("input.models-override-value") : null;
    const notesOf = (tr) =>
      tr
        ? Array.from(tr.querySelectorAll(".models-preference-note")).map(flat).join(" ")
        : "";
    const defaultsOf = (tr) =>
      tr ? Array.from(tr.querySelectorAll(".models-fields-default")).map(flat) : [];
    return {
      heads: Array.from(form.querySelectorAll("thead th")).map(flat),
      groups: Array.from(form.querySelectorAll("tbody.models-fields-group")).map(
        (tbody) => tbody.dataset.group,
      ),
      groupHeads: Array.from(form.querySelectorAll(".models-fields-grouphead th")).map(flat),
      fields: Array.from(form.querySelectorAll("tr[data-field]")).map(
        (tr) => tr.dataset.field,
      ),
      defaults: { reasoning: defaultsOf(reasoningRow), output: defaultsOf(outputRow) },
      options: select
        ? Array.from(select.options).map((option) => [
            option.value,
            option.disabled,
            option.title || "",
          ])
        : [],
      selectValue: select ? select.value : "",
      selectDisabled: select ? select.disabled : null,
      notes: [notesOf(reasoningRow), notesOf(outputRow)],
      numberMax: number ? number.getAttribute("max") : null,
      numberType: number ? number.type : "",
      modes: Array.from(form.querySelectorAll("select.models-override-mode")).map(
        (mode) => mode.value,
      ),
      valueDisabledWhileInherit: select ? select.disabled : null,
    };
  };
  const alpha = MODEL_ADMIN_PAGE.providers[0];
  /* A model's one table (7.101.0) for a given capability record: what 7.100.0
     drew as the separate "What MCC knows about this model" panel is its
     read-only rows, drawn by the same row builder. */
  const fieldsTable = (capabilities, model) =>
    window.eval("buildOverrideEditor")(
      "model",
      model.model_ref,
      {},
      [],
      model.preferences,
      capabilities,
      model,
    );
  // The 7.100.0 call shape, (capabilities, labels, model), kept for the
  // captures below; the labels are the page's own, read by the table.
  const capabilityPanel = (capabilities, _labels, model) =>
    fieldsTable(capabilities, model);

  /* --- the wire surface row (6.74.0) and its override control (7.33.0).
     Built directly for the same reason the preference editors above are: the
     table is a pure function of its inputs, and what is under test is which
     surfaces it offers -- only the ones the host declares -- not the
     disclosure that reveals it. */
  const describeSurfacePanel = (model) => {
    const panel = fieldsTable(model.capabilities, model);
    const editor = panel.querySelector(".models-surface-override");
    const select = panel.querySelector("select.models-surface-select");
    return {
      rows: Array.from(panel.querySelectorAll("tr th")).map(flat),
      hasEditor: Boolean(editor),
      head: editor ? flat(editor.querySelector(".models-subhead")) : "",
      options: select
        ? Array.from(select.options).map((option) => option.value)
        : [],
      selected: select ? select.value : "",
    };
  };
  models.surfaceMultiDoor = describeSurfacePanel(alpha.models[6]);
  models.surfaceSingleDoor = describeSurfacePanel(alpha.models[0]);

  /* --- what the provider's own list says the model is (7.79.0): three rows
     drawn by the panel's one row builder, each with its badge and rung. Built
     from a capability record directly, as the surface rows above are. */
  const declaredPanel = capabilityPanel(
    {
      declared_modalities: {
        value: "image, text → text",
        source: "provider",
        source_label: "provider /models",
        approximate: false,
        tier: 1,
        tier_label: "provider /models, exact id",
        inputs: ["image", "text"],
        outputs: ["text"],
      },
      declared_type: {
        value: "chat",
        source: "provider",
        source_label: "provider /models",
        approximate: false,
        tier: 1,
        tier_label: "provider /models, exact id",
      },
      declared_endpoints: {
        value: null,
        source: "unknown",
        source_label: "unknown",
        approximate: false,
        tier: null,
        tier_label: null,
      },
    },
    MODEL_ADMIN_PAGE.source_labels || {},
    alpha.models[0],
  );
  models.declaredRows = Array.from(declaredPanel.querySelectorAll("tr")).map(
    (row) => Array.from(row.children).map(flat),
  );

  /* --- which rung stated the kind (7.80.0): one "kind" row per panel, drawn
     from the row's `kind` by the same row builder, with the rung as its note
     and the badge class of the source that stated it. */
  const kindRow = (kind) => {
    const panel = capabilityPanel(
      alpha.models[0].capabilities,
      MODEL_ADMIN_PAGE.source_labels || {},
      { ...alpha.models[0], kind },
    );
    const row = Array.from(panel.querySelectorAll("tr")).find(
      (tr) => flat(tr.querySelector("th")) === "kind",
    );
    if (!row) return null;
    const badge = row.querySelector(".models-source");
    return {
      cells: Array.from(row.children).map(flat),
      badgeClass: badge ? badge.className : "",
    };
  };
  models.kindRows = {
    providerList: kindRow({
      kinds: ["chat", "asr"],
      labels: ["Chat", "Transcription"],
      source: "provider_listing",
      source_label: "the provider's model list",
      tier: "provider /models, exact id",
      approximate: false,
    }),
    providerWords: kindRow({
      kinds: ["image"],
      labels: ["Image"],
      source: "provider_words",
      source_label: "the provider's model type or endpoints",
      tier: "provider /models, tag stripped",
      approximate: false,
    }),
    voted: kindRow({
      kinds: ["chat"],
      labels: ["Chat"],
      source: "models_dev",
      source_label: "models.dev modalities",
      tier: "cross-provider, exact id",
      approximate: true,
    }),
    unknown: kindRow({
      kinds: null,
      labels: [],
      source: null,
      source_label: null,
      tier: null,
      approximate: false,
    }),
  };

  /* --- OpenRouter's live list (7.84.0): its badge, its three rows, and a
     second statement drawn beside an answer it does not override. */
  const livePanel = capabilityPanel(
    {
      supports_vision: {
        value: true,
        source: "models_dev",
        source_label: "models.dev",
        approximate: false,
        tier: 3,
        tier_label: "models.dev bucket, exact id",
        also_stated: {
          value: false,
          source: "openrouter_live",
          source_label: "OpenRouter live",
          tier: null,
          tier_label: "OpenRouter live, exact id",
        },
      },
      cache_read_price: {
        value: 0.05,
        source: "openrouter_live",
        source_label: "OpenRouter live",
        approximate: false,
        tier: null,
        tier_label: "OpenRouter live, exact id",
        note: "OpenRouter live, exact id (vendor/model). From OpenRouter's own live model list.",
      },
      description: {
        value: "A model.",
        source: "openrouter_live",
        source_label: "OpenRouter live",
        approximate: false,
        tier: null,
        tier_label: "OpenRouter live, exact id",
      },
      knowledge_cutoff: {
        value: null,
        source: "unknown",
        source_label: "unknown",
        approximate: false,
        tier: null,
        tier_label: null,
      },
      listed_on_openrouter: {
        value: "2026-02-11",
        source: "openrouter_live",
        source_label: "OpenRouter live",
        approximate: false,
        tier: null,
        tier_label: "OpenRouter live, exact id",
        note: "The day OpenRouter added it to its list -- not the model's release date.",
      },
    },
    MODEL_ADMIN_PAGE.source_labels || {},
    {
      ...alpha.models[0],
      kind: {
        kinds: ["chat", "asr"],
        labels: ["Chat", "Transcription"],
        source: "models_dev",
        source_label: "models.dev modalities",
        tier: "models.dev bucket, exact id",
        approximate: false,
        also_stated: {
          kinds: ["chat"],
          labels: ["Chat"],
          source: "openrouter_live",
          source_label: "OpenRouter's live model list",
          tier: "OpenRouter live, exact id",
          approximate: false,
        },
      },
    },
  );
  models.liveRows = Array.from(livePanel.querySelectorAll("tr")).map((row) => ({
    cells: Array.from(row.children).map(flat),
    badge: (row.querySelector(".models-source") || { className: "" }).className,
  }));

  /* --- publication, retirement, cutoff and description (7.85.0), each
     badged with its rung, and LiteLLM's map as a kind and endpoints source. */
  const datesPanel = capabilityPanel(
    {
      declared_endpoints: {
        value: ["/v1/chat/completions"],
        source: "litellm",
        source_label: "LiteLLM model map",
        approximate: false,
        tier: null,
        tier_label: "LiteLLM, prefixed key (novita/acme/model)",
        note: "LiteLLM's model map lists these endpoints.",
      },
      description: {
        value: "OpenRouter's words.",
        source: "openrouter_live",
        source_label: "OpenRouter live",
        approximate: false,
        tier: null,
        tier_label: "OpenRouter live, exact id",
        also_stated: {
          value: "The provider's own words.",
          source: "provider",
          source_label: "provider /models",
          tier: 1,
          tier_label: "provider /models, exact id",
        },
      },
      knowledge_cutoff: {
        value: "2025-06",
        source: "models_dev",
        source_label: "models.dev",
        approximate: false,
        tier: 3,
        tier_label: "models.dev bucket, exact id",
      },
      published_at: {
        value: "2026-08-26",
        source: "provider",
        source_label: "provider /models",
        approximate: false,
        tier: 1,
        tier_label: "provider /models, exact id",
        note: "The day the provider's own model list says it published this model.",
      },
      retires_at: {
        value: "2026-06-17",
        source: "litellm",
        source_label: "LiteLLM model map",
        approximate: false,
        tier: null,
        tier_label: "LiteLLM, prefixed key (novita/acme/model)",
        note: "LiteLLM's model map lists this deprecation day.",
      },
    },
    MODEL_ADMIN_PAGE.source_labels || {},
    {
      ...alpha.models[0],
      kind: {
        kinds: ["chat", "asr"],
        labels: ["Chat", "Transcription"],
        source: "litellm",
        source_label: "LiteLLM's model map",
        tier: "LiteLLM, prefixed key (novita/acme/model)",
        approximate: false,
      },
    },
  );
  models.datesRows = Array.from(datesPanel.querySelectorAll("tr")).map((row) => ({
    cells: Array.from(row.children).map(flat),
    badge: (row.querySelector(".models-source") || { className: "" }).className,
  }));

  /* --- "Everything known" (7.86.0): fetched once, on the first open; the
     used, differing and unread statements marked; each source's row listed
     path by path; a failed load retried on the next open. */
  {
    const KNOWLEDGE = {
      model_ref: "novita/acme/model",
      sources: [
        { id: "provider_list", label: "provider's own list", as_of: "2026-10-09T10:00:00+00:00" },
        { id: "openrouter_live", label: "OpenRouter live", as_of: null },
        { id: "models_dev_bucket", label: "models.dev, own bucket", as_of: null },
        { id: "models_dev_vote", label: "models.dev, cross-provider vote", as_of: null },
        { id: "litellm", label: "LiteLLM model map", as_of: null },
      ],
      fields: [
        {
          key: "description",
          label: "description",
          used: { value: "Novita's words.", source: "provider", source_label: "provider /models" },
          used_value: "Novita's words.",
          used_source: "provider_list",
          statements: [
            { source: "provider_list", rung: null, value: "Novita's words.", consulted: true, note: null, as_of: null, used: true, agrees_with_used: true },
            { source: "openrouter_live", rung: "OpenRouter live, exact id (acme/model)", value: "OpenRouter's words.", consulted: true, note: null, as_of: null, used: false, agrees_with_used: false },
          ],
        },
        {
          key: "input_price",
          label: "input price (USD / 1M)",
          used: { value: 0.3, source: "provider", source_label: "provider /models" },
          used_value: 0.3,
          used_source: "provider_list",
          statements: [
            { source: "provider_list", rung: null, value: 0.3, consulted: true, note: null, as_of: null, used: true, agrees_with_used: true },
            { source: "models_dev_vote", rung: "cross-provider, exact id", value: 0.5, consulted: false, note: "not read for this provider", as_of: null, used: false, agrees_with_used: false },
          ],
        },
      ],
      rows: [
        {
          source: "provider_list",
          source_label: "provider's own list",
          key: "acme/model",
          match: "exact id; as the last sweep read it",
          as_of: null,
          consulted: true,
          row: { id: "acme/model", architecture: { tokenizer: "Other" }, tags: ["chat"] },
        },
        {
          source: "models_dev_vote",
          source_label: "models.dev, cross-provider vote",
          key: "one/acme/model",
          match: "cross-provider, exact id",
          as_of: null,
          consulted: false,
          row: { id: "acme/model", cost: { input: 0.5 } },
        },
      ],
    };
    const realFetch = window.fetch;
    const knowledgeUrls = [];
    let failNext = false;
    window.fetch = async (url, options) => {
      if (!String(url).startsWith("/admin/api/models/knowledge")) {
        return realFetch(url, options);
      }
      knowledgeUrls.push(String(url));
      if (failNext) {
        failNext = false;
        return {
          ok: false,
          status: 503,
          statusText: "Service Unavailable",
          json: async () => ({ detail: "busy" }),
          text: async () => "",
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => JSON.parse(JSON.stringify(KNOWLEDGE)),
        text: async () => "",
      };
    };
    // jsdom fires the element's own "toggle" event when ``open`` changes, as
    // a browser does; nothing is dispatched by hand.
    const toggle = async (details, open) => {
      details.open = open;
      await new Promise((resolve) => setTimeout(resolve, 40));
    };
    try {
      const details = window.eval("buildKnowledgeDisclosure")({
        model_ref: "novita/acme/model",
      });
      doc.body.appendChild(details);
      const fetchedClosed = knowledgeUrls.length;
      await toggle(details, true);
      await toggle(details, false);
      await toggle(details, true);
      const table = details.querySelector(".models-knowledge-table");
      models.knowledge = {
        summary: flat(details.querySelector("summary")),
        fetchedClosed,
        urls: knowledgeUrls.slice(),
        header: Array.from(table.querySelectorAll("tr")[0].children).map(flat),
        rows: Array.from(table.querySelectorAll("tr"))
          .slice(1)
          .map((row) => Array.from(row.children).map(flat)),
        usedCells: Array.from(table.querySelectorAll(".models-knowledge-used")).map(flat),
        differsCells: Array.from(table.querySelectorAll(".models-knowledge-differs")).map(flat),
        unreadCells: Array.from(table.querySelectorAll("td .models-knowledge-unread")).map(flat),
        titles: Array.from(table.querySelectorAll(".models-knowledge-cell")).map((cell) => cell.title),
        rowSummaries: Array.from(
          details.querySelectorAll(".models-knowledge-row-summary"),
        ).map(flat),
        unreadRows: details.querySelectorAll("details.models-knowledge-row.models-knowledge-unread").length,
        firstRowPaths: Array.from(
          details.querySelectorAll(".models-knowledge-row-table")[0].querySelectorAll("tr"),
        ).map((row) => Array.from(row.children).map(flat)),
      };
      // A failed load says so, and the next open asks again.
      const failing = window.eval("buildKnowledgeDisclosure")({ model_ref: "a/b" });
      doc.body.appendChild(failing);
      failNext = true;
      await toggle(failing, true);
      models.knowledge.failedText = flat(failing.querySelector(".models-knowledge-body"));
      await toggle(failing, false);
      await toggle(failing, true);
      models.knowledge.retriedTable = Boolean(
        failing.querySelector(".models-knowledge-table"),
      );
      models.knowledge.totalFetches = knowledgeUrls.length;
      details.remove();
      failing.remove();
    } finally {
      window.fetch = realFetch;
    }
  }

  models.preferences = {};
  [0, 1, 2, 3, 4, 5, 6].forEach((index) => {
    const model = alpha.models[index];
    models.preferences[index] = describeEditor(
      "model",
      model.model_ref,
      model.override,
      model.preferences,
    );
  });
  models.providerPreferences = describeEditor(
    "provider",
    alpha.provider_id,
    alpha.override,
    alpha.preferences,
  );
  // With a body parameter, so the three override groups are all drawn.
  models.preferencesWithGrid = describeEditor(
    "model",
    alpha.models[0].model_ref,
    alpha.models[0].override,
    alpha.models[0].preferences,
    ["temperature"],
  );

  /* --- the context-window row (7.87.0): model rows only, three states, no
     upper bound, and the extracted window with its rung beside the box. */
  const LADDER_WINDOW = {
    value: 524288,
    source: "provider_or_models_dev",
    source_label: "provider /models or models.dev",
    tier: null,
    tier_label: null,
  };
  const OPERATOR_WINDOW = (value) => ({
    value,
    source: "operator",
    source_label: "operator override",
    approximate: false,
    reference: false,
    tier: null,
    tier_label: null,
    note: "Your number from this model's override row.",
    also_stated: LADDER_WINDOW,
  });
  const describeContextRow = (scope, row, capabilities) => {
    const form = window.eval("buildOverrideEditor")(
      scope,
      "custom_agnes/agnes-3.0-flash",
      row,
      [],
      alpha.models[0].preferences,
      capabilities,
    );
    const box = form.querySelector('input[aria-label="context window"]');
    const line = box ? box.closest("tr") : null;
    const save = form.querySelector(".models-actions button");
    const status = form.querySelector(".models-actions .models-status");
    const described = {
      present: Boolean(box),
      field: line ? line.dataset.field : "",
      group: line ? line.closest("tbody").dataset.group : "",
      label: line ? flat(line.querySelector(".models-override-name")) : "",
      fileKey: line ? flat(line.querySelector(".models-fields-key")) : "",
      mode: line ? line.querySelector("select.models-override-mode").value : "",
      value: box ? box.value : "",
      max: box ? box.getAttribute("max") : null,
      cells: line ? Array.from(line.children).slice(0, 3).map(flat) : [],
      forced: line ? line.classList.contains("is-forced") : null,
      defaults: line
        ? Array.from(line.querySelectorAll(".models-fields-default")).map(flat)
        : [],
      note: line ? flat(line.querySelector(".models-preference-note")) : "",
      // The two numbers that bound a model share the Limits group: the
      // window first, the output limit straight after it.
      next:
        line && line.nextElementSibling
          ? line.nextElementSibling.dataset.field || ""
          : "",
      refused: "",
    };
    if (box && save && status) {
      line.querySelector("select.models-override-mode").value = "value";
      box.disabled = false;
      box.value = "1.5";
      save.click();
      described.refused = flat(status);
    }
    return described;
  };
  models.contextWindow = {
    ladder: describeContextRow("model", {}, { context_length: LADDER_WINDOW }),
    forced: describeContextRow(
      "model",
      { context_length: { state: "value", value: 1000000 } },
      { context_length: OPERATOR_WINDOW(1000000) },
    ),
    unknown: describeContextRow(
      "model",
      { context_length: { state: "unset", value: null } },
      { context_length: OPERATOR_WINDOW(null) },
    ),
    nothing: describeContextRow("model", {}, {
      context_length: { value: null, source: "unknown", source_label: "unknown" },
    }),
    provider: describeContextRow("provider", {}, undefined),
  };
  const contextPanel = capabilityPanel(
    { context_length: OPERATOR_WINDOW(1000000) },
    MODEL_ADMIN_PAGE.source_labels || {},
    alpha.models[0],
  );
  const contextRow = contextPanel.querySelector('tr[data-field="context_length"]');
  models.contextWindowPanel = contextRow
    ? {
        cells: Array.from(contextRow.children).map(flat),
        badge: (contextRow.querySelector(".models-source") || { className: "" })
          .className,
      }
    : null;

  /* ==================================================================
     8.12.1 (MODELS-VISIBILITY). Everything below drives the four defects
     the user reported and the four responsiveness fixes that ship with
     them. It runs LAST in this block so no earlier capture sees the
     provider it appends or the bar state it leaves behind.
     ================================================================== */

  // --- the receipt asks the browser to bring it into view. jsdom has no
  //     layout engine and no scrollIntoView, so the call is recorded: "the
  //     page asked for it" is the only claim a DOM can make about position.
  //     Chained onto the harness's own recorder rather than replacing it --
  //     the Guide-link capture reads `scrolledTo`, and a stub that swallowed
  //     every call would make that test fail for the wrong reason.
  const scrollCalls = [];
  const previousScrollStub = window.Element.prototype.scrollIntoView;
  window.Element.prototype.scrollIntoView = function scrollIntoView(options) {
    scrollCalls.push({
      id: this.id || null,
      className: this.className || "",
      block: options && options.block ? options.block : null,
    });
    if (typeof previousScrollStub === "function") {
      previousScrollStub.call(this, options);
    }
  };

  /* --- THE BRICK, part 1: a press over a >=200-model provider writes ONCE.
     The gate that used to sit in runModelsBulk armed itself on
     `button.dataset.confirming`, which renderModelsBulkBar() destroys and
     rebuilds on every selection change -- so a press, a row click and a
     second press produced zero requests, forever. The provider is appended
     here rather than to the shared fixture so the three-provider captures
     above stay exactly what they were. */
  const bigProvider = {
    provider_id: "delta",
    label: "Gamma",
    configured: true,
    hidden_count: 0,
    models: Array.from({ length: 250 }, (_unused, index) => {
      const ref = `delta/model-${String(index).padStart(3, "0")}`;
      return {
        ...JSON.parse(JSON.stringify(MODEL_ADMIN_PAGE.providers[0].models[0])),
        model_ref: ref,
        visible: false,
        hidden_by: "",
        configured: false,
      };
    }),
  };
  // `modelsState.data` IS this object: the route stub hands back the fixture
  // itself, so appending here appends to what the page reads.
  MODEL_ADMIN_PAGE.providers.push(bigProvider);
  window.eval("renderModelsTree()");
  await settle();
  const deltaNode = tree.querySelector('.models-provider[data-provider="delta"]');
  models.bigProviderModels = bigProvider.models.length;
  const deltaShowAll = Array.from(
    deltaNode.querySelectorAll(".models-provider-bulk button"),
  ).find((button) => flat(button) === "Show all");
  BULK_RESULT.action = "show";
  BULK_RESULT.scope = "provider";
  BULK_RESULT.provider_id = "delta";
  BULK_RESULT.wrote_glob = null;
  BULK_RESULT.removed_patterns = [];
  BULK_RESULT.results = bigProvider.models.map((model) => ({
    model_ref: model.model_ref,
    visible: true,
    honored: true,
    hidden_by: "",
  }));
  BULK_RESULT.honored_count = BULK_RESULT.results.length;
  BULK_RESULT.unhonored_count = 0;
  BULK_RESULT.visibility = { allow: [], deny: [] };
  fetchCalls.length = 0;
  fetchBodies.length = 0;
  scrollCalls.length = 0;
  await click(deltaShowAll);
  models.bigAffected = bigProvider.models.length;
  models.bigBulkCalls = fetchCalls.filter((path) =>
    path.endsWith("/visibility/bulk"),
  ).length;
  models.bigBody = fetchBodies.find((entry) =>
    entry.path.endsWith("/visibility/bulk"),
  );
  models.bigRowsShown = bigProvider.models.filter((model) => model.visible)
    .length;
  models.bigReceipt = flat(panel);
  models.receiptScroll = scrollCalls.filter(
    (call) => call.id === "modelsBulkResult",
  );

  /* --- THE BRICK, part 1b: the confirm trap itself. Arm the old gate's
     shape by pressing, changing the selection (which rebuilds the bar) and
     pressing again -- exactly what the user did. One write, not zero. */
  BULK_RESULT.action = "hide";
  BULK_RESULT.scope = "provider";
  BULK_RESULT.provider_id = "delta";
  BULK_RESULT.results = bigProvider.models.map((model) => ({
    model_ref: model.model_ref,
    visible: false,
    honored: true,
    hidden_by: "delta/*",
  }));
  BULK_RESULT.honored_count = BULK_RESULT.results.length;
  BULK_RESULT.wrote_glob = "delta/*";
  BULK_RESULT.visibility = { allow: [], deny: ["delta/*"] };
  window.eval("clearModelsSelection()");
  await settle();
  const deltaHideAll = () =>
    Array.from(
      tree.querySelectorAll('.models-provider[data-provider="delta"] .models-provider-bulk button'),
    ).find((button) => flat(button) === "Hide all");
  fetchCalls.length = 0;
  // Guarded rather than assumed: on a tree that still carries the label-flip
  // gate the button's text has changed to "<label> <N> -- confirm" by the time
  // the second lookup runs, so the find returns nothing. That IS the defect,
  // and the capture below records it as a write that never happened.
  const firstHide = deltaHideAll();
  if (firstHide) await click(firstHide);
  // A selection change between the presses: this is what rebuilt the bar and
  // destroyed the armed state.
  const deltaBox = tree.querySelector(
    '.models-provider[data-provider="delta"] input.models-select-all',
  );
  if (deltaBox) {
    deltaBox.checked = true;
    deltaBox.dispatchEvent(new window.Event("change", { bubbles: true }));
    await settle();
  }
  const secondHide = deltaHideAll();
  if (secondHide) await click(secondHide);
  models.trapBulkCalls = fetchCalls.filter((path) =>
    path.endsWith("/visibility/bulk"),
  ).length;
  models.trapRowsHidden = bigProvider.models.filter((model) => !model.visible)
    .length;
  window.eval("clearModelsSelection()");
  await settle();

  /* --- THE BRICK, part 2: one bad provider costs one card, not the page.
     A throw inside the provider build used to leave #modelsTree empty --
     no rows, no provider checkboxes, no Show all / Hide all / Invert -- and
     modelsState.data was already set, so the guard refused to repaint it for
     the rest of the document's life. */
  const originalBuild = window.buildModelsProviderNode;
  let buildThrows = 0;
  window.buildModelsProviderNode = function buildModelsProviderNode(
    provider,
    list,
    autoOpen,
  ) {
    if (provider.provider_id === "alpha" && buildThrows++ === 0) {
      throw new Error("one malformed provider row in the payload");
    }
    return originalBuild(provider, list, autoOpen);
  };
  // A tree WITH the per-provider catch keeps drawing; one without it throws
  // out of the whole render, which is the defect this capture records.
  try {
    window.eval("renderModelsTree()");
  } catch (error) {
    models.skipRenderThrew = String(error.message);
  }
  await settle();
  models.failedProviderCard = flat(
    tree.querySelector("[data-failed-provider]") || { textContent: "" },
  );
  models.providersAfterSkip = tree.querySelectorAll(".models-provider").length;
  models.providerBulkButtonsAfterSkip = tree.querySelectorAll(
    ".models-provider-bulk button",
  ).length;
  models.providerBoxesAfterSkip = tree.querySelectorAll(
    "input.models-select-all",
  ).length;
  models.rowsAfterSkip = rows().length;
  window.buildModelsProviderNode = originalBuild;
  window.eval("renderModelsTree()");
  await settle();

  /* --- THE BRICK, part 2b: a throw OUTSIDE the provider loop empties the
     tree. The page must recover on the next visit, without a document
     reload: the payload is not kept as "loaded" over a tree that never drew. */
  const originalSummary = window.renderModelsTreeSummary;
  let summaryThrows = 0;
  window.renderModelsTreeSummary = function renderModelsTreeSummary(...args) {
    if (summaryThrows++ === 0) {
      throw new Error("one transient failure while drawing the summary");
    }
    return originalSummary.apply(this, args);
  };
  fetchCalls.length = 0;
  const forced = await window.eval("loadModelsView(true)");
  await settle();
  models.emptyTreeAfterThrow = tree.children.length;
  models.emptyTreeStatus = flat(doc.getElementById("modelsTreeStatus"));
  models.forcedLoadReturned = forced;
  window.renderModelsTreeSummary = originalSummary;
  const recovered = await window.eval("loadModelsView()");
  await settle();
  models.recoveryPageCalls = fetchCalls.filter(
    (path) => path === "/admin/api/model-admin",
  ).length;
  models.recoveryReturned = recovered;
  models.recoveryProviders =
    tree.querySelectorAll(".models-provider").length;
  models.recoveryStatus = flat(doc.getElementById("modelsTreeStatus"));
  // On a tree that refuses to repaint an empty one, the page is still bricked
  // here. Force one load so the rest of this block has a tree to drive; the
  // capture above is what the test reads.
  if (!models.recoveryProviders) {
    await window.eval("loadModelsView(true)");
    await settle();
  }

  /* --- no-op wording, before and after the press. Rows that are already in
     the state the button names must say so in the button, and the receipt
     must say "nothing changed" rather than reporting a successful write over
     five rows that did not move. */
  window.eval("clearModelsSelection()");
  await settle();
  const alphaNode = tree.querySelector('.models-provider[data-provider="alpha"]');
  if (alphaNode) {
    const alphaToggle = alphaNode.querySelector(".models-provider-toggle");
    if (alphaNode.querySelector(".models-provider-body").hidden) {
      await click(alphaToggle);
    }
  }
  const shownRow = rows().find(
    (row) => flat(row.querySelector(".models-visible-word")) === "Shown",
  );
  const shownRef = shownRow ? shownRow.dataset.ref : null;
  if (shownRow) await click(shownRow.querySelector("input.models-select"));
  models.noopBarLabels = Array.from(bar.querySelectorAll("button")).map(flat);
  models.noopAriaLabels = Array.from(bar.querySelectorAll("button")).map(
    (button) => button.getAttribute("aria-label"),
  );
  BULK_RESULT.action = "show";
  BULK_RESULT.scope = "selection";
  BULK_RESULT.provider_id = null;
  BULK_RESULT.wrote_glob = null;
  BULK_RESULT.removed_patterns = [];
  BULK_RESULT.results = [
    { model_ref: shownRef, visible: true, honored: true, hidden_by: "" },
  ];
  BULK_RESULT.honored_count = 1;
  BULK_RESULT.unhonored_count = 0;
  const showOne = Array.from(bar.querySelectorAll("button")).find((button) =>
    flat(button).startsWith("Show 1 selected"),
  );
  if (showOne) await click(showOne);
  models.noopReceipt = flat(panel);

  /* --- a 200 that honours nothing. The server drops refs it does not hold in
     its catalogue and answers `results: []` with a 200, so the receipt used to
     read "Showed 0 of 0 model(s)" -- a sentence about nothing that reads as
     done. */
  window.eval("clearModelsSelection()");
  await settle();
  const threeRows = rows().slice(0, 3);
  for (const row of threeRows) {
    await click(row.querySelector("input.models-select"));
  }
  BULK_RESULT.action = "show";
  BULK_RESULT.scope = "selection";
  BULK_RESULT.provider_id = null;
  BULK_RESULT.results = [];
  BULK_RESULT.honored_count = 0;
  BULK_RESULT.unhonored_count = 0;
  BULK_RESULT.removed_patterns = [];
  BULK_RESULT.visibility = { allow: [], deny: [] };
  const showThree = Array.from(bar.querySelectorAll("button")).find((button) =>
    flat(button).startsWith("Show 3 selected"),
  );
  if (showThree) await click(showThree);
  models.missReceipt = flat(panel);
  models.missRowCount = 0;

  /* --- the in-flight state. The pressed button is disabled and carries
     aria-busy while the write is pending; "Applying..." lives two sections
     above it and the button used to never change at all. */
  window.eval("clearModelsSelection()");
  await settle();
  if (rows()[0]) await click(rows()[0].querySelector("input.models-select"));
  BULK_RESULT.results = [
    {
      model_ref: rows()[0] ? rows()[0].dataset.ref : "alpha/model-00",
      visible: false,
      honored: true,
      hidden_by: "",
    },
  ];
  BULK_RESULT.honored_count = 1;
  BULK_RESULT.action = "hide";
  let releaseBulk;
  const bulkGate = new Promise((resolve) => {
    releaseBulk = resolve;
  });
  slowRoutes.set("/admin/api/model-admin/visibility/bulk", bulkGate);
  const hidePending = Array.from(bar.querySelectorAll("button")).find((button) =>
    flat(button).startsWith("Hide 1 selected"),
  );
  if (hidePending) {
    hidePending.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 30));
    models.pendingDisabled = hidePending.disabled;
    models.pendingAriaBusy = hidePending.getAttribute("aria-busy");
    models.pendingLabel = flat(hidePending);
  }
  releaseBulk();
  slowRoutes.delete("/admin/api/model-admin/visibility/bulk");
  await settle();
  await new Promise((resolve) => setTimeout(resolve, 60));
  models.pendingCleared =
    Boolean(hidePending) &&
    hidePending.disabled === false &&
    hidePending.getAttribute("aria-busy") === null;
  window.eval("clearModelsSelection()");
  await settle();

  /* --- the whole-view ceiling. Every view's markup is hashed with the page's
     own clock normalised away, so "only Models moved" is a comparison rather
     than a claim. Recorded from the BASE tree (0a01560c) with this same
     harness; see tests/fixtures/models_visibility_views_8_12_0.json.

     One row is left selected so the bulk bar is up when the digests are taken:
     its label is the change this release makes to the Models view's resting
     markup, and without it the comparison would have nothing to move. */
  window.eval("clearModelsSelection()");
  await settle();
  const digestRow = rows().find(
    (row) => flat(row.querySelector(".models-visible-word")) === "Shown",
  );
  if (digestRow) await click(digestRow.querySelector("input.models-select"));
  const viewDigests = {};
  const volatilePatterns = [
    /\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?/g,
    /\b\d+\s*(?:second|minute|hour|day)s?\s+ago\b/g,
    /\bjust now\b/g,
    /* The clock INCLUDING its meridiem. `toLocaleTimeString()` renders
       "5:28:14 PM" after noon and "5:28:14 AM" before it in an en-US locale,
       and "17:28:14" all day in a 24-hour one -- so a mask that stopped at the
       seconds left the suffix in the digest and made every view that prints a
       clock depend on the half of the day the run happened in. Measured
       2026-11-05 on one commit (59fbe1d1): the Ubuntu `jsdom (dashboard)` job
       ran this file 11:43-11:56 UTC and passed; the Windows full suite ran it
       12:24-12:26 UTC (run 42022290956) and failed on `web_search` alone,
       whose only clock is `Updated <h:mm:ss> PM`. */
    /\b\d{1,2}:\d{2}(?::\d{2})?(?:\s*[APap][Mm])?\b/g,
  ];
  /* What the masks above are supposed to have taken out. A clock that survives
     normalisation is a digest that moves with the wall clock, which is the
     whole defect this list exists to prevent -- so the harness reports the
     leftovers and a test asserts there are none. `(?<![\d.])` keeps a
     `127.0.0.1:8082` from reading as a time of day. */
  const residualClockPatterns = [
    /(?<![\d.])\d{1,2}:\d{2}(?::\d{2})?(?!\d)/g,
    /(?<![A-Za-z])[APap][Mm]\b/g,
  ];
  const residualClockTokens = [];
  const fingerprintView = (node) => {
    let text = String(node.innerHTML).replace(/\s+/g, " ").trim();
    for (const pattern of volatilePatterns) text = text.replace(pattern, "<t>");
    for (const pattern of residualClockPatterns) {
      for (const match of text.matchAll(pattern)) {
        residualClockTokens.push(`${node.dataset.view}: ${match[0]}`);
      }
    }
    return createHash("sha256").update(text).digest("hex").slice(0, 16);
  };
  for (const link of navLinks) {
    link.click();
    await new Promise((resolve) => setTimeout(resolve, 120));
    const id = link.dataset.view;
    const node = doc.querySelector(`.admin-view[data-view="${id}"]`);
    viewDigests[id] = node ? fingerprintView(node) : null;
  }
  models.viewDigests = viewDigests;
  models.residualClockTokens = residualClockTokens;
  models.viewsRendered = Object.values(viewDigests).filter(Boolean).length;
  navLinks.find((link) => link.dataset.view === "models").click();
  await new Promise((resolve) => setTimeout(resolve, 120));
}

// ----------------------------------------------------- analytics filters
/* The filter row has to apply itself: a select on `change`, a text box after a
   pause, Clear back to defaults -- each producing exactly one reload, at page
   1, with the filter in the query and in persisted state. */
const analytics = {};
{
  const requestsLink = navLinks.find((link) => link.dataset.view === "requests");
  requestsLink.click();
  await new Promise((resolve) => setTimeout(resolve, 200));
  const statsCalls = () =>
    fetchUrls.filter((url) => url.startsWith("/admin/api/requests/stats"));
  const lastStats = () => statsCalls()[statsCalls().length - 1] || "";

  analytics.defaultLocal = doc.getElementById("reqFilterLocal").value;
  analytics.loadSendsLocal = lastStats();

  // --- a select applies on change, without touching Apply, from page 2
  const listCalls = () =>
    fetchUrls.filter((url) => url.startsWith("/admin/api/requests?"));
  doc.getElementById("reqNextPage").dispatchEvent(
    new window.MouseEvent("click", { bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 250));
  analytics.pagedUrl = listCalls()[listCalls().length - 1] || "";
  fetchUrls.length = 0;
  const status = doc.getElementById("reqFilterStatus");
  status.value = "error";
  status.dispatchEvent(new window.Event("change", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 250));
  analytics.statusChangeLoads = statsCalls().length;
  analytics.statusChangeUrl = lastStats();
  analytics.listUrlAfterStatusChange = listCalls()[listCalls().length - 1] || "";

  // --- the Local answers select is wired the same way
  fetchUrls.length = 0;
  const localSelect = doc.getElementById("reqFilterLocal");
  localSelect.value = "only";
  localSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 250));
  analytics.localChangeLoads = statsCalls().length;
  analytics.localChangeUrl = lastStats();

  // --- typing is debounced into one load, and only after the pause
  fetchUrls.length = 0;
  const search = doc.getElementById("reqFilterSearch");
  for (const text of ["a", "ab", "abc"]) {
    search.value = text;
    search.dispatchEvent(new window.Event("input", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 60));
  }
  analytics.loadsWhileTyping = statsCalls().length;
  await new Promise((resolve) => setTimeout(resolve, 600));
  analytics.loadsAfterTypingPause = statsCalls().length;
  analytics.typedUrl = lastStats();

  // --- what got remembered
  analytics.persisted = JSON.parse(
    window.localStorage.getItem("mcc-dashboard-state") || "{}",
  ).reqFilters;

  // --- Clear resets to the defaults, including Hide, and reloads once
  fetchUrls.length = 0;
  doc.getElementById("reqClearFilters").dispatchEvent(
    new window.MouseEvent("click", { bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 600));
  analytics.clearLoads = statsCalls().length;
  analytics.clearUrl = lastStats();
  analytics.localAfterClear = doc.getElementById("reqFilterLocal").value;
  analytics.searchAfterClear = search.value;
  analytics.persistedAfterClear = JSON.parse(
    window.localStorage.getItem("mcc-dashboard-state") || "{}",
  ).reqFilters;

  // --- Enter still applies immediately rather than waiting out the debounce
  fetchUrls.length = 0;
  search.value = "boom";
  search.dispatchEvent(new window.Event("input", { bubbles: true }));
  search.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 120));
  analytics.loadsRightAfterEnter = statsCalls().length;
  await new Promise((resolve) => setTimeout(resolve, 600));
  analytics.loadsAfterEnterAndPause = statsCalls().length;
}

// ------------------------------------------------------- the log's own size
/* The user's decision was "no capping -- show me the size". So the lifetime
   panel has to say how much of the disk the log is using, and the cost card has
   to ship the denominator behind its totals. */
const logReadout = {};
{
  const requestsLink = navLinks.find((link) => link.dataset.view === "requests");
  requestsLink.click();
  await new Promise((resolve) => setTimeout(resolve, 300));
  logReadout.lifetimeSpan = doc.getElementById("reqLifetimeSpan").textContent;
  logReadout.costNote = doc.getElementById("reqCostNote").textContent;
  // 7.75.0: every part of the history conversion has its own words.
  const historyNote = window.eval("historyConversionNote");
  logReadout.historyNotes = {
    snapshots: historyNote({ state: "converting", phase: "snapshots", percent: 10 }),
    bodies: historyNote({ state: "converting", phase: "bodies", percent: 42 }),
    metadata: historyNote({ state: "converting", phase: "metadata", percent: 7 }),
    skipped: historyNote({ state: "converting", phase: "skipped", percent: 63 }),
    space: historyNote({ state: "returning_space", phase: "space", percent: 99 }),
    done: historyNote({ state: "done", phase: null, percent: 100 }),
    future: historyNote({ state: "converting", phase: "a-later-part", percent: 5 }),
    // 7.93.0: the prompt chunk part, and a paused conversion.
    prompts: historyNote({ state: "converting", phase: "prompts", percent: 37 }),
    paused: historyNote({ state: "converting", phase: "prompts", percent: 37, paused: true }),
    pausedSpace: historyNote({ state: "returning_space", phase: "space", percent: 80, paused: true }),
    pausedDone: historyNote({ state: "done", phase: null, percent: 100, paused: true }),
  };
  // 7.93.0: the chunk store's own size, once it holds prompts.
  const chunkNote = window.eval("chunkStoreNote");
  logReadout.chunkNotes = {
    none: chunkNote({ state: "done", chunk_store: { prompts: 0, index_bytes: 2271457280 } }),
    some: chunkNote({ state: "done", chunk_store: { prompts: 421345, index_bytes: 2271457280 } }),
    older: chunkNote({ state: "done" }),
  };
  // The Pause / Continue button beside the size, and what it posts.
  const button = doc.getElementById("reqHistoryPause");
  const readButton = () => ({
    present: Boolean(button),
    hidden: button ? button.hidden : null,
    text: button ? button.textContent : null,
  });
  logReadout.historyButton = { atOpen: readButton() };
  const paintPause = (history) => {
    window.eval(`paintHistoryPause(${JSON.stringify(history)})`);
    return readButton();
  };
  logReadout.historyButton.paused = paintPause({ state: "converting", phase: "prompts", percent: 5, paused: true });
  logReadout.historyButton.done = paintPause({ state: "done", phase: null, percent: 100, paused: false });
  logReadout.historyButton.space = paintPause({ state: "returning_space", phase: "space", percent: 9, paused: false });
  const savedLifetime = ROUTES["/admin/api/requests/lifetime"];
  const pausedHistory = { state: "converting", phase: "prompts", percent: 37, returned_bytes: 0, paused: true };
  ROUTES["/admin/api/requests/history-conversion/pause"] = pausedHistory;
  ROUTES["/admin/api/requests/lifetime"] = {
    ...savedLifetime,
    storage: { ...savedLifetime.storage, history: pausedHistory },
  };
  paintPause({ state: "converting", phase: "prompts", percent: 37, paused: false });
  let posted = fetchBodies.length;
  if (button) {
    button.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  logReadout.historyButton.pausePosts = fetchBodies
    .slice(posted)
    .filter((entry) => entry.path.startsWith("/admin/api/requests/history-conversion"))
    .map((entry) => `${entry.method} ${entry.path}`);
  logReadout.historyButton.afterPause = readButton();
  logReadout.historyButton.spanAfterPause = doc.getElementById("reqLifetimeSpan").textContent;
  ROUTES["/admin/api/requests/history-conversion/continue"] = { ...pausedHistory, paused: false };
  ROUTES["/admin/api/requests/lifetime"] = savedLifetime;
  posted = fetchBodies.length;
  if (button) {
    button.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  logReadout.historyButton.continuePosts = fetchBodies
    .slice(posted)
    .filter((entry) => entry.path.startsWith("/admin/api/requests/history-conversion"))
    .map((entry) => `${entry.method} ${entry.path}`);
  logReadout.historyButton.afterContinue = readButton();
}

// ------------------------------------------------------- cost panel timing
/* The Analytics page must paint from the three fast answers while the cost
   breakdown -- measured at 9 s on a real 4.5 GB log against 0.11 s for stats --
   is still in flight, and then fill its own card. */
const costPanel = {};
{
  let release = () => {};
  slowRoutes.set(
    "/admin/api/requests/cost",
    new Promise((resolve) => {
      release = resolve;
    }),
  );
  doc.getElementById("reqStatsCards").innerHTML = "";
  doc.getElementById("reqCostNote").textContent = "";
  const requestsLink = navLinks.find((link) => link.dataset.view === "requests");
  requestsLink.click();
  await new Promise((resolve) => setTimeout(resolve, 250));

  // The page has painted and the cost card says what it is doing, with the
  // cost request already sent rather than queued behind the paint.
  costPanel.statCardsWhileCostPending = doc.getElementById("reqStatsCards").children.length;
  costPanel.noteWhileCostPending = doc.getElementById("reqCostNote").textContent;
  costPanel.costRequested = fetchCalls.filter(
    (path) => path === "/admin/api/requests/cost",
  ).length;

  release();
  slowRoutes.delete("/admin/api/requests/cost");
  await new Promise((resolve) => setTimeout(resolve, 250));
  costPanel.noteAfterCostLands = doc.getElementById("reqCostNote").textContent;
}

// ------------------------------------------- deferred answers that land first
/* A free-text search paints its rows from a placeholder while the real stats
   and the real count are fetched off the wait. Those two requests are fired
   before the paint's own Promise.all, so nothing stops them answering first --
   and the paint that follows used to redraw every breakdown from the empty
   placeholder ("No activity") and the pager back to "counting…", until the
   next reload. Both orders are driven here: the deferred answers first, and
   the ordinary order where they land after the paint. */
const deferredRace = {};
{
  const snapshot = () => ({
    providerRows: Array.from(
      doc.querySelectorAll("#reqProviderBreakdown tbody tr"),
    ).map((tr) => tr.textContent.trim()),
    harnessRows: Array.from(
      doc.querySelectorAll("#reqHarnessBreakdown tbody tr"),
    ).map((tr) => tr.textContent.trim()),
    keyRows: doc.querySelectorAll("#reqKeyBreakdown tbody tr").length,
    // 7.122.3: the cost tile is one of the band's cards but has its own
    // lifecycle (its panel is computed apart from the stats rollup), so the
    // "every card says counting…" invariant is measured over the rest.
    countingCards: Array.from(
      doc.querySelectorAll("#reqStatsCards .requests-card:not(.cost-tile) strong"),
    ).filter((el) => el.textContent.startsWith("counting")).length,
    cards: doc.querySelectorAll("#reqStatsCards .requests-card:not(.cost-tile)").length,
    pager: doc.getElementById("reqPageInfo").textContent,
    tableRows: doc.querySelectorAll("#reqTableBody tr").length,
  });
  const listRoute = ROUTES["/admin/api/requests"];
  const countRoute = ROUTES["/admin/api/requests/count"];
  // The list a search really gets: no total, the count deferred.
  ROUTES["/admin/api/requests"] = {
    ...listRoute,
    total: null,
    total_deferred: true,
    has_more: false,
  };
  ROUTES["/admin/api/requests/count"] = { total: 7 };
  const hold = (paths) => {
    const releases = [];
    for (const path of paths) {
      slowRoutes.set(
        path,
        new Promise((resolve) => {
          releases.push(resolve);
        }),
      );
    }
    return () => {
      paths.forEach((path) => slowRoutes.delete(path));
      releases.forEach((release) => release());
    };
  };
  doc.getElementById("reqFilterSearch").value = "race";

  // --- the deferred stats and count answer while the list is still out
  let release = hold(["/admin/api/requests", "/admin/api/requests/lifetime"]);
  let load = window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 200));
  deferredRace.deferredFirst_beforePaint = snapshot();
  release();
  await load;
  await new Promise((resolve) => setTimeout(resolve, 200));
  deferredRace.deferredFirst_afterPaint = snapshot();

  // --- the ordinary order: the paint first, the deferred answers after it
  release = hold(["/admin/api/requests/stats", "/admin/api/requests/count"]);
  load = window.eval("loadRequestsView()");
  await load;
  await new Promise((resolve) => setTimeout(resolve, 100));
  deferredRace.paintFirst_beforeDeferred = snapshot();
  release();
  await new Promise((resolve) => setTimeout(resolve, 200));
  deferredRace.paintFirst_afterDeferred = snapshot();

  ROUTES["/admin/api/requests"] = listRoute;
  if (countRoute === undefined) delete ROUTES["/admin/api/requests/count"];
  else ROUTES["/admin/api/requests/count"] = countRoute;
  doc.getElementById("reqFilterSearch").value = "boom";
}

// ------------------------------------------------- the Apply banner (7.48.0)
/* Since 7.48.0 only a handful of fields need a restart, so the banner has to
   say which of the reader's changes asked for one. Three answers from the
   apply route: an automatic restart naming its fields, a manual one, and a
   hot apply that names nothing. The automatic branch schedules a navigation;
   `setTimeout` is held for that one call so jsdom never tries to navigate. */
const applyBanner = {};
{
  const area = doc.getElementById("messageArea");
  const applyRoute = ROUTES["/admin/api/config/apply"];
  // apply() reloads the whole dashboard after a non-automatic answer. That
  // reload is not what is under test and it would run against whatever the
  // blocks above left in ROUTES, so it is held for this block only.
  const realLoad = window.load;
  window.load = async () => {};
  const answer = (restart) => ({
    applied: true,
    valid: true,
    errors: [],
    warnings: [],
    pending_fields: restart.required ? restart.fields : [],
    restart,
  });

  ROUTES["/admin/api/config/apply"] = answer({
    required: true,
    automatic: true,
    admin_url: "/admin",
    fields: ["PORT", "LOG_LEVEL"],
  });
  const realSetTimeout = window.setTimeout;
  window.setTimeout = () => 0;
  try {
    await window.eval("apply()");
  } finally {
    window.setTimeout = realSetTimeout;
  }
  applyBanner.automatic = area.textContent.trim();
  doc.getElementById("applyButton").disabled = false;

  ROUTES["/admin/api/config/apply"] = answer({
    required: true,
    automatic: false,
    admin_url: null,
    fields: ["HOST"],
  });
  await window.eval("apply()");
  applyBanner.manual = area.textContent.trim();

  ROUTES["/admin/api/config/apply"] = answer({
    required: false,
    automatic: false,
    admin_url: null,
    fields: [],
  });
  await window.eval("apply()");
  applyBanner.hot = area.textContent.trim();

  window.load = realLoad;
  if (applyRoute === undefined) delete ROUTES["/admin/api/config/apply"];
  else ROUTES["/admin/api/config/apply"] = applyRoute;
}

// ------------------------------------------------- a refused save (7.69.7)
/* A save the server refuses -- the settings file was busy -- answers 503 with
   the sentence in `detail`. The Save button's click handler used to drop the
   rejected promise, so the page said nothing at all. Driven through the real
   button: the banner must carry the server's sentence as an error, the edited
   control must keep the reader's value, the page must not reload, and the
   same click must save once the file is free. */
const refusedSave = {};
{
  const area = doc.getElementById("messageArea");
  const button = doc.getElementById("applyButton");
  const control = controlIn("LOG_LEVEL");
  const realLoad = window.load;
  let loads = 0;
  window.load = async () => {
    loads += 1;
  };
  refusedSave.controlFound = Boolean(control);
  if (control) {
    // Earlier blocks may leave other edits on the page; the claim is about
    // this one, so the counts are compared to where the block started.
    refusedSave.dirtyAtStart = (doc.getElementById("dirtyState") || {}).textContent || null;
    const original = control.value;
    // One of the select's own options, so the edit is a value the page holds.
    const edited = Array.from(control.options || [])
      .map((option) => option.value)
      .find((value) => value && value !== original);
    control.value = edited;
    control.dispatchEvent(new window.Event("change", { bubbles: true }));
    refusedSave.edited = edited || null;
    refusedSave.editTook = control.value === edited;
    refusedSave.dirtyBefore = (doc.getElementById("dirtyState") || {}).textContent || null;

    const sentence =
      "Not saved: the settings file was busy (another program was using it), " +
      "so nothing was changed. Try again. (Settings file: C:\\Users\\you\\.mcc\\.env)";
    applyHttpFailure = sentence;
    area.textContent = "";
    area.className = "message-area";
    button.disabled = false;
    button.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 200));
    refusedSave.sentence = sentence;
    refusedSave.message = area.textContent.trim();
    refusedSave.messageIsError = area.classList.contains("error");
    refusedSave.valueKept = control.value === edited;
    refusedSave.dirtyAfter = (doc.getElementById("dirtyState") || {}).textContent || null;
    refusedSave.submitted = Object.keys(window.eval("changedValues()"));
    refusedSave.reloads = loads;
    applyHttpFailure = null;

    const applyRoute = ROUTES["/admin/api/config/apply"];
    ROUTES["/admin/api/config/apply"] = {
      applied: true,
      valid: true,
      errors: [],
      warnings: [],
      pending_fields: [],
      restart: { required: false, automatic: false, admin_url: null, fields: [] },
    };
    button.disabled = false;
    button.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 200));
    refusedSave.retryMessage = area.textContent.trim();
    refusedSave.retryReloads = loads;
    if (applyRoute === undefined) delete ROUTES["/admin/api/config/apply"];
    else ROUTES["/admin/api/config/apply"] = applyRoute;

    control.value = original;
    control.dispatchEvent(new window.Event("change", { bubbles: true }));
  }
  window.load = realLoad;
}

// ------------------------------------------------- harness attribution
/* Who sent the request, end to end: the column and its chip, the empty-state
   colspan that has to follow the header, the modal's two wordings, the filter
   through all five of its wiring sites, and the breakdown panel. */
const harnessAttr = {};
{
  const statsCalls = () =>
    fetchUrls.filter((url) => url.startsWith("/admin/api/requests/stats"));
  const listCalls = () =>
    fetchUrls.filter((url) => url.startsWith("/admin/api/requests?"));
  const body = doc.getElementById("reqTableBody");

  harnessAttr.headers = Array.from(
    doc.querySelectorAll(".requests-table thead th"),
  ).map((th) => th.textContent.trim());
  harnessAttr.chips = Array.from(body.querySelectorAll(".harness-chip")).map(
    (chip) => ({ text: chip.textContent, harness: chip.dataset.harness }),
  );
  harnessAttr.harnessCellIndex = (() => {
    const chip = body.querySelector(".harness-chip");
    if (!chip) return -1;
    const cells = Array.from(chip.closest("tr").children);
    return cells.indexOf(chip.closest("td"));
  })();

  // The empty state has to span the header the markup declares, not a number
  // someone typed once.
  window.eval("renderRequestsTable([])");
  harnessAttr.emptyText = body.querySelector("td").textContent;
  harnessAttr.emptyColSpan = Number(
    body.querySelector("td").getAttribute("colspan"),
  );

  // --- the modal says how the attribution was reached, not just what it is
  const metaText = () =>
    Array.from(doc.getElementById("reqDetailMeta").children)
      .map((el) => el.textContent)
      .join("\u0000");
  const harnessLine = () => {
    const nodes = Array.from(doc.getElementById("reqDetailMeta").children);
    const index = nodes.findIndex(
      (el) => el.tagName === "DT" && el.textContent === "Harness",
    );
    return index === -1 ? null : nodes[index + 1].textContent;
  };
  for (const [name, id] of [
    ["explicit", "req-explicit"],
    ["inferred", "req-ua"],
    ["unidentified", "req-none"],
  ]) {
    await window.eval(`openRequestDetail(${JSON.stringify(id)})`);
    await settle();
    harnessAttr[`detail_${name}`] = harnessLine();
    harnessAttr[`keepalive_${name}`] = (() => {
      const nodes = Array.from(doc.getElementById("reqDetailMeta").children);
      const index = nodes.findIndex(
        (el) => el.tagName === "DT" && el.textContent === "Keepalive frames",
      );
      return index === -1 ? null : nodes[index + 1].textContent;
    })();
    window.eval("closeRequestDetail()");
  }
  harnessAttr.detailHasMeta = metaText().includes("Harness");

  // --- the breakdown panel, one row per by_harness entry, named
  //
  // The analytics block above left "boom" in the free-text box, and a
  // free-text search is the one filter the page deliberately answers from
  // `reqPlaceholderStats()` while the real figures are counted off the wait.
  // Reading the panel in that state measures the deferral, not the panel, so
  // the filter is cleared first and the debounced reload is waited out.
  {
    const search = doc.getElementById("reqFilterSearch");
    if (search && search.value) {
      doc.getElementById("reqClearFilters").dispatchEvent(
        new window.MouseEvent("click", { bubbles: true }),
      );
      await new Promise((resolve) => setTimeout(resolve, 600));
    }
  }
  harnessAttr.breakdown = Array.from(
    doc.querySelectorAll("#reqHarnessBreakdown tbody tr"),
  ).map((tr) => Array.from(tr.children).map((td) => td.textContent));
  harnessAttr.breakdownHeaders = Array.from(
    doc.querySelectorAll("#reqHarnessBreakdown thead th"),
  ).map((th) => th.textContent);

  // --- the datalist is filled from the payload, labels and all
  harnessAttr.datalist = Array.from(
    doc.getElementById("reqHarnessOptions").querySelectorAll("option"),
  ).map((option) => [option.value, option.getAttribute("label")]);

  // --- typing the filter: one load, after the pause, from page 1
  doc.getElementById("reqNextPage").dispatchEvent(
    new window.MouseEvent("click", { bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 250));
  harnessAttr.pagedUrl = listCalls()[listCalls().length - 1] || "";
  fetchUrls.length = 0;
  const input = doc.getElementById("reqFilterHarness");
  for (const text of ["op", "openc", "opencode"]) {
    input.value = text;
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 60));
  }
  harnessAttr.loadsWhileTyping = statsCalls().length;
  await new Promise((resolve) => setTimeout(resolve, 600));
  harnessAttr.loadsAfterTypingPause = statsCalls().length;
  harnessAttr.typedStatsUrl = statsCalls()[statsCalls().length - 1] || "";
  harnessAttr.typedListUrl = listCalls()[listCalls().length - 1] || "";
  harnessAttr.persisted = JSON.parse(
    window.localStorage.getItem("mcc-dashboard-state") || "{}",
  ).reqFilters;

  // --- Clear empties it and forgets it
  fetchUrls.length = 0;
  doc.getElementById("reqClearFilters").dispatchEvent(
    new window.MouseEvent("click", { bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 600));
  harnessAttr.clearedValue = input.value;
  harnessAttr.clearUrl = statsCalls()[statsCalls().length - 1] || "";
  harnessAttr.persistedAfterClear = JSON.parse(
    window.localStorage.getItem("mcc-dashboard-state") || "{}",
  ).reqFilters;
}

/* ------------------------------------------------------- credential keys
   The key manager is opened from a credential field's panel. Render both
   pools and report what came out, so a model bench sub-line is proven to
   exist and a pool without one is proven byte-identical. */
const keyManager = {};
for (const [name, key] of [
  ["scoped", "SCOPED_API_KEY"],
  ["plain", "PLAIN_API_KEY"],
  ["credits", "CREDITS_API_KEY"],
]) {
  const panel = doc.createElement("div");
  doc.body.appendChild(panel);
  await window.eval(`renderKeyManager`)(panel, { key });
  const rows = Array.from(panel.querySelectorAll(".key-manager-row"));
  keyManager[name] = rows.map((row) => ({
    badge: (row.querySelector(".key-health-badge")?.textContent || "").trim(),
    badgeTitle: row.querySelector(".key-health-badge")?.title || "",
    benchLine: (row.querySelector(".key-model-benches")?.textContent || "").trim(),
    benchTitle: row.querySelector(".key-model-benches")?.title || "",
    html: row.innerHTML,
  }));
}

/* ------------------------------------------------------------- key rail
   The pool is an ordered list and the order is the failover order, so it is
   driven here the way the route rail is: render it, press a Move button, and
   read what went out on the wire and what the status line said. */
const keyRail = {};
{
  const panel = doc.createElement("div");
  doc.body.appendChild(panel);
  await window.eval(`renderKeyManager`)(panel, { key: "NAMED_API_KEY" });
  const rows = () => Array.from(panel.querySelectorAll(".key-manager-row"));
  const moves = (row) => Array.from(row.querySelectorAll(".key-manager-move"));
  keyRail.rows = rows().map((row) => ({
    id: row.dataset.keyId,
    display: row.dataset.keyDisplay,
    keyText: (row.querySelector(".key-manager-key")?.textContent || "").trim(),
    keyTitle: row.querySelector(".key-manager-key")?.title || "",
    grip: Boolean(row.querySelector(".key-drag-grip")),
    gripLabel: row.querySelector(".key-drag-grip")?.getAttribute("aria-label") || "",
    nameValue: row.querySelector(".key-name-input")?.value ?? null,
    nameMax: row.querySelector(".key-name-input")?.maxLength ?? null,
    moveLabels: moves(row).map((button) => button.textContent),
    moveDisabled: moves(row).map((button) => button.disabled),
  }));
  keyRail.addNamePlaceholder =
    panel.querySelector(".key-add-name")?.placeholder || "";
  keyRail.statusBefore = panel.querySelector(".key-pool-status")?.hidden ?? null;

  // A name that is markup must be text, not markup: this box lands in a page
  // that also renders log rows.
  keyRail.namedRowHtml = rows()[1]?.querySelector(".key-manager-key")?.innerHTML || "";

  // Move the last key to the top, one press at a time.
  fetchBodies.length = 0;
  moves(rows()[2])[0].dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 150));
  keyRail.orderPut =
    fetchBodies.filter((entry) => entry.path.endsWith("/keys/order")).pop() || null;
  const status = panel.querySelector(".key-pool-status");
  keyRail.statusText = (status?.querySelector("p")?.textContent || "").trim();
  keyRail.statusRole = status?.getAttribute("role") || "";
  keyRail.statusLive = status?.getAttribute("aria-live") || "";
  keyRail.undoLabel = status?.querySelector(".key-pool-undo")?.textContent || "";

  // Undo re-PUTs the order we started from.
  fetchBodies.length = 0;
  status?.querySelector(".key-pool-undo")?.dispatchEvent(
    new window.MouseEvent("click", { bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 150));
  keyRail.undoPut =
    fetchBodies.filter((entry) => entry.path.endsWith("/keys/order")).pop() || null;

  // Renaming: one PUT, to the name route, and nothing to the order route.
  const fresh = doc.createElement("div");
  doc.body.appendChild(fresh);
  await window.eval(`renderKeyManager`)(fresh, { key: "NAMED_API_KEY" });
  fetchBodies.length = 0;
  const box = fresh.querySelectorAll(".key-name-input")[0];
  box.value = "Work laptop";
  box.dispatchEvent(new window.Event("change", { bubbles: true }));
  await new Promise((resolve) => setTimeout(resolve, 150));
  keyRail.renamePut = fetchBodies.pop() || null;
  keyRail.renameStatus =
    (fresh.querySelector(".key-pool-status p")?.textContent || "").trim();

  // The keyboard equivalent: ArrowDown on a focused grip is the same move.
  const keyed = doc.createElement("div");
  doc.body.appendChild(keyed);
  await window.eval(`renderKeyManager`)(keyed, { key: "NAMED_API_KEY" });
  fetchBodies.length = 0;
  keyed.querySelectorAll(".key-drag-grip")[0].dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "ArrowDown", bubbles: true }),
  );
  await new Promise((resolve) => setTimeout(resolve, 150));
  keyRail.keyboardPut =
    fetchBodies.filter((entry) => entry.path.endsWith("/keys/order")).pop() || null;
}

/* The display join everything else renders through, exercised directly: the
   same function paints the log row, the modal, the ladder and the breakdown. */
const keyNames = {};
{
  window.eval(`adoptKeyNames({"sk-t\u20262222": "Personal"})`);
  keyNames.named = window.eval(`keyReferenceText("sk-t\u20262222")`);
  keyNames.unnamed = window.eval(`keyReferenceText("sk-o\u20261111")`);
  keyNames.missing = window.eval(`keyReferenceText("")`);
  keyNames.breakdownNamed = window.eval(`keyBreakdownLabel("sk-t\u20262222")`);
  keyNames.breakdownUnnamed = window.eval(`keyBreakdownLabel("sk-o\u20261111")`);
  keyNames.ladderNamed = window.eval(
    `ladderTryText({key_index: 1, key_label: "sk-t\u20262222", status: 200}, 1)`,
  );
  keyNames.ladderUnnamed = window.eval(
    `ladderTryText({key_index: 0, key_label: "sk-o\u20261111", status: 200}, 1)`,
  );
  window.eval(`adoptKeyNames({})`);
  keyNames.afterClear = window.eval(`keyReferenceText("sk-t\u20262222")`);
}

requestDetail.reasoningRow = window.eval(
  `formatRequestReasoningEmitted({route_attempts:[{outcome:"succeeded",reasoning_emitted:0}]})`,
);
/* The same row field and its wire twin, on the Go shape: no reasoning key went
   out, an ``output_config`` effort did. Both must stop saying "not sent", and
   both must name the field that carried it. */
requestDetail.reasoningRowOutputConfig = window.eval(
  `formatRequestReasoningEmitted({route_attempts:[{outcome:"succeeded",reasoning_emitted:0,` +
    `params:{wire:{model:"deepseek-v4.1-flash",output_config:{effort:"max"}}}}]})`,
);
requestDetail.wireVerdictOutputConfig = window.eval(
  `formatWireVerdict({route_attempts:[{outcome:"succeeded",reasoning_emitted:0,` +
    `params:{wire:{model:"deepseek-v4.1-flash",output_config:{effort:"max"}}}}]})`,
);
requestDetail.wireVerdictNothing = window.eval(
  `formatWireVerdict({route_attempts:[{outcome:"succeeded",reasoning_emitted:0,` +
    `params:{wire:{model:"m",max_tokens:4096}}}]})`,
);
requestDetail.unmeasuredNumber = window.eval(`formatOptionalNumber(null)`);


/* ------------------------------------------------------------ route rails
   Drag, multi-select, cross-tier copy/move, the primary swap, undo and the
   per-entry pause. Driven last, because every gesture here mutates the same
   chains the calculator block above reads.

   MouseEvent, never PointerEvent: jsdom has no PointerEvent at all, which is
   the reason this feature is built on pointer events rather than HTML5
   drag-and-drop -- an HTML5 implementation could not be driven from here. */
const routing = {};
const routingLink = navLinks.find((link) => link.dataset.view === "model_config");
routing.present = Boolean(routingLink);
if (routingLink) {
  routingLink.click();
  await settle();

  const OPUS = "MODEL_OPUS_FALLBACKS";
  const SONNET = "MODEL_SONNET_FALLBACKS";
  const chainValue = (key) => doc.querySelector(CONTROL_SELECTOR(key)).value;
  const primaryValue = (key) => doc.querySelector(CONTROL_SELECTOR(key)).value;
  const nodes = () => Array.from(doc.querySelectorAll("[data-route-id]"));
  const nodeFor = (id) => nodes().find((node) => node.dataset.routeId === id);
  const rowIds = (key) =>
    nodes()
      .filter((node) => node.dataset.chainKey === key)
      .map((node) => node.dataset.routeId);
  const gripOf = (id) => nodeFor(id).querySelector(".route-drag-grip");
  const selectedCount = () => doc.querySelectorAll("[data-route-id].is-selected").length;
  const statusPanel = doc.getElementById("routeStatus");
  const statusText = () =>
    (statusPanel.querySelector("p")?.textContent || "").replace(/\s+/g, " ").trim();
  const dirtyCount = () => {
    const text = doc.getElementById("dirtyState").textContent || "";
    const match = text.match(/(\d+)/);
    return match ? Number(match[1]) : 0;
  };
  const clickNode = async (id, init) => {
    gripOf(id).dispatchEvent(
      new window.MouseEvent("click", { bubbles: true, ...init }),
    );
    await settle();
  };
  const keyOn = async (id, init) => {
    gripOf(id).dispatchEvent(
      new window.KeyboardEvent("keydown", { bubbles: true, ...init }),
    );
    await settle();
  };
  // `state` is a const inside the eval'd script and never becomes a global,
  // so a live drag is read from the class it puts on the rails instead.
  const dragIsLive = () => doc.querySelectorAll(".route-grid.is-dragging").length > 0;
  const drag = async (fromId, toId, init) => {
    gripOf(fromId).dispatchEvent(
      new window.MouseEvent("pointerdown", { bubbles: true, button: 0 }),
    );
    nodeFor(toId).dispatchEvent(new window.MouseEvent("pointerover", { bubbles: true }));
    doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true, ...init }));
    await settle();
  };
  // 7.82.0: the "×N" chip a row of a model listed more than once carries,
  // as [ref, text] for every visible chip on one rail (primary first).
  const repeatChips = (chainKey, modelKey) =>
    nodes()
      .filter(
        (node) =>
          node.dataset.chainKey === chainKey ||
          (modelKey && node.dataset.routeId === `route:${modelKey}`),
      )
      .map((node) => [node.querySelector("input").value.trim(), node.querySelector(".route-repeat-chip")])
      .filter(([, chip]) => chip && !chip.hidden)
      .map(([ref, chip]) => [ref, chip.textContent]);
  routing.repeatChipsAtLoad = doc.querySelectorAll(".route-repeat-chip").length;

  // --- every rail heading, with whatever alias it carries. The ids other
  // coding agents put on the wire are invisible on this page otherwise.
  routing.tierHeadings = Array.from(doc.querySelectorAll(".route-tier")).map((node) =>
    (node.textContent || "").replace(/\s+/g, " ").trim(),
  );
  routing.aliasChips = Array.from(doc.querySelectorAll(".route-tier-alias")).map((node) =>
    (node.textContent || "").trim(),
  );

  // --- the rail's shape: a grip per node, and the arrows are still there
  routing.railNodes = nodes().length;
  routing.gripCount = doc.querySelectorAll(".route-drag-grip").length;
  routing.opusRows = rowIds(OPUS).length;
  routing.arrowsKept = doc.querySelectorAll(
    `[data-chain-key="${OPUS}"] .model-chain-move`,
  ).length;
  routing.primaryHasGrip = Boolean(
    nodeFor("route:MODEL_OPUS").querySelector(".route-drag-grip"),
  );
  routing.pauseButtons = doc.querySelectorAll(".route-pause-toggle").length;

  // --- selection: plain click, Ctrl-click, Shift-click, Shift+Arrow, Escape
  await clickNode(rowIds(OPUS)[0]);
  routing.afterPlainClick = selectedCount();
  await clickNode(rowIds(OPUS)[2], { ctrlKey: true });
  routing.afterCtrlClick = selectedCount();
  await clickNode(rowIds(OPUS)[0]);
  await clickNode(rowIds(OPUS)[3], { shiftKey: true });
  routing.afterShiftClick = selectedCount();
  await keyOn(rowIds(OPUS)[3], { key: "ArrowDown", shiftKey: true });
  routing.afterShiftArrowDown = selectedCount();
  await keyOn(rowIds(OPUS)[4], { key: "ArrowUp", shiftKey: true });
  routing.afterShiftArrowBack = selectedCount();
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  await settle();
  routing.afterEscape = selectedCount();

  // --- a drag that starts on the row rather than on the grip moves nothing
  routing.opusBeforeStray = chainValue(OPUS);
  nodeFor(rowIds(OPUS)[0]).dispatchEvent(
    new window.MouseEvent("pointerdown", { bubbles: true, button: 0 }),
  );
  nodeFor(rowIds(OPUS)[3]).dispatchEvent(
    new window.MouseEvent("pointerover", { bubbles: true }),
  );
  doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true }));
  await settle();
  routing.opusAfterStray = chainValue(OPUS);

  // --- reorder one row inside its own rail
  await drag(rowIds(OPUS)[0], rowIds(OPUS)[2]);
  routing.opusAfterReorder = chainValue(OPUS);
  routing.reorderSentence = statusText();
  routing.statusHiddenAttr = statusPanel.hidden;

  // --- Ctrl+Z puts it back, and only once
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  routing.opusAfterUndo = chainValue(OPUS);
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  routing.opusAfterSecondUndo = chainValue(OPUS);

  // --- Ctrl+Z inside a combobox belongs to the browser's own text undo
  await drag(rowIds(OPUS)[0], rowIds(OPUS)[2]);
  routing.opusBeforeTypingUndo = chainValue(OPUS);
  const someInput = nodeFor(rowIds(OPUS)[0]).querySelector("input");
  someInput.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  routing.opusAfterTypingUndo = chainValue(OPUS);

  // --- a group drop keeps rail order rather than click order
  const sonnetRows = rowIds(SONNET);
  await clickNode(sonnetRows[1]);
  await clickNode(sonnetRows[0], { ctrlKey: true });
  routing.groupSelected = selectedCount();
  routing.sonnetBeforeGroup = chainValue(SONNET);
  routing.opusBeforeGroup = chainValue(OPUS);
  await drag(sonnetRows[0], rowIds(OPUS)[0]);
  routing.opusAfterGroupCopy = chainValue(OPUS);
  routing.sonnetAfterGroupCopy = chainValue(SONNET);
  routing.groupSentence = statusText();

  // --- undo the copy, then a cross-tier Shift-move that empties the source
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  routing.opusAfterGroupUndo = chainValue(OPUS);
  routing.sonnetAfterGroupUndo = chainValue(SONNET);

  const changedRouteKeys = () =>
    Object.keys(window.eval("changedValues()"))
      .filter((key) => key.indexOf("MODEL") === 0)
      .sort();
  const sonnetAgain = rowIds(SONNET);
  await clickNode(sonnetAgain[0]);
  await clickNode(sonnetAgain[sonnetAgain.length - 1], { shiftKey: true });
  await drag(sonnetAgain[0], rowIds(OPUS)[0], { shiftKey: true });
  routing.sonnetAfterMove = chainValue(SONNET);
  routing.opusAfterMove = chainValue(OPUS);
  routing.moveSentence = statusText();
  routing.keysAfterCrossTierMove = changedRouteKeys();

  // --- a Shift-move of a primary out of its own rail is refused
  await clickNode("route:MODEL_HAIKU");
  const haikuPrimaryBeforeSteal = primaryValue("MODEL_HAIKU");
  const opusBeforeSteal = chainValue(OPUS);
  await drag("route:MODEL_HAIKU", rowIds(OPUS)[0], { shiftKey: true });
  routing.haikuPrimaryAfterStealAttempt = primaryValue("MODEL_HAIKU");
  routing.haikuPrimarySurvivedSteal =
    primaryValue("MODEL_HAIKU") === haikuPrimaryBeforeSteal;
  routing.opusUnchangedBySteal = chainValue(OPUS) === opusBeforeSteal;
  routing.strandedSentence = statusText();

  // --- a touch that did not begin on the grip is a scroll, not a drag
  const touchPointerDown = (target, node) => {
    const event = new window.MouseEvent("pointerdown", { bubbles: true, button: 0 });
    // jsdom has no PointerEvent, and MouseEvent drops an unknown init key.
    Object.defineProperty(event, "pointerType", { value: "touch" });
    node.dispatchEvent(event);
    return target;
  };
  const touchBefore = chainValue(OPUS);
  touchPointerDown(null, nodeFor(rowIds(OPUS)[0]));
  routing.touchOnRowStartsADrag = dragIsLive();
  doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true }));
  await settle();
  routing.opusAfterTouchScroll = chainValue(OPUS) === touchBefore;
  touchPointerDown(null, gripOf(rowIds(OPUS)[0]));
  routing.touchOnGripStartsADrag = dragIsLive();
  doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true }));
  await settle();

  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  routing.sonnetAfterMoveUndo = chainValue(SONNET);
  routing.opusAfterMoveUndo = chainValue(OPUS);

  // --- 7.82.0: a copy onto a chain that already holds the ref adds a second
  //     listing (a model listed twice is tried twice), and both rows say so
  routing.opusBeforeDuplicate = chainValue(OPUS);
  await clickNode(rowIds(SONNET)[0]);
  await drag(rowIds(SONNET)[0], rowIds(OPUS)[0]);
  const opusWithSonnet = chainValue(OPUS);
  routing.opusWithSonnetRef = opusWithSonnet;
  routing.repeatChipsBeforeDuplicate = repeatChips(OPUS, "MODEL_OPUS");
  await clickNode(rowIds(SONNET)[0]);
  await drag(rowIds(SONNET)[0], rowIds(OPUS)[4]);
  routing.opusAfterDuplicateCopy = chainValue(OPUS);
  routing.duplicateOccurrences = chainValue(OPUS)
    .split(",")
    .filter((ref) => ref === "p1/s1").length;
  routing.duplicateSentence = statusText();
  routing.repeatChipsAfterDuplicate = repeatChips(OPUS, "MODEL_OPUS");
  routing.repeatChipTitle =
    nodeFor(rowIds(OPUS)[0]).querySelector(".route-repeat-chip")?.title || "";
  // The rest of this drive was written when that copy landed as a move, so
  // take the first listing out again: the rail is then exactly what it was.
  nodeFor(rowIds(OPUS)[0])
    .querySelector(".model-chain-remove")
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.opusAfterFirstListingRemoved = chainValue(OPUS);
  routing.repeatChipsAfterRemoval = repeatChips(OPUS, "MODEL_OPUS");

  // --- a copy onto a chain whose primary is that ref is refused
  routing.sonnetPrimary = primaryValue("MODEL_SONNET");
  await clickNode("route:MODEL_SONNET");
  routing.opusBeforeRefusal = chainValue(OPUS);
  await drag("route:MODEL_SONNET", rowIds(SONNET)[0]);
  routing.sonnetAfterOwnPrimaryDrop = chainValue(SONNET);
  routing.sonnetPrimaryAfterOwnDrop = primaryValue("MODEL_SONNET");
  routing.swapSentence = statusText();
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();

  // The Opus chain now holds p1/s1; dropping it onto Sonnet, whose primary is
  // p1/s0, is fine -- so make the refusal explicit by dropping a ref that IS
  // the destination primary.
  const opusRowForSonnetPrimary = rowIds(OPUS).find(
    (id) => nodeFor(id).querySelector("input").value.trim() === "p1/s1",
  );
  if (opusRowForSonnetPrimary) {
    // Promote p1/s1 to Sonnet's primary first, then try to copy it back in.
    await clickNode(rowIds(SONNET)[0]);
    await drag(rowIds(SONNET)[0], "route:MODEL_SONNET");
    routing.sonnetPrimaryAfterPromote = primaryValue("MODEL_SONNET");
    routing.promoteSentence = statusText();
    await clickNode(opusRowForSonnetPrimary);
    const sonnetBeforeRefusal = chainValue(SONNET);
    routing.sonnetBeforePrimaryRefCopy = sonnetBeforeRefusal;
    await drag(opusRowForSonnetPrimary, rowIds(SONNET)[0]);
    // 7.82.0: no longer refused -- the route's own model listed again is one
    // more try further down.
    routing.sonnetUnchangedByRefusal = chainValue(SONNET) === sonnetBeforeRefusal;
    routing.sonnetAfterPrimaryRefCopy = chainValue(SONNET);
    routing.refusalSentence = statusText();
    routing.primaryRefCopyChips = repeatChips(SONNET, "MODEL_SONNET");
    // Put it back, so the drive below sees the rail it was written against.
    doc.dispatchEvent(
      new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
    );
    await settle();
    routing.sonnetAfterPrimaryRefCopyUndo = chainValue(SONNET);
  }

  // --- dropping on a primary slot swaps and demotes the old primary
  const dirtyBeforeSwap = dirtyCount();
  const haikuPrimaryBefore = primaryValue("MODEL_HAIKU");
  await clickNode(rowIds(OPUS)[0]);
  const promoted = nodeFor(rowIds(OPUS)[0]).querySelector("input").value.trim();
  await drag(rowIds(OPUS)[0], "route:MODEL_HAIKU");
  routing.haikuPrimaryAfterDrop = primaryValue("MODEL_HAIKU");
  routing.haikuChainAfterDrop = chainValue("MODEL_HAIKU_FALLBACKS");
  routing.haikuDemoted = haikuPrimaryBefore;
  routing.haikuPromoted = promoted;
  routing.dirtyAfterPrimarySwap = dirtyCount() - dirtyBeforeSwap;
  routing.primarySwapSentence = statusText();

  // --- pause: one key on the wire, and a dirty drag stays dirty
  const opusFirstRow = rowIds(OPUS)[0];
  const pausedRef = nodeFor(opusFirstRow).querySelector("input").value.trim();
  const dirtyBeforePause = dirtyCount();
  const chainLengthBeforePause = window.eval(
    'chainLength("MODEL_OPUS", "MODEL_OPUS_FALLBACKS")',
  );
  fetchBodies.length = 0;
  nodeFor(opusFirstRow)
    .querySelector(".route-pause-toggle")
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  const pauseCalls = fetchBodies.filter(
    (entry) => entry.path === "/admin/api/config/route-pause",
  );
  routing.pauseCalls = pauseCalls.length;
  routing.pauseBody = pauseCalls[0] ? pauseCalls[0].body : null;
  routing.pauseBodyKeys = pauseCalls[0] ? Object.keys(pauseCalls[0].body).sort() : [];
  routing.dirtyAfterPause = dirtyCount();
  routing.dirtyUnchangedByPause = dirtyCount() === dirtyBeforePause;
  routing.pausedRef = pausedRef;
  routing.chainLengthBeforePause = chainLengthBeforePause;

  // --- the paused row stays visible, with its full ref and a Resume button
  const pausedNode = nodeFor(opusFirstRow);
  routing.pausedRowHidden = pausedNode.hidden;
  routing.pausedRowClass = pausedNode.classList.contains("is-paused");
  routing.pausedRowRef = pausedNode.querySelector("input").value;
  routing.pausedButtonLabel = pausedNode
    .querySelector(".route-pause-toggle")
    .textContent.trim();
  routing.pausedAriaPressed = pausedNode
    .querySelector(".route-pause-toggle")
    .getAttribute("aria-pressed");
  routing.pausedChipShown = !pausedNode.querySelector(".route-pause-chip").hidden;
  routing.pauseSentence = statusText();
  routing.pauseOffersUndo = Array.from(
    statusPanel.querySelectorAll("button"),
  ).map((button) => button.textContent.trim());
  // The deadline calculator stops counting a model the router will not try.
  routing.chainLengthWhilePaused = window.eval(
    'chainLength("MODEL_OPUS", "MODEL_OPUS_FALLBACKS")',
  );

  // --- the deadline calculator stops counting a paused model
  // --- Undo from the panel resumes it
  const undoButton = Array.from(statusPanel.querySelectorAll("button")).find(
    (button) => button.textContent.trim() === "Undo",
  );
  if (undoButton) {
    undoButton.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await settle();
  }
  routing.resumedButtonLabel = nodeFor(opusFirstRow)
    .querySelector(".route-pause-toggle")
    .textContent.trim();
  routing.resumeSentence = statusText();

  // --- a paused primary keeps its ref on screen and leaves the rail counted
  const haikuPrimaryNode = nodeFor("route:MODEL_HAIKU");
  haikuPrimaryNode
    .querySelector(".route-pause-toggle")
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.haikuPrimaryPaused = haikuPrimaryNode.classList.contains("is-paused");
  routing.haikuPrimaryStillShowsItsRef =
    haikuPrimaryNode.querySelector("input").value;
  routing.haikuChainLengthWithPausedPrimary = window.eval(
    'chainLength("MODEL_HAIKU", "MODEL_HAIKU_FALLBACKS")',
  );
  haikuPrimaryNode
    .querySelector(".route-pause-toggle")
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.haikuPrimaryResumed = !haikuPrimaryNode.classList.contains("is-paused");

  // --- a refused pause says so in the pause panel, not only at the top of
  //     the page, and the row goes back to the state it was really in
  const opusToggle = () => nodeFor(opusFirstRow).querySelector(".route-pause-toggle");
  const messageArea = doc.getElementById("messageArea");
  routing.refusedPauseWasPausedBefore = nodeFor(opusFirstRow).classList.contains(
    "is-paused",
  );
  pauseRefusal = "MODEL_OPUS_PAUSED: the managed env file is read-only.";
  opusToggle().dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.refusedPauseSentence = statusText();
  routing.refusedPausePanelButtons = Array.from(
    statusPanel.querySelectorAll("button"),
  ).map((button) => button.textContent.trim());
  routing.refusedPauseMessageArea = messageArea.textContent.trim();
  routing.refusedPauseRowStillUnpaused = !nodeFor(opusFirstRow).classList.contains(
    "is-paused",
  );
  routing.refusedPauseButtonLabel = opusToggle().textContent.trim();
  routing.refusedPauseButtonDisabled = opusToggle().disabled;
  pauseRefusal = null;

  // --- and so does a pause that fails in transport
  pauseHttpFailure = "the server is restarting";
  opusToggle().dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.failedPauseSentence = statusText();
  routing.failedPausePanelButtons = Array.from(
    statusPanel.querySelectorAll("button"),
  ).map((button) => button.textContent.trim());
  routing.failedPauseRowStillUnpaused = !nodeFor(opusFirstRow).classList.contains(
    "is-paused",
  );
  routing.failedPauseButtonLabel = opusToggle().textContent.trim();
  pauseHttpFailure = null;

  // --- Undo disables the row's own toggle for the whole of its POST
  opusToggle().dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.beforeUndoRowPaused = nodeFor(opusFirstRow).classList.contains("is-paused");
  const undoAgain = Array.from(statusPanel.querySelectorAll("button")).find(
    (button) => button.textContent.trim() === "Undo",
  );
  let releaseUndo = () => {};
  pauseGate = new Promise((resolve) => {
    releaseUndo = resolve;
  });
  undoAgain.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  // Still in flight: the gate has not been released.
  routing.rowToggleDisabledDuringUndo = opusToggle().disabled;
  releaseUndo();
  pauseGate = null;
  await settle();
  routing.rowToggleEnabledAfterUndo = opusToggle().disabled;
  routing.afterUndoRowPaused = nodeFor(opusFirstRow).classList.contains("is-paused");


  // --- the panel is toggled by `hidden`, never by style.display
  const dismiss = Array.from(statusPanel.querySelectorAll("button")).find(
    (button) => button.textContent.trim() === "Dismiss",
  );
  if (dismiss) {
    dismiss.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    await settle();
  }
  routing.statusHiddenAfterDismiss = statusPanel.hidden;
  routing.statusInlineDisplay = statusPanel.style.display;

  // --- the arrow buttons still work
  const arrowRow = rowIds(OPUS)[1];
  const beforeArrow = chainValue(OPUS);
  nodeFor(arrowRow)
    .querySelectorAll(".model-chain-move")[0]
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  routing.arrowsStillReorder = chainValue(OPUS) !== beforeArrow;

  // --- 7.82.0: within one card a plain drop still moves, Ctrl copies
  const sonnetBeforeSameRail = chainValue(SONNET);
  routing.sonnetBeforeSameRail = sonnetBeforeSameRail;
  await clickNode(rowIds(SONNET)[1]);
  await drag(rowIds(SONNET)[1], rowIds(SONNET)[0]);
  routing.sonnetAfterSameRailPlainDrop = chainValue(SONNET);
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  await clickNode(rowIds(SONNET)[1]);
  await drag(rowIds(SONNET)[1], rowIds(SONNET)[0], { ctrlKey: true });
  routing.sonnetAfterSameRailCopy = chainValue(SONNET);
  routing.sameRailCopySentence = statusText();
  routing.sameRailCopyChips = repeatChips(SONNET, "MODEL_SONNET");
  // A second copy, then Ctrl+Z: the undo rebuilds the rail from a saved value
  // that holds a repeat, the same path a page load takes.
  await clickNode(rowIds(SONNET)[0]);
  await drag(rowIds(SONNET)[0], rowIds(SONNET)[1], { ctrlKey: true });
  routing.sonnetAfterSecondCopy = chainValue(SONNET);
  routing.secondCopyChips = repeatChips(SONNET, "MODEL_SONNET");
  doc.dispatchEvent(
    new window.KeyboardEvent("keydown", { key: "z", ctrlKey: true, bubbles: true }),
  );
  await settle();
  routing.sonnetRebuiltWithRepeat = chainValue(SONNET);
  routing.rebuiltRepeatChips = repeatChips(SONNET, "MODEL_SONNET");
  // Editing a repeated row into another model takes its chip away.
  const repeatedRow = rowIds(SONNET)[0];
  const repeatedInput = nodeFor(repeatedRow).querySelector("input");
  repeatedInput.value = "p1/s9";
  repeatedInput.dispatchEvent(new window.Event("input", { bubbles: true }));
  await settle();
  routing.chipsAfterEditingARepeat = repeatChips(SONNET, "MODEL_SONNET");
  routing.sonnetAfterEditingARepeat = chainValue(SONNET);

  // --- the primary dragged into its own chain with Ctrl lands as a row
  const sonnetBeforePrimaryCopy = chainValue(SONNET);
  routing.sonnetBeforePrimaryCopy = sonnetBeforePrimaryCopy;
  routing.sonnetPrimaryBeforePrimaryCopy = primaryValue("MODEL_SONNET");
  await clickNode("route:MODEL_SONNET");
  await drag("route:MODEL_SONNET", rowIds(SONNET)[1], { ctrlKey: true });
  routing.sonnetAfterPrimaryCopy = chainValue(SONNET);
  routing.sonnetPrimaryAfterPrimaryCopy = primaryValue("MODEL_SONNET");
  routing.primaryCopySentence = statusText();
  routing.primaryCopyChips = repeatChips(SONNET, "MODEL_SONNET");

  // --- a drag leaks no nodes
  routing.nodeCountAtEnd = doc.querySelectorAll("*").length;
  routing.strayIndicators = doc.querySelectorAll(".route-drop-indicator").length;
}

/* ------------------------------------------------------ custom providers
   The card's refresh affordance and its model-count line. jsdom cannot say
   whether the extra text fits; it can say what the card claims.

   CARDS-FIX-2 (USER 2026-11-04): the custom card is a FACE now, and the body
   it used to carry -- `.cp-details`, the dialect block, the key rail and the
   nine controls -- lives in the shared `#providerDetailModal`. Every reading
   below that used to look at the card looks at the panel instead, opened the
   way a reader opens it. Nothing was removed: this block asks the same
   questions of the same controls in their new place. */
const customProviders = {};
{
  const providersLink = navLinks.find((link) => link.dataset.view === "providers");
  if (providersLink) providersLink.click();
  await new Promise((resolve) => setTimeout(resolve, 200));
  const panel = () => doc.getElementById("providerDetailBody");
  const panelIsOpen = () => !doc.getElementById("providerDetailModal").hidden;
  const closePanel = () => {
    if (panelIsOpen()) {
      doc.dispatchEvent(
        new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
      );
    }
  };
  /* The panel is opened by a press on the card FACE -- never on a control, and
   * never while it is already open: `openCustomProviderOverlay` closes and
   * re-locks an already-open dialog, and a press on a control belongs to the
   * control. */
  const openPanel = async (node) => {
    if (panelIsOpen()) closePanel();
    await new Promise((resolve) => setTimeout(resolve, 100));
    node.click();
    await new Promise((resolve) => setTimeout(resolve, 260));
  };
  // The face: the five things, the role, and no body of its own.
  const card = doc.querySelector('[data-custom-provider="custom_acme"]');
  customProviders.present = Boolean(card);
  if (card) {
    customProviders.faceChildren = Array.from(card.children).map(
      (node) => node.className.split(" ")[0],
    );
    customProviders.faceControls = Array.from(card.querySelectorAll("button")).map(
      (node) => node.textContent,
    );
    customProviders.faceClass = card.className;
    customProviders.faceRole = card.getAttribute("role");
    customProviders.faceDataKeys = card.querySelectorAll("[data-key]").length;
    const button = card.querySelector(".test-button");
    customProviders.buttonLabel = button.textContent;
    // The count and the details line are read from the panel, where they now
    // live. Refresh models changes the control on the face; `.cp-details` in
    // the panel is refreshed with it.
    await openPanel(card);
    customProviders.panelOpened = panelIsOpen();
    customProviders.aPanelCarriesTheDetails = Boolean(
      panel() && panel().querySelector(".cp-details"),
    );
    customProviders.detailsBefore = panel().querySelector(".cp-details").textContent;
    closePanel();
    await new Promise((resolve) => setTimeout(resolve, 120));
    button.click();
    await new Promise((resolve) => setTimeout(resolve, 300));
    await openPanel(card);
    customProviders.detailsAfter = panel().querySelector(".cp-details").textContent;
    closePanel();
    await new Promise((resolve) => setTimeout(resolve, 120));
    customProviders.pillAfter = card.querySelector(".status-pill").textContent;
    customProviders.detectAfter = card.querySelector(".pv-detect").textContent;
  }

  // A create whose discovery failed must not settle into a healthy card.
  // 8.92.0: "Add custom provider" opens the dialog in create mode -- the form
  // is inside it, and Save is the form's own submit button.
  doc.getElementById("addCustomProviderButton").click();
  await new Promise((resolve) => setTimeout(resolve, 120));
  customProviders.createDialog = {
    opened: panelIsOpen(),
    title: doc.getElementById("providerDetailTitle").textContent,
    formInsideDialog: Boolean(
      doc.getElementById("providerDetailBody")?.querySelector("#customProviderForm"),
    ),
    apiKeyVisible: !doc.getElementById("cpApiKeyField").hidden,
  };
  doc.getElementById("cpDisplayName").value = "Bad AI";
  doc.getElementById("cpBaseUrl").value = "https://bad.example/v1";
  doc.getElementById("cpApiKey").value = "sk-test-key";
  doc.getElementById("cpSubmitButton").click();
  await new Promise((resolve) => setTimeout(resolve, 300));
  customProviders.createDialog.currentClosed = !panelIsOpen();
  const failedCard = doc.querySelector('[data-custom-provider="custom_bad_ai"]');
  customProviders.failedPill = failedCard
    ? failedCard.querySelector(".status-pill").textContent
    : null;
  // `provider-meta` is the panel's base-URL line; the failure's own sentence
  // is the Detect control's tooltip on the face.
  customProviders.failedMeta = failedCard
    ? failedCard.querySelector(".pv-detect").title
    : null;
  if (failedCard) {
    await openPanel(failedCard);
    customProviders.failedDetails = panel().querySelector(".cp-details").textContent;
    closePanel();
    await new Promise((resolve) => setTimeout(resolve, 120));
  } else {
    customProviders.failedDetails = null;
  }
  const banner = doc.getElementById("messageArea");
  customProviders.message = banner ? banner.textContent : "";

  // The learned dialect, the hand-edit field, and the per-key health a custom
  // pool has always had and never showed -- all in the panel now.
  const acme = doc.querySelector('[data-custom-provider="custom_acme"]');
  if (acme) {
    await openPanel(acme);
    const body = panel();
    customProviders.dialectLabel = textOf(body, ".cp-dialect-label");
    const edit = body.querySelector(".cp-dialect-edit");
    customProviders.dialectValue = edit ? edit.value : null;
    customProviders.probeButton = textOf(body, ".cp-dialect-probe");
    customProviders.toggleLabel = textOf(body, ".cp-toggle");
    customProviders.keyHealthStates = Array.from(
      body.querySelectorAll(".cp-key-health .key-health-badge"),
    ).map((el) => el.textContent);
    customProviders.keyBenches = Array.from(
      body.querySelectorAll(".cp-key-health .key-model-benches"),
    ).map((el) => el.textContent);
    customProviders.keyRowCount = body.querySelectorAll(".cp-key-row").length;
    closePanel();
    await new Promise((resolve) => setTimeout(resolve, 120));
  }

  // The 7.33.0 control: which wire APIs this host serves. The create above
  // went out with the default ticked; opening Edit on a host that declares two
  // must tick exactly those two, and the help text must be on the page beside
  // them (the 7.29.1 contract, which the hand-written custom form is not
  // otherwise covered by).
  customProviders.createdSurfaces = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path === "/admin/api/custom-providers" && entry.method === "POST",
    );
    return sent.length ? sent[sent.length - 1].body.surfaces : null;
  })();
  // 8.92.0: the whole recorded create body, to pin it equal to the old form's.
  customProviders.createdBody = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path === "/admin/api/custom-providers" && entry.method === "POST",
    );
    return sent.length ? sent[sent.length - 1].body : null;
  })();
  // 8.92.0: there is no Edit button -- opening the card IS the form. The
  // panel stays open while the settings are read and the Save is pressed; the
  // PATCH below closes it. `editButtonPresent` is read to pin its absence.
  const acmeCard = doc.querySelector('[data-custom-provider="custom_acme"]');
  customProviders.editButtonPresent = false;
  if (acmeCard) {
    await openPanel(acmeCard);
    customProviders.editButtonPresent = Boolean(panel().querySelector(".cp-edit"));
  }
  customProviders.surfaceLabels = Array.from(
    doc.querySelectorAll("#cpSurfaces .cp-surface span"),
  ).map((el) => el.textContent);
  customProviders.surfaceChecked = Array.from(
    doc.querySelectorAll("#cpSurfaces input[type=checkbox]"),
  )
    .filter((box) => box.checked)
    .map((box) => box.value);
  customProviders.surfaceHelp = textOf(doc, "#desc-cpSurfaces");
  // 7.67.0: the Media endpoints group beside it, built the same way.
  customProviders.mediaLabels = Array.from(
    doc.querySelectorAll("#cpMediaOperations .cp-surface span"),
  ).map((el) => el.textContent);
  customProviders.mediaChecked = Array.from(
    doc.querySelectorAll("#cpMediaOperations input[type=checkbox]"),
  )
    .filter((box) => box.checked)
    .map((box) => box.value);
  customProviders.mediaHelp = textOf(doc, "#desc-cpMediaOperations");
  const affinitySelect = doc.getElementById("cpCacheAffinity");
  const baseUrlInput = doc.getElementById("cpBaseUrl");
  const affinityHint = doc.getElementById("cpCacheAffinityHint");
  customProviders.cacheAffinityOptions = affinitySelect
    ? Array.from(affinitySelect.options).map((o) => o.value)
    : [];
  customProviders.cacheAffinityInitialValue = affinitySelect
    ? affinitySelect.value
    : null;
  customProviders.cacheAffinityHintProbes = {};
  if (baseUrlInput && affinitySelect && affinityHint) {
    const originalUrl = baseUrlInput.value;
    const probeHosts = [
      ["global", "https://api.mistral.ai/v1"],
      ["euUpper", "https://API.EU.MISTRAL.AI/v1"],
      ["us", "https://api.us.mistral.ai/v1"],
      ["spoofSuffix", "https://api.mistral.ai.evil.example/v1"],
      ["spoofPrefix", "https://evil-api.mistral.ai.attacker.com/v1"],
      ["spoofQuery", "https://example.com/?next=https://api.mistral.ai"],
    ];
    for (const [label, probeUrl] of probeHosts) {
      baseUrlInput.value = probeUrl;
      baseUrlInput.dispatchEvent(new window.Event("input", { bubbles: true }));
      customProviders.cacheAffinityHintProbes[label] = {
        hidden: affinityHint.hidden,
        selectValue: affinitySelect.value,
      };
    }
    baseUrlInput.value = originalUrl;
    baseUrlInput.dispatchEvent(new window.Event("input", { bubbles: true }));
    affinitySelect.value = "both";
  }
  const transcribeBox = doc.querySelector(
    '#cpMediaOperations input[data-cp-media-operation="transcribe"]',
  );
  if (transcribeBox) transcribeBox.checked = true;
  const transcribeEncodingSelect = doc.querySelector(
    '#cpMediaOperations select[data-cp-media-encoding="transcribe"]',
  );
  customProviders.mediaEncodingOptions = transcribeEncodingSelect
    ? Array.from(transcribeEncodingSelect.options).map((o) => o.value)
    : [];
  if (transcribeEncodingSelect) transcribeEncodingSelect.value = "json";
  const messagesBox = doc.querySelector(
    '#cpSurfaces input[data-cp-surface="messages"]',
  );
  if (messagesBox) {
    messagesBox.checked = true;
    // Save: the form's submit event, the same handler the button and Enter key
    // reach.
    doc
      .getElementById("customProviderForm")
      .dispatchEvent(
        new window.Event("submit", { bubbles: true, cancelable: true }),
      );
    await new Promise((resolve) => setTimeout(resolve, 200));
  }
  // The save closes the form's dialog; make sure nothing is left open for the
  // blocks after this one.
  if (panelIsOpen()) closePanel();
  await new Promise((resolve) => setTimeout(resolve, 80));
  customProviders.patchedSurfaces = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path.startsWith("/admin/api/custom-providers/") &&
        entry.method === "PATCH",
    );
    return sent.length ? sent[sent.length - 1].body.surfaces : null;
  })();
  // 8.92.0: the whole recorded edit body, to pin it equal to the old form's.
  customProviders.patchedBody = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path.startsWith("/admin/api/custom-providers/") &&
        entry.method === "PATCH",
    );
    return sent.length ? sent[sent.length - 1].body : null;
  })();
  customProviders.patchedMedia = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path.startsWith("/admin/api/custom-providers/") &&
        entry.method === "PATCH",
    );
    return sent.length ? sent[sent.length - 1].body.media_operations : null;
  })();
  customProviders.patchedMediaEncodings = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path.startsWith("/admin/api/custom-providers/") &&
        entry.method === "PATCH",
    );
    return sent.length ? sent[sent.length - 1].body.media_encodings : null;
  })();
  customProviders.patchedCacheAffinity = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path.startsWith("/admin/api/custom-providers/") &&
        entry.method === "PATCH",
    );
    return sent.length ? sent[sent.length - 1].body.cache_affinity : null;
  })();
  customProviders.createdMedia = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path === "/admin/api/custom-providers" && entry.method === "POST",
    );
    return sent.length ? sent[sent.length - 1].body.media_operations : null;
  })();
  customProviders.createdCacheAffinity = (() => {
    const sent = fetchBodies.filter(
      (entry) =>
        entry.path === "/admin/api/custom-providers" && entry.method === "POST",
    );
    return sent.length ? sent[sent.length - 1].body.cache_affinity : null;
  })();
  customProviders.detailsWithAffinityOff =
    typeof window.customProviderDetailsText === "function"
      ? window.customProviderDetailsText({
          key_count: 1,
          credential_rotation: "failover",
          model_count: 2,
          surfaces: ["chat_completions"],
          media_operations: [],
          cache_affinity: "off",
        })
      : null;
  customProviders.detailsWithAffinityBoth =
    typeof window.customProviderDetailsText === "function"
      ? window.customProviderDetailsText({
          key_count: 1,
          credential_rotation: "failover",
          model_count: 2,
          surfaces: ["chat_completions"],
          media_operations: [],
          cache_affinity: "both",
        })
      : null;
}

// ------------------------------------------------------------ coding agents
// Every listed agent starts on the global chain, which is the state twelve of
// the thirteen are in on any real install.
for (const agent of ROUTES["/admin/api/harnesses"].harnesses || []) {
  if (!agent.catalogue) continue;
  ROUTES["/admin/api/harness-tiers"].harnesses[agent.id] = Object.fromEntries(
    ROUTES["/admin/api/harness-tiers"].tiers.map((tier) => [
      tier.id,
      {
        override: false,
        model: "",
        fallbacks: [],
        paused: [],
        resolved: { ...tier.global, source: "global" },
      },
    ]),
  );
}

const codingAgentsLink = navLinks.find(
  (link) => link.dataset.view === "coding_agents",
);
const codingAgents = { present: Boolean(codingAgentsLink) };
const desktopApps = { present: false };
if (codingAgentsLink) {
  codingAgentsLink.click();
  await new Promise((resolve) => setTimeout(resolve, 160));
  const list = doc.getElementById("codingAgentsList");
  const cards = Array.from(list.querySelectorAll(".coding-agent-card"));
  const flatten = (el) => (el.textContent || "").replace(/\s+/g, " ").trim();
  codingAgents.cardCount = cards.length;
  codingAgents.cards = cards.map((card) => ({
    id: card.dataset.harness,
    title: card.querySelector("h4").textContent,
    state: card.querySelector(".agent-state").textContent,
    installed: card.querySelector(".agent-state").classList.contains("installed"),
    unavailable: card.querySelector(".agent-state").classList.contains("unavailable"),
    unavailableReason: card.querySelector(".agent-unavailable-reason")
      ? flatten(card.querySelector(".agent-unavailable-reason"))
      : null,
    command: card.querySelector(".agent-command")
      ? card.querySelector(".agent-command").textContent
      : null,
    commandLines: Array.from(card.querySelectorAll(".agent-command-row")).map(
      (row) => ({
        command: row.querySelector(".agent-command-line").textContent,
        kind: row.dataset.kind,
        help: row.querySelector(".agent-command-help")
          ? flatten(row.querySelector(".agent-command-help"))
          : null,
        hasCopy: Boolean(row.querySelector(".guide-copy-button")),
      }),
    ),
    meta: flatten(card.querySelector(".agent-meta")),
    metaTerms: Array.from(card.querySelectorAll(".agent-meta dt")).map(
      (dt) => dt.textContent,
    ),
    metaValues: Array.from(card.querySelectorAll(".agent-meta dd")).map(
      (dd) => dd.textContent,
    ),
    defaulted: card.querySelector(".agent-defaulted")
      ? flatten(card.querySelector(".agent-defaulted"))
      : null,
    installHint: card.querySelector(".agent-install-hint")
      ? flatten(card.querySelector(".agent-install-hint"))
      : null,
  }));
  codingAgents.gatewayNote = flatten(doc.getElementById("codingAgentsGatewayNote"));

  /* ------------------------------------------------- desktop apps
     Six cards covering every state a probe can return, plus the two card
     shapes that have no button at all. What is asserted here is what the
     server's answer *became* in the DOM: the badge, the preview the plan
     button fetched, and which of the two undo modes each card offers. */
  const desktopList = doc.getElementById("desktopAppsList");
  const desktopCards = Array.from(
    desktopList.querySelectorAll(".desktop-app-card"),
  );
  desktopApps.present = Boolean(desktopList);
  desktopApps.cardCount = desktopCards.length;
  desktopApps.ownershipNote = flatten(
    doc.getElementById("desktopAppsOwnershipNote"),
  );
  desktopApps.cards = desktopCards.map((card) => ({
    id: card.dataset.desktopApp,
    title: card.querySelector("h4").textContent,
    badge: card.querySelector(".agent-state").textContent,
    badgeState: card.querySelector(".agent-state").dataset.state,
    drifted: card.querySelector(".agent-state").classList.contains("drifted"),
    unavailable: card
      .querySelector(".agent-state")
      .classList.contains("unavailable"),
    unavailableReason: card.querySelector(".agent-unavailable-reason")
      ? flatten(card.querySelector(".agent-unavailable-reason"))
      : null,
    driftNote: card.querySelector(".desktop-drift-note")
      ? flatten(card.querySelector(".desktop-drift-note"))
      : null,
    metaTerms: Array.from(card.querySelectorAll(".desktop-app-meta dt")).map(
      (dt) => dt.textContent,
    ),
    metaValues: Array.from(card.querySelectorAll(".desktop-app-meta dd")).map(
      (dd) => dd.textContent,
    ),
    hasConfigure: Boolean(card.querySelector('[data-role="configure"]')),
    configureLabel: card.querySelector('[data-role="configure"]')
      ? card.querySelector('[data-role="configure"]').textContent
      : null,
    hasPreview: Boolean(card.querySelector('[data-role="preview"]')),
    hasUndo: Boolean(card.querySelector('[data-role="undo"]')),
    undoModes: Array.from(
      card.querySelectorAll('[data-role="undo-mode"] option'),
    ).map((option) => ({
      value: option.value,
      label: option.textContent,
      disabled: option.disabled,
    })),
    hasDefaultModelCheckbox: Boolean(
      card.querySelector('[data-role="default-model"]'),
    ),
    instructionLabels: Array.from(
      card.querySelectorAll(".desktop-instruction-label"),
    ).map((label) => label.textContent),
    instructionValues: Array.from(
      card.querySelectorAll(".desktop-instruction-value"),
    ).map((value) => value.textContent),
    copyButtons: card.querySelectorAll(".desktop-copy-button").length,
    notes: Array.from(card.querySelectorAll(".desktop-app-notes p")).map((p) =>
      flatten(p),
    ),
  }));

  // Press "What will this write?" on the one card whose plan the fixture
  // serves, and record what landed in the preview block.
  const codexCard = desktopList.querySelector(
    '.desktop-app-card[data-desktop-app="codex_desktop"]',
  );
  if (codexCard) {
    codexCard.querySelector('[data-role="preview"]').click();
    await new Promise((resolve) => setTimeout(resolve, 120));
    const preview = codexCard.querySelector(".desktop-preview");
    desktopApps.preview = {
      hidden: preview.hidden,
      text: preview.textContent,
    };
  }

  /* 7.100.0: MCC's media server in each app's own file. One press of Add
     MCP server shows the plan and writes nothing; Write it is the write. */
  const fileControl = (id) =>
    desktopList.querySelector(`.desktop-mcp-control[data-desktop-mcp="${id}"]`);
  const captureFile = (id) => {
    const host = fileControl(id);
    if (!host) return null;
    const pill = host.querySelector(".status-pill");
    const one = (selector) =>
      host.querySelector(selector) ? flatten(host.querySelector(selector)) : null;
    return {
      inCard: Boolean(host.closest(`.desktop-app-card[data-desktop-app="${id}"]`)),
      pill: pill ? pill.textContent : null,
      pillState: pill ? pill.dataset.mcpState : null,
      state: one(".mcp-media-state"),
      buttons: Array.from(
        host.querySelectorAll('[data-role="mcp-add"], [data-role="mcp-remove"]'),
      ).map((button) => ({
        label: button.textContent,
        action: button.dataset.mcpAction,
        disabled: button.disabled,
      })),
      metaTerms: Array.from(host.querySelectorAll(".desktop-mcp-meta dt")).map(
        (dt) => dt.textContent,
      ),
      metaValues: Array.from(host.querySelectorAll(".desktop-mcp-meta dd")).map(
        (dd) => dd.textContent,
      ),
      notes: Array.from(host.querySelectorAll(".mcp-media-note")).map(flatten),
      pending: one(".mcp-media-pending"),
    };
  };
  desktopApps.mcpFiles = Object.fromEntries(
    [
      "codex_desktop",
      "opencode_desktop",
      "claude_desktop",
      "codex_removed",
      "roo_code",
      "goose_desktop",
    ].map((id) => [id, captureFile(id)]),
  );
  const mcpAdd = fileControl("codex_desktop")
    ? fileControl("codex_desktop").querySelector('[data-role="mcp-add"]')
    : null;
  if (mcpAdd) {
    const mcpBefore = fetchBodies.length;
    const since = () => fetchBodies.slice(mcpBefore);
    mcpAdd.click();
    await settle();
    const host = fileControl("codex_desktop");
    const preview = host.querySelector('[data-role="mcp-preview"]');
    const write = host.querySelector('[data-role="mcp-write"]');
    desktopApps.mcpFlow = {
      planPosts: since()
        .filter((entry) => entry.path === "/admin/api/desktop-apps/codex_desktop/mcp/plan")
        .map((entry) => ({ method: entry.method, body: entry.body })),
      writesBeforeConfirm: since().filter(
        (entry) => entry.path === "/admin/api/desktop-apps/codex_desktop/mcp",
      ).length,
      previewHidden: preview.hidden,
      previewText: preview.textContent,
      confirmHidden: write.closest(".desktop-action-row").hidden,
      confirmLabel: write.textContent,
    };
    write.click();
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 80));
    desktopApps.mcpFlow.writes = since()
      .filter((entry) => entry.path === "/admin/api/desktop-apps/codex_desktop/mcp")
      .map((entry) => ({ method: entry.method, body: entry.body }));
    desktopApps.mcpFlow.after = captureFile("codex_desktop");
    const status = fileControl("codex_desktop").querySelector(".desktop-app-status");
    desktopApps.mcpFlow.status = status ? flatten(status) : null;
  }

  /* ------------------------------------------------------------- tiers
     Five rows per agent that has a picker, none for the one that does not,
     and the same rail component the Model Config page draws once Override is
     pressed. jsdom proves what the gesture did to the DOM and what went out on
     the wire; it cannot prove the rail's grid, which is checked in a browser. */
  const tierCard = (id) => list.querySelector(`.coding-agent-card[data-harness="${id}"]`);
  const tierRows = (id) =>
    Array.from((tierCard(id) || doc).querySelectorAll(".agent-tier"));
  const tierRow = (id, tier) =>
    tierRows(id).find((row) => row.dataset.tier === tier) || null;

  const tiers = {};
  // The fresh-install run lists no agents at all, so there is nothing to
  // exercise and nothing to assert; the shape stays present so the driver can
  // tell "no agents" from "no tiers section".
  tiers.present = Boolean(tierRow("codex", "best"));
  tiers.rowsPerAgent = Object.fromEntries(
    codingAgents.cards.map((card) => [card.id, tierRows(card.id).length]),
  );
  if (!tiers.present) {
    codingAgents.tiers = tiers;
  } else {
  tiers.labels = tierRows("codex").map(
    (row) => row.querySelector(".agent-tier-name").textContent,
  );
  tiers.refs = tierRows("codex").map(
    (row) => row.querySelector(".agent-tier-ref").textContent,
  );
  tiers.inheritedReadout = flatten(
    tierRow("codex", "medium").querySelector(".agent-tier-readout"),
  );
  tiers.inheritedChip = tierRow("codex", "medium")
    .querySelector(".route-state")
    .textContent;
  tiers.railsBeforeOverride = tierRow("codex", "best").querySelectorAll(".route-rail").length;

  // --- Override reveals the shared rail component.
  tierRow("codex", "best")
    .querySelector(".agent-tier-actions button")
    .click();
  await new Promise((resolve) => setTimeout(resolve, 60));
  const best = () => tierRow("codex", "best");
  tiers.railsAfterOverride = best().querySelectorAll(".route-rail").length;
  tiers.primaryValue = best().querySelector(".route-node.is-primary input").value;
  tiers.chainRows = best().querySelectorAll(".model-chain-row").length;
  tiers.overrideChip = best().querySelector(".route-state").textContent;
  tiers.hasGrip = Boolean(best().querySelector("[data-route-id]"));
  tiers.hasPauseButton = Boolean(best().querySelector(".route-pause-toggle"));
  tiers.actionLabels = Array.from(
    best().querySelectorAll(".agent-tier-actions button"),
  ).map((button) => button.textContent);

  // --- The rail's inputs must never join the settings diff.
  tiers.changedValuesKeys = Object.keys(window.eval("changedValues()"));
  tiers.dirtyAfterOverride = doc.getElementById("applyButton").disabled;

  // --- A pointer drag inside the agent's own rail. MouseEvent, never
  //     PointerEvent: jsdom implements neither PointerEvent nor DataTransfer,
  //     which is why the product's drags are built on pointer events at all.
  const railNodes = () =>
    Array.from(best().querySelectorAll("[data-route-id]"));
  const before = railNodes().map(
    (node) => (node.querySelector("input") || {}).value,
  );
  const grip = railNodes()[1] && railNodes()[1].querySelector(".route-drag-grip");
  if (grip) {
    grip.dispatchEvent(new window.MouseEvent("pointerdown", { bubbles: true }));
    railNodes()[0].dispatchEvent(
      new window.MouseEvent("pointerover", { bubbles: true, clientY: 0 }),
    );
    doc.dispatchEvent(new window.MouseEvent("pointerup", { bubbles: true }));
    await new Promise((resolve) => setTimeout(resolve, 40));
  }
  tiers.dragBefore = before;
  tiers.dragAfter = railNodes().map(
    (node) => (node.querySelector("input") || {}).value,
  );

  // --- Revert to global deletes the entry and the rail with it.
  const revert = Array.from(
    best().querySelectorAll(".agent-tier-actions button"),
  ).find((button) => button.textContent === "Revert to global");
  if (revert) {
    revert.click();
    await new Promise((resolve) => setTimeout(resolve, 60));
  }
  tiers.railsAfterRevert = tierRow("codex", "best").querySelectorAll(".route-rail").length;
  tiers.readoutAfterRevert = flatten(
    tierRow("codex", "best").querySelector(".agent-tier-readout"),
  );
  tiers.posts = fetchBodies
    .filter((entry) => entry.path === "/admin/api/harness-tiers")
    .map((entry) => entry.body);
  codingAgents.tiers = tiers;
  }
}

/* ------------------------------------------------ MCC media server (7.99.0)
   The user's 2026-10-18 12:53 wording: an explicit Add MCP server / Remove
   MCP server button on each agent card, showing the current state; the MCC
   media server card; and the one setting, drawn at the foot of the page. One
   press of Add proves what is sent and that the button flips. */
const mcpMedia = { present: false };
if (codingAgentsLink) {
  codingAgentsLink.click();
  await settle();
  await new Promise((resolve) => setTimeout(resolve, 160));
  const flat = (el) => (el ? (el.textContent || "").replace(/\s+/g, " ").trim() : null);
  const captureControls = () =>
    Object.fromEntries(
      Array.from(doc.querySelectorAll(".mcp-media-control")).map((host) => {
        const button = host.querySelector(".mcp-media-button");
        return [
          host.dataset.mcpApp,
          {
            hidden: host.hidden,
            inDesktopCard: Boolean(host.closest(".desktop-app-card")),
            state: flat(host.querySelector(".mcp-media-state")),
            button: button ? button.textContent : null,
            action: button ? button.dataset.mcpAction : null,
            disabled: button ? button.disabled : null,
            pending: flat(host.querySelector(".mcp-media-pending")),
            notes: Array.from(host.querySelectorAll(".mcp-media-note")).map(flat),
          },
        ];
      }),
    );
  mcpMedia.present = Boolean(doc.getElementById("mcpMediaServerCard"));
  mcpMedia.before = captureControls();
  const serverBody = doc.getElementById("mcpMediaServerBody");
  mcpMedia.serverCard = flat(serverBody);
  mcpMedia.serverPill = flat(serverBody && serverBody.querySelector(".status-pill"));
  mcpMedia.copyBlocks = serverBody
    ? Array.from(serverBody.querySelectorAll(".mcp-media-copy")).map((pre) => pre.textContent)
    : [];
  mcpMedia.rails = serverBody
    ? Array.from(serverBody.querySelectorAll(".mcp-media-rails li")).map(flat)
    : [];
  const heading = doc.getElementById("mcpMediaHeading");
  const guide = heading ? heading.querySelector(".guide-link") : null;
  mcpMedia.guideAnchor = guide ? guide.dataset.guideAnchor : null;
  mcpMedia.guideLabel = guide ? guide.textContent : null;
  const settingsHost = doc.getElementById("codingAgentsSettings");
  const fieldSelector =
    "input[data-key='MCP_MEDIA_APPS'], textarea[data-key='MCP_MEDIA_APPS']";
  const field = settingsHost ? settingsHost.querySelector(fieldSelector) : null;
  mcpMedia.fieldRendered = Boolean(field);
  mcpMedia.fieldValue = field ? field.value : null;
  const addButton = Array.from(doc.querySelectorAll(".mcp-media-button")).find(
    (button) => button.dataset.mcpApp === "claude",
  );
  const bodiesBefore = fetchBodies.length;
  if (addButton) {
    addButton.click();
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 80));
  }
  mcpMedia.posted = fetchBodies
    .slice(bodiesBefore)
    .filter((entry) => entry.path === "/admin/api/mcp-media/apps")
    .map((entry) => ({ method: entry.method, body: entry.body }));
  mcpMedia.after = captureControls();
  const fieldAfter = settingsHost ? settingsHost.querySelector(fieldSelector) : null;
  mcpMedia.fieldValueAfter = fieldAfter ? fieldAfter.value : null;
  mcpMedia.fieldOriginalAfter = fieldAfter ? fieldAfter.dataset.original : null;
  mcpMedia.messageAfter = flat(doc.getElementById("messageArea"));
}

const rtkToggleContainer = doc.getElementById("rtkAgentToggles");
const rtkToggles = rtkToggleContainer
  ? Array.from(rtkToggleContainer.querySelectorAll("input[type=checkbox]")).map(
      (input) => ({
        id: input.id,
        harness: input.dataset.harness,
        checked: input.checked,
        label: (input.parentElement.textContent || "").trim(),
      }),
    )
  : null;

// The Claude subscription card renders from the /sources endpoint, so its
// two interesting states are driven by data rather than by a gesture: a live
// credential with observed usage windows, and a credential MCC has never seen
// a rate-limit header for. Both go through the same renderer.
const anthropicOAuthCard = (() => {
  const render = (sources) => {
    const list = doc.createElement("div");
    const buttons = [
      doc.createElement("button"),
      doc.createElement("button"),
      doc.createElement("button"),
      doc.createElement("button"),
    ];
    buttons.status = doc.createElement("div");
    buttons.details = list;
    window.eval("renderAnthropicOAuthDetails")(list, sources, buttons);
    return {
      hidden: list.hidden,
      text: (list.textContent || "").replace(/\s+/g, " ").trim(),
      expired: Array.from(list.querySelectorAll(".value-expired")).map((node) =>
        (node.textContent || "").trim(),
      ),
      rows: Array.from(list.querySelectorAll(".oauth-account-row")).map((row) => ({
        accountId: row.dataset.accountId,
        name: (row.querySelector(".oauth-account-name")?.textContent || "").trim(),
        refresh: (
          row.querySelector(".oauth-account-refresh")?.textContent || ""
        ).trim(),
        disconnect: (
          row.querySelector(".oauth-account-disconnect")?.textContent || ""
        ).trim(),
        text: (row.textContent || "").replace(/\s+/g, " ").trim(),
      })),
      loginLabel: buttons[1].textContent,
    };
  };
  const now = Math.round(Date.now() / 1000);
  const liveAccount = {
    available: true,
    account_id: "uuid-one",
    name: "first@example.test",
    origin: "mcc",
    ordinal: 1,
    subscription_type: "max",
    rate_limit_tier: "default_claude_max_5x",
    source: "mcc",
    expires_at: now + 3600,
    refresh_token_expires_at: now + 259200,
    scopes: ["user:inference", "user:profile"],
    has_inference_scope: true,
    windows: {
      observed: true,
      status: "session-limit-reached",
      five_hour_utilization: "1.0",
      five_hour_reset: "1788393000",
      weekly_utilization: "0.41",
      weekly_reset: "1788433200",
      overage_status: "rejected",
      reset: "not yet observed",
    },
  };
  const live = render({
    claude_code: { available: false },
    mcc: liveAccount,
    accounts: [liveAccount],
    windows: liveAccount.windows,
  });
  // Two accounts, each with its own name, its own origin and its own windows.
  const twoAccounts = render({
    claude_code: { available: false },
    mcc: liveAccount,
    accounts: [
      liveAccount,
      {
        available: true,
        account_id: "uuid-two",
        name: "second@example.test",
        origin: "claude-code",
        origin_path: "C:/Users/someone/.claude/.credentials.json",
        write_back_effective: true,
        ordinal: 2,
        subscription_type: "pro",
        source: "mcc",
        expires_at: now + 7200,
        scopes: ["user:inference"],
        has_inference_scope: true,
        windows: { observed: false },
      },
    ],
    windows: liveAccount.windows,
  });
  const unobserved = render({
    claude_code: { available: false },
    mcc: { available: false },
    accounts: [
      {
        available: true,
        account_id: "uuid-one",
        name: "",
        masked_token: "sk-a…z9",
        origin: "mcc",
        ordinal: 1,
        subscription_type: "max",
        source: "mcc",
        expires_at: now - 3600,
        scopes: ["user:profile"],
        has_inference_scope: false,
        windows: { observed: false },
      },
    ],
    windows: { observed: false },
  });
  const absent = render({
    claude_code: { available: false },
    mcc: { available: false },
    accounts: [],
    windows: { observed: false },
  });
  return { live, twoAccounts, unobserved, absent };
})();

/* "Sign in" becomes "Sign in another account" the moment anything is stored.
   That is the whole difference between "this will replace what I have" and
   "this will give me a second account", so it is asserted from the real
   refresher against the real payload rather than from the renderer alone. */
const anthropicOAuthSignInLabel = await (async () => {
  const read = async (accounts) => {
    ROUTES["/admin/api/anthropic-oauth/sources"] = {
      claude_code: { available: false },
      mcc: accounts[0] || { available: false },
      accounts,
      windows: { observed: false },
    };
    const importButton = doc.createElement("button");
    const loginButton = doc.createElement("button");
    loginButton.textContent = "Sign in with Anthropic";
    const status = doc.createElement("div");
    const details = doc.createElement("div");
    const buttons = [
      importButton,
      loginButton,
      doc.createElement("button"),
      doc.createElement("button"),
    ];
    buttons.status = status;
    buttons.details = details;
    await window.eval("refreshAnthropicOAuthSources")(
      importButton,
      status,
      details,
      buttons,
    );
    return {
      label: loginButton.textContent,
      status: (status.textContent || "").replace(/\s+/g, " ").trim(),
      managedEnabled: !buttons[2].disabled,
    };
  };
  const empty = await read([]);
  const stored = await read([
    {
      available: true,
      account_id: "uuid-one",
      name: "first@example.test",
      subscription_type: "max",
      source: "mcc",
      scopes: [],
      windows: { observed: false },
    },
  ]);
  delete ROUTES["/admin/api/anthropic-oauth/sources"];
  return { empty, stored };
})();

/* The Claude-subscription card's warning, as the real builder draws it
   (7.97.0): it names every client the gate admits since 7.92.1. */
const anthropicOAuthWarning = await (async () => {
  ROUTES["/admin/api/anthropic-oauth/sources"] = {
    claude_code: { available: false },
    mcc: { available: false },
    accounts: [],
    windows: { observed: false },
  };
  const wrapper = doc.createElement("div");
  window.eval("buildAnthropicOAuthControl")(wrapper);
  await new Promise((resolve) => setTimeout(resolve, 0));
  delete ROUTES["/admin/api/anthropic-oauth/sources"];
  const warning = wrapper.querySelector(".guide-note-warn");
  return {
    text: ((warning && warning.textContent) || "").replace(/\s+/g, " ").trim(),
  };
})();

/* ------------------------------------------------------ the Image rail (7.60.0)
   A media rail is drawn as its own card with the ordinary rail editor; none
   of its three settings may fall into the leftovers grid. */
const imageRail = {};
{
  const routingLinkForImage = navLinks.find(
    (link) => link.dataset.view === "model_config",
  );
  if (routingLinkForImage) {
    routingLinkForImage.click();
    await settle();
    const card = doc.querySelector(".route-media");
    imageRail.card = Boolean(card);
    imageRail.heading = card ? card.querySelector("h4")?.textContent || "" : "";
    imageRail.primaryInCard = Boolean(
      card && card.querySelector("[data-model-key='MODEL_IMAGE']"),
    );
    imageRail.headings = Array.from(doc.querySelectorAll(".route-media h4")).map(
      (heading) => heading.textContent,
    );
    imageRail.speechPrimaryInCard = Boolean(
      doc.querySelector(".route-media [data-model-key='MODEL_TTS']"),
    );
    imageRail.inTheLeftovers = [
      "MODEL_IMAGE",
      "MODEL_IMAGE_FALLBACKS",
      "MODEL_IMAGE_PAUSED",
      "MODEL_TTS",
      "MODEL_TTS_FALLBACKS",
      "MODEL_TTS_PAUSED",
      "MODEL_ASR",
      "MODEL_ASR_FALLBACKS",
      "MODEL_ASR_PAUSED",
      "MODEL_VIDEO",
      "MODEL_VIDEO_FALLBACKS",
      "MODEL_VIDEO_PAUSED",
      "MODEL_OCR",
      "MODEL_OCR_FALLBACKS",
      "MODEL_OCR_PAUSED",
      "MODEL_AUDIO_GEN",
      "MODEL_AUDIO_GEN_FALLBACKS",
      "MODEL_AUDIO_GEN_PAUSED",
    ]
      .filter((key) => doc.querySelector(`.route-layout > .field-grid [data-key='${key}']`));
    /* 7.99.0: under each media rail, how a coding agent reaches it -- shown
       only -- with a link to the Coding agents page. */
    imageRail.mcpNotes = Array.from(doc.querySelectorAll(".route-mcp-note")).map(
      (note) => ({
        rail: note.dataset.mcpRail,
        inMediaCard: Boolean(note.closest(".route-media")),
        text: (note.textContent || "").replace(/\s+/g, " ").trim(),
        link: note.querySelector(".route-mcp-link")?.textContent || null,
      }),
    );
    const mcpLink = doc.querySelector(".route-mcp-link");
    if (mcpLink) {
      mcpLink.click();
      await settle();
      imageRail.mcpLinkView =
        doc.querySelector(".admin-view.active")?.dataset.view || null;
    }
  }
}

/* --------------------------------------------------- the vision adapter mode
   Two things the mode has to do on this page: sit inside the adapter's own
   card rather than in the leftovers grid, and change what the hop under each
   blind tier claims -- in describe mode the arrow no longer means "your
   request goes here". */
const visionMode = {};
{
  const routingLinkAgain = navLinks.find(
    (link) => link.dataset.view === "model_config",
  );
  if (routingLinkAgain) {
    routingLinkAgain.click();
    await settle();
    const card = doc.querySelector(".route-vision");
    const control = card ? card.querySelector(".route-vision-mode select") : null;
    visionMode.insideTheCard = Boolean(control);
    visionMode.inTheLeftovers = Boolean(
      doc.querySelector(".route-layout > .field-grid [data-key='VISION_ADAPTER_MODE']"),
    );
    visionMode.options = control
      ? Array.from(control.options).map((option) => option.value)
      : [];
    visionMode.value = control ? control.value : null;
    // The card renders the mode under the rail and above the "currently
    // covers" summary; reading the order proves the placement rather than
    // only the presence.
    visionMode.order = card
      ? Array.from(card.children).map((node) => node.className.split(" ")[0])
      : [];
    const hopText = () =>
      Array.from(doc.querySelectorAll(".route-vision-hop"))
        .map((node) => (node.textContent || "").replace(/\s+/g, " ").trim())
        .join(" | ");
    visionMode.hopsInRoute = hopText();
    visionMode.summaryInRoute = (
      doc.querySelector(".route-vision-summary")?.textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim();
    if (control) {
      control.value = "describe";
      control.dispatchEvent(new window.Event("change", { bubbles: true }));
      await settle();
    }
    visionMode.hopsInDescribe = hopText();
    // No tier in this fixture resolves to a model the catalogue calls blind,
    // so the hop itself is drawn directly: the sentence it writes is the
    // thing under test, not which tier happens to trigger it.
    const hopSentence = (mode) => {
      const node = window.eval(
        `buildVisionHop("p1/blind", "groq/eyes", ${JSON.stringify(mode)})`,
      );
      return (node.textContent || "").replace(/\s+/g, " ").trim();
    };
    visionMode.hopSentenceRoute = hopSentence("route");
    visionMode.hopSentenceDescribe = hopSentence("describe");
    visionMode.hopSentenceUnset = (
      window.eval('buildVisionHop("p1/blind", "", "describe")').textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim();
    visionMode.summaryInDescribe = (
      doc.querySelector(".route-vision-summary")?.textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim();
    if (control) {
      control.value = control.dataset.original;
      control.dispatchEvent(new window.Event("change", { bubbles: true }));
      await settle();
    }
  }
}

/* -------------------------------------------- the description in the modal
   Section 5A / Q15: the only way to judge whether describe mode is worth
   using is to read what the coding model was actually handed. */
const describedImages = {};
{
  const driveImages = (row) => {
    window.eval(`renderRequestImages(${JSON.stringify(row)});`);
    const container = doc.getElementById("reqDetailImages");
    return {
      delivery: (container.querySelector(".req-image-delivery")?.textContent || "")
        .replace(/\s+/g, " ")
        .trim(),
      summaries: Array.from(
        container.querySelectorAll(".req-image-description summary"),
      ).map((node) => node.textContent),
      bodies: Array.from(
        container.querySelectorAll(".req-image-description-text"),
      ).map((node) => node.textContent),
    };
  };
  const image = {
    sha256: "sha_one",
    kind: "image",
    media_type: "image/png",
    source_bytes: 213_000,
    width: 1200,
    height: 800,
    thumbnail_media_type: "image/webp",
    thumbnail_base64: null,
    description: "A terminal showing ModuleNotFoundError.",
    described_by: "groq/eyes",
    described_at: 1_757_000_000,
  };
  describedImages.fresh = driveImages({
    input_image_count: 1,
    image_delivery: "described",
    input_images: [image],
    route_attempts: [
      { attempt: 0, model_ref: "p/blind", outcome: "succeeded", params: null },
      {
        attempt: 1000,
        model_ref: "groq/eyes",
        outcome: "succeeded",
        params: { kind: "describe", image_sha: "sha_one", cached: false },
      },
    ],
  });
  describedImages.cached = driveImages({
    input_image_count: 1,
    image_delivery: "described",
    input_images: [image],
    route_attempts: [
      { attempt: 0, model_ref: "p/blind", outcome: "succeeded", params: null },
    ],
  });
  describedImages.plain = driveImages({
    input_image_count: 1,
    image_delivery: "image",
    input_images: [{ ...image, description: null, described_by: null }],
    route_attempts: [],
  });
}

/* ------------------------------------------------- the export window's scopes
   "Export attempts" is a second button onto the same modal, and the only thing
   that makes it a different export is the scope it selects and the field list
   that scope renders. Both are one line of wiring, and both fail silently:
   a button that opens the modal on the request scope looks exactly like one
   that works. Driven here rather than asserted structurally for that reason. */
const exportWindow = (() => {
  const read = (buttonId) => {
    const button = doc.getElementById(buttonId);
    if (!button) return null;
    button.dispatchEvent(new window.Event("click", { bubbles: true }));
    const checked = doc.querySelector('input[name="exportScope"]:checked');
    const groupWrap = doc.getElementById("exportGroupByWrap");
    return {
      scope: checked ? checked.value : null,
      groupByHidden: groupWrap ? groupWrap.hidden : null,
      fields: Array.from(
        doc.querySelectorAll("#exportFieldList .export-field span"),
      ).map((span) => (span.textContent || "").trim()),
      checkedFields: Array.from(
        doc.querySelectorAll("#exportFieldList input:checked"),
      ).map((input) => input.value),
    };
  };
  return {
    scopes: Array.from(doc.querySelectorAll('input[name="exportScope"]')).map(
      (radio) => radio.value,
    ),
    attempts: read("reqExportAttemptsButton"),
    requests: read("reqExportButton"),
  };
})();

/* The segmented theme control. jsdom has no box model, so this cannot prove
   the fourth option stopped overflowing -- only that every option is a child
   of the pill, which is the structural half of the same guarantee and the
   half a future fifth theme could quietly break. */
const themeSwitch = doc.getElementById("themeSwitch");
const themeOptions = Array.from(doc.querySelectorAll(".theme-option"));
const themePicker = {
  present: Boolean(themeSwitch),
  optionCount: themeOptions.length,
  labels: themeOptions.map((option) => (option.textContent || "").trim()),
  allInsidePill: themeOptions.every(
    (option) => option.parentElement === themeSwitch,
  ),
  checked: themeOptions
    .filter((option) => option.getAttribute("aria-checked") === "true")
    .map((option) => option.dataset.themeValue),
};

/* ---------------------------------------------------------- guide links
   Every surface that has a Guide section now carries a small link into it.
   Two things can be wrong and neither shows up as an error: the anchor can
   name a heading that no longer exists, and the click can switch the view
   without scrolling anywhere. Both are checked here against the real DOM. */
const guideLinks = (() => {
  const rendered = Array.from(doc.querySelectorAll(".guide-link")).map((link) => ({
    purpose: link.dataset.guidePurpose,
    anchor: link.dataset.guideAnchor,
    resolves: Boolean(doc.getElementById(link.dataset.guideAnchor)),
    view: link.closest(".admin-view")
      ? link.closest(".admin-view").dataset.view
      : null,
  }));

  // Click one and watch what it does: the Guide view has to become the active
  // one, and the anchor has to be scrolled to.
  const sample = doc.querySelector('.guide-link[data-guide-purpose="cli"]');
  let clicked = null;
  if (sample) {
    const before = scrolledTo.length;
    sample.click();
    const guideView = doc.getElementById("view-guide");
    clicked = {
      anchor: sample.dataset.guideAnchor,
      guideViewVisible: Boolean(guideView) && guideView.hidden === false,
      navActive: Boolean(
        doc.querySelector('button.nav-link[data-view="guide"].active'),
      ),
      scrolledAfter: scrolledTo.slice(before),
    };
  }
  return { rendered, clicked };
})();
// The rAF the scroll runs in has to be allowed to fire before it is reported.
await new Promise((resolve) => setTimeout(resolve, 50));
if (guideLinks.clicked) {
  guideLinks.clicked.scrolledAnchors = scrolledTo.slice();
}

// The desktop app's own half of the version panel (6.60.0). The wheel and the
// window update by different mechanisms and at different moments, and until
// 6.60.0 the banner only ever reported one of them -- so a user could sit
// fifteen releases behind on the window and read "Already up to date".
//
// Driven through `loadVersionInfo()` and the stubbed route rather than by
// assigning `state` directly: `window.eval(script)` is an indirect eval, so
// admin.js's top-level `const state` lives in that eval's own scope and is not
// reachable from a later one. Going through the fetch the page really makes is
// closer to the truth anyway.
const desktopAppBanner = {};
for (const [label, info] of [
  [
    "stale",
    {
      current: "6.60.0",
      shell_installed_tag: "v6.43.0",
      shell_pinned_tag: "v6.60.0",
      shell_update_available: true,
    },
  ],
  [
    "current",
    {
      current: "6.60.0",
      shell_installed_tag: "v6.60.0",
      shell_pinned_tag: "v6.60.0",
      shell_update_available: false,
    },
  ],
]) {
  ROUTES["/admin/api/version"] = info;
  await window.eval("loadVersionInfo()");
  desktopAppBanner[label] = {
    banners: (doc.getElementById("versionBanners")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
    panel: (doc.getElementById("versionDetails")?.textContent || "")
      .replace(/\s+/g, " ")
      .trim(),
  };
}

// The catalogue readout has three sentences to tell apart: a sweep this
// process ran, a catalogue this process only read from disk (which must not
// claim a network call it never made), and the sweep being off entirely.
const catalogueReadout = {};
{
  const seconds = Date.now() / 1000;
  for (const [label, status] of [
    [
      "swept",
      {
        enabled: true,
        last_refreshed_at: seconds - 720,
        next_refresh_at: seconds + 2880,
        refreshing: false,
        from_stored_catalogue: false,
      },
    ],
    [
      "stored",
      {
        enabled: true,
        last_refreshed_at: seconds - 2400,
        next_refresh_at: seconds + 1200,
        refreshing: true,
        from_stored_catalogue: true,
      },
    ],
    ["off", { enabled: false }],
  ]) {
    // Through the real loader and the real route, because the readout is
    // rendered from whatever that payload said -- reaching into the page's
    // own state would be testing a different function.
    MODEL_ADMIN_PAGE.catalogue_refresh = status;
    await window.eval("loadModelsView(true)");
    await new Promise((resolve) => setTimeout(resolve, 200));
    catalogueReadout[label] = (
      doc.getElementById("modelsRefreshReadout").textContent || ""
    )
      .replace(/\s+/g, " ")
      .trim();
  }
  MODEL_ADMIN_PAGE.catalogue_refresh = {
    enabled: true,
    last_refreshed_at: seconds - 120,
    next_refresh_at: seconds + 3480,
    refreshing: false,
    from_stored_catalogue: false,
    failed_providers: ["groq"],
    providers: {
      groq: {
        state: "failed",
        message: "query failure: ConnectError <script>alert(1)</script>",
      },
    },
    retry_queue: { groq: seconds + 25 },
    catalogues: {
      models_dev: { enabled: true, present: true, fresh: true },
      litellm: { enabled: false },
      openrouter: { enabled: true, present: true, fresh: false, backed_off: true },
    },
  };
  await window.eval("loadModelsView(true)");
  await new Promise((resolve) => setTimeout(resolve, 200));
  const detailNode = doc.getElementById("modelsDiscoveryReadout");
  catalogueReadout.detailHidden = Boolean(detailNode && detailNode.hidden);
  catalogueReadout.detailChips = detailNode
    ? Array.from(detailNode.children).map((chip) => ({
        text: chip.textContent,
        title: chip.title,
        className: chip.className,
        htmlTags: chip.querySelectorAll("*").length,
      }))
    : [];
}

/* ------------------------------------------------------- latency views
   The four surfaces the per-model latency work added, each driven through the
   real renderer: the request row's winner TTFT and its fallback-loss suffix,
   the modal's three TTFT rows and per-attempt timeline, the Analytics
   breakdown in both its measured and never-measured states, and the Models
   page chip that must be absent rather than zeroed. */
const latencyViews = {};
{
  const body = doc.getElementById("reqTableBody");
  const baseRow = {
    ts_iso: "2026-09-13T10:00:00Z",
    endpoint: "/v1/messages",
    provider: "commandcode",
    key_label: "CC_API_KEY",
    resolved_model: "commandcode/kimi-k3",
    status: "success",
    tokens_in: 120,
    tokens_out: 340,
    duration_ms: 2100,
  };
  window.eval(
    `renderRequestsTable(${JSON.stringify([
      // The regression this feature exists for: the winner answered in 300 ms
      // and the row must say so, not 4.7 s.
      { ...baseRow, id: "r-fallback", ttft_ms: 4712, ttft_winner_ms: 300 },
      // A frame apart is not a fallback loss.
      { ...baseRow, id: "r-frame", ttft_ms: 306, ttft_winner_ms: 305 },
      // Written before 7.4.0: no winner time exists, so the row shows exactly
      // what it always showed.
      { ...baseRow, id: "r-legacy", ttft_ms: 410, ttft_winner_ms: null },
      { ...baseRow, id: "r-none", ttft_ms: null, ttft_winner_ms: null },
    ])})`,
  );
  latencyViews.rowCells = Array.from(body.querySelectorAll(".req-ttft-cell")).map(
    (td) => ({
      text: td.textContent,
      title: td.title,
      lost: Array.from(td.querySelectorAll(".req-ttft-lost")).map(
        (el) => el.textContent,
      ),
    }),
  );

  // --- the modal, opened on the fallback request through the real loader
  await window.eval('openRequestDetail("req-fallback")');
  await settle();
  const meta = Array.from(doc.getElementById("reqDetailMeta").children);
  latencyViews.detailPairs = meta
    .map((el, index) =>
      el.tagName === "DT" ? [el.textContent, (meta[index + 1] || {}).textContent] : null,
    )
    .filter(Boolean);
  const chain = doc.getElementById("reqDetailChain");
  latencyViews.chainHidden = chain.hidden;
  // --- the display rules the modal applies to the rows that cannot carry a
  // rate: a window below the minimum, a row written before the clock existed,
  // and a token count nobody measured. The same functions the modal calls,
  // driven with one row each.
  latencyViews.rateRules = window.eval(`(() => {
    const minimums = { generation_min_window_ms: 500, generation_min_tokens: 8 };
    const winner = {
      attempt: 0,
      provider: "commandcode",
      model_ref: "commandcode/kimi-k3",
      outcome: "succeeded",
      duration_ms: 2100,
      ttft_ms: 300,
      tokens_out: 340,
    };
    const estimated = {
      ...winner,
      tokens_out: 1240,
      gen_first_ms: 500,
      gen_last_ms: 1900,
      params: { response_shape: { estimated_tokens: true } },
    };
    return {
      short: requestGenerationRateText({
        ...minimums,
        tokens_out: 12,
        duration_ms: 900,
        route_attempts: [
          { ...winner, tokens_out: 12, duration_ms: 900, gen_first_ms: 860, gen_last_ms: 880 },
        ],
      }),
      legacy: requestGenerationRateText({
        ...minimums,
        tokens_out: 340,
        duration_ms: 2100,
        route_attempts: [{ ...winner }],
      }),
      legacyThroughput: requestThroughputText({
        ...minimums,
        tokens_out: 340,
        duration_ms: 2100,
        route_attempts: [{ ...winner }],
      }),
      noMinimums: requestGenerationRateText({
        tokens_out: 340,
        duration_ms: 2100,
        route_attempts: [{ ...winner, gen_first_ms: 500, gen_last_ms: 1900 }],
      }),
      estimated: requestGenerationRateText({
        ...minimums,
        tokens_out: 1240,
        duration_ms: 2100,
        route_attempts: [estimated],
      }),
      estimatedThroughput: requestThroughputText({
        ...minimums,
        tokens_out: 1240,
        duration_ms: 2100,
        route_attempts: [estimated],
      }),
      estimatedTokens: formatTokensOut({
        tokens_out: 1240,
        route_attempts: [estimated],
      }),
      attemptRate: attemptGenerationRateText(
        { ...winner, gen_first_ms: 500, gen_last_ms: 1900 },
        { windowMs: 500, tokens: 8 },
      ),
      attemptThroughput: attemptThroughputText(winner),
    };
  })()`);
  latencyViews.attemptMetrics = Array.from(
    chain.querySelectorAll(".req-chain-metrics"),
  ).map((row) =>
    Array.from(row.querySelectorAll(".req-chain-metric")).map((cell) => [
      cell.querySelector(".req-chain-metric-label").textContent,
      cell.querySelector(".req-chain-metric-value").textContent,
    ]),
  );
  latencyViews.chainModels = Array.from(
    chain.querySelectorAll(".req-chain-model"),
  ).map((el) => el.textContent);
  latencyViews.benchReasons = Array.from(
    chain.querySelectorAll(".req-chain-bench"),
  ).map((el) => el.textContent);
  window.eval("closeRequestDetail()");

  // --- the Analytics breakdown, measured and not
  const readPanel = () => ({
    headers: Array.from(
      doc.querySelectorAll("#reqModelLatency thead th"),
    ).map((th) => th.textContent),
    rows: Array.from(doc.querySelectorAll("#reqModelLatency tbody tr")).map((tr) =>
      Array.from(tr.children).map((td) => td.textContent),
    ),
    p50Titles: Array.from(
      doc.querySelectorAll("#reqModelLatency .req-latency-p50"),
    ).map((el) => el.title),
    note: doc.getElementById("reqModelLatencyNote").textContent,
  });
  window.eval(
    `renderRequestModelLatency(${JSON.stringify(ROUTES["/admin/api/requests/latency"])})`,
  );
  latencyViews.panel = readPanel();
  window.eval(
    `renderRequestModelLatency(${JSON.stringify({
      enabled: true,
      models: 1,
      attempts: 4416,
      ttft_measured: 0,
      generation_min_window_ms: 500,
      generation_min_tokens: 8,
      p50_source: "exact",
      stale: false,
      rows: [
        {
          model_ref: "beta/model-07",
          outcome: "failed",
          attempts: 4416,
          ttft_measured: 0,
          avg_ttft_ms: null,
          avg_first_reasoning_ms: null,
          avg_generating_ms: null,
          tokens_out: null,
          gen_rate: null,
          gen_measured: 0,
          gen_clock_measured: 0,
          throughput: null,
          throughput_measured: 0,
          p50_ttft_ms: null,
          p95_ttft_ms: null,
          p50_source: "exact",
        },
      ],
    })})`,
  );
  latencyViews.notMeasured = readPanel();
  window.eval("renderRequestModelLatency(null)");
  latencyViews.disabled = readPanel();

  // --- the Models page chip: present for the measured model, absent for the
  // one whose 4,416 attempts carry no measurement.
  await window.eval("loadModelsView(true)");
  await new Promise((resolve) => setTimeout(resolve, 200));
  const modelsTree = doc.getElementById("modelsTree");
  latencyViews.modelChips = Array.from(
    modelsTree.querySelectorAll(".models-chip-latency"),
  ).map((chip) => ({ text: chip.textContent, title: chip.title }));
  latencyViews.latencyFetches = fetchCalls.filter(
    (path) => path === "/admin/api/requests/latency",
  ).length;
}

/* ------------------------------------------------ cancelled sub-labels
   "Cancelled" covered four unrelated events and said none of them. Each
   surface is driven through the real renderer: the chip on a list row, the
   modal's sentence, the Analytics breakdown, and the Model latency panel's
   third group -- which exists so a client hang-up stops being counted as a
   failure of whichever model happened to be streaming. */
const cancelledViews = {};
{
  const body = doc.getElementById("reqTableBody");
  const baseRow = {
    ts_iso: "2026-09-20T05:22:00Z",
    endpoint: "/v1/messages",
    provider: "custom_agnes",
    key_label: "AGNES_API_KEY",
    resolved_model: "custom_agnes/agnes-3.0-flash",
    tokens_in: 120,
    tokens_out: null,
  };
  window.eval(
    `renderRequestsTable(${JSON.stringify([
      {
        ...baseRow,
        id: "r-gave-up",
        status: "cancelled",
        cancel_reason: "client_gave_up_waiting",
        ttft_ms: null,
        duration_ms: 600000,
      },
      {
        ...baseRow,
        id: "r-silent",
        status: "cancelled",
        cancel_reason: "committed_then_silent",
        ttft_ms: 16700,
        duration_ms: 313400,
      },
      {
        ...baseRow,
        id: "r-mid",
        status: "cancelled",
        cancel_reason: "stopped_mid_answer",
        ttft_ms: 200,
        duration_ms: 9000,
        output_chars: 140,
      },
      {
        ...baseRow,
        id: "r-restart",
        status: "cancelled",
        cancel_reason: "server_restart",
        ttft_ms: 200,
        duration_ms: 310000,
      },
      // Not cancelled: it must carry no chip at all, not an empty one.
      { ...baseRow, id: "r-fine", status: "success", ttft_ms: 200, duration_ms: 900 },
    ])})`,
  );
  cancelledViews.rows = Array.from(body.querySelectorAll("tr")).map((tr) => {
    const chip = tr.querySelector(".cancel-reason-chip");
    return {
      status: (tr.querySelector(".req-status-text") || {}).textContent,
      chip: chip ? chip.textContent : null,
      reason: chip ? chip.dataset.reason : null,
      title: chip ? chip.title : null,
    };
  });

  // --- the modal, through the real loader
  await window.eval('openRequestDetail("req-cancelled")');
  await settle();
  const meta = Array.from(doc.getElementById("reqDetailMeta").children);
  cancelledViews.detailPairs = meta
    .map((el, index) =>
      el.tagName === "DT" ? [el.textContent, (meta[index + 1] || {}).textContent] : null,
    )
    .filter(Boolean);
  cancelledViews.modalChip = (
    doc.querySelector("#reqDetailMeta .cancel-reason-chip") || {}
  ).textContent;
  cancelledViews.modalSentence = (
    doc.querySelector("#reqDetailMeta .req-cancel-reason-note") || {}
  ).textContent;
  // The interrupted attempt in the chain is badged as the client hanging up,
  // not as a failure of the model that was streaming.
  cancelledViews.chainOutcomes = Array.from(
    doc.querySelectorAll("#reqDetailChain .req-chain-outcome"),
  ).map((el) => el.textContent);
  cancelledViews.chainClasses = Array.from(
    doc.querySelectorAll("#reqDetailChain .req-chain-item"),
  ).map((el) => el.className);
  window.eval("closeRequestDetail()");

  // --- the Analytics breakdown
  const readBreakdown = () => ({
    headers: Array.from(
      doc.querySelectorAll("#reqCancelledBreakdown thead th"),
    ).map((th) => th.textContent),
    rows: Array.from(doc.querySelectorAll("#reqCancelledBreakdown tbody tr")).map(
      (tr) => Array.from(tr.children).map((td) => td.textContent),
    ),
  });
  window.eval(
    `renderRequestCancelledBreakdown(${JSON.stringify({
      total: 935,
      selected: null,
      counts: {
        client_gave_up_waiting: 189,
        committed_then_silent: 78,
        stopped_mid_answer: 608,
        server_restart: 60,
      },
    })})`,
  );
  cancelledViews.breakdown = readBreakdown();
  window.eval(
    `renderRequestCancelledBreakdown(${JSON.stringify({
      total: 0,
      selected: null,
      counts: {
        client_gave_up_waiting: 0,
        committed_then_silent: 0,
        stopped_mid_answer: 0,
        server_restart: 0,
      },
    })})`,
  );
  cancelledViews.emptyBreakdown = readBreakdown();
  window.eval("renderRequestCancelledBreakdown(null)");
  cancelledViews.disabledBreakdown = readBreakdown();

  // --- the third latency group, beside the other two on the same model
  window.eval(
    `renderRequestModelLatency(${JSON.stringify({
      enabled: true,
      models: 1,
      attempts: 15,
      ttft_measured: 15,
      generation_min_window_ms: 500,
      generation_min_tokens: 8,
      p50_source: "exact",
      stale: false,
      rows: [
        {
          model_ref: "custom_agnes/agnes-3.0-flash",
          outcome: "succeeded",
          attempts: 10,
          ttft_measured: 10,
          avg_ttft_ms: 340.0,
          avg_first_reasoning_ms: null,
          avg_generating_ms: 1600.0,
          tokens_out: 4080,
          gen_rate: 255.0,
          gen_measured: 10,
          gen_clock_measured: 10,
          throughput: 170.0,
          throughput_measured: 10,
          p50_ttft_ms: 312.0,
          p95_ttft_ms: 1400.0,
          p50_source: "exact",
        },
        {
          model_ref: "custom_agnes/agnes-3.0-flash",
          outcome: "failed",
          attempts: 3,
          ttft_measured: 3,
          avg_ttft_ms: 9100.0,
          avg_first_reasoning_ms: null,
          avg_generating_ms: null,
          tokens_out: null,
          gen_rate: null,
          gen_measured: 0,
          gen_clock_measured: 0,
          throughput: null,
          throughput_measured: 0,
          p50_ttft_ms: 9000.0,
          p95_ttft_ms: 12000.0,
          p50_source: "exact",
        },
        {
          model_ref: "custom_agnes/agnes-3.0-flash",
          outcome: "interrupted",
          attempts: 2,
          ttft_measured: 2,
          avg_ttft_ms: 600000.0,
          avg_first_reasoning_ms: null,
          avg_generating_ms: null,
          tokens_out: null,
          gen_rate: null,
          gen_measured: 0,
          gen_clock_measured: 0,
          throughput: null,
          throughput_measured: 0,
          p50_ttft_ms: 600000.0,
          p95_ttft_ms: 604000.0,
          p50_source: "exact",
        },
      ],
    })})`,
  );
  cancelledViews.latencyPanel = Array.from(
    doc.querySelectorAll("#reqModelLatency tbody tr"),
  ).map((tr) => Array.from(tr.children).map((td) => td.textContent));

  // --- the one-line note under the Cancelled card
  window.eval(
    `renderRequestStatsCards(${JSON.stringify({
      enabled: true,
      total: 100,
      success: 90,
      error: 1,
      cancelled: 9,
      error_rate: 0.01,
      cancelled_breakdown: {
        total: 9,
        selected: null,
        counts: {
          client_gave_up_waiting: 4,
          committed_then_silent: 1,
          stopped_mid_answer: 3,
          server_restart: 1,
        },
      },
    })})`,
  );
  cancelledViews.cancelledCard = Array.from(
    doc.querySelectorAll("#reqStatsCards .requests-card"),
  )
    .map((card) => ({
      label: (card.querySelector("span") || {}).textContent,
      value: (card.querySelector("strong") || {}).textContent,
      note: (card.querySelector("small") || {}).textContent,
    }))
    .find((card) => card.label === "Cancelled");
}

/* ------------------------------------------------ success sub-labels
   7.57.0: "success" keeps meaning the client got a valid message; the few
   successes that carried no answer say which of two shapes they were. Every
   surface through the real renderer: the chip, the modal line, the filter's
   options, the Analytics panel and the Success rate card's note -- the last
   two through the page's own load, so the route and its filters are real. */
const successViews = {};
{
  const body = doc.getElementById("reqTableBody");
  const baseRow = {
    ts_iso: "2026-09-20T05:25:00Z",
    endpoint: "/v1/messages",
    provider: "custom_agnes",
    key_label: "AGNES_API_KEY",
    resolved_model: "custom_agnes/agnes-3.0-flash",
    tokens_in: 120,
    ttft_ms: 900,
    duration_ms: 185000,
  };
  window.eval(
    `renderRequestsTable(${JSON.stringify([
      {
        ...baseRow,
        id: "s-thought",
        status: "success",
        success_reason: "thought_only",
        thinking_chars: 18800,
        tokens_out: 4200,
      },
      { ...baseRow, id: "s-empty", status: "success", success_reason: "empty" },
      // An ordinary success: no chip at all, not an empty one.
      {
        ...baseRow,
        id: "s-fine",
        status: "success",
        success_reason: null,
        output_chars: 900,
      },
      // A cancelled row keeps its own chip and gains none.
      {
        ...baseRow,
        id: "s-cut",
        status: "cancelled",
        cancel_reason: "stopped_mid_answer",
        success_reason: null,
        output_chars: 140,
      },
    ])})`,
  );
  successViews.rows = Array.from(body.querySelectorAll("tr")).map((tr) => {
    const chip = tr.querySelector(".success-reason-chip");
    const cancel = tr.querySelector(".cancel-reason-chip");
    return {
      status: (tr.querySelector(".req-status-text") || {}).textContent,
      chip: chip ? chip.textContent : null,
      reason: chip ? chip.dataset.reason : null,
      title: chip ? chip.title : null,
      cancelChip: cancel ? cancel.textContent : null,
    };
  });

  successViews.filterOptions = Array.from(
    doc.getElementById("reqFilterStatus").querySelectorAll("option"),
  ).map((option) => [option.value, option.textContent.replace(/\s+/g, " ").trim()]);

  // --- the modal, through the real loader
  await window.eval('openRequestDetail("req-thought")');
  await settle();
  successViews.detailLabels = Array.from(
    doc.querySelectorAll("#reqDetailMeta dt"),
  ).map((el) => el.textContent);
  successViews.modalChip = (
    doc.querySelector("#reqDetailMeta .success-reason-chip") || {}
  ).textContent;
  successViews.modalSentence = (
    doc.querySelector("#reqDetailMeta .req-success-reason-note") || {}
  ).textContent;
  window.eval("closeRequestDetail()");
  // The cancelled request's modal carries no success line.
  await window.eval('openRequestDetail("req-cancelled")');
  await settle();
  successViews.cancelledModalLabels = Array.from(
    doc.querySelectorAll("#reqDetailMeta dt"),
  ).map((el) => el.textContent);
  window.eval("closeRequestDetail()");

  // --- 7.103.0: the "Thinking" line's four answers, through the real loader
  const thinkingLine = () => {
    const dts = Array.from(doc.querySelectorAll("#reqDetailMeta dt"));
    const dt = dts.find((el) => el.textContent === "Thinking");
    return dt && dt.nextElementSibling ? dt.nextElementSibling.textContent : null;
  };
  successViews.thinking = {};
  for (const id of [
    "req-thought",
    "req-withheld",
    "req-encrypted",
    "req-did-not-think",
    "req-unmeasured",
    "req-cancelled",
  ]) {
    await window.eval(`openRequestDetail(${JSON.stringify(id)})`);
    await settle();
    successViews.thinking[id] = thinkingLine();
    if (id === "req-withheld") {
      successViews.withheldShape = Array.from(
        doc.querySelectorAll("#reqDetailWire .req-shape-grid dt"),
      ).map((dt) => [dt.textContent, dt.nextElementSibling.textContent]);
    }
    window.eval("closeRequestDetail()");
  }
  successViews.outcomeTails = [
    window.eval(
      'reasoningOutcomeTail({attempts: 12, requested: 12, returned: 12, withheld: 0, no_thinking: 0})',
    ),
    window.eval(
      'reasoningOutcomeTail({attempts: 10, requested: 10, returned: 2, withheld: 6, no_thinking: 1})',
    ),
  ];
  // 8.86.0: the cross-tab and answer-length tail, on the same shapes the real
  // payload sends -- plus one payload from before the keys existed, which
  // must draw nothing rather than a zero it never measured.
  successViews.crossTabTails = {
    full: window.eval(
      'reasoningCrossTabTail({attempts: 12, requested: 10, returned: 6, unmeasured: 2, asked_and_returned: 6, asked_and_nothing: 4, median_tokens_out: 812})',
    ),
    noMedian: window.eval(
      'reasoningCrossTabTail({attempts: 4, requested: 4, returned: 4, unmeasured: 0, asked_and_returned: 4, asked_and_nothing: 0, median_tokens_out: null})',
    ),
    zeroUnmeasured: window.eval(
      'reasoningCrossTabTail({attempts: 6, requested: 6, returned: 3, unmeasured: 0, asked_and_returned: 3, asked_and_nothing: 3, median_tokens_out: 1200})',
    ),
    oldPayload: window.eval(
      'reasoningCrossTabTail({attempts: 6, requested: 6, returned: 3, unmeasured: 0})',
    ),
  };

  // --- the panel and the card note, through the page's own load
  const readPanel = () => ({
    headers: Array.from(doc.querySelectorAll("#reqNoAnswerBreakdown thead th")).map(
      (th) => th.textContent,
    ),
    rows: Array.from(doc.querySelectorAll("#reqNoAnswerBreakdown tbody tr")).map(
      (tr) => Array.from(tr.children).map((td) => td.textContent),
    ),
  });
  const readSuccessCard = () =>
    Array.from(doc.querySelectorAll("#reqStatsCards .requests-card"))
      .map((card) => ({
        label: (card.querySelector("span") || {}).textContent,
        note: (card.querySelector("small") || {}).textContent || null,
      }))
      .find((card) => card.label === "Success rate") || null;
  doc.getElementById("reqFilterSearch").value = "";
  doc.getElementById("reqFilterStatus").value = "success:thought_only";
  fetchUrls.length = 0;
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  successViews.panel = readPanel();
  successViews.successCard = readSuccessCard();
  successViews.noAnswerUrls = fetchUrls.filter((url) =>
    url.startsWith("/admin/api/requests/no-answer"),
  );
  successViews.listUrls = fetchUrls.filter((url) =>
    url.startsWith("/admin/api/requests?"),
  );

  // --- narrowed to one sub-label, as the real route echoes it: the panel
  // still shows both, and the card drops its note rather than printing a
  // count larger than the card it sits under
  const saved = ROUTES["/admin/api/requests/no-answer"];
  ROUTES["/admin/api/requests/no-answer"] = { ...saved, selected: "thought_only" };
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  successViews.selectedPanel = readPanel();
  successViews.selectedCard = readSuccessCard();

  // --- nothing was a no-answer success in this range: zero rows stay
  ROUTES["/admin/api/requests/no-answer"] = {
    enabled: true,
    successes: 40,
    total: 0,
    counts: { thought_only: 0, empty: 0 },
    selected: null,
  };
  doc.getElementById("reqFilterStatus").value = "";
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  successViews.zeroPanel = readPanel();
  successViews.zeroCard = readSuccessCard();
  // --- the log switched off: the panel says there is nothing, and no note
  ROUTES["/admin/api/requests/no-answer"] = { enabled: false };
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  successViews.disabledPanel = readPanel();
  successViews.disabledCard = readSuccessCard();
  ROUTES["/admin/api/requests/no-answer"] = saved;
}

/* --------------------------------------------------- advanced fields
   7.29.1: nothing is hidden by default. `advanced` orders a field after the
   common ones in its card and tags it; a collapse control stays for readers
   who want the short form, starts expanded, and is remembered per browser.

   Deliberately LAST in this file: it re-renders the sections to prove the
   stored collapse survives a reload, and every other readout above must be
   taken from the first paint. */
const advancedFields = (() => {
  const SECTION_STORAGE = "mcc.advancedCollapsed.section:credential_health";
  const keysIn = (el) =>
    Array.from(el.querySelectorAll(".field")).map((f) => f.dataset.key);
  // What a reader can actually see: a field is out of sight only when it is
  // advanced AND an ancestor card is collapsed.
  const shownIn = (el) =>
    Array.from(el.querySelectorAll(".field"))
      .filter(
        (f) =>
          !(f.classList.contains("advanced-field") && f.closest(".collapse-advanced")),
      )
      .map((f) => f.dataset.key);
  const read = (name) => {
    try {
      return window.localStorage.getItem(name);
    } catch {
      return "<unreadable>";
    }
  };

  const out = {
    showAdvancedClassAnywhere: doc.querySelectorAll(".show-advanced").length,
    showAdvancedInScript: /show-advanced/.test(script),
  };

  const card = doc.getElementById("section-credential_health");
  out.section = card
    ? {
        all: keysIn(card),
        shownOnLoad: shownIn(card),
        tagged: Array.from(card.querySelectorAll(".field"))
          .filter((f) => f.querySelector(".advanced-tag"))
          .map((f) => f.dataset.key),
        collapsedOnLoad: card.classList.contains("collapse-advanced"),
        storedOnLoad: read(SECTION_STORAGE),
        toggleLabel: (card.querySelector(".advanced-toggle")?.textContent || "").trim(),
      }
    : null;

  const toggle = card ? card.querySelector(".advanced-toggle") : null;
  if (toggle) {
    toggle.click();
    out.afterCollapse = {
      collapsed: card.classList.contains("collapse-advanced"),
      shown: shownIn(card),
      label: toggle.textContent.trim(),
      stored: read(SECTION_STORAGE),
    };
    // A reload is a fresh render against the same stored choice.
    window.eval("renderSections")(SECTIONS, FIELDS);
    const again = doc.getElementById("section-credential_health");
    const againToggle = again ? again.querySelector(".advanced-toggle") : null;
    out.afterReload = again
      ? {
          collapsed: again.classList.contains("collapse-advanced"),
          shown: shownIn(again),
          all: keysIn(again),
          label: (againToggle?.textContent || "").trim(),
        }
      : null;
    if (againToggle) {
      againToggle.click();
      out.afterExpand = {
        collapsed: again.classList.contains("collapse-advanced"),
        shown: shownIn(again),
        label: againToggle.textContent.trim(),
        stored: read(SECTION_STORAGE),
      };
    }
  }

  /* One provider card, rendered straight from renderProviderGroups the way
     the key manager above is driven, because this fixture's /admin/api/config
     carries no provider fields. Until 7.29.1 the proxy field below rendered
     `display: none` with no control anywhere that could reveal it. */
  const providerFields = [
    {
      key: "HARNESS_API_KEY",
      label: "Harness API Key",
      section: "providers",
      provider: "harness_provider",
      type: "secret",
      value: "",
      default: "",
      secret: true,
      description: "API key for the fixture provider.",
    },
    {
      key: "HARNESS_PROXY",
      label: "Harness Proxy",
      section: "providers",
      provider: "harness_provider",
      type: "secret",
      value: "",
      default: "",
      secret: true,
      advanced: true,
      description: "Send fixture traffic through this proxy.",
    },
    {
      key: "HARNESS_BASE_URL",
      label: "Harness Base URL",
      section: "providers",
      provider: "harness_provider",
      type: "text",
      value: "",
      default: "https://example.invalid/v1",
      description: "Endpoint the fixture provider is reached on.",
    },
  ];
  const host = doc.createElement("div");
  doc.body.appendChild(host);
  const grid = window.eval("renderProviderGroups")(providerFields);
  host.appendChild(grid);
  /* USER 2026-11-02: the card is a face and its fields live in the dialog.
     The dialog is opened the way a reader opens it, and the readings below
     are taken from its body -- the same fields, the same order, the same
     advanced tag, the same fold, moved one surface over. */
  const pv = host.querySelector(".pv-card");
  if (pv) pv.click();
  const detailHost = doc.getElementById("providerDetailBody");
  // The fields live in a `.pv-detail` section inside the dialog body, and that
  // section is what carries `collapse-advanced` -- the same element the card
  // body used to be.
  const detail = detailHost.querySelector(".pv-detail") || detailHost;
  out.provider = pv
    ? {
        order: keysIn(detail),
        shownOnLoad: shownIn(detail),
        tagged: Array.from(detail.querySelectorAll(".field"))
          .filter((f) => f.querySelector(".advanced-tag"))
          .map((f) => f.dataset.key),
        collapsedOnLoad: detail.classList.contains("collapse-advanced"),
        toggleLabel: (detail.querySelector(".advanced-toggle")?.textContent || "").trim(),
      }
    : null;
  const pvToggle = detail ? detail.querySelector(".advanced-toggle") : null;
  if (pvToggle) {
    pvToggle.click();
    out.providerAfterCollapse = {
      collapsed: detail.classList.contains("collapse-advanced"),
      shown: shownIn(detail),
      stored: read("mcc.advancedCollapsed.provider:harness_provider"),
    };
  }
  if (pv) {
    doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  }
  host.remove();
  return out;
})();

/* ------------------------------------------------------- the shared rail
   7.29.0 gave every key row a grip, a name box and two Move buttons, but the
   three pools each built their own row and add-form markup, and only the
   env-key one had a stylesheet rule that wrapped. The result was ~280px of
   controls hanging off the right of a 240px custom-provider card.

   What is asserted here is that there is exactly one builder: the class the
   stylesheet addresses is the same on all three pools, and the add form has
   the same three controls in the same order everywhere. The pre-7.34.1
   `.cp-*` / `.ws-*` classes ride along as aliases and are asserted too, so a
   selector written against them cannot be broken silently. */
const sharedRail = {};
{
  const describe = (root) => {
    const list = root.querySelector(".key-manager-list");
    const row = root.querySelector(".key-manager-row");
    const form = root.querySelector(".key-manager-add");
    const classesOf = (node) =>
      node ? Array.from(node.classList).sort() : null;
    return {
      list: classesOf(list),
      row: classesOf(row),
      label: classesOf(row && row.querySelector(".key-manager-key")),
      labelTag: row && row.querySelector(".key-manager-key")
        ? row.querySelector(".key-manager-key").tagName
        : null,
      addClasses: classesOf(form),
      // The add form's shape, in order: the secret, the optional name, the
      // button. Read off the DOM rather than asserted per pool, because the
      // point is that the three are the same list.
      addShape: form
        ? Array.from(form.children).map((node) =>
            [
              node.tagName,
              node.getAttribute("type") || "",
              node.className,
            ].join("|"),
          )
        : null,
      addNamePlaceholder: form
        ? form.querySelector(".key-add-name")?.placeholder || ""
        : null,
      // A row must carry the reorder controls on every pool.
      grip: Boolean(row && row.querySelector(".key-drag-grip")),
      nameBox: Boolean(row && row.querySelector(".key-name-input")),
      moves: row
        ? Array.from(row.querySelectorAll(".key-manager-move")).map(
            (button) => button.textContent,
          )
        : null,
    };
  };

  const envPanel = doc.createElement("div");
  doc.body.appendChild(envPanel);
  await window.eval(`renderKeyManager`)(envPanel, { key: "NAMED_API_KEY" });
  sharedRail.env = describe(envPanel);

  const wsPanel = doc.createElement("div");
  wsPanel.className = "ws-key-manager";
  doc.body.appendChild(wsPanel);
  await window.eval(`loadKeyManager`)({ id: "tavily", envKey: "TAVILY_API_KEY" }, wsPanel);
  sharedRail.websearch = describe(wsPanel);

  // The rail arrives on a custom card a moment after the card does: the card
  // is drawn from the providers payload and the per-key listing enriches it,
  // fire-and-forget. Blocks above this one leave renders in flight, and one
  // landing mid-read would replace the enriched card with a bare one -- so
  // the grid is redrawn here first, settled, and only then enriched.
  await window.eval(`loadCustomProviders`)();
  await new Promise((resolve) => setTimeout(resolve, 250));
  const customCard = doc.querySelector('[data-custom-provider="custom_acme"]');
  /* CARDS-FIX-2: the rail is in the panel now, not on the card. It is still
   * built by the same four `keyRail*` builders with the same `.cp-*` aliases,
   * which is the property this block exists to prove -- so the reading is
   * taken from the panel body, opened the way a reader opens it. */
  if (customCard) {
    customCard.click();
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
  const customRailRoot = doc.getElementById("providerDetailBody");
  sharedRail.custom = customCard ? describe(customRailRoot) : null;
  // The rail is inside the panel, which is already wider than the six controls
  // need, so nothing has to widen a grid column for it: the CARD is an
  // ordinary cell again and no longer claims the whole row. The rail itself
  // still exists and is still the shared one -- that is the reading above.
  sharedRail.customCardIsRailHost = customCard
    ? customCard.classList.contains("has-key-rail")
    : null;
  // The health badge sits between the key and the Move buttons, the way it
  // does on an env-key row. It used to land after Move down.
  sharedRail.customRowOrder = customCard
    ? Array.from(customRailRoot.querySelector(".key-manager-row")?.children || []).map(
        (node) => node.className.split(" ")[0],
      )
    : null;
  if (customCard && !doc.getElementById("providerDetailModal").hidden) {
    doc.dispatchEvent(
      new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }),
    );
    await new Promise((resolve) => setTimeout(resolve, 120));
  }
  sharedRail.envRowOrder = Array.from(
    envPanel.querySelector(".key-manager-row")?.children || [],
  ).map((node) => node.className.split(" ")[0]);
}

/* One `field.note`, once. It used to be appended twice -- once beside the
   badge it explains and once again at the end of the cell -- so every row
   carrying a note read its sentence out two times. */
const capabilityRow = {};
{
  const row = window.eval(`buildCapabilityRow`)(
    "Wire surface",
    {
      value: "responses",
      source: "probe",
      note: "the npm package selected this door",
      approximate: true,
      agreement: 0.5,
      match_count: 2,
      reporters: 3,
      tier: 4,
      tier_label: "id matched exactly",
    },
    { probe: "Probed" },
    null,
  );
  capabilityRow.notes = Array.from(row.querySelectorAll(".models-approx-note")).map(
    (node) => node.textContent,
  );
  capabilityRow.noteCount = capabilityRow.notes.filter(
    (text) => text === "the npm package selected this door",
  ).length;
}

/* The Providers card face for OpenCode Zen in its three states (7.78.0):
   keyless on the default anonymous slot ("Free models ready", the server's own
   summary sentence, ok colour, counted as configured), keyless with the slot
   switched off ("Missing key", warn) and with a key ("Configured"). Drawn by
   the real renderProviderCard from status payloads shaped like the server's,
   and filtered by the real applyProviderFilter. */
const providerFaces = {};
{
  const base = {
    provider_id: "opencode",
    display_name: "OpenCode Zen",
    group: "gateway",
    kind: "remote",
    credential_env: "OPENCODE_API_KEY",
    credential_owner_id: "opencode",
    credential_owner_name: "OpenCode Zen",
    credential_shared_with: [],
  };
  const states = {
    freeReady: {
      ...base,
      status: "free_ready",
      label: "Free models ready",
      key_count: 0,
      summary:
        "Configured by default: free models work with no key. A key is needed " +
        "only for paid models and for OpenCode Go.",
    },
    optedOut: { ...base, status: "missing_key", label: "Missing key", key_count: 0 },
    keyed: { ...base, status: "configured", label: "Configured", key_count: 1 },
  };
  const wrap = doc.createElement("div");
  doc.body.appendChild(wrap);
  for (const [name, provider] of Object.entries(states)) {
    const card = window.eval("renderProviderCard")(provider, []);
    wrap.appendChild(card);
    const pill = card.querySelector(".status-pill");
    // USER 2026-11-02: the summary line moved off the face into the dialog, so
    // both are read. The pill stays where it was, because the status is one
    // of the five things the card keeps.
    card.click();
    const detail = doc.getElementById("providerDetailBody");
    const summary = detail.querySelector(".provider-detail-summary");
    providerFaces[name] = {
      pill: pill ? pill.textContent : null,
      pillClass: pill ? pill.className : null,
      meta: summary ? summary.textContent : null,
      metaClass: summary ? summary.className : null,
      onFace: Boolean(card.querySelector(".provider-meta")),
      configured: card.dataset.pvConfigured,
    };
    doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  }
  const count = doc.createElement("span");
  window.eval("applyProviderFilter")(wrap, "", true, count);
  providerFaces.onlyConfigured = Array.from(wrap.querySelectorAll(".pv-card"))
    .filter((card) => !card.hidden)
    .map((card) => card.querySelector(".status-pill")?.textContent);
  providerFaces.onlyConfiguredCount = count.textContent;
  window.eval("applyProviderFilter")(wrap, "", false, count);
  providerFaces.allCount = count.textContent;
  // USER 2026-11-02: the summary line and the rotation policy left the face
  // for the dialog. What is left on it, in order, is the contract.
  providerFaces.freeReadyFace = Array.from(
    wrap.querySelectorAll(".pv-card")[0].children,
  ).map((node) => node.className.split(" ")[0]);
  providerFaces.freeReadyControls = Array.from(
    wrap.querySelectorAll(".pv-card")[0].querySelectorAll("button"),
  ).map((button) => button.textContent);
  providerFaces.freeReadyMeta = Boolean(
    wrap.querySelectorAll(".pv-card")[0].querySelector(".provider-meta"),
  );
  wrap.remove();
}

/* ------------------------------------------- the provider dialog (11-02)
   USER 2026-11-02: "instead of extending the cards we could just make a tab
   appear like it happens when we open a request". A card is a face; its form
   opens over the page in the same `.requests-modal` chrome the request detail
   uses, with the same focus trap, Escape and return-focus.

   Everything here is measured on the real page: the five controls are pressed
   one at a time and each is asked both "did your own job happen" and "did the
   dialog stay shut"; the dialog's own text is then compared field by field
   against the payload the card was drawn from, because the one thing this
   move must not do is lose a setting. */
const providerDialog = {};
{
  const host = doc.createElement("div");
  doc.body.appendChild(host);
  const fields = [
    {
      key: "DIALOG_API_KEY",
      label: "Dialog API key",
      section: "providers",
      provider: "dialog_provider",
      type: "text",
      value: "",
      default: "",
      configured: true,
      secret: true,
      advanced: false,
      description: "One key per line, comma separated.",
      options: [],
    },
    {
      key: "DIALOG_API_KEY_ROTATION",
      label: "Dialog rotation",
      section: "providers",
      provider: "dialog_provider",
      type: "select",
      value: "round_robin",
      default: "single",
      configured: true,
      secret: false,
      advanced: false,
      description: "How the pool is used.",
      options: [
        { value: "single", label: "Single key" },
        { value: "round_robin", label: "Round robin" },
      ],
    },
    {
      key: "DIALOG_API_KEY_PROXY",
      label: "Dialog proxy",
      section: "providers",
      provider: "dialog_provider",
      type: "text",
      value: "",
      default: "",
      configured: false,
      secret: false,
      advanced: true,
      description: "A proxy this provider leaves through, host:port.",
      options: [],
    },
  ];
  const provider = {
    provider_id: "dialog_provider",
    display_name: "Dialog Provider",
    group: "cloud",
    kind: "remote",
    status: "configured",
    label: "Configured",
    key_count: 2,
    credential_env: "DIALOG_API_KEY",
    credential_owner_id: "dialog_provider",
    credential_owner_name: "Dialog Provider",
    credential_shared_with: [],
  };
  // The dialog's field list comes from `state.fields`, so the payload has to
  // be adopted the same way a real config answer is -- and a credential only
  // becomes a key POOL (with its rotation select) when `state.credentialEnvs`
  // names it, which is the set `load()` builds from `provider_status`.
  const page = window.eval("uxPassHarness")();
  const fieldMap = page.state.fields;
  fields.forEach((field) => fieldMap.set(field.key, field));
  page.state.credentialEnvs = page.state.credentialEnvs || new Set();
  page.state.credentialEnvs.add("DIALOG_API_KEY");
  // The key pool is loaded through a real fetch, so its route has to answer in
  // the shape the server sends: `rows` (the structured listing) plus `keys`
  // (the pre-7.29.0 mask list the same handler still emits).
  ROUTES["/admin/api/credentials/DIALOG_API_KEY/keys"] = {
    count: 2,
    locked: false,
    rows: [
      {
        index: 0,
        id: "sha256:cccccccccccccccccccc",
        masked: "dlg-…1111",
        key_label: "dlg-…1111",
        name: "",
        health: { state: "healthy", requests: 12, failures: 0 },
      },
      {
        index: 1,
        id: "sha256:dddddddddddddddddddd",
        masked: "dlg-…2222",
        key_label: "dlg-…2222",
        name: "Work laptop, the long key name a person types",
        health: null,
      },
    ],
    keys: ["dlg-…1111", "dlg-…2222"],
    health: { keys: [{ index: 0, state: "healthy", requests: 12, failures: 0 }] },
  };

  const card = window.eval("renderProviderCard")(
    provider,
    // `renderProviderGroups()` hands a card every field the provider owns
    // EXCEPT the rotation policies, which render inside the key manager
    // beside the pool they govern. Handing them in here as well is what a
    // payload looks like before that filter, and it is how the double select
    // this test caught appeared in the first place.
    fields.filter((field) => !field.key.endsWith("_ROTATION")),
  );
  host.appendChild(card);

  const modal = doc.getElementById("providerDetailModal");
  const body = doc.getElementById("providerDetailBody");
  const isOpen = () => modal.hidden === false;
  const closeDialog = () => {
    if (isOpen()) {
      doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    }
  };

  // 8.10.1: the pill as the CARD was drawn, read before any control is
  // pressed. The press blocks below answer a "Refresh models" and a "Detect
  // models" for this provider, and 8.10.0's own `testProvider` answered with
  // `"${n} models"` on the pill -- so a reading taken afterwards depended on
  // whether that answer's microtasks had drained. This one cannot: nothing has
  // been called yet.
  const pillAsDrawn = card.querySelector(".status-pill").textContent;
  const pillClassAsDrawn = card.querySelector(".status-pill").className;

  providerDialog.cardIsAFace = {
    role: card.getAttribute("role"),
    ariaHaspopup: card.getAttribute("aria-haspopup"),
    tabIndex: card.tabIndex,
    label: card.getAttribute("aria-label"),
    // The five things, and nothing else.
    children: Array.from(card.children).map((node) => node.className.split(" ")[0]),
    dataKeysOnTheFace: card.querySelectorAll("[data-key]").length,
    // 8.10.1: the label the card was BUILT with, before anything on it is
    // pressed. On 8.10.0 this was the only label it ever had.
    controlsAsDrawn: Array.from(card.querySelectorAll("button")).map(
      (button) => button.textContent,
    ),
  };

  // ---- five controls, five proofs ---------------------------------------
  const press = (selector) => {
    closeDialog();
    const control = card.querySelector(selector);
    const restingLabel = control.textContent;
    const before = isOpen();
    control.click();
    // The label DURING the call is the busy state ("Testing", "Detecting"),
    // which is proof the call really started; the resting label is what the
    // card goes back to.
    const busyLabel = control.textContent;
    const result = { wasClosed: !before, openedTheDialog: isOpen(), busyLabel };
    closeDialog();
    return result;
  };

  providerDialog.configure = press(".pv-configure");
  providerDialog.configure.labelled = "Configure";
  providerDialog.configure.opensTheDialog = true;

  // The face's Refresh models is the one `.test-button` on the card; the
  // dialog's own "Test provider" lives in another dialog entirely.
  providerDialog.refreshModels = press(".pv-actions .test-button");
  providerDialog.refreshModels.labelled = "Refresh models";

  providerDialog.detectModels = press(".pv-detect");
  // 8.10.1: read, not written. This used to be assigned the literal
  // "No models detected", which made the assertion below check a constant
  // against a constant. `press()` reads the control at the moment its handler
  // first awaits -- for this control that is the busy label, because the call
  // has not answered yet. The resting label is what it settles on afterwards,
  // so it is read again once the answer is in.
  providerDialog.detectModels.labelled = card.querySelector(".pv-detect").textContent;
  {
    const control = card.querySelector(".pv-detect");
    const deadline = Date.now() + 5000;
    while (control.disabled && Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 20));
    }
    providerDialog.detectModels.afterTheCall = control.textContent;
  }

  // 8.10.1: the face AFTER this provider's own two calls have answered. The
  // count it now carries is what the card must keep showing -- a face that
  // only ever reads its build-time label is the defect this release fixes.
  providerDialog.cardIsAFace.controls = Array.from(
    card.querySelectorAll("button"),
  ).map((button) => button.textContent);

  // The status pill is not a control: it is part of the card's own press
  // target, so pressing it opens the dialog (it is not a dead spot).
  closeDialog();
  card.querySelector(".status-pill").click();
  providerDialog.statusPill = {
    // As the card was drawn (see `pillAsDrawn` above), which is the status the
    // card is BUILT with; and as it stands after the two calls above, which is
    // the status it must still read -- a count is the defect.
    text: pillAsDrawn,
    className: pillClassAsDrawn,
    textAfterTheCalls: card.querySelector(".status-pill").textContent,
    openedTheDialog: isOpen(),
    // 8.10.1 (USER Q1): the pill is a STATUS. A number here is the defect.
    isANumber: /^\d/.test(card.querySelector(".status-pill").textContent),
    wasANumberAsDrawn: /^\d/.test(pillAsDrawn),
  };
  closeDialog();

  // ---- and the card's own press ------------------------------------------
  card.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  providerDialog.cardPress = {
    openedTheDialog: isOpen(),
    title: doc.getElementById("providerDetailTitle").textContent,
    subtitle: doc.getElementById("providerDetailSubtitle").textContent,
    role: modal.getAttribute("role"),
    ariaModal: modal.getAttribute("aria-modal"),
    // Every field the card used to be able to carry, by key.
    fieldKeys: Array.from(body.querySelectorAll("input[data-key], select[data-key]"))
      .map((node) => node.dataset.key),
    labels: Array.from(body.querySelectorAll(".field > label span"))
      .map((node) => node.textContent)
      .filter((text) => text !== "advanced"),
    descriptions: Array.from(body.querySelectorAll(".field-description"))
      .map((node) => node.textContent),
    advancedToggle: Boolean(body.querySelector(".advanced-toggle")),
    keyManagers: body.querySelectorAll(".key-manager").length,
    rotationSelects: body.querySelectorAll(".key-manager-rotation select").length,
  };
  providerDialog.dialogIsNotInsideASettingsContainer = Boolean(
    modal.closest("#providersSections"),
  );

  // Escape closes and gives focus back to the card that opened it.
  card.focus();
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  providerDialog.escape = {
    closed: !isOpen(),
    focusReturned: doc.activeElement === card,
    bodyCleared: body.textContent.trim().length === 0,
  };

  // Keyboard: Enter and Space open it.
  card.focus();
  card.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  providerDialog.enterOpened = isOpen();
  closeDialog();
  card.dispatchEvent(new window.KeyboardEvent("keydown", { key: " ", bubbles: true }));
  providerDialog.spaceOpened = isOpen();
  closeDialog();

  // The focus trap: Tab off the last control wraps to the first.
  card.click();
  const focusable = Array.from(
    modal.querySelectorAll(
      'button:not([disabled]), summary, [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])',
    ),
  ).filter((node) => !node.hidden && node.closest("[hidden]") === null);
  const first = focusable[0];
  const last = focusable[focusable.length - 1];
  last.focus();
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Tab", bubbles: true }));
  const wrappedForward = doc.activeElement === first;
  first.focus();
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Tab", shiftKey: true, bubbles: true }));
  providerDialog.trap = {
    count: focusable.length,
    wrappedForward,
    wrappedBackward: doc.activeElement === last,
  };

  // The page behind: locked, and the dialog body scrolls instead.
  const bodyStyle = doc.body.style;
  providerDialog.scrollLock = {
    duringOverflow: bodyStyle.overflow,
    bodyScrollsInternally: bodyStyle.overflow !== "" ? true : null,
  };
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  providerDialog.scrollLock.afterOverflow = bodyStyle.overflow;
  providerDialog.scrollLock.afterPadding = bodyStyle.paddingRight;
  host.remove();
}

/* The same dialog, rebuilt while it is open. `renderSections()` clears every
   settings container and draws new cards, and `refreshConfigState()` re-reads
   the payload the dialog is drawn from -- this is the path a poll tick or a
   Save elsewhere takes, and the one that used to leave a dialog holding a
   stale copy of the form. */
const providerDialogReRender = {};
{
  const host = doc.createElement("div");
  doc.body.appendChild(host);
  const fieldMap = window.eval("uxPassHarness")().state.fields;
  const provider = {
    provider_id: "rerender_provider",
    display_name: "Re-render Provider",
    group: "cloud",
    kind: "remote",
    status: "configured",
    label: "Configured",
    key_count: 1,
    credential_env: "RERENDER_API_KEY",
    credential_owner_id: "rerender_provider",
    credential_owner_name: "Re-render Provider",
    credential_shared_with: [],
  };
  const field = {
    key: "RERENDER_API_KEY_PROXY",
    label: "Re-render proxy",
    section: "providers",
    provider: "rerender_provider",
    type: "text",
    value: "",
    default: "",
    configured: false,
    secret: false,
    advanced: false,
    description: "",
    options: [],
  };
  fieldMap.set(field.key, field);
  const card = window.eval("renderProviderCard")(provider, [field]);
  host.appendChild(card);
  card.click();
  const body = doc.getElementById("providerDetailBody");
  const control = body.querySelector('input[data-key="RERENDER_API_KEY_PROXY"]');
  providerDialogReRender.controlFound = Boolean(control);
  if (control) {
    control.value = "typed-but-not-applied";
    control.dispatchEvent(new window.Event("input", { bubbles: true }));
    providerDialogReRender.userEdited = control.dataset.userEdited;
    providerDialogReRender.changedValues = Object.keys(
      window.eval("changedValues")(),
    );
  }

  providerDialogReRender.dirtyBefore = doc.getElementById("dirtyState").textContent;
  window.eval("refreshProviderOverlay")();
  const again = doc.getElementById("providerDetailBody")
    .querySelector('input[data-key="RERENDER_API_KEY_PROXY"]');
  providerDialogReRender.stillOpen = !doc.getElementById("providerDetailModal").hidden;
  providerDialogReRender.titleKept =
    doc.getElementById("providerDetailTitle").textContent;
  providerDialogReRender.typedSurvived = again ? again.value : null;
  providerDialogReRender.rebuiltControls = doc
    .getElementById("providerDetailBody")
    .querySelectorAll('input[data-key="RERENDER_API_KEY_PROXY"]').length;
  providerDialogReRender.duplicateControls = Array.from(
    doc.querySelectorAll('[data-key="RERENDER_API_KEY_PROXY"]'),
  ).filter((node) => node.matches("input, select, textarea")).length;
  providerDialogReRender.dirtyAfter = doc.getElementById("dirtyState").textContent;
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  providerDialogReRender.closed = doc.getElementById("providerDetailModal").hidden;
  host.remove();
}

/* The model count on a card's face (CARDS-FIX-1) is measured by
   `admin_jsdom_model_count.mjs`, not here: it has to be read on the page
   load the browser performs, where `renderSections` draws the cards before
   `hydrateModelOptions` fills the list -- the order that was the defect.
   Rendering a card directly, as the blocks above do, cannot see it. */

/* The Web Search cards: the same face contract, Use provider still working
   from the card, and the rotation select / advanced group / key pool in the
   dialog rather than on the card.

   The harness's config payload carries no `websearch` section (nothing before
   this PR drew one), so the five fields the grid is built from are added to
   `state.fields` here and the grid is redrawn by the real renderer. */
const webSearchFaces = {};
{
  const page = window.eval("uxPassHarness")();
  const add = (field) => page.state.fields.set(field.key, field);
  add({
    key: "WEB_SEARCH_ENABLED",
    label: "Enable Web Search",
    section: "websearch",
    provider: null,
    type: "boolean",
    value: "true",
    default: "true",
    configured: true,
    secret: false,
    advanced: false,
    description: "",
    options: [],
  });
  add({
    key: "WEB_SEARCH_CHAIN",
    label: "Search chain",
    section: "websearch",
    provider: null,
    type: "websearch_chain",
    value: "ddgs,legacy",
    default: "ddgs,legacy",
    configured: true,
    secret: false,
    advanced: false,
    description: "",
    options: [],
  });
  page.state.config.websearch_providers = [
    { id: "ddgs", label: "DuckDuckGo (ddgs)", auth_kind: "no_key" },
    { id: "exa", label: "Exa", credential_env: "EXA_API_KEY", auth_kind: "api_key" },
    { id: "searxng", label: "SearXNG (self-hosted)", auth_kind: "url" },
  ];
  add({
    key: "EXA_API_KEY",
    label: "Exa API Key",
    section: "websearch",
    provider: null,
    type: "text",
    value: "ws-eeee1111",
    default: "",
    configured: true,
    secret: true,
    advanced: false,
    description: "Your Exa key.",
    options: [],
  });
  add({
    key: "EXA_API_KEY_ROTATION",
    label: "Exa rotation",
    section: "websearch",
    provider: null,
    type: "select",
    value: "round_robin",
    default: "single",
    configured: true,
    secret: false,
    advanced: false,
    description: "",
    options: [
      { value: "single", label: "Single key" },
      { value: "round_robin", label: "Round robin" },
    ],
  });
  add({
    key: "EXA_MAX_RESULTS",
    label: "EXA max results",
    section: "websearch",
    provider: null,
    type: "number",
    value: "8",
    default: "8",
    configured: true,
    secret: false,
    advanced: true,
    description: "How many results this provider returns per search.",
    options: [],
  });
  add({
    key: "SEARXNG_BASE_URL",
    label: "SearXNG base URL",
    section: "websearch",
    provider: null,
    type: "text",
    value: "",
    default: "",
    configured: false,
    secret: false,
    advanced: true,
    description: "The address of the SearXNG instance MCC should query.",
    options: [],
  });
  window.eval("renderWebSearchProviders")();
  await new Promise((resolve) => setTimeout(resolve, 120));
  // The dialog opens the pool eagerly (managing keys is the reason to open a
  // provider), so its own route has to answer before the card is pressed.
  ROUTES["/admin/api/websearch/credentials/EXA_API_KEY/keys"] = {
    locked: false,
    keys: [
      { index: 0, id: "sha256:eeeeeeeeeeeeeeeeeeee", key_label: "ws-e…1111" },
    ],
    health: { keys: [{ index: 0, state: "healthy", requests: 4, failures: 0 }] },
  };

  // The real `WEB_SEARCH_CHAIN` hidden input lives in the Search chain card,
  // which this harness's stripped DOM does not draw. `selectWebSearchProvider()`
  // promotes the clicked provider to the head of that chain input.
  const chainInput = doc.createElement("input");
  chainInput.type = "hidden";
  chainInput.dataset.key = "WEB_SEARCH_CHAIN";
  chainInput.value = "ddgs,legacy";
  const selectHost = doc.createElement("div");
  selectHost.appendChild(chainInput);
  doc.body.appendChild(selectHost);

  const list = Array.from(doc.querySelectorAll("#webSearchGrid .ws-card"));
  webSearchFaces.cards = list.map((card) => ({
    id: card.dataset.websearchProvider,
    role: card.getAttribute("role"),
    tabIndex: card.tabIndex,
    controls: Array.from(card.querySelectorAll("button")).map((b) => b.textContent),
    dataKeys: card.querySelectorAll("[data-key]").length,
    hasAdvancedGroup: Boolean(card.querySelector(".ws-advanced")),
    hasKeyPool: Boolean(card.querySelector(".ws-key-manager")),
  }));
  const withKeys = list.find((card) =>
    Array.from(card.querySelectorAll("button")).some(
      (b) => b.textContent === "Use provider" && !b.disabled,
    ),
  );
  if (withKeys) {
    const useProvider = Array.from(withKeys.querySelectorAll("button")).find(
      (b) => b.textContent === "Use provider",
    );
    const wasOpen = !doc.getElementById("providerDetailModal").hidden;
    useProvider.click();
    webSearchFaces.useProvider = {
      openedTheDialog: !doc.getElementById("providerDetailModal").hidden,
      wasClosedBefore: !wasOpen,
      selection: doc.querySelector('input[data-key="WEB_SEARCH_CHAIN"]').value,
      providerId: withKeys.dataset.websearchProvider,
    };
  } else {
    webSearchFaces.useProvider = null;
  }
  // The card itself opens it too, and the dialog's contents are read from
  // there: "Use provider" re-renders the grid, which is what the config-change
  // path does anyway, so the dialog is opened fresh afterwards.
  if (withKeys) {
    withKeys.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    webSearchFaces.cardPress = {
      openedTheDialog: !doc.getElementById("providerDetailModal").hidden,
      title: doc.getElementById("providerDetailTitle").textContent,
    };
    if (!doc.getElementById("providerDetailModal").hidden) {
      const body = doc.getElementById("providerDetailBody");
      webSearchFaces.dialog = {
        rotation: body.querySelectorAll('[data-key$="_ROTATION"]').length,
        advancedGroups: body.querySelectorAll(".ws-advanced").length,
        advancedOpen: Array.from(body.querySelectorAll(".ws-advanced")).map(
          (node) => node.open,
        ),
        // `[data-key]` lands on the `.field` wrapper AND on the control inside
        // it; the real controls are the second count.
        advancedFields: body.querySelectorAll(
          ".ws-advanced input[data-key], .ws-advanced select[data-key]",
        ).length,
        manageKeys: Boolean(
          Array.from(body.querySelectorAll("button")).find(
            (b) => b.textContent === "Manage keys" || b.textContent === "Hide keys",
          ),
        ),
      };
      doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    } else {
      webSearchFaces.dialog = null;
    }
  } else {
    webSearchFaces.cardPress = null;
    webSearchFaces.dialog = null;
  }
}

/* The tools array a request carried (7.40.0): the modal shows the catalogue
   hash, the count, and the names behind an expander; choosing a name lists the
   requests that carried it; a request that predates the recording says so; and
   no tool definition ever reaches the page. Driven through the real
   openRequestDetail() loader. */
const toolCatalogue = {};
{
  const shaOf = (seed) => seed.repeat(64 / seed.length).slice(0, 64);
  const base = {
    ts_iso: "2026-09-20T13:02:02Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "chatgpt_oauth",
    requested_model: "claude-opus-4",
    resolved_model: "gpt-5.6-sol",
    status: "success",
    tokens_in: 120,
    tokens_out: 340,
    duration_ms: 2100,
  };
  ROUTES["/admin/api/requests/req-tools"] = {
    ...base,
    id: "req-tools",
    params: { tools_count: 3 },
    tool_catalogue_sha: shaOf("ab12"),
    tool_catalogue: {
      sha: shaOf("ab12"),
      tool_count: 3,
      tools: [
        { name: "Bash", sha: shaOf("0a") },
        { name: "mcp__appium-mcp__appium_screen_recording", sha: shaOf("0b") },
        { name: "Artifact", sha: shaOf("0c") },
      ],
      first_seen: 1789909322,
      last_seen: 1789925035,
      seen: 216,
    },
  };
  ROUTES["/admin/api/requests/req-tools-legacy"] = {
    ...base,
    id: "req-tools-legacy",
    params: { tools_count: 212 },
    tool_catalogue_sha: null,
    tool_catalogue: null,
  };
  ROUTES["/admin/api/requests/req-no-tools"] = {
    ...base,
    id: "req-no-tools",
    params: { tools_count: 0 },
    tool_catalogue_sha: null,
    tool_catalogue: null,
  };
  ROUTES["/admin/api/tool-catalogues/requests"] = {
    enabled: true,
    name: "mcp__appium-mcp__appium_screen_recording",
    definitions: 1,
    catalogues: 2,
    seen: 216,
    first_seen: 1789909322,
    last_seen: 1789925035,
    rows: [
      { id: "req-tools", ts_iso: "2026-09-20T17:23:55Z", requested_model: "claude-opus-4",
        resolved_model: "gpt-5.6-sol", provider: "chatgpt_oauth", status: "success",
        tool_catalogue_sha: shaOf("ab12") },
      { id: "req-older", ts_iso: "2026-09-20T13:02:02Z", requested_model: "claude-opus-4",
        resolved_model: null, provider: "chatgpt_oauth", status: "error",
        tool_catalogue_sha: shaOf("cd34") },
    ],
    has_more: true,
  };
  const pairs = () => {
    const nodes = Array.from(doc.getElementById("reqDetailMeta").children);
    return nodes
      .map((el, index) =>
        el.tagName === "DT" ? [el.textContent, (nodes[index + 1] || {}).textContent] : null,
      )
      .filter(Boolean);
  };
  const catalogueCell = () => {
    const nodes = Array.from(doc.getElementById("reqDetailMeta").children);
    const index = nodes.findIndex(
      (el) => el.tagName === "DT" && el.textContent === "Tool catalogue",
    );
    return index === -1 ? null : nodes[index + 1];
  };

  await window.eval('openRequestDetail("req-tools")');
  await settle();
  const cell = catalogueCell();
  toolCatalogue.present = Boolean(cell);
  toolCatalogue.sha = cell ? textOf(cell, ".req-tool-catalogue-sha") : null;
  toolCatalogue.shaTitle = cell
    ? cell.querySelector(".req-tool-catalogue-sha").getAttribute("title")
    : null;
  toolCatalogue.count = cell ? textOf(cell, ".req-tool-catalogue-count") : null;
  const details = cell ? cell.querySelector("details.req-tool-catalogue-tools") : null;
  toolCatalogue.collapsedByDefault = details ? !details.open : null;
  toolCatalogue.summary = details ? details.querySelector("summary").textContent : null;
  toolCatalogue.names = cell
    ? Array.from(cell.querySelectorAll(".req-tool-name")).map((el) => el.textContent)
    : [];
  toolCatalogue.nameTitles = cell
    ? Array.from(cell.querySelectorAll(".req-tool-name")).map((el) => el.title)
    : [];
  toolCatalogue.notes = cell
    ? Array.from(cell.querySelectorAll(".req-tool-catalogue-note")).map((el) => el.textContent)
    : [];
  toolCatalogue.carriersHiddenBeforeClick = cell
    ? cell.querySelector(".req-tool-carriers").hidden
    : null;
  const before = fetchUrls.length;
  cell
    .querySelectorAll(".req-tool-name")[1]
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  toolCatalogue.carrierUrls = fetchUrls
    .slice(before)
    .filter((url) => url.startsWith("/admin/api/tool-catalogues/requests"));
  const carriers = cell.querySelector(".req-tool-carriers");
  toolCatalogue.carriersHidden = carriers.hidden;
  toolCatalogue.carriersHeading = textOf(carriers, ".req-tool-carriers-heading");
  toolCatalogue.carrierRows = Array.from(carriers.querySelectorAll(".req-tool-carrier")).map(
    (el) => ({ text: el.textContent, title: el.title }),
  );
  toolCatalogue.carrierNotes = Array.from(
    carriers.querySelectorAll(".req-tool-catalogue-note"),
  ).map((el) => el.textContent);
  // Choosing a listed request opens that request's own detail.
  const opened = fetchUrls.length;
  carriers
    .querySelectorAll(".req-tool-carrier")[0]
    .dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  await settle();
  toolCatalogue.carrierOpens = fetchUrls.slice(opened);
  toolCatalogue.modalText = (doc.getElementById("reqDetailModal").textContent || "")
    .replace(/\s+/g, " ")
    .trim();
  window.eval("closeRequestDetail()");

  await window.eval('openRequestDetail("req-tools-legacy")');
  await settle();
  const legacy = catalogueCell();
  toolCatalogue.legacyText = legacy ? legacy.textContent : null;
  toolCatalogue.legacyHasNames = legacy
    ? legacy.querySelectorAll(".req-tool-name").length
    : null;
  window.eval("closeRequestDetail()");

  await window.eval('openRequestDetail("req-no-tools")');
  await settle();
  toolCatalogue.noToolsRow = pairs().some(([label]) => label === "Tool catalogue");
  window.eval("closeRequestDetail()");
}

/* The media a media endpoint took in or produced (7.68.0): the facts on
   every row, and a preview element only for a file the media store kept --
   fetched by the browser from /admin/api/media/<sha> when shown, never
   inlined as a data: URI. Driven through the real openRequestDetail(). */
const requestMedia = {};
{
  const shaOf = (seed) => seed.repeat(64 / seed.length).slice(0, 64);
  ROUTES["/admin/api/requests/req-media"] = {
    id: "req-media",
    ts_iso: "2026-09-28T10:00:00Z",
    endpoint: "/v1/images/edits",
    protocol: "openai_images",
    provider: "xai",
    requested_model: "mcc/image",
    resolved_model: "grok-2-image",
    status: "success",
    duration_ms: 3100,
    media_operation: "image_edit",
    /* 7.69.0: a media row priced like a chat row, from LiteLLM's per-image rate. */
    cost_usd: 0.04,
    cost_source: "litellm",
    media: [
      { direction: "in", idx: 0, sha256: shaOf("a1"), mime: "image/png", bytes: 2048, stored: false },
      { direction: "out", idx: 0, sha256: shaOf("b2"), mime: "image/png", bytes: 0, stored: true },
      { direction: "out", idx: 1, sha256: shaOf("c3"), mime: "audio/mpeg", bytes: 48000, stored: true },
      { direction: "out", idx: 2, sha256: shaOf("d4"), mime: "video/mp4", bytes: 3500000, stored: true },
      { direction: "out", idx: 3, sha256: shaOf("e5"), mime: "application/json", bytes: 12, stored: true },
      { direction: "out", idx: 4, sha256: "not-a-sha", mime: "image/png", bytes: 10, stored: true },
    ],
  };
  const container = doc.getElementById("reqDetailMedia");
  const before = fetchUrls.length;
  await window.eval('openRequestDetail("req-media")');
  await settle();
  requestMedia.present = Boolean(container);
  requestMedia.hidden = container ? container.hidden : null;
  requestMedia.heading = textOf(container, "h4");
  requestMedia.items = container
    ? Array.from(container.querySelectorAll(".req-media-item")).map((figure) => {
        const preview = figure.querySelector(".req-media-preview");
        return {
          direction: figure.dataset.direction,
          preview: preview ? preview.tagName.toLowerCase() : null,
          src: preview ? preview.getAttribute("src") : null,
          loading: preview ? preview.getAttribute("loading") : null,
          preload: preview ? preview.getAttribute("preload") : null,
          controls: preview ? preview.hasAttribute("controls") : null,
          missing: textOf(figure, ".req-media-missing"),
          caption: textOf(figure, "figcaption"),
        };
      })
    : [];
  requestMedia.dataUris = container ? (container.innerHTML.match(/data:/g) || []).length : null;
  requestMedia.fetched = fetchUrls.slice(before);
  const costDetail = doc.querySelector("#reqDetailMeta .cost-detail");
  requestMedia.cost = costDetail
    ? {
        amount: textOf(costDetail, ".cost-amount"),
        badge: textOf(costDetail, ".cost-badge"),
        note: textOf(costDetail, ".cost-note"),
      }
    : null;
  window.eval("closeRequestDetail()");
  requestMedia.afterClose = container
    ? { hidden: container.hidden, children: container.children.length }
    : null;
  // Nothing outside the modal -- no list view -- ever points at a stored file.
  requestMedia.pageSourcesAfterClose = doc.querySelectorAll('[src^="/admin/api/media/"]').length;
  await window.eval('openRequestDetail("req-no-tools")');
  await settle();
  requestMedia.chatRowHidden = container ? container.hidden : null;
  requestMedia.chatRowChildren = container ? container.children.length : null;
  window.eval("closeRequestDetail()");
}

/* 7.111.0: the request detail's cache-write lines and the cost cell of a row
   whose 1-hour writes no source prices, through the real functions. A row
   whose host reported no split gets no line at all. */
const costWriteSplit = {};
{
  const oneHourNote = {
    usd_per_million: 6,
    source: "litellm",
    label: "LiteLLM, prefixed key (anthropic/claude-sonnet-5-5)",
  };
  const rows = {
    noSplit: { cache_write_tokens: 900, cost_usd: 0.01, cost_source: "models_dev" },
    fiveOnly: {
      cache_write_tokens: 900,
      cache_write_5m_tokens: 900,
      cache_write_1h_tokens: 0,
      cost_usd: 0.01,
      cost_source: "models_dev",
    },
    oneHour: {
      cache_write_tokens: 900,
      cache_write_5m_tokens: 600,
      cache_write_1h_tokens: 300,
      cost_usd: 0.02,
      cost_source: "litellm",
      params: { cost_write_1h: oneHourNote },
    },
    unpriced: {
      provider: "anthropic",
      resolved_model: "claude-sonnet-5-5",
      cache_write_tokens: 900,
      cache_write_5m_tokens: 600,
      cache_write_1h_tokens: 300,
      cost_usd: null,
      cost_source: "unpriced_1h_write",
    },
    plainUnpriced: { cache_write_tokens: 900, cost_usd: null, cost_source: null },
  };
  for (const [name, row] of Object.entries(rows)) {
    const text = JSON.stringify(row);
    const cell = window.eval(`buildCostCell(${text})`);
    costWriteSplit[name] = {
      split: window.eval(`formatCacheWriteSplit(${text})`),
      rate: window.eval(`cacheWriteRateText(${text})`),
      cellText: cell.textContent,
      cellTitle: cell.title,
    };
  }
}

/* The Turn column's chips (7.95.0): a media row says what it did from the
   list's media columns; every chat row's chips stay exactly as they were.
   Driven through the real buildTurnShapeCell(). */
const turnChips = {};
{
  const chipsOf = (row) => {
    const cell = window.eval(`buildTurnShapeCell(${JSON.stringify(row)})`);
    return {
      empty: cell.className === "turn-chips-empty",
      text: cell.textContent,
      chips: Array.from(cell.querySelectorAll(".turn-chip")).map((chip) => [
        chip.dataset.kind,
        chip.textContent,
      ]),
    };
  };
  const media = {
    imageOne: { status: "success", media_operation: "image_generate", output_image_count: 1 },
    imageMany: {
      status: "cancelled",
      media_operation: "image_edit",
      input_image_count: 1,
      output_image_count: 3,
    },
    imageRefused: { status: "error", media_operation: "image_generate", output_image_count: null },
    speechTimed: { status: "success", media_operation: "speech", output_audio_seconds: 4.25 },
    speechUntimed: { status: "success", media_operation: "speech", output_audio_seconds: null },
    speechRefused: { status: "error", media_operation: "speech" },
    transcribed: {
      status: "success",
      media_operation: "transcribe",
      input_audio_seconds: 31,
      output_chars: 120,
    },
    translationRefused: { status: "error", media_operation: "translate", input_audio_seconds: 3 },
    videoJob: { status: "success", media_operation: "video_create", media_job_id: "video_abc" },
    videoTimed: {
      status: "success",
      media_operation: "video_create",
      media_job_id: "video_abc",
      output_video_seconds: 8,
    },
    videoRefused: { status: "error", media_operation: "video_create", media_job_id: null },
  };
  turnChips.media = Object.fromEntries(
    Object.entries(media).map(([name, row]) => [name, chipsOf(row)]),
  );
  /* Chat rows, as every release before 7.95.0 drew them. */
  const chat = {
    bare: { status: "success" },
    full: {
      status: "success",
      input_image_count: 2,
      thinking_chars: 40,
      tool_call_count: 3,
      output_chars: 12,
      media_operation: null,
    },
    oneTool: { status: "success", tool_call_count: 1 },
  };
  turnChips.chat = Object.fromEntries(
    Object.entries(chat).map(([name, row]) => [name, chipsOf(row)]),
  );
}

/* MEDIA_UPLOAD_MAX_MB (7.95.0): its own card under the media rails on Model
   Config, never in the leftovers grid. */
const mediaUploads = {};
{
  const configLink = navLinks.find((link) => link.dataset.view === "model_config");
  if (configLink) {
    configLink.click();
    await settle();
    const card = doc.querySelector(".route-media-uploads");
    mediaUploads.card = Boolean(card);
    mediaUploads.heading = card ? card.querySelector("h4")?.textContent || "" : "";
    mediaUploads.note = card ? card.querySelector(".route-note")?.textContent || "" : "";
    mediaUploads.input = Boolean(
      card && card.querySelector("input[data-key='MEDIA_UPLOAD_MAX_MB']"),
    );
    mediaUploads.inTheLeftovers = Boolean(
      doc.querySelector(".route-layout > .field-grid [data-key='MEDIA_UPLOAD_MAX_MB']"),
    );
    const cards = Array.from(doc.querySelectorAll(".route-layout > article"));
    const last = cards.filter((node) => node.classList.contains("route-media")).pop();
    mediaUploads.afterTheRails = Boolean(
      card && last && cards.indexOf(card) === cards.indexOf(last) + 1,
    );
  }
}

/* Where a request came from (7.42.0): the Session, Folder, Origin chip and
   Requested model cells, the modal's provenance lines, and the folder backfill
   card on the Request log storage section. Driven through the real
   renderRequestsTable(), openRequestDetail() and startOriginBackfill(). Every
   path is fake. */
const requestOrigin = {};
{
  const originRow = {
    id: "req-origin",
    harness: "claude",
    ts_iso: "2026-09-24T10:00:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "nous_portal",
    key_label: "NOUS_API_KEY",
    requested_model: "claude-opus-4",
    resolved_model: "hermes-4-405b",
    status: "error",
    tokens_in: 120,
    tokens_out: 340,
    ttft_ms: 410,
    duration_ms: 2100,
    session_id: "0f3c2a1b-6d5e-4f70-9a8b-1c2d3e4f5a6b",
    session_short: "0f3c2a1b",
    agent_id: "a7b8c9d0-1e2f-4a3b-8c4d-5e6f7a8b9c0d",
    parent_session_id: "0f3c2a1b-6d5e-4f70-9a8b-1c2d3e4f5a6b",
    project_dir: "C:\\Users\\devuser\\Projects\\demo",
    project_short: "Projects\\demo · #3f9a21",
    origin_source:
      "session_id=header.x-claude-code-session-id;agent_id=header.x-claude-code-agent-id;" +
      "parent_session_id=header.x-claude-code-agent-id;project_dir=prompt.env-block",
    origin_provenance: {
      session_id: { source: "header", signal: "x-claude-code-session-id",
        sentence: "stated by the x-claude-code-session-id header" },
      agent_id: { source: "header", signal: "x-claude-code-agent-id",
        sentence: "stated by the x-claude-code-agent-id header" },
      parent_session_id: { source: "header", signal: "x-claude-code-agent-id",
        sentence: "stated by the x-claude-code-agent-id header" },
      project_dir: { source: "prompt", signal: "env-block",
        sentence: "read from the prompt's environment block" },
    },
  };
  const bareRow = {
    ...originRow,
    id: "req-bare",
    status: "success",
    session_id: null,
    session_short: null,
    agent_id: null,
    parent_session_id: null,
    project_dir: null,
    project_short: null,
    origin_source: null,
    origin_provenance: {},
    requested_model: null,
  };
  ROUTES["/admin/api/requests/req-origin"] = originRow;
  ROUTES["/admin/api/requests/req-bare"] = bareRow;

  window.eval(`renderRequestsTable(${JSON.stringify([originRow, bareRow])})`);
  const body = doc.getElementById("reqTableBody");
  const rowsNow = Array.from(body.querySelectorAll("tr"));
  const headers = Array.from(doc.querySelectorAll(".requests-table thead th"));
  requestOrigin.headerClasses = headers.map((th) => [th.textContent.trim(), th.className]);
  requestOrigin.cellCounts = rowsNow.map((tr) => tr.children.length);
  const cellAt = (tr, cls) => tr.querySelector(`td.${cls}`);
  const describe = (tr) => ({
    session: cellAt(tr, "req-col-session").textContent,
    sessionTitle: (cellAt(tr, "req-col-session").querySelector("code") || {}).title || null,
    subagentBadge: Boolean(cellAt(tr, "req-col-session").querySelector(".req-subagent-badge")),
    // 7.88.0: the table's Folder column became Exit. Read as "absent" so a
    // folder cell that came back would fail the test rather than the run.
    folderCell: Boolean(cellAt(tr, "req-col-folder")),
    exit: cellAt(tr, "req-col-exit").textContent,
    chip: cellAt(tr, "req-col-origin").textContent,
    chipTitle: (cellAt(tr, "req-col-origin").querySelector(".origin-chip") || {}).title || null,
    requested: cellAt(tr, "req-col-requested-model").textContent,
    statusClass: Boolean(cellAt(tr, "req-col-status")),
    statusText: cellAt(tr, "req-col-status").querySelector(".req-status-text").textContent,
    // Same order as the header, so a cell cannot drift under another label.
    cellClassesByHeader: Array.from(tr.children).map((td, index) => [
      headers[index] ? headers[index].textContent.trim() : null,
      td.className,
    ]),
  });
  requestOrigin.withOrigin = describe(rowsNow[0]);
  requestOrigin.bare = describe(rowsNow[1]);

  const pairs = () => {
    const nodes = Array.from(doc.getElementById("reqDetailMeta").children);
    return nodes
      .map((el, index) =>
        el.tagName === "DT" ? [el.textContent, (nodes[index + 1] || {}).textContent] : null,
      )
      .filter(Boolean);
  };
  await window.eval('openRequestDetail("req-origin")');
  await settle();
  requestOrigin.detail = pairs().filter(([label]) =>
    ["Harness", "Session", "Subagent", "Parent session", "Folder", "Protocol"].includes(label),
  );
  window.eval("closeRequestDetail()");
  await window.eval('openRequestDetail("req-bare")');
  await settle();
  requestOrigin.bareDetailLabels = pairs().map(([label]) => label);
  window.eval("closeRequestDetail()");

  // The backfill card: rendered inside the Request log storage section.
  const card = doc.getElementById("originBackfillCard");
  requestOrigin.cardPresent = Boolean(card);
  requestOrigin.cardInRequestLogSection = Boolean(
    card && card.closest("#section-request_log"),
  );
  requestOrigin.buttonText = card
    ? doc.getElementById("originBackfillButton").textContent
    : null;
  ROUTES["/admin/api/requests/origin-backfill"] = {
    enabled: true, running: true, scanned: 1500, filled: 1421,
    started_at: 1790000000, finished_at: null, error: null,
    completed_at: null, through_rowid: 1500, harnesses: ["claude"],
  };
  const before = fetchBodies.length;
  if (card) {
    doc.getElementById("originBackfillButton").dispatchEvent(
      new window.MouseEvent("click", { bubbles: true }),
    );
    await settle();
  }
  requestOrigin.posted = fetchBodies
    .slice(before)
    .filter((entry) => entry.path === "/admin/api/requests/origin-backfill")
    .map((entry) => entry.method);
  requestOrigin.runningText = card
    ? doc.getElementById("originBackfillStatus").textContent
    : null;
  requestOrigin.buttonDisabledWhileRunning = card
    ? doc.getElementById("originBackfillButton").disabled
    : null;
  window.eval(
    'paintOriginBackfill({ enabled: true, running: false, scanned: 1500, filled: 1421, finished_at: 1790000100, error: null })',
  );
  requestOrigin.doneText = card
    ? doc.getElementById("originBackfillStatus").textContent
    : null;
  window.eval(
    'paintOriginBackfill({ enabled: false, reason: "Folder capture is off (REQUEST_LOG_CAPTURE_FOLDER=false), so older rows are not given one either." })',
  );
  requestOrigin.offText = card
    ? doc.getElementById("originBackfillStatus").textContent
    : null;
  requestOrigin.buttonDisabledWhenOff = card
    ? doc.getElementById("originBackfillButton").disabled
    : null;
  // F-FE-2b: the block is not on the Analytics view, so the card's 2 s
  // follow-up asks nothing and stops; this makes the route say the walk is
  // over for whatever reads it next.
  ROUTES["/admin/api/requests/origin-backfill"] = {
    enabled: true, running: false, scanned: 1500, filled: 1421, error: null,
  };
}

// ------------------------------------------------- search index line (7.92.0)
/* The line under the Requests filters: what the index covers, the build's
   progress and ETA, Pause and Continue, the feature check's reason -- and the
   two buttons posting to their routes. */
const searchIndex = {};
{
  const line = doc.getElementById("reqSearchIndex");
  const read = () => ({
    hidden: line ? line.hidden : null,
    text: line ? doc.getElementById("reqSearchIndexText").textContent : null,
    build: line ? !doc.getElementById("reqSearchIndexBuild").hidden : null,
    buildText: line ? doc.getElementById("reqSearchIndexBuild").textContent : null,
    pause: line ? !doc.getElementById("reqSearchIndexPause").hidden : null,
  });
  const paint = (status) => {
    window.eval(`paintSearchIndex(${JSON.stringify(status)})`);
    return read();
  };
  searchIndex.present = Boolean(line);
  searchIndex.inRequestsView = Boolean(line && line.closest("#view-requests"));
  // What opening the Requests view asks for, read from the harness's route.
  await window.eval("loadSearchIndexStatus()");
  await settle();
  searchIndex.atOpen = read();
  const partial = {
    enabled: true,
    available: true,
    state: "idle",
    percent: null,
    eta_seconds: null,
    coverage: { rows: 598683, covered: 412000 },
  };
  searchIndex.partial = paint(partial);
  searchIndex.uncounted = paint({ ...partial, coverage: null });
  searchIndex.running = paint({ ...partial, state: "running", percent: 41.7, eta_seconds: 175 });
  searchIndex.runningLong = paint({ ...partial, state: "running", percent: 3.2, eta_seconds: 4330 });
  searchIndex.runningSoon = paint({ ...partial, state: "running", percent: 99.4, eta_seconds: 12 });
  searchIndex.paused = paint({ ...partial, state: "paused", percent: 41.2 });
  searchIndex.complete = paint({
    ...partial,
    state: "done",
    percent: 100,
    coverage: { rows: 598683, covered: 598683 },
  });
  searchIndex.doneIncomplete = paint({
    ...partial,
    state: "done",
    percent: 100,
    coverage: { rows: 598683, covered: 598641 },
  });
  searchIndex.off = paint({
    enabled: true,
    available: false,
    reason:
      "This Python's SQLite (3.31.1) cannot keep the search index (no such tokenizer: trigram), so searches read every stored request, as before.",
  });
  searchIndex.logOff = paint({ enabled: false, available: false, reason: "The request log is off." });

  // The two buttons, against the routes.
  paint(partial);
  ROUTES["/admin/api/requests/search-index/build"] = {
    enabled: true,
    available: true,
    state: "running",
    percent: 0,
    eta_seconds: null,
    coverage: null,
  };
  ROUTES["/admin/api/requests/search-index"] = {
    ...partial,
    state: "running",
    percent: 12.5,
    eta_seconds: 600,
  };
  let before = fetchBodies.length;
  if (line) {
    doc.getElementById("reqSearchIndexBuild").dispatchEvent(
      new window.MouseEvent("click", { bubbles: true }),
    );
    await settle();
  }
  searchIndex.buildPosts = fetchBodies
    .slice(before)
    .filter((entry) => entry.path.startsWith("/admin/api/requests/search-index"))
    .map((entry) => `${entry.method} ${entry.path}`);
  searchIndex.afterBuild = read();
  ROUTES["/admin/api/requests/search-index/pause"] = { ...partial, state: "paused", percent: 12.5 };
  before = fetchBodies.length;
  if (line) {
    doc.getElementById("reqSearchIndexPause").dispatchEvent(
      new window.MouseEvent("click", { bubbles: true }),
    );
    await settle();
  }
  searchIndex.pausePosts = fetchBodies
    .slice(before)
    .filter((entry) => entry.path.startsWith("/admin/api/requests/search-index"))
    .map((entry) => `${entry.method} ${entry.path}`);
  searchIndex.afterPause = read();
  // F-FE-2b: the build's 2 s follow-up runs only while the Analytics view is
  // the active one. This block never navigated there, so while the build
  // finishes the paused chain asks nothing at all; the page's read when the
  // view is entered (`loadRequestsView` -> `loadSearchIndexStatus`, what a
  // reader returning to Analytics runs) is what finds it finished.
  const searchIndexReads = () =>
    fetchUrls.filter((url) => url.startsWith("/admin/api/requests/search-index")).length;
  ROUTES["/admin/api/requests/search-index"] = {
    ...partial,
    state: "done",
    percent: 100,
    coverage: { rows: 598683, covered: 598683 },
  };
  const readsBeforeWait = searchIndexReads();
  await new Promise((resolve) => setTimeout(resolve, 2300));
  searchIndex.offViewReadsWhileWaiting = searchIndexReads() - readsBeforeWait;
  searchIndex.offViewTextWhileWaiting = read().text;
  await window.eval("loadSearchIndexStatus()");
  searchIndex.afterPoll = read();
}

// ------------------------------------------------- origin filters (7.43.0)
/* Session and Folder: the two boxes through every wiring site (debounce,
   offset 0, persistence, restore, Clear), the breakdown route riding along
   with the page's filters, and a breakdown row that filters the page. */
const originFilters = {};
{
  const since = (prefix) => fetchUrls.filter((url) => url.startsWith(prefix));
  const listCalls = () => since("/admin/api/requests?");
  const statsCalls = () => since("/admin/api/requests/stats");
  const originCalls = () => since("/admin/api/requests/origin?");
  const persisted = () =>
    JSON.parse(window.localStorage.getItem("mcc-dashboard-state") || "{}").reqFilters ||
    {};
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const click = (el) => el.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));

  click(doc.getElementById("reqClearFilters"));
  await wait(700);
  originFilters.folderRows = Array.from(
    doc.querySelectorAll("#reqFolderBreakdown tbody tr"),
  ).map((tr) => Array.from(tr.children).map((td) => td.textContent));
  originFilters.folderHeaders = Array.from(
    doc.querySelectorAll("#reqFolderBreakdown thead th"),
  ).map((th) => th.textContent);
  originFilters.sessionRows = Array.from(
    doc.querySelectorAll("#reqSessionBreakdown tbody tr"),
  ).map((tr) => Array.from(tr.children).map((td) => td.textContent));
  originFilters.sessionHeaders = Array.from(
    doc.querySelectorAll("#reqSessionBreakdown thead th"),
  ).map((th) => th.textContent);
  originFilters.sessionNote = doc.getElementById("reqSessionBreakdownNote").textContent;
  originFilters.folderNote = doc.getElementById("reqFolderBreakdownNote").textContent;
  originFilters.folderButtons = doc.querySelectorAll(
    "#reqFolderBreakdown button.origin-filter-button",
  ).length;
  originFilters.folderTitle =
    doc.querySelector("#reqFolderBreakdown .origin-filter-button")?.title || "";
  originFilters.folderOptions = Array.from(
    doc.getElementById("reqFolderOptions").querySelectorAll("option"),
  ).map((option) => [option.value, option.getAttribute("label")]);
  originFilters.sessionOptions = Array.from(
    doc.getElementById("reqSessionOptions").querySelectorAll("option"),
  ).map((option) => [option.value, option.getAttribute("label")]);
  originFilters.unfilteredOriginUrl = originCalls()[originCalls().length - 1] || "";

  for (const [name, id, typed] of [
    ["session", "reqFilterSession", ["0f", "0f3c", "0f3c2a1b"]],
    ["folder", "reqFilterFolder", ["ga", "games", "Phone games"]],
  ]) {
    click(doc.getElementById("reqNextPage"));
    await wait(250);
    const paged = listCalls()[listCalls().length - 1] || "";
    fetchUrls.length = 0;
    const input = doc.getElementById(id);
    for (const text of typed) {
      input.value = text;
      input.dispatchEvent(new window.Event("input", { bubbles: true }));
      await wait(60);
    }
    const whileTyping = statsCalls().length;
    await wait(700);
    originFilters[name] = {
      pagedUrl: paged,
      loadsWhileTyping: whileTyping,
      loadsAfterPause: statsCalls().length,
      listUrl: listCalls()[listCalls().length - 1] || "",
      statsUrl: statsCalls()[statsCalls().length - 1] || "",
      originUrl: originCalls()[originCalls().length - 1] || "",
      costUrl: since("/admin/api/requests/cost")[0] || "",
      ttftUrl: since("/admin/api/requests/ttft")[0] || "",
      persisted: persisted()[name] || null,
    };
    input.value = "";
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    await wait(700);
  }

  // A breakdown row filters the page: the full path goes into the box.
  click(doc.getElementById("reqNextPage"));
  await wait(250);
  fetchUrls.length = 0;
  const button = doc.querySelector("#reqFolderBreakdown .origin-filter-button");
  if (button) click(button);
  await wait(300);
  originFilters.clickedFolderValue = doc.getElementById("reqFilterFolder").value;
  originFilters.clickListUrl = listCalls()[listCalls().length - 1] || "";
  originFilters.clickPersisted = persisted().folder || null;
  const sessionButton = doc.querySelector("#reqSessionBreakdown .origin-filter-button");
  if (sessionButton) click(sessionButton);
  await wait(300);
  originFilters.clickedSessionValue = doc.getElementById("reqFilterSession").value;

  // A reload restores both boxes from the persisted state.
  const saved = persisted();
  doc.getElementById("reqFilterSession").value = "";
  doc.getElementById("reqFilterFolder").value = "";
  window.eval("restoreReqFilters(" + JSON.stringify(saved) + ")");
  originFilters.restored = {
    session: doc.getElementById("reqFilterSession").value,
    folder: doc.getElementById("reqFilterFolder").value,
  };

  // The export carries them too.
  fetchUrls.length = 0;
  window.eval('openExportModal("requests")');
  try {
    // Only the URL is the claim; the stub has no blob for the download.
    await window.eval("runExport()");
  } catch {
    /* expected under the stub */
  }
  window.eval("closeExportModal()");
  await wait(100);
  originFilters.exportUrl = since("/admin/api/export")[0] || "";

  // Clear empties both, forgets both, and the next query carries neither.
  fetchUrls.length = 0;
  click(doc.getElementById("reqClearFilters"));
  await wait(700);
  originFilters.cleared = [
    doc.getElementById("reqFilterSession").value,
    doc.getElementById("reqFilterFolder").value,
  ];
  originFilters.clearedListUrl = listCalls()[listCalls().length - 1] || "";
  originFilters.clearedPersisted = persisted();

  // A failed breakdown says so in its own panel and nowhere else.
  window.eval('renderRequestOriginBreakdowns({ error: "boom" })');
  originFilters.errorNote = doc.getElementById("reqFolderBreakdownNote").textContent;
  window.eval("renderRequestOriginBreakdowns(null)");
  originFilters.disabledRows = doc.querySelectorAll("#reqFolderBreakdown tr").length;
}

// ------------------------------------------------- Exit column (7.88.0)
/* The Requests table's Exit column, where Folder was: the exit of the attempt
   the row names, "+N" when the request went out through more, every exit in
   the title, each masked the way the Proxying page masks an address. Driven
   through the real renderRequestsTable() and openRequestDetail(). Every
   address is a documentation address (RFC 5737) or a made-up name, and every
   "credential" is fake. */
const requestExitCell = {};
{
  const base = {
    harness: "claude",
    ts_iso: "2026-10-09T10:00:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "opencode",
    key_label: "OPENCODE_API_KEY",
    requested_model: "claude-opus-4",
    resolved_model: "muse-spark-1.3",
    status: "success",
    tokens_in: 10,
    tokens_out: 20,
    ttft_ms: 300,
    duration_ms: 900,
    project_dir: "C:\\Users\\devuser\\Projects\\demo",
    project_short: "Projects\\demo · #3f9a21",
    origin_provenance: {
      project_dir: {
        source: "prompt",
        signal: "env-block",
        sentence: "read from the prompt's environment block",
      },
    },
  };
  const system = "direct via system proxy 127.0.0.1:7890";
  const secretSystem = "direct via system proxy carol:pw9x@10.0.0.1:8080";
  const cases = {
    chainEntry: { exit: { label: "Tokyo exit", tried: ["Tokyo exit"] } },
    oneEntry: { exit: { label: "203.0.113.7:1080", tried: ["203.0.113.7:1080"] } },
    staticProxy: {
      status: "error",
      exit: { label: "198.51.100.4:3128", tried: ["198.51.100.4:3128"] },
    },
    direct: { exit: { label: "direct", tried: ["direct"] } },
    systemProxy: { exit: { label: system, tried: [system] } },
    none: { exit: { label: null, tried: [] } },
    missingField: {},
    rotated: {
      exit: {
        label: "exit-c.example:1080",
        tried: ["exit-a.example:1080", "exit-b.example:1080", "exit-c.example:1080"],
      },
    },
    masked: {
      exit: {
        label: "socks5h://alice:s3cretpw@203.0.113.9:1080",
        tried: ["bob:hunter2x@198.51.100.2:8080", "socks5h://alice:s3cretpw@203.0.113.9:1080"],
      },
    },
    maskedSystem: { exit: { label: secretSystem, tried: [secretSystem] } },
    noneThenOthers: { exit: { label: null, tried: ["exit-a.example:1080"] } },
    media: {
      endpoint: "/v1/images/generations",
      params: { media: { operation: "image" } },
      exit: { label: null, tried: [] },
    },
    videoJob: {
      endpoint: "/v1/videos",
      params: { media: { operation: "video" } },
      exit: { label: "Tokyo exit", tried: ["Tokyo exit"] },
    },
  };
  const names = Object.keys(cases);
  const rows = names.map((name) => ({ ...base, id: `req-exit-${name}`, ...cases[name] }));
  window.eval(`renderRequestsTable(${JSON.stringify(rows)})`);
  const trs = Array.from(doc.getElementById("reqTableBody").querySelectorAll("tr"));
  requestExitCell.cells = {};
  names.forEach((name, index) => {
    const td = trs[index] ? trs[index].querySelector("td.req-col-exit") : null;
    requestExitCell.cells[name] = td
      ? {
          text: td.textContent,
          title: td.title,
          label: td.querySelector(".req-exit")?.textContent ?? null,
          labelClass: td.querySelector(".req-exit") ? "req-exit" : null,
          more: td.querySelector(".req-exit-more")?.textContent ?? null,
          moreAria: td.querySelector(".req-exit-more")?.getAttribute("aria-label") ?? null,
          html: td.innerHTML,
        }
      : null;
  });
  requestExitCell.folderCells = doc.querySelectorAll("#reqTableBody td.req-col-folder").length;
  requestExitCell.options = Array.from(
    doc.getElementById("reqExitOptions").querySelectorAll("option"),
  ).map((option) => option.value);

  // The request detail keeps its Folder row exactly as before.
  ROUTES["/admin/api/requests/req-exit-chainEntry"] = rows[0];
  await window.eval('openRequestDetail("req-exit-chainEntry")');
  await settle();
  const nodes = Array.from(doc.getElementById("reqDetailMeta").children);
  requestExitCell.detail = nodes
    .map((el, index) =>
      el.tagName === "DT" ? [el.textContent, (nodes[index + 1] || {}).textContent] : null,
    )
    .filter(Boolean);
  window.eval("closeRequestDetail()");
}

/* The Exit filter: the same wiring as Session and Folder (debounce, offset 0,
   every panel, persistence, restore, the export, Clear). */
const exitFilter = {};
{
  const since = (prefix) => fetchUrls.filter((url) => url.startsWith(prefix));
  const listCalls = () => since("/admin/api/requests?");
  const statsCalls = () => since("/admin/api/requests/stats");
  const persisted = () =>
    JSON.parse(window.localStorage.getItem("mcc-dashboard-state") || "{}").reqFilters ||
    {};
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const click = (el) => el.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  const input = doc.getElementById("reqFilterExit");
  exitFilter.label = input ? input.closest("label")?.textContent.trim() : null;

  click(doc.getElementById("reqClearFilters"));
  await wait(700);
  exitFilter.unfilteredListUrl = listCalls()[listCalls().length - 1] || "";
  click(doc.getElementById("reqNextPage"));
  await wait(250);
  exitFilter.pagedUrl = listCalls()[listCalls().length - 1] || "";
  fetchUrls.length = 0;
  for (const text of ["to", "tok", "Tokyo exit"]) {
    input.value = text;
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    await wait(60);
  }
  exitFilter.loadsWhileTyping = statsCalls().length;
  await wait(700);
  exitFilter.loadsAfterPause = statsCalls().length;
  exitFilter.urls = {
    list: listCalls()[listCalls().length - 1] || "",
    stats: statsCalls()[statsCalls().length - 1] || "",
    origin: since("/admin/api/requests/origin?")[0] || "",
    cost: since("/admin/api/requests/cost")[0] || "",
    ttft: since("/admin/api/requests/ttft")[0] || "",
  };
  exitFilter.persisted = persisted().exit || null;

  const saved = persisted();
  input.value = "";
  window.eval("restoreReqFilters(" + JSON.stringify(saved) + ")");
  exitFilter.restored = input.value;

  fetchUrls.length = 0;
  window.eval('openExportModal("requests")');
  try {
    // Only the URL is the claim; the stub has no blob for the download.
    await window.eval("runExport()");
  } catch {
    /* expected under the stub */
  }
  window.eval("closeExportModal()");
  await wait(100);
  exitFilter.exportUrl = since("/admin/api/export")[0] || "";

  fetchUrls.length = 0;
  click(doc.getElementById("reqClearFilters"));
  await wait(700);
  exitFilter.cleared = input.value;
  exitFilter.clearedListUrl = listCalls()[listCalls().length - 1] || "";
  exitFilter.clearedPersisted = persisted();
}

// ------------------------------------------- Key filter by name (7.78.1)
/* The Key box offered every key by its mask even when the key had a name. The
   choice list now goes through the one name-or-mask rule; what leaves the page
   must still be the mask, because that is all a stored row carries. */
const keyFilter = {};
{
  const A = "nvap…1111"; // named "Work laptop"
  const B = "nvap…2222"; // never named
  const C = "nvap…3333"; // named "Team old", renamed "Team shared"
  const D = "nvap…4444"; // named "Team shared"
  const choices = (labels, names) => {
    window.eval(`adoptKeyNames(${JSON.stringify(names)})`);
    return window.eval(`keyFilterChoices(${JSON.stringify(labels)})`);
  };
  keyFilter.unit = {
    plain: choices([A, B, C], { [A]: "Work laptop", [C]: "Team old" }),
    sharedName: choices([A, B, C, D], { [A]: "Work laptop", [C]: "Team shared", [D]: "Team shared" }),
    nameIsAMask: choices([A, B], { [A]: B }),
    nameIsItsOwnMask: choices([A], { [A]: A }),
    nameLooksDisambiguated: choices([A, C, D], {
      [A]: `Team shared (${C})`,
      [C]: "Team shared",
      [D]: "Team shared",
    }),
    noNames: choices([A, B, "unknown"], {}),
    duplicatesAndBlanks: choices([A, A, "", null, B], {}),
  };
  window.eval("adoptKeyNames({})");

  /* The real control, through the page's own load path. */
  const since = (prefix) => fetchUrls.filter((url) => url.startsWith(prefix));
  const listCalls = () => since("/admin/api/requests?");
  const keyOf = (url) => (url ? new URLSearchParams(url.split("?")[1]).get("key") : null);
  const persisted = () =>
    JSON.parse(window.localStorage.getItem("mcc-dashboard-state") || "{}").reqFilters || {};
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const click = (el) => el.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  const box = doc.getElementById("reqFilterKey");
  const options = () =>
    Array.from(doc.getElementById("reqKeyOptions").querySelectorAll("option")).map((option) => [
      option.value,
      option.getAttribute("label"),
    ]);
  const pick = async (text) => {
    fetchUrls.length = 0;
    box.value = text;
    box.dispatchEvent(new window.Event("input", { bubbles: true }));
    await wait(700);
    return {
      box: box.value,
      title: box.getAttribute("title"),
      key: keyOf(listCalls()[listCalls().length - 1]),
      persisted: persisted().key || null,
    };
  };
  const saved = {
    stats: ROUTES["/admin/api/requests/stats"],
    list: ROUTES["/admin/api/requests"],
  };
  const withNames = (names) => {
    ROUTES["/admin/api/requests/stats"] = {
      ...saved.stats,
      by_key: [A, B, C, D].map((key, index) => ({ key, requests: 9 - index, errors: 0 })),
      key_names: names,
    };
    ROUTES["/admin/api/requests"] = { ...saved.list, key_names: names };
  };
  const named = { [A]: "Work laptop", [C]: "Team old", [D]: "Team shared" };
  withNames(named);
  click(doc.getElementById("reqClearFilters"));
  await wait(700);
  keyFilter.options = options();
  keyFilter.unfilteredKey = keyOf(listCalls()[listCalls().length - 1]);
  // Each choice, picked as the list picks it: the value lands in the box.
  keyFilter.picked = {
    named: await pick("Work laptop"),
    unnamed: await pick(B),
    renamedBefore: await pick("Team old"),
  };
  // Renamed while it is the active filter: the next full load hands the page
  // the new name. The box follows it; the query never moves off the mask.
  withNames({ ...named, [C]: "Team shared" });
  fetchUrls.length = 0;
  window.eval("applyReqFilters()");
  await wait(700);
  keyFilter.renamedWhileActive = {
    box: box.value,
    title: box.getAttribute("title"),
    key: keyOf(listCalls()[listCalls().length - 1]),
    options: options(),
  };
  keyFilter.picked.renamedAfter = await pick(`Team shared (${C})`);
  keyFilter.picked.sharedOther = await pick(`Team shared (${D})`);
  // A mask typed in full still works, and reads as the name once loaded.
  keyFilter.typedMask = await pick(A);
  box.blur();
  window.eval("applyReqFilters()");
  await wait(700);
  keyFilter.typedMaskAfterLoad = { box: box.value, title: box.getAttribute("title") };
  // A half-typed name is sent as typed, exactly as any unknown text was.
  keyFilter.halfTyped = await pick("Work");
  // A saved view holds the mask; restoring it shows the name after a load.
  window.eval(`restoreReqFilters(${JSON.stringify({ key: A })})`);
  keyFilter.restoredRaw = box.value;
  fetchUrls.length = 0;
  window.eval("applyReqFilters()");
  await wait(700);
  keyFilter.restored = {
    box: box.value,
    key: keyOf(listCalls()[listCalls().length - 1]),
  };
  // The export carries the mask too.
  fetchUrls.length = 0;
  window.eval('openExportModal("requests")');
  try {
    await window.eval("runExport()");
  } catch {
    /* expected under the stub */
  }
  window.eval("closeExportModal()");
  await wait(100);
  keyFilter.exportKey = keyOf(since("/admin/api/export")[0]);
  // Clear empties the box and the query.
  fetchUrls.length = 0;
  click(doc.getElementById("reqClearFilters"));
  await wait(700);
  keyFilter.cleared = {
    box: box.value,
    title: box.getAttribute("title"),
    key: keyOf(listCalls()[listCalls().length - 1]),
    persisted: persisted().key || null,
  };
  ROUTES["/admin/api/requests/stats"] = saved.stats;
  ROUTES["/admin/api/requests"] = saved.list;
  window.eval("adoptKeyNames({})");
}

// ------------------------------------------- Pickers by model kind (7.78.2)
/* Every model picker offers only its own kind: chat routes chat models, a
   media rail its own. A model nobody has stated a kind for stays inline on a
   chat route and under "Kind not known" on a media rail, and a saved value of
   another kind heads its own picker, marked -- never dropped. Driven through
   the page's own buildFieldControl, so the real ModelCombobox renders. The
   page's `state` is not reachable from here (indirect eval), so the options
   are set and reset through setModelOptions / setModelKinds. */
const modelKinds = {};
{
  window.eval(
    `setModelOptions(${JSON.stringify([
      "p/chat-a",
      "p/chat-b",
      "p/draw",
      "p/chat-and-draw",
      "p/speak",
      "p/hear",
      "p/film",
      "p/quiet",
    ])})`,
  );
  window.eval(
    `setModelKinds(${JSON.stringify({
      "p/chat-a": ["chat"],
      "p/chat-b": ["chat", "asr"],
      "p/draw": ["image"],
      "p/chat-and-draw": ["chat", "image"],
      "p/speak": ["tts"],
      "p/hear": ["asr"],
      "p/film": ["video"],
    })}, ${JSON.stringify({
      chat: "Chat",
      image: "Image",
      tts: "Speech",
      asr: "Transcription",
      video: "Video",
    })})`,
  );
  const optionsOf = (listbox) =>
    Array.from(listbox.querySelectorAll('[role="option"]')).map((option) => option.dataset.value);
  const picker = (key, type, value) => {
    const field = {
      key,
      type,
      label: key,
      value: value || "",
      default: "",
      secret: false,
      configured: false,
      locked: false,
    };
    // Never attached to the document: a detached control cannot be collected
    // as an edited setting by changedValues().
    const built = window.eval(`buildFieldControl(${JSON.stringify(field)})`);
    const input = built.input;
    input.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
    const listbox = built.control.querySelector('[role="listbox"]');
    const groups = Array.from(listbox.children).map((child) =>
      child.getAttribute("role") === "group"
        ? { label: child.getAttribute("aria-label"), options: optionsOf(child) }
        : { label: null, options: [child.dataset.value] },
    );
    const badges = Array.from(listbox.querySelectorAll(".model-combobox-kind")).map(
      (badge) => badge.textContent,
    );
    const ids = Array.from(listbox.querySelectorAll('[role="option"]')).map(
      (option) => option.id,
    );
    input.value = "dra";
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    const filtered = optionsOf(listbox);
    input.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
    return { groups, badges, uniqueIds: new Set(ids).size === ids.length, filtered };
  };
  const tierKey = (harness) =>
    window.eval(`harnessTierKey(${JSON.stringify(harness)}, "best", "MODEL")`);
  modelKinds.pickerKind = {
    opus: window.eval('modelPickerKind("MODEL_OPUS")'),
    vision: window.eval('modelPickerKind("MODEL_VISION_FALLBACKS__chain_2")'),
    image: window.eval('modelPickerKind("MODEL_IMAGE")'),
    imageChainRow: window.eval('modelPickerKind("MODEL_IMAGE_FALLBACKS__chain_7")'),
    tts: window.eval('modelPickerKind("MODEL_TTS")'),
    asrChain: window.eval('modelPickerKind("MODEL_ASR_FALLBACKS")'),
    video: window.eval('modelPickerKind("MODEL_VIDEO")'),
    agentTier: window.eval(`modelPickerKind(${JSON.stringify(tierKey("codex"))})`),
  };
  modelKinds.chat = picker("MODEL_OPUS", "model", "p/chat-a");
  modelKinds.chatOptional = picker("MODEL_MYTHOS", "optional_model", "");
  modelKinds.image = picker("MODEL_IMAGE", "model", "p/draw");
  modelKinds.imageHoldingChat = picker("MODEL_IMAGE_FALLBACKS__chain_1", "model", "p/chat-a");
  modelKinds.chatHoldingFilm = picker("MODEL_HAIKU", "model", "p/film");
  modelKinds.transcription = picker("MODEL_ASR", "model", "");
  modelKinds.agentTier = picker(tierKey("codex"), "optional_model", "p/speak");

  // Back to what the page's own load path gives it.
  window.eval("setModelOptions([])");
  window.eval("setModelKinds({}, {})");
}

// ------------------------------------------------------- in flight (7.45.0)
/* The panel through every state it can be in: empty, five rows, the
   two-snapshot labels, stuck, a row finishing, 120 rows paged, the live
   detail and its keyboard path, off, collapsed -- and the Requests table
   untouched throughout. Polls are driven by the panel's own Refresh button
   with the interval Off, so no timer decides what a capture sees. */
const inflight = {};
{
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
  const click = (el) => el.dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  const $ = (id) => doc.getElementById(id);
  const poll = async () => {
    click($("reqInflightRefresh"));
    await wait(80);
  };
  const rowsShown = () =>
    Array.from($("reqInflightRows").querySelectorAll("tr.inflight-row"));
  const chips = () =>
    Object.fromEntries(
      rowsShown().map((tr) => [
        tr.dataset.inflightId,
        tr.querySelector(".inflight-chip").textContent,
      ]),
    );
  const row = (n, extra = {}) => ({
    id: `req_${String(n).padStart(4, "0")}`,
    started_at: 1790000000 + n,
    started_at_mono: 1000 + n,
    elapsed_ms: (4000 - n) * 1000,
    endpoint: "/v1/messages",
    protocol: "anthropic",
    stream: true,
    harness: "claude",
    requested_model: "claude-sonnet-4-5",
    tier: "sonnet",
    tier_source: "model",
    attempt_index: 0,
    provider: "opencode",
    model_ref: "opencode/qwen3-coder",
    phase: "awaiting_content",
    phase_since: 1000 + n,
    phase_elapsed_ms: 12000,
    describe_hops: 0,
    observed: true,
    ttft_ms: 17.2,
    first_content_ms: null,
    output_chars: 0,
    thinking_chars: 0,
    chunks_to_client: 1,
    last_chunk_age_s: 11.9,
    waited_s: 0,
    attempt_tries: 0,
    last_try_status: null,
    last_try_error_kind: null,
    key_label: "sk-8\u2026Kofx",
    proxy_label: null,
    tools_count: 12,
    input_chars: 48000,
    image_count: 0,
    session_id: "0f3c2a1b-6d5e-4f70-9a8b-1c2d3e4f5a6b",
    session_short: "0f3c2a1b",
    agent_id: null,
    parent_session_id: null,
    project_dir: "C:\\Users\\devuser\\Projects\\demo",
    project_short: "Projects\\demo \u00b7 #76b11b",
    project_dir_pending: false,
    origin_source: "header",
    ...extra,
  });
  const requestsBody = () => $("reqTableBody").innerHTML;
  const requestsHeaders = () =>
    Array.from(doc.querySelectorAll(".requests-table thead th")).map((th) => th.textContent);

  doc.querySelector('.nav-link[data-view="requests"]').click();
  await wait(300);
  inflight.defaultInterval = $("reqInflightInterval").value;
  inflight.intervalOptions = Array.from($("reqInflightInterval").options).map((o) => o.value);
  $("reqInflightInterval").value = "0";
  $("reqInflightInterval").dispatchEvent(new window.Event("change", { bubbles: true }));
  await wait(80);
  inflight.persistedInterval = JSON.parse(
    window.localStorage.getItem("mcc-dashboard-state") || "{}",
  ).inflightInterval;
  const tableBefore = requestsBody();
  inflight.requestsHeadersBefore = requestsHeaders();

  // Empty.
  INFLIGHT.rows = [];
  await poll();
  inflight.empty = {
    emptyHidden: $("reqInflightEmpty").hidden,
    emptyText: $("reqInflightEmpty").textContent.replace(/\s+/g, " ").trim(),
    tableHidden: $("reqInflightTableWrap").hidden,
    status: $("reqInflightStatus").textContent,
    badgeHidden: $("navInflightBadge").hidden,
    navLabel: doc.querySelector('.nav-link[data-view="requests"]').textContent,
  };

  // Five, served newest first to prove the panel orders by age itself.
  const five = [
    row(1, {
      phase: "attempt",
      phase_elapsed_ms: 301000,
      attempt_index: 1,
      attempt_tries: 2,
      last_try_status: 429,
      last_try_error_kind: "rate_limit",
      waited_s: 2,
      first_content_ms: null,
      ttft_ms: null,
    }),
    row(2, {
      phase: "attempt",
      phase_elapsed_ms: 299000,
      waited_s: 0,
      proxy_label: "proxy-3\u2026a1",
      ttft_ms: null,
    }),
    row(3, {
      phase: "streaming",
      output_chars: 1234,
      thinking_chars: 56,
      first_content_ms: 900,
    }),
    row(4, {
      phase: "routing",
      attempt_index: null,
      provider: null,
      model_ref: null,
      project_dir: null,
      project_short: null,
      project_dir_pending: true,
      agent_id: "agent-7",
    }),
    row(5, {
      elapsed_ms: 5000,
      // Streaming for 400 s with a chunk 2 s ago: still delivering, not stuck.
      phase_elapsed_ms: 400000,
      last_chunk_age_s: 2,
      phase: "streaming",
      observed: false,
      output_chars: null,
      thinking_chars: null,
      session_id: null,
      session_short: null,
      project_dir: null,
      project_short: null,
    }),
  ];
  INFLIGHT.rows = [...five].reverse();
  const statusMutations = [];
  new window.MutationObserver((records) => statusMutations.push(records.length)).observe(
    $("reqInflightStatus"),
    { childList: true, characterData: true, subtree: true },
  );
  await poll();
  inflight.five = {
    order: rowsShown().map((tr) => tr.dataset.inflightId),
    status: $("reqInflightStatus").textContent,
    oldest: $("reqInflightOldest").textContent,
    emptyHidden: $("reqInflightEmpty").hidden,
    headers: Array.from(doc.querySelectorAll(".inflight-table thead th")).map(
      (th) => th.textContent,
    ),
    firstSnapshotChips: chips(),
    cells: rowsShown().map((tr) => Array.from(tr.children).map((td) => td.textContent)),
    stuck: rowsShown().map((tr) => tr.classList.contains("inflight-stuck")),
    stuckBadgeVisible: rowsShown().map(
      (tr) => !tr.querySelector(".inflight-stuck-badge")?.hidden,
    ),
    stuckTitle: doc.querySelector(".inflight-stuck-badge")?.title || "",
    badge: $("navInflightBadge").textContent,
    badgeHidden: $("navInflightBadge").hidden,
    navLabel: doc.querySelector('.nav-link[data-view="requests"]').textContent,
  };
  // Timers tick between refreshes while the panel polls, and stop with it.
  //
  // Driven by a manual clock, not by real time: the page's one-second ticker
  // is captured as it is armed and run explicitly after the clock is moved on.
  // Waiting 1150 ms of wall time for a 1000 ms interval failed whenever a
  // loaded CI runner fired the interval late, and a longer sleep would only
  // make that rarer. The page reads its clock through performance.now(), so
  // that is what is advanced; every other timer keeps the real one.
  const realSetInterval = window.setInterval.bind(window);
  const realClearInterval = window.clearInterval.bind(window);
  const liveIntervals = new Map();
  window.setInterval = (fn, ms, ...args) => {
    const id = realSetInterval(fn, ms, ...args);
    liveIntervals.set(id, { fn, ms });
    return id;
  };
  window.clearInterval = (id) => {
    liveIntervals.delete(id);
    return realClearInterval(id);
  };
  const realNow = window.performance.now.bind(window.performance);
  let clockOffset = 0;
  window.performance.now = () => realNow() + clockOffset;
  const secondTickers = () => [...liveIntervals.values()].filter((t) => t.ms === 1000);
  const advance = (ms) => {
    clockOffset += ms;
    secondTickers().forEach((t) => t.fn());
  };
  const setInterval_ = async (value) => {
    $("reqInflightInterval").value = value;
    $("reqInflightInterval").dispatchEvent(new window.Event("change", { bubbles: true }));
    await wait(80);
  };
  try {
    await setInterval_("30000");
    inflight.five.tickersWhenOn = secondTickers().length;
    const ageBefore = rowsShown()[4].querySelector(".inflight-age").textContent;
    advance(1100);
    inflight.five.ageBefore = ageBefore;
    inflight.five.ageAfter = rowsShown()[4].querySelector(".inflight-age").textContent;
    await setInterval_("0");
    inflight.five.tickersWhenOff = secondTickers().length;
    const frozen = rowsShown()[4].querySelector(".inflight-age").textContent;
    advance(1100);
    inflight.five.ageFrozenWhenOff =
      frozen === rowsShown()[4].querySelector(".inflight-age").textContent;
  } finally {
    window.setInterval = realSetInterval;
    window.clearInterval = realClearInterval;
    // The shifted clock stays: it only ever moved forward, and putting it back
    // would make the next reading appear to have happened in the past.
  }

  // Second snapshot: row 1 slept (waited_s 2 -> 6.5), row 2 did not.
  const mutationsBefore = statusMutations.length;
  INFLIGHT.rows = INFLIGHT.rows.map((r) =>
    r.id === "req_0001" ? { ...r, waited_s: 6.5 } : r,
  );
  await poll();
  inflight.five.secondSnapshotChips = chips();
  inflight.five.backingOffTitle = rowsShown()[0].querySelector(".inflight-chip").title;
  inflight.five.statusMutationsOnSameCount = statusMutations.length - mutationsBefore;
  inflight.liveRegions = {
    inPanel: $("reqInflightPanel").querySelectorAll('[role="status"], [aria-live]').length,
    inRows: $("reqInflightRows").querySelectorAll('[role="status"], [aria-live]').length,
    statusRole: $("reqInflightStatus").getAttribute("role"),
    statusLive: $("reqInflightStatus").getAttribute("aria-live"),
    caption: doc.querySelector(".inflight-table caption")?.textContent.trim() || "",
  };

  // Live detail: open from the Live button, see it follow the next refresh.
  const liveButton = rowsShown()[1].querySelector("button[data-inflight-id]");
  liveButton.focus();
  click(liveButton);
  await wait(50);
  const modalText = () => $("reqInflightModal").textContent.replace(/\s+/g, " ").trim();
  inflight.detail = {
    open: !$("reqInflightModal").hidden,
    title: $("reqInflightDetailTitle").textContent,
    focusOnClose: doc.activeElement === $("reqInflightDetailClose"),
    text: modalText(),
    attempts: Array.from($("reqInflightDetailAttempts").children).map((li) => li.textContent),
  };
  INFLIGHT.rows = INFLIGHT.rows.map((r) =>
    r.id === "req_0002"
      ? { ...r, phase: "awaiting_content", phase_since: 3999, phase_elapsed_ms: 400 }
      : r,
  );
  await poll();
  inflight.detail.afterRefresh = modalText();
  doc.dispatchEvent(new window.KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
  await wait(30);
  inflight.detail.closedByEscape = $("reqInflightModal").hidden;
  inflight.detail.focusReturned =
    doc.activeElement && doc.activeElement.dataset
      ? doc.activeElement.dataset.inflightId || ""
      : "";
  // A click anywhere on the row opens it too.
  click(rowsShown()[2].children[2]);
  await wait(30);
  inflight.detail.rowClickOpens = $("reqInflightDetailTitle").textContent;

  // Finishing: row 3 leaves. It stays one refresh as Finished, then goes; the
  // open detail says so and offers the finished record.
  INFLIGHT.rows = INFLIGHT.rows.filter((r) => r.id !== "req_0003");
  await poll();
  inflight.finishing = {
    ids: rowsShown().map((tr) => tr.dataset.inflightId),
    finishingIds: rowsShown()
      .filter((tr) => tr.classList.contains("inflight-finishing"))
      .map((tr) => tr.dataset.inflightId),
    chip: chips().req_0003,
    status: $("reqInflightStatus").textContent,
    detailState: $("reqInflightDetailState").textContent,
    openFinishedVisible: !$("reqInflightDetailOpenFinished").hidden,
  };
  await poll();
  inflight.finishing.idsAfterOneMoreTick = rowsShown().map((tr) => tr.dataset.inflightId);
  click($("reqInflightDetailClose"));
  await wait(30);

  // Every row leaves: the finishing rows keep the table one tick, then empty.
  INFLIGHT.rows = [];
  await poll();
  inflight.drain = {
    finishingRows: rowsShown().length,
    emptyHidden: $("reqInflightEmpty").hidden,
  };
  await poll();
  inflight.drain.rowsAfter = rowsShown().length;
  inflight.drain.emptyHiddenAfter = $("reqInflightEmpty").hidden;
  inflight.drain.badgeHidden = $("navInflightBadge").hidden;

  // 120: fifty at a time, oldest first, the rest counted.
  INFLIGHT.rows = Array.from({ length: 120 }, (_, i) => row(i + 1));
  INFLIGHT.rows[0] = { ...INFLIGHT.rows[0], phase_elapsed_ms: 420000 };
  // Streaming, but nothing for 310 s: the client's idle deadline has passed.
  INFLIGHT.rows[1] = {
    ...INFLIGHT.rows[1],
    phase: "streaming",
    phase_elapsed_ms: 320000,
    last_chunk_age_s: 310,
  };
  inflightUrls.length = 0;
  await poll();
  const pageState = () => ({
    rows: rowsShown().length,
    first: rowsShown()[0]?.dataset.inflightId,
    last: rowsShown()[rowsShown().length - 1]?.dataset.inflightId,
    info: $("reqInflightPageInfo").textContent,
    note: $("reqInflightNote").textContent,
    pagerHidden: $("reqInflightPager").hidden,
    prevDisabled: $("reqInflightPrev").disabled,
    nextDisabled: $("reqInflightNext").disabled,
    url: inflightUrls[inflightUrls.length - 1] || "",
  });
  inflight.many = { page1: pageState() };
  inflight.many.status = $("reqInflightStatus").textContent;
  inflight.many.stuckOnPage1 = rowsShown()
    .filter((tr) => tr.classList.contains("inflight-stuck"))
    .map((tr) => [tr.dataset.inflightId, tr.querySelector(".inflight-stuck-badge").title]);
  click($("reqInflightNext"));
  await wait(80);
  inflight.many.page2 = pageState();
  click($("reqInflightNext"));
  await wait(80);
  inflight.many.page3 = pageState();
  click($("reqInflightPrev"));
  await wait(80);
  click($("reqInflightPrev"));
  await wait(80);
  inflight.many.backToPage1 = pageState();

  // Collapsed: one line, one row asked for.
  inflightUrls.length = 0;
  click($("reqInflightToggle"));
  await wait(80);
  inflight.collapsed = {
    bodyHidden: $("reqInflightBody").hidden,
    expanded: $("reqInflightToggle").getAttribute("aria-expanded"),
    url: inflightUrls[inflightUrls.length - 1] || "",
    status: $("reqInflightStatus").textContent,
    oldest: $("reqInflightOldest").textContent,
    persisted: JSON.parse(window.localStorage.getItem("mcc-dashboard-state") || "{}")
      .inflightCollapsed,
  };
  click($("reqInflightToggle"));
  await wait(80);
  inflight.collapsed.reopenedUrl = inflightUrls[inflightUrls.length - 1] || "";

  // Off.
  INFLIGHT.enabled = false;
  await poll();
  inflight.off = {
    status: $("reqInflightStatus").textContent,
    note: $("reqInflightNote").textContent,
    tableHidden: $("reqInflightTableWrap").hidden,
    emptyHidden: $("reqInflightEmpty").hidden,
    badgeHidden: $("navInflightBadge").hidden,
  };

  // Another page: the badge still counts, with one row asked for.
  INFLIGHT.enabled = true;
  INFLIGHT.rows = five;
  doc.querySelector('.nav-link[data-view="limits"]').click();
  await wait(150);
  inflightUrls.length = 0;
  await window.eval("pollInflight()");
  await wait(50);
  inflight.otherPage = {
    url: inflightUrls[inflightUrls.length - 1] || "",
    badge: $("navInflightBadge").textContent,
    badgeTitle: $("navInflightBadge").title,
  };
  doc.querySelector('.nav-link[data-view="requests"]').click();
  await wait(300);

  // The request log's table and headers were never touched.
  inflight.requestsTableUnchanged = requestsBody() === tableBefore;
  inflight.requestsHeadersAfter = requestsHeaders();

  // Leave the page as found: nothing in flight, badge empty, timers stopped.
  INFLIGHT.rows = [];
  await poll();
  await poll();
  await setInterval_("0");
}

/* ------------------------------------------------ rail credential hints (7.49.0)
   One OAuth provider with no credential, one provider with every key benched,
   one whose bench has already run out, and the p1 rows every other section
   uses, which stay healthy. Delivered the way the server delivers it: on the
   config payload, picked up by a reload of the page's status. */
const credHints = {};
{
  // The page's own status reload. Everything load() does after the config
  // payload is drawn (Claude settings, harnesses...) reads routes this harness
  // answers once with a shape only the first load expects; what it throws
  // there is recorded rather than allowed to end the run.
  credHints.reloadErrors = [];
  const reloadStatus = async () => {
    try {
      await window.eval("load()");
    } catch (error) {
      credHints.reloadErrors.push(String(error && error.message));
    }
  };
  const configRoute = ROUTES["/admin/api/config"];
  const fieldByKey = (key) => FIELDS.find((field) => field.key === key);
  const saved = {
    fable: fieldByKey("MODEL_FABLE").value,
    mythosChain: fieldByKey("MODEL_MYTHOS_FALLBACKS").value,
    routeStatus: configRoute.route_status,
  };
  const nowSeconds = Date.now() / 1000;
  const benchedUntil = nowSeconds + 3600;
  const changedAt = nowSeconds - 600;
  fieldByKey("MODEL_FABLE").value = "chatgpt_oauth/gpt-5.6-sol";
  fieldByKey("MODEL_MYTHOS_FALLBACKS").value = "p1/y1,nvidia_nim/m-benched,zai/m-expired";
  configRoute.route_status = {
    providers: {
      chatgpt_oauth: {
        state: "no_credentials",
        action: "sign_in",
        display_name: "ChatGPT OAuth (experimental)",
      },
      nvidia_nim: {
        state: "all_benched",
        until: benchedUntil,
        keys: 2,
        display_name: "NVIDIA NIM",
      },
      zai: { state: "all_benched", until: nowSeconds - 60, keys: 1, display_name: "Z.ai" },
      cerebras: { state: "no_credentials", action: "add_key", display_name: "Cerebras" },
    },
    config_changed_at: changedAt,
  };
  const fetchesBefore = fetchCalls.length;
  await reloadStatus();
  await settle();
  credHints.reloadFetches = Array.from(new Set(fetchCalls.slice(fetchesBefore))).sort();

  const freshNav = (view) =>
    Array.from(doc.querySelectorAll(".nav-link")).find((link) => link.dataset.view === view);
  freshNav("model_config").click();
  await settle();

  const container = doc.getElementById("modelConfigSections");
  const hintRows = () =>
    Array.from(container.querySelectorAll(".route-cred-hint")).map((hint) => {
      const node = hint.parentElement;
      const input = node.querySelector("input");
      return {
        ref: input ? input.value : "",
        provider: hint.dataset.provider,
        text: (hint.querySelector(".route-cred-hint-text")?.textContent || "").trim(),
        link: (hint.querySelector(".route-cred-hint-link")?.textContent || "").trim(),
        lastChild: node.lastElementChild === hint,
        title: hint.title,
      };
    });
  credHints.rows = hintRows();
  credHints.expectedClock = new Date(benchedUntil * 1000).toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
  });
  credHints.healthyRowsWithHint = Array.from(container.querySelectorAll("[data-route-id]"))
    .filter((node) => (node.querySelector("input")?.value || "").startsWith("p1/"))
    .filter((node) => node.querySelector(".route-cred-hint")).length;
  credHints.markedNodes = container.querySelectorAll(".has-cred-problem").length;

  // Typing a different ref re-evaluates the row at once, before any Save.
  const fableInput = doc.querySelector(CONTROL_SELECTOR("MODEL_FABLE"));
  fableInput.value = "cerebras/m-nokey";
  fableInput.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();
  credHints.afterEditToKeyless = hintRows().map((row) => `${row.provider}: ${row.text}`);
  fableInput.value = "p1/f0";
  fableInput.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();
  credHints.afterEditToHealthy = hintRows().map((row) => row.provider);

  // The link opens the Providers page.
  const link = container.querySelector(".route-cred-hint-link");
  link.dispatchEvent(new window.MouseEvent("click", { bubbles: true, cancelable: true }));
  await settle();
  credHints.viewAfterLink = doc.querySelector(".nav-link[aria-current='page']")?.dataset.view;

  // Analytics: every aggregating widget names its window; the route widgets
  // also name when the settings were last saved.
  freshNav("requests").click();
  await settle();
  await settle();
  const captions = () =>
    Array.from(doc.querySelectorAll("#view-requests .analytics-window")).map((caption) => {
      const panel = caption.closest(".analytics-panel, .requests-chart");
      const heading = panel ? panel.querySelector("h4") : null;
      return [(heading?.textContent || "").trim(), caption.textContent.trim()];
    });
  credHints.captionsAllTime = captions();
  const windowSelect = doc.getElementById("reqFilterWindow");
  windowSelect.value = "86400";
  windowSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();
  await settle();
  credHints.captions24h = captions();
  credHints.lifetimeCaptions = doc.querySelectorAll(
    ".requests-lifetime .analytics-window, #reqInflightPanel .analytics-window",
  ).length;
  windowSelect.value = "";
  windowSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
  await settle();

  // Hot refresh: the bench lifts and a sign-in lands; the next status reload
  // clears both hints without anything else changing.
  fieldByKey("MODEL_FABLE").value = "chatgpt_oauth/gpt-5.6-sol";
  configRoute.route_status = { providers: {}, config_changed_at: changedAt };
  await reloadStatus();
  await settle();
  freshNav("model_config").click();
  await settle();
  credHints.afterHealthyReload = hintRows().length;

  fieldByKey("MODEL_FABLE").value = saved.fable;
  fieldByKey("MODEL_MYTHOS_FALLBACKS").value = saved.mythosChain;
  if (saved.routeStatus === undefined) delete configRoute.route_status;
  else configRoute.route_status = saved.routeStatus;
  await reloadStatus();
  await settle();
}

/* ------------------------------------------------------ media dashboard
   7.67.0: the Models page's "Media models" section and the Analytics page's
   Media card. jsdom has no box model, so the 420 px claim is read as the class
   contract it rests on: every media table sits in a `.table-scroll`, whose
   rule (asserted from admin.css) scrolls it inside its card. */
const mediaDashboard = {};
{
  const flat = (el) => (el ? (el.textContent || "").replace(/\s+/g, " ").trim() : "");
  const tableRows = (table) =>
    table
      ? Array.from(table.querySelectorAll("tbody tr")).map((tr) =>
          Array.from(tr.children).map((td) => flat(td)),
        )
      : [];
  const headers = (table) =>
    table ? Array.from(table.querySelectorAll("thead th")).map((th) => flat(th)) : [];
  const chipsIn = (cell) =>
    Array.from(cell.querySelectorAll(".media-chip")).map((chip) => ({
      text: flat(chip),
      className: chip.className,
      title: chip.title || "",
    }));

  // --- the Models page, as the first open of the view rendered it
  const modelsTable = doc.querySelector("#mediaModelsTable table");
  const providersTable = doc.querySelector("#mediaProvidersTable table");
  mediaDashboard.modelsHeaders = headers(modelsTable);
  mediaDashboard.modelRefs = modelsTable
    ? Array.from(modelsTable.querySelectorAll(".media-ref")).map((el) => el.textContent)
    : [];
  mediaDashboard.modelChips = modelsTable
    ? Array.from(modelsTable.querySelectorAll("tbody tr")).map((tr) =>
        Array.from(tr.children)
          .slice(1)
          .map((td) => chipsIn(td)),
      )
    : [];
  mediaDashboard.providersHeaders = headers(providersTable);
  mediaDashboard.providerRows = tableRows(providersTable);
  mediaDashboard.modelsScrollClass = modelsTable ? modelsTable.parentElement.className : "";
  mediaDashboard.providersScrollClass = providersTable
    ? providersTable.parentElement.className
    : "";
  mediaDashboard.statusHidden = doc.getElementById("mediaModelsStatus").hidden;
  // The media rows never join the chat tree above them.
  mediaDashboard.treeHasMediaRef = flat(doc.getElementById("modelsTree")).includes(
    "together/flux-schnell",
  );

  // --- an empty install: no rail has a model
  const savedModels = ROUTES["/admin/api/media/models"];
  ROUTES["/admin/api/media/models"] = { ...savedModels, models: [], providers: [] };
  await window.eval("loadMediaModels(true)");
  await new Promise((resolve) => setTimeout(resolve, 50));
  mediaDashboard.emptyModelsText = flat(doc.getElementById("mediaModelsTable"));
  mediaDashboard.emptyProvidersText = flat(doc.getElementById("mediaProvidersTable"));
  ROUTES["/admin/api/media/models"] = savedModels;
  await window.eval("loadMediaModels(true)");
  await new Promise((resolve) => setTimeout(resolve, 50));
  // 7.98.0: the fixture above carries no request_schema, so no row grew a
  // request-fields row -- the payload from before 7.98.0 renders as it did.
  mediaDashboard.fieldsRowsWithoutSchema = doc.querySelectorAll(
    "#mediaModelsTable .media-request-fields-row",
  ).length;

  // --- 7.98.0: a row's request fields, the editor and Forget
  const xmcc = (state, source, extra = {}) => ({ state, source, since: null, ...extra });
  const AGNES = "custom_agnes/agnes-video-2.5";
  ROUTES["/admin/api/media/models"] = {
    ...savedModels,
    models: [
      {
        ...savedModels.models[0],
        model_ref: AGNES,
        provider_id: "custom_agnes",
        provider_name: "Agnes",
        model_id: "agnes-video-2.5",
        custom: true,
        request_schema: {
          video_create: {
            type: "object",
            required: ["prompt", "mode"],
            properties: {
              model: { type: "string", const: AGNES, "x-mcc": xmcc("stated", "rail") },
              prompt: { type: "string", "x-mcc": xmcc("required (stated)", "door") },
              seconds: { type: "string", "x-mcc": xmcc("forwarded, not known", "door") },
              size: { type: "string", "x-mcc": xmcc("forwarded, not known", "door") },
              quality: {
                enum: ["std", "pro"],
                "x-mcc": xmcc("stated", "operator", {
                  since: "2026-10-18",
                  values: ["std", "pro"],
                }),
              },
              speed: { type: "number", "x-mcc": xmcc("not forwarded by MCC", "mcc_adapter") },
              mode: {
                "x-mcc": xmcc("required (learned)", "learned", {
                  since: "2026-10-12",
                  evidence: "mode is required (request id: 2026)",
                  fact_kind: "media_param_required",
                  detail: "video_create:mode",
                }),
              },
            },
            additionalProperties: { "x-mcc": xmcc("forwarded, not known", "door") },
            "x-mcc": { model: AGNES, operation: "video_create", encoding: null },
          },
        },
      },
      { ...savedModels.models[1], request_schema: {} },
    ],
  };
  ROUTES["/admin/api/model-admin/learned/forget"] = { forgotten: 1 };
  ROUTES["/admin/api/media/request-fields"] = { saved: true };
  await window.eval("loadMediaModels(true)");
  await new Promise((resolve) => setTimeout(resolve, 50));
  const fieldsRows = Array.from(
    doc.querySelectorAll("#mediaModelsTable .media-request-fields-row"),
  );
  const fields = {};
  fields.rowCount = fieldsRows.length;
  fields.followsItsModel =
    fieldsRows[0] &&
    flat(fieldsRows[0].previousElementSibling.querySelector(".media-ref")) === AGNES;
  fields.colSpan = fieldsRows[0] ? fieldsRows[0].firstElementChild.colSpan : null;
  const block = fieldsRows[0] && fieldsRows[0].querySelector("details.media-request-fields");
  fields.startsClosed = block ? !block.open : null;
  block.open = true;
  fields.summary = flat(block.querySelector("summary > span"));
  fields.summaryChips = Array.from(block.querySelectorAll("summary .media-chip")).map(flat);
  fields.head = flat(block.querySelector(".media-request-fields-op-head"));
  fields.table = Array.from(
    block.querySelectorAll(".media-request-fields-table tr"),
  ).map((tr) => Array.from(tr.children).map((cell) => flat(cell)));
  fields.stateTitles = Array.from(
    block.querySelectorAll(".media-request-fields-table .media-chip"),
  ).map((chip) => chip.title);
  fields.unknown = flat(block.querySelector(".media-request-fields-unknown"));
  fields.forgetButtons = block.querySelectorAll(".media-request-fields-forget").length;
  fields.removeButtons = block.querySelectorAll(".media-request-fields-remove").length;
  fields.emptyText = flat(fieldsRows[1]);
  // Forget sends the field's own row, through the existing loopback route.
  let posted = fetchBodies.length;
  block.querySelector(".media-request-fields-forget").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  fields.forgetPosts = fetchBodies.slice(posted);
  // The editor: an empty field name sends nothing; a full one is saved.
  const editorBlock = doc.querySelector(
    "#mediaModelsTable details.media-request-fields .media-request-fields-editor",
  );
  const controls = editorBlock.querySelectorAll(".media-request-fields-controls > *");
  fields.editorControls = Array.from(controls).map(
    (el) => el.getAttribute("aria-label") || flat(el),
  );
  posted = fetchBodies.length;
  editorBlock.querySelector(".media-request-fields-save").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  fields.emptySavePosts = fetchBodies.length - posted;
  const [operationSelect, fieldInput, stateSelect, valuesInput, typeSelect] = controls;
  fields.operationOptions = Array.from(operationSelect.options).map((o) => o.value);
  fieldInput.value = "mode";
  stateSelect.value = "required";
  valuesInput.value = "std, pro, ";
  typeSelect.value = "string";
  posted = fetchBodies.length;
  editorBlock.querySelector(".media-request-fields-save").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  fields.savePosts = fetchBodies.slice(posted);
  fields.reopenedAfterSave = Boolean(
    doc.querySelector("#mediaModelsTable details.media-request-fields")?.open,
  );
  fields.inspectorPanelsWithoutPayload = doc.querySelectorAll(
    "#mediaModelsTable .media-inspector-panel",
  ).length;
  mediaDashboard.requestFields = fields;

  // --- 8.66.0: media inspector panel (endpoint ladder, overrides editor, learned facts)
  const GEMINI_VEO = "gemini/veo-3.1-generate-preview";
  ROUTES["/admin/api/media/models"] = {
    ...savedModels,
    models: [
      {
        ...savedModels.models[0],
        model_ref: GEMINI_VEO,
        provider_id: "gemini",
        provider_name: "Gemini",
        model_id: "veo-3.1-generate-preview",
        custom: false,
        request_schema: {
          video_create: {
            type: "object",
            required: ["prompt"],
            properties: {
              model: { type: "string", const: GEMINI_VEO, "x-mcc": xmcc("stated", "rail") },
              prompt: { type: "string", "x-mcc": xmcc("required (stated)", "door") },
            },
            additionalProperties: { "x-mcc": xmcc("forwarded, not known", "door") },
            "x-mcc": { model: GEMINI_VEO, operation: "video_create", encoding: null },
          },
        },
        capability: {
          operations: ["video_create"],
          sync_mode: "async_job",
          accepts_encodings: ["json", "multipart"],
          supported_generation_methods: ["predictLongRunning"],
        },
        endpoint_ladders: {
          video_create: {
            operation: "video_create",
            winner: {
              surface_key: "gemini_veo_lro",
              operation: "video_create",
              shape: "gemini_veo_lro",
              path: "https://generativelanguage.googleapis.com/v1beta/models/{model}:predictLongRunning",
              source: "provider_list",
              detail: "supported_generation_methods:predictLongRunning",
              refused: false,
            },
            candidates: [
              {
                surface_key: "gemini_veo_lro",
                operation: "video_create",
                shape: "gemini_veo_lro",
                path: "https://generativelanguage.googleapis.com/v1beta/models/{model}:predictLongRunning",
                source: "provider_list",
                detail: "supported_generation_methods:predictLongRunning",
                refused: false,
              },
              {
                surface_key: "openai_videos",
                operation: "video_create",
                shape: "openai_videos",
                path: "videos",
                source: "provider_default",
                detail: "media_endpoint_refused",
                refused: true,
              },
            ],
          },
        },
        learned_facts: [
          {
            provider_id: "gemini",
            model_id: "veo-3.1-generate-preview",
            fact_kind: "media_endpoint_refused",
            detail: "video_create:openai_videos",
            value: true,
            evidence: "404 on videos",
            stale: false,
          },
          {
            provider_id: "gemini",
            model_id: "*",
            fact_kind: "media_param_refused",
            detail: "video_create:legacy_field",
            value: true,
            evidence: "unsupported field",
            stale: true,
          },
        ],
        overrides: {
          effective: {
            video_create: {
              preferred_surface: "gemini_veo_lro",
              pin_surface: false,
              param_defaults: { aspect_ratio: "16:9" },
              unset_params: ["quality"],
            },
          },
          model: {
            video_create: {
              preferred_surface: "gemini_veo_lro",
              pin_surface: false,
              param_defaults: { aspect_ratio: "16:9" },
              unset_params: ["quality"],
            },
          },
          provider: {},
        },
      },
    ],
  };
  ROUTES["/admin/api/media/overrides"] = { saved: true };
  ROUTES["/admin/api/media/overrides/remove"] = { removed: true };
  await window.eval("loadMediaModels(true)");
  await new Promise((resolve) => setTimeout(resolve, 50));
  const inspPanel = doc.querySelector("#mediaModelsTable .media-inspector-panel");
  const insp = {
    panelCount: doc.querySelectorAll("#mediaModelsTable .media-inspector-panel").length,
    ladderRows: Array.from(inspPanel.querySelectorAll(".media-ladder-row")).map(flat),
    learnedFactRows: Array.from(inspPanel.querySelectorAll(".media-learned-fact-row")).map(flat),
  };
  posted = fetchBodies.length;
  inspPanel.querySelector(".media-learned-fact-forget").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  insp.factForgetPosts = fetchBodies.slice(posted);

  const ovForm = inspPanel.querySelector(".media-overrides-form");
  const ovPrefSelect = ovForm.querySelector('select[aria-label="Preferred surface"]');
  const ovEncodingSelect = ovForm.querySelector('select[aria-label="Wire encoding"]');
  const ovPinCheck = ovForm.querySelector('input[aria-label="Pin surface"]');
  const ovDefaults = ovForm.querySelector('input[aria-label="Param defaults JSON"]');
  const ovUnset = ovForm.querySelector('input[aria-label="Unset params"]');
  insp.overrideEncoding = ovEncodingSelect
    ? {
        initial: ovEncodingSelect.value,
        options: Array.from(ovEncodingSelect.options).map((o) => o.value),
      }
    : null;
  insp.overrideInitial = {
    preferred: ovPrefSelect.value,
    pin: ovPinCheck.checked,
    defaults: ovDefaults.value,
    unset: ovUnset.value,
    options: Array.from(ovPrefSelect.options).map((o) => o.value),
  };
  ovPrefSelect.value = "gemini_veo_lro";
  ovPinCheck.checked = true;
  ovDefaults.value = '{"aspect_ratio": "9:16"}';
  ovUnset.value = "size, quality";
  posted = fetchBodies.length;
  ovForm.querySelector(".media-override-save").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  insp.overrideSavePosts = fetchBodies.slice(posted);

  posted = fetchBodies.length;
  ovForm.querySelector(".media-override-reset").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  insp.overrideResetPosts = fetchBodies.slice(posted);

  insp.probeButtonText = inspPanel.querySelector(".media-dialect-probe")?.textContent ?? null;
  ROUTES["/admin/api/media/probe"] = {
    model_ref: GEMINI_VEO,
    probe: { status: "learned", detail: "video_create: json-only" },
    endpoint_ladders: ROUTES["/admin/api/media/models"].models[0].endpoint_ladders,
    overrides: ROUTES["/admin/api/media/models"].models[0].overrides,
    capability: ROUTES["/admin/api/media/models"].models[0].capability,
    learned_facts: [
      ...ROUTES["/admin/api/media/models"].models[0].learned_facts,
      {
        provider_id: "gemini",
        model_id: "veo-3.1-generate-preview",
        fact_kind: "media_encoding_refused",
        detail: "video_create:multipart",
        value: true,
        evidence: "multipart/form-data is not supported",
        stale: false,
      },
    ],
  };
  posted = fetchBodies.length;
  inspPanel.querySelector(".media-dialect-probe").click();
  await new Promise((resolve) => setTimeout(resolve, 50));
  insp.probePosts = fetchBodies.slice(posted);
  const inspPanelAfter = doc.querySelector("#mediaModelsTable .media-inspector-panel");
  insp.learnedFactsAfterProbe = Array.from(
    inspPanelAfter.querySelectorAll(".media-learned-fact-row"),
  ).map(flat);
  mediaDashboard.inspector = insp;

  // --- 8.66.0: request detail media wire provenance
  ROUTES["/admin/api/requests/media-prov-1"] = {
    id: "media-prov-1",
    ts_iso: "2026-11-27T12:00:00Z",
    endpoint: "/v1/videos",
    protocol: "openai_videos",
    provider: "gemini",
    requested_model: "mcc/video",
    resolved_model: GEMINI_VEO,
    status: "success",
    duration_ms: 4200,
    media_operation: "video_create",
    endpoint_routing: {
      harness_endpoint: {
        value: "openai_videos",
        path: "/v1/videos",
        label: "Video (/v1/videos)",
        short_label: "Video",
      },
      provider_endpoint: {
        value: "gemini_veo_lro",
        raw: "gemini_veo_lro (provider_list)",
        label: "Gemini Veo LRO",
        full_label: "Gemini Veo LRO — provider_list",
        short_label: "Veo LRO",
        source_note: "provider_list",
      },
      translated: true,
      translation_label: "Video (/v1/videos) → Gemini Veo LRO (translated)",
      short_translation: "Video → Veo LRO (translated)",
      attempt_routes: [],
      media_routing: {
        surface: "gemini_veo_lro",
        surface_source: "provider_list",
        adapted: ["multipart->json", "seconds->durationSeconds"],
      },
    },
  };
  await window.eval('openRequestDetail("media-prov-1")');
  await new Promise((resolve) => setTimeout(resolve, 50));
  const metaNodes = Array.from(doc.getElementById("reqDetailMeta").children);
  const provPairs = [];
  for (let i = 0; i < metaNodes.length - 1; i += 2) {
    provPairs.push([flat(metaNodes[i]), flat(metaNodes[i + 1])]);
  }
  mediaDashboard.requestProvenance = { metaPairs: provPairs };
  window.eval("closeRequestDetail()");

  ROUTES["/admin/api/media/models"] = savedModels;
  await window.eval("loadMediaModels(true)");
  await new Promise((resolve) => setTimeout(resolve, 50));

  // --- the Analytics Media card, with a provider filter set on the page: the
  // card is sent the window only, and its caption does not claim a filter
  const provider = doc.getElementById("reqFilterProvider");
  const windowSelect = doc.getElementById("reqFilterWindow");
  provider.value = "groq";
  windowSelect.value = "86400";
  fetchUrls.length = 0;
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  mediaDashboard.analyticsUrls = fetchUrls.filter((url) =>
    url.startsWith("/admin/api/analytics/media"),
  );
  const panel = doc.getElementById("reqMediaPanel");
  const caption = panel.querySelector(".analytics-window");
  mediaDashboard.caption = caption ? caption.textContent : null;
  mediaDashboard.otherCaption = (() => {
    const errors = doc.getElementById("reqTopErrors");
    const block = errors ? errors.closest(".analytics-panel") : null;
    const text = block ? block.querySelector(".analytics-window") : null;
    return text ? text.textContent : null;
  })();
  const railTable = doc.querySelector("#reqMediaRails table");
  const modelTable = doc.querySelector("#reqMediaModels table");
  const jobTable = doc.querySelector("#reqMediaJobs table");
  mediaDashboard.railHeaders = headers(railTable);
  mediaDashboard.railRows = tableRows(railTable);
  mediaDashboard.modelHeaders = headers(modelTable);
  mediaDashboard.modelRows = tableRows(modelTable);
  mediaDashboard.jobHeaders = headers(jobTable);
  mediaDashboard.jobRows = tableRows(jobTable);
  mediaDashboard.jobOtherTitle = jobTable
    ? (jobTable.querySelector("tbody tr td:last-child span") || {}).title || ""
    : "";
  mediaDashboard.dashes = Array.from(panel.querySelectorAll(".media-not-measured")).map(
    (el) => [el.textContent, el.title],
  );
  /* 7.69.0: the Cost column's pieces, so the unpriced count and the est.
     badge are asserted as elements rather than as one string. */
  mediaDashboard.unpriced = Array.from(panel.querySelectorAll(".media-unpriced")).map(
    (el) => [el.textContent, el.title],
  );
  mediaDashboard.costCells = Array.from(panel.querySelectorAll(".media-cost")).map(
    (el) => ({
      text: flat(el),
      amounts: Array.from(el.querySelectorAll(".cost-amount")).map((a) => a.textContent),
      badges: el.querySelectorAll(".cost-badge").length,
    }),
  );
  mediaDashboard.analyticsScrollClasses = [railTable, modelTable, jobTable].map((table) =>
    table ? table.parentElement.className : "",
  );
  mediaDashboard.noteHidden = doc.getElementById("reqMediaNote").hidden;
  mediaDashboard.headingCount = panel.querySelectorAll(":scope > h4").length;

  // --- a window with no media traffic
  const savedAnalytics = ROUTES["/admin/api/analytics/media"];
  ROUTES["/admin/api/analytics/media"] = {
    enabled: true,
    window: { since: null, until: null },
    total: 0,
    rails: savedAnalytics.rails.map((rail) => ({
      ...rail,
      ...MEDIA_COUNTS_ZERO,
      ...MEDIA_UNMEASURED,
    })),
    models: [],
    jobs: [],
    job_states: {},
  };
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  mediaDashboard.emptyNote = doc.getElementById("reqMediaNote").hidden
    ? null
    : doc.getElementById("reqMediaNote").textContent;
  mediaDashboard.emptyTables = panel.querySelectorAll("table").length;

  // --- the request log switched off
  ROUTES["/admin/api/analytics/media"] = { enabled: false };
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
  mediaDashboard.disabledNote = doc.getElementById("reqMediaNote").textContent;

  ROUTES["/admin/api/analytics/media"] = savedAnalytics;
  provider.value = "";
  windowSelect.value = "";
  await window.eval("loadRequestsView()");
  await new Promise((resolve) => setTimeout(resolve, 300));
}

/* 7.96.0: exit refusal facts -- "country refused ×n" / "challenged ×n" on a
   request detail attempt and in the Exit cell's title, counted by the server
   when the row is read. A row without them (every row before 7.96.0 that met
   neither, and every row the server sends without the key) renders exactly as
   it did. */
const exitFacts = {};
{
  const base = {
    ts_iso: "2026-10-17T10:00:00Z",
    endpoint: "/v1/messages",
    protocol: "anthropic_messages",
    provider: "opencode",
    requested_model: "claude-opus-4",
    resolved_model: "muse-spark-1.3",
    status: "success",
    tokens_in: 10,
    tokens_out: 20,
    duration_ms: 900,
  };
  const cases = {
    refused: {
      exit: {
        label: "exit-c.example:1080",
        tried: ["exit-a.example:1080", "exit-b.example:1080", "exit-c.example:1080"],
        facts: { region_refused: 2 },
      },
    },
    both: {
      exit: {
        label: "203.0.113.7:1080",
        tried: ["203.0.113.7:1080"],
        facts: { region_refused: 1, challenged: 1 },
      },
    },
    noExit: { exit: { label: null, tried: [], facts: { region_refused: 1 } } },
    old: { exit: { label: "203.0.113.7:1080", tried: ["203.0.113.7:1080"] } },
  };
  const names = Object.keys(cases);
  const rows = names.map((name) => ({ ...base, id: `req-facts-${name}`, ...cases[name] }));
  window.eval(`renderRequestsTable(${JSON.stringify(rows)})`);
  const trs = Array.from(doc.getElementById("reqTableBody").querySelectorAll("tr"));
  exitFacts.cells = {};
  names.forEach((name, index) => {
    const td = trs[index] ? trs[index].querySelector("td.req-col-exit") : null;
    exitFacts.cells[name] = td ? { text: td.textContent, title: td.title } : null;
  });

  const refusal = {
    source: "upstream",
    key_index: 0,
    status: 403,
    proxy: "exit-a.example:1080",
    body: '{"type": "error", "error": {"type": "RegionError", "message": "This model is not available in your country."}}',
  };
  const ladder = (extra) =>
    Object.assign(
      {
        tries: [refusal, { source: "upstream", key_index: 0, status: 200 }],
        summary: { tries: 2, probes: 0, statuses_by_code: { 403: 1 }, keys: 1 },
        credentials: [],
      },
      extra,
    );
  const drive = (row) => {
    const seen = driveDetail(row);
    const chain = doc.getElementById("reqDetailChain");
    return {
      chips: Array.from(chain.querySelectorAll(".req-chain-exitfact")).map((el) => ({
        text: el.textContent,
        title: el.title,
        className: el.className,
      })),
      ladderSummaries: seen.ladderSummaries,
      chainText: (chain.textContent || "").replace(/\s+/g, " ").trim(),
    };
  };
  exitFacts.detail = drive({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "model_rejected",
        error_message: "rig: refused",
        params: { ladder: ladder({ exit_facts: { region_refused: 1, challenged: 2 } }) },
      }),
      detailAttempt({ attempt: 1, params: { ladder: ladder({}) } }),
    ],
  });
  // The same stored ladder as a release before 7.96.0 served it: no key.
  exitFacts.oldDetail = drive({
    reasoning_adaptation: null,
    reasoning_adaptation_kind: null,
    route_attempts: [
      detailAttempt({
        outcome: "failed",
        error_kind: "model_rejected",
        error_message: "rig: refused",
        params: { ladder: ladder({}) },
      }),
      detailAttempt({ attempt: 1, params: null }),
    ],
  });
}

/* ----------------------------------------- Get Started: media server step
   7.99.0, the user's 2026-10-18 12:53 amendment: Get Started points at the
   Coding agents buttons. The step is the server's (config/onboarding.py); the
   Python test pins this fixture's words to it, so what is asserted here is
   that the renderer shows it and links the Guide section through the declared
   anchor table.

   7.122.0: the optional media step is no longer a row of the essentials list
   -- it is rendered inside the "Media & agent tools" card, whose folded "How
   to do it" block carries the step's label, its instructions and its Guide
   links. This scenario reads it there (and records that the essentials list
   no longer holds it, which is the redesign, not a loss). */
const getStartedMedia = {};
{
  ROUTES["/admin/api/onboarding"] = {
    dismissed: false,
    complete: true,
    required_done: 3,
    required_total: 3,
    steps: [
      {
        id: "media_tools",
        label: "Let your coding agents make media (optional)",
        description:
          "MCC's media server gives a coding agent tools for the media rails you filled in.",
        view: "coding_agents",
        optional: true,
        done: false,
        instructions: [
          "Fill a media rail first: Model Config, the Image, Speech, Transcription or Video rail.",
          "Open the Coding agents page and press Add MCP server on the card of the agent that should have the tools.",
        ],
        target: "#mcpMediaServerCard",
        guide_anchors: ["guide-media-mcp"],
        agents: [],
      },
    ],
  };
  const getStartedLink = navLinks.find((link) => link.dataset.view === "get_started");
  if (getStartedLink) {
    getStartedLink.click();
    await settle();
    await new Promise((resolve) => setTimeout(resolve, 80));
    // An earlier scenario may have opened another step; open this one the
    // way a reader does, by its header.
    const mediaStep = () => doc.querySelector("#getStartedSteps .get-started-step");
    if (mediaStep() && !mediaStep().classList.contains("expanded")) {
      mediaStep().querySelector(".get-started-step-header")?.click();
      await settle();
      await new Promise((resolve) => setTimeout(resolve, 80));
    }
    const card = doc.querySelector(
      '#getStartedFeatures [data-get-started-card="media_tools"]',
    );
    const notes = card?.querySelector(".get-started-card-steps") || null;
    getStartedMedia.cards = card ? 1 : 0;
    getStartedMedia.steps = notes
      ? [
          {
            label:
              (notes.querySelector(".get-started-card-steps-label")?.textContent || "").trim() ||
              null,
            // The folded block is closed until a reader opens it: it is a
            // card's detail now, not the page's next action.
            expanded: notes.open === true,
            guides: Array.from(notes.querySelectorAll(".guide-link")).map((link) => ({
              anchor: link.dataset.guideAnchor,
              text: link.textContent,
            })),
            instructions: Array.from(notes.querySelectorAll(".get-started-step-instructions li")).map(
              (item) => (item.textContent || "").replace(/\s+/g, " ").trim(),
            ),
          },
        ]
      : [];
    // The essentials list holds the four essentials only; an optional step is
    // not one of them any more.
    getStartedMedia.mediaStepInEssentialsList = Array.from(
      doc.querySelectorAll("#getStartedSteps .get-started-step"),
    ).some((row) => (row.textContent || "").includes("media server"));
  }
}

console.log(
  JSON.stringify(
    {
      fatal: null,
      mcpMedia,
      getStartedMedia,
      // What this run actually cost, so the subprocess bound in
      // test_admin_static_jsdom.py can be tuned from evidence rather than
      // from whichever machine last timed out.
      harnessWallMs: Date.now() - startedAt,
      advancedFields,
      latencyViews,
      toolCatalogue,
      requestOrigin,
      searchIndex,
      originFilters,
      requestExitCell,
      exitFilter,
      exitFacts,
      keyFilter,
      modelKinds,
      credHints,
      inflight,
      cancelledViews,
      successViews,
      catalogueReadout,
      desktopAppBanner,
      guideLinks,
      scriptErrors,
      consoleErrors,
      navLabels: navLinks.map((link) => link.textContent),
      views,
      fields: {
        unsetSelect,
        setSelect,
        booleanControl,
        fieldDefaults,
        resetButtons,
        dirtyOnLoad,
        useDefault,
        opencodeCredential,
      },
      requestCards,
      requestDetail,
      keyManager,
      keyRail,
      sharedRail,
      capabilityRow,
      providerFaces,
      providerDialog,
      providerDialogReRender,
      webSearchFaces,
      keyNames,
      dialectPanels,
      docs,
      limits,
      models,
      routing,
      visionMode,
      imageRail,
      describedImages,
      requestMedia,
      costWriteSplit,
      turnChips,
      mediaUploads,
      analytics,
      costPanel,
      deferredRace,
      applyBanner,
      refusedSave,
      logReadout,
      harnessAttr,
      optimizer: {
        present: Boolean(optimizer),
        kpis: optimizer ? optimizer.querySelectorAll(".opt-kpi").length : 0,
        kpiText,
        segDisabledWhileMasterOff,
        ruleRows,
        cacheRows,
        sparklines: optimizer ? optimizer.querySelectorAll(".opt-spark").length : 0,
        dataTables: optimizer ? optimizer.querySelectorAll("details.opt-data").length : 0,
        segControls: optimizer ? optimizer.querySelectorAll(".opt-seg").length : 0,
        warning: optimizer
          ? (optimizer.querySelector(".opt-note")?.textContent || "")
              .replace(/\s+/g, " ")
              .trim()
          : "",
        dirtyAfterToggle,
      },
      exportWindow,
      themePicker,
      customProviders,
      mediaDashboard,
      codingAgents,
      proxying,
      desktopApps,
      rtkToggles,
      anthropicOAuthCard,
      anthropicOAuthSignInLabel,
      anthropicOAuthWarning,
      bootImmediate,
      fetched: Array.from(new Set(fetchCalls)).sort(),
    },
    null,
    2,
  ),
);
