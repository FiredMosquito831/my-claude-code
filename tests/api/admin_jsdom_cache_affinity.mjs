/**
 * Shared per-provider cache-affinity / session control (8.89.0, PR-1), run
 * when MCC_JSDOM_SCENARIO=cache_affinity.
 *
 * Proves the uniform control on both card kinds:
 *  - a supported built-in card (groq) renders the panel with its policy, the
 *    mode option labels follow the configured names, Save POSTs
 *    /admin/api/cache-affinity, and the client-side refusal mirror stops an
 *    invalid name before any request is sent;
 *  - a protected card (mistral) shows its read-only dedicated summary with
 *    every control disabled and no Save;
 *  - Command Code's card keeps its session-header input disabled, owned by
 *    COMMANDCODE_SESSION_IDENTITY;
 *  - the custom form carries the three configurable name inputs, submits them
 *    on create and edit, prefills from the custom card's policy block, and
 *    refuses a reserved name before posting.
 */

const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const clone = (value) => JSON.parse(JSON.stringify(value));

const VALIDATION = {
  modes: ["off", "header", "body", "both"],
  defaults: {
    header_name: "x-affinity",
    body_key: "prompt_cache_key",
    session_header: "",
  },
  header_name_pattern: "^[A-Za-z0-9!#$%&'*+.^_`|~-]+\\Z",
  body_key_pattern: "^[A-Za-z_][A-Za-z0-9_]{0,63}\\Z",
  max_header_name_chars: 64,
  max_body_key_chars: 64,
  max_value_chars: 256,
  reserved_header_names: ["authorization", "host", "cookie"],
  header_name_refused_names: [
    "commandcode-session-id",
    "session-id",
    "x-claude-code-session-id",
  ],
  header_name_refused_prefixes: ["x-opencode-", "chatgpt-", "x-goog-"],
  session_header_refused_names: ["thread-id", "x-client-request-id"],
  session_header_refused_prefixes: ["x-opencode-", "chatgpt-", "x-goog-"],
  reserved_body_keys: ["model", "messages", "metadata"],
  status_labels: {
    supported: "Supported",
    unknown_unverified: "Support unverified",
    unsupported: "Not supported",
    protected: "Protected — uses its own setting",
  },
  documented_session_headers: [
    "commandcode-session-id",
    "session-id",
    "x-session-id",
    "x-claude-code-session-id",
  ],
  // 8.90.0 (PR-2): the preset rows the server echoes once in the config
  // payload (config/affinity_presets.py, affinity_presets_payload()).
  available_affinity_presets: [
    {
      id: "recommended_both",
      label: "Both — x-affinity + prompt_cache_key (recommended)",
      mode: "both",
      section: "cache",
      header_name: "x-affinity",
      body_key: "prompt_cache_key",
      session_header: null,
      support: "observed",
      note: "The neutral recommended default: MCC's default header x-affinity (observed on the Mistral Vibe CLI wire, not a documented routing guarantee) and default body field prompt_cache_key (documented by OpenAI and Mistral), sent together. A gateway that rejects unknown body fields may answer 400 on prompt_cache_key; Header only is the fallback.",
    },
    {
      id: "commandcode",
      label: "Command Code session (CommandCode-Session-Id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "CommandCode-Session-Id",
      support: "documented",
      note: "Command Code's Provider API documents this session header on /v1/chat/completions, /v1/responses and /v1/messages: 1-256 printable ASCII characters, one stable value per conversation, required for GOAT/Pro/Max from 2026-12-23 00:00 UTC (HTTP 400 session_id_required when missing, not charged). MCC's Command Code card already sends it by default (COMMANDCODE_SESSION_IDENTITY).",
    },
    {
      id: "mistral",
      label: "Mistral (x-affinity + prompt_cache_key)",
      mode: "both",
      section: "cache",
      header_name: "x-affinity",
      body_key: "prompt_cache_key",
      session_header: null,
      support: "observed",
      note: "prompt_cache_key is documented by Mistral; x-affinity is observed on the Mistral Vibe CLI wire and is not a documented routing guarantee. The Mistral cards' own MISTRAL_PROMPT_CACHE_AFFINITY setting is protected and this preset never changes it.",
    },
    {
      id: "openai_compatible",
      label: "OpenAI-compatible (prompt_cache_key)",
      mode: "body",
      section: "cache",
      header_name: null,
      body_key: "prompt_cache_key",
      session_header: null,
      support: "documented",
      note: "prompt_cache_key is documented by OpenAI for Chat Completions and Responses. Other OpenAI-compatible gateways vary: some honour it and some ignore or reject an unknown body field.",
    },
    {
      id: "generic_session",
      label: "Generic session header (x-session-id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "x-session-id",
      support: "documented",
      note: "A generic session-header name that no vendor documents as a cache-affinity control; the Command Code Provider API documents it as a fallback session header (documented for Command Code only).",
    },
    {
      id: "session_affinity",
      label: "Generic session affinity (x-session-affinity)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "x-session-affinity",
      support: "documented",
      note: "A generic session-header name that no vendor documents as a cache-affinity control; MCC lists it among inbound session headers and the Command Code Provider API documents it as a fallback session header (documented for Command Code only).",
    },
    {
      id: "codex_session",
      label: "Codex session header (session-id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "session-id",
      support: "documented",
      note: "The Codex CLI's session header and one of the fallback session headers the Command Code Provider API documents (documented for Command Code only); generic support elsewhere is unverified. MCC sends its own conversation digest in the header, never a client value.",
    },
    {
      id: "generic_cache",
      label: "Generic cache affinity header (x-affinity)",
      mode: "header",
      section: "cache",
      header_name: "x-affinity",
      body_key: null,
      session_header: null,
      support: "observed",
      note: "x-affinity is observed on the Mistral Vibe CLI wire as a cache-affinity header and is MCC's default affinity header name; no vendor documents it as a routing guarantee.",
    },
    {
      id: "session_id_underscore",
      label: "Command Code fallback session header (session_id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "session_id",
      support: "documented",
      note: "One of the fallback session headers the Command Code Provider API documents (used by Codex CLI before 0.131); documented for Command Code only.",
    },
    {
      id: "deepseek_harness",
      label: "Command Code fallback session header (x-deepseek-harness-session-id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "x-deepseek-harness-session-id",
      support: "documented",
      note: "One of the fallback session headers the Command Code Provider API documents; documented for Command Code only.",
    },
    {
      id: "x_claude_code_session",
      label: "Command Code fallback session header (x-claude-code-session-id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "x-claude-code-session-id",
      support: "documented",
      note: "One of the fallback session headers the Command Code Provider API documents; documented for Command Code only. It is also Claude Code's own session header: with Preserve incoming session id on, MCC forwards the client's Claude Code session identity in it.",
    },
    {
      id: "agent_session",
      label: "Command Code fallback session header (agent-session-id)",
      mode: null,
      section: "session",
      header_name: null,
      body_key: null,
      session_header: "agent-session-id",
      support: "documented",
      note: "One of the fallback session headers the Command Code Provider API documents; documented for Command Code only.",
    },
  ],
  preset_support_labels: {
    documented: "Documented",
    observed: "Observed on the wire",
    unverified: "Unverified",
  },
};

function policyBlock(overrides) {
  return {
    provider_id: "",
    status: "supported",
    status_label: "Supported",
    note: "Supported: this provider's OpenAI-chat transport sends the fields below when the mode is not off.",
    editable: true,
    mode: "off",
    header_name: "x-affinity",
    body_key: "prompt_cache_key",
    session_header: "",
    incoming: false,
    protected: false,
    defaults: {
      header_name: "x-affinity",
      body_key: "prompt_cache_key",
      session_header: "",
    },
    modes: [
      { value: "off", label: "Off (default)" },
      { value: "header", label: "Header only (x-affinity)" },
      { value: "body", label: "Body only (prompt_cache_key)" },
      { value: "both", label: "Both (prompt_cache_key + x-affinity)" },
    ],
    surfaces: ["chat_completions"],
    surface_fields: { chat_completions: ["body", "header", "session"] },
    capabilities: { header: "supported", body: "supported", session: "supported" },
    session_header_editable: true,
    session_header_owned_by: "",
    ...overrides,
  };
}

// 8.93.0: every provider the server treats as protected (its
// PROTECTED_AFFINITY_PROVIDERS table) renders its own read-only panel; mistral
// is written out above (it also carries its own setting field), the other
// eight are generated. A preset selection on any of them must leave the mode
// and every name unchanged.
const PROTECTED_CARDS = [
  {
    provider_id: "chatgpt_oauth",
    display_name: "ChatGPT OAuth",
    setting: "CHATGPT_OAUTH_SESSION_AFFINITY",
    label: "Per-Conversation Cache Affinity (ChatGPT OAuth)",
    summary:
      "Uses its own ChatGPT OAuth cache affinity: session-id, thread-id, x-client-request-id, x-codex-turn-state and prompt_cache_key, controlled by CHATGPT_OAUTH_SESSION_AFFINITY. The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "openai",
    display_name: "OpenAI (ChatGPT OAuth alias)",
    setting: "CHATGPT_OAUTH_SESSION_AFFINITY",
    label: "Per-Conversation Cache Affinity (ChatGPT OAuth)",
    summary:
      "Uses its own ChatGPT OAuth cache affinity: session-id, thread-id, x-client-request-id, x-codex-turn-state and prompt_cache_key, controlled by CHATGPT_OAUTH_SESSION_AFFINITY. The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "anthropic_oauth",
    display_name: "Anthropic OAuth",
    setting: "",
    label: "",
    summary:
      "Uses its own Claude Code header identity for the Anthropic Messages protocol. The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "antigravity_oauth",
    display_name: "Antigravity OAuth",
    setting: "",
    label: "",
    summary:
      "Uses its own Google Antigravity identity headers. The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "opencode",
    display_name: "OpenCode Zen",
    setting: "OPENCODE_CLIENT_IDENTITY",
    label: "OpenCode Client Identity",
    summary:
      "Uses its own OpenCode client identity (x-opencode-session, x-opencode-request, User-Agent, ...) and the Responses prompt_cache_key, controlled by OPENCODE_CLIENT_IDENTITY. The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "opencode_go",
    display_name: "OpenCode Go",
    setting: "OPENCODE_CLIENT_IDENTITY",
    label: "OpenCode Client Identity",
    summary:
      "Uses its own OpenCode client identity (x-opencode-session, x-opencode-request, User-Agent, ...) and the Responses prompt_cache_key, controlled by OPENCODE_CLIENT_IDENTITY. The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "mistral_vibe",
    display_name: "Mistral Vibe",
    setting: "MISTRAL_PROMPT_CACHE_AFFINITY",
    label: "Prompt Cache Affinity (Mistral Studio & Vibe)",
    summary:
      "Uses its own Mistral cache affinity (MISTRAL_PROMPT_CACHE_AFFINITY: x-affinity + prompt_cache_key) and optional Vibe client identity (MISTRAL_VIBE_CLIENT_IDENTITY). The generic cache-affinity fields are never applied.",
  },
  {
    provider_id: "anthropic",
    display_name: "Anthropic",
    setting: "",
    label: "",
    summary:
      "Uses the native Anthropic Messages protocol (cache_control markers). The generic cache-affinity fields are never applied.",
  },
];

const PROTECTED_PROVIDER_IDS = [
  "mistral",
  ...PROTECTED_CARDS.map((row) => row.provider_id),
];

function protectedPolicy(row) {
  return policyBlock({
    provider_id: row.provider_id,
    status: "protected",
    status_label: "Protected — uses its own setting",
    note: row.summary,
    editable: false,
    protected: true,
    protected_mechanism: {
      setting: row.setting,
      label: row.label,
      value: row.setting ? "false" : null,
      summary: row.summary,
    },
    capabilities: { header: "protected", body: "protected", session: "protected" },
    session_header_editable: false,
    surfaces: ["chat_completions", "responses"],
    surface_fields: {
      chat_completions: ["body", "header", "session"],
      responses: ["body", "header", "session"],
    },
  });
}

function makeConfigPayload() {
  return {
    sections: [
      { id: "providers", label: "Providers", description: "Where requests go.", advanced: false },
    ],
    provider_groups: [{ id: "inference", label: "Inference", description: "" }],
    fields: [
      {
        key: "GROQ_API_KEY",
        label: "Groq API key",
        section: "providers",
        provider: "groq",
        type: "text",
        value: "gsk-2222",
        default: "",
        configured: true,
        secret: true,
        advanced: false,
        description: "Groq key.",
        options: [],
      },
      {
        key: "MISTRAL_API_KEY",
        label: "Mistral API key",
        section: "providers",
        provider: "mistral",
        type: "text",
        value: "sk-mistral-3333",
        default: "",
        configured: true,
        secret: true,
        advanced: false,
        description: "Mistral key.",
        options: [],
      },
      {
        key: "MISTRAL_PROMPT_CACHE_AFFINITY",
        label: "Prompt Cache Affinity (Mistral Studio & Vibe)",
        section: "providers",
        provider: "mistral",
        type: "boolean",
        value: "false",
        default: "false",
        configured: true,
        secret: false,
        advanced: false,
        description: "Mistral's own affinity toggle.",
        options: [],
      },
      {
        key: "COMMANDCODE_API_KEY",
        label: "Command Code API key",
        section: "providers",
        provider: "commandcode",
        type: "text",
        value: "cc-4444",
        default: "",
        configured: true,
        secret: true,
        advanced: false,
        description: "Command Code key.",
        options: [],
      },
      ...PROTECTED_CARDS.map((row) => ({
        key: `${row.provider_id.toUpperCase()}_API_KEY`,
        label: `${row.display_name} API key`,
        section: "providers",
        provider: row.provider_id,
        type: "text",
        value: `sk-${row.provider_id}-5555`,
        default: "",
        configured: true,
        secret: true,
        advanced: false,
        description: `${row.display_name} key.`,
        options: [],
      })),
    ],
    provider_status: [
      {
        provider_id: "groq",
        display_name: "Groq",
        group: "inference",
        kind: "remote",
        status: "configured",
        label: "Configured",
        key_count: 1,
        credential_env: "GROQ_API_KEY",
        credential_owner_id: "groq",
        credential_owner_name: "Groq",
        credential_shared_with: [],
        endpoint_summary: {
          publishes: [],
          can_speak: [{ value: "chat_completions", label: "Chat Completions" }],
          observed: [],
          surface_preference: null,
          face_text: "Speaks: Chat Completions",
        },
        cache_affinity_policy: policyBlock({ provider_id: "groq" }),
      },
      {
        provider_id: "mistral",
        display_name: "Mistral",
        group: "inference",
        kind: "remote",
        status: "configured",
        label: "Configured",
        key_count: 1,
        credential_env: "MISTRAL_API_KEY",
        credential_owner_id: "mistral",
        credential_owner_name: "Mistral",
        credential_shared_with: [],
        endpoint_summary: {
          publishes: [],
          can_speak: [{ value: "chat_completions", label: "Chat Completions" }],
          observed: [],
          surface_preference: null,
          face_text: "Speaks: Chat Completions",
        },
        cache_affinity_policy: policyBlock({
          provider_id: "mistral",
          status: "protected",
          status_label: "Protected — uses its own setting",
          note: "Uses its own Mistral cache affinity (MISTRAL_PROMPT_CACHE_AFFINITY: x-affinity + prompt_cache_key). The generic cache-affinity fields are never applied.",
          editable: false,
          protected: true,
          protected_mechanism: {
            setting: "MISTRAL_PROMPT_CACHE_AFFINITY",
            label: "Prompt Cache Affinity (Mistral Studio & Vibe)",
            value: "false",
            summary:
              "Uses its own Mistral cache affinity (MISTRAL_PROMPT_CACHE_AFFINITY: x-affinity + prompt_cache_key). The generic cache-affinity fields are never applied.",
          },
          capabilities: { header: "protected", body: "protected", session: "protected" },
          session_header_editable: false,
          surfaces: ["chat_completions", "responses"],
          surface_fields: {
            chat_completions: ["body", "header", "session"],
            responses: ["body", "header", "session"],
          },
        }),
      },
      {
        provider_id: "commandcode",
        display_name: "Command Code",
        group: "inference",
        kind: "remote",
        status: "configured",
        label: "Configured",
        key_count: 1,
        credential_env: "COMMANDCODE_API_KEY",
        credential_owner_id: "commandcode",
        credential_owner_name: "Command Code",
        credential_shared_with: [],
        endpoint_summary: {
          publishes: [],
          can_speak: [{ value: "chat_completions", label: "Chat Completions" }],
          observed: [],
          surface_preference: null,
          face_text: "Speaks: Chat Completions, Responses, Messages",
        },
        cache_affinity_policy: policyBlock({
          provider_id: "commandcode",
          mode: "header",
          header_name: "X-Cmd-Aff",
          surfaces: ["chat_completions", "responses", "messages"],
          surface_fields: {
            chat_completions: ["body", "header", "session"],
            responses: ["body", "header", "session"],
            messages: ["header", "session"],
          },
          capabilities: { header: "supported", body: "supported", session: "protected" },
          session_header_editable: false,
          session_header_owned_by: "COMMANDCODE_SESSION_IDENTITY",
        }),
      },
      ...PROTECTED_CARDS.map((row) => ({
        provider_id: row.provider_id,
        display_name: row.display_name,
        group: "inference",
        kind: "remote",
        status: "configured",
        label: "Configured",
        key_count: 1,
        credential_env: `${row.provider_id.toUpperCase()}_API_KEY`,
        credential_owner_id: row.provider_id,
        credential_owner_name: row.display_name,
        credential_shared_with: [],
        endpoint_summary: {
          publishes: [],
          can_speak: [{ value: "chat_completions", label: "Chat Completions" }],
          observed: [],
          surface_preference: null,
          face_text: "Speaks: Chat Completions",
        },
        cache_affinity_policy: protectedPolicy(row),
      })),
    ],
    paths: { managed: "C:/tmp/.env", repo: "", explicit: null },
    messaging_auth_open: [],
    cache_affinity_validation: VALIDATION,
  };
}

function makeCustomProviders() {
  return [
    {
      provider_id: "custom_house",
      display_name: "Single House",
      base_url: "https://single.example/v1",
      key_count: 1,
      masked_keys: ["sk-s…1111"],
      credential_rotation: "failover",
      proxy: null,
      enabled: true,
      model_count: 1,
      status: "configured",
      models: ["m-1"],
      added_at: "2026-11-25T00:00:00Z",
      reasoning_effort_enum: null,
      reasoning_dialect_label: "unknown (not probed)",
      surfaces: ["chat_completions"],
      available_surfaces: [
        { value: "chat_completions", label: "Chat Completions (/chat/completions)" },
        { value: "responses", label: "Responses (/responses)" },
      ],
      media_operations: [],
      available_media_operations: [],
      cache_affinity: "both",
      available_cache_affinity_modes: [
        { value: "off", label: "Off (default)" },
        { value: "body", label: "Body only (prompt_cache_key)" },
        { value: "header", label: "Header only (x-affinity)" },
        { value: "both", label: "Both (prompt_cache_key + x-affinity)" },
      ],
      cache_affinity_policy: policyBlock({
        provider_id: "custom_house",
        status: "unknown_unverified",
        status_label: "Support unverified",
        note: "Support unverified: the mechanism is wired through this custom host's OpenAI-chat doors, but whether this gateway uses or rejects these fields has not been verified.",
        mode: "both",
        header_name: "X-Custom-Aff",
        body_key: "custom_key",
        session_header: "x-session-id",
        incoming: true,
        capabilities: {
          header: "unknown_unverified",
          body: "unknown_unverified",
          session: "unknown_unverified",
        },
        modes: [
          { value: "off", label: "Off (default)" },
          { value: "header", label: "Header only (X-Custom-Aff)" },
          { value: "body", label: "Body only (custom_key)" },
          { value: "both", label: "Both (custom_key + X-Custom-Aff)" },
        ],
      }),
      auto_paused_refs: [],
      endpoint_summary: {
        publishes: [],
        can_speak: [{ value: "chat_completions", label: "Chat Completions" }],
        observed: [],
        surface_preference: null,
        face_text: "Speaks: Chat Completions",
      },
    },
  ];
}

export function prepareCacheAffinityScenario({ window, ROUTES }) {
  ROUTES["/admin/api/config"] = makeConfigPayload();
  ROUTES["/admin/api/custom-providers"] = {
    providers: makeCustomProviders(),
  };
  ROUTES["/admin/api/models"] = {
    providers: [],
    models: [],
    overrides: {
      providers: {},
      models: {},
      editable_parameters: [],
      preference_parameters: {},
      owned_elsewhere: {},
      inherit_sentinel: "inherit",
    },
    visibility: {
      allow_raw: "",
      deny_raw: "",
      hide_only_notice: "Hiding is display-only.",
      hidden_route_refs: [],
    },
  };
  ROUTES["/admin/api/requests/latency"] = { enabled: false };
  ROUTES["/admin/api/requests/in-loop"] = { enabled: false, rows: [] };
  ROUTES["/admin/api/credentials/GROQ_API_KEY/keys"] = {
    locked: false,
    keys: ["gsk-…2222"],
    health: { keys: [] },
    rows: [],
  };

  const posts = [];
  const realFetch = window.fetch;
  window.fetch = async (url, options = {}) => {
    const path = String(url).split("?")[0];
    const method = String((options && options.method) || "GET").toUpperCase();
    if (options && typeof options.body === "string") {
      let parsed = null;
      try {
        parsed = JSON.parse(options.body);
      } catch {
        parsed = null;
      }
      posts.push({ path, method, body: parsed });
    }
    if (path === "/admin/api/cache-affinity" && method === "POST") {
      const sent = JSON.parse(options.body);
      const header = sent.header_name || "x-affinity";
      const bodyKey = sent.body_key || "prompt_cache_key";
      return {
        ok: true,
        status: 200,
        json: async () => ({
          provider_id: sent.provider_id,
          cache_affinity_policy: policyBlock({
            provider_id: sent.provider_id,
            mode: sent.mode || "off",
            header_name: header,
            body_key: bodyKey,
            session_header: sent.session_header || "",
            incoming: Boolean(sent.incoming),
            modes: [
              { value: "off", label: "Off (default)" },
              { value: "header", label: `Header only (${header})` },
              { value: "body", label: `Body only (${bodyKey})` },
              { value: "both", label: `Both (${bodyKey} + ${header})` },
            ],
          }),
        }),
        text: async () => "",
      };
    }
    if (path === "/admin/api/custom-providers" && method === "POST") {
      const sent = JSON.parse(options.body);
      return {
        ok: true,
        status: 200,
        json: async () => ({
          provider_id: "custom_new",
          display_name: sent.display_name,
          models: [],
          model_count: 0,
        }),
        text: async () => "",
      };
    }
    return realFetch(url, options);
  };

  const doc = window.document;
  const flat = (el) =>
    el ? (el.textContent || "").replace(/\s+/g, " ").trim() : "";
  const waitFor = async (predicate, timeoutMs = 20000) => {
    const started = Date.now();
    while (Date.now() - started < timeoutMs) {
      if (predicate()) return true;
      await wait(50);
    }
    return false;
  };
  const panel = () => doc.querySelector("#providerDetailBody .pv-affinity-panel");

  function readPanel() {
    const node = panel();
    if (!node) return null;
    const mode = node.querySelector(".pv-affinity-mode");
    const header = node.querySelector(".pv-affinity-header-name");
    const body = node.querySelector(".pv-affinity-body-key");
    const session = node.querySelector(".pv-affinity-session-header");
    const save = node.querySelector(".pv-affinity-save");
    const preset = node.querySelector(".affinity-preset-select");
    const presetNote = node.querySelector(".affinity-preset-note");
    const incoming = node.querySelector(".pv-affinity-incoming");
    const incomingHint = node.querySelector(".pv-affinity-incoming-hint");
    return {
      title: flat(node.querySelector(".pv-affinity-title")),
      chip: flat(node.querySelector(".pv-affinity-chip")),
      note: flat(node.querySelector(".pv-affinity-note")),
      modeValue: mode ? mode.value : null,
      modeDisabled: Boolean(mode && mode.disabled),
      modeLabels: mode ? Array.from(mode.options).map((o) => o.textContent) : [],
      headerValue: header ? header.value : null,
      headerDisabled: Boolean(header && header.disabled),
      bodyValue: body ? body.value : null,
      bodyDisabled: Boolean(body && body.disabled),
      sessionValue: session ? session.value : null,
      sessionDisabled: Boolean(session && session.disabled),
      incomingChecked: Boolean(incoming && incoming.checked),
      incomingDisabled: Boolean(incoming && incoming.disabled),
      incomingHint: flat(incomingHint),
      hint: flat(node.querySelector(".pv-affinity-hint")),
      saveDisabled: Boolean(save && save.disabled),
      message: flat(node.querySelector(".pv-affinity-message")),
      presetValue: preset ? preset.value : null,
      presetDisabled: Boolean(preset && preset.disabled),
      presetOptions: preset
        ? Array.from(preset.options).map((o) => ({
            value: o.value,
            label: o.textContent,
          }))
        : [],
      presetNote: presetNote && !presetNote.hidden ? flat(presetNote) : "",
      presetNoteSupport:
        presetNote && presetNote.dataset
          ? presetNote.dataset.affinityPresetSupport || ""
          : "",
      presetNoteHidden: presetNote ? Boolean(presetNote.hidden) : true,
    };
  }

  async function run({ scriptErrors, consoleErrors }) {
    const ready = await waitFor(
      () => doc.querySelector('.pv-card[data-provider="groq"]'),
    );
    if (!ready) {
      return { scenarioError: "no groq provider card" };
    }

    // ---- supported built-in card (groq) ----
    doc.querySelector('.pv-card[data-provider="groq"] .pv-configure').click();
    if (!(await waitFor(() => panel()))) {
      return { scenarioError: "no cache-affinity panel on the groq card" };
    }
    const groqInitial = readPanel();

    // ---- 8.91.0: the incoming-session-preservation toggle is opt-in ----
    // Ticking it alone posts nothing; only Save sends the policy.
    const groqIncomingEl = panel().querySelector(".pv-affinity-incoming");
    const beforeIncomingToggle = posts.length;
    groqIncomingEl.checked = true;
    groqIncomingEl.dispatchEvent(new window.Event("change", { bubbles: true }));
    await wait(80);
    const incomingToggle = {
      posted: posts.length - beforeIncomingToggle,
      checked: readPanel().incomingChecked,
    };

    // ---- 8.90.0: the preset selector on the built-in panel ----
    // A preset fills ONLY the fields its row defines: fields it does not
    // define keep the operator's own (non-empty) values. 8.93.0: a
    // cache-affinity preset also fills its mode; a session preset (mode null)
    // leaves the mode alone. Nothing is posted (no save).
    const groqPanel = panel();
    const presetSelect = groqPanel.querySelector(".affinity-preset-select");
    const headerEl = groqPanel.querySelector(".pv-affinity-header-name");
    const bodyEl = groqPanel.querySelector(".pv-affinity-body-key");
    const sessionEl = groqPanel.querySelector(".pv-affinity-session-header");
    const modeEl = groqPanel.querySelector(".pv-affinity-mode");
    const presetNoteEl = groqPanel.querySelector(".affinity-preset-note");
    const presetOptionList = Array.from(presetSelect.options).map((o) => ({
      value: o.value,
      label: o.textContent,
    }));
    headerEl.value = "X-Keep-Mine";
    bodyEl.value = "keep_key";
    sessionEl.value = "x-keep-session";
    modeEl.value = "header";
    const presetPostsBefore = posts.length;
    const pickPreset = (id) => {
      presetSelect.value = id;
      presetSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
      return {
        header: headerEl.value,
        body: bodyEl.value,
        session: sessionEl.value,
        mode: modeEl.value,
        note: presetNoteEl.hidden ? "" : flat(presetNoteEl),
        noteSupport: presetNoteEl.hidden
          ? ""
          : presetNoteEl.dataset.affinityPresetSupport || "",
        noteHidden: Boolean(presetNoteEl.hidden),
        modeLabels: Array.from(modeEl.options).map((o) => o.textContent),
      };
    };
    const openaiCompatibleStep = pickPreset("openai_compatible");
    const commandcodeStep = pickPreset("commandcode");
    const sessionAffinityStep = pickPreset("session_affinity");
    const genericCacheStep = pickPreset("generic_cache");
    const mistralStep = pickPreset("mistral");
    const recommendedBothStep = pickPreset("recommended_both");
    const customStep = pickPreset("");
    const presetSteps = {
      options: presetOptionList,
      rows: VALIDATION.available_affinity_presets,
      initialValue: groqInitial.presetValue,
      openai_compatible: openaiCompatibleStep,
      commandcode: commandcodeStep,
      session_affinity: sessionAffinityStep,
      generic_cache: genericCacheStep,
      mistral: mistralStep,
      recommended_both: recommendedBothStep,
      custom: customStep,
      postedWhileChoosing: posts.length - presetPostsBefore,
      afterCustomValue: presetSelect.value,
    };
    // 8.93.0: after presets filled the form, Save posts exactly the values the
    // controls now show -- the same payload as choosing them by hand (the
    // payload schema is unchanged from 8.90.0).
    const beforePresetSave = posts.length;
    panel().querySelector(".pv-affinity-save").click();
    await wait(200);
    const presetSavePosted = posts.slice(beforePresetSave);

    // The mode option labels follow the configured names as you type.
    const groqHeaderInput = panel().querySelector(".pv-affinity-header-name");
    const groqBodyInput = panel().querySelector(".pv-affinity-body-key");
    groqHeaderInput.value = "X-My-Aff";
    groqHeaderInput.dispatchEvent(new window.Event("input", { bubbles: true }));
    groqBodyInput.value = "my_key";
    groqBodyInput.dispatchEvent(new window.Event("input", { bubbles: true }));
    const relabelled = Array.from(
      panel().querySelector(".pv-affinity-mode").options,
    ).map((o) => o.textContent);

    // The client-side refusal mirror stops a reserved name without a request.
    const beforeInvalid = posts.length;
    groqHeaderInput.value = "Authorization";
    groqHeaderInput.dispatchEvent(new window.Event("input", { bubbles: true }));
    panel().querySelector(".pv-affinity-save").click();
    await wait(120);
    const invalidRefusal = {
      message: readPanel().message,
      posted: posts.length - beforeInvalid,
      headerValue: groqHeaderInput.value,
    };

    // A valid save posts the whole policy and reports Saved.
    groqHeaderInput.value = "X-My-Aff+1";
    groqHeaderInput.dispatchEvent(new window.Event("input", { bubbles: true }));
    const modeSelect = panel().querySelector(".pv-affinity-mode");
    modeSelect.value = "both";
    const sessionInput = panel().querySelector(".pv-affinity-session-header");
    sessionInput.value = "x-session-id";
    const beforeSave = posts.length;
    panel().querySelector(".pv-affinity-save").click();
    await wait(200);
    const groqSaved = {
      message: readPanel().message,
      modeValue: readPanel().modeValue,
      headerValue: readPanel().headerValue,
      bodyValue: readPanel().bodyValue,
      sessionValue: readPanel().sessionValue,
      posted: posts.slice(beforeSave),
      fetchCalls: JSON.parse(JSON.stringify(posts)).length,
    };
    doc.getElementById("providerDetailClose").click();
    await wait(120);

    // ---- protected card (mistral) ----
    doc.querySelector('.pv-card[data-provider="mistral"] .pv-configure').click();
    if (!(await waitFor(() => panel()))) {
      return { scenarioError: "no cache-affinity panel on the mistral card" };
    }
    const mistralPanel = readPanel();
    doc.getElementById("providerDetailClose").click();
    await wait(120);

    // ---- Command Code's card: session header owned by its own setting ----
    doc.querySelector('.pv-card[data-provider="commandcode"] .pv-configure').click();
    if (!(await waitFor(() => panel()))) {
      return { scenarioError: "no cache-affinity panel on the commandcode card" };
    }
    const commandcodePanel = readPanel();
    // 8.90.0: the Command Code preset fills only the session-header input,
    // which on this card is disabled (owned by COMMANDCODE_SESSION_IDENTITY)
    // -- a disabled input is never written, and its mode is null so the mode
    // is untouched too.
    const ccPresetSelect = doc.querySelector("#providerDetailBody .affinity-preset-select");
    ccPresetSelect.value = "commandcode";
    ccPresetSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
    const ccSessionEl = doc.querySelector("#providerDetailBody .pv-affinity-session-header");
    const ccNoteEl = doc.querySelector("#providerDetailBody .affinity-preset-note");
    const ccModeEl = doc.querySelector("#providerDetailBody .pv-affinity-mode");
    const ccHeaderEl = doc.querySelector("#providerDetailBody .pv-affinity-header-name");
    const ccBodyEl = doc.querySelector("#providerDetailBody .pv-affinity-body-key");
    const commandcodeOwnedPreset = {
      sessionValue: ccSessionEl.value,
      sessionDisabled: Boolean(ccSessionEl.disabled),
      headerValue: ccHeaderEl.value,
      bodyValue: ccBodyEl.value,
      mode: ccModeEl.value,
      note: ccNoteEl.hidden ? "" : flat(ccNoteEl),
      noteSupport: ccNoteEl.hidden ? "" : ccNoteEl.dataset.affinityPresetSupport || "",
    };
    // 8.93.0: a cache-affinity preset on the Command Code card fills the mode
    // and the generic header/body names (editable there), while the owned
    // session input stays disabled and empty.
    const ccPostsBefore = posts.length;
    ccPresetSelect.value = "recommended_both";
    ccPresetSelect.dispatchEvent(new window.Event("change", { bubbles: true }));
    const commandcodeCachePreset = {
      mode: ccModeEl.value,
      headerValue: ccHeaderEl.value,
      bodyValue: ccBodyEl.value,
      sessionValue: ccSessionEl.value,
      sessionDisabled: Boolean(ccSessionEl.disabled),
      noteSupport: ccNoteEl.hidden ? "" : ccNoteEl.dataset.affinityPresetSupport || "",
      posted: posts.length - ccPostsBefore,
    };
    doc.getElementById("providerDetailClose").click();
    await wait(120);

    // ---- 8.93.0: every protected card ignores a preset selection ----
    // Each protected provider keeps its own dedicated mechanism: every generic
    // control is disabled, and even a change event dispatched on the disabled
    // preset selector writes no mode and no name (and posts nothing).
    const protectedPresetAttempts = {};
    for (const providerId of PROTECTED_PROVIDER_IDS) {
      const protectedCard = doc.querySelector(
        `.pv-card[data-provider="${providerId}"]`,
      );
      if (!protectedCard) {
        protectedPresetAttempts[providerId] = { missingCard: true };
        continue;
      }
      protectedCard.querySelector(".pv-configure").click();
      if (!(await waitFor(() => panel()))) {
        protectedPresetAttempts[providerId] = { missingPanel: true };
        continue;
      }
      const protectedNode = panel();
      const pMode = protectedNode.querySelector(".pv-affinity-mode");
      const pHeader = protectedNode.querySelector(".pv-affinity-header-name");
      const pBody = protectedNode.querySelector(".pv-affinity-body-key");
      const pSession = protectedNode.querySelector(".pv-affinity-session-header");
      const pIncoming = protectedNode.querySelector(".pv-affinity-incoming");
      const pPreset = protectedNode.querySelector(".affinity-preset-select");
      const pSave = protectedNode.querySelector(".pv-affinity-save");
      const protectedSnapshot = () => ({
        mode: pMode.value,
        header: pHeader.value,
        body: pBody.value,
        session: pSession.value,
        incoming: Boolean(pIncoming.checked),
      });
      const before = protectedSnapshot();
      const protectedPostsBefore = posts.length;
      let attempted = 0;
      presetOptionList
        .map((option) => option.value)
        .filter(Boolean)
        .forEach((presetId) => {
          pPreset.value = presetId;
          pPreset.dispatchEvent(new window.Event("change", { bubbles: true }));
          attempted += 1;
        });
      await wait(40);
      protectedPresetAttempts[providerId] = {
        modeDisabled: Boolean(pMode.disabled),
        headerDisabled: Boolean(pHeader.disabled),
        bodyDisabled: Boolean(pBody.disabled),
        sessionDisabled: Boolean(pSession.disabled),
        incomingDisabled: Boolean(pIncoming.disabled),
        saveDisabled: Boolean(pSave.disabled),
        presetDisabled: Boolean(pPreset.disabled),
        attempted,
        before,
        after: protectedSnapshot(),
        posted: posts.length - protectedPostsBefore,
      };
      doc.getElementById("providerDetailClose").click();
      await wait(120);
    }

    // ---- custom card through the dialog's own settings form (8.92.0) ----
    // "Add custom provider" opens the shared dialog in create mode: the form
    // is inside the dialog body -- no Edit button, no separate page-level form.
    const addButton = doc.getElementById("addCustomProviderButton");
    addButton.click();
    await wait(80);
    const form = doc.getElementById("customProviderForm");
    const modal = doc.getElementById("providerDetailModal");
    const submitButton = () => doc.getElementById("cpSubmitButton");
    const customFields = {
      dialogOpen: !modal.hidden,
      title: doc.getElementById("providerDetailTitle").textContent,
      subtitle: doc.getElementById("providerDetailSubtitle").textContent,
      formInsideDialog: Boolean(form && form.closest("#providerDetailBody")),
      apiKeyVisible:
        Boolean(doc.getElementById("cpApiKeyField")) &&
        !doc.getElementById("cpApiKeyField").hidden,
      apiKeyType: doc.getElementById("cpApiKey")
        ? doc.getElementById("cpApiKey").type
        : null,
      submitType: submitButton() ? submitButton().type : null,
      submitInForm: Boolean(
        form && submitButton() && submitButton().form === form,
      ),
      editButtonPresent: Boolean(doc.querySelector(".cp-edit")),
      hasHeaderName: Boolean(doc.getElementById("cpCacheAffinityHeaderName")),
      hasBodyKey: Boolean(doc.getElementById("cpCacheAffinityBodyKey")),
      hasSessionHeader: Boolean(doc.getElementById("cpCacheAffinitySessionHeader")),
      namesHelp: flat(doc.getElementById("desc-cpCacheAffinityNames")),
      hasPreset: Boolean(doc.getElementById("cpCacheAffinityPreset")),
      presetHelp: flat(doc.getElementById("desc-cpCacheAffinityPreset")),
      hasIncoming: Boolean(doc.getElementById("cpCacheAffinityIncoming")),
      incomingHelp: flat(doc.getElementById("desc-cpCacheAffinityIncoming")),
    };
    // 8.90.0: the custom form's preset selector uses the same shared helper.
    const cpPreset = doc.getElementById("cpCacheAffinityPreset");
    const cpPresetNote = doc.getElementById("cpCacheAffinityPresetNote");
    const cpHeaderEl = doc.getElementById("cpCacheAffinityHeaderName");
    const cpBodyEl = doc.getElementById("cpCacheAffinityBodyKey");
    const cpSessionEl = doc.getElementById("cpCacheAffinitySessionHeader");
    const cpModeEl = doc.getElementById("cpCacheAffinity");
    const customPresetInitial = cpPreset.value;
    cpHeaderEl.value = "X-Add-Keep";
    cpBodyEl.value = "add_keep_key";
    cpSessionEl.value = "x-add-session";
    cpModeEl.value = "header";
    const customPresetPostsBefore = posts.length;
    const pickCustomPreset = (id) => {
      cpPreset.value = id;
      cpPreset.dispatchEvent(new window.Event("change", { bubbles: true }));
      return {
        header: cpHeaderEl.value,
        body: cpBodyEl.value,
        session: cpSessionEl.value,
        mode: cpModeEl.value,
        note: cpPresetNote.hidden ? "" : flat(cpPresetNote),
        noteSupport: cpPresetNote.hidden
          ? ""
          : cpPresetNote.dataset.affinityPresetSupport || "",
        noteHidden: Boolean(cpPresetNote.hidden),
      };
    };
    const customPreset = {
      options: Array.from(cpPreset.options).map((o) => ({
        value: o.value,
        label: o.textContent,
      })),
      initialValue: customPresetInitial,
      openai_compatible: pickCustomPreset("openai_compatible"),
      generic_session: pickCustomPreset("generic_session"),
      mistral: pickCustomPreset("mistral"),
      custom: pickCustomPreset(""),
      postedWhileChoosing: posts.length - customPresetPostsBefore,
    };
    doc.getElementById("cpDisplayName").value = "New House";
    doc.getElementById("cpBaseUrl").value = "https://new.example/v1";
    doc.getElementById("cpApiKey").value = "sk-new-9999";
    doc.getElementById("cpCacheAffinity").value = "both";
    // 8.91.0: the custom form's incoming opt-in. Ticking it posts nothing;
    // Save carries it.
    const cpIncomingEl = doc.getElementById("cpCacheAffinityIncoming");
    const beforeCustomIncomingToggle = posts.length;
    cpIncomingEl.checked = true;
    cpIncomingEl.dispatchEvent(new window.Event("change", { bubbles: true }));
    await wait(80);
    const customIncomingToggle = {
      posted: posts.length - beforeCustomIncomingToggle,
      checked: cpIncomingEl.checked,
    };
    doc.getElementById("cpCacheAffinityHeaderName").value = "Authorization";
    doc.getElementById("cpCacheAffinityHeaderName").dispatchEvent(
      new window.Event("input", { bubbles: true }),
    );
    const beforeRefusedCreate = posts.length;
    // Save is the form's own submit button inside the dialog.
    submitButton().click();
    await wait(150);
    const customInvalidRefusal = {
      posted: posts.length - beforeRefusedCreate,
      message: flat(doc.getElementById("messageArea")),
      messageClass: doc.getElementById("messageArea").className,
      dialogStillOpen: !modal.hidden,
      formStillPresent: Boolean(doc.getElementById("customProviderForm")),
    };
    doc.getElementById("cpCacheAffinityHeaderName").value = "X-New-Aff";
    doc.getElementById("cpCacheAffinityHeaderName").dispatchEvent(
      new window.Event("input", { bubbles: true }),
    );
    doc.getElementById("cpCacheAffinityBodyKey").value = "new_key";
    doc.getElementById("cpCacheAffinitySessionHeader").value = "x-session-id";
    const beforeCreate = posts.length;
    submitButton().click();
    await wait(250);
    const customCreated = {
      posted: posts.slice(beforeCreate),
      dialogClosed: modal.hidden,
      formGone: doc.getElementById("customProviderForm") === null,
    };

    // Edit the existing custom card: opening the card IS the form now -- the
    // name inputs prefill from its policy with no Edit click in between.
    let cancelPreset = null;
    const houseCard = doc.querySelector('[data-custom-provider="custom_house"]');
    if (houseCard) {
      houseCard.click();
      await wait(150);
      const editPrefill = {
        dialogOpen: !modal.hidden,
        editButtonPresent: Boolean(doc.querySelector("#providerDetailBody .cp-edit")),
        apiKeyHidden: Boolean(doc.getElementById("cpApiKeyField").hidden),
        displayName: doc.getElementById("cpDisplayName").value,
        baseUrl: doc.getElementById("cpBaseUrl").value,
        rotation: doc.getElementById("cpRotation").value,
        mode: doc.getElementById("cpCacheAffinity").value,
        modeLabels: Array.from(doc.getElementById("cpCacheAffinity").options).map(
          (o) => o.textContent,
        ),
        headerName: doc.getElementById("cpCacheAffinityHeaderName").value,
        bodyKey: doc.getElementById("cpCacheAffinityBodyKey").value,
        sessionHeader: doc.getElementById("cpCacheAffinitySessionHeader").value,
        incoming: Boolean(doc.getElementById("cpCacheAffinityIncoming").checked),
      };
      // 8.90.0: a preset chosen in the edit panel changes only the fields its
      // row defines. 8.93.0: mistral also fills its mode ("both"); a following
      // cache preset moves the draft mode again (openai_compatible -> "body").
      // Cancelling and reopening the card shows the SAVED values, mode too.
      const editPreset = doc.getElementById("cpCacheAffinityPreset");
      const editNote = doc.getElementById("cpCacheAffinityPresetNote");
      const cancelPostsBefore = posts.length;
      editPreset.value = "mistral";
      editPreset.dispatchEvent(new window.Event("change", { bubbles: true }));
      const presetChosen = {
        header: doc.getElementById("cpCacheAffinityHeaderName").value,
        body: doc.getElementById("cpCacheAffinityBodyKey").value,
        session: doc.getElementById("cpCacheAffinitySessionHeader").value,
        mode: doc.getElementById("cpCacheAffinity").value,
        note: editNote.hidden ? "" : flat(editNote),
        noteSupport:
          editNote.hidden ? "" : editNote.dataset.affinityPresetSupport || "",
      };
      editPreset.value = "openai_compatible";
      editPreset.dispatchEvent(new window.Event("change", { bubbles: true }));
      const draftModeAfterOpenai = doc.getElementById("cpCacheAffinity").value;
      // Cancel discards: the dialog closes, its body is cleared and nothing
      // is posted; reopening the card draws the stored values.
      doc.getElementById("cpCancelButton").click();
      await wait(120);
      const cancelClosed = {
        dialogClosed: modal.hidden,
        bodyCleared: doc.getElementById("providerDetailBody").textContent === "",
        formGone: doc.getElementById("customProviderForm") === null,
      };
      houseCard.click();
      await wait(150);
      cancelPreset = {
        chosen: presetChosen,
        draftModeAfterOpenai,
        postedWhileChoosing: posts.length - cancelPostsBefore,
        cancelClosed,
        dialogOpenAfterReopen: !modal.hidden,
        afterCancel: {
          mode: doc.getElementById("cpCacheAffinity").value,
          headerName: doc.getElementById("cpCacheAffinityHeaderName").value,
          bodyKey: doc.getElementById("cpCacheAffinityBodyKey").value,
          sessionHeader: doc.getElementById("cpCacheAffinitySessionHeader").value,
          incoming: Boolean(doc.getElementById("cpCacheAffinityIncoming").checked),
          presetValue: doc.getElementById("cpCacheAffinityPreset").value,
          noteHidden: Boolean(doc.getElementById("cpCacheAffinityPresetNote").hidden),
        },
      };
      doc.getElementById("cpCacheAffinitySessionHeader").value = "";
      const beforePatch = posts.length;
      submitButton().click();
      await wait(250);
      const customPatched = {
        posted: posts.slice(beforePatch),
        prefill: editPrefill,
        dialogClosed: modal.hidden,
      };
      doc.getElementById("providerDetailClose").click();
      await wait(100);
      return {
        groqInitial,
        incomingToggle,
        relabelled,
        invalidRefusal,
        groqSaved,
        mistralPanel,
        commandcodePanel,
        commandcodeOwnedPreset,
        commandcodeCachePreset,
        protectedPresetAttempts,
        customFields,
        customIncomingToggle,
        customInvalidRefusal,
        customCreated,
        customPatched,
        presetSteps,
        presetSavePosted,
        customPreset,
        cancelPreset,
        cardDetails: typeof window.customProviderDetailsText === "function"
          ? window.customProviderDetailsText({
              key_count: 1,
              credential_rotation: "failover",
              model_count: 1,
              surfaces: ["chat_completions"],
              media_operations: [],
              cache_affinity: "both",
              cache_affinity_policy: { header_name: "X-Custom-Aff" },
            })
          : null,
        scriptErrors: scriptErrors.slice(),
        consoleErrors: consoleErrors.slice(),
      };
    }
    return {
      groqInitial,
      incomingToggle,
      relabelled,
      invalidRefusal,
      groqSaved,
      mistralPanel,
      commandcodePanel,
      commandcodeOwnedPreset,
      commandcodeCachePreset,
      protectedPresetAttempts,
      customFields,
      customIncomingToggle,
      customInvalidRefusal,
      customCreated,
      presetSteps,
      presetSavePosted,
      customPreset,
      cancelPreset,
      scriptErrors: scriptErrors.slice(),
      consoleErrors: consoleErrors.slice(),
    };
  }

  return { run };
}
