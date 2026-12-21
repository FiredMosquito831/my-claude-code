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

// 8.94.0 (UX-S3): cards that pin the saved-values -> preset derivation, the
// unmatched saved names, the case-insensitive session match and the
// /messages-only body rule.
const SYNTHETIC_CARDS = [
  {
    provider_id: "aff_saved_both",
    display_name: "Aff saved both",
    policy: policyBlock({
      provider_id: "aff_saved_both",
      mode: "both",
      header_name: "x-affinity",
      body_key: "prompt_cache_key",
      session_header: "X-Session-Id",
      incoming: true,
    }),
  },
  {
    provider_id: "aff_saved_body",
    display_name: "Aff saved body",
    policy: policyBlock({
      provider_id: "aff_saved_body",
      mode: "body",
    }),
  },
  {
    provider_id: "aff_off_names",
    display_name: "Aff off names",
    policy: policyBlock({
      provider_id: "aff_off_names",
      mode: "off",
      header_name: "X-Keep-Mine",
      body_key: "keep_key",
    }),
  },
  {
    provider_id: "aff_session_custom",
    display_name: "Aff session custom",
    policy: policyBlock({
      provider_id: "aff_session_custom",
      session_header: "x-my-session",
    }),
  },
  {
    provider_id: "aff_messages_only",
    display_name: "Aff messages only",
    policy: policyBlock({
      provider_id: "aff_messages_only",
      surfaces: ["messages"],
      surface_fields: { messages: ["header", "session"] },
      capabilities: {
        header: "supported",
        body: "unsupported",
        session: "supported",
      },
    }),
  },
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
      ...SYNTHETIC_CARDS.map((row) => ({
        key: `${row.provider_id.toUpperCase()}_API_KEY`,
        label: `${row.display_name} API key`,
        section: "providers",
        provider: row.provider_id,
        type: "text",
        value: `sk-${row.provider_id}-6666`,
        default: "",
        configured: true,
        secret: true,
        advanced: false,
        description: `${row.display_name} key.`,
        options: [],
      })),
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
      ...SYNTHETIC_CARDS.map((row) => ({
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
        cache_affinity_policy: row.policy,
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
    // 8.95.0 (UX-S4): a custom provider whose only served surface is Messages
    // (no body field is ever sent there — the built-in panel's C4 rule).
    {
      provider_id: "custom_messages_only",
      display_name: "Messages Only",
      base_url: "https://messages.example/v1",
      key_count: 1,
      masked_keys: ["sk-m…1111"],
      credential_rotation: "failover",
      proxy: null,
      enabled: true,
      model_count: 1,
      status: "configured",
      models: ["m-2"],
      added_at: "2026-11-25T00:00:00Z",
      reasoning_effort_enum: null,
      reasoning_dialect_label: "unknown (not probed)",
      surfaces: ["messages"],
      available_surfaces: [
        { value: "chat_completions", label: "Chat Completions (/chat/completions)" },
        { value: "responses", label: "Responses (/responses)" },
        { value: "messages", label: "Messages (/messages)" },
      ],
      media_operations: [],
      available_media_operations: [],
      cache_affinity: "off",
      available_cache_affinity_modes: [
        { value: "off", label: "Off (default)" },
        { value: "body", label: "Body only (prompt_cache_key)" },
        { value: "header", label: "Header only (x-affinity)" },
        { value: "both", label: "Both (prompt_cache_key + x-affinity)" },
      ],
      cache_affinity_policy: policyBlock({
        provider_id: "custom_messages_only",
        status: "unknown_unverified",
        status_label: "Support unverified",
        note: "Support unverified: the mechanism is wired through this custom host's Messages door, but whether this gateway uses or rejects these fields has not been verified.",
        mode: "off",
        surfaces: ["messages"],
        surface_fields: { messages: ["header", "session"] },
        capabilities: {
          header: "unknown_unverified",
          body: "unknown_unverified",
          session: "unknown_unverified",
        },
      }),
      auto_paused_refs: [],
      endpoint_summary: {
        publishes: [],
        can_speak: [{ value: "messages", label: "Messages" }],
        observed: [],
        surface_preference: null,
        face_text: "Speaks: Messages",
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

  function readSection(section) {
    if (!section) return null;
    const preset = section.querySelector(".affinity-preset-select");
    const presetNote = section.querySelector(".affinity-preset-note");
    const resolved = section.querySelector(".pv-affinity-resolved");
    const custom = section.querySelector(".pv-affinity-custom");
    const mode = section.querySelector(".pv-affinity-mode");
    const header = section.querySelector(".pv-affinity-header-name");
    const body = section.querySelector(".pv-affinity-body-key");
    const session = section.querySelector(".pv-affinity-session-header");
    const radios = Array.from(
      section.querySelectorAll("input.pv-affinity-mode-radio"),
    );
    const locked = section.querySelector(".pv-affinity-locked");
    const bodyNote = section.querySelector(".pv-affinity-body-note");
    return {
      present: true,
      title: flat(section.querySelector(".pv-affinity-section-title")),
      help: flat(section.querySelector(".pv-affinity-section-help")),
      presetPresent: Boolean(preset),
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
        presetNote && !presetNote.hidden && presetNote.dataset
          ? presetNote.dataset.affinityPresetSupport || ""
          : "",
      presetNoteHidden: presetNote ? Boolean(presetNote.hidden) : true,
      resolvedText: resolved ? flat(resolved) : "",
      resolvedHidden: resolved ? Boolean(resolved.hidden) : true,
      customHidden: custom ? Boolean(custom.hidden) : true,
      modeValue: mode ? mode.value : null,
      headerValue: header ? header.value : null,
      headerDisabled: Boolean(header && header.disabled),
      bodyValue: body ? body.value : null,
      bodyDisabled: Boolean(body && body.disabled),
      bodyNote: bodyNote && !bodyNote.hidden ? flat(bodyNote) : "",
      bodyNoteHidden: bodyNote ? Boolean(bodyNote.hidden) : true,
      sessionValue: session ? session.value : null,
      sessionDisabled: Boolean(session && session.disabled),
      radios: radios.map((radio) => ({
        value: radio.value,
        label: flat(
          radio.parentNode
            ? radio.parentNode.querySelector(".pv-affinity-radio-label")
            : null,
        ),
        checked: Boolean(radio.checked),
        disabled: Boolean(radio.disabled),
      })),
      locked: locked ? flat(locked) : "",
    };
  }

  function readPanel() {
    const node = panel();
    if (!node) return null;
    const save = node.querySelector(".pv-affinity-save");
    const incoming = node.querySelector(".pv-affinity-incoming");
    const summary = node.querySelector(".pv-affinity-summary");
    const blocked = node.querySelector(".pv-affinity-incoming-blocked");
    const details = node.querySelector(".pv-affinity-details");
    const sections = Array.from(node.querySelectorAll(".pv-affinity-section"));
    return {
      title: flat(node.querySelector(".pv-affinity-title")),
      chip: flat(node.querySelector(".pv-affinity-chip")),
      note: flat(node.querySelector(".pv-affinity-note")),
      saved: flat(node.querySelector(".pv-affinity-saved")),
      how: flat(node.querySelector(".pv-affinity-how")),
      sectionIds: sections.map((s) => s.dataset.affinitySection),
      cache: readSection(
        node.querySelector('[data-affinity-section="cache"]'),
      ),
      session: readSection(
        node.querySelector('[data-affinity-section="session"]'),
      ),
      incomingChecked: Boolean(incoming && incoming.checked),
      incomingDisabled: Boolean(incoming && incoming.disabled),
      incomingHelp: flat(node.querySelector(".pv-affinity-incoming-help")),
      incomingBlocked: flat(blocked),
      incomingBlockedHidden: blocked ? Boolean(blocked.hidden) : true,
      incomingHint: flat(node.querySelector(".pv-affinity-incoming-hint")),
      detailsTag: Boolean(details && details.tagName === "DETAILS"),
      detailsSummary:
        details && details.querySelector("summary")
          ? flat(details.querySelector("summary"))
          : "",
      summaryTitle: flat(node.querySelector(".pv-affinity-summary-title")),
      summaryLines: Array.from(
        node.querySelectorAll(".pv-affinity-summary-line"),
      ).map(flat),
      summaryAboveSave: Boolean(
        summary &&
          save &&
          summary.compareDocumentPosition(save) & 4,
      ),
      saveDisabled: Boolean(save && save.disabled),
      message: flat(node.querySelector(".pv-affinity-message")),
    };
  }

  // 8.95.0 (UX-S4): the custom-provider form's own two-section, preset-driven
  // affinity view (it keeps its own element ids; the DOM shape and wording
  // match the built-in panel above).
  const cpForm = () => doc.getElementById("customProviderForm");
  function readCpAffinitySection(section) {
    if (!section) return null;
    const preset = section.querySelector("select.affinity-preset-select");
    const presetNote = section.querySelector(".affinity-preset-note");
    const resolved = section.querySelector(".pv-affinity-resolved");
    const custom = section.querySelector(".pv-affinity-custom");
    const bodyNote = section.querySelector(".pv-affinity-body-note");
    return {
      present: true,
      title: flat(section.querySelector(".pv-affinity-section-title")),
      help: flat(section.querySelector(".pv-affinity-section-help")),
      presetPresent: Boolean(preset),
      presetId: preset ? preset.id : null,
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
        presetNote && !presetNote.hidden && presetNote.dataset
          ? presetNote.dataset.affinityPresetSupport || ""
          : "",
      presetNoteHidden: presetNote ? Boolean(presetNote.hidden) : true,
      resolvedText: resolved ? flat(resolved) : "",
      resolvedHidden: resolved ? Boolean(resolved.hidden) : true,
      customHidden: custom ? Boolean(custom.hidden) : true,
      bodyNote: bodyNote && !bodyNote.hidden ? flat(bodyNote) : "",
      bodyNoteHidden: bodyNote ? Boolean(bodyNote.hidden) : true,
    };
  }
  function readCpAffinity() {
    const form = cpForm();
    if (!form) return null;
    const mode = doc.getElementById("cpCacheAffinity");
    const header = doc.getElementById("cpCacheAffinityHeaderName");
    const body = doc.getElementById("cpCacheAffinityBodyKey");
    const session = doc.getElementById("cpCacheAffinitySessionHeader");
    const incoming = doc.getElementById("cpCacheAffinityIncoming");
    const blocked = form.querySelector(".pv-affinity-incoming-blocked");
    const summary = form.querySelector(".pv-affinity-summary");
    const saveButton = doc.getElementById("cpSubmitButton");
    const cacheSection = form.querySelector(
      'section.pv-affinity-section[data-affinity-section="cache"]',
    );
    const sessionSection = form.querySelector(
      'section.pv-affinity-section[data-affinity-section="session"]',
    );
    const cacheCustom = form.querySelector(".pv-affinity-cache-custom");
    return {
      sectionIds: Array.from(
        form.querySelectorAll("section.pv-affinity-section"),
      ).map((section) => section.dataset.affinitySection),
      cache: readCpAffinitySection(cacheSection),
      session: readCpAffinitySection(sessionSection),
      modePresent: Boolean(mode),
      modeEnabled: Boolean(mode && !mode.disabled),
      modeHidden: Boolean(cacheCustom && cacheCustom.hidden),
      modeValue: mode ? mode.value : null,
      modeOptions: mode
        ? Array.from(mode.options).map((option) => ({
            value: option.value,
            label: option.textContent,
            disabled: Boolean(option.disabled),
          }))
        : [],
      headerValue: header ? header.value : null,
      bodyValue: body ? body.value : null,
      bodyDisabled: Boolean(body && body.disabled),
      sessionDisabled: Boolean(session && session.disabled),
      sessionValue: session ? session.value : null,
      incomingChecked: Boolean(incoming && incoming.checked),
      incomingDisabled: Boolean(incoming && incoming.disabled),
      incomingBlocked: blocked && !blocked.hidden ? flat(blocked) : "",
      summaryTitle: flat(form.querySelector(".pv-affinity-summary-title")),
      summaryLines: Array.from(
        form.querySelectorAll(".pv-affinity-summary-line"),
      ).map(flat),
      summaryAboveSave: Boolean(
        summary && saveButton && summary.compareDocumentPosition(saveButton) & 4,
      ),
      sectionsAboveSummary: Boolean(
        cacheSection &&
          sessionSection &&
          summary &&
          sessionSection.compareDocumentPosition(summary) & 4,
      ),
    };
  }

  const cacheSelect = () =>
    panel().querySelector(
      '[data-affinity-section="cache"] .affinity-preset-select',
    );
  const sessionSelect = () =>
    panel().querySelector(
      '[data-affinity-section="session"] .affinity-preset-select',
    );
  const cacheHeaderInput = () =>
    panel().querySelector('[data-affinity-section="cache"] .pv-affinity-header-name');
  const cacheBodyInput = () =>
    panel().querySelector('[data-affinity-section="cache"] .pv-affinity-body-key');
  const sessionHeaderInput = () =>
    panel().querySelector(
      '[data-affinity-section="session"] .pv-affinity-session-header',
    );
  const pickCachePreset = (value) => {
    const select = cacheSelect();
    select.value = value;
    select.dispatchEvent(new window.Event("change", { bubbles: true }));
    return readPanel();
  };
  const pickSessionPreset = (value) => {
    const select = sessionSelect();
    select.value = value;
    select.dispatchEvent(new window.Event("change", { bubbles: true }));
    return readPanel();
  };
  const pickCacheRadio = (value) => {
    const radio = panel().querySelector(
      `[data-affinity-section="cache"] input.pv-affinity-mode-radio[value="${value}"]`,
    );
    radio.checked = true;
    radio.dispatchEvent(new window.Event("change", { bubbles: true }));
    return readPanel();
  };
  const typeCacheHeader = (value) => {
    const input = cacheHeaderInput();
    input.value = value;
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    return readPanel();
  };
  const typeCacheBody = (value) => {
    const input = cacheBodyInput();
    input.value = value;
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    return readPanel();
  };
  const typeSessionHeader = (value) => {
    const input = sessionHeaderInput();
    input.value = value;
    input.dispatchEvent(new window.Event("input", { bubbles: true }));
    return readPanel();
  };
  const toggleIncoming = (checked) => {
    const input = panel().querySelector(".pv-affinity-incoming");
    input.checked = checked;
    input.dispatchEvent(new window.Event("change", { bubbles: true }));
    return readPanel();
  };
  const openCard = async (providerId) => {
    const card = doc.querySelector(`.pv-card[data-provider="${providerId}"]`);
    if (!card) return { missingCard: true };
    card.querySelector(".pv-configure").click();
    if (!(await waitFor(() => panel()))) return { missingPanel: true };
    return { card };
  };
  const closeCard = async () => {
    doc.getElementById("providerDetailClose").click();
    await wait(120);
  };

  async function run({ scriptErrors, consoleErrors }) {
    const ready = await waitFor(
      () => doc.querySelector('.pv-card[data-provider="groq"]'),
    );
    if (!ready) {
      return { scenarioError: "no groq provider card" };
    }

    // ---- supported built-in card (groq): opens Off (default) / None (default)
    // with no custom inputs shown, incoming disabled while idle ----
    const groqOpen = await openCard("groq");
    if (groqOpen.missingCard) {
      return { scenarioError: "no groq provider card" };
    }
    if (groqOpen.missingPanel) {
      return { scenarioError: "no cache-affinity panel on the groq card" };
    }
    const groqInitial = readPanel();

    // 8.91.0/8.94.0: the incoming-session-preservation checkbox is disabled
    // while the draft is idle; ticking the disabled box posts nothing.
    const beforeIdleIncoming = posts.length;
    const idleIncomingTicked = toggleIncoming(true);
    const incomingIdleAttempt = {
      posted: posts.length - beforeIdleIncoming,
      disabled: idleIncomingTicked.incomingDisabled,
      summaryLines: idleIncomingTicked.summaryLines,
    };
    toggleIncoming(false);

    // ---- 8.94.0: section 1 preset-driven — a cache preset fills the mode and
    // the resolved names, shows its note + resolved read-out, never posts ----
    const cacheStepsBefore = posts.length;
    const recommendedBoth = pickCachePreset("recommended_both");
    const openaiCompatible = pickCachePreset("openai_compatible");
    const genericCache = pickCachePreset("generic_cache");
    const mistralBoth = pickCachePreset("mistral");
    const backToOff = pickCachePreset("");
    const toCustom = pickCachePreset("custom");
    const cacheSteps = {
      rows: VALIDATION.available_affinity_presets,
      recommended_both: recommendedBoth,
      openai_compatible: openaiCompatible,
      generic_cache: genericCache,
      mistral: mistralBoth,
      off: backToOff,
      custom: toCustom,
      postedWhileChoosing: posts.length - cacheStepsBefore,
    };

    // ---- Custom…: the mode radio group and the name inputs appear; the
    // radio labels follow the names typed; editing posts nothing ----
    const customBothRadio = pickCacheRadio("both");
    const afterHeaderType = typeCacheHeader("X-My-Aff");
    const relabelledHeader = afterHeaderType.cache.radios.map((r) => r.label);
    const afterBodyType = typeCacheBody("my_key");
    const relabelledBody = afterBodyType.cache.radios.map((r) => r.label);
    const customSteps = {
      radiosAtOpen: toCustom.cache.radios,
      bothRadio: customBothRadio,
      afterHeader: afterHeaderType,
      afterBody: afterBodyType,
      relabelledHeader,
      relabelledBody,
      postedWhileEditing: posts.length - cacheStepsBefore,
    };

    // Editing a control while a preset is selected flips the select to
    // Custom… with the values kept (spec §5 S4).
    pickCachePreset("recommended_both");
    const beforeCacheFlip = posts.length;
    const afterCacheFlip = typeCacheHeader("X-Edit-Flip");
    const cacheEditFlip = {
      cache: afterCacheFlip.cache,
      summaryLines: afterCacheFlip.summaryLines,
      posted: posts.length - beforeCacheFlip,
    };

    // The client-side refusal mirror stops a reserved name without a request.
    typeCacheHeader("Authorization");
    const beforeInvalid = posts.length;
    panel().querySelector(".pv-affinity-save").click();
    await wait(120);
    const invalidRefusal = {
      message: readPanel().message,
      posted: posts.length - beforeInvalid,
      headerValue: cacheHeaderInput().value,
    };
    typeCacheHeader("X-My-Aff+1");
    typeCacheBody("my_key");

    // ---- section 2 preset-driven: session presets fill the session header,
    // show note + resolved line, flip to Custom… when edited, never post ----
    const sessionStepsBefore = posts.length;
    const sessionNone = readPanel().session;
    const genericSession = pickSessionPreset("generic_session");
    const sessionAffinity = pickSessionPreset("session_affinity");
    const sessionNoneAgain = pickSessionPreset("");
    const sessionCustomOpen = pickSessionPreset("custom");
    const sessionTypedCustom = typeSessionHeader("x-my-session");
    const codexSession = pickSessionPreset("codex_session");
    const beforeSessionFlip = posts.length;
    const afterSessionFlip = typeSessionHeader("x-edit-session");
    const sessionEditFlip = {
      session: afterSessionFlip.session,
      summaryLines: afterSessionFlip.summaryLines,
      posted: posts.length - beforeSessionFlip,
    };
    const genericSessionAgain = pickSessionPreset("generic_session");
    const sessionSteps = {
      initialNone: sessionNone,
      generic_session: genericSession,
      session_affinity: sessionAffinity,
      none: sessionNoneAgain,
      custom: sessionCustomOpen,
      typedCustom: sessionTypedCustom,
      codex_session: codexSession,
      editFlip: sessionEditFlip,
      generic_session_again: genericSessionAgain,
      postedWhileChoosing: posts.length - sessionStepsBefore,
    };

    // Mode off with a session header set: the summary must not claim nothing
    // is sent (spec §5 S6).
    const offWithSession = pickCachePreset("");
    // Back to a Both draft: Custom…, the Both radio, the typed names.
    const backToCustom = pickCachePreset("custom");
    const backToBoth = pickCacheRadio("both");
    typeCacheHeader("X-My-Aff+1");
    typeCacheBody("my_key");

    // 8.91.0: ticking Preserve incoming session id (now enabled) posts nothing
    // and switches the summary's Value line to the incoming wording.
    const summaryBeforeIncoming = readPanel();
    const beforeIncomingToggle = posts.length;
    const incomingTicked = toggleIncoming(true);
    const incomingToggle = {
      posted: posts.length - beforeIncomingToggle,
      checked: incomingTicked.incomingChecked,
      disabled: incomingTicked.incomingDisabled,
      summaryLines: incomingTicked.summaryLines,
    };

    // Save posts exactly the values the controls show — the same payload as
    // choosing them by hand ({provider_id, mode, header_name, body_key,
    // session_header, incoming}); the saved line follows the stored policy.
    const summaryBeforeSave = readPanel();
    const beforeSave = posts.length;
    panel().querySelector(".pv-affinity-save").click();
    await wait(200);
    const afterSave = readPanel();
    const groqSaved = {
      message: afterSave.message,
      saved: afterSave.saved,
      summaryLines: afterSave.summaryLines,
      posted: posts.slice(beforeSave),
    };
    await closeCard();

    // ---- 8.94.0: every protected card stays read-only — every control
    // disabled, BOTH preset selects disabled, a preset selection writes
    // nothing and posts nothing ----
    const allPresetIds = [
      "",
      ...VALIDATION.available_affinity_presets.map((row) => row.id),
      "custom",
    ];
    const protectedCards = {};
    for (const providerId of PROTECTED_PROVIDER_IDS) {
      const opened = await openCard(providerId);
      if (opened.missingCard) {
        protectedCards[providerId] = { missingCard: true };
        continue;
      }
      if (opened.missingPanel) {
        protectedCards[providerId] = { missingPanel: true };
        continue;
      }
      const initial = readPanel();
      const node = panel();
      const pMode = node.querySelector(".pv-affinity-mode");
      const pHeader = node.querySelector(".pv-affinity-header-name");
      const pBody = node.querySelector(".pv-affinity-body-key");
      const pSession = node.querySelector(".pv-affinity-session-header");
      const pIncoming = node.querySelector(".pv-affinity-incoming");
      const pSave = node.querySelector(".pv-affinity-save");
      const selects = Array.from(node.querySelectorAll(".affinity-preset-select"));
      const snapshot = () => ({
        mode: pMode.value,
        header: pHeader.value,
        body: pBody.value,
        session: pSession.value,
        incoming: Boolean(pIncoming.checked),
      });
      const before = snapshot();
      const protectedPostsBefore = posts.length;
      let attempted = 0;
      // Any value that moves away from `before` after ONE attempt, recorded
      // immediately (a later attempt resetting it must not hide the write).
      const writes = [];
      selects.forEach((select, selectIndex) => {
        allPresetIds.forEach((presetId) => {
          select.value = presetId;
          select.dispatchEvent(new window.Event("change", { bubbles: true }));
          attempted += 1;
          const now = snapshot();
          if (JSON.stringify(now) !== JSON.stringify(before)) {
            writes.push(`${selectIndex}:${presetId}:${JSON.stringify(now)}`);
          }
        });
      });
      await wait(40);
      protectedCards[providerId] = {
        initial,
        selectCount: selects.length,
        allSelectsDisabled: selects.every((select) => Boolean(select.disabled)),
        modeDisabled: Boolean(pMode.disabled),
        headerDisabled: Boolean(pHeader.disabled),
        bodyDisabled: Boolean(pBody.disabled),
        sessionDisabled: Boolean(pSession.disabled),
        incomingDisabled: Boolean(pIncoming.disabled),
        saveDisabled: Boolean(pSave.disabled),
        attempted,
        writes,
        before,
        after: snapshot(),
        posted: posts.length - protectedPostsBefore,
      };
      await closeCard();
    }

    // ---- Command Code: session section locked, no session presets offered;
    // its saved custom header name derives Custom… in section 1 ----
    const ccOpen = await openCard("commandcode");
    if (ccOpen.missingCard) {
      return { scenarioError: "no commandcode provider card" };
    }
    if (ccOpen.missingPanel) {
      return { scenarioError: "no cache-affinity panel on the commandcode card" };
    }
    const commandcodeInitial = readPanel();
    const commandcodeSessionSelects = panel().querySelectorAll(
      '[data-affinity-section="session"] select',
    ).length;
    const commandcodeOptions = commandcodeInitial.cache.presetOptions;
    const ccPostsBefore = posts.length;
    const commandcodeAfterPreset = pickCachePreset("recommended_both");
    const commandcodeCachePreset = {
      after: commandcodeAfterPreset,
      sessionSelects: panel().querySelectorAll(
        '[data-affinity-section="session"] select',
      ).length,
      sessionLocked: panel().querySelector(
        '[data-affinity-section="session"] .pv-affinity-locked',
      )
        ? flat(
            panel().querySelector(
              '[data-affinity-section="session"] .pv-affinity-locked',
            ),
          )
        : "",
      posted: posts.length - ccPostsBefore,
    };
    await closeCard();

    // ---- saved-values → preset derivation (spec §5 S4) ----
    const derivationCards = {};
    for (const row of SYNTHETIC_CARDS) {
      if (row.provider_id === "aff_messages_only") continue;
      const opened = await openCard(row.provider_id);
      if (opened.missingCard || opened.missingPanel) {
        derivationCards[row.provider_id] = {
          missingCard: Boolean(opened.missingCard),
          missingPanel: Boolean(opened.missingPanel),
        };
        continue;
      }
      derivationCards[row.provider_id] = readPanel();
      await closeCard();
    }

    // ---- /messages-only card: body option disabled + one-liner; the summary
    // says the body field is never sent ----
    const moOpen = await openCard("aff_messages_only");
    if (moOpen.missingCard || moOpen.missingPanel) {
      return { scenarioError: "no aff_messages_only card or panel" };
    }
    const messagesOnlyOpen = readPanel();
    const moCustom = pickCachePreset("custom");
    const moPostsBefore = posts.length;
    const moBoth = pickCachePreset("recommended_both");
    const moHeader = pickCachePreset("generic_cache");
    const messagesOnly = {
      open: messagesOnlyOpen,
      custom: moCustom,
      recommended_both: moBoth,
      generic_cache: moHeader,
      posted: posts.length - moPostsBefore,
    };
    await closeCard();

    // ---- custom card through the dialog's own settings form (8.92.0; the
    // two-section preset-driven view since 8.95.0, spec §7 S4) ----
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
      hasSessionPreset: Boolean(doc.getElementById("cpSessionPreset")),
      sectionIds: Array.from(
        form.querySelectorAll("section.pv-affinity-section"),
      ).map((section) => section.dataset.affinitySection),
    };
    // 8.95.0 (UX-S4): the create form opens Off (default) / None (default),
    // never "Custom", with no custom inputs shown and the incoming opt-in
    // disabled while the draft is idle.
    const customOpen = readCpAffinity();
    const cpCachePresetEl = doc.getElementById("cpCacheAffinityPreset");
    const cpCacheNoteEl = doc.getElementById("cpCacheAffinityPresetNote");
    const cpSessionPresetEl = doc.getElementById("cpSessionPreset");
    const cpSessionNoteEl = doc.getElementById("cpSessionPresetNote");
    const cpHeaderEl = doc.getElementById("cpCacheAffinityHeaderName");
    const cpBodyEl = doc.getElementById("cpCacheAffinityBodyKey");
    const cpSessionEl = doc.getElementById("cpCacheAffinitySessionHeader");
    const cpModeEl = doc.getElementById("cpCacheAffinity");
    const cpIncomingEl = doc.getElementById("cpCacheAffinityIncoming");
    const customPresetInitial = {
      cacheValue: cpCachePresetEl.value,
      sessionValue: cpSessionPresetEl ? cpSessionPresetEl.value : null,
    };
    // A draft typed by hand first, so a preset choice is shown to replace the
    // WHOLE section (mode + resolved names), not just the fields it names.
    cpHeaderEl.value = "X-Add-Keep";
    cpBodyEl.value = "add_keep_key";
    cpSessionEl.value = "x-add-session";
    cpModeEl.value = "header";
    const customPresetPostsBefore = posts.length;
    const pickCpCachePreset = (value) => {
      cpCachePresetEl.value = value;
      cpCachePresetEl.dispatchEvent(new window.Event("change", { bubbles: true }));
      return readCpAffinity();
    };
    const pickCpSessionPreset = (value) => {
      cpSessionPresetEl.value = value;
      cpSessionPresetEl.dispatchEvent(new window.Event("change", { bubbles: true }));
      return readCpAffinity();
    };
    const customCachePresets = {
      options: Array.from(cpCachePresetEl.options).map((o) => ({
        value: o.value,
        label: o.textContent,
      })),
      recommended_both: pickCpCachePreset("recommended_both"),
      openai_compatible: pickCpCachePreset("openai_compatible"),
      generic_cache: pickCpCachePreset("generic_cache"),
      mistral: pickCpCachePreset("mistral"),
      off: pickCpCachePreset(""),
      custom: pickCpCachePreset("custom"),
    };
    // Editing a name while a preset is selected flips section 1's select to
    // Custom… with the values kept (spec §5 S4); nothing is posted.
    pickCpCachePreset("recommended_both");
    const cpCacheFlipBefore = posts.length;
    cpHeaderEl.value = "X-Edit-Flip";
    cpHeaderEl.dispatchEvent(new window.Event("input", { bubbles: true }));
    const customCacheEditFlip = {
      view: readCpAffinity(),
      posted: posts.length - cpCacheFlipBefore,
    };
    // Section 2: the session header preset select (None (default) / rows /
    // Custom…) fills only the session header and shows its resolved line.
    const customSessionPresets = {
      options: Array.from(cpSessionPresetEl.options).map((o) => ({
        value: o.value,
        label: o.textContent,
      })),
      generic_session: pickCpSessionPreset("generic_session"),
      session_affinity: pickCpSessionPreset("session_affinity"),
      none: pickCpSessionPreset(""),
      custom: pickCpSessionPreset("custom"),
      codex_session: pickCpSessionPreset("codex_session"),
    };
    // Editing the session header flips section 2 to Custom… with the value
    // kept.
    const cpSessionFlipBefore = posts.length;
    cpSessionEl.value = "x-edit-session";
    cpSessionEl.dispatchEvent(new window.Event("input", { bubbles: true }));
    const customSessionEditFlip = {
      view: readCpAffinity(),
      posted: posts.length - cpSessionFlipBefore,
    };
    // Off (cache) with a session header still set: the summary must never
    // claim nothing is sent (spec §5 S6), and the incoming opt-in is enabled
    // because the draft is not idle.
    pickCpSessionPreset("generic_session");
    const customOffWithSession = pickCpCachePreset("");
    // Idle again: Off (default) + no session header disables the incoming
    // opt-in; ticking it (even by dispatch) posts nothing and is not sent.
    const customIdle = pickCpSessionPreset("");
    const customIdlePostsBefore = posts.length;
    cpIncomingEl.checked = true;
    cpIncomingEl.dispatchEvent(new window.Event("change", { bubbles: true }));
    await wait(40);
    const customIncomingIdle = {
      view: readCpAffinity(),
      posted: posts.length - customIdlePostsBefore,
    };
    cpIncomingEl.checked = false;
    cpIncomingEl.dispatchEvent(new window.Event("change", { bubbles: true }));
    const customChoosingPosted = posts.length - customPresetPostsBefore;

    // The submit path after presets: pick a cache preset + a session preset,
    // edit two names by hand (each flips its section to Custom…), tick the
    // incoming opt-in, and Save -- the posted body is exactly what the old
    // manual form sent for the same choices (asserted literally in Python).
    doc.getElementById("cpDisplayName").value = "New House";
    doc.getElementById("cpBaseUrl").value = "https://new.example/v1";
    doc.getElementById("cpApiKey").value = "sk-new-9999";
    const customDraftBeforeSave = pickCpCachePreset("recommended_both");
    pickCpSessionPreset("generic_session");
    cpHeaderEl.value = "X-New-Aff";
    cpHeaderEl.dispatchEvent(new window.Event("input", { bubbles: true }));
    cpBodyEl.value = "new_key";
    cpBodyEl.dispatchEvent(new window.Event("input", { bubbles: true }));
    // 8.91.0: the custom form's incoming opt-in. Ticking it posts nothing;
    // Save carries it.
    const beforeCustomIncomingToggle = posts.length;
    cpIncomingEl.checked = true;
    cpIncomingEl.dispatchEvent(new window.Event("change", { bubbles: true }));
    await wait(80);
    const customIncomingToggle = {
      posted: posts.length - beforeCustomIncomingToggle,
      checked: cpIncomingEl.checked,
      view: readCpAffinity(),
    };
    // The client-side refusal mirror: a reserved name stops the submit before
    // any request is sent and the dialog stays open.
    cpHeaderEl.value = "Authorization";
    cpHeaderEl.dispatchEvent(new window.Event("input", { bubbles: true }));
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
    cpHeaderEl.value = "X-New-Aff";
    cpHeaderEl.dispatchEvent(new window.Event("input", { bubbles: true }));
    const customSummaryBeforeSave = readCpAffinity();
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
        cachePresetValue: doc.getElementById("cpCacheAffinityPreset").value,
        sessionPresetValue: doc.getElementById("cpSessionPreset").value,
        view: readCpAffinity(),
      };
      // 8.95.0: a saved policy that matches no preset shows Custom… with the
      // saved values visible; a cache preset fills its mode + names (mistral
      // -> both; a following openai_compatible -> body), the saved session
      // header untouched. Cancelling and reopening the card shows the SAVED
      // values, mode too.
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
          sessionPresetValue: doc.getElementById("cpSessionPreset").value,
          noteHidden: Boolean(doc.getElementById("cpCacheAffinityPresetNote").hidden),
          cacheCustomHidden: Boolean(
            doc.querySelector("#customProviderForm .pv-affinity-cache-custom")
              .hidden,
          ),
          cacheResolvedHidden: Boolean(
            doc.querySelector("#customProviderForm .pv-affinity-cache-resolved")
              .hidden,
          ),
        },
        afterCancelView: readCpAffinity(),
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
      // 8.95.0 (UX-S4): a /messages-only custom provider disables Body only and
      // Both (and the body field, with its one-liner) — the same rule as the
      // built-in panel — and the summary says the body field is never sent.
      const msgCard = doc.querySelector(
        '[data-custom-provider="custom_messages_only"]',
      );
      let customMessagesOnly = null;
      if (msgCard) {
        msgCard.click();
        await wait(150);
        const pickMsgCachePreset = (value) => {
          const el = doc.getElementById("cpCacheAffinityPreset");
          el.value = value;
          el.dispatchEvent(new window.Event("change", { bubbles: true }));
          return readCpAffinity();
        };
        const msgOpen = readCpAffinity();
        const msgPostsBefore = posts.length;
        const msgCustom = pickMsgCachePreset("custom");
        const msgBoth = pickMsgCachePreset("recommended_both");
        const msgHeader = pickMsgCachePreset("generic_cache");
        customMessagesOnly = {
          open: msgOpen,
          custom: msgCustom,
          recommended_both: msgBoth,
          generic_cache: msgHeader,
          posted: posts.length - msgPostsBefore,
        };
        doc.getElementById("providerDetailClose").click();
        await wait(100);
      }
      doc.getElementById("providerDetailClose").click();
      await wait(100);
      return {
        groqInitial,
        incomingIdleAttempt,
        cacheSteps,
        customSteps,
        cacheEditFlip,
        invalidRefusal,
        sessionSteps,
        offWithSession,
        backToCustom,
        backToBoth,
        incomingToggle,
        summaryBeforeIncoming,
        summaryBeforeSave,
        groqSaved,
        protectedCards,
        commandcodeInitial,
        commandcodeSessionSelects,
        commandcodeOptions,
        commandcodeCachePreset,
        derivationCards,
        messagesOnly,
        customFields,
        customOpen,
        customPresetInitial,
        customCachePresets,
        customCacheEditFlip,
        customSessionPresets,
        customSessionEditFlip,
        customOffWithSession,
        customIdle,
        customIncomingIdle,
        customChoosingPosted,
        customDraftBeforeSave,
        customIncomingToggle,
        customInvalidRefusal,
        customSummaryBeforeSave,
        customCreated,
        customPatched,
        customMessagesOnly,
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
      incomingIdleAttempt,
      cacheSteps,
      customSteps,
      cacheEditFlip,
      invalidRefusal,
      sessionSteps,
      offWithSession,
      backToCustom,
      backToBoth,
      incomingToggle,
      summaryBeforeIncoming,
      summaryBeforeSave,
      groqSaved,
      protectedCards,
      commandcodeInitial,
      commandcodeSessionSelects,
      commandcodeOptions,
      commandcodeCachePreset,
      derivationCards,
      messagesOnly,
      customFields,
      customOpen,
      customPresetInitial,
      customCachePresets,
      customCacheEditFlip,
      customSessionPresets,
      customSessionEditFlip,
      customOffWithSession,
      customIdle,
      customIncomingIdle,
      customChoosingPosted,
      customDraftBeforeSave,
      customIncomingToggle,
      customInvalidRefusal,
      customSummaryBeforeSave,
      customCreated,
      customPatched,
      customMessagesOnly,
      cancelPreset,
      scriptErrors: scriptErrors.slice(),
      consoleErrors: consoleErrors.slice(),
    };
  }

  return { run };
}
