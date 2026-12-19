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
    cache_affinity_validation: VALIDATION,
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
      hint: flat(node.querySelector(".pv-affinity-hint")),
      saveDisabled: Boolean(save && save.disabled),
      message: flat(node.querySelector(".pv-affinity-message")),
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
    doc.getElementById("providerDetailClose").click();
    await wait(120);

    // ---- custom card through the registry form ----
    const addButton = doc.getElementById("addCustomProviderButton");
    addButton.click();
    await wait(80);
    const form = doc.getElementById("customProviderForm");
    const customFields = {
      formVisible: !form.hidden,
      hasHeaderName: Boolean(doc.getElementById("cpCacheAffinityHeaderName")),
      hasBodyKey: Boolean(doc.getElementById("cpCacheAffinityBodyKey")),
      hasSessionHeader: Boolean(doc.getElementById("cpCacheAffinitySessionHeader")),
      namesHelp: flat(doc.getElementById("desc-cpCacheAffinityNames")),
    };
    doc.getElementById("cpDisplayName").value = "New House";
    doc.getElementById("cpBaseUrl").value = "https://new.example/v1";
    doc.getElementById("cpApiKey").value = "sk-new-9999";
    doc.getElementById("cpCacheAffinity").value = "both";
    doc.getElementById("cpCacheAffinityHeaderName").value = "Authorization";
    doc.getElementById("cpCacheAffinityHeaderName").dispatchEvent(
      new window.Event("input", { bubbles: true }),
    );
    const beforeRefusedCreate = posts.length;
    form.dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
    await wait(150);
    const customInvalidRefusal = {
      posted: posts.length - beforeRefusedCreate,
      message: flat(doc.getElementById("messageArea")),
      messageClass: doc.getElementById("messageArea").className,
      formStillOpen: !form.hidden,
    };
    doc.getElementById("cpCacheAffinityHeaderName").value = "X-New-Aff";
    doc.getElementById("cpCacheAffinityHeaderName").dispatchEvent(
      new window.Event("input", { bubbles: true }),
    );
    doc.getElementById("cpCacheAffinityBodyKey").value = "new_key";
    doc.getElementById("cpCacheAffinitySessionHeader").value = "x-session-id";
    const beforeCreate = posts.length;
    form.dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
    await wait(250);
    const customCreated = {
      posted: posts.slice(beforeCreate),
      formClosed: form.hidden,
    };

    // Edit the existing custom card: the name inputs prefill from its policy.
    const houseCard = doc.querySelector('[data-custom-provider="custom_house"]');
    if (houseCard) {
      houseCard.click();
      await wait(150);
      const editButton = doc.querySelector("#providerDetailBody .cp-edit");
      if (editButton) editButton.click();
      await wait(120);
      const editPrefill = {
        mode: doc.getElementById("cpCacheAffinity").value,
        modeLabels: Array.from(doc.getElementById("cpCacheAffinity").options).map(
          (o) => o.textContent,
        ),
        headerName: doc.getElementById("cpCacheAffinityHeaderName").value,
        bodyKey: doc.getElementById("cpCacheAffinityBodyKey").value,
        sessionHeader: doc.getElementById("cpCacheAffinitySessionHeader").value,
      };
      doc.getElementById("cpCacheAffinitySessionHeader").value = "";
      const beforePatch = posts.length;
      doc
        .getElementById("customProviderForm")
        .dispatchEvent(new window.Event("submit", { bubbles: true, cancelable: true }));
      await wait(250);
      const customPatched = {
        posted: posts.slice(beforePatch),
        prefill: editPrefill,
      };
      doc.getElementById("providerDetailClose").click();
      await wait(100);
      return {
        groqInitial,
        relabelled,
        invalidRefusal,
        groqSaved,
        mistralPanel,
        commandcodePanel,
        customFields,
        customInvalidRefusal,
        customCreated,
        customPatched,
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
      relabelled,
      invalidRefusal,
      groqSaved,
      mistralPanel,
      commandcodePanel,
      customFields,
      customInvalidRefusal,
      customCreated,
      scriptErrors: scriptErrors.slice(),
      consoleErrors: consoleErrors.slice(),
    };
  }

  return { run };
}
