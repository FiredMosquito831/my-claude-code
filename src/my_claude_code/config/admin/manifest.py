"""Admin configuration manifest."""

from collections.abc import Iterable
from dataclasses import replace

from my_claude_code.config.constants import (
    ADMIN_DENSITY_DEFAULT,
    ADMIN_DESIGN_DEFAULT,
    ADMIN_MODE_DEFAULT,
    ADMIN_THEME_DEFAULT,
    PROMPT_CACHE_TTL_CLIENT,
    PROMPT_CACHE_TTL_INHERIT,
    PROMPT_CACHE_TTL_MAX_MINUTES,
    PROMPT_CACHE_TTL_MIN_MINUTES,
    REASONING_ADAPTIVE_DEFAULT,
    USAGE_LAYOUT_DEFAULT,
)
from my_claude_code.config.limits import describe_range, range_for
from my_claude_code.config.reasoning import (
    ROOT_REASONING_PREFERENCES,
    ROUTE_REASONING_PREFERENCES,
    ReasoningPreference,
)
from my_claude_code.config.settings import Settings

# Spec types live in the neutral .spec module so catalog-derived generators
# (provider_manifest, websearch_manifest) can use them without import cycles;
# they remain importable from here for existing consumers.
from .provider_manifest import provider_field_specs
from .spec import ConfigFieldSpec, ConfigOptionSpec, ConfigSectionSpec, FieldType
from .websearch_manifest import websearch_field_specs

__all__ = [
    "ConfigFieldSpec",
    "ConfigOptionSpec",
    "ConfigSectionSpec",
    "FieldType",
]


def _prompt_cache_ttl_options(*, tier: bool) -> tuple[ConfigOptionSpec, ...]:
    """``client`` (and ``inherit`` on a tier), then every whole minute 1-60."""

    words = (
        (ConfigOptionSpec(PROMPT_CACHE_TTL_INHERIT, "Inherit"),) if tier else ()
    ) + (ConfigOptionSpec(PROMPT_CACHE_TTL_CLIENT, "From client"),)
    minutes = tuple(
        ConfigOptionSpec(str(value), f"{value} min")
        for value in range(
            PROMPT_CACHE_TTL_MIN_MINUTES, PROMPT_CACHE_TTL_MAX_MINUTES + 1
        )
    )
    return words + minutes


#: What every prompt-cache lifetime field says about the rule it follows. The
#: per-host lifetimes are the declared table's (``config/prompt_cache_lifetimes``).
_PROMPT_CACHE_TTL_RULE = (
    "A number is never sent as a number: it is adapted to the lifetimes the "
    "destination host accepts -- the shortest that is at least the minutes "
    "asked for, else the host's longest. Anthropic (the Claude API and the "
    "Claude subscription) keeps a cache for 5 min or 1 h, so 1-5 sends 5 min "
    "and 6-60 sends 1 h; a cache write costs 1.25x input at 5 min and 2x at "
    "1 h. Claude models on OpenRouter take the same two, sent as one "
    "top-level cache marker (caching starts there only when this is set); "
    "Azure OpenAI takes its retention word, in_memory for 1-5 and 24h for "
    "6-60. The ChatGPT subscription, Gemini, Vertex, DeepSeek, Nous Portal, "
    "OpenCode Zen and Go, NVIDIA NIM, Agnes, B.AI, HyperCharm and OpenRouter's "
    "other models cache automatically and get nothing. A host that refuses a "
    "lifetime is remembered on the Models page and sent its next accepted one."
)


def _tier_prompt_cache_ttl_help(tier_label: str) -> str:
    return (
        f"Prompt cache lifetime MCC asks for on the {tier_label} tier. Inherit "
        "keeps the Default Prompt Cache Lifetime, From client forwards the "
        "client's own cache_control lifetimes untouched, and 1-60 minutes "
        f"replaces them. {_PROMPT_CACHE_TTL_RULE}"
    )


def _reasoning_options(
    preferences: tuple[ReasoningPreference, ...],
) -> tuple[ConfigOptionSpec, ...]:
    labels = {
        ReasoningPreference.INHERIT: "Inherit",
        ReasoningPreference.OFF: "Off",
        ReasoningPreference.CLIENT: "From client",
        ReasoningPreference.ADAPTIVE: "Adaptive",
        ReasoningPreference.MINIMAL: "Minimal",
        ReasoningPreference.LOW: "Low",
        ReasoningPreference.MEDIUM: "Medium",
        ReasoningPreference.HIGH: "High",
        ReasoningPreference.XHIGH: "X-High",
        ReasoningPreference.MAX: "Max",
    }
    return tuple(
        ConfigOptionSpec(preference.value, labels[preference])
        for preference in preferences
    )


# One shared option list, so the three rules cannot drift apart.
_TRIM_MODE_OPTIONS: tuple[ConfigOptionSpec, ...] = (
    ConfigOptionSpec("off", "Off"),
    ConfigOptionSpec("observe", "Observe"),
    ConfigOptionSpec("on", "On"),
)

_TRIM_MODE_HELP = (
    "Off leaves every {tool} result untouched. Observe measures what would "
    "have been removed and records it, changing nothing on the wire -- run a "
    "rule here first and read the numbers before trusting it. On performs the "
    "elision and marks it inline. Requires the master switch above."
)


SECTIONS: tuple[ConfigSectionSpec, ...] = (
    ConfigSectionSpec(
        "providers",
        "Providers",
        "Provider keys, local endpoints, and proxy settings.",
    ),
    ConfigSectionSpec(
        "models",
        "Model Routing",
        "Where each Claude tier sends its requests, and what covers it when "
        "that model cannot.",
    ),
    ConfigSectionSpec(
        "reasoning",
        "Reasoning",
        "Client reasoning policy and route-specific overrides.",
    ),
    ConfigSectionSpec(
        "runtime",
        "Runtime",
        "Server API token, rate limits, timeouts, and process settings.",
    ),
    ConfigSectionSpec(
        "messaging",
        "Messaging",
        "Discord, Telegram, CLI workspace, and session settings.",
    ),
    ConfigSectionSpec(
        "voice",
        "Voice",
        "Voice note transcription settings.",
    ),
    ConfigSectionSpec(
        "web_tools",
        "Web Tools",
        "Local Anthropic web_search and web_fetch behavior.",
    ),
    ConfigSectionSpec(
        "websearch",
        "Web Search",
        "Web search provider selection, API keys, and key rotation.",
    ),
    # After `websearch` rather than between it and `web_tools`: those two are
    # adjacent by contract (`test_websearch_section_follows_web_tools_section`)
    # because one is the local tool and the other is what serves it.
    ConfigSectionSpec(
        "catalogue",
        "Model catalogue & learned facts",
        "Where model capabilities come from when the provider does not "
        "publish them, how long that answer is kept, and how long a fact MCC "
        "learned from a rejection stays applicable. Nothing here is on the "
        "request path: a refresh that does not land leaves the last good "
        "answer in place.",
    ),
    ConfigSectionSpec(
        "optimizer",
        "Tool-result trimming",
        "Shortens large Read, Grep and Glob results before they reach the "
        "model. This is the only feature in MCC that changes what the model is "
        "allowed to see, and it is off by default. The local rules above cost "
        "the model nothing; these controls do.",
    ),
    ConfigSectionSpec(
        "budgets",
        "Output & thinking budgets",
        "How many tokens one answer may be, and how they are split between "
        "thinking and the answer. A per-model limit published by the provider "
        "always wins over anything here. One bound is not on this card: "
        "NVIDIA NIM carries its own max_tokens in the nested NIM settings, and "
        "where it is set it lowers whatever this card resolved, for NIM "
        "routes only.",
    ),
    ConfigSectionSpec(
        "deadlines",
        "Deadlines",
        "How long one model may hold a request before the chain moves on. "
        "Every deadline here ships at 0, meaning no limit: out of the box "
        "MCC never ends a silent or stalled upstream itself, and the "
        "fallback chain moves only on an error the provider returns. The "
        "silent-attempt floor is the exception, and is not a deadline: it "
        "ends nothing, it only bounds how small a slice of the total budget "
        "one model may be cut to, and with the budget at 0 it does nothing "
        "either. Set the ones you want and the readout below this grid "
        "computes what each model on your own routes actually gets.",
    ),
    ConfigSectionSpec(
        "stream_keepalive",
        "Stream keepalive",
        "What MCC writes to a streaming client while nothing is coming from "
        "the model -- before the first frame, or after a model that has "
        "started goes quiet. It writes a frame the client's protocol defines "
        "as meaningless, so an idle timer that counts bytes does not decide "
        "the model is dead. It changes no deadline and ends nothing: how long "
        "MCC waits for a model is still the Deadlines card above. Every other "
        "byte of the answer is identical with it on or off.",
    ),
    ConfigSectionSpec(
        "benching",
        "Chain benching",
        "Whether a model that keeps failing is skipped for a while, and on "
        "what evidence. With benching off, every control in this card is "
        "inert and a failing model is retried at every request.",
    ),
    ConfigSectionSpec(
        "provider_retries",
        "Provider retries & throughput",
        "How hard one model is retried, and how fast requests are allowed to "
        "leave, before the fallback chain is used at all.",
    ),
    ConfigSectionSpec(
        "credential_health",
        "Credential health",
        "What one API key's failures cost it, and how long it sits out. A rate "
        "limit is scoped to the model it happened on unless several models are "
        "limited on the same key. "
        "Rotation policy is per pool and lives on each provider's card.",
    ),
    ConfigSectionSpec(
        "cost",
        "Cost estimation",
        "What each request cost, and who said so. The ladder is the one every "
        "other model fact walks: the host's own reported figure first, then "
        "this provider's models.dev bucket, then LiteLLM's price map if you "
        "turn it on, then a cross-provider vote. A request nothing prices is "
        "stored as not priced and shown as a dash, never as $0.00, which "
        "would be a claim it was free. Reported and estimated amounts are "
        "shown side by side on every card and are never added together.",
    ),
    ConfigSectionSpec(
        "request_log",
        "Request log storage",
        "What the request log keeps, and therefore what the tables above and "
        "content search can ever show you. Every field here is read at "
        "startup.",
    ),
    ConfigSectionSpec(
        "desktop",
        "Desktop",
        "Tray/window timing and sizing for mcc-desktop. mcc-desktop is a "
        "separate process from the server and reads these once, at launch -- "
        "a change here applies to the next mcc-desktop start, not to a tray "
        "already running.",
    ),
    ConfigSectionSpec(
        "loop_health",
        "Server responsiveness",
        "How the server measures whether it is keeping up, and when it starts "
        "telling callers so. A long admin gesture -- a bulk proxy add, a "
        "provider refresh -- can hold the server's one event loop for seconds "
        "at a time. While it does, /health answers with x-mcc-busy: 1 and says "
        'since when and why, so the desktop app paints "working" instead of '
        "deciding the server is gone. Neither number changes what the server "
        "does; they change what it is able to say about it.",
    ),
    ConfigSectionSpec(
        "diagnostics",
        "Diagnostics",
        "Logging and debugging flags. The log level decides how much the "
        "server writes at all; the flags below add specific payloads to it.",
        advanced=True,
    ),
    # 7.99.0: on the Coding agents page, under the cards whose Add / Remove
    # MCP server buttons write it.
    ConfigSectionSpec(
        "mcp_media",
        "MCC media server (MCP)",
        "Which coding agents get MCC's media server, mcc-mcp: tools for the "
        "media rails you filled in, so an agent can make pictures, speech, "
        "transcripts and video itself. The buttons on each agent card above "
        "write this list; nothing else reads it, and an empty list adds the "
        "server nowhere.",
    ),
    ConfigSectionSpec(
        "remote_control",
        "Remote Control",
        "Browser-native mobile and desktop session hub (/rc), pairing "
        "authentication, workspace root allowlist, and Tailscale / Cloudflare "
        "Tunnel configuration. Off by default; /admin remains strictly "
        "physical-loopback-only regardless of tunnel mode.",
    ),
    ConfigSectionSpec(
        "appearance",
        "Dashboard appearance",
        "What this dashboard looks like: the design, the colour theme and its "
        "light or dark mode, and how tightly the settings pages are packed. "
        "These are the MACHINE defaults — what a browser opens on before "
        "anybody has chosen for themselves. The dashboard also remembers a "
        "per-browser choice, and that one always wins: a reader who has "
        "picked their own theme keeps it whatever this says. Nothing here "
        "touches a request, a provider or a model; the page reads these and "
        "nothing else does.",
    ),
)


_NON_PROVIDER_FIELDS: tuple[ConfigFieldSpec, ...] = (
    ConfigFieldSpec(
        "MODEL",
        "Default Model",
        "models",
        "model",
        settings_attr="model",
        default="nvidia_nim/nvidia/nemotron-3-super-120b-a12b",
        description=(
            "The provider/model ref every request lands on when its tier names no "
            "override of its own, e.g. groq/llama-3.3-70b. Changing it moves all unrouted "
            "traffic at once, for every connected client."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_FALLBACKS",
        "Default Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_fallbacks",
        description=(
            "Ordered provider/model refs tried, left to right, after MODEL fails, is "
            "paused or is benched, for any tier with no override of its own. Each entry "
            "costs one attempt and its own deadline, so a long chain buys an answer with "
            "latency. Empty means one attempt and the upstream error goes back to the "
            "client."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_PAUSED",
        "Default Route Paused Models",
        "models",
        "text",
        settings_attr="model_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_MYTHOS",
        "Mythos Override",
        "models",
        "optional_model",
        settings_attr="model_mythos",
        description=(
            "Model serving requests Claude Code routes to Mythos. Leave it None and the "
            "Mythos tier uses the Default Model and the Default Fallback Chain; set it "
            "and this tier uses only its own model and its own chain -- the two are never "
            "merged. A fresh install (7.78.0+) starts this tier on "
            "opencode/muse-spark-1.3-contributor-free, OpenCode Zen's free model, "
            "which needs no key; an install from before keeps what its settings "
            "file says, and a blank line still means the Default Model."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_MYTHOS_FALLBACKS",
        "Mythos Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_mythos_fallbacks",
        description=(
            "Ordered provider/model refs tried, left to right, after the Mythos override "
            "fails, is paused or is benched. Each entry costs one attempt and its own "
            "deadline. Only used when the Mythos override is set: an unset tier falls to "
            "MODEL and MODEL_FALLBACKS instead."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_MYTHOS_PAUSED",
        "Mythos Paused Models",
        "models",
        "text",
        settings_attr="model_mythos_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_FABLE",
        "Fable Override",
        "models",
        "optional_model",
        settings_attr="model_fable",
        description=(
            "Model serving requests Claude Code routes to Fable. Leave it None and the "
            "Fable tier uses the Default Model and the Default Fallback Chain; set it and "
            "this tier uses only its own model and its own chain -- the two are never "
            "merged. A fresh install (7.78.0+) starts this tier on "
            "opencode/muse-spark-1.3-contributor-free, OpenCode Zen's free model, "
            "which needs no key; an install from before keeps what its settings "
            "file says, and a blank line still means the Default Model."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_FABLE_FALLBACKS",
        "Fable Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_fable_fallbacks",
        description=(
            "Ordered provider/model refs tried, left to right, after the Fable override "
            "fails, is paused or is benched. Each entry costs one attempt and its own "
            "deadline. Only used when the Fable override is set: an unset tier falls to "
            "MODEL and MODEL_FALLBACKS instead."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_FABLE_PAUSED",
        "Fable Paused Models",
        "models",
        "text",
        settings_attr="model_fable_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_OPUS",
        "Opus Override",
        "models",
        "optional_model",
        settings_attr="model_opus",
        description=(
            "Model serving requests Claude Code routes to Opus. Leave it None and the "
            "Opus tier uses the Default Model and the Default Fallback Chain; set it and "
            "this tier uses only its own model and its own chain -- the two are never "
            "merged. A fresh install (7.78.0+) starts this tier on "
            "opencode/muse-spark-1.3-contributor-free, OpenCode Zen's free model, "
            "which needs no key; an install from before keeps what its settings "
            "file says, and a blank line still means the Default Model."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_OPUS_FALLBACKS",
        "Opus Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_opus_fallbacks",
        description=(
            "Ordered provider/model refs tried, left to right, after the Opus override "
            "fails, is paused or is benched. Each entry costs one attempt and its own "
            "deadline. Only used when the Opus override is set: an unset tier falls to "
            "MODEL and MODEL_FALLBACKS instead."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_OPUS_PAUSED",
        "Opus Paused Models",
        "models",
        "text",
        settings_attr="model_opus_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_SONNET",
        "Sonnet Override",
        "models",
        "optional_model",
        settings_attr="model_sonnet",
        description=(
            "Model serving requests Claude Code routes to Sonnet. Leave it None and the "
            "Sonnet tier uses the Default Model and the Default Fallback Chain; set it "
            "and this tier uses only its own model and its own chain -- the two are never "
            "merged. A fresh install (7.78.0+) starts this tier on "
            "opencode/muse-spark-1.3-contributor-free, OpenCode Zen's free model, "
            "which needs no key; an install from before keeps what its settings "
            "file says, and a blank line still means the Default Model."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_SONNET_FALLBACKS",
        "Sonnet Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_sonnet_fallbacks",
        description=(
            "Ordered provider/model refs tried, left to right, after the Sonnet override "
            "fails, is paused or is benched. Each entry costs one attempt and its own "
            "deadline. Only used when the Sonnet override is set: an unset tier falls to "
            "MODEL and MODEL_FALLBACKS instead."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_SONNET_PAUSED",
        "Sonnet Paused Models",
        "models",
        "text",
        settings_attr="model_sonnet_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_HAIKU",
        "Haiku Override",
        "models",
        "optional_model",
        settings_attr="model_haiku",
        description=(
            "Model serving requests Claude Code routes to Haiku. Leave it None and the "
            "Haiku tier uses the Default Model and the Default Fallback Chain; set it and "
            "this tier uses only its own model and its own chain -- the two are never "
            "merged."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_HAIKU_FALLBACKS",
        "Haiku Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_haiku_fallbacks",
        description=(
            "Ordered provider/model refs tried, left to right, after the Haiku override "
            "fails, is paused or is benched. Each entry costs one attempt and its own "
            "deadline. Only used when the Haiku override is set: an unset tier falls to "
            "MODEL and MODEL_FALLBACKS instead."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_HAIKU_PAUSED",
        "Haiku Paused Models",
        "models",
        "text",
        settings_attr="model_haiku_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_VISION",
        "Vision Adapter",
        "models",
        "optional_model",
        settings_attr="model_vision",
        description=(
            "Model that handles a request carrying an image when the routed model cannot "
            "take one. In route mode the whole request is diverted here; in describe mode "
            "each image is sent here alone and its description replaces the image. None "
            "leaves an image request on the routed model, which is where it fails."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_VISION_FALLBACKS",
        "Vision Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_vision_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_VISION fails, is paused or is "
            "benched. The vision adapter has its own chain and its own deadline, so a "
            "blind fallback model is never asked to read a picture."
        ),
    ),
    ConfigFieldSpec(
        "VISION_ADAPTER_MODE",
        "Vision Adapter Mode",
        "models",
        "select",
        settings_attr="vision_adapter_mode",
        default="route",
        options=(
            ConfigOptionSpec("route", "Send the request to the vision model"),
            ConfigOptionSpec("describe", "Describe the image, keep the model"),
        ),
        description=(
            "What the adapter does when a request carries an image and the "
            "model its tier picked is published as unable to read one. Route "
            "hands the whole request to the vision model, so the vision model "
            "answers -- that is what every release before 6.51.0 did, and it "
            "is still the default. Describe asks the vision model what each "
            "picture shows, puts its answer in the picture's place, and lets "
            "the model the tier actually picked answer the question. Pick "
            "describe when your coding model is fast, cheap and blind and the "
            "screenshot is context rather than the question; pick route when "
            "the picture is the question. Descriptions are cached against the "
            "image itself, so a screenshot re-sent every turn is described "
            "once."
        ),
    ),
    ConfigFieldSpec(
        "DESCRIBE_CONCURRENCY",
        "Images described at once",
        "models",
        "number",
        settings_attr="describe_concurrency",
        default="3",
        advanced=True,
        minimum=1,
        maximum=64,
        description=(
            "How many pictures of one request describe mode has in flight at "
            "the same time. Only the setting above, on describe, reads it. "
            "Three is what MCC has always used: concurrency is what keeps a "
            "five-screenshot turn from costing five round trips in series, "
            "and the bound is what keeps it from opening five upstream "
            "connections on a vision provider that meters by concurrency. Set "
            "1 to describe them strictly one after another."
        ),
    ),
    ConfigFieldSpec(
        "MODELS_DEV_CACHE_TTL_SECONDS",
        "models.dev catalogue freshness (seconds)",
        "catalogue",
        "number",
        settings_attr="models_dev_cache_ttl_seconds",
        default="86400",
        restart_required=False,
        advanced=True,
        minimum=0,
        maximum=31536000,
        description=(
            "How long the models.dev catalogue on disk is treated as current. "
            "A day is what MCC has always used. Past it the next refresh "
            "revalidates with the ETag models.dev served, so an unchanged "
            "catalogue costs one conditional request rather than 4.4 MB, and "
            "a stale copy is still used while that runs -- nothing is ever "
            "deleted for being old. Lower it to pick up a newly published "
            "model sooner; 0 revalidates on every pass."
        ),
    ),
    ConfigFieldSpec(
        "MODELS_DEV_FETCH_TIMEOUT_SECONDS",
        "models.dev fetch timeout (seconds)",
        "catalogue",
        "number",
        settings_attr="models_dev_fetch_timeout_seconds",
        default="10",
        restart_required=False,
        advanced=True,
        minimum=1,
        maximum=300,
        description=(
            "How long one fetch of the models.dev catalogue may take before "
            "that pass is written off. Ten seconds, unchanged. The catalogue "
            "is never on the request path, so the honest failure is 'this "
            "pass did not land' rather than a long wait -- the copy already "
            "on disk goes on being used. Raise it on a slow link."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_METADATA_OPENROUTER_LIVE",
        "Use OpenRouter's live model list for every provider",
        "catalogue",
        "boolean",
        settings_attr="model_metadata_openrouter_live",
        default="true",
        restart_required=False,
        affects_providers=False,
        description=(
            "Reads OpenRouter's own public model list as one more rung of the "
            "metadata ladder for every provider, matched by model name. It "
            "fills what a model accepts and produces (so its kind), image "
            "input, reasoning and tool support ahead of models.dev's copy for "
            "providers models.dev does not describe, and only gaps for those "
            "it does; window, output limit and prices only where nothing else "
            "said. It adds a description, a knowledge cutoff and the day "
            "OpenRouter listed the model. Shown on the Models page and in the "
            "agent catalogues; routing, output caps and reasoning never read "
            "it. Fetched in the background at the models.dev catalogue's "
            "freshness, through the OpenRouter proxy chain. Off: no fetch, and "
            "nothing changes from before the rung existed."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_METADATA_LITELLM_ENABLED",
        "Use LiteLLM's model map for metadata",
        "catalogue",
        "boolean",
        settings_attr="model_metadata_litellm_enabled",
        default="true",
        restart_required=False,
        affects_providers=False,
        description=(
            "Reads LiteLLM's model_prices_and_context_window.json as a "
            "metadata rung sitting after your provider's own list and its "
            "models.dev bucket, and before OpenRouter's reference list and "
            "cross-provider voting. Decoupled from COST_SOURCE_LITELLM_ENABLED: "
            "both share one cached download, and leaving billing off while "
            "this is on never alters request pricing. Supplies capabilities, "
            "token limits, lifecycle metadata, reasoning fields, dialect hints "
            "and structured extended pricing sidecars for the Models page and "
            "catalogues; routing never reads them. Applies without a restart."
        ),
    ),
    ConfigFieldSpec(
        "STATED_FACT_TTL_SECONDS",
        "Stated fact lifetime (seconds)",
        "catalogue",
        "number",
        settings_attr="stated_fact_ttl_seconds",
        default="2592000",
        restart_required=False,
        advanced=True,
        minimum=60,
        maximum=31536000,
        description=(
            "How long a fact the host stated in its own words -- an output "
            "cap, an effort enum, a tool-name length -- stays applicable. "
            "Thirty days, unchanged. Past it the fact is still shown on the "
            "Models page, marked stale, and simply not applied, so the next "
            "real request re-pays one rejection and the row becomes fresh "
            "again. Nothing is ever deleted for expiring. Read per fact, so a "
            "change here applies without a restart."
        ),
    ),
    ConfigFieldSpec(
        "INFERRED_FACT_TTL_SECONDS",
        "Inferred fact lifetime (seconds)",
        "catalogue",
        "number",
        settings_attr="inferred_fact_ttl_seconds",
        default="604800",
        restart_required=False,
        advanced=True,
        minimum=60,
        maximum=31536000,
        description=(
            "The same clock for a weaker kind of evidence: a refusal nobody "
            "stated, proven only by a retry that worked once a field was "
            "dropped. Seven days, unchanged, and shorter than a stated fact "
            "on purpose -- a gateway rearranges which of its APIs serves a "
            "model far more often than it changes a published ceiling. Read "
            "per fact; no restart."
        ),
    ),
    ConfigFieldSpec(
        "WITHHELD_FACT_TTL_SECONDS",
        "Withheld model lifetime (seconds)",
        "catalogue",
        "number",
        settings_attr="withheld_fact_ttl_seconds",
        default="259200",
        restart_required=False,
        advanced=True,
        minimum=60,
        maximum=31536000,
        description=(
            "How long a model id that went missing from a provider's "
            "catalogue stays hidden. Seventy-two hours, unchanged, and the "
            "shortest clock here on purpose: a 404 that was really an outage, "
            "or a model the vendor has since launched, must not become a "
            "permanent hole in your picker. Forgetting this one is the safety "
            "property, so raise it only if a provider's catalogue flaps. Read "
            "per fact; no restart."
        ),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_IMAGE_DELIVERY",
        "Tool-Returned Images",
        "models",
        "select",
        settings_attr="tool_result_image_delivery",
        default="auto",
        options=(
            ConfigOptionSpec("auto", "Auto"),
            ConfigOptionSpec("attach", "Always attach"),
            ConfigOptionSpec("strip", "Never attach"),
        ),
        description=(
            "What happens to an image a tool handed back -- a screenshot, a "
            "Read of a PNG -- when the model that answers is not an Anthropic "
            "one. No OpenAI-format chat message can carry an image inside a "
            "tool result, so it is moved into a short user message right after "
            "it, marked as tool output. Auto does that unless the model is "
            "published as not accepting images, in which case a plain sentence "
            "takes its place; an unpublished capability counts as yes, the "
            "same rule the vision adapter above uses. Always attach ignores "
            "that capability. Never attach replaces every tool-returned image "
            "with the sentence. There is no option to send the picture as "
            "base64 text: that was the pre-6.49.0 bug, and it billed roughly "
            "one token per byte for something the model never saw."
        ),
    ),
    ConfigFieldSpec(
        "IMAGE_MAX_LONG_EDGE",
        "Shrink Images Larger Than (px)",
        "models",
        "number",
        settings_attr="image_max_long_edge",
        default="1568",
        description=(
            "The longest edge an image may have when it leaves the proxy. "
            "Anything larger is resized once, before it is sent, and the "
            "request detail shows the before and after. 1568 is the number "
            "Anthropic itself resizes to and the number Claude Code ships, and "
            "the resize also respects the destination's own token budget -- "
            "which is why a 1920x1080 screenshot lands on 1456x819 rather than "
            "1568x882. On most hosts this changes nothing you can see, because "
            "they already resize server-side and bill the resized picture: "
            "Anthropic, OpenAI's tile-billed models and Gemini all come out on "
            "exactly the same token count either way. On OpenAI's newer "
            "patch-billed models it is a real 41% saving and a real fidelity "
            "cut -- the model genuinely sees less -- which is why this is one "
            "box and not a hidden constant. Set 0 to send whatever the client "
            "sent, byte for byte. The picture stored in the request log is "
            "unaffected: that has always been a thumbnail."
        ),
    ),
    ConfigFieldSpec(
        "IMAGE_JPEG_QUALITY",
        "Re-encode Resized Images as JPEG (quality)",
        "models",
        "number",
        settings_attr="image_jpeg_quality",
        default="0",
        description=(
            "Off by default, and 0 means off: a PNG stays a PNG. Re-encoding "
            "is where the bandwidth actually is, but the images in question "
            "are screenshots of text and code, which is the worst case for "
            "JPEG ringing. 85 is the usual opt-in. Any image carrying an alpha "
            "channel is skipped whatever this says, because flattening "
            "transparency is a change nobody asked for when they asked for a "
            "smaller file."
        ),
    ),
    ConfigFieldSpec(
        "IMAGE_DETAIL",
        "Image Detail (OpenAI hosts)",
        "models",
        "select",
        settings_attr="image_detail",
        default="auto",
        options=(
            ConfigOptionSpec("auto", "Auto (send no detail field)"),
            ConfigOptionSpec("low", "Low (thumbnail, base tokens only)"),
            ConfigOptionSpec("high", "High"),
        ),
        description=(
            "OpenAI's per-image fidelity knob, and meaningless to every other "
            "host. Auto sends no detail field at all, which is what OpenAI "
            "applies anyway and what every release before 6.53.0 did. Low is a "
            "large, silent fidelity cut: it bills the base tokens only and the "
            "model is shown a thumbnail, so it will confidently misread a "
            "screenshot rather than say it cannot see one. This never changes "
            "the token estimate -- the estimate is a function of the picture's "
            "real dimensions and the host's published formula, not of this "
            "field, which is the mistake that makes LiteLLM charge every "
            "Anthropic image a flat 85 tokens."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_VISION_PAUSED",
        "Vision Paused Models",
        "models",
        "text",
        settings_attr="model_vision_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on this route that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and still "
            "appears in the request log as skipped. Pausing stops a model "
            "being tried. Hiding (Models page) only removes it from "
            "listings and never changes routing. Written by the Pause "
            "button on Model Config rather than typed here."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_IMAGE",
        "Image Rail",
        "models",
        "optional_model",
        settings_attr="model_image",
        description=(
            "Model that serves POST /v1/images/generations and /v1/images/edits "
            "(the OpenAI images API). "
            "A media rail, never a chat tier: it is not offered to coding agents and "
            "is never reached from /v1/messages. A client that names a provider/model "
            "ref on this rail pins that model; a ref that is not on the rail is "
            "refused (400) and nothing is sent; any other model name uses this rail. "
            "None answers "
            "the endpoint with 'no model configured' instead of borrowing a chat model. "
            "Only providers that declare an image endpoint can serve it."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_IMAGE_FALLBACKS",
        "Image Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_image_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_IMAGE fails, is paused or "
            "is benched -- the same retry, key-rotation, 429, bench and proxy rules "
            "as a chat chain, with health records of their own, so a model that "
            "fails at images is not benched for chat."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_IMAGE_PAUSED",
        "Image Paused Models",
        "models",
        "text",
        settings_attr="model_image_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on the Image rail that are "
            "switched off. A paused model is never tried and costs no "
            "attempt, but it keeps its place in the chain and appears in the "
            "request log as skipped. When every model on the rail is paused "
            "the endpoint answers an error naming this setting."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_TTS",
        "Speech Rail",
        "models",
        "optional_model",
        settings_attr="model_tts",
        description=(
            "Model that serves POST /v1/audio/speech (the OpenAI text-to-speech "
            "API). A media rail, never a chat tier. A client that names a "
            "provider/model ref on this rail pins that model; a ref that is not on "
            "the rail is refused (400) and nothing is sent; any other model name "
            "uses this rail. Only providers that declare a speech endpoint can "
            "serve it; a "
            "client that names a response_format a provider does not document "
            "skips that provider (MCC never transcodes audio)."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_TTS_FALLBACKS",
        "Speech Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_tts_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_TTS fails, is paused or "
            "is benched -- the chat engine's retry, key-rotation, 429, bench and "
            "proxy rules, with health records of their own."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_TTS_PAUSED",
        "Speech Paused Models",
        "models",
        "text",
        settings_attr="model_tts_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on the Speech rail that are "
            "switched off. A paused model is never tried and costs no attempt, "
            "but keeps its place and appears in the request log as skipped. When "
            "every model on the rail is paused the endpoint names this setting."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_ASR",
        "Transcription Rail",
        "models",
        "optional_model",
        settings_attr="model_asr",
        description=(
            "Model that serves POST /v1/audio/transcriptions and "
            "/v1/audio/translations (the OpenAI speech-to-text API). A media rail, "
            "never a chat tier. A client that names a provider/model ref on this "
            "rail pins that model; a ref that is not on the rail is refused (400) "
            "and nothing is sent; any other model name uses this rail. Only "
            "providers that "
            "declare the endpoint can serve it; a translation skips providers that "
            "declare transcription only."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_ASR_FALLBACKS",
        "Transcription Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_asr_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_ASR fails, is paused or is "
            "benched -- the chat engine's retry, key-rotation, 429, bench and proxy "
            "rules, with health records of their own. The uploaded audio is re-sent "
            "whole from the server's spooled copy to each model tried."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_ASR_PAUSED",
        "Transcription Paused Models",
        "models",
        "text",
        settings_attr="model_asr_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on the Transcription rail that are "
            "switched off. A paused model is never tried and costs no attempt, but "
            "keeps its place and appears in the request log as skipped. When every "
            "model on the rail is paused the endpoint names this setting."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_VIDEO",
        "Video Rail",
        "models",
        "optional_model",
        settings_attr="model_video",
        description=(
            "Model that serves POST /v1/videos (the OpenAI Videos API shape). A media "
            "rail, never a chat tier. A client that names a provider/model ref on "
            "this rail pins that model; a ref that is not on the rail is refused "
            "(400) and nothing is sent; any other model name uses this rail. The "
            "rail is walked only "
            "until a provider accepts the job: from then on every status check, "
            "download and delete goes to that provider with the same key."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_VIDEO_FALLBACKS",
        "Video Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_video_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_VIDEO refuses to accept "
            "the job, is paused or is benched -- the chat engine's retry, "
            "key-rotation, 429, bench and proxy rules, with health records of their "
            "own. A job a provider already accepted is never resubmitted elsewhere, "
            "even if it later fails, so it is never billed twice."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_VIDEO_PAUSED",
        "Video Paused Models",
        "models",
        "text",
        settings_attr="model_video_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on the Video rail that are switched "
            "off. A paused model is never tried and costs no attempt, but keeps its "
            "place and appears in the request log as skipped. When every model on "
            "the rail is paused the endpoint names this setting."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_OCR",
        "OCR Rail",
        "models",
        "optional_model",
        settings_attr="model_ocr",
        description=(
            "Model that serves POST /v1/ocr (unified document and image OCR). A "
            "media rail, never a chat tier. A client that names a provider/model "
            "ref on this rail pins that model; a ref that is not on the rail is "
            "refused (400) and nothing is sent; any other model name uses this "
            "rail. Only providers that declare an OCR or vision-OCR surface can "
            "serve it."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_OCR_FALLBACKS",
        "OCR Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_ocr_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_OCR fails, is paused "
            "or is benched -- the chat engine's retry, key-rotation, 429, bench "
            "and proxy rules, with health records of their own. Uploaded documents "
            "or images are re-encoded cleanly for each provider's OCR shape."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_OCR_PAUSED",
        "OCR Paused Models",
        "models",
        "text",
        settings_attr="model_ocr_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on the OCR rail that are switched "
            "off. A paused model is never tried and costs no attempt, but keeps its "
            "place and appears in the request log as skipped. When every model on "
            "the rail is paused the endpoint names this setting."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_AUDIO_GEN",
        "Music / SFX Rail",
        "models",
        "optional_model",
        settings_attr="model_audio_gen",
        description=(
            "Model that serves POST /v1/audio/generations (music) and "
            "POST /v1/audio/sound-effects (SFX). A media rail, never a chat tier. "
            "A client naming a provider/model ref on this rail pins that model; "
            "any other model name uses this rail. Only providers declaring a music "
            "or SFX surface can serve it."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_AUDIO_GEN_FALLBACKS",
        "Music / SFX Fallback Chain",
        "models",
        "model_chain",
        settings_attr="model_audio_gen_fallbacks",
        description=(
            "Ordered provider/model refs tried after MODEL_AUDIO_GEN fails, is "
            "paused or is benched -- the chat engine's retry, key-rotation, 429, "
            "bench and proxy rules, with health records of their own. Responses "
            "from OpenAI-style, OpenRouter audio, ElevenLabs SFX and MiniMax "
            "music shapes are normalized cleanly to audio."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_AUDIO_GEN_PAUSED",
        "Music / SFX Paused Models",
        "models",
        "text",
        settings_attr="model_audio_gen_paused",
        default="",
        description=(
            "Comma-separated provider/model refs on the Music / SFX rail that are "
            "switched off. A paused model is never tried and costs no attempt, but "
            "keeps its place and appears in the request log as skipped. When every "
            "model on the rail is paused the endpoint names this setting."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "CHAT_AUDIO_FALLBACK_MODE",
        "Chat audio fallback mode",
        "models",
        "select",
        settings_attr="chat_audio_fallback_mode",
        default="off",
        options=(
            ConfigOptionSpec("off", "Off (default)"),
            ConfigOptionSpec("asr", "Transcribe via MODEL_ASR"),
        ),
        affects_providers=False,
        description=(
            "Opt-in fallback for inline audio blocks on chat requests sent to "
            "models without native audio input. Off (default) leaves chat "
            "requests byte-identical. When set to asr and MODEL_ASR is configured, "
            "inline audio is transcribed via the Transcription rail into text."
        ),
    ),
    ConfigFieldSpec(
        "CHAT_PDF_FALLBACK_MODE",
        "Chat PDF fallback mode",
        "models",
        "select",
        settings_attr="chat_pdf_fallback_mode",
        default="off",
        options=(
            ConfigOptionSpec("off", "Off (default)"),
            ConfigOptionSpec("ocr", "Extract text via MODEL_OCR"),
        ),
        affects_providers=False,
        description=(
            "Opt-in fallback for inline PDF document blocks on chat requests sent "
            "to models without native PDF input. Off (default) leaves chat "
            "requests byte-identical. When set to ocr and MODEL_OCR is configured, "
            "inline PDFs are extracted via the OCR rail into text."
        ),
    ),
    ConfigFieldSpec(
        "MEDIA_UPLOAD_MAX_MB",
        "Largest media upload (MB)",
        "models",
        "number",
        settings_attr="media_upload_max_mb",
        default="0",
        affects_providers=False,
        minimum=0,
        maximum=10_000_000,
        description=(
            "0 = no limit of MCC's own; the provider's applies. Above 0, a media "
            "request carrying a file larger than this many MB (an image to edit, "
            "audio to transcribe, a video's reference image) is refused with 413 "
            "before any provider is asked, so nothing is spent on it. The request "
            "log keeps a row for the refusal."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_VISIBILITY_ALLOW",
        "Only list these models",
        "models",
        "text",
        settings_attr="model_visibility_allow",
        default="",
        description=(
            "Comma-separated glob patterns matched against the full "
            "provider/model reference, case-insensitively -- for example "
            "nvidia_nim/*, *:free, *inkling*, or one exact ref. Leave empty "
            "to list every model a provider publishes. This changes only "
            "what is listed: which models appear in /v1/models and in this "
            "page's pickers. It is not an access control and it does not "
            "disable anything. A model left off this list still routes and "
            "still serves requests when a route or a fallback chain above "
            "names it."
        ),
        # Hide-only, by contract (``core/model_visibility.py``: "Nothing here
        # may affect routing"). Both consumers -- the /v1/models response and
        # the catalogue documents -- read this off Settings when they build,
        # never off a provider client, so re-querying every provider's /models
        # after a Hide click cannot change what the click does. It only made
        # the click cost a network sweep.
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MODEL_VISIBILITY_DENY",
        "Hide these models from the listings",
        "models",
        "text",
        settings_attr="model_visibility_deny",
        default="",
        description=(
            "Comma-separated glob patterns, same form as above. Applied after "
            "the allow list and wins over it, so a broad allow can be trimmed "
            "without listing every survivor. This hides models from "
            "/v1/models and from this page's pickers -- nothing more. It does "
            "not block, disable or unroute a model: one named in MODEL, "
            "MODEL_OPUS or a MODEL_*_FALLBACKS chain is still tried and still "
            "answers, it is simply not listed. To stop using a model, take it "
            "out of the route that names it."
        ),
        # Same reasoning as MODEL_VISIBILITY_ALLOW above.
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "HARNESS_TIER_ALIASES",
        "List MCC tiers in coding agents",
        "models",
        "boolean",
        settings_attr="harness_tier_aliases",
        default="true",
        description=(
            "Add mcc/cyber, mcc/best, mcc/good, mcc/medium, mcc/cheap and "
            "mcc/vision to the top of every coding agent's model picker. "
            "They are names for MCC's own routes, the way Claude Code asks "
            "for claude-sonnet-5 "
            "and gets whatever MODEL_SONNET points at, so a session started on "
            "one follows the route when you move it instead of pinning a "
            "provider's model id inside the agent's config. Each agent can be "
            "given its own chain per tier on the Coding agents page; until it "
            "is, every tier follows the global route above. Turn this off to "
            "keep the pickers to concrete refs only -- an agent that already "
            "names a tier keeps working either way."
        ),
    ),
    ConfigFieldSpec(
        "MCP_MEDIA_APPS",
        "Agents with the media server",
        "mcp_media",
        "text",
        settings_attr="mcp_media_apps",
        default="",
        description=(
            "Comma-separated app ids that get MCC's media MCP server: claude, "
            "codex, opencode, opencode2, kilo, crush, qwen_code, gemini_cli, "
            "claude_desktop. Each agent card's Add MCP server / Remove MCP "
            "server button writes this for you. An app on the list is told "
            "where mcc-mcp is in a file or launch line MCC already owns -- "
            "never your own config -- and is offered one tool per media rail "
            "you filled in, which adds a few KB of tool text to each of its "
            "requests. Empty adds it nowhere, and every launch is exactly as "
            "before. The apps ask before a tool that spends money; MCC adds "
            "no limit of its own."
        ),
        # Read where the documents and launch lines are built, never by a
        # provider client: an apply republishes the agents' config layers
        # without rebuilding a single provider.
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MCC_MCP_ALLOWED_INPUT_DIRS",
        "Extra allowed input folders (MCP)",
        "mcp_media",
        "text",
        settings_attr="mcc_mcp_allowed_input_dirs",
        default="",
        description=(
            "Optional comma- or semicolon-separated folders that mcc-mcp may "
            "read local input files from. Empty allows normal project/user "
            "paths while still blocking sensitive secret and config files "
            "(MCC .env, custom_providers.json, OAuth stores, request/websearch "
            "DBs, credential_names.json, proxy configs, ~/.ssh, ~/.aws, "
            "~/.gnupg, ~/.netrc, ~/.kube, ~/.config/gcloud). When set, reads "
            "are restricted to those folders and the secret denylist still applies."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MCC_MCP_ALLOWED_OUTPUT_DIRS",
        "Extra allowed output folders (MCP)",
        "mcp_media",
        "text",
        settings_attr="mcc_mcp_allowed_output_dirs",
        default="",
        description=(
            "Optional comma- or semicolon-separated extra root folders that "
            "mcc-mcp may write save_to outputs into, beyond the default "
            "output directory, the working folder, and the OS temp directory. "
            "Paths that escape allowed roots via .. or symlinks, and Windows "
            "reserved device names, are refused."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MEDIA_MCP_HTTP_ENABLED",
        "HTTP MCP Media Server",
        "mcp_media",
        "boolean",
        settings_attr="media_mcp_http_enabled",
        default="false",
        description=(
            "Opt-in pure-FastAPI Streamable HTTP MCP endpoint at POST "
            "/v1/mcp/media (supporting 2024-11-05 through 2026-07-28 "
            "stateless). Protected by proxy auth and off by default; zero "
            "impact on existing routes or stdio mcc-mcp."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MEDIA_MCP_HTTP_ALLOW_LOCAL_FILES",
        "Allow local files on HTTP MCP",
        "mcp_media",
        "boolean",
        settings_attr="media_mcp_http_allow_local_files",
        default="false",
        description=(
            "When false (default), POST /v1/mcp/media refuses arbitrary host "
            "filesystem paths on input file arguments and save_to, accepting "
            "only http(s) URLs (SSRF-guarded) and data: URIs and returning "
            "outputs inline. When true, the secret/config denylist and "
            "MCC_MCP_ALLOWED_INPUT_DIRS / MCC_MCP_ALLOWED_OUTPUT_DIRS still "
            "apply."
        ),
        affects_providers=False,
    ),
    # ---- Dashboard appearance (8.1.0; the first design added in 8.2.0) ----
    # The four machine defaults behind the Appearance card. Each is a plain
    # vocabulary value with no numeric bound to publish, so there is no
    # `minimum`/`maximum` here: the bound is the option list, and the server
    # refuses anything outside it at start and on apply.
    ConfigFieldSpec(
        "ADMIN_DESIGN",
        "Dashboard design",
        "appearance",
        "select",
        settings_attr="admin_design",
        default=ADMIN_DESIGN_DEFAULT,
        affects_providers=False,
        options=(
            ConfigOptionSpec(
                "today",
                "Today — the current dashboard, every setting on its page",
            ),
            ConfigOptionSpec(
                "hybrid",
                "Hybrid — Ledger's structure, Console's operation",
            ),
        ),
        description=(
            "Which dashboard design a browser opens on before anybody has "
            "chosen one. Today is the dashboard as it already is: one page at "
            "a time, a grouped sidebar, every setting on the page that owns "
            "it. Hybrid is the first design added on top of it — Ledger's "
            "masthead, numbered rail and ruled sections with Console's "
            "keyboard palette and right-hand drawer for a request. Every "
            "design is the same dashboard underneath: the same pages, the same "
            "controls, the same settings. A reader who picks one in the "
            "Appearance card keeps it whatever this says."
        ),
    ),
    ConfigFieldSpec(
        "ADMIN_THEME",
        "Dashboard theme",
        "appearance",
        "select",
        settings_attr="admin_theme",
        default=ADMIN_THEME_DEFAULT,
        affects_providers=False,
        options=(
            ConfigOptionSpec("today", "Today"),
            ConfigOptionSpec("midnight", "Midnight"),
            ConfigOptionSpec("paper", "Paper"),
            ConfigOptionSpec("hc", "High Contrast"),
            ConfigOptionSpec("velvet", "Velvet"),
            ConfigOptionSpec("navy", "Navy"),
            ConfigOptionSpec("own", "The design's own palette"),
        ),
        description=(
            "The colour family the dashboard draws in. Every family has both "
            "a light and a dark form, so this names the colours only and "
            "ADMIN_MODE decides which half of them a browser opens on. Velvet "
            "is the default because it is the one the owner asked for; Today "
            "reproduces the colours the dashboard shipped with. The design's "
            "own palette is a choice only once a design that declares one is "
            "installed, so with Today installed it falls back to Today's "
            "colours."
        ),
    ),
    ConfigFieldSpec(
        "ADMIN_MODE",
        "Dashboard light or dark",
        "appearance",
        "select",
        settings_attr="admin_mode",
        default=ADMIN_MODE_DEFAULT,
        affects_providers=False,
        options=(
            ConfigOptionSpec("dark", "Dark"),
            ConfigOptionSpec("light", "Light"),
        ),
        description=(
            "Which half of the chosen theme a browser opens on. Dark is the "
            "default. Switching it never changes the theme and changing the "
            "theme never changes it: the two are separate choices, because "
            "every family is drawn twice. Nothing about a request, a model or "
            "a provider is affected; this is the dashboard's own surface."
        ),
    ),
    ConfigFieldSpec(
        "ADMIN_DENSITY",
        "Dashboard density",
        "appearance",
        "select",
        settings_attr="admin_density",
        default=ADMIN_DENSITY_DEFAULT,
        affects_providers=False,
        options=(
            ConfigOptionSpec("design", "Whatever the design declares"),
            ConfigOptionSpec("compact", "Compact"),
            ConfigOptionSpec("comfortable", "Comfortable"),
        ),
        description=(
            "How tightly the settings pages are packed. 'Whatever the design "
            "declares' lets the installed design choose, which is what a "
            "design's own author intended; Compact and Comfortable override "
            "that in every design. Density is spacing and type size only: it "
            "changes how many controls share a row on a wide screen, and no "
            "setting is hidden by it at any density."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_SKIP_KINDS",
        "Do not fall back on",
        "models",
        "text",
        settings_attr="fallback_skip_kinds",
        default="invalid_request",
        description=(
            "Failure kinds that end a route instead of trying the next model. "
            "Since 6.46.0 invalid_request means only what the provider itself "
            "called malformed -- its message says the request is malformed -- "
            "and that body fails identically everywhere, so retrying it costs a "
            "round trip per model to reach the same error. Every other 400 is "
            "model_rejected: a model that does not exist on that endpoint, a "
            "parameter that model pins, a field longer than that host allows. "
            "Those are about one model, so they are not in the default and the "
            "chain gets its turn; listing model_rejected here means one host's "
            "refusal ends the whole route. Leave empty to fall back on every "
            "failure. Known kinds: invalid_request, model_rejected, "
            "context_length, authentication, permission, quota, rate_limit, "
            "overloaded, timeout, upstream, unavailable, free_tier. Listing "
            "quota here means an account out of credits ends the route instead "
            "of trying the next key and the next model, which is almost never "
            "what you want, and listing free_tier means one host's refusal to "
            "serve one model on its free tier ends the route instead of trying "
            "the next model on the same host."
        ),
    ),
    # ---- Keeping the catalogue current ---------------------------------
    ConfigFieldSpec(
        "MODEL_DISCOVERY_REFRESH_SECONDS",
        "Refresh model catalogues every (seconds)",
        "models",
        "number",
        settings_attr="model_discovery_refresh_seconds",
        default="3600",
        description=(
            "How often every usable provider's model list is re-read in the "
            "background, so a model a gateway added today appears without a "
            "restart. 0 turns it off; anything between 1 and 300 is raised to "
            "300, because a sweep is one upstream request per provider. A "
            "provider whose sweep fails with 401 or 403 is backed off "
            "exponentially rather than asked again every tick. Unrelated to "
            "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY, which is a Claude "
            "Code variable MCC writes for the agent and never reads itself."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_PROBE_NEW_MODELS",
        "Probe models the refresh discovers",
        "models",
        "boolean",
        settings_attr="model_probe_new_models",
        default="false",
        advanced=True,
        description=(
            "Off by default and deliberately so. A sweep that found 40 new "
            "models overnight would otherwise send 40-120 unattended upstream "
            "requests against a credential nobody is watching, and some hosts "
            "bill or answer 403 before they validate a body. Leave this off "
            "and press Probe capabilities on the provider card instead, which "
            "states the request count before it runs."
        ),
    ),
    ConfigFieldSpec(
        "MODEL_DISCOVERY_CATALOG_SUPPLEMENT",
        "Supplement live listings with catalog-only models",
        "models",
        "boolean",
        settings_attr="model_discovery_catalog_supplement",
        default="false",
        restart_required=False,
        affects_providers=False,
        advanced=True,
        description=(
            "Off by default so each provider's live /models listing stays "
            "authoritative and /v1/models remains byte-identical. When on, "
            "missing non-deprecated models from models.dev and LiteLLM's "
            "exact-mapped provider bucket are appended beside live rows and "
            "tagged as catalog-only (unverified on your key). Never overrides "
            "live /models rows, never hides configured rail models, and never "
            "crosses sibling accounts. Applies without a restart."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_POLICY",
        "Reasoning Policy",
        "reasoning",
        "select",
        settings_attr="reasoning_policy",
        default="client",
        options=_reasoning_options(ROOT_REASONING_PREFERENCES),
        description=(
            "From client preserves CLI effort. Adaptive asks the provider to think "
            "as much as it decides it needs -- no level and no budget. Providers "
            "translate only the controls their API supports, and where a host has "
            "no adaptive channel the request log records what was sent instead."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_ADAPTIVE",
        "Adaptive Thinking",
        "reasoning",
        "select",
        settings_attr="reasoning_adaptive",
        default=REASONING_ADAPTIVE_DEFAULT,
        options=(
            ConfigOptionSpec("client", "From client (default)"),
            ConfigOptionSpec("on", "On (prefer adaptive thinking)"),
            ConfigOptionSpec("off", "Off (force fixed budget / level)"),
        ),
        affects_providers=False,
        description=(
            "Controls whether adaptive extended thinking is used on adaptive-capable "
            "models. From client (default) preserves existing per-tier and client "
            "behaviour. On keeps thinking type adaptive alongside configured tier "
            "efforts (for example REASONING_OPUS=max sends adaptive plus effort max), "
            "falling back to manual budget_tokens only on non-adaptive models. Off "
            "never sends adaptive, forcing manual budget_tokens or explicit effort "
            "instead. Explicit off reasoning policy still suppresses thinking."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_MYTHOS",
        "Mythos Reasoning",
        "reasoning",
        "select",
        settings_attr="reasoning_mythos",
        default="inherit",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
        description=(
            "Thinking effort MCC asks for on the Mythos tier. inherit keeps the Default "
            "Reasoning policy, client preserves whatever the CLI asked for, off "
            "suppresses thinking, adaptive lets the provider decide how much to think, "
            "and minimal..max pin a level. A provider translates only the levels its own "
            "API supports, so a pinned level can arrive rounded rather than refused, and "
            "the request log records what an adaptive choice was sent instead."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_FABLE",
        "Fable Reasoning",
        "reasoning",
        "select",
        settings_attr="reasoning_fable",
        default="inherit",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
        description=(
            "Thinking effort MCC asks for on the Fable tier. inherit keeps the Default "
            "Reasoning policy, client preserves whatever the CLI asked for, off "
            "suppresses thinking, adaptive lets the provider decide how much to think, "
            "and minimal..max pin a level. A provider translates only the levels its own "
            "API supports, so a pinned level can arrive rounded rather than refused, and "
            "the request log records what an adaptive choice was sent instead."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_OPUS",
        "Opus Reasoning",
        "reasoning",
        "select",
        settings_attr="reasoning_opus",
        default="inherit",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
        description=(
            "Thinking effort MCC asks for on the Opus tier. inherit keeps the Default "
            "Reasoning policy, client preserves whatever the CLI asked for, off "
            "suppresses thinking, adaptive lets the provider decide how much to think, "
            "and minimal..max pin a level. A provider translates only the levels its own "
            "API supports, so a pinned level can arrive rounded rather than refused, and "
            "the request log records what an adaptive choice was sent instead."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_SONNET",
        "Sonnet Reasoning",
        "reasoning",
        "select",
        settings_attr="reasoning_sonnet",
        default="inherit",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
        description=(
            "Thinking effort MCC asks for on the Sonnet tier. inherit keeps the Default "
            "Reasoning policy, client preserves whatever the CLI asked for, off "
            "suppresses thinking, adaptive lets the provider decide how much to think, "
            "and minimal..max pin a level. A provider translates only the levels its own "
            "API supports, so a pinned level can arrive rounded rather than refused, and "
            "the request log records what an adaptive choice was sent instead."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_HAIKU",
        "Haiku Reasoning",
        "reasoning",
        "select",
        settings_attr="reasoning_haiku",
        default="inherit",
        options=_reasoning_options(ROUTE_REASONING_PREFERENCES),
        description=(
            "Thinking effort MCC asks for on the Haiku tier. inherit keeps the Default "
            "Reasoning policy, client preserves whatever the CLI asked for, off "
            "suppresses thinking, adaptive lets the provider decide how much to think, "
            "and minimal..max pin a level. A provider translates only the levels its own "
            "API supports, so a pinned level can arrive rounded rather than refused, and "
            "the request log records what an adaptive choice was sent instead."
        ),
    ),
    # The "Prompt cache lifetime" subheading of the Reasoning section
    # (7.104.0): one global value and one per tier, the tiers REASONING_<TIER>
    # has, read per request by the door. Nothing set -- the shipped state --
    # leaves every body exactly as the client sent it.
    ConfigFieldSpec(
        "PROMPT_CACHE_TTL",
        "Default Prompt Cache Lifetime",
        "reasoning",
        "select",
        settings_attr="prompt_cache_ttl",
        default=PROMPT_CACHE_TTL_CLIENT,
        options=_prompt_cache_ttl_options(tier=False),
        affects_providers=False,
        description=(
            "How long a host should keep the prompt cache, for every tier that "
            "inherits. From client (the default) forwards the client's own "
            "cache_control lifetimes byte for byte, so Claude Code keeps asking "
            "for whatever it asks for; 1-60 minutes replaces them. "
            f"{_PROMPT_CACHE_TTL_RULE}"
        ),
    ),
    ConfigFieldSpec(
        "PROMPT_CACHE_TTL_MYTHOS",
        "Mythos Prompt Cache Lifetime",
        "reasoning",
        "select",
        settings_attr="prompt_cache_ttl_mythos",
        default=PROMPT_CACHE_TTL_INHERIT,
        options=_prompt_cache_ttl_options(tier=True),
        affects_providers=False,
        description=_tier_prompt_cache_ttl_help("Mythos"),
    ),
    ConfigFieldSpec(
        "PROMPT_CACHE_TTL_FABLE",
        "Fable Prompt Cache Lifetime",
        "reasoning",
        "select",
        settings_attr="prompt_cache_ttl_fable",
        default=PROMPT_CACHE_TTL_INHERIT,
        options=_prompt_cache_ttl_options(tier=True),
        affects_providers=False,
        description=_tier_prompt_cache_ttl_help("Fable"),
    ),
    ConfigFieldSpec(
        "PROMPT_CACHE_TTL_OPUS",
        "Opus Prompt Cache Lifetime",
        "reasoning",
        "select",
        settings_attr="prompt_cache_ttl_opus",
        default=PROMPT_CACHE_TTL_INHERIT,
        options=_prompt_cache_ttl_options(tier=True),
        affects_providers=False,
        description=_tier_prompt_cache_ttl_help("Opus"),
    ),
    ConfigFieldSpec(
        "PROMPT_CACHE_TTL_SONNET",
        "Sonnet Prompt Cache Lifetime",
        "reasoning",
        "select",
        settings_attr="prompt_cache_ttl_sonnet",
        default=PROMPT_CACHE_TTL_INHERIT,
        options=_prompt_cache_ttl_options(tier=True),
        affects_providers=False,
        description=_tier_prompt_cache_ttl_help("Sonnet"),
    ),
    ConfigFieldSpec(
        "PROMPT_CACHE_TTL_HAIKU",
        "Haiku Prompt Cache Lifetime",
        "reasoning",
        "select",
        settings_attr="prompt_cache_ttl_haiku",
        default=PROMPT_CACHE_TTL_INHERIT,
        options=_prompt_cache_ttl_options(tier=True),
        affects_providers=False,
        description=_tier_prompt_cache_ttl_help("Haiku"),
    ),
    # The "Responses protocol" subheading of the Reasoning section (8.15.0):
    # choices a Responses body carries, for every host that serves one -- the
    # ChatGPT subscription and the shared transport OpenCode Zen/Go are on.
    ConfigFieldSpec(
        "RESPONSES_PARALLEL_TOOL_CALLS",
        "Parallel Tool Calls",
        "reasoning",
        "boolean",
        settings_attr="responses_parallel_tool_calls",
        default="true",
        affects_providers=False,
        description=(
            "Whether a Responses request asks its host for parallel tool calls. On "
            "(the default) lets the model batch independent reads, greps and edits "
            "into one turn, which is what Claude Code's own prompting asks for; off "
            "asks for one tool call per turn. It reaches every Responses host -- the "
            "ChatGPT subscription and the shared transport OpenCode Zen and Go are "
            "served on -- and changes nothing on the Anthropic or Chat Completions "
            "doors, which have no such field. Off restores every byte 8.14.3 sent. A "
            "save applies to the next request, with no restart."
        ),
    ),
    ConfigFieldSpec(
        "RESPONSES_CARRIER_REPLAY",
        "Replay Encrypted Reasoning",
        "reasoning",
        "boolean",
        settings_attr="responses_carrier_replay",
        default="true",
        affects_providers=False,
        description=(
            "Whether a Responses request carries the host's own encrypted reasoning "
            "item back to it on the next turn. The Responses API returns an opaque "
            "encrypted_content blob beside a reasoning item, and on a stateless "
            "conversation that blob is the only way the reasoning survives: MCC asks "
            "for it and then discards it, which is why 52% of measured ChatGPT OAuth "
            "turns reported omitted history thinking. On, MCC hands the blob to the "
            "client inside the thinking block's signature (or a redacted_thinking "
            "block when there is no summary), and replays it as a reasoning input item "
            "only to the exact host, endpoint, account and model that minted it. The "
            "provenance guard (8.16.1) refuses that envelope at every other door too -- "
            "the Messages family and the Chat Completions family, including the "
            "OpenRouter-dialect gateways -- and records history_carrier_foreign. No "
            "readable reasoning text is ever written back. A host that refuses a "
            "replayed item costs one request and is then never sent one again. Off "
            "restores every byte 8.15.1 sent. A save applies to the next request, with "
            "no restart."
        ),
    ),
    ConfigFieldSpec(
        "RESPONSES_PLAINTEXT_REPLAY",
        "Replay Readable Reasoning",
        "reasoning",
        "boolean",
        settings_attr="responses_plaintext_replay",
        default="true",
        affects_providers=False,
        description=(
            "Whether a Responses request replays an earlier turn's readable reasoning "
            "back to the model as a reasoning item. A Responses host can return "
            "reasoning as an opaque encrypted blob, which the setting above replays; it "
            "can also return plain summary text, and until now MCC sent neither, so a "
            "fallback into this door lost whatever readable reasoning the previous "
            "model had written. On, a thinking block's text (or an assistant turn's "
            "top-level reasoning_content) becomes a reasoning input item carrying that "
            "text as a summary, placed at the head of its own turn. The text is never "
            "written as output text and never as a think tag, so the 7.58.1 echo class "
            "stays closed. A block whose encrypted carrier was refused by the "
            "provenance guard still has its text replayed here, because the envelope is "
            "host-bound and the text is not. Off restores every byte 8.16.3 sent. A "
            "save applies to the next request, with no restart."
        ),
    ),
    ConfigFieldSpec(
        "CHAT_STRUCTURED_REASONING",
        "Preserve Structured Reasoning Details",
        "reasoning",
        "boolean",
        settings_attr="chat_structured_reasoning",
        default="false",
        affects_providers=False,
        description=(
            "Whether a Chat Completions host that declares structured reasoning details "
            "gets the wider preservation rules on the response side. Some hosts return "
            "reasoning twice: as reasoning_content text, and as a reasoning_details "
            "array whose entries can carry a signature, a summary, or nothing but an "
            "id. MCC surfaced those entries with a narrow rule that lost a "
            "signature-bearing entry's opaque continuation and dropped an entry with no "
            "text at all. On, every such entry is preserved as a redacted_thinking "
            "block the client can replay next turn, and the readable text still reaches "
            "the client exactly once. It reaches open_router, nous_portal and kilo "
            "through their shared profile, and cline and zenmux through their own "
            "declarations. Only a host that declares structured_reasoning_details is "
            "affected; every other Chat host is byte-identical either way. Off restores "
            "every byte 8.19.0 sent. A save applies to the next request, with no "
            "restart."
        ),
    ),
    ConfigFieldSpec(
        "ANTHROPIC_AUTH_TOKEN",
        "API/CLI Auth Token",
        "runtime",
        "secret",
        settings_attr="anthropic_auth_token",
        default="",
        secret=True,
        restart_required=True,
        description=(
            "Bearer token protecting Claude/API access. It is not admin-page login. "
            "Requires a restart: the coding agents' generated configs and the messaging"
            " bot are handed this token when the server starts, and a restart gives "
            "every one of them the new token at once rather than leaving some sending "
            "the old one."
        ),
    ),
    ConfigFieldSpec(
        "HOST",
        "Server Host",
        "runtime",
        settings_attr="host",
        default="127.0.0.1",
        restart_required=True,
        description=(
            "Network interface the proxy binds to. 127.0.0.1 answers only this machine; "
            "0.0.0.0 exposes MCC to the whole network, where anyone who can reach the "
            "port can spend your keys unless ANTHROPIC_AUTH_TOKEN is set. "
            "Requires a restart: the server binds its listening socket once, "
            "when it starts."
        ),
    ),
    ConfigFieldSpec(
        "PORT",
        "Server Port",
        "runtime",
        "number",
        settings_attr="port",
        minimum=1,
        maximum=65535,
        default="8082",
        restart_required=True,
        description=(
            "TCP port the proxy listens on. Every client's base URL must name the same "
            "port, so changing it means changing them too, and a port already in use "
            "stops the server from starting at all. Requires a restart: the server "
            "binds its listening socket once, when it starts."
        ),
    ),
    ConfigFieldSpec(
        "MCC_OPEN_BROWSER",
        "Open Admin on Startup",
        "runtime",
        "boolean",
        settings_attr="open_admin_browser",
        default="true",
        description=(
            "Open the Admin UI after the next mcc-server launch becomes healthy."
        ),
    ),
    ConfigFieldSpec(
        "MESSAGING_PLATFORM",
        "Messaging Platform",
        "messaging",
        "select",
        settings_attr="messaging_platform",
        default="discord",
        options=("telegram", "discord", "none"),
        session_sensitive=True,
        description=(
            "Which chat bridge runs: telegram, discord, or none to run no bridge at all. "
            "The chosen platform's token and allow-list below are what decide who may "
            "talk to it; none leaves both unused."
        ),
    ),
    ConfigFieldSpec(
        "MESSAGING_RATE_LIMIT",
        "Messaging Rate Limit",
        "messaging",
        "number",
        settings_attr="messaging_rate_limit",
        minimum=0,
        maximum=1000000,
        default="1",
        session_sensitive=True,
        description=(
            "How many messages one chat may send inside the rate window before the bridge "
            "starts refusing them. Raising it lets a busy chat spend keys faster; too low "
            "and normal conversation gets dropped."
        ),
    ),
    ConfigFieldSpec(
        "MESSAGING_RATE_WINDOW",
        "Messaging Rate Window",
        "messaging",
        "number",
        settings_attr="messaging_rate_window",
        minimum=0,
        maximum=86400,
        default="1",
        session_sensitive=True,
        description=(
            "Length of the rate-limit window in seconds. MESSAGING_RATE_LIMIT over "
            "MESSAGING_RATE_WINDOW is the whole rule, so 1 and 1 means at most one "
            "message a second per chat."
        ),
    ),
    ConfigFieldSpec(
        "TELEGRAM_BOT_TOKEN",
        "Telegram Bot Token",
        "messaging",
        "secret",
        settings_attr="telegram_bot_token",
        secret=True,
        session_sensitive=True,
        description=(
            "Bot token from Telegram's BotFather. Masked here and never written to the "
            "log. Without it the Telegram bridge does not start; with it and no "
            "allow-list, anyone who finds the bot can spend your keys."
        ),
    ),
    ConfigFieldSpec(
        "ALLOWED_TELEGRAM_USER_ID",
        "Allowed Telegram User ID",
        "messaging",
        settings_attr="allowed_telegram_user_id",
        session_sensitive=True,
        description=(
            "Comma-separated numeric Telegram user IDs allowed to talk to the bot. Empty "
            "means EVERY Telegram user is allowed, which is the open state the dashboard "
            "warns about."
        ),
    ),
    ConfigFieldSpec(
        "TELEGRAM_PROXY_URL",
        "Telegram Proxy URL",
        "messaging",
        "secret",
        settings_attr="telegram_proxy_url",
        secret=True,
        session_sensitive=True,
        description="Optional Telegram-only proxy, e.g. socks5://127.0.0.1:1080.",
    ),
    ConfigFieldSpec(
        "DISCORD_BOT_TOKEN",
        "Discord Bot Token",
        "messaging",
        "secret",
        settings_attr="discord_bot_token",
        secret=True,
        session_sensitive=True,
        description=(
            "Bot token from the Discord developer portal. Masked here and never written "
            "to the log. Without it the Discord bridge does not start; with it and no "
            "channel allow-list, any channel the bot can see can spend your keys."
        ),
    ),
    ConfigFieldSpec(
        "ALLOWED_DISCORD_CHANNELS",
        "Allowed Discord Channels",
        "messaging",
        settings_attr="allowed_discord_channels",
        session_sensitive=True,
        description=(
            "Comma-separated Discord channel IDs the bot will answer in. Empty means "
            "EVERY channel the bot can see, which is the open state the dashboard warns "
            "about."
        ),
    ),
    ConfigFieldSpec(
        "ALLOWED_DIR",
        "Allowed Directory",
        "messaging",
        settings_attr="allowed_dir",
        session_sensitive=True,
        description=(
            "Working directory the messaging bridge may run Claude Code in. It is the "
            "boundary on what a chat message can read or write on this machine, so "
            "widening it widens exactly that."
        ),
    ),
    ConfigFieldSpec(
        "MAX_MESSAGE_LOG_ENTRIES_PER_CHAT",
        "Max Tracked Messages Per Chat",
        "messaging",
        "number",
        settings_attr="max_message_log_entries_per_chat",
        minimum=0,
        maximum=1000000,
        advanced=True,
        session_sensitive=True,
        description=(
            "How many past messages the bridge keeps per chat for edit and reply "
            "tracking. Empty uses the built-in cap. Larger keeps more history in memory; "
            "smaller makes older messages stop being recognised."
        ),
    ),
    ConfigFieldSpec(
        "VOICE_NOTE_ENABLED",
        "Voice Notes",
        "voice",
        "boolean",
        settings_attr="voice_note_enabled",
        default="false",
        session_sensitive=True,
        description=(
            "Transcribe voice notes sent to the messaging bridge instead of ignoring "
            "them. On, every voice note costs a Whisper transcription before it is "
            "answered."
        ),
    ),
    ConfigFieldSpec(
        "WHISPER_DEVICE",
        "Whisper Device",
        "voice",
        "select",
        settings_attr="whisper_device",
        default="nvidia_nim",
        options=("cpu", "cuda", "nvidia_nim"),
        session_sensitive=True,
        description=(
            "Where transcription runs: cpu (slow, no GPU needed), cuda (local GPU), or "
            "nvidia_nim (remote, spends NVIDIA NIM credit). cuda on a machine with no "
            "usable GPU fails rather than falling back."
        ),
    ),
    ConfigFieldSpec(
        "WHISPER_MODEL",
        "Whisper Model",
        "voice",
        settings_attr="whisper_model",
        default="openai/whisper-large-v3",
        session_sensitive=True,
        description=(
            "Whisper model used to transcribe voice notes, e.g. openai/whisper-large-v3. "
            "A larger model is more accurate and slower, and on cpu that difference is "
            "minutes rather than seconds."
        ),
    ),
    ConfigFieldSpec(
        "ENABLE_TITLE_GENERATION_SKIP",
        "Title Generation Skip",
        "optimizer",
        "boolean",
        settings_attr="enable_title_generation_skip",
        default="true",
        advanced=True,
        description=(
            "Answer Claude Code's 'name this session' call locally instead of spending an "
            "upstream request on it. Off sends every title request to the routed model, "
            "which costs tokens for a string you rarely read."
        ),
    ),
    ConfigFieldSpec(
        "ENABLE_SUGGESTION_MODE_SKIP",
        "Suggestion Mode Skip",
        "optimizer",
        "boolean",
        settings_attr="enable_suggestion_mode_skip",
        default="true",
        advanced=True,
        description=(
            "Answer Claude Code's suggested-next-message call locally with an empty reply "
            "instead of spending an upstream request. Off restores the suggestions and "
            "pays for each one."
        ),
    ),
    ConfigFieldSpec(
        "ENABLE_PROBE_AUTO_RESPONSE",
        "Probe Auto Response",
        "optimizer",
        "boolean",
        settings_attr="enable_probe_auto_response",
        default="true",
        advanced=True,
        description=(
            "Answer a harness's startup reachability probe locally with OK instead of "
            "spending an upstream call. The reply echoes the routed model, so a silent "
            "model substitution is still visible. Off sends every probe upstream."
        ),
    ),
    ConfigFieldSpec(
        "ENABLE_WEB_SERVER_TOOLS",
        "Web Server Tools",
        "web_tools",
        "boolean",
        settings_attr="enable_web_server_tools",
        default="true",
        description=(
            "Fulfil Claude Code's web_search and web_fetch at the proxy. Off leaves both "
            "tools unavailable to every client, whatever the Web Search page is "
            "configured with."
        ),
    ),
    ConfigFieldSpec(
        "WEB_FETCH_ALLOWED_SCHEMES",
        "Allowed Web Fetch Schemes",
        "web_tools",
        settings_attr="web_fetch_allowed_schemes",
        default="http,https",
        description=(
            "Comma-separated URL schemes web_fetch will follow, e.g. http,https. Anything "
            "not listed is refused before a connection is opened; adding file would let a "
            "prompt read this machine's disk."
        ),
    ),
    ConfigFieldSpec(
        "WEB_FETCH_ALLOW_PRIVATE_NETWORKS",
        "Allow Private Networks",
        "web_tools",
        "boolean",
        settings_attr="web_fetch_allow_private_networks",
        default="true",
        description=(
            "Let web_fetch reach private and loopback addresses (10.x, 192.168.x, "
            "localhost). On, a prompt can ask the proxy to fetch from your LAN, which is "
            "what makes a local docs server work and also what makes server-side request "
            "forgery possible. Off refuses those hosts."
        ),
    ),
    ConfigFieldSpec(
        "WEB_FETCH_EXTRACTOR",
        "Web Fetch Extractor",
        "web_tools",
        "select",
        settings_attr="web_fetch_extractor",
        default="trafilatura",
        # The provider layer never reads it: a save must not re-sweep
        # catalogues for a value only the fetch path asks for (7.120.0).
        affects_providers=False,
        options=(
            ConfigOptionSpec("trafilatura", "Main content as markdown (new default)"),
            ConfigOptionSpec("basic", "Every text node, as before"),
        ),
        description=(
            "What web_fetch makes of an HTML page. Trafilatura keeps the page's main "
            "content and drops what surrounds it -- menus, footers, cookie banners -- "
            "with headings, lists, links and tables kept as markdown; it loads on the "
            "first fetch of a process and adds a one-line marker when a page is cut at "
            "24,000 characters. Basic is the escape hatch: every text node, one per "
            "line, the bytes every release before 7.120.0 returned. A page the "
            "extractor cannot read falls back to basic on its own, so nothing gets "
            "worse. Takes effect on the next fetch."
        ),
    ),
    # ---- Server responsiveness: is the loop keeping up ---------------------
    ConfigFieldSpec(
        "HEALTH_HEARTBEAT_INTERVAL_MS",
        "Loop check interval",
        "loop_health",
        "number",
        settings_attr="health_heartbeat_interval_ms",
        default="100",
        advanced=True,
        affects_providers=False,
        minimum=10,
        maximum=10000,
        description=(
            "How often the server checks how far behind its own event loop "
            "is, in milliseconds. One task asks to sleep this long and records "
            "how much later than that it actually woke; that difference is the "
            "measurement. A hundred milliseconds costs nothing and is what "
            "ships. Raising it makes the server slower to notice it is busy, "
            "not faster."
        ),
    ),
    ConfigFieldSpec(
        "HEALTH_BUSY_LAG_MS",
        "Busy threshold",
        "loop_health",
        "number",
        settings_attr="health_busy_lag_ms",
        default="500",
        affects_providers=False,
        minimum=0,
        maximum=60000,
        description=(
            "How late the loop has to be before /health answers with "
            "x-mcc-busy: 1 and the reason. Half a second is far above normal "
            "scheduling jitter and far below any client's probe timeout, so a "
            "busy answer means the server really was held. The answer is still "
            "a 200 with the same body it always had -- these are extra fields "
            "beside it, never instead of it. Set 0 to stop marking answers "
            "busy at all; the measurement itself continues either way."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_WATCHDOG_ENABLED",
        "Watch for stuck requests",
        "loop_health",
        "boolean",
        settings_attr="request_watchdog_enabled",
        default="true",
        affects_providers=False,
        description=(
            "Whether the server watches its own in-flight requests and writes "
            "down where one is stuck. It only ever observes: no request is "
            "ended, cancelled, retried or changed by it, whatever it finds. "
            "When a request stops making progress it records that request's "
            "code locations -- file, line and function, never a prompt, a "
            "header, a key or any value -- to logs/stuck-requests.jsonl and "
            "one WARNING line to server.log. Off costs nothing and tells you "
            "nothing the next time the server goes quiet."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_WATCHDOG_STALL_SECONDS",
        "Stall threshold",
        "loop_health",
        "number",
        settings_attr="request_watchdog_stall_seconds",
        default="300",
        affects_providers=False,
        minimum=0,
        maximum=86400,
        description=(
            "How long a request may make no progress at all before it is "
            "written down, in seconds. Progress means any of: a chunk reached "
            "the client, the chain moved to another attempt, another upstream "
            "try was recorded, or MCC credited itself another second asleep on "
            "a backoff. Five minutes is above the slowest honest first token "
            "measured here (190 s) and equal to the stream-idle deadline "
            "Claude Code applies on its own, so a request this still has "
            "already outlived its own client. Set 5 or 10 to reproduce a stall "
            "on purpose. 0 stops the reporting; the live stacks endpoint and "
            "the count on this page keep working."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_WATCHDOG_INTERVAL_SECONDS",
        "Check interval",
        "loop_health",
        "number",
        settings_attr="request_watchdog_interval_seconds",
        default="30",
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=3600,
        description=(
            "How often the watchdog looks, in seconds. One pass reads a "
            "counter per in-flight request and builds a stack only for a "
            "request that has already crossed the threshold above, so an idle "
            "or healthy server pays a dictionary scan every half minute and "
            "nothing else. It also sets how precisely the recorded age of a "
            "stall is known: a stall is noticed within one interval of "
            "crossing the threshold, never sooner."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_WATCHDOG_LOG_MAX_MB",
        "Stuck-request log cap",
        "loop_health",
        "number",
        settings_attr="request_watchdog_log_max_mb",
        default="5",
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=1024,
        description=(
            "How large logs/stuck-requests.jsonl may grow before it is rotated "
            "aside, in megabytes. Rotated copies are pruned by "
            "SERVER_LOG_RETAIN_FILES, the same cap that governs every other "
            "file in that directory, so this and that number together bound "
            "what the watchdog can ever occupy on disk. 0 writes no JSONL at "
            "all and leaves only the WARNING line in server.log."
        ),
    ),
    ConfigFieldSpec(
        "LOG_LEVEL",
        "Log level",
        "diagnostics",
        "select",
        settings_attr="log_level",
        default="INFO",
        options=("DEBUG", "INFO", "WARNING", "ERROR"),
        restart_required=True,
        description=(
            "How much the server writes to its log file. DEBUG includes every "
            "routing decision, which is what to use when a fallback behaves "
            "unexpectedly. "
            "Requires a restart: the level belongs to the server log's file sink, which"
            " is opened once, when the server starts."
        ),
    ),
    ConfigFieldSpec(
        "SERVER_LOG_RETAIN_FILES",
        "Rotated server logs to keep",
        "diagnostics",
        "number",
        settings_attr="server_log_retain_files",
        minimum=0,
        maximum=100000,
        default="10",
        restart_required=True,
        description=(
            "How many rotated server.*.log files to keep. The current log file "
            "is never counted and never deleted; only the oldest rotated files "
            "beyond this cap are removed, both when a new rotation happens and "
            "at startup. Set to 0 to keep every rotated file. An earlier install "
            "left hundreds of 50 MB rotated files, so the startup sweep is what "
            "actually reclaims the space. "
            "Requires a restart: the cap is set on the server log's file sink when it "
            "is opened, at start."
        ),
    ),
    ConfigFieldSpec(
        "DEBUG_PLATFORM_EDITS",
        "Debug Platform Edits",
        "diagnostics",
        "boolean",
        settings_attr="debug_platform_edits",
        default="false",
        advanced=True,
        restart_required=True,
        restart_scope="messaging",
        description=(
            "Log every message edit the messaging bridge performs, with the reason it "
            "fired. For diagnosing a chat whose messages keep rewriting themselves; "
            "noisy, so leave it off in normal use. Requires a restart only while a "
            "Telegram or Discord bot is running, because the bot is built once with "
            "this value; with no bot running, Save applies it."
        ),
    ),
    ConfigFieldSpec(
        "DEBUG_SUBAGENT_STACK",
        "Debug Subagent Stack",
        "diagnostics",
        "boolean",
        settings_attr="debug_subagent_stack",
        default="false",
        advanced=True,
        restart_required=True,
        restart_scope="messaging",
        description=(
            "Log how MCC tracks nested subagent calls and which stack frame a reply "
            "belongs to. For diagnosing a subagent answer landing in the wrong place; "
            "very noisy. Requires a restart only while a Telegram or Discord bot is "
            "running, because the bot is built once with this value; with no bot "
            "running, Save applies it."
        ),
    ),
    ConfigFieldSpec(
        "LOG_RAW_API_PAYLOADS",
        "Log Raw API Payloads",
        "diagnostics",
        "boolean",
        settings_attr="log_raw_api_payloads",
        default="false",
        advanced=True,
        description=(
            "Write the full request and response bodies of every API call to the server "
            "log. The most useful setting for diagnosing a provider that misbehaves, and "
            "the most dangerous: prompts, file contents and tool output all land on disk "
            "in clear text. They go to logs/raw-diagnostics.log beside the server log, "
            "which rotates and is pruned like it. Applies on Save."
        ),
    ),
    ConfigFieldSpec(
        "LOG_RAW_SSE_EVENTS",
        "Log Raw SSE Events",
        "diagnostics",
        "boolean",
        settings_attr="log_raw_sse_events",
        default="false",
        advanced=True,
        description=(
            "Write every raw server-sent event from a streaming provider to "
            "logs/raw-diagnostics.log, one line per event, tagged with the request id. "
            "Use it when a stream truncates or a tool call arrives malformed; the volume "
            "is large and the events carry the answer text. This is the setting to turn "
            "on when a provider truncates or reports a reason you cannot see: the frames "
            "are kept even when the server has no console and even at the default log "
            "level. Applies on Save."
        ),
    ),
    ConfigFieldSpec(
        "LOG_RAW_UPSTREAM_BYTES",
        "Log Raw Upstream Bytes",
        "diagnostics",
        "boolean",
        settings_attr="log_raw_upstream_bytes",
        default="false",
        advanced=True,
        description=(
            "Write the provider's own response bytes to logs/raw-diagnostics.log as "
            "the transport receives them, one RAW_UPSTREAM line per chunk and before "
            "anything parses or re-encodes them: SSE comments, id/retry fields, data: "
            "prefixes and [DONE] all arrive exactly as sent. Turn it on when a stream "
            "truncates, a tool call arrives malformed or a provider fails mid-stream and "
            "you need the bytes rather than MCC's spelling of them. A refused request's "
            "error body is recorded whole, and a media answer is recorded as metadata "
            "only (status, content type and length, plus the first 4 KB of a refusal) — "
            "never an image, audio or video file. The request card gains a “Provider raw "
            "output” box. Applies on Save; the volume is roughly 25-190 KB per request on "
            "a streaming model door."
        ),
    ),
    ConfigFieldSpec(
        "LOG_API_ERROR_TRACEBACKS",
        "Log API Error Tracebacks",
        "diagnostics",
        "boolean",
        settings_attr="log_api_error_tracebacks",
        default="false",
        advanced=True,
        restart_required=True,
        restart_scope="messaging",
        description=(
            "Include Python tracebacks with API errors in the log, and return fuller "
            "error detail to the client. Helpful while debugging; the detail reaches "
            "whoever is calling the proxy. Applies on Save to the API and the "
            "providers. A running Telegram or Discord bot was built with the old value,"
            " so while one runs this requires a restart; with no bot running, Save "
            "applies it."
        ),
    ),
    ConfigFieldSpec(
        "LOG_RAW_MESSAGING_CONTENT",
        "Log Raw Messaging Content",
        "diagnostics",
        "boolean",
        settings_attr="log_raw_messaging_content",
        default="false",
        advanced=True,
        restart_required=True,
        restart_scope="messaging",
        description=(
            "Write the text of every Telegram or Discord message through the bridge to "
            "the server log. Private conversation ends up on disk in clear text, so this "
            "is for reproducing a bridge bug and not for leaving on. Requires a restart"
            " only while a Telegram or Discord bot is running, because the bot is built"
            " once with this value; with no bot running, Save applies it."
        ),
    ),
    ConfigFieldSpec(
        "LOG_RAW_CLI_DIAGNOSTICS",
        "Log Raw CLI Diagnostics",
        "diagnostics",
        "boolean",
        settings_attr="log_raw_cli_diagnostics",
        default="false",
        advanced=True,
        restart_required=True,
        restart_scope="messaging",
        description=(
            "Write the managed Claude Code CLI's own stderr diagnostics to the server "
            "log, including its lines that are not JSON, which also go to "
            "logs/raw-diagnostics.log so they survive a server with no console. Use it "
            "when the managed CLI fails to start or exits without saying why. "
            "Requires a restart only while a Telegram or Discord bot is running, "
            "because the bot is built once with this value; with no bot running, Save "
            "applies it."
        ),
    ),
    ConfigFieldSpec(
        "LOG_MESSAGING_ERROR_DETAILS",
        "Log Messaging Error Details",
        "diagnostics",
        "boolean",
        settings_attr="log_messaging_error_details",
        default="false",
        advanced=True,
        restart_required=True,
        restart_scope="messaging",
        description=(
            "Log the platform's full error payload when a Telegram or Discord send fails, "
            "instead of a one-line summary. The payload can quote the message that "
            "failed. Requires a restart only while a Telegram or Discord bot is "
            "running, because the bot is built once with this value; with no bot "
            "running, Save applies it."
        ),
    ),
    # ---- Budgets: how long one answer may be -----------------------------
    ConfigFieldSpec(
        "MAX_OUTPUT_TOKENS_UNKNOWN_DEFAULT",
        "Output tokens when unknown",
        "budgets",
        "number",
        settings_attr="max_output_tokens_unknown_default",
        default="32768",
        description=(
            "Output-token budget used only when no source publishes a limit "
            "for the routed model. Whenever one does -- the provider's own "
            "/models payload or the models.dev catalogue -- that number is "
            "used instead, so a capable model is never held to this one. It "
            "also never reduces a max_tokens the client asked for. Set 0 to "
            "send no max_tokens at all in that case and let the provider size "
            "its own answer."
        ),
    ),
    ConfigFieldSpec(
        "MAX_OUTPUT_TOKENS_FLOOR",
        "Minimum output tokens",
        "budgets",
        "number",
        settings_attr="max_output_tokens_floor",
        default="8192",
        description=(
            "Smallest allowance any request is sent with. A client that "
            "hardcodes a tiny max_tokens gets a truncated answer out of a "
            "model that could have finished it, and nothing else in this card "
            "can raise a number -- the other five only lower. This one raises, "
            "and it is bounded by the routed model's own published limit, so "
            "it can never ask a 16,384-token model for more than 16,384. It "
            "stands down on an explicit max_tokens of 0, and the ceiling below "
            'still wins over it. Not the same setting as "Smallest bounded '
            'budget", which decides when the prompt reserve gives up. Set 0 '
            "to raise nothing, which is the behaviour before 6.47.0."
        ),
    ),
    ConfigFieldSpec(
        "MAX_OUTPUT_TOKENS_CEILING",
        "Output token ceiling",
        "budgets",
        "number",
        settings_attr="max_output_tokens_ceiling",
        default="131072",
        description=(
            "Absolute head on output tokens for every request, reasoning or "
            "not. Ships at 131,072 because a thinking request asks for the "
            "routed model's full published limit, and an unbounded ask can "
            "reserve a whole TPM bucket on hosts that pre-reserve max_tokens. "
            "It never raises a model above its own limit. Set 0 to lift it "
            "entirely."
        ),
    ),
    ConfigFieldSpec(
        "MAX_OUTPUT_TOKENS_CONTEXT_MARGIN",
        "Prompt reserve",
        "budgets",
        "number",
        settings_attr="max_output_tokens_context_margin",
        default="1024",
        description=(
            "Tokens held back from the context window when a model's output "
            "limit is large enough to swallow its own context. Absorbs the "
            "difference between FCC's token count and the upstream "
            "tokenizer's. 0 reserves nothing."
        ),
    ),
    ConfigFieldSpec(
        "MAX_OUTPUT_TOKENS_CONTEXT_FLOOR",
        "Smallest bounded budget",
        "budgets",
        "number",
        settings_attr="max_output_tokens_context_floor",
        default="4096",
        description=(
            "Smallest output budget the prompt reserve above is allowed to "
            "produce. When a model's remaining context leaves less than this, "
            "the request is sent unchanged so the provider reports the real "
            "context error, instead of succeeding with a budget too small to "
            "answer with. 0 sends any positive headroom, however small."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_ANSWER_FLOOR_MAX",
        "Answer reserve when thinking",
        "budgets",
        "number",
        settings_attr="reasoning_answer_floor_max",
        default="16384",
        description=(
            "Most tokens ever held back from a request's output allowance for "
            "the visible answer while extended thinking is on. Thinking and "
            "the answer share one max_tokens, so without a reserve a large "
            "thinking budget can consume the whole allowance. Applied as the "
            "smaller of this and half the model's output allowance, so a "
            "16,384-token model still gets a working budget."
        ),
    ),
    ConfigFieldSpec(
        "ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS",
        "Last-resort output default",
        "budgets",
        "number",
        settings_attr="anthropic_default_max_output_tokens",
        default="81920",
        description=(
            "The max_tokens written onto a request that reached a provider "
            "with none of its own and no published limit to take one from. It "
            "knows nothing about the model, so it is only ever a fallback and "
            "never a cap: a routed request has already been bound to the "
            "model's real limit long before this applies. Set 0 to send no "
            "max_tokens at all on those paths."
        ),
    ),
    ConfigFieldSpec(
        "REASONING_EFFORT_BUDGET_RATIOS",
        "Thinking share per effort (comma-separated)",
        "budgets",
        "text",
        settings_attr="reasoning_effort_budget_ratios",
        default="0.10,0.20,0.50,0.80,0.95,0.95",
        advanced=True,
        description=(
            "Share of one request's output allowance each reasoning effort may "
            "spend on thinking, in order: minimal, low, medium, high, xhigh, "
            "max. Six values, each above 0 and below 1, and never decreasing -- "
            "the inverse lookup that turns a token budget back into an effort "
            "picks the strongest one that fits, so an out-of-order ladder can "
            "return an effort whose budget does not. Two surprises worth "
            "knowing: a small ratio does not disable thinking, because "
            "Anthropic's 1,024-token minimum is applied afterwards and wins on "
            "any allowance above 1,025; and the 0.95 at the top is not what "
            "keeps the budget under max_tokens -- a separate clamp does that -- "
            "so raising it only eats into the answer reserve above."
        ),
    ),
    # ---- Deadlines: when to stop waiting ---------------------------------
    ConfigFieldSpec(
        "FALLBACK_FIRST_TOKEN_TIMEOUT",
        "First-token deadline",
        "deadlines",
        "number",
        settings_attr="fallback_first_token_timeout",
        default="0",
        description=(
            "Seconds a model may stay silent before the next model on the "
            "chain takes over. Nothing has reached the client yet, so the "
            "handover is invisible. Ships 0, which waits indefinitely: with "
            "no value here a silent model holds the request until the "
            "transport read timeout ends it, and the chain is never reached. "
            "This is the one setting that turns a hang into a failover."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_ATTEMPT_SHARE_FLOOR",
        "Silent-attempt floor",
        "deadlines",
        "number",
        settings_attr="fallback_attempt_share_floor",
        default="3600",
        description=(
            "Smallest slice of the total budget one attempt may be cut to. "
            "The budget is divided between the models still to try -- this is "
            "a chain-side allowance, not a per-retry one -- and on a long "
            "chain that share can fall below the first-token deadline and "
            "quietly replace it: 600 over eight models is 75 seconds, "
            "whatever the deadline said. This floor keeps the first-token "
            "deadline above the number that actually fires. The trade: "
            "several silent models in a row can spend the floor each until "
            "the total budget runs out, leaving the models after them less. "
            "Ships 0, which divides the budget equally with no floor, and is "
            "moot while the total budget is 0 -- there is no budget to divide."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_TOTAL_TIMEOUT",
        "Total request budget",
        "deadlines",
        "number",
        settings_attr="fallback_total_timeout",
        default="0",
        description=(
            "Seconds one request may run across every attempt, retry and "
            "recovery. Each attempt gets an equal share of what is left until "
            "it produces output, so a silent model cannot spend the whole "
            "budget -- but never less than the silent-attempt floor above. "
            "Once output has started no fallback can replace it, but it can "
            "still stop. Ships 0, which disables the budget entirely: a "
            "request may then run for as long as the upstream keeps the "
            "connection open."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_STALL_TIMEOUT",
        "Stall deadline",
        "deadlines",
        "number",
        settings_attr="fallback_stall_timeout",
        default="0",
        description=(
            "Seconds a model that has already produced output may then say "
            "nothing before the request is given up on. Measured from the last "
            "chunk that moved the answer forward, so a long answer is never "
            "cut and a keepalive never counts as progress. Ships 0, which "
            "disables it and leaves only the total budget -- and with that at "
            "0 too, nothing here ends a stalled stream at all."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_REASONING_ANSWER_TIMEOUT",
        "Thinking time before the chain moves on",
        "deadlines",
        "number",
        settings_attr="fallback_reasoning_answer_timeout",
        minimum=0,
        maximum=86400,
        default="0",
        description=(
            "Seconds a model may think before the route stops waiting for it "
            "to start an answer and tries the next model. Only applies while "
            "the setting below is on, because only then is the attempt still "
            "abandonable. Measured on real traffic: every request that ran out "
            "of budget while thinking used the full 600s, and 98% of slow "
            "reasoning requests that did answer had started by 300s, so a "
            "value between the two separates them almost exactly. Ships 0, "
            "which lets a thinking model run to the total request budget -- "
            "and to no limit at all while that is 0."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_ON_REASONING_ONLY",
        "Fall back when a model only thinks",
        "deadlines",
        "boolean",
        settings_attr="fallback_on_reasoning_only",
        default="true",
        description=(
            "A model that streams its reasoning and never writes an answer "
            "normally commits the route on the first thought, so the fallback "
            "chain can no longer be used and the request runs until the total "
            "budget ends it. With this on, reasoning is held back like an "
            "envelope frame: the attempt stays uncommitted, its share of the "
            "budget expires, and the next model answers instead. The cost is "
            "that reasoning no longer streams live -- it appears when the "
            "answer does. Turn this off to watch a model think in real time. "
            "Known gap: this covers a deadline reached while a stream is still "
            "open, so a stream that thinks, then ends on time with an empty "
            "visible answer, is never rescued -- raise the output ceiling or "
            "lower the reasoning tier if you see it."
        ),
    ),
    ConfigFieldSpec(
        "MEDIA_FALLBACK_ON_UNDOWNLOADABLE",
        "Next model when a generated image cannot be downloaded",
        "deadlines",
        "boolean",
        settings_attr="media_fallback_on_undownloadable",
        default="false",
        affects_providers=False,
        description=(
            "On: an image the provider generated but MCC could not download "
            "is retried on the next model (the first image may still be "
            "billed). Off: the error is returned. "
            "It covers the one media answer MCC has to download itself before "
            "it can answer: a Gemini-shaped image request (generateContent "
            "asking for IMAGE) whose provider answered with a link instead of "
            "the picture. A video job is never resubmitted to another model."
        ),
    ),
    ConfigFieldSpec(
        "MEDIA_PARAM_RECOVERY_MODE",
        "Media parameter recovery mode",
        "deadlines",
        "select",
        settings_attr="media_param_recovery_mode",
        default="lossless",
        options=(
            ConfigOptionSpec("lossless", "Lossless only (default)"),
            ConfigOptionSpec("strip_optional", "Strip refused optional parameters"),
            ConfigOptionSpec("off", "Off (record refusals only)"),
        ),
        affects_providers=False,
        description=(
            "How MCC reacts when a media host refuses a request parameter. "
            "Lossless only strips semantic-preserving defaults (such as "
            "response_format=b64_json) and swaps exact size/aspect pairs. "
            "Strip optional also drops refused optional styling or quality "
            "fields and retries once, never touching prompt or input files. "
            "Off records learned refusals without retrying."
        ),
    ),
    ConfigFieldSpec(
        "MEDIA_APPROXIMATE_PARAM_MAPPING",
        "Allow approximate media parameter mapping",
        "deadlines",
        "boolean",
        settings_attr="media_approximate_param_mapping",
        default="false",
        affects_providers=False,
        description=(
            "On: non-exact pixel sizes (such as 1000x800) and out-of-enum "
            "media values are rounded or clamped to the nearest value the "
            "host accepts. Off (default): only exact bijective size/aspect "
            "conversions are forwarded and unmatched values stay unguessed."
        ),
    ),
    ConfigFieldSpec(
        "MEDIA_RETRY_AMBIGUOUS_POST",
        "Retry ambiguous media generation POSTs",
        "deadlines",
        "boolean",
        settings_attr="media_retry_ambiguous_post",
        default="false",
        affects_providers=False,
        description=(
            "Off (default): do not auto-retry ambiguous post-send 5xx (500, "
            "502, 503, 504) or read/protocol timeout failures on paid media "
            "generation POST requests, preventing double-billing while still "
            "retrying pre-connect errors, 429 rate limits, and idempotent "
            "GET/DELETE polls. On: restore retrying all transient errors."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_END_CLEANLY_AFTER_COMMIT",
        "End a dead stream as a message, not an error",
        "deadlines",
        "boolean",
        settings_attr="fallback_end_cleanly_after_commit",
        default="true",
        description=(
            "Once a model has started answering, the chain can no longer step "
            "in -- the reader has already seen its words. Until this setting "
            "existed, any failure after that point (the stall limit above, the "
            "total budget, a mid-stream 5xx, a dropped connection) reached the "
            "client as an API error printed underneath a half-written answer, "
            "and the turn died. With this on the message is instead *ended*: "
            "the open block is closed and the client is told the answer was "
            "cut short, so the session continues with a short but complete "
            "reply. The answer really is incomplete, and the request detail "
            "says how far it got and what actually went wrong. One case still "
            "errors and cannot be helped: a stream that stopped halfway "
            "through a tool call's arguments, which cannot be completed "
            "honestly. Turn this off to go back to the error."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_RESUME_AFTER_COMMIT",
        "Continue a dead answer on the next model",
        "deadlines",
        "boolean",
        settings_attr="fallback_resume_after_commit",
        default="true",
        description=(
            "When a model dies part-way through an answer, the setting above "
            "ends the message early and the reader keeps whatever was written. "
            "With this on, the route goes one step further: the next model is "
            "given the text already on screen and asked to carry on from it, "
            "and its output is spliced into the same message -- so the turn "
            "survives instead of stopping short. It is the same chain, the "
            "same bench and the same budget as an ordinary fallback; nothing "
            "new is retried. Continuation is not reliable on every model: many "
            "answer nothing, and one that starts the answer over is rejected "
            "rather than shown twice. Every one of those outcomes ends as the "
            "short message you would have got anyway, never as an error. The "
            "one state never continued is a half-written tool call. Turn this "
            "off to stop at the short message."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_COMMIT_HOLDBACK_SECONDS",
        "Commit holdback",
        "deadlines",
        "number",
        settings_attr="stream_commit_holdback_seconds",
        default="0.75",
        description=(
            "Seconds the first output is held before it goes to the client. "
            "While it is held a failure can still fall back silently, so this "
            "is the width of the invisible-recovery window. 0 commits at once "
            "and disables invisible recovery."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_COMMIT_HOLDBACK_CHARS",
        "Commit holdback characters",
        "deadlines",
        "number",
        settings_attr="stream_commit_holdback_chars",
        default="0",
        description=(
            "Visible characters that must also arrive before output is "
            "released, on top of the seconds above -- both conditions have to "
            "be met, or the stream has to end. It buys the trade the seconds "
            "box cannot: a model that writes one word and dies inside the "
            "window has shown the reader nothing, so the route can start over "
            "on the next model invisibly and the reader sees only the answer "
            "that worked. The cost is paid on every request, in time-to-first-"
            "visible-word, whether or not anything goes wrong. 0 asks only the "
            "clock. The buffer's own 65,536-byte ceiling still releases output "
            "whatever is set here."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_KEEPALIVE_IDLE_SECONDS",
        "Keepalive after",
        "stream_keepalive",
        "number",
        settings_attr="stream_keepalive_idle_seconds",
        default="30",
        affects_providers=False,
        description=(
            "Seconds a streaming response may be silent before MCC writes the "
            'first keepalive: an "event: ping" frame on /v1/messages, an SSE comment '
            '(": keepalive") on /v1/chat/completions, /v1/responses and '
            "Gemini streamGenerateContent. Most requests produce their first "
            "byte well inside 30 s and never see one. Read this before relying "
            "on it: the official Anthropic SDK -- which is what Claude Code "
            "uses -- throws ping events away before its idle timer sees "
            "them, so for Claude Code this does nothing unless "
            "_CLAUDE_CODE_ASSUME_FIRST_PARTY_BASE_URL=1 is set in its "
            "environment, which turns on the byte-level timer that does count "
            "them, or Keepalive mode below is frames, which covers a model "
            "that has started answering and then goes quiet. It does help "
            "OpenAI and Gemini SDK clients, whose timeouts count bytes, and "
            "any proxy or load balancer between the client and MCC that "
            "closes idle connections. One trade: if the first "
            "keepalive goes out before any model has answered, the HTTP status "
            "is already 200, so a failure after it reaches the client as an "
            "error inside the stream instead of an HTTP error status. 0 never "
            "writes a keepalive."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_KEEPALIVE_INTERVAL_SECONDS",
        "Keepalive interval",
        "stream_keepalive",
        "number",
        settings_attr="stream_keepalive_interval_seconds",
        default="20",
        affects_providers=False,
        description=(
            "Seconds between keepalives after the first, for as long as the "
            "silence lasts. A real frame from the model resets the clock, and "
            "the next keepalive waits the full delay above again."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_KEEPALIVE_MAX_SECONDS",
        "Keepalive cap",
        "stream_keepalive",
        "number",
        settings_attr="stream_keepalive_max_seconds",
        default="300",
        affects_providers=False,
        description=(
            "Longest single stretch of silence MCC keeps alive. Past it MCC "
            "stops writing keepalives, and the client's own idle timer runs "
            "exactly as it would with keepalives off -- so a model that never "
            "answers cannot hold a client on a spinner for longer than this "
            "plus that timer. 0 keeps a silent stream alive for as long as it "
            "stays open, which with every deadline at 0 can be indefinitely."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_KEEPALIVE_MODE",
        "Keepalive mode",
        "stream_keepalive",
        "select",
        settings_attr="stream_keepalive_mode",
        default="ping",
        options=("ping", "frames"),
        affects_providers=False,
        description=(
            "What the keepalive is on /v1/messages. ping (default): Anthropic's "
            'own "event: ping", which Claude Code ignores. frames (opt-in): '
            "while the model's own text or tool-call block is open, the "
            "keepalive is an empty delta of that same block -- a text_delta "
            'with "" or an input_json_delta with "" -- which Claude Code\'s '
            "idle timer does count, and which adds nothing to the answer: the "
            "text and tool arguments the client puts together are identical "
            "with it on or off. The bytes on the wire are not, which is why "
            "it is off by default. Anywhere else it is still a ping, so it "
            "does not help before the model's first block, between blocks or "
            "while the model is thinking; it never invents a thinking block. "
            "The cap above still applies. Each request records how many of "
            "these frames it sent. The other surfaces keep their SSE comment "
            "whatever this says."
        ),
    ),
    ConfigFieldSpec(
        "HTTP_READ_TIMEOUT",
        "HTTP Read Timeout",
        "deadlines",
        "number",
        settings_attr="http_read_timeout",
        minimum=0,
        maximum=86400,
        default="300",
        description=(
            "Transport ceiling on waiting for bytes from a provider. It sits under "
            "every deadline above: set below the first-token deadline and a slow "
            "model produces a transport error instead of a clean handover to the "
            "next model."
        ),
    ),
    ConfigFieldSpec(
        "HTTP_WRITE_TIMEOUT",
        "HTTP Write Timeout",
        "deadlines",
        "number",
        settings_attr="http_write_timeout",
        minimum=0,
        maximum=86400,
        default="60",
        description=(
            "Transport ceiling on sending one request body to a provider. Large "
            "image or document payloads are what run into it."
        ),
    ),
    ConfigFieldSpec(
        "HTTP_CONNECT_TIMEOUT",
        "HTTP Connect Timeout",
        "deadlines",
        "number",
        settings_attr="http_connect_timeout",
        minimum=0,
        maximum=86400,
        default="60",
        description=(
            "Transport ceiling on opening the connection. A provider that is down "
            "usually refuses or times out here, before any deadline above applies."
        ),
    ),
    ConfigFieldSpec(
        "SERVER_GRACEFUL_SHUTDOWN_SECONDS",
        "Graceful shutdown budget",
        "deadlines",
        "number",
        settings_attr="server_graceful_shutdown_seconds",
        default="20",
        restart_required=True,
        description=(
            "Seconds a stop may take, end to end -- a Ctrl+C, the reload after "
            "you apply a setting, or the restart that finishes an update. At the "
            "bound the server closes whatever is still open: an in-flight stream "
            "simply ends and your coding agent retries onto the restarted "
            "server. From the instant a stop begins, new requests are refused "
            "with 503 so they cannot extend it, and the process exits a few "
            "seconds past the bound whatever is still running. Raise it if long "
            "requests matter more than a fast restart; 1s is the floor and 600s "
            "the ceiling. If you set 300 here on an earlier version, consider "
            "20: before 6.41.0 this bounded only one wait inside the stop and "
            "the rest was unbounded, so a large value cost nothing -- now it is "
            "the time you wait for a restart. It is also the time you wait for "
            "every UPDATE, twice over: the installer does not start until the "
            "old server has finished draining, and the reconnect budget the "
            "desktop window counts down is this number plus the install "
            "allowance. Measured on a real machine, 300 here added five silent "
            "minutes to a fourteen-minute update and turned the window's "
            '"reconnecting for up to 17 minutes" into 22. '
            "Requires a restart: the supervisor that runs the stop reads it once, when "
            "the server starts."
        ),
    ),
    ConfigFieldSpec(
        "SERVER_PORT_TAKEOVER",
        "Port takeover on start",
        "deadlines",
        "select",
        settings_attr="server_port_takeover",
        default="always",
        restart_required=True,
        options=(
            ConfigOptionSpec("always", "Replace a holder that is not answering"),
            ConfigOptionSpec(
                "mcc-only",
                "Replace only My Claude Code's own processes that are not answering",
            ),
            ConfigOptionSpec("never", "Stop nothing; refuse to start"),
        ),
        description=(
            "What happens when this server starts and something is already "
            "listening on its port. Always -- the default -- replaces a holder "
            "that is not answering, which is what makes a restart or an update "
            "come back on its own: the commonest holder by far is My Claude "
            "Code's own previous process, one that overran its drain. Since "
            "7.70.0 a My Claude Code server that IS answering (healthy, busy or "
            "still starting) is never stopped: the new start prints which "
            "server already has the port (its process id and how to stop it), "
            "exits with code 1 and stops nothing. To replace a running server, "
            "stop it first. Before deciding, the new start asks the holder's "
            "/health with the desktop app's own patience (the "
            "DESKTOP_HEALTH_PROBE_TIMEOUTS ladder, 30 s at most), and waits "
            "for one that says it is shutting down. A holder that is not My Claude Code is named in one WARNING "
            "line in the server log before it is stopped. Mcc-only replaces "
            "only processes this install can identify as its own and leaves "
            "anything else alone -- pick it if this port might legitimately "
            "belong to another program. Never is the behaviour of 6.58.4 and "
            "earlier: the server names the holder and refuses to start, and you "
            "sort it out by hand. Whether a holder is stopped is still decided "
            "by its process; what it answers on the port can only ever make a "
            "start stop nothing. Requires a restart: it is read only by the "
            "supervisor, once, when the server starts and binds."
        ),
    ),
    ConfigFieldSpec(
        "SERVER_STALE_SERVER_ACTION",
        "Other My Claude Code servers",
        "deadlines",
        "select",
        settings_attr="server_stale_server_action",
        default="report",
        restart_required=True,
        options=(
            ConfigOptionSpec("report", "Name them in the log and leave them alone"),
            ConfigOptionSpec("stop", "Also stop the ones proven to be finished"),
        ),
        description=(
            "What this server does about OTHER My Claude Code servers it finds "
            "running when it starts. Report -- the default -- writes one line "
            "per server into the server log naming its process id, its session, "
            "the port it recorded, when it started, when it last checked in and "
            "which files it is holding open, and stops nothing whatsoever. That "
            "is the safe answer and almost always the right one: a server that "
            "is not listening on a port right now may be starting, may be "
            "draining, or may be streaming an answer to a request it accepted "
            "before its socket closed. Stop also stops the ones this install "
            "can PROVE are finished -- a server whose heartbeat has been silent "
            "past the budget below AND whose port is now served by a different "
            "My Claude Code, or a launcher whose server process is gone "
            "entirely. It never stops a server merely because no listening "
            "socket was found for it. Turn this on if stale servers keep "
            "holding files open and making your updates retry. "
            "One kind is not this setting's to decide (7.72.0, your decision): an "
            "old server of THIS port and THIS configuration folder -- no listening "
            "socket anywhere, and its own record here names this port -- is "
            "stopped at start by process id after the stop budget to exit by "
            "itself, whichever value this has; this setting governs every other "
            "server. "
            "Requires a restart: it is read only by the supervisor, once, when the "
            "server starts."
        ),
    ),
    ConfigFieldSpec(
        "SERVER_STALE_SESSION_SECONDS",
        "Silence before a server counts as stale",
        "deadlines",
        "number",
        settings_attr="server_stale_session_seconds",
        default="900",
        restart_required=True,
        description=(
            "How long another My Claude Code server's heartbeat must have been "
            "silent before this install is willing to describe it as stale. A "
            "running server writes into its session row every 30 seconds, so "
            "the default of 900 is thirty missed beats. Silence alone never "
            "stops anything -- it only makes the word available; something else "
            "must also be serving that server's port before the setting above "
            "will act. Raise it if you keep servers parked for long periods. "
            "Requires a restart: the start-up survey of other servers reads it once, "
            "when the server starts (the Server page reads it on every load)."
        ),
    ),
    ConfigFieldSpec(
        "CATALOGUE_FETCH_TIMEOUT_SECONDS",
        "Coding agent catalogue build budget",
        "deadlines",
        "number",
        settings_attr="catalogue_fetch_timeout_seconds",
        default="20",
        description=(
            "Seconds an mcc-<agent> launcher waits for this server to build a "
            "coding agent's model list the first time, when no document for "
            "that agent exists under ~/.mcc yet. Every later launch reads the "
            "file the server keeps up to date and spends none of this. Read by "
            "the launcher process, so a change applies to the next mcc-<agent> "
            "you run, not to the server. 1s is the floor."
        ),
    ),
    # ---- Benching: when to stop trying a model ---------------------------
    ConfigFieldSpec(
        "FALLBACK_BENCH_ENABLED",
        "Bench failures",
        "benching",
        "select",
        settings_attr="fallback_bench_enabled",
        default="false",
        options=("false", "true"),
        description=(
            "Off (default): every model in the chain is tried every time. On: "
            "a model that keeps failing is skipped for FALLBACK_EJECT_SECONDS "
            "and a provider Retry-After is honoured, and every Eject setting "
            "below becomes live. Only model-shaped failures count towards the "
            "bench -- upstream 5xx, overloaded, and 401/403 from the provider. "
            "Timeouts, 429s, exhausted credits, context-length and "
            "malformed-request failures are "
            "the request's problem rather than the model's and never bench "
            "one. The default changed to off in 6.14.0; an install that "
            "already has this written in its .env keeps whatever it says."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_BEHAVIOR",
        "Eject mode",
        "benching",
        "select",
        settings_attr="fallback_behavior",
        default="rate_based",
        options=("rate_based", "legacy"),
        description=(
            "How a failing model is benched. rate_based (default) skips a model when its failure rate over the last FALLBACK_EJECT_WINDOW requests crosses FALLBACK_EJECT_FAILURE_RATE, for FALLBACK_EJECT_SECONDS. legacy preserves the historical consecutive-count behavior (FALLBACK_EJECT_AFTER_FAILURES + FALLBACK_EJECT_SECONDS)."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_EJECT_WINDOW",
        "Rate window (requests)",
        "benching",
        "number",
        settings_attr="fallback_eject_window",
        default="10",
        description=(
            "Window size in requests for the rate-based eject math. A model is benched when at least FALLBACK_EJECT_FAILURE_RATE of its last N requests failed. Ignored in legacy mode."
        ),
        minimum=1,
    ),
    ConfigFieldSpec(
        "FALLBACK_EJECT_FAILURE_RATE",
        "Failure rate threshold",
        "benching",
        "number",
        settings_attr="fallback_eject_failure_rate",
        default="0.5",
        description=(
            "Fraction of failures in the window (0.0-1.0) that benches a model. Ignored in legacy mode."
        ),
        minimum=0.0,
        maximum=1.0,
    ),
    ConfigFieldSpec(
        "FALLBACK_EJECT_MIN_SAMPLES",
        "Min samples before evaluation",
        "benching",
        "number",
        settings_attr="fallback_eject_min_samples",
        default="8",
        description=(
            "Minimum requests observed before the failure rate is evaluated. Prevents a single failure on a low-traffic model from tripping it. Ignored in legacy mode."
        ),
        minimum=1,
    ),
    ConfigFieldSpec(
        "FALLBACK_EJECT_AFTER_FAILURES",
        "Bench a model after",
        "benching",
        "number",
        settings_attr="fallback_eject_after_failures",
        default="3",
        description=(
            "Consecutive failures before routing skips a model, so a request "
            "stops re-paying a dead model's timeout on its way to a healthy "
            "one. A chain is never emptied: if every model is benched they "
            "are tried in order anyway. 0 disables benching."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_EJECT_SECONDS",
        "Keep it benched for",
        "benching",
        "number",
        settings_attr="fallback_eject_seconds",
        default="10",
        description="Seconds a benched model stays out of routing.",
    ),
    ConfigFieldSpec(
        "FALLBACK_RETRY_FIRST",
        "Retry primary once",
        "benching",
        "select",
        settings_attr="fallback_retry_first",
        default="skip",
        options=("skip", "retry_once"),
        description=(
            "What happens when the primary model fails. skip (default) moves straight to the next fallback. retry_once gives the primary one more chance for transient errors (timeout, 5xx, 429) before falling through. Auth and invalid-request errors are never retried regardless."
        ),
    ),
    ConfigFieldSpec(
        "FALLBACK_COOLDOWN_STEP_OVER_FLOOR",
        "Step over a cooled-down model when its wait is at least",
        "benching",
        "number",
        settings_attr="fallback_cooldown_step_over_floor",
        default="5",
        advanced=True,
        description=(
            "Seconds of remaining rate-limit cooldown that make it worth "
            "trying the next model instead of waiting. Shorter waits are "
            "waited out, because stepping over costs the chain a slot."
        ),
    ),
    # ---- Provider retries: how hard to try before the chain --------------
    ConfigFieldSpec(
        "PROVIDER_RETRY_ATTEMPTS",
        "Retries before the chain",
        "provider_retries",
        "number",
        settings_attr="provider_retry_attempts",
        default="2",
        description=(
            "How many times one model is retried on the same key after an "
            "upstream 5xx, a dropped connection or a 429, before the next "
            'key or model is tried. With "Route around a rate-limited '
            'model" on, a 429 uses none of these and moves on at once. '
            "Each retry waits longer than the last, so the two shipped "
            "attempts spend about 2s before a healthy fallback is used."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_EARLY_RETRY_ATTEMPTS",
        "Retries inside one model",
        "provider_retries",
        "number",
        settings_attr="stream_early_retry_attempts",
        default="5",
        advanced=True,
        description=(
            "Attempts a provider makes on its own, before the failure reaches "
            "routing at all."
        ),
    ),
    ConfigFieldSpec(
        "STREAM_MIDSTREAM_RECOVERY_ATTEMPTS",
        "Mid-stream recovery attempts",
        "provider_retries",
        "number",
        settings_attr="stream_midstream_recovery_attempts",
        default="5",
        description=(
            "After output has started and the connection drops, how many "
            "times the same model is asked to finish. No chain can help here, "
            "so this bounds how long a dying stream may hold a request."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_RETRY_BACKOFF_BASE_SECONDS",
        "Retry backoff: first wait",
        "provider_retries",
        "number",
        settings_attr="provider_retry_backoff_base_seconds",
        default="2",
        advanced=True,
        description=(
            "How long a provider waits before its first retry of a 429 or "
            "5xx. Each further retry doubles it."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_RETRY_BACKOFF_MAX_SECONDS",
        "Retry backoff: longest wait",
        "provider_retries",
        "number",
        settings_attr="provider_retry_backoff_max_seconds",
        default="5",
        advanced=True,
        description=(
            "The longest single wait between one model's own retries -- the "
            "ceiling the doubling backoff stops growing past. That ladder now "
            "runs only for an upstream 5xx or a dropped connection, and the "
            "fallback chain is not consulted until it is spent, so every "
            "second here is added to how long a request waits before another "
            "model is tried. A 429 walks no ladder at all."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_RETRY_BACKOFF_JITTER_SECONDS",
        "Retry backoff: jitter",
        "provider_retries",
        "number",
        settings_attr="provider_retry_backoff_jitter_seconds",
        default="0.5",
        advanced=True,
        description=(
            "Random spread added to each retry wait so several clients "
            "hitting the same limit do not retry in lockstep."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_RATE_LIMIT",
        "Provider Rate Limit",
        "provider_retries",
        "number",
        settings_attr="provider_rate_limit",
        default="300",
        description=(
            "Requests one provider may start inside the window below. This is a "
            "client-side pace, not the provider's own limit. The shipped 300 "
            "per 2s is 150 a second per provider -- far above any interactive "
            "volume, so it throttles nothing you can type while still capping a "
            "runaway loop. 0 paces nothing at all. A provider that is really "
            "over quota answers 429 with a Retry-After, which is obeyed either "
            "way. Lower it to hold a metered key back on purpose -- it is "
            "counted per provider, and every routing attempt spends one."
        ),
    ),
    ConfigFieldSpec(
        "PROVIDER_RATE_WINDOW",
        "Provider Rate Window",
        "provider_retries",
        "number",
        settings_attr="provider_rate_window",
        minimum=1,
        maximum=86400,
        default="2",
        description="Length of the window the request count above is measured over.",
    ),
    ConfigFieldSpec(
        "PROVIDER_MAX_CONCURRENCY",
        "Provider Max Concurrency",
        "provider_retries",
        "number",
        settings_attr="provider_max_concurrency",
        minimum=0,
        maximum=1000000,
        default="300",
        description=(
            "Streams one provider may have open at once. A further request waits "
            "for a slot rather than being refused."
        ),
    ),
    # ---- Credential health: what one key's failures cost it --------------
    ConfigFieldSpec(
        "RATE_LIMIT_COOLDOWN_SECONDS",
        "Rate-limit cooldown",
        "credential_health",
        "number",
        settings_attr="rate_limit_cooldown_seconds",
        default="60",
        advanced=True,
        description=(
            "How long a rate-limited provider is paused when it sends no "
            "Retry-After header of its own to obey. 0 does not pause at all -- "
            "the key is offered again immediately, and the provider goes on "
            "answering 429 until it stops."
        ),
    ),
    ConfigFieldSpec(
        "RATE_LIMIT_COOLDOWN_MAX_SECONDS",
        "Longest cooldown a provider may ask for",
        "credential_health",
        "number",
        settings_attr="rate_limit_cooldown_max_seconds",
        default="3600",
        advanced=True,
        minimum=0,
        description=(
            "The ceiling on a wait a provider asks for in a Retry-After or "
            "x-ratelimit-reset header. An hour was hard-coded until 7.22.0 and "
            "is still the default, so leaving this alone changes nothing. "
            "Lower it to stop one buggy or hostile header taking a key out of "
            "the pool for an hour; 0 removes the ceiling and obeys whatever "
            "the provider asked for. It does not apply to a wait a provider "
            "published in the body of its answer -- that is a statement about "
            "the account's allowance for the day, is bounded at one day, and "
            "is ignored only by the cooldown mode below."
        ),
    ),
    ConfigFieldSpec(
        "RATE_LIMIT_COOLDOWN_MODE",
        "What a 429 costs the key",
        "credential_health",
        "select",
        settings_attr="rate_limit_cooldown_mode",
        default="provider",
        advanced=True,
        options=(
            ConfigOptionSpec("provider", "Wait as long as the provider asked"),
            ConfigOptionSpec("fixed", "Always the cooldown above"),
            ConfigOptionSpec("off", "Never pause -- keep trying"),
        ),
        description=(
            "Three settings, one question: what a 429 costs the key that met "
            "it. Wait as long as the provider asked is what every release "
            "before 7.22.0 did -- obey the Retry-After under the ceiling "
            "above, and use the cooldown above when the provider sent none. "
            "Always the cooldown above ignores what the provider published and "
            "uses your number, for a host whose headers you do not trust. "
            "Never pause benches nothing at all: no key bench, no (key, model) "
            "bench, no provider-wide pause. MCC still rotates to the next key "
            "and still moves down the fallback chain -- rotating and benching "
            "are separate questions -- so the consequence is the plain one: "
            "the provider goes on answering 429 and MCC goes on spending "
            "attempts on it. Setting the cooldown above to 0 is the milder "
            "version: nothing is benched when the provider sent no header, but "
            "a wait it did publish is still honoured."
        ),
    ),
    ConfigFieldSpec(
        "CREDENTIAL_LOCKOUT_TIERS",
        "Auth lockout ladder (seconds, comma-separated)",
        "credential_health",
        "text",
        settings_attr="credential_lockout_tiers",
        default="300,3600,86400",
        description=(
            "How long a key is benched after the provider rejects it with "
            "401/403, escalating one step per consecutive rejection and "
            "staying at the last entry. This is the only ladder left: a 429 "
            "waits exactly as long as the provider asked, and nothing else "
            "changes a key's health."
        ),
    ),
    ConfigFieldSpec(
        "USAGE_AUTO_REFRESH_SECONDS",
        "Usage page auto-refresh (seconds)",
        "loop_health",
        "number",
        settings_attr="usage_auto_refresh_seconds",
        default="30",
        description=(
            "Seconds between automatic re-reads of the providers whose own "
            "usage route MCC can read, while the Usage page is open and its "
            "tab is visible. Hidden tabs poll nothing and a tab that comes "
            "back refreshes once. A provider that answers 429 is skipped "
            "until its stated wait passes, and one that keeps failing backs "
            "off on its own, so a broken host is not asked every 30 seconds. "
            "0 turns the automatic refresh off and leaves the page on Read "
            "now only."
        ),
    ),
    ConfigFieldSpec(
        "USAGE_LAYOUT",
        "Usage page layout",
        "loop_health",
        "select",
        settings_attr="usage_layout",
        default=USAGE_LAYOUT_DEFAULT,
        # A view over one payload: no provider client, no catalogue and no
        # discovery reads this word, so saving it must not rebuild a provider
        # generation (III.6: "listing-only settings declare
        # affects_providers=False").
        affects_providers=False,
        # The value reaches the page through the same `/admin/api/config`
        # payload every other field rides in, and the page re-renders on the
        # save. Declaring the restart explicit-and-not-required keeps the
        # apply path from asking for one.
        options=(
            ConfigOptionSpec(
                "one_screen",
                "One screen — one compact row per provider, expanding in place",
            ),
            ConfigOptionSpec(
                "ledger_rows",
                "Ledger rows — one table row per provider, a micro-bar per window",
            ),
            ConfigOptionSpec(
                "meter_board",
                "Meter board — headline figures over full-width bands of meters",
            ),
            ConfigOptionSpec(
                "dial_cards",
                "Dial cards — a card per provider leading with one ring",
            ),
            ConfigOptionSpec(
                "master_detail",
                "Master and detail — a provider list beside a full inspector",
            ),
        ),
        description=(
            "How the Usage page arranges what it already knows. One screen "
            "(the default) puts every configured provider on a single compact "
            "row that opens in place, one row at a time, and is the shortest of "
            "the five. Ledger rows is one table row per provider with a "
            "micro-bar beside each window. Meter board leads with four counted "
            "headline figures over full-width bands, so every bar shares one "
            "column and one scale. Dial cards is a card per provider leading "
            "with one large ring for its most-pressured window. Master and "
            "detail is a provider list beside a full inspector for the one you "
            "select. All five show every configured provider and exactly the "
            "same figures, a bar only where the provider sent a percentage or a "
            "cap, money as money, and never a zero standing in for something "
            "nobody measured; they differ in arrangement, never in content. "
            "This is a machine setting on this server: there is no per-browser "
            "override, and a change applies as soon as the page re-reads its "
            "configuration."
        ),
    ),
    ConfigFieldSpec(
        "CREDENTIAL_MODEL_BENCH_ESCALATION",
        "Models before a whole key is benched",
        "credential_health",
        "number",
        settings_attr="credential_model_bench_escalation",
        default="2",
        minimum=0,
        description=(
            "A 429 benches only the model it happened on, on the key it "
            "happened on. Once this many different models are rate-limited "
            "on the same key at once, the key itself is benched instead. "
            "1 benches the whole key on every 429; 0 never does."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_MAX_SWITCHES_PER_REQUEST",
        "Proxy switches per request",
        "credential_health",
        "number",
        settings_attr="proxy_max_switches_per_request",
        default="2",
        advanced=True,
        minimum=1,
        maximum=5,
        description=(
            "The most times one request may move to the next address in a "
            "provider's proxy chain before the failure is handed to the model "
            "fallback chain as it is today. 2 tries at most three addresses. "
            "Every switch spends wall-clock inside a single attempt and the "
            "deadlines do not move to make room. Each chain carries its own "
            "number on the Proxying page; the smaller of the two applies. "
            "Nothing at all happens on a provider with no chain."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHAIN_MAX_ENTRIES",
        "Most entries in one proxy chain",
        "credential_health",
        "number",
        settings_attr="proxy_chain_max_entries",
        default="0",
        advanced=True,
        minimum=0,
        description=(
            "How many addresses one provider's chain may hold. 0 -- what "
            "ships -- means no limit: paste as many as you like. Set a number "
            "if you want MCC to refuse a longer chain, and it refuses it with "
            "a message rather than silently dropping the extra entries. "
            "Length costs memory for the list, not connections: a chain's "
            "legs are built on first use and closed again when idle."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_MAX_OPEN_LEGS",
        "Open connections per proxy chain",
        "credential_health",
        "number",
        settings_attr="proxy_max_open_legs",
        default="32",
        advanced=True,
        minimum=0,
        maximum=4096,
        description=(
            "How many addresses in one chain may hold an open HTTP client at "
            "the same time. A leg is built the first time a request goes out "
            "through it and closed again when it has been idle longest, so a "
            "three-hundred-entry chain does not mean three hundred connection "
            "pools. 0 keeps every leg that was ever used open."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CONNECT_TIMEOUT_SECONDS",
        "Proxy connect timeout (seconds)",
        "credential_health",
        "number",
        settings_attr="proxy_connect_timeout_seconds",
        default="10",
        advanced=True,
        minimum=1,
        maximum=120,
        description=(
            "How long a request waits for the handshake with a proxy address "
            "before giving up on it and trying the next one. Establishing the "
            "connection only, and only when the request is going out through "
            "a proxy: the read and write timeouts are the provider's own, and "
            "a provider with no chain is not affected at all. Since 7.36.1 it "
            "also bounds the SOCKS5 handshake itself, which the HTTP library "
            "ran with no deadline at all -- a socks5 address that accepted "
            "the connection and then said nothing held the request for ever. "
            "A dead address costs this many seconds, once -- MCC no longer "
            "dials the same address a second time after a connect failure, "
            "because another address is what fixes one."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_KEEPALIVE_SECONDS",
        "Keep idle proxy connections open (seconds)",
        "credential_health",
        "number",
        settings_attr="proxy_keepalive_seconds",
        default="0",
        advanced=True,
        minimum=0,
        maximum=3600,
        description=(
            "How long a connection through a proxy address stays open while "
            "idle, so the next request through the same address reuses it. "
            "0 -- what ships -- leaves the HTTP library's own 5 seconds: a "
            "request more than five seconds after the last one through that "
            "address dials the proxy and runs the tunnel and TLS handshakes "
            "again, which through a free proxy has measured 2.8 to 52 "
            "seconds. 60 is recommended when your chains use proxies: "
            "requests up to a minute apart then skip the handshake. That "
            "holds for Chat Completions, Responses and Messages streams "
            "and for any request that is not streamed (a Chat Completions "
            "stream closed its connection at [DONE] and paid the handshake "
            "every time until 7.111.1). Only the "
            "proxy entries of a chain with two or more entries are affected; "
            "a provider with no chain, a single fixed proxy, a Direct entry "
            "and the Direct fallback keep exactly what they had. Applies to "
            "requests after Save. A proxy that silently drops idle "
            "connections can make the first request after a pause fail on "
            "that address, and the chain moves on as for any dropped "
            "connection."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_MAX_LIVE_FAILURES",
        "Live proxy failures before going direct",
        "credential_health",
        "number",
        settings_attr="proxy_max_live_failures",
        default="5",
        advanced=True,
        minimum=0,
        maximum=1000,
        description=(
            "How many addresses may fail while actually carrying one request "
            "before MCC stops walking the chain and sends that request out on "
            "this machine's own address instead. Addresses already known to "
            "be unhealthy are skipped for free and do not count here. 0 "
            "removes the bound, which on a long chain of dead addresses is "
            "one connect timeout each inside a single attempt. Whether the "
            "direct fallback happens at all is a per-chain switch on the "
            "Proxying page."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_HEALTH_REPROBE_ENABLED",
        "Re-test unhealthy proxies so they can come back",
        "credential_health",
        "boolean",
        settings_attr="proxy_health_reprobe_enabled",
        default="true",
        advanced=True,
        description=(
            "An address that failed is held out of the rotation until a check "
            "passes -- a bench running out means 'due for a re-check', never "
            "'healthy again'. This loop is what runs that re-check, on the "
            "same 1 minute / 5 minute / 1 hour ladder the bench uses. It "
            "contacts only the provider hosts you already route to, only for "
            "addresses in an ENABLED chain, and only ones that have already "
            "failed on your own traffic. Turn it off and an address that "
            "fails stays out until you press Check now."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_ENABLED",
        "Check proxies in the background",
        "credential_health",
        "boolean",
        settings_attr="proxy_check_enabled",
        default="false",
        advanced=True,
        description=(
            "Re-measure every address in a proxy chain on a timer: does it "
            "answer, does its tunnel keep certificate validation intact, and "
            "how long does it take. A proxy that breaks certificate "
            "validation is refused and stops being used; a dead one is "
            "benched and the chain routes around it without you doing "
            "anything. Off by default, and while it is off MCC makes no "
            "outbound request you did not ask for -- the Test button on the "
            "Proxying page always works and is one request per press."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_INTERVAL_MINUTES",
        "Minutes between proxy checks",
        "credential_health",
        "number",
        settings_attr="proxy_check_interval_minutes",
        default="30",
        advanced=True,
        minimum=0,
        maximum=1440,
        description=(
            "How often the background checker sweeps the addresses in your "
            "chains. One HEAD request per address per sweep, to that "
            "provider's own host. 0 switches the loop off even when the "
            "check above is enabled."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_EXIT_IP_URL",
        "Exit-IP check URL",
        "credential_health",
        "text",
        settings_attr="proxy_check_exit_ip_url",
        default="",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        description=(
            "Optional, and empty by default. A URL of your choosing that "
            "answers with the address it saw, fetched through each proxy so "
            "you can see that the source address really changed. MCC ships no "
            "default here: a URL is the one part of the check that contacts "
            "somebody you did not already choose to talk to, so it happens "
            "only if you name them. Or write provider: each check then asks "
            "the provider's own host (its /cdn-cgi/trace, through the tunnel) "
            "instead, which contacts nobody new; providers behind Cloudflare "
            "answer with the address, its country and whether it is WARP. "
            "JSON (ip, country, asn/org), trace and plain-text answers are "
            "read. It never decides whether a proxy passes."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_RUNNER_PORTS",
        "Loopback ports for WireGuard runners (first-last)",
        "credential_health",
        "text",
        settings_attr="proxy_runner_ports",
        default="41000-41999",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        description=(
            "Where a WireGuard file you import on the Proxying page listens on "
            "this computer: its SOCKS5 port, its health port and one port per "
            "in-tunnel exit, all on 127.0.0.1, chosen from this range when you "
            "import the file and kept for good, so its addresses keep their "
            "names. Only ports that bind at that moment are taken; on Windows, "
            "the ranges `netsh int ipv4 show excludedportrange protocol=tcp` "
            "lists never do. A change applies to the next import or to Pick "
            "new ports on a card; a running tunnel keeps its ports."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FEED_REFRESH_ENABLED",
        "Refresh proxy feeds in the background",
        "credential_health",
        "boolean",
        settings_attr="proxy_feed_refresh_enabled",
        default="false",
        advanced=True,
        affects_providers=False,
        description=(
            "Re-read the public proxy lists you switched on, on a timer, so "
            "the candidate list on the Proxying page stays current. This is "
            "only half the switch: which lists may be read at all is chosen "
            "on that page and nothing is selected on a fresh install, so "
            "turning this on by itself still contacts nobody. A candidate is "
            "never used for anything until you move it into a chain by hand."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FEED_REFRESH_MINUTES",
        "Minutes between proxy feed refreshes",
        "credential_health",
        "number",
        settings_attr="proxy_feed_refresh_minutes",
        default="60",
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=10080,
        description=(
            "How often the enabled feeds are re-read. One request per feed "
            "per pass. Anything under 30 minutes is treated as 30: these are "
            "other people's servers and their lists do not change faster than "
            "that. 0 switches the loop off even when the setting above is on."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CANDIDATES_MAX",
        "Most addresses one fetch may offer",
        "credential_health",
        "number",
        settings_attr="proxy_candidates_max",
        default="0",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=100000,
        description=(
            "How many of the addresses a fetch found it tests and keeps on "
            "offer, best-ranked first. 0 is no limit and is what ships: a "
            "chain has held any number of entries since 7.19.0, so trimming "
            "the offer to a round number would be MCC inventing a ceiling you "
            "did not ask for. Set one if you would rather a fetch finished "
            "sooner -- the addresses more feeds agree on are tested first."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FETCH_TEST_CONCURRENCY",
        "Addresses tested at once by a fetch",
        "credential_health",
        "number",
        settings_attr="proxy_fetch_test_concurrency",
        default="100",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=4,
        maximum=500,
        description=(
            "A fetch tests every address it found before offering it, and a "
            "public list holds hundreds. Each test waits on somebody else's "
            "network rather than on this machine, so they overlap. Measured: "
            "seven lists offered 1,592 addresses and 32 at a time had tested "
            "848 of them after three minutes, because a dead address costs the "
            "whole connect timeout. A hundred is the default and 500 the "
            "ceiling. Raising this opens more sockets at once; the number here "
            "is exactly how many. The single Test and Add buttons are "
            "unaffected -- those are one address with you watching."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FETCH_CONCURRENCY_MODE",
        "How that number is read",
        "credential_health",
        "select",
        settings_attr="proxy_fetch_concurrency_mode",
        default="fixed",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        options=(
            ConfigOptionSpec("fixed", "A count of addresses"),
            ConfigOptionSpec("percent", "A percentage of what the feeds offered"),
        ),
        description=(
            "A count of addresses is what MCC has always meant by the setting "
            "above. A percentage reads the same number against however many "
            "addresses your feeds actually offered this pass -- so 6 with "
            "1,592 on offer tests 96 at a time, and the same setting paces a "
            "list of two hundred and a list of five thousand. It is resolved "
            "after the lists are read, never below 4 and never above 500, and "
            "the Proxying page says what it worked out to. In percent mode a "
            "number outside 1-100 is a typo: it is reported on the page and "
            "read as a fixed count for that pass rather than refusing to run."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FETCH_CHECK_DEPTH",
        "How far a fetch tests each address",
        "credential_health",
        "select",
        settings_attr="proxy_fetch_check_depth",
        default="tls",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        options=(
            ConfigOptionSpec("tls", "Tunnel and verify the certificate"),
            ConfigOptionSpec("request", "Tunnel and send an HTTPS request"),
        ),
        description=(
            "Tunnel and verify opens the tunnel, completes a full TLS "
            "handshake to the provider's own host through it with ordinary "
            "strict trust, and closes -- no HTTP request is sent. It catches "
            "an intercepting proxy exactly as the other one does, because that "
            "verdict arrives during the handshake. It ships as the default "
            "because a sweep of 1,592 addresses otherwise arrives at your "
            "provider as about a thousand requests from a thousand different "
            "source addresses, which is a lot to ask of somebody else's "
            "service for an answer the handshake already gave. Tunnel and send "
            'a request is what 7.22.1 did. Either way, Test, Add and "Add all '
            'working" always send the request: an address entering a chain is '
            "proven end to end."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FETCH_CONNECT_TIMEOUT_SECONDS",
        "Seconds a fetch waits for an address to answer",
        "credential_health",
        "number",
        settings_attr="proxy_fetch_connect_timeout_seconds",
        default="5",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=60,
        description=(
            "The first step of a fetch's test is a plain TCP connection, and "
            "the commonest thing in a public list is an address that has "
            "stopped listening. This is how long that step waits before "
            "calling it dead. It applies only to the fetch sweep: an address "
            "that does answer gets the full check timeout for the HTTPS "
            "handshake that follows, and the Test button is unaffected."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_TIMEOUT_SECONDS",
        "Seconds one leg of an address check may take",
        "credential_health",
        "number",
        settings_attr="proxy_check_timeout_seconds",
        default="10",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=120,
        description=(
            "Every check of an address opens a tunnel and completes a TLS "
            "handshake to your provider's own host through it; this is how "
            "long any one of those steps may take before the address is "
            "called dead. Ten seconds is what MCC has always used and nothing "
            "changes unless you change it. Raise it for a chain that has to "
            "reach the other side of the world -- a working but distant "
            "address can otherwise be written off. Lower it and a sweep "
            "finishes sooner, at the cost of failing addresses that were only "
            "slow. This is the check, not the request path: a real request "
            'through a proxy uses "Seconds to open a proxied connection".'
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_CONFIRM_ATTEMPTS",
        "Re-tests before a proxy check calls an address dead",
        "credential_health",
        "number",
        settings_attr="proxy_check_confirm_attempts",
        default="3",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=10,
        description=(
            "How hard MCC tries before it calls an address dead. A FETCH "
            "re-tests everything its first sweep called dead (except a proxy "
            "that refused the connection outright) this many more times, with "
            "the live connect limit: measured on 1,000 feed addresses, a "
            "fetch called 775 dead and three re-tests 30 seconds apart found "
            "82, then 33, then 47 of them working. The health re-prober, Test "
            "all and Add all working give each address this many tries in "
            "total and move it down the re-check ladder only when every try "
            "failed -- there, 1 is how MCC worked before 7.53.0. The "
            "single-row Test is always one try."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_CONFIRM_SPACING_SECONDS",
        "Seconds between those tries",
        "credential_health",
        "number",
        settings_attr="proxy_check_confirm_spacing_seconds",
        default="30",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=600,
        description=(
            "How long MCC waits between one try of an address and the next. "
            "Thirty seconds is the spacing the measurement behind the "
            "setting above used: a free proxy that missed one try is often "
            "back half a minute later. 0 re-tests at once. With 3 tries a "
            "fetch takes about two spacings longer than one try did."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_SLOW_MS",
        "Setup time (ms) above which a working proxy is 'slow'",
        "credential_health",
        "number",
        settings_attr="proxy_check_slow_ms",
        default="3000",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=100,
        maximum=60000,
        description=(
            "A working address whose connect, tunnel and TLS handshake took "
            "longer than this in total is labelled slow instead of working. "
            "It is a label, never a verdict: a slow address is kept and can "
            "be added to a chain. 3,000 ms marked the slowest 35% of the "
            "addresses a fetch passed on this machine, and 58% of the ones "
            "the re-tests recovered."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_LINK_GUARD",
        "Pause a fetch while your own connection is failing",
        "credential_health",
        "boolean",
        settings_attr="proxy_check_link_guard",
        default="true",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        description=(
            "Before a fetch and every 15 seconds while it runs, MCC makes one "
            "direct TLS handshake -- no proxy, no request -- to the provider "
            "host the fetch tests against. If that fails or takes longer than "
            "5 seconds, the fetch pauses, says your own connection is "
            "failing, and marks nothing dead until the handshake works "
            "again: a broken home link makes every proxy look dead."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_ORDER_RESORT_MINUTES",
        "Minutes between automatic speed orders of one chain",
        "credential_health",
        "number",
        settings_attr="proxy_order_resort_minutes",
        default="30",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=5,
        maximum=1440,
        description=(
            "With 'Keep the fastest healthy proxy first' on for a chain, MCC "
            "writes a new order into it at most once in this many minutes. "
            "This is a stability choice, not a measured number: with the "
            "25% / 500 ms margin a newcomer must beat the first address by, "
            "it keeps a chain from swapping back and forth between two "
            "addresses of similar speed, and it bounds how often that "
            "provider is rebuilt for a new order. 'Sort by speed now' is "
            "not held back by it."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_ORDER_RECENCY_HALF_LIFE_MINUTES",
        "Prefer recently proven proxies (half-life, minutes)",
        "credential_health",
        "number",
        settings_attr="proxy_order_recency_half_life_minutes",
        default="0",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=1440,
        description=(
            "0 -- what ships -- orders a chain by measured speed only, "
            "exactly as before. A number makes an address that has not "
            "carried a successful request for that many minutes rank as if "
            "it were twice as slow, for two half-lives four times, counted "
            "from the most recently proven address of the same chain. A "
            "successful request is one the provider answered, or that "
            "produced a first token, through that address; a health check "
            "alone never counts. It changes only the order MCC writes with "
            "'Keep the fastest healthy proxy first' on, or on 'Sort by speed "
            "now' -- which addresses are healthy, benched or skipped, and how "
            "a request moves between them, are untouched. Live requests are "
            "measured only while the request log is on (it is by default). "
            "10 is a good start."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CHECK_MAX_CONCURRENCY",
        "Addresses checked at once outside a fetch",
        "credential_health",
        "number",
        settings_attr="proxy_check_max_concurrency",
        default="4",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=128,
        description=(
            "How many addresses the background health re-prober tests at the "
            "same time. That loop is the only thing this paces: since 7.19.0 "
            "an address that failed stays out of the rotation until a check "
            "passes, and this is how many of those catch-up checks overlap. "
            "Four is what MCC has always used. Each one sends the full "
            "end-to-end request to your provider, so raising this sends that "
            "many at once from this machine -- which is why the ceiling is "
            "128 and not the 500 the fetch sweep allows. Raise it if a chain "
            "of many benched addresses takes too long to come back. The "
            'fetch sweep and "Add all working" are paced by "Addresses '
            'tested at once by a fetch" instead.'
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FEED_TIMEOUT_SECONDS",
        "Seconds one feed has to answer",
        "credential_health",
        "number",
        settings_attr="proxy_feed_timeout_seconds",
        default="15",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=300,
        description=(
            "Feeds are read one after another, so this is what bounds the "
            "Fetch button: a feed that has not answered in this long is "
            "skipped for that pass and the next one is read. Fifteen seconds "
            "is what MCC has always used. Raise it if you have a large list "
            "on a slow mirror and the Proxying page keeps reporting it as "
            "unreachable; a list that cannot answer at all is not one to "
            "build a chain on."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FEED_MAX",
        "Most feed URLs the store will hold",
        "credential_health",
        "number",
        settings_attr="proxy_feed_max",
        default="20",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=1000,
        description=(
            "Saving the feed list on the Proxying page refuses more than this "
            "many URLs. Twenty is what MCC has always allowed. It bounds a "
            "list you type, not anything a chain may hold: every feed is one "
            "request to somebody else's server on every refresh pass, so a "
            "hundred feeds is a hundred requests each time the loop runs. "
            "Raise it if you have the lists."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_CANDIDATE_BULK_MAX",
        "Most addresses one bulk Add may carry",
        "credential_health",
        "number",
        settings_attr="proxy_candidate_bulk_max",
        default="100",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=100000,
        description=(
            "How many addresses one press of Add all working, or of a bulk "
            "Discard, may send. A hundred is what MCC has always allowed. It "
            "bounds one request and the sweep it starts, not how many entries "
            "a chain may hold -- that has had no limit since 7.19.0. Raise it "
            "to hand a whole fetch to a provider in one press; every address "
            "is still proven end to end before it enters a chain."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_FETCH_PERSIST_INTERVAL_SECONDS",
        "Seconds between a running fetch's saves",
        "credential_health",
        "number",
        settings_attr="proxy_fetch_persist_interval_seconds",
        default="5",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=0.5,
        maximum=300,
        description=(
            "A fetch writes what has passed so far while it is still running, "
            "so a server that stops mid-sweep keeps the addresses it had "
            "already proven. This is the longest a proven address may sit "
            "unwritten. Five seconds is what MCC has always used. Lower it to "
            "lose less to a crash; raise it to touch the store less often "
            "during a long sweep. Addresses are also written whenever enough "
            "of them have accumulated, and always once at the end."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_COOLDOWN_SECONDS",
        "Address bench after an armed failure (seconds)",
        "credential_health",
        "number",
        settings_attr="proxy_cooldown_seconds",
        default="300",
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=86400,
        description=(
            "How long one address sits out after the provider answered with a "
            "failure class you armed on the Proxying page and published no "
            "wait of its own. Five minutes is what MCC has always used: long "
            "enough that a per-address allowance has a chance of rolling "
            "over, short enough that a chain of two recovers inside one "
            "working session. A wait the provider did publish is honoured "
            "instead, capped by the setting below. 0 means nothing is benched "
            "unless the provider timed the bench itself -- the same reading "
            "RATE_LIMIT_COOLDOWN_SECONDS has for a key."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_COOLDOWN_MAX_SECONDS",
        "Cap on a published wait for an address (seconds)",
        "credential_health",
        "number",
        settings_attr="proxy_cooldown_max_seconds",
        default="3600",
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=86400,
        description=(
            "The longest a Retry-After the provider sent may hold one address "
            "out of the chain. An hour, not the day the credential pool "
            "allows: a key the host refused until midnight really is refused "
            "until midnight, while an address is one of several and the cheap "
            "move is to try it again. Raise it to take a provider at its word "
            "for longer; lower it to re-try a benched address sooner than the "
            "provider asked."
        ),
    ),
    ConfigFieldSpec(
        "PROXY_REACHABILITY_TIERS",
        "Dead-address re-probe ladder (seconds, comma-separated)",
        "credential_health",
        "text",
        settings_attr="proxy_reachability_tiers",
        default="60,300,3600",
        advanced=True,
        affects_providers=False,
        description=(
            "How long an address that would not carry a request at all -- a "
            "refused CONNECT, a connect timeout, a 407 -- waits before it is "
            "re-probed, one step per consecutive failure and staying at the "
            "last entry. The same shape and the same rules as "
            "CREDENTIAL_LOCKOUT_TIERS, for the connection instead of the key. "
            "A failed address stays out of every chain until a check PASSES; "
            "this ladder only decides how soon that check is owed. Shortening "
            "it re-arms benches already on the books, including ones read "
            "back from disk at startup: a pending hour becomes the new last "
            "entry rather than running out the old one."
        ),
    ),
    ConfigFieldSpec(
        "RATE_LIMIT_ROUTES_AROUND_MODEL",
        "Route around a rate-limited model",
        "credential_health",
        "boolean",
        settings_attr="rate_limit_routes_around_model",
        default="false",
        description=(
            "Off (the default): a 429 follows your chain order. The same key "
            "is retried per Retries before the chain, with a short wait "
            "between tries, then each other key of the provider gets the same "
            "tries, and only then is the next chain entry used. On: after a "
            "429 on a provider with several keys, a later model of the SAME "
            "provider in your chain is tried first, on one key and with no "
            "waits; the chain entries in between are skipped for that "
            "request. On is faster when a gateway limits one model at a time; "
            "off never reorders your chain."
        ),
    ),
    # ---- Cost estimation -------------------------------------------------
    ConfigFieldSpec(
        "COST_ESTIMATION_ENABLED",
        "Estimate request cost",
        "cost",
        "boolean",
        settings_attr="cost_estimation_enabled",
        default="true",
        affects_providers=False,
        description=(
            "Works out what each request cost and stores it beside the "
            "request. Off, the cost column and the Analytics cost cards stay "
            "empty for new requests; rows already priced keep their figures."
        ),
    ),
    ConfigFieldSpec(
        "COST_ESTIMATION_MODE",
        "Which sources may price a request",
        "cost",
        "select",
        settings_attr="cost_estimation_mode",
        default="auto",
        affects_providers=False,
        options=(
            ConfigOptionSpec("auto", "The whole ladder (recommended)"),
            ConfigOptionSpec("reported_only", "Only what the host reports"),
            ConfigOptionSpec("computed_only", "Always compute, ignore the host"),
        ),
        description=(
            "Auto takes the host's own figure where it reports one and "
            "computes from a published price where it does not. Reported only "
            "leaves everything else unpriced. Computed only ignores the host's "
            "figure entirely, which is how you audit a provider's billing "
            "against a published price."
        ),
    ),
    ConfigFieldSpec(
        "COST_SOURCE_LITELLM_ENABLED",
        "Use LiteLLM's price map too",
        "cost",
        "boolean",
        settings_attr="cost_source_litellm_enabled",
        default="true",
        affects_providers=False,
        description=(
            "Adds LiteLLM's model_prices_and_context_window.json below "
            "models.dev for request billing: the widest published price table "
            "there is, and the only one that names a separate reasoning rate. "
            "On by default. Decoupled from MODEL_METADATA_LITELLM_ENABLED: "
            "enabling either downloads the single shared litellm-prices.json "
            "cache file once a day (fetched live and integrity-checked on "
            "every refresh, never shipped in the package). Turning this off "
            "stops LiteLLM from pricing requests while metadata reading stays "
            "independently controlled by MODEL_METADATA_LITELLM_ENABLED."
        ),
    ),
    ConfigFieldSpec(
        "LITELLM_CACHE_TTL_SECONDS",
        "LiteLLM price table freshness (seconds)",
        "cost",
        "number",
        settings_attr="litellm_cache_ttl_seconds",
        default="86400",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=0,
        maximum=31536000,
        description=(
            "How long the LiteLLM price table on disk is treated as current, "
            "while the source above is on. A day is what MCC has always used. "
            "Past it the next refresh revalidates with the ETag, so an "
            "unchanged table costs one conditional request rather than 2.3 "
            "MB, and the copy on disk keeps pricing requests meanwhile. "
            "Prices move more often than capabilities do, which is why this "
            "is a separate number from the catalogue's. 0 revalidates every "
            "pass."
        ),
    ),
    ConfigFieldSpec(
        "LITELLM_FETCH_TIMEOUT_SECONDS",
        "LiteLLM fetch timeout (seconds)",
        "cost",
        "number",
        settings_attr="litellm_fetch_timeout_seconds",
        default="10",
        restart_required=False,
        advanced=True,
        affects_providers=False,
        minimum=1,
        maximum=300,
        description=(
            "How long one fetch of the LiteLLM price table may take before "
            "that pass is written off. Ten seconds, unchanged. A pass that "
            "does not land changes nothing: the table already on disk goes on "
            "being used, and a payload that fails the integrity check is "
            "discarded rather than written. Raise it on a slow link."
        ),
    ),
    # ---- Request log: what to keep ---------------------------------------
    ConfigFieldSpec(
        "REQUEST_LOG_ENABLED",
        "Record requests",
        "request_log",
        "boolean",
        settings_attr="request_log_enabled",
        default="true",
        description="Turn the request log and the Analytics tab on or off.",
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_MAX_ROWS",
        "Requests to keep",
        "request_log",
        "number",
        settings_attr="request_log_max_rows",
        default="700000",
        description=(
            "The newest N requests are kept and older ones are deleted as new "
            "ones arrive. All-time counters keep counting either way; only "
            "the rows themselves are pruned."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_CAPTURE_BODIES",
        "Store prompts and replies",
        "request_log",
        "boolean",
        settings_attr="request_log_capture_bodies",
        default="true",
        description=(
            "Keeps the full text of each request so content search can find "
            "it. Bodies are about 99% of the stored bytes."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_CAPTURE_FOLDER",
        "Store each request's folder",
        "request_log",
        "boolean",
        settings_attr="request_log_capture_folder",
        default="true",
        description=(
            "Stores the working directory your agent reported, e.g. "
            "C:\\Users\\you\\Projects\\app. It is written to your local "
            "request log only, and it can contain your user name. Turning "
            "this off leaves the column empty for new requests; existing rows "
            "are not deleted."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_CAPTURE_SESSION",
        "Store each request's session id",
        "request_log",
        "boolean",
        settings_attr="request_log_capture_session",
        default="true",
        description=(
            "Stores the conversation id your agent sends with every request, "
            "and the subagent id when a subagent is speaking, so requests can "
            "be told apart by session. Written to your local request log only; "
            "nothing new is sent to any provider. Turning this off leaves the "
            "column empty for new requests; existing rows are not deleted."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_INFLIGHT_ENABLED",
        "Show requests in flight",
        "request_log",
        "boolean",
        settings_attr="request_inflight_enabled",
        default="true",
        affects_providers=False,
        description=(
            "Keeps an in-memory list of the requests this server is serving "
            "right now -- age, attempt, phase, characters streamed, session "
            "and folder -- so they can be seen before they finish and reach "
            "the log. Counts and labels only, never a prompt or a key, and no "
            "database work. Independent of the request log: it works with the "
            "log switched off. Nothing is ever written to disk by it."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_WIRE_BODY_MAX_CHARS",
        "Outbound body detail to store",
        "request_log",
        "number",
        settings_attr="request_log_wire_body_max_chars",
        default="8000",
        description=(
            "How much of each outbound request body the log stores. Sampling "
            "and reasoning parameters are always stored whole; this bounds the "
            "message and tool structure stored beside them."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_TOOL_ARGUMENT_MAX_CHARS",
        "Tool-call arguments before over-bound",
        "request_log",
        "number",
        settings_attr="request_log_tool_argument_max_chars",
        minimum=0,
        maximum=10000000,
        default="131072",
        description=(
            "The largest tool call's arguments, in characters, that the "
            "request log records as ordinary. A bigger call is recorded as "
            "over the bound and its arguments are never parsed. Nothing is "
            "truncated, refused or re-sent -- your client still receives "
            "every byte of every call. 0 disables the bound."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_LADDER_BODY_MAX_CHARS",
        "Upstream error detail per try",
        "request_log",
        "number",
        settings_attr="request_log_ladder_body_max_chars",
        minimum=0,
        maximum=10000000,
        default="800",
        description=(
            "How much of each upstream error body the retry ladder keeps, for "
            "every try behind an attempt. The ladder records the status, the "
            "credential and the wait for each try regardless; this only bounds "
            "the body stored beside them."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_COMPRESS_BODIES",
        "Compress stored text",
        "request_log",
        "boolean",
        settings_attr="request_log_compress_bodies",
        default="true",
        description=(
            "Compresses bodies and per-attempt wire snapshots against "
            "dictionaries learned from your own traffic, relearned in the "
            "background every 14 days, and stores a repeated prompt once. "
            "Applies to new rows; run mcc-compact-log to convert existing "
            "body history."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_CAPTURE_IMAGES",
        "Store image thumbnails",
        "request_log",
        "boolean",
        settings_attr="request_log_capture_images",
        default="true",
        description=(
            "Keeps a downscaled copy of every image or document a request "
            "carried, so the request detail can show what the model was "
            "looking at. The count is recorded either way."
        ),
    ),
    ConfigFieldSpec(
        "MEDIA_STORE_ENABLED",
        "Store generated media",
        "request_log",
        "boolean",
        settings_attr="media_store_enabled",
        default="false",
        description=(
            "Keeps a copy of every image a media endpoint generated, as a file "
            "named by its SHA-256 in the media folder beside the request log. "
            "Off by default: the hash, size, type and count are recorded either "
            "way. A file is deleted when the last request row that references it "
            "is pruned or the log is cleared; turning this off stops new copies "
            "and leaves existing ones in place."
        ),
        affects_providers=False,
    ),
    ConfigFieldSpec(
        "MEDIA_STORE_MAX_MB",
        "Stored media cap (MB)",
        "request_log",
        "number",
        settings_attr="media_store_max_mb",
        default="0",
        affects_providers=False,
        minimum=0,
        maximum=10_000_000,
        description=(
            "0 = keep every stored file until its request row is pruned. "
            "Above 0, the oldest stored media files are deleted first once "
            "their total passes this many MB; the request rows and their "
            "metadata stay."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_IMAGE_MAX_PIXELS",
        "Thumbnail size",
        "request_log",
        "number",
        settings_attr="request_log_image_max_pixels",
        default="512",
        description=(
            "Longest edge of a stored thumbnail. The same image re-sent on "
            "later turns of a conversation is stored once."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_TEXT_MAX_CHARS",
        "Longest text stored",
        "request_log",
        "number",
        settings_attr="request_log_text_max_chars",
        default="10000000",
        description=(
            "Text longer than this is truncated before it is stored, which "
            "also bounds what content search can ever find."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_COMPRESSION_LEVEL",
        "Compression level",
        "request_log",
        "number",
        settings_attr="request_log_compression_level",
        default="9",
        advanced=True,
        restart_required=False,
        description=(
            "zstd level for request bodies written from the next write after "
            "Save. Bodies already stored keep the level they were written "
            "with and read back the same whatever this is; the compression "
            "dictionary is unaffected. Through the writer on a real log, 3 "
            "wrote 3% more bytes than 9 in about the same time, and 15 wrote "
            "1% fewer at 4.6x the time."
        ),
    ),
    ConfigFieldSpec(
        "REQUEST_LOG_QUEUE_MAX_SIZE",
        "Pending writes held",
        "request_log",
        "number",
        settings_attr="request_log_queue_max_size",
        default="10000",
        advanced=True,
        description=(
            "Records waiting to be written. When this fills under a burst, "
            "further records are dropped rather than slowing the request."
        ),
    ),
    # ---- Desktop: mcc-desktop is a separate process, read once at launch --
    ConfigFieldSpec(
        "DESKTOP_HEALTH_CHECK_INTERVAL",
        "Startup health poll",
        "desktop",
        "number",
        settings_attr="desktop_health_check_interval",
        default="0.25",
        description=(
            "How often mcc-desktop checks whether a freshly spawned "
            "mcc-server has become healthy. Applies the next time mcc-desktop "
            "starts, not to a tray already running."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_SERVER_START_TIMEOUT",
        "Server start timeout",
        "desktop",
        "number",
        settings_attr="desktop_server_start_timeout",
        default="20",
        description=(
            "How long mcc-desktop waits for a spawned mcc-server to become "
            "healthy before reporting a start failure. Applies the next time "
            "mcc-desktop starts, not to a tray already running."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_SERVER_START_RETRIES",
        "Server start retries",
        "desktop",
        "number",
        settings_attr="desktop_server_start_retries",
        default="2",
        description=(
            "How many further attempts the desktop window makes after the "
            "first start timeout expires. The default gives a start three "
            "attempts of the timeout above -- 45 seconds -- before anything "
            "that looks like a failure is shown, and the window keeps "
            "checking even then. Applies the next time mcc-desktop starts, "
            "not to a window already open."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_ADMIN_REQUEST_TIMEOUT",
        "Admin API timeout",
        "desktop",
        "number",
        settings_attr="desktop_admin_request_timeout",
        default="5",
        description=(
            "Timeout for one loopback call mcc-desktop makes to the server's "
            "admin API. Applies the next time mcc-desktop starts, not to a "
            "tray already running."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_ACTIVATION_POLL_SECONDS",
        "Activation poll",
        "desktop",
        "number",
        settings_attr="desktop_activation_poll_seconds",
        default="1",
        advanced=True,
        description=(
            "How often mcc-desktop checks for another launch's \"show my "
            'window" signal. Applies the next time mcc-desktop starts, not '
            "to a tray already running."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_HEALTH_POLL_SECONDS",
        "Ongoing health poll",
        "desktop",
        "number",
        settings_attr="desktop_health_poll_seconds",
        default="30",
        description=(
            "How often the running tray probes mcc-server while it is "
            "answering. 30 s since 7.70.0 (it was 5 s): a healthy server needs "
            "no closer watching, and every probe is a request on its loop. "
            "After a failed probe it re-checks every 5 s, as before, so an "
            "outage is noticed just as quickly. Applies the next time "
            "mcc-desktop starts, not to a tray already running."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_HEALTH_FAILURE_THRESHOLD",
        "Outage threshold",
        "desktop",
        "number",
        settings_attr="desktop_health_failure_threshold",
        default="3",
        description=(
            "Consecutive failed health probes before mcc-desktop reports an "
            "outage, and the number of looks the desktop app needs (spread over "
            "that many lifecycle ticks, 30 s by default) before it replaces a "
            "server whose process is still running but has lost its port. This "
            "is what keeps a brief self-update restart, or a reload that "
            "re-opens its own port, from being read as the server dying. "
            "Applies the next time mcc-desktop starts, not to a tray already "
            "running."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_RECONNECT_RESTATUS_SECONDS",
        "Reconnect re-check",
        "desktop",
        "number",
        settings_attr="desktop_reconnect_restatus_seconds",
        default="30",
        advanced=True,
        description=(
            "While the server is busy - its process still holds the port but "
            "it is not answering - how often the desktop app and mcc-desktop "
            "ask the operating system again who holds the port. That lookup "
            "is itself work on a machine that is already busy, so a slow "
            "server is not asked about on every check; the moment a "
            "connection is refused instead, it is asked at once. Applies the "
            "next time mcc-desktop starts, not to a window already open."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_TICK_SECONDS",
        "Lifecycle tick",
        "desktop",
        "number",
        settings_attr="desktop_tick_seconds",
        default="10",
        advanced=True,
        description=(
            "How often the desktop app checks the server -- and, when the "
            "server is not running, how often it starts one. It never gives "
            "up and never parks on a button: the page says when it last "
            "checked and when it will try again. Applies the next time the "
            "desktop app starts, not to a window already open."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_START_BACKOFF_SECONDS",
        "Start backoff",
        "desktop",
        "number",
        settings_attr="desktop_start_backoff_seconds",
        default="10",
        advanced=True,
        description=(
            "The shortest gap between two server starts by the desktop app. "
            "Equal to the tick by default. Raise it if a server that fails on "
            "start should be retried less often; the health check keeps its "
            "own cadence either way."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_HEALTH_PROBE_TIMEOUT",
        "Health probe timeout",
        "desktop",
        "number",
        settings_attr="desktop_health_probe_timeout",
        default="1.5",
        advanced=True,
        description=(
            "How long one check of the server's health URL may take before it "
            "counts as no answer. One number for every process that makes the "
            "check, including the desktop app."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_HEALTH_PROBE_TIMEOUTS",
        "Health probe timeouts, escalating",
        "desktop",
        "text",
        settings_attr="desktop_health_probe_timeouts",
        default="5,10,15",
        advanced=True,
        description=(
            "Once the desktop app has seen this server answer, how long each "
            "further check may take, in seconds, one per consecutive failure "
            "- the last number repeats. The default 5, 10, 15 gives a server "
            "that is merely busy about thirty seconds to finish what it is "
            "doing before the app decides it is gone. A server the app has "
            "never seen answer, and a port nothing is listening on, are still "
            'checked with the single "Health probe timeout" above, so '
            "starting a server that is not running is exactly as fast as it "
            "was. Leave empty to use that one number for every check."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_BUSY_GRACE_SECONDS",
        "Busy server grace",
        "desktop",
        "number",
        settings_attr="desktop_busy_grace_seconds",
        default="15",
        description=(
            "Two short windows of the desktop app's (7.71.0). After it starts "
            "a server, how long it only watches it: an answer is shown at once "
            "and nothing counts against the new server. When it replaces a "
            "dead server, how long it waits for the port to come free before "
            "starting the new one. A server that is merely busy is never "
            "restarted at all, whatever this says: while its process still "
            "holds the port the dashboard stays on screen under a busy banner. "
            "Set 0 to stop watching new servers before judging them."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_FOREIGN_GRACE_SECONDS",
        "Port conflict grace",
        "desktop",
        "number",
        settings_attr="desktop_foreign_grace_seconds",
        default="45",
        advanced=True,
        description=(
            "How long an unrecognised program may hold the port before the "
            "desktop app reports a conflict instead of assuming the holder is "
            "My Claude Code still starting. Shorter means faster conflict "
            "reporting; longer means fewer false alarms during a slow start."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_STATUS_WALL_SECONDS",
        "Status read timeout",
        "desktop",
        "number",
        settings_attr="desktop_status_wall_seconds",
        default="15",
        advanced=True,
        description=(
            "How long the desktop app waits for one status read before it "
            "paints something anyway. Raise it on a slow machine where "
            "antivirus scanning makes a cold start take longer than this."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_SHELL_AUTO_UPDATE",
        "Update the desktop app automatically",
        "desktop",
        "boolean",
        settings_attr="desktop_shell_auto_update",
        default="true",
        description=(
            "Whether the server brings an out-of-date desktop app up to the "
            "release it pins, once, just after it starts. On means updating "
            "the server updates the app too, with nothing to run by hand; the "
            "new app is used the next time you start it."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_WINDOW_WIDTH",
        "Window width",
        "desktop",
        "number",
        settings_attr="desktop_window_width",
        default="1400",
        description=(
            "Width, in CSS pixels, of the app-mode/embedded dashboard window. "
            "Applies the next time mcc-desktop starts, not to a window "
            "already open."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_WINDOW_HEIGHT",
        "Window height",
        "desktop",
        "number",
        settings_attr="desktop_window_height",
        default="900",
        description=(
            "Height, in CSS pixels, of the app-mode/embedded dashboard "
            "window. Applies the next time mcc-desktop starts, not to a "
            "window already open."
        ),
    ),
    ConfigFieldSpec(
        "ENABLE_TOOL_RESULT_TRIMMING",
        "Trim large tool results",
        "optimizer",
        "boolean",
        settings_attr="enable_tool_result_trimming",
        default="false",
        description=(
            "Master switch for eliding the middle of oversized Read, Grep and "
            "Glob results before they reach the model. Off means the request "
            "goes upstream exactly as Claude Code sent it. This is the only "
            "setting in MCC that changes what the model is allowed to see, so "
            "it beats every per-rule mode below and is off by default. Every "
            "elision carries an inline marker telling the model that content "
            "was removed, by MCC, and how to fetch it -- but a marker is not "
            "the same as the content, and an answer can still be worse for "
            "the gap. Watch a rule in Observe first."
        ),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_READ",
        "Read results",
        "optimizer",
        "select",
        settings_attr="tool_result_trim_read",
        default="off",
        options=_TRIM_MODE_OPTIONS,
        description=_TRIM_MODE_HELP.format(tool="Read"),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_GREP",
        "Grep results",
        "optimizer",
        "select",
        settings_attr="tool_result_trim_grep",
        default="off",
        options=_TRIM_MODE_OPTIONS,
        description=_TRIM_MODE_HELP.format(tool="Grep"),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_GLOB",
        "Glob results",
        "optimizer",
        "select",
        settings_attr="tool_result_trim_glob",
        default="off",
        options=_TRIM_MODE_OPTIONS,
        description=_TRIM_MODE_HELP.format(tool="Glob"),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_THRESHOLD_CHARS",
        "Trim above",
        "optimizer",
        "number",
        settings_attr="tool_result_trim_threshold_chars",
        default="20000",
        description=(
            "A tool result shorter than this is never touched. The default is "
            "the measured 90th percentile of a whole-file Read in a real "
            "repository, so nine reads in ten pass through untouched while the "
            "tenth -- which holds most of the bytes -- is the one considered."
        ),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_KEEP_HEAD_CHARS",
        "Keep from the start",
        "optimizer",
        "number",
        settings_attr="tool_result_trim_keep_head_chars",
        default="4000",
        advanced=True,
        description=(
            "Characters kept before the elision, rounded out to a line "
            "boundary so a path is never cut in half. The head is where the "
            "opening line numbers and the file's shape live."
        ),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_KEEP_TAIL_CHARS",
        "Keep from the end",
        "optimizer",
        "number",
        settings_attr="tool_result_trim_keep_tail_chars",
        default="4000",
        advanced=True,
        description=(
            "Characters kept after the elision, rounded out to a line "
            "boundary. Only the middle is ever removed: the two ends carry the "
            "structure the model needs to act on what is left."
        ),
    ),
    ConfigFieldSpec(
        "TOOL_RESULT_TRIM_PROTECT_RECENT_RESULTS",
        "Never trim the newest",
        "optimizer",
        "number",
        settings_attr="tool_result_trim_protect_recent_results",
        default="2",
        advanced=True,
        description=(
            "How many of the most recent Read/Grep/Glob results are exempt. "
            "The result the model just received is the one it is reasoning "
            "about, and it is also the cheapest to keep whole -- an older "
            "result is re-sent on every later turn, the newest is sent once."
        ),
    ),
    ConfigFieldSpec(
        "DESKTOP_BROWSER_PATH",
        "Browser path",
        "desktop",
        "text",
        settings_attr="desktop_browser_path",
        default="",
        description=(
            "Explicit path to a Chromium-family browser binary (Chrome, "
            "Edge, Brave, or Chromium). When set, it is used instead of the "
            "built-in search, which is otherwise the only way an unusually "
            "installed browser can be found. When set but the file does not "
            "exist, mcc-desktop logs a warning and falls back to the search "
            "instead of failing to open a window. Applies the next time "
            "mcc-desktop starts, not to a window already open."
        ),
    ),
    ConfigFieldSpec(
        "RC_ENABLED",
        "Enable Remote Control (/rc)",
        "remote_control",
        "boolean",
        settings_attr="rc_enabled",
        default="false",
        affects_providers=False,
        description=(
            "Master switch for the /rc mobile PWA, pairing exchange, session "
            "hub, and remote WebSockets. Off by default so existing installs "
            "expose no remote endpoints until explicitly enabled."
        ),
    ),
    ConfigFieldSpec(
        "RC_PERMISSION_MODE",
        "Default permission mode",
        "remote_control",
        "select",
        settings_attr="rc_permission_mode",
        default="ask",
        options=(
            ConfigOptionSpec("ask", "Ask before tool execution"),
            ConfigOptionSpec("auto_edits", "Auto-approve edits, ask on shell/external"),
            ConfigOptionSpec(
                "yolo", "YOLO — bypass all tool approval prompts (high risk)"
            ),
        ),
        affects_providers=False,
        description=(
            "Permission mode ceiling and default for new Remote Control sessions. "
            "ask requires approval on tools; auto_edits approves file edits while "
            "prompting for shell/external tools; yolo skips all tool approval "
            "prompts (high risk — never default, opt in deliberately)."
        ),
    ),
    ConfigFieldSpec(
        "RC_ALLOWED_DIRS",
        "Allowed workspace directories",
        "remote_control",
        "text",
        settings_attr="rc_allowed_dirs",
        default="",
        affects_providers=False,
        description=(
            "Comma- or path-separator-delimited root directories permitted for "
            "new Remote Control sessions and the mobile directory picker. Empty "
            "disables arbitrary path selection (fail-closed) or restricts to the "
            "configured roots with symlink-safe Path.resolve() containment."
        ),
    ),
    ConfigFieldSpec(
        "RC_MAX_SESSIONS",
        "Max concurrent sessions",
        "remote_control",
        "number",
        settings_attr="rc_max_sessions",
        default="12",
        affects_providers=False,
        description=(
            "Maximum number of concurrent active Remote Control sessions "
            "supervised by this server at one time (1 to 64)."
        ),
    ),
    ConfigFieldSpec(
        "RC_TUNNEL_MODE",
        "Remote tunnel mode",
        "remote_control",
        "select",
        settings_attr="rc_tunnel_mode",
        default="off",
        options=(
            ConfigOptionSpec("off", "Off (local / manual reverse proxy)"),
            ConfigOptionSpec("tailscale_serve", "Tailscale Serve (Tailnet HTTPS)"),
            ConfigOptionSpec("tailscale_local", "Tailscale Local Network (Tailnet IP)"),
            ConfigOptionSpec("cloudflare", "Cloudflare Tunnel (cloudflared)"),
        ),
        affects_providers=False,
        description=(
            "Preferred remote access transport for /rc pairing URLs: off, "
            "tailscale_serve (tailnet HTTPS proxy), tailscale_local (direct "
            "Tailnet IP URL), or cloudflare (cloudflared quick or named tunnel)."
        ),
    ),
    ConfigFieldSpec(
        "RC_TAILSCALE_BINARY",
        "Tailscale CLI path",
        "remote_control",
        "text",
        settings_attr="rc_tailscale_binary",
        default="",
        advanced=True,
        affects_providers=False,
        description=(
            "Optional explicit path to the tailscale executable. Leave blank to "
            "auto-detect on PATH and standard OS installation locations."
        ),
    ),
    ConfigFieldSpec(
        "RC_TAILSCALE_HOSTNAME",
        "Tailscale hostname override",
        "remote_control",
        "text",
        settings_attr="rc_tailscale_hostname",
        default="",
        advanced=True,
        affects_providers=False,
        description=(
            "Optional override for the Tailnet DNS name or IP shown in Remote "
            "Control pairing URLs. Leave blank to auto-detect from tailscale status."
        ),
    ),
    ConfigFieldSpec(
        "RC_CLOUDFLARE_BINARY",
        "Cloudflared CLI path",
        "remote_control",
        "text",
        settings_attr="rc_cloudflare_binary",
        default="",
        advanced=True,
        affects_providers=False,
        description=(
            "Optional explicit path to the cloudflared executable. Leave blank "
            "to auto-detect on PATH when using Cloudflare Tunnel mode."
        ),
    ),
    ConfigFieldSpec(
        "RC_CLOUDFLARE_TUNNEL_TOKEN",
        "Cloudflare Named Tunnel token",
        "remote_control",
        "secret",
        settings_attr="rc_cloudflare_tunnel_token",
        default="",
        secret=True,
        advanced=True,
        affects_providers=False,
        description=(
            "Optional Cloudflare Zero Trust Named Tunnel token. Leave blank in "
            "cloudflare mode to start an ephemeral quick trycloudflare.com tunnel."
        ),
    ),
    ConfigFieldSpec(
        "RC_CLOUDFLARE_PUBLIC_HOSTNAME",
        "Cloudflare public hostname",
        "remote_control",
        "text",
        settings_attr="rc_cloudflare_public_hostname",
        default="",
        advanced=True,
        affects_providers=False,
        description=(
            "Public HTTPS URL or hostname mapped to your Cloudflare Named "
            "Tunnel (for example https://rc.example.com) for QR pairing links."
        ),
    ),
    ConfigFieldSpec(
        "RC_SESSION_SECRET",
        "Device cookie signing secret",
        "remote_control",
        "secret",
        settings_attr="rc_session_secret",
        default="",
        secret=True,
        advanced=True,
        affects_providers=False,
        description=(
            "HMAC-SHA256 signing key for Remote Control HttpOnly device cookies. "
            "Leave blank to auto-generate and persist a key under ~/.mcc."
        ),
    ),
    ConfigFieldSpec(
        "RC_MESSAGING_ALERTS",
        "Remote Control Telegram / Discord alerts",
        "remote_control",
        "boolean",
        settings_attr="rc_messaging_alerts",
        default="false",
        affects_providers=False,
        description=(
            "Opt-in bridge to forward Remote Control approval prompts, turn "
            "completions, and session errors to your configured Telegram or "
            "Discord chat via MCC's active messaging bot."
        ),
    ),
)


def _with_range(field: ConfigFieldSpec) -> ConfigFieldSpec:
    """Attach the usable range to a numeric field.

    The bounds the form enforces are the same object the server clamps to;
    two hand-maintained copies would eventually disagree. The human form of
    the range is published separately (``range_hint``) rather than glued to
    the end of the description: measured on the Limits page, a field's help
    ran to 80 words before the bound appeared.
    """
    limit = range_for(field.settings_attr)
    if limit is None:
        return field
    return replace(
        field,
        minimum=limit.minimum,
        maximum=limit.maximum,
        range_hint=describe_range(limit),
    )


FIELDS: tuple[ConfigFieldSpec, ...] = tuple(
    _with_range(field)
    for field in (
        *(ConfigFieldSpec(**spec) for spec in provider_field_specs()),
        *_NON_PROVIDER_FIELDS,
        *(ConfigFieldSpec(**spec) for spec in websearch_field_specs()),
    )
)
FIELD_BY_KEY = {field.key: field for field in FIELDS}


def update_affects_providers(updates: Iterable[str]) -> bool:
    """Whether an admin update can change a provider client or its catalogue.

    Read off the manifest, never a key list written here: each field declares
    ``affects_providers`` beside its own label and help text, so a key added
    later is classified where it is defined. A key the manifest does not own
    answers ``True`` -- the expensive answer is the safe one.

    The fields that answer ``False`` are the ones read off ``Settings`` where
    they are used rather than baked into a provider client. A pause is read at
    plan time and never reaches ``create_provider``; the two model-visibility
    lists are read by the ``/v1/models`` response and the catalogue documents
    when those are built. For either, rebuilding every provider and re-querying
    every ``/models`` cannot change what the write does; it only made the click
    cost a network sweep.
    """

    keys = tuple(updates)
    if not keys:
        return False
    return any(
        FIELD_BY_KEY[key].affects_providers if key in FIELD_BY_KEY else True
        for key in keys
    )


def field_input_key(field: ConfigFieldSpec) -> str | None:
    """Return the Settings input key used for a manifest field."""

    if field.settings_attr is None:
        return None
    model_field = Settings.model_fields[field.settings_attr]
    alias = model_field.validation_alias
    if alias is None:
        return field.settings_attr
    return str(alias)


def env_keys() -> frozenset[str]:
    """Return env keys owned by the admin manifest."""

    return frozenset(field.key for field in FIELDS)


def fields_with_attrs() -> Iterable[ConfigFieldSpec]:
    """Yield fields that validate through Settings."""

    return (field for field in FIELDS if field.settings_attr is not None)
