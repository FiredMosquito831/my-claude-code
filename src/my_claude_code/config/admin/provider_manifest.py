"""Catalog-derived Admin provider fields."""

from typing import Any

from my_claude_code.config.admin.spec import ConfigOptionSpec
from my_claude_code.config.constants import (
    ANTIGRAVITY_CLIENT_IDENTITY_DEFAULT,
    ANTIGRAVITY_CLIENT_PROFILE_DEFAULT,
    COMMANDCODE_SESSION_IDENTITY_DEFAULT,
    MARKETPLACE_PUBLIC_MARKET_DEFAULT,
    MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT,
    MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT,
    MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
    MISTRAL_VIBE_REGION_DEFAULT,
    OPENCODE_CLIENT_AI_SDK_VERSION_DEFAULT,
    OPENCODE_CLIENT_IDENTITY_DEFAULT,
    OPENCODE_CLIENT_RUNTIME_DEFAULT,
    OPENCODE_CLIENT_VERSION_DEFAULT,
    OPENCODE_FREE_TIER_CREDENTIAL_DEFAULT,
    OPENCODE_FREE_TIER_MODELS_DEFAULT,
)
from my_claude_code.config.provider_catalog import (
    AZURE_OPENAI_BASE_URL_EXAMPLE,
    INFERHUB_MARKET_DEFAULT_BASE,
    MISTRAL_DEFAULT_BASE,
    MISTRAL_EU_BASE,
    MISTRAL_US_BASE,
    PROVIDER_CATALOG,
)
from my_claude_code.config.settings import Settings

_PROVIDER_FIELD_OVERRIDES: dict[str, dict[str, Any]] = {
    "NVIDIA_NIM_API_KEY": {
        "label": "NVIDIA NIM API Key",
        "description": (
            "Used by NVIDIA NIM chat and optional NIM voice transcription. "
            "Add as many keys as you like below; requests spread across them."
        ),
    },
    "MISTRAL_API_KEY": {
        "label": "Mistral Studio API Key",
        "description": (
            "Mistral Studio (api.mistral.ai) — the general developer API, "
            "billed against the plan's API allowance. A Vibe plan key is a "
            "different credential for a different pool: use "
            "``MISTRAL_VIBE_KEY`` on the Mistral Vibe card. Rate limits still "
            "apply on top of any allowance (per-model requests/second and "
            "tokens/minute, plus monthly limits; the dashboard's API → Limits "
            "page is authoritative). Pay-as-you-go is off by default: with it "
            "off, usage may stop at the plan limit, and some partner-purchased "
            "Pro plans cannot enable it at all."
        ),
    },
    "MISTRAL_BASE_URL": {
        "label": "Mistral Studio Base URL",
        "description": (
            f"Endpoint MCC sends Mistral Studio requests to. Leave empty for "
            f"the global default ({MISTRAL_DEFAULT_BASE}). Official regional "
            f"endpoints are {MISTRAL_EU_BASE} (EU) and {MISTRAL_US_BASE} (US). "
            "Mistral charges a 1.1x regional pricing multiplier on the EU and "
            "US endpoints upstream, while MCC cost estimates use models.dev "
            "global Studio rates without applying a regional multiplier. "
            "Applies on Save (preserves MISTRAL_PROXY and Studio/Vibe key "
            "isolation)."
        ),
    },
    "MISTRAL_VIBE_KEY": {
        "label": "Mistral Vibe Key",
        "description": (
            "Mistral Vibe plan key (Vibe Code → Extensions → Advanced) — a "
            "subscription credential that draws on the plan's coding budget "
            "rather than the Studio API allowance. Same host as Mistral "
            "Studio, separate pool: MCC never substitutes one key for the "
            "other. Which models and operations the plan covers is decided by "
            "Mistral, not published; a refusal means this key's entitlement "
            "does not cover that request. The Vibe web environment's session "
            "limits (24 h, 100/day) are not API limits."
        ),
    },
    "MISTRAL_VIBE_BASE_URL": {
        "label": "Mistral Vibe Base URL",
        "description": (
            f"Endpoint MCC sends Mistral Vibe requests to. Leave empty for "
            f"the global default ({MISTRAL_DEFAULT_BASE}). Official regional "
            f"endpoints are {MISTRAL_EU_BASE} (EU) and {MISTRAL_US_BASE} (US). "
            "Mistral charges a 1.1x regional pricing multiplier on the EU and "
            "US endpoints upstream, while MCC cost estimates use the "
            "cross-provider vote without applying a regional multiplier. "
            "Applies on Save (preserves MISTRAL_VIBE_PROXY and Studio/Vibe "
            "key isolation)."
        ),
    },
    "CODESTRAL_API_KEY": {
        "label": "Codestral API Key",
        "description": (
            "Mistral Codestral endpoint (codestral.mistral.ai); distinct from Mistral "
            "La Plateforme ``MISTRAL_API_KEY``. See Mistral docs for coding/FIM domains."
        ),
    },
    "OPENCODE_API_KEY": {
        "label": "OpenCode API Key",
        "description": (
            "OpenCode Zen curated gateway (opencode.ai/inference/v1) and OpenCode Go "
            "subscription gateway (opencode.ai/inference/go/v1); single key from "
            "opencode.ai/auth. Go resolves each model's endpoint from its own "
            "registry, and since 7.114.0 a model that answers on more than one "
            "endpoint is tried on the one your client's format prefers; since "
            "7.115.0 a model whose endpoint the vendor does not publish is "
            "probed once and remembered."
        ),
    },
    "AI_GATEWAY_API_KEY": {
        "label": "Vercel AI Gateway API Key",
        "description": (
            "Vercel AI Gateway API key for the OpenAI-compatible endpoint at "
            "ai-gateway.vercel.sh/v1."
        ),
    },
    "HUGGINGFACE_API_KEY": {
        "label": "Hugging Face API Key",
        "description": (
            "Hugging Face token with Inference Providers permission; also used "
            "for local Whisper model downloads when voice notes need gated models."
        ),
    },
    "COHERE_API_KEY": {
        "label": "Cohere API Key",
        "description": "Cohere API key for the OpenAI-compatible Compatibility API.",
    },
    "GITHUB_MODELS_TOKEN": {
        "label": "GitHub Models Token",
        "description": (
            "GitHub token with Models access for the OpenAI-compatible inference API "
            "at models.github.ai."
        ),
    },
    "ZAI_API_KEY": {
        "label": "Z.ai API Key",
        "description": "Z.ai Coding Plan API key.",
    },
    "ALIBABA_CODING_API_KEY": {
        "label": "Alibaba Coding Plan Key (International)",
        "description": (
            "Qwen Coding Plan subscription, Singapore region. The key starts with "
            "`sk-sp-` and comes from the Coding Plan page of "
            "[Model Studio](https://bailian.console.alibabacloud.com/) — a "
            "pay-per-token key will not work here. Pairing the plan with the wrong "
            "endpoint bills pay-as-you-go instead of drawing on the subscription, "
            "so keep this key on this provider. Alibaba restricts the plan to "
            "interactive coding tools."
        ),
    },
    "ALIBABA_CODING_CN_API_KEY": {
        "label": "Alibaba Coding Plan Key (China)",
        "description": (
            "Qwen Coding Plan subscription, Beijing region. Same `sk-sp-` key format "
            "as the international plan but issued separately at "
            "[Model Studio](https://bailian.console.aliyun.com/); the two regions do "
            "not share credentials."
        ),
    },
    "ALIBABA_API_KEY": {
        "label": "Alibaba Token Plan Key (International)",
        "description": (
            "Pay-per-token Model Studio (Bailian) key for the Singapore region, from "
            "[bailian.console.alibabacloud.com](https://bailian.console.alibabacloud.com/). "
            "**Billed per token.** If you hold a Coding Plan subscription, use the "
            "Coding Plan provider instead — a subscription is not consumed through "
            "this endpoint, and requests here bill pay-as-you-go without warning. "
            "Set the Base URL below for another region (e.g. "
            "`dashscope-us.aliyuncs.com`) or a workspace-scoped endpoint."
        ),
    },
    "ALIBABA_CN_API_KEY": {
        "label": "Alibaba Token Plan Key (China)",
        "description": (
            "Pay-per-token Model Studio (Bailian) key for the Beijing region, from "
            "[bailian.console.aliyun.com](https://bailian.console.aliyun.com/). "
            "**Billed per token**, and the two regions are separate accounts — an "
            "international key does not work here. If you hold a Coding Plan "
            "subscription, use the Coding Plan provider instead; requests here bill "
            "pay-as-you-go rather than drawing on the plan."
        ),
    },
    "FIREWORKS_API_KEY": {
        "label": "Fireworks API Key",
        "description": "Fireworks AI inference API key.",
    },
    "NOVITA_API_KEY": {
        "label": "Novita AI API Key",
        "description": (
            "Novita AI OpenAI-compatible API key (create at "
            "[novita.ai/settings](https://novita.ai/settings))."
        ),
    },
    "NOUS_API_KEY": {
        "label": "Nous Portal API Key",
        "description": (
            "Nous Research inference API key (`sk-nous-...`), OpenAI-compatible gateway "
            "with 350+ models (create at [portal.nousresearch.com](https://portal.nousresearch.com/))."
        ),
    },
    "KILO_API_KEY": {
        "label": "Kilo AI Gateway API Key",
        "description": (
            "Kilo AI Gateway API key for the OpenAI-compatible endpoint at "
            "api.kilo.ai/api/gateway (create at [app.kilo.ai](https://app.kilo.ai/))."
        ),
    },
    "ANTHROPIC_API_KEY": {
        "label": "Anthropic API Key",
        "description": (
            "Claude Console API key (`sk-ant-...`) for Anthropic's own Messages API, "
            "billed per token. This is the authentication method Anthropic documents "
            "for software that calls Claude on your behalf "
            "(create at [platform.claude.com](https://platform.claude.com/settings/keys)). "
            "Not the same as `ANTHROPIC_AUTH_TOKEN`, which is the token Claude Code "
            "presents to MCC."
        ),
    },
    "ANTHROPIC_OAUTH_ACCESS_TOKEN": {
        "label": "Claude subscription OAuth token (Caution)",
        "description": (
            "**Anthropic does not permit this.** Their terms state Claude Free/Pro/Max "
            "OAuth credentials are for Claude Code and Claude.ai only and may not be "
            "routed through a third-party product, and that they may enforce without "
            "notice — the risk is to your Claude account. Read "
            "docs/ANTHROPIC-SUBSCRIPTION.md first. Normally left empty: MCC discovers "
            "the credential from `mcc-anthropic-oauth-login` or from Claude Code's own "
            "`~/.claude/.credentials.json`. A pasted token cannot be refreshed. The "
            "supported alternative is the Anthropic API Key field above."
        ),
    },
    "COMMANDCODE_API_KEY": {
        "label": "Command Code API Key",
        "description": (
            "Command Code Provider-plan API key. MCC routes Claude models through "
            "native Anthropic Messages and other models through OpenAI Chat Completions. "
            "Create a key in [Command Code Studio](https://commandcode.ai/studio)."
        ),
    },
    "CLINE_API_KEY": {
        "label": "Cline API Key",
        "description": (
            "Cline API key for the OpenAI-compatible gateway at api.cline.bot "
            "(create at [app.cline.bot](https://app.cline.bot/) under Settings > API Keys)."
        ),
    },
    "KIMI_CODING_API_KEY": {
        "label": "Kimi Coding API Key",
        "description": (
            "Kimi For Coding subscription API key. "
            "Used for the OpenAI-compatible Chat Completions API at api.kimi.com/coding."
        ),
    },
    "CHATGPT_OAUTH_ACCESS_TOKEN": {
        "label": "ChatGPT OAuth Credential",
        "description": (
            "Experimental/unsanctioned: managed by the login/import buttons. "
            "MCC stores renewable credentials privately under ~/.mcc/auth. "
            "A raw access token may still be entered as an advanced override, "
            "but it cannot be refreshed. "
            "Use at your own risk; this flow is not an official OpenAI API product."
        ),
    },
    "CHATGPT_OAUTH_BASE_URL": {
        "label": "ChatGPT OAuth Base URL",
        "description": (
            "Experimental/unsanctioned: ChatGPT/Codex backend root. Defaults to "
            "https://chatgpt.com/backend-api. Only change this if you need to "
            "route through a proxy or mirror."
        ),
    },
    "CHATGPT_OAUTH_PROXY": {
        "label": "ChatGPT OAuth Proxy",
        "description": (
            "Experimental/unsanctioned: optional HTTP proxy for ChatGPT/Codex requests."
        ),
    },
    "OPENAI_PROXY": {
        "label": "OpenAI / ChatGPT Proxy",
        "description": (
            "Optional proxy used for OpenAI sign-in and ChatGPT Codex requests."
        ),
    },
    "MINIMAX_API_KEY": {
        "label": "MiniMax API Key",
        "description": (
            "MiniMax API key for the OpenAI-compatible Chat Completions API at "
            "my_claude_code.api.minimax.io/v1."
        ),
    },
    "CLOUDFLARE_API_TOKEN": {
        "label": "Cloudflare API Token",
        "description": (
            "Cloudflare API token for account-scoped AI REST requests. "
            "Use with CLOUDFLARE_ACCOUNT_ID."
        ),
    },
    "GEMINI_API_KEY": {
        "label": "Gemini API Key",
        "description": (
            "Google AI Studio Gemini API key (Google AI Studio / Gemini API "
            "[OpenAI-compatible](https://ai.google.dev/gemini-api/docs/openai)); "
            "free tier has per-model rate limits and data may be used for improvement "
            "outside the UK/CH/EEA/EU."
        ),
    },
    "GROQ_API_KEY": {
        "label": "Groq API Key",
        "description": (
            "GroqCloud OpenAI-compatible API key ([console.groq.com/keys]("
            "https://console.groq.com/keys)); see Groq "
            "[OpenAI compatibility docs](https://console.groq.com/docs/openai)."
        ),
    },
    "SAMBANOVA_API_KEY": {
        "label": "SambaNova API Key",
        "description": (
            "SambaNova Cloud OpenAI-compatible API key (create at "
            "[cloud.sambanova.ai/apis](https://cloud.sambanova.ai/apis))."
        ),
    },
    "CEREBRAS_API_KEY": {
        "label": "Cerebras API Key",
        "description": (
            "Cerebras Inference API key (create in [Cloud Console](https://cloud.cerebras.ai)); "
            "see [Quickstart](https://inference-docs.cerebras.ai/quickstart) and "
            "[OpenAI compatibility](https://inference-docs.cerebras.ai/resources/openai)."
        ),
    },
    "OLLAMA_API_KEY": {
        "description": (
            "Ollama API key for direct OpenAI-compatible Cloud access at ollama.com/v1."
        ),
    },
    "AZURE_OPENAI_API_KEY": {
        "label": "Azure OpenAI Key",
        "description": (
            "Key for your Azure OpenAI resource, from the resource's Keys and "
            "Endpoint page in the [Azure portal](https://portal.azure.com/). "
            "Set the Base URL below as well — it names your own resource, so "
            "there is no default that could work. The model you request is "
            "your **deployment name**, not the underlying model name."
        ),
    },
    "AZURE_OPENAI_BASE_URL": {
        "label": "Azure OpenAI Base URL",
        "description": (
            "Required. Your resource endpoint with the v1 path appended, e.g. "
            f"`{AZURE_OPENAI_BASE_URL_EXAMPLE}`. Use this `/openai/v1/` form "
            "rather than the older `/openai/deployments/...?api-version=` one: "
            "it speaks plain OpenAI Chat Completions, which is the dialect MCC "
            "sends."
        ),
    },
    "AWS_BEARER_TOKEN_BEDROCK": {
        "label": "Amazon Bedrock API Key",
        "description": (
            "Amazon Bedrock bearer API key for the region-specific Mantle "
            "OpenAI-compatible endpoint."
        ),
    },
    "BEDROCK_BASE_URL": {
        "description": (
            "Amazon Bedrock Mantle OpenAI base URL for the same region as the "
            "API key and selected models."
        ),
    },
    "TOKENROUTER_API_KEY": {
        "label": "TokenRouter API Key",
        "description": (
            "TokenRouter OpenAI-compatible gateway API key for api.tokenrouter.com/v1."
        ),
    },
    "TOKENROUTER_BASE_URL": {
        "description": (
            "TokenRouter OpenAI-compatible Chat Completions base URL. "
            "Defaults to https://api.tokenrouter.com/v1."
        ),
    },
    "NARAROUTE_API_KEY": {
        "label": "NaraRoute API Key",
        "description": (
            "NaraRoute OpenAI-compatible gateway API key for router.bynara.id/v1. "
            "Keys begin with sk-nry-; create one at router.bynara.id/keys."
        ),
    },
    "NARAROUTE_BASE_URL": {
        "description": (
            "NaraRoute OpenAI-compatible Chat Completions base URL. "
            "Defaults to https://router.bynara.id/v1."
        ),
    },
    "HYPERCHARM_API_KEY": {
        "label": "HyperCharm API Key",
        "description": (
            "HyperCharm OpenAI-compatible gateway API key for "
            "hyper.charm.land/v1. Create one at https://hyper.charm.land."
        ),
    },
    "HYPERCHARM_BASE_URL": {
        "description": (
            "HyperCharm OpenAI-compatible Chat Completions base URL. "
            "Defaults to https://hyper.charm.land/v1."
        ),
    },
    "BAI_API_KEY": {
        "label": "B.AI API Key",
        "description": (
            "B.AI OpenAI-compatible gateway API key for api.b.ai/v1. Create one "
            "on the API Key Management page at https://chat.b.ai/key."
        ),
    },
    "BAI_BASE_URL": {
        "description": (
            "B.AI OpenAI-compatible Chat Completions base URL. "
            "Defaults to https://api.b.ai/v1."
        ),
    },
    "INFERHUB_API_KEY": {
        "label": "InferHub API Key",
        "description": (
            "InferHub marketplace key (sk-airo-...), for api.inferhub.dev on all "
            "three doors. Without a price ceiling InferHub picks a seller "
            "regardless of price -- up to the highest live ask, half the "
            "official price -- so set a Marketplace profile on the Models page "
            "(provider row, or per model) before relying on it. Not verified "
            "on a real account."
        ),
    },
    "INFERHUB_BASE_URL": {
        "description": (
            "InferHub inference base URL for Chat Completions, Anthropic "
            "Messages and Responses. Defaults to https://api.inferhub.dev/v1."
        ),
    },
    "QWENCLOUD_API_KEY": {
        "label": "QwenCloud Token Plan API Key",
        "description": (
            "Dedicated QwenCloud Token Plan key (sk-sp-...). Token Plan, Coding "
            "Plan, and pay-as-you-go keys use separate endpoints and cannot be "
            "mixed."
        ),
    },
    "QWENCLOUD_CODING_API_KEY": {
        "label": "QwenCloud Coding Plan API Key",
        "description": (
            "Dedicated QwenCloud Coding Plan key (sk-sp-...) for personal, "
            "interactive coding-agent use. Token Plan, Coding Plan, and "
            "pay-as-you-go keys use separate endpoints and cannot be mixed."
        ),
    },
    "AGNES_API_KEY": {
        "label": "Agnes AI API Key",
        "description": (
            "Agnes AI OpenAI-compatible API key for apihub.agnes-ai.com/v1."
        ),
    },
    "AGNES_BASE_URL": {
        "description": (
            "Agnes AI OpenAI-compatible Chat Completions base URL. "
            "Defaults to https://apihub.agnes-ai.com/v1."
        ),
    },
    "XAI_API_KEY": {
        "label": "xAI API Key",
        "description": (
            "xAI OpenAI-compatible API key for Grok chat and image-understanding "
            "models."
        ),
    },
    "TOGETHER_API_KEY": {
        "label": "Together AI API Key",
        "description": (
            "Together AI OpenAI-compatible API key for serverless and dedicated "
            "chat models."
        ),
    },
    "DEEPINFRA_API_KEY": {
        "label": "DeepInfra API Key",
        "description": (
            "DeepInfra API key for OpenAI-compatible chat and reasoning models."
        ),
    },
    "SILICONFLOW_API_KEY": {
        "label": "SiliconFlow API Key",
        "description": (
            "SiliconFlow API key for OpenAI-compatible chat, reasoning, and "
            "vision models."
        ),
    },
    "NEBIUS_API_KEY": {
        "label": "Nebius Token Factory API Key",
        "description": (
            "Nebius Token Factory API key for OpenAI-compatible chat, reasoning, "
            "and tool-capable models."
        ),
    },
    "CHUTES_API_KEY": {
        "label": "Chutes API Key",
        "description": (
            "Chutes API key for OpenAI-compatible chat, reasoning, and "
            "tool-capable models."
        ),
    },
    "FEATHERLESS_API_KEY": {
        "label": "Featherless AI API Key",
        "description": (
            "Featherless AI API key for plan-available OpenAI-compatible chat, "
            "reasoning, and tool-capable models."
        ),
    },
    "WANDB_API_KEY": {
        "label": "W&B Inference API Key",
        "description": (
            "W&B API key for Serverless Inference at api.inference.wandb.ai/v1. "
            "Create one in [W&B User Settings](https://wandb.ai/settings)."
        ),
    },
    "ZENMUX_API_KEY": {
        "label": "ZenMux API Key",
        "description": (
            "ZenMux OpenAI-compatible gateway API key for zenmux.ai/api/v1. "
            "Create one at zenmux.ai/platform/pay-as-you-go."
        ),
    },
}


def provider_field_specs() -> tuple[dict[str, Any], ...]:
    """Return provider fields generated from the provider catalog."""

    return (
        *_credential_field_specs(),
        *_rotation_field_specs(),
        *_commandcode_session_identity_field_specs(),
        *_mistral_cache_affinity_field_specs(),
        *_mistral_vibe_identity_field_specs(),
        *_opencode_identity_field_specs(),
        *_chatgpt_oauth_login_field_specs(),
        *_chatgpt_oauth_account_field_specs(),
        *_anthropic_oauth_login_field_specs(),
        *_antigravity_oauth_field_specs(),
        *_cloudflare_account_field_specs(),
        *_vertex_field_specs(),
        *_inferhub_market_field_specs(),
        *_base_url_field_specs(),
        *_proxy_field_specs(),
    )


def _commandcode_session_identity_field_specs() -> tuple[dict[str, Any], ...]:
    """Session-identity header toggle on the Command Code card (8.88.0)."""
    return (
        {
            "key": "COMMANDCODE_SESSION_IDENTITY",
            "label": "Session Identity Header (Command Code)",
            "section_id": "providers",
            "provider": "commandcode",
            "field_type": "boolean",
            "default": "true" if COMMANDCODE_SESSION_IDENTITY_DEFAULT else "false",
            "settings_attr": "commandcode_session_identity",
            "description": (
                "On (default) sends a stable per-conversation session id in "
                "the CommandCode-Session-Id header on Command Code's Chat "
                "Completions, Responses and Messages doors -- the opaque "
                "mcc-aff-... digest of the conversation (or a valid "
                "CommandCode-Session-Id the client already sent) -- which "
                "Command Code's Provider API requires from 2026-12-23 00:00 "
                "UTC (400 session_id_required without one). Off sends no "
                "such header, exactly as v8.87.3 did. Applies on the next "
                "request without a restart."
            ),
        },
    )


def _mistral_cache_affinity_field_specs() -> tuple[dict[str, Any], ...]:
    """Prompt cache affinity toggle for built-in Mistral Studio and Vibe."""
    return (
        {
            "key": "MISTRAL_PROMPT_CACHE_AFFINITY",
            "label": "Prompt Cache Affinity (Mistral Studio & Vibe)",
            "section_id": "providers",
            "provider": "mistral",
            "field_type": "boolean",
            "default": "true" if MISTRAL_PROMPT_CACHE_AFFINITY_DEFAULT else "false",
            "settings_attr": "mistral_prompt_cache_affinity",
            "description": (
                "Applies to built-in Mistral Studio (mistral) and Mistral Vibe "
                "(mistral_vibe) on Mistral API hosts (api.mistral.ai / "
                "api.eu.mistral.ai / api.us.mistral.ai) (leaving "
                "mistral_codestral OFF), sending an opaque restart-stable "
                "root-session digest in prompt_cache_key and x-affinity to "
                "improve cache pod routing for multi-turn chats and Claude Code "
                "subagents. Applies on the next request without restarting."
            ),
        },
    )


def _mistral_vibe_identity_field_specs() -> tuple[dict[str, Any], ...]:
    """The opt-in Vibe client claim, on the Mistral Vibe card only.

    On the Vibe card because the claim belongs to that credential: the Studio
    card's bytes are untouched by it (IV.24), and a control shared by both
    cards would suggest otherwise. Every description here names what is sent
    and says plainly that the routing rule is Mistral's own and unpublished --
    the one thing no offline proof can settle.
    """
    return (
        {
            "key": "MISTRAL_VIBE_CLIENT_IDENTITY",
            "label": "Vibe Client Identity",
            "section_id": "providers",
            "provider": "mistral_vibe",
            "settings_attr": "mistral_vibe_client_identity",
            "field_type": "select",
            "default": MISTRAL_VIBE_CLIENT_IDENTITY_DEFAULT,
            "options": (
                ConfigOptionSpec("off", "Send nothing extra (default)"),
                ConfigOptionSpec("vibe", "Identify as the Vibe CLI"),
                ConfigOptionSpec("mcc", "Identify truthfully as My Claude Code"),
            ),
            "description": (
                "What Mistral Vibe chat requests carry about the calling client. "
                "off -- the default -- adds nothing at all: the request is exactly "
                "the one earlier releases sent. vibe sends the Vibe CLI's "
                "user-agent (mistral-client-python/Mistral-Vibe/<release>), an "
                "x-affinity header carrying a conversation-stable session id, and "
                "a body metadata block whose call_source is vibe_code, which is "
                "what the Vibe CLI sends on every completion. mcc sends "
                "my-claude-code and this release instead, with call_source mcc: "
                "the same request shape, no false claim about which program is "
                "running. Whether Mistral routes or bills on any of it is "
                "Mistral's unpublished rule -- MCC follows the observed wire and "
                "assumes nothing. Applies on the next request without restarting."
            ),
        },
        {
            "key": "MISTRAL_VIBE_CLIENT_VERSION",
            "label": "Vibe Client Version",
            "section_id": "providers",
            "provider": "mistral_vibe",
            "settings_attr": "mistral_vibe_client_version",
            "default": "",
            "advanced": True,
            "description": (
                "Which Vibe release the claim names, in the user-agent and in "
                "every version field of the metadata block. Empty -- the default "
                "-- reads the latest published mistral-vibe release from PyPI at "
                "most once every 24 hours and falls back to the release this "
                "version of MCC was written against (3.2.1). Nothing is fetched "
                "unless Vibe Client Identity is vibe: off claims no release and "
                "mcc claims this build's own."
            ),
        },
        {
            "key": "MISTRAL_VIBE_METADATA_POLICY",
            "label": "Client Metadata Policy",
            "section_id": "providers",
            "provider": "mistral_vibe",
            "settings_attr": "mistral_vibe_metadata_policy",
            "field_type": "select",
            "default": MISTRAL_VIBE_METADATA_POLICY_DEFAULT,
            "options": (
                ConfigOptionSpec("merge", "Merge with the claim winning (default)"),
                ConfigOptionSpec("block", "Drop the client's metadata"),
                ConfigOptionSpec("replace", "Let the client's metadata win"),
            ),
            "description": (
                "What happens to a metadata object your own client sends in the "
                "request body while Vibe Client Identity is on. merge -- the "
                "default -- keeps the client's keys and lets the claim's keys win "
                "a conflict, so a client cannot erase call_source and drop the "
                "request back onto the raw API allowance mid-conversation. block "
                "sends only the claim. replace sends the client's object alone "
                "when it sent one. Ignored while the identity is off."
            ),
        },
        {
            "key": "MISTRAL_VIBE_REGION",
            "label": "Mistral Vibe Region",
            "section_id": "providers",
            "provider": "mistral_vibe",
            "settings_attr": "mistral_vibe_region",
            "field_type": "select",
            "default": MISTRAL_VIBE_REGION_DEFAULT,
            "options": (
                ConfigOptionSpec("auto", "Follow the default host (default)"),
                ConfigOptionSpec("global", f"Global ({MISTRAL_DEFAULT_BASE})"),
                ConfigOptionSpec("eu", f"EU ({MISTRAL_EU_BASE})"),
                ConfigOptionSpec("us", f"US ({MISTRAL_US_BASE})"),
            ),
            "description": (
                "Which Mistral host Vibe requests go to when the Base URL above "
                "is empty. auto -- the default -- and global are the global host "
                f"({MISTRAL_DEFAULT_BASE}). EU and US are Mistral's official "
                f"regional endpoints ({MISTRAL_EU_BASE}, {MISTRAL_US_BASE}); "
                "upstream bills those at 1.1x and MCC's cost estimates do not "
                "apply the multiplier. A Base URL you type always wins over this. "
                "The region changes where the request goes and nothing about the "
                "identity: the same headers and metadata are sent to every host."
            ),
        },
    )


def _opencode_identity_field_specs() -> tuple[dict[str, Any], ...]:
    """Which client MCC presents itself as to the two OpenCode hosts.

    On the OpenCode Zen card because that is where the shared credential
    and the rotation policy already live, and because the setting covers
    both hosts -- one key, one identity, one place to change it.
    """
    return (
        {
            "key": "OPENCODE_CLIENT_IDENTITY",
            "label": "OpenCode Client Identity",
            "section_id": "providers",
            "provider": "opencode",
            "settings_attr": "opencode_client_identity",
            "field_type": "select",
            "default": OPENCODE_CLIENT_IDENTITY_DEFAULT,
            "options": (
                ConfigOptionSpec(
                    "opencode", "Identify as the OpenCode client (default)"
                ),
                ConfigOptionSpec("mcc", "Identify as My Claude Code"),
            ),
            "description": (
                "What MCC puts in the identity headers OpenCode Zen and Go read off every request. "
                "Both are sent either way -- without the conversation header the Zen free tier answers "
                "400 MissingSessionID, which is what every release before 6.69.0 got. This chooses the "
                "claim: opencode sends the official client's user-agent and client id, mcc sends "
                "my-claude-code and this version instead. A deliberately invalid client id was answered "
                "200 on 2026-09-10, so the truthful value is not known to cost anything."
            ),
        },
        {
            "key": "OPENCODE_CLIENT_VERSION",
            "label": "OpenCode Client Version",
            "section_id": "providers",
            "provider": "opencode",
            "settings_attr": "opencode_client_version",
            "default": OPENCODE_CLIENT_VERSION_DEFAULT,
            "advanced": True,
            "description": (
                "Which OpenCode release the user-agent names. Empty -- the default -- reads it from the "
                "opencode-ai package installed on this machine, and falls back to the release this "
                "version of MCC was built against. Only used when OpenCode Client Identity is opencode."
            ),
        },
        {
            "key": "OPENCODE_CLIENT_AI_SDK_VERSION",
            "label": "OpenCode ai-sdk Version",
            "section_id": "providers",
            "provider": "opencode",
            "settings_attr": "opencode_client_ai_sdk_version",
            "default": OPENCODE_CLIENT_AI_SDK_VERSION_DEFAULT,
            "advanced": True,
            "description": (
                "The middle segment of the user-agent the real OpenCode client sends: "
                "opencode/<release> ai-sdk/provider-utils/<this> runtime/<below>. Its own "
                "transport appends it, so it cannot be read off the installed package. "
                "Empty -- the default -- sends the version captured from the client this "
                "release was built against. Only used when OpenCode Client Identity is opencode."
            ),
        },
        {
            "key": "OPENCODE_CLIENT_RUNTIME",
            "label": "OpenCode Runtime Segment",
            "section_id": "providers",
            "provider": "opencode",
            "settings_attr": "opencode_client_runtime",
            "default": OPENCODE_CLIENT_RUNTIME_DEFAULT,
            "advanced": True,
            "description": (
                "The last user-agent segment, written as <runtime>/<version> and sent as "
                "runtime/<that> -- bun/1.3.14 on the client captured for this release. "
                "Empty sends the captured value. Only used when OpenCode Client Identity "
                "is opencode."
            ),
        },
        {
            "key": "OPENCODE_FREE_TIER_MODELS",
            "label": "OpenCode free-tier models (comma-separated)",
            "section_id": "providers",
            "provider": "opencode",
            "settings_attr": "opencode_free_tier_models",
            "default": OPENCODE_FREE_TIER_MODELS_DEFAULT,
            "description": (
                "Comma-separated Zen and Go model ids that are on the free tier without "
                "saying so in their name. Since 2026-09-18 that tier answers 403 to any "
                "request whose tool names are not its own client's, so MCC translates "
                "Bash/Read/Edit/Glob/Grep to bash/read/edit/glob/grep on these models and "
                "translates the answer back -- and on nothing else, so every paid model "
                "keeps the request it has always been sent. Models whose id already ends "
                "in -free or :free, and models the catalogue prices at zero here, need no "
                "entry. Set OpenCode Client Identity to mcc to turn the translation off "
                "entirely."
            ),
        },
        {
            "key": "OPENCODE_FREE_TIER_CREDENTIAL",
            "label": "OpenCode free-tier credential",
            "section_id": "providers",
            "provider": "opencode",
            "settings_attr": "opencode_free_tier_credential",
            "field_type": "select",
            "default": OPENCODE_FREE_TIER_CREDENTIAL_DEFAULT,
            "options": (
                ConfigOptionSpec(
                    "public", "Use OpenCode's shared anonymous credential (default)"
                ),
                ConfigOptionSpec("key", "Use my own key for everything"),
            ),
            "description": (
                "Which credential free OpenCode Zen models are fetched with. Free models are "
                "metered per credential, not per address: on 2026-09-20 the same machine was "
                "refused 429 on this operator's key and served 200 on OpenCode's shared one "
                "inside the same minute. public -- the default -- uses OpenCode's shared "
                "anonymous credential exactly as the OpenCode CLI does when no key is "
                "configured, so your own key's free allowance is not spent and neither are "
                "the hourly model-discovery sweep or the Test button; key uses your key for "
                "everything, as releases before 7.34.0 did. Paid Zen models always use your "
                "key, OpenCode Go is never affected, and the shared credential is shared -- "
                "its allowance can be exhausted by anyone. Scope is the same free-tier scope "
                "as OpenCode free-tier models. Applied on Save; no restart."
            ),
        },
    )


def _vertex_field_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "key": "VERTEX_PROJECT_ID",
            "label": "Google Cloud Project ID",
            "section_id": "providers",
            "provider": "vertex",
            "settings_attr": "vertex_project_id",
            "description": (
                "Google Cloud project used for Vertex AI. Authentication uses "
                "Application Default Credentials (ADC)."
            ),
        },
        {
            "key": "VERTEX_LOCATION",
            "label": "Vertex AI Location",
            "section_id": "providers",
            "provider": "vertex",
            "settings_attr": "vertex_location",
            "description": (
                "Use global for the global Vertex AI endpoint or a region such as "
                "us-central1."
            ),
        },
    )


def credential_env_owner(credential_env: str) -> str | None:
    """Return the provider that owns the editable field for one credential.

    Two providers may legitimately share one key -- OpenCode Zen and OpenCode
    Go are one account behind two gateways. Only the first in catalog order
    gets the field, because a second input bound to the same env var would put
    two controls on the page writing one value. The other providers still need
    to say where their key is managed, which is what this answers.
    """
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.credential_env == credential_env:
            return descriptor.provider_id
    return None


def _credential_field_specs() -> tuple[dict[str, Any], ...]:
    specs: list[dict[str, Any]] = []
    seen_env_keys: set[str] = set()
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.credential_env is None:
            continue
        # See credential_env_owner: one field per credential, not per provider.
        if descriptor.credential_env in seen_env_keys:
            continue
        seen_env_keys.add(descriptor.credential_env)
        spec = {
            "key": descriptor.credential_env,
            "label": f"{descriptor.display_name} API Key",
            "section_id": "providers",
            "provider": descriptor.provider_id,
            "field_type": "secret",
            "settings_attr": descriptor.credential_attr,
            "secret": True,
            # Generated before the override is applied, so a provider with
            # something specific to say still says it, and a provider nobody
            # wrote a line for is never shipped with a blank help slot.
            "description": (
                f"API key for {descriptor.display_name}. Masked in the request "
                "log and in this form. One key, or a pool of keys added below "
                "and spread by the rotation policy. Without it the provider is "
                "skipped and the fallback chain moves to the next model."
            ),
        }
        spec.update(_PROVIDER_FIELD_OVERRIDES.get(descriptor.credential_env, {}))
        specs.append(spec)
    return tuple(specs)


def _rotation_field_specs() -> tuple[dict[str, Any], ...]:
    specs: list[dict[str, Any]] = []
    seen_env_keys: set[str] = set()
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.credential_env is None:
            continue
        if descriptor.credential_env in seen_env_keys:
            continue
        seen_env_keys.add(descriptor.credential_env)
        specs.append(
            {
                "key": f"{descriptor.credential_env}_ROTATION",
                "label": f"{descriptor.display_name} Key Rotation",
                "section_id": "providers",
                "provider": descriptor.provider_id,
                "field_type": "select",
                "default": "single",
                "options": ("single", "round_robin", "least_used", "failover"),
                "advanced": True,
                "description": (
                    "Rotation policy across the keys you have added for "
                    f"{descriptor.credential_env}. single = use the first key only; "
                    "round_robin = spread requests across healthy keys; "
                    "least_used = least-used healthy key first; "
                    "failover = stick to one key until it fails, then move on. "
                    "A key is benched only for what the provider says about the "
                    "key itself: an escalating lockout on 401/403, a 429 "
                    "bench lasting exactly as long as the provider asked, and "
                    "a RATE_LIMIT_COOLDOWN_SECONDS bench when the provider "
                    "says in words that the account is out of credits. "
                    "Timeouts, 5xx and every other 4xx leave every key "
                    "untouched and move the fallback chain to the next model. "
                    "Applies on Save: the pool is rebuilt with the new policy "
                    "for the next request."
                ),
            }
        )
    return tuple(specs)


def _inferhub_market_field_specs() -> tuple[dict[str, Any], ...]:
    """Where InferHub's market snapshot is read from, and whether publicly (7.109.0).

    On the InferHub card, beside the key: the snapshot exists only while
    InferHub has a key, and nothing is read for an install without one.
    """
    return (
        {
            "key": "MARKETPLACE_PUBLIC_MARKET",
            "label": "Read InferHub's Public Market Pages",
            "section_id": "providers",
            "provider": "inferhub",
            "field_type": "boolean",
            "default": "true" if MARKETPLACE_PUBLIC_MARKET_DEFAULT else "false",
            "settings_attr": "marketplace_public_market",
            "affects_providers": False,
            "description": (
                "While InferHub has a key, MCC reads InferHub's keyless public "
                "market pages -- the cheapest and dearest ask per model, speed "
                "and success per model, prompt-cache hit rates and the "
                "platform's cap on any ask -- hourly and on a models refresh, "
                "into the market snapshot the 'cheapest level' profiles and the "
                "free pre-check use. No key, nothing is read. Off: only the "
                "price levels in your key's own model list are used."
            ),
        },
        {
            "key": "INFERHUB_MARKET_BASE_URL",
            "label": "InferHub Management API Base URL",
            "section_id": "providers",
            "provider": "inferhub",
            "settings_attr": "inferhub_market_base_url",
            "default": INFERHUB_MARKET_DEFAULT_BASE,
            "advanced": True,
            "affects_providers": False,
            "description": (
                "Where the market snapshot, your combos and each route's prompt "
                f"note are read: InferHub's management API, {INFERHUB_MARKET_DEFAULT_BASE} "
                "by default. Never on a request path; the read leaves through "
                "the InferHub proxy chain like its requests do."
            ),
        },
    )


def _base_url_field_specs() -> tuple[dict[str, Any], ...]:
    """Base URL fields for providers whose endpoint is the user's to choose.

    Local runtimes and region-specific hosts ship a usable default; Azure
    OpenAI does not, because the host carries the customer's resource name.
    """
    specs: list[dict[str, Any]] = []
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.base_url_attr is None:
            continue
        key = _settings_env_key(descriptor.base_url_attr)
        spec = {
            "key": key,
            "label": f"{descriptor.display_name} Base URL",
            "section_id": "providers",
            "provider": descriptor.provider_id,
            "settings_attr": descriptor.base_url_attr,
            "default": descriptor.default_base_url or "",
            "description": (
                f"Endpoint MCC sends {descriptor.display_name} requests to. "
                + (
                    f"Leave empty for {descriptor.default_base_url}; set it to "
                    "reach another region, a self-hosted build or a mirror. "
                    if descriptor.default_base_url
                    else "Required -- there is no default, because the host "
                    "names your own resource. "
                )
                + "A wrong host makes every request to this provider fail, "
                "not just some."
            ),
        }
        spec.update(_PROVIDER_FIELD_OVERRIDES.get(key, {}))
        specs.append(spec)
    return tuple(specs)


def _chatgpt_oauth_account_field_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "key": "CHATGPT_OAUTH_ACCOUNT_ID",
            "label": "ChatGPT OAuth Account ID",
            "section_id": "providers",
            "provider": "chatgpt_oauth",
            "settings_attr": "chatgpt_oauth_account_id",
            "description": (
                "Deprecated since 7.30.0: with several ChatGPT accounts "
                "stored, this pins the ChatGPT-Account-ID header of the FIRST "
                "account only, and every other account sends its own. Leave "
                "it empty -- the id is resolved from each account's own "
                "token. It is kept because removing it would break anyone "
                "relying on it today."
            ),
        },
        {
            "key": "CHATGPT_OAUTH_WRITE_BACK",
            "label": "Write Refreshed ChatGPT Tokens Back to Codex",
            "section_id": "providers",
            "provider": "chatgpt_oauth",
            "field_type": "boolean",
            "default": "true",
            "settings_attr": "chatgpt_oauth_write_back",
            "description": (
                "An account IMPORTED from Codex is shared: Codex's auth.json "
                "is the truth, MCC re-reads it whenever it changes and never "
                "refreshes the token early. Only once the token has expired "
                "and a real request needs it does MCC renew it -- re-reading "
                "the file right before the POST and again right before the "
                "write, and writing only if the file still holds the refresh "
                "token MCC sent, for the same account (Codex has no lock to "
                "join). OFF means MCC will never refresh a shared credential: "
                "it serves the token while valid, then waits for Codex. "
                "Accounts MCC signed in itself are never written back."
            ),
        },
        {
            "key": "CHATGPT_OAUTH_SESSION_AFFINITY",
            "label": "Per-Conversation Cache Affinity (ChatGPT OAuth)",
            "section_id": "providers",
            "provider": "chatgpt_oauth",
            "field_type": "boolean",
            "default": "true",
            "settings_attr": "chatgpt_oauth_session_affinity",
            "description": (
                "On (default) derives per-conversation session-id, thread-id, "
                "x-client-request-id, and prompt_cache_key (<= 64 chars) from "
                "root session headers, metadata, or opening turns (so Claude "
                "Code subagents share the root session cache), and echoes "
                "x-codex-turn-state per (base_url, account, conversation) with "
                "a 2-hour TTL (cleared on error, never shared across "
                "accounts). Off preserves the v8.27.0 provider-wide session-id "
                "with no prompt_cache_key and no sticky turn-state headers. "
                "Applies on the next request without a restart."
            ),
        },
        {
            "key": "CHATGPT_OAUTH_SERVICE_TIER",
            "label": "Service Tier (ChatGPT OAuth)",
            "section_id": "providers",
            "provider": "chatgpt_oauth",
            "field_type": "select",
            "options": (ConfigOptionSpec("priority", "Fast (priority)"),),
            "default": "",
            "settings_attr": "chatgpt_oauth_service_tier",
            "description": (
                "Optional service tier for ChatGPT OAuth / openai requests. "
                "Default (none) omits service_tier so request bodies stay "
                "byte-identical; selecting Fast (priority) sends "
                "service_tier='priority' (an env value of 'fast' also "
                "normalizes to 'priority'). Explicit inbound /v1/responses "
                "service_tier wins when provided. Applies on the next "
                "request without a restart."
            ),
        },
        {
            "key": "ANTHROPIC_OAUTH_WRITE_BACK",
            "label": "Write Refreshed Claude Tokens Back to Claude Code",
            "section_id": "providers",
            "provider": "anthropic_oauth",
            "field_type": "boolean",
            "default": "true",
            "settings_attr": "anthropic_oauth_write_back",
            "description": (
                "A Claude credential read from Claude Code (imported, or found "
                "automatically) is shared: its file is the truth, MCC re-reads "
                "it whenever it changes and never refreshes the token early. "
                "Only once the token has expired and a real request needs it "
                "does MCC renew it -- under Claude Code's own .oauth_refresh "
                "lock, writing the new token back into "
                "~/.claude/.credentials.json (only claudeAiOauth; mcpOAuth and "
                "every other key kept) before letting go, and only if the file "
                "still holds the refresh token MCC sent. OFF means MCC will "
                "never refresh a shared credential: it serves the token while "
                "valid, then waits for Claude Code. macOS keeps the credential "
                "in the keychain, so there MCC never refreshes a shared one."
            ),
        },
    )


def _chatgpt_oauth_login_field_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "key": "CHATGPT_OAUTH_LOGIN",
            "label": "ChatGPT OAuth Login",
            "section_id": "providers",
            "provider": "chatgpt_oauth",
            "field_type": "oauth_login",
            "description": (
                "Experimental/unsanctioned: device-code login works across WSL and "
                "remote environments. Browser login is available only when the browser "
                "and MCC share the same localhost. Renewable credentials are saved in "
                "MCC's private auth store. A sign-in here is MCC's own (native); "
                "an imported Codex login stays Codex's (shared, see below). "
                "Use at your own risk; this is not an official OpenAI API product."
            ),
        },
        {
            "key": "CHATGPT_OAUTH_IMPORT_CODEX",
            "label": "Import Codex CLI Tokens",
            "section_id": "providers",
            "provider": "chatgpt_oauth",
            "field_type": "oauth_login",
            "description": (
                "Experimental/unsanctioned: if you have already run 'codex login', "
                "import it as a SHARED account. Importing never refreshes "
                "anything; Codex's auth.json stays the truth, MCC re-reads it "
                "when it changes and renews the token only once it has expired "
                "and a real request needs it (compare-and-swap write-back; see "
                "the write-back setting)."
            ),
        },
    )


def _anthropic_oauth_login_field_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "key": "ANTHROPIC_OAUTH_MANAGE",
            "label": "Claude Subscription Credential",
            "section_id": "providers",
            "provider": "anthropic_oauth",
            "field_type": "oauth_login",
            "description": (
                "Anthropic does not permit this: read "
                "docs/ANTHROPIC-SUBSCRIPTION.md before using either option. "
                "Import the credential Claude Code already has (SHARED: "
                "Claude Code's file stays the truth, MCC renews it only once "
                "it has expired and a real request needs it, under Claude "
                "Code's lock, and writes it back -- see the write-back setting "
                "above), or sign in directly (NATIVE: MCC owns and renews it). "
                "Sign in again to ADD a second account -- each one is its own "
                "pool slot with its own name, expiry and controls. Each row "
                "shows its owner, any read-only reason and the last decision; "
                "on a shared row Refresh now becomes Re-read from Claude Code."
            ),
        },
        {
            "key": "ANTHROPIC_OAUTH_REQUIRE_CLAUDE_CODE",
            "label": "Only Serve Claude Code And The Agent SDK",
            "section_id": "providers",
            "provider": "anthropic_oauth",
            "field_type": "boolean",
            "settings_attr": "anthropic_oauth_require_claude_code",
            "default": "true",
            "description": (
                "On (the default), any request that did not come from "
                "Anthropic's own clients -- the Claude Code CLI, the Claude "
                "Agent SDK or the Claude desktop app -- is refused. Turning it "
                "off routes every other "
                "harness onto the subscription credential, which is the case "
                "Anthropic's policy names explicitly -- read "
                "docs/ANTHROPIC-SUBSCRIPTION.md first."
            ),
        },
    )


def _antigravity_oauth_field_specs() -> tuple[dict[str, Any], ...]:
    """Which client Antigravity requests claim to be, and from which release.

    The identity every request presents is the official Antigravity CLI by
    default, and the card says so in words. ``mcc`` presents MCC's own name and
    is expected to be refused — it exists so an operator can say "stop
    presenting Google's client", and the help text says what will happen.

    No sign-in control here: P1 ships the scaffold and sign-in arrives in the
    next release. A sign-in pseudo-field would render a button that cannot work.
    """
    return (
        {
            "key": "ANTIGRAVITY_CLIENT_IDENTITY",
            "label": "Antigravity Client Identity",
            "section_id": "providers",
            "provider": "antigravity_oauth",
            "settings_attr": "antigravity_client_identity",
            "field_type": "select",
            "default": ANTIGRAVITY_CLIENT_IDENTITY_DEFAULT,
            "options": (
                ConfigOptionSpec(
                    "antigravity", "Google Antigravity CLI (default, official)"
                ),
                ConfigOptionSpec("mcc", "My Claude Code (honest; expected refusal)"),
            ),
            "description": (
                "What every request claims to be. 'antigravity' presents Google's "
                "official Antigravity CLI identity -- the public installed-app "
                "client id 884354919052-... and the user-agent "
                "antigravity/cli/<version> (aidev_client; os_type=...; "
                "arch=...; cl=...; auth_method=consumer). Google's backend gates "
                "on that claim, so this is the working default and the card says "
                "so plainly. 'mcc' presents my-claude-code's own name instead; "
                "Antigravity is expected to refuse it, which is the point -- it "
                "is the only way to stop presenting Google's client. Nothing here "
                "contacts Google until an account is signed in."
            ),
        },
        {
            "key": "ANTIGRAVITY_CLIENT_PROFILE",
            "label": "Antigravity Identity Profile",
            "section_id": "providers",
            "provider": "antigravity_oauth",
            "settings_attr": "antigravity_client_profile",
            "field_type": "select",
            "default": ANTIGRAVITY_CLIENT_PROFILE_DEFAULT,
            "advanced": True,
            "options": (
                ConfigOptionSpec("cli", "CLI profile (default)"),
                ConfigOptionSpec("ide", "IDE profile (darwin/arm64, unmeasured)"),
            ),
            "description": (
                "The declared identity profile, as a set: user-agent shape, "
                "body metadata shape and whether an Accept header is sent. 'cli' "
                "is the default and the only profile measured against Google: "
                "the bare-string metadata, the Go-token user-agent, and no Accept "
                "header on the stream. 'ide' is a second declared object "
                "(numeric metadata, darwin/arm64 pinned, Accept: text/event-stream) "
                "and has never been measured by MCC; mixing one profile's "
                "user-agent with the other's metadata is a known refusal."
            ),
        },
        {
            "key": "ANTIGRAVITY_CLIENT_VERSION",
            "label": "Antigravity Client Version",
            "section_id": "providers",
            "provider": "antigravity_oauth",
            "settings_attr": "antigravity_client_version",
            "advanced": True,
            "description": (
                "Which Antigravity CLI release the user-agent names. Empty -- the "
                "default -- uses the dated constant this build was verified "
                "against (1.4.4). A version that is too old is reported to gate "
                "newer models; too new is a claim no release made. The live "
                "release feed arrives with sign-in; nothing is fetched today and "
                "no request is made until an account exists."
            ),
        },
    )


def _cloudflare_account_field_specs() -> tuple[dict[str, Any], ...]:
    return (
        {
            "key": "CLOUDFLARE_ACCOUNT_ID",
            "label": "Cloudflare Account ID",
            "section_id": "providers",
            "provider": "cloudflare",
            "settings_attr": "cloudflare_account_id",
            "description": (
                "Cloudflare account ID used to build the /accounts/{id}/ai/v1 endpoint."
            ),
        },
    )


def _proxy_field_specs() -> tuple[dict[str, Any], ...]:
    specs: list[dict[str, Any]] = []
    for descriptor in PROVIDER_CATALOG.values():
        if descriptor.proxy_attr is None:
            continue
        key = _settings_env_key(descriptor.proxy_attr)
        spec: dict[str, Any] = {
            "key": key,
            "label": f"{descriptor.display_name} Proxy",
            "section_id": "providers",
            "provider": descriptor.provider_id,
            "field_type": "secret",
            "settings_attr": descriptor.proxy_attr,
            "secret": True,
            "advanced": True,
            "description": (
                f"Send {descriptor.display_name} traffic through this HTTP or "
                "SOCKS5 proxy, e.g. http://user:pass@host:1080. Treated as a "
                "secret because the URL can carry credentials, so it is masked "
                "here and never written to the request log. Leave empty to "
                "connect directly; a proxy that is down takes this provider "
                "down with it."
            ),
        }
        spec.update(_PROVIDER_FIELD_OVERRIDES.get(key, {}))
        specs.append(spec)
    return tuple(specs)


def _settings_env_key(settings_attr: str) -> str:
    model_field = Settings.model_fields[settings_attr]
    alias = model_field.validation_alias
    return str(alias) if alias is not None else settings_attr
