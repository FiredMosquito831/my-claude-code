"""Neutral provider catalog: IDs, credentials, defaults, proxy and capability metadata.

Adapter factories live in :mod:`providers.runtime.factory`; this module stays free of
provider implementation imports (see contract tests).
"""

from dataclasses import dataclass

from .media_surfaces import (
    MEDIA_ENCODING_JSON,
    MediaSurface,
    agnes_video_surfaces,
    chatgpt_oauth_image_edit_surface,
    chatgpt_oauth_image_generation_surface,
    gemini_generate_content_image_edit_surface,
    gemini_generate_content_image_surface,
    gemini_ocr_surface,
    gemini_predict_image_surface,
    gemini_speech_surface,
    gemini_transcription_surface,
    gemini_translation_surface,
    gemini_veo_lro_surfaces,
    image_edit_surface,
    image_generation_surface,
    mistral_image_tool_surface,
    nim_riva_asr_surface,
    ocr_surface,
    openrouter_image_edit_surface,
    openrouter_image_generation_surface,
    openrouter_images_edit_surface,
    openrouter_images_surface,
    openrouter_music_generation_surface,
    speech_surface,
    transcription_surface,
    translation_surface,
    video_surfaces,
    vision_ocr_chat_surface,
)

# Default upstream base URLs are owned here with the provider catalog.
# Anthropic Messages API root. ``/messages`` and ``/models`` hang off this.
ANTHROPIC_DEFAULT_BASE = "https://api.anthropic.com/v1"
# Same API, reached with a Claude subscription OAuth credential instead of a
# Console API key. See docs/ANTHROPIC-SUBSCRIPTION.md before enabling it.
ANTHROPIC_OAUTH_DEFAULT_BASE = "https://api.anthropic.com/v1"
NVIDIA_NIM_DEFAULT_BASE = "https://integrate.api.nvidia.com/v1"
# Moonshot Kimi OpenAI-compatible Chat Completions API.
KIMI_DEFAULT_BASE = "https://api.moonshot.ai/v1"
# Kimi For Coding subscription API (OpenAI-compatible Chat Completions).
KIMI_CODING_DEFAULT_BASE = "https://api.kimi.com/coding/v1"
# ChatGPT OAuth (Codex) backend root. The provider posts to
# /codex/responses using an OAuth access token.
CHATGPT_OAUTH_DEFAULT_BASE = "https://chatgpt.com/backend-api"
# Google Antigravity's daily Cloud Code host -- the first rung of the chat
# order in ``providers/antigravity_oauth/constants.py`` (daily, then prod). The
# provider owns the ordered host list; this is only the card's default.
ANTIGRAVITY_OAUTH_DEFAULT_BASE = "https://daily-cloudcode-pa.googleapis.com"
# OpenAI / ChatGPT connected account (Codex backend root). This aliases the
# chatgpt_oauth provider; the codex /responses surface is appended at runtime.
OPENAI_DEFAULT_BASE = "https://chatgpt.com/backend-api/codex"
WAFER_DEFAULT_BASE = "https://pass.wafer.ai/v1"
MINIMAX_DEFAULT_BASE = "https://api.minimax.io/v1"
# DeepSeek Chat Completions API; cache usage is reported on this endpoint.
DEEPSEEK_DEFAULT_BASE = "https://api.deepseek.com"
FIREWORKS_DEFAULT_BASE = "https://api.fireworks.ai/inference/v1"
# Cloudflare account-scoped AI REST root; provider appends /accounts/{id}/ai/v1.
CLOUDFLARE_AI_REST_ROOT = "https://api.cloudflare.com/client/v4"
OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"
MISTRAL_DEFAULT_BASE = "https://api.mistral.ai/v1"
# Official regional La Plateforme endpoints (1.1x regional pricing per docs.mistral.ai).
MISTRAL_EU_BASE = "https://api.eu.mistral.ai/v1"
MISTRAL_US_BASE = "https://api.us.mistral.ai/v1"
# The regions ``MISTRAL_VIBE_REGION`` accepts, and the host each one names
# (8.85.0). ``auto`` is deliberately absent: it means "whatever this card's
# default is", so the default can move later without ``auto`` moving with it.
MISTRAL_VIBE_REGIONAL_BASES: tuple[tuple[str, str], ...] = (
    ("global", MISTRAL_DEFAULT_BASE),
    ("eu", MISTRAL_EU_BASE),
    ("us", MISTRAL_US_BASE),
)
# Codestral IDE/personal endpoint (distinct from La Plateforme ``api.mistral.ai`` keys).
CODESTRAL_DEFAULT_BASE = "https://codestral.mistral.ai/v1"
LMSTUDIO_DEFAULT_BASE = "http://localhost:1234/v1"
LLAMACPP_DEFAULT_BASE = "http://localhost:8080/v1"
OLLAMA_DEFAULT_BASE = "http://localhost:11434"
OLLAMA_CLOUD_DEFAULT_BASE = "https://ollama.com/v1"
# OpenCode Zen and Go, at the addresses the vendor's own registry publishes
# (models.dev ``provider.api``, read 2026-10-16) and OpenCode 1.19.0 calls.
# Until 7.92.2 these were ``/zen/v1`` and ``/zen/go/v1``, which still answered
# on 2026-10-16. No setting overrides them: every install reads them from here
# at start, so an existing install moves on its next start.
OPENCODE_DEFAULT_BASE = "https://opencode.ai/inference/v1"
OPENCODE_GO_DEFAULT_BASE = "https://opencode.ai/inference/go/v1"
VERCEL_AI_GATEWAY_DEFAULT_BASE = "https://ai-gateway.vercel.sh/v1"
HUGGINGFACE_DEFAULT_BASE = "https://router.huggingface.co/v1"
COHERE_DEFAULT_BASE = "https://api.cohere.ai/compatibility/v1"
GITHUB_MODELS_DEFAULT_BASE = "https://models.github.ai/inference"
# Z.ai GLM Coding Plan OpenAI-compatible Chat Completions API.
ZAI_DEFAULT_BASE = "https://api.z.ai/api/coding/paas/v4"
# Google AI Studio Gemini API OpenAI-compat layer (not Vertex AI).
GEMINI_DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"
# Vertex AI API root. The provider owns project/location endpoint composition.
VERTEX_DEFAULT_BASE = "https://aiplatform.googleapis.com"
GROQ_DEFAULT_BASE = "https://api.groq.com/openai/v1"
# Novita AI OpenAI-compatible Chat Completions API.
NOVITA_DEFAULT_BASE = "https://api.novita.ai/openai"
CEREBRAS_DEFAULT_BASE = "https://api.cerebras.ai/v1"
SAMBANOVA_DEFAULT_BASE = "https://api.sambanova.ai/v1"
# Nous Research inference API (OpenRouter-dialect); keys from portal.nousresearch.com.
NOUS_PORTAL_DEFAULT_BASE = "https://inference-api.nousresearch.com/v1"
# Kilo AI Gateway OpenAI-compatible root (OpenRouter-dialect model catalog).
KILO_DEFAULT_BASE = "https://api.kilo.ai/api/gateway"
# Command Code Provider API: OpenAI Chat Completions and Anthropic Messages.
COMMANDCODE_DEFAULT_BASE = "https://api.commandcode.ai/provider/v1"
# Cline API gateway OpenAI-compatible Chat Completions.
CLINE_DEFAULT_BASE = "https://api.cline.bot/api/v1"
# Alibaba Cloud Model Studio (Bailian) pay-per-token "Token Plan", OpenAI-compatible.
# Region-specific: a key issued in one region is not valid in the other, which is
# why the two regions are separate providers rather than one with a base URL flag.
ALIBABA_DEFAULT_BASE = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
ALIBABA_CN_DEFAULT_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
# Alibaba Qwen "Coding Plan" subscription. A dedicated host, NOT compatible-mode,
# and it takes an ``sk-sp-`` key that the pay-per-token endpoints reject. Alibaba
# also publishes an Anthropic-protocol path (/apps/anthropic) on these same hosts;
# FCC uses the OpenAI-compatible one because that is the dialect it speaks upstream.
ALIBABA_CODING_DEFAULT_BASE = "https://coding-intl.dashscope.aliyuncs.com/v1"
ALIBABA_CODING_CN_DEFAULT_BASE = "https://coding.dashscope.aliyuncs.com/v1"
# Azure OpenAI has no shippable default: the host carries your own resource
# name (``https://<resource>.openai.azure.com/openai/v1/``), so the base URL is
# required configuration rather than an override. The ``/openai/v1`` surface is
# the one that speaks plain OpenAI Chat Completions with no ``api-version``
# query parameter and no deployment path segment.
AZURE_OPENAI_BASE_URL_EXAMPLE = "https://YOUR-RESOURCE.openai.azure.com/openai/v1/"
# QwenCloud Token Plan OpenAI-compatible Chat Completions API.
QWENCLOUD_DEFAULT_BASE = (
    "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
)
# QwenCloud Coding Plan OpenAI-compatible Chat Completions API.
QWENCLOUD_CODING_DEFAULT_BASE = "https://coding-intl.dashscope.aliyuncs.com/v1"
# Agnes AI OpenAI-compatible Chat Completions API.
AGNES_DEFAULT_BASE = "https://apihub.agnes-ai.com/v1"
# ZenMux OpenAI-compatible Chat Completions gateway.
ZENMUX_DEFAULT_BASE = "https://zenmux.ai/api/v1"
# W&B Serverless Inference OpenAI-compatible API.
WANDB_INFERENCE_DEFAULT_BASE = "https://api.inference.wandb.ai/v1"
# Amazon Bedrock Mantle OpenAI-compatible endpoint. The base URL remains
# configurable because API keys and model availability are region-scoped.
BEDROCK_DEFAULT_BASE = "https://bedrock-mantle.us-east-1.api.aws/v1"
# TokenRouter OpenAI-compatible Chat Completions gateway.
TOKENROUTER_DEFAULT_BASE = "https://api.tokenrouter.com/v1"
# NaraRoute OpenAI-compatible Chat Completions gateway.
NARAROUTE_DEFAULT_BASE = "https://router.bynara.id/v1"
# HyperCharm OpenAI-compatible Chat Completions gateway. The host also
# answers /v1/messages and /v1/responses, but both are translation shims
# over the same open-weight roster -- no claude-* id exists there -- so
# chat completions is the only protocol wired.
HYPERCHARM_DEFAULT_BASE = "https://hyper.charm.land/v1"
# B.AI OpenAI-compatible Chat Completions gateway (docs.b.ai/llmservice/api),
# a reseller over many vendors' models. It also documents /v1/messages and
# /v1/responses; chat completions is the only protocol wired.
BAI_DEFAULT_BASE = "https://api.b.ai/v1"
# InferHub (7.109.0), a price marketplace over pooled upstream subscriptions
# (inferhub.dev/docs). One key, three doors under this base: Chat Completions,
# Anthropic Messages (``{base}/messages`` = the docs' "API root" for Anthropic
# SDKs, which append ``/v1/messages``) and Responses. The price ceiling MCC
# sends is declared in ``config/marketplaces.py``.
INFERHUB_DEFAULT_BASE = "https://api.inferhub.dev/v1"
# Its management API, where the public market snapshot and the account's
# combos and route notes are read (never on a request path).
INFERHUB_MARKET_DEFAULT_BASE = "https://inferhub.dev/api"
# xAI OpenAI-compatible Chat Completions API.
XAI_DEFAULT_BASE = "https://api.x.ai/v1"
# Together AI OpenAI-compatible Chat Completions API.
TOGETHER_DEFAULT_BASE = "https://api.together.ai/v1"
# DeepInfra OpenAI-compatible Chat Completions API.
DEEPINFRA_DEFAULT_BASE = "https://api.deepinfra.com/v1/openai"
# SiliconFlow OpenAI-compatible Chat Completions API.
SILICONFLOW_DEFAULT_BASE = "https://api.siliconflow.com/v1"
# Nebius Token Factory OpenAI-compatible Chat Completions API.
NEBIUS_DEFAULT_BASE = "https://api.tokenfactory.nebius.com/v1"
# Chutes OpenAI-compatible Chat Completions API.
CHUTES_DEFAULT_BASE = "https://llm.chutes.ai/v1"
# Featherless AI OpenAI-compatible Chat Completions API.
FEATHERLESS_DEFAULT_BASE = "https://api.featherless.ai/v1"


@dataclass(frozen=True, slots=True)
class ProviderGroupSpec:
    """A browsing group for the Admin providers view.

    Groups answer "what kind of thing am I signing up for", which is the
    question that separates providers usefully once there are more of them
    than fit on a screen. They carry no runtime behavior.
    """

    group_id: str
    label: str
    description: str


# Display order for the Admin providers view. ``custom`` is last because it is
# empty until the user adds one; it exists so registry-defined providers land in
# a named group rather than an unlabeled remainder.
PROVIDER_GROUPS: tuple[ProviderGroupSpec, ...] = (
    ProviderGroupSpec(
        "subscription",
        "Coding & subscription plans",
        "Flat-rate plans billed by subscription instead of per token.",
    ),
    ProviderGroupSpec(
        "direct",
        "Model providers",
        "First-party APIs from the labs that build the models.",
    ),
    ProviderGroupSpec(
        "inference",
        "Inference platforms",
        "Hosts that serve open-weight models, usually priced per token.",
    ),
    ProviderGroupSpec(
        "gateway",
        "Gateways & routers",
        "One key that reaches many models across upstream providers.",
    ),
    ProviderGroupSpec(
        "local",
        "Local runtimes",
        "Models running on this machine or elsewhere on your network.",
    ),
    ProviderGroupSpec(
        "custom",
        "Custom providers",
        "OpenAI-compatible endpoints you added yourself.",
    ),
)

PROVIDER_GROUP_IDS: tuple[str, ...] = tuple(group.group_id for group in PROVIDER_GROUPS)

CUSTOM_PROVIDER_GROUP = "custom"


@dataclass(frozen=True, slots=True)
class ProviderDescriptor:
    """Metadata for building :class:`~providers.base.ProviderConfig` and factory wiring."""

    provider_id: str
    display_name: str
    local: bool = False
    credential_env: str | None = None
    credential_url: str | None = None
    credential_attr: str | None = None
    static_credential: str | None = None
    # ``True`` when the credential may legitimately come from somewhere other
    # than settings -- a login the provider performs itself, or a file another
    # tool owns. The card still offers the field so a value can be pasted, but
    # an empty one is not a configuration error.
    credential_discoverable: bool = False
    # The setting that says which credential this provider's FREE models are
    # fetched with, for a host whose free models need no key of the operator's
    # (OpenCode Zen's anonymous ``public`` slot, 7.34.0). While that setting is
    # not the opt-out, a card with no key reads "Free models ready" instead of
    # "Missing key" (7.78.0). Declared data, so the Providers card, the Model
    # Config hints and anything else that reads the status payload share one
    # rule instead of each matching a provider id.
    free_tier_credential_attr: str | None = None
    default_base_url: str | None = None
    base_url_attr: str | None = None
    # A region selector whose value names one of ``regional_base_urls``, used
    # only when ``base_url_attr`` is empty: an endpoint an operator typed is a
    # statement about where their account is and always wins, and the region
    # in turn wins over ``default_base_url``. Empty for every provider but
    # ``mistral_vibe`` (8.85.0), whose global and regional hosts are the same
    # API served from different addresses.
    #
    # Declared data rather than a branch in the config builder: which hosts a
    # provider publishes is a property of the provider, and a second provider
    # that publishes regions declares them here instead of somebody adding a
    # second name to an ``if``.
    base_url_region_attr: str | None = None
    regional_base_urls: tuple[tuple[str, str], ...] = ()
    proxy_attr: str | None = None
    dynamic: bool = False
    # The effort words this host was measured accepting, for a dynamic
    # provider that had them probed. Static providers declare theirs in a
    # profile instead, so this stays ``None`` for the whole catalog.
    reasoning_effort_enum: tuple[str, ...] | None = None
    # The wire APIs a hand-configured host declares that it serves, spelled as
    # ``ResponseSurface`` values. Empty for the whole static catalog: a static
    # provider states its surfaces in its profile instead, next to the rest of
    # its transport behaviour. See ``config.provider_registry.surfaces``.
    response_surfaces: tuple[str, ...] = ()
    # Settings attributes beyond a credential that must be non-empty to configure
    # the provider (e.g. VERTEX_PROJECT_ID for Application Default Credentials).
    required_settings_attrs: tuple[str, ...] = ()
    # Deliberately defaults to empty rather than to a plausible group: a new
    # provider that forgets this fails ``test_every_provider_declares_a_group``
    # instead of silently filing itself somewhere wrong.
    group: str = ""
    # How this host bills an image, from ``core.anthropic.image_tokens``. It is
    # declared here rather than inferred because no provider declares a wire
    # dialect anywhere: ``ReasoningDialect`` is about reasoning only, and
    # inferring the family from whichever converter a provider's
    # ``stream_response`` happens to import would be implicit and would break
    # the first time one provider is served by two converters. Nothing anywhere
    # branches on a model name to reach this.
    #
    # ``unknown`` is the deliberate default and is not a shrug: it charges
    # Anthropic's 28-px formula, which is the budget the client itself is
    # reasoning about because the request arrived in the Anthropic protocol,
    # and it is *recorded as a fallback* so the Models page's billed-vs-
    # estimated readout can show how wrong that guess is for a given host. A
    # host with no published formula ships as ``unknown``; guessing one would
    # produce a confident number nobody could audit.
    image_token_family: str = "unknown"
    # The label the card shows when the credential field is empty and the
    # provider's credential is a SIGN-IN rather than a pasted key. ``None`` --
    # every provider that predates 8.22.0 -- keeps the shipped "Missing key".
    # Declared rather than branched on the provider id: the status payload is
    # the server's answer and the page must not match names (IV.6).
    credential_missing_label: str | None = None
    # The media endpoints this host serves (``config/media_surfaces.py``).
    # Empty is "none declared": the media router skips the provider for every
    # media operation without charging it a failure. Filled only from the
    # host's own API reference, never inferred from a model name.
    media_surfaces: tuple[MediaSurface, ...] = ()
    # Opt-in per-custom-provider worker cache affinity mode (``"off"`` |
    # ``"body"`` | ``"header"`` | ``"both"``). ``"off"`` keeps every existing
    # custom card byte-identical.
    cache_affinity: str = "off"
    # How this provider discovers its model list (PR-D5, Danube 032 parity):
    # ``"live_listing"`` | ``"models_dev"`` | ``"litellm"`` | ``"manual_only"``
    # | ``"hybrid"``. Default ``"live_listing"`` preserves existing behavior.
    discovery_mode: str = "live_listing"
    # Optional explicit external catalogue identifiers for custom providers
    # (PR-D5, Obj 1 Q3). Strictly feed INTO the existing metadata extraction
    # ladder as own-bucket hints; never bypass live /models or reorder rungs.
    models_dev_bucket: str | None = None
    litellm_provider: str | None = None

    def configuration_attrs(self) -> tuple[str, ...]:
        """Return settings fields whose non-empty values configure this provider."""
        if self.required_settings_attrs:
            return self.required_settings_attrs
        if self.credential_attr is not None:
            return (self.credential_attr,)
        if self.base_url_attr is not None:
            return (self.base_url_attr,)
        return ()


PROVIDER_CATALOG: dict[str, ProviderDescriptor] = {
    # Anthropic's own Messages API, authenticated with a Claude Console API key
    # and billed per token. This is the authentication method Anthropic
    # documents for software that calls Claude on a user's behalf.
    "anthropic": ProviderDescriptor(
        image_token_family="anthropic",
        provider_id="anthropic",
        display_name="Anthropic (Claude API)",
        credential_env="ANTHROPIC_API_KEY",
        credential_url="https://platform.claude.com/settings/keys",
        credential_attr="anthropic_api_key",
        default_base_url=ANTHROPIC_DEFAULT_BASE,
        base_url_attr="anthropic_base_url",
        proxy_attr="anthropic_proxy",
        group="direct",
    ),
    # Claude subscription (Pro/Max) OAuth. Anthropic's published position is
    # that these credentials are for Claude Code and Claude.ai only and may not
    # be routed through a third-party product; this provider does so at the
    # operator's explicit instruction, and refuses any request that did not
    # come from the Claude Code CLI. See docs/ANTHROPIC-SUBSCRIPTION.md.
    "anthropic_oauth": ProviderDescriptor(
        image_token_family="anthropic",
        provider_id="anthropic_oauth",
        display_name="Anthropic Claude subscription (OAuth, Caution)",
        credential_env="ANTHROPIC_OAUTH_ACCESS_TOKEN",
        credential_url="https://claude.com/pricing",
        credential_attr="anthropic_oauth_access_token",
        # The credential normally comes from mcc-anthropic-oauth-login or from
        # Claude Code's own ~/.claude/.credentials.json, so an empty setting is
        # not a configuration error -- but the field still exists so a token
        # can be pasted from the Admin UI.
        credential_discoverable=True,
        default_base_url=ANTHROPIC_OAUTH_DEFAULT_BASE,
        base_url_attr="anthropic_oauth_base_url",
        proxy_attr="anthropic_oauth_proxy",
        group="subscription",
    ),
    "nvidia_nim": ProviderDescriptor(
        provider_id="nvidia_nim",
        media_surfaces=(nim_riva_asr_surface(),),
        display_name="NVIDIA NIM",
        credential_env="NVIDIA_NIM_API_KEY",
        credential_url="https://build.nvidia.com/settings/api-keys",
        credential_attr="nvidia_nim_api_key",
        default_base_url=NVIDIA_NIM_DEFAULT_BASE,
        proxy_attr="nvidia_nim_proxy",
        group="inference",
    ),
    "openai": ProviderDescriptor(
        image_token_family="openai_patch",
        provider_id="openai",
        # Codex OAuth base (chatgpt.com/backend-api/codex) does not expose
        # OpenAI /images/variations, /audio/speech, or /chat/completions OCR;
        # custom providers pointing at api.openai.com declare them explicitly.
        media_surfaces=(),
        display_name="OpenAI / ChatGPT",
        credential_env="CHATGPT_OAUTH_ACCESS_TOKEN",
        credential_url="https://github.com/openai/codex",
        credential_attr="chatgpt_oauth_access_token",
        default_base_url=OPENAI_DEFAULT_BASE,
        proxy_attr="openai_proxy",
        group="subscription",
    ),
    "open_router": ProviderDescriptor(
        provider_id="open_router",
        media_surfaces=(
            speech_surface(formats=("mp3", "pcm")),
            transcription_surface(),
            # Video create is JSON only (202 {id, polling_url}); ``duration``
            # is its name for OpenAI's ``seconds``; the file is served at
            # videos/{id}/content with the key.
            *video_surfaces(
                content="videos/{id}/content",
                encoding=MEDIA_ENCODING_JSON,
                renames=(("seconds", "duration"),),
            ),
            openrouter_image_generation_surface(),
            openrouter_image_edit_surface(),
            openrouter_images_surface(),
            openrouter_images_edit_surface(),
            openrouter_music_generation_surface(),
            vision_ocr_chat_surface(),
        ),
        display_name="OpenRouter",
        credential_env="OPENROUTER_API_KEY",
        credential_url="https://openrouter.ai/keys",
        credential_attr="open_router_api_key",
        default_base_url=OPENROUTER_DEFAULT_BASE,
        proxy_attr="open_router_proxy",
        group="gateway",
    ),
    "gemini": ProviderDescriptor(
        image_token_family="gemini",
        provider_id="gemini",
        # Video: the OpenAI-compatible layer takes the SDK's multipart create
        # and serves the finished video at the ``url`` its retrieve answer
        # carries (no content endpoint, no delete). Speech, transcription,
        # and translation: that layer has none, so they go to native
        # ``generateContent`` (7.66.0 / 8.65.0).
        # 8.63.0: native image (:generateContent, :predict), edit, and Veo LRO
        # surfaces are appended after the OpenAI-compat defaults so existing
        # default-order behavior is preserved when no discovery metadata speaks,
        # while Rung 4 capability promotion selects the native surface first.
        media_surfaces=(
            image_generation_surface(),
            gemini_speech_surface(),
            gemini_transcription_surface(),
            *video_surfaces(),
            gemini_generate_content_image_surface(),
            gemini_generate_content_image_edit_surface(),
            gemini_predict_image_surface(),
            image_edit_surface(),
            *gemini_veo_lro_surfaces(),
            gemini_ocr_surface(),
            gemini_translation_surface(),
        ),
        display_name="Gemini",
        credential_env="GEMINI_API_KEY",
        credential_url="https://aistudio.google.com/apikey",
        credential_attr="gemini_api_key",
        default_base_url=GEMINI_DEFAULT_BASE,
        proxy_attr="gemini_proxy",
        group="direct",
    ),
    # Google Vertex AI uses Application Default Credentials (ADC); there is no
    # API key, so ``credential_env``/``credential_attr`` are deliberately unset.
    # The project and location are required and supplied through the Admin UI.
    "vertex": ProviderDescriptor(
        image_token_family="gemini",
        provider_id="vertex",
        display_name="Google Vertex AI",
        credential_url=(
            "https://cloud.google.com/docs/authentication/"
            "set-up-adc-local-dev-environment"
        ),
        default_base_url=VERTEX_DEFAULT_BASE,
        base_url_attr="vertex_base_url",
        proxy_attr="vertex_proxy",
        required_settings_attrs=("vertex_project_id",),
        group="direct",
    ),
    # Azure OpenAI, v1 API surface. ``default_base_url`` is deliberately unset:
    # the endpoint contains the customer's own resource name, so there is no
    # value that could be correct for anyone else. Leaving it None makes the
    # missing URL a configuration error naming AZURE_OPENAI_BASE_URL rather
    # than a request that silently goes somewhere wrong.
    "azure_openai": ProviderDescriptor(
        image_token_family="openai_tile",
        provider_id="azure_openai",
        display_name="Azure OpenAI",
        credential_env="AZURE_OPENAI_API_KEY",
        credential_url="https://portal.azure.com/",
        credential_attr="azure_openai_api_key",
        base_url_attr="azure_openai_base_url",
        proxy_attr="azure_openai_proxy",
        group="direct",
    ),
    "deepseek": ProviderDescriptor(
        image_token_family="deepseek",
        provider_id="deepseek",
        display_name="DeepSeek",
        credential_env="DEEPSEEK_API_KEY",
        credential_url="https://platform.deepseek.com/api_keys",
        credential_attr="deepseek_api_key",
        default_base_url=DEEPSEEK_DEFAULT_BASE,
        proxy_attr="deepseek_proxy",
        group="direct",
    ),
    "mistral": ProviderDescriptor(
        provider_id="mistral",
        # Mistral documents SSE on its transcription endpoint.
        #
        # 8.14.0: and image generation, which Mistral serves as the
        # ``image_generation`` built-in tool on Chat Completions (the picture
        # is then fetched from ``files/{id}/content``), not as
        # ``POST /images/generations``. ADDED to the tuple, never replacing the
        # transcription surface above -- that one is unchanged and pinned by
        # ``tests/api/test_media_transcriptions.py``.
        #
        # Deliberately NOT declared on ``mistral_vibe``: the image charge's
        # pool is not established as the Vibe subscription's, so a Vibe ref on
        # the Image rail is skipped uncharged by the capability gate. That
        # absence IS the enforcement (spec §9.5), and a guard test keeps it so.
        media_surfaces=(
            transcription_surface(stream=True),
            mistral_image_tool_surface(),
            ocr_surface(),
        ),
        display_name="Mistral Studio (API)",
        credential_env="MISTRAL_API_KEY",
        credential_url="https://console.mistral.ai/",
        credential_attr="mistral_api_key",
        default_base_url=MISTRAL_DEFAULT_BASE,
        base_url_attr="mistral_base_url",
        proxy_attr="mistral_proxy",
        group="direct",
    ),
    # The second Mistral credential. Both keys authenticate to the same host
    # (``MISTRAL_DEFAULT_BASE``) and differ in what they draw on, not in where
    # they dial: a Studio key spends the API allowance, a Vibe plan key spends
    # the subscription's coding budget. That is why this is a provider of its
    # own rather than a second key on ``mistral`` -- one descriptor carries one
    # credential, one rotation policy and one pool, and spreading requests
    # across two budgets is not rotation.
    #
    # No ``media_surfaces``: nothing outside chat completions and the model
    # list is established as chargeable to the Vibe pool, so declaring one
    # would advertise a route this credential may be refused.
    #
    # No models.dev alias either -- deliberately, and it is the single most
    # important defensive decision here. models.dev publishes no bucket for
    # this product, so the ladder answers from the cross-provider vote at the
    # numeric quorum of three. An alias onto ``mistral`` would hand every Vibe
    # model the Studio bucket's prices, which is the OpenCode Go defect
    # (7.113.5) in a new place.
    "mistral_vibe": ProviderDescriptor(
        provider_id="mistral_vibe",
        display_name="Mistral Vibe (subscription)",
        credential_env="MISTRAL_VIBE_KEY",
        credential_url="https://chat.mistral.ai/code/extensions",
        credential_attr="mistral_vibe_api_key",
        default_base_url=MISTRAL_DEFAULT_BASE,
        base_url_attr="mistral_vibe_base_url",
        # 8.85.0: the region selector, used only while the Base URL above is
        # empty. ``auto`` names no entry here and therefore resolves to
        # ``default_base_url`` -- the global host, exactly the address 8.84.1
        # dialled.
        base_url_region_attr="mistral_vibe_region",
        regional_base_urls=MISTRAL_VIBE_REGIONAL_BASES,
        proxy_attr="mistral_vibe_proxy",
        group="subscription",
    ),
    "mistral_codestral": ProviderDescriptor(
        provider_id="mistral_codestral",
        display_name="Mistral Codestral",
        credential_env="CODESTRAL_API_KEY",
        credential_url="https://console.mistral.ai/",
        credential_attr="codestral_api_key",
        default_base_url=CODESTRAL_DEFAULT_BASE,
        proxy_attr="codestral_proxy",
        group="direct",
    ),
    "opencode": ProviderDescriptor(
        provider_id="opencode",
        display_name="OpenCode Zen",
        credential_env="OPENCODE_API_KEY",
        credential_url="https://opencode.ai/auth",
        credential_attr="opencode_api_key",
        free_tier_credential_attr="opencode_free_tier_credential",
        default_base_url=OPENCODE_DEFAULT_BASE,
        proxy_attr="opencode_proxy",
        group="gateway",
    ),
    "opencode_go": ProviderDescriptor(
        provider_id="opencode_go",
        display_name="OpenCode Go",
        credential_env="OPENCODE_API_KEY",
        credential_url="https://opencode.ai/auth",
        credential_attr="opencode_api_key",
        default_base_url=OPENCODE_GO_DEFAULT_BASE,
        proxy_attr="opencode_go_proxy",
        group="subscription",
    ),
    "vercel": ProviderDescriptor(
        provider_id="vercel",
        display_name="Vercel AI Gateway",
        credential_env="AI_GATEWAY_API_KEY",
        credential_url="https://vercel.com/docs/ai-gateway",
        credential_attr="vercel_ai_gateway_api_key",
        default_base_url=VERCEL_AI_GATEWAY_DEFAULT_BASE,
        proxy_attr="vercel_ai_gateway_proxy",
        group="gateway",
    ),
    "huggingface": ProviderDescriptor(
        provider_id="huggingface",
        # Hugging Face Router confirms /v1/audio/speech and
        # /v1/audio/transcriptions; /v1/images/generations is unverified.
        media_surfaces=(
            speech_surface(),
            transcription_surface(),
        ),
        display_name="Hugging Face",
        credential_env="HUGGINGFACE_API_KEY",
        credential_url="https://huggingface.co/settings/tokens",
        credential_attr="huggingface_api_key",
        default_base_url=HUGGINGFACE_DEFAULT_BASE,
        proxy_attr="huggingface_proxy",
        group="gateway",
    ),
    "cohere": ProviderDescriptor(
        provider_id="cohere",
        display_name="Cohere",
        credential_env="COHERE_API_KEY",
        credential_url="https://dashboard.cohere.com/api-keys",
        credential_attr="cohere_api_key",
        default_base_url=COHERE_DEFAULT_BASE,
        proxy_attr="cohere_proxy",
        group="direct",
    ),
    "github_models": ProviderDescriptor(
        provider_id="github_models",
        display_name="GitHub Models",
        credential_env="GITHUB_MODELS_TOKEN",
        credential_url="https://github.com/settings/tokens",
        credential_attr="github_models_token",
        default_base_url=GITHUB_MODELS_DEFAULT_BASE,
        proxy_attr="github_models_proxy",
        group="gateway",
    ),
    "wafer": ProviderDescriptor(
        provider_id="wafer",
        display_name="Wafer",
        credential_env="WAFER_API_KEY",
        credential_url="https://www.wafer.ai/pass",
        credential_attr="wafer_api_key",
        default_base_url=WAFER_DEFAULT_BASE,
        proxy_attr="wafer_proxy",
        group="gateway",
    ),
    "kimi": ProviderDescriptor(
        provider_id="kimi",
        display_name="Kimi",
        credential_env="KIMI_API_KEY",
        credential_url="https://platform.moonshot.cn/console/api-keys",
        credential_attr="kimi_api_key",
        default_base_url=KIMI_DEFAULT_BASE,
        proxy_attr="kimi_proxy",
        group="direct",
    ),
    "kimi_coding": ProviderDescriptor(
        provider_id="kimi_coding",
        display_name="Kimi Coding",
        credential_env="KIMI_CODING_API_KEY",
        credential_url="https://kimi.com/coding",
        credential_attr="kimi_coding_api_key",
        default_base_url=KIMI_CODING_DEFAULT_BASE,
        proxy_attr="kimi_coding_proxy",
        group="subscription",
    ),
    "chatgpt_oauth": ProviderDescriptor(
        image_token_family="openai_patch",
        provider_id="chatgpt_oauth",
        media_surfaces=(
            chatgpt_oauth_image_generation_surface(),
            chatgpt_oauth_image_edit_surface(),
        ),
        display_name="ChatGPT OAuth (experimental)",
        credential_env="CHATGPT_OAUTH_ACCESS_TOKEN",
        credential_attr="chatgpt_oauth_access_token",
        default_base_url=CHATGPT_OAUTH_DEFAULT_BASE,
        base_url_attr="chatgpt_oauth_base_url",
        proxy_attr="chatgpt_oauth_proxy",
        group="subscription",
    ),
    # Google Antigravity (P1 scaffold, 8.22.0). MCC is the *client* of
    # Antigravity's own upstream here; the existing ``agy`` integration runs the
    # other way and is untouched. A third Google credential with its own
    # entitlements, never a fallback for ``gemini`` or ``vertex`` (IV.24).
    # Sign-in is not available yet: with no credential discovery never lists it,
    # and the card says "Not signed in" in words.
    "antigravity_oauth": ProviderDescriptor(
        provider_id="antigravity_oauth",
        display_name="Google Antigravity (OAuth, Caution)",
        credential_env="ANTIGRAVITY_OAUTH_ACCESS_TOKEN",
        credential_attr="antigravity_oauth_access_token",
        # The credential is a sign-in MCC performs itself (from the next
        # release), so an empty setting is not a configuration error.
        credential_discoverable=True,
        # What the card says instead of "Missing key" when nothing is signed
        # in: there is no key to add, and telling the operator to check one
        # would be a false instruction.
        credential_missing_label="Not signed in",
        default_base_url=ANTIGRAVITY_OAUTH_DEFAULT_BASE,
        base_url_attr="antigravity_oauth_base_url",
        proxy_attr="antigravity_oauth_proxy",
        group="subscription",
    ),
    "minimax": ProviderDescriptor(
        provider_id="minimax",
        display_name="MiniMax",
        credential_env="MINIMAX_API_KEY",
        credential_url="https://platform.minimax.io/user-center/basic-information/interface-key",
        credential_attr="minimax_api_key",
        default_base_url=MINIMAX_DEFAULT_BASE,
        proxy_attr="minimax_proxy",
        group="direct",
    ),
    "cerebras": ProviderDescriptor(
        provider_id="cerebras",
        display_name="Cerebras",
        credential_env="CEREBRAS_API_KEY",
        credential_url="https://cloud.cerebras.ai",
        credential_attr="cerebras_api_key",
        default_base_url=CEREBRAS_DEFAULT_BASE,
        proxy_attr="cerebras_proxy",
        group="inference",
    ),
    "groq": ProviderDescriptor(
        provider_id="groq",
        media_surfaces=(
            speech_surface(),
            transcription_surface(),
            translation_surface(),
        ),
        display_name="Groq",
        credential_env="GROQ_API_KEY",
        credential_url="https://console.groq.com/keys",
        credential_attr="groq_api_key",
        default_base_url=GROQ_DEFAULT_BASE,
        proxy_attr="groq_proxy",
        group="inference",
    ),
    "sambanova": ProviderDescriptor(
        provider_id="sambanova",
        display_name="SambaNova",
        credential_env="SAMBANOVA_API_KEY",
        credential_url="https://cloud.sambanova.ai/apis",
        credential_attr="sambanova_api_key",
        default_base_url=SAMBANOVA_DEFAULT_BASE,
        proxy_attr="sambanova_proxy",
        group="inference",
    ),
    "fireworks": ProviderDescriptor(
        provider_id="fireworks",
        display_name="Fireworks",
        credential_env="FIREWORKS_API_KEY",
        credential_url="https://fireworks.ai/account/api-keys",
        credential_attr="fireworks_api_key",
        default_base_url=FIREWORKS_DEFAULT_BASE,
        proxy_attr="fireworks_proxy",
        group="inference",
    ),
    "novita": ProviderDescriptor(
        provider_id="novita",
        display_name="Novita AI",
        credential_env="NOVITA_API_KEY",
        credential_url="https://novita.ai/settings",
        credential_attr="novita_api_key",
        default_base_url=NOVITA_DEFAULT_BASE,
        proxy_attr="novita_proxy",
        group="inference",
    ),
    "nous_portal": ProviderDescriptor(
        provider_id="nous_portal",
        display_name="Nous Portal",
        credential_env="NOUS_API_KEY",
        credential_url="https://portal.nousresearch.com/",
        credential_attr="nous_api_key",
        default_base_url=NOUS_PORTAL_DEFAULT_BASE,
        proxy_attr="nous_proxy",
        group="gateway",
    ),
    "kilo": ProviderDescriptor(
        provider_id="kilo",
        display_name="Kilo AI Gateway",
        credential_env="KILO_API_KEY",
        credential_url="https://app.kilo.ai/",
        credential_attr="kilo_api_key",
        default_base_url=KILO_DEFAULT_BASE,
        proxy_attr="kilo_proxy",
        group="gateway",
    ),
    "commandcode": ProviderDescriptor(
        provider_id="commandcode",
        display_name="Command Code",
        credential_env="COMMANDCODE_API_KEY",
        credential_url="https://commandcode.ai/studio",
        credential_attr="commandcode_api_key",
        default_base_url=COMMANDCODE_DEFAULT_BASE,
        proxy_attr="commandcode_proxy",
        group="gateway",
    ),
    "cline": ProviderDescriptor(
        provider_id="cline",
        display_name="Cline",
        credential_env="CLINE_API_KEY",
        credential_url="https://app.cline.bot/",
        credential_attr="cline_api_key",
        default_base_url=CLINE_DEFAULT_BASE,
        proxy_attr="cline_proxy",
        group="gateway",
    ),
    "cloudflare": ProviderDescriptor(
        provider_id="cloudflare",
        # Cloudflare Workers AI /ai/v1/ serves chat/embeddings/responses only;
        # native /ai/run/@cf/... media drivers belong in a later PR.
        media_surfaces=(),
        display_name="Cloudflare",
        credential_env="CLOUDFLARE_API_TOKEN",
        credential_url="https://dash.cloudflare.com/profile/api-tokens",
        credential_attr="cloudflare_api_token",
        default_base_url=CLOUDFLARE_AI_REST_ROOT,
        proxy_attr="cloudflare_proxy",
        group="gateway",
    ),
    "zai": ProviderDescriptor(
        provider_id="zai",
        display_name="Z.ai",
        credential_env="ZAI_API_KEY",
        credential_attr="zai_api_key",
        default_base_url=ZAI_DEFAULT_BASE,
        proxy_attr="zai_proxy",
        group="subscription",
    ),
    "qwencloud": ProviderDescriptor(
        image_token_family="qwen",
        provider_id="qwencloud",
        display_name="QwenCloud Token Plan",
        credential_env="QWENCLOUD_API_KEY",
        credential_url="https://home.qwencloud.com/api-keys",
        credential_attr="qwencloud_api_key",
        default_base_url=QWENCLOUD_DEFAULT_BASE,
        proxy_attr="qwencloud_proxy",
        group="direct",
    ),
    "qwencloud_coding": ProviderDescriptor(
        image_token_family="qwen",
        provider_id="qwencloud_coding",
        display_name="QwenCloud Coding Plan",
        credential_env="QWENCLOUD_CODING_API_KEY",
        credential_url="https://home.qwencloud.com/api-keys",
        credential_attr="qwencloud_coding_api_key",
        default_base_url=QWENCLOUD_CODING_DEFAULT_BASE,
        proxy_attr="qwencloud_coding_proxy",
        group="subscription",
    ),
    "agnes": ProviderDescriptor(
        provider_id="agnes",
        media_surfaces=(image_generation_surface(), *agnes_video_surfaces()),
        display_name="Agnes AI",
        credential_env="AGNES_API_KEY",
        credential_url="https://agnes-ai.com/",
        credential_attr="agnes_api_key",
        default_base_url=AGNES_DEFAULT_BASE,
        base_url_attr="agnes_base_url",
        proxy_attr="agnes_proxy",
        group="gateway",
    ),
    "zenmux": ProviderDescriptor(
        provider_id="zenmux",
        media_surfaces=(image_generation_surface(), speech_surface()),
        display_name="ZenMux",
        credential_env="ZENMUX_API_KEY",
        credential_url="https://zenmux.ai/platform/pay-as-you-go",
        credential_attr="zenmux_api_key",
        default_base_url=ZENMUX_DEFAULT_BASE,
        proxy_attr="zenmux_proxy",
        group="gateway",
    ),
    "wandb": ProviderDescriptor(
        provider_id="wandb",
        display_name="W&B Inference",
        credential_env="WANDB_API_KEY",
        credential_url="https://wandb.ai/settings",
        credential_attr="wandb_api_key",
        default_base_url=WANDB_INFERENCE_DEFAULT_BASE,
        proxy_attr="wandb_proxy",
        group="inference",
    ),
    "bedrock": ProviderDescriptor(
        provider_id="bedrock",
        display_name="Amazon Bedrock",
        credential_env="AWS_BEARER_TOKEN_BEDROCK",
        credential_url="https://console.aws.amazon.com/bedrock/",
        credential_attr="bedrock_api_key",
        default_base_url=BEDROCK_DEFAULT_BASE,
        base_url_attr="bedrock_base_url",
        proxy_attr="bedrock_proxy",
        group="direct",
    ),
    "tokenrouter": ProviderDescriptor(
        provider_id="tokenrouter",
        display_name="TokenRouter",
        credential_env="TOKENROUTER_API_KEY",
        credential_url="https://www.tokenrouter.com/",
        credential_attr="tokenrouter_api_key",
        default_base_url=TOKENROUTER_DEFAULT_BASE,
        base_url_attr="tokenrouter_base_url",
        proxy_attr="tokenrouter_proxy",
        group="gateway",
    ),
    "nararoute": ProviderDescriptor(
        provider_id="nararoute",
        display_name="NaraRoute",
        credential_env="NARAROUTE_API_KEY",
        credential_url="https://router.bynara.id/keys",
        credential_attr="nararoute_api_key",
        default_base_url=NARAROUTE_DEFAULT_BASE,
        base_url_attr="nararoute_base_url",
        proxy_attr="nararoute_proxy",
        group="gateway",
    ),
    "hypercharm": ProviderDescriptor(
        provider_id="hypercharm",
        display_name="HyperCharm",
        credential_env="HYPERCHARM_API_KEY",
        credential_url="https://hyper.charm.land",
        credential_attr="hypercharm_api_key",
        default_base_url=HYPERCHARM_DEFAULT_BASE,
        base_url_attr="hypercharm_base_url",
        proxy_attr="hypercharm_proxy",
        group="gateway",
    ),
    "bai": ProviderDescriptor(
        provider_id="bai",
        display_name="B.AI",
        credential_env="BAI_API_KEY",
        credential_url="https://chat.b.ai/key",
        credential_attr="bai_api_key",
        default_base_url=BAI_DEFAULT_BASE,
        base_url_attr="bai_base_url",
        proxy_attr="bai_proxy",
        group="gateway",
    ),
    "inferhub": ProviderDescriptor(
        provider_id="inferhub",
        display_name="InferHub",
        credential_env="INFERHUB_API_KEY",
        credential_url="https://inferhub.dev/dashboard",
        credential_attr="inferhub_api_key",
        default_base_url=INFERHUB_DEFAULT_BASE,
        base_url_attr="inferhub_base_url",
        proxy_attr="inferhub_proxy",
        group="gateway",
    ),
    "xai": ProviderDescriptor(
        provider_id="xai",
        media_surfaces=(image_generation_surface(), image_edit_surface()),
        display_name="xAI (Grok)",
        credential_env="XAI_API_KEY",
        credential_url="https://console.x.ai/team/default/api-keys",
        credential_attr="xai_api_key",
        default_base_url=XAI_DEFAULT_BASE,
        proxy_attr="xai_proxy",
        group="direct",
    ),
    "together": ProviderDescriptor(
        provider_id="together",
        media_surfaces=(
            image_generation_surface(),
            speech_surface(formats=("mp3", "wav", "raw")),
            transcription_surface(),
        ),
        display_name="Together AI",
        credential_env="TOGETHER_API_KEY",
        credential_url="https://api.together.ai/settings/api-keys",
        credential_attr="together_api_key",
        default_base_url=TOGETHER_DEFAULT_BASE,
        proxy_attr="together_proxy",
        group="inference",
    ),
    "deepinfra": ProviderDescriptor(
        provider_id="deepinfra",
        media_surfaces=(
            image_generation_surface(),
            transcription_surface(),
            translation_surface(),
            # Video create is JSON only (``seconds`` an integer); the file is
            # served at videos/{id}/content, which takes ``variant``.
            *video_surfaces(
                content="videos/{id}/content",
                encoding=MEDIA_ENCODING_JSON,
                content_query=("variant",),
            ),
        ),
        display_name="DeepInfra",
        credential_env="DEEPINFRA_API_KEY",
        credential_url="https://deepinfra.com/dash/api_keys",
        credential_attr="deepinfra_api_key",
        default_base_url=DEEPINFRA_DEFAULT_BASE,
        proxy_attr="deepinfra_proxy",
        group="inference",
    ),
    "siliconflow": ProviderDescriptor(
        provider_id="siliconflow",
        media_surfaces=(
            image_generation_surface(),
            speech_surface(),
            transcription_surface(),
        ),
        display_name="SiliconFlow",
        credential_env="SILICONFLOW_API_KEY",
        credential_url="https://cloud.siliconflow.com/account/ak",
        credential_attr="siliconflow_api_key",
        default_base_url=SILICONFLOW_DEFAULT_BASE,
        proxy_attr="siliconflow_proxy",
        group="inference",
    ),
    "nebius": ProviderDescriptor(
        provider_id="nebius",
        display_name="Nebius Token Factory",
        credential_env="NEBIUS_API_KEY",
        credential_url="https://tokenfactory.nebius.com/project/api-keys",
        credential_attr="nebius_api_key",
        default_base_url=NEBIUS_DEFAULT_BASE,
        proxy_attr="nebius_proxy",
        group="inference",
    ),
    "chutes": ProviderDescriptor(
        provider_id="chutes",
        display_name="Chutes",
        credential_env="CHUTES_API_KEY",
        credential_url="https://chutes.ai/docs/getting-started/authentication",
        credential_attr="chutes_api_key",
        default_base_url=CHUTES_DEFAULT_BASE,
        proxy_attr="chutes_proxy",
        group="inference",
    ),
    "featherless": ProviderDescriptor(
        provider_id="featherless",
        display_name="Featherless AI",
        credential_env="FEATHERLESS_API_KEY",
        credential_url="https://featherless.ai/account/api-keys",
        credential_attr="featherless_api_key",
        default_base_url=FEATHERLESS_DEFAULT_BASE,
        proxy_attr="featherless_proxy",
        group="inference",
    ),
    "alibaba_coding": ProviderDescriptor(
        image_token_family="qwen",
        provider_id="alibaba_coding",
        display_name="Alibaba Coding Plan (International)",
        credential_env="ALIBABA_CODING_API_KEY",
        credential_url="https://bailian.console.alibabacloud.com/",
        credential_attr="alibaba_coding_api_key",
        default_base_url=ALIBABA_CODING_DEFAULT_BASE,
        base_url_attr="alibaba_coding_base_url",
        proxy_attr="alibaba_coding_proxy",
        group="subscription",
    ),
    "alibaba_coding_cn": ProviderDescriptor(
        image_token_family="qwen",
        provider_id="alibaba_coding_cn",
        display_name="Alibaba Coding Plan (China)",
        credential_env="ALIBABA_CODING_CN_API_KEY",
        credential_url="https://bailian.console.aliyun.com/",
        credential_attr="alibaba_coding_cn_api_key",
        default_base_url=ALIBABA_CODING_CN_DEFAULT_BASE,
        base_url_attr="alibaba_coding_cn_base_url",
        proxy_attr="alibaba_coding_cn_proxy",
        group="subscription",
    ),
    "alibaba": ProviderDescriptor(
        image_token_family="qwen",
        provider_id="alibaba",
        display_name="Alibaba Token Plan (International)",
        credential_env="ALIBABA_API_KEY",
        credential_url="https://bailian.console.alibabacloud.com/",
        credential_attr="alibaba_api_key",
        default_base_url=ALIBABA_DEFAULT_BASE,
        base_url_attr="alibaba_base_url",
        proxy_attr="alibaba_proxy",
        group="direct",
    ),
    "alibaba_cn": ProviderDescriptor(
        image_token_family="qwen",
        provider_id="alibaba_cn",
        display_name="Alibaba Token Plan (China)",
        credential_env="ALIBABA_CN_API_KEY",
        credential_url="https://bailian.console.aliyun.com/",
        credential_attr="alibaba_cn_api_key",
        default_base_url=ALIBABA_CN_DEFAULT_BASE,
        base_url_attr="alibaba_cn_base_url",
        proxy_attr="alibaba_cn_proxy",
        group="direct",
    ),
    "ollama_cloud": ProviderDescriptor(
        provider_id="ollama_cloud",
        display_name="Ollama Cloud",
        credential_env="OLLAMA_API_KEY",
        credential_url="https://ollama.com/settings/keys",
        credential_attr="ollama_api_key",
        default_base_url=OLLAMA_CLOUD_DEFAULT_BASE,
        proxy_attr="ollama_cloud_proxy",
        group="inference",
    ),
    "lmstudio": ProviderDescriptor(
        provider_id="lmstudio",
        display_name="LM Studio",
        static_credential="lm-studio",
        default_base_url=LMSTUDIO_DEFAULT_BASE,
        base_url_attr="lm_studio_base_url",
        proxy_attr="lmstudio_proxy",
        local=True,
        group="local",
    ),
    "llamacpp": ProviderDescriptor(
        provider_id="llamacpp",
        display_name="llama.cpp",
        static_credential="llamacpp",
        default_base_url=LLAMACPP_DEFAULT_BASE,
        base_url_attr="llamacpp_base_url",
        proxy_attr="llamacpp_proxy",
        local=True,
        group="local",
    ),
    "ollama": ProviderDescriptor(
        provider_id="ollama",
        display_name="Ollama",
        static_credential="ollama",
        default_base_url=OLLAMA_DEFAULT_BASE,
        base_url_attr="ollama_base_url",
        local=True,
        group="local",
    ),
}

# Key order:
# NVIDIA NIM first (README default), DeepSeek fourth, OpenCode gateways adjacent,
# Vercel / Hugging Face / Cohere / GitHub Models follow gateway-style remotes,
# then cloud gateways, Ollama Cloud, and local providers per project plan
# (github.com/cheahjs/free-llm-api-resources Free Providers TOC as rough guide
# beyond fixed slots).
# ``SUPPORTED_PROVIDER_IDS`` inherits this insertion order for UI and error-message listing.
SUPPORTED_PROVIDER_IDS: tuple[str, ...] = tuple(PROVIDER_CATALOG.keys())

if len(set(SUPPORTED_PROVIDER_IDS)) != len(SUPPORTED_PROVIDER_IDS):
    raise AssertionError("Duplicate provider ids in PROVIDER_CATALOG key order")


#: Settings attributes that hold a secret but belong to no provider descriptor.
_EXTRA_CREDENTIAL_ATTRS: tuple[str, ...] = (
    "anthropic_auth_token",
    "exa_api_key",
    "tavily_api_key",
    "brave_search_api_key",
    "jina_api_key",
    "serper_api_key",
    "firecrawl_api_key",
    "linkup_api_key",
    "perplexity_search_api_key",
    "parallel_api_key",
    "searchapi_api_key",
    "serpapi_api_key",
    "ollama_search_api_key",
    "context7_api_key",
    "deepseek_search_api_key",
)


def configured_credential_values(settings: object) -> tuple[str, ...]:
    """Every non-empty credential this configuration carries, deduplicated.

    Used by the wire-body redactor, which hashes them and keeps only the
    digests: a value equal to a key this proxy is configured with is a
    credential whatever key it arrives under and whatever shape it has, and
    shape rules alone can never cover a custom provider's key.

    Duck-typed rather than typed against ``Settings`` so this module keeps
    importing nothing. Anything unreadable or non-string is skipped: a
    redaction helper must never be the reason a request fails.
    """
    attrs = [
        descriptor.credential_attr
        for descriptor in PROVIDER_CATALOG.values()
        if descriptor.credential_attr
    ]
    attrs.extend(_EXTRA_CREDENTIAL_ATTRS)
    found: list[str] = []
    seen: set[str] = set()
    for attr in attrs:
        value = getattr(settings, attr, None)
        if isinstance(value, str) and value.strip() and value not in seen:
            seen.add(value)
            found.append(value)
    return tuple(found)
