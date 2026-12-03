//! Native Rust HTTP/SSE data-plane gateway (`MCC_RUST_DATA_PLANE=1`).
//!
//! Handles `/v1/messages/count_tokens`, `/v1/models`, and `/v1/{messages,chat/completions,responses}`
//! natively using `mcc-wire`, `mcc-route`, `mcc-sqlite`, and `reqwest`, while safely delegating
//! Python-only features (websearch server tools, expired OAuth refresh, unconfigured routes) to
//! the supervised internal Python backend.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Request, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use bytes::Bytes;
use futures_util::StreamExt;
use mcc_core::snapshot::{
    CredentialSlotSnapshot, ModelMetaSnapshot, ProviderSnapshot, RuntimeSnapshot,
};
use mcc_route::prompt_cache::{
    apply_anthropic_prompt_cache_lifetime, apply_chat_prompt_cache_lifetime,
    apply_gemini_prompt_cache_lifetime, apply_responses_prompt_cache_lifetime,
    choose_prompt_cache_lifetime, prompt_cache_family_for_surface, resolve_prompt_cache_ask,
    strip_cache_control,
};
use mcc_route::reasoning_gating::{
    OutputTokenLimits, ReasoningControl, ReasoningDialect, ReasoningEffort, adapt_reasoning_policy,
    resolve_max_output_tokens,
};
use mcc_route::recovery::{
    RecoveryActionPlan, RecoveryContext, apply_anthropic_structured_output_fallback,
    apply_chat_structured_output_fallback, apply_manual_thinking_fallback,
    classify_recovery_complaint, render_response_format_instruction,
};
use mcc_route::{
    ExecutionFailure, FailureKind, RotatingAttemptPlanner, RouteRequest, classify_provider_failure,
    resolve_route_plan_with_harness,
};
use mcc_sqlite::store::RouteAttemptInput;
use mcc_wire::anthropic::{
    AnthropicToOpenAIChatOptions, AnthropicToOpenAIChatStream, MIN_TOOL_NAME_MAX_LENGTH,
    OPENAI_TOOL_NAME_MAX_LENGTH, OpenAIToolNameCodec, ReasoningReplayMode, anthropic_error_payload,
    anthropic_message_to_openai_chat, anthropic_request_to_openai_chat_with_codec,
};
use mcc_wire::gemini::{
    GeminiStreamAssembler, anthropic_request_to_gemini, apply_gemini_request_quirks,
    apply_native_gemini_thought_signatures, gemini_response_to_anthropic,
};
use mcc_wire::openai_chat::{
    ChatCompletionsStreamAssembler, openai_chat_response_to_anthropic_with_codec,
    try_openai_chat_request_to_anthropic,
};
use mcc_wire::openai_responses::{
    AnthropicToOpenAIResponsesStream, ResponsesStreamAssembler,
    anthropic_message_to_openai_responses_with_tools,
    anthropic_request_to_openai_responses_with_codec,
    openai_responses_response_to_anthropic_with_codec, try_openai_responses_request_to_anthropic,
};
use mcc_wire::sse::{
    AnthropicStreamLedger, IncrementalSseParser, SseEvent, format_anthropic_sse,
    serialize_sse_event,
};
use mcc_wire::tokens::get_token_count_with_family_name;
use mcc_wire::{RecoveryHoldbackBuffer, TokenCountRequest};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use crate::auth::{require_loopback_admin, verify_proxy_auth};
use crate::health::{
    RUST_DATA_PLANE_HEADER, RUST_GATEWAY_HEADER, attach_gateway_headers, health_get, health_probe,
    new_request_id, post_door_probe, root_get, root_probe,
};
use crate::learned_facts::{ModelLearnedFacts, RecordFactParams};
use crate::optimizations::{
    apply_tool_result_trimming, build_optimization_anthropic_message,
    build_optimization_anthropic_sse, detect_early_optimization,
};
use crate::proxy_fallback::{
    admin_asset, admin_design_asset, admin_image, admin_index, fallback_proxy_handler,
    forward_raw_post_to_backend, forward_to_backend,
};
use crate::runtime_policy::{
    MarketplaceChoice, ProviderRateLimiterRegistry, RouteHealthRegistry, apply_cache_affinity,
    format_marketplace_402_message, image_token_family_for_provider, resolve_cache_affinity_digest,
    resolve_cache_affinity_mode, resolve_marketplace_choice,
};
use crate::snapshot_watch::{LiveSnapshotState, OverrideParams, SharedSnapshot};
use crate::telemetry::{
    CostUsageInput, InFlightAttemptUpdate, InFlightEntry, InFlightRegistry, TelemetryRecordParams,
    TelemetryRecorder, build_request_record, compute_cost_usd_with_split,
    extract_anthropic_output_summary, extract_cache_write_split, extract_captured_images,
    extract_client_meta_with_settings, extract_input_text_summary, extract_request_params_json,
    now_unix_seconds,
};
use crate::upstream::{
    UpstreamClientPool, UpstreamErrorBody, decode_wire_bytes, encode_chatgpt_request_body,
    read_upstream_error_body,
};

const NO_THINKING_PREFIX: &str = "claude-3-freecc-no-thinking/";
const DISCOVERED_MODEL_CREATED_AT: &str = "1970-01-01T00:00:00Z";
const DEFAULT_DISTRIBUTION: &str = "my-claude-code";

const SUPPORTED_CLAUDE_MODELS: [(&str, &str, &str); 10] = [
    (
        "claude-mythos-5.1",
        "Claude Mythos 5.1",
        "2026-06-09T00:00:00Z",
    ),
    ("claude-mythos-5", "Claude Mythos 5", "2026-06-09T00:00:00Z"),
    ("claude-fable-5", "Claude Fable 5", "2026-06-09T00:00:00Z"),
    (
        "claude-opus-4-20250514",
        "Claude Opus 4",
        "2025-05-14T00:00:00Z",
    ),
    (
        "claude-sonnet-4-20250514",
        "Claude Sonnet 4",
        "2025-05-14T00:00:00Z",
    ),
    (
        "claude-haiku-4-20250514",
        "Claude Haiku 4",
        "2025-05-14T00:00:00Z",
    ),
    (
        "claude-3-opus-20240229",
        "Claude 3 Opus",
        "2024-02-29T00:00:00Z",
    ),
    (
        "claude-3-5-sonnet-20241022",
        "Claude 3.5 Sonnet",
        "2024-10-22T00:00:00Z",
    ),
    (
        "claude-3-haiku-20240307",
        "Claude 3 Haiku",
        "2024-03-07T00:00:00Z",
    ),
    (
        "claude-3-5-haiku-20241022",
        "Claude 3.5 Haiku",
        "2024-10-22T00:00:00Z",
    ),
];

const TIER_SPECS: [(&str, &str, &str, bool); 6] = [
    ("cyber", "Cyber", "mythos", true),
    ("best", "Best", "fable", true),
    ("good", "Good", "opus", true),
    ("medium", "Medium", "sonnet", true),
    ("cheap", "Cheap", "haiku", true),
    ("vision", "Vision", "vision", false),
];

/// Shared gateway state accessible across Axum handlers.
pub struct GatewayState {
    pub snapshot: SharedSnapshot,
    pub upstream_pool: UpstreamClientPool,
    pub backend_url: Option<String>,
    pub backend_client: reqwest::Client,
    pub backend_ready: Arc<AtomicBool>,
    pub spawned_backend: bool,
    pub static_dir: Option<PathBuf>,
    pub telemetry: TelemetryRecorder,
    pub inflight: InFlightRegistry,
    pub route_health: Arc<Mutex<RouteHealthRegistry>>,
    pub rate_limiters: Arc<ProviderRateLimiterRegistry>,
    pub start_time: Instant,
}

impl GatewayState {
    pub fn new(
        snapshot: SharedSnapshot,
        backend_url: Option<String>,
        spawned_backend: bool,
        static_dir: Option<PathBuf>,
        db_path: Option<PathBuf>,
    ) -> Self {
        let initial_ready = backend_url.is_none();
        let backend_client = reqwest::Client::builder()
            .no_proxy()
            .build()
            .expect("default loopback backend client");
        Self {
            snapshot,
            upstream_pool: UpstreamClientPool::new(),
            backend_url,
            backend_client,
            backend_ready: Arc::new(AtomicBool::new(initial_ready)),
            spawned_backend,
            static_dir,
            telemetry: TelemetryRecorder::new(db_path),
            inflight: InFlightRegistry::new(),
            route_health: Arc::new(Mutex::new(RouteHealthRegistry::new())),
            rate_limiters: Arc::new(ProviderRateLimiterRegistry::new()),
            start_time: Instant::now(),
        }
    }
}

/// Build the Axum router for `mcc-proxy`.
pub fn build_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/", get(root_get).head(root_probe).options(root_probe))
        .route(
            "/health",
            get(health_get).head(health_probe).options(health_probe),
        )
        .route("/_internal/snapshot", post(internal_snapshot_update))
        .route("/admin", get(admin_index))
        .route("/admin/assets/{filename}", get(admin_asset))
        .route("/admin/designs/{filename}", get(admin_design_asset))
        .route("/admin/img/{filename}", get(admin_image))
        .route(
            "/admin/api/requests/in-flight",
            get(admin_requests_inflight),
        )
        .route(
            "/v1/messages/count_tokens",
            post(count_tokens)
                .head(post_door_probe)
                .options(post_door_probe),
        )
        .route("/v1/models", get(list_models))
        .route(
            "/v1/messages",
            post(create_messages)
                .head(post_door_probe)
                .options(post_door_probe),
        )
        .route(
            "/v1/chat/completions",
            post(create_chat_completions)
                .head(post_door_probe)
                .options(post_door_probe),
        )
        .route(
            "/v1/responses",
            post(create_responses)
                .head(post_door_probe)
                .options(post_door_probe),
        )
        .fallback(any(fallback_proxy_handler))
        .layer(DefaultBodyLimit::max(128 * 1024 * 1024))
        .with_state(state)
}

async fn internal_snapshot_update(
    State(state): State<Arc<GatewayState>>,
    axum::extract::ConnectInfo(peer): axum::extract::ConnectInfo<std::net::SocketAddr>,
    Json(snapshot): Json<RuntimeSnapshot>,
) -> Response {
    if !peer.ip().to_canonical().is_loopback() {
        return (
            StatusCode::FORBIDDEN,
            Json(json!({ "detail": "Internal snapshot endpoint is loopback-only" })),
        )
            .into_response();
    }
    match state.snapshot.apply_snapshot(snapshot) {
        Ok(generation_id) => {
            if let Some(snap) = state.snapshot.current().snapshot.as_ref()
                && !snap.config_dir.trim().is_empty()
            {
                let db_path = PathBuf::from(&snap.config_dir).join("requests.db");
                let _ = state.telemetry.ensure_open(&db_path);
            }
            (
                StatusCode::OK,
                Json(json!({ "ok": true, "generation_id": generation_id })),
            )
                .into_response()
        }
        Err(err) => (
            StatusCode::BAD_REQUEST,
            Json(json!({ "detail": format!("{err:#}") })),
        )
            .into_response(),
    }
}

async fn count_tokens(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
    body_bytes: Bytes,
) -> Response {
    let request_id = new_request_id();
    let live = state.snapshot.current();
    let expected_sha256 = live
        .snapshot
        .as_ref()
        .and_then(|s| s.server.inbound_auth_token_sha256.as_deref());
    if let Err(err) = verify_proxy_auth(expected_sha256, &headers, uri.query()) {
        return err.into_response_for_path("/v1/messages/count_tokens", &request_id);
    }

    let raw_val: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(err) => {
            return door_error_response(
                WireDoor::Messages,
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("Invalid count_tokens request: {err}"),
                &request_id,
            );
        }
    };
    let req: TokenCountRequest = match serde_json::from_value(raw_val.clone()) {
        Ok(parsed) => parsed,
        Err(err) => {
            return door_error_response(
                WireDoor::Messages,
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("Invalid count_tokens request: {err}"),
                &request_id,
            );
        }
    };
    if req.messages.is_empty() {
        return door_error_response(
            WireDoor::Messages,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages cannot be empty",
            &request_id,
        );
    }

    let resolved_image_family: Option<String> = live.snapshot.as_ref().and_then(|snap| {
        let raw_model = raw_val
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let tier_or_model = raw_model
            .strip_prefix(NO_THINKING_PREFIX)
            .unwrap_or(raw_model)
            .to_string();
        let meta =
            extract_client_meta_with_settings(&headers, Some(&raw_val), Some(&snap.settings));
        let plan = resolve_route_plan_with_harness(
            snap,
            &RouteRequest {
                tier_or_model,
                model_overrides: live.model_overrides.clone(),
            },
            meta.harness.as_deref(),
        );
        let cand = plan.active_candidates.first()?;
        let provider = live.providers_by_id.get(&cand.provider_id)?;
        image_token_family_for_provider(provider).map(str::to_string)
    });

    let input_tokens = get_token_count_with_family_name(
        &req.messages,
        req.system.as_ref(),
        req.tools.as_deref(),
        resolved_image_family.as_deref(),
    );
    let mut resp = (
        StatusCode::OK,
        Json(json!({ "input_tokens": input_tokens })),
    )
        .into_response();
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}

async fn admin_requests_inflight(
    State(state): State<Arc<GatewayState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    if let Err((status, body)) = require_loopback_admin(Some(peer), &headers) {
        return (status, body).into_response();
    }
    let live = state.snapshot.current();
    let inflight_enabled = live
        .snapshot
        .as_ref()
        .is_none_or(|s| s.settings.request_inflight_enabled);
    if !inflight_enabled {
        return (StatusCode::OK, Json(json!({ "enabled": false }))).into_response();
    }

    let limit = uri
        .query()
        .and_then(|q| {
            q.split('&').find_map(|pair| {
                pair.strip_prefix("limit=")
                    .and_then(|v| v.parse::<usize>().ok())
            })
        })
        .unwrap_or(200)
        .max(1);

    let mut rows = state.inflight.rows_json();
    let mut seen_ids: HashSet<String> = rows
        .iter()
        .filter_map(|r| r.get("id").and_then(Value::as_str).map(str::to_string))
        .collect();
    let mut reaped = 0u64;

    if let Some(ref backend_url) = state.backend_url {
        let pq = uri
            .path_and_query()
            .map(|p| p.as_str())
            .unwrap_or("/admin/api/requests/in-flight");
        let url = format!("{}{pq}", backend_url.trim_end_matches('/'));
        if let Ok(resp) = state
            .backend_client
            .get(&url)
            .timeout(Duration::from_secs(3))
            .send()
            .await
            && let Ok(bytes) = resp.bytes().await
            && let Ok(val) = serde_json::from_slice::<Value>(&bytes)
        {
            if let Some(r) = val.get("reaped").and_then(Value::as_u64) {
                reaped = r;
            }
            if let Some(backend_rows) = val.get("rows").and_then(Value::as_array) {
                for row in backend_rows {
                    let id = row.get("id").and_then(Value::as_str).unwrap_or("");
                    if id.is_empty() || seen_ids.insert(id.to_string()) {
                        rows.push(row.clone());
                    }
                }
            }
        }
    }

    let total = rows.len();
    let truncated = total > limit;
    rows.truncate(limit);
    (
        StatusCode::OK,
        Json(json!({
            "enabled": true,
            "total": total,
            "shown": rows.len(),
            "truncated": truncated,
            "reaped": reaped,
            "rows": rows,
        })),
    )
        .into_response()
}

async fn list_models(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
    req: Request<Body>,
) -> Response {
    let request_id = new_request_id();
    let live = state.snapshot.current();
    let expected_sha256 = live
        .snapshot
        .as_ref()
        .and_then(|s| s.server.inbound_auth_token_sha256.as_deref());
    if let Err(err) = verify_proxy_auth(expected_sha256, &headers, uri.query()) {
        return err.into_response_for_path("/v1/models", &request_id);
    }

    let Some(snap) = live.snapshot.as_ref() else {
        if state.backend_url.is_some() {
            return forward_to_backend(&state, req).await;
        }
        return (
            StatusCode::OK,
            Json(build_snapshot_models_list(&live, None)),
        )
            .into_response();
    };

    let has_non_key_query = uri.query().is_some_and(|q| {
        q.split('&')
            .filter(|part| !part.is_empty())
            .any(|part| !part.starts_with("key="))
    });
    let has_cached_models = snap.providers.iter().any(|p| !p.models.is_empty());
    if (!has_cached_models || has_non_key_query) && state.backend_url.is_some() {
        return forward_to_backend(&state, req).await;
    }

    let payload = build_snapshot_models_list(&live, Some(snap));
    let mut resp = (StatusCode::OK, Json(payload)).into_response();
    if let Ok(val) = HeaderValue::from_str(&request_id) {
        resp.headers_mut().insert("x-request-id", val);
    }
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}

fn model_metadata_json(meta: Option<&ModelMetaSnapshot>) -> Value {
    let Some(m) = meta else {
        return Value::Null;
    };
    let reasoning_val = match &m.reasoning {
        None => Value::Null,
        Some(r) => json!({
            "can_reason": r.can_reason,
            "supports_effort_control": r.supports_effort_control,
            "supports_toggle_control": r.supports_toggle_control,
            "supports_budget_control": r.supports_budget_control,
            "supported_efforts": r.supported_efforts,
            "mandatory": r.mandatory,
            "default_enabled": r.default_enabled,
        }),
    };
    json!({
        "context_length": m.context_length,
        "max_output_tokens": m.max_output_tokens,
        "supports_vision": m.supports_vision,
        "supports_tool_calls": m.supports_tool_calls,
        "reasoning": reasoning_val,
        "input_price": m.input_price,
        "output_price": m.output_price,
        "cache_read_price": m.cache_read_price,
        "cache_write_price": m.cache_write_price,
        "supported_parameters": m.supported_parameters,
        "default_parameters": m.default_parameters,
    })
}

fn gateway_model_id_for_ref(model_ref: &str) -> String {
    format!("anthropic/{model_ref}")
}

fn no_thinking_gateway_model_id_for_ref(model_ref: &str) -> String {
    format!("{NO_THINKING_PREFIX}{model_ref}")
}

fn tier_primary_ref(snap: &RuntimeSnapshot, tier: &str) -> Option<String> {
    if tier == "vision" {
        return snap
            .routes
            .rails
            .get("model_vision")
            .or_else(|| snap.routes.rails.get("vision"))
            .and_then(|v| v.first())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
    }
    let rail_key = format!("model_{tier}");
    snap.routes
        .rails
        .get(&rail_key)
        .or_else(|| snap.routes.rails.get(tier))
        .and_then(|v| v.first())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .or_else(|| {
            (!snap.routes.default_model.trim().is_empty())
                .then(|| snap.routes.default_model.trim().to_string())
        })
}

fn build_snapshot_models_list(
    live: &LiveSnapshotState,
    snapshot: Option<&RuntimeSnapshot>,
) -> Value {
    let mut models: Vec<Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    // 1. Tier aliases (`mcc/*` + `anthropic/mcc/*`) mirror Python leading entries when metadata present,
    //    followed by configured refs and discovered models. Wait: existing R5 parity puts configured -> discovered -> aliases -> tiers,
    //    so keep stable ordering while populating real metadata & display names!
    if let Some(snap) = snapshot {
        // Configured refs from routes
        let mut configured_refs: Vec<String> = Vec::new();
        if !snap.routes.default_model.trim().is_empty() {
            configured_refs.push(snap.routes.default_model.trim().to_string());
        }
        for rail_refs in snap.routes.rails.values() {
            for r in rail_refs {
                let t = r.trim();
                if !t.is_empty() && !configured_refs.iter().any(|x| x == t) {
                    configured_refs.push(t.to_string());
                }
            }
        }
        for model_ref in configured_refs {
            if !live.visibility.is_visible(&model_ref) {
                continue;
            }
            push_model_variants(&mut models, &mut seen, &model_ref, live, false);
        }

        // Cached provider models (connected & enabled providers only, matching Python)
        for provider in &snap.providers {
            if !provider.enabled || !provider.connected {
                continue;
            }
            for model in &provider.models {
                let trimmed = model.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let model_ref = if trimmed.contains('/')
                    && trimmed.starts_with(&format!("{}/", provider.provider_id))
                {
                    trimmed.to_string()
                } else {
                    format!("{}/{}", provider.provider_id, trimmed)
                };
                if !live.visibility.is_visible(&model_ref) {
                    continue;
                }
                push_model_variants(&mut models, &mut seen, &model_ref, live, true);
            }
        }
    }

    // 3. Compatibility Claude protocol aliases (metadata always null matching model_catalog.py:134)
    for (id, display_name, created_at) in SUPPORTED_CLAUDE_MODELS {
        if seen.insert(id.to_string()) {
            models.push(json!({
                "object": "model",
                "created": 0,
                "owned_by": DEFAULT_DISTRIBUTION,
                "created_at": created_at,
                "display_name": display_name,
                "id": id,
                "type": "model",
                "anthropic_family_tier": Value::Null,
                "is_family_default": Value::Null,
                "metadata": Value::Null,
            }));
        }
    }

    // 4. Tier aliases (`mcc/*` + `anthropic/mcc/*`) gated behind `settings.harness_tier_aliases`
    let emit_harness_aliases = snapshot.is_some_and(|s| s.settings.harness_tier_aliases);
    if emit_harness_aliases {
        for (tier, label, family_tier, is_default) in TIER_SPECS {
            let bare = format!("mcc/{tier}");
            let gw = format!("anthropic/{bare}");
            let primary = snapshot.and_then(|s| tier_primary_ref(s, tier));
            let display = match &primary {
                Some(p) => format!("{label} ({p})"),
                None => label.to_string(),
            };
            let tier_meta = live.models_metadata.get(&gw).or_else(|| {
                primary.as_deref().and_then(|p| {
                    live.models_metadata
                        .get(&gateway_model_id_for_ref(p))
                        .or_else(|| live.models_metadata.get(p))
                })
            });
            for (id, fam_default) in [(bare.clone(), is_default), (gw.clone(), false)] {
                if seen.insert(id.clone()) {
                    models.push(json!({
                        "object": "model",
                        "created": 0,
                        "owned_by": DEFAULT_DISTRIBUTION,
                        "created_at": DISCOVERED_MODEL_CREATED_AT,
                        "display_name": display,
                        "id": id,
                        "type": "model",
                        "anthropic_family_tier": family_tier,
                        "is_family_default": fam_default,
                        "metadata": model_metadata_json(tier_meta),
                    }));
                }
            }
            if let Some(snap) = snapshot
                && let Some(harnesses) = snap
                    .harness_tiers
                    .get("harnesses")
                    .and_then(Value::as_object)
            {
                for (harness_id, per_tier) in harnesses {
                    if per_tier.get(tier).is_some() {
                        let h_id = format!("anthropic/mcc/{harness_id}/{tier}");
                        if seen.insert(h_id.clone()) {
                            let h_meta = live.models_metadata.get(&h_id).or(tier_meta);
                            models.push(json!({
                                "object": "model",
                                "created": 0,
                                "owned_by": DEFAULT_DISTRIBUTION,
                                "created_at": DISCOVERED_MODEL_CREATED_AT,
                                "display_name": format!("{label} ({harness_id})"),
                                "id": h_id,
                                "type": "model",
                                "anthropic_family_tier": family_tier,
                                "is_family_default": false,
                                "metadata": model_metadata_json(h_meta),
                            }));
                        }
                    }
                }
            }
        }
    }

    let first_id = models
        .first()
        .and_then(|m| m.get("id"))
        .and_then(Value::as_str)
        .map(str::to_string);
    let last_id = models
        .last()
        .and_then(|m| m.get("id"))
        .and_then(Value::as_str)
        .map(str::to_string);

    json!({
        "object": "list",
        "data": models,
        "first_id": first_id,
        "has_more": false,
        "last_id": last_id,
    })
}

fn push_model_variants(
    models: &mut Vec<Value>,
    seen: &mut HashSet<String>,
    model_ref: &str,
    live: &LiveSnapshotState,
    check_kind: bool,
) {
    let gw_id = gateway_model_id_for_ref(model_ref);
    let meta = live
        .models_metadata
        .get(&gw_id)
        .or_else(|| live.models_metadata.get(model_ref));

    if check_kind
        && let Some(m) = meta
        && !m.kind.is_empty()
        && m.kind != "chat"
    {
        return;
    }

    let supports_thinking = meta
        .and_then(|m| m.reasoning.as_ref())
        .and_then(|r| r.can_reason);

    // Always emit `anthropic/{model_ref}` even when `models_metadata` lacks an entry.
    if supports_thinking != Some(false) && seen.insert(gw_id.clone()) {
        models.push(json!({
            "object": "model",
            "created": 0,
            "owned_by": DEFAULT_DISTRIBUTION,
            "created_at": DISCOVERED_MODEL_CREATED_AT,
            "display_name": model_ref,
            "id": gw_id,
            "type": "model",
            "anthropic_family_tier": Value::Null,
            "is_family_default": Value::Null,
            "metadata": model_metadata_json(meta),
        }));
    }

    let twin = no_thinking_gateway_model_id_for_ref(model_ref);
    let twin_meta = live.models_metadata.get(&twin);
    if seen.insert(twin.clone()) {
        models.push(json!({
            "object": "model",
            "created": 0,
            "owned_by": DEFAULT_DISTRIBUTION,
            "created_at": DISCOVERED_MODEL_CREATED_AT,
            "display_name": format!("{model_ref} (no thinking)"),
            "id": twin,
            "type": "model",
            "anthropic_family_tier": Value::Null,
            "is_family_default": Value::Null,
            "metadata": model_metadata_json(twin_meta),
        }));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WireDoor {
    Messages,
    ChatCompletions,
    Responses,
}

impl WireDoor {
    fn path(self) -> &'static str {
        match self {
            Self::Messages => "/v1/messages",
            Self::ChatCompletions => "/v1/chat/completions",
            Self::Responses => "/v1/responses",
        }
    }

    fn protocol(self) -> &'static str {
        match self {
            Self::Messages => "anthropic",
            Self::ChatCompletions => "openai_chat",
            Self::Responses => "openai_responses",
        }
    }

    fn needs_openai_request_id(self) -> bool {
        matches!(self, Self::ChatCompletions | Self::Responses)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UpstreamDialect {
    Anthropic,
    OpenAiChat,
    OpenAiResponses,
    Gemini,
}

fn is_gemini_provider(provider: &ProviderSnapshot) -> bool {
    provider.provider_type.trim().eq_ignore_ascii_case("gemini")
        || provider.provider_id.trim().eq_ignore_ascii_case("gemini")
}

fn is_gemini_openai_compat(provider: &ProviderSnapshot) -> bool {
    is_gemini_provider(provider)
        && provider
            .base_url
            .trim()
            .trim_end_matches('/')
            .ends_with("/openai")
}

fn detect_upstream_dialect(provider: &ProviderSnapshot) -> UpstreamDialect {
    let ptype = provider.provider_type.trim().to_ascii_lowercase();
    let pid = provider.provider_id.trim().to_ascii_lowercase();
    if matches!(ptype.as_str(), "anthropic" | "anthropic_oauth")
        || matches!(pid.as_str(), "anthropic" | "anthropic_oauth")
    {
        return UpstreamDialect::Anthropic;
    }
    if is_gemini_provider(provider) {
        if is_gemini_openai_compat(provider) {
            return UpstreamDialect::OpenAiChat;
        }
        return UpstreamDialect::Gemini;
    }
    if matches!(ptype.as_str(), "chatgpt_oauth" | "openai_responses")
        || pid == "chatgpt_oauth"
        || provider.base_url.contains("chatgpt.com/backend-api")
    {
        return UpstreamDialect::OpenAiResponses;
    }
    if ptype == "openai" || pid == "openai" {
        let has_oauth = provider.credentials.iter().any(|c| c.kind == "oauth");
        let only_responses = !provider.effective_surfaces.is_empty()
            && provider
                .effective_surfaces
                .iter()
                .all(|s| s.eq_ignore_ascii_case("responses"));
        if has_oauth || only_responses {
            return UpstreamDialect::OpenAiResponses;
        }
    }
    if !provider.effective_surfaces.is_empty()
        && provider
            .effective_surfaces
            .iter()
            .all(|s| s.eq_ignore_ascii_case("responses"))
    {
        return UpstreamDialect::OpenAiResponses;
    }
    UpstreamDialect::OpenAiChat
}

fn is_chatgpt_oauth_provider(provider: &ProviderSnapshot) -> bool {
    provider.provider_id == "chatgpt_oauth"
        || provider.provider_type == "chatgpt_oauth"
        || provider.base_url.contains("chatgpt.com/backend-api")
}

fn requires_python_delegation(provider: &ProviderSnapshot, now_s: f64, has_backend: bool) -> bool {
    let ptype = provider.provider_type.to_ascii_lowercase();
    let pid = provider.provider_id.to_ascii_lowercase();
    if matches!(
        ptype.as_str(),
        "antigravity_oauth" | "vertex" | "azure_openai" | "bedrock"
    ) {
        return true;
    }
    let is_loopback_upstream =
        provider.base_url.contains("127.0.0.1") || provider.base_url.contains("localhost");
    if has_backend
        && !is_loopback_upstream
        && (matches!(
            ptype.as_str(),
            "anthropic_oauth" | "chatgpt_oauth" | "commandcode" | "kimi_coding"
        ) || matches!(
            pid.as_str(),
            "anthropic_oauth" | "chatgpt_oauth" | "commandcode" | "kimi_coding"
        ) || provider
            .credentials
            .iter()
            .any(|c| c.enabled && c.kind == "oauth"))
    {
        return true;
    }
    // If all enabled credentials are OAuth with expired tokens + refresh_token, Python handles PKCE/lockfile refresh.
    let enabled_creds: Vec<&CredentialSlotSnapshot> =
        provider.credentials.iter().filter(|c| c.enabled).collect();
    !enabled_creds.is_empty()
        && enabled_creds.iter().all(|c| {
            c.kind == "oauth"
                && c.refresh_token.as_deref().is_some_and(|r| !r.is_empty())
                && c.expires_at_unix_s
                    .is_some_and(|exp| (exp as f64) <= now_s + 60.0)
        })
}

fn has_python_only_request_features(body: &Value) -> bool {
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        for tool in tools {
            if let Some(t) = tool.get("type").and_then(Value::as_str)
                && (t.starts_with("web_search") || t.starts_with("web_fetch"))
            {
                return true;
            }
        }
    }
    false
}

fn opt_out_to_python(headers: &HeaderMap) -> bool {
    if let Some(val) = headers
        .get("x-mcc-python-fallback")
        .and_then(|v| v.to_str().ok())
        && matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes"
        )
    {
        return true;
    }
    if let Some(val) = headers
        .get(RUST_DATA_PLANE_HEADER)
        .and_then(|v| v.to_str().ok())
        && matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no"
        )
    {
        return true;
    }
    false
}

fn door_error_response(
    door: WireDoor,
    status: StatusCode,
    error_type: &str,
    message: &str,
    request_id: &str,
) -> Response {
    let payload = match door {
        WireDoor::Messages => anthropic_error_payload(error_type, message, Some(request_id)),
        WireDoor::ChatCompletions | WireDoor::Responses => json!({
            "error": {
                "message": mcc_wire::anthropic::redact_sensitive_error_text(message),
                "type": error_type,
                "param": Value::Null,
                "code": Value::Null,
            }
        }),
    };
    let mut resp = (status, Json(payload)).into_response();
    attach_gateway_headers(resp.headers_mut(), request_id);
    if door.needs_openai_request_id()
        && let Ok(val) = HeaderValue::from_str(request_id)
    {
        resp.headers_mut().insert("x-request-id", val);
    }
    resp
}

struct InFlightGuard {
    registry: InFlightRegistry,
    id: String,
    disarmed: bool,
}

impl InFlightGuard {
    fn new(registry: InFlightRegistry, id: String) -> Self {
        Self {
            registry,
            id,
            disarmed: false,
        }
    }

    fn arm_clone(&mut self) -> Self {
        self.disarmed = true;
        Self {
            registry: self.registry.clone(),
            id: self.id.clone(),
            disarmed: false,
        }
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.disarmed {
            self.registry.remove(&self.id);
        }
    }
}

#[derive(Debug, Clone, Default)]
struct AttemptAdaptation {
    clamped_max_tokens: Option<u64>,
    strip_reasoning: bool,
    strip_output_config_effort: bool,
    manual_thinking_budget: Option<u64>,
    max_effort_cap: Option<ReasoningEffort>,
    strip_history_thinking: bool,
    strip_structured_output: bool,
    strip_tool_strict: bool,
    sanitize_tool_schemas: bool,
    cap_tools_count: Option<usize>,
    force_tool_choice_auto: bool,
    strip_prompt_cache_ttl: bool,
    strip_stream_usage: bool,
    applied_reason: Option<String>,
}

impl AttemptAdaptation {
    fn from_facts(facts: &ModelLearnedFacts) -> Self {
        let adaptive_rejected = facts
            .rejected_effort_values
            .get("thinking.type")
            .is_some_and(|vals| vals.contains("adaptive"));
        let strip_output_config_effort = facts.rejected_reasoning_fields.contains("output_config")
            || facts
                .rejected_reasoning_fields
                .contains("output_config.effort");
        let strip_reasoning = facts
            .rejected_reasoning_fields
            .iter()
            .any(|f| f != "output_config" && f != "output_config.effort");
        Self {
            clamped_max_tokens: facts.output_cap,
            strip_reasoning,
            strip_output_config_effort,
            manual_thinking_budget: adaptive_rejected.then_some(1024),
            max_effort_cap: None,
            strip_history_thinking: facts.history_thinking_rejected,
            strip_structured_output: facts.structured_output_unsupported,
            strip_tool_strict: false,
            sanitize_tool_schemas: false,
            cap_tools_count: facts.responses_tools_max_count,
            force_tool_choice_auto: facts.responses_tool_choice_auto_only,
            strip_prompt_cache_ttl: false,
            strip_stream_usage: facts.stream_usage_unsupported,
            applied_reason: None,
        }
    }
}

fn dialect_surface_name(dialect: UpstreamDialect) -> &'static str {
    match dialect {
        UpstreamDialect::Anthropic => "messages",
        UpstreamDialect::OpenAiChat => "chat_completions",
        UpstreamDialect::OpenAiResponses => "responses",
        UpstreamDialect::Gemini => "gemini",
    }
}

fn surface_str_to_dialect(raw: &str) -> Option<UpstreamDialect> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "messages" | "anthropic" | "anthropic_messages" => Some(UpstreamDialect::Anthropic),
        "responses" | "openai_responses" => Some(UpstreamDialect::OpenAiResponses),
        "chat" | "chat_completions" | "openai_chat" => Some(UpstreamDialect::OpenAiChat),
        "gemini" => Some(UpstreamDialect::Gemini),
        _ => None,
    }
}

fn resolve_candidate_dialects(
    provider: &ProviderSnapshot,
    overrides: &OverrideParams,
    harness_surface: Option<&str>,
    facts: &ModelLearnedFacts,
    door: WireDoor,
    meta: Option<&ModelMetaSnapshot>,
) -> Vec<UpstreamDialect> {
    let default_dialect = detect_upstream_dialect(provider);
    if matches!(
        default_dialect,
        UpstreamDialect::Anthropic | UpstreamDialect::Gemini
    ) {
        return vec![default_dialect];
    }

    let mut ordered: Vec<UpstreamDialect> = Vec::new();
    let mut push_if_valid = |d: UpstreamDialect| {
        if !ordered.contains(&d) {
            ordered.push(d);
        }
    };

    if !overrides.clear_response_surface
        && let Some(ref ov_s) = overrides.response_surface
        && let Some(d) = surface_str_to_dialect(ov_s)
    {
        return vec![d];
    }

    let effective_pref = harness_surface
        .or_else(|| {
            (!overrides.clear_preferred_surface)
                .then_some(overrides.preferred_surface.as_deref())
                .flatten()
        })
        .or(provider.preferred_surface.as_deref());
    if let Some(pref_s) = effective_pref
        && let Some(d) = surface_str_to_dialect(pref_s)
        && !facts.refused_surfaces.contains(dialect_surface_name(d))
    {
        push_if_valid(d);
    }

    if let Some(ref learned_s) = facts.response_surface
        && let Some(d) = surface_str_to_dialect(learned_s)
        && !facts.refused_surfaces.contains(dialect_surface_name(d))
    {
        push_if_valid(d);
    }

    if let Some(m) = meta {
        let mut declared: Vec<UpstreamDialect> = m
            .declared_surfaces
            .iter()
            .filter_map(|s| surface_str_to_dialect(s))
            .collect();
        // Order matching client door family when multiple declared surfaces exist
        let door_pref = match door {
            WireDoor::Messages => UpstreamDialect::Anthropic,
            WireDoor::Responses => UpstreamDialect::OpenAiResponses,
            WireDoor::ChatCompletions => UpstreamDialect::OpenAiChat,
        };
        if declared.contains(&door_pref)
            && !facts
                .refused_surfaces
                .contains(dialect_surface_name(door_pref))
        {
            push_if_valid(door_pref);
        }
        for d in declared.drain(..) {
            if !facts.refused_surfaces.contains(dialect_surface_name(d)) {
                push_if_valid(d);
            }
        }
    }

    for s in &provider.effective_surfaces {
        if let Some(d) = surface_str_to_dialect(s)
            && !facts.refused_surfaces.contains(dialect_surface_name(d))
        {
            push_if_valid(d);
        }
    }

    push_if_valid(default_dialect);
    ordered
}

fn infer_reasoning_control(
    canonical_anthropic: &Value,
    raw_door_body: &Value,
    no_thinking: bool,
    overrides: &OverrideParams,
    settings: &mcc_core::snapshot::SettingsSnapshot,
    tier_hint: Option<&str>,
) -> ReasoningControl {
    if no_thinking {
        return ReasoningControl {
            enabled: false,
            effort: None,
            budget_tokens: None,
        };
    }

    let tier_pref = match tier_hint {
        Some("cyber") | Some("mythos") => Some(settings.reasoning_mythos.as_str()),
        Some("best") | Some("fable") => Some(settings.reasoning_fable.as_str()),
        Some("good") | Some("opus") => Some(settings.reasoning_opus.as_str()),
        Some("medium") | Some("sonnet") => Some(settings.reasoning_sonnet.as_str()),
        Some("cheap") | Some("haiku") => Some(settings.reasoning_haiku.as_str()),
        _ => None,
    };

    let effective_pref = overrides
        .reasoning_preference
        .as_deref()
        .or(tier_pref)
        .unwrap_or("inherit");

    if effective_pref == "off" {
        return ReasoningControl {
            enabled: false,
            effort: None,
            budget_tokens: None,
        };
    }

    if let Some(thinking) = canonical_anthropic
        .get("thinking")
        .and_then(Value::as_object)
    {
        let ty = thinking.get("type").and_then(Value::as_str).unwrap_or("");
        if ty == "disabled" {
            return ReasoningControl {
                enabled: false,
                effort: None,
                budget_tokens: None,
            };
        }
        let budget = thinking.get("budget_tokens").and_then(Value::as_u64);
        let effort = canonical_anthropic
            .get("output_config")
            .and_then(|o| o.get("effort"))
            .and_then(Value::as_str)
            .and_then(ReasoningEffort::from_str_lossy)
            .or_else(|| ReasoningEffort::from_str_lossy(effective_pref));
        return ReasoningControl {
            enabled: true,
            effort,
            budget_tokens: budget,
        };
    }

    if let Some(eff_str) = raw_door_body
        .get("reasoning_effort")
        .or_else(|| raw_door_body.get("reasoning").and_then(|r| r.get("effort")))
        .and_then(Value::as_str)
        && let Some(eff) = ReasoningEffort::from_str_lossy(eff_str)
    {
        return ReasoningControl {
            enabled: !matches!(eff, ReasoningEffort::Off | ReasoningEffort::None),
            effort: Some(eff),
            budget_tokens: None,
        };
    }

    if let Some(eff) = ReasoningEffort::from_str_lossy(effective_pref)
        && eff != ReasoningEffort::Off
    {
        return ReasoningControl {
            enabled: true,
            effort: Some(eff),
            budget_tokens: None,
        };
    }

    ReasoningControl {
        enabled: false,
        effort: None,
        budget_tokens: None,
    }
}

fn tier_hint_from_route(tier_or_model: &str, plan: &mcc_route::RoutePlan) -> Option<&'static str> {
    if let Some(parsed) = mcc_route::parse_tier_ref(tier_or_model) {
        return match parsed.tier.as_str() {
            "cyber" => Some("cyber"),
            "best" => Some("best"),
            "good" => Some("good"),
            "medium" => Some("medium"),
            "cheap" => Some("cheap"),
            _ => None,
        };
    }
    if plan.resolved_tier.contains('/') {
        return None;
    }
    tier_name_from_model(tier_or_model)
}

fn tier_name_from_model(raw_model: &str) -> Option<&'static str> {
    let lower = raw_model.trim().to_ascii_lowercase();
    if lower.contains("mythos") || lower.ends_with("/cyber") || lower == "cyber" {
        Some("cyber")
    } else if lower.contains("fable") || lower.ends_with("/best") || lower == "best" {
        Some("best")
    } else if lower.contains("opus") || lower.ends_with("/good") || lower == "good" {
        Some("good")
    } else if lower.contains("sonnet") || lower.ends_with("/medium") || lower == "medium" {
        Some("medium")
    } else if lower.contains("haiku") || lower.ends_with("/cheap") || lower == "cheap" {
        Some("cheap")
    } else {
        None
    }
}

fn tier_prompt_cache_ttl<'a>(
    tier: Option<&str>,
    settings: &'a mcc_core::snapshot::SettingsSnapshot,
) -> Option<&'a str> {
    match tier {
        Some("cyber") | Some("mythos") => Some(settings.prompt_cache_ttl_mythos.as_str()),
        Some("best") | Some("fable") => Some(settings.prompt_cache_ttl_fable.as_str()),
        Some("good") | Some("opus") => Some(settings.prompt_cache_ttl_opus.as_str()),
        Some("medium") | Some("sonnet") => Some(settings.prompt_cache_ttl_sonnet.as_str()),
        Some("cheap") | Some("haiku") => Some(settings.prompt_cache_ttl_haiku.as_str()),
        _ => None,
    }
}

fn build_optimization_http_response(
    door: WireDoor,
    raw_model: &str,
    request_id: &str,
    is_stream: bool,
    opt_text: &str,
    request_tools: &[Value],
) -> Response {
    if !is_stream {
        let anthropic_msg = build_optimization_anthropic_message(raw_model, opt_text, request_id);
        let outbound_json = match door {
            WireDoor::Messages => anthropic_msg,
            WireDoor::ChatCompletions => anthropic_message_to_openai_chat(&anthropic_msg),
            WireDoor::Responses => anthropic_message_to_openai_responses_with_tools(
                &anthropic_msg,
                Some(request_tools),
            ),
        };
        let mut response = (StatusCode::OK, Json(outbound_json)).into_response();
        response
            .headers_mut()
            .insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
        if door.needs_openai_request_id()
            && let Ok(val) = HeaderValue::from_str(request_id)
        {
            response.headers_mut().insert("x-request-id", val);
        }
        attach_gateway_headers(response.headers_mut(), request_id);
        return response;
    }

    let frames = build_optimization_anthropic_sse(raw_model, opt_text, request_id);
    let mut outbound = OutboundSseTranslator::new(door, request_tools.to_vec());
    let payload: String = frames
        .iter()
        .map(|f| outbound.translate_frame(f))
        .collect::<Vec<_>>()
        .concat();
    let stream =
        futures_util::stream::once(
            async move { Ok::<Bytes, std::io::Error>(Bytes::from(payload)) },
        );
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    response
        .headers_mut()
        .insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
    if door.needs_openai_request_id()
        && let Ok(val) = HeaderValue::from_str(request_id)
    {
        response.headers_mut().insert("x-request-id", val);
    }
    attach_gateway_headers(response.headers_mut(), request_id);
    response
}

fn strip_tool_strict_in_body(body: &mut Value) {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    for tool in tools {
        if let Some(obj) = tool.as_object_mut() {
            obj.remove("strict");
            if let Some(func) = obj.get_mut("function").and_then(Value::as_object_mut) {
                func.remove("strict");
            }
        }
    }
}

fn strip_output_config_effort_in_body(body: &mut Value) {
    let Some(obj) = body.as_object_mut() else {
        return;
    };
    let should_remove_oc =
        if let Some(oc) = obj.get_mut("output_config").and_then(Value::as_object_mut) {
            oc.remove("effort");
            oc.is_empty()
        } else {
            false
        };
    if should_remove_oc {
        obj.remove("output_config");
    }
}

fn apply_responses_structured_output_fallback(body: &Value) -> Option<Value> {
    let mut cloned = body.as_object()?.clone();
    let text_obj = cloned.get_mut("text")?.as_object_mut()?;
    let fmt = text_obj.remove("format")?;
    if !fmt.is_object() {
        return None;
    }
    if text_obj.is_empty() {
        cloned.remove("text");
    }
    if let Some(instruction) = render_response_format_instruction(&fmt) {
        let next = match cloned.get("instructions").and_then(Value::as_str) {
            Some(existing) if !existing.is_empty() => format!("{existing}\n\n{instruction}"),
            _ => instruction,
        };
        cloned.insert("instructions".to_string(), Value::String(next));
    }
    Some(Value::Object(cloned))
}

fn sanitize_tool_schemas_in_body(body: &mut Value) {
    let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) else {
        return;
    };
    for tool in tools {
        if let Some(params) = tool.get_mut("parameters") {
            strip_unsupported_schema_keywords(params);
        }
        if let Some(params) = tool
            .get_mut("function")
            .and_then(|f| f.get_mut("parameters"))
        {
            strip_unsupported_schema_keywords(params);
        }
        if let Some(params) = tool.get_mut("input_schema") {
            strip_unsupported_schema_keywords(params);
        }
    }
}

fn strip_unsupported_schema_keywords(val: &mut Value) {
    match val {
        Value::Object(map) => {
            for k in ["additionalProperties", "$schema", "default", "examples"] {
                map.remove(k);
            }
            for v in map.values_mut() {
                strip_unsupported_schema_keywords(v);
            }
        }
        Value::Array(arr) => {
            for item in arr {
                strip_unsupported_schema_keywords(item);
            }
        }
        _ => {}
    }
}

fn strip_thinking_from_messages(body: &mut Value) {
    if let Some(msgs) = body.get_mut("messages").and_then(Value::as_array_mut) {
        for msg in msgs {
            if let Some(obj) = msg.as_object_mut() {
                obj.remove("reasoning_content");
                obj.remove("reasoning");
                obj.remove("reasoning_details");
            }
            if let Some(blocks) = msg.get_mut("content").and_then(Value::as_array_mut) {
                blocks.retain(|b| {
                    !matches!(
                        b.get("type").and_then(Value::as_str),
                        Some("thinking" | "redacted_thinking")
                    )
                });
            }
        }
    }
    if let Some(input) = body.get_mut("input").and_then(Value::as_array_mut) {
        input.retain(|item| item.get("type").and_then(Value::as_str) != Some("reasoning"));
    }
}

async fn create_messages(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
    body_bytes: Bytes,
) -> Response {
    handle_model_door(state, WireDoor::Messages, headers, uri, body_bytes).await
}

async fn create_chat_completions(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
    body_bytes: Bytes,
) -> Response {
    handle_model_door(state, WireDoor::ChatCompletions, headers, uri, body_bytes).await
}

async fn create_responses(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
    body_bytes: Bytes,
) -> Response {
    handle_model_door(state, WireDoor::Responses, headers, uri, body_bytes).await
}

async fn handle_model_door(
    state: Arc<GatewayState>,
    door: WireDoor,
    headers: HeaderMap,
    uri: Uri,
    body_bytes: Bytes,
) -> Response {
    let request_id = new_request_id();
    let started_at = Instant::now();
    let live = state.snapshot.current();
    let expected_sha256 = live
        .snapshot
        .as_ref()
        .and_then(|s| s.server.inbound_auth_token_sha256.as_deref());
    if let Err(err) = verify_proxy_auth(expected_sha256, &headers, uri.query()) {
        return err.into_response_for_path(door.path(), &request_id);
    }

    let path_and_query = uri
        .path_and_query()
        .map(|pq| pq.as_str().to_string())
        .unwrap_or_else(|| door.path().to_string());

    if opt_out_to_python(&headers) && state.backend_url.is_some() {
        return forward_raw_post_to_backend(
            &state,
            &path_and_query,
            &headers,
            body_bytes,
            &request_id,
        )
        .await;
    }

    let body_json: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(err) => {
            return door_error_response(
                door,
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                &format!("Invalid JSON request body: {err}"),
                &request_id,
            );
        }
    };

    if matches!(door, WireDoor::Messages | WireDoor::ChatCompletions)
        && body_json
            .get("messages")
            .and_then(Value::as_array)
            .is_none_or(Vec::is_empty)
    {
        return door_error_response(
            door,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            "messages cannot be empty",
            &request_id,
        );
    }

    if has_python_only_request_features(&body_json) && state.backend_url.is_some() {
        return forward_raw_post_to_backend(
            &state,
            &path_and_query,
            &headers,
            body_bytes,
            &request_id,
        )
        .await;
    }

    // Validate inbound OpenAI Chat Completions & Responses payloads strictly before routing
    let mut canonical_anthropic = match door {
        WireDoor::Messages => body_json.clone(),
        WireDoor::ChatCompletions => match try_openai_chat_request_to_anthropic(&body_json) {
            Ok(v) => v,
            Err(err) => {
                let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::BAD_REQUEST);
                let mut resp = (status, Json(err.to_openai_error_payload())).into_response();
                attach_gateway_headers(resp.headers_mut(), &request_id);
                if let Ok(val) = HeaderValue::from_str(&request_id) {
                    resp.headers_mut().insert("x-request-id", val);
                }
                return resp;
            }
        },
        WireDoor::Responses => match try_openai_responses_request_to_anthropic(&body_json) {
            Ok(v) => v,
            Err(err) => {
                let status = StatusCode::from_u16(err.status).unwrap_or(StatusCode::BAD_REQUEST);
                let mut resp = (status, Json(err.to_openai_error_payload())).into_response();
                attach_gateway_headers(resp.headers_mut(), &request_id);
                if let Ok(val) = HeaderValue::from_str(&request_id) {
                    resp.headers_mut().insert("x-request-id", val);
                }
                return resp;
            }
        },
    };

    let Some(snap) = live.snapshot.as_ref() else {
        if state.backend_url.is_some() {
            return forward_raw_post_to_backend(
                &state,
                &path_and_query,
                &headers,
                body_bytes,
                &request_id,
            )
            .await;
        }
        return door_error_response(
            door,
            StatusCode::SERVICE_UNAVAILABLE,
            "api_error",
            "No runtime snapshot loaded",
            &request_id,
        );
    };

    let client_meta =
        extract_client_meta_with_settings(&headers, Some(&body_json), Some(&snap.settings));
    let raw_model = body_json
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    let (tier_or_model, no_thinking) =
        if let Some(stripped) = raw_model.strip_prefix(NO_THINKING_PREFIX) {
            (stripped.to_string(), true)
        } else {
            (raw_model.clone(), false)
        };
    if no_thinking && let Some(obj) = canonical_anthropic.as_object_mut() {
        obj.remove("thinking");
    }

    let plan = resolve_route_plan_with_harness(
        snap,
        &RouteRequest {
            tier_or_model: tier_or_model.clone(),
            model_overrides: live.model_overrides.clone(),
        },
        client_meta.harness.as_deref(),
    );

    if plan.active_candidates.is_empty() {
        if state.backend_url.is_some() {
            return forward_raw_post_to_backend(
                &state,
                &path_and_query,
                &headers,
                body_bytes,
                &request_id,
            )
            .await;
        }
        return door_error_response(
            door,
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            &format!("No active configured provider route for model '{raw_model}'"),
            &request_id,
        );
    }

    let now_s = now_unix_seconds();
    let has_backend = state.backend_url.is_some();
    if has_backend
        && plan.active_candidates.iter().any(|cand| {
            live.providers_by_id
                .get(&cand.provider_id)
                .is_some_and(|p| requires_python_delegation(p, now_s, true))
        })
    {
        return forward_raw_post_to_backend(
            &state,
            &path_and_query,
            &headers,
            body_bytes,
            &request_id,
        )
        .await;
    }

    // Ensure telemetry DB + learned_facts are synchronized with snapshot config_dir
    if !snap.config_dir.trim().is_empty() {
        let cfg_path = Path::new(snap.config_dir.trim());
        state.snapshot.learned_facts().sync_dir(cfg_path);
        let db_path = cfg_path.join("requests.db");
        let _ = state.telemetry.ensure_open(&db_path);
    }

    let is_stream = body_json
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let input_text = extract_input_text_summary(&body_json);
    let request_params = extract_request_params_json(&body_json);
    let request_tools = body_json
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let route_primary_model = plan.candidates.first().map(|c| c.model_ref.clone());
    let route_chain_str = if plan.candidates.is_empty() {
        None
    } else {
        Some(
            plan.candidates
                .iter()
                .map(|c| c.model_ref.as_str())
                .collect::<Vec<_>>()
                .join(","),
        )
    };

    let captured_images = extract_captured_images(&canonical_anthropic);
    let input_image_count = captured_images.len() as i64;
    let primary_image_family = plan
        .active_candidates
        .first()
        .and_then(|c| live.providers_by_id.get(&c.provider_id))
        .and_then(image_token_family_for_provider)
        .map(str::to_string);
    let est_tokens_in = serde_json::from_value::<TokenCountRequest>(canonical_anthropic.clone())
        .ok()
        .map(|req| {
            get_token_count_with_family_name(
                &req.messages,
                req.system.as_ref(),
                req.tools.as_deref(),
                primary_image_family.as_deref(),
            ) as i64
        })
        .unwrap_or_else(|| (input_text.chars().count() / 4) as i64);

    // Delegate vision-adapter routes (`describe` mode or non-vision primary with backend)
    if input_image_count > 0 && has_backend {
        let describe_mode = snap
            .settings
            .vision_adapter_mode
            .eq_ignore_ascii_case("describe");
        let primary_lacks_vision = plan.active_candidates.first().is_some_and(|cand| {
            let cand_meta = live.models_metadata.get(&cand.model_ref).or_else(|| {
                live.models_metadata
                    .get(&gateway_model_id_for_ref(&cand.model_ref))
            });
            let facts = state
                .snapshot
                .learned_facts()
                .for_model(&cand.provider_id, &cand.model_id);
            cand_meta.is_some_and(|m| m.supports_vision == Some(false)) || facts.vision_unsupported
        });
        if describe_mode || primary_lacks_vision {
            return forward_raw_post_to_backend(
                &state,
                &path_and_query,
                &headers,
                body_bytes,
                &request_id,
            )
            .await;
        }
    }

    // Delegate remote unconfigured-surface probing to Python when backend is present
    if has_backend
        && let Some(first_cand) = plan.active_candidates.first()
        && let Some(first_prov) = live.providers_by_id.get(&first_cand.provider_id)
    {
        let is_loopback =
            first_prov.base_url.contains("127.0.0.1") || first_prov.base_url.contains("localhost");
        let first_meta = live.models_metadata.get(&first_cand.model_ref).or_else(|| {
            live.models_metadata
                .get(&gateway_model_id_for_ref(&first_cand.model_ref))
        });
        let first_facts = state
            .snapshot
            .learned_facts()
            .for_model(&first_cand.provider_id, &first_cand.model_id);
        let first_ov = live
            .overrides_index
            .resolve(&first_cand.provider_id, &first_cand.model_ref);
        let has_harness_surf = client_meta.harness.as_deref().is_some_and(|h| {
            live.overrides_index
                .harness_surface(h, &first_cand.provider_id)
                .is_some()
        });
        let needs_surface_probe = !is_loopback
            && first_prov.custom
            && first_prov.effective_surfaces.is_empty()
            && first_meta.is_none_or(|m| m.declared_surfaces.is_empty())
            && first_facts.response_surface.is_none()
            && first_ov.response_surface.is_none()
            && first_ov.preferred_surface.is_none()
            && first_prov.preferred_surface.is_none()
            && !has_harness_surf;
        if needs_surface_probe {
            return forward_raw_post_to_backend(
                &state,
                &path_and_query,
                &headers,
                body_bytes,
                &request_id,
            )
            .await;
        }
    }

    // Early request-shape optimizations (title generation, suggestion mode, routing probe)
    if let Some(opt) = detect_early_optimization(&canonical_anthropic, &snap.settings) {
        let duration_ms = started_at.elapsed().as_secs_f64() * 1000.0;
        let opt_text = opt.text().to_string();
        let response = build_optimization_http_response(
            door,
            &raw_model,
            &request_id,
            is_stream,
            &opt_text,
            &request_tools,
        );
        let record = build_request_record(TelemetryRecordParams {
            request_id,
            endpoint: door.path().to_string(),
            protocol: door.protocol().to_string(),
            requested_model: Some(raw_model.clone()),
            resolved_model: Some(raw_model),
            route_primary_model: route_primary_model.clone(),
            route_chain: route_chain_str.clone(),
            stream: is_stream,
            capture_bodies: snap.settings.request_log_capture_bodies,
            input_text,
            output_text: opt_text,
            params: request_params,
            headers: client_meta.captured_headers,
            est_tokens_in: Some(est_tokens_in),
            input_image_count: (input_image_count > 0).then_some(input_image_count),
            ttft_ms: Some(duration_ms),
            duration_ms,
            status: "success".to_string(),
            optimization: Some(opt.as_str().to_string()),
            optimization_tokens_saved: Some(est_tokens_in.max(0)),
            harness: client_meta.harness,
            session_id: client_meta.session_id,
            agent_id: client_meta.agent_id,
            parent_session_id: client_meta.parent_session_id,
            project_dir: client_meta.project_dir,
            tools: request_tools,
            ..TelemetryRecordParams::default()
        });
        state.telemetry.enqueue(Some(&snap.config_dir), record);
        return response;
    }

    let trim_summary = apply_tool_result_trimming(&mut canonical_anthropic, &snap.settings);
    let trim_applied = trim_summary.as_ref().is_some_and(|t| t.applied);
    let request_optimization = trim_applied.then(|| "tool_result_trim".to_string());
    let request_opt_saved = trim_summary
        .as_ref()
        .filter(|t| t.applied)
        .map(|t| t.tokens_saved_est());

    let mut inflight_guard = if snap.settings.request_inflight_enabled {
        state.inflight.insert(InFlightEntry {
            id: request_id.clone(),
            started_mono: started_at,
            phase_since_mono: Instant::now(),
            endpoint: door.path().to_string(),
            protocol: door.protocol().to_string(),
            stream: is_stream,
            harness: client_meta.harness.clone(),
            requested_model: Some(raw_model.clone()),
            provider: plan.candidates.first().map(|c| c.provider_id.clone()),
            model_ref: route_primary_model.clone(),
            attempt_index: None,
            phase: "routing".to_string(),
            chunks: 0,
            ttft_ms: None,
            output_chars: 0,
            thinking_chars: 0,
            key_label: None,
            proxy_label: None,
            tools_count: request_tools.len(),
            input_chars: input_text.chars().count(),
            image_count: input_image_count as usize,
            session_id: client_meta.session_id.clone(),
            agent_id: client_meta.agent_id.clone(),
            parent_session_id: client_meta.parent_session_id.clone(),
            project_dir: client_meta.project_dir.clone(),
        });
        Some(InFlightGuard::new(
            state.inflight.clone(),
            request_id.clone(),
        ))
    } else {
        None
    };

    let any_non_withheld = plan.active_candidates.iter().any(|c| {
        !state
            .snapshot
            .learned_facts()
            .for_model(&c.provider_id, &c.model_id)
            .model_withheld
    });

    let total_deadline = (snap.settings.fallback_total_timeout > 0.0)
        .then(|| started_at + Duration::from_secs_f64(snap.settings.fallback_total_timeout));

    let usable_cand_indices: HashSet<usize> = {
        let refs: Vec<&str> = plan
            .active_candidates
            .iter()
            .map(|c| c.model_ref.as_str())
            .collect();
        let mut rh = state.route_health.lock().expect("route health lock");
        rh.usable_indexes(&refs, &snap.settings, Instant::now())
            .into_iter()
            .collect()
    };

    let mut attempts_log: Vec<RouteAttemptInput> = Vec::new();
    let mut attempt_counter: i64 = 0;
    let mut last_error: Option<(UpstreamErrorBody, ExecutionFailure)> = None;
    let mut last_transport_error: Option<String> = None;
    let tier_hint = tier_hint_from_route(&tier_or_model, &plan);
    let config_dir_path =
        (!snap.config_dir.trim().is_empty()).then(|| PathBuf::from(snap.config_dir.trim()));
    let skip_kinds_set: HashSet<String> = snap
        .settings
        .fallback_skip_kinds
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let primary_ref_for_diversion = plan.active_candidates.first().map(|c| c.model_ref.clone());

    let mut candidate_queue: Vec<(usize, mcc_route::RouteCandidate)> =
        plan.active_candidates.iter().cloned().enumerate().collect();
    let mut primary_retried_once = false;
    let mut cursor = 0usize;

    while cursor < candidate_queue.len() {
        let (cand_idx, candidate) = candidate_queue[cursor].clone();
        cursor += 1;
        let remaining_candidates = candidate_queue.len().saturating_sub(cursor) + 1;

        let Some(provider) = live.providers_by_id.get(&candidate.provider_id) else {
            continue;
        };
        if requires_python_delegation(provider, now_unix_seconds(), has_backend) {
            continue;
        }
        let facts = state
            .snapshot
            .learned_facts()
            .for_model(&candidate.provider_id, &candidate.model_id);
        if facts.model_withheld && any_non_withheld {
            continue;
        }

        if !usable_cand_indices.contains(&cand_idx) {
            let bench_msg = {
                let mut rh = state.route_health.lock().expect("route health lock");
                rh.bench_reason(&candidate.model_ref, &snap.settings, Instant::now())
            };
            attempt_counter += 1;
            attempts_log.push(RouteAttemptInput {
                attempt: attempt_counter,
                provider: Some(candidate.provider_id.clone()),
                model_ref: Some(candidate.model_ref.clone()),
                outcome: "skipped".to_string(),
                error_kind: Some("benched".to_string()),
                error_message: bench_msg.or_else(|| Some("Model temporarily benched".to_string())),
                ..RouteAttemptInput::default()
            });
            continue;
        }

        let limiter = state.rate_limiters.get_or_update(provider, &snap.settings);
        if remaining_candidates > 1
            && (snap.settings.cooldown_policy.routes_around_model
                || !snap
                    .settings
                    .cooldown_policy
                    .mode
                    .eq_ignore_ascii_case("off"))
        {
            let reactive_rem = limiter.remaining_reactive_wait();
            if reactive_rem > snap.settings.cooldown_policy.step_over_floor {
                attempt_counter += 1;
                attempts_log.push(RouteAttemptInput {
                    attempt: attempt_counter,
                    provider: Some(candidate.provider_id.clone()),
                    model_ref: Some(candidate.model_ref.clone()),
                    outcome: "skipped".to_string(),
                    error_kind: Some("rate_limit".to_string()),
                    error_message: Some(format!(
                        "Stepped over rate-limited provider ({reactive_rem:.1}s remaining)"
                    )),
                    ..RouteAttemptInput::default()
                });
                continue;
            }
        }

        let overrides = live
            .overrides_index
            .resolve(&candidate.provider_id, &candidate.model_ref);
        let harness_surface = client_meta.harness.as_deref().and_then(|h| {
            live.overrides_index
                .harness_surface(h, &candidate.provider_id)
        });
        let cand_meta = live.models_metadata.get(&candidate.model_ref).or_else(|| {
            live.models_metadata
                .get(&gateway_model_id_for_ref(&candidate.model_ref))
        });

        let req_max_tokens_for_mp = canonical_anthropic
            .get("max_tokens")
            .or_else(|| body_json.get("max_completion_tokens"))
            .or_else(|| body_json.get("max_output_tokens"))
            .and_then(Value::as_u64);
        let mp_max_tokens = resolve_max_output_tokens(
            req_max_tokens_for_mp,
            &OutputTokenLimits {
                model_max: cand_meta.and_then(|m| m.max_output_tokens),
                config_cap: overrides
                    .max_output_tokens
                    .or(snap.settings.max_output_tokens_ceiling),
                learned_cap: facts.output_cap,
                default_max: snap
                    .settings
                    .anthropic_default_max_output_tokens
                    .or(snap.settings.max_output_tokens_unknown_default)
                    .unwrap_or(8192),
            },
        );
        let marketplace_choice = match resolve_marketplace_choice(
            snap,
            provider,
            &candidate.model_id,
            overrides.marketplace_profile.as_deref(),
            cand_meta,
            est_tokens_in,
            mp_max_tokens,
        ) {
            Ok(ch) => ch,
            Err(refusal_msg) => {
                return door_error_response(
                    door,
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    &refusal_msg,
                    &request_id,
                );
            }
        };

        let attempt_deadline = compute_attempt_deadline(
            total_deadline,
            remaining_candidates,
            snap.settings.fallback_attempt_share_floor,
        );

        let dialects = resolve_candidate_dialects(
            provider,
            &overrides,
            harness_surface,
            &facts,
            door,
            cand_meta,
        );
        let upstream_host = extract_host(&provider.base_url);
        let mut planner = RotatingAttemptPlanner::new(
            &candidate.provider_id,
            &candidate.model_id,
            &upstream_host,
        );
        let cred_count = provider.credentials.len();
        let transient_max_retries = provider
            .retry_attempts
            .unwrap_or(snap.settings.provider_retry_attempts);
        let mut candidate_retryable_failure: Option<FailureKind> = None;
        let mut candidate_routed_around = false;

        'surface_loop: for (surface_idx, dialect) in dialects.iter().copied().enumerate() {
            let mut adaptation = AttemptAdaptation::from_facts(&facts);
            let mut recovery_steps: u8 = 0;
            let mut force_zstd = false;
            let mut transient_retries_used: u32 = 0;
            let mut keep_same_slot = false;
            let mut last_sel: Option<(
                mcc_route::AttemptSelection,
                Option<CredentialSlotSnapshot>,
            )> = None;
            let max_attempts = (cred_count.max(1)) * (provider.proxy_chain.len().max(1) + 1)
                + (transient_max_retries as usize)
                + 6;

            'attempt_loop: for _ in 0..max_attempts {
                if let Some(dl) = attempt_deadline.or(total_deadline)
                    && Instant::now() >= dl
                {
                    last_transport_error = Some(format!(
                        "Provider '{}' exceeded request budget before attempt",
                        candidate.model_ref
                    ));
                    candidate_retryable_failure = Some(FailureKind::Timeout);
                    break 'surface_loop;
                }

                let attempt_now = now_unix_seconds();
                let (selection, selected_slot) =
                    if keep_same_slot && let Some(prev) = last_sel.take() {
                        keep_same_slot = false;
                        (Some(prev.0), prev.1)
                    } else if cred_count == 0 && provider.connected {
                        (
                            Some(mcc_route::AttemptSelection {
                                key_index: 0,
                                proxy: None,
                            }),
                            None,
                        )
                    } else {
                        let mut pools_guard =
                            state.snapshot.pools().lock().expect("provider pools lock");
                        let Some(pool) = pools_guard.get_mut(&candidate.provider_id) else {
                            break 'surface_loop;
                        };
                        let sel = planner.select_next_attempt(
                            &mut pool.creds,
                            pool.proxies.as_mut(),
                            attempt_now,
                        );
                        let slot = sel
                            .as_ref()
                            .and_then(|s| provider.credentials.get(s.key_index))
                            .cloned();
                        (sel, slot)
                    };

                let Some(sel) = selection else {
                    break 'attempt_loop;
                };
                last_sel = Some((sel.clone(), selected_slot.clone()));
                let proxy_url = sel
                    .proxy
                    .as_ref()
                    .filter(|p| !p.candidate.is_direct && !p.candidate.url.is_empty())
                    .map(|p| p.candidate.url.as_str());
                let proxy_label = sel.proxy.as_ref().map(|p| p.candidate.label.clone());
                let key_label = selected_slot.as_ref().map(|s| s.label.clone());

                let client = match state.upstream_pool.client_for_proxy_with_timeouts(
                    proxy_url,
                    snap.settings.connect_timeout,
                    snap.settings.read_timeout,
                ) {
                    Ok(c) => c,
                    Err(err) => {
                        last_transport_error = Some(err.to_string());
                        let fail = classify_provider_failure(None, &err.to_string(), &[]);
                        let mut pools_guard =
                            state.snapshot.pools().lock().expect("provider pools lock");
                        if let Some(pool) = pools_guard.get_mut(&candidate.provider_id) {
                            planner.record_pre_commit_failure(
                                &mut pool.creds,
                                pool.proxies.as_mut(),
                                now_unix_seconds(),
                                &fail,
                                proxy_url.is_some(),
                            );
                        }
                        continue 'attempt_loop;
                    }
                };

                let built = match build_upstream_request(BuildUpstreamParams {
                    door,
                    dialect,
                    provider,
                    slot: selected_slot.as_ref(),
                    model_id: &candidate.model_id,
                    inbound_headers: &headers,
                    raw_door_body: &body_json,
                    canonical_anthropic: &canonical_anthropic,
                    trim_applied,
                    is_stream,
                    force_zstd,
                    no_thinking,
                    overrides: &overrides,
                    facts: &facts,
                    adaptation: &adaptation,
                    meta: cand_meta,
                    settings: &snap.settings,
                    tier_hint,
                    marketplace: marketplace_choice.as_ref(),
                }) {
                    Ok(b) => b,
                    Err(err) => {
                        last_transport_error = Some(err.to_string());
                        break 'attempt_loop;
                    }
                };

                let _limiter_permit =
                    match limiter.acquire(attempt_deadline.or(total_deadline)).await {
                        Ok(p) => p,
                        Err(msg) => {
                            last_transport_error = Some(msg);
                            candidate_retryable_failure = Some(FailureKind::Timeout);
                            break 'surface_loop;
                        }
                    };

                attempt_counter += 1;
                if snap.settings.request_inflight_enabled {
                    state.inflight.update_attempt(InFlightAttemptUpdate {
                        id: &request_id,
                        attempt_index: attempt_counter,
                        provider: &candidate.provider_id,
                        model_ref: &candidate.model_ref,
                        key_label: key_label.clone(),
                        proxy_label: proxy_label.clone(),
                        phase: "awaiting_first_byte",
                    });
                }

                let attempt_start = Instant::now();
                let pre_byte_deadline = compute_pre_byte_deadline(
                    attempt_start,
                    snap.settings.fallback_first_token_timeout,
                    attempt_deadline,
                    total_deadline,
                );
                let send_fut = client
                    .post(&built.url)
                    .headers(built.headers)
                    .body(built.body)
                    .send();
                let send_res = match pre_byte_deadline {
                    Some(dl) => {
                        let wait = dl.saturating_duration_since(Instant::now());
                        match tokio::time::timeout(wait, send_fut).await {
                            Ok(r) => Ok(r),
                            Err(_) => Err(format!(
                                "Provider '{}' produced no output within {:.1}s",
                                candidate.model_ref,
                                attempt_start.elapsed().as_secs_f64()
                            )),
                        }
                    }
                    None => Ok(send_fut.await),
                };

                let resp = match send_res {
                    Err(timeout_msg) => {
                        last_transport_error = Some(timeout_msg.clone());
                        candidate_retryable_failure = Some(FailureKind::Timeout);
                        attempts_log.push(RouteAttemptInput {
                            attempt: attempt_counter,
                            provider: Some(candidate.provider_id.clone()),
                            model_ref: Some(candidate.model_ref.clone()),
                            outcome: "error".to_string(),
                            error_kind: Some("timeout".to_string()),
                            error_message: Some(timeout_msg),
                            duration_ms: Some(attempt_start.elapsed().as_secs_f64() * 1000.0),
                            key_index: Some(sel.key_index as i64),
                            key_label,
                            proxy_label,
                            ..RouteAttemptInput::default()
                        });
                        break 'surface_loop;
                    }
                    Ok(Ok(r)) => r,
                    Ok(Err(err)) => {
                        let msg = err.to_string();
                        last_transport_error = Some(msg.clone());
                        let fail = classify_provider_failure(None, &msg, &[]);
                        attempts_log.push(RouteAttemptInput {
                            attempt: attempt_counter,
                            provider: Some(candidate.provider_id.clone()),
                            model_ref: Some(candidate.model_ref.clone()),
                            outcome: "error".to_string(),
                            error_kind: Some("transport".to_string()),
                            error_message: Some(msg),
                            duration_ms: Some(attempt_start.elapsed().as_secs_f64() * 1000.0),
                            key_index: Some(sel.key_index as i64),
                            key_label,
                            proxy_label,
                            ..RouteAttemptInput::default()
                        });
                        if cred_count > 0 && proxy_url.is_some() {
                            let mut pools_guard =
                                state.snapshot.pools().lock().expect("provider pools lock");
                            if let Some(pool) = pools_guard.get_mut(&candidate.provider_id) {
                                planner.record_pre_commit_failure(
                                    &mut pool.creds,
                                    pool.proxies.as_mut(),
                                    now_unix_seconds(),
                                    &fail,
                                    true,
                                );
                            }
                            continue 'attempt_loop;
                        }
                        if transient_retries_used < transient_max_retries {
                            let delay = jittered_backoff_delay(
                                transient_retries_used,
                                snap.settings.provider_retry_backoff_base_seconds,
                                snap.settings.provider_retry_backoff_max_seconds,
                                snap.settings.provider_retry_backoff_jitter_seconds,
                                attempt_deadline.or(total_deadline),
                            );
                            transient_retries_used += 1;
                            if !delay.is_zero() {
                                tokio::time::sleep(delay).await;
                            }
                            keep_same_slot = true;
                            continue 'attempt_loop;
                        }
                        candidate_retryable_failure = Some(fail.kind);
                        if cred_count > 0 {
                            let mut pools_guard =
                                state.snapshot.pools().lock().expect("provider pools lock");
                            if let Some(pool) = pools_guard.get_mut(&candidate.provider_id) {
                                planner.record_pre_commit_failure(
                                    &mut pool.creds,
                                    pool.proxies.as_mut(),
                                    now_unix_seconds(),
                                    &fail,
                                    false,
                                );
                            }
                        }
                        continue 'attempt_loop;
                    }
                };

                let status_code = resp.status().as_u16();
                if status_code >= 400 {
                    let err_body = read_upstream_error_body(resp).await;
                    if built.is_chatgpt_oauth
                        && status_code == 413
                        && !built.used_zstd
                        && !force_zstd
                    {
                        force_zstd = true;
                        keep_same_slot = true;
                        continue 'attempt_loop;
                    }
                    let mut err_text = String::from_utf8_lossy(&err_body.content).into_owned();
                    if let Some(mp_msg) = format_marketplace_402_message(
                        status_code,
                        &err_text,
                        &candidate.model_id,
                        marketplace_choice.as_ref(),
                    ) {
                        err_text = mp_msg;
                    }
                    let recovery = classify_recovery_complaint(&RecoveryContext {
                        status_code: Some(status_code),
                        body: err_text.clone(),
                        headers: err_body.headers.clone(),
                        surface: dialect_surface_name(dialect).to_string(),
                        sent_reasoning_field: built.sent_reasoning_field.clone(),
                        sent_structured_output: built.sent_structured_output,
                        sent_tools_count: built.sent_tools_count,
                        sent_prompt_cache_ttl: built.sent_prompt_cache_ttl.clone(),
                        echoed_fragments: Vec::new(),
                    });
                    for rf in &recovery.facts {
                        let detail = match rf.fact_kind.as_str() {
                            mcc_route::recovery::FACT_REASONING_FIELD_REJECTED => {
                                rf.value.as_str().unwrap_or("reasoning").to_string()
                            }
                            mcc_route::recovery::FACT_PREFERRED_SURFACE_REFUSED
                            | mcc_route::recovery::FACT_PROMPT_CACHE_LIFETIME_REFUSED
                            | mcc_route::recovery::FACT_EFFORT_VALUE_REJECTED => {
                                rf.value.as_str().unwrap_or("").to_string()
                            }
                            _ => String::new(),
                        };
                        state.snapshot.learned_facts().record(RecordFactParams {
                            config_dir: config_dir_path.as_deref(),
                            provider_id: &candidate.provider_id,
                            model_id: &candidate.model_id,
                            fact_kind: &rf.fact_kind,
                            detail: &detail,
                            value: rf.value.clone(),
                            source: "rejection",
                            evidence: &recovery.pruned_complaint,
                        });
                    }

                    let failure = recovery.failure.clone();
                    attempts_log.push(RouteAttemptInput {
                        attempt: attempt_counter,
                        provider: Some(candidate.provider_id.clone()),
                        model_ref: Some(candidate.model_ref.clone()),
                        outcome: "error".to_string(),
                        error_kind: Some(format!("{:?}", failure.kind).to_ascii_lowercase()),
                        error_message: Some(err_text.clone()),
                        duration_ms: Some(attempt_start.elapsed().as_secs_f64() * 1000.0),
                        params: request_params.clone(),
                        wire_body: Some(built.wire_body_preview.clone()),
                        key_index: Some(sel.key_index as i64),
                        key_label: key_label.clone(),
                        proxy_label: proxy_label.clone(),
                        ..RouteAttemptInput::default()
                    });

                    if matches!(status_code, 400 | 422) && recovery_steps < 4 {
                        let mut locally_recovered = true;
                        match recovery.action {
                            RecoveryActionPlan::ClampMaxTokens => {
                                if let Some(cap) = recovery.extracted_limit {
                                    adaptation.clamped_max_tokens = Some(cap);
                                    adaptation.applied_reason =
                                        Some(format!("clamped_output_cap_{cap}"));
                                } else {
                                    locally_recovered = false;
                                }
                            }
                            RecoveryActionPlan::StripReasoningField => {
                                adaptation.strip_reasoning = true;
                                adaptation.applied_reason =
                                    Some("stripped_rejected_reasoning".to_string());
                            }
                            RecoveryActionPlan::StripOutputConfigEffort => {
                                adaptation.strip_output_config_effort = true;
                                adaptation.applied_reason =
                                    Some("stripped_output_config_effort".to_string());
                            }
                            RecoveryActionPlan::FallbackManualThinkingBudget => {
                                let budget = recovery.extracted_limit.unwrap_or(1024);
                                adaptation.manual_thinking_budget = Some(budget);
                                adaptation.applied_reason =
                                    Some(format!("fallback_manual_thinking_budget_{budget}"));
                            }
                            RecoveryActionPlan::DowngradeReasoningEffort => {
                                let next_eff = match adaptation
                                    .max_effort_cap
                                    .or(built.effective_effort)
                                {
                                    Some(ReasoningEffort::Max) => Some(ReasoningEffort::High),
                                    Some(ReasoningEffort::XHigh) => Some(ReasoningEffort::High),
                                    Some(ReasoningEffort::High) => Some(ReasoningEffort::Medium),
                                    Some(ReasoningEffort::Medium) => Some(ReasoningEffort::Low),
                                    Some(ReasoningEffort::Low) => Some(ReasoningEffort::Minimal),
                                    _ => {
                                        adaptation.strip_reasoning = true;
                                        None
                                    }
                                };
                                adaptation.max_effort_cap = next_eff;
                                adaptation.applied_reason =
                                    Some("downgraded_reasoning_effort".to_string());
                            }
                            RecoveryActionPlan::StripHistoryThinking => {
                                adaptation.strip_history_thinking = true;
                                adaptation.applied_reason =
                                    Some("stripped_history_thinking".to_string());
                            }
                            RecoveryActionPlan::StripStructuredOutput => {
                                adaptation.strip_structured_output = true;
                                adaptation.applied_reason =
                                    Some("structured_output_prompt_fallback".to_string());
                            }
                            RecoveryActionPlan::StripToolStrict => {
                                adaptation.strip_tool_strict = true;
                                adaptation.applied_reason =
                                    Some("stripped_tool_strict".to_string());
                            }
                            RecoveryActionPlan::SanitizeToolSchemas => {
                                adaptation.sanitize_tool_schemas = true;
                            }
                            RecoveryActionPlan::CapToolsCount => {
                                adaptation.cap_tools_count = recovery
                                    .extracted_limit
                                    .map(|v| v as usize)
                                    .or_else(|| Some(built.sent_tools_count.saturating_sub(1)));
                            }
                            RecoveryActionPlan::ForceToolChoiceAuto => {
                                adaptation.force_tool_choice_auto = true;
                            }
                            RecoveryActionPlan::StripPromptCacheTtl => {
                                adaptation.strip_prompt_cache_ttl = true;
                            }
                            RecoveryActionPlan::SwitchSurface => {
                                if surface_idx + 1 < dialects.len() {
                                    last_error = Some((err_body, failure));
                                    break 'attempt_loop;
                                }
                                locally_recovered = false;
                            }
                            RecoveryActionPlan::FailWithholdModel => {
                                last_error = Some((err_body, failure));
                                break 'surface_loop;
                            }
                            _ => {
                                locally_recovered = false;
                            }
                        }
                        if locally_recovered {
                            recovery_steps += 1;
                            keep_same_slot = true;
                            last_error = Some((err_body, failure));
                            continue 'attempt_loop;
                        }
                    }

                    // Marketplace 402 no_provider_under_bid never retries/re-bids on same provider
                    if status_code == 402 && provider.marketplace.is_some() {
                        last_error = Some((err_body, failure));
                        break 'surface_loop;
                    }

                    {
                        let mut rh = state.route_health.lock().expect("route health lock");
                        rh.record_failure(
                            &candidate.model_ref,
                            failure.kind,
                            Some(status_code),
                            &snap.settings,
                            Instant::now(),
                        );
                    }

                    let failure_kind_name = format!("{:?}", failure.kind).to_ascii_lowercase();
                    if skip_kinds_set.contains(&failure_kind_name) {
                        last_error = Some((err_body, failure));
                        cursor = candidate_queue.len();
                        break 'surface_loop;
                    }

                    if cred_count > 0 {
                        let mut pools_guard =
                            state.snapshot.pools().lock().expect("provider pools lock");
                        if let Some(pool) = pools_guard.get_mut(&candidate.provider_id) {
                            planner.record_pre_commit_failure(
                                &mut pool.creds,
                                pool.proxies.as_mut(),
                                now_unix_seconds(),
                                &failure,
                                false,
                            );
                        }
                    }

                    if failure.kind == FailureKind::RateLimit {
                        if snap.settings.cooldown_policy.routes_around_model
                            && remaining_candidates > 1
                        {
                            candidate_routed_around = true;
                            last_error = Some((err_body, failure));
                            break 'surface_loop;
                        }
                        if !snap.settings.cooldown_policy.routes_around_model
                            && !snap
                                .settings
                                .cooldown_policy
                                .mode
                                .eq_ignore_ascii_case("off")
                            && transient_retries_used < transient_max_retries
                        {
                            let delay = jittered_backoff_delay(
                                transient_retries_used,
                                snap.settings.provider_retry_backoff_base_seconds,
                                snap.settings.provider_retry_backoff_max_seconds,
                                snap.settings.provider_retry_backoff_jitter_seconds,
                                attempt_deadline.or(total_deadline),
                            );
                            if !delay.is_zero() {
                                limiter.extend_reactive_block(delay.as_secs_f64());
                            }
                        }
                    }

                    if matches!(
                        failure.kind,
                        FailureKind::Upstream | FailureKind::Overloaded
                    ) && transient_retries_used < transient_max_retries
                    {
                        let delay = jittered_backoff_delay(
                            transient_retries_used,
                            snap.settings.provider_retry_backoff_base_seconds,
                            snap.settings.provider_retry_backoff_max_seconds,
                            snap.settings.provider_retry_backoff_jitter_seconds,
                            attempt_deadline.or(total_deadline),
                        );
                        transient_retries_used += 1;
                        if !delay.is_zero() {
                            tokio::time::sleep(delay).await;
                        }
                        keep_same_slot = true;
                        last_error = Some((err_body, failure));
                        continue 'attempt_loop;
                    }

                    let multi_key_auth_retry = matches!(status_code, 401 | 403) && cred_count > 1;
                    let can_retry_same_provider = failure.retryable || multi_key_auth_retry;
                    if failure.retryable {
                        candidate_retryable_failure = Some(failure.kind);
                    }
                    last_error = Some((err_body, failure));
                    if can_retry_same_provider {
                        continue 'attempt_loop;
                    }
                    break 'surface_loop;
                }

                // If previous surface failed before switching and this alternate surface succeeded, remember it!
                if surface_idx > 0 {
                    state.snapshot.learned_facts().record(RecordFactParams {
                        config_dir: config_dir_path.as_deref(),
                        provider_id: &candidate.provider_id,
                        model_id: &candidate.model_id,
                        fact_kind: mcc_route::recovery::FACT_RESPONSE_SURFACE,
                        detail: "",
                        value: Value::String(dialect_surface_name(dialect).to_string()),
                        source: "probe",
                        evidence: dialect_surface_name(dialect),
                    });
                }

                // Success < 400!
                if !is_stream {
                    let content_encoding = resp
                        .headers()
                        .get("content-encoding")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    let raw_ok = match pre_byte_deadline {
                        Some(dl) => {
                            let wait = dl.saturating_duration_since(Instant::now());
                            match tokio::time::timeout(wait, resp.bytes()).await {
                                Ok(Ok(b)) => b,
                                Ok(Err(err)) => {
                                    last_transport_error = Some(err.to_string());
                                    continue 'attempt_loop;
                                }
                                Err(_) => {
                                    last_transport_error = Some(format!(
                                        "Provider '{}' timed out reading response body",
                                        candidate.model_ref
                                    ));
                                    candidate_retryable_failure = Some(FailureKind::Timeout);
                                    break 'surface_loop;
                                }
                            }
                        }
                        None => match resp.bytes().await {
                            Ok(b) => b,
                            Err(err) => {
                                last_transport_error = Some(err.to_string());
                                continue 'attempt_loop;
                            }
                        },
                    };
                    let decoded_ok = match decode_wire_bytes(&raw_ok, content_encoding.as_deref()) {
                        Ok(d) => d,
                        Err(err) => {
                            last_transport_error = Some(err);
                            continue 'attempt_loop;
                        }
                    };
                    let upstream_json: Value = match serde_json::from_slice(&decoded_ok) {
                        Ok(v) => v,
                        Err(err) => {
                            last_transport_error = Some(format!("Invalid upstream JSON: {err}"));
                            continue 'attempt_loop;
                        }
                    };

                    let anthropic_msg = match dialect {
                        UpstreamDialect::Anthropic => upstream_json.clone(),
                        UpstreamDialect::OpenAiChat => {
                            openai_chat_response_to_anthropic_with_codec(
                                &upstream_json,
                                built.tool_name_codec.as_ref(),
                            )
                        }
                        UpstreamDialect::OpenAiResponses => {
                            openai_responses_response_to_anthropic_with_codec(
                                &upstream_json,
                                built.tool_name_codec.as_ref(),
                            )
                        }
                        UpstreamDialect::Gemini => {
                            gemini_response_to_anthropic(&upstream_json, &candidate.model_id)
                        }
                    };
                    let outbound_json = match door {
                        WireDoor::Messages => anthropic_msg.clone(),
                        WireDoor::ChatCompletions => {
                            if dialect == UpstreamDialect::OpenAiChat
                                && built.tool_name_codec.is_none()
                            {
                                upstream_json.clone()
                            } else {
                                anthropic_message_to_openai_chat(&anthropic_msg)
                            }
                        }
                        WireDoor::Responses => {
                            if dialect == UpstreamDialect::OpenAiResponses
                                && built.tool_name_codec.is_none()
                            {
                                upstream_json.clone()
                            } else {
                                anthropic_message_to_openai_responses_with_tools(
                                    &anthropic_msg,
                                    Some(&request_tools),
                                )
                            }
                        }
                    };

                    mark_attempt_success(
                        &state,
                        &candidate.provider_id,
                        sel.key_index,
                        sel.proxy.as_ref().and_then(|p| p.slot_index),
                        proxy_url,
                    );
                    {
                        let mut rh = state.route_health.lock().expect("route health lock");
                        rh.record_success(&candidate.model_ref, &snap.settings);
                    }

                    let (output_text, thinking_text, tool_calls) =
                        extract_anthropic_output_summary(&anthropic_msg);
                    let usage = anthropic_msg.get("usage");
                    let tokens_in = usage
                        .and_then(|u| u.get("input_tokens"))
                        .and_then(Value::as_i64);
                    let tokens_out = usage
                        .and_then(|u| u.get("output_tokens"))
                        .and_then(Value::as_i64);
                    let cache_read = usage
                        .and_then(|u| u.get("cache_read_input_tokens"))
                        .and_then(Value::as_i64);
                    let cache_write = usage
                        .and_then(|u| u.get("cache_creation_input_tokens"))
                        .and_then(Value::as_i64);
                    let (cache_write_5m, cache_write_1h) =
                        usage.map(extract_cache_write_split).unwrap_or((None, None));
                    let reasoning_tokens =
                        extract_reasoning_tokens(usage, upstream_json.get("usage"));
                    let reported_usd = upstream_json
                        .get("usage")
                        .and_then(|u| u.get("cost"))
                        .and_then(Value::as_f64);
                    let (cost_usd, cost_source) = compute_cost_usd_with_split(
                        cand_meta,
                        CostUsageInput {
                            reported_usd,
                            tokens_in,
                            tokens_out,
                            cache_read_tokens: cache_read,
                            cache_write_tokens: cache_write,
                            cache_write_1h_tokens: cache_write_1h,
                            cache_write_1h_price_per_million: cand_meta
                                .and_then(|m| m.cache_write_1h_price),
                        },
                    );

                    let total_ms = started_at.elapsed().as_secs_f64() * 1000.0;
                    let winner_ms = attempt_start.elapsed().as_secs_f64() * 1000.0;
                    let (route_diverted_from, route_diversion) = match &primary_ref_for_diversion {
                        Some(p) if p != &candidate.model_ref => {
                            (Some(p.clone()), Some("fallback".to_string()))
                        }
                        _ => (None, None),
                    };
                    attempts_log.push(RouteAttemptInput {
                        attempt: attempt_counter,
                        provider: Some(candidate.provider_id.clone()),
                        model_ref: Some(candidate.model_ref.clone()),
                        outcome: "success".to_string(),
                        duration_ms: Some(winner_ms),
                        params: request_params.clone(),
                        wire_body: Some(built.wire_body_preview.clone()),
                        reasoning_emitted: (!thinking_text.is_empty()).then_some(true),
                        tokens_in,
                        tokens_out,
                        cost_usd,
                        cost_source: cost_source.clone(),
                        ttft_ms: Some(winner_ms),
                        key_index: Some(sel.key_index as i64),
                        key_label: key_label.clone(),
                        proxy_label,
                        ..RouteAttemptInput::default()
                    });

                    let record = build_request_record(TelemetryRecordParams {
                        request_id: request_id.clone(),
                        endpoint: door.path().to_string(),
                        protocol: door.protocol().to_string(),
                        requested_model: Some(raw_model.clone()),
                        provider: Some(candidate.provider_id.clone()),
                        resolved_model: Some(candidate.model_ref.clone()),
                        route_attempt: Some(attempt_counter),
                        route_primary_model,
                        route_chain: route_chain_str,
                        route_diverted_from,
                        route_diversion,
                        stream: false,
                        capture_bodies: snap.settings.request_log_capture_bodies,
                        input_text,
                        output_text,
                        thinking_text,
                        tool_calls,
                        reasoning: built.effective_effort.map(|e| e.as_str().to_string()),
                        requested_reasoning: built.requested_effort.map(|e| e.as_str().to_string()),
                        reasoning_adaptation: adaptation
                            .applied_reason
                            .clone()
                            .or(built.adaptation_reason.clone()),
                        params: request_params,
                        headers: client_meta.captured_headers,
                        tokens_in,
                        tokens_out,
                        est_tokens_in: Some(est_tokens_in),
                        input_image_count: (input_image_count > 0).then_some(input_image_count),
                        images: captured_images,
                        cache_read_tokens: cache_read,
                        cache_write_tokens: cache_write,
                        cache_write_5m_tokens: cache_write_5m,
                        cache_write_1h_tokens: cache_write_1h,
                        reasoning_tokens,
                        ttft_ms: Some(total_ms),
                        ttft_winner_ms: Some(winner_ms),
                        duration_ms: total_ms,
                        status: "success".to_string(),
                        key_index: Some(sel.key_index as i64),
                        key_label,
                        optimization: request_optimization,
                        optimization_tokens_saved: request_opt_saved,
                        cost_usd,
                        cost_source,
                        harness: client_meta.harness,
                        session_id: client_meta.session_id,
                        agent_id: client_meta.agent_id,
                        parent_session_id: client_meta.parent_session_id,
                        project_dir: client_meta.project_dir,
                        tools: request_tools,
                        attempts: attempts_log,
                        ..TelemetryRecordParams::default()
                    });
                    state.telemetry.enqueue(Some(&snap.config_dir), record);

                    let mut response = (StatusCode::OK, Json(outbound_json)).into_response();
                    response
                        .headers_mut()
                        .insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
                    if door.needs_openai_request_id()
                        && let Ok(val) = HeaderValue::from_str(&request_id)
                    {
                        response.headers_mut().insert("x-request-id", val);
                    }
                    attach_gateway_headers(response.headers_mut(), &request_id);
                    return response;
                }

                // Streaming SSE path with IV.8 RecoveryHoldbackBuffer pre-commit barrier!
                let remaining_after = candidate_queue[cursor..]
                    .iter()
                    .map(|(_, c)| c.clone())
                    .collect::<Vec<_>>();
                let (route_diverted_from, route_diversion) = match &primary_ref_for_diversion {
                    Some(p) if p != &candidate.model_ref => {
                        (Some(p.clone()), Some("fallback".to_string()))
                    }
                    _ => (None, None),
                };
                let stream_ctx = StreamAttemptContext {
                    door,
                    dialect,
                    provider_id: candidate.provider_id.clone(),
                    model_id: candidate.model_id.clone(),
                    model_ref: candidate.model_ref.clone(),
                    requested_model: raw_model.clone(),
                    route_primary_model: route_primary_model.clone(),
                    route_chain: route_chain_str.clone(),
                    route_diverted_from,
                    route_diversion,
                    attempt_counter,
                    key_index: sel.key_index,
                    key_label: key_label.clone(),
                    proxy_label: proxy_label.clone(),
                    proxy_slot_index: sel.proxy.as_ref().and_then(|p| p.slot_index),
                    proxy_url: proxy_url.map(str::to_string),
                    config_dir: snap.config_dir.clone(),
                    capture_bodies: snap.settings.request_log_capture_bodies,
                    input_text: input_text.clone(),
                    est_tokens_in,
                    input_image_count,
                    captured_images: captured_images.clone(),
                    request_params: request_params.clone(),
                    wire_body_preview: built.wire_body_preview.clone(),
                    captured_headers: client_meta.captured_headers.clone(),
                    effective_effort: built.effective_effort.map(|e| e.as_str().to_string()),
                    requested_effort: built.requested_effort.map(|e| e.as_str().to_string()),
                    adaptation_reason: adaptation
                        .applied_reason
                        .clone()
                        .or(built.adaptation_reason.clone()),
                    optimization: request_optimization.clone(),
                    optimization_tokens_saved: request_opt_saved,
                    model_meta: cand_meta.cloned(),
                    holdback_seconds: snap.settings.stream_commit_holdback_seconds,
                    holdback_chars: snap.settings.stream_commit_holdback_chars,
                    keepalive_idle_seconds: snap.settings.stream_keepalive_idle_seconds,
                    keepalive_interval_seconds: snap.settings.stream_keepalive_interval_seconds,
                    keepalive_max_seconds: snap.settings.stream_keepalive_max_seconds,
                    first_token_timeout_seconds: snap.settings.fallback_first_token_timeout,
                    stall_timeout_seconds: snap.settings.fallback_stall_timeout,
                    reasoning_answer_timeout_seconds: snap
                        .settings
                        .fallback_reasoning_answer_timeout,
                    end_cleanly_after_commit: snap.settings.fallback_end_cleanly_after_commit,
                    resume_after_commit: snap.settings.fallback_resume_after_commit,
                    total_deadline,
                    attempt_deadline,
                    tool_name_codec: built.tool_name_codec,
                    harness: client_meta.harness.clone(),
                    session_id: client_meta.session_id.clone(),
                    agent_id: client_meta.agent_id.clone(),
                    parent_session_id: client_meta.parent_session_id.clone(),
                    project_dir: client_meta.project_dir.clone(),
                    request_tools: request_tools.clone(),
                    canonical_anthropic: canonical_anthropic.clone(),
                    remaining_candidates: remaining_after,
                    live_snapshot: live.clone(),
                    settings: snap.settings.clone(),
                    request_id: request_id.clone(),
                    started_at,
                    attempt_start,
                    _limiter_permit: Some(_limiter_permit),
                };

                match drive_streaming_attempt(
                    state.clone(),
                    resp,
                    stream_ctx,
                    &mut attempts_log,
                    &mut inflight_guard,
                )
                .await
                {
                    StreamOutcome::Response(response) => {
                        planner.mark_bytes_committed();
                        mark_attempt_success(
                            &state,
                            &candidate.provider_id,
                            sel.key_index,
                            sel.proxy.as_ref().and_then(|p| p.slot_index),
                            proxy_url,
                        );
                        {
                            let mut rh = state.route_health.lock().expect("route health lock");
                            rh.record_success(&candidate.model_ref, &snap.settings);
                        }
                        return response;
                    }
                    StreamOutcome::PreCommitFailure {
                        status,
                        message,
                        retryable,
                    } => {
                        let fail = classify_provider_failure(status, &message, &[]);
                        {
                            let mut rh = state.route_health.lock().expect("route health lock");
                            rh.record_failure(
                                &candidate.model_ref,
                                fail.kind,
                                status,
                                &snap.settings,
                                Instant::now(),
                            );
                        }
                        if cred_count > 0 {
                            let mut pools_guard =
                                state.snapshot.pools().lock().expect("provider pools lock");
                            if let Some(pool) = pools_guard.get_mut(&candidate.provider_id) {
                                planner.record_pre_commit_failure(
                                    &mut pool.creds,
                                    pool.proxies.as_mut(),
                                    now_unix_seconds(),
                                    &fail,
                                    false,
                                );
                            }
                        }
                        last_transport_error = Some(message);
                        if retryable {
                            candidate_retryable_failure = Some(fail.kind);
                            continue 'attempt_loop;
                        }
                        break 'surface_loop;
                    }
                }
            }
        }

        // `FALLBACK_RETRY_FIRST=retry_once` on primary candidate for transient failures
        if snap
            .settings
            .fallback_retry_first
            .eq_ignore_ascii_case("retry_once")
            && cand_idx == 0
            && !primary_retried_once
            && !candidate_routed_around
            && candidate_retryable_failure.is_some_and(|k| {
                matches!(
                    k,
                    FailureKind::Timeout
                        | FailureKind::Upstream
                        | FailureKind::Overloaded
                        | FailureKind::RateLimit
                        | FailureKind::Unavailable
                )
            })
        {
            primary_retried_once = true;
            candidate_queue.insert(cursor, (cand_idx, candidate));
        }
    }

    // All candidates / attempts failed; record failure telemetry and return preserved status/headers.
    let duration_ms = started_at.elapsed().as_secs_f64() * 1000.0;
    let (status, error_type, error_msg, extra_headers) =
        if let Some((err_body, failure)) = last_error {
            let err_text = String::from_utf8_lossy(&err_body.content).into_owned();
            let detail_msg = if err_body.decoded {
                extract_upstream_error_message(&err_text).unwrap_or(err_text)
            } else if let Some(ref head) = err_body.head {
                format!(
                    "Upstream HTTP {} (undecodable body: {})",
                    err_body.status, head
                )
            } else {
                err_text
            };
            let status = StatusCode::from_u16(err_body.status).unwrap_or(StatusCode::BAD_GATEWAY);
            let etype = match door {
                WireDoor::Messages => failure.kind.anthropic_error_type(),
                WireDoor::ChatCompletions | WireDoor::Responses => match failure.kind {
                    FailureKind::Authentication => "authentication_error",
                    FailureKind::Permission | FailureKind::FreeTier => "permission_error",
                    FailureKind::RateLimit => "rate_limit_error",
                    FailureKind::InvalidRequest
                    | FailureKind::ModelRejected
                    | FailureKind::ContextLength => "invalid_request_error",
                    _ => "api_error",
                },
            };
            (status, etype, detail_msg, err_body.headers)
        } else {
            let msg = last_transport_error
                .unwrap_or_else(|| "All upstream route candidates failed".to_string());
            (StatusCode::BAD_GATEWAY, "api_error", msg, Vec::new())
        };

    let record = build_request_record(TelemetryRecordParams {
        request_id: request_id.clone(),
        endpoint: door.path().to_string(),
        protocol: door.protocol().to_string(),
        requested_model: Some(raw_model),
        route_primary_model,
        route_chain: route_chain_str,
        stream: is_stream,
        capture_bodies: snap.settings.request_log_capture_bodies,
        input_text,
        params: request_params,
        headers: client_meta.captured_headers,
        est_tokens_in: Some(est_tokens_in),
        input_image_count: (input_image_count > 0).then_some(input_image_count),
        duration_ms,
        status: "error".to_string(),
        error_kind: Some(error_type.to_string()),
        error_message: Some(error_msg.clone()),
        optimization: request_optimization,
        optimization_tokens_saved: request_opt_saved,
        harness: client_meta.harness,
        session_id: client_meta.session_id,
        agent_id: client_meta.agent_id,
        parent_session_id: client_meta.parent_session_id,
        project_dir: client_meta.project_dir,
        tools: request_tools,
        attempts: attempts_log,
        ..TelemetryRecordParams::default()
    });
    state.telemetry.enqueue(Some(&snap.config_dir), record);

    let mut resp = door_error_response(door, status, error_type, &error_msg, &request_id);
    for (k, v) in extra_headers {
        if k.eq_ignore_ascii_case("content-type") {
            continue;
        }
        if let (Ok(hk), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(&v),
        ) {
            resp.headers_mut().insert(hk, hv);
        }
    }
    resp.headers_mut()
        .insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
    resp
}

fn mark_attempt_success(
    state: &GatewayState,
    provider_id: &str,
    key_index: usize,
    proxy_slot_index: Option<usize>,
    proxy_url: Option<&str>,
) {
    let mut pools_guard = state.snapshot.pools().lock().expect("provider pools lock");
    if let Some(pool) = pools_guard.get_mut(provider_id) {
        if key_index < pool.creds.engine.slots.len() {
            pool.creds.engine.mark_success(key_index);
        }
        if let Some(ref mut proxies) = pool.proxies {
            if let Some(idx) = proxy_slot_index {
                proxies.engine.mark_success(idx);
            }
            if let Some(url) = proxy_url {
                proxies.health.reachability.record_success(url);
            }
        }
    }
}

fn extract_upstream_error_message(raw_text: &str) -> Option<String> {
    let val: Value = serde_json::from_str(raw_text).ok()?;
    if let Some(msg) = val
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
    {
        return Some(msg.to_string());
    }
    if let Some(msg) = val.get("detail").and_then(Value::as_str) {
        return Some(msg.to_string());
    }
    if let Some(msg) = val.get("message").and_then(Value::as_str) {
        return Some(msg.to_string());
    }
    None
}

fn extract_host(base_url: &str) -> String {
    let trimmed = base_url.trim();
    let after_scheme = trimmed.split("://").nth(1).unwrap_or(trimmed);
    let authority = after_scheme.split('/').next().unwrap_or("");
    authority.split(':').next().unwrap_or("").to_string()
}

fn compute_attempt_deadline(
    total_deadline: Option<Instant>,
    remaining_candidates: usize,
    attempt_share_floor_s: f64,
) -> Option<Instant> {
    let dl = total_deadline?;
    let now = Instant::now();
    let rem = dl.saturating_duration_since(now);
    if rem.is_zero() || remaining_candidates <= 1 {
        return Some(dl);
    }
    let share = rem / (remaining_candidates as u32);
    let floor = if attempt_share_floor_s > 0.0 && attempt_share_floor_s.is_finite() {
        Duration::from_secs_f64(attempt_share_floor_s)
    } else {
        Duration::ZERO
    };
    Some(now + share.max(floor).min(rem))
}

fn compute_pre_byte_deadline(
    attempt_start: Instant,
    first_token_timeout_s: f64,
    attempt_deadline: Option<Instant>,
    total_deadline: Option<Instant>,
) -> Option<Instant> {
    let mut dl = attempt_deadline.or(total_deadline);
    if first_token_timeout_s > 0.0 && first_token_timeout_s.is_finite() {
        let ft = attempt_start + Duration::from_secs_f64(first_token_timeout_s);
        dl = Some(match dl {
            Some(prev) => prev.min(ft),
            None => ft,
        });
    }
    dl
}

fn jittered_backoff_delay(
    retry_idx: u32,
    base_s: f64,
    max_s: f64,
    jitter_s: f64,
    deadline: Option<Instant>,
) -> Duration {
    let base = base_s.max(0.0);
    let ceiling = max_s.max(base);
    let exp = (base * 2.0_f64.powi(retry_idx.min(10) as i32)).min(ceiling);
    let jitter = if jitter_s > 0.0 && jitter_s.is_finite() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let frac = f64::from(nanos % 1000) / 1000.0;
        frac * jitter_s
    } else {
        0.0
    };
    let mut dur = Duration::from_secs_f64((exp + jitter).max(0.0));
    if let Some(dl) = deadline {
        let rem = dl.saturating_duration_since(Instant::now());
        if rem <= Duration::from_millis(5) {
            return Duration::ZERO;
        }
        dur = dur.min(rem);
    }
    dur
}

fn extract_reasoning_tokens(
    anthropic_usage: Option<&Value>,
    upstream_usage: Option<&Value>,
) -> Option<i64> {
    if let Some(n) = anthropic_usage
        .and_then(|u| u.get("output_tokens_details"))
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_i64)
    {
        return Some(n);
    }
    let up = upstream_usage?;
    up.get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_i64)
        .or_else(|| {
            up.get("output_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .and_then(Value::as_i64)
        })
        .or_else(|| up.get("reasoning_tokens").and_then(Value::as_i64))
        .or_else(|| up.get("thoughtsTokenCount").and_then(Value::as_i64))
        .or_else(|| up.get("thoughts_token_count").and_then(Value::as_i64))
}

struct BuiltUpstreamRequest {
    url: String,
    headers: reqwest::header::HeaderMap,
    body: Vec<u8>,
    wire_body_preview: String,
    is_chatgpt_oauth: bool,
    used_zstd: bool,
    sent_reasoning_field: Option<String>,
    sent_structured_output: bool,
    sent_tools_count: usize,
    sent_prompt_cache_ttl: Option<String>,
    requested_effort: Option<ReasoningEffort>,
    effective_effort: Option<ReasoningEffort>,
    adaptation_reason: Option<String>,
    tool_name_codec: Option<OpenAIToolNameCodec>,
}

struct BuildUpstreamParams<'a> {
    door: WireDoor,
    dialect: UpstreamDialect,
    provider: &'a ProviderSnapshot,
    slot: Option<&'a CredentialSlotSnapshot>,
    model_id: &'a str,
    inbound_headers: &'a HeaderMap,
    raw_door_body: &'a Value,
    canonical_anthropic: &'a Value,
    trim_applied: bool,
    is_stream: bool,
    force_zstd: bool,
    no_thinking: bool,
    overrides: &'a OverrideParams,
    facts: &'a ModelLearnedFacts,
    adaptation: &'a AttemptAdaptation,
    meta: Option<&'a ModelMetaSnapshot>,
    settings: &'a mcc_core::snapshot::SettingsSnapshot,
    tier_hint: Option<&'a str>,
    marketplace: Option<&'a MarketplaceChoice>,
}

fn apply_parameter_policies(
    payload_val: &mut Value,
    meta: Option<&ModelMetaSnapshot>,
    overrides: &OverrideParams,
    is_stream: bool,
    dialect: UpstreamDialect,
) {
    let Some(obj) = payload_val.as_object_mut() else {
        return;
    };
    if let Some(defaults) = meta.and_then(|m| m.default_parameters.as_ref()) {
        for (k, v) in defaults {
            if !overrides.cleared_body_parameters.contains(k) && !obj.contains_key(k) {
                obj.insert(k.clone(), v.clone());
            }
        }
    }
    if let Some(supported) = meta.and_then(|m| m.supported_parameters.as_ref())
        && !supported.is_empty()
    {
        let supported_set: HashSet<&str> = supported.iter().map(String::as_str).collect();
        const FILTERABLE_OPTIONAL_PARAMS: &[&str] = &[
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "seed",
            "stop",
            "stop_sequences",
            "response_format",
            "parallel_tool_calls",
            "service_tier",
            "logprobs",
            "top_logprobs",
            "logit_bias",
        ];
        for &k in FILTERABLE_OPTIONAL_PARAMS {
            if !supported_set.contains(k) {
                obj.remove(k);
            }
        }
    }
    for (k, v) in &overrides.body_parameters {
        obj.insert(k.clone(), v.clone());
    }
    for k in &overrides.cleared_body_parameters {
        obj.remove(k);
    }
    if is_stream && dialect != UpstreamDialect::Gemini {
        obj.insert("stream".to_string(), Value::Bool(true));
    }
}

fn strip_structured_output_fields(payload_val: &mut Value) {
    if let Some(obj) = payload_val.as_object_mut() {
        obj.remove("response_format");
        if let Some(oc) = obj.get_mut("output_config").and_then(Value::as_object_mut) {
            oc.remove("format");
            if oc.is_empty() {
                obj.remove("output_config");
            }
        }
        if let Some(txt) = obj.get_mut("text").and_then(Value::as_object_mut) {
            txt.remove("format");
            if txt.is_empty() {
                obj.remove("text");
            }
        }
    }
}

fn build_upstream_request(p: BuildUpstreamParams<'_>) -> anyhow::Result<BuiltUpstreamRequest> {
    let BuildUpstreamParams {
        door,
        dialect,
        provider,
        slot,
        model_id,
        inbound_headers,
        raw_door_body,
        canonical_anthropic,
        trim_applied,
        is_stream,
        force_zstd,
        no_thinking,
        overrides,
        facts,
        adaptation,
        meta,
        settings,
        tier_hint,
        marketplace,
    } = p;
    let base = provider.base_url.trim().trim_end_matches('/');
    let is_chatgpt = is_chatgpt_oauth_provider(provider);

    let url = match dialect {
        UpstreamDialect::Anthropic => {
            if base.ends_with("/v1") {
                format!("{base}/messages")
            } else {
                format!("{base}/v1/messages")
            }
        }
        UpstreamDialect::OpenAiChat => {
            if base.ends_with("/chat/completions") {
                base.to_string()
            } else if provider.provider_type == "openai" && !base.ends_with("/v1") {
                format!("{base}/v1/chat/completions")
            } else {
                format!("{base}/chat/completions")
            }
        }
        UpstreamDialect::OpenAiResponses => {
            if is_chatgpt {
                let root = base.strip_suffix("/codex").unwrap_or(base);
                format!("{root}/codex/responses")
            } else if base.ends_with("/responses") {
                base.to_string()
            } else if provider.provider_type == "openai" && !base.ends_with("/v1") {
                format!("{base}/v1/responses")
            } else {
                format!("{base}/responses")
            }
        }
        UpstreamDialect::Gemini => {
            let action = if is_stream {
                "streamGenerateContent?alt=sse"
            } else {
                "generateContent"
            };
            format!("{base}/models/{model_id}:{action}")
        }
    };

    // Reconcile output caps + reasoning gating before dialect conversion
    let limits = OutputTokenLimits {
        model_max: meta.and_then(|m| m.max_output_tokens),
        config_cap: overrides
            .max_output_tokens
            .or(settings.max_output_tokens_ceiling),
        learned_cap: adaptation.clamped_max_tokens.or(facts.output_cap),
        default_max: settings
            .anthropic_default_max_output_tokens
            .or(settings.max_output_tokens_unknown_default)
            .unwrap_or(8192),
    };
    let req_max_tokens = canonical_anthropic
        .get("max_tokens")
        .or_else(|| raw_door_body.get("max_completion_tokens"))
        .or_else(|| raw_door_body.get("max_output_tokens"))
        .and_then(Value::as_u64);
    let max_output_tokens = resolve_max_output_tokens(req_max_tokens, &limits);

    let mut control = infer_reasoning_control(
        canonical_anthropic,
        raw_door_body,
        no_thinking,
        overrides,
        settings,
        tier_hint,
    );
    let requested_effort = control.effort;
    if let Some(cap_eff) = adaptation.max_effort_cap {
        control.effort = Some(control.effort.map_or(cap_eff, |e| e.min(cap_eff)));
    }
    let reasoning_dialect = match dialect {
        UpstreamDialect::Anthropic => ReasoningDialect::AnthropicBudget,
        UpstreamDialect::OpenAiChat => ReasoningDialect::OpenAIChat,
        UpstreamDialect::OpenAiResponses => ReasoningDialect::OpenAIResponses,
        UpstreamDialect::Gemini => ReasoningDialect::GeminiBudget,
    };
    let supported_efforts: Option<Vec<ReasoningEffort>> = facts.effort_enum.clone().or_else(|| {
        meta.and_then(|m| m.reasoning.as_ref())
            .and_then(|r| r.supported_efforts.as_ref())
            .map(|list| {
                list.iter()
                    .filter_map(|s| ReasoningEffort::from_str_lossy(s))
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty())
    });
    let non_output_config_reasoning_rejected = facts
        .rejected_reasoning_fields
        .iter()
        .any(|f| f != "output_config" && f != "output_config.effort");
    let policy = adapt_reasoning_policy(
        &control,
        reasoning_dialect,
        supported_efforts.as_deref(),
        &facts.rejected_efforts,
        adaptation.strip_reasoning || non_output_config_reasoning_rejected,
        max_output_tokens,
    );
    let effective_effort = if policy.enabled { policy.effort } else { None };

    let mut downgraded_from_adaptive = false;
    let mut adjusted_canonical = canonical_anthropic.clone();
    if let Some(obj) = adjusted_canonical.as_object_mut() {
        obj.insert("max_tokens".to_string(), json!(max_output_tokens));
        let is_adaptive = obj
            .get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str)
            == Some("adaptive");
        if adaptation.strip_reasoning || !policy.enabled {
            obj.remove("thinking");
            obj.remove("reasoning");
        } else if let Some(budget) = adaptation.manual_thinking_budget
            && is_adaptive
        {
            downgraded_from_adaptive = true;
            if let Some(downgraded) =
                apply_manual_thinking_fallback(&Value::Object(obj.clone()), budget, false)
            {
                adjusted_canonical = downgraded;
            } else {
                obj.insert(
                    "thinking".to_string(),
                    json!({ "type": "enabled", "budget_tokens": budget }),
                );
            }
        } else if let Some(budget) = policy.budget_tokens {
            obj.insert(
                "thinking".to_string(),
                json!({ "type": "enabled", "budget_tokens": budget }),
            );
        }
    }

    let chat_replay_mode = if settings.chat_structured_reasoning {
        ReasoningReplayMode::ReasoningContent
    } else {
        ReasoningReplayMode::Disabled
    };
    let tool_max_len = facts
        .responses_tool_name_max_length
        .map(|cap| cap.clamp(MIN_TOOL_NAME_MAX_LENGTH, OPENAI_TOOL_NAME_MAX_LENGTH))
        .unwrap_or(OPENAI_TOOL_NAME_MAX_LENGTH);
    let mut codec = OpenAIToolNameCodec::from_anthropic_request(&adjusted_canonical, tool_max_len);
    let can_passthrough_same_dialect = !trim_applied
        && adaptation.clamped_max_tokens.is_none()
        && !downgraded_from_adaptive
        && !adaptation.strip_structured_output
        && !adaptation.sanitize_tool_schemas
        && !adaptation.strip_tool_strict
        && adaptation.cap_tools_count.is_none()
        && !adaptation.force_tool_choice_auto
        && !codec.has_aliases();

    let mut payload_val = match dialect {
        UpstreamDialect::Anthropic => {
            let mut body = adjusted_canonical.clone();
            let strip_effort = adaptation.strip_output_config_effort
                || facts.rejected_reasoning_fields.contains("output_config")
                || facts
                    .rejected_reasoning_fields
                    .contains("output_config.effort");
            if let Some(obj) = body.as_object_mut() {
                obj.insert("model".to_string(), Value::String(model_id.to_string()));
                if !strip_effort
                    && let Some(eff) = policy.effort
                    && policy.enabled
                    && !downgraded_from_adaptive
                {
                    let mut oc = obj
                        .get("output_config")
                        .and_then(Value::as_object)
                        .cloned()
                        .unwrap_or_default();
                    oc.insert("effort".to_string(), json!(eff.as_str()));
                    obj.insert("output_config".to_string(), Value::Object(oc));
                }
            }
            if strip_effort {
                strip_output_config_effort_in_body(&mut body);
            }
            body
        }
        UpstreamDialect::OpenAiChat => {
            let mut body = if door == WireDoor::ChatCompletions && can_passthrough_same_dialect {
                let mut b = raw_door_body.clone();
                if let Some(obj) = b.as_object_mut() {
                    obj.insert("model".to_string(), Value::String(model_id.to_string()));
                }
                b
            } else {
                let opts = AnthropicToOpenAIChatOptions {
                    reasoning_replay: chat_replay_mode,
                    target_model: Some(model_id.to_string()),
                    ..AnthropicToOpenAIChatOptions::default()
                };
                anthropic_request_to_openai_chat_with_codec(&adjusted_canonical, &opts, &mut codec)
            };
            if let Some(obj) = body.as_object_mut() {
                if obj.contains_key("max_completion_tokens") {
                    obj.insert(
                        "max_completion_tokens".to_string(),
                        json!(max_output_tokens),
                    );
                } else {
                    obj.insert("max_tokens".to_string(), json!(max_output_tokens));
                }
                if adaptation.strip_reasoning || !policy.enabled {
                    obj.remove("reasoning_effort");
                    obj.remove("reasoning");
                } else if let Some(eff) = policy.effort {
                    obj.insert("reasoning_effort".to_string(), json!(eff.as_str()));
                }
                if is_stream && !adaptation.strip_stream_usage {
                    obj.entry("stream_options".to_string())
                        .or_insert_with(|| json!({ "include_usage": true }));
                } else if adaptation.strip_stream_usage {
                    obj.remove("stream_options");
                }
            }
            if provider.provider_type == "gemini"
                || provider.provider_id == "gemini"
                || base.ends_with("/openai")
            {
                let _ = apply_gemini_request_quirks(&mut body, None, policy.enabled, None, None);
            }
            body
        }
        UpstreamDialect::OpenAiResponses => {
            let mut body = if door == WireDoor::Responses && can_passthrough_same_dialect {
                let mut b = raw_door_body.clone();
                if let Some(obj) = b.as_object_mut() {
                    obj.insert("model".to_string(), Value::String(model_id.to_string()));
                }
                b
            } else {
                anthropic_request_to_openai_responses_with_codec(
                    &adjusted_canonical,
                    Some(model_id),
                    &mut codec,
                )
            };
            if let Some(obj) = body.as_object_mut() {
                obj.insert("max_output_tokens".to_string(), json!(max_output_tokens));
                if is_chatgpt {
                    obj.insert("store".to_string(), Value::Bool(false));
                }
                if !obj.contains_key("parallel_tool_calls") {
                    obj.insert(
                        "parallel_tool_calls".to_string(),
                        Value::Bool(settings.responses_parallel_tool_calls),
                    );
                }
                if adaptation.strip_reasoning || !policy.enabled {
                    obj.remove("reasoning");
                } else if let Some(eff) = policy.effort {
                    obj.insert("reasoning".to_string(), json!({ "effort": eff.as_str() }));
                }
            }
            body
        }
        UpstreamDialect::Gemini => {
            let mut body = anthropic_request_to_gemini(&adjusted_canonical);
            let _ = apply_native_gemini_thought_signatures(&mut body, None, None, policy.enabled);
            body
        }
    };

    apply_parameter_policies(&mut payload_val, meta, overrides, is_stream, dialect);

    // Apply prompt cache lifetime adaptation / refusal stripping
    let mut sent_prompt_cache_ttl: Option<String> = None;
    if adaptation.strip_prompt_cache_ttl {
        strip_cache_control(&mut payload_val);
        if let Some(obj) = payload_val.as_object_mut() {
            obj.remove("prompt_cache_retention");
            if let Some(extra) = obj.get_mut("extra_body").and_then(Value::as_object_mut) {
                extra.remove("cache_control");
            }
        }
    } else {
        let tier_ttl = tier_prompt_cache_ttl(tier_hint, settings);
        let surface_name = match dialect {
            UpstreamDialect::Anthropic => "anthropic",
            UpstreamDialect::OpenAiChat => "openai_chat",
            UpstreamDialect::OpenAiResponses => "openai_responses",
            UpstreamDialect::Gemini => "gemini",
        };
        let prov_ttl = provider.provider_override_ttl.map(|v| v.to_string());
        let model_ttl = if overrides.clear_prompt_cache_ttl {
            Some("null")
        } else {
            overrides.prompt_cache_ttl.as_deref()
        };
        if let Some(fam) =
            prompt_cache_family_for_surface(surface_name, &provider.provider_id, model_id)
            && !fam.is_automatic()
            && let Some(ask) = resolve_prompt_cache_ask(
                model_ttl,
                prov_ttl.as_deref(),
                tier_ttl,
                Some(&settings.prompt_cache_ttl),
                &fam,
            )
        {
            let choice = choose_prompt_cache_lifetime(ask, &fam, &facts.refused_cache_ttls);
            if let Some(ref sent) = choice.sent {
                sent_prompt_cache_ttl = Some(sent.wire.clone());
            }
            match dialect {
                UpstreamDialect::Anthropic => {
                    apply_anthropic_prompt_cache_lifetime(&mut payload_val, Some(&choice))
                }
                UpstreamDialect::OpenAiChat => {
                    apply_chat_prompt_cache_lifetime(&mut payload_val, Some(&choice))
                }
                UpstreamDialect::OpenAiResponses => {
                    apply_responses_prompt_cache_lifetime(&mut payload_val, Some(&choice))
                }
                UpstreamDialect::Gemini => {
                    apply_gemini_prompt_cache_lifetime(&mut payload_val, Some(&choice))
                }
            }
        }
    }

    // Apply progressive refusal recovery mutations
    if adaptation.strip_history_thinking || facts.responses_reasoning_item_rejected {
        strip_thinking_from_messages(&mut payload_val);
    }
    if adaptation.strip_structured_output {
        let rewritten = match dialect {
            UpstreamDialect::Anthropic => apply_anthropic_structured_output_fallback(&payload_val),
            UpstreamDialect::OpenAiChat => apply_chat_structured_output_fallback(&payload_val),
            UpstreamDialect::OpenAiResponses => {
                apply_responses_structured_output_fallback(&payload_val)
            }
            UpstreamDialect::Gemini => None,
        };
        if let Some(updated) = rewritten {
            payload_val = updated;
        }
        strip_structured_output_fields(&mut payload_val);
    }
    if adaptation.strip_tool_strict {
        strip_tool_strict_in_body(&mut payload_val);
    }
    if adaptation.sanitize_tool_schemas {
        sanitize_tool_schemas_in_body(&mut payload_val);
    }
    if let Some(cap) = adaptation.cap_tools_count
        && let Some(tools) = payload_val.get_mut("tools").and_then(Value::as_array_mut)
        && tools.len() > cap
    {
        tools.truncate(cap);
    }
    if adaptation.force_tool_choice_auto
        && let Some(obj) = payload_val.as_object_mut()
        && obj.contains_key("tool_choice")
    {
        obj.insert("tool_choice".to_string(), json!("auto"));
    }

    let mut req_headers = reqwest::header::HeaderMap::new();
    req_headers.insert(
        reqwest::header::CONTENT_TYPE,
        reqwest::header::HeaderValue::from_static("application/json"),
    );
    if is_stream {
        req_headers.insert(
            reqwest::header::ACCEPT,
            reqwest::header::HeaderValue::from_static("text/event-stream"),
        );
    }

    for (k, v) in &provider.headers {
        if let (Ok(hk), Ok(hv)) = (
            reqwest::header::HeaderName::from_bytes(k.as_bytes()),
            reqwest::header::HeaderValue::from_str(v),
        ) {
            req_headers.insert(hk, hv);
        }
    }

    if let Some(cred) = slot
        && let Some(secret) = cred.secret.as_deref().filter(|s| !s.is_empty())
    {
        match dialect {
            UpstreamDialect::Anthropic => {
                if cred.kind == "oauth" {
                    req_headers.insert(
                        reqwest::header::AUTHORIZATION,
                        reqwest::header::HeaderValue::from_str(&format!("Bearer {secret}"))?,
                    );
                } else {
                    req_headers.insert(
                        reqwest::header::HeaderName::from_static("x-api-key"),
                        reqwest::header::HeaderValue::from_str(secret)?,
                    );
                }
                if !req_headers.contains_key("anthropic-version") {
                    req_headers.insert(
                        reqwest::header::HeaderName::from_static("anthropic-version"),
                        reqwest::header::HeaderValue::from_static("2023-06-01"),
                    );
                }
            }
            UpstreamDialect::Gemini => {
                req_headers.insert(
                    reqwest::header::HeaderName::from_static("x-goog-api-key"),
                    reqwest::header::HeaderValue::from_str(secret)?,
                );
            }
            UpstreamDialect::OpenAiChat | UpstreamDialect::OpenAiResponses => {
                req_headers.insert(
                    reqwest::header::AUTHORIZATION,
                    reqwest::header::HeaderValue::from_str(&format!("Bearer {secret}"))?,
                );
                if is_chatgpt
                    && let Some(acct) = cred.account_id.as_deref().filter(|a| !a.is_empty())
                    && !req_headers.contains_key("chatgpt-account-id")
                {
                    let _ = req_headers.insert(
                        reqwest::header::HeaderName::from_static("chatgpt-account-id"),
                        reqwest::header::HeaderValue::from_str(acct)?,
                    );
                }
            }
        }
    }

    if matches!(
        dialect,
        UpstreamDialect::OpenAiChat | UpstreamDialect::OpenAiResponses
    ) && !is_chatgpt
        && let Some(affinity_mode) = resolve_cache_affinity_mode(provider, settings)
        && let Some(digest) = resolve_cache_affinity_digest(inbound_headers, canonical_anthropic)
    {
        let sup_params = meta.and_then(|m| m.supported_parameters.as_deref());
        apply_cache_affinity(
            affinity_mode,
            &digest,
            &mut payload_val,
            &mut req_headers,
            sup_params,
        );
    }

    if let Some(mkt) = marketplace {
        for (hk, hv) in &mkt.headers {
            if let (Ok(name), Ok(val)) = (
                reqwest::header::HeaderName::from_bytes(hk.as_bytes()),
                reqwest::header::HeaderValue::from_str(hv),
            ) {
                req_headers.insert(name, val);
            }
        }
    }

    let sent_reasoning_field = payload_val.as_object().and_then(|obj| {
        if obj
            .get("thinking")
            .and_then(|t| t.get("type"))
            .and_then(Value::as_str)
            == Some("adaptive")
        {
            Some("thinking".to_string())
        } else if obj
            .get("output_config")
            .and_then(|oc| oc.get("effort"))
            .is_some()
        {
            Some("output_config.effort".to_string())
        } else {
            ["thinking", "reasoning_effort", "reasoning"]
                .into_iter()
                .find(|&k| obj.contains_key(k))
                .map(str::to_string)
        }
    });
    let sent_structured_output = payload_val.as_object().is_some_and(|obj| {
        obj.contains_key("response_format")
            || obj
                .get("output_config")
                .and_then(|o| o.get("format"))
                .is_some()
            || obj.get("text").and_then(|t| t.get("format")).is_some()
    });
    let sent_tools_count = payload_val
        .get("tools")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    let wire_body_preview = serde_json::to_string(&payload_val).unwrap_or_default();

    let (body, used_zstd) = if is_chatgpt {
        let (b, z) = encode_chatgpt_request_body(&payload_val, force_zstd)?;
        if z {
            req_headers.insert(
                reqwest::header::CONTENT_ENCODING,
                reqwest::header::HeaderValue::from_static("zstd"),
            );
        }
        (b, z)
    } else {
        (serde_json::to_vec(&payload_val)?, false)
    };

    let tool_name_codec = matches!(
        dialect,
        UpstreamDialect::OpenAiChat | UpstreamDialect::OpenAiResponses
    )
    .then(|| codec.has_aliases().then_some(codec))
    .flatten();

    Ok(BuiltUpstreamRequest {
        url,
        headers: req_headers,
        body,
        wire_body_preview,
        is_chatgpt_oauth: is_chatgpt,
        used_zstd,
        sent_reasoning_field,
        sent_structured_output,
        sent_tools_count,
        sent_prompt_cache_ttl,
        requested_effort,
        effective_effort,
        adaptation_reason: policy.reason,
        tool_name_codec,
    })
}

struct StreamAttemptContext {
    door: WireDoor,
    dialect: UpstreamDialect,
    provider_id: String,
    model_id: String,
    model_ref: String,
    requested_model: String,
    route_primary_model: Option<String>,
    route_chain: Option<String>,
    route_diverted_from: Option<String>,
    route_diversion: Option<String>,
    attempt_counter: i64,
    key_index: usize,
    key_label: Option<String>,
    proxy_label: Option<String>,
    proxy_slot_index: Option<usize>,
    proxy_url: Option<String>,
    config_dir: String,
    capture_bodies: bool,
    input_text: String,
    est_tokens_in: i64,
    input_image_count: i64,
    captured_images: Vec<mcc_sqlite::store::CapturedImageInput>,
    request_params: Option<Value>,
    wire_body_preview: String,
    captured_headers: Option<Value>,
    effective_effort: Option<String>,
    requested_effort: Option<String>,
    adaptation_reason: Option<String>,
    optimization: Option<String>,
    optimization_tokens_saved: Option<i64>,
    model_meta: Option<ModelMetaSnapshot>,
    holdback_seconds: f64,
    holdback_chars: usize,
    keepalive_idle_seconds: f64,
    keepalive_interval_seconds: f64,
    keepalive_max_seconds: f64,
    first_token_timeout_seconds: f64,
    stall_timeout_seconds: f64,
    reasoning_answer_timeout_seconds: f64,
    end_cleanly_after_commit: bool,
    resume_after_commit: bool,
    total_deadline: Option<Instant>,
    attempt_deadline: Option<Instant>,
    tool_name_codec: Option<OpenAIToolNameCodec>,
    harness: Option<String>,
    session_id: Option<String>,
    agent_id: Option<String>,
    parent_session_id: Option<String>,
    project_dir: Option<String>,
    request_tools: Vec<Value>,
    canonical_anthropic: Value,
    remaining_candidates: Vec<mcc_route::RouteCandidate>,
    live_snapshot: Arc<LiveSnapshotState>,
    settings: mcc_core::snapshot::SettingsSnapshot,
    request_id: String,
    started_at: Instant,
    attempt_start: Instant,
    _limiter_permit: Option<tokio::sync::OwnedSemaphorePermit>,
}

enum StreamOutcome {
    Response(Response),
    PreCommitFailure {
        status: Option<u16>,
        message: String,
        retryable: bool,
    },
}

enum UpstreamConverter {
    AnthropicPassthrough,
    OpenAiChat(ChatCompletionsStreamAssembler),
    OpenAiResponses(ResponsesStreamAssembler),
    Gemini(GeminiStreamAssembler),
}

impl UpstreamConverter {
    fn new(dialect: UpstreamDialect, model_id: &str, codec: Option<OpenAIToolNameCodec>) -> Self {
        match dialect {
            UpstreamDialect::Anthropic => Self::AnthropicPassthrough,
            UpstreamDialect::OpenAiChat => {
                Self::OpenAiChat(ChatCompletionsStreamAssembler::with_codec(model_id, codec))
            }
            UpstreamDialect::OpenAiResponses => {
                Self::OpenAiResponses(ResponsesStreamAssembler::with_codec(model_id, codec))
            }
            UpstreamDialect::Gemini => Self::Gemini(GeminiStreamAssembler::new(model_id)),
        }
    }

    /// Convert one parsed upstream SSE event into zero or more canonical Anthropic SSE frames.
    /// Returns `Err((status_opt, message))` if the upstream emitted an explicit SSE error frame.
    fn push_event(&mut self, ev: &SseEvent) -> Result<Vec<String>, (Option<u16>, String)> {
        if ev.data.trim() == "[DONE]" {
            return Ok(self.finish());
        }
        if ev.event.as_deref() == Some("error") {
            let msg = ev
                .data_json()
                .and_then(|v| {
                    v.get("error")
                        .and_then(|e| e.get("message"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                })
                .unwrap_or_else(|| ev.data.clone());
            return Err((Some(500), msg));
        }

        let Some(payload) = ev.data_json() else {
            return Ok(Vec::new());
        };
        if payload.get("error").is_some()
            && payload.get("choices").is_none()
            && payload.get("candidates").is_none()
            && payload.get("type").and_then(Value::as_str) != Some("response.failed")
        {
            let msg = payload
                .get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("Upstream SSE error")
                .to_string();
            return Err((Some(500), msg));
        }

        match self {
            Self::AnthropicPassthrough => Ok(vec![serialize_sse_event(ev)]),
            Self::OpenAiChat(asm) => Ok(asm.push_chunk(&payload)),
            Self::OpenAiResponses(asm) => Ok(asm.push_event(ev.event.as_deref(), &payload)),
            Self::Gemini(asm) => Ok(asm.push_chunk(&payload)),
        }
    }

    fn finish(&mut self) -> Vec<String> {
        match self {
            Self::AnthropicPassthrough => Vec::new(),
            Self::OpenAiChat(asm) => asm.finish(),
            Self::OpenAiResponses(asm) => asm.finish(),
            Self::Gemini(asm) => asm.finish(),
        }
    }
}

enum OutboundSseTranslator {
    Messages,
    ChatCompletions(AnthropicToOpenAIChatStream),
    Responses(AnthropicToOpenAIResponsesStream),
}

impl OutboundSseTranslator {
    fn new(door: WireDoor, request_tools: Vec<Value>) -> Self {
        match door {
            WireDoor::Messages => Self::Messages,
            WireDoor::ChatCompletions => {
                Self::ChatCompletions(AnthropicToOpenAIChatStream::default())
            }
            WireDoor::Responses => {
                Self::Responses(AnthropicToOpenAIResponsesStream::with_tools(request_tools))
            }
        }
    }

    fn translate_frame(&mut self, anthropic_frame: &str) -> String {
        match self {
            Self::Messages => anthropic_frame.to_string(),
            Self::ChatCompletions(stream) => stream.push_frame(anthropic_frame),
            Self::Responses(stream) => stream.push_frame(anthropic_frame),
        }
    }
}

fn unix_now_f64() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn sse_frame_has_thinking_delta(frame: &str) -> bool {
    mcc_wire::parse_sse_events(frame).into_iter().any(|ev| {
        ev.data_json().is_some_and(|v| {
            v.get("delta")
                .and_then(|d| d.get("type"))
                .and_then(Value::as_str)
                == Some("thinking_delta")
        })
    })
}

fn sse_frame_has_visible_delta(frame: &str) -> bool {
    mcc_wire::parse_sse_events(frame).into_iter().any(|ev| {
        ev.data_json().is_some_and(|v| {
            let t = v.get("type").and_then(Value::as_str);
            if t == Some("content_block_delta") {
                matches!(
                    v.get("delta")
                        .and_then(|d| d.get("type"))
                        .and_then(Value::as_str),
                    Some("text_delta" | "input_json_delta")
                )
            } else if t == Some("content_block_start") {
                v.get("content_block")
                    .and_then(|b| b.get("type"))
                    .and_then(Value::as_str)
                    == Some("tool_use")
            } else {
                false
            }
        })
    })
}

fn record_pre_commit_failure(
    attempts_log: &mut Vec<RouteAttemptInput>,
    ctx: &StreamAttemptContext,
    error_kind: &str,
    message: &str,
) {
    attempts_log.push(RouteAttemptInput {
        attempt: ctx.attempt_counter,
        provider: Some(ctx.provider_id.clone()),
        model_ref: Some(ctx.model_ref.clone()),
        outcome: "error".to_string(),
        error_kind: Some(error_kind.to_string()),
        error_message: Some(message.to_string()),
        duration_ms: Some(ctx.attempt_start.elapsed().as_secs_f64() * 1000.0),
        key_index: Some(ctx.key_index as i64),
        key_label: ctx.key_label.clone(),
        proxy_label: ctx.proxy_label.clone(),
        ..RouteAttemptInput::default()
    });
}

fn build_clean_stop_frames(
    outbound: &mut OutboundSseTranslator,
    message_stop_seen: bool,
) -> String {
    if message_stop_seen {
        return String::new();
    }
    let delta_frame = format_anthropic_sse(
        "message_delta",
        &json!({
            "type": "message_delta",
            "delta": { "stop_reason": "end_turn", "stop_sequence": null },
            "usage": { "output_tokens": 0 }
        }),
    );
    let stop_frame = format_anthropic_sse("message_stop", &json!({ "type": "message_stop" }));
    let mut out = String::new();
    out.push_str(&outbound.translate_frame(&delta_frame));
    out.push_str(&outbound.translate_frame(&stop_frame));
    out
}

async fn attempt_post_commit_continuation(
    state: &GatewayState,
    ctx: &StreamAttemptContext,
    ledger: &mut AnthropicStreamLedger,
    outbound: &mut OutboundSseTranslator,
    tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
) -> bool {
    if !ctx.resume_after_commit
        || ctx.door != WireDoor::Messages
        || ctx.remaining_candidates.is_empty()
    {
        return false;
    }
    let partial_msg = ledger.to_message();
    let partial_content = partial_msg
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if partial_content.is_empty() {
        return false;
    }
    let mut cont_canonical = ctx.canonical_anthropic.clone();
    if let Some(msgs) = cont_canonical
        .get_mut("messages")
        .and_then(Value::as_array_mut)
    {
        msgs.push(json!({
            "role": "assistant",
            "content": partial_content,
        }));
        msgs.push(json!({
            "role": "user",
            "content": "Continue seamlessly from exactly where you stopped without repeating prior text.",
        }));
    }

    for cand in &ctx.remaining_candidates {
        let Some(provider) = ctx.live_snapshot.providers_by_id.get(&cand.provider_id) else {
            continue;
        };
        let dialect = detect_upstream_dialect(provider);
        let cred = provider.credentials.iter().find(|c| c.enabled);
        let Ok(built) = build_upstream_request(BuildUpstreamParams {
            door: WireDoor::Messages,
            dialect,
            provider,
            slot: cred,
            model_id: &cand.model_id,
            inbound_headers: &HeaderMap::new(),
            raw_door_body: &cont_canonical,
            canonical_anthropic: &cont_canonical,
            trim_applied: false,
            is_stream: true,
            force_zstd: false,
            no_thinking: false,
            overrides: &OverrideParams::default(),
            facts: &ModelLearnedFacts::default(),
            adaptation: &AttemptAdaptation::default(),
            meta: ctx.live_snapshot.models_metadata.get(&cand.model_ref),
            settings: &ctx.settings,
            tier_hint: None,
            marketplace: None,
        }) else {
            continue;
        };
        let Ok(client) = state.upstream_pool.client_for_proxy_with_timeouts(
            None,
            ctx.settings.connect_timeout,
            ctx.settings.read_timeout,
        ) else {
            continue;
        };
        let Ok(resp) = client
            .post(&built.url)
            .headers(built.headers)
            .body(built.body)
            .send()
            .await
        else {
            continue;
        };
        if !resp.status().is_success() {
            continue;
        }
        let mut byte_stream = resp.bytes_stream();
        let mut line_buf = Vec::new();
        let mut sse_parser = IncrementalSseParser::default();
        let mut converter = UpstreamConverter::new(dialect, &cand.model_id, built.tool_name_codec);
        let mut emitted_any = false;
        let mut block_started = false;
        let cont_block_idx = partial_content.len();

        while let Some(chunk_res) = byte_stream.next().await {
            let Ok(chunk) = chunk_res else {
                break;
            };
            line_buf.extend_from_slice(&chunk);
            let text = drain_complete_lines(&mut line_buf);
            if text.is_empty() {
                continue;
            }
            for ev in sse_parser.push(&text) {
                let Ok(frames) = converter.push_event(&ev) else {
                    break;
                };
                let mut batch = String::new();
                for frame in frames {
                    for parsed in mcc_wire::parse_sse_events(&frame) {
                        let Some(val) = parsed.data_json() else {
                            continue;
                        };
                        if val.get("type").and_then(Value::as_str) == Some("content_block_delta")
                            && val
                                .get("delta")
                                .and_then(|d| d.get("type"))
                                .and_then(Value::as_str)
                                == Some("text_delta")
                        {
                            if !block_started {
                                block_started = true;
                                let start_ev = format_anthropic_sse(
                                    "content_block_start",
                                    &json!({
                                        "type": "content_block_start",
                                        "index": cont_block_idx,
                                        "content_block": { "type": "text", "text": "" }
                                    }),
                                );
                                batch.push_str(&outbound.translate_frame(&start_ev));
                            }
                            let delta_text = val
                                .get("delta")
                                .and_then(|d| d.get("text"))
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            if !delta_text.is_empty() {
                                emitted_any = true;
                                let delta_ev = format_anthropic_sse(
                                    "content_block_delta",
                                    &json!({
                                        "type": "content_block_delta",
                                        "index": cont_block_idx,
                                        "delta": { "type": "text_delta", "text": delta_text }
                                    }),
                                );
                                for p_ev in mcc_wire::parse_sse_events(&delta_ev) {
                                    ledger.feed_event(&p_ev);
                                }
                                batch.push_str(&outbound.translate_frame(&delta_ev));
                            }
                        }
                    }
                }
                if !batch.is_empty() {
                    let _ = tx.send(Ok(Bytes::from(batch))).await;
                }
            }
        }
        if block_started {
            let stop_blk = format_anthropic_sse(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": cont_block_idx }),
            );
            let close_tail = build_clean_stop_frames(outbound, false);
            let mut combined = outbound.translate_frame(&stop_blk);
            combined.push_str(&close_tail);
            let _ = tx.send(Ok(Bytes::from(combined))).await;
        }
        if emitted_any {
            return true;
        }
    }
    false
}

async fn drive_streaming_attempt(
    state: Arc<GatewayState>,
    resp: reqwest::Response,
    ctx: StreamAttemptContext,
    attempts_log: &mut Vec<RouteAttemptInput>,
    inflight_guard: &mut Option<InFlightGuard>,
) -> StreamOutcome {
    let mut byte_stream = resp.bytes_stream();
    let mut line_buf: Vec<u8> = Vec::new();
    let mut sse_parser = IncrementalSseParser::default();
    let mut converter =
        UpstreamConverter::new(ctx.dialect, &ctx.model_id, ctx.tool_name_codec.clone());
    let mut outbound = OutboundSseTranslator::new(ctx.door, ctx.request_tools.clone());
    let mut holdback = RecoveryHoldbackBuffer::default();
    if ctx.holdback_seconds > 0.0 {
        holdback.holdback_seconds = ctx.holdback_seconds;
    }
    if ctx.holdback_chars > 0 {
        holdback.holdback_chars = ctx.holdback_chars;
    }
    let mut ledger = AnthropicStreamLedger::new();
    let mut ttft_ms: Option<f64> = None;
    let mut eof_reached = false;
    let mut pre_commit_outbound_frames: Vec<String> = Vec::new();

    let pre_byte_deadline = compute_pre_byte_deadline(
        ctx.attempt_start,
        ctx.first_token_timeout_seconds,
        ctx.attempt_deadline,
        ctx.total_deadline,
    );
    let mut last_activity = Instant::now();
    let mut thinking_started_at: Option<Instant> = None;
    let mut has_visible_output = false;

    while !holdback.is_committed() {
        let now = Instant::now();
        let mut next_dl = pre_byte_deadline;
        if ctx.stall_timeout_seconds > 0.0 && ctx.stall_timeout_seconds.is_finite() {
            let stall_dl = last_activity + Duration::from_secs_f64(ctx.stall_timeout_seconds);
            next_dl = Some(next_dl.map_or(stall_dl, |d| d.min(stall_dl)));
        }
        if let Some(t_start) = thinking_started_at
            && !has_visible_output
            && ctx.reasoning_answer_timeout_seconds > 0.0
            && ctx.reasoning_answer_timeout_seconds.is_finite()
        {
            let r_dl = t_start + Duration::from_secs_f64(ctx.reasoning_answer_timeout_seconds);
            next_dl = Some(next_dl.map_or(r_dl, |d| d.min(r_dl)));
        }

        let next_item = if let Some(dl) = next_dl {
            let rem = dl.saturating_duration_since(now);
            if rem.is_zero() {
                holdback.discard_for_restart();
                let kind = if thinking_started_at.is_some() && !has_visible_output {
                    "reasoning_answer_timeout"
                } else {
                    "stream_timeout"
                };
                let msg = format!("Upstream stream timed out pre-commit ({kind})");
                record_pre_commit_failure(attempts_log, &ctx, kind, &msg);
                return StreamOutcome::PreCommitFailure {
                    status: None,
                    message: msg,
                    retryable: true,
                };
            }
            match tokio::time::timeout(rem, byte_stream.next()).await {
                Ok(item) => item,
                Err(_) => {
                    holdback.discard_for_restart();
                    let kind = if thinking_started_at.is_some() && !has_visible_output {
                        "reasoning_answer_timeout"
                    } else {
                        "stream_timeout"
                    };
                    let msg = format!("Upstream stream timed out pre-commit ({kind})");
                    record_pre_commit_failure(attempts_log, &ctx, kind, &msg);
                    return StreamOutcome::PreCommitFailure {
                        status: None,
                        message: msg,
                        retryable: true,
                    };
                }
            }
        } else {
            byte_stream.next().await
        };

        match next_item {
            Some(Ok(chunk)) => {
                last_activity = Instant::now();
                line_buf.extend_from_slice(&chunk);
                let text = drain_complete_lines(&mut line_buf);
                if text.is_empty() {
                    continue;
                }
                let events = sse_parser.push(&text);
                for ev in events {
                    let frames = match converter.push_event(&ev) {
                        Ok(f) => f,
                        Err((status, msg)) => {
                            holdback.discard_for_restart();
                            record_pre_commit_failure(
                                attempts_log,
                                &ctx,
                                "stream_pre_commit_error",
                                &msg,
                            );
                            return StreamOutcome::PreCommitFailure {
                                status,
                                message: msg,
                                retryable: true,
                            };
                        }
                    };
                    for frame in frames {
                        if !has_visible_output && sse_frame_has_thinking_delta(&frame) {
                            thinking_started_at.get_or_insert_with(Instant::now);
                        }
                        if sse_frame_has_visible_delta(&frame) {
                            has_visible_output = true;
                        }
                        for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                            ledger.feed_event(&parsed_ev);
                        }
                        let decision = holdback.on_chunk(&frame, unix_now_f64());
                        if ttft_ms.is_none() && decision.visible_chars > 0 {
                            ttft_ms = Some(ctx.started_at.elapsed().as_secs_f64() * 1000.0);
                        }
                        if decision.committed {
                            for f in decision.emit_frames {
                                pre_commit_outbound_frames.push(outbound.translate_frame(&f));
                            }
                            break;
                        }
                    }
                    if holdback.is_committed() {
                        break;
                    }
                }
            }
            Some(Err(err)) => {
                let msg = format!("Upstream stream interrupted pre-commit: {err}");
                holdback.discard_for_restart();
                record_pre_commit_failure(attempts_log, &ctx, "stream_transport", &msg);
                return StreamOutcome::PreCommitFailure {
                    status: None,
                    message: msg,
                    retryable: true,
                };
            }
            None => {
                eof_reached = true;
                if !line_buf.is_empty() {
                    let rem = String::from_utf8_lossy(&line_buf).into_owned();
                    line_buf.clear();
                    for ev in sse_parser.push(&rem) {
                        if let Ok(frames) = converter.push_event(&ev) {
                            for frame in frames {
                                for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                                    ledger.feed_event(&parsed_ev);
                                }
                                let decision = holdback.on_chunk(&frame, unix_now_f64());
                                if decision.committed {
                                    for f in decision.emit_frames {
                                        pre_commit_outbound_frames
                                            .push(outbound.translate_frame(&f));
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(ev) = sse_parser.finish()
                    && let Ok(frames) = converter.push_event(&ev)
                {
                    for frame in frames {
                        for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                            ledger.feed_event(&parsed_ev);
                        }
                        let decision = holdback.on_chunk(&frame, unix_now_f64());
                        if decision.committed {
                            for f in decision.emit_frames {
                                pre_commit_outbound_frames.push(outbound.translate_frame(&f));
                            }
                        }
                    }
                }
                for frame in converter.finish() {
                    for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                        ledger.feed_event(&parsed_ev);
                    }
                    let decision = holdback.on_chunk(&frame, unix_now_f64());
                    if decision.committed {
                        for f in decision.emit_frames {
                            pre_commit_outbound_frames.push(outbound.translate_frame(&f));
                        }
                    }
                }
                for frame in holdback.flush_on_eof() {
                    pre_commit_outbound_frames.push(outbound.translate_frame(&frame));
                }
                break;
            }
        }
    }

    if pre_commit_outbound_frames.is_empty() && eof_reached {
        let msg = "Upstream stream ended empty before emitting any events".to_string();
        record_pre_commit_failure(attempts_log, &ctx, "empty_stream", &msg);
        return StreamOutcome::PreCommitFailure {
            status: None,
            message: msg,
            retryable: true,
        };
    }

    let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let initial_payload = pre_commit_outbound_frames.concat();
    let initial_stop_seen = initial_payload.contains("message_stop");
    if !initial_payload.is_empty() {
        let _ = tx.send(Ok(Bytes::from(initial_payload))).await;
    }

    let resp_request_id = ctx.request_id.clone();
    let needs_openai_rid = ctx.door.needs_openai_request_id();
    let attempts_snapshot = attempts_log.clone();
    let stream_inflight_guard = inflight_guard.as_mut().map(InFlightGuard::arm_clone);
    tokio::spawn(async move {
        let _inflight_guard = stream_inflight_guard;
        let mut ctx = ctx;
        let _limiter_permit = ctx._limiter_permit.take();
        let mut keepalive_frames: i64 = 0;
        let mut silence_elapsed_s = 0.0f64;
        let mut idle_wait_s = ctx.keepalive_idle_seconds;
        let mut stream_aborted_midstream = false;
        let mut message_stop_seen = initial_stop_seen;

        if !eof_reached {
            loop {
                let mut wait_cap: Option<Duration> = None;
                if let Some(dl) = ctx.attempt_deadline.or(ctx.total_deadline) {
                    wait_cap = Some(dl.saturating_duration_since(Instant::now()));
                }
                if ctx.stall_timeout_seconds > 0.0 && ctx.stall_timeout_seconds.is_finite() {
                    let stall_rem = Duration::from_secs_f64(
                        (ctx.stall_timeout_seconds - silence_elapsed_s).max(0.0),
                    );
                    wait_cap = Some(wait_cap.map_or(stall_rem, |w| w.min(stall_rem)));
                }

                let keepalive_active = ctx.keepalive_idle_seconds > 0.0
                    && (ctx.keepalive_max_seconds <= 0.0
                        || silence_elapsed_s < ctx.keepalive_max_seconds);

                let next_res = if keepalive_active {
                    let ka_wait = Duration::from_secs_f64(idle_wait_s.max(0.5));
                    let step = wait_cap.map_or(ka_wait, |w| w.min(ka_wait));
                    match tokio::time::timeout(step, byte_stream.next()).await {
                        Ok(Some(item)) => Some(item),
                        Ok(None) => None,
                        Err(_) => {
                            silence_elapsed_s += step.as_secs_f64();
                            let deadline_hit = ctx
                                .attempt_deadline
                                .or(ctx.total_deadline)
                                .is_some_and(|dl| Instant::now() >= dl)
                                || (ctx.stall_timeout_seconds > 0.0
                                    && silence_elapsed_s >= ctx.stall_timeout_seconds);
                            if deadline_hit {
                                stream_aborted_midstream = true;
                                break;
                            }
                            idle_wait_s = ctx.keepalive_interval_seconds.max(1.0);
                            let ka_frame = match ctx.door {
                                WireDoor::Messages => {
                                    format_anthropic_sse("ping", &json!({ "type": "ping" }))
                                }
                                WireDoor::ChatCompletions | WireDoor::Responses => {
                                    ": keepalive\n\n".to_string()
                                }
                            };
                            keepalive_frames += 1;
                            if tx.send(Ok(Bytes::from(ka_frame))).await.is_err() {
                                break;
                            }
                            continue;
                        }
                    }
                } else if let Some(cap) = wait_cap {
                    if cap.is_zero() {
                        stream_aborted_midstream = true;
                        break;
                    }
                    match tokio::time::timeout(cap, byte_stream.next()).await {
                        Ok(item) => item,
                        Err(_) => {
                            stream_aborted_midstream = true;
                            break;
                        }
                    }
                } else {
                    byte_stream.next().await
                };

                let Some(next_chunk) = next_res else {
                    break;
                };
                silence_elapsed_s = 0.0;
                idle_wait_s = ctx.keepalive_idle_seconds;
                match next_chunk {
                    Ok(chunk) => {
                        line_buf.extend_from_slice(&chunk);
                        let text = drain_complete_lines(&mut line_buf);
                        if text.is_empty() {
                            continue;
                        }
                        let mut out_batch = String::new();
                        for ev in sse_parser.push(&text) {
                            match converter.push_event(&ev) {
                                Ok(frames) => {
                                    for frame in frames {
                                        if frame.contains("message_stop") {
                                            message_stop_seen = true;
                                        }
                                        for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                                            ledger.feed_event(&parsed_ev);
                                        }
                                        if ttft_ms.is_none() {
                                            ttft_ms = Some(
                                                ctx.started_at.elapsed().as_secs_f64() * 1000.0,
                                            );
                                        }
                                        let translated = outbound.translate_frame(&frame);
                                        if !translated.is_empty() {
                                            state.inflight.mark_stream_chunk(
                                                &ctx.request_id,
                                                translated.chars().count() as i64,
                                                ttft_ms,
                                            );
                                        }
                                        out_batch.push_str(&translated);
                                    }
                                }
                                Err((_, msg)) => {
                                    let err_ev = format_anthropic_sse(
                                        "error",
                                        &anthropic_error_payload(
                                            "api_error",
                                            &msg,
                                            Some(&ctx.request_id),
                                        ),
                                    );
                                    out_batch.push_str(&outbound.translate_frame(&err_ev));
                                }
                            }
                        }
                        if !out_batch.is_empty()
                            && tx.send(Ok(Bytes::from(out_batch))).await.is_err()
                        {
                            break;
                        }
                    }
                    Err(err) => {
                        stream_aborted_midstream = true;
                        if !ctx.resume_after_commit && !ctx.end_cleanly_after_commit {
                            let _ = tx.send(Err(std::io::Error::other(err))).await;
                        }
                        break;
                    }
                }
            }

            if !stream_aborted_midstream {
                let mut tail_batch = String::new();
                if !line_buf.is_empty() {
                    let rem = String::from_utf8_lossy(&line_buf).into_owned();
                    for ev in sse_parser.push(&rem) {
                        if let Ok(frames) = converter.push_event(&ev) {
                            for frame in frames {
                                for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                                    ledger.feed_event(&parsed_ev);
                                }
                                tail_batch.push_str(&outbound.translate_frame(&frame));
                            }
                        }
                    }
                }
                if let Some(ev) = sse_parser.finish()
                    && let Ok(frames) = converter.push_event(&ev)
                {
                    for frame in frames {
                        for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                            ledger.feed_event(&parsed_ev);
                        }
                        tail_batch.push_str(&outbound.translate_frame(&frame));
                    }
                }
                for frame in converter.finish() {
                    for parsed_ev in mcc_wire::parse_sse_events(&frame) {
                        ledger.feed_event(&parsed_ev);
                    }
                    tail_batch.push_str(&outbound.translate_frame(&frame));
                }
                if !tail_batch.is_empty() {
                    let _ = tx.send(Ok(Bytes::from(tail_batch))).await;
                }
            } else if !message_stop_seen {
                let resumed =
                    attempt_post_commit_continuation(&state, &ctx, &mut ledger, &mut outbound, &tx)
                        .await;
                if !resumed && ctx.end_cleanly_after_commit {
                    let tail = build_clean_stop_frames(&mut outbound, message_stop_seen);
                    if !tail.is_empty() {
                        let _ = tx.send(Ok(Bytes::from(tail))).await;
                    }
                }
            }
        }

        // Record full stream telemetry upon completion
        let agg = ledger.to_message();
        let (output_text, thinking_text, tool_calls) = extract_anthropic_output_summary(&agg);
        let usage = agg.get("usage");
        let tokens_in = usage
            .and_then(|u| u.get("input_tokens"))
            .and_then(Value::as_i64);
        let tokens_out = usage
            .and_then(|u| u.get("output_tokens"))
            .and_then(Value::as_i64);
        let cache_read = usage
            .and_then(|u| u.get("cache_read_input_tokens"))
            .and_then(Value::as_i64);
        let cache_write = usage
            .and_then(|u| u.get("cache_creation_input_tokens"))
            .and_then(Value::as_i64);
        let (cache_write_5m, cache_write_1h) =
            usage.map(extract_cache_write_split).unwrap_or((None, None));
        let reasoning_tokens = extract_reasoning_tokens(usage, None);
        let (cost_usd, cost_source) = compute_cost_usd_with_split(
            ctx.model_meta.as_ref(),
            CostUsageInput {
                reported_usd: None,
                tokens_in,
                tokens_out,
                cache_read_tokens: cache_read,
                cache_write_tokens: cache_write,
                cache_write_1h_tokens: cache_write_1h,
                cache_write_1h_price_per_million: ctx
                    .model_meta
                    .as_ref()
                    .and_then(|m| m.cache_write_1h_price),
            },
        );
        let duration_ms = ctx.started_at.elapsed().as_secs_f64() * 1000.0;
        let winner_ms = ctx.attempt_start.elapsed().as_secs_f64() * 1000.0;

        let mut final_attempts = attempts_snapshot;
        final_attempts.push(RouteAttemptInput {
            attempt: ctx.attempt_counter,
            provider: Some(ctx.provider_id.clone()),
            model_ref: Some(ctx.model_ref.clone()),
            outcome: "success".to_string(),
            duration_ms: Some(winner_ms),
            params: ctx.request_params.clone(),
            wire_body: Some(ctx.wire_body_preview.clone()),
            reasoning_emitted: (!thinking_text.is_empty()).then_some(true),
            tokens_in,
            tokens_out,
            cost_usd,
            cost_source: cost_source.clone(),
            ttft_ms,
            key_index: Some(ctx.key_index as i64),
            key_label: ctx.key_label.clone(),
            proxy_label: ctx.proxy_label.clone(),
            ..RouteAttemptInput::default()
        });

        let record = build_request_record(TelemetryRecordParams {
            request_id: ctx.request_id,
            endpoint: ctx.door.path().to_string(),
            protocol: ctx.door.protocol().to_string(),
            requested_model: Some(ctx.requested_model),
            provider: Some(ctx.provider_id.clone()),
            resolved_model: Some(ctx.model_ref.clone()),
            route_attempt: Some(ctx.attempt_counter),
            route_primary_model: ctx.route_primary_model,
            route_chain: ctx.route_chain,
            route_diverted_from: ctx.route_diverted_from,
            route_diversion: ctx.route_diversion,
            stream: true,
            capture_bodies: ctx.capture_bodies,
            input_text: ctx.input_text,
            output_text,
            thinking_text,
            tool_calls,
            reasoning: ctx.effective_effort,
            requested_reasoning: ctx.requested_effort,
            reasoning_adaptation: ctx.adaptation_reason,
            params: ctx.request_params,
            headers: ctx.captured_headers,
            tokens_in,
            tokens_out,
            est_tokens_in: Some(ctx.est_tokens_in),
            input_image_count: (ctx.input_image_count > 0).then_some(ctx.input_image_count),
            images: ctx.captured_images,
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            cache_write_5m_tokens: cache_write_5m,
            cache_write_1h_tokens: cache_write_1h,
            reasoning_tokens,
            ttft_ms,
            ttft_winner_ms: ttft_ms,
            duration_ms,
            status: "success".to_string(),
            key_index: Some(ctx.key_index as i64),
            key_label: ctx.key_label,
            optimization: ctx.optimization,
            optimization_tokens_saved: ctx.optimization_tokens_saved,
            cost_usd,
            cost_source,
            harness: ctx.harness,
            session_id: ctx.session_id,
            agent_id: ctx.agent_id,
            parent_session_id: ctx.parent_session_id,
            project_dir: ctx.project_dir,
            keepalive_frames: (keepalive_frames > 0).then_some(keepalive_frames),
            tools: ctx.request_tools,
            attempts: final_attempts,
            ..TelemetryRecordParams::default()
        });
        state.telemetry.enqueue(Some(&ctx.config_dir), record);
        mark_attempt_success(
            &state,
            &ctx.provider_id,
            ctx.key_index,
            ctx.proxy_slot_index,
            ctx.proxy_url.as_deref(),
        );
        let mut rh = state.route_health.lock().expect("route health lock");
        rh.record_success(&ctx.model_ref, &ctx.settings);
    });

    let body_stream = futures_util::stream::poll_fn(move |cx| rx.poll_recv(cx));
    let mut response = Response::new(Body::from_stream(body_stream));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        axum::http::header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    response.headers_mut().insert(
        axum::http::header::CACHE_CONTROL,
        HeaderValue::from_static("no-cache"),
    );
    response
        .headers_mut()
        .insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
    if needs_openai_rid && let Ok(val) = HeaderValue::from_str(&resp_request_id) {
        response.headers_mut().insert("x-request-id", val);
    }
    attach_gateway_headers(response.headers_mut(), &resp_request_id);
    StreamOutcome::Response(response)
}

fn drain_complete_lines(buf: &mut Vec<u8>) -> String {
    let Some(last_nl) = buf.iter().rposition(|&b| b == b'\n') else {
        return String::new();
    };
    let rest = buf.split_off(last_nl + 1);
    let complete = std::mem::replace(buf, rest);
    String::from_utf8_lossy(&complete).into_owned()
}

/// Ensure a normalized `Map` helper is available when callers inspect model overrides.
pub fn empty_json_map() -> Map<String, Value> {
    Map::new()
}
