//! Native Rust HTTP/SSE data-plane gateway (`MCC_RUST_DATA_PLANE=1`).
//!
//! Handles `/v1/messages/count_tokens`, `/v1/models`, and `/v1/{messages,chat/completions,responses}`
//! natively using `mcc-wire`, `mcc-route`, `mcc-sqlite`, and `reqwest`, while safely delegating
//! Python-only features (websearch server tools, expired OAuth refresh, unconfigured routes) to
//! the supervised internal Python backend.

use std::collections::HashSet;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::Body;
use axum::extract::{ConnectInfo, State};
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
    chat_prompt_cache_family_for, choose_prompt_cache_lifetime, prompt_cache_family_for,
    resolve_prompt_cache_ask, strip_cache_control,
};
use mcc_route::reasoning_gating::{
    OutputTokenLimits, ReasoningControl, ReasoningDialect, ReasoningEffort, adapt_reasoning_policy,
    resolve_max_output_tokens,
};
use mcc_route::recovery::{RecoveryActionPlan, RecoveryContext, classify_recovery_complaint};
use mcc_route::{
    ExecutionFailure, FailureKind, LazyRouteChain, RotatingAttemptPlanner, RouteRequest,
    classify_provider_failure, resolve_route_plan,
};
use mcc_sqlite::store::RouteAttemptInput;
use mcc_wire::anthropic::{
    AnthropicToOpenAIChatStream, ReasoningReplayMode, anthropic_error_payload,
    anthropic_message_to_openai_chat, anthropic_request_to_openai_chat,
};
use mcc_wire::gemini::{
    GeminiStreamAssembler, anthropic_request_to_gemini, gemini_response_to_anthropic,
};
use mcc_wire::openai_chat::{
    ChatCompletionsStreamAssembler, openai_chat_request_to_anthropic,
    openai_chat_response_to_anthropic,
};
use mcc_wire::openai_responses::{
    AnthropicToOpenAIResponsesStream, ResponsesStreamAssembler,
    anthropic_message_to_openai_responses, anthropic_request_to_openai_responses,
    openai_responses_request_to_anthropic, openai_responses_response_to_anthropic,
};
use mcc_wire::sse::{
    AnthropicStreamLedger, IncrementalSseParser, SseEvent, format_anthropic_sse,
    serialize_sse_event,
};
use mcc_wire::{ImageTokenFamily, RecoveryHoldbackBuffer, TokenCountRequest, get_token_count};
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
use crate::snapshot_watch::{LiveSnapshotState, OverrideParams, SharedSnapshot};
use crate::telemetry::{
    InFlightAttemptUpdate, InFlightEntry, InFlightRegistry, TelemetryRecordParams,
    TelemetryRecorder, build_request_record, compute_cost_usd, count_request_images,
    extract_anthropic_output_summary, extract_client_meta_with_settings,
    extract_input_text_summary, extract_request_params_json, now_unix_seconds,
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

    let req: TokenCountRequest = match serde_json::from_slice(&body_bytes) {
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

    let input_tokens = get_token_count(
        &req.messages,
        req.system.as_ref(),
        req.tools.as_deref(),
        ImageTokenFamily::Anthropic,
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

    // 3. Compatibility Claude protocol aliases
    for (id, display_name, created_at) in SUPPORTED_CLAUDE_MODELS {
        if seen.insert(id.to_string()) {
            let meta = live.models_metadata.get(id);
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
                "metadata": model_metadata_json(meta),
            }));
        }
    }

    // 4. Tier aliases (`mcc/*` + `anthropic/mcc/*`)
    let emit_harness_aliases = snapshot.is_some_and(|s| s.settings.harness_tier_aliases);
    for (tier, label, family_tier, is_default) in TIER_SPECS {
        let bare = format!("mcc/{tier}");
        let gw = format!("anthropic/{bare}");
        let primary = snapshot.and_then(|s| tier_primary_ref(s, tier));
        let display = match &primary {
            Some(p) => format!("{label} — {p}"),
            None => label.to_string(),
        };
        let tier_meta = live
            .models_metadata
            .get(&gw)
            .or_else(|| primary.as_deref().and_then(|p| live.models_metadata.get(p)));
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
        if emit_harness_aliases
            && let Some(snap) = snapshot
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

    let canonical_id = if live.models_metadata.contains_key(&gw_id) {
        gw_id.as_str()
    } else {
        model_ref
    };
    if supports_thinking != Some(false) && seen.insert(canonical_id.to_string()) {
        models.push(json!({
            "object": "model",
            "created": 0,
            "owned_by": DEFAULT_DISTRIBUTION,
            "created_at": DISCOVERED_MODEL_CREATED_AT,
            "display_name": meta.and_then(|m| m.display_name.clone()).unwrap_or_else(|| model_ref.to_string()),
            "id": canonical_id,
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

fn detect_upstream_dialect(provider: &ProviderSnapshot) -> UpstreamDialect {
    let ptype = provider.provider_type.trim().to_ascii_lowercase();
    let pid = provider.provider_id.trim().to_ascii_lowercase();
    if matches!(ptype.as_str(), "anthropic" | "anthropic_oauth")
        || matches!(pid.as_str(), "anthropic" | "anthropic_oauth")
    {
        return UpstreamDialect::Anthropic;
    }
    if ptype == "gemini" || pid == "gemini" {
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
    max_effort_cap: Option<ReasoningEffort>,
    strip_history_thinking: bool,
    strip_structured_output: bool,
    sanitize_tool_schemas: bool,
    cap_tools_count: Option<usize>,
    force_tool_choice_auto: bool,
    strip_prompt_cache_ttl: bool,
    strip_stream_usage: bool,
    applied_reason: Option<String>,
}

impl AttemptAdaptation {
    fn from_facts(facts: &ModelLearnedFacts) -> Self {
        Self {
            clamped_max_tokens: facts.output_cap,
            strip_reasoning: !facts.rejected_reasoning_fields.is_empty(),
            max_effort_cap: None,
            strip_history_thinking: facts.history_thinking_rejected,
            strip_structured_output: facts.structured_output_unsupported,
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

    if let Some(ref ov_s) = overrides.response_surface
        && let Some(d) = surface_str_to_dialect(ov_s)
    {
        return vec![d];
    }
    if let Some(ref learned_s) = facts.response_surface
        && let Some(d) = surface_str_to_dialect(learned_s)
        && !facts.refused_surfaces.contains(dialect_surface_name(d))
    {
        push_if_valid(d);
    }
    if let Some(ref pref_s) = overrides.preferred_surface
        && let Some(d) = surface_str_to_dialect(pref_s)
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
        if declared.contains(&door_pref) {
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
) -> Response {
    if !is_stream {
        let anthropic_msg = build_optimization_anthropic_message(raw_model, opt_text, request_id);
        let outbound_json = match door {
            WireDoor::Messages => anthropic_msg,
            WireDoor::ChatCompletions => anthropic_message_to_openai_chat(&anthropic_msg),
            WireDoor::Responses => anthropic_message_to_openai_responses(&anthropic_msg),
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
    let mut outbound = OutboundSseTranslator::new(door);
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

    let plan = resolve_route_plan(
        snap,
        &RouteRequest {
            tier_or_model: tier_or_model.clone(),
            model_overrides: live.model_overrides.clone(),
        },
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
    let client_meta =
        extract_client_meta_with_settings(&headers, Some(&body_json), Some(&snap.settings));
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

    // Canonical Anthropic representation for cross-dialect conversions
    let mut canonical_anthropic = match door {
        WireDoor::Messages => body_json.clone(),
        WireDoor::ChatCompletions => openai_chat_request_to_anthropic(&body_json),
        WireDoor::Responses => openai_responses_request_to_anthropic(&body_json),
    };
    if no_thinking && let Some(obj) = canonical_anthropic.as_object_mut() {
        obj.remove("thinking");
    }

    let input_image_count = count_request_images(&canonical_anthropic);
    let est_tokens_in = serde_json::from_value::<TokenCountRequest>(canonical_anthropic.clone())
        .ok()
        .map(|req| {
            get_token_count(
                &req.messages,
                req.system.as_ref(),
                req.tools.as_deref(),
                ImageTokenFamily::Anthropic,
            ) as i64
        })
        .unwrap_or_else(|| (input_text.chars().count() / 4) as i64);

    // Delegate vision-adapter routes when image blocks target a non-vision model
    if input_image_count > 0 && has_backend {
        let primary_lacks_vision = plan.active_candidates.first().is_some_and(|cand| {
            let cand_meta = live.models_metadata.get(&cand.model_ref).or_else(|| {
                live.models_metadata
                    .get(&gateway_model_id_for_ref(&cand.model_ref))
            });
            cand_meta.is_some_and(|m| m.supports_vision == Some(false))
        });
        if primary_lacks_vision {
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
        let record = build_request_record(TelemetryRecordParams {
            request_id: request_id.clone(),
            endpoint: door.path().to_string(),
            protocol: door.protocol().to_string(),
            requested_model: Some(raw_model.clone()),
            resolved_model: Some(raw_model.clone()),
            route_primary_model: route_primary_model.clone(),
            route_chain: route_chain_str.clone(),
            stream: is_stream,
            capture_bodies: snap.settings.request_log_capture_bodies,
            input_text,
            output_text: opt_text.clone(),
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
        return build_optimization_http_response(
            door,
            &raw_model,
            &request_id,
            is_stream,
            &opt_text,
        );
    }

    let trim_summary = apply_tool_result_trimming(&mut canonical_anthropic, &snap.settings);
    let request_optimization = trim_summary
        .as_ref()
        .filter(|t| t.applied)
        .map(|_| "tool_result_trim".to_string());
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

    let mut chain = LazyRouteChain::from_plan(&plan);
    let mut attempts_log: Vec<RouteAttemptInput> = Vec::new();
    let mut attempt_counter: i64 = 0;
    let mut last_error: Option<(UpstreamErrorBody, ExecutionFailure)> = None;
    let mut last_transport_error: Option<String> = None;
    let tier_hint = tier_name_from_model(&raw_model);
    let config_dir_path =
        (!snap.config_dir.trim().is_empty()).then(|| PathBuf::from(snap.config_dir.trim()));

    while let Some(candidate) = chain.next_candidate() {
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
        let overrides = live
            .overrides_index
            .resolve(&candidate.provider_id, &candidate.model_ref);
        let cand_meta = live.models_metadata.get(&candidate.model_ref).or_else(|| {
            live.models_metadata
                .get(&gateway_model_id_for_ref(&candidate.model_ref))
        });
        let dialects = resolve_candidate_dialects(provider, &overrides, &facts, door, cand_meta);
        let upstream_host = extract_host(&provider.base_url);
        let mut planner = RotatingAttemptPlanner::new(
            &candidate.provider_id,
            &candidate.model_id,
            &upstream_host,
        );
        let cred_count = provider.credentials.len();

        'surface_loop: for (surface_idx, dialect) in dialects.iter().copied().enumerate() {
            let mut adaptation = AttemptAdaptation::from_facts(&facts);
            let mut recovery_steps: u8 = 0;
            let mut force_zstd = false;
            let max_attempts = (cred_count.max(1)) * (provider.proxy_chain.len().max(1) + 1) + 5;

            'attempt_loop: for _ in 0..max_attempts {
                let attempt_now = now_unix_seconds();
                let (selection, selected_slot) = if cred_count == 0 && provider.connected {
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
                    raw_door_body: &body_json,
                    canonical_anthropic: &canonical_anthropic,
                    is_stream,
                    force_zstd,
                    no_thinking,
                    overrides: &overrides,
                    facts: &facts,
                    adaptation: &adaptation,
                    meta: cand_meta,
                    settings: &snap.settings,
                    tier_hint,
                }) {
                    Ok(b) => b,
                    Err(err) => {
                        last_transport_error = Some(err.to_string());
                        break 'attempt_loop;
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
                let send_res = client
                    .post(&built.url)
                    .headers(built.headers)
                    .body(built.body)
                    .send()
                    .await;

                let resp = match send_res {
                    Ok(r) => r,
                    Err(err) => {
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
                        if cred_count > 0 {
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
                        continue 'attempt_loop;
                    }
                    let err_text = String::from_utf8_lossy(&err_body.content).into_owned();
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
                            | mcc_route::recovery::FACT_PROMPT_CACHE_LIFETIME_REFUSED => {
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

                    if matches!(status_code, 400 | 422) && recovery_steps < 3 {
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
                            last_error = Some((err_body, failure));
                            continue 'attempt_loop;
                        }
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

                    let multi_key_auth_retry = matches!(status_code, 401 | 403) && cred_count > 1;
                    let can_retry_same_provider = failure.retryable || multi_key_auth_retry;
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
                    let raw_ok = match resp.bytes().await {
                        Ok(b) => b,
                        Err(err) => {
                            last_transport_error = Some(err.to_string());
                            continue 'attempt_loop;
                        }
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
                            openai_chat_response_to_anthropic(&upstream_json)
                        }
                        UpstreamDialect::OpenAiResponses => {
                            openai_responses_response_to_anthropic(&upstream_json)
                        }
                        UpstreamDialect::Gemini => {
                            gemini_response_to_anthropic(&upstream_json, &candidate.model_id)
                        }
                    };
                    let outbound_json = match door {
                        WireDoor::Messages => anthropic_msg.clone(),
                        WireDoor::ChatCompletions => {
                            if dialect == UpstreamDialect::OpenAiChat {
                                upstream_json
                            } else {
                                anthropic_message_to_openai_chat(&anthropic_msg)
                            }
                        }
                        WireDoor::Responses => {
                            if dialect == UpstreamDialect::OpenAiResponses {
                                upstream_json
                            } else {
                                anthropic_message_to_openai_responses(&anthropic_msg)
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
                    let (cost_usd, cost_source) =
                        compute_cost_usd(cand_meta, tokens_in, tokens_out, cache_read, cache_write);

                    let total_ms = started_at.elapsed().as_secs_f64() * 1000.0;
                    attempts_log.push(RouteAttemptInput {
                        attempt: attempt_counter,
                        provider: Some(candidate.provider_id.clone()),
                        model_ref: Some(candidate.model_ref.clone()),
                        outcome: "success".to_string(),
                        duration_ms: Some(attempt_start.elapsed().as_secs_f64() * 1000.0),
                        params: request_params.clone(),
                        wire_body: Some(built.wire_body_preview.clone()),
                        reasoning_emitted: (!thinking_text.is_empty()).then_some(true),
                        tokens_in,
                        tokens_out,
                        cost_usd,
                        cost_source: cost_source.clone(),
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
                        cache_read_tokens: cache_read,
                        cache_write_tokens: cache_write,
                        ttft_ms: Some(total_ms),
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
                let stream_ctx = StreamAttemptContext {
                    door,
                    dialect,
                    provider_id: candidate.provider_id.clone(),
                    model_id: candidate.model_id.clone(),
                    model_ref: candidate.model_ref.clone(),
                    requested_model: raw_model.clone(),
                    route_primary_model: route_primary_model.clone(),
                    route_chain: route_chain_str.clone(),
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
                    harness: client_meta.harness.clone(),
                    session_id: client_meta.session_id.clone(),
                    agent_id: client_meta.agent_id.clone(),
                    parent_session_id: client_meta.parent_session_id.clone(),
                    project_dir: client_meta.project_dir.clone(),
                    request_tools: request_tools.clone(),
                    request_id: request_id.clone(),
                    started_at,
                    attempt_start,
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
                        return response;
                    }
                    StreamOutcome::PreCommitFailure {
                        status,
                        message,
                        retryable,
                    } => {
                        let fail = classify_provider_failure(status, &message, &[]);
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
                            continue 'attempt_loop;
                        }
                        break 'surface_loop;
                    }
                }
            }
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
}

struct BuildUpstreamParams<'a> {
    door: WireDoor,
    dialect: UpstreamDialect,
    provider: &'a ProviderSnapshot,
    slot: Option<&'a CredentialSlotSnapshot>,
    model_id: &'a str,
    raw_door_body: &'a Value,
    canonical_anthropic: &'a Value,
    is_stream: bool,
    force_zstd: bool,
    no_thinking: bool,
    overrides: &'a OverrideParams,
    facts: &'a ModelLearnedFacts,
    adaptation: &'a AttemptAdaptation,
    meta: Option<&'a ModelMetaSnapshot>,
    settings: &'a mcc_core::snapshot::SettingsSnapshot,
    tier_hint: Option<&'a str>,
}

fn build_upstream_request(p: BuildUpstreamParams<'_>) -> anyhow::Result<BuiltUpstreamRequest> {
    let BuildUpstreamParams {
        door,
        dialect,
        provider,
        slot,
        model_id,
        raw_door_body,
        canonical_anthropic,
        is_stream,
        force_zstd,
        no_thinking,
        overrides,
        facts,
        adaptation,
        meta,
        settings,
        tier_hint,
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
    let policy = adapt_reasoning_policy(
        &control,
        reasoning_dialect,
        supported_efforts.as_deref(),
        &facts.rejected_efforts,
        adaptation.strip_reasoning || !facts.rejected_reasoning_fields.is_empty(),
        max_output_tokens,
    );
    let effective_effort = if policy.enabled { policy.effort } else { None };

    let mut adjusted_canonical = canonical_anthropic.clone();
    if let Some(obj) = adjusted_canonical.as_object_mut() {
        obj.insert("max_tokens".to_string(), json!(max_output_tokens));
        if adaptation.strip_reasoning || !policy.enabled {
            obj.remove("thinking");
            obj.remove("reasoning");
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

    let mut payload_val = match dialect {
        UpstreamDialect::Anthropic => {
            let mut body = adjusted_canonical.clone();
            if let Some(obj) = body.as_object_mut() {
                obj.insert("model".to_string(), Value::String(model_id.to_string()));
                if let Some(eff) = policy.effort
                    && policy.enabled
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
            body
        }
        UpstreamDialect::OpenAiChat => {
            let mut body =
                if door == WireDoor::ChatCompletions && adaptation.clamped_max_tokens.is_none() {
                    let mut b = raw_door_body.clone();
                    if let Some(obj) = b.as_object_mut() {
                        obj.insert("model".to_string(), Value::String(model_id.to_string()));
                    }
                    b
                } else {
                    anthropic_request_to_openai_chat(
                        &adjusted_canonical,
                        chat_replay_mode,
                        Some(model_id),
                    )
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
            body
        }
        UpstreamDialect::OpenAiResponses => {
            let mut body = if door == WireDoor::Responses && adaptation.clamped_max_tokens.is_none()
            {
                let mut b = raw_door_body.clone();
                if let Some(obj) = b.as_object_mut() {
                    obj.insert("model".to_string(), Value::String(model_id.to_string()));
                }
                b
            } else {
                anthropic_request_to_openai_responses(&adjusted_canonical, Some(model_id))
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
        UpstreamDialect::Gemini => anthropic_request_to_gemini(&adjusted_canonical),
    };

    // Apply body parameter overrides (`temperature`, `top_p`, `top_k`, `seed`, `stop`, ...)
    if let Some(obj) = payload_val.as_object_mut() {
        for (k, v) in &overrides.body_parameters {
            obj.insert(k.clone(), v.clone());
        }
        if is_stream && dialect != UpstreamDialect::Gemini {
            obj.insert("stream".to_string(), Value::Bool(true));
        }
    }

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
        match dialect {
            UpstreamDialect::Anthropic => {
                if let Some(fam) = prompt_cache_family_for(&provider.provider_id)
                    && let Some(ask) = resolve_prompt_cache_ask(
                        overrides.prompt_cache_ttl.as_deref(),
                        None,
                        tier_ttl,
                        Some(&settings.prompt_cache_ttl),
                        &fam,
                    )
                {
                    let choice = choose_prompt_cache_lifetime(ask, &fam, &facts.refused_cache_ttls);
                    if let Some(ref sent) = choice.sent {
                        sent_prompt_cache_ttl = Some(sent.wire.clone());
                    }
                    apply_anthropic_prompt_cache_lifetime(&mut payload_val, Some(&choice));
                }
            }
            UpstreamDialect::OpenAiChat => {
                if let Some(fam) = chat_prompt_cache_family_for(&provider.provider_id, model_id)
                    && let Some(ask) = resolve_prompt_cache_ask(
                        overrides.prompt_cache_ttl.as_deref(),
                        None,
                        tier_ttl,
                        Some(&settings.prompt_cache_ttl),
                        &fam,
                    )
                {
                    let choice = choose_prompt_cache_lifetime(ask, &fam, &facts.refused_cache_ttls);
                    if let Some(ref sent) = choice.sent {
                        sent_prompt_cache_ttl = Some(sent.wire.clone());
                    }
                    apply_chat_prompt_cache_lifetime(&mut payload_val, Some(&choice));
                }
            }
            UpstreamDialect::OpenAiResponses | UpstreamDialect::Gemini => {}
        }
    }

    // Apply progressive refusal recovery mutations
    if adaptation.strip_history_thinking || facts.responses_reasoning_item_rejected {
        strip_thinking_from_messages(&mut payload_val);
    }
    if adaptation.strip_structured_output
        && let Some(obj) = payload_val.as_object_mut()
    {
        obj.remove("response_format");
        obj.remove("output_config");
        if let Some(txt) = obj.get_mut("text").and_then(Value::as_object_mut) {
            txt.remove("format");
        }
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

    let sent_reasoning_field = payload_val.as_object().and_then(|obj| {
        ["thinking", "reasoning_effort", "reasoning"]
            .into_iter()
            .find(|&k| obj.contains_key(k))
            .map(str::to_string)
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
    harness: Option<String>,
    session_id: Option<String>,
    agent_id: Option<String>,
    parent_session_id: Option<String>,
    project_dir: Option<String>,
    request_tools: Vec<Value>,
    request_id: String,
    started_at: Instant,
    attempt_start: Instant,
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
    fn new(dialect: UpstreamDialect, model_id: &str) -> Self {
        match dialect {
            UpstreamDialect::Anthropic => Self::AnthropicPassthrough,
            UpstreamDialect::OpenAiChat => {
                Self::OpenAiChat(ChatCompletionsStreamAssembler::new(model_id))
            }
            UpstreamDialect::OpenAiResponses => {
                Self::OpenAiResponses(ResponsesStreamAssembler::new(model_id))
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
    fn new(door: WireDoor) -> Self {
        match door {
            WireDoor::Messages => Self::Messages,
            WireDoor::ChatCompletions => {
                Self::ChatCompletions(AnthropicToOpenAIChatStream::default())
            }
            WireDoor::Responses => Self::Responses(AnthropicToOpenAIResponsesStream::default()),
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
    let mut converter = UpstreamConverter::new(ctx.dialect, &ctx.model_id);
    let mut outbound = OutboundSseTranslator::new(ctx.door);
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

    while !holdback.is_committed() {
        match byte_stream.next().await {
            Some(Ok(chunk)) => {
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
                            attempts_log.push(RouteAttemptInput {
                                attempt: ctx.attempt_counter,
                                provider: Some(ctx.provider_id.clone()),
                                model_ref: Some(ctx.model_ref.clone()),
                                outcome: "error".to_string(),
                                error_kind: Some("stream_pre_commit_error".to_string()),
                                error_message: Some(msg.clone()),
                                duration_ms: Some(
                                    ctx.attempt_start.elapsed().as_secs_f64() * 1000.0,
                                ),
                                key_index: Some(ctx.key_index as i64),
                                key_label: ctx.key_label.clone(),
                                proxy_label: ctx.proxy_label.clone(),
                                ..RouteAttemptInput::default()
                            });
                            return StreamOutcome::PreCommitFailure {
                                status,
                                message: msg,
                                retryable: true,
                            };
                        }
                    };
                    for frame in frames {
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
                attempts_log.push(RouteAttemptInput {
                    attempt: ctx.attempt_counter,
                    provider: Some(ctx.provider_id.clone()),
                    model_ref: Some(ctx.model_ref.clone()),
                    outcome: "error".to_string(),
                    error_kind: Some("stream_transport".to_string()),
                    error_message: Some(msg.clone()),
                    duration_ms: Some(ctx.attempt_start.elapsed().as_secs_f64() * 1000.0),
                    key_index: Some(ctx.key_index as i64),
                    key_label: ctx.key_label.clone(),
                    proxy_label: ctx.proxy_label.clone(),
                    ..RouteAttemptInput::default()
                });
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
        attempts_log.push(RouteAttemptInput {
            attempt: ctx.attempt_counter,
            provider: Some(ctx.provider_id.clone()),
            model_ref: Some(ctx.model_ref.clone()),
            outcome: "error".to_string(),
            error_kind: Some("empty_stream".to_string()),
            error_message: Some(msg.clone()),
            duration_ms: Some(ctx.attempt_start.elapsed().as_secs_f64() * 1000.0),
            key_index: Some(ctx.key_index as i64),
            key_label: ctx.key_label.clone(),
            proxy_label: ctx.proxy_label.clone(),
            ..RouteAttemptInput::default()
        });
        return StreamOutcome::PreCommitFailure {
            status: None,
            message: msg,
            retryable: true,
        };
    }

    let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let initial_payload = pre_commit_outbound_frames.concat();
    if !initial_payload.is_empty() {
        let _ = tx.send(Ok(Bytes::from(initial_payload))).await;
    }

    let resp_request_id = ctx.request_id.clone();
    let needs_openai_rid = ctx.door.needs_openai_request_id();
    let attempts_snapshot = attempts_log.clone();
    let stream_inflight_guard = inflight_guard.as_mut().map(InFlightGuard::arm_clone);
    tokio::spawn(async move {
        let _inflight_guard = stream_inflight_guard;
        let mut keepalive_frames: i64 = 0;
        let mut silence_elapsed_s = 0.0f64;
        let mut idle_wait_s = ctx.keepalive_idle_seconds;
        if !eof_reached {
            loop {
                let next_res = if ctx.keepalive_idle_seconds > 0.0
                    && (ctx.keepalive_max_seconds <= 0.0
                        || silence_elapsed_s < ctx.keepalive_max_seconds)
                {
                    let wait = idle_wait_s.max(0.5);
                    match tokio::time::timeout(Duration::from_secs_f64(wait), byte_stream.next())
                        .await
                    {
                        Ok(Some(item)) => Some(item),
                        Ok(None) => None,
                        Err(_) => {
                            silence_elapsed_s += wait;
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
                        let _ = tx.send(Err(std::io::Error::other(err))).await;
                        break;
                    }
                }
            }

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
        let (cost_usd, cost_source) = compute_cost_usd(
            ctx.model_meta.as_ref(),
            tokens_in,
            tokens_out,
            cache_read,
            cache_write,
        );
        let duration_ms = ctx.started_at.elapsed().as_secs_f64() * 1000.0;

        let mut final_attempts = attempts_snapshot;
        final_attempts.push(RouteAttemptInput {
            attempt: ctx.attempt_counter,
            provider: Some(ctx.provider_id.clone()),
            model_ref: Some(ctx.model_ref.clone()),
            outcome: "success".to_string(),
            duration_ms: Some(ctx.attempt_start.elapsed().as_secs_f64() * 1000.0),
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
            resolved_model: Some(ctx.model_ref),
            route_attempt: Some(ctx.attempt_counter),
            route_primary_model: ctx.route_primary_model,
            route_chain: ctx.route_chain,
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
            cache_read_tokens: cache_read,
            cache_write_tokens: cache_write,
            ttft_ms,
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
