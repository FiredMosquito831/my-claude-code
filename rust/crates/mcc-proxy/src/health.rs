//! Lock-free health, root, and HTTP method probe endpoints.
//!
//! Mirrors `api/routes.py` (`/`, `/health`, `HEAD`/`OPTIONS` probes) with
//! `<1ms` Rust responses carrying `x-mcc-pid` and `x-mcc-rust-data-plane: 1`.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use axum::Json;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use mcc_core::{HEALTH_OK_BODY, SERVER_PID_HEADER};
use serde_json::json;
use uuid::Uuid;

use crate::auth::verify_proxy_auth;
use crate::gateway::GatewayState;

pub const RUST_DATA_PLANE_HEADER: &str = "x-mcc-rust-data-plane";
pub const RUST_GATEWAY_HEADER: &str = "x-mcc-rust-gateway";
pub const REQUEST_ID_HEADER: &str = "request-id";

pub fn new_request_id() -> String {
    format!("req_{}", Uuid::new_v4().simple())
}

pub fn attach_gateway_headers(headers: &mut HeaderMap, request_id: &str) {
    if let Ok(pid_val) = HeaderValue::from_str(&std::process::id().to_string()) {
        headers.insert(SERVER_PID_HEADER, pid_val);
    }
    headers.insert(RUST_DATA_PLANE_HEADER, HeaderValue::from_static("1"));
    if !headers.contains_key(REQUEST_ID_HEADER)
        && let Ok(rid_val) = HeaderValue::from_str(request_id)
    {
        headers.insert(REQUEST_ID_HEADER, rid_val);
    }
}

async fn check_backend_ready(state: &GatewayState) -> bool {
    if state.backend_ready.load(Ordering::Acquire) {
        return true;
    }
    let Some(ref backend_url) = state.backend_url else {
        state.backend_ready.store(true, Ordering::Release);
        return true;
    };
    if state.spawned_backend {
        return false;
    }
    let probe_url = format!("{}/health", backend_url.trim_end_matches('/'));
    let ok = state
        .backend_client
        .get(probe_url)
        .timeout(Duration::from_millis(250))
        .send()
        .await
        .is_ok_and(|resp| resp.status().is_success());
    if ok {
        state.backend_ready.store(true, Ordering::Release);
    }
    ok
}

/// `GET /health`: public, lock-free readiness endpoint.
pub async fn health_get(State(state): State<Arc<GatewayState>>) -> Response {
    let request_id = new_request_id();
    let ready = check_backend_ready(&state).await;
    let (status, body_str) = if ready {
        (StatusCode::OK, HEALTH_OK_BODY)
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, r#"{"status":"starting"}"#)
    };
    let mut resp = (
        status,
        [(
            axum::http::header::CONTENT_TYPE,
            HeaderValue::from_static("application/json"),
        )],
        body_str,
    )
        .into_response();
    if !ready {
        resp.headers_mut()
            .insert("x-mcc-starting", HeaderValue::from_static("1"));
    }
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}

/// `HEAD` / `OPTIONS /health`: returns `204` with `Allow: GET, HEAD, OPTIONS`.
pub async fn health_probe() -> Response {
    let request_id = new_request_id();
    let mut resp = StatusCode::NO_CONTENT.into_response();
    resp.headers_mut()
        .insert("allow", HeaderValue::from_static("GET, HEAD, OPTIONS"));
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}

/// `GET /`: authenticated root status endpoint matching `api/routes.py::root`.
pub async fn root_get(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let request_id = new_request_id();
    let live = state.snapshot.current();
    let expected_sha256 = live
        .snapshot
        .as_ref()
        .and_then(|s| s.server.inbound_auth_token_sha256.as_deref());
    if let Err(err) = verify_proxy_auth(expected_sha256, &headers, uri.query()) {
        return err.into_response_for_path("/", &request_id);
    }

    if !check_backend_ready(&state).await {
        let mut resp = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "status": "starting" })),
        )
            .into_response();
        resp.headers_mut()
            .insert("x-mcc-starting", HeaderValue::from_static("1"));
        attach_gateway_headers(resp.headers_mut(), &request_id);
        return resp;
    }

    let model = live
        .snapshot
        .as_ref()
        .map(|s| s.routes.default_model.clone())
        .unwrap_or_default();
    let provider = model.split('/').next().unwrap_or("").to_string();
    let mut resp = (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "provider": provider,
            "model": model,
        })),
    )
        .into_response();
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}

/// `HEAD` / `OPTIONS /`: public `204` with `Allow: GET, HEAD, OPTIONS`.
pub async fn root_probe() -> Response {
    health_probe().await
}

/// `HEAD` / `OPTIONS` on authenticated `POST` model doors.
pub async fn post_door_probe(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    let request_id = new_request_id();
    let live = state.snapshot.current();
    let expected_sha256 = live
        .snapshot
        .as_ref()
        .and_then(|s| s.server.inbound_auth_token_sha256.as_deref());
    if let Err(err) = verify_proxy_auth(expected_sha256, &headers, uri.query()) {
        return err.into_response_for_path(uri.path(), &request_id);
    }
    let mut resp = StatusCode::NO_CONTENT.into_response();
    resp.headers_mut()
        .insert("allow", HeaderValue::from_static("POST, HEAD, OPTIONS"));
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}
