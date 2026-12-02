//! Static `/admin` asset serving and HTTP/SSE/WebSocket reverse proxy fallback
//! to the internal Python backend.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use axum::Json;
use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Request, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::TryStreamExt;
use http_body_util::{BodyExt, Empty};
use hyper::body::Bytes;
use hyper_util::rt::TokioIo;
use serde_json::json;
use tokio::net::TcpStream;

use crate::auth::require_loopback_admin;
use crate::gateway::GatewayState;
use crate::health::{RUST_GATEWAY_HEADER, attach_gateway_headers, new_request_id};

const ALLOWED_ADMIN_ASSETS: [&str; 6] = [
    "admin.css",
    "admin.js",
    "themes.css",
    "foundation.css",
    "designs.js",
    "usage_layouts.js",
];

fn content_type_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("js" | "mjs") => "application/javascript; charset=utf-8",
        Some("json") => "application/json; charset=utf-8",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("svg") => "image/svg+xml",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        _ => "application/octet-stream",
    }
}

fn is_safe_single_segment(name: &str) -> bool {
    !name.is_empty()
        && !name.contains('/')
        && !name.contains('\\')
        && !name.contains("..")
        && !name.contains('\0')
}

async fn try_serve_static_file(
    static_dir: Option<&Path>,
    relative_parts: &[&str],
    request_id: &str,
) -> Option<Response> {
    let root = static_dir?;
    let canon_root = tokio::fs::canonicalize(root).await.ok()?;
    let mut target: PathBuf = canon_root.clone();
    for part in relative_parts {
        if !is_safe_single_segment(part) {
            return None;
        }
        target.push(part);
    }
    let canon_file = tokio::fs::canonicalize(&target).await.ok()?;
    if !canon_file.starts_with(&canon_root) {
        return None;
    }
    let meta = tokio::fs::metadata(&canon_file).await.ok()?;
    if !meta.is_file() {
        return None;
    }
    let bytes = tokio::fs::read(&canon_file).await.ok()?;
    let mime = content_type_for_path(&canon_file);
    let mut resp = (
        StatusCode::OK,
        [
            (
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static(mime),
            ),
            (
                axum::http::header::CACHE_CONTROL,
                HeaderValue::from_static("no-store"),
            ),
        ],
        bytes,
    )
        .into_response();
    attach_gateway_headers(resp.headers_mut(), request_id);
    Some(resp)
}

async fn serve_admin_or_fallback(
    state: Arc<GatewayState>,
    peer: SocketAddr,
    req: Request<Body>,
    relative_parts: &[&str],
) -> Response {
    if let Err((status, body)) = require_loopback_admin(Some(peer), req.headers()) {
        let mut resp = (status, body).into_response();
        resp.headers_mut()
            .insert("cache-control", HeaderValue::from_static("no-store"));
        return resp;
    }
    let request_id = new_request_id();
    if let Some(resp) =
        try_serve_static_file(state.static_dir.as_deref(), relative_parts, &request_id).await
    {
        return resp;
    }
    if state.backend_url.is_some() {
        return forward_to_backend(&state, req).await;
    }
    let mut resp = (
        StatusCode::NOT_FOUND,
        Json(json!({ "detail": "Admin asset not found" })),
    )
        .into_response();
    resp.headers_mut()
        .insert("cache-control", HeaderValue::from_static("no-store"));
    attach_gateway_headers(resp.headers_mut(), &request_id);
    resp
}

pub async fn admin_index(
    State(state): State<Arc<GatewayState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request<Body>,
) -> Response {
    serve_admin_or_fallback(state, peer, req, &["index.html"]).await
}

pub async fn admin_asset(
    State(state): State<Arc<GatewayState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    AxumPath(filename): AxumPath<String>,
    req: Request<Body>,
) -> Response {
    if let Err((status, body)) = require_loopback_admin(Some(peer), req.headers()) {
        return (status, body).into_response();
    }
    if !is_safe_single_segment(&filename) || !ALLOWED_ADMIN_ASSETS.contains(&filename.as_str()) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Admin asset not found" })),
        )
            .into_response();
    }
    serve_admin_or_fallback(state, peer, req, &[&filename]).await
}

pub async fn admin_design_asset(
    State(state): State<Arc<GatewayState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    AxumPath(filename): AxumPath<String>,
    req: Request<Body>,
) -> Response {
    if let Err((status, body)) = require_loopback_admin(Some(peer), req.headers()) {
        return (status, body).into_response();
    }
    if !is_safe_single_segment(&filename) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Design asset not found" })),
        )
            .into_response();
    }
    serve_admin_or_fallback(state, peer, req, &["designs", &filename]).await
}

pub async fn admin_image(
    State(state): State<Arc<GatewayState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    AxumPath(filename): AxumPath<String>,
    req: Request<Body>,
) -> Response {
    if let Err((status, body)) = require_loopback_admin(Some(peer), req.headers()) {
        return (status, body).into_response();
    }
    if !is_safe_single_segment(&filename) {
        return (
            StatusCode::NOT_FOUND,
            Json(json!({ "detail": "Admin image not found" })),
        )
            .into_response();
    }
    serve_admin_or_fallback(state, peer, req, &["img", &filename]).await
}

/// Fallback handler forwarding all non-native routes (and `/admin/api/*`, `/rc/*`, WebSockets, etc.)
/// to the internal Python backend.
pub async fn fallback_proxy_handler(
    State(state): State<Arc<GatewayState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    req: Request<Body>,
) -> Response {
    let path = req.uri().path().to_string();
    if path == "/admin" || path.starts_with("/admin/") {
        if let Err((status, body)) = require_loopback_admin(Some(peer), req.headers()) {
            let mut resp = (status, body).into_response();
            resp.headers_mut()
                .insert("cache-control", HeaderValue::from_static("no-store"));
            return resp;
        }
    }
    forward_to_backend(&state, req).await
}

fn is_hop_by_hop(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailers"
            | "transfer-encoding"
            | "upgrade"
    )
}

fn is_websocket_upgrade(headers: &HeaderMap) -> bool {
    headers
        .get("upgrade")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("websocket"))
}

fn backend_host_port(backend_url: &str) -> Option<String> {
    let trimmed = backend_url.trim().trim_end_matches('/');
    let after_scheme = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))?;
    let authority = after_scheme.split('/').next()?;
    if authority.contains(':') {
        Some(authority.to_string())
    } else if trimmed.starts_with("https://") {
        Some(format!("{authority}:443"))
    } else {
        Some(format!("{authority}:80"))
    }
}

/// Forward an HTTP/SSE or WebSocket upgrade request cleanly to `state.backend_url`.
pub async fn forward_to_backend(state: &GatewayState, req: Request<Body>) -> Response {
    let request_id = new_request_id();
    let Some(ref backend_url) = state.backend_url else {
        let mut resp = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "detail": "Internal Python backend is not configured" })),
        )
            .into_response();
        attach_gateway_headers(resp.headers_mut(), &request_id);
        return resp;
    };

    if is_websocket_upgrade(req.headers()) {
        return tunnel_websocket(backend_url, req, &request_id).await;
    }

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let target_url = format!("{}{}", backend_url.trim_end_matches('/'), path_and_query);
    let is_admin_path = req.uri().path() == "/admin" || req.uri().path().starts_with("/admin/");

    let method = match reqwest::Method::from_bytes(req.method().as_str().as_bytes()) {
        Ok(m) => m,
        Err(_) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": "Unsupported HTTP method" })),
            )
                .into_response();
        }
    };

    let mut out_headers = reqwest::header::HeaderMap::new();
    for (name, val) in req.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "host" || lower == "content-length" {
            continue;
        }
        if let (Ok(rname), Ok(rval)) = (
            reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
            reqwest::header::HeaderValue::from_bytes(val.as_bytes()),
        ) {
            out_headers.append(rname, rval);
        }
    }

    let body_stream = req.into_body().into_data_stream();
    let reqwest_body = reqwest::Body::wrap_stream(body_stream);

    let upstream_resp = match state
        .backend_client
        .request(method, &target_url)
        .headers(out_headers)
        .body(reqwest_body)
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            let mut resp = (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend proxy error: {err}") })),
            )
                .into_response();
            attach_gateway_headers(resp.headers_mut(), &request_id);
            return resp;
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream_resp.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "content-length" {
            continue;
        }
        if let (Ok(hname), Ok(hval)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            resp_headers.append(hname, hval);
        }
    }
    if is_admin_path && !resp_headers.contains_key("cache-control") {
        resp_headers.insert("cache-control", HeaderValue::from_static("no-store"));
    }
    resp_headers.insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
    attach_gateway_headers(&mut resp_headers, &request_id);

    let stream = upstream_resp.bytes_stream().map_err(std::io::Error::other);
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers;
    response
}

async fn tunnel_websocket(backend_url: &str, mut req: Request<Body>, request_id: &str) -> Response {
    let Some(host_port) = backend_host_port(backend_url) else {
        let mut resp = (
            StatusCode::BAD_GATEWAY,
            Json(json!({ "detail": "Invalid backend URL for WebSocket tunnel" })),
        )
            .into_response();
        attach_gateway_headers(resp.headers_mut(), request_id);
        return resp;
    };

    let tcp = match TcpStream::connect(&host_port).await {
        Ok(s) => s,
        Err(err) => {
            let mut resp = (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend WebSocket connect failed: {err}") })),
            )
                .into_response();
            attach_gateway_headers(resp.headers_mut(), request_id);
            return resp;
        }
    };

    let (mut sender, conn) = match hyper::client::conn::http1::handshake(TokioIo::new(tcp)).await {
        Ok(parts) => parts,
        Err(err) => {
            let mut resp = (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend WebSocket handshake failed: {err}") })),
            )
                .into_response();
            attach_gateway_headers(resp.headers_mut(), request_id);
            return resp;
        }
    };

    tokio::spawn(async move {
        let _ = conn.with_upgrades().await;
    });

    let path_and_query = req
        .uri()
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/");
    let mut builder = hyper::Request::builder()
        .method(req.method().clone())
        .uri(path_and_query);
    if let Some(headers_mut) = builder.headers_mut() {
        for (name, val) in req.headers() {
            if name.as_str().eq_ignore_ascii_case("host") {
                if let Ok(hv) = HeaderValue::from_str(&host_port) {
                    headers_mut.insert(axum::http::header::HOST, hv);
                }
                continue;
            }
            headers_mut.append(name.clone(), val.clone());
        }
        if !headers_mut.contains_key(axum::http::header::HOST)
            && let Ok(hv) = HeaderValue::from_str(&host_port)
        {
            headers_mut.insert(axum::http::header::HOST, hv);
        }
    }

    let upstream_req = match builder.body(Empty::<Bytes>::new()) {
        Ok(r) => r,
        Err(err) => {
            return (
                StatusCode::BAD_REQUEST,
                Json(json!({ "detail": format!("Invalid WebSocket request: {err}") })),
            )
                .into_response();
        }
    };

    let mut upstream_resp = match sender.send_request(upstream_req).await {
        Ok(r) => r,
        Err(err) => {
            return (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend WebSocket upgrade failed: {err}") })),
            )
                .into_response();
        }
    };

    if upstream_resp.status() != StatusCode::SWITCHING_PROTOCOLS {
        let status = StatusCode::from_u16(upstream_resp.status().as_u16())
            .unwrap_or(StatusCode::BAD_GATEWAY);
        let headers = upstream_resp.headers().clone();
        let body_bytes = upstream_resp
            .into_body()
            .collect()
            .await
            .map(|c| c.to_bytes())
            .unwrap_or_default();
        let mut resp = Response::new(Body::from(body_bytes));
        *resp.status_mut() = status;
        *resp.headers_mut() = headers;
        attach_gateway_headers(resp.headers_mut(), request_id);
        return resp;
    }

    let resp_headers = upstream_resp.headers().clone();
    let client_upgrade = hyper::upgrade::on(&mut req);
    let upstream_upgrade = hyper::upgrade::on(&mut upstream_resp);

    tokio::spawn(async move {
        if let Ok((client_io, upstream_io)) = tokio::try_join!(client_upgrade, upstream_upgrade) {
            let mut client_stream = TokioIo::new(client_io);
            let mut upstream_stream = TokioIo::new(upstream_io);
            let _ = tokio::io::copy_bidirectional(&mut client_stream, &mut upstream_stream).await;
        }
    });

    let mut response = Response::new(Body::empty());
    *response.status_mut() = StatusCode::SWITCHING_PROTOCOLS;
    *response.headers_mut() = resp_headers;
    response
}

/// Forward raw pre-parsed POST body bytes to the Python backend preserving original path & headers.
pub async fn forward_raw_post_to_backend(
    state: &GatewayState,
    path_and_query: &str,
    headers: &HeaderMap,
    body_bytes: Bytes,
    request_id: &str,
) -> Response {
    let Some(ref backend_url) = state.backend_url else {
        let mut resp = (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "detail": "Internal Python backend is not configured" })),
        )
            .into_response();
        attach_gateway_headers(resp.headers_mut(), request_id);
        return resp;
    };

    let target_url = format!("{}{}", backend_url.trim_end_matches('/'), path_and_query);
    let mut out_headers = reqwest::header::HeaderMap::new();
    for (name, val) in headers {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "host" || lower == "content-length" {
            continue;
        }
        if let (Ok(rname), Ok(rval)) = (
            reqwest::header::HeaderName::from_bytes(name.as_str().as_bytes()),
            reqwest::header::HeaderValue::from_bytes(val.as_bytes()),
        ) {
            out_headers.append(rname, rval);
        }
    }

    let upstream_resp = match state
        .backend_client
        .post(&target_url)
        .headers(out_headers)
        .body(body_bytes)
        .send()
        .await
    {
        Ok(r) => r,
        Err(err) => {
            let mut resp = (
                StatusCode::BAD_GATEWAY,
                Json(json!({ "detail": format!("Backend proxy error: {err}") })),
            )
                .into_response();
            attach_gateway_headers(resp.headers_mut(), request_id);
            return resp;
        }
    };

    let status =
        StatusCode::from_u16(upstream_resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut resp_headers = HeaderMap::new();
    for (name, val) in upstream_resp.headers() {
        let lower = name.as_str().to_ascii_lowercase();
        if is_hop_by_hop(&lower) || lower == "content-length" {
            continue;
        }
        if let (Ok(hname), Ok(hval)) = (
            HeaderName::from_bytes(name.as_str().as_bytes()),
            HeaderValue::from_bytes(val.as_bytes()),
        ) {
            resp_headers.append(hname, hval);
        }
    }
    resp_headers.insert(RUST_GATEWAY_HEADER, HeaderValue::from_static("1"));
    attach_gateway_headers(&mut resp_headers, request_id);

    let stream = upstream_resp.bytes_stream().map_err(std::io::Error::other);
    let mut response = Response::new(Body::from_stream(stream));
    *response.status_mut() = status;
    *response.headers_mut() = resp_headers;
    response
}
