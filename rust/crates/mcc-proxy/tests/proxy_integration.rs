//! Rust integration tests for `mcc-proxy` gateway, failover, Zstd, corrupt-gzip, and supervision.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use mcc_core::snapshot::{
    CatalogueSnapshot, CredentialSlotSnapshot, ProviderSnapshot, RUNTIME_SNAPSHOT_SCHEMA_VERSION,
    RouteSnapshot, RuntimeSnapshot, ServerSnapshot, write_owner_only,
};
use mcc_proxy::auth::sha256_hex_lowercase;
use mcc_proxy::upstream::{CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES, UpstreamClientPool};
use mcc_proxy::{ProxyConfig, pick_free_loopback_port, spawn_gateway_on_listener};
use mcc_sqlite::store::{QueryFilter, RequestLogStore};
use serde_json::{Value, json};
use tokio::net::TcpListener;

#[derive(Default)]
struct MockUpstreamLog {
    calls: Vec<(String, String, bool, usize)>,
    corrupt_gzip: bool,
}

async fn mock_openai_handler(
    State(log): State<Arc<Mutex<MockUpstreamLog>>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let is_zstd = headers
        .get("content-encoding")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.eq_ignore_ascii_case("zstd"));

    let decoded_bytes = if is_zstd {
        zstd::stream::decode_all(body.as_ref()).expect("valid zstd request body")
    } else {
        body.to_vec()
    };
    let parsed: Value = serde_json::from_slice(&decoded_bytes).unwrap_or_else(|_| json!({}));
    let is_stream = parsed
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let corrupt_gzip = {
        let mut g = log.lock().unwrap();
        g.calls.push((
            auth.clone(),
            parsed["model"].as_str().unwrap_or("").to_string(),
            is_zstd,
            body.len(),
        ));
        g.corrupt_gzip
    };

    if corrupt_gzip {
        let mut resp = (
            StatusCode::BAD_REQUEST,
            [(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static("application/json"),
            )],
            r#"{"error":{"message":"invalid param from origin"}}"#,
        )
            .into_response();
        resp.headers_mut()
            .insert("content-encoding", HeaderValue::from_static("gzip"));
        resp.headers_mut()
            .insert("cf-ray", HeaderValue::from_static("777rust-OTP"));
        resp.headers_mut()
            .insert("retry-after", HeaderValue::from_static("9"));
        return resp;
    }

    if auth.contains("sk-rate-limited") {
        let mut resp = (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({"error": {"message": "rate limit exceeded", "type": "rate_limit_error"}})),
        )
            .into_response();
        resp.headers_mut()
            .insert("retry-after", HeaderValue::from_static("15"));
        return resp;
    }

    if is_zstd {
        return (
            StatusCode::OK,
            Json(json!({
                "id": "resp_zstd_ok",
                "model": "gpt-5",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Zstd large payload OK"}]
                }],
                "usage": {"input_tokens": 50, "output_tokens": 5}
            })),
        )
            .into_response();
    }

    if is_stream {
        let sse = concat!(
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Stream \"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"OK\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":2}}\n\n",
            "data: [DONE]\n\n"
        );
        return (
            StatusCode::OK,
            [(
                axum::http::header::CONTENT_TYPE,
                HeaderValue::from_static("text/event-stream"),
            )],
            sse,
        )
            .into_response();
    }

    (
        StatusCode::OK,
        Json(json!({
            "id": "chat_ok_1",
            "object": "chat.completion",
            "model": "gpt-5",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "Sync OK"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3}
        })),
    )
        .into_response()
}

async fn mock_backend_health() -> Response {
    (StatusCode::OK, Json(json!({"status": "healthy"}))).into_response()
}

async fn mock_backend_admin_status() -> Response {
    (StatusCode::OK, Json(json!({"backend": "python-ok"}))).into_response()
}

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!("mcc-proxy-it-{name}-{nanos}"));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn build_snapshot(
    port: u16,
    config_dir: &std::path::Path,
    upstream_addr: SocketAddr,
    token: &str,
) -> RuntimeSnapshot {
    let mut rails = BTreeMap::new();
    rails.insert("default".to_string(), vec!["mock_openai/gpt-5".to_string()]);
    RuntimeSnapshot {
        schema_version: RUNTIME_SNAPSHOT_SCHEMA_VERSION,
        generation_id: 1,
        emitted_at_unix_ms: 1_760_000_000_000,
        trigger: "rust_it".to_string(),
        config_dir: config_dir.to_string_lossy().into_owned(),
        port,
        internal_backend_port: None,
        rust_data_plane_enabled: true,
        server: ServerSnapshot {
            host: "127.0.0.1".to_string(),
            port,
            log_level: "INFO".to_string(),
            has_inbound_auth_token: true,
            inbound_auth_token_sha256: Some(sha256_hex_lowercase(token)),
            proxy_runner_ports: "42000-42999".to_string(),
            remote_port: None,
        },
        routes: RouteSnapshot {
            default_model: "mock_openai/gpt-5".to_string(),
            rails,
            paused_rails: BTreeMap::new(),
            model_fallbacks: BTreeMap::new(),
        },
        providers: vec![
            ProviderSnapshot {
                provider_id: "mock_openai".to_string(),
                display_name: "Mock OpenAI".to_string(),
                provider_type: "custom_openai".to_string(),
                custom: true,
                base_url: format!("http://{upstream_addr}/v1"),
                enabled: true,
                connected: true,
                models: vec!["gpt-5".to_string()],
                headers: BTreeMap::new(),
                effective_surfaces: vec!["chat".to_string()],
                proxy_chain: Vec::new(),
                credential_rotation_policy: String::new(),
                rate_limit: None,
                rate_window: None,
                max_concurrency: None,
                retry_attempts: None,
                cache_affinity: None,
                marketplace: None,
                preferred_surface: None,
                provider_override_ttl: None,
                credentials: vec![
                    CredentialSlotSnapshot {
                        slot_index: 0,
                        kind: "api_key".to_string(),
                        label: "sk-rate-...1".to_string(),
                        source: "test".to_string(),
                        enabled: true,
                        account_id: None,
                        expires_at_unix_s: None,
                        secret: Some("sk-rate-limited-key".to_string()),
                        refresh_token: None,
                        metadata: BTreeMap::new(),
                    },
                    CredentialSlotSnapshot {
                        slot_index: 1,
                        kind: "api_key".to_string(),
                        label: "sk-ok-...2".to_string(),
                        source: "test".to_string(),
                        enabled: true,
                        account_id: None,
                        expires_at_unix_s: None,
                        secret: Some("sk-valid-key".to_string()),
                        refresh_token: None,
                        metadata: BTreeMap::new(),
                    },
                ],
            },
            ProviderSnapshot {
                provider_id: "chatgpt_oauth".to_string(),
                display_name: "ChatGPT OAuth".to_string(),
                provider_type: "chatgpt_oauth".to_string(),
                custom: false,
                base_url: format!("http://{upstream_addr}/backend-api"),
                enabled: true,
                connected: true,
                models: vec!["gpt-5".to_string()],
                headers: BTreeMap::new(),
                effective_surfaces: vec!["responses".to_string()],
                proxy_chain: Vec::new(),
                credential_rotation_policy: String::new(),
                rate_limit: None,
                rate_window: None,
                max_concurrency: None,
                retry_attempts: None,
                cache_affinity: None,
                marketplace: None,
                preferred_surface: None,
                provider_override_ttl: None,
                credentials: vec![CredentialSlotSnapshot {
                    slot_index: 0,
                    kind: "oauth".to_string(),
                    label: "oauth-ok".to_string(),
                    source: "test".to_string(),
                    enabled: true,
                    account_id: Some("acct-1".to_string()),
                    expires_at_unix_s: Some(9_999_999_999),
                    secret: Some("sk-oauth-valid".to_string()),
                    refresh_token: None,
                    metadata: BTreeMap::new(),
                }],
            },
        ],
        model_overrides: BTreeMap::new(),
        proxy_chains: BTreeMap::new(),
        catalogue: CatalogueSnapshot::default(),
        settings: Default::default(),
        models_metadata: BTreeMap::new(),
        harness_tiers: serde_json::Value::Null,
        marketplace_profiles: serde_json::Value::Null,
    }
}

async fn read_json(resp: reqwest::Response) -> Value {
    let bytes = resp.bytes().await.unwrap();
    serde_json::from_slice(&bytes).unwrap()
}

#[tokio::test]
async fn gateway_handles_auth_failover_zstd_corrupt_gzip_static_and_sqlite() {
    let dir = temp_dir("full");
    let static_dir = dir.join("admin_static");
    std::fs::create_dir_all(&static_dir).unwrap();
    std::fs::write(static_dir.join("index.html"), "<html>Admin OK</html>").unwrap();

    // Start mock upstream
    let upstream_log = Arc::new(Mutex::new(MockUpstreamLog::default()));
    let upstream_app = Router::new()
        .route("/v1/chat/completions", post(mock_openai_handler))
        .route("/backend-api/codex/responses", post(mock_openai_handler))
        .with_state(upstream_log.clone());
    let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(upstream_listener, upstream_app).await;
    });

    // Start mock Python backend
    let backend_app = Router::new()
        .route("/health", get(mock_backend_health))
        .route("/admin/api/status", get(mock_backend_admin_status));
    let backend_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let backend_addr = backend_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(backend_listener, backend_app).await;
    });

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let snap_path = dir.join("runtime_snapshot.json");
    let db_path = dir.join("requests.db");
    let token = "rust-gateway-token";
    let snap = build_snapshot(proxy_port, &dir, upstream_addr, token);
    write_owner_only(&snap_path, &snap).unwrap();

    let gateway = spawn_gateway_on_listener(
        proxy_listener,
        ProxyConfig {
            host: "127.0.0.1".to_string(),
            port: proxy_port,
            snapshot_path: Some(snap_path.clone()),
            backend_url: Some(format!("http://{backend_addr}")),
            static_dir: Some(static_dir),
            db_path: Some(db_path.clone()),
            ..ProxyConfig::default()
        },
    )
    .unwrap();

    let base = format!("http://{}", gateway.local_addr);
    let client = UpstreamClientPool::new().client_for_proxy(None).unwrap();

    // 1. /health + OPTIONS /health
    let h = client.get(format!("{base}/health")).send().await.unwrap();
    assert_eq!(h.status(), 200);
    assert_eq!(h.headers()["x-mcc-rust-data-plane"], "1");
    assert_eq!(h.text().await.unwrap(), r#"{"status":"healthy"}"#);

    let opt = client
        .request(reqwest::Method::OPTIONS, format!("{base}/health"))
        .send()
        .await
        .unwrap();
    assert_eq!(opt.status(), 204);
    assert_eq!(opt.headers()["allow"], "GET, HEAD, OPTIONS");

    // 2. Auth parity
    let unauth = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), 401);
    let models_ok = client
        .get(format!("{base}/v1/models?key={token}"))
        .send()
        .await
        .unwrap();
    assert_eq!(models_ok.status(), 200);

    // 3. /v1/messages/count_tokens
    let cnt = client
        .post(format!("{base}/v1/messages/count_tokens"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "claude-sonnet-4-20250514",
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(cnt.status(), 200);
    let cnt_json = read_json(cnt).await;
    assert!(cnt_json["input_tokens"].as_u64().unwrap() >= 5);

    // 4. /v1/messages non-streaming + 429 failover
    let msg_resp = client
        .post(format!("{base}/v1/messages"))
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hello"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(msg_resp.status(), 200);
    assert_eq!(msg_resp.headers()["x-mcc-rust-gateway"], "1");
    let msg_body = read_json(msg_resp).await;
    assert_eq!(msg_body["content"][0]["text"], "Sync OK");

    // 5. /v1/messages streaming SSE
    let sse_resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "max_tokens": 32,
                "stream": true,
                "messages": [{"role": "user", "content": "stream"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(sse_resp.status(), 200);
    let sse_text = sse_resp.text().await.unwrap();
    let agg_sse = mcc_wire::sse::aggregate_anthropic_sse_to_message(&sse_text);
    assert_eq!(agg_sse["content"][0]["text"], "Stream OK");

    // 6. ChatGPT >=768 KiB Zstd level 3 parity
    let big_prompt = "x".repeat(CHATGPT_OAUTH_ZSTD_THRESHOLD_BYTES + 2048);
    let zstd_resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "chatgpt_oauth/gpt-5",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": big_prompt}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(zstd_resp.status(), 200);
    let zstd_json = read_json(zstd_resp).await;
    assert_eq!(zstd_json["content"][0]["text"], "Zstd large payload OK");
    {
        let g = upstream_log.lock().unwrap();
        assert!(g.calls.iter().any(|(_, _, used_zstd, _)| *used_zstd));
    }

    // 7. Corrupt-gzip >=400 parity
    upstream_log.lock().unwrap().corrupt_gzip = true;
    let cg_resp = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "fail"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    upstream_log.lock().unwrap().corrupt_gzip = false;
    assert_eq!(cg_resp.status(), 400);
    assert_eq!(cg_resp.headers()["cf-ray"], "777rust-OTP");
    assert_eq!(cg_resp.headers()["retry-after"], "9");
    assert!(cg_resp.headers().get("content-encoding").is_none());

    // 8. Admin static + reverse proxy + disk snapshot watch reload
    let adm = client.get(format!("{base}/admin")).send().await.unwrap();
    assert_eq!(adm.status(), 200);
    assert_eq!(adm.headers()["cache-control"], "no-store");
    assert_eq!(adm.text().await.unwrap(), "<html>Admin OK</html>");

    let backend_adm = client
        .get(format!("{base}/admin/api/status"))
        .send()
        .await
        .unwrap();
    assert_eq!(backend_adm.status(), 200);
    let ba_json = read_json(backend_adm).await;
    assert_eq!(ba_json["backend"], "python-ok");

    let mut snap2 = snap.clone();
    snap2.generation_id = 2;
    snap2.server.inbound_auth_token_sha256 = Some(sha256_hex_lowercase("new-disk-token"));
    write_owner_only(&snap_path, &snap2).unwrap();
    tokio::time::sleep(Duration::from_millis(450)).await;
    let reloaded_ok = client
        .get(format!("{base}/v1/models"))
        .header("x-api-key", "new-disk-token")
        .send()
        .await
        .unwrap();
    assert_eq!(reloaded_ok.status(), 200);

    gateway.shutdown().await;

    // 9. SQLite RequestLogStore verification
    let store = RequestLogStore::open_read_only(&db_path).unwrap();
    let rows = store.list_requests(&QueryFilter::default()).unwrap();
    assert!(rows.len() >= 3);
    assert!(rows.iter().any(|r| r.status == "success"));
    assert!(rows.iter().any(|r| r.status == "error"));
    store.close();

    let free_port = pick_free_loopback_port().unwrap();
    assert!(free_port > 0);
    let _ = std::fs::remove_dir_all(&dir);
}
