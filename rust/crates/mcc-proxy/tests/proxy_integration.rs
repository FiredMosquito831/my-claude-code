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
    CatalogueSnapshot, CredentialSlotSnapshot, ModelMetaSnapshot, ModelReasoningMetaSnapshot,
    ProviderSnapshot, RUNTIME_SNAPSHOT_SCHEMA_VERSION, RouteSnapshot, RuntimeSnapshot,
    ServerSnapshot, write_owner_only,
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
                image_token_family: None,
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
                image_token_family: None,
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

#[tokio::test]
async fn gateway_models_list_parity_and_kind_filtering() {
    let dir = temp_dir("models-parity");
    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let snap_path = dir.join("runtime_snapshot.json");
    let db_path = dir.join("requests.db");
    let token = "models-token";

    let mut snap = build_snapshot(proxy_port, &dir, "127.0.0.1:9".parse().unwrap(), token);
    snap.settings.harness_tier_aliases = true;
    snap.routes.rails.insert(
        "model_good".to_string(),
        vec!["mock_openai/gpt-5".to_string()],
    );
    snap.harness_tiers = json!({
        "harnesses": {
            "codex": {
                "good": { "model": "mock_openai/gpt-5" }
            }
        }
    });
    if let Some(p) = snap
        .providers
        .iter_mut()
        .find(|p| p.provider_id == "mock_openai")
    {
        p.models = vec![
            "gpt-5".to_string(),
            "unlisted-chat".to_string(),
            "dall-e-3".to_string(),
        ];
    }
    snap.models_metadata.insert(
        "anthropic/mock_openai/gpt-5".to_string(),
        ModelMetaSnapshot {
            kind: "chat".to_string(),
            context_length: Some(128_000),
            max_output_tokens: Some(16_384),
            ..ModelMetaSnapshot::default()
        },
    );
    snap.models_metadata.insert(
        "anthropic/mock_openai/dall-e-3".to_string(),
        ModelMetaSnapshot {
            kind: "image".to_string(),
            ..ModelMetaSnapshot::default()
        },
    );
    write_owner_only(&snap_path, &snap).unwrap();

    let gateway = spawn_gateway_on_listener(
        proxy_listener,
        ProxyConfig {
            host: "127.0.0.1".to_string(),
            port: proxy_port,
            snapshot_path: Some(snap_path),
            db_path: Some(db_path),
            ..ProxyConfig::default()
        },
    )
    .unwrap();

    let base = format!("http://{}", gateway.local_addr);
    let client = UpstreamClientPool::new().client_for_proxy(None).unwrap();
    let resp = client
        .get(format!("{base}/v1/models"))
        .header("x-api-key", token)
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body = read_json(resp).await;
    let data = body["data"].as_array().unwrap();

    let find_model = |id: &str| data.iter().find(|m| m["id"] == id);
    // Tier aliases with `(p)` parens and inherited metadata
    let mcc_good = find_model("mcc/good").expect("mcc/good present");
    assert_eq!(mcc_good["display_name"], "Good (mock_openai/gpt-5)");
    assert_eq!(mcc_good["metadata"]["context_length"], 128_000);
    assert!(find_model("anthropic/mcc/good").is_some());
    let codex_good = find_model("anthropic/mcc/codex/good").expect("codex tier alias");
    assert_eq!(codex_good["display_name"], "Good (codex)");

    // SUPPORTED_CLAUDE_MODELS always have null metadata
    let claude_sonnet = find_model("claude-sonnet-4-20250514").expect("supported claude model");
    assert!(claude_sonnet["metadata"].is_null());

    // gateway_model_id fallback emits unlisted chat models even without metadata
    assert!(find_model("anthropic/mock_openai/unlisted-chat").is_some());

    // Non-chat `meta.kind` entries are filtered out
    assert!(find_model("anthropic/mock_openai/dall-e-3").is_none());

    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn gateway_anthropic_prefix_routing_and_tier_word_collision() {
    let dir = temp_dir("prefix-collision");
    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = captured.clone();
    let upstream_app = Router::new().route(
        "/v1/chat/completions",
        post(move |body: Bytes| {
            let cap = cap_clone.clone();
            async move {
                let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                cap.lock().unwrap().push(v.clone());
                (
                    StatusCode::OK,
                    Json(json!({
                        "id": "chat-col-1",
                        "object": "chat.completion",
                        "model": v["model"],
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2}
                    })),
                )
                    .into_response()
            }
        }),
    );
    let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(upstream_listener, upstream_app).await;
    });

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let snap_path = dir.join("runtime_snapshot.json");
    let token = "prefix-token";

    let mut snap = build_snapshot(proxy_port, &dir, upstream_addr, token);
    snap.settings.reasoning_opus = "high".to_string();
    snap.routes.rails.insert(
        "opus".to_string(),
        vec!["mock_openai/opus-rail-model".to_string()],
    );
    snap.models_metadata.insert(
        "mock_openai/gpt-opus-1".to_string(),
        ModelMetaSnapshot {
            kind: "chat".to_string(),
            reasoning: Some(ModelReasoningMetaSnapshot {
                can_reason: Some(true),
                supports_effort_control: Some(true),
                supported_efforts: Some(vec!["low".to_string(), "high".to_string()]),
                ..ModelReasoningMetaSnapshot::default()
            }),
            ..ModelMetaSnapshot::default()
        },
    );
    snap.models_metadata.insert(
        "mock_openai/opus-rail-model".to_string(),
        ModelMetaSnapshot {
            kind: "chat".to_string(),
            reasoning: Some(ModelReasoningMetaSnapshot {
                can_reason: Some(true),
                supports_effort_control: Some(true),
                supported_efforts: Some(vec!["low".to_string(), "high".to_string()]),
                ..ModelReasoningMetaSnapshot::default()
            }),
            ..ModelMetaSnapshot::default()
        },
    );
    write_owner_only(&snap_path, &snap).unwrap();

    let gateway = spawn_gateway_on_listener(
        proxy_listener,
        ProxyConfig {
            host: "127.0.0.1".to_string(),
            port: proxy_port,
            snapshot_path: Some(snap_path),
            ..ProxyConfig::default()
        },
    )
    .unwrap();
    let base = format!("http://{}", gateway.local_addr);
    let client = UpstreamClientPool::new().client_for_proxy(None).unwrap();

    // 1. Direct `anthropic/<provider>/<model>` whose model name contains "opus" must NOT collide with opus tier
    let r1 = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "anthropic/mock_openai/gpt-opus-1",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 200);

    // 2. `anthropic/claude-opus-4-20250514` when `anthropic` provider is absent routes to `opus` tier rail + gets `reasoning_opus = high`
    let r2 = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "anthropic/claude-opus-4-20250514",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 200);

    {
        let calls = captured.lock().unwrap();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["model"], "gpt-opus-1");
        assert!(calls[0].get("reasoning_effort").is_none());
        assert_eq!(calls[1]["model"], "opus-rail-model");
        assert_eq!(calls[1]["reasoning_effort"], "high");
    }

    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn gateway_openai_doors_validation_tool_codec_trim_params_and_responses_url() {
    let dir = temp_dir("doors-codec-trim");
    #[derive(Default)]
    struct StateLog {
        chat_bodies: Vec<(HeaderMap, Value)>,
        responses_bodies: Vec<Value>,
    }
    let ulog = Arc::new(Mutex::new(StateLog::default()));
    let u1 = ulog.clone();
    let u2 = ulog.clone();

    let upstream_app = Router::new()
        .route(
            "/v1/chat/completions",
            post(move |headers: HeaderMap, body: Bytes| {
                let u = u1.clone();
                async move {
                    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                    let is_stream = v.get("stream").and_then(Value::as_bool).unwrap_or(false);
                    let tool_name = v["tools"][0]["function"]["name"]
                        .as_str()
                        .unwrap_or("")
                        .to_string();
                    u.lock().unwrap().chat_bodies.push((headers, v.clone()));
                    if is_stream {
                        let sse = format!(
                            "data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"tool_calls\":[{{\"index\":0,\"id\":\"tc_1\",\"type\":\"function\",\"function\":{{\"name\":\"{tool_name}\",\"arguments\":\"{{\\\"x\\\":1}}\"}}}}]}},\"finish_reason\":null}}]}}\n\n\
                             data: {{\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"model\":\"gpt-5\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":10,\"completion_tokens\":4}}}}\n\n\
                             data: [DONE]\n\n"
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
                    let msg = if tool_name.is_empty() {
                        json!({"role": "assistant", "content": "Trimmed OK"})
                    } else {
                        json!({
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "tc_1",
                                "type": "function",
                                "function": {"name": tool_name, "arguments": "{\"x\":1}"}
                            }]
                        })
                    };
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "chat-1",
                            "object": "chat.completion",
                            "model": "gpt-5",
                            "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 10, "completion_tokens": 4}
                        })),
                    )
                        .into_response()
                }
            }),
        )
        .route(
            "/v1/responses",
            post(move |body: Bytes| {
                let u = u2.clone();
                async move {
                    let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                    u.lock().unwrap().responses_bodies.push(v);
                    (
                        StatusCode::OK,
                        Json(json!({
                            "id": "resp-root-1",
                            "model": "o3",
                            "status": "completed",
                            "output": [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Responses Root OK"}]}],
                            "usage": {"input_tokens": 6, "output_tokens": 3}
                        })),
                    )
                        .into_response()
                }
            }),
        );

    let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(upstream_listener, upstream_app).await;
    });

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let snap_path = dir.join("runtime_snapshot.json");
    let token = "doors-token";

    let mut snap = build_snapshot(proxy_port, &dir, upstream_addr, token);
    snap.settings.enable_tool_result_trimming = true;
    snap.settings.tool_result_trim_read = "on".to_string();
    snap.settings.tool_result_trim_threshold_chars = 100;
    snap.settings.tool_result_trim_keep_head_chars = 15;
    snap.settings.tool_result_trim_keep_tail_chars = 15;
    snap.settings.tool_result_trim_protect_recent_results = 0;

    if let Some(p) = snap
        .providers
        .iter_mut()
        .find(|p| p.provider_id == "mock_openai")
    {
        p.cache_affinity = Some("both".to_string());
    }
    snap.providers.push(ProviderSnapshot {
        provider_id: "openai_root".to_string(),
        display_name: "OpenAI Root".to_string(),
        provider_type: "openai".to_string(),
        custom: true,
        // Root URL without `/v1` must resolve to `/v1/responses`
        base_url: format!("http://{upstream_addr}"),
        enabled: true,
        connected: true,
        models: vec!["o3".to_string()],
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
        image_token_family: None,
        credentials: vec![CredentialSlotSnapshot {
            slot_index: 0,
            kind: "api_key".to_string(),
            label: "sk-o3".to_string(),
            source: "test".to_string(),
            enabled: true,
            account_id: None,
            expires_at_unix_s: None,
            secret: Some("sk-o3-secret".to_string()),
            refresh_token: None,
            metadata: BTreeMap::new(),
        }],
    });
    snap.models_metadata.insert(
        "mock_openai/gpt-5".to_string(),
        ModelMetaSnapshot {
            kind: "chat".to_string(),
            supported_parameters: Some(vec![
                "temperature".to_string(),
                "max_tokens".to_string(),
                "prompt_cache_key".to_string(),
            ]),
            default_parameters: Some(vec![("temperature".to_string(), json!(0.25))]),
            ..ModelMetaSnapshot::default()
        },
    );
    write_owner_only(&snap_path, &snap).unwrap();

    let gateway = spawn_gateway_on_listener(
        proxy_listener,
        ProxyConfig {
            host: "127.0.0.1".to_string(),
            port: proxy_port,
            snapshot_path: Some(snap_path),
            ..ProxyConfig::default()
        },
    )
    .unwrap();
    let base = format!("http://{}", gateway.local_addr);
    let client = UpstreamClientPool::new().client_for_proxy(None).unwrap();

    // 1. `n != 1` returns 400 on `/v1/chat/completions`
    let bad_n = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "n": 2,
                "messages": [{"role": "user", "content": "hi"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(bad_n.status(), 400);

    // 2. Same-dialect `/v1/chat/completions` trim MUST NOT bypass with stale `raw_door_body`,
    //    AND applies `default_parameters` (`temperature: 0.25`), `supported_parameters` filtering (`top_k` removed), and `x-affinity`!
    let long_tool_out = (1..=20)
        .map(|i| format!("{i:04}\t{}", "z".repeat(20)))
        .collect::<Vec<_>>()
        .join("\n");
    let trim_resp = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "top_k": 40,
                "messages": [
                    {"role": "assistant", "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "Read", "arguments": "{\"file_path\":\"a.txt\"}"}}]},
                    {"role": "tool", "tool_call_id": "tu_1", "content": long_tool_out},
                    {"role": "user", "content": "summarize"}
                ]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(trim_resp.status(), 200);

    // 3. Long (>64 char) tool name codec decode roundtrip (non-stream + stream) on `/v1/chat/completions`
    let long_tool_name =
        "mcp__server__very_long_namespace_and_operation_name_exceeding_sixty_four_chars";
    assert!(long_tool_name.len() > 64);
    let codec_sync = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "messages": [{"role": "user", "content": "call tool"}],
                "tools": [{
                    "type": "function",
                    "function": {"name": long_tool_name, "parameters": {"type": "object", "properties": {}}}
                }]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(codec_sync.status(), 200);
    let codec_sync_json = read_json(codec_sync).await;
    assert_eq!(
        codec_sync_json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        long_tool_name
    );

    let codec_sse = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {token}"))
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "mock_openai/gpt-5",
                "stream": true,
                "messages": [{"role": "user", "content": "call tool stream"}],
                "tools": [{
                    "type": "function",
                    "function": {"name": long_tool_name, "parameters": {"type": "object", "properties": {}}}
                }]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(codec_sse.status(), 200);
    let sse_text = codec_sse.text().await.unwrap();
    assert!(
        sse_text.contains(long_tool_name),
        "expected decoded long tool name in SSE: {sse_text}"
    );

    // 4. OpenAiResponses `/v1` root URL routing
    let resp_root = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "openai_root/o3",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hello responses"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(resp_root.status(), 200);
    let resp_root_json = read_json(resp_root).await;
    assert_eq!(resp_root_json["content"][0]["text"], "Responses Root OK");

    {
        let guard = ulog.lock().unwrap();
        let (hdrs0, body0) = &guard.chat_bodies[0];
        assert!(hdrs0.contains_key("x-affinity"));
        assert!(body0.get("prompt_cache_key").is_some());
        assert_eq!(body0["temperature"], 0.25);
        assert!(body0.get("top_k").is_none());
        let body0_str = serde_json::to_string(body0).unwrap();
        assert!(body0_str.contains("TRIMMED THIS TOOL RESULT"));

        let (_, body1) = &guard.chat_bodies[1];
        let sent_name = body1["tools"][0]["function"]["name"].as_str().unwrap();
        assert!(sent_name.len() <= 64);
        assert_ne!(sent_name, long_tool_name);

        assert_eq!(guard.responses_bodies.len(), 1);
    }

    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn gateway_recovery_rungs_and_learned_facts_v2() {
    let dir = temp_dir("recovery-rungs");
    let captured: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = captured.clone();

    let upstream_app = Router::new().route(
        "/v1/messages",
        post(move |body: Bytes| {
            let cap = cap_clone.clone();
            async move {
                let v: Value = serde_json::from_slice(&body).unwrap_or_default();
                cap.lock().unwrap().push(v.clone());

                if v.get("tools")
                    .and_then(Value::as_array)
                    .is_some_and(|arr| arr.iter().any(|t| t.get("strict").is_some()))
                {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": {
                                "type": "invalid_request_error",
                                "message": "tools[0].strict is not supported by this endpoint"
                            }
                        })),
                    )
                        .into_response();
                }

                if v.get("thinking")
                    .and_then(|t| t.get("type"))
                    .and_then(Value::as_str)
                    == Some("adaptive")
                {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": {
                                "type": "invalid_request_error",
                                "message": "thinking.type: 'adaptive' is not supported for this model"
                            }
                        })),
                    )
                        .into_response();
                }

                if v.get("output_config")
                    .and_then(|oc| oc.get("effort"))
                    .is_some()
                {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": {
                                "type": "invalid_request_error",
                                "message": "output_config.effort is not supported"
                            }
                        })),
                    )
                        .into_response();
                }

                if v.get("output_config")
                    .and_then(|oc| oc.get("format"))
                    .is_some()
                {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(json!({
                            "error": {
                                "type": "invalid_request_error",
                                "message": "output_config.format structured output is not supported"
                            }
                        })),
                    )
                        .into_response();
                }

                (
                    StatusCode::OK,
                    Json(json!({
                        "id": "msg_rec_ok",
                        "type": "message",
                        "role": "assistant",
                        "model": v["model"],
                        "content": [{"type": "text", "text": "Recovered All Rungs"}],
                        "stop_reason": "end_turn",
                        "usage": {"input_tokens": 100, "output_tokens": 50}
                    })),
                )
                    .into_response()
            }
        }),
    );

    let upstream_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let upstream_addr = upstream_listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(upstream_listener, upstream_app).await;
    });

    let proxy_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let proxy_port = proxy_listener.local_addr().unwrap().port();
    let snap_path = dir.join("runtime_snapshot.json");
    let db_path = dir.join("requests.db");
    let token = "recovery-token";

    let mut snap = build_snapshot(proxy_port, &dir, upstream_addr, token);
    snap.providers.push(ProviderSnapshot {
        provider_id: "anth_mock".to_string(),
        display_name: "Anthropic Mock".to_string(),
        provider_type: "anthropic".to_string(),
        custom: true,
        base_url: format!("http://{upstream_addr}/v1"),
        enabled: true,
        connected: true,
        models: vec!["claude-test".to_string()],
        headers: BTreeMap::new(),
        effective_surfaces: vec!["messages".to_string()],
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
        image_token_family: None,
        credentials: vec![CredentialSlotSnapshot {
            slot_index: 0,
            kind: "api_key".to_string(),
            label: "sk-anth".to_string(),
            source: "test".to_string(),
            enabled: true,
            account_id: None,
            expires_at_unix_s: None,
            secret: Some("sk-anth-1".to_string()),
            refresh_token: None,
            metadata: BTreeMap::new(),
        }],
    });
    snap.models_metadata.insert(
        "anth_mock/claude-test".to_string(),
        ModelMetaSnapshot {
            kind: "chat".to_string(),
            input_price: Some(3.0),
            output_price: Some(15.0),
            ..ModelMetaSnapshot::default()
        },
    );
    write_owner_only(&snap_path, &snap).unwrap();

    let gateway = spawn_gateway_on_listener(
        proxy_listener,
        ProxyConfig {
            host: "127.0.0.1".to_string(),
            port: proxy_port,
            snapshot_path: Some(snap_path),
            db_path: Some(db_path.clone()),
            ..ProxyConfig::default()
        },
    )
    .unwrap();
    let base = format!("http://{}", gateway.local_addr);
    let client = UpstreamClientPool::new().client_for_proxy(None).unwrap();

    // 1. Trigger `tools[].strict` -> `thinking.type = adaptive` -> `output_config.format` prompt fallback
    let r1 = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "anth_mock/claude-test",
                "max_tokens": 4096,
                "thinking": {"type": "adaptive"},
                "output_config": {
                    "format": {
                        "type": "json_schema",
                        "schema": {"type": "object", "properties": {"ok": {"type": "boolean"}}}
                    }
                },
                "tools": [{"name": "ping", "strict": true, "input_schema": {"type": "object"}}],
                "messages": [{"role": "user", "content": "run"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r1.status(), 200);
    let r1_json = read_json(r1).await;
    assert_eq!(r1_json["content"][0]["text"], "Recovered All Rungs");

    // Verify adaptive downgraded to manual budget_tokens + structured output injected into system
    let calls_count_after_r1 = {
        let calls = captured.lock().unwrap();
        let last = calls.last().unwrap();
        assert_eq!(last["thinking"]["type"], "enabled");
        assert_eq!(last["thinking"]["budget_tokens"], 1024);
        assert!(last["tools"][0].get("strict").is_none());
        assert!(last.get("output_config").is_none());
        let sys_text = last["system"].as_str().unwrap_or("");
        assert!(sys_text.contains("JSON"));
        calls.len()
    };

    // 2. Trigger `output_config.effort` rejection while preserving manual `thinking`!
    let r2 = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "anth_mock/claude-test",
                "max_tokens": 4096,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "effort test"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r2.status(), 200);

    // 3. Subsequent request with `thinking` + `output_config.effort` should immediately strip `output_config.effort`
    //    via learned_facts v2 WITHOUT stripping `thinking`, succeeding in a single attempt!
    let count_before_r3 = captured.lock().unwrap().len();
    assert!(count_before_r3 > calls_count_after_r1);
    let r3 = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", token)
        .header("content-type", "application/json")
        .body(
            serde_json::to_vec(&json!({
                "model": "anth_mock/claude-test",
                "max_tokens": 4096,
                "thinking": {"type": "enabled", "budget_tokens": 2048},
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "learned test"}]
            }))
            .unwrap(),
        )
        .send()
        .await
        .unwrap();
    assert_eq!(r3.status(), 200);
    {
        let calls = captured.lock().unwrap();
        assert_eq!(calls.len(), count_before_r3 + 1);
        let r3_body = calls.last().unwrap();
        assert_eq!(r3_body["thinking"]["type"], "enabled");
        assert!(r3_body.get("output_config").is_none());
    }

    let facts_raw = std::fs::read_to_string(dir.join("learned_facts.json")).unwrap();
    let facts_doc: Value = serde_json::from_str(&facts_raw).unwrap();
    assert_eq!(facts_doc["version"], 2);
    let kinds: Vec<&str> = facts_doc["facts"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|f| f["fact_kind"].as_str())
        .collect();
    assert!(kinds.contains(&"effort_value_rejected"));
    assert!(kinds.contains(&"structured_output_unsupported"));
    assert!(kinds.contains(&"reasoning_field_rejected"));

    gateway.shutdown().await;

    // Verify 1e6x cost persisted properly: (100 * 3.0 + 50 * 15.0) / 1e6 = 0.00105 USD per request
    let store = RequestLogStore::open_read_only(&db_path).unwrap();
    let rows = store.list_requests(&QueryFilter::default()).unwrap();
    assert_eq!(rows.len(), 3);
    for row in &rows {
        let cost = row.cost_usd.expect("cost_usd recorded");
        assert!((cost - 0.00105).abs() < 1e-9);
    }
    store.close();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn internal_snapshot_accepts_large_payload_and_watcher_recovers_missing_startup_file() {
    let dir = temp_dir("large-snapshot-watch");
    let snap_path = dir.join("runtime_snapshot.json");
    let token = "large-snap-tok";
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let gateway = spawn_gateway_on_listener(
        listener,
        ProxyConfig {
            host: "127.0.0.1".to_string(),
            port,
            snapshot_path: Some(snap_path.clone()),
            ..ProxyConfig::default()
        },
    )
    .unwrap();
    let base = format!("http://{}", gateway.local_addr);
    let client = UpstreamClientPool::new().client_for_proxy(None).unwrap();

    // Write initial valid snapshot after gateway started (startup had no file)
    let mut snap = build_snapshot(
        port,
        &dir,
        std::net::SocketAddr::from(([127, 0, 0, 1], 9)),
        token,
    );
    write_owner_only(&snap_path, &snap).unwrap();
    tokio::time::sleep(Duration::from_millis(450)).await;
    let wrong_tok = client
        .get(format!("{base}/v1/models"))
        .header("authorization", "Bearer wrong-token")
        .send()
        .await
        .unwrap();
    assert_eq!(wrong_tok.status(), 401);
    let watched = client
        .get(format!("{base}/v1/models"))
        .header("authorization", format!("Bearer {token}"))
        .send()
        .await
        .unwrap();
    assert_eq!(watched.status(), 200);

    // Push a >2.5 MiB snapshot payload over `/_internal/snapshot` (regression for 2 MiB default limit -> 413)
    snap.generation_id = 42;
    for i in 0..8500 {
        snap.models_metadata.insert(
            format!("anthropic/mock_large/model-{i:04}"),
            ModelMetaSnapshot {
                kind: "chat".to_string(),
                display_name: Some(format!(
                    "Large Model {i} with padding metadata description for size"
                )),
                context_length: Some(128_000),
                max_output_tokens: Some(8_192),
                ..ModelMetaSnapshot::default()
            },
        );
    }
    let body = serde_json::to_vec(&snap).unwrap();
    assert!(
        body.len() > 2_500_000,
        "expected >2.5MB snapshot body, got {}",
        body.len()
    );
    let push_resp = client
        .post(format!("{base}/_internal/snapshot"))
        .header("content-type", "application/json")
        .body(body)
        .send()
        .await
        .unwrap();
    assert_eq!(push_resp.status(), 200);
    let push_json = read_json(push_resp).await;
    assert_eq!(push_json["generation_id"], 42);

    gateway.shutdown().await;
    let _ = std::fs::remove_dir_all(&dir);
}
