//! JSON-RPC 2.0 MCP server state machine, stdio NDJSON loop, and Axum Streamable HTTP router.
//!
//! Matches `src/my_claude_code/mcp_media/server.py` and
//! `src/my_claude_code/api/websearch_mcp_routes.py`.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use serde_json::{Map, Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};

use crate::outputs::{SessionLog, call_tool_error, text_result};
use crate::tools::{
    MCP_MEDIA_SERVER_NAME, MCP_WEBSEARCH_SERVER_NAME, MediaTool, TOOL_MEDIA_STATUS,
    available_tools_error_data, derive_tools, derive_tools_from_str, tool_definitions,
    tool_list_bytes, validate_websearch_arguments, websearch_tool_definitions,
};

pub const WEBSEARCH_MCP_PROTOCOL_VERSION: &str = "2025-03-26";
pub const MEDIA_MCP_PROTOCOL_VERSION: &str = "2025-11-25";

const WEBSEARCH_SUPPORTED_VERSIONS: &[&str] = &["2025-03-26", "2024-11-05"];
const MEDIA_SUPPORTED_VERSIONS: &[&str] = &["2026-07-28", "2025-11-25", "2025-03-26", "2024-11-05"];

pub const JSONRPC_PARSE_ERROR: i64 = -32700;
pub const JSONRPC_INVALID_REQUEST: i64 = -32600;
pub const JSONRPC_METHOD_NOT_FOUND: i64 = -32601;
pub const JSONRPC_INVALID_PARAMS: i64 = -32602;
pub const JSONRPC_SERVER_DISABLED: i64 = -32000;

/// Async tool execution hook for `tools/call`.
pub type ToolFuture<'a> = Pin<Box<dyn Future<Output = Value> + Send + 'a>>;

pub trait ToolExecutor: Send + Sync {
    fn execute<'a>(&'a self, tool_name: &'a str, arguments: &'a Value) -> ToolFuture<'a>;
}

/// Which tool family an `McpServer` exposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum McpServerKind {
    Media,
    WebSearch,
}

/// Outcome of handling one JSON-RPC 2.0 payload or HTTP POST.
#[derive(Debug, Clone, PartialEq)]
pub struct RpcOutcome {
    pub status_code: u16,
    pub payload: Option<Value>,
}

/// JSON-RPC 2.0 MCP server state machine.
pub struct McpServer {
    kind: McpServerKind,
    server_name: String,
    server_version: String,
    default_protocol_version: String,
    supported_protocol_versions: Vec<String>,
    tools: Vec<Value>,
    media_tools: Vec<MediaTool>,
    catalogue: Option<Value>,
    http_enabled: AtomicBool,
    initialized: AtomicBool,
    session_log: SessionLog,
    executor: Option<Arc<dyn ToolExecutor>>,
}

impl McpServer {
    /// Build a Media MCP server from an optional `GET /v1/media/models` catalogue.
    pub fn media(catalogue: Option<Value>, server_version: impl Into<String>) -> Self {
        let media_tools = derive_tools(catalogue.as_ref());
        Self::from_media_tools(media_tools, catalogue, server_version)
    }

    /// Build a Media MCP server from raw `GET /v1/media/models` JSON text, preserving field order.
    pub fn media_from_str(
        raw_catalogue: &str,
        server_version: impl Into<String>,
    ) -> Result<Self, serde_json::Error> {
        let catalogue: Value = serde_json::from_str(raw_catalogue)?;
        let media_tools = derive_tools_from_str(raw_catalogue)?;
        let cat_opt = if catalogue.is_null() {
            None
        } else {
            Some(catalogue)
        };
        Ok(Self::from_media_tools(media_tools, cat_opt, server_version))
    }

    fn from_media_tools(
        media_tools: Vec<MediaTool>,
        catalogue: Option<Value>,
        server_version: impl Into<String>,
    ) -> Self {
        let tools = tool_definitions(&media_tools);
        Self {
            kind: McpServerKind::Media,
            server_name: MCP_MEDIA_SERVER_NAME.to_string(),
            server_version: server_version.into(),
            default_protocol_version: MEDIA_MCP_PROTOCOL_VERSION.to_string(),
            supported_protocol_versions: MEDIA_SUPPORTED_VERSIONS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            tools,
            media_tools,
            catalogue,
            http_enabled: AtomicBool::new(true),
            initialized: AtomicBool::new(false),
            session_log: SessionLog::new(),
            executor: None,
        }
    }

    /// Build a WebSearch MCP server (`web_search`, `web_fetch`, `search_docs`).
    pub fn websearch(server_version: impl Into<String>, http_enabled: bool) -> Self {
        Self {
            kind: McpServerKind::WebSearch,
            server_name: MCP_WEBSEARCH_SERVER_NAME.to_string(),
            server_version: server_version.into(),
            default_protocol_version: WEBSEARCH_MCP_PROTOCOL_VERSION.to_string(),
            supported_protocol_versions: WEBSEARCH_SUPPORTED_VERSIONS
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            tools: websearch_tool_definitions(),
            media_tools: Vec::new(),
            catalogue: None,
            http_enabled: AtomicBool::new(http_enabled),
            initialized: AtomicBool::new(false),
            session_log: SessionLog::new(),
            executor: None,
        }
    }

    /// Attach a custom async `tools/call` executor.
    pub fn with_executor(mut self, executor: Arc<dyn ToolExecutor>) -> Self {
        self.executor = Some(executor);
        self
    }

    pub fn kind(&self) -> McpServerKind {
        self.kind
    }

    pub fn is_initialized(&self) -> bool {
        self.initialized.load(Ordering::SeqCst)
    }

    pub fn is_http_enabled(&self) -> bool {
        self.http_enabled.load(Ordering::SeqCst)
    }

    pub fn set_http_enabled(&self, enabled: bool) {
        self.http_enabled.store(enabled, Ordering::SeqCst);
    }

    pub fn tools(&self) -> &[Value] {
        &self.tools
    }

    pub fn session_log(&self) -> &SessionLog {
        &self.session_log
    }

    fn tool_by_name(&self, name: &str) -> Option<&Value> {
        self.tools
            .iter()
            .find(|t| t.get("name").and_then(Value::as_str) == Some(name))
    }

    fn tool_names_joined(&self) -> String {
        self.tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Handle one raw JSON-RPC 2.0 payload (HTTP body or one NDJSON line).
    pub async fn handle_raw_bytes(&self, raw_body: &[u8]) -> RpcOutcome {
        let Ok(text) = std::str::from_utf8(raw_body) else {
            return RpcOutcome {
                status_code: 400,
                payload: Some(jsonrpc_error_payload(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    "Parse error: invalid JSON payload.",
                    None,
                )),
            };
        };
        let Ok(payload) = serde_json::from_str::<Value>(text) else {
            return RpcOutcome {
                status_code: 400,
                payload: Some(jsonrpc_error_payload(
                    Value::Null,
                    JSONRPC_PARSE_ERROR,
                    "Parse error: invalid JSON payload.",
                    None,
                )),
            };
        };

        let Some(obj) = payload.as_object() else {
            return RpcOutcome {
                status_code: 400,
                payload: Some(jsonrpc_error_payload(
                    Value::Null,
                    JSONRPC_INVALID_REQUEST,
                    "Invalid Request: expected JSON-RPC 2.0 object with non-empty string 'method'.",
                    None,
                )),
            };
        };

        let req_id_opt = obj.get("id").filter(|v| !v.is_null()).cloned();
        let valid_version = obj.get("jsonrpc").and_then(Value::as_str) == Some("2.0");
        let method_opt = obj
            .get("method")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|m| !m.is_empty());

        let Some(method) = (if valid_version { method_opt } else { None }) else {
            return RpcOutcome {
                status_code: 400,
                payload: Some(jsonrpc_error_payload(
                    obj.get("id").cloned().unwrap_or(Value::Null),
                    JSONRPC_INVALID_REQUEST,
                    "Invalid Request: expected JSON-RPC 2.0 object with non-empty string 'method'.",
                    None,
                )),
            };
        };

        // Notifications have no `id` (or `id: null`): 202 Accepted on HTTP, silent on stdio.
        let Some(req_id) = req_id_opt else {
            if method == "notifications/initialized" {
                self.initialized.store(true, Ordering::SeqCst);
            }
            return RpcOutcome {
                status_code: 202,
                payload: None,
            };
        };

        let params = obj.get("params");

        match method {
            "initialize" => {
                let client_version = params
                    .and_then(Value::as_object)
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(Value::as_str);
                let negotiated = match client_version {
                    Some(v) if self.supported_protocol_versions.iter().any(|s| s == v) => {
                        v.to_string()
                    }
                    _ => self.default_protocol_version.clone(),
                };
                RpcOutcome {
                    status_code: 200,
                    payload: Some(jsonrpc_result_payload(
                        req_id,
                        json!({
                            "protocolVersion": negotiated,
                            "capabilities": { "tools": {} },
                            "serverInfo": {
                                "name": self.server_name,
                                "version": self.server_version,
                            },
                        }),
                    )),
                }
            }
            "ping" => RpcOutcome {
                status_code: 200,
                payload: Some(jsonrpc_result_payload(req_id, json!({}))),
            },
            "tools/list" => RpcOutcome {
                status_code: 200,
                payload: Some(jsonrpc_result_payload(
                    req_id,
                    json!({ "tools": self.tools }),
                )),
            },
            "tools/call" => {
                let Some(params_obj) = params.and_then(Value::as_object) else {
                    return RpcOutcome {
                        status_code: 200,
                        payload: Some(jsonrpc_error_payload(
                            req_id,
                            JSONRPC_INVALID_PARAMS,
                            &format!(
                                "Invalid params: 'params' must be an object with 'name' and 'arguments'. Available tools: {}.",
                                self.tool_names_joined()
                            ),
                            Some(available_tools_error_data(&self.tools)),
                        )),
                    };
                };

                let raw_name = params_obj.get("name");
                let tool_name_opt = raw_name.and_then(Value::as_str);
                let Some(tool_def) = tool_name_opt.and_then(|n| self.tool_by_name(n)) else {
                    let repr = raw_name
                        .map(python_repr)
                        .unwrap_or_else(|| "None".to_string());
                    return RpcOutcome {
                        status_code: 200,
                        payload: Some(jsonrpc_error_payload(
                            req_id,
                            JSONRPC_INVALID_PARAMS,
                            &format!(
                                "Invalid params: unknown tool {repr}. Available tools: {}.",
                                self.tool_names_joined()
                            ),
                            Some(available_tools_error_data(&self.tools)),
                        )),
                    };
                };

                let tool_name = tool_name_opt.unwrap_or("");
                let raw_args = params_obj
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));

                let result = self
                    .dispatch_tool_call(tool_name, tool_def, &raw_args)
                    .await;
                RpcOutcome {
                    status_code: 200,
                    payload: Some(jsonrpc_result_payload(req_id, result)),
                }
            }
            other => RpcOutcome {
                status_code: 200,
                payload: Some(jsonrpc_error_payload(
                    req_id,
                    JSONRPC_METHOD_NOT_FOUND,
                    &format!("Method not found: '{}'", other),
                    None,
                )),
            },
        }
    }

    async fn dispatch_tool_call(
        &self,
        tool_name: &str,
        tool_def: &Value,
        raw_args: &Value,
    ) -> Value {
        match self.kind {
            McpServerKind::WebSearch => match validate_websearch_arguments(tool_name, raw_args) {
                Err(reason) => {
                    let schema = tool_def.get("inputSchema");
                    call_tool_error(&reason, schema)
                }
                Ok(validated) => {
                    let args_val = Value::Object(validated);
                    if let Some(exec) = &self.executor {
                        exec.execute(tool_name, &args_val).await
                    } else {
                        call_tool_error(
                            &format!(
                                "{tool_name} requires an active MCC upstream WebSearch runtime."
                            ),
                            None,
                        )
                    }
                }
            },
            McpServerKind::Media => {
                if tool_name == TOOL_MEDIA_STATUS {
                    if let Some(exec) = &self.executor {
                        return exec.execute(tool_name, raw_args).await;
                    }
                    return self.builtin_media_status(raw_args);
                }

                if let Some(err) = validate_media_required_args(tool_def, raw_args) {
                    return call_tool_error(&err, tool_def.get("inputSchema"));
                }

                if let Some(exec) = &self.executor {
                    exec.execute(tool_name, raw_args).await
                } else {
                    call_tool_error(
                        &format!("{tool_name} requires a connected MCC media server runtime."),
                        None,
                    )
                }
            }
        }
    }

    fn builtin_media_status(&self, raw_args: &Value) -> Value {
        let obj = raw_args.as_object();
        let model_filter = obj
            .and_then(|m| m.get("model"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        let op_filter = obj
            .and_then(|m| m.get("operation"))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");

        if !model_filter.is_empty() || !op_filter.is_empty() {
            return inspect_catalogue(self.catalogue.as_ref(), model_filter, op_filter);
        }

        let tool_names: Vec<&str> = self.media_tools.iter().map(|t| t.name.as_str()).collect();
        let bytes = tool_list_bytes(&self.media_tools);
        let mut lines = vec![
            format!("MCC media server (mcc-mcp {})", self.server_version),
            format!(
                "Tools this session: {} ({bytes} bytes of tool text).",
                tool_names.join(", ")
            ),
        ];
        let results = self.session_log.snapshot();
        if !results.is_empty() {
            lines.push("This session:".to_string());
            for r in results {
                let paths = if r.paths.is_empty() {
                    String::new()
                } else {
                    format!(" -> {}", r.paths.join(", "))
                };
                let late = if r.after_app_stopped_waiting {
                    " (finished after the app stopped waiting; the provider billed it)"
                } else {
                    ""
                };
                let failed = if r.error { " (failed)" } else { "" };
                lines.push(format!(
                    "- {} {}: {}{}{}{}",
                    r.finished_at, r.tool, r.summary, failed, paths, late
                ));
            }
        }
        text_result(&lines.join("\n"), false, None)
    }

    /// Run a newline-delimited JSON-RPC 2.0 loop on `reader`/`writer` until EOF.
    pub async fn serve_stdio<R, W>(&self, reader: R, mut writer: W) -> std::io::Result<()>
    where
        R: AsyncRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut lines = BufReader::new(reader).lines();
        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let outcome = self.handle_raw_bytes(trimmed.as_bytes()).await;
            if let Some(payload) = outcome.payload {
                let encoded = serde_json::to_string(&payload).unwrap_or_default();
                writer.write_all(encoded.as_bytes()).await?;
                writer.write_all(b"\n").await?;
                writer.flush().await?;
            }
        }
        Ok(())
    }
}

fn validate_media_required_args(tool_def: &Value, raw_args: &Value) -> Option<String> {
    let tool_name = tool_def
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("tool");
    let Some(args_obj) = raw_args.as_object() else {
        return Some(format!(
            "Invalid arguments for {tool_name}: expected a JSON object."
        ));
    };
    let required = tool_def
        .get("inputSchema")
        .and_then(|s| s.get("required"))
        .and_then(Value::as_array);
    if let Some(req_list) = required {
        for req_val in req_list {
            if let Some(req_key) = req_val.as_str() {
                let missing = match args_obj.get(req_key) {
                    None | Some(Value::Null) => true,
                    Some(Value::String(s)) => s.trim().is_empty(),
                    Some(Value::Array(a)) => a.is_empty(),
                    _ => false,
                };
                if missing {
                    return Some(format!(
                        "Invalid arguments for {tool_name}: missing required parameter '{req_key}'."
                    ));
                }
            }
        }
    }
    None
}

fn inspect_catalogue(catalogue: Option<&Value>, model_filter: &str, op_filter: &str) -> Value {
    let Some(Value::Object(cat)) = catalogue else {
        return text_result(
            "No media catalogue is loaded in this session.",
            false,
            Some(json!({ "matched_models": [], "matched_operations": [] })),
        );
    };

    let mut lines: Vec<String> = Vec::new();
    let mut matched_models: Vec<Value> = Vec::new();
    let mut matched_operations: Vec<Value> = Vec::new();

    if let Some(Value::Array(data)) = cat.get("data") {
        for entry_val in data {
            let Some(entry) = entry_val.as_object() else {
                continue;
            };
            let model_ref = entry.get("id").and_then(Value::as_str).unwrap_or("");
            let matches_model = model_filter.is_empty()
                || model_ref == model_filter
                || model_ref.ends_with(&format!("/{model_filter}"))
                || model_ref
                    .to_ascii_lowercase()
                    .contains(&model_filter.to_ascii_lowercase());
            if !matches_model {
                continue;
            }
            let Some(Value::Object(operations)) = entry.get("operations") else {
                continue;
            };
            let selected: Vec<(&String, &Map<String, Value>)> = operations
                .iter()
                .filter_map(|(op, info_val)| {
                    let info = info_val.as_object()?;
                    if op_filter.is_empty() || op == op_filter {
                        Some((op, info))
                    } else {
                        None
                    }
                })
                .collect();
            if selected.is_empty() {
                continue;
            }
            let provider = entry
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or("unknown");
            lines.push(format!("Model: {model_ref} (provider: {provider})"));
            let mut ops_map = Map::new();
            for (op, op_info) in selected {
                let endpoint = op_info
                    .get("endpoint")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                lines.push(format!("  Operation {op} ({endpoint}):"));
                ops_map.insert(op.clone(), Value::Object(op_info.clone()));
            }
            matched_models.push(json!({
                "id": model_ref,
                "operations": Value::Object(ops_map),
            }));
        }
    }

    if let Some(Value::Array(rails)) = cat.get("rails") {
        for rail_val in rails {
            let Some(rail) = rail_val.as_object() else {
                continue;
            };
            let Some(Value::Object(operations)) = rail.get("operations") else {
                continue;
            };
            for (op, info_val) in operations {
                let Some(info) = info_val.as_object() else {
                    continue;
                };
                if !op_filter.is_empty() && op != op_filter {
                    continue;
                }
                let models = info.get("models").and_then(Value::as_array);
                let Some(models_arr) = models.filter(|m| !m.is_empty()) else {
                    continue;
                };
                if op_filter.is_empty() && !model_filter.is_empty() {
                    let matches = models_arr.iter().any(|m| {
                        let s = m.as_str().unwrap_or("");
                        s == model_filter
                            || s.ends_with(&format!("/{model_filter}"))
                            || s.to_ascii_lowercase()
                                .contains(&model_filter.to_ascii_lowercase())
                    });
                    if !matches {
                        continue;
                    }
                }
                let mut record = info.clone();
                record.insert(
                    "rail".to_string(),
                    rail.get("rail").cloned().unwrap_or(Value::Null),
                );
                record.insert("operation".to_string(), Value::String(op.clone()));
                matched_operations.push(Value::Object(record));
            }
        }
    }

    if lines.is_empty() {
        lines.push(format!(
            "No matching model/operation in catalogue (model={model_filter:?}, operation={op_filter:?})."
        ));
    }

    text_result(
        &lines.join("\n"),
        false,
        Some(json!({
            "matched_models": matched_models,
            "matched_operations": matched_operations,
        })),
    )
}

fn jsonrpc_error_payload(req_id: Value, code: i64, message: &str, data: Option<Value>) -> Value {
    let mut err = Map::new();
    err.insert("code".to_string(), json!(code));
    err.insert("message".to_string(), Value::String(message.to_string()));
    if let Some(d) = data {
        err.insert("data".to_string(), d);
    }
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "error": Value::Object(err),
    })
}

fn jsonrpc_result_payload(req_id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req_id,
        "result": result,
    })
}

fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::String(s) => format!("'{}'", s.replace('\'', "\\'")),
        other => serde_json::to_string(other).unwrap_or_else(|_| "None".to_string()),
    }
}

fn render_http_response(headers: &HeaderMap, outcome: RpcOutcome) -> Response {
    let status = StatusCode::from_u16(outcome.status_code).unwrap_or(StatusCode::OK);
    let Some(payload) = outcome.payload else {
        return status.into_response();
    };
    let accept = headers
        .get(header::ACCEPT)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();

    if status == StatusCode::OK
        && accept.contains("text/event-stream")
        && !accept.contains("application/json")
    {
        let encoded = serde_json::to_string(&payload).unwrap_or_default();
        let frame = format!("event: message\ndata: {encoded}\n\n");
        let mut resp = (StatusCode::OK, frame).into_response();
        resp.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/event-stream"),
        );
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
        return resp;
    }

    (status, axum::Json(payload)).into_response()
}

fn disabled_http_response(headers: &HeaderMap) -> Response {
    let outcome = RpcOutcome {
        status_code: 503,
        payload: Some(jsonrpc_error_payload(
            Value::Null,
            JSONRPC_SERVER_DISABLED,
            "HTTP MCP web search endpoint is disabled (WEB_SEARCH_MCP_HTTP_ENABLED=false).",
            None,
        )),
    };
    render_http_response(headers, outcome)
}

async fn handle_http_probe(State(server): State<Arc<McpServer>>, headers: HeaderMap) -> Response {
    if !server.is_http_enabled() {
        return disabled_http_response(&headers);
    }
    let mut resp = StatusCode::NO_CONTENT.into_response();
    resp.headers_mut().insert(
        header::ALLOW,
        HeaderValue::from_static("POST, HEAD, OPTIONS"),
    );
    resp
}

async fn handle_http_post(
    State(server): State<Arc<McpServer>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if !server.is_http_enabled() {
        return disabled_http_response(&headers);
    }
    let outcome = server.handle_raw_bytes(&body).await;
    render_http_response(&headers, outcome)
}

/// Build an Axum Streamable HTTP router mounting `/mcp` and `/v1/mcp/websearch`.
pub fn mcp_http_router(server: Arc<McpServer>) -> Router {
    let handler = post(handle_http_post)
        .head(handle_http_probe)
        .options(handle_http_probe);
    Router::new()
        .route("/mcp", handler.clone())
        .route("/v1/mcp/websearch", handler)
        .with_state(server)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};

    struct StaticExecutor;

    impl ToolExecutor for StaticExecutor {
        fn execute<'a>(&'a self, tool_name: &'a str, arguments: &'a Value) -> ToolFuture<'a> {
            Box::pin(async move {
                text_result(
                    &format!("ok:{tool_name}"),
                    false,
                    Some(json!({ "tool": tool_name, "arguments": arguments })),
                )
            })
        }
    }

    async fn raw_http_request(addr: std::net::SocketAddr, request: &str) -> String {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream
            .write_all(request.as_bytes())
            .await
            .expect("write request");
        stream.flush().await.expect("flush request");
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.expect("read response");
        String::from_utf8_lossy(&buf).into_owned()
    }

    #[tokio::test]
    async fn stdio_ndjson_round_trip_and_errors() {
        let server = McpServer::websearch("8.26.0", true).with_executor(Arc::new(StaticExecutor));
        let input = [
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}"#,
            r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#,
            r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#,
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"web_search","arguments":{"query":"rust"}}}"#,
            r#"{"jsonrpc":"2.0","id":5,"method":"resources/list"}"#,
            "{bad json",
        ]
        .join("\n")
            + "\n";

        let mut output = Vec::new();
        server
            .serve_stdio(input.as_bytes(), &mut output)
            .await
            .expect("serve_stdio");
        assert!(server.is_initialized());

        let lines: Vec<Value> = String::from_utf8(output)
            .expect("utf8")
            .lines()
            .map(|l| serde_json::from_str(l).expect("json line"))
            .collect();
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(lines[1]["result"], json!({}));
        assert_eq!(
            lines[2]["result"]["tools"].as_array().map(Vec::len),
            Some(3)
        );
        assert_eq!(lines[3]["result"]["isError"], false);
        assert_eq!(lines[4]["error"]["code"], JSONRPC_METHOD_NOT_FOUND);
        assert_eq!(lines[5]["error"]["code"], JSONRPC_PARSE_ERROR);
    }

    #[tokio::test]
    async fn axum_http_routes_and_sse_negotiation() {
        let server =
            Arc::new(McpServer::websearch("8.26.0", true).with_executor(Arc::new(StaticExecutor)));
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr = listener.local_addr().expect("local_addr");
        let router = mcp_http_router(Arc::clone(&server));
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });

        let head = raw_http_request(
            addr,
            "HEAD /v1/mcp/websearch HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 204"), "{head}");
        assert!(
            head.to_ascii_lowercase()
                .contains("allow: post, head, options")
        );

        let body = r#"{"jsonrpc":"2.0","id":1,"method":"ping"}"#;
        let sse_req = format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nAccept: text/event-stream\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let sse_resp = raw_http_request(addr, &sse_req).await;
        assert!(sse_resp.starts_with("HTTP/1.1 200"), "{sse_resp}");
        assert!(sse_resp.contains("event: message\ndata: "));

        server.set_http_enabled(false);
        let disabled_req = format!(
            "POST /v1/mcp/websearch HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let disabled_resp = raw_http_request(addr, &disabled_req).await;
        assert!(disabled_resp.starts_with("HTTP/1.1 503"), "{disabled_resp}");
        assert!(disabled_resp.contains("-32000"));

        handle.abort();
    }
}
