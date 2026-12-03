use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use rusqlite::{
    Connection, OpenFlags, ToSql, TransactionBehavior, params_from_iter, types::ValueRef,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::schema::{
    ATTEMPT_INSERT_COLUMNS, BODY_COMPRESSION_LEVEL, BODY_DICT_MIN_SAMPLES, BODY_DICT_SIZE,
    BODY_DICT_TRAINING_SAMPLES, CHUNKED_DICT_ID, CHUNKS_STEP_BLOBS, DETAIL_DIVERTED, DETAIL_ERROR,
    DETAIL_FALLBACK, DETAIL_UPSTREAM, DICT_KIND_PROMPT, DICT_KIND_REST, DICT_KIND_WIRE,
    DICT_REFRESH_AGE_SECONDS, DICT_REFRESH_CHECK_INSERTS, DICT_REFRESH_MIN_SAMPLES, HOUR_SECONDS,
    LATENCY_BUCKETS, LATENCY_CEILING_MS, LATENCY_FLOOR_MS, MAX_ERROR_CHARS, MAX_TEXT_CHARS,
    REQUEST_INSERT_COLUMNS, ROLLUP_COUNTERS, ROLLUP_DIMENSIONS, TOTALS_COUNTERS,
    UNKNOWN_PROVIDER_KEY, WIRE_DICT_SIZE, configure_ro_connection, configure_rw_connection,
    init_log_schema,
};
use crate::search::{RequestSearchStore, search_index_path};
use crate::zstd_codec::{
    BodyFields, WireBodyStored, canonical_tool_definition, chunk_check, compress_zstd,
    decode_chunk_envelope, decompress_zstd, encode_chunk_envelope, encode_wire_body,
    merge_body_fields, pack_input_blob, pack_rest_blob, parse_wire_envelope, sha256_bytes,
    sha256_hex, train_dictionary, unpack_bodies, value_digest,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictKind {
    Prompt,
    Rest,
    Wire,
}

impl DictKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Prompt => DICT_KIND_PROMPT,
            Self::Rest => DICT_KIND_REST,
            Self::Wire => DICT_KIND_WIRE,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RouteAttemptInput {
    pub attempt: i64,
    pub provider: Option<String>,
    pub model_ref: Option<String>,
    pub outcome: String,
    pub error_kind: Option<String>,
    pub error_message: Option<String>,
    pub duration_ms: Option<f64>,
    pub params: Option<Value>,
    pub wire_body: Option<String>,
    pub reasoning_emitted: Option<bool>,
    pub key_index: Option<i64>,
    pub key_label: Option<String>,
    pub ladder_tries: Option<i64>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub cost_usd: Option<f64>,
    pub cost_source: Option<String>,
    pub ttft_ms: Option<f64>,
    pub first_reasoning_ms: Option<f64>,
    pub proxy_label: Option<String>,
    pub gen_first_ms: Option<f64>,
    pub gen_last_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CapturedImageInput {
    pub sha256: String,
    pub kind: String,
    pub media_type: Option<String>,
    pub source_bytes: Option<i64>,
    pub width: Option<i64>,
    pub height: Option<i64>,
    pub thumbnail_media_type: Option<String>,
    pub thumbnail_base64: Option<String>,
    pub sent_width: Option<i64>,
    pub sent_height: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MediaOutputInput {
    pub direction: String,
    pub idx: i64,
    pub sha256: String,
    pub mime: Option<String>,
    pub bytes: Option<i64>,
    pub stored: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MediaJobInput {
    pub job_id: String,
    pub request_id: String,
    pub provider: String,
    pub model: String,
    pub requested_model: Option<String>,
    pub upstream_id: String,
    pub key_index: Option<i64>,
    pub key_fingerprint: Option<String>,
    pub key_label: Option<String>,
    pub proxy_label: Option<String>,
    pub status: Option<String>,
    pub status_raw: Option<String>,
    pub progress: Option<i64>,
    pub seconds: Option<f64>,
    pub size: Option<String>,
    pub prompt: Option<String>,
    pub error: Option<String>,
    pub usage_json: Option<String>,
    pub created_at: f64,
    pub updated_at: Option<f64>,
    pub completed_at: Option<f64>,
    pub job_dialect: Option<String>,
    pub poll_url: Option<String>,
    pub content_url: Option<String>,
    pub operation: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestRecord {
    pub id: String,
    pub ts_epoch: f64,
    pub ts_iso: Option<String>,
    pub endpoint: String,
    pub protocol: String,
    pub requested_model: Option<String>,
    pub provider: Option<String>,
    pub resolved_model: Option<String>,
    pub route_attempt: Option<i64>,
    pub route_primary_model: Option<String>,
    pub route_chain: Option<String>,
    pub route_diverted_from: Option<String>,
    pub route_diversion: Option<String>,
    #[serde(default)]
    pub stream: bool,
    pub input_text: Option<String>,
    pub output_text: Option<String>,
    pub input_sha256: Option<String>,
    pub output_sha256: Option<String>,
    pub input_chars: Option<i64>,
    pub output_chars: Option<i64>,
    pub reasoning: Option<String>,
    pub requested_reasoning: Option<String>,
    pub reasoning_adaptation: Option<String>,
    pub reasoning_adaptation_kind: Option<String>,
    pub params: Option<Value>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub cache_write_5m_tokens: Option<i64>,
    pub cache_write_1h_tokens: Option<i64>,
    pub ttft_ms: Option<f64>,
    pub ttft_winner_ms: Option<f64>,
    pub reasoning_tokens: Option<i64>,
    pub duration_ms: Option<f64>,
    pub status: String,
    pub error_kind: Option<String>,
    pub error_message: Option<String>,
    pub headers: Option<Value>,
    pub key_index: Option<i64>,
    pub key_label: Option<String>,
    pub thinking_text: Option<String>,
    pub thinking_chars: Option<i64>,
    pub tool_calls: Option<Value>,
    pub tool_call_count: Option<i64>,
    pub optimization: Option<String>,
    pub optimization_tokens_saved: Option<i64>,
    pub input_image_count: Option<i64>,
    pub image_delivery: Option<String>,
    pub harness: Option<String>,
    pub adapter_tokens_in: Option<i64>,
    pub adapter_tokens_out: Option<i64>,
    pub est_tokens_in: Option<i64>,
    pub est_image_tokens: Option<i64>,
    pub image_bytes_in: Option<i64>,
    pub image_bytes_out: Option<i64>,
    pub cost_usd: Option<f64>,
    pub cost_source: Option<String>,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub project_dir: Option<String>,
    pub origin_source: Option<String>,
    pub keepalive_frames: Option<i64>,
    pub media_operation: Option<String>,
    pub output_image_count: Option<i64>,
    pub media_bytes_out: Option<i64>,
    pub media_sha_out: Option<String>,
    pub output_audio_seconds: Option<f64>,
    pub input_audio_seconds: Option<f64>,
    pub media_job_id: Option<String>,
    pub output_video_seconds: Option<f64>,
    pub credential_event: Option<String>,
    #[serde(default)]
    pub tools: Vec<Value>,
    #[serde(default = "default_true")]
    pub keep_tool_definitions: bool,
    #[serde(default)]
    pub attempts: Vec<RouteAttemptInput>,
    #[serde(default)]
    pub images: Vec<CapturedImageInput>,
    #[serde(default)]
    pub media_outputs: Vec<MediaOutputInput>,
}

fn default_true() -> bool {
    true
}

impl Default for RequestRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            ts_epoch: 0.0,
            ts_iso: None,
            endpoint: "/v1/messages".to_string(),
            protocol: "anthropic".to_string(),
            requested_model: None,
            provider: None,
            resolved_model: None,
            route_attempt: None,
            route_primary_model: None,
            route_chain: None,
            route_diverted_from: None,
            route_diversion: None,
            stream: false,
            input_text: None,
            output_text: None,
            input_sha256: None,
            output_sha256: None,
            input_chars: None,
            output_chars: None,
            reasoning: None,
            requested_reasoning: None,
            reasoning_adaptation: None,
            reasoning_adaptation_kind: None,
            params: None,
            tokens_in: None,
            tokens_out: None,
            cache_read_tokens: None,
            cache_write_tokens: None,
            cache_write_5m_tokens: None,
            cache_write_1h_tokens: None,
            ttft_ms: None,
            ttft_winner_ms: None,
            reasoning_tokens: None,
            duration_ms: None,
            status: "success".to_string(),
            error_kind: None,
            error_message: None,
            headers: None,
            key_index: None,
            key_label: None,
            thinking_text: None,
            thinking_chars: None,
            tool_calls: None,
            tool_call_count: None,
            optimization: None,
            optimization_tokens_saved: None,
            input_image_count: None,
            image_delivery: None,
            harness: None,
            adapter_tokens_in: None,
            adapter_tokens_out: None,
            est_tokens_in: None,
            est_image_tokens: None,
            image_bytes_in: None,
            image_bytes_out: None,
            cost_usd: None,
            cost_source: None,
            session_id: None,
            agent_id: None,
            parent_session_id: None,
            project_dir: None,
            origin_source: None,
            keepalive_frames: None,
            media_operation: None,
            output_image_count: None,
            media_bytes_out: None,
            media_sha_out: None,
            output_audio_seconds: None,
            input_audio_seconds: None,
            media_job_id: None,
            output_video_seconds: None,
            credential_event: None,
            tools: Vec::new(),
            keep_tool_definitions: true,
            attempts: Vec::new(),
            images: Vec::new(),
            media_outputs: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TableColumnInfo {
    pub name: String,
    pub col_type: String,
    pub notnull: bool,
    pub default_value: Option<String>,
    pub pk: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaInventory {
    pub db_path: String,
    pub journal_mode: String,
    pub auto_vacuum: i64,
    pub page_size: i64,
    pub page_count: i64,
    pub freelist_count: i64,
    pub tables: BTreeMap<String, Vec<TableColumnInfo>>,
    pub indexes: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TotalsBucket {
    pub day: String,
    pub provider: String,
    pub model: String,
    pub requests: i64,
    pub success: i64,
    pub error: i64,
    pub cancelled: i64,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub tool_calls: i64,
    pub served_by_fallback: i64,
    pub diverted: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SummaryStats {
    pub total: i64,
    pub success: i64,
    pub error: i64,
    pub cancelled: i64,
    pub tokens_in: i64,
    pub tokens_out: i64,
    pub cache_read_tokens: i64,
    pub cache_write_tokens: i64,
    pub tool_calls: i64,
    pub served_by_fallback: i64,
    pub diverted: i64,
    pub avg_duration_ms: Option<f64>,
    pub avg_ttft_ms: Option<f64>,
    pub avg_ttft_winner_ms: Option<f64>,
    pub body_dictionaries: i64,
    pub wire_dictionaries: i64,
    pub body_blobs: i64,
    pub chunked_body_blobs: i64,
}

#[derive(Debug, Clone, Default)]
pub struct QueryFilter {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub status: Option<String>,
    pub endpoint: Option<String>,
    pub harness: Option<String>,
    pub key: Option<String>,
    pub local: Option<String>,
    pub session: Option<String>,
    pub folder: Option<String>,
    pub since: Option<f64>,
    pub until: Option<f64>,
    pub limit: usize,
    pub offset: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RouteAttemptDetail {
    pub attempt: i64,
    pub provider: Option<String>,
    pub model_ref: Option<String>,
    pub outcome: String,
    pub error_kind: Option<String>,
    pub error_message: Option<String>,
    pub duration_ms: Option<f64>,
    pub params: Option<Value>,
    pub wire_body: Option<Value>,
    pub wire_body_text: Option<String>,
    pub reasoning_emitted: Option<bool>,
    pub key_index: Option<i64>,
    pub key_label: Option<String>,
    pub ladder_tries: Option<i64>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub cost_usd: Option<f64>,
    pub cost_source: Option<String>,
    pub ts_epoch: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub first_reasoning_ms: Option<f64>,
    pub proxy_label: Option<String>,
    pub gen_first_ms: Option<f64>,
    pub gen_last_ms: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestRow {
    pub id: String,
    pub ts_epoch: f64,
    pub ts_iso: String,
    pub endpoint: String,
    pub protocol: String,
    pub requested_model: Option<String>,
    pub provider: Option<String>,
    pub resolved_model: Option<String>,
    pub route_attempt: Option<i64>,
    pub route_primary_model: Option<String>,
    pub route_chain: Option<String>,
    pub route_diverted_from: Option<String>,
    pub route_diversion: Option<String>,
    pub stream: bool,
    pub input_text: Option<String>,
    pub output_text: Option<String>,
    pub thinking_text: Option<String>,
    pub tool_calls: Option<Value>,
    pub input_sha256: Option<String>,
    pub output_sha256: Option<String>,
    pub input_chars: Option<i64>,
    pub output_chars: Option<i64>,
    pub thinking_chars: Option<i64>,
    pub tool_call_count: Option<i64>,
    pub reasoning: Option<String>,
    pub requested_reasoning: Option<String>,
    pub reasoning_adaptation: Option<String>,
    pub reasoning_adaptation_kind: Option<String>,
    pub params: Option<Value>,
    pub headers: Option<Value>,
    pub tokens_in: Option<i64>,
    pub tokens_out: Option<i64>,
    pub cache_read_tokens: Option<i64>,
    pub cache_write_tokens: Option<i64>,
    pub cache_write_5m_tokens: Option<i64>,
    pub cache_write_1h_tokens: Option<i64>,
    pub ttft_ms: Option<f64>,
    pub ttft_winner_ms: Option<f64>,
    pub duration_ms: Option<f64>,
    pub reasoning_tokens: Option<i64>,
    pub status: String,
    pub error_kind: Option<String>,
    pub error_message: Option<String>,
    pub key_index: Option<i64>,
    pub key_label: Option<String>,
    pub optimization: Option<String>,
    pub optimization_tokens_saved: Option<i64>,
    pub is_local: i64,
    pub harness: Option<String>,
    pub input_image_count: Option<i64>,
    pub image_delivery: Option<String>,
    pub cost_usd: Option<f64>,
    pub cost_source: Option<String>,
    pub tool_catalogue_sha: Option<String>,
    pub session_id: Option<String>,
    pub agent_id: Option<String>,
    pub parent_session_id: Option<String>,
    pub project_dir: Option<String>,
    pub origin_source: Option<String>,
    pub media_operation: Option<String>,
    pub output_image_count: Option<i64>,
    pub input_audio_seconds: Option<f64>,
    pub output_audio_seconds: Option<f64>,
    pub output_video_seconds: Option<f64>,
    pub media_job_id: Option<String>,
    pub cancel_reason: Option<String>,
    pub success_reason: Option<String>,
    pub attempts: Vec<RouteAttemptDetail>,
}

type ToolMember = ([u8; 32], String, String);
type ToolCatalogueEntry = ([u8; 32], Vec<ToolMember>);
type ToolHashMap = HashMap<String, ToolCatalogueEntry>;
type SkipRowEntry = (String, i64, Option<f64>, Option<i64>, Option<String>);
type PendingBlobMap<'a> = HashMap<String, (Vec<u8>, Option<(i64, &'a [u8])>)>;

enum WriterCmd {
    Record(Box<RequestRecord>),
    Flush(SyncSender<Result<()>>),
    Shutdown,
}

pub struct RequestLogStore {
    db_path: PathBuf,
    search_db_path: PathBuf,
    read_only: bool,
    compress_bodies: bool,
    compression_level: i32,
    text_max_chars: usize,
    body_dicts: Arc<Mutex<HashMap<i64, Vec<u8>>>>,
    wire_dicts: Arc<Mutex<HashMap<i64, Vec<u8>>>>,
    writer_tx: Mutex<Option<SyncSender<WriterCmd>>>,
    writer_handle: Mutex<Option<JoinHandle<()>>>,
}

impl RequestLogStore {
    /// Open or create `requests.db` in read-write mode (migrating schema if needed) without starting a background thread.
    pub fn open(db_path: &Path) -> Result<Self> {
        Self::open_with_options(db_path, true, false)
    }

    /// Open `requests.db` with explicit compression and optional dedicated writer thread.
    pub fn open_with_options(
        db_path: &Path,
        compress_bodies: bool,
        start_writer: bool,
    ) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
        let conn = Connection::open(db_path)
            .with_context(|| format!("open requests db {}", db_path.display()))?;
        configure_rw_connection(&conn, db_path)?;
        init_log_schema(&conn)?;
        drop(conn);

        let search_db_path = search_index_path(db_path);
        let store = Self {
            db_path: db_path.to_path_buf(),
            search_db_path,
            read_only: false,
            compress_bodies,
            compression_level: BODY_COMPRESSION_LEVEL,
            text_max_chars: MAX_TEXT_CHARS,
            body_dicts: Arc::new(Mutex::new(HashMap::new())),
            wire_dicts: Arc::new(Mutex::new(HashMap::new())),
            writer_tx: Mutex::new(None),
            writer_handle: Mutex::new(None),
        };

        if start_writer {
            store.start_writer_thread()?;
        }
        Ok(store)
    }

    /// Open an existing `requests.db` read-only (never creates or alters files/WAL).
    pub fn open_read_only(db_path: &Path) -> Result<Self> {
        Self::open_read_only_with_search(db_path, None)
    }

    /// Open an existing `requests.db` read-only with an explicit optional `requests-search.db` path.
    pub fn open_read_only_with_search(db_path: &Path, search_db: Option<&Path>) -> Result<Self> {
        if !db_path.is_file() {
            bail!("database file does not exist: {}", db_path.display());
        }
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(db_path, flags)
            .with_context(|| format!("open read-only {}", db_path.display()))?;
        configure_ro_connection(&conn, db_path)?;
        drop(conn);

        let search_db_path = search_db
            .map(Path::to_path_buf)
            .unwrap_or_else(|| search_index_path(db_path));

        Ok(Self {
            db_path: db_path.to_path_buf(),
            search_db_path,
            read_only: true,
            compress_bodies: true,
            compression_level: BODY_COMPRESSION_LEVEL,
            text_max_chars: MAX_TEXT_CHARS,
            body_dicts: Arc::new(Mutex::new(HashMap::new())),
            wire_dicts: Arc::new(Mutex::new(HashMap::new())),
            writer_tx: Mutex::new(None),
            writer_handle: Mutex::new(None),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    pub fn search_db_path(&self) -> &Path {
        &self.search_db_path
    }

    fn start_writer_thread(&self) -> Result<()> {
        let (tx, rx): (SyncSender<WriterCmd>, Receiver<WriterCmd>) = mpsc::sync_channel(10_000);
        let db_path = self.db_path.clone();
        let search_path = self.search_db_path.clone();
        let compress_bodies = self.compress_bodies;
        let compression_level = self.compression_level;
        let text_max_chars = self.text_max_chars;

        let handle = thread::Builder::new()
            .name("mcc-sqlite-writer".to_string())
            .spawn(move || {
                let Ok(store) =
                    RequestLogStore::open_with_options(&db_path, compress_bodies, false)
                else {
                    return;
                };
                let mut store = store;
                store.search_db_path = search_path;
                store.compression_level = compression_level;
                store.text_max_chars = text_max_chars;

                let Ok(mut conn) = store.open_conn() else {
                    return;
                };
                let mut dicts = load_active_dicts(&conn).unwrap_or((None, None, None));
                let mut inserts_since_refresh = 0usize;

                let mut flush_pending = |pending: &mut Vec<RequestRecord>,
                                         dicts: &mut ActiveDictTuple,
                                         inserts: &mut usize|
                 -> Result<()> {
                    if pending.is_empty() {
                        return Ok(());
                    }
                    let count = store.insert_batch_with_conn(&mut conn, dicts, pending)?;
                    pending.clear();
                    *inserts += count;
                    if *inserts >= DICT_REFRESH_CHECK_INSERTS {
                        *inserts = 0;
                        if store.compress_bodies {
                            if store
                                .maybe_refresh_dictionaries_with_conn(&conn)
                                .is_ok_and(|trained| !trained.is_empty())
                            {
                                *dicts = load_active_dicts(&conn).unwrap_or_else(|_| dicts.clone());
                            }
                            let _ = store
                                .convert_prompt_blobs_to_chunks_with_conn(&conn, CHUNKS_STEP_BLOBS);
                        }
                    }
                    Ok(())
                };

                let mut pending: Vec<RequestRecord> = Vec::new();
                while let Ok(cmd) = rx.recv() {
                    match cmd {
                        WriterCmd::Record(rec) => {
                            pending.push(*rec);
                            while let Ok(next) = rx.try_recv() {
                                match next {
                                    WriterCmd::Record(r) => {
                                        pending.push(*r);
                                        if pending.len() >= 50 {
                                            break;
                                        }
                                    }
                                    WriterCmd::Flush(ack) => {
                                        let res = flush_pending(
                                            &mut pending,
                                            &mut dicts,
                                            &mut inserts_since_refresh,
                                        );
                                        let _ = ack.send(res);
                                    }
                                    WriterCmd::Shutdown => {
                                        let _ = flush_pending(
                                            &mut pending,
                                            &mut dicts,
                                            &mut inserts_since_refresh,
                                        );
                                        return;
                                    }
                                }
                            }
                            let _ =
                                flush_pending(&mut pending, &mut dicts, &mut inserts_since_refresh);
                        }
                        WriterCmd::Flush(ack) => {
                            let res =
                                flush_pending(&mut pending, &mut dicts, &mut inserts_since_refresh);
                            let _ = ack.send(res);
                        }
                        WriterCmd::Shutdown => {
                            let _ =
                                flush_pending(&mut pending, &mut dicts, &mut inserts_since_refresh);
                            return;
                        }
                    }
                }
            })
            .context("spawn writer thread")?;

        *self.writer_tx.lock().expect("writer_tx lock") = Some(tx);
        *self.writer_handle.lock().expect("writer_handle lock") = Some(handle);
        Ok(())
    }

    pub fn enqueue(&self, record: RequestRecord) -> Result<()> {
        let guard = self.writer_tx.lock().expect("writer_tx lock");
        let Some(tx) = guard.as_ref() else {
            return self.insert_batch(&[record]).map(|_| ());
        };
        tx.send(WriterCmd::Record(Box::new(record)))
            .context("send record to writer thread")
    }

    pub fn flush(&self) -> Result<()> {
        let guard = self.writer_tx.lock().expect("writer_tx lock");
        let Some(tx) = guard.as_ref() else {
            return Ok(());
        };
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        tx.send(WriterCmd::Flush(ack_tx))
            .context("send flush to writer thread")?;
        ack_rx.recv().context("wait for writer flush")?
    }

    pub fn close(&self) {
        if let Some(tx) = self.writer_tx.lock().expect("writer_tx lock").take() {
            let _ = tx.send(WriterCmd::Shutdown);
        }
        if let Some(handle) = self
            .writer_handle
            .lock()
            .expect("writer_handle lock")
            .take()
        {
            let _ = handle.join();
        }
    }

    fn open_conn(&self) -> Result<Connection> {
        if self.read_only {
            let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
            let conn = Connection::open_with_flags(&self.db_path, flags)
                .with_context(|| format!("open read-only {}", self.db_path.display()))?;
            configure_ro_connection(&conn, &self.db_path)?;
            Ok(conn)
        } else {
            let conn = Connection::open(&self.db_path)
                .with_context(|| format!("open {}", self.db_path.display()))?;
            configure_rw_connection(&conn, &self.db_path)?;
            Ok(conn)
        }
    }

    /// Inspect schema inventory, PRAGMAs, tables, columns, and indexes.
    pub fn schema_inventory(&self) -> Result<SchemaInventory> {
        let conn = self.open_conn()?;
        let journal_mode: String = conn
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap_or_else(|_| "unknown".to_string());
        let auto_vacuum: i64 = conn
            .query_row("PRAGMA auto_vacuum", [], |r| r.get(0))
            .unwrap_or(0);
        let page_size: i64 = conn
            .query_row("PRAGMA page_size", [], |r| r.get(0))
            .unwrap_or(0);
        let page_count: i64 = conn
            .query_row("PRAGMA page_count", [], |r| r.get(0))
            .unwrap_or(0);
        let freelist_count: i64 = conn
            .query_row("PRAGMA freelist_count", [], |r| r.get(0))
            .unwrap_or(0);

        let mut table_names = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            for r in rows {
                table_names.push(r?);
            }
        }

        let mut tables = BTreeMap::new();
        for table in table_names {
            let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
            let rows = stmt.query_map([], |r| {
                Ok(TableColumnInfo {
                    name: r.get(1)?,
                    col_type: r.get(2)?,
                    notnull: r.get::<_, i64>(3)? != 0,
                    default_value: r.get(4)?,
                    pk: r.get(5)?,
                })
            })?;
            let mut cols = Vec::new();
            for col in rows {
                cols.push(col?);
            }
            tables.insert(table, cols);
        }

        let mut indexes = Vec::new();
        {
            let mut stmt = conn.prepare(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )?;
            let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
            for r in rows {
                indexes.push(r?);
            }
        }

        Ok(SchemaInventory {
            db_path: self.db_path.to_string_lossy().into_owned(),
            journal_mode,
            auto_vacuum,
            page_size,
            page_count,
            freelist_count,
            tables,
            indexes,
        })
    }

    /// Insert a batch of requests + attempts + bodies + images + media + tools + totals + rollups.
    pub fn insert_batch(&self, batch: &[RequestRecord]) -> Result<usize> {
        if self.read_only {
            bail!("cannot insert into read-only RequestLogStore");
        }
        if batch.is_empty() {
            return Ok(0);
        }

        let mut conn = self.open_conn()?;
        let dicts = load_active_dicts(&conn)?;
        self.insert_batch_with_conn(&mut conn, &dicts, batch)
    }

    fn insert_batch_with_conn(
        &self,
        conn: &mut Connection,
        dicts: &ActiveDictTuple,
        batch: &[RequestRecord],
    ) -> Result<usize> {
        if self.read_only {
            bail!("cannot insert into read-only RequestLogStore");
        }
        if batch.is_empty() {
            return Ok(0);
        }

        let (prompt_dict, rest_dict, wire_dict) = dicts;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;

        let existing_ids = existing_request_ids(&tx, batch)?;
        let fresh: Vec<&RequestRecord> = batch
            .iter()
            .filter(|r| !existing_ids.contains(&r.id))
            .collect();

        // Fingerprint tool catalogues
        let mut tool_hashes: ToolHashMap = HashMap::new();
        for record in batch {
            if record.tools.is_empty() {
                continue;
            }
            let mut members = Vec::new();
            let mut concat = Vec::new();
            for tool in &record.tools {
                if let Some(def) = canonical_tool_definition(tool) {
                    let sha = sha256_bytes(def.as_bytes());
                    let name = tool
                        .get("name")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    concat.extend_from_slice(&sha);
                    members.push((sha, name, def));
                }
            }
            if !members.is_empty() {
                let cat_sha = sha256_bytes(&concat);
                tool_hashes.insert(record.id.clone(), (cat_sha, members));
            }
        }

        // Insert requests rows (with stored-once request_values when compress_bodies=true)
        insert_requests_rows(
            &tx,
            batch,
            &tool_hashes,
            self.compress_bodies,
            self.text_max_chars,
        )?;

        if self.compress_bodies {
            store_bodies(
                &tx,
                batch,
                self.text_max_chars,
                self.compression_level,
                prompt_dict.as_ref().map(|(id, b)| (*id, b.as_slice())),
                rest_dict.as_ref().map(|(id, b)| (*id, b.as_slice())),
            )?;
        }

        store_images(&tx, batch)?;
        store_media(&tx, batch)?;
        store_attempts(
            &tx,
            batch,
            &existing_ids,
            self.compress_bodies,
            self.compression_level,
            wire_dict.as_ref().map(|(id, b)| (*id, b.as_slice())),
        )?;
        store_tool_catalogues(&tx, batch, &fresh, &tool_hashes)?;
        accumulate_totals(&tx, &fresh)?;
        accumulate_rollup(&tx, &fresh)?;

        tx.commit()?;
        Ok(batch.len())
    }

    pub fn insert_media_job(&self, job: &MediaJobInput) -> Result<()> {
        if self.read_only {
            bail!("cannot insert media job into read-only store");
        }
        let conn = self.open_conn()?;
        conn.execute(
            "INSERT INTO media_jobs (\
             job_id, request_id, provider, model, upstream_id, created_at, requested_model,\
             key_index, key_fingerprint, key_label, proxy_label, status, status_raw, progress,\
             seconds, size, prompt, error, usage_json, updated_at, completed_at,\
             job_dialect, poll_url, content_url, operation) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25)",
            rusqlite::params![
                job.job_id,
                job.request_id,
                job.provider,
                job.model,
                job.upstream_id,
                job.created_at,
                job.requested_model,
                job.key_index,
                job.key_fingerprint,
                job.key_label,
                job.proxy_label,
                job.status,
                job.status_raw,
                job.progress,
                job.seconds,
                job.size,
                job.prompt,
                job.error,
                job.usage_json,
                job.updated_at,
                job.completed_at,
                job.job_dialect,
                job.poll_url,
                job.content_url,
                job.operation.as_deref().or(Some("video_create")),
            ],
        )?;
        Ok(())
    }

    pub fn open_server_session(
        &self,
        pid: u32,
        host: Option<&str>,
        port: Option<u16>,
        listening: Option<bool>,
        version: Option<&str>,
    ) -> Result<i64> {
        if self.read_only {
            bail!("cannot open server session in read-only store");
        }
        let conn = self.open_conn()?;
        let now = now_epoch_f64();
        conn.execute(
            "INSERT INTO server_sessions (started_at, last_seen_at, pid, host, port, listening, version) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                now,
                now,
                i64::from(pid),
                host,
                port.map(i64::from),
                listening.map(i64::from),
                version,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Train a Zstd dictionary from stored bodies or wire snapshots and save it in `requests.db`.
    pub fn train_dictionary(&self, kind: DictKind, max_samples: usize) -> Result<Option<i64>> {
        if self.read_only {
            bail!("cannot train dictionary in read-only store");
        }
        let conn = self.open_conn()?;
        let samples_owned = self.collect_dict_samples(&conn, kind, max_samples, None)?;
        if samples_owned.is_empty() {
            return Ok(None);
        }
        let sample_refs: Vec<&[u8]> = samples_owned.iter().map(Vec::as_slice).collect();
        let dict_size = if kind == DictKind::Wire {
            WIRE_DICT_SIZE
        } else {
            BODY_DICT_SIZE
        };
        let content = train_dictionary(&sample_refs, dict_size)?;
        let id = self.insert_trained_dict(&conn, kind, content)?;
        Ok(Some(id))
    }

    /// Check all dictionary kinds against Python's sample-count & age thresholds and train if due.
    pub fn maybe_refresh_dictionaries(&self) -> Result<Vec<(DictKind, i64)>> {
        if self.read_only || !self.compress_bodies {
            return Ok(Vec::new());
        }
        let conn = self.open_conn()?;
        self.maybe_refresh_dictionaries_with_conn(&conn)
    }

    fn maybe_refresh_dictionaries_with_conn(
        &self,
        conn: &Connection,
    ) -> Result<Vec<(DictKind, i64)>> {
        if self.read_only || !self.compress_bodies {
            return Ok(Vec::new());
        }
        let now = now_epoch_f64();
        let since = now - DICT_REFRESH_AGE_SECONDS;
        let mut trained = Vec::new();
        for kind in [DictKind::Prompt, DictKind::Rest, DictKind::Wire] {
            let active_created = active_dict_created_at(conn, kind);
            let min_samples = match active_created {
                None => BODY_DICT_MIN_SAMPLES,
                Some(ts) if ts < since => DICT_REFRESH_MIN_SAMPLES,
                Some(_) => continue,
            };
            let samples_owned =
                self.collect_dict_samples(conn, kind, BODY_DICT_TRAINING_SAMPLES, Some(since))?;
            if samples_owned.len() < min_samples {
                continue;
            }
            let sample_refs: Vec<&[u8]> = samples_owned.iter().map(Vec::as_slice).collect();
            let dict_size = if kind == DictKind::Wire {
                WIRE_DICT_SIZE
            } else {
                BODY_DICT_SIZE
            };
            if let Ok(content) = train_dictionary(&sample_refs, dict_size) {
                let id = self.insert_trained_dict(conn, kind, content)?;
                trained.push((kind, id));
            }
        }
        Ok(trained)
    }

    /// Convert prompt blobs already indexed in `requests-search.db` into `CHUNKED_DICT_ID` envelopes
    /// when the chunk envelope is smaller than the stored Zstd payload.
    pub fn convert_prompt_blobs_to_chunks(&self, max_blobs: usize) -> Result<usize> {
        if self.read_only || !self.compress_bodies {
            return Ok(0);
        }
        let conn = self.open_conn()?;
        self.convert_prompt_blobs_to_chunks_with_conn(&conn, max_blobs)
    }

    fn convert_prompt_blobs_to_chunks_with_conn(
        &self,
        conn: &Connection,
        max_blobs: usize,
    ) -> Result<usize> {
        if self.read_only || !self.compress_bodies || !self.search_db_path.is_file() {
            return Ok(0);
        }
        let Ok(search) = RequestSearchStore::open_read_only(&self.search_db_path) else {
            return Ok(0);
        };
        let limit = max_blobs.max(1) as i64;
        let mut stmt = conn.prepare(
            "SELECT DISTINCT b.sha, b.dict_id, b.payload FROM request_bodies rb \
             JOIN body_blobs b ON b.sha = rb.input_sha \
             WHERE rb.input_sha IS NOT NULL AND (b.dict_id IS NULL OR b.dict_id != ?1) \
             LIMIT ?2",
        )?;
        let mut rows = stmt.query(rusqlite::params![CHUNKED_DICT_ID, limit])?;
        let mut candidates: Vec<(String, Option<i64>, Vec<u8>)> = Vec::new();
        while let Some(row) = rows.next()? {
            candidates.push((row.get(0)?, row.get(1)?, row.get(2)?));
        }
        drop(rows);
        drop(stmt);

        let mut converted = 0usize;
        for (sha_hex, dict_id, payload) in candidates {
            let Some(sha_bytes) = decode_sha256_hex(&sha_hex) else {
                continue;
            };
            let Ok(Some(chunk_ids)) = search.unit_chunk_ids(&sha_bytes, 0) else {
                continue;
            };
            if chunk_ids.is_empty() {
                continue;
            }
            let Ok(raw) = self.decompress_body_payload(conn, &payload, dict_id) else {
                continue;
            };
            let fields = unpack_bodies(&raw);
            let Some(prompt_text) = fields.input_text else {
                continue;
            };
            let ids_u64: Vec<u64> = chunk_ids.iter().map(|&id| u64::from(id)).collect();
            let envelope = encode_chunk_envelope(&ids_u64, prompt_text.as_bytes());
            if envelope.len() >= payload.len() {
                continue;
            }
            // Verify chunks reassemble identically to `prompt_text` and match `sha_bytes`.
            let Ok(chunks) = search.read_chunks(&ids_u64) else {
                continue;
            };
            let reassembled = chunks.concat();
            if reassembled != prompt_text.as_bytes() {
                continue;
            }
            let Some(repacked) = pack_input_blob(Some(&prompt_text)) else {
                continue;
            };
            if sha256_bytes(&repacked) != sha_bytes {
                continue;
            }
            let written = conn.execute(
                "UPDATE body_blobs SET dict_id = ?1, payload = ?2 \
                 WHERE sha = ?3 AND dict_id IS ?4",
                rusqlite::params![CHUNKED_DICT_ID, envelope, sha_hex, dict_id],
            )?;
            if written == 1 {
                converted += 1;
            }
        }
        Ok(converted)
    }

    fn collect_dict_samples(
        &self,
        conn: &Connection,
        kind: DictKind,
        max_samples: usize,
        since: Option<f64>,
    ) -> Result<Vec<Vec<u8>>> {
        let limit = max_samples.max(1) as i64;
        match kind {
            DictKind::Wire => {
                let mut out = Vec::new();
                if let Some(since_ts) = since {
                    let mut stmt = conn.prepare(
                        "SELECT wire_body FROM request_attempts \
                         WHERE wire_body IS NOT NULL AND ts_epoch >= ?1 \
                         ORDER BY rowid DESC LIMIT ?2",
                    )?;
                    let mut rows = stmt.query(rusqlite::params![since_ts, limit])?;
                    while let Some(row) = rows.next()? {
                        let val = row.get_ref(0)?;
                        if let Some(text) = self.decode_wire_value(conn, val)? {
                            out.push(text.into_bytes());
                        }
                    }
                } else {
                    let mut stmt = conn.prepare(
                        "SELECT wire_body FROM request_attempts WHERE wire_body IS NOT NULL ORDER BY rowid DESC LIMIT ?1",
                    )?;
                    let mut rows = stmt.query([limit])?;
                    while let Some(row) = rows.next()? {
                        let val = row.get_ref(0)?;
                        if let Some(text) = self.decode_wire_value(conn, val)? {
                            out.push(text.into_bytes());
                        }
                    }
                }
                Ok(out)
            }
            DictKind::Prompt | DictKind::Rest => {
                let col = if kind == DictKind::Prompt {
                    "rb.input_sha"
                } else {
                    "rb.sha"
                };
                let mut out = Vec::new();
                if let Some(since_ts) = since {
                    let sql = format!(
                        "SELECT DISTINCT b.dict_id, b.payload FROM requests r \
                         JOIN request_bodies rb ON rb.request_id = r.id \
                         JOIN body_blobs b ON b.sha = {col} \
                         WHERE r.ts_epoch >= ?1 AND {col} IS NOT NULL LIMIT ?2"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mut rows = stmt.query(rusqlite::params![since_ts, limit])?;
                    while let Some(row) = rows.next()? {
                        self.push_body_sample(conn, row.get(0)?, row.get(1)?, &mut out);
                    }
                } else {
                    let sql = format!(
                        "SELECT DISTINCT b.dict_id, b.payload FROM request_bodies rb \
                         JOIN body_blobs b ON b.sha = {col} \
                         WHERE {col} IS NOT NULL LIMIT ?1"
                    );
                    let mut stmt = conn.prepare(&sql)?;
                    let mut rows = stmt.query([limit])?;
                    while let Some(row) = rows.next()? {
                        self.push_body_sample(conn, row.get(0)?, row.get(1)?, &mut out);
                    }
                }
                Ok(out)
            }
        }
    }

    fn push_body_sample(
        &self,
        conn: &Connection,
        dict_id: Option<i64>,
        payload: Vec<u8>,
        out: &mut Vec<Vec<u8>>,
    ) {
        if dict_id == Some(CHUNKED_DICT_ID) {
            if let Ok(text) = self.decode_chunked_prompt_bytes(&payload)
                && let Some(packed) = pack_input_blob(Some(&String::from_utf8_lossy(&text)))
            {
                out.push(packed);
            }
        } else if let Ok(raw) = self.decompress_body_payload(conn, &payload, dict_id) {
            out.push(raw);
        }
    }

    fn insert_trained_dict(
        &self,
        conn: &Connection,
        kind: DictKind,
        content: Vec<u8>,
    ) -> Result<i64> {
        let now = now_epoch_f64();
        match kind {
            DictKind::Wire => {
                conn.execute(
                    "INSERT INTO wire_dictionaries (created_at, content) VALUES (?1, ?2)",
                    rusqlite::params![now, content],
                )?;
                let id = conn.last_insert_rowid();
                self.wire_dicts
                    .lock()
                    .expect("wire_dicts lock")
                    .insert(id, content);
                Ok(id)
            }
            DictKind::Prompt | DictKind::Rest => {
                conn.execute(
                    "INSERT INTO body_dictionaries (created_at, content, kind) VALUES (?1, ?2, ?3)",
                    rusqlite::params![now, content, kind.as_str()],
                )?;
                let id = conn.last_insert_rowid();
                self.body_dicts
                    .lock()
                    .expect("body_dicts lock")
                    .insert(id, content);
                Ok(id)
            }
        }
    }

    pub fn totals_rows(&self) -> Result<Vec<TotalsBucket>> {
        let conn = self.open_conn()?;
        let mut stmt = conn.prepare(
            "SELECT day, provider, model, requests, success, error, cancelled, \
             tokens_in, tokens_out, cache_read_tokens, cache_write_tokens, \
             tool_calls, served_by_fallback, diverted \
             FROM request_totals ORDER BY day DESC, requests DESC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(TotalsBucket {
                day: r.get(0)?,
                provider: r.get(1)?,
                model: r.get(2)?,
                requests: r.get(3)?,
                success: r.get(4)?,
                error: r.get(5)?,
                cancelled: r.get(6)?,
                tokens_in: r.get(7)?,
                tokens_out: r.get(8)?,
                cache_read_tokens: r.get(9)?,
                cache_write_tokens: r.get(10)?,
                tool_calls: r.get(11)?,
                served_by_fallback: r.get(12)?,
                diverted: r.get(13)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn summary_stats(&self, since: Option<f64>, until: Option<f64>) -> Result<SummaryStats> {
        let conn = self.open_conn()?;
        let mut clauses = Vec::new();
        let mut args: Vec<rusqlite::types::Value> = Vec::new();
        if let Some(s) = since {
            clauses.push("ts_epoch >= ?");
            args.push(rusqlite::types::Value::Real(s));
        }
        if let Some(u) = until {
            clauses.push("ts_epoch <= ?");
            args.push(rusqlite::types::Value::Real(u));
        }
        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!(" WHERE {}", clauses.join(" AND "))
        };
        let sql = format!(
            "SELECT COUNT(*), \
             COALESCE(SUM(CASE WHEN status='success' THEN 1 ELSE 0 END), 0), \
             COALESCE(SUM(CASE WHEN status='error' THEN 1 ELSE 0 END), 0), \
             COALESCE(SUM(CASE WHEN status='cancelled' THEN 1 ELSE 0 END), 0), \
             COALESCE(SUM(tokens_in), 0), \
             COALESCE(SUM(tokens_out), 0), \
             COALESCE(SUM(cache_read_tokens), 0), \
             COALESCE(SUM(cache_write_tokens), 0), \
             COALESCE(SUM(tool_call_count), 0), \
             COALESCE(SUM(CASE WHEN route_attempt > 0 THEN 1 ELSE 0 END), 0), \
             COALESCE(SUM(CASE WHEN route_diverted_from IS NOT NULL THEN 1 ELSE 0 END), 0), \
             AVG(duration_ms), AVG(ttft_ms), AVG(ttft_winner_ms) \
             FROM requests{where_sql}"
        );
        let mut stats = conn.query_row(&sql, params_from_iter(args.iter()), |r| {
            Ok(SummaryStats {
                total: r.get(0)?,
                success: r.get(1)?,
                error: r.get(2)?,
                cancelled: r.get(3)?,
                tokens_in: r.get(4)?,
                tokens_out: r.get(5)?,
                cache_read_tokens: r.get(6)?,
                cache_write_tokens: r.get(7)?,
                tool_calls: r.get(8)?,
                served_by_fallback: r.get(9)?,
                diverted: r.get(10)?,
                avg_duration_ms: r.get(11)?,
                avg_ttft_ms: r.get(12)?,
                avg_ttft_winner_ms: r.get(13)?,
                body_dictionaries: 0,
                wire_dictionaries: 0,
                body_blobs: 0,
                chunked_body_blobs: 0,
            })
        })?;
        stats.body_dictionaries = conn
            .query_row("SELECT COUNT(*) FROM body_dictionaries", [], |r| r.get(0))
            .unwrap_or(0);
        stats.wire_dictionaries = conn
            .query_row("SELECT COUNT(*) FROM wire_dictionaries", [], |r| r.get(0))
            .unwrap_or(0);
        stats.body_blobs = conn
            .query_row("SELECT COUNT(*) FROM body_blobs", [], |r| r.get(0))
            .unwrap_or(0);
        stats.chunked_body_blobs = conn
            .query_row(
                "SELECT COUNT(*) FROM body_blobs WHERE dict_id = ?1",
                [CHUNKED_DICT_ID],
                |r| r.get(0),
            )
            .unwrap_or(0);
        Ok(stats)
    }

    /// Query requests with full body, stored-once metadata, and attempt decompression.
    pub fn list_requests(&self, filter: &QueryFilter) -> Result<Vec<RequestRow>> {
        let conn = self.open_conn()?;
        let (where_sql, mut args) = build_where_clause(filter);
        let limit = if filter.limit == 0 {
            50usize
        } else {
            filter.limit.min(500)
        };
        args.push(rusqlite::types::Value::Integer(limit as i64));
        args.push(rusqlite::types::Value::Integer(filter.offset as i64));

        let sql =
            format!("SELECT * FROM requests{where_sql} ORDER BY ts_epoch DESC LIMIT ? OFFSET ?");
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(args.iter()))?;
        let mut ids = Vec::new();
        let mut raw_rows = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get("id")?;
            ids.push(id);
            raw_rows.push(extract_raw_row(row)?);
        }
        drop(rows);
        drop(stmt);

        self.hydrate_rows(&conn, &ids, raw_rows)
    }

    /// Fetch a single request detail by ID, decompressing body & wire snapshots.
    pub fn get_request(&self, request_id: &str) -> Result<Option<RequestRow>> {
        let conn = self.open_conn()?;
        let mut stmt = conn.prepare("SELECT * FROM requests WHERE id = ?1")?;
        let mut rows = stmt.query([request_id])?;
        let Some(row) = rows.next()? else {
            return Ok(None);
        };
        let raw = extract_raw_row(row)?;
        drop(rows);
        drop(stmt);

        let mut hydrated = self.hydrate_rows(&conn, &[request_id.to_string()], vec![raw])?;
        Ok(hydrated.pop())
    }

    /// Search via `requests-search.db` FTS5 trigram index and return matching `RequestRow`s.
    pub fn search_requests(&self, query: &str, limit: usize) -> Result<Vec<RequestRow>> {
        if !self.search_db_path.is_file() {
            bail!(
                "requests-search.db does not exist at {}",
                self.search_db_path.display()
            );
        }
        let search = RequestSearchStore::open_read_only(&self.search_db_path)?;
        let res = search.search(query, 0)?;
        if res.hits.is_empty() {
            return Ok(Vec::new());
        }
        let hit_shas: Vec<String> = res.hits.iter().map(|h| h.sha.clone()).collect();
        let conn = self.open_conn()?;
        let mut req_ids: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for part in hit_shas.chunks(250) {
            let placeholders = vec!["?"; part.len()].join(", ");
            let sql = format!(
                "SELECT DISTINCT r.id, r.ts_epoch FROM request_bodies rb \
                 JOIN requests r ON r.id = rb.request_id \
                 WHERE rb.sha IN ({placeholders}) OR rb.input_sha IN ({placeholders}) \
                 ORDER BY r.ts_epoch DESC"
            );
            let mut params: Vec<rusqlite::types::Value> = Vec::with_capacity(part.len() * 2);
            for sha in part {
                params.push(rusqlite::types::Value::Text(sha.clone()));
            }
            for sha in part {
                params.push(rusqlite::types::Value::Text(sha.clone()));
            }
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(params.iter()))?;
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                if seen.insert(id.clone()) {
                    req_ids.push(id);
                }
            }
        }
        if limit > 0 && req_ids.len() > limit {
            req_ids.truncate(limit);
        }
        if req_ids.is_empty() {
            return Ok(Vec::new());
        }
        let placeholders = vec!["?"; req_ids.len()].join(", ");
        let sql =
            format!("SELECT * FROM requests WHERE id IN ({placeholders}) ORDER BY ts_epoch DESC");
        let mut stmt = conn.prepare(&sql)?;
        let mut rows = stmt.query(params_from_iter(req_ids.iter()))?;
        let mut raw_rows = Vec::new();
        let mut ordered_ids = Vec::new();
        while let Some(row) = rows.next()? {
            let id: String = row.get("id")?;
            ordered_ids.push(id);
            raw_rows.push(extract_raw_row(row)?);
        }
        drop(rows);
        drop(stmt);
        self.hydrate_rows(&conn, &ordered_ids, raw_rows)
    }

    /// Delete requests older than `cutoff_ts_epoch` and sweep orphaned blobs/links/metadata.
    /// Leaves `request_totals`, `server_sessions`, and `request_stats_*` untouched.
    pub fn prune_older_than(&self, cutoff_ts_epoch: f64) -> Result<usize> {
        if self.read_only {
            bail!("cannot prune read-only store");
        }
        let mut conn = self.open_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let removed_ids: Vec<String> = {
            let mut stmt = tx.prepare("SELECT id FROM requests WHERE ts_epoch < ?1")?;
            let rows = stmt.query_map([cutoff_ts_epoch], |r| r.get::<_, String>(0))?;
            let mut ids = Vec::new();
            for r in rows {
                ids.push(r?);
            }
            ids
        };
        if removed_ids.is_empty() {
            tx.commit()?;
            return Ok(0);
        }
        tx.execute(
            "DELETE FROM requests WHERE ts_epoch < ?1",
            [cutoff_ts_epoch],
        )?;
        sweep_orphans(&tx, &removed_ids)?;
        tx.commit()?;
        let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
        Ok(removed_ids.len())
    }

    /// Keep at most `max_rows` newest requests and sweep orphaned rows.
    pub fn prune_keep_newest(&self, max_rows: usize) -> Result<usize> {
        if self.read_only {
            bail!("cannot prune read-only store");
        }
        let mut conn = self.open_conn()?;
        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let removed_ids: Vec<String> = {
            let mut stmt = tx.prepare(
                "SELECT id FROM requests WHERE id IN (SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET ?1)",
            )?;
            let rows = stmt.query_map([max_rows as i64], |r| r.get::<_, String>(0))?;
            let mut ids = Vec::new();
            for r in rows {
                ids.push(r?);
            }
            ids
        };
        if removed_ids.is_empty() {
            tx.commit()?;
            return Ok(0);
        }
        tx.execute(
            "DELETE FROM requests WHERE id IN (SELECT id FROM requests ORDER BY ts_epoch DESC LIMIT -1 OFFSET ?1)",
            [max_rows as i64],
        )?;
        sweep_orphans(&tx, &removed_ids)?;
        tx.commit()?;
        let _ = conn.execute_batch("PRAGMA incremental_vacuum;");
        Ok(removed_ids.len())
    }

    fn hydrate_rows(
        &self,
        conn: &Connection,
        ids: &[String],
        raw_rows: Vec<RawRequestRow>,
    ) -> Result<Vec<RequestRow>> {
        if raw_rows.is_empty() {
            return Ok(Vec::new());
        }

        let bodies_map = self.fetch_bodies(conn, ids)?;
        let values_map = fetch_request_values(conn, &raw_rows)?;
        let attempts_map = self.fetch_attempts_batch(conn, ids)?;

        let mut out = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            let id = raw.id.clone();
            let bodies = bodies_map.get(&id);

            let input_text = bodies.and_then(|b| b.input_text.clone()).or(raw.input_text);
            let output_text = bodies
                .and_then(|b| b.output_text.clone())
                .or(raw.output_text);
            let thinking_text = bodies
                .and_then(|b| b.thinking_text.clone())
                .or(raw.thinking_text);
            let tool_calls = bodies
                .and_then(|b| b.tool_calls.clone())
                .or_else(|| raw.tool_calls.as_deref().and_then(parse_json_opt));

            let headers_str = raw
                .headers_ref
                .and_then(|rid| values_map.get(&rid).cloned())
                .or(raw.headers);
            let route_chain = raw
                .route_chain_ref
                .and_then(|rid| values_map.get(&rid).cloned())
                .or(raw.route_chain);
            let params_str = raw
                .params_ref
                .and_then(|rid| values_map.get(&rid).cloned())
                .or(raw.params);

            let cancel_reason = classify_cancelled(
                &raw.status,
                raw.ttft_ms,
                raw.duration_ms,
                raw.output_chars,
                raw.thinking_chars,
            );
            let success_reason = classify_success(
                &raw.status,
                raw.output_chars,
                raw.tool_call_count,
                raw.thinking_chars,
                raw.reasoning_tokens,
                raw.tokens_out,
                raw.optimization.as_deref(),
            );

            let attempts = attempts_map.get(&id).cloned().unwrap_or_default();

            out.push(RequestRow {
                id,
                ts_epoch: raw.ts_epoch,
                ts_iso: raw.ts_iso,
                endpoint: raw.endpoint,
                protocol: raw.protocol,
                requested_model: raw.requested_model,
                provider: raw.provider,
                resolved_model: raw.resolved_model,
                route_attempt: raw.route_attempt,
                route_primary_model: raw.route_primary_model,
                route_chain,
                route_diverted_from: raw.route_diverted_from,
                route_diversion: raw.route_diversion,
                stream: raw.stream != 0,
                input_text,
                output_text,
                thinking_text,
                tool_calls,
                input_sha256: raw.input_sha256,
                output_sha256: raw.output_sha256,
                input_chars: raw.input_chars,
                output_chars: raw.output_chars,
                thinking_chars: raw.thinking_chars,
                tool_call_count: raw.tool_call_count,
                reasoning: raw.reasoning,
                requested_reasoning: raw.requested_reasoning,
                reasoning_adaptation: raw.reasoning_adaptation,
                reasoning_adaptation_kind: raw.reasoning_adaptation_kind,
                params: params_str.as_deref().and_then(parse_json_opt),
                headers: headers_str.as_deref().and_then(parse_json_opt),
                tokens_in: raw.tokens_in,
                tokens_out: raw.tokens_out,
                cache_read_tokens: raw.cache_read_tokens,
                cache_write_tokens: raw.cache_write_tokens,
                cache_write_5m_tokens: raw.cache_write_5m_tokens,
                cache_write_1h_tokens: raw.cache_write_1h_tokens,
                ttft_ms: raw.ttft_ms,
                ttft_winner_ms: raw.ttft_winner_ms,
                duration_ms: raw.duration_ms,
                reasoning_tokens: raw.reasoning_tokens,
                status: raw.status,
                error_kind: raw.error_kind,
                error_message: raw.error_message,
                key_index: raw.key_index,
                key_label: raw.key_label,
                optimization: raw.optimization,
                optimization_tokens_saved: raw.optimization_tokens_saved,
                is_local: raw.is_local,
                harness: raw.harness,
                input_image_count: raw.input_image_count,
                image_delivery: raw.image_delivery,
                cost_usd: raw.cost_usd,
                cost_source: raw.cost_source,
                tool_catalogue_sha: raw.tool_catalogue_sha.map(|b| hex_encode(&b)),
                session_id: raw.session_id,
                agent_id: raw.agent_id,
                parent_session_id: raw.parent_session_id,
                project_dir: raw.project_dir,
                origin_source: raw.origin_source,
                media_operation: raw.media_operation,
                output_image_count: raw.output_image_count,
                input_audio_seconds: raw.input_audio_seconds,
                output_audio_seconds: raw.output_audio_seconds,
                output_video_seconds: raw.output_video_seconds,
                media_job_id: raw.media_job_id,
                cancel_reason,
                success_reason,
                attempts,
            });
        }
        Ok(out)
    }

    fn fetch_bodies(
        &self,
        conn: &Connection,
        ids: &[String],
    ) -> Result<HashMap<String, BodyFields>> {
        let mut result = HashMap::new();
        if ids.is_empty() {
            return Ok(result);
        }
        let mut decoded_cache: HashMap<String, BodyFields> = HashMap::new();
        for part in ids.chunks(250) {
            let placeholders = vec!["?"; part.len()].join(", ");
            let sql = format!(
                "SELECT r.request_id, r.sha, r.input_sha, \
                 br.dict_id AS rest_dict, br.payload AS rest_payload, \
                 bi.dict_id AS input_dict, bi.payload AS input_payload \
                 FROM request_bodies r \
                 LEFT JOIN body_blobs br ON br.sha = r.sha \
                 LEFT JOIN body_blobs bi ON bi.sha = r.input_sha \
                 WHERE r.request_id IN ({placeholders})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(part.iter()))?;
            while let Some(row) = rows.next()? {
                let req_id: String = row.get(0)?;
                let rest_sha: Option<String> = row.get(1)?;
                let input_sha: Option<String> = row.get(2)?;
                let rest_dict: Option<i64> = row.get(3)?;
                let rest_payload: Option<Vec<u8>> = row.get(4)?;
                let input_dict: Option<i64> = row.get(5)?;
                let input_payload: Option<Vec<u8>> = row.get(6)?;

                let rest_fields = match (rest_sha, rest_payload) {
                    (Some(sha), Some(payload)) => {
                        if let Some(cached) = decoded_cache.get(&sha) {
                            cached.clone()
                        } else {
                            let fields = self.decode_body_blob(conn, &payload, rest_dict)?;
                            decoded_cache.insert(sha, fields.clone());
                            fields
                        }
                    }
                    _ => BodyFields::default(),
                };

                let input_fields = match (input_sha, input_payload) {
                    (Some(sha), Some(payload)) => {
                        if let Some(cached) = decoded_cache.get(&sha) {
                            cached.clone()
                        } else {
                            let fields = self.decode_body_blob(conn, &payload, input_dict)?;
                            decoded_cache.insert(sha, fields.clone());
                            fields
                        }
                    }
                    _ => BodyFields::default(),
                };

                result.insert(req_id, merge_body_fields(rest_fields, input_fields));
            }
        }
        Ok(result)
    }

    fn decode_body_blob(
        &self,
        conn: &Connection,
        payload: &[u8],
        dict_id: Option<i64>,
    ) -> Result<BodyFields> {
        if dict_id == Some(CHUNKED_DICT_ID) {
            let bytes = self.decode_chunked_prompt_bytes(payload)?;
            let text = String::from_utf8_lossy(&bytes).into_owned();
            return Ok(BodyFields {
                input_text: Some(text),
                ..BodyFields::default()
            });
        }
        let raw = self.decompress_body_payload(conn, payload, dict_id)?;
        Ok(unpack_bodies(&raw))
    }

    fn decode_chunked_prompt_bytes(&self, envelope: &[u8]) -> Result<Vec<u8>> {
        let (chunk_ids, check) = decode_chunk_envelope(envelope)?;
        let search = RequestSearchStore::open_read_only(&self.search_db_path)?;
        let chunks = search.read_chunks(&chunk_ids)?;
        let total_len: usize = chunks.iter().map(Vec::len).sum();
        let mut joined = Vec::with_capacity(total_len);
        for c in chunks {
            joined.extend_from_slice(&c);
        }
        let actual = chunk_check(&joined);
        if actual != check {
            bail!("chunked prompt CRC/length verification failed");
        }
        Ok(joined)
    }

    fn decompress_body_payload(
        &self,
        conn: &Connection,
        payload: &[u8],
        dict_id: Option<i64>,
    ) -> Result<Vec<u8>> {
        let dict = match dict_id {
            Some(id) if id > 0 => Some(self.load_body_dict(conn, id)?),
            _ => None,
        };
        decompress_zstd(payload, dict.as_deref())
    }

    fn load_body_dict(&self, conn: &Connection, dict_id: i64) -> Result<Vec<u8>> {
        if let Some(cached) = self
            .body_dicts
            .lock()
            .expect("body_dicts lock")
            .get(&dict_id)
        {
            return Ok(cached.clone());
        }
        let content: Vec<u8> = conn
            .query_row(
                "SELECT content FROM body_dictionaries WHERE id = ?1",
                [dict_id],
                |r| r.get(0),
            )
            .with_context(|| format!("missing body_dictionaries id {dict_id}"))?;
        self.body_dicts
            .lock()
            .expect("body_dicts lock")
            .insert(dict_id, content.clone());
        Ok(content)
    }

    fn load_wire_dict(&self, conn: &Connection, dict_id: i64) -> Result<Vec<u8>> {
        if let Some(cached) = self
            .wire_dicts
            .lock()
            .expect("wire_dicts lock")
            .get(&dict_id)
        {
            return Ok(cached.clone());
        }
        let content: Vec<u8> = conn
            .query_row(
                "SELECT content FROM wire_dictionaries WHERE id = ?1",
                [dict_id],
                |r| r.get(0),
            )
            .with_context(|| format!("missing wire_dictionaries id {dict_id}"))?;
        self.wire_dicts
            .lock()
            .expect("wire_dicts lock")
            .insert(dict_id, content.clone());
        Ok(content)
    }

    fn decode_wire_value(&self, conn: &Connection, val: ValueRef<'_>) -> Result<Option<String>> {
        match val {
            ValueRef::Null => Ok(None),
            ValueRef::Text(bytes) => Ok(Some(String::from_utf8_lossy(bytes).into_owned())),
            ValueRef::Blob(bytes) => {
                let (dict_id, frame) = parse_wire_envelope(bytes)?;
                let dict = if dict_id > 0 {
                    let id_i64 = i64::try_from(dict_id).context("wire dict id overflow")?;
                    Some(self.load_wire_dict(conn, id_i64)?)
                } else {
                    None
                };
                let plain = decompress_zstd(frame, dict.as_deref())?;
                Ok(Some(String::from_utf8_lossy(&plain).into_owned()))
            }
            _ => Ok(None),
        }
    }

    fn fetch_attempts_batch(
        &self,
        conn: &Connection,
        ids: &[String],
    ) -> Result<HashMap<String, Vec<RouteAttemptDetail>>> {
        let mut by_req: HashMap<String, Vec<RouteAttemptDetail>> = HashMap::new();
        if ids.is_empty() {
            return Ok(by_req);
        }

        for part in ids.chunks(250) {
            let placeholders = vec!["?"; part.len()].join(", ");
            let sql = format!(
                "SELECT request_id, attempt, provider, model_ref, outcome, error_kind, \
                 error_message, duration_ms, params, wire_body, reasoning_emitted, \
                 key_index, key_label, ladder_tries, tokens_in, tokens_out, \
                 cost_usd, cost_source, ts_epoch, ttft_ms, first_reasoning_ms, \
                 proxy_label, gen_first_ms, gen_last_ms \
                 FROM request_attempts WHERE request_id IN ({placeholders}) \
                 ORDER BY request_id, attempt"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(part.iter()))?;
            while let Some(row) = rows.next()? {
                let req_id: String = row.get(0)?;
                let params_raw: Option<String> = row.get(8)?;
                let wire_text = self.decode_wire_value(conn, row.get_ref(9)?)?;
                let wire_json = wire_text.as_deref().and_then(parse_json_opt);
                let reasoning_emitted: Option<i64> = row.get(10)?;
                by_req.entry(req_id).or_default().push(RouteAttemptDetail {
                    attempt: row.get(1)?,
                    provider: row.get(2)?,
                    model_ref: row.get(3)?,
                    outcome: row.get(4)?,
                    error_kind: row.get(5)?,
                    error_message: row.get(6)?,
                    duration_ms: row.get(7)?,
                    params: params_raw.as_deref().and_then(parse_json_opt),
                    wire_body: wire_json,
                    wire_body_text: wire_text,
                    reasoning_emitted: reasoning_emitted.map(|v| v != 0),
                    key_index: row.get(11)?,
                    key_label: row.get(12)?,
                    ladder_tries: row.get(13)?,
                    tokens_in: row.get(14)?,
                    tokens_out: row.get(15)?,
                    cost_usd: row.get(16)?,
                    cost_source: row.get(17)?,
                    ts_epoch: row.get(18)?,
                    ttft_ms: row.get(19)?,
                    first_reasoning_ms: row.get(20)?,
                    proxy_label: row.get(21)?,
                    gen_first_ms: row.get(22)?,
                    gen_last_ms: row.get(23)?,
                });
            }
        }

        // Merge compact skipped attempts from request_attempt_skips + attempt_skip_sets
        let mut skips: Vec<SkipRowEntry> = Vec::new();
        let mut set_ids: HashSet<i64> = HashSet::new();
        for part in ids.chunks(250) {
            let placeholders = vec!["?"; part.len()].join(", ");
            let sql = format!(
                "SELECT request_id, set_id, ts_epoch, key_index, key_label \
                 FROM request_attempt_skips WHERE request_id IN ({placeholders})"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(params_from_iter(part.iter()))?;
            while let Some(row) = rows.next()? {
                let req_id: String = row.get(0)?;
                let set_id: i64 = row.get(1)?;
                set_ids.insert(set_id);
                skips.push((req_id, set_id, row.get(2)?, row.get(3)?, row.get(4)?));
            }
        }

        if !set_ids.is_empty() {
            let mut sets_map: HashMap<i64, Vec<Value>> = HashMap::new();
            let set_vec: Vec<i64> = set_ids.into_iter().collect();
            for part in set_vec.chunks(250) {
                let placeholders = vec!["?"; part.len()].join(", ");
                let sql = format!(
                    "SELECT id, attempts FROM attempt_skip_sets WHERE id IN ({placeholders})"
                );
                let mut stmt = conn.prepare(&sql)?;
                let mut rows = stmt.query(params_from_iter(part.iter()))?;
                while let Some(row) = rows.next()? {
                    let id: i64 = row.get(0)?;
                    let raw: String = row.get(1)?;
                    if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                        sets_map.insert(id, items);
                    }
                }
            }
            for (req_id, set_id, ts_epoch, key_index, key_label) in skips {
                let Some(members) = sets_map.get(&set_id) else {
                    continue;
                };
                let list = by_req.entry(req_id).or_default();
                let present: HashSet<i64> = list.iter().map(|a| a.attempt).collect();
                for m in members {
                    let Some(arr) = m.as_array() else {
                        continue;
                    };
                    if arr.len() != 5 {
                        continue;
                    }
                    let Some(attempt_num) = arr[0].as_i64() else {
                        continue;
                    };
                    if present.contains(&attempt_num) {
                        continue;
                    }
                    list.push(RouteAttemptDetail {
                        attempt: attempt_num,
                        provider: arr[1].as_str().map(ToString::to_string),
                        model_ref: arr[2].as_str().map(ToString::to_string),
                        outcome: "skipped".to_string(),
                        error_kind: arr[3].as_str().map(ToString::to_string),
                        error_message: arr[4].as_str().map(ToString::to_string),
                        duration_ms: None,
                        params: None,
                        wire_body: None,
                        wire_body_text: None,
                        reasoning_emitted: None,
                        key_index,
                        key_label: key_label.clone(),
                        ladder_tries: None,
                        tokens_in: None,
                        tokens_out: None,
                        cost_usd: None,
                        cost_source: None,
                        ts_epoch,
                        ttft_ms: None,
                        first_reasoning_ms: None,
                        proxy_label: None,
                        gen_first_ms: None,
                        gen_last_ms: None,
                    });
                }
                list.sort_by_key(|a| a.attempt);
            }
        }

        Ok(by_req)
    }
}

impl Drop for RequestLogStore {
    fn drop(&mut self) {
        self.close();
    }
}

struct RawRequestRow {
    id: String,
    ts_epoch: f64,
    ts_iso: String,
    endpoint: String,
    protocol: String,
    requested_model: Option<String>,
    provider: Option<String>,
    resolved_model: Option<String>,
    route_attempt: Option<i64>,
    route_primary_model: Option<String>,
    route_chain: Option<String>,
    route_diverted_from: Option<String>,
    route_diversion: Option<String>,
    stream: i64,
    input_text: Option<String>,
    output_text: Option<String>,
    input_sha256: Option<String>,
    output_sha256: Option<String>,
    input_chars: Option<i64>,
    output_chars: Option<i64>,
    reasoning: Option<String>,
    requested_reasoning: Option<String>,
    reasoning_adaptation: Option<String>,
    reasoning_adaptation_kind: Option<String>,
    params: Option<String>,
    tokens_in: Option<i64>,
    tokens_out: Option<i64>,
    cache_read_tokens: Option<i64>,
    cache_write_tokens: Option<i64>,
    cache_write_5m_tokens: Option<i64>,
    cache_write_1h_tokens: Option<i64>,
    ttft_ms: Option<f64>,
    ttft_winner_ms: Option<f64>,
    duration_ms: Option<f64>,
    reasoning_tokens: Option<i64>,
    status: String,
    error_kind: Option<String>,
    error_message: Option<String>,
    headers: Option<String>,
    key_index: Option<i64>,
    key_label: Option<String>,
    thinking_text: Option<String>,
    thinking_chars: Option<i64>,
    tool_calls: Option<String>,
    tool_call_count: Option<i64>,
    optimization: Option<String>,
    optimization_tokens_saved: Option<i64>,
    is_local: i64,
    harness: Option<String>,
    input_image_count: Option<i64>,
    image_delivery: Option<String>,
    cost_usd: Option<f64>,
    cost_source: Option<String>,
    tool_catalogue_sha: Option<Vec<u8>>,
    session_id: Option<String>,
    agent_id: Option<String>,
    parent_session_id: Option<String>,
    project_dir: Option<String>,
    origin_source: Option<String>,
    media_operation: Option<String>,
    output_image_count: Option<i64>,
    input_audio_seconds: Option<f64>,
    output_audio_seconds: Option<f64>,
    output_video_seconds: Option<f64>,
    media_job_id: Option<String>,
    headers_ref: Option<i64>,
    route_chain_ref: Option<i64>,
    params_ref: Option<i64>,
}

fn extract_raw_row(row: &rusqlite::Row<'_>) -> Result<RawRequestRow> {
    Ok(RawRequestRow {
        id: row.get("id")?,
        ts_epoch: row.get("ts_epoch")?,
        ts_iso: row.get("ts_iso")?,
        endpoint: row.get("endpoint")?,
        protocol: row.get("protocol")?,
        requested_model: row.get("requested_model").ok().flatten(),
        provider: row.get("provider").ok().flatten(),
        resolved_model: row.get("resolved_model").ok().flatten(),
        route_attempt: row.get("route_attempt").ok().flatten(),
        route_primary_model: row.get("route_primary_model").ok().flatten(),
        route_chain: row.get("route_chain").ok().flatten(),
        route_diverted_from: row.get("route_diverted_from").ok().flatten(),
        route_diversion: row.get("route_diversion").ok().flatten(),
        stream: row.get("stream").unwrap_or(0),
        input_text: row.get("input_text").ok().flatten(),
        output_text: row.get("output_text").ok().flatten(),
        input_sha256: row.get("input_sha256").ok().flatten(),
        output_sha256: row.get("output_sha256").ok().flatten(),
        input_chars: row.get("input_chars").ok().flatten(),
        output_chars: row.get("output_chars").ok().flatten(),
        reasoning: row.get("reasoning").ok().flatten(),
        requested_reasoning: row.get("requested_reasoning").ok().flatten(),
        reasoning_adaptation: row.get("reasoning_adaptation").ok().flatten(),
        reasoning_adaptation_kind: row.get("reasoning_adaptation_kind").ok().flatten(),
        params: row.get("params").ok().flatten(),
        tokens_in: row.get("tokens_in").ok().flatten(),
        tokens_out: row.get("tokens_out").ok().flatten(),
        cache_read_tokens: row.get("cache_read_tokens").ok().flatten(),
        cache_write_tokens: row.get("cache_write_tokens").ok().flatten(),
        cache_write_5m_tokens: row.get("cache_write_5m_tokens").ok().flatten(),
        cache_write_1h_tokens: row.get("cache_write_1h_tokens").ok().flatten(),
        ttft_ms: row.get("ttft_ms").ok().flatten(),
        ttft_winner_ms: row.get("ttft_winner_ms").ok().flatten(),
        duration_ms: row.get("duration_ms").ok().flatten(),
        reasoning_tokens: row.get("reasoning_tokens").ok().flatten(),
        status: row.get("status")?,
        error_kind: row.get("error_kind").ok().flatten(),
        error_message: row.get("error_message").ok().flatten(),
        headers: row.get("headers").ok().flatten(),
        key_index: row.get("key_index").ok().flatten(),
        key_label: row.get("key_label").ok().flatten(),
        thinking_text: row.get("thinking_text").ok().flatten(),
        thinking_chars: row.get("thinking_chars").ok().flatten(),
        tool_calls: row.get("tool_calls").ok().flatten(),
        tool_call_count: row.get("tool_call_count").ok().flatten(),
        optimization: row.get("optimization").ok().flatten(),
        optimization_tokens_saved: row.get("optimization_tokens_saved").ok().flatten(),
        is_local: row.get("is_local").unwrap_or(0),
        harness: row.get("harness").ok().flatten(),
        input_image_count: row.get("input_image_count").ok().flatten(),
        image_delivery: row.get("image_delivery").ok().flatten(),
        cost_usd: row.get("cost_usd").ok().flatten(),
        cost_source: row.get("cost_source").ok().flatten(),
        tool_catalogue_sha: row.get("tool_catalogue_sha").ok().flatten(),
        session_id: row.get("session_id").ok().flatten(),
        agent_id: row.get("agent_id").ok().flatten(),
        parent_session_id: row.get("parent_session_id").ok().flatten(),
        project_dir: row.get("project_dir").ok().flatten(),
        origin_source: row.get("origin_source").ok().flatten(),
        media_operation: row.get("media_operation").ok().flatten(),
        output_image_count: row.get("output_image_count").ok().flatten(),
        input_audio_seconds: row.get("input_audio_seconds").ok().flatten(),
        output_audio_seconds: row.get("output_audio_seconds").ok().flatten(),
        output_video_seconds: row.get("output_video_seconds").ok().flatten(),
        media_job_id: row.get("media_job_id").ok().flatten(),
        headers_ref: row.get("headers_ref").ok().flatten(),
        route_chain_ref: row.get("route_chain_ref").ok().flatten(),
        params_ref: row.get("params_ref").ok().flatten(),
    })
}

fn fetch_request_values(conn: &Connection, rows: &[RawRequestRow]) -> Result<HashMap<i64, String>> {
    let mut ids: HashSet<i64> = HashSet::new();
    for r in rows {
        if let Some(id) = r.headers_ref {
            ids.insert(id);
        }
        if let Some(id) = r.route_chain_ref {
            ids.insert(id);
        }
        if let Some(id) = r.params_ref {
            ids.insert(id);
        }
    }
    let mut map = HashMap::new();
    if ids.is_empty() {
        return Ok(map);
    }
    let ordered: Vec<i64> = ids.into_iter().collect();
    for part in ordered.chunks(500) {
        let placeholders = vec!["?"; part.len()].join(", ");
        let sql = format!("SELECT id, value FROM request_values WHERE id IN ({placeholders})");
        let mut stmt = conn.prepare(&sql)?;
        let mut qrows = stmt.query(params_from_iter(part.iter()))?;
        while let Some(r) = qrows.next()? {
            map.insert(r.get(0)?, r.get(1)?);
        }
    }
    Ok(map)
}

type ActiveDictTuple = (
    Option<(i64, Vec<u8>)>,
    Option<(i64, Vec<u8>)>,
    Option<(i64, Vec<u8>)>,
);

fn active_dict_created_at(conn: &Connection, kind: DictKind) -> Option<f64> {
    match kind {
        DictKind::Wire => conn
            .query_row(
                "SELECT created_at FROM wire_dictionaries ORDER BY id DESC LIMIT 1",
                [],
                |r| r.get(0),
            )
            .ok(),
        DictKind::Prompt | DictKind::Rest => conn
            .query_row(
                "SELECT created_at FROM body_dictionaries WHERE kind = ?1 ORDER BY id DESC LIMIT 1",
                [kind.as_str()],
                |r| r.get(0),
            )
            .ok()
            .or_else(|| {
                conn.query_row(
                    "SELECT created_at FROM body_dictionaries WHERE kind IS NULL ORDER BY id DESC LIMIT 1",
                    [],
                    |r| r.get(0),
                )
                .ok()
            }),
    }
}

fn decode_sha256_hex(hex: &str) -> Option<[u8; 32]> {
    if hex.len() != 64 {
        return None;
    }
    let bytes = hex.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let pair = std::str::from_utf8(&bytes[i * 2..i * 2 + 2]).ok()?;
        out[i] = u8::from_str_radix(pair, 16).ok()?;
    }
    Some(out)
}

fn load_active_dicts(conn: &Connection) -> Result<ActiveDictTuple> {
    let legacy: Option<(i64, Vec<u8>)> = conn
        .query_row(
            "SELECT id, content FROM body_dictionaries WHERE kind IS NULL ORDER BY id DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok();
    let prompt: Option<(i64, Vec<u8>)> = conn
        .query_row(
            "SELECT id, content FROM body_dictionaries WHERE kind = ?1 ORDER BY id DESC LIMIT 1",
            [DICT_KIND_PROMPT],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok()
        .or_else(|| legacy.clone());
    let rest: Option<(i64, Vec<u8>)> = conn
        .query_row(
            "SELECT id, content FROM body_dictionaries WHERE kind = ?1 ORDER BY id DESC LIMIT 1",
            [DICT_KIND_REST],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok()
        .or(legacy);
    let wire: Option<(i64, Vec<u8>)> = conn
        .query_row(
            "SELECT id, content FROM wire_dictionaries ORDER BY id DESC LIMIT 1",
            [],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .ok();
    Ok((prompt, rest, wire))
}

fn existing_request_ids(conn: &Connection, batch: &[RequestRecord]) -> Result<HashSet<String>> {
    let mut found = HashSet::new();
    let ids: Vec<&str> = batch.iter().map(|r| r.id.as_str()).collect();
    for part in ids.chunks(500) {
        let placeholders = vec!["?"; part.len()].join(", ");
        let sql = format!("SELECT id FROM requests WHERE id IN ({placeholders})");
        let mut stmt = conn.prepare(&sql)?;
        let rows = stmt.query_map(params_from_iter(part.iter()), |r| r.get::<_, String>(0))?;
        for r in rows {
            found.insert(r?);
        }
    }
    Ok(found)
}

fn proven_value_id(conn: &Connection, text: &str) -> Result<Option<i64>> {
    let digest = value_digest(text);
    {
        let mut stmt =
            conn.prepare("SELECT id, value FROM request_values WHERE digest = ?1 ORDER BY id")?;
        let mut rows = stmt.query([digest.as_slice()])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let found: String = row.get(1)?;
            if found == text {
                return Ok(Some(id));
            }
        }
    }
    conn.execute(
        "INSERT INTO request_values (digest, value) VALUES (?1, ?2)",
        rusqlite::params![digest.as_slice(), text],
    )?;
    let id = conn.last_insert_rowid();
    Ok(if id > 0 { Some(id) } else { None })
}

fn insert_requests_rows(
    conn: &Connection,
    batch: &[RequestRecord],
    tool_hashes: &ToolHashMap,
    compress_bodies: bool,
    text_max_chars: usize,
) -> Result<()> {
    let placeholders = vec!["?"; REQUEST_INSERT_COLUMNS.len()].join(", ");
    let sql = format!(
        "INSERT OR REPLACE INTO requests ({}) VALUES ({placeholders})",
        REQUEST_INSERT_COLUMNS.join(", ")
    );
    let mut stmt = conn.prepare(&sql)?;
    let mut value_cache: HashMap<String, Option<i64>> = HashMap::new();

    for rec in batch {
        let ts_iso = rec
            .ts_iso
            .clone()
            .unwrap_or_else(|| format_utc_iso(rec.ts_epoch));
        let inline = !compress_bodies;
        let inline_input = if inline {
            rec.input_text
                .as_deref()
                .map(|s| cap_text(s, text_max_chars))
        } else {
            None
        };
        let inline_output = if inline {
            rec.output_text
                .as_deref()
                .map(|s| cap_text(s, text_max_chars))
        } else {
            None
        };
        let inline_thinking = if inline {
            rec.thinking_text
                .as_deref()
                .map(|s| cap_text(s, text_max_chars))
        } else {
            None
        };
        let inline_tools = if inline {
            rec.tool_calls
                .as_ref()
                .and_then(|v| serde_json::to_string(v).ok())
        } else {
            None
        };

        let mut headers_text = rec
            .headers
            .as_ref()
            .and_then(|v| serde_json::to_string(v).ok());
        let mut route_chain_text = rec.route_chain.clone();
        let mut params_text = rec
            .params
            .as_ref()
            .and_then(|v| serde_json::to_string(v).ok());

        let mut headers_ref: Option<i64> = None;
        let mut route_chain_ref: Option<i64> = None;
        let mut params_ref: Option<i64> = None;

        if compress_bodies {
            headers_ref = resolve_stored_once(conn, &mut headers_text, &mut value_cache)?;
            route_chain_ref = resolve_stored_once(conn, &mut route_chain_text, &mut value_cache)?;
            params_ref = resolve_stored_once(conn, &mut params_text, &mut value_cache)?;
        }

        let is_local = i64::from(rec.provider.is_none() && rec.optimization.is_some());
        let error_message = rec
            .error_message
            .as_deref()
            .map(|s| cap_text(s, MAX_ERROR_CHARS));
        let tool_cat_sha = tool_hashes.get(&rec.id).map(|(sha, _)| sha.to_vec());

        let params: [&dyn ToSql; 78] = [
            &rec.id,
            &rec.ts_epoch,
            &ts_iso,
            &rec.endpoint,
            &rec.protocol,
            &rec.requested_model,
            &rec.provider,
            &rec.resolved_model,
            &i64::from(rec.stream),
            &inline_input,
            &inline_output,
            &rec.input_sha256,
            &rec.output_sha256,
            &rec.input_chars,
            &rec.output_chars,
            &rec.reasoning,
            &rec.requested_reasoning,
            &rec.reasoning_adaptation,
            &rec.reasoning_adaptation_kind,
            &params_text,
            &rec.tokens_in,
            &rec.tokens_out,
            &rec.cache_read_tokens,
            &rec.cache_write_tokens,
            &rec.ttft_ms,
            &rec.duration_ms,
            &rec.status,
            &rec.error_kind,
            &error_message,
            &headers_text,
            &rec.key_index,
            &rec.key_label,
            &inline_thinking,
            &rec.thinking_chars,
            &inline_tools,
            &rec.tool_call_count,
            &rec.route_attempt,
            &rec.route_primary_model,
            &route_chain_text,
            &rec.route_diverted_from,
            &rec.route_diversion,
            &rec.input_image_count,
            &rec.image_delivery,
            &rec.optimization,
            &rec.optimization_tokens_saved,
            &is_local,
            &rec.harness,
            &rec.adapter_tokens_in,
            &rec.adapter_tokens_out,
            &rec.est_tokens_in,
            &rec.est_image_tokens,
            &rec.image_bytes_in,
            &rec.image_bytes_out,
            &rec.cost_usd,
            &rec.cost_source,
            &rec.ttft_winner_ms,
            &rec.reasoning_tokens,
            &tool_cat_sha,
            &rec.session_id,
            &rec.agent_id,
            &rec.parent_session_id,
            &rec.project_dir,
            &rec.origin_source,
            &rec.keepalive_frames,
            &rec.media_operation,
            &rec.output_image_count,
            &rec.media_bytes_out,
            &rec.media_sha_out,
            &rec.output_audio_seconds,
            &rec.input_audio_seconds,
            &rec.media_job_id,
            &rec.output_video_seconds,
            &rec.credential_event,
            &rec.cache_write_5m_tokens,
            &rec.cache_write_1h_tokens,
            &headers_ref,
            &route_chain_ref,
            &params_ref,
        ];
        stmt.execute(params_from_iter(params))?;
    }
    Ok(())
}

fn resolve_stored_once(
    conn: &Connection,
    slot: &mut Option<String>,
    cache: &mut HashMap<String, Option<i64>>,
) -> Result<Option<i64>> {
    let Some(text) = slot.as_ref() else {
        return Ok(None);
    };
    if !cache.contains_key(text) {
        let id = proven_value_id(conn, text)?;
        cache.insert(text.clone(), id);
    }
    if let Some(Some(id)) = cache.get(text) {
        *slot = None;
        return Ok(Some(*id));
    }
    Ok(None)
}

fn store_bodies(
    conn: &Connection,
    batch: &[RequestRecord],
    text_max_chars: usize,
    level: i32,
    prompt_dict: Option<(i64, &[u8])>,
    rest_dict: Option<(i64, &[u8])>,
) -> Result<()> {
    let mut blobs_to_store: PendingBlobMap<'_> = HashMap::new();
    let mut links: Vec<(String, Option<String>, Option<String>)> = Vec::new();

    for rec in batch {
        let capped_in = rec
            .input_text
            .as_deref()
            .map(|s| cap_text(s, text_max_chars));
        let capped_out = rec
            .output_text
            .as_deref()
            .map(|s| cap_text(s, text_max_chars));
        let capped_think = rec
            .thinking_text
            .as_deref()
            .map(|s| cap_text(s, text_max_chars));

        let input_blob = pack_input_blob(capped_in.as_deref());
        let rest_blob = pack_rest_blob(
            capped_out.as_deref(),
            capped_think.as_deref(),
            rec.tool_calls.as_ref(),
        );
        if input_blob.is_none() && rest_blob.is_none() {
            continue;
        }
        let rest_sha = rest_blob.map(|b| {
            let sha = sha256_hex(&b);
            blobs_to_store.entry(sha.clone()).or_insert((b, rest_dict));
            sha
        });
        let input_sha = input_blob.map(|b| {
            let sha = sha256_hex(&b);
            blobs_to_store
                .entry(sha.clone())
                .or_insert((b, prompt_dict));
            sha
        });
        links.push((rec.id.clone(), rest_sha, input_sha));
    }

    if !blobs_to_store.is_empty() {
        let mut existing_shas: HashSet<String> = HashSet::new();
        let all_shas: Vec<String> = blobs_to_store.keys().cloned().collect();
        for chunk in all_shas.chunks(500) {
            let placeholders = vec!["?"; chunk.len()].join(", ");
            let sql = format!("SELECT sha FROM body_blobs WHERE sha IN ({placeholders})");
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt.query_map(params_from_iter(chunk.iter()), |r| r.get::<_, String>(0))?;
            for row in rows {
                existing_shas.insert(row?);
            }
        }
        let mut insert_blob = conn.prepare(
            "INSERT OR IGNORE INTO body_blobs (sha, dict_id, payload) VALUES (?1, ?2, ?3)",
        )?;
        for (sha, (raw, dict)) in blobs_to_store {
            if existing_shas.contains(&sha) {
                continue;
            }
            let (dict_id, dict_bytes) = match dict {
                Some((id, bytes)) => (Some(id), Some(bytes)),
                None => (None, None),
            };
            let compressed = compress_zstd(&raw, level, dict_bytes)?;
            insert_blob.execute(rusqlite::params![sha, dict_id, compressed])?;
        }
    }

    if !links.is_empty() {
        let mut insert_link = conn.prepare(
            "INSERT OR REPLACE INTO request_bodies (request_id, sha, input_sha) VALUES (?1, ?2, ?3)",
        )?;
        for (req_id, sha, input_sha) in links {
            insert_link.execute(rusqlite::params![req_id, sha, input_sha])?;
        }
    }
    Ok(())
}

fn store_images(conn: &Connection, batch: &[RequestRecord]) -> Result<()> {
    let mut seen_blobs = HashSet::new();
    let mut links = Vec::new();
    let mut blob_stmt = conn.prepare(
        "INSERT INTO image_blobs (sha, kind, media_type, source_bytes, width, height, thumbnail_media_type, thumbnail, sent_width, sent_height) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10) \
         ON CONFLICT(sha) DO UPDATE SET \
         media_type = COALESCE(image_blobs.media_type, excluded.media_type), \
         source_bytes = COALESCE(image_blobs.source_bytes, excluded.source_bytes), \
         width = COALESCE(image_blobs.width, excluded.width), \
         height = COALESCE(image_blobs.height, excluded.height), \
         thumbnail_media_type = COALESCE(image_blobs.thumbnail_media_type, excluded.thumbnail_media_type), \
         thumbnail = COALESCE(image_blobs.thumbnail, excluded.thumbnail), \
         sent_width = excluded.sent_width, \
         sent_height = excluded.sent_height",
    )?;
    for rec in batch {
        for (pos, img) in rec.images.iter().enumerate() {
            if seen_blobs.insert(img.sha256.clone()) {
                let thumb = img
                    .thumbnail_base64
                    .as_deref()
                    .and_then(|b| BASE64_STANDARD.decode(b).ok());
                blob_stmt.execute(rusqlite::params![
                    img.sha256,
                    img.kind,
                    img.media_type,
                    img.source_bytes,
                    img.width,
                    img.height,
                    img.thumbnail_media_type,
                    thumb,
                    img.sent_width,
                    img.sent_height,
                ])?;
            }
            links.push((rec.id.clone(), pos as i64, img.sha256.clone()));
        }
    }
    if !links.is_empty() {
        let mut link_stmt = conn.prepare(
            "INSERT OR REPLACE INTO request_images (request_id, position, sha) VALUES (?1, ?2, ?3)",
        )?;
        for (req_id, pos, sha) in links {
            link_stmt.execute(rusqlite::params![req_id, pos, sha])?;
        }
    }
    Ok(())
}

fn store_media(conn: &Connection, batch: &[RequestRecord]) -> Result<()> {
    let mut has_any = false;
    let mut blob_stmt = conn.prepare(
        "INSERT INTO media_blobs (sha256, mime, bytes, created_at, stored) VALUES (?1, ?2, ?3, ?4, ?5) \
         ON CONFLICT(sha256) DO UPDATE SET \
         created_at = CASE WHEN media_blobs.stored = 0 AND excluded.stored = 1 THEN excluded.created_at ELSE media_blobs.created_at END, \
         stored = MAX(media_blobs.stored, excluded.stored)",
    )?;
    let mut link_stmt = conn.prepare(
        "INSERT OR REPLACE INTO request_media (request_id, direction, idx, sha256) VALUES (?1, ?2, ?3, ?4)",
    )?;
    for rec in batch {
        for out in &rec.media_outputs {
            has_any = true;
            blob_stmt.execute(rusqlite::params![
                out.sha256,
                out.mime,
                out.bytes,
                rec.ts_epoch,
                i64::from(out.stored),
            ])?;
            link_stmt.execute(rusqlite::params![
                rec.id,
                out.direction,
                out.idx,
                out.sha256,
            ])?;
        }
    }
    let _ = has_any;
    Ok(())
}

fn store_attempts(
    conn: &Connection,
    batch: &[RequestRecord],
    rewritten: &HashSet<String>,
    compress_bodies: bool,
    level: i32,
    wire_dict: Option<(i64, &[u8])>,
) -> Result<()> {
    let placeholders = vec!["?"; ATTEMPT_INSERT_COLUMNS.len()].join(", ");
    let sql = format!(
        "INSERT OR REPLACE INTO request_attempts ({}) VALUES ({placeholders})",
        ATTEMPT_INSERT_COLUMNS.join(", ")
    );
    let mut stmt = conn.prepare(&sql)?;
    let (wire_dict_id, wire_dict_bytes) = match wire_dict {
        Some((id, bytes)) if id > 0 => (id as u64, Some(bytes)),
        _ => (0u64, None),
    };

    for rec in batch {
        let can_compact = compress_bodies && !rewritten.contains(&rec.id);
        let mut compactable: Vec<&RouteAttemptInput> = Vec::new();
        let mut normal: Vec<&RouteAttemptInput> = Vec::new();

        for att in &rec.attempts {
            if can_compact && is_compactable_attempt(att, rec.ts_epoch) {
                compactable.push(att);
            } else {
                normal.push(att);
            }
        }

        if !compactable.is_empty() {
            let shared_key = (
                compactable[0].key_index,
                compactable[0].key_label.as_deref(),
            );
            let all_same_shared = compactable
                .iter()
                .all(|a| (a.key_index, a.key_label.as_deref()) == shared_key);
            if all_same_shared {
                let mut members: Vec<&RouteAttemptInput> = compactable.clone();
                members.sort_by_key(|a| a.attempt);
                let arr: Vec<Value> = members
                    .iter()
                    .map(|a| {
                        Value::Array(vec![
                            Value::Number(a.attempt.into()),
                            opt_str_val(a.provider.as_deref()),
                            opt_str_val(a.model_ref.as_deref()),
                            opt_str_val(a.error_kind.as_deref()),
                            opt_str_val(a.error_message.as_deref()),
                        ])
                    })
                    .collect();
                let text = serde_json::to_string(&Value::Array(arr))?;
                if let Some(set_id) = proven_skip_set_id(conn, &text)? {
                    conn.execute(
                        "INSERT OR REPLACE INTO request_attempt_skips (request_id, set_id, ts_epoch, key_index, key_label) VALUES (?1, ?2, ?3, ?4, ?5)",
                        rusqlite::params![
                            rec.id,
                            set_id,
                            rec.ts_epoch,
                            shared_key.0,
                            shared_key.1,
                        ],
                    )?;
                } else {
                    normal.extend(compactable);
                }
            } else {
                normal.extend(compactable);
            }
        }

        for att in normal {
            let params_str = att
                .params
                .as_ref()
                .and_then(|v| serde_json::to_string(v).ok());
            let wire_val: rusqlite::types::Value = match att.wire_body.as_deref() {
                None => rusqlite::types::Value::Null,
                Some(text) => match encode_wire_body(
                    text,
                    wire_dict_id,
                    wire_dict_bytes,
                    Some(level),
                    compress_bodies,
                )? {
                    WireBodyStored::Text(t) => rusqlite::types::Value::Text(t),
                    WireBodyStored::Blob(b) => rusqlite::types::Value::Blob(b),
                },
            };
            let reasoning_emitted = att.reasoning_emitted.map(i64::from);
            let params_arr: [&dyn ToSql; 24] = [
                &rec.id,
                &att.attempt,
                &att.provider,
                &att.model_ref,
                &att.outcome,
                &att.error_kind,
                &att.error_message,
                &att.duration_ms,
                &params_str,
                &wire_val,
                &reasoning_emitted,
                &att.key_index,
                &att.key_label,
                &att.ladder_tries,
                &att.tokens_in,
                &att.tokens_out,
                &att.cost_usd,
                &att.cost_source,
                &rec.ts_epoch,
                &att.ttft_ms,
                &att.first_reasoning_ms,
                &att.proxy_label,
                &att.gen_first_ms,
                &att.gen_last_ms,
            ];
            stmt.execute(params_arr)?;
        }
    }
    Ok(())
}

fn opt_str_val(s: Option<&str>) -> Value {
    match s {
        Some(v) => Value::String(v.to_string()),
        None => Value::Null,
    }
}

fn is_compactable_attempt(att: &RouteAttemptInput, ts_epoch: f64) -> bool {
    att.outcome == "skipped"
        && ts_epoch.is_finite()
        && att.duration_ms.is_none()
        && att.params.is_none()
        && att.wire_body.is_none()
        && att.reasoning_emitted.is_none()
        && att.ladder_tries.is_none()
        && att.tokens_in.is_none()
        && att.tokens_out.is_none()
        && att.cost_usd.is_none()
        && att.cost_source.is_none()
        && att.ttft_ms.is_none()
        && att.first_reasoning_ms.is_none()
        && att.proxy_label.is_none()
        && att.gen_first_ms.is_none()
        && att.gen_last_ms.is_none()
}

fn proven_skip_set_id(conn: &Connection, text: &str) -> Result<Option<i64>> {
    let digest = value_digest(text);
    {
        let mut stmt = conn
            .prepare("SELECT id, attempts FROM attempt_skip_sets WHERE digest = ?1 ORDER BY id")?;
        let mut rows = stmt.query([digest.as_slice()])?;
        while let Some(row) = rows.next()? {
            let id: i64 = row.get(0)?;
            let found: String = row.get(1)?;
            if found == text {
                return Ok(Some(id));
            }
        }
    }
    conn.execute(
        "INSERT INTO attempt_skip_sets (digest, attempts) VALUES (?1, ?2)",
        rusqlite::params![digest.as_slice(), text],
    )?;
    let id = conn.last_insert_rowid();
    Ok(if id > 0 { Some(id) } else { None })
}

fn store_tool_catalogues(
    conn: &Connection,
    batch: &[RequestRecord],
    fresh: &[&RequestRecord],
    tool_hashes: &ToolHashMap,
) -> Result<()> {
    if tool_hashes.is_empty() {
        return Ok(());
    }
    let mut schema_stmt = conn.prepare(
        "INSERT OR IGNORE INTO tool_schemas (sha, name, definition) VALUES (?1, ?2, ?3)",
    )?;
    let mut cat_stmt = conn.prepare(
        "INSERT OR IGNORE INTO tool_catalogues (sha, tool_count, member_shas) VALUES (?1, ?2, ?3)",
    )?;

    for rec in batch {
        let Some((cat_sha, members)) = tool_hashes.get(&rec.id) else {
            continue;
        };
        let mut member_shas = Vec::with_capacity(members.len() * 32);
        for (sha, name, def) in members {
            let stored_def = if rec.keep_tool_definitions {
                Some(def.as_str())
            } else {
                None
            };
            schema_stmt.execute(rusqlite::params![sha.as_slice(), name, stored_def])?;
            member_shas.extend_from_slice(sha);
        }
        cat_stmt.execute(rusqlite::params![
            cat_sha.as_slice(),
            members.len() as i64,
            member_shas,
        ])?;
    }

    let mut update_stmt = conn.prepare(
        "UPDATE tool_catalogues SET seen = seen + ?1, \
         first_seen = min(coalesce(first_seen, ?2), ?2), \
         last_seen = max(coalesce(last_seen, ?3), ?3) WHERE sha = ?4",
    )?;
    for rec in fresh {
        let Some((cat_sha, _)) = tool_hashes.get(&rec.id) else {
            continue;
        };
        update_stmt.execute(rusqlite::params![
            1i64,
            rec.ts_epoch,
            rec.ts_epoch,
            cat_sha.as_slice(),
        ])?;
    }
    Ok(())
}

fn accumulate_totals(conn: &Connection, fresh: &[&RequestRecord]) -> Result<()> {
    if fresh.is_empty() {
        return Ok(());
    }
    let mut buckets: BTreeMap<(String, String, String), [i64; 11]> = BTreeMap::new();
    for rec in fresh {
        let day = format_utc_day(rec.ts_epoch);
        let key = (
            day,
            rec.provider.clone().unwrap_or_default(),
            rec.resolved_model.clone().unwrap_or_default(),
        );
        let c = buckets.entry(key).or_insert([0i64; 11]);
        c[0] += 1;
        c[1] += i64::from(rec.status == "success");
        c[2] += i64::from(rec.status == "error");
        c[3] += i64::from(rec.status == "cancelled");
        c[4] += rec.tokens_in.unwrap_or(0);
        c[5] += rec.tokens_out.unwrap_or(0);
        c[6] += rec.cache_read_tokens.unwrap_or(0);
        c[7] += rec.cache_write_tokens.unwrap_or(0);
        c[8] += rec.tool_call_count.unwrap_or(0);
        c[9] += i64::from(rec.route_attempt.unwrap_or(0) != 0);
        c[10] += i64::from(rec.route_diverted_from.is_some());
    }

    let cols = TOTALS_COUNTERS.join(", ");
    let updates = TOTALS_COUNTERS
        .iter()
        .map(|c| format!("{c} = {c} + excluded.{c}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "INSERT INTO request_totals (day, provider, model, {cols}) \
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14) \
         ON CONFLICT(day, provider, model) DO UPDATE SET {updates}"
    );
    let mut stmt = conn.prepare(&sql)?;
    for ((day, provider, model), c) in buckets {
        stmt.execute(rusqlite::params![
            day, provider, model, c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10]
        ])?;
    }
    Ok(())
}

type RollupKey = (
    i64,
    i64,
    String,
    String,
    String,
    String,
    String,
    String,
    String,
    String,
);

fn accumulate_rollup(conn: &Connection, fresh: &[&RequestRecord]) -> Result<()> {
    if fresh.is_empty() {
        return Ok(());
    }
    let dims_cols = ROLLUP_DIMENSIONS.join(", ");
    let counter_cols: Vec<&str> = ROLLUP_COUNTERS.iter().map(|(n, _)| *n).collect();
    let counter_updates = counter_cols
        .iter()
        .map(|n| format!("{n} = {n} + excluded.{n}"))
        .collect::<Vec<_>>()
        .join(", ");
    let total_cols = ROLLUP_DIMENSIONS.len() + counter_cols.len();
    let placeholders = vec!["?"; total_cols].join(", ");
    let rollup_sql = format!(
        "INSERT INTO request_stats_rollup ({dims_cols}, {}) VALUES ({placeholders}) \
         ON CONFLICT({dims_cols}) DO UPDATE SET {counter_updates}",
        counter_cols.join(", ")
    );
    let latency_placeholders = vec!["?"; ROLLUP_DIMENSIONS.len() + 2].join(", ");
    let latency_sql = format!(
        "INSERT INTO request_stats_latency ({dims_cols}, bucket, count) VALUES ({latency_placeholders}) \
         ON CONFLICT({dims_cols}, bucket) DO UPDATE SET count = count + excluded.count"
    );
    let detail_placeholders = vec!["?"; ROLLUP_DIMENSIONS.len() + 6].join(", ");
    let detail_sql = format!(
        "INSERT INTO request_stats_detail ({dims_cols}, kind, a, b, c, count, requests) \
         VALUES ({detail_placeholders}) \
         ON CONFLICT({dims_cols}, kind, a, b, c) DO UPDATE SET \
         count = count + excluded.count, requests = requests + excluded.requests"
    );

    let mut rollup_stmt = conn.prepare(&rollup_sql)?;
    let mut latency_stmt = conn.prepare(&latency_sql)?;
    let mut detail_stmt = conn.prepare(&detail_sql)?;

    for rec in fresh {
        let hour_epoch = (rec.ts_epoch / HOUR_SECONDS as f64).floor() as i64 * HOUR_SECONDS;
        let is_local = i64::from(rec.provider.is_none() && rec.optimization.is_some());
        let key: RollupKey = (
            hour_epoch,
            is_local,
            rec.provider.clone().unwrap_or_default(),
            rec.resolved_model.clone().unwrap_or_default(),
            rec.requested_model.clone().unwrap_or_default(),
            rec.status.clone(),
            rec.endpoint.clone(),
            rec.key_label.clone().unwrap_or_default(),
            rec.optimization.clone().unwrap_or_default(),
            rec.harness.clone().unwrap_or_default(),
        );
        let tool_calls = rec.tool_call_count.unwrap_or(0);
        let (mut early, mut mid, mut salv) = (0i64, 0i64, 0i64);
        for att in &rec.attempts {
            if let Some(Value::Object(map)) = &att.params {
                early += map
                    .get("early_retries")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                mid += map
                    .get("midstream_recoveries")
                    .and_then(Value::as_i64)
                    .unwrap_or(0);
                salv += map.get("salvages").and_then(Value::as_i64).unwrap_or(0);
            }
        }
        let args: [&dyn ToSql; 34] = [
            &key.0,
            &key.1,
            &key.2,
            &key.3,
            &key.4,
            &key.5,
            &key.6,
            &key.7,
            &key.8,
            &key.9,
            &1i64,
            &rec.tokens_in.unwrap_or(0),
            &rec.tokens_out.unwrap_or(0),
            &rec.cache_read_tokens.unwrap_or(0),
            &rec.cache_write_tokens.unwrap_or(0),
            &i64::from(rec.cache_read_tokens.is_some()),
            &tool_calls,
            &i64::from(tool_calls > 0),
            &i64::from(rec.thinking_chars.unwrap_or(0) > 0),
            &i64::from(rec.route_attempt.unwrap_or(0) > 0),
            &i64::from(rec.route_attempt.is_some()),
            &i64::from(rec.route_diverted_from.is_some()),
            &i64::from(rec.route_diversion.as_deref() == Some("vision_unavailable")),
            &i64::from(rec.route_diversion.as_deref() == Some("vision_described")),
            &i64::from(rec.input_image_count.unwrap_or(0) > 0),
            &rec.duration_ms.unwrap_or(0.0),
            &i64::from(rec.duration_ms.is_some()),
            &rec.ttft_ms.unwrap_or(0.0),
            &i64::from(rec.ttft_ms.is_some()),
            &rec.ttft_winner_ms.unwrap_or(0.0),
            &i64::from(rec.ttft_winner_ms.is_some()),
            &early,
            &mid,
            &salv,
        ];
        rollup_stmt.execute(params_from_iter(args))?;

        if let Some(dur) = rec.duration_ms {
            let bucket = latency_bucket(dur);
            latency_stmt.execute(rusqlite::params![
                key.0, key.1, key.2, key.3, key.4, key.5, key.6, key.7, key.8, key.9, bucket, 1i64
            ])?;
        }

        let mut upsert_detail = |kind: &str, a: &str, b: &str, c: &str, count: i64| -> Result<()> {
            detail_stmt.execute(rusqlite::params![
                key.0, key.1, key.2, key.3, key.4, key.5, key.6, key.7, key.8, key.9, kind, a, b,
                c, count, 1i64
            ])?;
            Ok(())
        };

        if rec.status == "error"
            && let Some(msg) = rec.error_message.as_deref()
        {
            let capped = cap_text(msg, MAX_ERROR_CHARS);
            upsert_detail(DETAIL_ERROR, &capped, "", "", 1)?;
        }

        let prov = rec.provider.as_deref().unwrap_or(UNKNOWN_PROVIDER_KEY);
        let model = rec
            .resolved_model
            .as_deref()
            .unwrap_or(UNKNOWN_PROVIDER_KEY);
        let served_by = format!("{prov}/{model}");

        if rec.route_attempt.unwrap_or(0) > 0
            && let Some(primary) = rec.route_primary_model.as_deref()
        {
            upsert_detail(DETAIL_FALLBACK, primary, &served_by, "", 1)?;
        }

        if let (Some(div_from), Some(div_reason)) = (
            rec.route_diverted_from.as_deref(),
            rec.route_diversion.as_deref(),
        ) {
            upsert_detail(DETAIL_DIVERTED, div_from, div_reason, &served_by, 1)?;
        }

        let mut upstream_counts: BTreeMap<String, i64> = BTreeMap::new();
        for att in &rec.attempts {
            if att.ladder_tries.unwrap_or(0) <= 1 {
                continue;
            }
            if let Some(tries) = att
                .params
                .as_ref()
                .and_then(|p| p.get("ladder"))
                .and_then(|l| l.get("tries"))
                .and_then(Value::as_array)
            {
                for entry in tries {
                    if let Some(status_val) = entry.get("status")
                        && !status_val.is_null()
                    {
                        let status_str = match status_val {
                            Value::String(s) => s.clone(),
                            Value::Number(n) => n.to_string(),
                            other => other.to_string(),
                        };
                        *upstream_counts.entry(status_str).or_insert(0) += 1;
                    }
                }
            }
        }
        for (status_str, count) in upstream_counts {
            upsert_detail(DETAIL_UPSTREAM, &status_str, "", "", count)?;
        }
    }
    Ok(())
}

fn latency_bucket(duration_ms: f64) -> i64 {
    if duration_ms < LATENCY_FLOOR_MS {
        return 0;
    }
    let step = (LATENCY_CEILING_MS / LATENCY_FLOOR_MS).ln() / ((LATENCY_BUCKETS - 2) as f64);
    let idx = 1 + ((duration_ms / LATENCY_FLOOR_MS).ln() / step) as i64;
    idx.clamp(0, (LATENCY_BUCKETS - 1) as i64)
}

fn sweep_orphans(conn: &Connection, removed_ids: &[String]) -> Result<()> {
    for part in removed_ids.chunks(500) {
        let placeholders = vec!["?"; part.len()].join(", ");
        for table in [
            "request_bodies",
            "request_images",
            "request_attempts",
            "request_attempt_skips",
            "request_media",
        ] {
            let sql = format!("DELETE FROM {table} WHERE request_id IN ({placeholders})");
            conn.execute(&sql, params_from_iter(part.iter()))?;
        }
    }
    conn.execute(
        "DELETE FROM body_blobs WHERE NOT EXISTS (SELECT 1 FROM request_bodies WHERE request_bodies.sha = body_blobs.sha) AND NOT EXISTS (SELECT 1 FROM request_bodies WHERE request_bodies.input_sha = body_blobs.sha)",
        [],
    )?;
    conn.execute(
        "DELETE FROM image_blobs WHERE sha NOT IN (SELECT sha FROM request_images WHERE sha IS NOT NULL)",
        [],
    )?;
    conn.execute(
        "DELETE FROM media_blobs WHERE NOT EXISTS (SELECT 1 FROM request_media WHERE request_media.sha256 = media_blobs.sha256)",
        [],
    )?;
    conn.execute(
        "DELETE FROM media_jobs WHERE NOT EXISTS (SELECT 1 FROM requests WHERE requests.id = media_jobs.request_id)",
        [],
    )?;
    conn.execute(
        "DELETE FROM request_values WHERE id NOT IN (SELECT headers_ref FROM requests WHERE headers_ref IS NOT NULL UNION SELECT route_chain_ref FROM requests WHERE route_chain_ref IS NOT NULL UNION SELECT params_ref FROM requests WHERE params_ref IS NOT NULL)",
        [],
    )?;
    conn.execute(
        "DELETE FROM attempt_skip_sets WHERE id NOT IN (SELECT DISTINCT set_id FROM request_attempt_skips)",
        [],
    )?;
    Ok(())
}

fn build_where_clause(filter: &QueryFilter) -> (String, Vec<rusqlite::types::Value>) {
    let mut clauses = Vec::new();
    let mut args = Vec::new();
    if let Some(p) = filter.provider.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("provider = ?");
        args.push(rusqlite::types::Value::Text(p.to_string()));
    }
    if let Some(m) = filter.model.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("(resolved_model = ? OR requested_model = ?)");
        args.push(rusqlite::types::Value::Text(m.to_string()));
        args.push(rusqlite::types::Value::Text(m.to_string()));
    }
    if let Some(s) = filter.status.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("status = ?");
        args.push(rusqlite::types::Value::Text(s.to_string()));
    }
    if let Some(e) = filter.endpoint.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("endpoint = ?");
        args.push(rusqlite::types::Value::Text(e.to_string()));
    }
    if let Some(h) = filter.harness.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("harness = ?");
        args.push(rusqlite::types::Value::Text(h.to_string()));
    }
    if let Some(k) = filter.key.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("key_label = ?");
        args.push(rusqlite::types::Value::Text(k.to_string()));
    }
    if let Some(loc) = filter.local.as_deref().filter(|s| !s.is_empty()) {
        match loc.trim().to_ascii_lowercase().as_str() {
            "hide" => clauses.push("COALESCE(is_local, 0) = 0"),
            "only" => clauses.push("COALESCE(is_local, 0) = 1"),
            _ => {}
        }
    }
    if let Some(sess) = filter.session.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("session_id = ?");
        args.push(rusqlite::types::Value::Text(sess.to_string()));
    }
    if let Some(dir) = filter.folder.as_deref().filter(|s| !s.is_empty()) {
        clauses.push("project_dir = ?");
        args.push(rusqlite::types::Value::Text(dir.to_string()));
    }
    if let Some(since) = filter.since {
        clauses.push("ts_epoch >= ?");
        args.push(rusqlite::types::Value::Real(since));
    }
    if let Some(until) = filter.until {
        clauses.push("ts_epoch <= ?");
        args.push(rusqlite::types::Value::Real(until));
    }
    let where_sql = if clauses.is_empty() {
        String::new()
    } else {
        format!(" WHERE {}", clauses.join(" AND "))
    };
    (where_sql, args)
}

fn classify_cancelled(
    status: &str,
    ttft_ms: Option<f64>,
    duration_ms: Option<f64>,
    output_chars: Option<i64>,
    thinking_chars: Option<i64>,
) -> Option<String> {
    if status != "cancelled" {
        return None;
    }
    let content = output_chars.unwrap_or(0) + thinking_chars.unwrap_or(0);
    if content > 0 {
        return Some("stopped_mid_answer".to_string());
    }
    let Some(ttft) = ttft_ms else {
        return Some("client_gave_up_waiting".to_string());
    };
    if let Some(dur) = duration_ms
        && dur > 0.0
        && ttft >= 0.95 * dur
    {
        return Some("client_gave_up_waiting".to_string());
    }
    Some("committed_then_silent".to_string())
}

fn classify_success(
    status: &str,
    output_chars: Option<i64>,
    tool_call_count: Option<i64>,
    thinking_chars: Option<i64>,
    reasoning_tokens: Option<i64>,
    tokens_out: Option<i64>,
    optimization: Option<&str>,
) -> Option<String> {
    if status != "success"
        || output_chars.unwrap_or(0) != 0
        || tool_call_count.unwrap_or(0) != 0
        || optimization.is_some()
    {
        return None;
    }
    if thinking_chars.unwrap_or(0) > 0 || reasoning_tokens.unwrap_or(0) > 0 {
        return Some("thought_only".to_string());
    }
    if tokens_out.unwrap_or(0) == 0 {
        return Some("empty".to_string());
    }
    None
}

fn cap_text(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        text.chars().take(max_chars).collect()
    }
}

fn parse_json_opt(raw: &str) -> Option<Value> {
    serde_json::from_str::<Value>(raw).ok()
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn now_epoch_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn civil_from_days(days_since_epoch: i64) -> (i64, u32, u32) {
    let z = days_since_epoch + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

pub fn format_utc_day(ts_epoch: f64) -> String {
    let secs = ts_epoch.floor() as i64;
    let days = secs.div_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02}")
}

pub fn format_utc_iso(ts_epoch: f64) -> String {
    let whole_secs = ts_epoch.floor() as i64;
    let micros = ((ts_epoch - whole_secs as f64) * 1_000_000.0).round() as i64;
    let (secs, micros) = if micros >= 1_000_000 {
        (whole_secs + 1, micros - 1_000_000)
    } else if micros < 0 {
        (whole_secs - 1, micros + 1_000_000)
    } else {
        (whole_secs, micros)
    };
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (year, month, day) = civil_from_days(days);
    if micros > 0 {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}.{micros:06}+00:00")
    } else {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{min:02}:{sec:02}+00:00")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::LOG_TABLES;

    #[test]
    fn creates_all_22_tables_and_roundtrips_compressed_request_and_dict() {
        let dir =
            std::env::temp_dir().join(format!("mcc-sqlite-store-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let db_path = dir.join("requests.db");

        let store = RequestLogStore::open(&db_path).expect("open store");
        let inv = store.schema_inventory().expect("inventory");
        for table in LOG_TABLES {
            assert!(
                inv.tables.contains_key(table),
                "missing table {table} in schema inventory"
            );
        }
        assert_eq!(inv.tables["requests"].len(), 78);

        let mut batch = Vec::new();
        for idx in 0..16 {
            batch.push(RequestRecord {
                id: format!("req-{idx}"),
                ts_epoch: 1_760_000_000.5 + idx as f64,
                endpoint: "/v1/messages".to_string(),
                protocol: "anthropic".to_string(),
                provider: Some("anthropic".to_string()),
                resolved_model: Some("claude-sonnet-4-5".to_string()),
                input_text: Some(
                    format!("Explain Rust ownership cleanly in workspace item #{idx}. ").repeat(10),
                ),
                output_text: Some(
                    format!("Ownership #{idx} guarantees memory safety without GC. ").repeat(8),
                ),
                thinking_text: Some(format!("Think step by step #{idx}.").repeat(4)),
                tool_calls: Some(serde_json::json!([{"name": "read_file", "path": "src/lib.rs"}])),
                tool_call_count: Some(1),
                tokens_in: Some(120),
                tokens_out: Some(45),
                duration_ms: Some(420.0),
                headers: Some(serde_json::json!({"user-agent": "claude-code/2.0"})),
                params: Some(serde_json::json!({"temperature": 0.2})),
                harness: Some("claude-code".to_string()),
                tools: vec![serde_json::json!({"name": "read_file", "description": "Read a file"})],
                attempts: vec![
                    RouteAttemptInput {
                        attempt: 0,
                        provider: Some("openai".to_string()),
                        model_ref: Some("openai/gpt-4o".to_string()),
                        outcome: "skipped".to_string(),
                        error_kind: Some("benched".to_string()),
                        error_message: Some("paused".to_string()),
                        key_index: Some(0),
                        key_label: Some("sk-1...abcd".to_string()),
                        ..RouteAttemptInput::default()
                    },
                    RouteAttemptInput {
                        attempt: 1,
                        provider: Some("anthropic".to_string()),
                        model_ref: Some("anthropic/claude-sonnet-4-5".to_string()),
                        outcome: "succeeded".to_string(),
                        duration_ms: Some(410.0),
                        wire_body: Some(
                            format!(
                                r#"{{"model":"claude-sonnet-4-5","messages":[{{"role":"user","content":"Explain Rust ownership #{idx}"}}]}}"#
                            )
                            .repeat(4),
                        ),
                        reasoning_emitted: Some(true),
                        key_index: Some(0),
                        key_label: Some("sk-1...abcd".to_string()),
                        ..RouteAttemptInput::default()
                    },
                ],
                ..RequestRecord::default()
            });
        }

        store.insert_batch(&batch).expect("insert batch");
        let detail = store
            .get_request("req-1")
            .expect("get request")
            .expect("found");
        assert_eq!(detail.input_text, batch[1].input_text);
        assert_eq!(detail.output_text, batch[1].output_text);
        assert_eq!(detail.thinking_text, batch[1].thinking_text);
        assert!(detail.tool_catalogue_sha.is_some());
        assert_eq!(detail.attempts.len(), 2);
        assert_eq!(detail.attempts[0].outcome, "skipped");
        assert_eq!(detail.attempts[1].outcome, "succeeded");
        assert!(detail.attempts[1].wire_body_text.is_some());

        let totals = store.totals_rows().expect("totals");
        assert_eq!(totals.len(), 1);
        assert_eq!(totals[0].requests, 16);
        assert_eq!(totals[0].tokens_in, 16 * 120);

        let dict_id = store
            .train_dictionary(DictKind::Prompt, 64)
            .expect("train prompt dict");
        assert!(dict_id.is_some());
        let wire_dict_id = store
            .train_dictionary(DictKind::Wire, 64)
            .expect("train wire dict");
        assert!(wire_dict_id.is_some());

        let session_id = store
            .open_server_session(
                1234,
                Some("127.0.0.1"),
                Some(8083),
                Some(true),
                Some("8.0.0"),
            )
            .expect("open session");
        assert!(session_id > 0);

        let pruned = store.prune_keep_newest(0).expect("prune");
        assert_eq!(pruned, 16);
        let totals_after = store.totals_rows().expect("totals survive prune");
        assert_eq!(totals_after.len(), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolves_chunked_prompt_envelope_from_search_db() {
        use crate::search::extract_search_units;
        use crate::zstd_codec::{encode_chunk_envelope, pack_input_blob, sha256_hex};

        let dir =
            std::env::temp_dir().join(format!("mcc-sqlite-chunked-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let db_path = dir.join("requests.db");

        let store = RequestLogStore::open(&db_path).expect("open store");
        let prompt = "Line A\nLine B\nChunked prompt payload from search store!\n";
        let packed = pack_input_blob(Some(prompt)).expect("pack input");
        let sha_hex = sha256_hex(&packed);
        let unit = extract_search_units(&packed).expect("units");

        let mut search = RequestSearchStore::open_for_log(&db_path).expect("open search");
        search
            .add_blobs(std::slice::from_ref(&unit))
            .expect("add blob");
        let cids: Vec<u64> = search
            .unit_chunk_ids(&unit.sha, 0)
            .expect("unit chunks")
            .expect("present")
            .into_iter()
            .map(u64::from)
            .collect();
        let envelope = encode_chunk_envelope(&cids, prompt.as_bytes());
        drop(search);

        let conn = Connection::open(&db_path).expect("open raw");
        conn.execute(
            "INSERT INTO requests (id, ts_epoch, ts_iso, endpoint, protocol, status, is_local) VALUES ('c1', 1760000000.0, '2025-10-10T00:00:00+00:00', '/v1/messages', 'anthropic', 'success', 0)",
            [],
        )
        .expect("insert request");
        conn.execute(
            "INSERT INTO body_blobs (sha, dict_id, payload) VALUES (?1, ?2, ?3)",
            rusqlite::params![sha_hex, CHUNKED_DICT_ID, envelope],
        )
        .expect("insert chunked blob");
        conn.execute(
            "INSERT INTO request_bodies (request_id, sha, input_sha) VALUES ('c1', NULL, ?1)",
            [&sha_hex],
        )
        .expect("insert link");
        drop(conn);

        let row = store.get_request("c1").expect("get").expect("found");
        assert_eq!(row.input_text.as_deref(), Some(prompt));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn accumulate_rollup_writes_request_stats_detail_parity() {
        let dir =
            std::env::temp_dir().join(format!("mcc-sqlite-detail-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let db_path = dir.join("requests.db");
        let store = RequestLogStore::open(&db_path).expect("open store");

        let long_err = "E".repeat(MAX_ERROR_CHARS + 200);
        let batch = vec![
            RequestRecord {
                id: "err-1".to_string(),
                ts_epoch: 1_760_000_010.0,
                status: "error".to_string(),
                error_message: Some(long_err),
                ..RequestRecord::default()
            },
            RequestRecord {
                id: "fb-div-up-1".to_string(),
                ts_epoch: 1_760_000_020.0,
                status: "success".to_string(),
                provider: Some("openrouter".to_string()),
                resolved_model: Some("claude-sonnet".to_string()),
                route_attempt: Some(1),
                route_primary_model: Some("anthropic/claude-opus".to_string()),
                route_diverted_from: Some("deepseek/deepseek-chat".to_string()),
                route_diversion: Some("vision_unavailable".to_string()),
                attempts: vec![RouteAttemptInput {
                    attempt: 1,
                    outcome: "succeeded".to_string(),
                    ladder_tries: Some(3),
                    params: Some(serde_json::json!({
                        "ladder": {
                            "tries": [
                                {"status": 429},
                                {"status": 429},
                                {"status": 200}
                            ]
                        }
                    })),
                    ..RouteAttemptInput::default()
                }],
                ..RequestRecord::default()
            },
            RequestRecord {
                id: "fb-unknown-1".to_string(),
                ts_epoch: 1_760_000_030.0,
                status: "success".to_string(),
                provider: None,
                resolved_model: None,
                route_attempt: Some(2),
                route_primary_model: Some("openai/gpt-5".to_string()),
                ..RequestRecord::default()
            },
        ];

        store.insert_batch(&batch).expect("insert batch");

        let conn = Connection::open(&db_path).expect("open conn");
        let mut stmt = conn
            .prepare(
                "SELECT kind, a, b, c, SUM(count), SUM(requests) \
                 FROM request_stats_detail \
                 GROUP BY kind, a, b, c \
                 ORDER BY kind, a, b, c",
            )
            .expect("prepare");
        let rows: Vec<(String, String, String, String, i64, i64)> = stmt
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                ))
            })
            .expect("query")
            .map(|r| r.expect("row"))
            .collect();

        assert!(rows.contains(&(
            DETAIL_DIVERTED.to_string(),
            "deepseek/deepseek-chat".to_string(),
            "vision_unavailable".to_string(),
            "openrouter/claude-sonnet".to_string(),
            1,
            1,
        )));
        assert!(rows.contains(&(
            DETAIL_ERROR.to_string(),
            "E".repeat(MAX_ERROR_CHARS),
            String::new(),
            String::new(),
            1,
            1,
        )));
        assert!(rows.contains(&(
            DETAIL_FALLBACK.to_string(),
            "anthropic/claude-opus".to_string(),
            "openrouter/claude-sonnet".to_string(),
            String::new(),
            1,
            1,
        )));
        assert!(rows.contains(&(
            DETAIL_FALLBACK.to_string(),
            "openai/gpt-5".to_string(),
            "(unknown)/(unknown)".to_string(),
            String::new(),
            1,
            1,
        )));
        assert!(rows.contains(&(
            DETAIL_UPSTREAM.to_string(),
            "429".to_string(),
            String::new(),
            String::new(),
            2,
            1,
        )));
        assert!(rows.contains(&(
            DETAIL_UPSTREAM.to_string(),
            "200".to_string(),
            String::new(),
            String::new(),
            1,
            1,
        )));

        drop(stmt);
        drop(conn);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn maybe_refresh_dictionaries_thresholds_and_chunk_conversion() {
        use crate::search::extract_search_units;

        let dir =
            std::env::temp_dir().join(format!("mcc-sqlite-refresh-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let db_path = dir.join("requests.db");

        let store = RequestLogStore::open(&db_path).expect("open store");
        let now = now_epoch_f64();

        // Fewer than BODY_DICT_MIN_SAMPLES (256) -> no auto dictionary trained
        let small_batch: Vec<RequestRecord> = (0..10)
            .map(|i| RequestRecord {
                id: format!("small-{i}"),
                ts_epoch: now - (i as f64),
                input_text: Some(format!("Prompt sample #{i} ").repeat(20)),
                output_text: Some(format!("Reply sample #{i} ").repeat(10)),
                ..RequestRecord::default()
            })
            .collect();
        store.insert_batch(&small_batch).expect("insert small");
        let trained_none = store
            .maybe_refresh_dictionaries()
            .expect("refresh check small");
        assert!(trained_none.is_empty());

        // Large prompt indexed in search db -> converts to CHUNKED_DICT_ID when envelope is smaller
        let big_prompt = (0..200)
            .map(|i| format!("Line {i:04}: repeated prompt payload line for chunking parity.\n"))
            .collect::<String>();
        let big_rec = RequestRecord {
            id: "big-chunk-1".to_string(),
            ts_epoch: now,
            input_text: Some(big_prompt.clone()),
            ..RequestRecord::default()
        };
        store.insert_batch(&[big_rec]).expect("insert big");
        let packed = pack_input_blob(Some(&big_prompt)).expect("pack");
        let unit = extract_search_units(&packed).expect("units");
        let mut search = RequestSearchStore::open_for_log(&db_path).expect("search open");
        search.add_blobs(&[unit]).expect("add blobs");
        drop(search);

        let converted = store
            .convert_prompt_blobs_to_chunks(50)
            .expect("convert chunks");
        assert_eq!(converted, 1);
        let row = store
            .get_request("big-chunk-1")
            .expect("get")
            .expect("present");
        assert_eq!(row.input_text.as_deref(), Some(big_prompt.as_str()));

        // Seed 260 distinct prompts -> meets BODY_DICT_MIN_SAMPLES (256)
        let large_batch: Vec<RequestRecord> = (0..BODY_DICT_MIN_SAMPLES + 4)
            .map(|i| RequestRecord {
                id: format!("large-{i}"),
                ts_epoch: now - (i as f64),
                input_text: Some(format!("Dictionary training prompt #{i} for zstd ").repeat(6)),
                output_text: Some(format!("Dictionary training output #{i} for zstd ").repeat(6)),
                ..RequestRecord::default()
            })
            .collect();
        store.insert_batch(&large_batch).expect("insert large");
        let trained = store
            .maybe_refresh_dictionaries()
            .expect("refresh check large");
        assert!(trained.iter().any(|(k, _)| *k == DictKind::Prompt));
        assert!(trained.iter().any(|(k, _)| *k == DictKind::Rest));

        // Second immediate call is NOT due (newly created < 14 days ago)
        let trained_again = store.maybe_refresh_dictionaries().expect("not due yet");
        assert!(trained_again.is_empty());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
