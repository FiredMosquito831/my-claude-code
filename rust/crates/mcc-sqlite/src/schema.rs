use std::collections::HashSet;
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::Connection;

pub const MAX_TEXT_CHARS: usize = 50_000;
pub const MAX_ERROR_CHARS: usize = 2_000;
pub const LIST_BODY_PREVIEW_CHARS: usize = 4_096;

pub const BODY_COMPRESSION_LEVEL: i32 = 9;
pub const BODY_DICT_SIZE: usize = 110 * 1024;
pub const WIRE_DICT_SIZE: usize = 64 * 1024;
pub const BODY_DICT_MIN_SAMPLES: usize = 256;
pub const BODY_DICT_TRAINING_SAMPLES: usize = 1_024;
pub const DICT_REFRESH_AGE_SECONDS: f64 = 14.0 * 86_400.0;
pub const DICT_REFRESH_MIN_SAMPLES: usize = 1_024;
pub const DICT_REFRESH_CHECK_INSERTS: usize = 100;
pub const CHUNKS_STEP_BLOBS: usize = 200;

pub const DICT_KIND_PROMPT: &str = "prompt";
pub const DICT_KIND_REST: &str = "rest";
pub const DICT_KIND_WIRE: &str = "wire";

pub const UNKNOWN_PROVIDER_KEY: &str = "(unknown)";
pub const DETAIL_ERROR: &str = "error";
pub const DETAIL_FALLBACK: &str = "fallback";
pub const DETAIL_DIVERTED: &str = "diverted";
pub const DETAIL_UPSTREAM: &str = "upstream";
pub const ROLLUP_BACKFILL_META_KEY: &str = "rollup_backfilled_at_v2";
pub const TOTALS_BACKFILL_META_KEY: &str = "totals_backfilled_at";

pub const WIRE_ENVELOPE_V1: u8 = 1;
pub const CHUNKED_DICT_ID: i64 = -1;
pub const CHUNK_ENVELOPE_V1: u8 = 0xC1;
pub const CHUNK_CHECK_BYTES: usize = 8;
pub const VALUE_DIGEST_BYTES: usize = 8;

pub const SEARCH_INDEX_SCHEMA_VERSION: i64 = 1;
pub const SEARCH_SCHEMA: &str = "mcc_search";
pub const SEARCH_FIELDS: [&str; 4] = ["i", "o", "t", "c"];
pub const CHUNK_MIN_BYTES: usize = 1024;
pub const CHUNK_DIVISOR: u32 = 16;
pub const CHUNK_MAX_BYTES: usize = 64 * 1024;
pub const FLAG_TESTED: i64 = 1;
pub const CHUNK_LEVEL: i32 = 3;
pub const CHUNK_DICT_SIZE: usize = 110 * 1024;
pub const CHUNK_DICT_MIN_SAMPLES: usize = 4_096;
pub const CHUNK_DIGEST_BYTES: usize = 16;

pub const LATENCY_BUCKETS: usize = 64;
pub const LATENCY_FLOOR_MS: f64 = 1.0;
pub const LATENCY_CEILING_MS: f64 = 1_800_000.0;
pub const HOUR_SECONDS: i64 = 3_600;

pub const MMAP_HEADROOM: f64 = 1.25;
pub const MMAP_MAX_BYTES: u64 = 1 << 30;
pub const SEARCH_WAL_LIMIT_BYTES: i64 = 64 * 1024 * 1024;

pub const LOG_TABLES: [&str; 22] = [
    "requests",
    "request_totals",
    "server_sessions",
    "request_log_meta",
    "request_stats_rollup",
    "request_stats_latency",
    "request_stats_detail",
    "body_blobs",
    "request_bodies",
    "body_dictionaries",
    "wire_dictionaries",
    "request_values",
    "attempt_skip_sets",
    "request_attempt_skips",
    "image_blobs",
    "request_images",
    "media_blobs",
    "request_media",
    "media_jobs",
    "request_attempts",
    "tool_schemas",
    "tool_catalogues",
];

pub const REQUEST_INSERT_COLUMNS: [&str; 78] = [
    "id",
    "ts_epoch",
    "ts_iso",
    "endpoint",
    "protocol",
    "requested_model",
    "provider",
    "resolved_model",
    "stream",
    "input_text",
    "output_text",
    "input_sha256",
    "output_sha256",
    "input_chars",
    "output_chars",
    "reasoning",
    "requested_reasoning",
    "reasoning_adaptation",
    "reasoning_adaptation_kind",
    "params",
    "tokens_in",
    "tokens_out",
    "cache_read_tokens",
    "cache_write_tokens",
    "ttft_ms",
    "duration_ms",
    "status",
    "error_kind",
    "error_message",
    "headers",
    "key_index",
    "key_label",
    "thinking_text",
    "thinking_chars",
    "tool_calls",
    "tool_call_count",
    "route_attempt",
    "route_primary_model",
    "route_chain",
    "route_diverted_from",
    "route_diversion",
    "input_image_count",
    "image_delivery",
    "optimization",
    "optimization_tokens_saved",
    "is_local",
    "harness",
    "adapter_tokens_in",
    "adapter_tokens_out",
    "est_tokens_in",
    "est_image_tokens",
    "image_bytes_in",
    "image_bytes_out",
    "cost_usd",
    "cost_source",
    "ttft_winner_ms",
    "reasoning_tokens",
    "tool_catalogue_sha",
    "session_id",
    "agent_id",
    "parent_session_id",
    "project_dir",
    "origin_source",
    "keepalive_frames",
    "media_operation",
    "output_image_count",
    "media_bytes_out",
    "media_sha_out",
    "output_audio_seconds",
    "input_audio_seconds",
    "media_job_id",
    "output_video_seconds",
    "credential_event",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "headers_ref",
    "route_chain_ref",
    "params_ref",
];

pub const ATTEMPT_INSERT_COLUMNS: [&str; 24] = [
    "request_id",
    "attempt",
    "provider",
    "model_ref",
    "outcome",
    "error_kind",
    "error_message",
    "duration_ms",
    "params",
    "wire_body",
    "reasoning_emitted",
    "key_index",
    "key_label",
    "ladder_tries",
    "tokens_in",
    "tokens_out",
    "cost_usd",
    "cost_source",
    "ts_epoch",
    "ttft_ms",
    "first_reasoning_ms",
    "proxy_label",
    "gen_first_ms",
    "gen_last_ms",
];

pub const ROLLUP_DIMENSIONS: [&str; 10] = [
    "hour_epoch",
    "is_local",
    "provider",
    "resolved_model",
    "requested_model",
    "status",
    "endpoint",
    "key_label",
    "optimization",
    "harness",
];

pub const ROLLUP_COUNTERS: [(&str, &str); 24] = [
    ("requests", "INTEGER"),
    ("tokens_in", "INTEGER"),
    ("tokens_out", "INTEGER"),
    ("cache_read_tokens", "INTEGER"),
    ("cache_write_tokens", "INTEGER"),
    ("cache_reported", "INTEGER"),
    ("tool_calls", "INTEGER"),
    ("turns_with_tools", "INTEGER"),
    ("turns_with_reasoning", "INTEGER"),
    ("served_by_fallback", "INTEGER"),
    ("route_reported", "INTEGER"),
    ("diverted", "INTEGER"),
    ("vision_unavailable", "INTEGER"),
    ("vision_described", "INTEGER"),
    ("with_images", "INTEGER"),
    ("duration_sum", "REAL"),
    ("duration_count", "INTEGER"),
    ("ttft_sum", "REAL"),
    ("ttft_count", "INTEGER"),
    ("ttft_winner_sum", "REAL"),
    ("ttft_winner_count", "INTEGER"),
    ("early_retries", "INTEGER"),
    ("midstream_recoveries", "INTEGER"),
    ("salvages", "INTEGER"),
];

pub const TOTALS_COUNTERS: [&str; 11] = [
    "requests",
    "success",
    "error",
    "cancelled",
    "tokens_in",
    "tokens_out",
    "cache_read_tokens",
    "cache_write_tokens",
    "tool_calls",
    "served_by_fallback",
    "diverted",
];

const REQUESTS_BASE_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS requests (
    id TEXT PRIMARY KEY,
    ts_epoch REAL NOT NULL,
    ts_iso TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    protocol TEXT NOT NULL,
    requested_model TEXT,
    provider TEXT,
    resolved_model TEXT,
    route_attempt INTEGER,
    route_primary_model TEXT,
    route_chain TEXT,
    route_diverted_from TEXT,
    route_diversion TEXT,
    stream INTEGER NOT NULL DEFAULT 0,
    input_text TEXT,
    output_text TEXT,
    input_sha256 TEXT,
    output_sha256 TEXT,
    input_chars INTEGER,
    output_chars INTEGER,
    reasoning TEXT,
    requested_reasoning TEXT,
    params TEXT,
    tokens_in INTEGER,
    tokens_out INTEGER,
    ttft_ms REAL,
    duration_ms REAL,
    status TEXT NOT NULL,
    error_kind TEXT,
    error_message TEXT,
    headers TEXT,
    key_index INTEGER,
    key_label TEXT,
    thinking_text TEXT,
    thinking_chars INTEGER,
    tool_calls TEXT,
    tool_call_count INTEGER,
    optimization TEXT,
    optimization_tokens_saved INTEGER,
    input_image_count INTEGER,
    image_delivery TEXT,
    harness TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_ts ON requests(ts_epoch);
CREATE INDEX IF NOT EXISTS idx_requests_status ON requests(status);
CREATE INDEX IF NOT EXISTS idx_requests_provider ON requests(provider);
CREATE INDEX IF NOT EXISTS idx_requests_model ON requests(resolved_model);
"#;

const TOTALS_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS request_totals (
    day TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    success INTEGER NOT NULL DEFAULT 0,
    error INTEGER NOT NULL DEFAULT 0,
    cancelled INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    served_by_fallback INTEGER NOT NULL DEFAULT 0,
    diverted INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (day, provider, model)
);
CREATE TABLE IF NOT EXISTS server_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at REAL NOT NULL,
    last_seen_at REAL NOT NULL,
    pid INTEGER,
    host TEXT,
    port INTEGER,
    listening INTEGER,
    version TEXT
);
CREATE INDEX IF NOT EXISTS idx_server_sessions_started
    ON server_sessions(started_at);
CREATE TABLE IF NOT EXISTS request_log_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"#;

const ROLLUP_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS request_stats_rollup (
    hour_epoch INTEGER NOT NULL,
    is_local INTEGER NOT NULL,
    provider TEXT NOT NULL,
    resolved_model TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    status TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    key_label TEXT NOT NULL,
    optimization TEXT NOT NULL,
    harness TEXT NOT NULL,
    requests INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    cache_reported INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    turns_with_tools INTEGER NOT NULL DEFAULT 0,
    turns_with_reasoning INTEGER NOT NULL DEFAULT 0,
    served_by_fallback INTEGER NOT NULL DEFAULT 0,
    route_reported INTEGER NOT NULL DEFAULT 0,
    diverted INTEGER NOT NULL DEFAULT 0,
    vision_unavailable INTEGER NOT NULL DEFAULT 0,
    vision_described INTEGER NOT NULL DEFAULT 0,
    with_images INTEGER NOT NULL DEFAULT 0,
    duration_sum REAL NOT NULL DEFAULT 0,
    duration_count INTEGER NOT NULL DEFAULT 0,
    ttft_sum REAL NOT NULL DEFAULT 0,
    ttft_count INTEGER NOT NULL DEFAULT 0,
    ttft_winner_sum REAL NOT NULL DEFAULT 0,
    ttft_winner_count INTEGER NOT NULL DEFAULT 0,
    early_retries INTEGER NOT NULL DEFAULT 0,
    midstream_recoveries INTEGER NOT NULL DEFAULT 0,
    salvages INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (hour_epoch, is_local, provider, resolved_model, requested_model, status, endpoint, key_label, optimization, harness)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS request_stats_latency (
    hour_epoch INTEGER NOT NULL,
    is_local INTEGER NOT NULL,
    provider TEXT NOT NULL,
    resolved_model TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    status TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    key_label TEXT NOT NULL,
    optimization TEXT NOT NULL,
    harness TEXT NOT NULL,
    bucket INTEGER NOT NULL,
    count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (hour_epoch, is_local, provider, resolved_model, requested_model, status, endpoint, key_label, optimization, harness, bucket)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS request_stats_detail (
    hour_epoch INTEGER NOT NULL,
    is_local INTEGER NOT NULL,
    provider TEXT NOT NULL,
    resolved_model TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    status TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    key_label TEXT NOT NULL,
    optimization TEXT NOT NULL,
    harness TEXT NOT NULL,
    kind TEXT NOT NULL,
    a TEXT NOT NULL DEFAULT '',
    b TEXT NOT NULL DEFAULT '',
    c TEXT NOT NULL DEFAULT '',
    count INTEGER NOT NULL DEFAULT 0,
    requests INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (hour_epoch, is_local, provider, resolved_model, requested_model, status, endpoint, key_label, optimization, harness, kind, a, b, c)
) WITHOUT ROWID;
"#;

const BODIES_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS body_blobs (
    sha TEXT PRIMARY KEY,
    dict_id INTEGER,
    payload BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS request_bodies (
    request_id TEXT PRIMARY KEY,
    sha TEXT,
    input_sha TEXT
);
CREATE TABLE IF NOT EXISTS body_dictionaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    content BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS wire_dictionaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    content BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS request_values (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest BLOB NOT NULL,
    value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_request_values_digest_v1
    ON request_values(digest);
CREATE TABLE IF NOT EXISTS attempt_skip_sets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest BLOB NOT NULL,
    attempts TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempt_skip_sets_digest_v1
    ON attempt_skip_sets(digest);
CREATE TABLE IF NOT EXISTS request_attempt_skips (
    request_id TEXT PRIMARY KEY,
    set_id INTEGER NOT NULL,
    ts_epoch REAL,
    key_index INTEGER,
    key_label TEXT
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS image_blobs (
    sha TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    media_type TEXT,
    source_bytes INTEGER,
    width INTEGER,
    height INTEGER,
    thumbnail_media_type TEXT,
    thumbnail BLOB,
    description TEXT,
    described_by TEXT,
    described_at REAL,
    sent_width INTEGER,
    sent_height INTEGER
);
CREATE TABLE IF NOT EXISTS request_images (
    request_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    sha TEXT NOT NULL,
    PRIMARY KEY (request_id, position)
);
CREATE TABLE IF NOT EXISTS media_blobs (
    sha256 TEXT PRIMARY KEY,
    mime TEXT,
    bytes INTEGER,
    created_at REAL,
    stored INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS request_media (
    request_id TEXT NOT NULL,
    direction TEXT NOT NULL,
    idx INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    PRIMARY KEY (request_id, direction, idx)
);
CREATE TABLE IF NOT EXISTS media_jobs (
    job_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    requested_model TEXT,
    upstream_id TEXT NOT NULL,
    key_index INTEGER,
    key_fingerprint TEXT,
    key_label TEXT,
    proxy_label TEXT,
    status TEXT,
    status_raw TEXT,
    progress INTEGER,
    seconds REAL,
    size TEXT,
    prompt TEXT,
    error TEXT,
    usage_json TEXT,
    created_at REAL NOT NULL,
    updated_at REAL,
    completed_at REAL,
    content_sha TEXT,
    content_bytes INTEGER,
    content_mime TEXT,
    row_seconds_written INTEGER NOT NULL DEFAULT 0,
    job_dialect TEXT,
    poll_url TEXT,
    content_url TEXT,
    operation TEXT DEFAULT 'video_create'
);
CREATE INDEX IF NOT EXISTS idx_media_jobs_created ON media_jobs(created_at);
CREATE TABLE IF NOT EXISTS request_attempts (
    request_id TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    provider TEXT,
    model_ref TEXT,
    outcome TEXT NOT NULL,
    error_kind TEXT,
    error_message TEXT,
    duration_ms REAL,
    params TEXT,
    wire_body TEXT,
    reasoning_emitted INTEGER,
    ladder_tries INTEGER,
    tokens_in INTEGER,
    tokens_out INTEGER,
    PRIMARY KEY (request_id, attempt)
);
CREATE TABLE IF NOT EXISTS tool_schemas (
    sha BLOB PRIMARY KEY,
    name TEXT NOT NULL,
    definition TEXT
);
CREATE INDEX IF NOT EXISTS idx_tool_schemas_name ON tool_schemas(name);
CREATE TABLE IF NOT EXISTS tool_catalogues (
    sha BLOB PRIMARY KEY,
    tool_count INTEGER NOT NULL,
    member_shas BLOB NOT NULL,
    first_seen REAL,
    last_seen REAL,
    seen INTEGER NOT NULL DEFAULT 0
);
"#;

const REQUEST_ADDED_COLUMNS: [(&str, &str); 53] = [
    (
        "key_index",
        "ALTER TABLE requests ADD COLUMN key_index INTEGER",
    ),
    (
        "key_label",
        "ALTER TABLE requests ADD COLUMN key_label TEXT",
    ),
    (
        "cache_read_tokens",
        "ALTER TABLE requests ADD COLUMN cache_read_tokens INTEGER",
    ),
    (
        "cache_write_tokens",
        "ALTER TABLE requests ADD COLUMN cache_write_tokens INTEGER",
    ),
    (
        "thinking_text",
        "ALTER TABLE requests ADD COLUMN thinking_text TEXT",
    ),
    (
        "thinking_chars",
        "ALTER TABLE requests ADD COLUMN thinking_chars INTEGER",
    ),
    (
        "tool_calls",
        "ALTER TABLE requests ADD COLUMN tool_calls TEXT",
    ),
    (
        "tool_call_count",
        "ALTER TABLE requests ADD COLUMN tool_call_count INTEGER",
    ),
    (
        "route_attempt",
        "ALTER TABLE requests ADD COLUMN route_attempt INTEGER",
    ),
    (
        "route_primary_model",
        "ALTER TABLE requests ADD COLUMN route_primary_model TEXT",
    ),
    (
        "route_chain",
        "ALTER TABLE requests ADD COLUMN route_chain TEXT",
    ),
    (
        "route_diverted_from",
        "ALTER TABLE requests ADD COLUMN route_diverted_from TEXT",
    ),
    (
        "route_diversion",
        "ALTER TABLE requests ADD COLUMN route_diversion TEXT",
    ),
    (
        "input_image_count",
        "ALTER TABLE requests ADD COLUMN input_image_count INTEGER",
    ),
    (
        "image_delivery",
        "ALTER TABLE requests ADD COLUMN image_delivery TEXT",
    ),
    (
        "requested_reasoning",
        "ALTER TABLE requests ADD COLUMN requested_reasoning TEXT",
    ),
    (
        "reasoning_adaptation",
        "ALTER TABLE requests ADD COLUMN reasoning_adaptation TEXT",
    ),
    (
        "reasoning_adaptation_kind",
        "ALTER TABLE requests ADD COLUMN reasoning_adaptation_kind TEXT",
    ),
    (
        "optimization",
        "ALTER TABLE requests ADD COLUMN optimization TEXT",
    ),
    (
        "optimization_tokens_saved",
        "ALTER TABLE requests ADD COLUMN optimization_tokens_saved INTEGER",
    ),
    (
        "is_local",
        "ALTER TABLE requests ADD COLUMN is_local INTEGER NOT NULL DEFAULT 0",
    ),
    ("harness", "ALTER TABLE requests ADD COLUMN harness TEXT"),
    (
        "adapter_tokens_in",
        "ALTER TABLE requests ADD COLUMN adapter_tokens_in INTEGER",
    ),
    (
        "adapter_tokens_out",
        "ALTER TABLE requests ADD COLUMN adapter_tokens_out INTEGER",
    ),
    (
        "est_tokens_in",
        "ALTER TABLE requests ADD COLUMN est_tokens_in INTEGER",
    ),
    (
        "est_image_tokens",
        "ALTER TABLE requests ADD COLUMN est_image_tokens INTEGER",
    ),
    (
        "image_bytes_in",
        "ALTER TABLE requests ADD COLUMN image_bytes_in INTEGER",
    ),
    (
        "image_bytes_out",
        "ALTER TABLE requests ADD COLUMN image_bytes_out INTEGER",
    ),
    ("cost_usd", "ALTER TABLE requests ADD COLUMN cost_usd REAL"),
    (
        "cost_source",
        "ALTER TABLE requests ADD COLUMN cost_source TEXT",
    ),
    (
        "ttft_winner_ms",
        "ALTER TABLE requests ADD COLUMN ttft_winner_ms REAL",
    ),
    (
        "reasoning_tokens",
        "ALTER TABLE requests ADD COLUMN reasoning_tokens INTEGER",
    ),
    (
        "tool_catalogue_sha",
        "ALTER TABLE requests ADD COLUMN tool_catalogue_sha BLOB",
    ),
    (
        "session_id",
        "ALTER TABLE requests ADD COLUMN session_id TEXT",
    ),
    ("agent_id", "ALTER TABLE requests ADD COLUMN agent_id TEXT"),
    (
        "parent_session_id",
        "ALTER TABLE requests ADD COLUMN parent_session_id TEXT",
    ),
    (
        "project_dir",
        "ALTER TABLE requests ADD COLUMN project_dir TEXT",
    ),
    (
        "origin_source",
        "ALTER TABLE requests ADD COLUMN origin_source TEXT",
    ),
    (
        "keepalive_frames",
        "ALTER TABLE requests ADD COLUMN keepalive_frames INTEGER",
    ),
    (
        "media_operation",
        "ALTER TABLE requests ADD COLUMN media_operation TEXT",
    ),
    (
        "output_image_count",
        "ALTER TABLE requests ADD COLUMN output_image_count INTEGER",
    ),
    (
        "media_bytes_out",
        "ALTER TABLE requests ADD COLUMN media_bytes_out INTEGER",
    ),
    (
        "media_sha_out",
        "ALTER TABLE requests ADD COLUMN media_sha_out TEXT",
    ),
    (
        "output_audio_seconds",
        "ALTER TABLE requests ADD COLUMN output_audio_seconds REAL",
    ),
    (
        "input_audio_seconds",
        "ALTER TABLE requests ADD COLUMN input_audio_seconds REAL",
    ),
    (
        "media_job_id",
        "ALTER TABLE requests ADD COLUMN media_job_id TEXT",
    ),
    (
        "output_video_seconds",
        "ALTER TABLE requests ADD COLUMN output_video_seconds REAL",
    ),
    (
        "credential_event",
        "ALTER TABLE requests ADD COLUMN credential_event TEXT",
    ),
    (
        "headers_ref",
        "ALTER TABLE requests ADD COLUMN headers_ref INTEGER",
    ),
    (
        "route_chain_ref",
        "ALTER TABLE requests ADD COLUMN route_chain_ref INTEGER",
    ),
    (
        "params_ref",
        "ALTER TABLE requests ADD COLUMN params_ref INTEGER",
    ),
    (
        "cache_write_5m_tokens",
        "ALTER TABLE requests ADD COLUMN cache_write_5m_tokens INTEGER",
    ),
    (
        "cache_write_1h_tokens",
        "ALTER TABLE requests ADD COLUMN cache_write_1h_tokens INTEGER",
    ),
];

const ATTEMPT_ADDED_COLUMNS: [(&str, &str); 16] = [
    (
        "params",
        "ALTER TABLE request_attempts ADD COLUMN params TEXT",
    ),
    (
        "wire_body",
        "ALTER TABLE request_attempts ADD COLUMN wire_body TEXT",
    ),
    (
        "reasoning_emitted",
        "ALTER TABLE request_attempts ADD COLUMN reasoning_emitted INTEGER",
    ),
    (
        "key_index",
        "ALTER TABLE request_attempts ADD COLUMN key_index INTEGER",
    ),
    (
        "key_label",
        "ALTER TABLE request_attempts ADD COLUMN key_label TEXT",
    ),
    (
        "ladder_tries",
        "ALTER TABLE request_attempts ADD COLUMN ladder_tries INTEGER",
    ),
    (
        "tokens_in",
        "ALTER TABLE request_attempts ADD COLUMN tokens_in INTEGER",
    ),
    (
        "tokens_out",
        "ALTER TABLE request_attempts ADD COLUMN tokens_out INTEGER",
    ),
    (
        "cost_usd",
        "ALTER TABLE request_attempts ADD COLUMN cost_usd REAL",
    ),
    (
        "cost_source",
        "ALTER TABLE request_attempts ADD COLUMN cost_source TEXT",
    ),
    (
        "ts_epoch",
        "ALTER TABLE request_attempts ADD COLUMN ts_epoch REAL",
    ),
    (
        "ttft_ms",
        "ALTER TABLE request_attempts ADD COLUMN ttft_ms REAL",
    ),
    (
        "first_reasoning_ms",
        "ALTER TABLE request_attempts ADD COLUMN first_reasoning_ms REAL",
    ),
    (
        "proxy_label",
        "ALTER TABLE request_attempts ADD COLUMN proxy_label TEXT",
    ),
    (
        "gen_first_ms",
        "ALTER TABLE request_attempts ADD COLUMN gen_first_ms REAL",
    ),
    (
        "gen_last_ms",
        "ALTER TABLE request_attempts ADD COLUMN gen_last_ms REAL",
    ),
];

const MEDIA_JOB_ADDED_COLUMNS: [(&str, &str); 4] = [
    (
        "job_dialect",
        "ALTER TABLE media_jobs ADD COLUMN job_dialect TEXT",
    ),
    (
        "poll_url",
        "ALTER TABLE media_jobs ADD COLUMN poll_url TEXT",
    ),
    (
        "content_url",
        "ALTER TABLE media_jobs ADD COLUMN content_url TEXT",
    ),
    (
        "operation",
        "ALTER TABLE media_jobs ADD COLUMN operation TEXT",
    ),
];

const IMAGE_BLOB_ADDED_COLUMNS: [(&str, &str); 5] = [
    (
        "description",
        "ALTER TABLE image_blobs ADD COLUMN description TEXT",
    ),
    (
        "described_by",
        "ALTER TABLE image_blobs ADD COLUMN described_by TEXT",
    ),
    (
        "described_at",
        "ALTER TABLE image_blobs ADD COLUMN described_at REAL",
    ),
    (
        "sent_width",
        "ALTER TABLE image_blobs ADD COLUMN sent_width INTEGER",
    ),
    (
        "sent_height",
        "ALTER TABLE image_blobs ADD COLUMN sent_height INTEGER",
    ),
];

const SESSION_ADDED_COLUMNS: [(&str, &str); 4] = [
    ("host", "ALTER TABLE server_sessions ADD COLUMN host TEXT"),
    (
        "port",
        "ALTER TABLE server_sessions ADD COLUMN port INTEGER",
    ),
    (
        "listening",
        "ALTER TABLE server_sessions ADD COLUMN listening INTEGER",
    ),
    (
        "version",
        "ALTER TABLE server_sessions ADD COLUMN version TEXT",
    ),
];

const ADDED_INDEXES: [&str; 2] = [
    "CREATE INDEX IF NOT EXISTS idx_requests_key ON requests(key_label)",
    "CREATE INDEX IF NOT EXISTS idx_requests_harness_v1 ON requests(harness, ts_epoch)",
];

const PARTIAL_INDEXES: [&str; 4] = [
    "CREATE INDEX IF NOT EXISTS idx_requests_image_v1 ON requests(ts_epoch, provider, status, cache_read_tokens, tokens_in, est_tokens_in, est_image_tokens, input_image_count) WHERE est_image_tokens IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_requests_origin_v1 ON requests(ts_epoch, project_dir, session_id) WHERE project_dir IS NOT NULL OR session_id IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_requests_optimization_v1 ON requests(optimization, ts_epoch, optimization_tokens_saved) WHERE optimization IS NOT NULL",
    "CREATE INDEX IF NOT EXISTS idx_requests_media_v1 ON requests(ts_epoch, media_operation) WHERE media_operation IS NOT NULL",
];

pub const SEARCH_DB_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunk_dicts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at REAL NOT NULL,
    content BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    digest BLOB NOT NULL,
    flags INTEGER NOT NULL,
    dict_id INTEGER NOT NULL,
    data BLOB NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS chunks_digest ON chunks(digest);
CREATE INDEX IF NOT EXISTS chunks_tested ON chunks(id) WHERE flags != 0;
CREATE VIRTUAL TABLE IF NOT EXISTS grams USING fts5(
    text, content='', contentless_delete=1,
    tokenize='trigram case_sensitive 1', detail=none
);
CREATE VIRTUAL TABLE IF NOT EXISTS grams_vocab USING fts5vocab(grams, row);
CREATE TABLE IF NOT EXISTS blobs (
    key INTEGER PRIMARY KEY,
    sha BLOB NOT NULL,
    fields INTEGER NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS blobs_sha ON blobs(sha);
CREATE TABLE IF NOT EXISTS units (
    key INTEGER NOT NULL,
    field INTEGER NOT NULL,
    manifest BLOB NOT NULL,
    PRIMARY KEY (key, field)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS links (
    chunk INTEGER NOT NULL,
    key INTEGER NOT NULL,
    field INTEGER NOT NULL,
    PRIMARY KEY (chunk, key, field)
) WITHOUT ROWID;
"#;

/// Compute bounded mmap_size matching Python's `_mmap_size`.
pub fn mmap_size_for(path: &Path) -> u64 {
    let Ok(meta) = std::fs::metadata(path) else {
        return 0;
    };
    let len = meta.len();
    if len == 0 {
        return 0;
    }
    let scaled = (len as f64 * MMAP_HEADROOM) as u64;
    scaled.min(MMAP_MAX_BYTES)
}

/// Apply standard PRAGMAs for a writable `requests.db` connection.
pub fn configure_rw_connection(conn: &Connection, db_path: &Path) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .context("set busy_timeout")?;
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;")
        .context("apply WAL and synchronous=NORMAL PRAGMAs")?;
    let mmap = mmap_size_for(db_path);
    if mmap > 0 {
        let _ = conn.execute_batch(&format!("PRAGMA mmap_size={mmap};"));
    }
    Ok(())
}

/// Apply standard PRAGMAs for a read-only `requests.db` connection.
pub fn configure_ro_connection(conn: &Connection, db_path: &Path) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .context("set busy_timeout")?;
    conn.execute_batch("PRAGMA query_only=ON;")
        .context("set query_only=ON")?;
    let mmap = mmap_size_for(db_path);
    if mmap > 0 {
        let _ = conn.execute_batch(&format!("PRAGMA mmap_size={mmap};"));
    }
    Ok(())
}

/// Initialize or migrate all 22 tables and indexes of `requests.db` idempotently.
pub fn init_log_schema(conn: &Connection) -> Result<()> {
    let is_empty: bool = conn
        .query_row(
            "SELECT NOT EXISTS (SELECT 1 FROM sqlite_master LIMIT 1)",
            [],
            |r| r.get(0),
        )
        .unwrap_or(false);
    if is_empty {
        let _ = conn.execute_batch("PRAGMA auto_vacuum=INCREMENTAL;");
    }

    conn.execute_batch(REQUESTS_BASE_SCHEMA)
        .context("create requests base schema")?;
    conn.execute_batch(TOTALS_SCHEMA)
        .context("create totals/sessions/meta schema")?;
    drop_superseded_rollup_tables(conn)?;
    conn.execute_batch(ROLLUP_SCHEMA)
        .context("create rollup schema")?;
    conn.execute_batch(BODIES_SCHEMA)
        .context("create bodies/attempts/media/tools schema")?;

    ensure_added_columns(conn, "requests", &REQUEST_ADDED_COLUMNS)?;
    for idx_sql in ADDED_INDEXES {
        conn.execute(idx_sql, [])
            .with_context(|| format!("create index: {idx_sql}"))?;
    }
    ensure_input_sha_column(conn)?;
    ensure_added_columns(
        conn,
        "body_dictionaries",
        &[("kind", "ALTER TABLE body_dictionaries ADD COLUMN kind TEXT")],
    )?;
    ensure_added_columns(conn, "request_attempts", &ATTEMPT_ADDED_COLUMNS)?;
    ensure_added_columns(conn, "media_jobs", &MEDIA_JOB_ADDED_COLUMNS)?;
    ensure_added_columns(conn, "image_blobs", &IMAGE_BLOB_ADDED_COLUMNS)?;
    ensure_added_columns(conn, "server_sessions", &SESSION_ADDED_COLUMNS)?;
    ensure_rollup_counter_columns(conn)?;

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_request_attempts_ts_v1 ON request_attempts(outcome, ts_epoch, model_ref, reasoning_emitted, request_id)",
        [],
    )
    .context("create idx_request_attempts_ts_v1")?;
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_request_attempts_recent_params_v1 ON request_attempts(ts_epoch DESC) WHERE ts_epoch IS NOT NULL AND params IS NOT NULL",
        [],
    )
    .context("create idx_request_attempts_recent_params_v1")?;

    relax_bodies_sha_constraint(conn)?;
    ensure_bodies_indexes(conn)?;
    ensure_stats_index(conn)?;
    for stmt in PARTIAL_INDEXES {
        let _ = conn.execute(stmt, []);
    }

    // A fresh database written live by Rust populates rollup/totals on every batch;
    // recording Python's completion markers prevents Python's `RequestLogStore` from
    // re-scanning `requests` and double-counting those rows.
    let requests_empty: bool = conn
        .query_row(
            "SELECT NOT EXISTS (SELECT 1 FROM requests LIMIT 1)",
            [],
            |r| r.get(0),
        )
        .unwrap_or(false);
    if requests_empty {
        let now_s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let now_str = format!("{now_s:.6}");
        for key in [ROLLUP_BACKFILL_META_KEY, TOTALS_BACKFILL_META_KEY] {
            conn.execute(
                "INSERT OR IGNORE INTO request_log_meta (key, value) VALUES (?1, ?2)",
                [key, now_str.as_str()],
            )
            .context("record initial backfill marker")?;
        }
    }

    Ok(())
}

/// Initialize `requests-search.db` schema and verify version == 1.
pub fn init_search_schema(conn: &Connection) -> Result<()> {
    let is_empty: bool = conn
        .query_row(
            "SELECT NOT EXISTS (SELECT 1 FROM sqlite_master LIMIT 1)",
            [],
            |r| r.get(0),
        )
        .unwrap_or(false);
    if is_empty {
        let _ = conn.execute_batch("PRAGMA auto_vacuum=INCREMENTAL;");
    }
    conn.busy_timeout(std::time::Duration::from_secs(10))
        .context("set search busy_timeout")?;
    conn.execute_batch(&format!(
        "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA journal_size_limit={SEARCH_WAL_LIMIT_BYTES};"
    ))
    .context("apply search WAL PRAGMAs")?;

    let existing_version = search_schema_version(conn)?;
    if let Some(ver) = existing_version {
        if ver != SEARCH_INDEX_SCHEMA_VERSION {
            anyhow::bail!("unsupported requests-search.db schema version {ver}");
        }
        return Ok(());
    }

    conn.execute_batch(SEARCH_DB_SCHEMA)
        .context("create requests-search.db schema")?;
    conn.execute(
        "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema', ?1)",
        [SEARCH_INDEX_SCHEMA_VERSION.to_string()],
    )
    .context("write search schema version")?;
    Ok(())
}

pub fn search_schema_version(conn: &Connection) -> Result<Option<i64>> {
    let has_meta: bool = conn.query_row(
        "SELECT EXISTS (SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta')",
        [],
        |r| r.get(0),
    )?;
    if !has_meta {
        return Ok(None);
    }
    let val: Option<String> = conn
        .query_row("SELECT value FROM meta WHERE key = 'schema'", [], |r| {
            r.get(0)
        })
        .ok();
    Ok(val.map(|raw| raw.parse::<i64>().unwrap_or(-1)))
}

pub fn table_columns(conn: &Connection, table: &str) -> Result<HashSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut cols = HashSet::new();
    for name in rows {
        cols.insert(name?);
    }
    Ok(cols)
}

fn ensure_added_columns(conn: &Connection, table: &str, columns: &[(&str, &str)]) -> Result<()> {
    let mut existing = table_columns(conn, table)?;
    for &(col, alter_sql) in columns {
        if existing.contains(col) {
            continue;
        }
        if let Err(err) = conn.execute(alter_sql, []) {
            existing = table_columns(conn, table)?;
            if !existing.contains(col) {
                return Err(err).with_context(|| format!("alter {table} add {col}"));
            }
        } else {
            existing.insert(col.to_string());
        }
    }
    Ok(())
}

fn drop_superseded_rollup_tables(conn: &Connection) -> Result<()> {
    let cols = table_columns(conn, "request_stats_rollup")?;
    if cols.is_empty() || cols.contains("harness") {
        return Ok(());
    }
    for table in [
        "request_stats_rollup",
        "request_stats_latency",
        "request_stats_detail",
    ] {
        conn.execute(&format!("DROP TABLE IF EXISTS {table}"), [])?;
    }
    for key in [
        "rollup_backfilled_at",
        "rollup_backfilled_through",
        "rollup_backfilled_at_v2",
        "rollup_backfilled_through_v2",
    ] {
        conn.execute("DELETE FROM request_log_meta WHERE key = ?1", [key])?;
    }
    Ok(())
}

fn ensure_input_sha_column(conn: &Connection) -> Result<()> {
    let cols = table_columns(conn, "request_bodies")?;
    if cols.contains("sha") && !cols.contains("input_sha") {
        let _ = conn.execute("ALTER TABLE request_bodies ADD COLUMN input_sha TEXT", []);
    }
    Ok(())
}

fn ensure_rollup_counter_columns(conn: &Connection) -> Result<()> {
    let existing = table_columns(conn, "request_stats_rollup")?;
    if existing.is_empty() {
        return Ok(());
    }
    for (name, ddl) in ROLLUP_COUNTERS {
        if existing.contains(name) {
            continue;
        }
        let _ = conn.execute(
            &format!("ALTER TABLE request_stats_rollup ADD COLUMN {name} {ddl} NOT NULL DEFAULT 0"),
            [],
        );
    }
    Ok(())
}

fn relax_bodies_sha_constraint(conn: &Connection) -> Result<()> {
    let mut stmt = conn.prepare("PRAGMA table_info(request_bodies)")?;
    let mut sha_notnull = false;
    let mut has_input_sha = false;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(1)?, r.get::<_, i64>(3)?)))?;
    for item in rows {
        let (name, notnull) = item?;
        if name == "sha" {
            sha_notnull = notnull != 0;
        } else if name == "input_sha" {
            has_input_sha = true;
        }
    }
    drop(stmt);
    if !sha_notnull || !has_input_sha {
        return Ok(());
    }
    conn.execute_batch(
        "ALTER TABLE request_bodies RENAME TO request_bodies_old;
         CREATE TABLE IF NOT EXISTS request_bodies (request_id TEXT PRIMARY KEY, sha TEXT, input_sha TEXT);
         INSERT INTO request_bodies (request_id, sha, input_sha) SELECT request_id, sha, input_sha FROM request_bodies_old;
         DROP TABLE request_bodies_old;",
    )?;
    Ok(())
}

fn ensure_bodies_indexes(conn: &Connection) -> Result<()> {
    let cols = table_columns(conn, "request_bodies")?;
    if cols.contains("sha") {
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_bodies_sha ON request_bodies(sha)",
            [],
        )?;
    }
    if cols.contains("input_sha") {
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_request_bodies_input_sha ON request_bodies(input_sha)",
            [],
        )?;
    }
    Ok(())
}

fn ensure_stats_index(conn: &Connection) -> Result<()> {
    let _ = conn.execute("DROP INDEX IF EXISTS idx_requests_stats", []);
    let _ = conn.execute("DROP INDEX IF EXISTS idx_requests_stats_v2", []);
    let _ = conn.execute("DROP INDEX IF EXISTS idx_requests_stats_v3", []);
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_requests_stats_v4 ON requests(\
         is_local, ts_epoch, status, provider, resolved_model, endpoint, \
         requested_model, key_label, duration_ms, ttft_ms, \
         tokens_in, tokens_out, cache_read_tokens, cache_write_tokens, optimization)",
        [],
    )
    .context("create idx_requests_stats_v4")?;
    Ok(())
}
