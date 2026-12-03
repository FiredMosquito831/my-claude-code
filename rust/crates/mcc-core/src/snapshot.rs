//! Versioned runtime snapshot contract shared between Python and Rust.

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub use crate::RUNTIME_SNAPSHOT_SCHEMA_VERSION;
use crate::owner_only::write_owner_only_bytes;

/// Errors raised while parsing, reading, writing, or validating a `RuntimeSnapshot`.
#[derive(Debug)]
pub enum SnapshotError {
    /// I/O error reading or writing a snapshot file.
    Io(io::Error),
    /// JSON serialization or deserialization failure.
    Json(serde_json::Error),
    /// Snapshot schema version is not supported by this binary.
    UnsupportedSchemaVersion { expected: u32, actual: u32 },
    /// Snapshot validation failed on a structural invariant.
    Validation(String),
}

impl fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "snapshot I/O error: {err}"),
            Self::Json(err) => write!(f, "snapshot JSON error: {err}"),
            Self::UnsupportedSchemaVersion { expected, actual } => write!(
                f,
                "unsupported runtime snapshot schema_version {actual} (expected {expected})"
            ),
            Self::Validation(msg) => write!(f, "invalid runtime snapshot: {msg}"),
        }
    }
}

impl std::error::Error for SnapshotError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Json(err) => Some(err),
            Self::UnsupportedSchemaVersion { .. } | Self::Validation(_) => None,
        }
    }
}

impl From<io::Error> for SnapshotError {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<serde_json::Error> for SnapshotError {
    fn from(value: serde_json::Error) -> Self {
        Self::Json(value)
    }
}

/// Top-level server settings captured in the snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ServerSnapshot {
    pub host: String,
    pub port: u16,
    #[serde(default)]
    pub log_level: String,
    #[serde(default)]
    pub has_inbound_auth_token: bool,
    #[serde(default)]
    pub inbound_auth_token_sha256: Option<String>,
    #[serde(default)]
    pub proxy_runner_ports: String,
    #[serde(default)]
    pub remote_port: Option<u16>,
}

/// Routing rails, paused entries, and fallback chains.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteSnapshot {
    #[serde(default)]
    pub default_model: String,
    #[serde(default)]
    pub rails: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub paused_rails: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub model_fallbacks: BTreeMap<String, Vec<String>>,
}

/// One entry inside a provider's proxy chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyChainEntrySnapshot {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub proxy_url: String,
    #[serde(default)]
    pub kind: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Configured proxy chain for one provider or named scope.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyChainSnapshot {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub rotation: String,
    #[serde(default)]
    pub direct_fallback: bool,
    #[serde(default)]
    pub entries: Vec<ProxyChainEntrySnapshot>,
}

/// Catalogue revisions and cached model counts (strictly offline).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CatalogueSnapshot {
    #[serde(default)]
    pub model_cache_revision: u64,
    #[serde(default)]
    pub models_dev_generation: Option<(u64, u64)>,
    #[serde(default)]
    pub cached_model_counts: BTreeMap<String, usize>,
    #[serde(default)]
    pub last_refresh_at_unix_s: Option<f64>,
    #[serde(default)]
    pub from_store: bool,
}

/// One credential slot belonging to a provider.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CredentialSlotSnapshot {
    pub slot_index: usize,
    pub kind: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub source: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub account_id: Option<String>,
    #[serde(default)]
    pub expires_at_unix_s: Option<i64>,
    #[serde(default)]
    pub secret: Option<String>,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, serde_json::Value>,
}

/// One configured or connected provider's runtime snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderSnapshot {
    pub provider_id: String,
    #[serde(default)]
    pub display_name: String,
    #[serde(default)]
    pub provider_type: String,
    #[serde(default)]
    pub custom: bool,
    #[serde(default)]
    pub base_url: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub connected: bool,
    #[serde(default)]
    pub models: Vec<String>,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default)]
    pub effective_surfaces: Vec<String>,
    #[serde(default)]
    pub proxy_chain: Vec<String>,
    #[serde(default)]
    pub credentials: Vec<CredentialSlotSnapshot>,
    #[serde(default)]
    pub credential_rotation_policy: String,
    #[serde(default)]
    pub rate_limit: Option<u32>,
    #[serde(default)]
    pub rate_window: Option<u32>,
    #[serde(default)]
    pub max_concurrency: Option<u32>,
    #[serde(default)]
    pub retry_attempts: Option<u32>,
    #[serde(default)]
    pub cache_affinity: Option<String>,
    #[serde(default)]
    pub marketplace: Option<String>,
    #[serde(default)]
    pub preferred_surface: Option<String>,
    #[serde(default)]
    pub provider_override_ttl: Option<u64>,
    #[serde(default)]
    pub image_token_family: Option<String>,
}

/// Non-secret reasoning capabilities for one model in `RuntimeSnapshot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelReasoningMetaSnapshot {
    #[serde(default)]
    pub can_reason: Option<bool>,
    #[serde(default)]
    pub supports_effort_control: Option<bool>,
    #[serde(default)]
    pub supports_toggle_control: Option<bool>,
    #[serde(default)]
    pub supports_budget_control: Option<bool>,
    #[serde(default)]
    pub supported_efforts: Option<Vec<String>>,
    #[serde(default)]
    pub mandatory: Option<bool>,
    #[serde(default)]
    pub default_enabled: Option<bool>,
}

/// Resolved capability and pricing metadata for one catalogue model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct ModelMetaSnapshot {
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub context_length: Option<u64>,
    #[serde(default)]
    pub max_output_tokens: Option<u64>,
    #[serde(default)]
    pub supports_vision: Option<bool>,
    #[serde(default)]
    pub supports_tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning: Option<ModelReasoningMetaSnapshot>,
    #[serde(default)]
    pub input_price: Option<f64>,
    #[serde(default)]
    pub output_price: Option<f64>,
    #[serde(default)]
    pub cache_read_price: Option<f64>,
    #[serde(default)]
    pub cache_write_price: Option<f64>,
    #[serde(default)]
    pub cache_write_1h_price: Option<f64>,
    #[serde(default)]
    pub supported_parameters: Option<Vec<String>>,
    #[serde(default)]
    pub default_parameters: Option<Vec<(String, serde_json::Value)>>,
    #[serde(default)]
    pub declared_surfaces: Vec<String>,
    #[serde(default)]
    pub additional_speed_tiers: Vec<String>,
    #[serde(default)]
    pub service_tiers: Vec<serde_json::Value>,
    #[serde(default)]
    pub default_service_tier: Option<String>,
    #[serde(default)]
    pub is_primary_route: bool,
    #[serde(default)]
    pub force_no_thinking: bool,
}

fn default_connect_timeout() -> f64 {
    60.0
}

fn default_read_timeout() -> f64 {
    300.0
}

fn default_write_timeout() -> f64 {
    60.0
}

fn default_keepalive_mode() -> String {
    "ping".to_string()
}

fn default_vision_adapter_mode() -> String {
    "route".to_string()
}

fn default_image_detail() -> String {
    "auto".to_string()
}

fn default_prompt_cache_ttl() -> String {
    "client".to_string()
}

fn default_prompt_cache_tier_ttl() -> String {
    "inherit".to_string()
}

fn default_reasoning_pref() -> String {
    "inherit".to_string()
}

fn default_reasoning_policy() -> String {
    "client".to_string()
}

fn default_fallback_retry_first() -> String {
    "skip".to_string()
}

fn default_credential_rotation_policy() -> String {
    "failover".to_string()
}

fn default_tool_result_image_delivery() -> String {
    "auto".to_string()
}

/// Rate-limit cooldown and credential/proxy lockout policy captured in `SettingsSnapshot`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CooldownPolicySnapshot {
    pub mode: String,
    pub seconds: f64,
    pub max_seconds: f64,
    pub routes_around_model: bool,
    pub lockout_tiers: Vec<u64>,
    pub model_bench_escalation: Vec<u64>,
    pub step_over_floor: f64,
    pub proxy_cooldown_seconds: f64,
    pub proxy_cooldown_max_seconds: f64,
    pub proxy_reachability_tiers: Vec<u64>,
}

impl Default for CooldownPolicySnapshot {
    fn default() -> Self {
        Self {
            mode: "provider".to_string(),
            seconds: 60.0,
            max_seconds: 3600.0,
            routes_around_model: false,
            lockout_tiers: vec![60, 300, 1800],
            model_bench_escalation: Vec::new(),
            step_over_floor: 5.0,
            proxy_cooldown_seconds: 300.0,
            proxy_cooldown_max_seconds: 3600.0,
            proxy_reachability_tiers: vec![60, 300, 3600],
        }
    }
}

/// Non-secret runtime settings needed by the native Rust proxy gateway.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SettingsSnapshot {
    #[serde(default = "default_connect_timeout")]
    pub connect_timeout: f64,
    #[serde(default = "default_read_timeout")]
    pub read_timeout: f64,
    #[serde(default = "default_write_timeout")]
    pub write_timeout: f64,
    pub fallback_first_token_timeout: f64,
    pub fallback_total_timeout: f64,
    pub fallback_stall_timeout: f64,
    pub fallback_reasoning_answer_timeout: f64,
    pub fallback_attempt_share_floor: f64,
    #[serde(default = "default_true")]
    pub fallback_on_reasoning_only: bool,
    #[serde(default = "default_fallback_retry_first")]
    pub fallback_retry_first: String,
    pub fallback_cooldown_step_over_floor: f64,
    #[serde(default = "default_true")]
    pub fallback_end_cleanly_after_commit: bool,
    #[serde(default = "default_true")]
    pub fallback_resume_after_commit: bool,
    pub fallback_skip_kinds: Vec<String>,
    pub fallback_bench_enabled: bool,
    pub fallback_eject_after_failures: u32,
    pub fallback_eject_seconds: f64,
    pub fallback_behavior: String,
    pub fallback_eject_window: u32,
    pub fallback_eject_failure_rate: f64,
    pub fallback_eject_min_samples: u32,
    pub provider_retry_attempts: u32,
    pub provider_retry_backoff_base_seconds: f64,
    pub provider_retry_backoff_max_seconds: f64,
    pub provider_retry_backoff_jitter_seconds: f64,
    pub provider_rate_limit: u32,
    pub provider_rate_window: u32,
    pub provider_max_concurrency: u32,
    pub stream_early_retry_attempts: u32,
    pub stream_midstream_recovery_attempts: u32,
    pub stream_commit_holdback_seconds: f64,
    pub stream_commit_holdback_chars: usize,
    pub stream_keepalive_idle_seconds: f64,
    pub stream_keepalive_interval_seconds: f64,
    pub stream_keepalive_max_seconds: f64,
    #[serde(default = "default_keepalive_mode")]
    pub stream_keepalive_mode: String,
    pub rate_limit_cooldown_seconds: f64,
    pub rate_limit_cooldown_max_seconds: f64,
    pub rate_limit_cooldown_mode: String,
    pub rate_limit_routes_around_model: bool,
    pub credential_lockout_tiers: Vec<u64>,
    pub credential_model_bench_escalation: Vec<u64>,
    #[serde(default = "default_credential_rotation_policy")]
    pub credential_rotation_policy: String,
    pub cooldown_policy: CooldownPolicySnapshot,
    #[serde(default = "default_reasoning_policy")]
    pub reasoning_policy: String,
    pub reasoning_adaptive: String,
    #[serde(default = "default_reasoning_pref")]
    pub reasoning_mythos: String,
    #[serde(default = "default_reasoning_pref")]
    pub reasoning_fable: String,
    #[serde(default = "default_reasoning_pref")]
    pub reasoning_opus: String,
    #[serde(default = "default_reasoning_pref")]
    pub reasoning_sonnet: String,
    #[serde(default = "default_reasoning_pref")]
    pub reasoning_haiku: String,
    pub reasoning_effort_budget_ratios: Vec<f64>,
    pub reasoning_answer_floor_max: u64,
    pub max_output_tokens_unknown_default: Option<u64>,
    pub max_output_tokens_floor: Option<u64>,
    pub max_output_tokens_ceiling: Option<u64>,
    pub max_output_tokens_context_margin: u64,
    pub max_output_tokens_context_floor: u64,
    pub anthropic_default_max_output_tokens: Option<u64>,
    #[serde(default = "default_prompt_cache_ttl")]
    pub prompt_cache_ttl: String,
    #[serde(default = "default_prompt_cache_tier_ttl")]
    pub prompt_cache_ttl_mythos: String,
    #[serde(default = "default_prompt_cache_tier_ttl")]
    pub prompt_cache_ttl_fable: String,
    #[serde(default = "default_prompt_cache_tier_ttl")]
    pub prompt_cache_ttl_opus: String,
    #[serde(default = "default_prompt_cache_tier_ttl")]
    pub prompt_cache_ttl_sonnet: String,
    #[serde(default = "default_prompt_cache_tier_ttl")]
    pub prompt_cache_ttl_haiku: String,
    #[serde(default = "default_true")]
    pub responses_parallel_tool_calls: bool,
    pub responses_carrier_replay: bool,
    pub responses_plaintext_replay: bool,
    pub chat_structured_reasoning: bool,
    pub mistral_prompt_cache_affinity: bool,
    #[serde(default = "default_true")]
    pub chatgpt_oauth_session_affinity: bool,
    pub chatgpt_oauth_service_tier: Option<String>,
    #[serde(default = "default_true")]
    pub enable_title_generation_skip: bool,
    #[serde(default = "default_true")]
    pub enable_suggestion_mode_skip: bool,
    #[serde(default = "default_true")]
    pub enable_probe_auto_response: bool,
    pub enable_tool_result_trimming: bool,
    pub tool_result_trim_read: String,
    pub tool_result_trim_grep: String,
    pub tool_result_trim_glob: String,
    pub tool_result_trim_threshold_chars: usize,
    pub tool_result_trim_keep_head_chars: usize,
    pub tool_result_trim_keep_tail_chars: usize,
    pub tool_result_trim_protect_recent_results: usize,
    pub model_vision: Option<String>,
    pub model_vision_fallbacks: Option<String>,
    #[serde(default = "default_vision_adapter_mode")]
    pub vision_adapter_mode: String,
    #[serde(default = "default_tool_result_image_delivery")]
    pub tool_result_image_delivery: String,
    pub image_max_long_edge: u32,
    pub image_jpeg_quality: u32,
    pub describe_concurrency: u32,
    #[serde(default = "default_image_detail")]
    pub image_detail: String,
    pub model_visibility_allow: String,
    pub model_visibility_deny: String,
    pub harness_tier_aliases: bool,
    #[serde(default = "default_true")]
    pub request_log_enabled: bool,
    #[serde(default = "default_true")]
    pub request_log_capture_bodies: bool,
    #[serde(default = "default_true")]
    pub request_log_capture_folder: bool,
    #[serde(default = "default_true")]
    pub request_log_capture_session: bool,
    #[serde(default = "default_true")]
    pub request_inflight_enabled: bool,
    #[serde(default = "default_true")]
    pub request_log_compress_bodies: bool,
    #[serde(default = "default_true")]
    pub enable_web_server_tools: bool,
    #[serde(default = "default_true")]
    pub marketplace_public_market: bool,
    #[serde(default = "default_true")]
    pub web_search_enabled: bool,
    pub web_search_country: Option<String>,
}

impl Default for SettingsSnapshot {
    fn default() -> Self {
        Self {
            connect_timeout: default_connect_timeout(),
            read_timeout: default_read_timeout(),
            write_timeout: default_write_timeout(),
            fallback_first_token_timeout: 0.0,
            fallback_total_timeout: 0.0,
            fallback_stall_timeout: 0.0,
            fallback_reasoning_answer_timeout: 0.0,
            fallback_attempt_share_floor: 3600.0,
            fallback_on_reasoning_only: true,
            fallback_retry_first: default_fallback_retry_first(),
            fallback_cooldown_step_over_floor: 5.0,
            fallback_end_cleanly_after_commit: true,
            fallback_resume_after_commit: true,
            fallback_skip_kinds: vec!["invalid_request".to_string()],
            fallback_bench_enabled: false,
            fallback_eject_after_failures: 3,
            fallback_eject_seconds: 60.0,
            fallback_behavior: "rate_based".to_string(),
            fallback_eject_window: 20,
            fallback_eject_failure_rate: 0.5,
            fallback_eject_min_samples: 5,
            provider_retry_attempts: 2,
            provider_retry_backoff_base_seconds: 2.0,
            provider_retry_backoff_max_seconds: 5.0,
            provider_retry_backoff_jitter_seconds: 0.5,
            provider_rate_limit: 300,
            provider_rate_window: 2,
            provider_max_concurrency: 300,
            stream_early_retry_attempts: 1,
            stream_midstream_recovery_attempts: 1,
            stream_commit_holdback_seconds: 0.0,
            stream_commit_holdback_chars: 0,
            stream_keepalive_idle_seconds: 0.0,
            stream_keepalive_interval_seconds: 15.0,
            stream_keepalive_max_seconds: 0.0,
            stream_keepalive_mode: default_keepalive_mode(),
            rate_limit_cooldown_seconds: 60.0,
            rate_limit_cooldown_max_seconds: 3600.0,
            rate_limit_cooldown_mode: "provider".to_string(),
            rate_limit_routes_around_model: false,
            credential_lockout_tiers: vec![60, 300, 1800],
            credential_model_bench_escalation: Vec::new(),
            credential_rotation_policy: default_credential_rotation_policy(),
            cooldown_policy: CooldownPolicySnapshot::default(),
            reasoning_policy: default_reasoning_policy(),
            reasoning_adaptive: "auto".to_string(),
            reasoning_mythos: default_reasoning_pref(),
            reasoning_fable: default_reasoning_pref(),
            reasoning_opus: default_reasoning_pref(),
            reasoning_sonnet: default_reasoning_pref(),
            reasoning_haiku: default_reasoning_pref(),
            reasoning_effort_budget_ratios: Vec::new(),
            reasoning_answer_floor_max: 16_384,
            max_output_tokens_unknown_default: None,
            max_output_tokens_floor: None,
            max_output_tokens_ceiling: None,
            max_output_tokens_context_margin: 0,
            max_output_tokens_context_floor: 0,
            anthropic_default_max_output_tokens: None,
            prompt_cache_ttl: default_prompt_cache_ttl(),
            prompt_cache_ttl_mythos: default_prompt_cache_tier_ttl(),
            prompt_cache_ttl_fable: default_prompt_cache_tier_ttl(),
            prompt_cache_ttl_opus: default_prompt_cache_tier_ttl(),
            prompt_cache_ttl_sonnet: default_prompt_cache_tier_ttl(),
            prompt_cache_ttl_haiku: default_prompt_cache_tier_ttl(),
            responses_parallel_tool_calls: true,
            responses_carrier_replay: false,
            responses_plaintext_replay: false,
            chat_structured_reasoning: false,
            mistral_prompt_cache_affinity: false,
            chatgpt_oauth_session_affinity: true,
            chatgpt_oauth_service_tier: None,
            enable_title_generation_skip: true,
            enable_suggestion_mode_skip: true,
            enable_probe_auto_response: true,
            enable_tool_result_trimming: false,
            tool_result_trim_read: "off".to_string(),
            tool_result_trim_grep: "off".to_string(),
            tool_result_trim_glob: "off".to_string(),
            tool_result_trim_threshold_chars: 24_000,
            tool_result_trim_keep_head_chars: 4_000,
            tool_result_trim_keep_tail_chars: 4_000,
            tool_result_trim_protect_recent_results: 2,
            model_vision: None,
            model_vision_fallbacks: None,
            vision_adapter_mode: default_vision_adapter_mode(),
            tool_result_image_delivery: default_tool_result_image_delivery(),
            image_max_long_edge: 1568,
            image_jpeg_quality: 0,
            describe_concurrency: 3,
            image_detail: default_image_detail(),
            model_visibility_allow: String::new(),
            model_visibility_deny: String::new(),
            harness_tier_aliases: false,
            request_log_enabled: true,
            request_log_capture_bodies: true,
            request_log_capture_folder: true,
            request_log_capture_session: true,
            request_inflight_enabled: true,
            request_log_compress_bodies: true,
            enable_web_server_tools: true,
            marketplace_public_market: true,
            web_search_enabled: true,
            web_search_country: None,
        }
    }
}

/// Complete versioned runtime snapshot emitted by Python for Rust consumers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuntimeSnapshot {
    pub schema_version: u32,
    pub generation_id: u64,
    pub emitted_at_unix_ms: u64,
    pub trigger: String,
    pub config_dir: String,
    pub port: u16,
    #[serde(default)]
    pub internal_backend_port: Option<u16>,
    #[serde(default)]
    pub rust_data_plane_enabled: bool,
    pub server: ServerSnapshot,
    #[serde(default)]
    pub routes: RouteSnapshot,
    #[serde(default)]
    pub providers: Vec<ProviderSnapshot>,
    #[serde(default)]
    pub model_overrides: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub proxy_chains: BTreeMap<String, ProxyChainSnapshot>,
    #[serde(default)]
    pub catalogue: CatalogueSnapshot,
    #[serde(default)]
    pub settings: SettingsSnapshot,
    #[serde(default)]
    pub models_metadata: BTreeMap<String, ModelMetaSnapshot>,
    #[serde(default)]
    pub harness_tiers: serde_json::Value,
    #[serde(default)]
    pub marketplace_profiles: serde_json::Value,
}

/// Secret-safe summary of one credential slot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedCredentialSlotSummary {
    pub slot_index: usize,
    pub kind: String,
    pub label: String,
    pub source: String,
    pub enabled: bool,
    pub account_id: Option<String>,
    pub expires_at_unix_s: Option<i64>,
    pub has_secret: bool,
    pub has_refresh_token: bool,
}

/// Secret-safe summary of one provider in the snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedProviderSummary {
    pub provider_id: String,
    pub display_name: String,
    pub provider_type: String,
    pub custom: bool,
    pub enabled: bool,
    pub connected: bool,
    pub model_count: usize,
    pub credential_count: usize,
    pub header_names: Vec<String>,
    pub proxy_chain_labels: Vec<String>,
    pub credential_slots: Vec<RedactedCredentialSlotSummary>,
}

/// Secret-safe summary of a `RuntimeSnapshot`. Never contains secrets or raw header values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RedactedSnapshotSummary {
    pub schema_version: u32,
    pub generation_id: u64,
    pub emitted_at_unix_ms: u64,
    pub trigger: String,
    pub config_dir: String,
    pub port: u16,
    pub internal_backend_port: Option<u16>,
    pub rust_data_plane_enabled: bool,
    pub default_model: String,
    pub provider_count: usize,
    pub provider_ids: Vec<String>,
    pub providers: Vec<RedactedProviderSummary>,
    pub proxy_chain_count: usize,
    pub proxy_chain_ids: Vec<String>,
    pub model_override_count: usize,
    pub paused_rail_count: usize,
    pub catalogue_cached_provider_count: usize,
    pub catalogue_cached_model_total: usize,
}

fn default_true() -> bool {
    true
}

impl RuntimeSnapshot {
    /// Parses a `RuntimeSnapshot` from a JSON string.
    pub fn from_json_str(raw: &str) -> Result<Self, SnapshotError> {
        Ok(serde_json::from_str(raw)?)
    }

    /// Serializes this `RuntimeSnapshot` into a compact JSON string.
    pub fn to_json_string(&self) -> Result<String, SnapshotError> {
        Ok(serde_json::to_string(self)?)
    }

    /// Reads and parses a `RuntimeSnapshot` from `path`.
    pub fn read_from_file(path: &Path) -> Result<Self, SnapshotError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    /// Validates schema version, ports, provider ID uniqueness, and credential slot indices.
    pub fn validate(&self) -> Result<(), SnapshotError> {
        if self.schema_version != RUNTIME_SNAPSHOT_SCHEMA_VERSION {
            return Err(SnapshotError::UnsupportedSchemaVersion {
                expected: RUNTIME_SNAPSHOT_SCHEMA_VERSION,
                actual: self.schema_version,
            });
        }
        if self.port == 0 {
            return Err(SnapshotError::Validation(
                "top-level port must be non-zero".to_string(),
            ));
        }
        if self.server.port == 0 {
            return Err(SnapshotError::Validation(
                "server.port must be non-zero".to_string(),
            ));
        }
        if self.port != self.server.port {
            return Err(SnapshotError::Validation(format!(
                "top-level port {} does not match server.port {}",
                self.port, self.server.port
            )));
        }
        if let Some(internal_port) = self.internal_backend_port
            && internal_port == 0
        {
            return Err(SnapshotError::Validation(
                "internal_backend_port must be non-zero when set".to_string(),
            ));
        }
        if let Some(ref digest) = self.server.inbound_auth_token_sha256
            && (digest.len() != 64
                || !digest
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
        {
            return Err(SnapshotError::Validation(
                "server.inbound_auth_token_sha256 must be a 64-char lowercase hex SHA-256 digest"
                    .to_string(),
            ));
        }

        let mut seen_providers = HashSet::new();
        for provider in &self.providers {
            let trimmed_id = provider.provider_id.trim();
            if trimmed_id.is_empty() {
                return Err(SnapshotError::Validation(
                    "provider_id must be non-empty".to_string(),
                ));
            }
            if trimmed_id != provider.provider_id {
                return Err(SnapshotError::Validation(format!(
                    "provider_id '{}' contains leading or trailing whitespace",
                    provider.provider_id
                )));
            }
            if !seen_providers.insert(provider.provider_id.as_str()) {
                return Err(SnapshotError::Validation(format!(
                    "duplicate provider_id '{}'",
                    provider.provider_id
                )));
            }

            let mut seen_slots = HashSet::new();
            for slot in &provider.credentials {
                if !seen_slots.insert(slot.slot_index) {
                    return Err(SnapshotError::Validation(format!(
                        "provider '{}' has duplicate credential slot_index {}",
                        provider.provider_id, slot.slot_index
                    )));
                }
                if slot.slot_index >= provider.credentials.len() {
                    return Err(SnapshotError::Validation(format!(
                        "provider '{}' has out-of-range credential slot_index {} (len {})",
                        provider.provider_id,
                        slot.slot_index,
                        provider.credentials.len()
                    )));
                }
            }
        }

        Ok(())
    }

    /// Builds a redacted summary that never exposes raw secrets, refresh tokens, or header values.
    pub fn redacted_summary(&self) -> RedactedSnapshotSummary {
        let provider_ids: Vec<String> = self
            .providers
            .iter()
            .map(|provider| provider.provider_id.clone())
            .collect();
        let providers = self
            .providers
            .iter()
            .map(|provider| {
                let credential_slots = provider
                    .credentials
                    .iter()
                    .map(|slot| RedactedCredentialSlotSummary {
                        slot_index: slot.slot_index,
                        kind: slot.kind.clone(),
                        label: slot.label.clone(),
                        source: slot.source.clone(),
                        enabled: slot.enabled,
                        account_id: slot.account_id.clone(),
                        expires_at_unix_s: slot.expires_at_unix_s,
                        has_secret: slot.secret.as_deref().is_some_and(|s| !s.is_empty()),
                        has_refresh_token: slot
                            .refresh_token
                            .as_deref()
                            .is_some_and(|s| !s.is_empty()),
                    })
                    .collect();
                RedactedProviderSummary {
                    provider_id: provider.provider_id.clone(),
                    display_name: provider.display_name.clone(),
                    provider_type: provider.provider_type.clone(),
                    custom: provider.custom,
                    enabled: provider.enabled,
                    connected: provider.connected,
                    model_count: provider.models.len(),
                    credential_count: provider.credentials.len(),
                    header_names: provider.headers.keys().cloned().collect(),
                    proxy_chain_labels: provider
                        .proxy_chain
                        .iter()
                        .map(|entry| redact_proxy_label(entry))
                        .collect(),
                    credential_slots,
                }
            })
            .collect();
        let proxy_chain_ids: Vec<String> = self.proxy_chains.keys().cloned().collect();
        let paused_rail_count = self
            .routes
            .paused_rails
            .values()
            .filter(|entries| !entries.is_empty())
            .count();
        let catalogue_cached_model_total = self.catalogue.cached_model_counts.values().sum();

        RedactedSnapshotSummary {
            schema_version: self.schema_version,
            generation_id: self.generation_id,
            emitted_at_unix_ms: self.emitted_at_unix_ms,
            trigger: self.trigger.clone(),
            config_dir: self.config_dir.clone(),
            port: self.port,
            internal_backend_port: self.internal_backend_port,
            rust_data_plane_enabled: self.rust_data_plane_enabled,
            default_model: self.routes.default_model.clone(),
            provider_count: self.providers.len(),
            provider_ids,
            providers,
            proxy_chain_count: self.proxy_chains.len(),
            proxy_chain_ids,
            model_override_count: self.model_overrides.len(),
            paused_rail_count,
            catalogue_cached_provider_count: self.catalogue.cached_model_counts.len(),
            catalogue_cached_model_total,
        }
    }
}

/// Parses a `RuntimeSnapshot` from a JSON string.
pub fn from_json_str(raw: &str) -> Result<RuntimeSnapshot, SnapshotError> {
    RuntimeSnapshot::from_json_str(raw)
}

/// Serializes a `RuntimeSnapshot` into a JSON string.
pub fn to_json_string(snapshot: &RuntimeSnapshot) -> Result<String, SnapshotError> {
    snapshot.to_json_string()
}

/// Reads and parses a `RuntimeSnapshot` from `path`.
pub fn read_from_file(path: &Path) -> Result<RuntimeSnapshot, SnapshotError> {
    RuntimeSnapshot::read_from_file(path)
}

/// Atomically writes `snapshot` to `path` with owner-only permissions/ACL.
pub fn write_owner_only(path: &Path, snapshot: &RuntimeSnapshot) -> Result<bool, SnapshotError> {
    let serialized = snapshot.to_json_string()?;
    Ok(write_owner_only_bytes(path, serialized.as_bytes())?)
}

fn redact_proxy_label(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some((scheme, rest)) = trimmed.split_once("://")
        && let Some((_creds, host)) = rest.rsplit_once('@')
    {
        return format!("{scheme}://***@{host}");
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn sample_snapshot() -> RuntimeSnapshot {
        let mut headers = BTreeMap::new();
        headers.insert(
            "Authorization".to_string(),
            "Bearer secret-header-token-999".to_string(),
        );
        headers.insert(
            "X-Custom-Header".to_string(),
            "value-secret-abc".to_string(),
        );

        let mut metadata = BTreeMap::new();
        metadata.insert("tier".to_string(), serde_json::json!("pro"));

        let mut rails = BTreeMap::new();
        rails.insert("model".to_string(), vec!["openai/gpt-5".to_string()]);

        let mut paused_rails = BTreeMap::new();
        paused_rails.insert("model".to_string(), vec!["legacy/slow-model".to_string()]);

        let mut proxy_chains = BTreeMap::new();
        proxy_chains.insert(
            "openai".to_string(),
            ProxyChainSnapshot {
                enabled: true,
                rotation: "round_robin".to_string(),
                direct_fallback: false,
                entries: vec![ProxyChainEntrySnapshot {
                    id: "entry-1".to_string(),
                    label: "edge-eu".to_string(),
                    proxy_url: "socks5://proxyuser:proxypass@127.0.0.1:1080".to_string(),
                    kind: "socks5".to_string(),
                    enabled: true,
                }],
            },
        );

        let mut cached_model_counts = BTreeMap::new();
        cached_model_counts.insert("openai".to_string(), 2);

        RuntimeSnapshot {
            schema_version: RUNTIME_SNAPSHOT_SCHEMA_VERSION,
            generation_id: 3,
            emitted_at_unix_ms: 1_760_000_000_123,
            trigger: "admin_apply".to_string(),
            config_dir: "/tmp/mcc".to_string(),
            port: 8083,
            internal_backend_port: Some(18083),
            rust_data_plane_enabled: true,
            server: ServerSnapshot {
                host: "127.0.0.1".to_string(),
                port: 8083,
                log_level: "INFO".to_string(),
                has_inbound_auth_token: true,
                inbound_auth_token_sha256: Some(
                    "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08".to_string(),
                ),
                proxy_runner_ports: "42000-42999".to_string(),
                remote_port: Some(8183),
            },
            routes: RouteSnapshot {
                default_model: "openai/gpt-5".to_string(),
                rails,
                paused_rails,
                model_fallbacks: BTreeMap::new(),
            },
            providers: vec![ProviderSnapshot {
                provider_id: "openai".to_string(),
                display_name: "OpenAI".to_string(),
                provider_type: "openai".to_string(),
                custom: false,
                base_url: "https://api.openai.com/v1".to_string(),
                enabled: true,
                connected: true,
                models: vec!["gpt-5".to_string(), "gpt-4.1".to_string()],
                headers,
                effective_surfaces: vec!["chat".to_string(), "responses".to_string()],
                proxy_chain: vec!["socks5://proxyuser:proxypass@127.0.0.1:1080".to_string()],
                credentials: vec![CredentialSlotSnapshot {
                    slot_index: 0,
                    kind: "api_key".to_string(),
                    label: "sk-proj-...9876".to_string(),
                    source: "env".to_string(),
                    enabled: true,
                    account_id: Some("acct-1".to_string()),
                    expires_at_unix_s: None,
                    secret: Some("sk-proj-super-secret-value-9876".to_string()),
                    refresh_token: Some("rt-super-secret-refresh-token".to_string()),
                    metadata,
                }],
                credential_rotation_policy: "round_robin".to_string(),
                rate_limit: Some(300),
                rate_window: Some(2),
                max_concurrency: Some(300),
                retry_attempts: Some(2),
                cache_affinity: None,
                marketplace: None,
                preferred_surface: Some("responses".to_string()),
                provider_override_ttl: Some(60),
                image_token_family: Some("openai_patch".to_string()),
            }],
            model_overrides: BTreeMap::new(),
            proxy_chains,
            catalogue: CatalogueSnapshot {
                model_cache_revision: 7,
                models_dev_generation: Some((1234, 5678)),
                cached_model_counts,
                last_refresh_at_unix_s: Some(1_760_000_000.0),
                from_store: false,
            },
            settings: SettingsSnapshot::default(),
            models_metadata: BTreeMap::new(),
            harness_tiers: serde_json::Value::Null,
            marketplace_profiles: serde_json::Value::Null,
        }
    }

    #[test]
    fn validates_good_snapshot_and_round_trips_json() {
        let snap = sample_snapshot();
        snap.validate().expect("valid snapshot");

        let json = to_json_string(&snap).expect("serialize");
        let parsed = from_json_str(&json).expect("deserialize");
        assert_eq!(parsed, snap);
    }

    #[test]
    fn rejects_unsupported_schema_version() {
        let mut snap = sample_snapshot();
        snap.schema_version = 99;
        let err = snap
            .validate()
            .expect_err("must reject wrong schema_version");
        assert!(matches!(
            err,
            SnapshotError::UnsupportedSchemaVersion {
                expected: 1,
                actual: 99
            }
        ));
    }

    #[test]
    fn rejects_zero_port_and_mismatched_server_port() {
        let mut snap = sample_snapshot();
        snap.port = 0;
        assert!(snap.validate().is_err());

        let mut snap2 = sample_snapshot();
        snap2.server.port = 8084;
        assert!(snap2.validate().is_err());
    }

    #[test]
    fn rejects_empty_and_duplicate_provider_ids() {
        let mut empty = sample_snapshot();
        empty.providers[0].provider_id = "  ".to_string();
        assert!(empty.validate().is_err());

        let mut dup = sample_snapshot();
        dup.providers.push(dup.providers[0].clone());
        let err = dup.validate().expect_err("must reject duplicate provider");
        assert!(err.to_string().contains("duplicate provider_id"));
    }

    #[test]
    fn rejects_invalid_credential_slot_indices() {
        let mut dup_slot = sample_snapshot();
        let second = dup_slot.providers[0].credentials[0].clone();
        dup_slot.providers[0].credentials.push(second);
        assert!(dup_slot.validate().is_err());

        let mut bad_range = sample_snapshot();
        bad_range.providers[0].credentials[0].slot_index = 4;
        assert!(bad_range.validate().is_err());
    }

    #[test]
    fn redaction_never_leaks_secrets_refresh_tokens_or_header_values() {
        let snap = sample_snapshot();
        let summary = snap.redacted_summary();
        let summary_json = serde_json::to_string(&summary).expect("serialize summary");

        assert!(!summary_json.contains("sk-proj-super-secret-value-9876"));
        assert!(!summary_json.contains("rt-super-secret-refresh-token"));
        assert!(!summary_json.contains("secret-header-token-999"));
        assert!(!summary_json.contains("value-secret-abc"));
        assert!(!summary_json.contains("proxypass"));
        assert!(
            !summary_json
                .contains("9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08")
        );
        assert!(summary_json.contains("Authorization"));
        assert!(summary_json.contains("X-Custom-Header"));
        assert_eq!(summary.provider_count, 1);
        assert!(summary.providers[0].credential_slots[0].has_secret);
        assert!(summary.providers[0].credential_slots[0].has_refresh_token);
    }

    #[test]
    fn write_owner_only_and_read_from_file_round_trip() {
        let snap = sample_snapshot();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("mcc-snap-test-{nanos}"));
        let path = dir.join("runtime_snapshot.json");

        let restricted = write_owner_only(&path, &snap).expect("write snapshot");
        assert!(restricted);
        let loaded = read_from_file(&path).expect("read snapshot");
        loaded.validate().expect("loaded snapshot validates");
        assert_eq!(loaded, snap);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn deserializes_minimal_legacy_snapshot_with_serde_defaults() {
        let legacy_json = serde_json::json!({
            "schema_version": 1,
            "generation_id": 42,
            "emitted_at_unix_ms": 1_760_000_000_000_i64,
            "trigger": "legacy",
            "config_dir": "/tmp/mcc",
            "port": 8082,
            "server": {
                "host": "127.0.0.1",
                "port": 8082,
                "log_level": "INFO"
            },
            "providers": [
                {
                    "provider_id": "openai",
                    "display_name": "OpenAI",
                    "provider_type": "openai",
                    "base_url": "https://api.openai.com/v1"
                }
            ],
            "models_metadata": {
                "openai/gpt-5": {
                    "kind": "chat"
                }
            }
        });
        let parsed: RuntimeSnapshot =
            from_json_str(&legacy_json.to_string()).expect("legacy json parses");
        parsed.validate().expect("legacy snapshot validates");
        assert_eq!(parsed.settings.credential_rotation_policy, "failover");
        assert_eq!(parsed.settings.cooldown_policy.seconds, 60.0);
        assert_eq!(parsed.settings.cooldown_policy.step_over_floor, 5.0);
        assert_eq!(parsed.settings.connect_timeout, 60.0);
        assert_eq!(parsed.providers[0].credential_rotation_policy, "");
        assert_eq!(parsed.providers[0].preferred_surface, None);
        assert!(!parsed.models_metadata["openai/gpt-5"].force_no_thinking);
        assert_eq!(
            parsed.models_metadata["openai/gpt-5"].cache_write_1h_price,
            None
        );
    }
}
