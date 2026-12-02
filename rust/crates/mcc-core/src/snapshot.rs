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
}
