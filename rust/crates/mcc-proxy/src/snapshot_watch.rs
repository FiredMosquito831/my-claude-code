//! Live `RuntimeSnapshot` state, disk mtime/size watcher, and `/_internal/snapshot` hot swap.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use mcc_core::snapshot::{ModelMetaSnapshot, ProviderSnapshot, RuntimeSnapshot};
use mcc_route::{CredentialRotationState, ProxyCandidate, ProxyRotationState, RotationStrategy};
use serde_json::{Map, Value};
use tokio::sync::watch;

use crate::learned_facts::LearnedFactsStore;

/// Mutable per-provider `IV.8` rotation pools preserved across compatible snapshot reloads.
#[derive(Debug, Clone)]
pub struct ProviderRuntimePools {
    pub creds: CredentialRotationState,
    pub proxies: Option<ProxyRotationState>,
    credential_count: usize,
    proxy_urls: Vec<String>,
    proxy_strategy: RotationStrategy,
    direct_fallback: bool,
}

impl ProviderRuntimePools {
    pub fn from_snapshot(provider: &ProviderSnapshot, snapshot: &RuntimeSnapshot) -> Self {
        let credential_count = provider.credentials.len();
        let creds = CredentialRotationState::new(
            &provider.provider_id,
            credential_count,
            RotationStrategy::Failover,
        );

        let (proxies, proxy_urls, proxy_strategy, direct_fallback) =
            build_proxy_pool(provider, snapshot);

        Self {
            creds,
            proxies,
            credential_count,
            proxy_urls,
            proxy_strategy,
            direct_fallback,
        }
    }
}

fn build_proxy_pool(
    provider: &ProviderSnapshot,
    snapshot: &RuntimeSnapshot,
) -> (
    Option<ProxyRotationState>,
    Vec<String>,
    RotationStrategy,
    bool,
) {
    if let Some(chain) = snapshot.proxy_chains.get(&provider.provider_id)
        && chain.enabled
        && !chain.entries.is_empty()
    {
        let mut candidates = Vec::new();
        let mut urls = Vec::new();
        for entry in &chain.entries {
            if !entry.enabled {
                continue;
            }
            let is_direct = entry.kind == "direct" || entry.proxy_url.trim().is_empty();
            urls.push(entry.proxy_url.clone());
            candidates.push(ProxyCandidate {
                url: entry.proxy_url.clone(),
                label: if entry.label.is_empty() {
                    if is_direct {
                        "direct".to_string()
                    } else {
                        entry.proxy_url.clone()
                    }
                } else {
                    entry.label.clone()
                },
                is_direct,
            });
        }
        if !candidates.is_empty() {
            let strategy = RotationStrategy::from_str_lossy(&chain.rotation);
            let pool = ProxyRotationState::new(
                &provider.provider_id,
                candidates,
                strategy,
                chain.direct_fallback,
                3,
            );
            return (Some(pool), urls, strategy, chain.direct_fallback);
        }
    }

    if !provider.proxy_chain.is_empty() {
        let mut candidates = Vec::new();
        let mut urls = Vec::new();
        for raw in &provider.proxy_chain {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let is_direct = trimmed.eq_ignore_ascii_case("direct");
            let url = if is_direct {
                String::new()
            } else {
                trimmed.to_string()
            };
            urls.push(url.clone());
            candidates.push(ProxyCandidate {
                url,
                label: trimmed.to_string(),
                is_direct,
            });
        }
        if !candidates.is_empty() {
            let pool = ProxyRotationState::new(
                &provider.provider_id,
                candidates,
                RotationStrategy::Failover,
                false,
                3,
            );
            return (Some(pool), urls, RotationStrategy::Failover, false);
        }
    }

    (None, Vec::new(), RotationStrategy::Failover, false)
}

const BODY_OVERRIDE_KEYS: [&str; 9] = [
    "frequency_penalty",
    "min_p",
    "presence_penalty",
    "repetition_penalty",
    "seed",
    "stop",
    "temperature",
    "top_k",
    "top_p",
];

/// Merged provider + model override configuration from `model_overrides.json`.
#[derive(Debug, Clone, Default)]
pub struct OverrideParams {
    pub target: Option<String>,
    pub response_surface: Option<String>,
    pub preferred_surface: Option<String>,
    pub reasoning_preference: Option<String>,
    pub max_output_tokens: Option<u64>,
    pub context_length: Option<u64>,
    pub prompt_cache_ttl: Option<String>,
    pub marketplace_profile: Option<String>,
    pub body_parameters: Map<String, Value>,
}

impl OverrideParams {
    fn from_value(v: &Value) -> Self {
        let mut out = Self::default();
        if let Some(s) = v.as_str() {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.target = Some(trimmed.to_string());
            }
            return out;
        }
        let Some(obj) = v.as_object() else {
            return out;
        };
        if let Some(t) = obj.get("target").and_then(Value::as_str)
            && !t.trim().is_empty()
        {
            out.target = Some(t.trim().to_string());
        }
        let source = obj
            .get("parameters")
            .and_then(Value::as_object)
            .unwrap_or(obj);
        if let Some(s) = source.get("response_surface").and_then(Value::as_str) {
            out.response_surface = Some(s.trim().to_ascii_lowercase());
        }
        if let Some(s) = source.get("preferred_surface").and_then(Value::as_str) {
            out.preferred_surface = Some(s.trim().to_ascii_lowercase());
        }
        if let Some(s) = source.get("reasoning_preference").and_then(Value::as_str) {
            out.reasoning_preference = Some(s.trim().to_ascii_lowercase());
        }
        if let Some(n) = source.get("max_output_tokens").and_then(Value::as_u64) {
            out.max_output_tokens = Some(n);
        }
        if let Some(n) = source.get("context_length").and_then(Value::as_u64) {
            out.context_length = Some(n);
        }
        if let Some(s) = source.get("prompt_cache_ttl").and_then(Value::as_str) {
            out.prompt_cache_ttl = Some(s.trim().to_string());
        }
        if let Some(s) = source.get("marketplace_profile").and_then(Value::as_str) {
            out.marketplace_profile = Some(s.trim().to_string());
        }
        for key in BODY_OVERRIDE_KEYS {
            if let Some(val) = source.get(key)
                && !val.is_null()
            {
                out.body_parameters.insert(key.to_string(), val.clone());
            }
        }
        out
    }

    fn overlay_from(&mut self, other: &Self) {
        if other.target.is_some() {
            self.target = other.target.clone();
        }
        if other.response_surface.is_some() {
            self.response_surface = other.response_surface.clone();
        }
        if other.preferred_surface.is_some() {
            self.preferred_surface = other.preferred_surface.clone();
        }
        if other.reasoning_preference.is_some() {
            self.reasoning_preference = other.reasoning_preference.clone();
        }
        if other.max_output_tokens.is_some() {
            self.max_output_tokens = other.max_output_tokens;
        }
        if other.context_length.is_some() {
            self.context_length = other.context_length;
        }
        if other.prompt_cache_ttl.is_some() {
            self.prompt_cache_ttl = other.prompt_cache_ttl.clone();
        }
        if other.marketplace_profile.is_some() {
            self.marketplace_profile = other.marketplace_profile.clone();
        }
        for (k, v) in &other.body_parameters {
            self.body_parameters.insert(k.clone(), v.clone());
        }
    }
}

/// Provider + model parameter override lookup table.
#[derive(Debug, Clone, Default)]
pub struct ModelOverridesIndex {
    pub provider_entries: HashMap<String, OverrideParams>,
    pub model_entries: HashMap<String, OverrideParams>,
}

impl ModelOverridesIndex {
    pub fn from_snapshot(snapshot: &RuntimeSnapshot) -> Self {
        let mut idx = Self::default();
        if let Some(Value::Object(providers_map)) = snapshot.model_overrides.get("providers") {
            for (k, v) in providers_map {
                idx.provider_entries
                    .insert(k.clone(), OverrideParams::from_value(v));
            }
        }
        if let Some(Value::Object(models_map)) = snapshot.model_overrides.get("models") {
            for (k, v) in models_map {
                idx.model_entries
                    .insert(k.clone(), OverrideParams::from_value(v));
            }
        }
        for (k, v) in &snapshot.model_overrides {
            if k == "providers" || k == "models" {
                continue;
            }
            idx.model_entries
                .entry(k.clone())
                .or_insert_with(|| OverrideParams::from_value(v));
        }
        idx
    }

    pub fn resolve(&self, provider_id: &str, model_ref: &str) -> OverrideParams {
        let mut merged = self
            .provider_entries
            .get(provider_id)
            .cloned()
            .unwrap_or_default();
        if let Some(m) = self.model_entries.get(model_ref) {
            merged.overlay_from(m);
        }
        merged
    }
}

/// Glob-based allow/deny visibility filter matching `core/model_visibility.py`.
#[derive(Debug, Clone, Default)]
pub struct ModelVisibility {
    pub allow: Vec<String>,
    pub deny: Vec<String>,
}

impl ModelVisibility {
    pub fn from_raw(allow_raw: &str, deny_raw: &str) -> Self {
        Self {
            allow: parse_visibility_patterns(allow_raw),
            deny: parse_visibility_patterns(deny_raw),
        }
    }

    pub fn is_visible(&self, model_ref: &str) -> bool {
        let lower = model_ref.trim().to_ascii_lowercase();
        if lower.is_empty() {
            return false;
        }
        if self.deny.iter().any(|pat| glob_match_ci(pat, &lower)) {
            return false;
        }
        if self.allow.is_empty() {
            return true;
        }
        self.allow.iter().any(|pat| glob_match_ci(pat, &lower))
    }
}

fn parse_visibility_patterns(raw: &str) -> Vec<String> {
    raw.split([',', '\n', ';'])
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn glob_match_ci(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star_p, mut match_t) = (None, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            match_t = ti;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            match_t += 1;
            ti = match_t;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

/// Immutable compiled view of the current `RuntimeSnapshot`.
#[derive(Debug, Clone, Default)]
pub struct LiveSnapshotState {
    pub snapshot: Option<RuntimeSnapshot>,
    pub providers_by_id: HashMap<String, ProviderSnapshot>,
    pub model_overrides: HashMap<String, String>,
    pub overrides_index: ModelOverridesIndex,
    pub visibility: ModelVisibility,
    pub models_metadata: HashMap<String, ModelMetaSnapshot>,
    pub generation_id: u64,
}

impl LiveSnapshotState {
    pub fn from_snapshot(snapshot: RuntimeSnapshot) -> Self {
        let providers_by_id = snapshot
            .providers
            .iter()
            .map(|p| (p.provider_id.clone(), p.clone()))
            .collect();
        let model_overrides = extract_model_overrides(&snapshot);
        let overrides_index = ModelOverridesIndex::from_snapshot(&snapshot);
        let visibility = ModelVisibility::from_raw(
            &snapshot.settings.model_visibility_allow,
            &snapshot.settings.model_visibility_deny,
        );
        let models_metadata: HashMap<String, ModelMetaSnapshot> = snapshot
            .models_metadata
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        let generation_id = snapshot.generation_id;
        Self {
            snapshot: Some(snapshot),
            providers_by_id,
            model_overrides,
            overrides_index,
            visibility,
            models_metadata,
            generation_id,
        }
    }
}

fn extract_model_overrides(snapshot: &RuntimeSnapshot) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for (k, v) in &snapshot.model_overrides {
        if let Some(s) = v.as_str()
            && !s.trim().is_empty()
        {
            out.insert(k.clone(), s.trim().to_string());
        }
    }
    if let Some(Value::Object(models_map)) = snapshot.model_overrides.get("models") {
        for (k, v) in models_map {
            if let Some(s) = v.as_str()
                && !s.trim().is_empty()
            {
                out.insert(k.clone(), s.trim().to_string());
            } else if let Some(obj) = v.as_object()
                && let Some(target) = obj.get("target").and_then(Value::as_str)
                && !target.trim().is_empty()
            {
                out.insert(k.clone(), target.trim().to_string());
            }
        }
    }
    out
}

/// Lock-free-read shared snapshot + persistent IV.8 rotation pools.
#[derive(Clone)]
pub struct SharedSnapshot {
    live: Arc<RwLock<Arc<LiveSnapshotState>>>,
    pools: Arc<Mutex<HashMap<String, ProviderRuntimePools>>>,
    learned_facts: LearnedFactsStore,
    snapshot_path: Option<PathBuf>,
}

impl SharedSnapshot {
    pub fn new(snapshot_path: Option<PathBuf>) -> Self {
        Self {
            live: Arc::new(RwLock::new(Arc::new(LiveSnapshotState::default()))),
            pools: Arc::new(Mutex::new(HashMap::new())),
            learned_facts: LearnedFactsStore::new(),
            snapshot_path,
        }
    }

    pub fn learned_facts(&self) -> &LearnedFactsStore {
        &self.learned_facts
    }

    pub fn snapshot_path(&self) -> Option<&Path> {
        self.snapshot_path.as_deref()
    }

    /// Read-mostly snapshot handle; acquires read lock only for an `Arc::clone`.
    pub fn current(&self) -> Arc<LiveSnapshotState> {
        self.live.read().expect("live snapshot read lock").clone()
    }

    /// Access mutable `IV.8` pools under a short mutex.
    pub fn pools(&self) -> &Arc<Mutex<HashMap<String, ProviderRuntimePools>>> {
        &self.pools
    }

    /// Validate and atomically swap a new `RuntimeSnapshot`.
    pub fn apply_snapshot(&self, snapshot: RuntimeSnapshot) -> Result<u64> {
        snapshot
            .validate()
            .context("validating incoming runtime snapshot")?;
        if !snapshot.config_dir.trim().is_empty() {
            self.learned_facts
                .sync_dir(Path::new(snapshot.config_dir.trim()));
        }
        let generation = snapshot.generation_id;
        let next_live = Arc::new(LiveSnapshotState::from_snapshot(snapshot.clone()));

        {
            let mut pools_guard = self.pools.lock().expect("provider pools lock");
            let mut updated_pools = HashMap::with_capacity(snapshot.providers.len());
            for provider in &snapshot.providers {
                let fresh = ProviderRuntimePools::from_snapshot(provider, &snapshot);
                if let Some(existing) = pools_guard.get(&provider.provider_id)
                    && existing.credential_count == fresh.credential_count
                    && existing.proxy_urls == fresh.proxy_urls
                    && existing.proxy_strategy == fresh.proxy_strategy
                    && existing.direct_fallback == fresh.direct_fallback
                {
                    updated_pools.insert(provider.provider_id.clone(), existing.clone());
                } else {
                    updated_pools.insert(provider.provider_id.clone(), fresh);
                }
            }
            *pools_guard = updated_pools;
        }

        let mut live_guard = self.live.write().expect("live snapshot write lock");
        *live_guard = next_live;
        Ok(generation)
    }

    /// Read and apply snapshot from `path` if present.
    pub fn load_from_path(&self, path: &Path) -> Result<u64> {
        let snapshot = RuntimeSnapshot::read_from_file(path)
            .with_context(|| format!("reading runtime snapshot {}", path.display()))?;
        self.apply_snapshot(snapshot)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct FileStamp {
    modified: Option<SystemTime>,
    len: u64,
}

fn read_file_stamp(path: &Path) -> Option<FileStamp> {
    let meta = fs::metadata(path).ok()?;
    Some(FileStamp {
        modified: meta.modified().ok(),
        len: meta.len(),
    })
}

/// Spawn background task polling `snapshot_path` every ~250ms for changes.
pub fn spawn_snapshot_watcher(
    shared: SharedSnapshot,
    mut shutdown_rx: watch::Receiver<bool>,
) -> Option<tokio::task::JoinHandle<()>> {
    let path = shared.snapshot_path()?.to_path_buf();
    let mut last_stamp = read_file_stamp(&path);

    Some(tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = interval.tick() => {
                    let current_stamp = read_file_stamp(&path);
                    if current_stamp.is_some()
                        && current_stamp != last_stamp
                        && shared.load_from_path(&path).is_ok()
                    {
                        last_stamp = current_stamp;
                    }
                }
                changed = shutdown_rx.changed() => {
                    if changed.is_err() || *shutdown_rx.borrow() {
                        break;
                    }
                }
            }
        }
    }))
}
