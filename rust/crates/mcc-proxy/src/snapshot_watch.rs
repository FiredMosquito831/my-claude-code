//! Live `RuntimeSnapshot` state, disk mtime/size watcher, and `/_internal/snapshot` hot swap.

use std::collections::{HashMap, HashSet};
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
    credential_strategy: RotationStrategy,
    proxy_urls: Vec<String>,
    proxy_strategy: RotationStrategy,
    direct_fallback: bool,
}

impl ProviderRuntimePools {
    pub fn from_snapshot(provider: &ProviderSnapshot, snapshot: &RuntimeSnapshot) -> Self {
        let credential_count = provider.credentials.len();
        let raw_policy = if !provider.credential_rotation_policy.trim().is_empty() {
            provider.credential_rotation_policy.as_str()
        } else if !snapshot
            .settings
            .credential_rotation_policy
            .trim()
            .is_empty()
        {
            snapshot.settings.credential_rotation_policy.as_str()
        } else {
            "failover"
        };
        let credential_strategy = RotationStrategy::from_str_lossy(raw_policy);
        let mut creds = CredentialRotationState::new(
            &provider.provider_id,
            credential_count,
            credential_strategy,
        );
        let cp = &snapshot.settings.cooldown_policy;
        if cp.seconds > 0.0 {
            creds.engine.tuning.rate_limit_seconds = cp.seconds;
        }
        if cp.max_seconds > 0.0 {
            creds.engine.tuning.rate_limit_max_seconds = cp.max_seconds;
        }
        if cp.lockout_tiers.len() >= 3 {
            creds.engine.tuning.lockout_tiers = [
                cp.lockout_tiers[0] as f64,
                cp.lockout_tiers[1] as f64,
                cp.lockout_tiers[2] as f64,
            ];
        }
        if let Some(&first_esc) = cp.model_bench_escalation.first() {
            creds.engine.tuning.model_bench_escalation = first_esc as usize;
        }

        let (proxies, proxy_urls, proxy_strategy, direct_fallback) =
            build_proxy_pool(provider, snapshot);

        Self {
            creds,
            proxies,
            credential_count,
            credential_strategy,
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
            let mut pool = ProxyRotationState::new(
                &provider.provider_id,
                candidates,
                strategy,
                chain.direct_fallback,
                3,
            );
            let cp = &snapshot.settings.cooldown_policy;
            if cp.proxy_cooldown_seconds > 0.0 {
                pool.engine.tuning.rate_limit_seconds = cp.proxy_cooldown_seconds;
            }
            if cp.proxy_cooldown_max_seconds > 0.0 {
                pool.engine.tuning.rate_limit_max_seconds = cp.proxy_cooldown_max_seconds;
            }
            if cp.proxy_reachability_tiers.len() >= 3 {
                pool.engine.tuning.lockout_tiers = [
                    cp.proxy_reachability_tiers[0] as f64,
                    cp.proxy_reachability_tiers[1] as f64,
                    cp.proxy_reachability_tiers[2] as f64,
                ];
            }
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
    pub cleared_body_parameters: HashSet<String>,
    pub clear_response_surface: bool,
    pub clear_preferred_surface: bool,
    pub clear_reasoning_preference: bool,
    pub clear_max_output_tokens: bool,
    pub clear_context_length: bool,
    pub clear_prompt_cache_ttl: bool,
    pub clear_marketplace_profile: bool,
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
        match source.get("response_surface") {
            Some(Value::Null) => out.clear_response_surface = true,
            Some(v) => {
                if let Some(s) = v.as_str() {
                    out.response_surface = Some(s.trim().to_ascii_lowercase());
                }
            }
            None => {}
        }
        match source.get("preferred_surface") {
            Some(Value::Null) => out.clear_preferred_surface = true,
            Some(v) => {
                if let Some(s) = v.as_str() {
                    out.preferred_surface = Some(s.trim().to_ascii_lowercase());
                }
            }
            None => {}
        }
        match source.get("reasoning_preference") {
            Some(Value::Null) => out.clear_reasoning_preference = true,
            Some(v) => {
                if let Some(s) = v.as_str() {
                    out.reasoning_preference = Some(s.trim().to_ascii_lowercase());
                }
            }
            None => {}
        }
        match source.get("max_output_tokens") {
            Some(Value::Null) => out.clear_max_output_tokens = true,
            Some(v) => {
                if let Some(n) = v.as_u64() {
                    out.max_output_tokens = Some(n);
                }
            }
            None => {}
        }
        match source.get("context_length") {
            Some(Value::Null) => out.clear_context_length = true,
            Some(v) => {
                if let Some(n) = v.as_u64() {
                    out.context_length = Some(n);
                }
            }
            None => {}
        }
        match source.get("prompt_cache_ttl") {
            Some(Value::Null) => {
                out.clear_prompt_cache_ttl = true;
                out.prompt_cache_ttl = Some("null".to_string());
            }
            Some(v) => {
                if let Some(s) = v.as_str() {
                    out.prompt_cache_ttl = Some(s.trim().to_string());
                } else if let Some(n) = v.as_u64() {
                    out.prompt_cache_ttl = Some(n.to_string());
                }
            }
            None => {}
        }
        match source.get("marketplace_profile") {
            Some(Value::Null) => {
                out.clear_marketplace_profile = true;
                out.marketplace_profile = Some("null".to_string());
            }
            Some(v) => {
                if let Some(s) = v.as_str() {
                    out.marketplace_profile = Some(s.trim().to_string());
                }
            }
            None => {}
        }
        for key in BODY_OVERRIDE_KEYS {
            if let Some(val) = source.get(key) {
                if val.is_null() {
                    out.cleared_body_parameters.insert(key.to_string());
                    out.body_parameters.remove(key);
                } else {
                    out.cleared_body_parameters.remove(key);
                    out.body_parameters.insert(key.to_string(), val.clone());
                }
            }
        }
        out
    }

    fn overlay_from(&mut self, other: &Self) {
        if other.target.is_some() {
            self.target = other.target.clone();
        }
        if other.clear_response_surface {
            self.response_surface = None;
            self.clear_response_surface = true;
        } else if other.response_surface.is_some() {
            self.response_surface = other.response_surface.clone();
            self.clear_response_surface = false;
        }
        if other.clear_preferred_surface {
            self.preferred_surface = None;
            self.clear_preferred_surface = true;
        } else if other.preferred_surface.is_some() {
            self.preferred_surface = other.preferred_surface.clone();
            self.clear_preferred_surface = false;
        }
        if other.clear_reasoning_preference {
            self.reasoning_preference = None;
            self.clear_reasoning_preference = true;
        } else if other.reasoning_preference.is_some() {
            self.reasoning_preference = other.reasoning_preference.clone();
            self.clear_reasoning_preference = false;
        }
        if other.clear_max_output_tokens {
            self.max_output_tokens = None;
            self.clear_max_output_tokens = true;
        } else if other.max_output_tokens.is_some() {
            self.max_output_tokens = other.max_output_tokens;
            self.clear_max_output_tokens = false;
        }
        if other.clear_context_length {
            self.context_length = None;
            self.clear_context_length = true;
        } else if other.context_length.is_some() {
            self.context_length = other.context_length;
            self.clear_context_length = false;
        }
        if other.clear_prompt_cache_ttl {
            self.prompt_cache_ttl = Some("null".to_string());
            self.clear_prompt_cache_ttl = true;
        } else if other.prompt_cache_ttl.is_some() {
            self.prompt_cache_ttl = other.prompt_cache_ttl.clone();
            self.clear_prompt_cache_ttl = false;
        }
        if other.clear_marketplace_profile {
            self.marketplace_profile = Some("null".to_string());
            self.clear_marketplace_profile = true;
        } else if other.marketplace_profile.is_some() {
            self.marketplace_profile = other.marketplace_profile.clone();
            self.clear_marketplace_profile = false;
        }
        for k in &other.cleared_body_parameters {
            self.body_parameters.remove(k);
            self.cleared_body_parameters.insert(k.clone());
        }
        for (k, v) in &other.body_parameters {
            self.cleared_body_parameters.remove(k);
            self.body_parameters.insert(k.clone(), v.clone());
        }
    }
}

/// Normalize a provider id, model ref, or harness id into its lookup form
/// matching `config/model_overrides.py::normalize_override_key`.
pub fn normalize_override_key(raw: &str) -> String {
    raw.trim().to_lowercase()
}

/// Provider + model parameter override lookup table.
#[derive(Debug, Clone, Default)]
pub struct ModelOverridesIndex {
    pub provider_entries: HashMap<String, OverrideParams>,
    pub model_entries: HashMap<String, OverrideParams>,
    pub harness_surfaces: HashMap<String, HashMap<String, String>>,
    pub harness_protocols: HashMap<String, String>,
}

impl ModelOverridesIndex {
    pub fn from_snapshot(snapshot: &RuntimeSnapshot) -> Self {
        let mut idx = Self::default();
        if let Some(Value::Object(providers_map)) = snapshot.model_overrides.get("providers") {
            for (k, v) in providers_map {
                let key = normalize_override_key(k);
                if !key.is_empty() {
                    idx.provider_entries
                        .insert(key, OverrideParams::from_value(v));
                }
            }
        }
        if let Some(Value::Object(models_map)) = snapshot.model_overrides.get("models") {
            for (k, v) in models_map {
                let key = normalize_override_key(k);
                if !key.is_empty() {
                    idx.model_entries.insert(key, OverrideParams::from_value(v));
                }
            }
        }
        if let Some(Value::Object(surfaces_map)) = snapshot.model_overrides.get("harness_surfaces")
        {
            for (raw_harness, raw_providers) in surfaces_map {
                let harness_id = normalize_override_key(raw_harness);
                if harness_id.is_empty() {
                    continue;
                }
                let Some(providers_obj) = raw_providers.as_object() else {
                    continue;
                };
                let mut per_provider = HashMap::new();
                for (raw_provider, raw_surface) in providers_obj {
                    let provider_id = normalize_override_key(raw_provider);
                    let Some(surface) = raw_surface.as_str() else {
                        continue;
                    };
                    let cleaned = normalize_override_key(surface);
                    if !provider_id.is_empty() && !cleaned.is_empty() {
                        per_provider.insert(provider_id, cleaned);
                    }
                }
                if !per_provider.is_empty() {
                    idx.harness_surfaces.insert(harness_id, per_provider);
                }
            }
        }
        if let Some(Value::Object(protocols_map)) =
            snapshot.model_overrides.get("harness_protocols")
        {
            for (raw_harness, raw_protocol) in protocols_map {
                let harness_id = normalize_override_key(raw_harness);
                let Some(protocol) = raw_protocol.as_str() else {
                    continue;
                };
                let cleaned = normalize_override_key(protocol);
                if !harness_id.is_empty() && !cleaned.is_empty() {
                    idx.harness_protocols.insert(harness_id, cleaned);
                }
            }
        }
        for (k, v) in &snapshot.model_overrides {
            if matches!(
                k.as_str(),
                "providers" | "models" | "harness_surfaces" | "harness_protocols"
            ) {
                continue;
            }
            let key = normalize_override_key(k);
            if !key.is_empty() {
                idx.model_entries
                    .entry(key)
                    .or_insert_with(|| OverrideParams::from_value(v));
            }
        }
        idx
    }

    pub fn resolve(&self, provider_id: &str, model_ref: &str) -> OverrideParams {
        let mut merged = self
            .provider_entries
            .get(&normalize_override_key(provider_id))
            .cloned()
            .unwrap_or_default();
        if let Some(m) = self.model_entries.get(&normalize_override_key(model_ref)) {
            merged.overlay_from(m);
        }
        merged
    }

    pub fn harness_surfaces_for(&self, harness_id: &str) -> Option<&HashMap<String, String>> {
        let key = normalize_override_key(harness_id);
        if key.is_empty() {
            return None;
        }
        self.harness_surfaces.get(&key)
    }

    pub fn harness_surface(&self, harness_id: &str, provider_id: &str) -> Option<&str> {
        let provider_key = normalize_override_key(provider_id);
        if provider_key.is_empty() {
            return None;
        }
        self.harness_surfaces_for(harness_id)?
            .get(&provider_key)
            .map(String::as_str)
    }

    pub fn harness_protocol(&self, harness_id: &str) -> Option<&str> {
        let key = normalize_override_key(harness_id);
        if key.is_empty() {
            return None;
        }
        self.harness_protocols.get(&key).map(String::as_str)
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
        if matches!(
            k.as_str(),
            "providers" | "models" | "harness_surfaces" | "harness_protocols"
        ) {
            continue;
        }
        if let Some(s) = v.as_str()
            && !s.trim().is_empty()
        {
            out.insert(normalize_override_key(k), s.trim().to_string());
        }
    }
    if let Some(Value::Object(models_map)) = snapshot.model_overrides.get("models") {
        for (k, v) in models_map {
            let key = normalize_override_key(k);
            if key.is_empty() {
                continue;
            }
            if let Some(s) = v.as_str()
                && !s.trim().is_empty()
            {
                out.insert(key, s.trim().to_string());
            } else if let Some(obj) = v.as_object()
                && let Some(target) = obj.get("target").and_then(Value::as_str)
                && !target.trim().is_empty()
            {
                out.insert(key, target.trim().to_string());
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
    last_file_stamp: Arc<Mutex<Option<FileStamp>>>,
}

impl SharedSnapshot {
    pub fn new(snapshot_path: Option<PathBuf>) -> Self {
        Self {
            live: Arc::new(RwLock::new(Arc::new(LiveSnapshotState::default()))),
            pools: Arc::new(Mutex::new(HashMap::new())),
            learned_facts: LearnedFactsStore::new(),
            snapshot_path,
            last_file_stamp: Arc::new(Mutex::new(None)),
        }
    }

    fn last_file_stamp(&self) -> Option<FileStamp> {
        *self.last_file_stamp.lock().expect("snapshot stamp lock")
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
                    && existing.credential_strategy == fresh.credential_strategy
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
        let stamp = read_file_stamp(path);
        let snapshot = RuntimeSnapshot::read_from_file(path)
            .with_context(|| format!("reading runtime snapshot {}", path.display()))?;
        let generation = self.apply_snapshot(snapshot)?;
        *self.last_file_stamp.lock().expect("snapshot stamp lock") = stamp;
        Ok(generation)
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
    let mut last_stamp = if shared.current().snapshot.is_some() {
        shared.last_file_stamp()
    } else {
        None
    };

    Some(tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_millis(250));
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = interval.tick() => {
                    let current_stamp = read_file_stamp(&path);
                    if current_stamp.is_some()
                        && (current_stamp != last_stamp || shared.current().snapshot.is_none())
                        && shared.load_from_path(&path).is_ok()
                    {
                        last_stamp = shared.last_file_stamp().or(current_stamp);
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

#[cfg(test)]
mod tests {
    use super::*;
    use mcc_core::snapshot::{
        CatalogueSnapshot, CredentialSlotSnapshot, RUNTIME_SNAPSHOT_SCHEMA_VERSION, RouteSnapshot,
        ServerSnapshot,
    };
    use std::collections::BTreeMap;

    fn test_cred(slot_index: usize) -> CredentialSlotSnapshot {
        CredentialSlotSnapshot {
            slot_index,
            kind: "api_key".to_string(),
            label: format!("slot-{slot_index}"),
            source: "test".to_string(),
            enabled: true,
            account_id: None,
            expires_at_unix_s: None,
            secret: Some(format!("sk-test-{slot_index}")),
            refresh_token: None,
            metadata: BTreeMap::new(),
        }
    }

    fn test_snapshot(
        provider_policy: &str,
        settings_policy: &str,
        model_overrides: BTreeMap<String, Value>,
    ) -> RuntimeSnapshot {
        let mut snap = RuntimeSnapshot {
            schema_version: RUNTIME_SNAPSHOT_SCHEMA_VERSION,
            generation_id: 1,
            emitted_at_unix_ms: 1000,
            trigger: "test".to_string(),
            config_dir: "/tmp".to_string(),
            port: 8082,
            internal_backend_port: None,
            rust_data_plane_enabled: false,
            server: ServerSnapshot {
                host: "127.0.0.1".to_string(),
                port: 8082,
                log_level: "INFO".to_string(),
                has_inbound_auth_token: false,
                inbound_auth_token_sha256: None,
                proxy_runner_ports: String::new(),
                remote_port: None,
            },
            routes: RouteSnapshot::default(),
            providers: vec![ProviderSnapshot {
                provider_id: "openai".to_string(),
                display_name: "OpenAI".to_string(),
                provider_type: "openai".to_string(),
                custom: false,
                base_url: "https://api.openai.com/v1".to_string(),
                enabled: true,
                connected: true,
                models: vec!["gpt-5".to_string()],
                headers: BTreeMap::new(),
                effective_surfaces: vec!["responses".to_string()],
                proxy_chain: Vec::new(),
                credential_rotation_policy: provider_policy.to_string(),
                rate_limit: None,
                rate_window: None,
                max_concurrency: None,
                retry_attempts: None,
                cache_affinity: None,
                marketplace: None,
                preferred_surface: None,
                provider_override_ttl: None,
                image_token_family: None,
                credentials: vec![test_cred(0), test_cred(1)],
            }],
            model_overrides,
            proxy_chains: BTreeMap::new(),
            catalogue: CatalogueSnapshot::default(),
            settings: Default::default(),
            models_metadata: BTreeMap::new(),
            harness_tiers: Value::Null,
            marketplace_profiles: Value::Null,
        };
        snap.settings.credential_rotation_policy = settings_policy.to_string();
        snap
    }

    #[test]
    fn provider_pools_respect_credential_rotation_policy_and_rebuild_on_change() {
        let rr_snap = test_snapshot("round_robin", "failover", BTreeMap::new());
        let pools = ProviderRuntimePools::from_snapshot(&rr_snap.providers[0], &rr_snap);
        assert_eq!(pools.credential_strategy, RotationStrategy::RoundRobin);

        // Fallback to settings policy when provider field is empty (legacy snapshot compat)
        let fallback_snap = test_snapshot("", "least_used", BTreeMap::new());
        let fallback_pools =
            ProviderRuntimePools::from_snapshot(&fallback_snap.providers[0], &fallback_snap);
        assert_eq!(
            fallback_pools.credential_strategy,
            RotationStrategy::LeastUsed
        );

        // SharedSnapshot rebuilds pools when credential_rotation_policy changes
        let shared = SharedSnapshot::new(None);
        shared.apply_snapshot(rr_snap).expect("apply round_robin");
        {
            let guard = shared.pools().lock().expect("pools lock");
            assert_eq!(
                guard["openai"].credential_strategy,
                RotationStrategy::RoundRobin
            );
        }

        let mut failover_snap = test_snapshot("single", "failover", BTreeMap::new());
        failover_snap.generation_id = 2;
        shared.apply_snapshot(failover_snap).expect("apply single");
        {
            let guard = shared.pools().lock().expect("pools lock");
            assert_eq!(
                guard["openai"].credential_strategy,
                RotationStrategy::Single
            );
        }
    }

    #[test]
    fn model_overrides_index_normalizes_keys_and_separates_harness_maps() {
        let mut model_overrides = BTreeMap::new();
        model_overrides.insert(
            "providers".to_string(),
            serde_json::json!({
                "OpenAI": {
                    "preferred_surface": "responses",
                    "max_output_tokens": 8192
                }
            }),
        );
        model_overrides.insert(
            "models".to_string(),
            serde_json::json!({
                "openai/gpt-5": {
                    "target": "openai/gpt-5-codex",
                    "prompt_cache_ttl": "24h"
                }
            }),
        );
        model_overrides.insert(
            "harness_surfaces".to_string(),
            serde_json::json!({
                "OpenCode": {
                    "ChatGPT_OAuth": "Responses"
                }
            }),
        );
        model_overrides.insert(
            "harness_protocols".to_string(),
            serde_json::json!({
                "Codex": "OpenAI_Responses"
            }),
        );

        let snap = test_snapshot("failover", "failover", model_overrides);
        let idx = ModelOverridesIndex::from_snapshot(&snap);

        assert!(!idx.model_entries.contains_key("harness_surfaces"));
        assert!(!idx.model_entries.contains_key("harness_protocols"));

        let resolved = idx.resolve("OPENAI", "  OpenAI/GPT-5  ");
        assert_eq!(resolved.preferred_surface.as_deref(), Some("responses"));
        assert_eq!(resolved.max_output_tokens, Some(8192));
        assert_eq!(resolved.target.as_deref(), Some("openai/gpt-5-codex"));
        assert_eq!(resolved.prompt_cache_ttl.as_deref(), Some("24h"));

        assert_eq!(
            idx.harness_surface("opencode", "chatgpt_oauth"),
            Some("responses")
        );
        assert_eq!(idx.harness_protocol("CODEX"), Some("openai_responses"));
    }
}
