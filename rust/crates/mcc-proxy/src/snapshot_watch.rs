//! Live `RuntimeSnapshot` state, disk mtime/size watcher, and `/_internal/snapshot` hot swap.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use mcc_core::snapshot::{ProviderSnapshot, RuntimeSnapshot};
use mcc_route::{CredentialRotationState, ProxyCandidate, ProxyRotationState, RotationStrategy};
use serde_json::Value;
use tokio::sync::watch;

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

/// Immutable compiled view of the current `RuntimeSnapshot`.
#[derive(Debug, Clone, Default)]
pub struct LiveSnapshotState {
    pub snapshot: Option<RuntimeSnapshot>,
    pub providers_by_id: HashMap<String, ProviderSnapshot>,
    pub model_overrides: HashMap<String, String>,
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
        let generation_id = snapshot.generation_id;
        Self {
            snapshot: Some(snapshot),
            providers_by_id,
            model_overrides,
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
    snapshot_path: Option<PathBuf>,
}

impl SharedSnapshot {
    pub fn new(snapshot_path: Option<PathBuf>) -> Self {
        Self {
            live: Arc::new(RwLock::new(Arc::new(LiveSnapshotState::default()))),
            pools: Arc::new(Mutex::new(HashMap::new())),
            snapshot_path,
        }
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
