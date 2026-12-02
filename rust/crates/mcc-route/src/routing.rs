//! Tier chain & route resolution over `mcc_core::snapshot::RuntimeSnapshot`.
//!
//! Mirrors `application/routing.py`, `application/tier_chains.py`,
//! `config/model_refs.py`, and `core/tier_refs.py`.

use mcc_core::snapshot::{ProviderSnapshot, RuntimeSnapshot};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub const MODEL_REF_LIST_SEPARATOR: char = ',';

/// Unique ordered `provider/model` list (used for pause lists).
pub fn parse_model_ref_list(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw.filter(|v| !v.trim().is_empty()) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for cand in s.split(MODEL_REF_LIST_SEPARATOR) {
        let trimmed = cand.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

/// Ordered fallback chain preserving repeats (`config/model_refs.py::parse_model_ref_chain`).
pub fn parse_model_ref_chain(raw: Option<&str>) -> Vec<String> {
    let Some(s) = raw.filter(|v| !v.trim().is_empty()) else {
        return Vec::new();
    };
    s.split(MODEL_REF_LIST_SEPARATOR)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .collect()
}

/// Normalize a requested tier or model alias (`mcc/good`, `opus`, `claude-sonnet-5`, etc.)
/// to the canonical route key in `RuntimeSnapshot::routes.rails`.
pub fn normalize_tier_key(raw: &str) -> String {
    let lowered = raw.trim().to_ascii_lowercase();
    match lowered.as_str() {
        "" | "default" => "default".to_string(),
        "cyber" | "mcc/cyber" | "mythos" => "mythos".to_string(),
        "best" | "mcc/best" | "fable" => "fable".to_string(),
        "good" | "mcc/good" | "opus" => "opus".to_string(),
        "medium" | "mcc/medium" | "sonnet" => "sonnet".to_string(),
        "cheap" | "mcc/cheap" | "haiku" => "haiku".to_string(),
        "vision" | "mcc/vision" => "vision".to_string(),
        other => {
            if other.contains("mythos") {
                "mythos".to_string()
            } else if other.contains("fable") {
                "fable".to_string()
            } else if other.contains("opus") {
                "opus".to_string()
            } else if other.contains("sonnet") {
                "sonnet".to_string()
            } else if other.contains("haiku") {
                "haiku".to_string()
            } else {
                other.to_string()
            }
        }
    }
}

/// One resolved `(provider_id, model_id)` candidate in a tier chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RouteCandidate {
    pub model_ref: String,
    pub provider_id: String,
    pub model_id: String,
    pub is_primary: bool,
    pub is_paused: bool,
    pub provider_configured: bool,
}

/// Resolved route plan for one request tier.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutePlan {
    pub requested_tier: String,
    pub resolved_tier: String,
    pub inherited_default: bool,
    pub candidates: Vec<RouteCandidate>,
    pub active_candidates: Vec<RouteCandidate>,
}

/// Input options for `resolve_route_plan`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RouteRequest {
    pub tier_or_model: String,
    #[serde(default)]
    pub model_overrides: HashMap<String, String>,
}

/// Ordered candidate iterator matching `application/routing.py::LazyRouteChain`.
#[derive(Debug, Clone)]
pub struct LazyRouteChain {
    candidates: Vec<RouteCandidate>,
    cursor: usize,
}

impl LazyRouteChain {
    pub fn from_plan(plan: &RoutePlan) -> Self {
        Self {
            candidates: plan.active_candidates.clone(),
            cursor: 0,
        }
    }

    pub fn remaining(&self) -> &[RouteCandidate] {
        &self.candidates[self.cursor..]
    }

    pub fn next_candidate(&mut self) -> Option<RouteCandidate> {
        if self.cursor >= self.candidates.len() {
            return None;
        }
        let item = self.candidates[self.cursor].clone();
        self.cursor += 1;
        Some(item)
    }
}

fn rail_lookup_keys(tier: &str) -> Vec<String> {
    let mut keys = Vec::new();
    let trimmed = tier.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "default" || trimmed == "model" {
        keys.push("default".to_string());
        keys.push("model".to_string());
        return keys;
    }
    keys.push(trimmed.clone());
    if let Some(stripped) = trimmed.strip_prefix("model_") {
        if !stripped.is_empty() {
            keys.push(stripped.to_string());
        }
    } else {
        keys.push(format!("model_{trimmed}"));
    }
    keys
}

fn lookup_rail_list<'a>(
    map: &'a std::collections::BTreeMap<String, Vec<String>>,
    tier: &str,
) -> Option<&'a Vec<String>> {
    for key in rail_lookup_keys(tier) {
        if let Some(list) = map.get(&key)
            && list.iter().any(|s| !s.trim().is_empty())
        {
            return Some(list);
        }
    }
    None
}

fn lookup_override<'a>(overrides: &'a HashMap<String, String>, tier: &str) -> Option<&'a String> {
    for key in rail_lookup_keys(tier) {
        if let Some(val) = overrides.get(&key)
            && !val.trim().is_empty()
        {
            return Some(val);
        }
    }
    None
}

/// Resolve an ordered `RoutePlan` from a `RuntimeSnapshot` respecting `paused_rails` and `model_overrides`.
pub fn resolve_route_plan(snapshot: &RuntimeSnapshot, req: &RouteRequest) -> RoutePlan {
    let requested_key = normalize_tier_key(&req.tier_or_model);
    let mut resolved_key = requested_key.clone();
    let mut inherited_default = false;

    let mut raw_refs: Vec<String> = Vec::new();
    if let Some(override_ref) = lookup_override(&req.model_overrides, &requested_key) {
        raw_refs.push(override_ref.trim().to_string());
    }

    let rail_refs = lookup_rail_list(&snapshot.routes.rails, &requested_key);

    if let Some(list) = rail_refs {
        for r in list {
            let trimmed = r.trim();
            if !trimmed.is_empty() {
                if !raw_refs.is_empty() && raw_refs.len() == 1 && raw_refs[0] == trimmed {
                    continue;
                }
                raw_refs.push(trimmed.to_string());
            }
        }
    } else if req.tier_or_model.contains('/') && !req.tier_or_model.starts_with("mcc/") {
        let direct = req.tier_or_model.trim().to_string();
        if raw_refs.is_empty() {
            raw_refs.push(direct.clone());
        }
        if let Some(fbs) = snapshot.routes.model_fallbacks.get(&direct) {
            for fb in fbs {
                let t = fb.trim();
                if !t.is_empty() {
                    raw_refs.push(t.to_string());
                }
            }
        }
    } else {
        if requested_key != "default" {
            inherited_default = true;
        }
        resolved_key = "default".to_string();
        if let Some(def_list) = lookup_rail_list(&snapshot.routes.rails, "default") {
            for r in def_list {
                let t = r.trim();
                if !t.is_empty() {
                    raw_refs.push(t.to_string());
                }
            }
        } else if !snapshot.routes.default_model.trim().is_empty() {
            let primary = snapshot.routes.default_model.trim().to_string();
            raw_refs.push(primary.clone());
            if let Some(fbs) = snapshot.routes.model_fallbacks.get(&primary) {
                for fb in fbs {
                    let t = fb.trim();
                    if !t.is_empty() {
                        raw_refs.push(t.to_string());
                    }
                }
            }
        }
    }

    let mut paused_set: HashSet<&str> = HashSet::new();
    let mut pause_keys = rail_lookup_keys(&requested_key);
    pause_keys.extend(rail_lookup_keys(&resolved_key));
    pause_keys.push("default".to_string());
    pause_keys.push("model".to_string());
    pause_keys.push("*".to_string());
    for tier_key in &pause_keys {
        if let Some(list) = snapshot.routes.paused_rails.get(tier_key) {
            for entry in list {
                paused_set.insert(entry.as_str());
            }
        }
    }

    let providers_by_id: HashMap<&str, &ProviderSnapshot> = snapshot
        .providers
        .iter()
        .map(|p| (p.provider_id.as_str(), p))
        .collect();

    let mut candidates = Vec::with_capacity(raw_refs.len());
    let mut active_candidates = Vec::with_capacity(raw_refs.len());

    for (idx, model_ref) in raw_refs.into_iter().enumerate() {
        let (provider_id, model_id) = match model_ref.split_once('/') {
            Some((p, m)) => (p.to_string(), m.to_string()),
            None => (String::new(), model_ref.clone()),
        };
        let is_paused = paused_set.contains(model_ref.as_str());
        let provider_configured = if providers_by_id.is_empty() {
            !provider_id.is_empty()
        } else {
            providers_by_id
                .get(provider_id.as_str())
                .is_some_and(|p| p.enabled && (!p.credentials.is_empty() || p.connected))
        };
        let cand = RouteCandidate {
            model_ref,
            provider_id,
            model_id,
            is_primary: idx == 0,
            is_paused,
            provider_configured,
        };
        if !cand.is_paused && cand.provider_configured {
            active_candidates.push(cand.clone());
        }
        candidates.push(cand);
    }

    RoutePlan {
        requested_tier: requested_key,
        resolved_tier: resolved_key,
        inherited_default,
        candidates,
        active_candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mcc_core::snapshot::{
        CatalogueSnapshot, RUNTIME_SNAPSHOT_SCHEMA_VERSION, RouteSnapshot, ServerSnapshot,
    };
    use std::collections::BTreeMap;

    #[test]
    fn resolves_tiers_inheritance_and_paused_rails() {
        let providers = vec![
            ProviderSnapshot {
                provider_id: "anthropic".to_string(),
                display_name: "Anthropic".to_string(),
                provider_type: "anthropic".to_string(),
                custom: false,
                base_url: "https://api.anthropic.com".to_string(),
                enabled: true,
                connected: true,
                models: vec!["claude-opus-5".to_string()],
                headers: BTreeMap::new(),
                effective_surfaces: vec!["messages".to_string()],
                proxy_chain: Vec::new(),
                credentials: Vec::new(),
            },
            ProviderSnapshot {
                provider_id: "openai".to_string(),
                display_name: "OpenAI".to_string(),
                provider_type: "openai".to_string(),
                custom: false,
                base_url: "https://api.openai.com".to_string(),
                enabled: true,
                connected: true,
                models: vec!["gpt-5".to_string()],
                headers: BTreeMap::new(),
                effective_surfaces: vec!["responses".to_string()],
                proxy_chain: Vec::new(),
                credentials: Vec::new(),
            },
        ];
        let mut rails = BTreeMap::new();
        rails.insert(
            "default".to_string(),
            vec![
                "anthropic/claude-opus-5".to_string(),
                "openai/gpt-5".to_string(),
            ],
        );
        let mut paused_rails = BTreeMap::new();
        paused_rails.insert(
            "default".to_string(),
            vec!["anthropic/claude-opus-5".to_string()],
        );
        let snap = RuntimeSnapshot {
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
            routes: RouteSnapshot {
                default_model: "anthropic/claude-opus-5".to_string(),
                rails,
                paused_rails,
                model_fallbacks: BTreeMap::new(),
            },
            providers,
            model_overrides: BTreeMap::new(),
            proxy_chains: BTreeMap::new(),
            catalogue: CatalogueSnapshot::default(),
            settings: Default::default(),
            models_metadata: BTreeMap::new(),
            harness_tiers: serde_json::Value::Null,
        };

        // Unset `sonnet` inherits `default`, skips paused `anthropic/claude-opus-5` in active list
        let plan = resolve_route_plan(
            &snap,
            &RouteRequest {
                tier_or_model: "claude-sonnet-5".to_string(),
                model_overrides: HashMap::new(),
            },
        );
        assert!(plan.inherited_default);
        assert_eq!(plan.resolved_tier, "default");
        assert_eq!(plan.candidates.len(), 2);
        assert_eq!(plan.active_candidates.len(), 1);
        assert_eq!(plan.active_candidates[0].model_ref, "openai/gpt-5");

        // Also resolve Python `RuntimeSnapshot` keys (`model`, `model_opus`, `paused_rails["model_opus"]`).
        let mut py_snap = snap;
        py_snap.routes.rails.clear();
        py_snap.routes.rails.insert(
            "model".to_string(),
            vec!["anthropic/claude-opus-5".to_string()],
        );
        py_snap.routes.rails.insert(
            "model_opus".to_string(),
            vec![
                "anthropic/claude-opus-5".to_string(),
                "openai/gpt-5".to_string(),
            ],
        );
        py_snap.routes.paused_rails.clear();
        py_snap.routes.paused_rails.insert(
            "model_opus".to_string(),
            vec!["anthropic/claude-opus-5".to_string()],
        );
        let py_plan = resolve_route_plan(
            &py_snap,
            &RouteRequest {
                tier_or_model: "mcc/good".to_string(),
                model_overrides: HashMap::new(),
            },
        );
        assert!(!py_plan.inherited_default);
        assert_eq!(py_plan.candidates.len(), 2);
        assert_eq!(py_plan.active_candidates.len(), 1);
        assert_eq!(py_plan.active_candidates[0].model_ref, "openai/gpt-5");
    }
}
