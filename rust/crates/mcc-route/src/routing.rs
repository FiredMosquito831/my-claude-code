//! Tier chain & route resolution over `mcc_core::snapshot::RuntimeSnapshot`.
//!
//! Mirrors `application/routing.py`, `application/tier_chains.py`,
//! `config/model_refs.py`, and `core/tier_refs.py`.

use mcc_core::snapshot::{ProviderSnapshot, RuntimeSnapshot};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

pub const MODEL_REF_LIST_SEPARATOR: char = ',';
pub const GATEWAY_MODEL_ID_PREFIX: &str = "anthropic";
pub const NO_THINKING_GATEWAY_MODEL_ID_PREFIX: &str = "claude-3-freecc-no-thinking";

/// Decoded gateway-encoded model id (`core/gateway_model_ids.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGatewayModelId {
    pub provider_id: String,
    pub provider_model: String,
    pub force_reasoning_off: bool,
}

/// Decode a gateway-prefixed model id (`anthropic/<provider>/<model>` or
/// `claude-3-freecc-no-thinking/<provider>/<model>`).
///
/// Mirrors `core/gateway_model_ids.py::decode_gateway_model_id`: only strips the
/// prefix when at least `<provider>/<model>` remains after it, so `"anthropic/claude-opus-4"`
/// is NOT stripped (it refers to provider `"anthropic"`, model `"claude-opus-4"`), while
/// `"anthropic/openai/gpt-5"` decodes to provider `"openai"`, model `"gpt-5"`.
pub fn decode_gateway_model_id(model_name: &str) -> Option<DecodedGatewayModelId> {
    let trimmed = model_name.trim();
    let (prefix, remainder) = trimmed.split_once('/')?;
    let force_reasoning_off = if prefix == GATEWAY_MODEL_ID_PREFIX {
        false
    } else if prefix == NO_THINKING_GATEWAY_MODEL_ID_PREFIX {
        true
    } else {
        return None;
    };
    let (provider_id, provider_model) = remainder.split_once('/')?;
    let pid = provider_id.trim();
    let pmodel = provider_model.trim();
    if pid.is_empty() || pmodel.is_empty() {
        return None;
    }
    Some(DecodedGatewayModelId {
        provider_id: pid.to_string(),
        provider_model: pmodel.to_string(),
        force_reasoning_off,
    })
}

/// Parsed `mcc/<tier>` or `mcc/<harness_id>/<tier>` alias (`core/tier_refs.py`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedTierRef {
    /// Canonical tier name (`cyber`, `best`, `good`, `medium`, `cheap`, `vision`).
    pub tier: String,
    /// Optional explicit harness id when spelled `mcc/<harness_id>/<tier>`.
    pub harness: Option<String>,
    /// Underlying global rail key (`mythos`, `fable`, `opus`, `sonnet`, `haiku`, `vision`).
    pub rail_name: String,
}

fn canonical_tier_and_rail(tier_word: &str) -> Option<(&'static str, &'static str)> {
    match tier_word.trim().to_ascii_lowercase().as_str() {
        "cyber" => Some(("cyber", "mythos")),
        "best" => Some(("best", "fable")),
        "good" => Some(("good", "opus")),
        "medium" => Some(("medium", "sonnet")),
        "cheap" => Some(("cheap", "haiku")),
        "vision" => Some(("vision", "vision")),
        _ => None,
    }
}

/// Parse `mcc/<tier>`, `mcc/<harness_id>/<tier>`, or gateway-prefixed forms (`anthropic/mcc/...`).
pub fn parse_tier_ref(model_name: &str) -> Option<ParsedTierRef> {
    let trimmed = model_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let candidate = match decode_gateway_model_id(trimmed) {
        Some(decoded) => format!("{}/{}", decoded.provider_id, decoded.provider_model),
        None => trimmed.to_string(),
    };
    let (ns, rest) = candidate.split_once('/')?;
    if !ns.trim().eq_ignore_ascii_case("mcc") {
        return None;
    }
    if let Some((harness_raw, tier_raw)) = rest.split_once('/') {
        if tier_raw.contains('/') {
            return None;
        }
        let harness = harness_raw.trim().to_ascii_lowercase();
        if harness.is_empty() {
            return None;
        }
        let (tier, rail_name) = canonical_tier_and_rail(tier_raw)?;
        return Some(ParsedTierRef {
            tier: tier.to_string(),
            harness: Some(harness),
            rail_name: rail_name.to_string(),
        });
    }
    let (tier, rail_name) = canonical_tier_and_rail(rest)?;
    Some(ParsedTierRef {
        tier: tier.to_string(),
        harness: None,
        rail_name: rail_name.to_string(),
    })
}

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
            } else if other.contains("haiku") {
                "haiku".to_string()
            } else if other.contains("sonnet") {
                "sonnet".to_string()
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

fn provider_is_known_enabled(
    providers_by_id: &HashMap<&str, &ProviderSnapshot>,
    provider_id: &str,
) -> bool {
    if providers_by_id.is_empty() {
        return !provider_id.trim().is_empty();
    }
    providers_by_id
        .get(provider_id.trim())
        .is_some_and(|p| p.enabled)
}

fn direct_provider_model(
    model_name: &str,
    providers_by_id: &HashMap<&str, &ProviderSnapshot>,
) -> Option<(String, String)> {
    let trimmed = model_name.trim();
    if let Some(decoded) = decode_gateway_model_id(trimmed) {
        if decoded.provider_id.eq_ignore_ascii_case("mcc") {
            return None;
        }
        if !provider_is_known_enabled(providers_by_id, &decoded.provider_id) {
            return None;
        }
        return Some((decoded.provider_id, decoded.provider_model));
    }

    let (provider_raw, model_raw) = trimmed.split_once('/')?;
    let provider_id = provider_raw.trim();
    let provider_model = model_raw.trim();
    if provider_id.is_empty()
        || provider_model.is_empty()
        || provider_id.eq_ignore_ascii_case("mcc")
    {
        return None;
    }
    if !provider_is_known_enabled(providers_by_id, provider_id) {
        return None;
    }
    Some((provider_id.to_string(), provider_model.to_string()))
}

struct HarnessTierEntry {
    model: Option<String>,
    fallbacks: Vec<String>,
    paused: Vec<String>,
}

impl HarnessTierEntry {
    fn is_empty(&self) -> bool {
        self.model.is_none() && self.fallbacks.is_empty() && self.paused.is_empty()
    }
}

fn lookup_harness_tier_override(
    snapshot: &RuntimeSnapshot,
    harness: &str,
    tier: &str,
) -> Option<HarnessTierEntry> {
    let harness_lower = harness.trim().to_ascii_lowercase();
    let tier_lower = tier.trim().to_ascii_lowercase();
    if harness_lower.is_empty() || tier_lower.is_empty() {
        return None;
    }
    let harnesses = snapshot.harness_tiers.get("harnesses")?.as_object()?;
    let per_tier = harnesses
        .iter()
        .find(|(k, _)| k.trim().to_ascii_lowercase() == harness_lower)
        .and_then(|(_, v)| v.as_object())?;
    let entry = per_tier
        .iter()
        .find(|(k, _)| k.trim().to_ascii_lowercase() == tier_lower)
        .and_then(|(_, v)| v.as_object())?;

    let model = entry
        .get("model")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);
    let fallbacks = entry
        .get("fallbacks")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let paused = entry
        .get("paused")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let parsed = HarnessTierEntry {
        model,
        fallbacks,
        paused,
    };
    if parsed.is_empty() {
        None
    } else {
        Some(parsed)
    }
}

fn default_chain_refs(snapshot: &RuntimeSnapshot) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(def_list) = lookup_rail_list(&snapshot.routes.rails, "default") {
        for r in def_list {
            let t = r.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
        }
    } else if !snapshot.routes.default_model.trim().is_empty() {
        let primary = snapshot.routes.default_model.trim().to_string();
        out.push(primary.clone());
        if let Some(fbs) = snapshot.routes.model_fallbacks.get(&primary) {
            for fb in fbs {
                let t = fb.trim();
                if !t.is_empty() {
                    out.push(t.to_string());
                }
            }
        }
    }
    out
}

/// Resolve an ordered `RoutePlan` from a `RuntimeSnapshot` respecting `paused_rails` and `model_overrides`.
pub fn resolve_route_plan(snapshot: &RuntimeSnapshot, req: &RouteRequest) -> RoutePlan {
    resolve_route_plan_with_harness(snapshot, req, None)
}

/// Resolve an ordered `RoutePlan` with optional `harness` context for `harness_tiers` overrides.
pub fn resolve_route_plan_with_harness(
    snapshot: &RuntimeSnapshot,
    req: &RouteRequest,
    harness: Option<&str>,
) -> RoutePlan {
    let providers_by_id: HashMap<&str, &ProviderSnapshot> = snapshot
        .providers
        .iter()
        .map(|p| (p.provider_id.as_str(), p))
        .collect();

    let requested_key: String;
    let resolved_key: String;
    let mut inherited_default = false;
    let mut raw_refs: Vec<String> = Vec::new();
    let mut explicit_paused: Option<HashSet<String>> = None;

    if let Some(parsed_tier) = parse_tier_ref(&req.tier_or_model) {
        requested_key = parsed_tier.rail_name.clone();
        let override_ref = lookup_override(&req.model_overrides, &requested_key);
        if let Some(ov) = override_ref {
            raw_refs.push(ov.trim().to_string());
        }

        let (global_refs, global_resolved_key, global_inherited_default) =
            if let Some(list) = lookup_rail_list(&snapshot.routes.rails, &parsed_tier.rail_name) {
                let refs: Vec<String> = list
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                (refs, parsed_tier.rail_name.clone(), false)
            } else {
                (default_chain_refs(snapshot), "default".to_string(), true)
            };

        let effective_harness = parsed_tier
            .harness
            .as_deref()
            .or_else(|| harness.map(str::trim).filter(|s| !s.is_empty()));

        if let Some(h) = effective_harness
            && let Some(tier_override) =
                lookup_harness_tier_override(snapshot, h, &parsed_tier.tier)
        {
            resolved_key = parsed_tier.rail_name.clone();
            inherited_default = false;
            let global_primary = global_refs.first().cloned();
            let global_fallbacks: Vec<String> = if global_refs.len() > 1 {
                global_refs[1..].to_vec()
            } else {
                Vec::new()
            };
            let has_override_model = tier_override.model.is_some();
            let primary = tier_override.model.or(global_primary);
            let fallbacks = if !tier_override.fallbacks.is_empty() {
                tier_override.fallbacks
            } else if has_override_model {
                Vec::new()
            } else {
                global_fallbacks
            };

            let mut chain_refs: Vec<String> = Vec::new();
            for candidate_ref in primary.into_iter().chain(fallbacks) {
                let trimmed = candidate_ref.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Some((pid, _)) = trimmed.split_once('/')
                    && !provider_is_known_enabled(&providers_by_id, pid)
                {
                    continue;
                }
                chain_refs.push(trimmed.to_string());
            }
            if chain_refs.is_empty() && !snapshot.routes.default_model.trim().is_empty() {
                chain_refs.push(snapshot.routes.default_model.trim().to_string());
            }
            for (idx, item) in chain_refs.into_iter().enumerate() {
                if idx == 0
                    && let Some(ov) = override_ref
                    && ov.trim() == item
                {
                    continue;
                }
                raw_refs.push(item);
            }
            explicit_paused = Some(tier_override.paused.into_iter().collect());
        } else {
            resolved_key = global_resolved_key;
            inherited_default = global_inherited_default;
            for (idx, item) in global_refs.into_iter().enumerate() {
                if idx == 0
                    && let Some(ov) = override_ref
                    && ov.trim() == item
                {
                    continue;
                }
                raw_refs.push(item);
            }
        }
    } else if let Some((direct_provider, direct_model)) =
        direct_provider_model(&req.tier_or_model, &providers_by_id)
    {
        let direct_ref = format!("{direct_provider}/{direct_model}");
        requested_key = direct_ref.clone();
        resolved_key = direct_ref.clone();
        if let Some(ov) = req
            .model_overrides
            .get(&direct_ref)
            .or_else(|| req.model_overrides.get(&direct_ref.to_ascii_lowercase()))
            .or_else(|| req.model_overrides.get(req.tier_or_model.trim()))
            .or_else(|| {
                req.model_overrides
                    .get(&req.tier_or_model.trim().to_ascii_lowercase())
            })
            .filter(|v| !v.trim().is_empty())
        {
            raw_refs.push(ov.trim().to_string());
        } else {
            raw_refs.push(direct_ref);
        }
    } else {
        requested_key = normalize_tier_key(&req.tier_or_model);
        let override_ref = lookup_override(&req.model_overrides, &requested_key);
        if let Some(ov) = override_ref {
            raw_refs.push(ov.trim().to_string());
        }

        if let Some(list) = lookup_rail_list(&snapshot.routes.rails, &requested_key) {
            resolved_key = requested_key.clone();
            for (idx, r) in list.iter().enumerate() {
                let trimmed = r.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if idx == 0
                    && let Some(ov) = override_ref
                    && ov.trim() == trimmed
                {
                    continue;
                }
                raw_refs.push(trimmed.to_string());
            }
        } else {
            if requested_key != "default" {
                inherited_default = true;
            }
            resolved_key = "default".to_string();
            for (idx, item) in default_chain_refs(snapshot).into_iter().enumerate() {
                if idx == 0
                    && let Some(ov) = override_ref
                    && ov.trim() == item
                {
                    continue;
                }
                raw_refs.push(item);
            }
        }
    }

    let mut paused_set: HashSet<String> = HashSet::new();
    if let Some(tier_paused) = explicit_paused {
        paused_set = tier_paused;
    } else {
        let mut pause_keys = rail_lookup_keys(&resolved_key);
        pause_keys.push("*".to_string());
        for tier_key in &pause_keys {
            if let Some(list) = snapshot.routes.paused_rails.get(tier_key) {
                for entry in list {
                    paused_set.insert(entry.clone());
                }
            }
        }
    }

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

    fn make_provider(provider_id: &str, models: &[&str]) -> ProviderSnapshot {
        ProviderSnapshot {
            provider_id: provider_id.to_string(),
            display_name: provider_id.to_string(),
            provider_type: provider_id.to_string(),
            custom: false,
            base_url: format!("https://api.{provider_id}.example"),
            enabled: true,
            connected: true,
            models: models.iter().map(|m| (*m).to_string()).collect(),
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
            credentials: Vec::new(),
        }
    }

    fn make_snapshot(
        providers: Vec<ProviderSnapshot>,
        rails: BTreeMap<String, Vec<String>>,
        paused_rails: BTreeMap<String, Vec<String>>,
        model_fallbacks: BTreeMap<String, Vec<String>>,
        harness_tiers: serde_json::Value,
    ) -> RuntimeSnapshot {
        RuntimeSnapshot {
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
                model_fallbacks,
            },
            providers,
            model_overrides: BTreeMap::new(),
            proxy_chains: BTreeMap::new(),
            catalogue: CatalogueSnapshot::default(),
            settings: Default::default(),
            models_metadata: BTreeMap::new(),
            harness_tiers,
            marketplace_profiles: serde_json::Value::Null,
        }
    }

    #[test]
    fn resolves_tiers_inheritance_and_paused_rails() {
        let providers = vec![
            make_provider("anthropic", &["claude-opus-5"]),
            make_provider("openai", &["gpt-5"]),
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
        let snap = make_snapshot(
            providers,
            rails,
            paused_rails,
            BTreeMap::new(),
            serde_json::Value::Null,
        );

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

    #[test]
    fn decodes_gateway_model_id_prefixes_without_breaking_native_anthropic() {
        assert_eq!(
            decode_gateway_model_id("anthropic/openai/gpt-5"),
            Some(DecodedGatewayModelId {
                provider_id: "openai".to_string(),
                provider_model: "gpt-5".to_string(),
                force_reasoning_off: false,
            })
        );
        assert_eq!(decode_gateway_model_id("anthropic/claude-opus-4-6"), None);
        assert_eq!(
            decode_gateway_model_id("claude-3-freecc-no-thinking/openai/gpt-5"),
            Some(DecodedGatewayModelId {
                provider_id: "openai".to_string(),
                provider_model: "gpt-5".to_string(),
                force_reasoning_off: true,
            })
        );
        assert_eq!(
            decode_gateway_model_id("anthropic/mcc/best"),
            Some(DecodedGatewayModelId {
                provider_id: "mcc".to_string(),
                provider_model: "best".to_string(),
                force_reasoning_off: false,
            })
        );
    }

    #[test]
    fn parses_tier_refs_including_harness_scoped_and_gateway_prefixed() {
        assert_eq!(
            parse_tier_ref("mcc/best"),
            Some(ParsedTierRef {
                tier: "best".to_string(),
                harness: None,
                rail_name: "fable".to_string(),
            })
        );
        assert_eq!(
            parse_tier_ref("mcc/good"),
            Some(ParsedTierRef {
                tier: "good".to_string(),
                harness: None,
                rail_name: "opus".to_string(),
            })
        );
        assert_eq!(
            parse_tier_ref("mcc/opencode/good"),
            Some(ParsedTierRef {
                tier: "good".to_string(),
                harness: Some("opencode".to_string()),
                rail_name: "opus".to_string(),
            })
        );
        assert_eq!(
            parse_tier_ref("anthropic/mcc/codex/cheap"),
            Some(ParsedTierRef {
                tier: "cheap".to_string(),
                harness: Some("codex".to_string()),
                rail_name: "haiku".to_string(),
            })
        );
        assert_eq!(parse_tier_ref("openai/gpt-5"), None);
    }

    #[test]
    fn direct_provider_model_containing_tier_word_is_not_captured_by_tier_rails() {
        let providers = vec![
            make_provider("open_router", &["anthropic/claude-opus-4.5"]),
            make_provider("anthropic", &["claude-sonnet-4"]),
        ];
        let mut rails = BTreeMap::new();
        rails.insert(
            "opus".to_string(),
            vec!["anthropic/claude-sonnet-4".to_string()],
        );
        let mut model_fallbacks = BTreeMap::new();
        model_fallbacks.insert(
            "open_router/anthropic/claude-opus-4.5".to_string(),
            vec!["anthropic/claude-sonnet-4".to_string()],
        );
        let snap = make_snapshot(
            providers,
            rails,
            BTreeMap::new(),
            model_fallbacks,
            serde_json::Value::Null,
        );

        for requested in [
            "open_router/anthropic/claude-opus-4.5",
            "anthropic/open_router/anthropic/claude-opus-4.5",
        ] {
            let plan = resolve_route_plan(
                &snap,
                &RouteRequest {
                    tier_or_model: requested.to_string(),
                    model_overrides: HashMap::new(),
                },
            );
            assert_eq!(plan.resolved_tier, "open_router/anthropic/claude-opus-4.5");
            assert_eq!(plan.candidates.len(), 1);
            assert_eq!(
                plan.candidates[0].model_ref,
                "open_router/anthropic/claude-opus-4.5"
            );
            assert_eq!(plan.candidates[0].provider_id, "open_router");
            assert_eq!(plan.candidates[0].model_id, "anthropic/claude-opus-4.5");
        }
    }

    #[test]
    fn preserves_duplicate_refs_in_chain_for_retry_twice() {
        let providers = vec![
            make_provider("openai", &["gpt-5"]),
            make_provider("anthropic", &["claude-sonnet-4"]),
        ];
        let mut rails = BTreeMap::new();
        rails.insert(
            "opus".to_string(),
            vec![
                "openai/gpt-5".to_string(),
                "openai/gpt-5".to_string(),
                "anthropic/claude-sonnet-4".to_string(),
                "openai/gpt-5".to_string(),
            ],
        );
        let snap = make_snapshot(
            providers,
            rails,
            BTreeMap::new(),
            BTreeMap::new(),
            serde_json::Value::Null,
        );
        let plan = resolve_route_plan(
            &snap,
            &RouteRequest {
                tier_or_model: "mcc/good".to_string(),
                model_overrides: HashMap::new(),
            },
        );
        let refs: Vec<&str> = plan
            .active_candidates
            .iter()
            .map(|c| c.model_ref.as_str())
            .collect();
        assert_eq!(
            refs,
            vec![
                "openai/gpt-5",
                "openai/gpt-5",
                "anthropic/claude-sonnet-4",
                "openai/gpt-5"
            ]
        );
    }

    #[test]
    fn resolves_harness_tiers_with_middle_state_and_global_pause_isolation() {
        let providers = vec![
            make_provider("anthropic", &["claude-opus-4", "claude-sonnet-4"]),
            make_provider("openai", &["gpt-5", "gpt-5-mini"]),
        ];
        let mut rails = BTreeMap::new();
        rails.insert(
            "opus".to_string(),
            vec!["anthropic/claude-opus-4".to_string()],
        );
        rails.insert(
            "sonnet".to_string(),
            vec!["anthropic/claude-sonnet-4".to_string()],
        );
        let mut paused_rails = BTreeMap::new();
        paused_rails.insert(
            "sonnet".to_string(),
            vec!["anthropic/claude-sonnet-4".to_string()],
        );
        let harness_tiers = serde_json::json!({
            "harnesses": {
                "opencode": {
                    "good": {
                        "model": "",
                        "fallbacks": ["openai/gpt-5"],
                        "paused": []
                    },
                    "medium": {
                        "model": "anthropic/claude-sonnet-4",
                        "fallbacks": ["openai/gpt-5-mini"],
                        "paused": []
                    }
                }
            }
        });
        let snap = make_snapshot(
            providers,
            rails,
            paused_rails,
            BTreeMap::new(),
            harness_tiers,
        );

        // Middle state: opencode.opus overrides fallbacks only -> keeps global opus primary + harness fallbacks
        let opus_plan = resolve_route_plan(
            &snap,
            &RouteRequest {
                tier_or_model: "mcc/opencode/good".to_string(),
                model_overrides: HashMap::new(),
            },
        );
        let opus_refs: Vec<&str> = opus_plan
            .active_candidates
            .iter()
            .map(|c| c.model_ref.as_str())
            .collect();
        assert_eq!(opus_refs, vec!["anthropic/claude-opus-4", "openai/gpt-5"]);

        // Harness override owns its own paused list: global pause on sonnet does NOT pause opencode.sonnet
        let sonnet_plan = resolve_route_plan_with_harness(
            &snap,
            &RouteRequest {
                tier_or_model: "mcc/medium".to_string(),
                model_overrides: HashMap::new(),
            },
            Some("opencode"),
        );
        let sonnet_refs: Vec<&str> = sonnet_plan
            .active_candidates
            .iter()
            .map(|c| c.model_ref.as_str())
            .collect();
        assert_eq!(
            sonnet_refs,
            vec!["anthropic/claude-sonnet-4", "openai/gpt-5-mini"]
        );
    }
}
