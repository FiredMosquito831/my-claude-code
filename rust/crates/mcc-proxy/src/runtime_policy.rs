//! Cross-request route health tracking, provider rate limiting, marketplace
//! price-ceiling enforcement, cache affinity digests, and image token family lookup.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use mcc_core::snapshot::{ModelMetaSnapshot, ProviderSnapshot, RuntimeSnapshot, SettingsSnapshot};
use mcc_route::FailureKind;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

const CACHE_AFFINITY_HEADER_NAME: &str = "x-affinity";
const CACHE_AFFINITY_DIGEST_PREFIX: &str = "mcc-aff-";
const MAX_CHATGPT_SESSION_CHARS: usize = 256;
const MAX_AFFINITY_SEED_TEXT_CHARS: usize = 4_096;
const PRICE_EPSILON: f64 = 1e-9;

/// Failure kinds that indicate a model/route outage rather than a request property.
pub fn failure_counts_toward_bench(kind: FailureKind) -> bool {
    matches!(
        kind,
        FailureKind::Upstream
            | FailureKind::Overloaded
            | FailureKind::Authentication
            | FailureKind::Permission
    )
}

#[derive(Debug, Clone, Default)]
struct ModelHealthState {
    consecutive_failures: u32,
    outcomes: VecDeque<bool>,
    ejected_until: Option<Instant>,
    benched_at: Option<Instant>,
    last_kind: String,
    last_status: Option<u16>,
    benched_failures: usize,
}

/// Passive outlier detection matching `application/route_health.py::RouteHealthRegistry`.
#[derive(Debug, Default)]
pub struct RouteHealthRegistry {
    models: HashMap<String, ModelHealthState>,
}

impl RouteHealthRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    fn is_enabled(settings: &SettingsSnapshot) -> bool {
        if !settings.fallback_bench_enabled || settings.fallback_eject_seconds <= 0.0 {
            return false;
        }
        if settings
            .fallback_behavior
            .eq_ignore_ascii_case("consecutive")
        {
            settings.fallback_eject_after_failures > 0
        } else {
            settings.fallback_eject_window > 0
        }
    }

    /// Return a human-readable bench reason if `model_ref` is currently ejected.
    pub fn bench_reason(
        &mut self,
        model_ref: &str,
        settings: &SettingsSnapshot,
        now: Instant,
    ) -> Option<String> {
        if !Self::is_enabled(settings) {
            return None;
        }
        let state = self.models.get_mut(model_ref)?;
        let until = state.ejected_until?;
        if now >= until {
            state.ejected_until = None;
            state.consecutive_failures = 0;
            state.outcomes.clear();
            state.benched_at = None;
            state.benched_failures = 0;
            return None;
        }
        let left_s = until.saturating_duration_since(now).as_secs_f64().round();
        let plural = if state.benched_failures == 1 { "" } else { "s" };
        if !settings
            .fallback_behavior
            .eq_ignore_ascii_case("consecutive")
            && settings.fallback_eject_window > 0
        {
            let pct = (settings.fallback_eject_failure_rate * 100.0).round();
            Some(format!(
                "benched: {} {} error{} in the last {} attempts (rate_based >= {}%), {:.0} s left",
                state.benched_failures,
                state.last_kind,
                plural,
                settings.fallback_eject_window,
                pct,
                left_s
            ))
        } else {
            let last = match state.last_status {
                Some(st) => format!("{st} {}", state.last_kind),
                None => state.last_kind.clone(),
            };
            Some(format!(
                "benched: {} consecutive failure{} (last: {}), {:.0} s left",
                state.benched_failures, plural, last, left_s
            ))
        }
    }

    /// Record a successful response for `model_ref`.
    pub fn record_success(&mut self, model_ref: &str, settings: &SettingsSnapshot) {
        let Some(state) = self.models.get_mut(model_ref) else {
            return;
        };
        if settings
            .fallback_behavior
            .eq_ignore_ascii_case("consecutive")
        {
            state.consecutive_failures = 0;
            state.ejected_until = None;
        } else {
            let window = settings.fallback_eject_window.max(1) as usize;
            state.outcomes.push_back(true);
            while state.outcomes.len() > window {
                state.outcomes.pop_front();
            }
        }
    }

    /// Record a candidate failure for `model_ref` if `kind` counts toward benching.
    pub fn record_failure(
        &mut self,
        model_ref: &str,
        kind: FailureKind,
        status_code: Option<u16>,
        settings: &SettingsSnapshot,
        now: Instant,
    ) {
        if !Self::is_enabled(settings) || !failure_counts_toward_bench(kind) {
            return;
        }
        let state = self.models.entry(model_ref.to_string()).or_default();
        state.last_kind = format!("{kind:?}").to_ascii_lowercase();
        state.last_status = status_code;
        let eject_dur = Duration::from_secs_f64(settings.fallback_eject_seconds.max(0.1));

        if settings
            .fallback_behavior
            .eq_ignore_ascii_case("consecutive")
        {
            state.consecutive_failures = state.consecutive_failures.saturating_add(1);
            if state.consecutive_failures >= settings.fallback_eject_after_failures {
                state.ejected_until = Some(now + eject_dur);
                state.benched_at = Some(now);
                state.benched_failures = state.consecutive_failures as usize;
            }
        } else {
            let window = settings.fallback_eject_window.max(1) as usize;
            state.outcomes.push_back(false);
            while state.outcomes.len() > window {
                state.outcomes.pop_front();
            }
            if state.outcomes.len() < settings.fallback_eject_min_samples as usize {
                return;
            }
            let failures = state.outcomes.iter().filter(|&&ok| !ok).count();
            let rate = (failures as f64) / (state.outcomes.len() as f64);
            if rate >= settings.fallback_eject_failure_rate {
                state.ejected_until = Some(now + eject_dur);
                state.benched_at = Some(now);
                state.benched_failures = failures;
            }
        }
    }

    /// Return indexes of `model_refs` that are not currently ejected.
    /// If every candidate is ejected, bypass ejection and return all indexes.
    pub fn usable_indexes(
        &mut self,
        model_refs: &[&str],
        settings: &SettingsSnapshot,
        now: Instant,
    ) -> Vec<usize> {
        let all: Vec<usize> = (0..model_refs.len()).collect();
        if !Self::is_enabled(settings) {
            return all;
        }
        let usable: Vec<usize> = model_refs
            .iter()
            .enumerate()
            .filter_map(|(idx, r)| self.bench_reason(r, settings, now).is_none().then_some(idx))
            .collect();
        if usable.is_empty() { all } else { usable }
    }
}

#[derive(Debug)]
struct LimiterWindow {
    rate_limit: u32,
    rate_window_s: f64,
    max_concurrency: u32,
    timestamps: VecDeque<Instant>,
    blocked_until: Option<Instant>,
}

/// Per-provider proactive sliding window, reactive block, and concurrency cap.
pub struct ProviderRateLimiter {
    window: Mutex<LimiterWindow>,
    semaphore: Arc<Semaphore>,
}

impl ProviderRateLimiter {
    pub fn new(rate_limit: u32, rate_window_s: u32, max_concurrency: u32) -> Self {
        let conc = max_concurrency.max(1);
        Self {
            window: Mutex::new(LimiterWindow {
                rate_limit,
                rate_window_s: f64::from(rate_window_s.max(1)),
                max_concurrency: conc,
                timestamps: VecDeque::new(),
                blocked_until: None,
            }),
            semaphore: Arc::new(Semaphore::new(conc as usize)),
        }
    }

    pub fn matches_config(
        &self,
        rate_limit: u32,
        rate_window_s: u32,
        max_concurrency: u32,
    ) -> bool {
        let guard = self.window.lock().expect("rate limiter lock");
        guard.rate_limit == rate_limit
            && (guard.rate_window_s - f64::from(rate_window_s.max(1))).abs() < f64::EPSILON
            && guard.max_concurrency == max_concurrency.max(1)
    }

    pub fn remaining_reactive_wait(&self) -> f64 {
        let mut guard = self.window.lock().expect("rate limiter lock");
        let Some(until) = guard.blocked_until else {
            return 0.0;
        };
        let now = Instant::now();
        if now >= until {
            guard.blocked_until = None;
            0.0
        } else {
            until.duration_since(now).as_secs_f64()
        }
    }

    pub fn extend_reactive_block(&self, seconds: f64) {
        if seconds <= 0.0 || !seconds.is_finite() {
            return;
        }
        let target = Instant::now() + Duration::from_secs_f64(seconds);
        let mut guard = self.window.lock().expect("rate limiter lock");
        guard.blocked_until = Some(match guard.blocked_until {
            Some(prev) => prev.max(target),
            None => target,
        });
    }

    /// Wait for reactive block + proactive sliding-window slot, then acquire concurrency permit.
    pub async fn acquire(&self, deadline: Option<Instant>) -> Result<OwnedSemaphorePermit, String> {
        loop {
            let sleep_dur = {
                let mut guard = self.window.lock().expect("rate limiter lock");
                let now = Instant::now();
                if let Some(until) = guard.blocked_until {
                    if now < until {
                        Some(until.duration_since(now))
                    } else {
                        guard.blocked_until = None;
                        None
                    }
                } else if guard.rate_limit > 0 && guard.rate_window_s > 0.0 {
                    let window_dur = Duration::from_secs_f64(guard.rate_window_s);
                    while let Some(&front) = guard.timestamps.front() {
                        if now.saturating_duration_since(front) >= window_dur {
                            guard.timestamps.pop_front();
                        } else {
                            break;
                        }
                    }
                    if guard.timestamps.len() >= guard.rate_limit as usize {
                        let oldest = *guard.timestamps.front().expect("non-empty timestamps");
                        let ready_at = oldest + window_dur;
                        Some(
                            ready_at
                                .saturating_duration_since(now)
                                .max(Duration::from_millis(1)),
                        )
                    } else {
                        guard.timestamps.push_back(now);
                        None
                    }
                } else {
                    None
                }
            };

            let Some(dur) = sleep_dur else {
                break;
            };
            if let Some(dl) = deadline {
                let now = Instant::now();
                if now >= dl || now + dur > dl {
                    return Err("Provider rate limiter wait exceeded request budget".to_string());
                }
            }
            tokio::time::sleep(dur).await;
        }

        if let Some(dl) = deadline {
            let rem = dl.saturating_duration_since(Instant::now());
            if rem.is_zero() {
                return Err("Concurrency wait exceeded request budget".to_string());
            }
            tokio::time::timeout(rem, self.semaphore.clone().acquire_owned())
                .await
                .map_err(|_| "Concurrency wait exceeded request budget".to_string())?
                .map_err(|_| "Provider semaphore closed".to_string())
        } else {
            self.semaphore
                .clone()
                .acquire_owned()
                .await
                .map_err(|_| "Provider semaphore closed".to_string())
        }
    }
}

/// Registry of per-provider `ProviderRateLimiter` instances in `GatewayState`.
#[derive(Default)]
pub struct ProviderRateLimiterRegistry {
    limiters: Mutex<HashMap<String, Arc<ProviderRateLimiter>>>,
}

impl ProviderRateLimiterRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_or_update(
        &self,
        provider: &ProviderSnapshot,
        settings: &SettingsSnapshot,
    ) -> Arc<ProviderRateLimiter> {
        let rate_limit = provider.rate_limit.unwrap_or(settings.provider_rate_limit);
        let rate_window = provider
            .rate_window
            .unwrap_or(settings.provider_rate_window);
        let max_conc = provider
            .max_concurrency
            .unwrap_or(settings.provider_max_concurrency)
            .max(1);

        let mut guard = self.limiters.lock().expect("rate limiter registry lock");
        if let Some(existing) = guard.get(&provider.provider_id)
            && existing.matches_config(rate_limit, rate_window, max_conc)
        {
            return existing.clone();
        }
        let fresh = Arc::new(ProviderRateLimiter::new(rate_limit, rate_window, max_conc));
        guard.insert(provider.provider_id.clone(), fresh.clone());
        fresh
    }
}

/// Resolve the `image_token_family` string for a provider snapshot.
pub fn image_token_family_for_provider(provider: &ProviderSnapshot) -> Option<&str> {
    if let Some(ref explicit) = provider.image_token_family {
        let trimmed = explicit.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case("unknown") {
            return Some(trimmed);
        }
    }
    let pid = provider.provider_id.trim().to_ascii_lowercase();
    let ptype = provider.provider_type.trim().to_ascii_lowercase();
    for key in [pid.as_str(), ptype.as_str()] {
        let mapped = match key {
            "anthropic" | "anthropic_oauth" => Some("anthropic"),
            "openai" | "chatgpt_oauth" => Some("openai_patch"),
            "gemini" | "vertex" => Some("gemini"),
            "azure_openai" => Some("openai_tile"),
            "deepseek" => Some("deepseek"),
            "qwencloud" | "qwencloud_coding" | "alibaba" | "alibaba_cn" | "alibaba_coding"
            | "alibaba_coding_cn" => Some("qwen"),
            _ => None,
        };
        if mapped.is_some() {
            return mapped;
        }
    }
    None
}

/// Cache affinity delivery mode for OpenAI-compatible hosts (`cache_affinity.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheAffinityMode {
    Body,
    Header,
    Both,
}

/// Determine active cache affinity mode for a provider, if any.
pub fn resolve_cache_affinity_mode(
    provider: &ProviderSnapshot,
    settings: &SettingsSnapshot,
) -> Option<CacheAffinityMode> {
    if let Some(ref mode) = provider.cache_affinity {
        return match mode.trim().to_ascii_lowercase().as_str() {
            "body" => Some(CacheAffinityMode::Body),
            "header" => Some(CacheAffinityMode::Header),
            "both" => Some(CacheAffinityMode::Both),
            _ => None,
        };
    }
    let pid = provider.provider_id.trim().to_ascii_lowercase();
    let ptype = provider.provider_type.trim().to_ascii_lowercase();
    if (matches!(pid.as_str(), "mistral" | "mistral_vibe") || ptype == "mistral")
        && settings.mistral_prompt_cache_affinity
    {
        return Some(CacheAffinityMode::Both);
    }
    None
}

fn extract_metadata_session_id(body: &Value) -> Option<String> {
    let meta = body.get("metadata")?.as_object()?;
    if let Some(uid) = meta.get("user_id").and_then(Value::as_str) {
        let trimmed = uid.trim();
        if let Some(idx) = trimmed.rfind("session_") {
            let tail = &trimmed[idx + "session_".len()..];
            let valid_len = (8..=128).contains(&tail.len());
            let valid_chars = tail.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
            if valid_len && valid_chars && (idx == 0 || trimmed.as_bytes()[idx - 1] == b'_') {
                return Some(format!("metadata:{tail}"));
            }
        }
    }
    if let Some(sid) = meta.get("session_id").and_then(Value::as_str) {
        let trimmed = sid.trim();
        if !trimmed.is_empty() {
            let capped: String = trimmed.chars().take(MAX_CHATGPT_SESSION_CHARS).collect();
            return Some(format!("metadata:{capped}"));
        }
    }
    None
}

fn extract_opening_turns(body: &Value) -> (String, String) {
    let sys = match body.get("system") {
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|item| {
                item.as_str()
                    .or_else(|| item.get("text").and_then(Value::as_str))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    };
    let mut first_user = String::new();
    if let Some(msgs) = body.get("messages").and_then(Value::as_array) {
        for msg in msgs {
            if msg.get("role").and_then(Value::as_str) != Some("user") {
                continue;
            }
            first_user = match msg.get("content") {
                Some(Value::String(s)) => s.trim().to_string(),
                Some(Value::Array(arr)) => arr
                    .iter()
                    .filter_map(|b| {
                        b.as_str()
                            .or_else(|| b.get("text").and_then(Value::as_str))
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                    })
                    .collect::<Vec<_>>()
                    .join("\n"),
                _ => String::new(),
            };
            if !first_user.is_empty() {
                break;
            }
        }
    }
    (sys, first_user)
}

/// Compute opaque `mcc-aff-...` digest matching `providers/openai_chat/cache_affinity.py`.
pub fn resolve_cache_affinity_digest(
    inbound_headers: &HeaderMap,
    canonical_anthropic: &Value,
) -> Option<String> {
    let header_sid = inbound_headers
        .get("x-claude-code-session-id")
        .or_else(|| inbound_headers.get("x-session-id"))
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let seed = if let Some(sid) = header_sid {
        let capped: String = sid.chars().take(MAX_CHATGPT_SESSION_CHARS).collect();
        format!("header:{capped}")
    } else if let Some(meta_seed) = extract_metadata_session_id(canonical_anthropic) {
        meta_seed
    } else {
        let (sys, user) = extract_opening_turns(canonical_anthropic);
        if sys.is_empty() && user.is_empty() {
            return None;
        }
        let combined: String = format!("{sys}\0{user}")
            .chars()
            .take(MAX_AFFINITY_SEED_TEXT_CHARS)
            .collect();
        format!("messages:{combined}")
    };

    let mut hasher = Sha256::new();
    hasher.update(b"mcc:cache-affinity:v1:");
    hasher.update(seed.as_bytes());
    let digest = hasher.finalize();
    let mut hex32 = String::with_capacity(32);
    for b in &digest[..16] {
        use std::fmt::Write as _;
        let _ = write!(hex32, "{b:02x}");
    }
    Some(format!("{CACHE_AFFINITY_DIGEST_PREFIX}{hex32}"))
}

/// Apply cache affinity body key and/or `x-affinity` header when active for the host.
pub fn apply_cache_affinity(
    mode: CacheAffinityMode,
    digest: &str,
    payload: &mut Value,
    req_headers: &mut reqwest::header::HeaderMap,
    supported_parameters: Option<&[String]>,
) {
    let key_allowed = supported_parameters
        .is_none_or(|list| list.is_empty() || list.iter().any(|p| p == "prompt_cache_key"));
    if matches!(mode, CacheAffinityMode::Body | CacheAffinityMode::Both)
        && key_allowed
        && let Some(obj) = payload.as_object_mut()
    {
        obj.entry("prompt_cache_key".to_string())
            .or_insert_with(|| Value::String(digest.to_string()));
    }
    if matches!(mode, CacheAffinityMode::Header | CacheAffinityMode::Both)
        && let Ok(hv) = reqwest::header::HeaderValue::from_str(digest)
    {
        req_headers.insert(
            reqwest::header::HeaderName::from_static(CACHE_AFFINITY_HEADER_NAME),
            hv,
        );
    }
}

/// Resolved marketplace ceiling headers & bounds for one attempt.
#[derive(Debug, Clone)]
pub struct MarketplaceChoice {
    pub profile: String,
    pub ceiling_in: Option<f64>,
    pub ceiling_out: Option<f64>,
    pub headers: Vec<(String, String)>,
}

fn plain_price_text(value: f64) -> String {
    let s = format!("{value:.6}");
    let trimmed = s.trim_end_matches('0').trim_end_matches('.');
    if trimmed.is_empty() {
        "0".to_string()
    } else {
        trimmed.to_string()
    }
}

fn upstream_prefix(model_id: &str) -> String {
    let trimmed = model_id.trim();
    let Some((head, rest)) = trimmed.split_once('/') else {
        return String::new();
    };
    if rest.is_empty() {
        return String::new();
    }
    let h = head.trim().to_ascii_lowercase();
    if matches!(h.as_str(), "combo" | "free") {
        String::new()
    } else {
        h
    }
}

fn read_market_model_entry(
    config_dir: Option<&Path>,
    model_id: &str,
) -> Option<Map<String, Value>> {
    let dir = config_dir?;
    let path = dir
        .join("cache")
        .join("derived")
        .join("marketplace-inferhub.json");
    let raw = std::fs::read_to_string(path).ok()?;
    let doc: Value = serde_json::from_str(&raw).ok()?;
    let payload = doc.get("payload").unwrap_or(&doc);
    payload
        .get("models")
        .and_then(|m| m.get(model_id))
        .and_then(Value::as_object)
        .cloned()
}

fn extract_official_prices(
    market_entry: Option<&Map<String, Value>>,
    meta: Option<&ModelMetaSnapshot>,
) -> Option<(f64, f64)> {
    if let Some(entry) = market_entry
        && let Some(arr) = entry.get("official").and_then(Value::as_array)
        && arr.len() == 2
        && let (Some(a), Some(b)) = (arr[0].as_f64(), arr[1].as_f64())
    {
        return Some((a, b));
    }
    if let Some(m) = meta
        && let (Some(a), Some(b)) = (m.input_price, m.output_price)
    {
        return Some((a, b));
    }
    None
}

fn extract_levels_price(
    entry: &Map<String, Value>,
    side_key: &str,
    min_key: &str,
    min_accounts: usize,
) -> Option<f64> {
    if let Some(levels) = entry.get(side_key).and_then(Value::as_array) {
        let mut parsed: Vec<(f64, usize)> = levels
            .iter()
            .filter_map(|item| {
                let pair = item.as_array()?;
                if pair.len() != 2 {
                    return None;
                }
                let price = pair[0].as_f64()?;
                let count = pair[1].as_u64()? as usize;
                (price.is_finite() && price >= 0.0 && count > 0).then_some((price, count))
            })
            .collect();
        parsed.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut acc = 0usize;
        for (price, count) in parsed {
            acc += count;
            if acc >= min_accounts {
                return Some(price);
            }
        }
    }
    if min_accounts <= 1
        && let Some(arr) = entry.get("min").and_then(Value::as_array)
    {
        let idx = if min_key == "in" { 0 } else { 1 };
        if let Some(v) = arr.get(idx).and_then(Value::as_f64) {
            return Some(v);
        }
    }
    None
}

/// Resolve and validate `marketplace_profiles` ceiling headers for one attempt.
pub fn resolve_marketplace_choice(
    snapshot: &RuntimeSnapshot,
    provider: &ProviderSnapshot,
    model_id: &str,
    profile_name_opt: Option<&str>,
    meta: Option<&ModelMetaSnapshot>,
    est_input_tokens: i64,
    max_output_tokens: u64,
) -> Result<Option<MarketplaceChoice>, String> {
    if provider
        .marketplace
        .as_deref()
        .is_none_or(|m| m.trim().is_empty())
    {
        return Ok(None);
    }
    let Some(raw_name) = profile_name_opt else {
        return Ok(None);
    };
    let profile_name = raw_name.trim();
    if profile_name.is_empty() || profile_name.eq_ignore_ascii_case("null") {
        return Ok(None);
    }
    let profiles = snapshot
        .marketplace_profiles
        .get("profiles")
        .and_then(Value::as_object);
    let Some(profile) = profiles
        .and_then(|p| p.get(profile_name))
        .and_then(Value::as_object)
    else {
        return Err(format!(
            "Marketplace profile '{profile_name}' not found for {}/{model_id}. MCC sends no request without the ceiling it names.",
            provider.provider_id
        ));
    };

    let kind = profile.get("kind").and_then(Value::as_str).unwrap_or("");
    if kind == "inferhub_decides" {
        return Ok(None);
    }

    let exclude_upstreams: Vec<String> = profile
        .get("exclude_upstreams")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let prefix = upstream_prefix(model_id);
    if !prefix.is_empty() && exclude_upstreams.iter().any(|e| e == &prefix) {
        return Err(format!(
            "Profile '{profile_name}' excludes the upstream '{prefix}', which is {model_id}'s own."
        ));
    }

    let cfg_dir =
        (!snapshot.config_dir.trim().is_empty()).then(|| Path::new(snapshot.config_dir.trim()));
    let market_entry = read_market_model_entry(cfg_dir, model_id);

    let (ceiling_in, ceiling_out) = match kind {
        "max_price" => (
            profile.get("max_input_usd").and_then(Value::as_f64),
            profile.get("max_output_usd").and_then(Value::as_f64),
        ),
        "pct_of_official" => {
            let pct = profile
                .get("percent")
                .and_then(Value::as_f64)
                .unwrap_or(0.0);
            let Some((off_in, off_out)) = extract_official_prices(market_entry.as_ref(), meta)
            else {
                return Err(format!(
                    "No official marketplace price is known for {model_id}, so profile '{profile_name}' cannot compute a ceiling."
                ));
            };
            (Some(off_in * pct / 100.0), Some(off_out * pct / 100.0))
        }
        "cheapest_level_now" | "cheapest_level_min_accounts" => {
            let Some(ref entry) = market_entry else {
                return Err(format!(
                    "No marketplace price levels are known for {model_id}, so profile '{profile_name}' cannot follow the market."
                ));
            };
            let min_accounts = if kind == "cheapest_level_min_accounts" {
                profile
                    .get("min_accounts")
                    .and_then(Value::as_u64)
                    .unwrap_or(1) as usize
            } else {
                1
            };
            let Some(lv_in) = extract_levels_price(entry, "levels_in", "in", min_accounts) else {
                return Err(format!(
                    "Marketplace snapshot has no input level for {model_id} matching profile '{profile_name}'."
                ));
            };
            let Some(lv_out) = extract_levels_price(entry, "levels_out", "out", min_accounts)
            else {
                return Err(format!(
                    "Marketplace snapshot has no output level for {model_id} matching profile '{profile_name}'."
                ));
            };
            let (mut cap_in, mut cap_out) = (
                profile.get("cap_input_usd").and_then(Value::as_f64),
                profile.get("cap_output_usd").and_then(Value::as_f64),
            );
            if let Some(cap_pct) = profile.get("cap_percent").and_then(Value::as_f64) {
                let Some((off_in, off_out)) = extract_official_prices(Some(entry), meta) else {
                    return Err(format!(
                        "No official marketplace price is known for {model_id} to compute cap_percent for '{profile_name}'."
                    ));
                };
                cap_in = Some(off_in * cap_pct / 100.0);
                cap_out = Some(off_out * cap_pct / 100.0);
            }
            (
                Some(cap_in.map_or(lv_in, |c| lv_in.min(c))),
                Some(cap_out.map_or(lv_out, |c| lv_out.min(c))),
            )
        }
        other => {
            return Err(format!(
                "Unsupported marketplace profile kind '{other}' on '{profile_name}'."
            ));
        }
    };

    if let Some(ref entry) = market_entry {
        let lowest_in = extract_levels_price(entry, "levels_in", "in", 1);
        let lowest_out = extract_levels_price(entry, "levels_out", "out", 1);
        let over_in = ceiling_in.is_some_and(|c| lowest_in.is_some_and(|l| l > c + PRICE_EPSILON));
        let over_out =
            ceiling_out.is_some_and(|c| lowest_out.is_some_and(|l| l > c + PRICE_EPSILON));
        if over_in || over_out {
            return Err(format!(
                "No marketplace offer is under your ceiling for {model_id} (profile '{profile_name}')."
            ));
        }
    }

    if let Some(max_req_usd) = profile.get("max_usd_per_request").and_then(Value::as_f64) {
        let (Some(cin), Some(cout)) = (ceiling_in, ceiling_out) else {
            return Err(format!(
                "Profile '{profile_name}' limits a request to ${}, and this request's worst case for {model_id} is unbounded.",
                plain_price_text(max_req_usd)
            ));
        };
        let worst = ((est_input_tokens.max(0) as f64) * cin + (max_output_tokens as f64) * cout)
            / 1_000_000.0;
        if worst > max_req_usd + PRICE_EPSILON {
            return Err(format!(
                "Profile '{profile_name}' limits a request to ${}; this one could cost up to ${} on {model_id}.",
                plain_price_text(max_req_usd),
                plain_price_text(worst)
            ));
        }
    }

    let mut headers = Vec::new();
    if let Some(cin) = ceiling_in {
        headers.push(("x-max-input-price".to_string(), plain_price_text(cin)));
    }
    if let Some(cout) = ceiling_out {
        headers.push(("x-max-output-price".to_string(), plain_price_text(cout)));
    }
    if !exclude_upstreams.is_empty() {
        headers.push(("x-ignore-upstream".to_string(), exclude_upstreams.join(",")));
    }

    Ok(Some(MarketplaceChoice {
        profile: profile_name.to_string(),
        ceiling_in,
        ceiling_out,
        headers,
    }))
}

/// Format a structured `402 no_provider_under_bid` refusal message matching `marketplace.py`.
pub fn format_marketplace_402_message(
    status: u16,
    body_text: &str,
    model_id: &str,
    choice: Option<&MarketplaceChoice>,
) -> Option<String> {
    if status != 402 {
        return None;
    }
    let val: Value = serde_json::from_str(body_text).ok()?;
    let code = val
        .get("error")
        .and_then(|e| e.get("code"))
        .and_then(Value::as_str)
        .or_else(|| val.get("code").and_then(Value::as_str))?;
    if code != "no_provider_under_bid" {
        return None;
    }
    let err_obj = val.get("error").unwrap_or(&val);
    let min_in = err_obj.get("min_input_per_mtok").and_then(Value::as_f64);
    let min_out = err_obj.get("min_output_per_mtok").and_then(Value::as_f64);
    let min_str = format!(
        "{} / {} per Mtok",
        min_in.map_or_else(
            || "uncapped".to_string(),
            |v| format!("${}", plain_price_text(v))
        ),
        min_out.map_or_else(
            || "uncapped".to_string(),
            |v| format!("${}", plain_price_text(v))
        ),
    );
    let whose = match choice {
        Some(ch) => format!(
            "your ceiling (profile '{}': {} / {} per Mtok)",
            ch.profile,
            ch.ceiling_in.map_or_else(
                || "uncapped".to_string(),
                |v| format!("${}", plain_price_text(v))
            ),
            ch.ceiling_out.map_or_else(
                || "uncapped".to_string(),
                |v| format!("${}", plain_price_text(v))
            ),
        ),
        None => "the limit set on your marketplace account".to_string(),
    };
    Some(format!(
        "Marketplace has no offer under {whose} for {model_id}; cheapest now is {min_str}. MCC does not re-bid: raise the ceiling or pick another profile."
    ))
}
