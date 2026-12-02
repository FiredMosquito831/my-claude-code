//! Credential pool rotation, `(key_index, model)` benching, and whole-key escalation (`IV.8`).
//!
//! Mirrors `core/credential_rotation.py` and `providers/credential_rotation.py`.

use crate::failure_policy::{ExecutionFailure, FailureKind};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Reason label written when a key is benched due to an explicit billing/quota error.
pub const QUOTA_BENCH_REASON: &str = "credits exhausted";

/// Credential selection strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RotationStrategy {
    #[default]
    RoundRobin,
    LeastUsed,
    Failover,
    Single,
}

impl RotationStrategy {
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "least_used" => Self::LeastUsed,
            "failover" | "on_error" => Self::Failover,
            "single" => Self::Single,
            _ => Self::RoundRobin,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RateLimitMode {
    Fixed,
    Exponential,
}

/// Tuning constants matching `PROVIDER_TUNING` and `PROXY_TUNING`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RotationTuning {
    pub rate_limit_mode: RateLimitMode,
    pub rate_limit_seconds: f64,
    pub rate_limit_max_seconds: f64,
    pub model_bench_escalation: usize,
    pub lockout_tiers: [f64; 3],
    pub single_ignores_blocklist: bool,
    pub single_key_forces_slot_zero: bool,
}

/// Exact `PROVIDER_TUNING` parameters from `core/credential_rotation.py`.
pub const PROVIDER_TUNING: RotationTuning = RotationTuning {
    rate_limit_mode: RateLimitMode::Fixed,
    rate_limit_seconds: 60.0,
    rate_limit_max_seconds: 86_400.0,
    model_bench_escalation: 2,
    lockout_tiers: [300.0, 3600.0, 86_400.0],
    single_ignores_blocklist: true,
    single_key_forces_slot_zero: true,
};

/// Slot health state in the pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PoolHealthState {
    #[default]
    Healthy,
    Cooldown,
    Blocked,
}

/// Per-slot state in `RotationEngine`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PoolSlot {
    pub index: usize,
    pub health: PoolHealthState,
    pub cooldown_until_s: Option<f64>,
    pub failure_count: u32,
    pub rate_limits: u32,
    pub use_count: u64,
    pub last_used_s: f64,
    pub last_error: Option<String>,
}

impl PoolSlot {
    pub fn new(index: usize) -> Self {
        Self {
            index,
            health: PoolHealthState::Healthy,
            cooldown_until_s: None,
            failure_count: 0,
            rate_limits: 0,
            use_count: 0,
            last_used_s: 0.0,
            last_error: None,
        }
    }

    pub fn is_available(&self, now_s: f64) -> bool {
        match self.health {
            PoolHealthState::Healthy => true,
            PoolHealthState::Cooldown | PoolHealthState::Blocked => {
                self.cooldown_until_s.is_some_and(|u| u <= now_s)
            }
        }
    }
}

/// Generic multi-slot rotation engine shared by credential and proxy pools.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotationEngine {
    pub strategy: RotationStrategy,
    pub tuning: RotationTuning,
    pub slots: Vec<PoolSlot>,
    pub rr_cursor: usize,
    pub model_benches: HashMap<(usize, String), f64>,
}

impl RotationEngine {
    pub fn new(slot_count: usize, strategy: RotationStrategy, tuning: RotationTuning) -> Self {
        let slots = (0..slot_count).map(PoolSlot::new).collect();
        Self {
            strategy,
            tuning,
            slots,
            rr_cursor: 0,
            model_benches: HashMap::new(),
        }
    }

    /// Whether the pool serves slot 0 unconditionally (`core/credential_rotation.py::_forced_single`).
    pub fn forced_single(&self) -> bool {
        (self.strategy == RotationStrategy::Single && self.tuning.single_ignores_blocklist)
            || (self.slots.len() == 1 && self.tuning.single_key_forces_slot_zero)
    }

    /// Re-evaluate expired cooldowns / lockouts and `(key, model)` benches under `now_s`.
    pub fn sweep_expired(&mut self, now_s: f64) {
        for slot in &mut self.slots {
            if slot.health != PoolHealthState::Healthy
                && let Some(until) = slot.cooldown_until_s
                && until <= now_s
            {
                slot.health = PoolHealthState::Healthy;
                slot.cooldown_until_s = None;
            }
        }
        self.model_benches.retain(|_, until| *until > now_s);
    }

    fn slot_selectable(&self, idx: usize, now_s: f64, model_id: Option<&str>) -> bool {
        let Some(slot) = self.slots.get(idx) else {
            return false;
        };
        if !slot.is_available(now_s) {
            return false;
        }
        if let Some(m) = model_id.filter(|s| !s.is_empty())
            && self
                .model_benches
                .get(&(idx, m.to_string()))
                .is_some_and(|u| *u > now_s)
        {
            return false;
        }
        true
    }

    /// Slots currently eligible for selection without mutating counters.
    pub fn selectable_indexes(&mut self, now_s: f64, model_id: Option<&str>) -> Vec<usize> {
        self.sweep_expired(now_s);
        if self.slots.is_empty() {
            return Vec::new();
        }
        if self.forced_single() {
            return vec![0];
        }
        let candidates: Vec<usize> = (0..self.slots.len())
            .filter(|&i| self.slot_selectable(i, now_s, model_id))
            .collect();
        if self.strategy == RotationStrategy::Single {
            return if candidates.contains(&0) {
                vec![0]
            } else {
                Vec::new()
            };
        }
        candidates
    }

    /// Select next slot index deterministically at `now_s`, honoring exclusions and model benches.
    pub fn select(
        &mut self,
        now_s: f64,
        model_id: Option<&str>,
        excluded: &HashSet<usize>,
    ) -> Option<usize> {
        self.sweep_expired(now_s);
        if self.slots.is_empty() {
            return None;
        }
        if self.forced_single() {
            self.slots[0].use_count += 1;
            self.slots[0].last_used_s = now_s;
            return Some(0);
        }

        let candidates: Vec<usize> = (0..self.slots.len())
            .filter(|&idx| !excluded.contains(&idx) && self.slot_selectable(idx, now_s, model_id))
            .collect();
        if candidates.is_empty() {
            return None;
        }

        let chosen = match self.strategy {
            RotationStrategy::Single => {
                if candidates.contains(&0) {
                    Some(0)
                } else {
                    None
                }
            }
            RotationStrategy::Failover => candidates.iter().copied().min(),
            RotationStrategy::RoundRobin => {
                let n = self.slots.len();
                let picked = candidates
                    .iter()
                    .copied()
                    .find(|&i| i >= self.rr_cursor)
                    .or_else(|| candidates.first().copied());
                if let Some(idx) = picked {
                    self.rr_cursor = (idx + 1) % n;
                }
                picked
            }
            RotationStrategy::LeastUsed => candidates.iter().copied().min_by(|&a, &b| {
                let sa = &self.slots[a];
                let sb = &self.slots[b];
                sa.use_count
                    .cmp(&sb.use_count)
                    .then_with(|| sa.last_used_s.total_cmp(&sb.last_used_s))
                    .then_with(|| a.cmp(&b))
            }),
        };

        if let Some(idx) = chosen {
            self.slots[idx].use_count += 1;
            self.slots[idx].last_used_s = now_s;
        }
        chosen
    }

    /// Clear health penalties, failure counters, and all `(index, model)` benches for `index`.
    pub fn mark_success(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.health = PoolHealthState::Healthy;
            slot.cooldown_until_s = None;
            slot.failure_count = 0;
            slot.last_error = None;
        }
        self.model_benches.retain(|(idx, _), _| *idx != index);
    }

    /// Apply a rate-limit cooldown (`_fixed_rate_window` parity).
    ///
    /// Returns `(benched_model_only, escalated_to_whole_key)`.
    pub fn record_rate_limit(
        &mut self,
        index: usize,
        now_s: f64,
        retry_after_s: Option<f64>,
        model_id: Option<&str>,
    ) -> (bool, bool) {
        if index >= self.slots.len() {
            return (false, false);
        }
        self.sweep_expired(now_s);

        let value = match self.tuning.rate_limit_mode {
            RateLimitMode::Fixed => {
                let raw = retry_after_s
                    .filter(|&v| v >= 0.0)
                    .unwrap_or(self.tuning.rate_limit_seconds);
                raw.min(self.tuning.rate_limit_max_seconds)
            }
            RateLimitMode::Exponential => {
                let count = self.slots[index].rate_limits;
                let mult = 2f64.powi(count.min(10) as i32);
                (self.tuning.rate_limit_seconds * mult).min(self.tuning.rate_limit_max_seconds)
            }
        };

        self.slots[index].rate_limits = self.slots[index].rate_limits.saturating_add(1);
        let escalation = self.tuning.model_bench_escalation;
        let model_opt = model_id.filter(|s| !s.is_empty());

        if model_opt.is_none() || escalation == 1 {
            self.slots[index].health = PoolHealthState::Cooldown;
            self.slots[index].cooldown_until_s = Some(now_s + value);
            self.slots[index].last_error = Some("rate limited".to_string());
            return (false, true);
        }

        let model_key = model_opt.expect("checked").to_string();
        let entry = self.model_benches.entry((index, model_key)).or_insert(0.0);
        *entry = (*entry).max(now_s + value);

        if escalation == 0 {
            return (true, false);
        }

        let live_benches: Vec<f64> = self
            .model_benches
            .iter()
            .filter_map(|((idx, _), until)| (*idx == index && *until > now_s).then_some(*until))
            .collect();

        if live_benches.len() < escalation {
            // Slot stays Healthy for other models until threshold is met.
            return (true, false);
        }

        let max_until = live_benches.into_iter().fold(now_s + value, f64::max);
        self.slots[index].health = PoolHealthState::Cooldown;
        self.slots[index].cooldown_until_s = Some(max_until);
        self.slots[index].last_error = Some("rate limited".to_string());
        (false, true)
    }

    pub fn record_quota_bench(
        &mut self,
        index: usize,
        now_s: f64,
        retry_after_s: Option<f64>,
        reason: &str,
    ) {
        if let Some(slot) = self.slots.get_mut(index) {
            let value = retry_after_s
                .filter(|&v| v >= 0.0)
                .unwrap_or(self.tuning.rate_limit_seconds)
                .min(self.tuning.rate_limit_max_seconds);
            slot.health = PoolHealthState::Cooldown;
            slot.cooldown_until_s = Some(now_s + value);
            slot.last_error = Some(reason.to_string());
        }
    }

    pub fn record_hard_failure(
        &mut self,
        index: usize,
        now_s: f64,
        reason: &str,
        explicit_duration_s: Option<f64>,
    ) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.failure_count = slot.failure_count.saturating_add(1);
            let tier_idx = (slot.failure_count.saturating_sub(1) as usize).min(2);
            let dur = explicit_duration_s.unwrap_or(self.tuning.lockout_tiers[tier_idx]);
            slot.health = PoolHealthState::Blocked;
            slot.cooldown_until_s = Some(now_s + dur.max(1.0));
            slot.last_error = Some(reason.to_string());
        }
    }
}

/// Provider-facing credential pool rotation state (`providers/credential_rotation.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CredentialRotationState {
    pub provider_id: String,
    pub engine: RotationEngine,
}

impl CredentialRotationState {
    pub fn new(
        provider_id: impl Into<String>,
        credential_count: usize,
        strategy: RotationStrategy,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            engine: RotationEngine::new(credential_count, strategy, PROVIDER_TUNING.clone()),
        }
    }

    pub fn select_key(
        &mut self,
        now_s: f64,
        model_id: Option<&str>,
        excluded: &HashSet<usize>,
    ) -> Option<usize> {
        self.engine.select(now_s, model_id, excluded)
    }

    /// Record a provider failure against `(key_index, model_id)` honoring `IV.8` exemptions:
    /// - Region refusal 403 rotates without charging credential health;
    /// - `RateLimit` (429) benches `(key_index, model_id)` first via `_fixed_rate_window` and
    ///   escalates to whole-key cooldown once `>= model_bench_escalation (2)` distinct models
    ///   hold live benches;
    /// - `Quota` (402) benches whole key with `QUOTA_BENCH_REASON` only when `is_quota_billing_signal`
    ///   is true; bare 402 rotates without charging slot health;
    /// - `ModelRejected` (400), `is_model_withheld` (404), `FreeTier`, `5xx`, `Timeout`, and
    ///   `Unavailable` NEVER charge credential health or bench keys.
    pub fn record_failure(
        &mut self,
        key_index: usize,
        model_id: &str,
        now_s: f64,
        failure: &ExecutionFailure,
    ) -> FailureDisposition {
        if failure.is_region_refusal {
            return FailureDisposition {
                charged_slot_health: false,
                benched_model_only: false,
                escalated_to_whole_key: false,
            };
        }

        if failure.kind == FailureKind::ModelRejected || failure.is_model_withheld {
            return FailureDisposition {
                charged_slot_health: false,
                benched_model_only: false,
                escalated_to_whole_key: false,
            };
        }

        match failure.kind {
            FailureKind::Authentication | FailureKind::Permission => {
                self.engine
                    .record_hard_failure(key_index, now_s, &failure.message, None);
                FailureDisposition {
                    charged_slot_health: true,
                    benched_model_only: false,
                    escalated_to_whole_key: true,
                }
            }
            FailureKind::Quota => {
                if failure.is_quota_billing_signal {
                    self.engine.record_quota_bench(
                        key_index,
                        now_s,
                        failure.retry_after_seconds,
                        QUOTA_BENCH_REASON,
                    );
                    FailureDisposition {
                        charged_slot_health: true,
                        benched_model_only: false,
                        escalated_to_whole_key: true,
                    }
                } else {
                    FailureDisposition {
                        charged_slot_health: false,
                        benched_model_only: false,
                        escalated_to_whole_key: false,
                    }
                }
            }
            FailureKind::RateLimit => {
                let model_opt = (!model_id.is_empty()).then_some(model_id);
                let (benched_only, escalated) = self.engine.record_rate_limit(
                    key_index,
                    now_s,
                    failure.retry_after_seconds,
                    model_opt,
                );
                FailureDisposition {
                    charged_slot_health: escalated,
                    benched_model_only: benched_only,
                    escalated_to_whole_key: escalated,
                }
            }
            _ => FailureDisposition {
                charged_slot_health: false,
                benched_model_only: false,
                escalated_to_whole_key: false,
            },
        }
    }
}

/// Outcome of applying an `ExecutionFailure` to `CredentialRotationState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureDisposition {
    pub charged_slot_health: bool,
    pub benched_model_only: bool,
    pub escalated_to_whole_key: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::failure_policy::classify_provider_failure;

    #[test]
    fn iv8_rate_limit_benches_model_then_escalates_and_model_rejections_leave_health_untouched() {
        let mut pool = CredentialRotationState::new("anthropic", 3, RotationStrategy::Failover);

        // Region refusal rotates without charging health
        let region_err = classify_provider_failure(
            Some(403),
            "Country, region, or territory not supported",
            &[],
        );
        let disp_region = pool.record_failure(0, "claude-opus-5", 100.0, &region_err);
        assert!(!disp_region.charged_slot_health);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);

        // 400 ModelRejected and 404 model_not_found NEVER charge key health
        let bad_req =
            classify_provider_failure(Some(400), "max_output_tokens must be <= 4096", &[]);
        let disp_400 = pool.record_failure(0, "claude-opus-5", 100.0, &bad_req);
        assert!(!disp_400.charged_slot_health);
        assert!(!disp_400.benched_model_only);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);

        let not_found = classify_provider_failure(Some(404), "model_not_found", &[]);
        let disp_404 = pool.record_failure(0, "claude-opus-5", 100.0, &not_found);
        assert!(!disp_404.charged_slot_health);
        assert!(!disp_404.benched_model_only);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);

        // 1st 429 benches (0, claude-opus-5) only; key 0 stays Healthy for other models!
        let rl1 = classify_provider_failure(
            Some(429),
            "Too many requests",
            &[("Retry-After".to_string(), "30".to_string())],
        );
        let disp_rl1 = pool.record_failure(0, "claude-opus-5", 100.0, &rl1);
        assert!(!disp_rl1.charged_slot_health);
        assert!(disp_rl1.benched_model_only);
        assert!(!disp_rl1.escalated_to_whole_key);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);
        // Key 0 still chosen under Failover for claude-sonnet-5
        assert_eq!(
            pool.select_key(101.0, Some("claude-sonnet-5"), &HashSet::new()),
            Some(0)
        );
        // Key 0 skipped for claude-opus-5 -> picks key 1
        assert_eq!(
            pool.select_key(101.0, Some("claude-opus-5"), &HashSet::new()),
            Some(1)
        );

        // 2nd distinct model 429 on key 0 escalates to whole-key Cooldown (max bench window)
        let rl2 = classify_provider_failure(
            Some(429),
            "Too many requests",
            &[("Retry-After".to_string(), "90".to_string())],
        );
        let disp_rl2 = pool.record_failure(0, "claude-haiku-5", 102.0, &rl2);
        assert!(disp_rl2.charged_slot_health);
        assert!(disp_rl2.escalated_to_whole_key);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Cooldown);
        assert_eq!(pool.engine.slots[0].cooldown_until_s, Some(192.0));
        assert_eq!(
            pool.select_key(103.0, Some("claude-sonnet-5"), &HashSet::new()),
            Some(1)
        );

        // Failover snaps back to slot 0 once cooldown expires at 192.0!
        assert_eq!(
            pool.select_key(195.0, Some("claude-sonnet-5"), &HashSet::new()),
            Some(0)
        );
    }

    #[test]
    fn quota_and_forced_single_semantics_match_python() {
        let mut pool = CredentialRotationState::new("openai", 2, RotationStrategy::RoundRobin);

        // Bare 402 without explicit billing phrase rotates WITHOUT charging health
        let bare_402 = ExecutionFailure {
            kind: FailureKind::Quota,
            status_code: Some(402),
            message: "Payment required".to_string(),
            retry_after_seconds: None,
            is_quota_billing_signal: false,
            is_region_refusal: false,
            is_model_withheld: false,
            retryable: true,
        };
        let d_bare = pool.record_failure(0, "gpt-5", 10.0, &bare_402);
        assert!(!d_bare.charged_slot_health);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);

        // Explicit billing phrase benches whole key for PROVIDER_TUNING.rate_limit_seconds (60s)
        let quota = classify_provider_failure(Some(402), "insufficient_quota", &[]);
        let d_quota = pool.record_failure(0, "gpt-5", 10.0, &quota);
        assert!(d_quota.charged_slot_health);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Cooldown);
        assert_eq!(pool.engine.slots[0].cooldown_until_s, Some(70.0));
        assert_eq!(
            pool.engine.slots[0].last_error.as_deref(),
            Some(QUOTA_BENCH_REASON)
        );

        // mark_success clears all model benches too
        pool.engine
            .model_benches
            .insert((1, "gpt-5".to_string()), 999.0);
        pool.engine.mark_success(1);
        assert!(
            !pool
                .engine
                .model_benches
                .contains_key(&(1, "gpt-5".to_string()))
        );

        // Forced single-key pool serves slot 0 unconditionally even when benched
        let mut single = CredentialRotationState::new("anthropic", 1, RotationStrategy::RoundRobin);
        single.engine.record_hard_failure(0, 10.0, "401", None);
        assert_eq!(
            single.select_key(11.0, Some("claude-sonnet-5"), &HashSet::new()),
            Some(0)
        );
    }
}
