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
            "failover" => Self::Failover,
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

/// Exact `PROVIDER_TUNING` parameters from `providers/credential_rotation.py`.
pub const PROVIDER_TUNING: RotationTuning = RotationTuning {
    rate_limit_mode: RateLimitMode::Fixed,
    rate_limit_seconds: 60.0,
    rate_limit_max_seconds: 86_400.0,
    model_bench_escalation: 2,
    lockout_tiers: [300.0, 3600.0, 86_400.0],
    single_ignores_blocklist: false,
    single_key_forces_slot_zero: false,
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
            use_count: 0,
            last_used_s: 0.0,
            last_error: None,
        }
    }

    pub fn is_available(&self, now_s: f64) -> bool {
        match self.health {
            PoolHealthState::Healthy => true,
            PoolHealthState::Cooldown => self.cooldown_until_s.is_none_or(|u| u <= now_s),
            PoolHealthState::Blocked => self.cooldown_until_s.is_some_and(|u| u <= now_s),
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
    pub sticky_index: Option<usize>,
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
            sticky_index: None,
            model_benches: HashMap::new(),
        }
    }

    /// Re-evaluate expired cooldowns / lockouts under explicit clock `now_s`.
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
        if self.strategy == RotationStrategy::Single && self.tuning.single_key_forces_slot_zero {
            if !excluded.contains(&0) {
                return Some(0);
            }
            return None;
        }

        let eligible = |idx: usize, slot: &PoolSlot| -> bool {
            if excluded.contains(&idx) {
                return false;
            }
            let ignore_block =
                self.strategy == RotationStrategy::Single && self.tuning.single_ignores_blocklist;
            if !ignore_block && !slot.is_available(now_s) {
                return false;
            }
            if let Some(m) = model_id
                && self
                    .model_benches
                    .get(&(idx, m.to_string()))
                    .is_some_and(|u| *u > now_s)
            {
                return false;
            }
            true
        };

        let chosen = match self.strategy {
            RotationStrategy::Single | RotationStrategy::Failover => {
                if let Some(sticky) = self.sticky_index
                    && sticky < self.slots.len()
                    && eligible(sticky, &self.slots[sticky])
                {
                    Some(sticky)
                } else {
                    self.slots
                        .iter()
                        .enumerate()
                        .find(|(i, s)| eligible(*i, s))
                        .map(|(i, _)| i)
                }
            }
            RotationStrategy::RoundRobin => {
                let n = self.slots.len();
                let start = self.rr_cursor % n;
                let picked = (0..n)
                    .map(|off| (start + off) % n)
                    .find(|idx| eligible(*idx, &self.slots[*idx]));
                if let Some(idx) = picked {
                    self.rr_cursor = (idx + 1) % n;
                }
                picked
            }
            RotationStrategy::LeastUsed => self
                .slots
                .iter()
                .enumerate()
                .filter(|(i, s)| eligible(*i, s))
                .min_by_key(|(i, s)| (s.use_count, *i))
                .map(|(i, _)| i),
        };

        if let Some(idx) = chosen {
            self.sticky_index = Some(idx);
            self.slots[idx].use_count += 1;
            self.slots[idx].last_used_s = now_s;
        }
        chosen
    }

    pub fn mark_success(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.health = PoolHealthState::Healthy;
            slot.cooldown_until_s = None;
            slot.failure_count = 0;
            slot.last_error = None;
        }
    }

    pub fn record_rate_limit(&mut self, index: usize, now_s: f64, retry_after_s: Option<f64>) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.failure_count = slot.failure_count.saturating_add(1);
            let dur = retry_after_s.unwrap_or_else(|| match self.tuning.rate_limit_mode {
                RateLimitMode::Fixed => self.tuning.rate_limit_seconds,
                RateLimitMode::Exponential => {
                    let mult = 2f64.powi((slot.failure_count.saturating_sub(1)).min(10) as i32);
                    (self.tuning.rate_limit_seconds * mult).min(self.tuning.rate_limit_max_seconds)
                }
            });
            let clamped = dur.clamp(1.0, self.tuning.rate_limit_max_seconds);
            slot.health = PoolHealthState::Cooldown;
            slot.cooldown_until_s = Some(now_s + clamped);
            slot.last_error = Some("rate limited".to_string());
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
            if self.sticky_index == Some(index) {
                self.sticky_index = None;
            }
        }
    }

    /// Bench `(index, model)` and escalate to a whole-key lockout when threshold is met.
    ///
    /// Returns `true` if the bench escalated to a whole-key lockout.
    pub fn bench_model(
        &mut self,
        index: usize,
        model_id: &str,
        now_s: f64,
        duration_s: f64,
        reason: &str,
    ) -> bool {
        self.sweep_expired(now_s);
        let until = now_s + duration_s.max(1.0);
        self.model_benches
            .insert((index, model_id.to_string()), until);

        let threshold = self.tuning.model_bench_escalation;
        if threshold > 0 {
            let distinct_models = self
                .model_benches
                .iter()
                .filter(|((idx, _), u)| *idx == index && **u > now_s)
                .count();
            if distinct_models >= threshold {
                self.record_hard_failure(index, now_s, reason, Some(duration_s));
                return true;
            }
        }
        false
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
    /// - Quota charges whole key only when explicit billing signal matched (`QUOTA_BENCH_REASON`);
    /// - Model rejection / withheld benches `(key_index, model_id)` without marking key unhealthy
    ///   until `>= model_bench_escalation (2)` distinct models are benched.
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
            let dur = failure.retry_after_seconds.unwrap_or(300.0);
            let escalated =
                self.engine
                    .bench_model(key_index, model_id, now_s, dur, &failure.message);
            return FailureDisposition {
                charged_slot_health: escalated,
                benched_model_only: !escalated,
                escalated_to_whole_key: escalated,
            };
        }

        match failure.kind {
            FailureKind::Authentication => {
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
                    let dur = failure.retry_after_seconds.unwrap_or(3600.0);
                    self.engine.record_hard_failure(
                        key_index,
                        now_s,
                        QUOTA_BENCH_REASON,
                        Some(dur),
                    );
                    FailureDisposition {
                        charged_slot_health: true,
                        benched_model_only: false,
                        escalated_to_whole_key: true,
                    }
                } else {
                    self.engine
                        .record_rate_limit(key_index, now_s, failure.retry_after_seconds);
                    FailureDisposition {
                        charged_slot_health: true,
                        benched_model_only: false,
                        escalated_to_whole_key: false,
                    }
                }
            }
            FailureKind::RateLimit => {
                self.engine
                    .record_rate_limit(key_index, now_s, failure.retry_after_seconds);
                FailureDisposition {
                    charged_slot_health: true,
                    benched_model_only: false,
                    escalated_to_whole_key: false,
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
    fn model_bench_escalates_on_second_distinct_model_and_region_refusal_is_exempt() {
        let mut pool = CredentialRotationState::new("anthropic", 3, RotationStrategy::Failover);
        let region_err = classify_provider_failure(
            Some(403),
            "Country, region, or territory not supported",
            &[],
        );
        let disp0 = pool.record_failure(0, "claude-opus-5", 100.0, &region_err);
        assert!(!disp0.charged_slot_health);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);

        let withheld = classify_provider_failure(Some(404), "model_not_found", &[]);
        let disp1 = pool.record_failure(0, "claude-opus-5", 100.0, &withheld);
        assert!(disp1.benched_model_only);
        assert!(!disp1.escalated_to_whole_key);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Healthy);
        // Key 0 still available for another model
        assert_eq!(
            pool.select_key(101.0, Some("claude-sonnet-5"), &HashSet::new()),
            Some(0)
        );
        // Key 0 skipped for claude-opus-5 -> picks key 1
        assert_eq!(
            pool.select_key(101.0, Some("claude-opus-5"), &HashSet::new()),
            Some(1)
        );

        // Second model withheld on key 0 -> escalates to whole-key lockout
        let disp2 = pool.record_failure(0, "claude-haiku-5", 102.0, &withheld);
        assert!(disp2.escalated_to_whole_key);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Blocked);
        assert_eq!(
            pool.select_key(103.0, Some("claude-sonnet-5"), &HashSet::new()),
            Some(1)
        );
    }

    #[test]
    fn quota_sets_canonical_bench_reason() {
        let mut pool = CredentialRotationState::new("openai", 2, RotationStrategy::RoundRobin);
        let quota = classify_provider_failure(Some(402), "insufficient_quota", &[]);
        pool.record_failure(0, "gpt-5", 10.0, &quota);
        assert_eq!(pool.engine.slots[0].health, PoolHealthState::Blocked);
        assert_eq!(
            pool.engine.slots[0].last_error.as_deref(),
            Some(QUOTA_BENCH_REASON)
        );
    }
}
