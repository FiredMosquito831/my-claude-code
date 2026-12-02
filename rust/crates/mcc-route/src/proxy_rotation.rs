//! Per-provider proxy chain rotation, TLS interception tracking, and exit memory (`IV.8`).
//!
//! Mirrors `core/proxy_rotation.py` and `core/proxy_exit_memory.py`.

use crate::credential_rotation::{RateLimitMode, RotationEngine, RotationStrategy, RotationTuning};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Exact `PROXY_TUNING` parameters from `core/proxy_rotation.py`.
pub const PROXY_TUNING: RotationTuning = RotationTuning {
    rate_limit_mode: RateLimitMode::Fixed,
    rate_limit_seconds: 300.0,
    rate_limit_max_seconds: 3600.0,
    model_bench_escalation: 0,
    lockout_tiers: [60.0, 300.0, 3600.0],
    single_ignores_blocklist: false,
    single_key_forces_slot_zero: false,
};

/// One candidate proxy or direct hop in a proxy chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyCandidate {
    pub url: String,
    pub label: String,
    pub is_direct: bool,
}

/// Tracks upstream reachability failures per proxy hop.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReachabilityLedger {
    failures: HashMap<String, u32>,
    unreachable_until: HashMap<String, f64>,
}

impl ReachabilityLedger {
    pub fn record_failure(&mut self, proxy_key: &str, now_s: f64, cooldown_s: f64) {
        let count = self.failures.entry(proxy_key.to_string()).or_insert(0);
        *count = count.saturating_add(1);
        self.unreachable_until
            .insert(proxy_key.to_string(), now_s + cooldown_s.max(1.0));
    }

    pub fn record_success(&mut self, proxy_key: &str) {
        self.failures.remove(proxy_key);
        self.unreachable_until.remove(proxy_key);
    }

    pub fn is_unreachable(&self, proxy_key: &str, now_s: f64) -> bool {
        self.unreachable_until
            .get(proxy_key)
            .is_some_and(|u| *u > now_s)
    }
}

/// Tracks TLS interception / MITM certificate anomalies per `(proxy_key, host)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InterceptionLedger {
    intercepted_until: HashMap<(String, String), f64>,
}

impl InterceptionLedger {
    pub fn record_interception(&mut self, proxy_key: &str, host: &str, now_s: f64, ttl_s: f64) {
        self.intercepted_until.insert(
            (proxy_key.to_string(), host.to_string()),
            now_s + ttl_s.max(1.0),
        );
    }

    pub fn is_intercepted(&self, proxy_key: &str, host: &str, now_s: f64) -> bool {
        self.intercepted_until
            .get(&(proxy_key.to_string(), host.to_string()))
            .is_some_and(|u| *u > now_s)
    }
}

/// Combined proxy health ledger.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ProxyHealthLedger {
    pub reachability: ReachabilityLedger,
    pub interception: InterceptionLedger,
}

/// Remembers observed exit IPs / proxy selections per `(provider_id, credential_index)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExitMemory {
    preferred_proxy: HashMap<(String, usize), String>,
    observed_exits: HashMap<(String, String), f64>,
}

impl ExitMemory {
    pub fn remember_exit(
        &mut self,
        provider_id: &str,
        credential_index: usize,
        proxy_url: &str,
        exit_ip: Option<&str>,
        now_s: f64,
    ) {
        self.preferred_proxy.insert(
            (provider_id.to_string(), credential_index),
            proxy_url.to_string(),
        );
        if let Some(ip) = exit_ip {
            self.observed_exits
                .insert((provider_id.to_string(), ip.to_string()), now_s);
        }
    }

    pub fn preferred_for(&self, provider_id: &str, credential_index: usize) -> Option<&str> {
        self.preferred_proxy
            .get(&(provider_id.to_string(), credential_index))
            .map(String::as_str)
    }
}

/// Per-provider proxy chain rotation state (`core/proxy_rotation.py`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProxyRotationState {
    pub provider_id: String,
    pub candidates: Vec<ProxyCandidate>,
    pub direct_fallback: bool,
    pub max_switches: usize,
    pub engine: RotationEngine,
    pub health: ProxyHealthLedger,
    pub exit_memory: ExitMemory,
}

impl ProxyRotationState {
    pub fn new(
        provider_id: impl Into<String>,
        candidates: Vec<ProxyCandidate>,
        strategy: RotationStrategy,
        direct_fallback: bool,
        max_switches: usize,
    ) -> Self {
        let count = candidates.len();
        Self {
            provider_id: provider_id.into(),
            candidates,
            direct_fallback,
            max_switches,
            engine: RotationEngine::new(count, strategy, PROXY_TUNING.clone()),
            health: ProxyHealthLedger::default(),
            exit_memory: ExitMemory::default(),
        }
    }

    /// Select next proxy candidate at `now_s`, honoring reachability, interception, and `direct_fallback`.
    pub fn select_proxy(
        &mut self,
        now_s: f64,
        host: &str,
        switches_so_far: usize,
        excluded: &HashSet<usize>,
    ) -> Option<ProxySelection> {
        if switches_so_far > self.max_switches {
            return None;
        }
        let mut effective_excluded = excluded.clone();
        for (idx, cand) in self.candidates.iter().enumerate() {
            if self.health.reachability.is_unreachable(&cand.url, now_s)
                || self
                    .health
                    .interception
                    .is_intercepted(&cand.url, host, now_s)
            {
                effective_excluded.insert(idx);
            }
        }
        if let Some(idx) = self.engine.select(now_s, None, &effective_excluded) {
            return Some(ProxySelection {
                slot_index: Some(idx),
                candidate: self.candidates[idx].clone(),
            });
        }
        if self.direct_fallback {
            return Some(ProxySelection {
                slot_index: None,
                candidate: ProxyCandidate {
                    url: String::new(),
                    label: "direct".to_string(),
                    is_direct: true,
                },
            });
        }
        None
    }

    pub fn record_proxy_transport_failure(
        &mut self,
        slot_index: usize,
        host: &str,
        now_s: f64,
        is_tls_interception: bool,
    ) {
        let Some(cand) = self.candidates.get(slot_index) else {
            return;
        };
        let url = cand.url.clone();
        if is_tls_interception {
            self.health
                .interception
                .record_interception(&url, host, now_s, 3600.0);
        } else {
            self.health.reachability.record_failure(&url, now_s, 60.0);
        }
        self.engine
            .record_hard_failure(slot_index, now_s, "proxy transport failure", None);
    }

    pub fn record_proxy_rate_limit(
        &mut self,
        slot_index: usize,
        now_s: f64,
        retry_after: Option<f64>,
    ) {
        self.engine
            .record_rate_limit(slot_index, now_s, retry_after, None);
    }
}

/// Selected proxy hop or direct fallback.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxySelection {
    pub slot_index: Option<usize>,
    pub candidate: ProxyCandidate,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_proxies_and_falls_back_to_direct_when_enabled() {
        let candidates = vec![
            ProxyCandidate {
                url: "http://p1:8080".to_string(),
                label: "p1".to_string(),
                is_direct: false,
            },
            ProxyCandidate {
                url: "http://p2:8080".to_string(),
                label: "p2".to_string(),
                is_direct: false,
            },
        ];
        let mut state =
            ProxyRotationState::new("anthropic", candidates, RotationStrategy::Failover, true, 2);
        let mut excluded = HashSet::new();
        let first = state
            .select_proxy(100.0, "api.anthropic.com", 0, &excluded)
            .unwrap();
        assert_eq!(first.slot_index, Some(0));

        state.record_proxy_transport_failure(0, "api.anthropic.com", 100.0, true);
        excluded.insert(0);
        let second = state
            .select_proxy(101.0, "api.anthropic.com", 1, &excluded)
            .unwrap();
        assert_eq!(second.slot_index, Some(1));

        excluded.insert(1);
        let direct = state
            .select_proxy(102.0, "api.anthropic.com", 2, &excluded)
            .unwrap();
        assert!(direct.candidate.is_direct);
        assert_eq!(direct.slot_index, None);

        // Exceeding max_switches prevents further selection
        assert!(
            state
                .select_proxy(103.0, "api.anthropic.com", 3, &excluded)
                .is_none()
        );

        // Fixed-mode rate limit cooldown uses PROXY_TUNING.rate_limit_seconds (300s) without exponential doubling
        assert_eq!(PROXY_TUNING.rate_limit_mode, RateLimitMode::Fixed);
        let mut fixed_state = ProxyRotationState::new(
            "openai",
            vec![
                ProxyCandidate {
                    url: "http://p1:8080".to_string(),
                    label: "p1".to_string(),
                    is_direct: false,
                },
                ProxyCandidate {
                    url: "http://p2:8080".to_string(),
                    label: "p2".to_string(),
                    is_direct: false,
                },
            ],
            RotationStrategy::Failover,
            false,
            2,
        );
        fixed_state.record_proxy_rate_limit(0, 100.0, None);
        assert_eq!(fixed_state.engine.slots[0].cooldown_until_s, Some(400.0));
        fixed_state.record_proxy_rate_limit(0, 500.0, None);
        assert_eq!(fixed_state.engine.slots[0].cooldown_until_s, Some(800.0));
    }
}
