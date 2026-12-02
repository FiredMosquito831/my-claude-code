//! Deterministic `IV.8` rotating execution planner for credential + proxy attempts.
//!
//! Enforces three `IV.8` invariants:
//! 1. Never start a background retry timer in request execution (pure state machine, no sleeps/threads).
//! 2. Never switch credential/proxy mid-stream once downstream bytes are committed.
//! 3. Deterministic selection under explicit clock (`now_s`) injection.

use crate::credential_rotation::{CredentialRotationState, FailureDisposition};
use crate::failure_policy::ExecutionFailure;
use crate::proxy_rotation::{ProxyRotationState, ProxySelection};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// One selected `(key_index, proxy)` attempt for a provider request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptSelection {
    pub key_index: usize,
    pub proxy: Option<ProxySelection>,
}

/// Deterministic request-execution state machine upholding all `IV.8` invariants.
#[derive(Debug, Clone)]
pub struct RotatingAttemptPlanner {
    pub provider_id: String,
    pub model_id: String,
    pub host: String,
    pub committed_bytes: bool,
    excluded_keys: HashSet<usize>,
    excluded_proxies: HashSet<usize>,
    proxy_switches: usize,
    current_attempt: Option<AttemptSelection>,
}

impl RotatingAttemptPlanner {
    pub fn new(
        provider_id: impl Into<String>,
        model_id: impl Into<String>,
        host: impl Into<String>,
    ) -> Self {
        Self {
            provider_id: provider_id.into(),
            model_id: model_id.into(),
            host: host.into(),
            committed_bytes: false,
            excluded_keys: HashSet::new(),
            excluded_proxies: HashSet::new(),
            proxy_switches: 0,
            current_attempt: None,
        }
    }

    /// Lock credential and proxy selection once downstream bytes have been emitted (`IV.8`).
    pub fn mark_bytes_committed(&mut self) {
        self.committed_bytes = true;
    }

    pub fn is_committed(&self) -> bool {
        self.committed_bytes
    }

    /// Select the next `(key, proxy)` pair under explicit `now_s`.
    ///
    /// Returns `None` once downstream bytes have committed (`IV.8` post-commit barrier).
    pub fn select_next_attempt(
        &mut self,
        creds: &mut CredentialRotationState,
        proxies: Option<&mut ProxyRotationState>,
        now_s: f64,
    ) -> Option<AttemptSelection> {
        if self.committed_bytes {
            return None;
        }
        let key_index = creds.select_key(now_s, Some(&self.model_id), &self.excluded_keys)?;
        let proxy = proxies.and_then(|p| {
            p.select_proxy(
                now_s,
                &self.host,
                self.proxy_switches,
                &self.excluded_proxies,
            )
        });
        let sel = AttemptSelection { key_index, proxy };
        self.current_attempt = Some(sel.clone());
        Some(sel)
    }

    /// Record an upstream failure prior to byte commit and advance exclusion state.
    pub fn record_pre_commit_failure(
        &mut self,
        creds: &mut CredentialRotationState,
        proxies: Option<&mut ProxyRotationState>,
        now_s: f64,
        failure: &ExecutionFailure,
        is_transport_proxy_error: bool,
    ) -> Option<FailureDisposition> {
        if self.committed_bytes {
            return None;
        }
        let attempt = self.current_attempt.as_ref()?;
        if is_transport_proxy_error
            && let Some(ref psel) = attempt.proxy
            && let Some(slot_idx) = psel.slot_index
            && let Some(pstate) = proxies
        {
            pstate.record_proxy_transport_failure(slot_idx, &self.host, now_s, false);
            self.excluded_proxies.insert(slot_idx);
            self.proxy_switches += 1;
            return None;
        }
        self.excluded_keys.insert(attempt.key_index);
        Some(creds.record_failure(attempt.key_index, &self.model_id, now_s, failure))
    }

    pub fn current_attempt(&self) -> Option<&AttemptSelection> {
        self.current_attempt.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credential_rotation::RotationStrategy;
    use crate::failure_policy::classify_provider_failure;
    use crate::proxy_rotation::ProxyCandidate;

    #[test]
    fn iv8_post_commit_barrier_forbids_credential_or_proxy_switch() {
        let mut creds = CredentialRotationState::new("anthropic", 3, RotationStrategy::Failover);
        let mut proxies = ProxyRotationState::new(
            "anthropic",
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
        let mut planner =
            RotatingAttemptPlanner::new("anthropic", "claude-sonnet-5", "api.anthropic.com");

        let first = planner
            .select_next_attempt(&mut creds, Some(&mut proxies), 100.0)
            .unwrap();
        assert_eq!(first.key_index, 0);

        // Once downstream bytes commit, NO retry or switch may occur
        planner.mark_bytes_committed();
        let err = classify_provider_failure(Some(429), "rate limit", &[]);
        assert!(
            planner
                .record_pre_commit_failure(&mut creds, Some(&mut proxies), 101.0, &err, false)
                .is_none()
        );
        assert!(
            planner
                .select_next_attempt(&mut creds, Some(&mut proxies), 101.0)
                .is_none()
        );
    }

    #[test]
    fn iv8_deterministic_selection_under_explicit_clock() {
        let run = |now_s: f64| {
            let mut creds = CredentialRotationState::new("openai", 3, RotationStrategy::RoundRobin);
            let err = classify_provider_failure(Some(429), "rate limit", &[]);
            let mut planner = RotatingAttemptPlanner::new("openai", "gpt-5", "api.openai.com");
            let a1 = planner
                .select_next_attempt(&mut creds, None, now_s)
                .unwrap();
            planner.record_pre_commit_failure(&mut creds, None, now_s, &err, false);
            let a2 = planner
                .select_next_attempt(&mut creds, None, now_s + 1.0)
                .unwrap();
            (a1.key_index, a2.key_index)
        };
        assert_eq!(run(500.0), run(500.0));
        assert_eq!(run(500.0), (0, 1));
    }
}
