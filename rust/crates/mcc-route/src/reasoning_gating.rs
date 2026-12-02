//! Output-token limits, reasoning budget reconciliation, and dialect gating.
//!
//! Mirrors `application/{output_tokens,reasoning,reasoning_budget,reasoning_gating}.py`
//! and `config/reasoning_enum.py`.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;

/// Upstream reasoning parameter dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningDialect {
    #[default]
    None,
    AnthropicBudget,
    #[serde(rename = "openai_responses")]
    OpenAIResponses,
    #[serde(rename = "openai_chat")]
    OpenAIChat,
    GeminiBudget,
    GeminiLevel,
    Toggle,
}

/// Canonical reasoning effort ladder (`config/reasoning_enum.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningEffort {
    Off,
    None,
    Minimal,
    Low,
    Medium,
    High,
    #[serde(rename = "xhigh")]
    XHigh,
    Max,
}

impl ReasoningEffort {
    pub fn from_str_lossy(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "none" => Some(Self::None),
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" | "med" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "very_high" => Some(Self::XHigh),
            "max" => Some(Self::Max),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::None => "none",
            Self::Minimal => "minimal",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::XHigh => "xhigh",
            Self::Max => "max",
        }
    }

    pub fn default_budget(self) -> u64 {
        match self {
            Self::Off | Self::None => 0,
            Self::Minimal => 1024,
            Self::Low => 2048,
            Self::Medium => 8192,
            Self::High => 16384,
            Self::XHigh => 24576,
            Self::Max => 32768,
        }
    }
}

/// Output-token ceiling inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputTokenLimits {
    pub model_max: Option<u64>,
    pub config_cap: Option<u64>,
    pub learned_cap: Option<u64>,
    pub default_max: u64,
}

impl Default for OutputTokenLimits {
    fn default() -> Self {
        Self {
            model_max: None,
            config_cap: None,
            learned_cap: None,
            default_max: 8192,
        }
    }
}

/// Resolve effective `max_tokens` honoring all ceiling caps (`IV.2`: clamp to capability).
pub fn resolve_max_output_tokens(requested: Option<u64>, limits: &OutputTokenLimits) -> u64 {
    let mut ceiling = limits.default_max.max(1);
    if let Some(req) = requested.filter(|r| *r > 0) {
        ceiling = req;
    }
    for cap in [limits.model_max, limits.config_cap, limits.learned_cap]
        .into_iter()
        .flatten()
    {
        if cap > 0 {
            ceiling = ceiling.min(cap);
        }
    }
    ceiling.max(1)
}

/// Reconcile a thinking `budget_tokens` ask with the resolved `max_output_tokens`.
pub fn reconcile_reasoning_budget(
    requested_budget: Option<u64>,
    max_output_tokens: u64,
    min_budget: u64,
) -> Option<u64> {
    let budget = requested_budget?;
    if budget == 0 || max_output_tokens <= min_budget {
        return None;
    }
    let head = max_output_tokens.saturating_sub(1);
    Some(budget.min(head).max(min_budget))
}

/// Input reasoning instruction before dialect/rejection adaptation.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReasoningControl {
    pub enabled: bool,
    pub effort: Option<ReasoningEffort>,
    pub budget_tokens: Option<u64>,
}

/// Adapted reasoning policy ready to serialize onto the wire.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReasoningPolicy {
    pub enabled: bool,
    pub dialect: ReasoningDialect,
    pub effort: Option<ReasoningEffort>,
    pub budget_tokens: Option<u64>,
    pub adapted: bool,
    pub reason: Option<String>,
}

/// Adapt reasoning control against upstream dialect, supported effort list, and learned rejections.
pub fn adapt_reasoning_policy(
    control: &ReasoningControl,
    dialect: ReasoningDialect,
    supported_efforts: Option<&[ReasoningEffort]>,
    rejected_efforts: &HashSet<ReasoningEffort>,
    field_rejected: bool,
    max_output_tokens: u64,
) -> ReasoningPolicy {
    if !control.enabled || dialect == ReasoningDialect::None || field_rejected {
        return ReasoningPolicy {
            enabled: false,
            dialect,
            effort: None,
            budget_tokens: None,
            adapted: control.enabled && (field_rejected || dialect == ReasoningDialect::None),
            reason: if field_rejected {
                Some("reasoning_field_rejected".to_string())
            } else if dialect == ReasoningDialect::None && control.enabled {
                Some("unsupported_dialect".to_string())
            } else {
                None
            },
        };
    }

    let mut effort = control.effort;
    let mut adapted = false;
    let mut reason = None;

    if let Some(req_eff) = effort {
        let mut allowed: Vec<ReasoningEffort> =
            supported_efforts.map(|s| s.to_vec()).unwrap_or_else(|| {
                vec![
                    ReasoningEffort::Minimal,
                    ReasoningEffort::Low,
                    ReasoningEffort::Medium,
                    ReasoningEffort::High,
                ]
            });
        allowed.retain(|e| !rejected_efforts.contains(e));
        allowed.sort();
        if !allowed.contains(&req_eff) {
            if let Some(nearest) = allowed
                .iter()
                .rev()
                .find(|&&e| e <= req_eff)
                .or_else(|| allowed.first())
                .copied()
            {
                effort = Some(nearest);
                adapted = true;
                reason = Some(format!(
                    "clamped_effort_{}_to_{}",
                    req_eff.as_str(),
                    nearest.as_str()
                ));
            } else {
                return ReasoningPolicy {
                    enabled: false,
                    dialect,
                    effort: None,
                    budget_tokens: None,
                    adapted: true,
                    reason: Some("all_efforts_rejected".to_string()),
                };
            }
        }
    }

    let raw_budget = control
        .budget_tokens
        .or_else(|| effort.map(ReasoningEffort::default_budget));
    let budget_tokens = reconcile_reasoning_budget(raw_budget, max_output_tokens, 1024);
    if raw_budget.is_some() && budget_tokens != raw_budget {
        adapted = true;
        if reason.is_none() {
            reason = Some("clamped_budget_to_output_tokens".to_string());
        }
    }

    ReasoningPolicy {
        enabled: true,
        dialect,
        effort,
        budget_tokens,
        adapted,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_output_tokens_and_adapts_rejected_effort() {
        let limits = OutputTokenLimits {
            model_max: Some(32768),
            config_cap: Some(16384),
            learned_cap: Some(8192),
            default_max: 4096,
        };
        assert_eq!(resolve_max_output_tokens(Some(64000), &limits), 8192);

        let control = ReasoningControl {
            enabled: true,
            effort: Some(ReasoningEffort::XHigh),
            budget_tokens: Some(16000),
        };
        let mut rejected = HashSet::new();
        rejected.insert(ReasoningEffort::High);
        let policy = adapt_reasoning_policy(
            &control,
            ReasoningDialect::OpenAIResponses,
            Some(&[
                ReasoningEffort::Low,
                ReasoningEffort::Medium,
                ReasoningEffort::High,
            ]),
            &rejected,
            false,
            8192,
        );
        assert!(policy.enabled);
        assert_eq!(policy.effort, Some(ReasoningEffort::Medium));
        assert_eq!(policy.budget_tokens, Some(8191));
        assert!(policy.adapted);
    }
}
