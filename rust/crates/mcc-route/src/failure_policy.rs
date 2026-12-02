//! Upstream failure classification (`providers/failure_policy.py` & `core/failures.py`).

use crate::rate_limit::{retry_after_from_body, retry_after_from_headers};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Canonical provider execution failure taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    InvalidRequest,
    ModelRejected,
    ContextLength,
    Authentication,
    Permission,
    Quota,
    RateLimit,
    Overloaded,
    Timeout,
    Upstream,
    Unavailable,
    FreeTier,
}

impl FailureKind {
    /// Whether this failure represents a credential-health issue vs request/transient error.
    pub fn charges_credential_health(self) -> bool {
        matches!(
            self,
            Self::Authentication | Self::Quota | Self::RateLimit | Self::FreeTier
        )
    }

    /// Anthropic wire error type corresponding to this `FailureKind`.
    pub fn anthropic_error_type(self) -> &'static str {
        match self {
            Self::InvalidRequest | Self::ModelRejected | Self::ContextLength => {
                "invalid_request_error"
            }
            Self::Authentication => "authentication_error",
            Self::Permission | Self::FreeTier => "permission_error",
            Self::Quota => "billing_error",
            Self::RateLimit => "rate_limit_error",
            Self::Overloaded => "overloaded_error",
            Self::Timeout | Self::Upstream | Self::Unavailable => "api_error",
        }
    }
}

/// Structured classification result for an upstream provider error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionFailure {
    pub kind: FailureKind,
    pub status_code: Option<u16>,
    pub message: String,
    pub retry_after_seconds: Option<f64>,
    pub is_quota_billing_signal: bool,
    pub is_region_refusal: bool,
    pub is_model_withheld: bool,
    pub retryable: bool,
}

pub fn region_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:country|region|territory|jurisdiction|geographic(?:ally)?|geo[- ]?blocked|not available in your (?:country|region)|unsupported_country_region_territory|unsupported country|unavailable in your region)\b",
        )
        .expect("valid region regex")
    })
}

fn has_quota_phrase(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const QUOTA_PHRASES: [&str; 17] = [
        "insufficient_quota",
        "exceeded your current quota",
        "credit balance is too low",
        "credits exhausted",
        "out of credits",
        "insufficient credits",
        "purchase more credits",
        "insufficient balance",
        "not enough balance",
        "not_enough_balance",
        "billing hard limit",
        "payment required",
        "quota_exceeded",
        "quota exceeded",
        "creditserror",
        "plan and billing",
        "exhausted your capacity",
    ];
    QUOTA_PHRASES.iter().any(|p| lower.contains(p))
}

pub fn is_quota_error(status: Option<u16>, message: &str) -> bool {
    if status == Some(402) {
        return true;
    }
    matches!(status, Some(400 | 403)) && has_quota_phrase(message)
}

pub fn is_free_tier_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const FREE_PHRASES: [&str; 4] = [
        "free tier",
        "free_tier",
        "not available on the free plan",
        "upgrade your plan",
    ];
    FREE_PHRASES.iter().any(|p| lower.contains(p))
}

pub fn is_context_length_error(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const CTX_PHRASES: [&str; 8] = [
        "context_length_exceeded",
        "maximum context length",
        "context length",
        "prompt is too long",
        "too many tokens",
        "exceeds the maximum number of tokens",
        "token limit exceeded",
        "input length and max_tokens",
    ];
    CTX_PHRASES.iter().any(|p| lower.contains(p))
}

pub fn is_model_not_supported_error(_status: Option<u16>, message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const MODEL_PHRASES: [&str; 9] = [
        "model_not_found",
        "model not found",
        "does not exist or you do not have access",
        "not a valid model id",
        "unknown model",
        "no such model",
        "model is not supported",
        "not available",
        "unsupported model",
    ];
    MODEL_PHRASES.iter().any(|p| lower.contains(p))
}

pub fn is_authentication_error(status: Option<u16>, message: &str) -> bool {
    if matches!(status, Some(401 | 407)) {
        return true;
    }
    let lower = message.to_ascii_lowercase();
    const AUTH_PHRASES: [&str; 7] = [
        "invalid_api_key",
        "invalid api key",
        "incorrect api key",
        "authentication_error",
        "invalid bearer token",
        "unauthorized",
        "token expired",
    ];
    AUTH_PHRASES.iter().any(|p| lower.contains(p))
}

pub fn says_malformed_request(text: &str) -> bool {
    static MALFORMED_RE: OnceLock<Regex> = OnceLock::new();
    static REQUEST_RE: OnceLock<Regex> = OnceLock::new();
    static SEP_RE: OnceLock<Regex> = OnceLock::new();
    let sep = SEP_RE.get_or_init(|| Regex::new(r"[-_]+").expect("valid sep regex"));
    let malformed = MALFORMED_RE.get_or_init(|| Regex::new(r"\bmalformed\b").expect("valid regex"));
    let request = REQUEST_RE.get_or_init(|| Regex::new(r"\brequest\b").expect("valid regex"));
    let lowered = text.to_ascii_lowercase();
    let normalized = sep.replace_all(&lowered, " ");
    malformed.is_match(&normalized) && request.is_match(&normalized)
}

/// Classify a provider failure into `ExecutionFailure`.
pub fn classify_provider_failure(
    status: Option<u16>,
    message: &str,
    headers: &[(String, String)],
) -> ExecutionFailure {
    let retry_after = retry_after_from_headers(headers).or_else(|| retry_after_from_body(message));
    let quota_error = is_quota_error(status, message);
    // A bare 402 without a recognisable billing phrase rotates and falls back
    // without benching the credential slot (`failure_policy.py::quota_failure`).
    let quota_billing = has_quota_phrase(message) && matches!(status, Some(400 | 402 | 403));
    let region_refusal = status == Some(403) && region_pattern().is_match(message);
    let lower = message.to_ascii_lowercase();

    let model_not_supported = is_model_not_supported_error(status, message);

    let (kind, is_model_withheld, retryable) = if quota_error {
        (FailureKind::Quota, false, false)
    } else if is_free_tier_error(message) {
        (FailureKind::FreeTier, false, false)
    } else if matches!(status, Some(401 | 403)) || is_authentication_error(status, message) {
        if model_not_supported {
            (FailureKind::ModelRejected, true, false)
        } else {
            (FailureKind::Authentication, false, false)
        }
    } else if status == Some(429)
        || lower.contains("rate_limit")
        || lower.contains("rate limit")
        || lower.contains("too many requests")
    {
        (FailureKind::RateLimit, false, true)
    } else if status == Some(529) || lower.contains("overloaded") {
        (FailureKind::Overloaded, false, true)
    } else if matches!(status, Some(408 | 504))
        || lower.contains("timed out")
        || lower.contains("timeout")
    {
        (FailureKind::Timeout, false, true)
    } else if matches!(status, Some(502 | 503)) {
        (FailureKind::Overloaded, false, true)
    } else if is_context_length_error(message) || status == Some(413) {
        (FailureKind::ContextLength, false, false)
    } else if matches!(status, Some(400 | 422)) {
        if says_malformed_request(message) {
            (FailureKind::InvalidRequest, false, false)
        } else {
            (FailureKind::ModelRejected, false, false)
        }
    } else if status == Some(404) {
        (FailureKind::Upstream, model_not_supported, false)
    } else {
        (FailureKind::Upstream, model_not_supported, true)
    };

    ExecutionFailure {
        kind,
        status_code: status,
        message: message.to_string(),
        retry_after_seconds: retry_after,
        is_quota_billing_signal: quota_billing,
        is_region_refusal: region_refusal,
        is_model_withheld,
        retryable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_quota_region_auth_and_rate_limit() {
        let q = classify_provider_failure(Some(402), "Your credit balance is too low", &[]);
        assert_eq!(q.kind, FailureKind::Quota);
        assert!(q.is_quota_billing_signal);

        let r = classify_provider_failure(
            Some(403),
            "Country, region, or territory not supported",
            &[],
        );
        assert_eq!(r.kind, FailureKind::Authentication);
        assert!(r.is_region_refusal);

        let rl = classify_provider_failure(
            Some(429),
            "Too many requests",
            &[("Retry-After".to_string(), "12".to_string())],
        );
        assert_eq!(rl.kind, FailureKind::RateLimit);
        assert_eq!(rl.retry_after_seconds, Some(12.0));

        let ctx = classify_provider_failure(Some(400), "maximum context length exceeded", &[]);
        assert_eq!(ctx.kind, FailureKind::ContextLength);
        assert!(!ctx.retryable);

        let bare_402 = classify_provider_failure(Some(402), "Payment failed temporarily", &[]);
        assert_eq!(bare_402.kind, FailureKind::Quota);
        assert!(!bare_402.is_quota_billing_signal);

        let generic_404 = classify_provider_failure(Some(404), "endpoint route not found", &[]);
        assert_eq!(generic_404.kind, FailureKind::Upstream);
        assert!(!generic_404.is_model_withheld);
    }
}
