//! Rate-limit `Retry-After` parsing and deterministic cooldown tracker.
//!
//! Mirrors `core/rate_limit.py` and `providers/rate_limit.py`.

use regex::Regex;
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;

/// Parse a `Retry-After` header value into seconds (numeric form).
pub fn retry_after_from_headers(headers: &[(String, String)]) -> Option<f64> {
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("retry-after") {
            let trimmed = v.trim();
            if let Ok(secs) = trimmed.parse::<f64>()
                && secs.is_finite()
                && secs >= 0.0
            {
                return Some(secs);
            }
        }
        if k.eq_ignore_ascii_case("retry-after-ms")
            && let Ok(ms) = v.trim().parse::<f64>()
            && ms.is_finite()
            && ms >= 0.0
        {
            return Some(ms / 1000.0);
        }
        if k.eq_ignore_ascii_case("x-ratelimit-reset-requests")
            || k.eq_ignore_ascii_case("x-ratelimit-reset-tokens")
            || k.eq_ignore_ascii_case("x-ratelimit-reset-after")
        {
            if let Some(secs) = parse_rate_limit_duration(v) {
                return Some(secs);
            }
        }
    }
    None
}

/// Parse human/upstream duration expressions such as `"1m30s"`, `"45 seconds"`, `"2h 5m"`.
pub fn parse_rate_limit_duration(text: &str) -> Option<f64> {
    static MS_RE: OnceLock<Regex> = OnceLock::new();
    static COMPOUND_RE: OnceLock<Regex> = OnceLock::new();
    static SIMPLE_RE: OnceLock<Regex> = OnceLock::new();

    let ms_re = MS_RE.get_or_init(|| {
        Regex::new(r"(?i)(\d+(?:\.\d+)?)\s*(?:ms|milliseconds?)\b").expect("valid ms regex")
    });
    let compound = COMPOUND_RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:(\d+(?:\.\d+)?)\s*(?:d|days?))?\s*(?:(\d+(?:\.\d+)?)\s*(?:h|hrs?|hours?))?\s*(?:(\d+(?:\.\d+)?)\s*(?:m|mins?|minutes?))?\s*(?:(\d+(?:\.\d+)?)\s*(?:s|secs?|seconds?))?",
        )
        .expect("valid duration regex")
    });
    let simple = SIMPLE_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:try again|retry|wait|reset)\s+(?:in|after)\s+(\d+(?:\.\d+)?)\b")
            .expect("valid retry regex")
    });

    if let Some(caps) = ms_re.captures(text)
        && let Ok(ms) = caps.get(1)?.as_str().parse::<f64>()
    {
        return Some((ms / 1000.0).max(0.0));
    }

    let mut best_compound: Option<f64> = None;
    for caps in compound.captures_iter(text) {
        let days = caps.get(1).and_then(|m| m.as_str().parse::<f64>().ok());
        let hrs = caps.get(2).and_then(|m| m.as_str().parse::<f64>().ok());
        let mins = caps.get(3).and_then(|m| m.as_str().parse::<f64>().ok());
        let secs = caps.get(4).and_then(|m| m.as_str().parse::<f64>().ok());
        if days.is_some() || hrs.is_some() || mins.is_some() || secs.is_some() {
            let total = days.unwrap_or(0.0) * 86400.0
                + hrs.unwrap_or(0.0) * 3600.0
                + mins.unwrap_or(0.0) * 60.0
                + secs.unwrap_or(0.0);
            if total > 0.0 {
                best_compound = Some(total);
                break;
            }
        }
    }
    if best_compound.is_some() {
        return best_compound;
    }

    if let Some(caps) = simple.captures(text)
        && let Ok(num) = caps.get(1)?.as_str().parse::<f64>()
    {
        return Some(num.max(0.0));
    }

    let trimmed = text.trim();
    if let Ok(plain) = trimmed.parse::<f64>()
        && plain.is_finite()
        && plain >= 0.0
    {
        return Some(plain);
    }
    None
}

/// Extract a retry-after duration from an upstream error message/body.
pub fn retry_after_from_body(body: &str) -> Option<f64> {
    parse_rate_limit_duration(body)
}

/// Explicit-clock rate-limit cooldown state (`IV.8`: no background timer thread).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RateLimitCooldown {
    pub until_s: Option<f64>,
    pub reason: Option<String>,
}

impl RateLimitCooldown {
    pub fn record(&mut self, duration_s: f64, now_s: f64, reason: Option<&str>) {
        let target = now_s + duration_s.max(0.0);
        let updated = match self.until_s {
            Some(prev) => prev.max(target),
            None => target,
        };
        self.until_s = Some(updated);
        if let Some(r) = reason {
            self.reason = Some(r.to_string());
        }
    }

    pub fn is_active(&self, now_s: f64) -> bool {
        self.until_s.is_some_and(|u| u > now_s)
    }

    pub fn remaining_seconds(&self, now_s: f64) -> f64 {
        match self.until_s {
            Some(u) if u > now_s => u - now_s,
            _ => 0.0,
        }
    }

    pub fn clear(&mut self) {
        self.until_s = None;
        self.reason = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_headers_and_body_durations() {
        let headers = vec![("Retry-After".to_string(), "17".to_string())];
        assert_eq!(retry_after_from_headers(&headers), Some(17.0));
        assert_eq!(
            retry_after_from_body("Rate limit exceeded, please try again in 2m30s."),
            Some(150.0)
        );
        assert_eq!(
            retry_after_from_body("Please retry after 500 ms"),
            Some(0.5)
        );
    }

    #[test]
    fn cooldown_tracks_explicit_clock() {
        let mut cd = RateLimitCooldown::default();
        assert!(!cd.is_active(100.0));
        cd.record(30.0, 100.0, Some("429"));
        assert!(cd.is_active(110.0));
        assert_eq!(cd.remaining_seconds(110.0), 20.0);
        assert!(!cd.is_active(130.0));
    }
}
