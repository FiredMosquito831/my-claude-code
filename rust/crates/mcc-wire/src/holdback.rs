//! `RecoveryHoldbackBuffer` for byte-exact pre-commit stream buffering (`IV.8` barrier).
//!
//! Mirrors `providers/stream_recovery.py` and `core/anthropic/stream_contracts.py`.
//! Zero bytes reach the downstream client until the commit threshold is satisfied,
//! ensuring mid-stream credential/provider fallback NEVER happens after bytes commit.

use crate::sse::parse_sse_events;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Default holdback duration (seconds) after the first non-scaffolding content arrives.
pub const EARLY_HOLDBACK_SECONDS: f64 = 0.75;

/// Default minimum visible character threshold for early holdback commit.
pub const EARLY_HOLDBACK_CHARS: usize = 0;

/// Default byte ceiling before forcing holdback commit (64 KiB).
pub const DEFAULT_MAX_HOLD_BYTES: usize = 65_536;

/// Empty heartbeat emitted when suppressing reasoning deltas during holdback.
pub const REASONING_HEARTBEAT: &str = "";

const SCAFFOLDING_EVENT_TYPES: [&str; 6] = [
    "message_start",
    "message_delta",
    "message_stop",
    "content_block_start",
    "content_block_stop",
    "ping",
];

const REASONING_DELTA_TYPES: [&str; 2] = ["thinking_delta", "signature_delta"];

/// Action returned by `RecoveryHoldbackBuffer::on_chunk`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecoveryAction {
    Hold,
    Commit,
    PassThrough,
}

/// Decision emitted per incoming SSE chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryHoldbackDecision {
    pub action: RecoveryAction,
    pub committed: bool,
    pub emit_frames: Vec<String>,
    pub held_bytes: usize,
    pub visible_chars: usize,
}

/// Buffers verbatim Anthropic SSE frames until commit thresholds are met.
#[derive(Debug, Clone)]
pub struct RecoveryHoldbackBuffer {
    pub holdback_seconds: f64,
    pub holdback_chars: usize,
    pub max_bytes: usize,
    pub reasoning_commits: bool,
    held_frames: Vec<String>,
    held_bytes: usize,
    visible_chars: usize,
    started_at: Option<f64>,
    committed: bool,
}

impl Default for RecoveryHoldbackBuffer {
    fn default() -> Self {
        Self::new(
            EARLY_HOLDBACK_SECONDS,
            EARLY_HOLDBACK_CHARS,
            DEFAULT_MAX_HOLD_BYTES,
            false,
        )
    }
}

impl RecoveryHoldbackBuffer {
    pub fn new(
        holdback_seconds: f64,
        holdback_chars: usize,
        max_bytes: usize,
        reasoning_commits: bool,
    ) -> Self {
        Self {
            holdback_seconds,
            holdback_chars,
            max_bytes,
            reasoning_commits,
            held_frames: Vec::new(),
            held_bytes: 0,
            visible_chars: 0,
            started_at: None,
            committed: false,
        }
    }

    /// Whether downstream bytes have already been committed (`IV.8` barrier).
    pub fn is_committed(&self) -> bool {
        self.committed
    }

    /// Whether pre-commit restart/fallback onto another provider/credential is still safe.
    pub fn can_restart(&self) -> bool {
        !self.committed
    }

    pub fn held_bytes(&self) -> usize {
        self.held_bytes
    }

    pub fn visible_chars(&self) -> usize {
        self.visible_chars
    }

    /// Feed one SSE frame into the holdback buffer at explicit timestamp `now_s`.
    pub fn on_chunk(&mut self, frame: &str, now_s: f64) -> RecoveryHoldbackDecision {
        if self.committed {
            return RecoveryHoldbackDecision {
                action: RecoveryAction::PassThrough,
                committed: true,
                emit_frames: vec![frame.to_string()],
                held_bytes: 0,
                visible_chars: self.visible_chars,
            };
        }

        self.held_frames.push(frame.to_string());
        self.held_bytes += frame.len();

        let (is_scaffolding, added_chars) = inspect_frame(frame, self.reasoning_commits);
        self.visible_chars += added_chars;

        if !is_scaffolding && self.started_at.is_none() {
            self.started_at = Some(now_s);
        }

        let immediate = !is_scaffolding && self.holdback_seconds <= 0.0 && self.holdback_chars == 0;
        let size_exceeded = self.held_bytes >= self.max_bytes;
        let timer_and_chars_met = self.started_at.is_some_and(|start| {
            (now_s - start) >= self.holdback_seconds && self.visible_chars >= self.holdback_chars
        });

        if immediate || size_exceeded || timer_and_chars_met {
            self.committed = true;
            let emit = std::mem::take(&mut self.held_frames);
            self.held_bytes = 0;
            return RecoveryHoldbackDecision {
                action: RecoveryAction::Commit,
                committed: true,
                emit_frames: emit,
                held_bytes: 0,
                visible_chars: self.visible_chars,
            };
        }

        RecoveryHoldbackDecision {
            action: RecoveryAction::Hold,
            committed: false,
            emit_frames: Vec::new(),
            held_bytes: self.held_bytes,
            visible_chars: self.visible_chars,
        }
    }

    /// Discard held frames when an upstream failure occurs before commit, enabling clean retry.
    pub fn discard_for_restart(&mut self) -> bool {
        if self.committed {
            return false;
        }
        self.held_frames.clear();
        self.held_bytes = 0;
        self.visible_chars = 0;
        self.started_at = None;
        true
    }

    /// Release any held frames at clean EOF if commit was not triggered mid-stream.
    pub fn flush_on_eof(&mut self) -> Vec<String> {
        if self.committed || self.held_frames.is_empty() {
            return Vec::new();
        }
        self.committed = true;
        self.held_bytes = 0;
        std::mem::take(&mut self.held_frames)
    }
}

fn inspect_frame(frame: &str, reasoning_commits: bool) -> (bool, usize) {
    let events = parse_sse_events(frame);
    if events.is_empty() {
        return (true, 0);
    }
    let mut all_scaffolding = true;
    let mut added_chars = 0usize;
    for ev in &events {
        let Some(payload) = ev.data_json() else {
            continue;
        };
        let ev_type = ev
            .event
            .as_deref()
            .or_else(|| payload.get("type").and_then(Value::as_str))
            .unwrap_or("");
        if SCAFFOLDING_EVENT_TYPES.contains(&ev_type) {
            if ev_type == "content_block_start"
                && let Some(block) = payload.get("content_block")
                && block.get("type").and_then(Value::as_str) == Some("text")
                && let Some(t) = block.get("text").and_then(Value::as_str)
            {
                added_chars += t.chars().count();
            }
            continue;
        }
        if ev_type == "content_block_delta"
            && let Some(delta) = payload.get("delta")
        {
            let dtype = delta.get("type").and_then(Value::as_str).unwrap_or("");
            if !reasoning_commits && REASONING_DELTA_TYPES.contains(&dtype) {
                continue;
            }
            if dtype == "text_delta"
                && let Some(t) = delta.get("text").and_then(Value::as_str)
            {
                added_chars += t.chars().count();
            }
        }
        all_scaffolding = false;
    }
    (all_scaffolding, added_chars)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sse::format_anthropic_sse;
    use serde_json::json;

    #[test]
    fn holds_scaffolding_and_early_deltas_until_window_expires() {
        let mut buf = RecoveryHoldbackBuffer::new(0.75, 4, 65536, false);
        let msg_start = format_anthropic_sse(
            "message_start",
            &json!({"type": "message_start", "message": {"id": "m1"}}),
        );
        let d1 = buf.on_chunk(&msg_start, 100.0);
        assert_eq!(d1.action, RecoveryAction::Hold);
        assert!(!d1.committed);
        assert!(buf.can_restart());

        // Thinking delta does not commit or start timer when reasoning_commits == false
        let think = format_anthropic_sse(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}}),
        );
        let d2 = buf.on_chunk(&think, 101.0);
        assert_eq!(d2.action, RecoveryAction::Hold);
        assert!(!d2.committed);

        // First text delta starts timer at 102.0, only 2 chars < 4 -> still held
        let text1 = format_anthropic_sse(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Hi"}}),
        );
        let d3 = buf.on_chunk(&text1, 102.0);
        assert_eq!(d3.action, RecoveryAction::Hold);

        // Next text delta at 102.8 (>= 0.75s elapsed, total 5 chars >= 4) -> commits ALL held verbatim
        let text2 = format_anthropic_sse(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "!"}}),
        );
        // Only 3 chars so far -> still hold
        let d4 = buf.on_chunk(&text2, 102.8);
        assert_eq!(d4.action, RecoveryAction::Hold);

        let text3 = format_anthropic_sse(
            "content_block_delta",
            &json!({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "!"}}),
        );
        let d5 = buf.on_chunk(&text3, 102.8);
        assert_eq!(d5.action, RecoveryAction::Commit);
        assert!(d5.committed);
        assert!(!buf.can_restart());
        assert!(!buf.discard_for_restart());
        assert_eq!(d5.emit_frames.len(), 5);
    }

    #[test]
    fn byte_cap_forces_commit_and_pre_commit_restart_clears_buffer() {
        let mut buf = RecoveryHoldbackBuffer::new(10.0, 1000, 128, false);
        let small = "event: ping\ndata: {\"type\": \"ping\"}\n\n";
        assert_eq!(buf.on_chunk(small, 1.0).action, RecoveryAction::Hold);
        assert!(buf.discard_for_restart());
        assert_eq!(buf.held_bytes(), 0);

        let big = format!(
            "event: ping\ndata: {{\"type\": \"ping\", \"pad\": \"{}\"}}\n\n",
            "x".repeat(120)
        );
        let dec = buf.on_chunk(&big, 2.0);
        assert_eq!(dec.action, RecoveryAction::Commit);
        assert!(!buf.can_restart());
    }
}
