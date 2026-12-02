//! Wire-protocol codecs, token counters, SSE holdback, and translators.
//!
//! 100% parity with `my_claude_code.core` wire-level behavior:
//! - BPE token counting (`cl100k_base`) & per-family image token billing
//! - SSE codec & `RecoveryHoldbackBuffer` (byte-exact holdback until commit)
//! - Anthropic Messages <-> OpenAI Chat Completions / OpenAI Responses / Gemini translators

pub mod anthropic;
pub mod gemini;
pub mod holdback;
pub mod image_tokens;
pub mod json_compat;
pub mod openai_chat;
pub mod openai_responses;
pub mod sse;
pub mod tokens;

pub use holdback::{
    EARLY_HOLDBACK_CHARS, EARLY_HOLDBACK_SECONDS, REASONING_HEARTBEAT, RecoveryAction,
    RecoveryHoldbackBuffer, RecoveryHoldbackDecision,
};
pub use image_tokens::{
    ImageDimensions, ImageTokenFamily, MAX_SOURCE_PIXELS, decode_image_dimensions,
    estimate_image_tokens, estimate_image_tokens_from_block,
};
pub use sse::{SseEvent, parse_sse_events, parse_sse_line_chunk, serialize_sse_event};
pub use tokens::{TokenCountRequest, count_text_tokens, estimate_text_tokens, get_token_count};
