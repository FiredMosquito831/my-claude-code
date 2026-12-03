//! Base64 image geometry decoding and per-provider-family token billing.
//!
//! Mirrors `core/image_geometry.py` and `core/anthropic/image_tokens.py`.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum decoded pixel area before header dimensions are treated as invalid/bomb.
pub const MAX_SOURCE_PIXELS: u64 = 80_000_000;

/// Minimum image token charge (used as floor for unreadable or URL images).
pub const IMAGE_TOKEN_FLOOR: u64 = 85;

/// Decoded image pixel dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageDimensions {
    pub width: u32,
    pub height: u32,
}

/// Provider image token billing formula family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ImageTokenFamily {
    #[default]
    Anthropic,
    #[serde(rename = "openai_tile", alias = "openai")]
    OpenAITile,
    #[serde(rename = "openai_patch")]
    OpenAIPatch,
    Gemini,
    #[serde(rename = "deepseek")]
    DeepSeek,
    Qwen,
    Pixtral,
    Unknown,
}

impl ImageTokenFamily {
    /// Parse a family name string (case-insensitive, supports `"openai"` alias for `OpenAITile`).
    pub fn from_str_lossy(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "anthropic" => Self::Anthropic,
            "openai" | "openai_tile" => Self::OpenAITile,
            "openai_patch" => Self::OpenAIPatch,
            "gemini" => Self::Gemini,
            "deepseek" => Self::DeepSeek,
            "qwen" => Self::Qwen,
            "pixtral" => Self::Pixtral,
            _ => Self::Unknown,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAITile => "openai_tile",
            Self::OpenAIPatch => "openai_patch",
            Self::Gemini => "gemini",
            Self::DeepSeek => "deepseek",
            Self::Qwen => "qwen",
            Self::Pixtral => "pixtral",
            Self::Unknown => "unknown",
        }
    }
}

/// Decode width and height from raw PNG, JPEG, GIF, or WebP header bytes.
pub fn decode_image_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    let dims = decode_png(bytes)
        .or_else(|| decode_gif(bytes))
        .or_else(|| decode_webp(bytes))
        .or_else(|| decode_jpeg(bytes))?;
    if dims.width == 0 || dims.height == 0 {
        return None;
    }
    let pixels = (dims.width as u64).saturating_mul(dims.height as u64);
    if pixels > MAX_SOURCE_PIXELS {
        return None;
    }
    Some(dims)
}

fn decode_png(bytes: &[u8]) -> Option<ImageDimensions> {
    const SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
    if bytes.len() < 24 || &bytes[0..8] != SIG || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    Some(ImageDimensions { width, height })
}

fn decode_gif(bytes: &[u8]) -> Option<ImageDimensions> {
    if bytes.len() < 10 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return None;
    }
    let width = u16::from_le_bytes(bytes[6..8].try_into().ok()?) as u32;
    let height = u16::from_le_bytes(bytes[8..10].try_into().ok()?) as u32;
    Some(ImageDimensions { width, height })
}

fn decode_webp(bytes: &[u8]) -> Option<ImageDimensions> {
    if bytes.len() < 30 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return None;
    }
    match &bytes[12..16] {
        b"VP8 " => {
            if bytes[23..26] != [0x9d, 0x01, 0x2a] {
                return None;
            }
            let width = (u16::from_le_bytes(bytes[26..28].try_into().ok()?) & 0x3FFF) as u32;
            let height = (u16::from_le_bytes(bytes[28..30].try_into().ok()?) & 0x3FFF) as u32;
            Some(ImageDimensions { width, height })
        }
        b"VP8L" => {
            if bytes[20] != 0x2f {
                return None;
            }
            let bits = u32::from_le_bytes(bytes[21..25].try_into().ok()?);
            let width = (bits & 0x3FFF) + 1;
            let height = ((bits >> 14) & 0x3FFF) + 1;
            Some(ImageDimensions { width, height })
        }
        b"VP8X" => {
            let width = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], 0]) + 1;
            let height = u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]) + 1;
            Some(ImageDimensions { width, height })
        }
        _ => None,
    }
}

fn decode_jpeg(bytes: &[u8]) -> Option<ImageDimensions> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos < bytes.len() {
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0x00 || marker == 0x01 || (0xD0..=0xD9).contains(&marker) {
            continue;
        }
        if (0xC0..=0xCF).contains(&marker) && marker != 0xC4 && marker != 0xC8 && marker != 0xCC {
            if pos + 7 > bytes.len() {
                return None;
            }
            let height = u16::from_be_bytes(bytes[pos + 3..pos + 5].try_into().ok()?) as u32;
            let width = u16::from_be_bytes(bytes[pos + 5..pos + 7].try_into().ok()?) as u32;
            return Some(ImageDimensions { width, height });
        }
        if pos + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes(bytes[pos..pos + 2].try_into().ok()?) as usize;
        if seg_len < 2 {
            return None;
        }
        pos = pos.saturating_add(seg_len);
    }
    None
}

fn ceil_div(num: u64, den: u64) -> u64 {
    num.div_ceil(den)
}

/// Python `round()` (round half to even) for positive `f64` values, clamped to `>= 1`.
fn py_round_pos(val: f64) -> u64 {
    let floor = val.floor();
    let frac = val - floor;
    let rounded = if (frac - 0.5).abs() < 1e-12 {
        let f_int = floor as u64;
        if f_int % 2 == 0 { f_int } else { f_int + 1 }
    } else {
        val.round() as u64
    };
    rounded.max(1)
}

fn anthropic_fit(w: u64, h: u64) -> (u64, u64) {
    if w.max(h) <= 1568 && ceil_div(w, 28) * ceil_div(h, 28) <= 1568 {
        return (w, h);
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best = (1_u64, 1_u64);
    for _ in 0..48 {
        let mid = 0.5 * (lo + hi);
        let sw = py_round_pos((w as f64) * mid);
        let sh = py_round_pos((h as f64) * mid);
        if sw.max(sh) <= 1568 && ceil_div(sw, 28) * ceil_div(sh, 28) <= 1568 {
            best = (sw, sh);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

fn tokens_for_dimensions(dims: ImageDimensions, family: ImageTokenFamily) -> u64 {
    let w = dims.width as u64;
    let h = dims.height as u64;
    match family {
        ImageTokenFamily::Anthropic | ImageTokenFamily::Unknown => {
            let (sw, sh) = anthropic_fit(w, h);
            (ceil_div(sw, 28) * ceil_div(sh, 28)).max(1)
        }
        ImageTokenFamily::OpenAITile => {
            let mut cur_w = w;
            let mut cur_h = h;
            if cur_w.max(cur_h) > 2048 {
                let m = cur_w.max(cur_h);
                cur_w = ((cur_w * 2048) / m).max(1);
                cur_h = ((cur_h * 2048) / m).max(1);
            }
            if cur_w.min(cur_h) > 768 {
                let m = cur_w.min(cur_h);
                cur_w = ((cur_w * 768) / m).max(1);
                cur_h = ((cur_h * 768) / m).max(1);
            }
            85 + ceil_div(cur_w, 512) * ceil_div(cur_h, 512) * 170
        }
        ImageTokenFamily::OpenAIPatch => {
            let mut patches = ceil_div(w, 32) * ceil_div(h, 32);
            if patches > 2500 {
                let shrink = ((1024.0 * 2500.0) / ((w * h) as f64)).sqrt();
                let across = ((w as f64) * shrink / 32.0).floor() as u64;
                let final_shrink = if across >= 1 {
                    (across * 32) as f64 / (w as f64)
                } else {
                    shrink
                };
                let sw = (((w as f64) * final_shrink) as u64).max(1);
                let sh = (((h as f64) * final_shrink) as u64).max(1);
                patches = ceil_div(sw, 32) * ceil_div(sh, 32);
            }
            patches = patches.min(30_000);
            ((patches as f64) * 1.2) as u64
        }
        ImageTokenFamily::Gemini => {
            if w <= 384 && h <= 384 {
                258
            } else {
                let crop_unit = ((w.min(h) as f64) / 1.5).floor().max(1.0) as u64;
                ceil_div(w, crop_unit) * ceil_div(h, crop_unit) * 258
            }
        }
        ImageTokenFamily::DeepSeek => 384,
        ImageTokenFamily::Qwen => (ceil_div(w, 28) * ceil_div(h, 28)).clamp(256, 1280),
        ImageTokenFamily::Pixtral => {
            let cols = ceil_div(w, 16);
            let rows = ceil_div(h, 16);
            rows * (cols + 1) + 1
        }
    }
}

/// Decode base64 image payload and its pixel dimensions (if readable).
pub fn decode_base64_and_dimensions(data: &str) -> Option<(Vec<u8>, Option<ImageDimensions>)> {
    let trimmed = data.trim();
    if trimmed.is_empty() {
        return None;
    }
    let clean: String = trimmed
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    let decoded = STANDARD.decode(clean.as_bytes()).ok()?;
    let dims = decode_image_dimensions(&decoded);
    Some((decoded, dims))
}

/// Estimate image tokens from base64 data (and optional raw payload length for unreadable fallback).
pub fn estimate_image_tokens(base64_data: Option<&str>, family: ImageTokenFamily) -> u64 {
    let Some(data) = base64_data.map(str::trim).filter(|s| !s.is_empty()) else {
        return IMAGE_TOKEN_FLOOR;
    };
    if let Some((_, Some(dims))) = decode_base64_and_dimensions(data) {
        return tokens_for_dimensions(dims, family);
    }
    ((data.len() as u64) / 3000).max(IMAGE_TOKEN_FLOOR)
}

/// Estimate image tokens from an Anthropic-style image content block (`source.type == "base64"`).
pub fn estimate_image_tokens_from_block(block: &Value, family: ImageTokenFamily) -> u64 {
    let source = block.get("source");
    let data = source
        .and_then(|s| s.get("data").or_else(|| s.get("base64")))
        .and_then(Value::as_str);
    estimate_image_tokens(data, family)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_png(width: u32, height: u32) -> Vec<u8> {
        let mut buf = Vec::with_capacity(24);
        buf.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        buf.extend_from_slice(&13u32.to_be_bytes());
        buf.extend_from_slice(b"IHDR");
        buf.extend_from_slice(&width.to_be_bytes());
        buf.extend_from_slice(&height.to_be_bytes());
        buf
    }

    #[test]
    fn decodes_png_and_bills_all_families() {
        let png = make_png(1000, 1000);
        let b64 = STANDARD.encode(&png);
        assert_eq!(
            estimate_image_tokens(Some(&b64), ImageTokenFamily::Anthropic),
            36 * 36
        );
        // OpenAI tile: 1000x1000 -> min=1000 > 768 -> 768x768 -> 2x2 tiles -> 85 + 4*170 = 765
        assert_eq!(
            estimate_image_tokens(Some(&b64), ImageTokenFamily::OpenAITile),
            765
        );
        assert_eq!(
            estimate_image_tokens(Some(&b64), ImageTokenFamily::DeepSeek),
            384
        );
        assert_eq!(
            estimate_image_tokens(Some(&b64), ImageTokenFamily::Qwen),
            1280
        );
        // Gemini: crop_unit = floor(1000/1.5) = 666 -> 2x2 * 258 = 1032
        assert_eq!(
            estimate_image_tokens(Some(&b64), ImageTokenFamily::Gemini),
            1032
        );
    }

    #[test]
    fn unreadable_image_falls_back_to_floor_or_len_div_3000() {
        assert_eq!(estimate_image_tokens(None, ImageTokenFamily::Anthropic), 85);
        let junk = "A".repeat(600_000);
        assert_eq!(
            estimate_image_tokens(Some(&junk), ImageTokenFamily::Anthropic),
            200
        );
    }
}
