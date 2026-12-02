//! Image header sniffing, geometry/resize calculations, and WAV RIFF framing.
//!
//! Mirrors `core/image_geometry.py`, `core/anthropic/image_downscale.py`,
//! `core/openai_images.py` (`sniff_image_mime`), `core/openai_speech.py`
//! (`wav_seconds`), `core/gemini_native_media.py` (`pcm_to_wav`/`wav_to_pcm`),
//! and `core/voice_remediation.py`.

use serde::{Deserialize, Serialize};

pub use mcc_wire::{ImageDimensions, ImageTokenFamily, MAX_SOURCE_PIXELS};

const ANTHROPIC_PX_PER_TOKEN: u64 = 28;
const ANTHROPIC_MAX_TOKENS: u64 = 1568;
const WAV_SAMPLE_WIDTH: u16 = 2;

/// Recognized container formats from magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ImageFormat {
    Png,
    Jpeg,
    Gif,
    Webp,
    Bmp,
}

impl ImageFormat {
    pub fn mime(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Jpeg => "image/jpeg",
            Self::Gif => "image/gif",
            Self::Webp => "image/webp",
            Self::Bmp => "image/bmp",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Jpeg => "JPEG",
            Self::Gif => "GIF",
            Self::Webp => "WEBP",
            Self::Bmp => "BMP",
        }
    }

    /// Formats Pillow re-saves in place (`PNG`, `JPEG`, `WEBP`).
    pub fn is_resaveable(self) -> bool {
        matches!(self, Self::Png | Self::Jpeg | Self::Webp)
    }

    pub fn from_name(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "PNG" | "IMAGE/PNG" => Some(Self::Png),
            "JPEG" | "JPG" | "IMAGE/JPEG" => Some(Self::Jpeg),
            "GIF" | "IMAGE/GIF" => Some(Self::Gif),
            "WEBP" | "IMAGE/WEBP" => Some(Self::Webp),
            "BMP" | "IMAGE/BMP" => Some(Self::Bmp),
            _ => None,
        }
    }
}

/// Result of inspecting raw image header bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInspection {
    pub format: Option<ImageFormat>,
    pub mime: Option<String>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub animated: bool,
    pub resaveable: bool,
    pub exceeds_max_pixels: bool,
}

/// Output format/quality selection matching `core/image_geometry.py::downscale`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResavePlan {
    pub format: ImageFormat,
    pub mime: String,
    pub quality: Option<u8>,
}

/// Sniff image format from magic bytes (PNG, JPEG, WEBP, GIF, BMP).
pub fn sniff_image_format(data: &[u8]) -> Option<ImageFormat> {
    if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        return Some(ImageFormat::Png);
    }
    if data.starts_with(b"\xff\xd8\xff") {
        return Some(ImageFormat::Jpeg);
    }
    if data.len() >= 12 && &data[..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return Some(ImageFormat::Webp);
    }
    if data.len() >= 6 && (&data[..6] == b"GIF87a" || &data[..6] == b"GIF89a") {
        return Some(ImageFormat::Gif);
    }
    if data.len() >= 2 && &data[..2] == b"BM" {
        return Some(ImageFormat::Bmp);
    }
    None
}

/// Exact parity with `core/openai_images.py::sniff_image_mime`.
pub fn sniff_image_mime(data: &[u8]) -> Option<&'static str> {
    match sniff_image_format(data)? {
        ImageFormat::Png => Some("image/png"),
        ImageFormat::Jpeg => Some("image/jpeg"),
        ImageFormat::Webp => Some("image/webp"),
        ImageFormat::Gif => Some("image/gif"),
        ImageFormat::Bmp => None,
    }
}

/// Extended MIME sniffing including BMP.
pub fn sniff_image_mime_all(data: &[u8]) -> Option<&'static str> {
    sniff_image_format(data).map(ImageFormat::mime)
}

/// Exact parity with `mcp_media/outputs.py::sniff_image_type` (defaults to `image/png`).
pub fn sniff_image_type_or_png(data: &[u8]) -> &'static str {
    sniff_image_mime(data).unwrap_or("image/png")
}

/// Decode BMP dimensions from BITMAPCOREHEADER (12) or BITMAPINFOHEADER (>=40).
pub fn decode_bmp_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    if bytes.len() < 22 || &bytes[0..2] != b"BM" {
        return None;
    }
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().ok()?);
    let (width, height) = if dib_size == 12 {
        let w = u16::from_le_bytes(bytes[18..20].try_into().ok()?) as u32;
        let h = u16::from_le_bytes(bytes[20..22].try_into().ok()?) as u32;
        (w, h)
    } else if dib_size >= 40 && bytes.len() >= 26 {
        let w = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
        let h = i32::from_le_bytes(bytes[22..26].try_into().ok()?);
        if w <= 0 || h == 0 {
            return None;
        }
        (w as u32, h.unsigned_abs())
    } else {
        return None;
    };
    if width == 0 || height == 0 {
        return None;
    }
    let pixels = (width as u64).saturating_mul(height as u64);
    if pixels > MAX_SOURCE_PIXELS {
        return None;
    }
    Some(ImageDimensions { width, height })
}

fn raw_dimensions_without_cap(bytes: &[u8]) -> Option<ImageDimensions> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") && bytes.len() >= 24 && &bytes[12..16] == b"IHDR" {
        let w = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
        let h = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
        return (w > 0 && h > 0).then_some(ImageDimensions {
            width: w,
            height: h,
        });
    }
    if bytes.len() >= 10 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        let w = u16::from_le_bytes(bytes[6..8].try_into().ok()?) as u32;
        let h = u16::from_le_bytes(bytes[8..10].try_into().ok()?) as u32;
        return (w > 0 && h > 0).then_some(ImageDimensions {
            width: w,
            height: h,
        });
    }
    if bytes.len() >= 22 && &bytes[0..2] == b"BM" {
        let dib_size = u32::from_le_bytes(bytes[14..18].try_into().ok()?);
        if dib_size == 12 {
            let w = u16::from_le_bytes(bytes[18..20].try_into().ok()?) as u32;
            let h = u16::from_le_bytes(bytes[20..22].try_into().ok()?) as u32;
            return (w > 0 && h > 0).then_some(ImageDimensions {
                width: w,
                height: h,
            });
        }
        if dib_size >= 40 && bytes.len() >= 26 {
            let w = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
            let h = i32::from_le_bytes(bytes[22..26].try_into().ok()?);
            return (w > 0 && h != 0).then_some(ImageDimensions {
                width: w as u32,
                height: h.unsigned_abs(),
            });
        }
    }
    mcc_wire::decode_image_dimensions(bytes)
}

/// Decode dimensions from PNG, JPEG, GIF, WEBP, or BMP, enforcing `MAX_SOURCE_PIXELS`.
pub fn decode_image_dimensions(bytes: &[u8]) -> Option<ImageDimensions> {
    mcc_wire::decode_image_dimensions(bytes).or_else(|| decode_bmp_dimensions(bytes))
}

fn skip_gif_subblocks(bytes: &[u8], mut pos: usize) -> Option<usize> {
    loop {
        if pos >= bytes.len() {
            return None;
        }
        let block_size = bytes[pos] as usize;
        pos += 1;
        if block_size == 0 {
            return Some(pos);
        }
        pos = pos.checked_add(block_size)?;
        if pos > bytes.len() {
            return None;
        }
    }
}

/// Detect whether a GIF byte stream contains more than one image frame.
pub fn is_animated_gif(bytes: &[u8]) -> bool {
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return false;
    }
    let packed = bytes[10];
    let gct_len = if (packed & 0x80) != 0 {
        3usize * (1usize << ((packed & 0x07) + 1))
    } else {
        0
    };
    let mut pos = 13 + gct_len;
    let mut frames = 0usize;
    while pos < bytes.len() {
        let marker = bytes[pos];
        pos += 1;
        match marker {
            0x2C => {
                frames += 1;
                if frames > 1 {
                    return true;
                }
                if pos + 9 > bytes.len() {
                    break;
                }
                let img_packed = bytes[pos + 8];
                pos += 9;
                if (img_packed & 0x80) != 0 {
                    let lct_len = 3usize * (1usize << ((img_packed & 0x07) + 1));
                    pos = pos.saturating_add(lct_len);
                }
                if pos >= bytes.len() {
                    break;
                }
                // LZW minimum code size byte
                pos += 1;
                let Some(next) = skip_gif_subblocks(bytes, pos) else {
                    break;
                };
                pos = next;
            }
            0x21 => {
                // Extension introducer + label byte
                if pos >= bytes.len() {
                    break;
                }
                pos += 1;
                let Some(next) = skip_gif_subblocks(bytes, pos) else {
                    break;
                };
                pos = next;
            }
            0x3B => break,
            _ => break,
        }
    }
    frames > 1
}

/// Detect whether a WEBP container sets the VP8X animation flag.
pub fn is_animated_webp(bytes: &[u8]) -> bool {
    bytes.len() >= 21
        && &bytes[0..4] == b"RIFF"
        && &bytes[8..12] == b"WEBP"
        && &bytes[12..16] == b"VP8X"
        && (bytes[20] & 0x02) != 0
}

/// Inspect image bytes header-only for format, MIME, dimensions, animation, and pixel guard.
pub fn inspect_image(bytes: &[u8]) -> ImageInspection {
    let format = sniff_image_format(bytes);
    let raw_dims = raw_dimensions_without_cap(bytes);
    let exceeds = raw_dims
        .is_some_and(|d| (d.width as u64).saturating_mul(d.height as u64) > MAX_SOURCE_PIXELS);
    let bounded_dims = if exceeds { None } else { raw_dims };
    let animated = match format {
        Some(ImageFormat::Gif) => is_animated_gif(bytes),
        Some(ImageFormat::Webp) => is_animated_webp(bytes),
        _ => false,
    };
    let resaveable = format.is_some_and(ImageFormat::is_resaveable) && !animated;
    ImageInspection {
        format,
        mime: format.map(|f| f.mime().to_string()),
        width: bounded_dims.map(|d| d.width),
        height: bounded_dims.map(|d| d.height),
        animated,
        resaveable,
        exceeds_max_pixels: exceeds,
    }
}

/// Python `round()` (round half to even) for positive `f64` values, clamped to `>= 1`.
fn py_round_pos(val: f64) -> u32 {
    let floor = val.floor();
    let frac = val - floor;
    let rounded = if (frac - 0.5).abs() < 1e-12 {
        let f_int = floor as u64;
        if f_int % 2 == 0 { f_int } else { f_int + 1 }
    } else {
        val.round() as u64
    };
    (rounded.max(1)) as u32
}

fn anthropic_fits(w: u32, h: u32, max_long_edge: u32, max_tokens: u64) -> bool {
    if max_long_edge > 0 && w.max(h) > max_long_edge {
        return false;
    }
    if max_tokens > 0 {
        let patches = (w as u64).div_ceil(ANTHROPIC_PX_PER_TOKEN)
            * (h as u64).div_ceil(ANTHROPIC_PX_PER_TOKEN);
        if patches > max_tokens {
            return false;
        }
    }
    true
}

/// Exact parity with `core/anthropic/image_tokens.py::anthropic_fit`.
pub fn anthropic_fit(width: u32, height: u32, max_long_edge: u32, max_tokens: u64) -> (u32, u32) {
    if width == 0 || height == 0 {
        return (width.max(1), height.max(1));
    }
    if anthropic_fits(width, height, max_long_edge, max_tokens) {
        return (width, height);
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut best = (1_u32, 1_u32);
    for _ in 0..48 {
        let mid = (lo + hi) / 2.0;
        let cw = py_round_pos((width as f64) * mid);
        let ch = py_round_pos((height as f64) * mid);
        if anthropic_fits(cw, ch, max_long_edge, max_tokens) {
            best = (cw, ch);
            lo = mid;
        } else {
            hi = mid;
        }
    }
    best
}

/// Whether Anthropic's token budget binds on top of `max_long_edge`.
pub fn token_budget_binds(family: ImageTokenFamily) -> bool {
    matches!(
        family,
        ImageTokenFamily::Anthropic | ImageTokenFamily::Unknown
    )
}

/// Exact parity with `core/anthropic/image_downscale.py::resize_target`.
pub fn resize_target(
    width: u32,
    height: u32,
    max_long_edge: u32,
    family: ImageTokenFamily,
) -> (u32, u32) {
    if max_long_edge == 0 || width == 0 || height == 0 {
        return (width, height);
    }
    if token_budget_binds(family) {
        return anthropic_fit(width, height, max_long_edge, ANTHROPIC_MAX_TOKENS);
    }
    let longest = width.max(height);
    if longest <= max_long_edge {
        return (width, height);
    }
    let scale = (max_long_edge as f64) / (longest as f64);
    (
        py_round_pos((width as f64) * scale),
        py_round_pos((height as f64) * scale),
    )
}

/// Exact parity with `core/image_geometry.py::downscale` output format/quality choice.
pub fn resave_plan(
    source_format: Option<ImageFormat>,
    has_alpha: bool,
    jpeg_quality: u8,
) -> ResavePlan {
    if jpeg_quality > 0 && !has_alpha {
        return ResavePlan {
            format: ImageFormat::Jpeg,
            mime: ImageFormat::Jpeg.mime().to_string(),
            quality: Some(jpeg_quality),
        };
    }
    let mut out_format = match source_format {
        Some(fmt) if fmt.is_resaveable() => fmt,
        _ => ImageFormat::Png,
    };
    if out_format == ImageFormat::Jpeg && has_alpha {
        out_format = ImageFormat::Png;
    }
    let quality = if out_format == ImageFormat::Jpeg {
        Some(92)
    } else {
        None
    };
    ResavePlan {
        format: out_format,
        mime: out_format.mime().to_string(),
        quality,
    }
}

/// Parsed RIFF/WAVE header metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WavInfo {
    pub channels: u16,
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    pub sample_width: u16,
    pub data_offset: usize,
    pub data_len: usize,
    pub duration_seconds: f64,
}

/// Parse a RIFF/WAVE PCM header, walking subchunks until both `fmt ` and `data` are found.
pub fn parse_wav_info(data: &[u8]) -> Option<WavInfo> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return None;
    }
    let mut pos = 12usize;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut audio_format: Option<u16> = None;
    let mut data_chunk: Option<(usize, usize)> = None;

    while pos + 8 <= data.len() {
        let chunk_id = &data[pos..pos + 4];
        let chunk_size = u32::from_le_bytes(data[pos + 4..pos + 8].try_into().ok()?) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(chunk_size)?;
        if payload_end > data.len() {
            // Allow reading fmt if already truncated after data header? Python wave.open requires complete chunks.
            break;
        }
        if chunk_id == b"fmt " && chunk_size >= 16 {
            let fmt_tag =
                u16::from_le_bytes(data[payload_start..payload_start + 2].try_into().ok()?);
            let ch =
                u16::from_le_bytes(data[payload_start + 2..payload_start + 4].try_into().ok()?);
            let rate =
                u32::from_le_bytes(data[payload_start + 4..payload_start + 8].try_into().ok()?);
            let bps = u16::from_le_bytes(
                data[payload_start + 14..payload_start + 16]
                    .try_into()
                    .ok()?,
            );
            audio_format = Some(fmt_tag);
            channels = Some(ch);
            sample_rate = Some(rate);
            bits_per_sample = Some(bps);
        } else if chunk_id == b"data" {
            data_chunk = Some((payload_start, chunk_size));
        }
        // RIFF chunks are padded to even byte boundaries.
        let padded = chunk_size + (chunk_size % 2);
        pos = payload_start.saturating_add(padded);
        if audio_format.is_some() && data_chunk.is_some() {
            break;
        }
    }

    let fmt_tag = audio_format?;
    if fmt_tag != 1 {
        return None;
    }
    let ch = channels?;
    let rate = sample_rate?;
    let bps = bits_per_sample?;
    let (data_offset, data_len) = data_chunk?;
    if ch == 0 || rate == 0 || bps == 0 || bps % 8 != 0 {
        return None;
    }
    let sample_width = bps / 8;
    let frame_bytes = (ch as usize) * (sample_width as usize);
    if frame_bytes == 0 {
        return None;
    }
    let frames = data_len / frame_bytes;
    let duration_seconds = (frames as f64) / (rate as f64);
    Some(WavInfo {
        channels: ch,
        sample_rate: rate,
        bits_per_sample: bps,
        sample_width,
        data_offset,
        data_len,
        duration_seconds,
    })
}

/// Exact parity with `core/openai_speech.py::wav_seconds`.
pub fn wav_seconds(data: &[u8]) -> Option<f64> {
    parse_wav_info(data).map(|info| info.duration_seconds)
}

/// Wrap raw 16-bit little-endian PCM in a 44-byte RIFF/WAVE header (`core/gemini_native_media.py::pcm_to_wav`).
pub fn pcm_to_wav(pcm: &[u8], rate: u32, channels: u16) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let riff_size = 36u32.saturating_add(data_len);
    let block_align = channels.saturating_mul(WAV_SAMPLE_WIDTH);
    let byte_rate = rate.saturating_mul(block_align as u32);
    let bits_per_sample = WAV_SAMPLE_WIDTH * 8;

    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits_per_sample.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(pcm);
    out
}

/// Strip a 16-bit PCM WAV header (`core/gemini_native_media.py::wav_to_pcm`).
pub fn wav_to_pcm(data: &[u8]) -> Result<(Vec<u8>, u32, u16), String> {
    let info = parse_wav_info(data).ok_or_else(|| "with a WAV MCC could not read".to_string())?;
    if info.sample_width != WAV_SAMPLE_WIDTH || info.sample_rate == 0 {
        return Err(format!(
            "with {}-bit WAV audio, which is not the 16-bit PCM named",
            info.sample_width * 8
        ));
    }
    let end = info
        .data_offset
        .saturating_add(info.data_len)
        .min(data.len());
    let frame_bytes = (info.channels as usize) * (info.sample_width as usize);
    let raw = &data[info.data_offset..end];
    let aligned_len = raw.len() - (raw.len() % frame_bytes);
    Ok((raw[..aligned_len].to_vec(), info.sample_rate, info.channels))
}

pub fn pcm_seconds(size: usize, rate: u32, channels: u16) -> f64 {
    let denom = (rate as f64) * (WAV_SAMPLE_WIDTH as f64) * (channels as f64);
    if denom <= 0.0 {
        return 0.0;
    }
    (size as f64) / denom
}

pub fn pcm_mime_type(rate: u32, channels: u16) -> String {
    let base = format!("audio/L16;codec=pcm;rate={rate}");
    if channels == 1 {
        base
    } else {
        format!("{base};channels={channels}")
    }
}

/// Parse MIME type and semicolon parameters (`audio/L16;codec=pcm;rate=24000`).
pub fn parse_media_type(mime: &str) -> (String, std::collections::HashMap<String, String>) {
    let mut parts = mime.split(';');
    let base = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let mut params = std::collections::HashMap::new();
    for param in parts {
        if let Some((name, value)) = param.split_once('=') {
            let clean_name = name.trim().to_ascii_lowercase();
            if !clean_name.is_empty() {
                let clean_val = value.trim().trim_matches('"').to_string();
                params.insert(clean_name, clean_val);
            }
        }
    }
    (base, params)
}

/// Exact parity with `core/voice_remediation.py::voice_extra_remediation`.
pub fn voice_extra_remediation(
    extra: &str,
    platform: &str,
    editable: bool,
) -> Result<String, String> {
    if extra != "voice" && extra != "voice_local" {
        return Err(format!("unknown voice extra: {extra}"));
    }
    if editable {
        return Ok(format!("Install with: uv sync --extra {extra}"));
    }
    if platform == "win32" {
        if extra == "voice" {
            return Ok(
                "Stop any running mcc-server process, then re-run install.ps1 -VoiceNim \
                 (or -VoiceAll) from PowerShell — or run: \
                 uv tool install --force --with nvidia-riva-client my-claude-code — \
                 to avoid Windows file-lock errors (os error 32)."
                    .to_string(),
            );
        }
        return Ok(
            "Stop any running mcc-server process, then re-run install.ps1 -VoiceLocal \
             (or -VoiceAll) from PowerShell to avoid Windows file-lock errors (os error 32)."
                .to_string(),
        );
    }
    let flag = if extra == "voice" {
        "--voice-nim"
    } else {
        "--voice-local"
    };
    Ok(format!(
        "Re-run install.sh {flag} (or --voice-all) to install the {extra} extra."
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_and_gif_detection() {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&1920u32.to_be_bytes());
        png.extend_from_slice(&1080u32.to_be_bytes());
        let info = inspect_image(&png);
        assert_eq!(info.format, Some(ImageFormat::Png));
        assert_eq!(info.width, Some(1920));
        assert_eq!(info.height, Some(1080));
        assert!(info.resaveable);

        // Minimal 2-frame GIF89a
        let gif = [
            b'G', b'I', b'F', b'8', b'9', b'a', 10, 0, 20, 0, 0, 0, 0, // header + LSD
            0x2C, 0, 0, 0, 0, 10, 0, 20, 0, 0, 2, 0, // frame 1
            0x2C, 0, 0, 0, 0, 10, 0, 20, 0, 0, 2, 0, // frame 2
            0x3B,
        ];
        let ginfo = inspect_image(&gif);
        assert_eq!(ginfo.format, Some(ImageFormat::Gif));
        assert!(ginfo.animated);
        assert!(!ginfo.resaveable);
    }

    #[test]
    fn wav_roundtrip() {
        let pcm = vec![0x01u8, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08];
        let wav = pcm_to_wav(&pcm, 24000, 1);
        assert_eq!(wav.len(), 52);
        let secs = wav_seconds(&wav).expect("wav seconds");
        assert!((secs - (4.0 / 24000.0)).abs() < 1e-12);
        let (extracted, rate, ch) = wav_to_pcm(&wav).expect("wav_to_pcm");
        assert_eq!(extracted, pcm);
        assert_eq!(rate, 24000);
        assert_eq!(ch, 1);
    }

    #[test]
    fn anthropic_resize_parity() {
        assert_eq!(
            resize_target(1920, 1080, 1568, ImageTokenFamily::Anthropic),
            (1456, 819)
        );
        assert_eq!(
            resize_target(1920, 1080, 0, ImageTokenFamily::Anthropic),
            (1920, 1080)
        );
    }
}
