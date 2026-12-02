use std::collections::HashMap;
use std::fs;
use std::io::{self, Read};
use std::process::ExitCode;

use anyhow::{Context, Result, bail};
use mcc_media::image::{
    ImageFormat, ImageTokenFamily, decode_image_dimensions, inspect_image, parse_wav_info,
    pcm_mime_type, pcm_seconds, pcm_to_wav, resave_plan, resize_target, sniff_image_mime,
    voice_extra_remediation, wav_seconds, wav_to_pcm,
};
use mcc_media::payloads::{
    AdapterRequestInput, CODEX_BASE_INSTRUCTIONS, MediaUploadInput, MultipartField,
    build_multipart_spec, build_request_body, chatgpt_oauth_image_request, decode_b64_lenient,
    encode_b64, file_id_for_job, gemini_ocr_request, gemini_operation, gemini_operation_name,
    gemini_speech_answer, gemini_transcript_answer, image_generate_request, image_predict_request,
    images_answer_events, inline_image_urls, job_id_for_file, mistral_image_tool_request,
    mistral_images_answer, mistral_ocr_request, normalise_status, openrouter_chat_image_request,
    parse_chatgpt_oauth_image_answer, parse_gemini_image_answer, parse_gemini_ocr_answer,
    parse_images_response, parse_images_stream, parse_job, parse_mistral_image_tool_answer,
    parse_mistral_ocr_answer, parse_openrouter_image_answer, parse_speech_response,
    parse_speech_stream, parse_transcription_response, parse_transcription_stream,
    parse_vision_chat_ocr_answer, render_multipart_body, speech_answer_events, speech_request,
    sse_error_frame, transcribe_instruction, transcribe_request, translate_request,
    translate_size_and_aspect, url_only_images, veo_lro_request, video_object,
    vision_chat_ocr_request,
};
use mcc_media::rails::{
    MISTRAL_IMAGE_TOOL_TYPE, MeasuredMediaEndpointEntry, MediaCapabilityInputs,
    MediaCapabilityProfile, MediaRail, MediaSurface, PinnedJobTargetInput, RailConfigInput,
    job_path, media_overrides_from_value, media_url, model_path, plan_media_route,
    resolve_media_capability_profile, resolve_media_endpoint_ladder, resolve_pinned_job_target,
};
use mcc_media::recovery::{
    ClassifyRefusalInput, MediaPreflightInput, VideoJobEvalInput, apply_media_preflight,
    classify_and_plan_refusal, evaluate_video_job,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::{has_flag, optional_value};

fn read_media_input(args: &[String], cmd: &str) -> Result<String> {
    if let Some(path) = optional_value(args, "--input") {
        if path == "-" {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            return Ok(buf);
        }
        return fs::read_to_string(&path).with_context(|| format!("reading {path} for {cmd}"));
    }
    if has_flag(args, "--stdin") {
        let mut buf = String::new();
        io::stdin().read_to_string(&mut buf)?;
        return Ok(buf);
    }
    bail!("{cmd} requires --input <PATH|-> or --stdin")
}

fn decode_payload_bytes(body: Option<&str>, body_b64: Option<&str>) -> Result<Vec<u8>> {
    if let Some(b64) = body_b64 {
        return decode_b64_lenient(b64).context("invalid base64 payload");
    }
    if let Some(text) = body {
        return Ok(text.as_bytes().to_vec());
    }
    Ok(Vec::new())
}

// ---------------------------------------------------------------------------
// media-inspect-image
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct InspectImageInput {
    #[serde(default = "default_image_mode")]
    mode: String,
    #[serde(default)]
    data_b64: Option<String>,
    #[serde(default)]
    width: Option<u32>,
    #[serde(default)]
    height: Option<u32>,
    #[serde(default)]
    max_long_edge: Option<u32>,
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    source_format: Option<String>,
    #[serde(default)]
    has_alpha: bool,
    #[serde(default)]
    jpeg_quality: u8,
    #[serde(default)]
    sample_rate: Option<u32>,
    #[serde(default = "default_channels")]
    channels: u16,
    #[serde(default)]
    extra: Option<String>,
    #[serde(default)]
    platform: Option<String>,
    #[serde(default)]
    editable: bool,
}

fn default_image_mode() -> String {
    "image".to_string()
}

fn default_channels() -> u16 {
    1
}

pub fn run_media_inspect_image(args: &[String]) -> Result<ExitCode> {
    let raw = read_media_input(args, "media-inspect-image")?;
    let input: InspectImageInput =
        serde_json::from_str(&raw).context("parse media-inspect-image input")?;

    match input.mode.as_str() {
        "image" => {
            let bytes = decode_b64_lenient(input.data_b64.as_deref().unwrap_or(""))
                .context("invalid base64 image bytes")?;
            let inspection = inspect_image(&bytes);
            let dims = decode_image_dimensions(&bytes);
            let family =
                ImageTokenFamily::from_str_lossy(input.family.as_deref().unwrap_or("anthropic"));
            let resize = match (dims, input.max_long_edge) {
                (Some(d), Some(edge)) => {
                    let (tw, th) = resize_target(d.width, d.height, edge, family);
                    Some(json!([tw, th]))
                }
                _ => None,
            };
            let plan = resave_plan(inspection.format, input.has_alpha, input.jpeg_quality);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "format": inspection.format,
                    "mime": inspection.mime,
                    "sniff_image_mime": sniff_image_mime(&bytes),
                    "width": inspection.width,
                    "height": inspection.height,
                    "animated": inspection.animated,
                    "resaveable": inspection.resaveable,
                    "exceeds_max_pixels": inspection.exceeds_max_pixels,
                    "resize_target": resize,
                    "resave_plan": plan,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "resize" => {
            let w = input.width.context("resize mode requires width")?;
            let h = input.height.context("resize mode requires height")?;
            let edge = input.max_long_edge.unwrap_or(0);
            let family =
                ImageTokenFamily::from_str_lossy(input.family.as_deref().unwrap_or("anthropic"));
            let (tw, th) = resize_target(w, h, edge, family);
            let src_fmt = input
                .source_format
                .as_deref()
                .and_then(ImageFormat::from_name);
            let plan = resave_plan(src_fmt, input.has_alpha, input.jpeg_quality);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "target": [tw, th],
                    "resave_plan": plan,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "wav" => {
            let bytes = decode_b64_lenient(input.data_b64.as_deref().unwrap_or(""))
                .context("invalid base64 wav bytes")?;
            let info = parse_wav_info(&bytes);
            let secs = wav_seconds(&bytes);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "wav_info": info,
                    "wav_seconds": secs,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "pcm_to_wav" => {
            let pcm = decode_b64_lenient(input.data_b64.as_deref().unwrap_or(""))
                .context("invalid base64 pcm bytes")?;
            let rate = input
                .sample_rate
                .context("pcm_to_wav requires sample_rate")?;
            let wav = pcm_to_wav(&pcm, rate, input.channels);
            let secs = wav_seconds(&wav);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "wav_b64": encode_b64(&wav),
                    "wav_seconds": secs,
                    "content_type": "audio/wav",
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "wav_to_pcm" => {
            let wav = decode_b64_lenient(input.data_b64.as_deref().unwrap_or(""))
                .context("invalid base64 wav bytes")?;
            match wav_to_pcm(&wav) {
                Ok((pcm, rate, channels)) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({
                            "ok": true,
                            "pcm_b64": encode_b64(&pcm),
                            "sample_rate": rate,
                            "channels": channels,
                            "content_type": pcm_mime_type(rate, channels),
                            "audio_seconds": pcm_seconds(pcm.len(), rate, channels),
                        }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
                Err(err) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({
                            "ok": false,
                            "error": err,
                        }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        "voice_remediation" => {
            let extra = input.extra.as_deref().unwrap_or("voice");
            let platform = input.platform.as_deref().unwrap_or("linux");
            match voice_extra_remediation(extra, platform, input.editable) {
                Ok(msg) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": true, "message": msg }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
                Err(err) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": false, "error": err }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        other => bail!("unknown media-inspect-image mode '{other}'"),
    }
}

// ---------------------------------------------------------------------------
// media-translate-request
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TranslateRequestInput {
    #[serde(default = "default_adapter_kind")]
    kind: String,
    #[serde(default)]
    surface: Option<MediaSurface>,
    #[serde(default)]
    request: Option<AdapterRequestInput>,
    #[serde(default)]
    encoding_override: Option<String>,
    #[serde(default)]
    approximate_mapping: bool,
    #[serde(default)]
    boundary_override: Option<String>,
    #[serde(default)]
    include_multipart_bytes: bool,
    // Direct core helper fields
    #[serde(default)]
    body: Option<Map<String, Value>>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    mime_type: Option<String>,
    #[serde(default)]
    data_b64: Option<String>,
    #[serde(default)]
    data_uri: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    filename: Option<String>,
    #[serde(default)]
    aspect_ratio: Option<String>,
    #[serde(default)]
    image_size: Option<String>,
    #[serde(default)]
    n: Option<i64>,
    #[serde(default)]
    image_data_uris: Vec<String>,
    #[serde(default)]
    image_urls: Vec<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    tool_options: Option<Map<String, Value>>,
    #[serde(default)]
    params: Option<Map<String, Value>>,
    #[serde(default)]
    input_images: Vec<(String, String)>,
    #[serde(default)]
    target_fields: Vec<String>,
    #[serde(default)]
    fields: Vec<MultipartField>,
    #[serde(default)]
    uploads: Vec<MediaUploadInput>,
}

fn default_adapter_kind() -> String {
    "adapter".to_string()
}

pub fn run_media_translate_request(args: &[String]) -> Result<ExitCode> {
    let raw = read_media_input(args, "media-translate-request")?;
    let input: TranslateRequestInput =
        serde_json::from_str(&raw).context("parse media-translate-request input")?;

    match input.kind.as_str() {
        "adapter" => {
            let surface = input.surface.context("adapter kind requires surface")?;
            let req = input.request.context("adapter kind requires request")?;
            let wire = build_request_body(
                &surface,
                &req,
                input.encoding_override.as_deref(),
                input.approximate_mapping,
                input.boundary_override.as_deref(),
            )
            .map_err(anyhow::Error::msg)?;
            let multipart_body_b64 = if input.include_multipart_bytes {
                wire.multipart
                    .as_ref()
                    .map(|spec| encode_b64(&render_multipart_body(spec)))
            } else {
                None
            };
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "json": wire.json,
                    "multipart": wire.multipart,
                    "multipart_body_b64": multipart_body_b64,
                    "not_forwarded": wire.not_forwarded,
                    "adaptations": wire.adaptations,
                    "transport_note": wire.transport_note,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "multipart" => {
            let spec = build_multipart_spec(
                input.fields,
                &input.uploads,
                input.boundary_override.as_deref(),
            );
            let rendered = render_multipart_body(&spec);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "spec": spec,
                    "body_b64": encode_b64(&rendered),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "size_aspect" => {
            let body = input.body.unwrap_or_default();
            let refs: Vec<&str> = input.target_fields.iter().map(String::as_str).collect();
            let (out, adaptations, not_forwarded) =
                translate_size_and_aspect(&body, &refs, input.approximate_mapping);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "body": out,
                    "adaptations": adaptations,
                    "not_forwarded": not_forwarded,
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "ocr_mistral" => {
            let body = input.body.unwrap_or_default();
            let model = input.model.as_deref().unwrap_or("mistral-ocr-latest");
            let payload = mistral_ocr_request(&body, model, input.data_uri.as_deref());
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "ocr_gemini" => {
            let body = input.body.unwrap_or_default();
            let data = input.data_b64.as_deref().and_then(decode_b64_lenient);
            let payload = gemini_ocr_request(
                &body,
                data.as_deref(),
                input.mime_type.as_deref(),
                input.url.as_deref(),
            );
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "ocr_vision_chat" => {
            let body = input.body.unwrap_or_default();
            let model = input.model.as_deref().unwrap_or("gpt-4o");
            let filename = input.filename.as_deref().unwrap_or("document.pdf");
            let payload = vision_chat_ocr_request(
                &body,
                model,
                input.data_uri.as_deref(),
                input.url.as_deref(),
                filename,
            );
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_speech" => {
            let text = input.text.as_deref().unwrap_or("");
            let payload = speech_request(text, input.voice.as_deref());
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_transcribe" => {
            let audio =
                decode_b64_lenient(input.data_b64.as_deref().unwrap_or("")).unwrap_or_default();
            let instr = transcribe_instruction(input.language.as_deref());
            let mime = input.mime_type.as_deref().unwrap_or("audio/wav");
            let payload = transcribe_request(&instr, mime, &audio);
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_translate" => {
            let audio =
                decode_b64_lenient(input.data_b64.as_deref().unwrap_or("")).unwrap_or_default();
            let mime = input.mime_type.as_deref().unwrap_or("audio/wav");
            let payload = translate_request(mime, &audio);
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_image_generate" => {
            let prompt = input.prompt.as_deref().unwrap_or("");
            let decoded: Vec<(String, Vec<u8>)> = input
                .input_images
                .into_iter()
                .map(|(m, b)| (m, decode_b64_lenient(&b).unwrap_or_default()))
                .collect();
            let refs: Vec<(&str, &[u8])> = decoded
                .iter()
                .map(|(m, b)| (m.as_str(), b.as_slice()))
                .collect();
            let payload = image_generate_request(
                prompt,
                input.aspect_ratio.as_deref(),
                input.image_size.as_deref(),
                &refs,
            );
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_image_predict" => {
            let prompt = input.prompt.as_deref().unwrap_or("");
            let payload = image_predict_request(prompt, input.n, input.aspect_ratio.as_deref());
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_veo_lro" => {
            let prompt = input.prompt.as_deref().unwrap_or("");
            let img = input
                .input_images
                .into_iter()
                .next()
                .map(|(m, b)| (m, decode_b64_lenient(&b).unwrap_or_default()));
            let payload = veo_lro_request(
                prompt,
                input.params.as_ref(),
                img.as_ref().map(|(m, b)| (m.as_str(), b.as_slice())),
            );
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "mistral_image_tool" => {
            let prompt = input.prompt.as_deref().unwrap_or("");
            let model = input.model.as_deref().unwrap_or("mistral-large-latest");
            let payload = mistral_image_tool_request(prompt, model, MISTRAL_IMAGE_TOOL_TYPE);
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "openrouter_chat_image" => {
            let prompt = input.prompt.as_deref().unwrap_or("");
            let model = input.model.as_deref().unwrap_or("google/gemini-image");
            let payload = openrouter_chat_image_request(
                prompt,
                model,
                &input.image_data_uris,
                input.aspect_ratio.as_deref(),
                input.image_size.as_deref(),
            );
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        "chatgpt_oauth_image" => {
            let prompt = input.prompt.as_deref().unwrap_or("");
            let model = input.model.as_deref().unwrap_or("gpt-5.4");
            let instr = input
                .instructions
                .as_deref()
                .unwrap_or(CODEX_BASE_INSTRUCTIONS);
            let payload = chatgpt_oauth_image_request(
                prompt,
                model,
                instr,
                &input.image_urls,
                input.tool_options.as_ref(),
            );
            println!("{}", serde_json::to_string(&payload)?);
            Ok(ExitCode::SUCCESS)
        }
        other => bail!("unknown media-translate-request kind '{other}'"),
    }
}

// ---------------------------------------------------------------------------
// media-translate-response
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct TranslateResponseInput {
    kind: String,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    body_b64: Option<String>,
    #[serde(default)]
    content_type: Option<String>,
    #[serde(default)]
    named: Option<String>,
    #[serde(default)]
    shape: Option<String>,
    #[serde(default)]
    created: Option<i64>,
    #[serde(default)]
    edit: bool,
    #[serde(default)]
    usage: Option<Map<String, Value>>,
    #[serde(default)]
    fetched: HashMap<String, String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    error_type: Option<String>,
}

pub fn run_media_translate_response(args: &[String]) -> Result<ExitCode> {
    let raw = read_media_input(args, "media-translate-response")?;
    let input: TranslateResponseInput =
        serde_json::from_str(&raw).context("parse media-translate-response input")?;
    let payload_bytes = decode_payload_bytes(input.body.as_deref(), input.body_b64.as_deref())?;

    match input.kind.as_str() {
        "openai_images" => {
            println!(
                "{}",
                serde_json::to_string(&parse_images_response(&payload_bytes))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_images_stream" => {
            println!(
                "{}",
                serde_json::to_string(&parse_images_stream(&payload_bytes))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_images_events" => {
            let events = images_answer_events(&payload_bytes, input.edit);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "events_text": events.as_deref().map(|b| String::from_utf8_lossy(b).into_owned()),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_images_url_only" => {
            println!(
                "{}",
                serde_json::to_string(&url_only_images(&payload_bytes))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_images_inline" => {
            let mut decoded = HashMap::new();
            for (k, v) in &input.fetched {
                let idx: usize = k.parse().context("invalid fetched index")?;
                let bytes = decode_b64_lenient(v).context("invalid fetched b64")?;
                decoded.insert(idx, bytes);
            }
            let out_bytes =
                inline_image_urls(&payload_bytes, &decoded).map_err(anyhow::Error::msg)?;
            let parsed: Value = serde_json::from_slice(&out_bytes)?;
            println!("{}", serde_json::to_string(&parsed)?);
            Ok(ExitCode::SUCCESS)
        }
        "openai_speech" => {
            println!(
                "{}",
                serde_json::to_string(&parse_speech_response(
                    &payload_bytes,
                    input.content_type.as_deref()
                ))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_speech_stream" => {
            println!(
                "{}",
                serde_json::to_string(&parse_speech_stream(&payload_bytes))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_speech_events" => {
            let bytes = speech_answer_events(&payload_bytes, input.usage.as_ref());
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "events_text": String::from_utf8_lossy(&bytes).into_owned(),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_transcription" => {
            println!(
                "{}",
                serde_json::to_string(&parse_transcription_response(
                    &payload_bytes,
                    input.content_type.as_deref()
                ))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "openai_transcription_stream" => {
            println!(
                "{}",
                serde_json::to_string(&parse_transcription_stream(&payload_bytes))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "gemini_speech" => match gemini_speech_answer(&payload_bytes, input.named.as_deref()) {
            Ok(ans) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                );
                Ok(ExitCode::SUCCESS)
            }
            Err(err) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": false, "error": err }))?
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        "gemini_transcript" => {
            match gemini_transcript_answer(&payload_bytes, input.named.as_deref()) {
                Ok(ans) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
                Err(err) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": false, "error": err }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        "gemini_image" => {
            let shape = input
                .shape
                .as_deref()
                .unwrap_or("gemini_generate_content_image");
            match parse_gemini_image_answer(&payload_bytes, shape, input.created) {
                Ok(ans) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
                Err(err) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": false, "error": err }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        "mistral_image_tool" => match parse_mistral_image_tool_answer(&payload_bytes) {
            Ok(ans) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                );
                Ok(ExitCode::SUCCESS)
            }
            Err(err) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": false, "error": err }))?
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        "mistral_images_answer" => {
            let val = mistral_images_answer(
                input.created.unwrap_or(0),
                &payload_bytes,
                input.url.as_deref(),
            );
            println!("{}", serde_json::to_string(&val)?);
            Ok(ExitCode::SUCCESS)
        }
        "openrouter_image" => match parse_openrouter_image_answer(&payload_bytes, input.created) {
            Ok(ans) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                );
                Ok(ExitCode::SUCCESS)
            }
            Err(err) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": false, "error": err }))?
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        "chatgpt_oauth_image" => {
            match parse_chatgpt_oauth_image_answer(&payload_bytes, input.created) {
                Ok(ans) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
                Err(err) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": false, "error": err }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        "ocr_mistral" => match parse_mistral_ocr_answer(&payload_bytes) {
            Ok(ans) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                );
                Ok(ExitCode::SUCCESS)
            }
            Err(err) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": false, "error": err }))?
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        "ocr_gemini" => match parse_gemini_ocr_answer(&payload_bytes) {
            Ok(ans) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                );
                Ok(ExitCode::SUCCESS)
            }
            Err(err) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": false, "error": err }))?
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        "ocr_vision_chat" => match parse_vision_chat_ocr_answer(&payload_bytes) {
            Ok(ans) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": true, "answer": ans }))?
                );
                Ok(ExitCode::SUCCESS)
            }
            Err(err) => {
                println!(
                    "{}",
                    serde_json::to_string(&json!({ "ok": false, "error": err }))?
                );
                Ok(ExitCode::SUCCESS)
            }
        },
        "sse_error_frame" => {
            let msg = input.message.as_deref().unwrap_or("error");
            let etype = input.error_type.as_deref().unwrap_or("api_error");
            let frame = sse_error_frame(msg, etype);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "frame_text": String::from_utf8_lossy(&frame).into_owned(),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        other => bail!("unknown media-translate-response kind '{other}'"),
    }
}

// ---------------------------------------------------------------------------
// media-classify-refusal
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct PreflightInput {
    provider_id: String,
    model_id: String,
    model_ref: String,
    operation: String,
    body: Map<String, Value>,
    #[serde(default)]
    has_uploads: bool,
    #[serde(default)]
    multipart: bool,
    #[serde(default)]
    initial_encoding_override: Option<String>,
    surface: MediaSurface,
    #[serde(default = "default_mode_lossless")]
    mode: String,
    #[serde(default)]
    approximate_mapping: bool,
    #[serde(default)]
    learned_facts: Vec<Value>,
    #[serde(default)]
    overrides_document: Option<Value>,
}

fn default_mode_lossless() -> String {
    "lossless".to_string()
}

pub fn run_media_classify_refusal(args: &[String]) -> Result<ExitCode> {
    let raw = read_media_input(args, "media-classify-refusal")?;
    let val: Value = serde_json::from_str(&raw).context("parse media-classify-refusal input")?;
    if val.get("action").and_then(Value::as_str) == Some("preflight") {
        let pf: PreflightInput = serde_json::from_value(val).context("parse preflight payload")?;
        let doc = pf
            .overrides_document
            .as_ref()
            .map(media_overrides_from_value);
        let res = apply_media_preflight(&MediaPreflightInput {
            provider_id: &pf.provider_id,
            model_id: &pf.model_id,
            model_ref: &pf.model_ref,
            operation: &pf.operation,
            body_in: &pf.body,
            has_uploads: pf.has_uploads,
            multipart: pf.multipart,
            initial_encoding_override: pf.initial_encoding_override.as_deref(),
            surface: &pf.surface,
            mode: &pf.mode,
            approximate_mapping: pf.approximate_mapping,
            learned_facts: &pf.learned_facts,
            overrides_doc: doc.as_ref(),
            direct_override: None,
        });
        println!("{}", serde_json::to_string(&res)?);
        return Ok(ExitCode::SUCCESS);
    }

    let input: ClassifyRefusalInput =
        serde_json::from_value(val).context("parse ClassifyRefusalInput")?;
    let out = classify_and_plan_refusal(&input);
    println!("{}", serde_json::to_string(&out)?);
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// media-video-job
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct VideoJobCmdInput {
    #[serde(default = "default_eval_mode")]
    mode: String,
    #[serde(default)]
    raw_status: Option<String>,
    #[serde(default)]
    body: Option<String>,
    #[serde(default)]
    stored_job: Option<Map<String, Value>>,
    #[serde(default)]
    download_uri: Option<String>,
    #[serde(default)]
    job_id: Option<String>,
    #[serde(default)]
    file_ref: Option<String>,
}

fn default_eval_mode() -> String {
    "evaluate".to_string()
}

pub fn run_media_video_job(args: &[String]) -> Result<ExitCode> {
    let raw = read_media_input(args, "media-video-job")?;
    let val: Value = serde_json::from_str(&raw).context("parse media-video-job input")?;
    let mode = val
        .get("mode")
        .and_then(Value::as_str)
        .unwrap_or("evaluate");

    if mode == "evaluate" {
        let eval_in: VideoJobEvalInput =
            serde_json::from_value(val).context("parse VideoJobEvalInput")?;
        let out = evaluate_video_job(&eval_in).map_err(anyhow::Error::msg)?;
        println!("{}", serde_json::to_string(&out)?);
        return Ok(ExitCode::SUCCESS);
    }

    let helper: VideoJobCmdInput = serde_json::from_value(val).context("parse VideoJobCmdInput")?;
    match helper.mode.as_str() {
        "normalise_status" => {
            let s = helper.raw_status.as_deref().unwrap_or("");
            println!(
                "{}",
                serde_json::to_string(&json!({ "status": normalise_status(s) }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        "parse_job" => {
            let parsed = parse_job(helper.body.as_deref().unwrap_or("").as_bytes());
            println!("{}", serde_json::to_string(&parsed)?);
            Ok(ExitCode::SUCCESS)
        }
        "video_object" => {
            let job = helper.stored_job.unwrap_or_default();
            let upstream = helper.body.as_deref().and_then(|b| parse_job(b.as_bytes()));
            let obj = video_object(&job, upstream.as_ref());
            println!("{}", serde_json::to_string(&obj)?);
            Ok(ExitCode::SUCCESS)
        }
        "gemini_operation" => {
            let job = helper.stored_job.unwrap_or_default();
            let uri = helper.download_uri.as_deref().unwrap_or("");
            println!("{}", serde_json::to_string(&gemini_operation(&job, uri))?);
            Ok(ExitCode::SUCCESS)
        }
        "file_id_helpers" => {
            let jid = helper.job_id.as_deref().unwrap_or("");
            let fref = helper.file_ref.as_deref().unwrap_or("");
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "operation_name": gemini_operation_name(jid),
                    "file_id_for_job": file_id_for_job(jid),
                    "job_id_for_file": job_id_for_file(fref),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        other => bail!("unknown media-video-job mode '{other}'"),
    }
}

// ---------------------------------------------------------------------------
// media-endpoint-ladder
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct EndpointLadderCmdInput {
    #[serde(default = "default_ladder_mode")]
    mode: String,
    #[serde(default)]
    target_ref: String,
    #[serde(default)]
    operation: String,
    #[serde(default)]
    surfaces: Vec<MediaSurface>,
    #[serde(default)]
    capability_profile: Option<MediaCapabilityProfile>,
    #[serde(default)]
    capability_inputs: Option<MediaCapabilityInputs>,
    #[serde(default)]
    overrides_document: Option<Value>,
    #[serde(default)]
    learned_facts: Vec<Value>,
    #[serde(default)]
    measured: Vec<MeasuredMediaEndpointEntry>,
    // Rail plan fields
    #[serde(default)]
    rail: Option<String>,
    #[serde(default)]
    requested_model: Option<String>,
    #[serde(default)]
    rail_config: Option<RailConfigInput>,
    #[serde(default)]
    known_providers: Vec<String>,
    // Pinned job target fields
    #[serde(default)]
    provider_id: Option<String>,
    #[serde(default)]
    base_url: Option<String>,
    #[serde(default)]
    upstream_id: Option<String>,
    #[serde(default)]
    result_url: Option<String>,
    #[serde(default)]
    query: HashMap<String, String>,
    #[serde(default)]
    job_dialect: Option<String>,
    #[serde(default)]
    auth_header: Option<String>,
    #[serde(default)]
    path: Option<String>,
    #[serde(default)]
    model: Option<String>,
}

fn default_ladder_mode() -> String {
    "ladder".to_string()
}

pub fn run_media_endpoint_ladder(args: &[String]) -> Result<ExitCode> {
    let raw = read_media_input(args, "media-endpoint-ladder")?;
    let input: EndpointLadderCmdInput =
        serde_json::from_str(&raw).context("parse media-endpoint-ladder input")?;

    match input.mode.as_str() {
        "ladder" => {
            let cap = input.capability_profile.or_else(|| {
                input
                    .capability_inputs
                    .as_ref()
                    .map(|ci| resolve_media_capability_profile(&input.target_ref, ci))
            });
            let overrides = input
                .overrides_document
                .as_ref()
                .map(media_overrides_from_value);
            let ladder = resolve_media_endpoint_ladder(
                &input.target_ref,
                &input.operation,
                &input.surfaces,
                cap.as_ref(),
                overrides.as_ref(),
                &input.learned_facts,
                &input.measured,
            );
            println!("{}", serde_json::to_string(&ladder)?);
            Ok(ExitCode::SUCCESS)
        }
        "capabilities" => {
            let ci = input
                .capability_inputs
                .context("capabilities mode requires capability_inputs")?;
            let profile = resolve_media_capability_profile(&input.target_ref, &ci);
            println!("{}", serde_json::to_string(&profile)?);
            Ok(ExitCode::SUCCESS)
        }
        "rail_plan" => {
            let rail_str = input.rail.as_deref().unwrap_or("image");
            let rail = MediaRail::from_str_lossy(rail_str)
                .with_context(|| format!("unknown media rail '{rail_str}'"))?;
            let cfg = input.rail_config.unwrap_or_default();
            let req_model = input.requested_model.as_deref().unwrap_or("");
            let out = plan_media_route(rail, req_model, &cfg, &input.known_providers);
            println!("{}", serde_json::to_string(&out)?);
            Ok(ExitCode::SUCCESS)
        }
        "pinned_job_target" => {
            let prov = input.provider_id.as_deref().unwrap_or("");
            let base = input.base_url.as_deref().unwrap_or("");
            let op = (!input.operation.is_empty()).then_some(input.operation.as_str());
            let up_id = input.upstream_id.as_deref().unwrap_or("");
            match resolve_pinned_job_target(&PinnedJobTargetInput {
                provider_id: prov,
                base_url: base,
                surfaces: &input.surfaces,
                operation: op,
                upstream_id: up_id,
                result_url: input.result_url.as_deref(),
                query: &input.query,
                job_dialect: input.job_dialect.as_deref(),
                auth_header_override: input.auth_header.as_deref(),
            }) {
                Ok(target) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": true, "target": target }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
                Err(err) => {
                    println!(
                        "{}",
                        serde_json::to_string(&json!({ "ok": false, "error": err }))?
                    );
                    Ok(ExitCode::SUCCESS)
                }
            }
        }
        "paths" => {
            let p = input.path.as_deref().unwrap_or("");
            let jid = input.upstream_id.as_deref().unwrap_or("");
            let mdl = input.model.as_deref().unwrap_or("");
            let base = input.base_url.as_deref().unwrap_or("");
            let jp = job_path(p, jid);
            let mp = model_path(p, mdl);
            println!(
                "{}",
                serde_json::to_string(&json!({
                    "job_path": jp,
                    "model_path": mp,
                    "media_url": media_url(base, &jp),
                }))?
            );
            Ok(ExitCode::SUCCESS)
        }
        other => bail!("unknown media-endpoint-ladder mode '{other}'"),
    }
}
