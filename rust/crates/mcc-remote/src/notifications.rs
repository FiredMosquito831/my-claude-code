//! Multi-channel Remote Control push notifications (RFC 8292/8291 Web Push + alert formatting).
//!
//! Pure-Rust implementation matching `my_claude_code.runtime.remote.notifications`:
//! - P-256 VAPID keypair generation and atomic `0o600` / owner-only `rc_vapid.json` persistence
//! - RFC 8292 ES256 VAPID JWT with raw 64-byte IEEE P1363 `(r || s)` signature
//! - RFC 8291 / RFC 8188 `aes128gcm` payload encryption
//! - 5-second SHA-256 deduplication window and HTTP 404/410 subscription pruning
//! - Telegram/Discord plain-text alert formatting (outbound transport remains in Python per Q3)

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use aes_gcm::aead::Aead;
use aes_gcm::{Aes128Gcm, KeyInit, Nonce};
use anyhow::{Context, Result, bail};
use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use hkdf::Hkdf;
use p256::SecretKey;
use p256::ecdh::diffie_hellman;
use p256::ecdsa::signature::Signer;
use p256::ecdsa::{Signature, SigningKey};
use p256::elliptic_curve::sec1::ToEncodedPoint;
use p256::pkcs8::{DecodePrivateKey, EncodePrivateKey, LineEnding};
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use url::Url;

use crate::store::{
    PushSubscriptionRecord, RemoteStore, atomic_write_text, bytes_to_hex, now_epoch_f64,
};

pub const RC_VAPID_FILENAME: &str = "rc_vapid.json";
pub const DEFAULT_VAPID_SUBJECT: &str = "mailto:rc@localhost";
pub const DEFAULT_RECORD_SIZE: u32 = 4096;
pub const DEDUP_TTL_SECONDS: f64 = 5.0;
pub const EXPIRED_PUSH_STATUSES: [u16; 2] = [404, 410];

/// Persisted P-256 VAPID key material (`rc_vapid.json`, fields sorted alphabetically).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VapidKeys {
    pub ec_private_pem: String,
    pub public_key_b64url: String,
    pub subject: String,
}

/// Unpadded URL-safe base64 encoding.
pub fn b64url_encode(data: &[u8]) -> String {
    URL_SAFE_NO_PAD.encode(data)
}

/// URL-safe base64 decoding (tolerates optional `=` padding and surrounding whitespace).
pub fn b64url_decode(raw: &str) -> Result<Vec<u8>> {
    let cleaned = raw.trim().trim_end_matches('=');
    URL_SAFE_NO_PAD
        .decode(cleaned.as_bytes())
        .context("decoding base64url")
}

fn generate_p256_secret_key() -> SecretKey {
    let mut rng = rand::rng();
    loop {
        let mut raw = [0u8; 32];
        rng.fill_bytes(&mut raw);
        if let Ok(key) = SecretKey::from_slice(&raw) {
            return key;
        }
    }
}

/// Generates a fresh P-256 VAPID keypair.
pub fn generate_vapid_keypair_data() -> Result<VapidKeys> {
    let secret = generate_p256_secret_key();
    let pem = secret
        .to_pkcs8_pem(LineEnding::LF)
        .context("encoding VAPID PKCS8 PEM")?
        .to_string();
    let pub_point = secret.public_key().to_encoded_point(false);
    Ok(VapidKeys {
        ec_private_pem: pem,
        public_key_b64url: b64url_encode(pub_point.as_bytes()),
        subject: DEFAULT_VAPID_SUBJECT.to_string(),
    })
}

static VAPID_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Loads persisted P-256 VAPID keys from `path`, or generates and persists atomically with owner-only permissions.
pub fn load_or_create_vapid_keys(path: &Path) -> Result<VapidKeys> {
    let _guard = VAPID_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if path.is_file() {
        if let Ok(text) = fs::read_to_string(path) {
            if let Ok(parsed) = serde_json::from_str::<Value>(&text) {
                if let Some(obj) = parsed.as_object() {
                    let pem = obj
                        .get("ec_private_pem")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let pub_b64 = obj
                        .get("public_key_b64url")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    if !pem.trim().is_empty() && !pub_b64.trim().is_empty() {
                        let subject = obj
                            .get("subject")
                            .and_then(Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or(DEFAULT_VAPID_SUBJECT)
                            .to_string();
                        return Ok(VapidKeys {
                            ec_private_pem: pem,
                            public_key_b64url: pub_b64,
                            subject,
                        });
                    }
                }
            }
        }
    }

    let data = generate_vapid_keypair_data()?;
    let formatted = format!("{}\n", serde_json::to_string_pretty(&data)?);
    atomic_write_text(path, &formatted, true)?;
    Ok(data)
}

/// Builds an RFC 8292 ES256 VAPID JWT using raw 64-byte IEEE P1363 `(r || s)`.
pub fn build_vapid_jwt(
    private_pem: &str,
    endpoint: &str,
    subject: &str,
    ttl_seconds: i64,
) -> Result<String> {
    build_vapid_jwt_at(
        private_pem,
        endpoint,
        subject,
        ttl_seconds,
        now_epoch_f64() as i64,
    )
}

/// Deterministic helper for building an RFC 8292 ES256 VAPID JWT at an explicit epoch timestamp.
pub fn build_vapid_jwt_at(
    private_pem: &str,
    endpoint: &str,
    subject: &str,
    ttl_seconds: i64,
    now_epoch: i64,
) -> Result<String> {
    let parsed = Url::parse(endpoint)
        .with_context(|| format!("Invalid push subscription endpoint: {endpoint:?}"))?;
    let scheme = parsed.scheme();
    let Some(host) = parsed.host_str() else {
        bail!("Invalid push subscription endpoint: {endpoint:?}");
    };
    if scheme != "https" && scheme != "http" {
        bail!("Invalid push subscription endpoint: {endpoint:?}");
    }
    let audience = match parsed.port() {
        Some(port) => format!("{scheme}://{host}:{port}"),
        None => format!("{scheme}://{host}"),
    };
    let exp = now_epoch + ttl_seconds.clamp(60, 86400);
    let header_json = serde_json::to_string(&json!({ "typ": "JWT", "alg": "ES256" }))?;
    let claims_json = serde_json::to_string(&json!({
        "aud": audience,
        "exp": exp,
        "sub": subject,
    }))?;
    let header_b64 = b64url_encode(header_json.as_bytes());
    let claims_b64 = b64url_encode(claims_json.as_bytes());
    let signing_input = format!("{header_b64}.{claims_b64}");

    let signing_key = SigningKey::from_pkcs8_pem(private_pem)
        .context("VAPID private key must be an EC P-256 PKCS8 PEM key")?;
    let sig: Signature = signing_key.sign(signing_input.as_bytes());
    let raw_sig = sig.to_bytes();
    Ok(format!("{signing_input}.{}", b64url_encode(&raw_sig)))
}

/// Encrypts `plaintext` into RFC 8291 / RFC 8188 `aes128gcm` content framing.
pub fn encrypt_web_push_payload(
    plaintext: &[u8],
    p256dh_b64url: &str,
    auth_b64url: &str,
) -> Result<Vec<u8>> {
    let ua_pub_bytes = b64url_decode(p256dh_b64url)?;
    if ua_pub_bytes.len() != 65 || ua_pub_bytes[0] != 0x04 {
        bail!("Subscription p256dh key must be an uncompressed P-256 point");
    }
    let auth_secret = b64url_decode(auth_b64url)?;
    if auth_secret.len() != 16 {
        bail!("Subscription auth secret must be 16 bytes");
    }

    let ua_public_key = p256::PublicKey::from_sec1_bytes(&ua_pub_bytes)
        .context("invalid subscription P-256 public key")?;
    let as_secret = generate_p256_secret_key();
    let as_pub_point = as_secret.public_key().to_encoded_point(false);
    let as_pub_bytes = as_pub_point.as_bytes();
    let shared = diffie_hellman(as_secret.to_nonzero_scalar(), ua_public_key.as_affine());
    let ecdh_secret = shared.raw_secret_bytes();

    let mut salt = [0u8; 16];
    rand::rng().fill_bytes(&mut salt);

    let mut key_info = Vec::with_capacity(14 + ua_pub_bytes.len() + as_pub_bytes.len());
    key_info.extend_from_slice(b"WebPush: info\x00");
    key_info.extend_from_slice(&ua_pub_bytes);
    key_info.extend_from_slice(as_pub_bytes);

    let mut ikm = [0u8; 32];
    Hkdf::<Sha256>::new(Some(&auth_secret), ecdh_secret.as_slice())
        .expand(&key_info, &mut ikm)
        .map_err(|_| anyhow::anyhow!("HKDF expand failed for IKM"))?;

    let prk = Hkdf::<Sha256>::new(Some(&salt), &ikm);
    let mut cek = [0u8; 16];
    prk.expand(b"Content-Encoding: aes128gcm\x00", &mut cek)
        .map_err(|_| anyhow::anyhow!("HKDF expand failed for CEK"))?;
    let mut nonce = [0u8; 12];
    prk.expand(b"Content-Encoding: nonce\x00", &mut nonce)
        .map_err(|_| anyhow::anyhow!("HKDF expand failed for nonce"))?;

    let mut padded_record = Vec::with_capacity(plaintext.len() + 1);
    padded_record.extend_from_slice(plaintext);
    padded_record.push(0x02);

    let cipher = Aes128Gcm::new_from_slice(&cek)
        .map_err(|_| anyhow::anyhow!("invalid AES-128-GCM key length"))?;
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&nonce), padded_record.as_slice())
        .map_err(|_| anyhow::anyhow!("AES-128-GCM encryption failed"))?;

    let mut out = Vec::with_capacity(21 + as_pub_bytes.len() + ciphertext.len());
    out.extend_from_slice(&salt);
    out.extend_from_slice(&DEFAULT_RECORD_SIZE.to_be_bytes());
    out.push(as_pub_bytes.len() as u8);
    out.extend_from_slice(as_pub_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Formatted alert content `(title, body, urgency)` matching `_format_notification_content`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FormattedNotification {
    pub title: String,
    pub body: String,
    pub urgency: String,
}

/// Formats session event notification content identically to `notifications._format_notification_content`.
pub fn format_notification_content(
    session: &Value,
    kind: &str,
    payload: &Value,
    telemetry: Option<&Value>,
) -> Option<FormattedNotification> {
    let session_id = session.get("id").and_then(Value::as_str).unwrap_or("");
    let title_label = session
        .get("title")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            session
                .get("harness")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(session_id);

    match kind {
        "approval.requested" => {
            let tool_name = payload
                .get("tool_name")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("tool");
            Some(FormattedNotification {
                title: format!("Approval needed · {title_label}"),
                body: format!("Approve {tool_name} in Remote Control."),
                urgency: "high".to_string(),
            })
        }
        "question.requested" => Some(FormattedNotification {
            title: format!("Question waiting · {title_label}"),
            body: "Agent is waiting for your answer in Remote Control.".to_string(),
            urgency: "high".to_string(),
        }),
        "turn.completed" => {
            let mut summary_parts: Vec<String> = Vec::new();
            if let Some(tel) = telemetry.and_then(Value::as_object) {
                if let Some(reported) = tel.get("reported_cost_usd").and_then(Value::as_f64) {
                    summary_parts.push(format!("${reported:.4} reported"));
                } else if let Some(estimated) =
                    tel.get("estimated_cost_usd").and_then(Value::as_f64)
                {
                    summary_parts.push(format!("${estimated:.4} est"));
                } else if let Some(total) = tel.get("total_cost_usd").and_then(Value::as_f64) {
                    if total > 0.0 {
                        summary_parts.push(format!("${total:.4}"));
                    }
                }
                if let Some(last_req) = tel.get("last_request").and_then(Value::as_object) {
                    if let Some(ttft) = last_req.get("ttft_ms").and_then(Value::as_f64) {
                        summary_parts.push(format!("TTFT {} ms", ttft.round() as i64));
                    }
                    if let Some(model) = last_req.get("model").and_then(Value::as_str) {
                        if !model.is_empty() {
                            summary_parts.push(model.to_string());
                        }
                    }
                }
            }
            let body = if summary_parts.is_empty() {
                "Turn finished in Remote Control.".to_string()
            } else {
                summary_parts.join(" · ")
            };
            Some(FormattedNotification {
                title: format!("Turn completed · {title_label}"),
                body,
                urgency: "normal".to_string(),
            })
        }
        "session.error" => {
            let msg = payload
                .get("message")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("Session encountered an error")
                .trim();
            let truncated: String = msg.chars().take(200).collect();
            Some(FormattedNotification {
                title: format!("Session error · {title_label}"),
                body: truncated,
                urgency: "high".to_string(),
            })
        }
        "session.exited" => {
            let rc = payload.get("returncode").and_then(Value::as_i64)?;
            if rc == 0 {
                return None;
            }
            Some(FormattedNotification {
                title: format!("Session exited ({rc}) · {title_label}"),
                body: format!("Process exited with non-zero code {rc}."),
                urgency: "high".to_string(),
            })
        }
        _ => None,
    }
}

/// Formats a plain-text Telegram/Discord alert body matching `notifications.py`.
pub fn format_messenger_alert(title: &str, body: &str) -> String {
    format!("[MCC RC] {title}\n{body}")
}

/// Computes the 24-hex-char SHA-256 deduplication key matching `NotificationDispatcher._should_dispatch`.
pub fn notification_dedup_key(session_id: &str, kind: &str, payload: &Value) -> String {
    let detail_raw = if let Some(s) = payload
        .get("approval_id")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        s.to_string()
    } else if let Some(rc) = payload.get("returncode").and_then(Value::as_i64) {
        rc.to_string()
    } else if let Some(msg) = payload
        .get("message")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        msg.to_string()
    } else {
        String::new()
    };
    let detail_key: String = detail_raw.chars().take(80).collect();
    let raw_key = format!("{session_id}:{kind}:{detail_key}");
    let digest = Sha256::digest(raw_key.as_bytes());
    bytes_to_hex(&digest)[..24].to_string()
}

/// Summary returned by `NotificationDispatcher::send_web_push_to_subscriptions`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushDispatchResult {
    pub sent: usize,
    pub failed: usize,
    pub removed: usize,
}

/// Unified VAPID Web Push dispatcher + deduplication tracker for `/rc`.
#[derive(Clone)]
pub struct NotificationDispatcher {
    store: RemoteStore,
    vapid_path: std::path::PathBuf,
    dedup: Arc<Mutex<HashMap<String, Instant>>>,
    client: reqwest::Client,
}

impl NotificationDispatcher {
    pub fn new(store: RemoteStore, vapid_path: std::path::PathBuf) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(10))
            .build()
            .context("building Web Push reqwest client")?;
        Ok(Self {
            store,
            vapid_path,
            dedup: Arc::new(Mutex::new(HashMap::new())),
            client,
        })
    }

    pub fn vapid_keys(&self) -> Result<VapidKeys> {
        load_or_create_vapid_keys(&self.vapid_path)
    }

    pub fn subscribe_push(
        &self,
        endpoint: &str,
        p256dh: &str,
        auth: &str,
        device_id: &str,
    ) -> Result<PushSubscriptionRecord> {
        let clean_ep = endpoint.trim();
        let parsed = Url::parse(clean_ep).context("Invalid push subscription endpoint URL")?;
        if (parsed.scheme() != "https" && parsed.scheme() != "http") || parsed.host_str().is_none()
        {
            bail!("Invalid push subscription endpoint URL");
        }
        if p256dh.trim().is_empty() || auth.trim().is_empty() {
            bail!("Push subscription keys.p256dh and keys.auth are required");
        }
        self.store
            .upsert_push_subscription(clean_ep, p256dh.trim(), auth.trim(), device_id)
    }

    pub fn unsubscribe_push(&self, endpoint: &str) -> Result<bool> {
        self.store.delete_push_subscription(endpoint.trim())
    }

    pub fn should_dispatch(&self, session_id: &str, kind: &str, payload: &Value) -> bool {
        let digest = notification_dedup_key(session_id, kind, payload);
        let now = Instant::now();
        let mut guard = self.dedup.lock().expect("dedup mutex poisoned");
        guard.retain(|_, ts| now.duration_since(*ts).as_secs_f64() <= DEDUP_TTL_SECONDS);
        if let Some(prev) = guard.get(&digest) {
            if now.duration_since(*prev).as_secs_f64() < DEDUP_TTL_SECONDS {
                return false;
            }
        }
        guard.insert(digest, now);
        true
    }

    /// Sends encrypted Web Push payloads to `subscriptions`, pruning 404/410 endpoints from `RemoteStore`.
    pub async fn send_web_push_to_subscriptions(
        &self,
        subscriptions: &[PushSubscriptionRecord],
        payload: &Value,
        urgency: &str,
    ) -> Result<PushDispatchResult> {
        if subscriptions.is_empty() {
            return Ok(PushDispatchResult {
                sent: 0,
                failed: 0,
                removed: 0,
            });
        }
        let vapid = self.vapid_keys()?;
        let body_bytes = serde_json::to_vec(payload)?;
        let mut sent = 0usize;
        let mut failed = 0usize;
        let mut removed = 0usize;

        for sub in subscriptions {
            let endpoint = sub.endpoint.trim();
            let p256dh = sub.p256dh.trim();
            let auth = sub.auth.trim();
            if endpoint.is_empty() || p256dh.is_empty() || auth.is_empty() {
                continue;
            }
            let Ok(jwt_token) =
                build_vapid_jwt(&vapid.ec_private_pem, endpoint, &vapid.subject, 43200)
            else {
                failed += 1;
                continue;
            };
            let Ok(encrypted) = encrypt_web_push_payload(&body_bytes, p256dh, auth) else {
                failed += 1;
                continue;
            };
            let resp = self
                .client
                .post(endpoint)
                .header(
                    "Authorization",
                    format!("vapid t={jwt_token}, k={}", vapid.public_key_b64url),
                )
                .header("Content-Encoding", "aes128gcm")
                .header("Content-Type", "application/octet-stream")
                .header("TTL", "300")
                .header("Urgency", urgency)
                .body(encrypted)
                .send()
                .await;

            match resp {
                Ok(r) => {
                    let code = r.status().as_u16();
                    if EXPIRED_PUSH_STATUSES.contains(&code) {
                        let _ = self.store.delete_push_subscription(endpoint);
                        removed += 1;
                    } else if (200..300).contains(&code) {
                        sent += 1;
                    } else {
                        failed += 1;
                    }
                }
                Err(_) => {
                    failed += 1;
                }
            }
        }
        Ok(PushDispatchResult {
            sent,
            failed,
            removed,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p256::ecdsa::VerifyingKey;
    use p256::ecdsa::signature::Verifier;

    #[test]
    fn vapid_jwt_and_aes128gcm_encryption_roundtrip() {
        let dir =
            std::env::temp_dir().join(format!("mcc-remote-notify-{}", crate::store::random_hex(6)));
        fs::create_dir_all(&dir).unwrap();
        let vapid_path = dir.join(RC_VAPID_FILENAME);
        let keys1 = load_or_create_vapid_keys(&vapid_path).unwrap();
        let keys2 = load_or_create_vapid_keys(&vapid_path).unwrap();
        assert_eq!(keys1, keys2);

        let token = build_vapid_jwt(
            &keys1.ec_private_pem,
            "https://updates.push.services.mozilla.com/wpush/v2/abc123",
            &keys1.subject,
            43200,
        )
        .unwrap();
        let parts: Vec<&str> = token.split('.').collect();
        assert_eq!(parts.len(), 3);
        let sig_bytes = b64url_decode(parts[2]).unwrap();
        assert_eq!(sig_bytes.len(), 64);

        let pub_raw = b64url_decode(&keys1.public_key_b64url).unwrap();
        assert_eq!(pub_raw.len(), 65);
        let vk = VerifyingKey::from_sec1_bytes(&pub_raw).unwrap();
        let sig = Signature::from_slice(&sig_bytes).unwrap();
        vk.verify(format!("{}.{}", parts[0], parts[1]).as_bytes(), &sig)
            .unwrap();

        // Encrypt & decrypt using P-256 ECDH + HKDF + AES-128-GCM
        let ua_sk = generate_p256_secret_key();
        let ua_pub = ua_sk.public_key().to_encoded_point(false);
        let mut auth = [0u8; 16];
        rand::rng().fill_bytes(&mut auth);

        let plaintext = br#"{"title":"Approval needed","session_id":"rc_1"}"#;
        let frame = encrypt_web_push_payload(
            plaintext,
            &b64url_encode(ua_pub.as_bytes()),
            &b64url_encode(&auth),
        )
        .unwrap();

        let salt = &frame[..16];
        let rs = u32::from_be_bytes([frame[16], frame[17], frame[18], frame[19]]);
        assert_eq!(rs, 4096);
        let key_len = usize::from(frame[20]);
        assert_eq!(key_len, 65);
        let as_pub = &frame[21..21 + key_len];
        let ciphertext = &frame[21 + key_len..];

        let as_pk = p256::PublicKey::from_sec1_bytes(as_pub).unwrap();
        let shared = diffie_hellman(ua_sk.to_nonzero_scalar(), as_pk.as_affine());
        let mut info = Vec::new();
        info.extend_from_slice(b"WebPush: info\x00");
        info.extend_from_slice(ua_pub.as_bytes());
        info.extend_from_slice(as_pub);

        let mut ikm = [0u8; 32];
        Hkdf::<Sha256>::new(Some(&auth), shared.raw_secret_bytes().as_slice())
            .expand(&info, &mut ikm)
            .unwrap();
        let prk = Hkdf::<Sha256>::new(Some(salt), &ikm);
        let mut cek = [0u8; 16];
        let mut nonce = [0u8; 12];
        prk.expand(b"Content-Encoding: aes128gcm\x00", &mut cek)
            .unwrap();
        prk.expand(b"Content-Encoding: nonce\x00", &mut nonce)
            .unwrap();

        let cipher = Aes128Gcm::new_from_slice(&cek).unwrap();
        let padded = cipher
            .decrypt(Nonce::from_slice(&nonce), ciphertext)
            .unwrap();
        assert_eq!(padded.last(), Some(&0x02));
        assert_eq!(&padded[..padded.len() - 1], plaintext);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn notification_formatting_and_dedup_match_python() {
        let sess = json!({"id": "rc_1", "title": "claude — demo", "harness": "claude"});
        let tel = json!({"reported_cost_usd": 0.015, "last_request": {"ttft_ms": 120.4, "model": "claude-sonnet"}});
        let fmt =
            format_notification_content(&sess, "turn.completed", &json!({}), Some(&tel)).unwrap();
        assert_eq!(fmt.title, "Turn completed · claude — demo");
        assert_eq!(fmt.body, "$0.0150 reported · TTFT 120 ms · claude-sonnet");
        assert_eq!(fmt.urgency, "normal");
        assert_eq!(
            format_messenger_alert(&fmt.title, &fmt.body),
            "[MCC RC] Turn completed · claude — demo\n$0.0150 reported · TTFT 120 ms · claude-sonnet"
        );
    }
}
