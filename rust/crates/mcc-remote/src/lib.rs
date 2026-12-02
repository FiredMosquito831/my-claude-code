//! GUI-free Remote Control (`/rc`) runtime primitives for My Claude Code (`mcc-remote`).
//!
//! Modules:
//! - `store`: `rc_sessions.db` SQLite WAL store, device registry, and session signing secret.
//! - `pty`: Cross-platform ConPTY (Windows) and POSIX PTY (Unix) interactive session bridge.
//! - `qr`: Pure-Rust ISO/IEC 18004 QR Version 1..10 Error Correction Level L SVG generator.
//! - `hub`: Remote Hub state machine, event replay, Axum WebSocket codecs/router, sidecar survival, and tunnel validation.
//! - `notifications`: Web Push VAPID (RFC 8292) + `aes128gcm` (RFC 8291), dedup window, and alert formatting.

pub mod hub;
pub mod notifications;
pub mod pty;
pub mod qr;
pub mod store;
