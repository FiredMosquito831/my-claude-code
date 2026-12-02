//! GUI-free networking primitives for My Claude Code (`mcc-net`):
//! - Tor control-port client (`tor_control`)
//! - Proxy candidate & feed parser + label masking (`proxy_fetch`)
//! - Concurrent strict-TLS proxy checker (`proxy_check`)
//! - WireGuard `.conf` -> `wireproxy` TOML renderer & process lifecycle (`wireproxy`)

pub mod proxy_check;
pub mod proxy_fetch;
pub mod tor_control;
pub mod wireproxy;
