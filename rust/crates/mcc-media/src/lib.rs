//! Media payload translation, image/WAV geometry inspection, rail/capability ladders,
//! and recovery state machines for My Claude Code (`PR R7`).
//!
//! Note on Riva gRPC (`Q3`): NVIDIA NIM Riva gRPC streaming (`nim_riva_grpc`) remains
//! Python-side where `nvidia-riva-client` / protobuf gRPC streaming is required;
//! non-gRPC media adapters, capability ladders, and `not_forwarded` tracking remain
//! in full parity.

pub mod image;
pub mod payloads;
pub mod rails;
pub mod recovery;
