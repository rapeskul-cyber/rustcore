// Executor layer — Rust port of 9Router open-sse/executors.
// base.js → base.rs (trait + retry/fallback engine), default.js → default.rs,
// antigravity.js → antigravity.rs.
// Not yet wired into request routes, so most items are intentionally unused.
#![allow(dead_code)]
pub mod antigravity;
pub mod base;
pub mod codex;
pub mod deepseek_web;
pub mod default;
pub mod gemini_cli;
pub mod gemini_web;
pub mod glm;
pub mod grok_cli;
pub mod kiro;
pub mod kimi_web;
pub mod opencode;
pub mod zcode;

pub use antigravity::AntigravityExecutor;
pub use base::Executor;
#[allow(unused_imports)]
pub use base::{Credentials, ProviderConfig};
pub use default::DefaultExecutor;
