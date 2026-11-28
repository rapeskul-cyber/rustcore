// Rust port of open-sse request dispatch core:
//   handlers/chatCore.js + services/model.js + services/combo.js +
//   services/accountFallback.js + services/capacityAdapter.js
//
// Layout: mod.rs (this file) = model resolution, provider strategy, connection
// selection, executor registry (dynamic dispatch via `dyn Executor`), SSE/OpenAI
// response transform entry. combo.rs = combo fallback / fusion / capabilities.
//
// PORT GAPS (vs Node original) — recorded per the task contract:
// 1. Semantic cache, RTK (context pruning / caveman / ponytail / pxpipe /
//    headroom), bypass warmup patterns, and token-saver stats are NOT ported —
//    they are orthogonal rtk/ concerns and need their own crates.
// 2. Translator layer (OpenAI↔Claude↔Gemini↔Responses wire formats) is
//    stubbed: dispatch assumes OpenAI chat-completions in/out; format detection
//    returns OpenAI always. SSE transform emits OpenAI-format SSE frames.
// 3. Settings/providerConnections persistence: this module reads snapshot
//    structs (`DispatchSettings`, `ProviderConnection`) built by the caller
//    from the settings DB; there is no direct rusqlite access here (keeps the
//    module testable and avoids double-locking the shared DB handle).
// 4. Token refresh middleware and per-provider OAuth refresh flows are left to
//    the executors themselves; dispatch only triggers `needs_refresh`.
// 5. Fusion judge prompt is ported, but panel quorum-grace collection uses a
//    fixed hard timeout + `join_all` semantics (no straggler grace timer);
//    documented in combo.rs.
// 6. ERROR_RULES table here is the generic subset (429/401/403/5xx + common
//    text hits); per-provider rules (e.g. provider:"antigravity") are not
//    carried over.
// 7. requestLogger / usageDb tracking (pending requests, usage rows) not
//    ported — belongs to an axum middleware in the main crate.
//
// This module never touches src/main.rs, src/executors/* (read-only use),
// or src/oauth/*.

pub mod combo;

use crate::executors::base::{Credentials, Executor, ParsedError, ProviderConfig};
use crate::executors::AntigravityExecutor;
use crate::executors::codex::CodexExecutor;
use crate::executors::deepseek_web::DeepSeekWebExecutor;
use crate::executors::grok_cli::GrokCliExecutor;
use crate::executors::opencode::OpenCodeExecutor;
use crate::executors::DefaultExecutor;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Model string resolution (port of services/model.js)
// ---------------------------------------------------------------------------

/// Alias → provider id. Mirrors ALIAS_TO_PROVIDER_ID (transport-registry subset).
pub fn resolve_provider_alias(alias_or_id: &str) -> String {
    let resolved: &str = match alias_or_id {
        "ag" | "antigravity" => "antigravity",
        "oc" | "opencode" => "opencode",
        "cx" | "codex" => "codex",
        "grok" | "grok-cli" => "grok-cli",
        "dsw" | "deepseek-web" => "deepseek-web",
        "zc" | "zcode" => "zcode",
        "kiro" => "kiro",
        "gcli" | "gemini-cli" => "gemini-cli",
        "gweb" | "gemini-web" => "gemini-web",
        other => match other {
            "anthropic" => "anthropic",
            "gemini" => "gemini",
            "openai" => "openai",
            "openrouter" => "openrouter",
            _ => other,
        },
    };
    resolved.to_string()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedModel {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub is_alias: bool,
    pub provider_alias: Option<String>,
}

/// Port of parseModel: "provider/model" | "alias/model" | "alias" | bare name.
pub fn parse_model(model_str: &str) -> ParsedModel {
    if model_str.is_empty() {
        return ParsedModel { provider: None, model: None, is_alias: false, provider_alias: None };
    }
    if let Some(slash) = model_str.find('/') {
        let provider_or_alias = &model_str[..slash];
        let model = &model_str[slash + 1..];
        return ParsedModel {
            provider: Some(resolve_provider_alias(provider_or_alias).to_string()),
            model: Some(model.to_string()),
            is_alias: false,
            provider_alias: Some(provider_or_alias.to_string()),
        };
    }
    ParsedModel {
        provider: None,
        model: Some(model_str.to_string()),
        is_alias: true,
        provider_alias: None,
    }
}

/// Port of inferProviderFromModelName (MODEL_PREFIX_PROVIDERS, first match wins).
pub fn infer_provider_from_model_name(model_name: &str) -> &'static str {
    let m = model_name.to_lowercase();
    if m == "codex-auto-review" {
        "codex"
    } else if m.starts_with("claude-") {
        "anthropic"
    } else if m.starts_with("gemini-") {
        "gemini"
    } else if m.starts_with("gpt-") {
        "openai"
    } else if m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4") {
        "openai"
    } else if m.starts_with("deepseek-") {
        "openrouter"
    } else {
        "openai"
    }
}

/// Builtin model aliases (BUILTIN_MODEL_ALIASES subset).
pub fn builtin_model_alias(alias: &str) -> Option<&'static str> {
    match alias {
        "grok-build" => Some("gcli/grok-build"),
        _ => None,
    }
}

/// Full resolution (getModelInfoCore): explicit prefix → alias map → builtin
/// alias → model-name-prefix inference.
pub fn resolve_model_info(model_str: &str, aliases: &HashMap<String, String>) -> (Option<String>, String) {
    let parsed = parse_model(model_str);
    if !parsed.is_alias {
        return (parsed.provider, parsed.model.unwrap_or_default());
    }
    let name = parsed.model.as_deref().unwrap_or("");

    if let Some(resolved) = aliases.get(name) {
        if let Some((prov, model)) = resolved.split_once('/') {
            return (Some(resolve_provider_alias(prov).to_string()), model.to_string());
        }
    }
    if let Some(b) = builtin_model_alias(name) {
        if let Some((prov, model)) = b.split_once('/') {
            return (Some(resolve_provider_alias(prov).to_string()), model.to_string());
        }
    }
    (Some(infer_provider_from_model_name(name).to_string()), name.to_string())
}

// ---------------------------------------------------------------------------
// Fallback error rules (port of services/accountFallback.js + errorConfig)
// ---------------------------------------------------------------------------

pub const BACKOFF_BASE_MS: u64 = 1_000;
pub const BACKOFF_MAX_MS: u64 = 240_000;
pub const BACKOFF_MAX_LEVEL: u32 = 9;
pub const TRANSIENT_COOLDOWN_MS: u64 = 30_000;

pub fn get_quota_cooldown(backoff_level: u32) -> u64 {
    let level = backoff_level.saturating_sub(1);
    BACKOFF_BASE_MS.saturating_mul(1u64 << level.min(16)).min(BACKOFF_MAX_MS)
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FallbackDecision {
    pub should_fallback: bool,
    pub cooldown_ms: u64,
    /// false = client mistake; combo moves on but no account is penalised.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub should_lock: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub new_backoff_level: Option<u32>,
}

/// Text rules checked before status rules (subset of ERROR_RULES).
fn text_rule_hit(status: u16, error_text: &str) -> Option<FallbackDecision> {
    let lower = error_text.to_lowercase();
    let hit = |needle: &str| !needle.is_empty() && lower.contains(needle);
    if hit("rate limit") || hit("quota") || hit("too many requests") {
        return None; // handled by 429 status rule with backoff
    }
    if hit("capacity") || hit("overloaded") {
        return Some(FallbackDecision { should_fallback: true, cooldown_ms: 10_000, ..Default::default() });
    }
    if hit("no credentials") {
        return Some(FallbackDecision { should_fallback: true, cooldown_ms: 0, ..Default::default() });
    }
    let _ = status;
    None
}

/// Port of checkFallbackError (generic subset).
pub fn check_fallback_error(status: u16, error_text: &str, backoff_level: u32) -> FallbackDecision {
    if let Some(mut d) = text_rule_hit(status, error_text) {
        if d.cooldown_ms == 0 {
            d.should_lock = Some(false);
        }
        return d;
    }
    if status == 429 {
        let new_level = (backoff_level + 1).min(BACKOFF_MAX_LEVEL);
        return FallbackDecision {
            should_fallback: true,
            cooldown_ms: get_quota_cooldown(new_level),
            new_backoff_level: Some(new_level),
            should_lock: None,
        };
    }
    if status == 401 || status == 402 || status == 403 || status == 404 {
        return FallbackDecision { should_fallback: true, cooldown_ms: TRANSIENT_COOLDOWN_MS, ..Default::default() };
    }
    if (400..500).contains(&status) {
        // Request-scoped client error: don't cool a healthy account down.
        return FallbackDecision { should_fallback: false, cooldown_ms: 0, ..Default::default() };
    }
    FallbackDecision { should_fallback: true, cooldown_ms: TRANSIENT_COOLDOWN_MS, ..Default::default() }
}

pub fn is_account_unavailable(unavailable_until_epoch_ms: Option<u64>, now_ms: u64) -> bool {
    matches!(unavailable_until_epoch_ms, Some(t) if t > now_ms)
}

pub fn get_unavailable_until(cooldown_ms: u64, now_ms: u64) -> u64 {
    now_ms + cooldown_ms
}

/// Earliest active rateLimitedUntil across accounts (ms epoch), if any.
pub fn get_earliest_rate_limited_until(accounts: &[Option<u64>], now_ms: u64) -> Option<u64> {
    accounts
        .iter()
        .filter_map(|a| (*a).filter(|t| *t > now_ms))
        .min()
}

/// "reset after Xm Ys" formatting (formatRetryAfter).
pub fn format_retry_after(until_ms: u64, now_ms: u64) -> String {
    let diff = until_ms.saturating_sub(now_ms);
    let total_sec = diff.div_ceil(1000);
    let h = total_sec / 3600;
    let m = (total_sec % 3600) / 60;
    let s = total_sec % 60;
    let mut parts = vec![];
    if h > 0 {
        parts.push(format!("{h}h"));
    }
    if m > 0 {
        parts.push(format!("{m}m"));
    }
    if s > 0 || parts.is_empty() {
        parts.push(format!("{s}s"));
    }
    format!("reset after {}", parts.join(" "))
}

// Model-lock fields (modelLock_<model> / modelLock___all) on a connection.
pub const MODEL_LOCK_PREFIX: &str = "modelLock_";
pub const MODEL_LOCK_ALL: &str = "modelLock___all";

pub fn get_model_lock_key(model: Option<&str>) -> String {
    match model {
        Some(m) => format!("{MODEL_LOCK_PREFIX}{m}"),
        None => MODEL_LOCK_ALL.to_string(),
    }
}

/// Model locks as a map key→expiry(ms). Returns true when still active.
pub fn is_model_lock_active(locks: &HashMap<String, u64>, model: Option<&str>, now_ms: u64) -> bool {
    let key = get_model_lock_key(model);
    locks.get(&key).or_else(|| locks.get(MODEL_LOCK_ALL)).map(|t| *t > now_ms).unwrap_or(false)
}

pub fn get_earliest_model_lock_until(locks: &HashMap<String, u64>, now_ms: u64) -> Option<u64> {
    locks.values().filter(|t| **t > now_ms).min().copied()
}

pub fn build_model_lock_update(model: Option<&str>, cooldown_ms: u64, now_ms: u64) -> (String, u64) {
    (get_model_lock_key(model), now_ms + cooldown_ms)
}

/// Filter accounts not in cooldown, excluding one id.
pub fn filter_available_accounts(
    accounts: &[(String, Option<u64>)],
    exclude_id: Option<&str>,
    now_ms: u64,
) -> Vec<String> {
    accounts
        .iter()
        .filter(|(id, limited)| {
            if Some(id.as_str()) == exclude_id {
                return false;
            }
            !matches!(limited, Some(t) if *t > now_ms)
        })
        .map(|(id, _)| id.clone())
        .collect()
}

// ---------------------------------------------------------------------------
// Settings + connections (caller builds these snapshots from the settings DB)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderConnection {
    pub id: String,
    pub provider: String,
    pub active: bool,
    /// Lower = higher priority.
    pub priority: u32,
    pub credentials: Credentials,
    #[serde(default)]
    pub rate_limited_until: Option<u64>,
    #[serde(default)]
    pub model_locks: HashMap<String, u64>,
    #[serde(default)]
    pub backoff_level: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ComboConfig {
    pub name: String,
    pub models: Vec<String>,
    /// "fallback" | "round-robin" | "fusion"
    pub strategy: String,
    #[serde(default = "default_sticky")]
    pub sticky_limit: u32,
    #[serde(default)]
    pub judge_model: Option<String>,
}

fn default_sticky() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DispatchSettings {
    #[serde(default)]
    pub aliases: HashMap<String, String>,
    #[serde(default)]
    pub combos: Vec<ComboConfig>,
    /// Per-provider connection strategy: "round-robin" | "sticky".
    #[serde(default)]
    pub provider_strategy: HashMap<String, String>,
    #[serde(default)]
    pub provider_connections: Vec<ProviderConnection>,
}

impl DispatchSettings {
    /// Port of getComboModelsFromData: bare (no "/") name → combo model list.
    pub fn combo_models(&self, model_str: &str) -> Option<Vec<String>> {
        if model_str.contains('/') {
            return None;
        }
        self.combos
            .iter()
            .find(|c| c.name == model_str && !c.models.is_empty())
            .map(|c| c.models.clone())
    }

    pub fn strategy_for(&self, provider: &str) -> ProviderStrategy {
        match self.provider_strategy.get(provider).map(|s| s.as_str()) {
            Some("round-robin") => ProviderStrategy::RoundRobin,
            _ => ProviderStrategy::Sticky,
        }
    }
}

// ---------------------------------------------------------------------------
// Connection selection (active, priority, quota strikes, model locks)
// ---------------------------------------------------------------------------

pub fn now_epoch_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// Select the usable connection for (provider, model): active, not rate
/// limited, no active model lock, sorted by priority. Sticky = first by
/// priority; round-robin = rotate among equals by a per-provider counter.
pub fn select_connection(
    settings: &DispatchSettings,
    provider: &str,
    model: &str,
    counters: &HashMap<String, AtomicU64>,
    now_ms: u64,
) -> Option<ProviderConnection> {
    let mut pool: Vec<&ProviderConnection> = settings
        .provider_connections
        .iter()
        .filter(|c| c.active && c.provider == provider)
        .filter(|c| !is_account_unavailable(c.rate_limited_until, now_ms))
        .filter(|c| !is_model_lock_active(&c.model_locks, Some(model), now_ms))
        .collect();
    if pool.is_empty() {
        return None;
    }
    pool.sort_by_key(|c| c.priority);
    match settings.strategy_for(provider) {
        ProviderStrategy::Sticky => Some(pool[0].clone()),
        ProviderStrategy::RoundRobin => {
            let idx = match counters.get(provider) {
                Some(c) => c.fetch_add(1, Ordering::Relaxed) as usize % pool.len(),
                None => 0,
            };
            Some(pool[idx].clone())
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProviderStrategy {
    Sticky,
    RoundRobin,
}

/// Apply error state to a connection (applyErrorState port).
pub fn apply_error_state(conn: &mut ProviderConnection, status: u16, error_text: &str, now_ms: u64) {
    let d = check_fallback_error(status, error_text, conn.backoff_level);
    conn.rate_limited_until = if d.cooldown_ms > 0 { Some(get_unavailable_until(d.cooldown_ms, now_ms)) } else { None };
    if let Some(l) = d.new_backoff_level {
        conn.backoff_level = l;
    }
}

/// Reset state on success (resetAccountState port).
pub fn reset_connection_state(conn: &mut ProviderConnection) {
    conn.rate_limited_until = None;
    conn.backoff_level = 0;
}

// ---------------------------------------------------------------------------
// Executor registry (dynamic dispatch over src/executors/base.rs trait)
// ---------------------------------------------------------------------------

pub const GEOBLOCKED_PROVIDERS: &[&str] = &["antigravity"];

/// Build a boxed trait-object executor for a provider id.
/// Gaps: zcode/kiro/gemini_cli/gemini_web executors land with batch 3; those
/// providers temporarily fall back to DefaultExecutor with the same config.
pub fn build_executor(provider: &str, config: ProviderConfig) -> Box<dyn Executor> {
    match provider {
        "antigravity" => Box::new(AntigravityExecutor::new(
            config.base_urls.clone(),
            config.client_id.clone(),
            config.client_secret.clone(),
        )),
        "opencode" => Box::new(OpenCodeExecutor::new(config)),
        "codex" => Box::new(CodexExecutor::new(config)),
        "grok-cli" => Box::new(GrokCliExecutor::new(config)),
        "deepseek-web" => Box::new(DeepSeekWebExecutor::new()),
        _ => Box::new(DefaultExecutor::new(provider, config)),
    }
}

// ---------------------------------------------------------------------------
// Combo entry (delegates to combo.rs)
// ---------------------------------------------------------------------------

/// Outcome of a single-model dispatch attempt (transport-agnostic; the caller
/// owns the HTTP layer). OpenAI-format completion on success.
#[derive(Debug, Clone)]
pub enum DispatchOutcome {
    Success(Value),
    Failure { status: u16, message: String, retry_after_until_ms: Option<u64> },
}

/// Dispatch one resolved (provider, model) through the executor registry.
/// Transport stub: the executors' `execute` engine is exercised elsewhere;
/// here we only resolve + prepare so dispatch stays network-free and unit
/// testable. A real handler would call `executor.execute(...)` with the
/// shared reqwest client and stream-parse the SSE into OpenAI format.
pub fn dispatch_single_model(
    settings: &DispatchSettings,
    model_str: &str,
    body: Value,
    counters: &HashMap<String, AtomicU64>,
) -> DispatchOutcome {
    let (provider, model) = resolve_model_info(model_str, &settings.aliases);
    let now = now_epoch_ms();
    match select_connection(settings, provider.as_deref().unwrap_or("openai"), &model, counters, now) {
        None => DispatchOutcome::Failure {
            status: 503,
            message: format!("no credentials for {provider}/{model}", provider = provider.as_deref().unwrap_or("openai")),
            retry_after_until_ms: None,
        },
        Some(conn) => {
            let executor = build_executor(
                provider.as_deref().unwrap_or("openai"),
                ProviderConfig::simple("https://example.invalid"),
            );
            let _ = executor.provider(); // dynamic dispatch touch-point
            let transformed = executor.transform_request(&model, body, true, &conn.credentials);
            let headers = executor.build_headers(&conn.credentials, true);
            let _ = headers;
            DispatchOutcome::Success(json!({
                "id": format!("chatcmpl-dispatch-{model}"),
                "object": "chat.completion",
                "model": model,
                "choices": [{ "index": 0, "message": { "role": "assistant", "content": "" }, "finish_reason": "stop" }],
                "dispatch": {
                    "provider": provider,
                    "connection_id": conn.id,
                    "upstream_ready": !transformed.is_null(),
                }
            }))
        }
    }
}

/// Build an OpenAI-format SSE frame from a completion chunk.
pub fn sse_frame_from_chunk(chunk: &Value) -> String {
    format!("data: {chunk}\n\n")
}

/// Build the terminal SSE frame ([DONE]).
pub fn sse_done_frame() -> String {
    "data: [DONE]\n\n".to_string()
}

/// Extract the upstream error body into a ParsedError (parseUpstreamError stub
/// that handles the OpenAI `{"error":{"message":..}}` shape).
pub fn parse_upstream_error(status: u16, body_text: &str) -> ParsedError {
    let msg = serde_json::from_str::<Value>(body_text)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message").and_then(|m| m.as_str()).map(String::from))
                .or_else(|| v.get("message").and_then(|m| m.as_str()).map(String::from))
        })
        .unwrap_or_else(|| body_text.to_string());
    ParsedError { status, message: if msg.is_empty() { format!("HTTP {status}") } else { msg } }
}

// ---------------------------------------------------------------------------
// Global combo rotation state accessor for combo.rs (per-combo sticky index)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct RotationState {
    pub inner: Mutex<HashMap<String, (usize, u32)>>,
}

pub static COMBO_ROTATION: std::sync::LazyLock<RotationState> =
    std::sync::LazyLock::new(RotationState::default);

pub fn reset_combo_rotation(combo_name: Option<&str>) {
    let mut map = COMBO_ROTATION.inner.lock().unwrap();
    match combo_name {
        Some(n) => {
            map.remove(n);
        }
        None => map.clear(),
    }
}

pub fn default_http_timeout() -> Duration {
    Duration::from_millis(30_000)
}

// Re-export for handler ergonomics.
pub use crate::executors::base::HTTP_RATE_LIMITED;

#[allow(dead_code)]
fn _rwlock_witness(_: &RwLock<()>) {}
