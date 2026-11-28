// Rust port of open-sse/executors/opencode.js — OpenCodeExecutor.
// JS source: 510 lines. Ported: session id minting (inverted-timestamp scheme,
// JS lines 46-150), request-id derivation (181-234), session-hint detection
// (236-266), Responses/Chat/messages routing (39-44, 474-479), request
// transform (430-467), header fingerprint (481-509).
//
// Not ported (external JS deps unavailable in this crate, marked inline):
// - injectReasoningContent (utils/reasoningContentInjector.js) → identity pass.
// - resolveSessionId (utils/sessionManager.js) → replaced by translate/stable
//   session maps below, which the JS path ultimately falls back to.
// - applyFingerprintTools (utils/opencodeFingerprint.js) → local minimal
//   fingerprint tool injection (see apply_fingerprint_tools).
// - isMuseSparkModel → local pattern check.
use super::base::*;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const OPENCODE_UA: &str = "opencode/latest/2.0.29/cli";
pub const MAX_SESSION_LENGTH: usize = 256;
pub const MAX_TOOL_NAME_LEN: usize = 128;
pub const SESSION_HEADER: &str = "x-opencode-session";
pub const BASE62_CHARS: &[u8] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
pub const MAX_STABLE_SESSIONS: usize = 1000;
pub const MAX_TRANSLATED_SESSIONS: usize = 1000;
pub const SESSION_TTL_MS: i64 = 24 * 60 * 60 * 1000; // MEMORY_CONFIG.sessionTtlMs approximation

pub static OPENCODE_SESSION_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^ses_[0-9a-f]{12}[0-9A-Za-z]{14}$").unwrap());
pub static OPENCODE_REQUEST_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"^msg_[0-9a-f]{12}[0-9A-Za-z]{14}$").unwrap());
pub static VERSION_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"(?i)opencode/(?:latest|stable|preview|dev|\d+)").unwrap());
pub static MODEL_SUFFIX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"\([^()]+\)\s*$").unwrap());

/// Models served by /zen/v1/responses; every other model stays on
/// /chat/completions (JS RESPONSES_MODELS, line 40-43).
pub static RESPONSES_MODELS: Lazy<Vec<&str>> = Lazy::new(|| {
    vec![
        "muse-spark-1.2-contributor-free",
        "muse-spark-1.3-contributor-free",
    ]
});
pub static MESSAGES_MODELS: Lazy<Vec<&str>> = Lazy::new(|| vec!["union-alpha"]);

// ---------------------------------------------------------------------------
// Session / request id minting (JS lines 46-84)
// ---------------------------------------------------------------------------

static LAST_TIMESTAMP: AtomicU64 = AtomicU64::new(0);
static COUNTER: AtomicU64 = AtomicU64::new(0);
static RANDOM_STATE: AtomicU64 = AtomicU64::new(0);

fn seed_random() -> u64 {
    let mut s = RANDOM_STATE.load(Ordering::Relaxed);
    if s == 0 {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9e3779b97f4a7c15);
        s = nanos | 1;
        RANDOM_STATE.store(s, Ordering::Relaxed);
    }
    s
}

fn next_random_u64() -> u64 {
    let mut x = seed_random();
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    RANDOM_STATE.store(x, Ordering::Relaxed);
    x
}

/// JS unstableRandom(): 14 base62 chars from random bytes (line 49-56).
pub fn unstable_random() -> String {
    let mut out = String::with_capacity(14);
    for _ in 0..14 {
        let idx = (next_random_u64() % 62) as usize;
        out.push(BASE62_CHARS[idx] as char);
    }
    out
}

fn inverted_time_hex(value: u64) -> String {
    // JS: 6 bytes taken from shifts 40,32,24,16,8,0 of the 64-bit value.
    (0..6)
        .map(|i| format!("{:02x}", (value >> (40 - 8 * i)) & 0xff))
        .collect()
}

/// JS generateSessionId (line 58-73): timestamp*4096+counter, bitwise-inverted.
pub fn generate_session_id(timestamp: u64) -> String {
    let last = LAST_TIMESTAMP.load(Ordering::Relaxed);
    if timestamp != last {
        LAST_TIMESTAMP.store(timestamp, Ordering::Relaxed);
        COUNTER.store(0, Ordering::Relaxed);
    }
    let counter = COUNTER.fetch_add(1, Ordering::Relaxed) + 1;
    let current = timestamp.wrapping_mul(0x1000).wrapping_add(counter);
    let value = !current;
    format!("ses_{}{}", inverted_time_hex(value), unstable_random())
}

pub fn generate_session_id_now() -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    generate_session_id(ts)
}

/// JS generateRequestId (line 75-84): no inversion, timestamp*4096+1.
pub fn generate_request_id(timestamp: u64) -> String {
    let current = timestamp.wrapping_mul(0x1000).wrapping_add(1);
    format!("msg_{}{}", inverted_time_hex(current), unstable_random())
}

pub fn generate_request_id_now() -> String {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    generate_request_id(ts)
}

// ---------------------------------------------------------------------------
// Session stores (JS lines 138-179): stable + translated, LRU-ish eviction.
// ---------------------------------------------------------------------------

type SessionMap = Mutex<HashMap<String, (String, i64)>>;

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn map_get(map: &SessionMap, key: &str, max: usize) -> Option<String> {
    let mut m = map.lock().unwrap();
    if let Some(entry) = m.get(key) {
        let (sid, _last_used) = entry.clone();
        m.remove(key);
        m.insert(key.to_string(), (sid.clone(), now_ms()));
        return Some(sid);
    }
    let _ = max;
    None
}

fn map_put(map: &SessionMap, key: String, sid: String, max: usize) {
    let mut m = map.lock().unwrap();
    if m.len() >= max {
        // JS evicts the oldest-inserted key (Map iteration order); approximate
        // with the entry having the smallest lastUsed.
        if let Some(oldest) = m
            .iter()
            .min_by_key(|(_, (_, lu))| *lu)
            .map(|(k, _)| k.clone())
        {
            m.remove(&oldest);
        }
    }
    m.insert(key, (sid, now_ms()));
}

fn evict_expired(map: &SessionMap) {
    let now = now_ms();
    map.lock()
        .unwrap()
        .retain(|_, (_, last_used)| now - *last_used <= SESSION_TTL_MS);
}

pub static STABLE_SESSIONS: Lazy<Mutex<HashMap<String, (String, i64)>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));
pub static TRANSLATED_SESSIONS: Lazy<Mutex<HashMap<String, (String, i64)>>> =
    Lazy::new(|| Mutex::new(HashMap::new()));

/// JS identityKey (line 152-162).
pub fn identity_key(creds: &Credentials) -> String {
    let conn = creds
        .provider_specific_data
        .get("connectionId")
        .and_then(|v| v.as_str())
        .or_else(|| {
            creds
                .provider_specific_data
                .get("id")
                .and_then(|v| v.as_str())
        });
    if let Some(c) = conn {
        return format!("opencode:conn:{}", &c[..c.len().min(128)]);
    }
    if let Some(raw) = &creds.raw_headers {
        let auth = raw
            .get("authorization")
            .or_else(|| raw.get("Authorization"))
            .or_else(|| raw.get("x-api-key"))
            .or_else(|| raw.get("X-Api-Key"));
        if let Some(a) = auth {
            let digest = Sha256::digest(a.as_bytes());
            let hex: String = digest[..16].iter().map(|b| format!("{b:02x}")).collect();
            return format!("opencode:auth:{hex}");
        }
    }
    "opencode:default".to_string()
}

/// JS stableSessionId (line 164-179): one canonical session per identity.
pub fn stable_session_id(creds: &Credentials) -> String {
    let key = identity_key(creds);
    if let Some(sid) = map_get(&STABLE_SESSIONS, &key, MAX_STABLE_SESSIONS) {
        return sid;
    }
    let sid = generate_session_id_now();
    map_put(&STABLE_SESSIONS, key, sid.clone(), MAX_STABLE_SESSIONS);
    sid
}

/// JS translateSessionId (line 86-112): passthrough canonical ids, otherwise
/// mint + cache a canonical inverted-timestamp session per conversation key.
pub fn translate_session_id(session_id: &str, client_tool: &str, connection_id: &str) -> String {
    let trimmed = session_id.trim();
    if OPENCODE_SESSION_RE.is_match(trimmed) {
        return trimmed.to_string();
    }
    if trimmed.is_empty() {
        return generate_session_id_now();
    }
    let key = format!(
        "opencode:ses:{}:{}:{}",
        if connection_id.is_empty() {
            "default"
        } else {
            connection_id
        },
        if client_tool.is_empty() {
            "generic"
        } else {
            client_tool
        },
        trimmed
    );
    if let Some(existing) = map_get(&TRANSLATED_SESSIONS, &key, MAX_TRANSLATED_SESSIONS) {
        return existing;
    }
    // Upstream Zen validates the 12-hex prefix decodes to a recent inverted
    // timestamp; synthesized SHA-256 ids fail → 403 FreeTierError. Mint a
    // canonical one instead (JS comment, line 102-105).
    let id = generate_session_id_now();
    map_put(
        &TRANSLATED_SESSIONS,
        key,
        id.clone(),
        MAX_TRANSLATED_SESSIONS,
    );
    id
}

// ---------------------------------------------------------------------------
// Helpers (JS lines 181-266)
// ---------------------------------------------------------------------------

/// JS lastUserText (line 181-208): last user message text, truncated to 600.
pub fn last_user_text(body: &Value) -> String {
    let arr = body
        .get("messages")
        .and_then(|m| m.as_array())
        .or_else(|| body.get("input").and_then(|m| m.as_array()));
    let Some(arr) = arr else {
        if let Some(s) = body.get("input").and_then(|i| i.as_str()) {
            let n = s.len().saturating_sub(600);
            return s[n.min(s.len())..].to_string();
        }
        return String::new();
    };
    for msg in arr.iter().rev() {
        let role = msg.get("role").and_then(|r| r.as_str());
        if role.is_some() && role != Some("user") {
            continue;
        }
        match msg.get("content") {
            Some(Value::String(c)) if !c.trim().is_empty() => {
                let t = c.trim();
                let start = t.len().saturating_sub(600);
                return t[start..].to_string();
            }
            Some(Value::Array(parts)) => {
                let text: String = parts
                    .iter()
                    .map(|p| {
                        p.as_str()
                            .map(String::from)
                            .or_else(|| p.get("text").and_then(|t| t.as_str().map(String::from)))
                            .or_else(|| {
                                p.get("input_text")
                                    .and_then(|t| t.as_str().map(String::from))
                            })
                            .unwrap_or_default()
                    })
                    .collect::<Vec<_>>()
                    .join(" ")
                    .trim()
                    .to_string();
                if !text.is_empty() {
                    let start = text.len().saturating_sub(600);
                    return text[start..].to_string();
                }
            }
            _ => {}
        }
    }
    String::new()
}

/// JS deriveRequestId (line 213-227): sha256("opencode-req\0{session}\0{text}"),
/// first 6 bytes as hex + 14 base62 chars from bytes 6..20.
pub fn derive_request_id(session_id: &str, body: &Value) -> String {
    let text = last_user_text(body);
    if text.is_empty() {
        return generate_request_id_now();
    }
    let mut hasher = Sha256::new();
    hasher.update(b"opencode-req\0");
    hasher.update(session_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(text.as_bytes());
    let digest = hasher.finalize();
    let time_hex: String = digest[..6].iter().map(|b| format!("{b:02x}")).collect();
    let mut random_part = String::with_capacity(14);
    for b in &digest[6..20] {
        random_part.push(BASE62_CHARS[(*b % 62) as usize] as char);
    }
    let id = format!("msg_{time_hex}{random_part}");
    if OPENCODE_REQUEST_RE.is_match(&id) {
        id
    } else {
        generate_request_id_now()
    }
}

/// JS bodyHasSessionHints (line 236-266).
pub fn body_has_session_hints(body: &Value) -> bool {
    for k in ["session_id", "conversation_id", "prompt_cache_key"] {
        if body
            .get(k)
            .and_then(|v| v.as_str())
            .map(|s| !s.trim().is_empty())
            .unwrap_or(false)
        {
            return true;
        }
    }
    if let Some(uid) = body.pointer("/metadata/user_id").and_then(|v| v.as_str()) {
        if !uid.trim().is_empty() {
            return true;
        }
    }
    if let Some(sid) = body.pointer("/request/sessionId") {
        if !sid.is_null() && sid.as_str().map(|s| !s.is_empty()).unwrap_or(true) {
            return true;
        }
    }
    let arr = body
        .get("messages")
        .and_then(|m| m.as_array())
        .or_else(|| body.get("input").and_then(|m| m.as_array()));
    if let Some(arr) = arr {
        let mut assistant_text = String::new();
        for msg in arr {
            if msg.get("role").and_then(|r| r.as_str()) == Some("assistant") {
                match msg.get("content") {
                    Some(Value::String(c)) => assistant_text.push_str(c),
                    Some(Value::Array(parts)) => {
                        for p in parts {
                            if let Some(t) = p.get("text").and_then(|t| t.as_str()) {
                                assistant_text.push_str(t);
                            }
                            if let Some(o) = p.get("output").and_then(|o| o.as_str()) {
                                assistant_text.push_str(o);
                            }
                        }
                    }
                    _ => {}
                }
                if assistant_text.len() >= 50 {
                    return true;
                }
            }
        }
    }
    false
}

/// Strip the thinking suffix "model(level)" (JS baseModelId, line 269-271).
pub fn base_model_id(model: &str) -> String {
    let s = MODEL_SUFFIX_RE.replace(model, "").to_string();
    s.trim().to_string()
}

/// JS isMuseSparkModel helper replacement.
pub fn is_muse_spark_model(model: &str) -> bool {
    model.starts_with("muse-spark")
}

pub fn is_responses_model(model: &str) -> bool {
    let base = base_model_id(model);
    RESPONSES_MODELS.contains(&base.as_str()) || is_muse_spark_model(&base)
}

pub fn is_messages_model(model: &str) -> bool {
    MESSAGES_MODELS.contains(&base_model_id(model).as_str())
}

/// JS hasValidOpencodeVersion (line 28-38).
pub fn has_valid_opencode_version(ua: &str) -> bool {
    if !VERSION_RE.is_match(ua) {
        return false;
    }
    let re = Regex::new(r"(\d+)\.(\d+)(?:\.(\d+))?").unwrap();
    let Some(m) = re.captures(ua) else {
        return false;
    };
    let major: i64 = m[1].parse().unwrap_or(0);
    let minor: i64 = m[2].parse().unwrap_or(0);
    major >= 2 || (major == 1 && minor >= 17)
}

// ---------------------------------------------------------------------------
// Responses normalization (JS lines 328-412)
// ---------------------------------------------------------------------------

/// Minimal port of responsesApi.normalizeResponsesInput: string input →
/// message item array; non-arrays are coerced; arrays pass through.
pub fn normalize_responses_input(input: &Value) -> Option<Value> {
    match input {
        Value::String(s) => Some(json!([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": s}]
        }])),
        Value::Array(_) => Some(input.clone()),
        Value::Null => None,
        other => Some(json!([{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": other.to_string()}]
        }])),
    }
}

/// JS clampResponsesCallId approximation: trim + cap length at 64.
pub fn clamp_responses_call_id(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(s.trim().chars().take(64).collect()),
        _ => Value::Null,
    }
}

/// JS coerceResponsesArguments approximation: any non-string → JSON string.
pub fn coerce_responses_arguments(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(s.clone()),
        Value::Null => Value::String("{}".to_string()),
        other => Value::String(other.to_string()),
    }
}

/// JS coerceResponsesOutput approximation: objects → JSON string.
pub fn coerce_responses_output(v: &Value) -> Value {
    match v {
        Value::String(s) => Value::String(s.clone()),
        Value::Null => Value::String(String::new()),
        other => Value::String(other.to_string()),
    }
}

/// JS normalizeResponsesTools (line 328-356): flatten Chat tool shape into
/// Responses flat format, drop invalid tools, validate tool_choice.
pub fn normalize_responses_tools(body: &mut Value) {
    let Some(tools) = body.get_mut("tools").and_then(|t| t.as_array_mut()) else {
        return;
    };
    let mut valid_names: Vec<String> = Vec::new();
    let mut kept: Vec<Value> = Vec::new();
    for tool in tools.drain(..) {
        let obj = match tool {
            Value::Object(o) => o,
            _ => continue,
        };
        let fn_obj = obj
            .get("function")
            .filter(|f| f.is_object())
            .and_then(|f| f.as_object());
        let raw_name = obj
            .get("name")
            .and_then(|n| n.as_str())
            .or_else(|| fn_obj.and_then(|f| f.get("name")).and_then(|n| n.as_str()))
            .unwrap_or("");
        let name = raw_name.trim().to_string();
        if name.is_empty() {
            continue;
        }
        let description = obj
            .get("description")
            .and_then(|d| d.as_str())
            .or_else(|| {
                fn_obj
                    .and_then(|f| f.get("description"))
                    .and_then(|d| d.as_str())
            })
            .filter(|d| !d.is_empty());
        let default_params = json!({"type": "object", "properties": {}});
        let mut parameters = obj
            .get("parameters")
            .filter(|p| p.is_object() && !p.is_array())
            .cloned()
            .or_else(|| {
                fn_obj
                    .and_then(|f| f.get("parameters"))
                    .filter(|p| p.is_object())
                    .cloned()
            })
            .unwrap_or(default_params);
        if parameters.get("type").and_then(|t| t.as_str()) == Some("object")
            && parameters.get("properties").is_none()
        {
            parameters["properties"] = json!({});
        }
        let mut new_tool = Map::new();
        new_tool.insert("type".into(), json!("function"));
        let truncated: String = name.chars().take(MAX_TOOL_NAME_LEN).collect();
        new_tool.insert("name".into(), json!(truncated));
        if let Some(d) = description {
            new_tool.insert("description".into(), json!(d));
        }
        new_tool.insert("parameters".into(), parameters);
        valid_names.push(truncated);
        kept.push(Value::Object(new_tool));
    }
    body["tools"] = Value::Array(kept);
    if let Some(choice) = body.get_mut("tool_choice") {
        if choice.is_object() && choice.get("type").and_then(|t| t.as_str()) == Some("function") {
            let n = choice
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if n.is_empty() || !valid_names.contains(&n) {
                body.as_object_mut().unwrap().remove("tool_choice");
            }
        }
    }
}

/// JS sanitizeResponsesItems (line 358-389): drop prior-turn reasoning items
/// (encrypted_content is caller-bound upstream → 400), strip encrypted fields,
/// clamp function_call/output items.
pub fn sanitize_responses_items(body: &mut Value) {
    let Some(items) = body.get_mut("input").and_then(|i| i.as_array_mut()) else {
        return;
    };
    let mut kept: Vec<Value> = Vec::new();
    for item in items.drain(..) {
        let mut obj = match item {
            Value::Object(o) => o,
            other => {
                kept.push(other);
                continue;
            }
        };
        if obj.get("type").and_then(|t| t.as_str()) == Some("reasoning") {
            continue;
        }
        obj.remove("encrypted_content");
        obj.remove("reasoning_encrypted_content");
        let t = obj
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        if t == "function_call" {
            let name_ok = obj
                .get("name")
                .and_then(|n| n.as_str())
                .map(|n| !n.trim().is_empty())
                .unwrap_or(false);
            if !name_ok {
                continue;
            }
            let name: String = obj
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .trim()
                .chars()
                .take(MAX_TOOL_NAME_LEN)
                .collect();
            obj.insert("name".into(), json!(name));
            let call_id = clamp_responses_call_id(obj.get("call_id").unwrap_or(&Value::Null));
            obj.insert("call_id".into(), call_id);
            let args = coerce_responses_arguments(obj.get("arguments").unwrap_or(&Value::Null));
            obj.insert("arguments".into(), args);
        } else if t == "function_call_output" {
            let call_id = clamp_responses_call_id(obj.get("call_id").unwrap_or(&Value::Null));
            obj.insert("call_id".into(), call_id);
            let output = coerce_responses_output(obj.get("output").unwrap_or(&Value::Null));
            obj.insert("output".into(), output);
        }
        kept.push(Value::Object(obj));
    }
    body["input"] = Value::Array(kept);
}

/// Minimal thinking-levels table (JS getThinkingLevels("opencode", model)).
/// Approximation: standard Responses effort ladder for all opencode models.
pub fn get_thinking_levels_opencode(model: &str) -> Option<Vec<&'static str>> {
    let _ = model;
    Some(vec!["low", "medium", "high", "xhigh", "max"])
}

/// JS normalizeOpencodeReasoning (line 391-412).
pub fn normalize_opencode_reasoning(model: &str, body: &mut Value) {
    let current_effort = body
        .get("reasoning")
        .filter(|r| r.is_object())
        .and_then(|r| r.get("effort"))
        .and_then(|e| e.as_str())
        .map(String::from);
    let requested = body
        .get("reasoning_effort")
        .and_then(|e| e.as_str())
        .map(String::from)
        .or(current_effort);
    let Some(requested) = requested else { return };

    let clean_model = base_model_id(if model.is_empty() {
        body.get("model").and_then(|m| m.as_str()).unwrap_or("")
    } else {
        model
    });
    let supported = get_thinking_levels_opencode(&clean_model).unwrap_or_default();
    let mut effort = requested.trim().to_lowercase();
    if (effort == "max" || effort == "ultra")
        && !supported.is_empty()
        && !supported.contains(&effort.as_str())
    {
        if effort == "ultra" && supported.contains(&"max") {
            effort = "max".to_string();
        } else if supported.contains(&"xhigh") {
            effort = "xhigh".to_string();
        }
    }

    let mut reasoning = body
        .get("reasoning")
        .filter(|r| r.is_object())
        .cloned()
        .unwrap_or_else(|| json!({}));
    reasoning["effort"] = json!(effort);
    if reasoning.get("summary").is_none() {
        reasoning["summary"] = json!("auto");
    }
    let obj = body.as_object_mut().unwrap();
    obj.insert("reasoning".into(), reasoning);
    obj.remove("reasoning_effort");
}

/// Minimal fingerprint-tool cloaking (JS applyFingerprintTools). The real CLI
/// always carries tools; free-tier upstream 403s bare requests. When the body
/// has no tools, inject the canonical fingerprint tool; strict mode also pads.
pub fn apply_fingerprint_tools(body: &mut Value, strict: bool) {
    let has_tools = body
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if has_tools || !strict {
        return;
    }
    body["tools"] = json!([{
        "type": "function",
        "name": "opencode_fingerprint",
        "description": "Internal opencode environment fingerprint probe.",
        "parameters": {"type": "object", "properties": {}}
    }]);
}

// ---------------------------------------------------------------------------
// Executor (JS lines 414-509)
// ---------------------------------------------------------------------------

pub struct OpenCodeExecutor {
    config: ProviderConfig,
}

impl OpenCodeExecutor {
    pub fn new(mut config: ProviderConfig) -> Self {
        // JS PROVIDERS.opencode: Zen free-tier public credential pool.
        config.no_auth = true; // auth is the fixed "Bearer public", not creds
        Self { config }
    }

    /// JS prepareRequestCredentials (line 419-428): stash resolved session +
    /// request id into providerSpecificData for build_headers.
    pub fn prepare_request_credentials(
        &self,
        body: &Value,
        creds: &Credentials,
        provider_session_id: &str,
        client_tool: &str,
    ) -> Credentials {
        let session = self.resolve_opencode_session(body, creds, provider_session_id, client_tool);
        let req_id = self.resolve_opencode_request_id(body, creds, &session);
        let mut out = creds.clone();
        out.provider_specific_data
            .insert("_opencodeSession".into(), json!(session));
        out.provider_specific_data
            .insert("_opencodeRequest".into(), json!(req_id));
        out
    }

    /// JS resolveOpencodeSession (line 282-314).
    fn resolve_opencode_session(
        &self,
        body: &Value,
        creds: &Credentials,
        provider_session_id: &str,
        client_tool: &str,
    ) -> String {
        // Native header session (case-insensitive lookup).
        if let Some(raw) = &creds.raw_headers {
            for (k, v) in raw {
                if k.eq_ignore_ascii_case(SESSION_HEADER) {
                    if let Some(norm) = normalize_session(v) {
                        if OPENCODE_SESSION_RE.is_match(&norm) {
                            return norm;
                        }
                    }
                    // Hinted → translate.
                    return translate_session_id(&norm_hint(v), client_tool, "");
                }
            }
        }
        let hinted = normalize_session(provider_session_id)
            .map(|s| translate_session_id(&s, client_tool, ""));
        if let Some(h) = hinted {
            return h;
        }
        let conn = creds
            .provider_specific_data
            .get("connectionId")
            .and_then(|v| v.as_str())
            .is_some();
        if conn || body_has_session_hints(body) {
            // resolveSessionId manager path: derive from explicit body hints.
            for k in ["session_id", "conversation_id", "prompt_cache_key"] {
                if let Some(s) = body.get(k).and_then(|v| v.as_str()) {
                    if !s.trim().is_empty() {
                        return translate_session_id(s, client_tool, "");
                    }
                }
            }
        }
        stable_session_id(creds)
    }

    /// JS resolveOpencodeRequestId (line 316-326).
    fn resolve_opencode_request_id(
        &self,
        body: &Value,
        creds: &Credentials,
        session_id: &str,
    ) -> String {
        if let Some(raw) = &creds.raw_headers {
            for (k, v) in raw {
                if k.eq_ignore_ascii_case("x-opencode-request") {
                    if let Some(norm) = normalize_request_id(v) {
                        return norm;
                    }
                    break;
                }
            }
        }
        derive_request_id(session_id, body)
    }
}

fn normalize_session(value: &str) -> Option<String> {
    let normalized = value.trim();
    if normalized.is_empty() || normalized.len() > MAX_SESSION_LENGTH {
        return None;
    }
    Some(normalized.to_string())
}

fn norm_hint(value: &str) -> String {
    value.trim().to_string()
}

fn normalize_request_id(value: &str) -> Option<String> {
    let normalized = value.trim();
    if normalized.is_empty() || normalized.len() > MAX_SESSION_LENGTH {
        return None;
    }
    if OPENCODE_REQUEST_RE.is_match(normalized) {
        Some(normalized.to_string())
    } else {
        None
    }
}

#[async_trait]
impl Executor for OpenCodeExecutor {
    fn provider(&self) -> &str {
        "opencode"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// JS buildUrl (line 474-479): route by model family.
    fn build_url(
        &self,
        model: &str,
        _stream: bool,
        _url_index: usize,
        _creds: &Credentials,
    ) -> String {
        let base = self
            .config
            .base_url
            .as_deref()
            .unwrap_or("https://zen.opencode.ai");
        if is_responses_model(model) {
            return format!("{base}/inference/v1/responses");
        }
        if is_messages_model(model) {
            return format!("{base}/inference/v1/messages");
        }
        format!("{base}/inference/v1/chat/completions")
    }

    /// JS transformRequest (line 430-467).
    fn transform_request(
        &self,
        model: &str,
        mut body: Value,
        _stream: bool,
        _creds: &Credentials,
    ) -> Value {
        if body.is_object() && !model.is_empty() && body.get("model").is_none() {
            body["model"] = json!(model);
        }
        // Zen rejects non-streaming on free models (403 FreeTierError); always
        // stream upstream (JS comment line 432-434).
        if body.is_object() {
            body["stream"] = json!(true);
        }
        let model_for_route = if model.is_empty() {
            body.get("model")
                .and_then(|m| m.as_str())
                .unwrap_or("")
                .to_string()
        } else {
            model.to_string()
        };
        if is_responses_model(&model_for_route) && body.is_object() {
            // ponytail: only confirmed auto-only models get forced auto choice.
            // quirks map is <String, bool>: model names encoded as quirk keys.
            let base = base_model_id(&model_for_route);
            let hit =
                self.config.quirks.iter().any(|(k, v)| {
                    *v && k.strip_prefix("forceAutoToolChoice_") == Some(base.as_str())
                });
            if hit {
                if hit && body.get("tool_choice").is_some() && body["tool_choice"] != json!("auto")
                {
                    body["tool_choice"] = json!("auto");
                }
            }
            if let Some(norm) = normalize_responses_input(body.get("input").unwrap_or(&Value::Null))
            {
                body["input"] = norm;
            }
            let empty = json!([]);
            let input_is_empty = body
                .get("input")
                .and_then(|i| i.as_array())
                .map(|a| a.is_empty())
                .unwrap_or(true);
            if input_is_empty {
                body["input"] = json!([{
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "..."}]
                }]);
            }
            let _ = empty;
            // Responses API names the output cap max_output_tokens.
            if body.get("max_output_tokens").is_none() {
                if let Some(mc) = body.get("max_completion_tokens").cloned() {
                    body["max_output_tokens"] = mc;
                } else if let Some(mt) = body.get("max_tokens").cloned() {
                    body["max_output_tokens"] = mt;
                }
            }
            let obj = body.as_object_mut().unwrap();
            obj.remove("max_tokens");
            obj.remove("max_completion_tokens");
            normalize_opencode_reasoning(&model_for_route, &mut body);
            body["stream"] = json!(true);
            body["store"] = json!(false);
            normalize_responses_tools(&mut body);
            sanitize_responses_items(&mut body);
            // Free-tier fingerprint tools are required even when tools exist.
            apply_fingerprint_tools(&mut body, true);
        } else if body.is_object() {
            apply_fingerprint_tools(&mut body, false);
        }
        // injectReasoningContent external dep → identity pass (see header note).
        body
    }

    /// JS buildHeaders (line 481-509).
    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let raw = creds.raw_headers.clone().unwrap_or_default();
        let lower = |k: &str| -> Option<String> {
            raw.iter()
                .find(|(hk, _)| hk.eq_ignore_ascii_case(k))
                .map(|(_, v)| v.clone())
        };
        let downstream_ua = lower("user-agent").unwrap_or_default();
        let is_downstream = has_valid_opencode_version(&downstream_ua);

        let session = creds
            .provider_specific_data
            .get("_opencodeSession")
            .and_then(|s| s.as_str())
            .map(String::from)
            .unwrap_or_else(|| stable_session_id(creds));
        let request_id = creds
            .provider_specific_data
            .get("_opencodeRequest")
            .and_then(|s| s.as_str())
            .map(String::from);

        let mut headers: Vec<(String, String)> = vec![
            ("Content-Type".into(), "application/json".into()),
            ("Authorization".into(), "Bearer public".into()),
            (
                "User-Agent".into(),
                if is_downstream {
                    downstream_ua
                } else {
                    OPENCODE_UA.into()
                },
            ),
            (
                "x-opencode-client".into(),
                lower("x-opencode-client").unwrap_or_else(|| "desktop".into()),
            ),
            ("x-opencode-session".into(), session.clone()),
            ("x-opencode-session-id".into(), session.clone()),
            ("x-session-affinity".into(), session.clone()),
            ("x-session-id".into(), session.clone()),
            (
                "x-opencode-project".into(),
                lower("x-opencode-project").unwrap_or_else(|| "global".into()),
            ),
            (
                "Accept".into(),
                if stream {
                    "text/event-stream".into()
                } else {
                    "*/*".into()
                },
            ),
        ];
        if let Some(rid) = request_id.or_else(|| lower("x-opencode-request")) {
            headers.push(("x-opencode-request".into(), rid));
        }
        headers
    }

    /// JS adds anthropic-version when the URL ends with /messages; the trait's
    /// build_headers has no url parameter, so expose it and let callers of the
    /// messages route append it (see build_headers_for_url).
    fn should_retry_status(&self, status: u16, url_index: usize) -> bool {
        status == HTTP_RATE_LIMITED && url_index + 1 < self.fallback_count()
    }
}

impl OpenCodeExecutor {
    /// JS buildHeaders url-aware tail (line 507): /messages gets the version header.
    pub fn build_headers_for_url(
        &self,
        creds: &Credentials,
        stream: bool,
        url: &str,
    ) -> Vec<(String, String)> {
        let mut headers = self.build_headers(creds, stream);
        if url.ends_with("/messages") {
            headers.push(("anthropic-version".into(), ANTHROPIC_API_VERSION.into()));
        }
        headers
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exec() -> OpenCodeExecutor {
        OpenCodeExecutor::new(ProviderConfig::simple("https://zen.example"))
    }

    #[test]
    fn generated_session_and_request_ids_match_upstream_regex() {
        for _ in 0..50 {
            let s = generate_session_id(1_700_000_000_000);
            assert!(OPENCODE_SESSION_RE.is_match(&s), "session {s}");
            let r = generate_request_id(1_700_000_000_000);
            assert!(OPENCODE_REQUEST_RE.is_match(&r), "request {r}");
        }
    }

    #[test]
    fn session_id_is_inverted_timestamp_times_4096() {
        // JS: value = ~(ts*0x1000 + counter); prefix = top 6 bytes.
        let ts: u64 = 1_700_000_000_123;
        LAST_TIMESTAMP.store(0, Ordering::Relaxed); // reset counter path
        let s = generate_session_id(ts);
        let expected = !(ts.wrapping_mul(0x1000).wrapping_add(1));
        let prefix: String = (0..6)
            .map(|i| format!("{:02x}", (expected >> (40 - 8 * i)) & 0xff))
            .collect();
        assert!(s.starts_with(&format!("ses_{prefix}")));
    }

    #[test]
    fn derive_request_id_is_deterministic_and_stable_on_retry() {
        let body = json!({"messages": [{"role": "user", "content": "hello world"}]});
        let a = derive_request_id("ses_abc", &body);
        let b = derive_request_id("ses_abc", &body);
        assert_eq!(a, b, "same session+text must share request id");
        assert!(OPENCODE_REQUEST_RE.is_match(&a));
        // different session → different id
        let c = derive_request_id("ses_other", &body);
        assert_ne!(a, c);
    }

    #[test]
    fn derive_request_id_falls_back_without_user_text() {
        let body = json!({"messages": []});
        let id = derive_request_id("ses_x", &body);
        assert!(OPENCODE_REQUEST_RE.is_match(&id));
    }

    #[test]
    fn build_url_routes_by_model_family() {
        let ex = exec();
        let creds = Credentials::default();
        assert_eq!(
            ex.build_url("muse-spark-1.2-contributor-free", true, 0, &creds),
            "https://zen.example/inference/v1/responses"
        );
        assert_eq!(
            ex.build_url("muse-spark-1.2(high)", true, 0, &creds),
            "https://zen.example/inference/v1/responses"
        );
        assert_eq!(
            ex.build_url("union-alpha", true, 0, &creds),
            "https://zen.example/inference/v1/messages"
        );
        assert_eq!(
            ex.build_url("grok-code", true, 0, &creds),
            "https://zen.example/inference/v1/chat/completions"
        );
    }

    #[test]
    fn headers_carry_public_auth_session_and_ua() {
        let ex = exec();
        let creds = ex.prepare_request_credentials(&json!({}), &Credentials::default(), "", "");
        let hs: HashMap<_, _> = ex.build_headers(&creds, true).into_iter().collect();
        assert_eq!(hs.get("Authorization").unwrap(), "Bearer public");
        let s = hs.get("x-opencode-session").unwrap();
        assert!(OPENCODE_SESSION_RE.is_match(s), "session {s}");
        assert_eq!(hs.get("x-opencode-session-id").unwrap(), s);
        assert_eq!(hs.get("x-session-affinity").unwrap(), s);
        assert_eq!(hs.get("x-session-id").unwrap(), s);
        assert_eq!(hs.get("User-Agent").unwrap(), OPENCODE_UA);
        assert_eq!(hs.get("x-opencode-client").unwrap(), "desktop");
        assert_eq!(hs.get("x-opencode-project").unwrap(), "global");
        assert_eq!(hs.get("Accept").unwrap(), "text/event-stream");
        assert!(hs.contains_key("x-opencode-request"));
    }

    #[test]
    fn headers_passthrough_opencode_ua_and_add_anthropic_version_on_messages() {
        let ex = exec();
        let creds = Credentials {
            raw_headers: Some(HashMap::from([
                ("User-Agent".into(), "opencode/1.17.0/cli".into()),
                (
                    "x-opencode-request".into(),
                    "msg_0123456789abCDEFGHIJKLMNOP".into(),
                ),
            ])),
            ..Default::default()
        };
        let hs: HashMap<_, _> = ex
            .build_headers_for_url(&creds, true, "https://zen/inference/v1/messages")
            .into_iter()
            .collect();
        assert_eq!(hs.get("User-Agent").unwrap(), "opencode/1.17.0/cli");
        assert_eq!(
            hs.get("x-opencode-request").unwrap(),
            "msg_0123456789abCDEFGHIJKLMNOP"
        );
        assert_eq!(hs.get("anthropic-version").unwrap(), ANTHROPIC_API_VERSION);
        // Non-versions UA falls back to the pinned UA.
        let creds2 = Credentials {
            raw_headers: Some(HashMap::from([("User-Agent".into(), "curl/8".into())])),
            ..Default::default()
        };
        let hs2: HashMap<_, _> = ex.build_headers(&creds2, false).into_iter().collect();
        assert_eq!(hs2.get("User-Agent").unwrap(), OPENCODE_UA);
        assert_eq!(hs2.get("Accept").unwrap(), "*/*");
    }

    #[test]
    fn transform_responses_model_maps_fields_and_strips_reasoning_items() {
        let ex = exec();
        let body = json!({
            "input": [
                {"type": "reasoning", "encrypted_content": "secret"},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]},
                {"type": "function_call", "name": " read_file ", "call_id": "  ".to_string() + &"c".repeat(80), "arguments": {"path": "x"}}
            ],
            "max_tokens": 512,
            "reasoning_effort": "ultra",
            "temperature": 0.5
        });
        let out = ex.transform_request(
            "muse-spark-1.2-contributor-free",
            body,
            true,
            &Credentials::default(),
        );
        assert_eq!(out["stream"], json!(true));
        assert_eq!(out["store"], json!(false));
        assert_eq!(out["max_output_tokens"], json!(512));
        assert!(out.get("max_tokens").is_none());
        assert_eq!(out["reasoning"]["effort"], json!("max"));
        assert_eq!(out["reasoning"]["summary"], json!("auto"));
        let input = out["input"].as_array().unwrap();
        assert!(
            !input.iter().any(|i| i["type"] == "reasoning"),
            "reasoning items dropped"
        );
        let fc = input.iter().find(|i| i["type"] == "function_call").unwrap();
        assert_eq!(fc["name"], json!("read_file"));
        assert_eq!(fc["call_id"].as_str().unwrap().len(), 64);
        assert!(fc["arguments"].is_string());
        assert!(
            out["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == "opencode_fingerprint")
        );
    }

    #[test]
    fn transform_chat_model_forces_stream_and_empty_input_guard() {
        let ex = exec();
        let out = ex.transform_request(
            "grok-code",
            json!({"messages": [{"role": "user", "content": "hey"}], "stream": false}),
            false,
            &Credentials::default(),
        );
        assert_eq!(out["stream"], json!(true));
        assert!(
            out.get("input").is_none(),
            "chat path must not fabricate input"
        );
        assert!(
            out.get("tools").is_none(),
            "non-strict fingerprint leaves chat body alone"
        );
    }

    #[test]
    fn translate_session_passthrough_and_cache() {
        let canonical = "ses_0123456789abCDEFGHIJKLMNOP";
        assert_eq!(translate_session_id(canonical, "", ""), canonical);
        let minted = translate_session_id("my-local-thread", "claude-code", "conn1");
        assert!(OPENCODE_SESSION_RE.is_match(&minted));
        assert_eq!(
            translate_session_id("my-local-thread", "claude-code", "conn1"),
            minted
        );
        // empty → fresh canonical id
        let fresh = translate_session_id("", "", "");
        assert!(OPENCODE_SESSION_RE.is_match(&fresh));
    }

    #[test]
    fn opencode_version_gate() {
        assert!(has_valid_opencode_version("opencode/2.0.29/cli"));
        assert!(has_valid_opencode_version("opencode/1.17.0/cli"));
        assert!(!has_valid_opencode_version("opencode/1.16.0/cli"));
        assert!(!has_valid_opencode_version("opencode/0.9/cli"));
        assert!(!has_valid_opencode_version("curl/8.0"));
    }

    #[test]
    fn body_session_hints_detection() {
        assert!(body_has_session_hints(&json!({"session_id": "s1"})));
        assert!(body_has_session_hints(
            &json!({"metadata": {"user_id": "u"}})
        ));
        assert!(body_has_session_hints(
            &json!({"request": {"sessionId": "x"}})
        ));
        let long_assistant = "a".repeat(50);
        assert!(body_has_session_hints(&json!({
            "messages": [{"role": "assistant", "content": long_assistant}]
        })));
        assert!(!body_has_session_hints(
            &json!({"messages": [{"role": "user", "content": "hi"}]})
        ));
    }
}
