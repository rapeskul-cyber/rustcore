// Rust port of open-sse/executors/grok-cli.js — GrokCliExecutor (552 JS lines).
// Ported: user-turn counting + monotonic turn idx (JS lines 67-112), effort
// normalization (124-129), session resolution hints (133-149), input item
// normalization incl. custom_tool_call bridging (157-221), stored id stripping
// (223-237), tool normalization (243-326), headers (362-398), parseError 402
// (400-417), transformRequest (419-526) incl. allowlist (35-52).
//
// Not ported: getConsistentMachineId agent-id fallback (528-546 → random UUID),
// getModelUpstreamId registry (no registry in this crate → identity),
// supportsGrokCliReasoningEffort registry → conservative quirk flag.
use super::base::*;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const GROK_CLI_CLIENT_IDENTIFIER: &str = "xai-grok-cli";
pub const GROK_CLI_VERSION: &str = "0.155.0";
pub const GROK_CLI_TURN_STORE_MAX: usize = 5000;

pub static SERVER_ID_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(rs|fc|resp|msg)_").unwrap());
pub static GROK_CLI_NATIVE_ITEM_ID: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"^(?:rs|msg|fc)_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
        .unwrap()
});
pub static CITE_INDEX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(\d+)/cite_index$").unwrap());

pub static HOSTED_TOOL_TYPES: Lazy<HashSet<&str>> = Lazy::new(|| {
    HashSet::from([
        "web_search",
        "x_search",
        "web_search_preview",
        "file_search",
        "image_generation",
        "code_interpreter",
        "mcp",
        "local_shell",
    ])
});

/// JS RESPONSES_API_ALLOWLIST (line 35-52).
pub static RESPONSES_API_ALLOWLIST: Lazy<HashSet<&str>> = Lazy::new(|| {
    HashSet::from([
        "model",
        "input",
        "instructions",
        "tools",
        "tool_choice",
        "stream",
        "store",
        "reasoning",
        "include",
        "temperature",
        "top_p",
        "max_output_tokens",
        "parallel_tool_calls",
        "text",
        "metadata",
        "prompt_cache_key",
    ])
});

pub const EFFORT_LEVELS: &[&str] = &["low", "medium", "high", "xhigh"];

pub const GROK_CLI_FREEFORM_TOOL_PARAMETERS: &str =
    r#"{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}"#;

// ---------------------------------------------------------------------------
// Turn index tracking (JS lines 63-112)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct TurnEntry {
    turn: u64,
    last_used: u64,
}

pub struct TurnStore {
    sessions: Mutex<HashMap<String, TurnEntry>>,
    requests: Mutex<HashMap<u64, u64>>, // requestKey (body hash) → turn
}

impl Default for TurnStore {
    fn default() -> Self {
        Self {
            sessions: Mutex::new(HashMap::new()),
            requests: Mutex::new(HashMap::new()),
        }
    }
}

fn now_ms_u64() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub static TURN_STORE: Lazy<TurnStore> = Lazy::new(|| TurnStore {
    sessions: Mutex::new(HashMap::new()),
    requests: Mutex::new(HashMap::new()),
});

pub const SESSION_TTL_MS: u64 = 24 * 60 * 60 * 1000;

/// JS countGrokCliUserTurns (line 72-82).
pub fn count_grok_cli_user_turns(input: &Value) -> u64 {
    let Some(arr) = input.as_array() else {
        return 1;
    };
    let mut n = 0u64;
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let role = obj.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let t = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if role == "user" && (t.is_empty() || t == "message") {
            n += 1;
        }
    }
    n.max(1)
}

fn hash_request_key(body: &Value) -> u64 {
    // Stable hash of the serialized body; Rust std hasher is deterministic
    // within a process, which is the JS WeakMap lifetime guarantee.
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    body.to_string().hash(&mut h);
    h.finish()
}

/// JS resolveGrokCliTurnIdx (line 89-112): payload count, monotonic per
/// session, request-key reuse for retries.
pub fn resolve_grok_cli_turn_idx(
    session_id: &str,
    input: &Value,
    request_key: Option<&Value>,
) -> u64 {
    let from_input = count_grok_cli_user_turns(input);
    if session_id.is_empty() {
        return from_input;
    }
    if let Some(rk) = request_key {
        let key = hash_request_key(rk);
        if let Some(t) = TURN_STORE.requests.lock().unwrap().get(&key) {
            return *t;
        }
        let turn = store_session_turn(session_id, from_input);
        TURN_STORE.requests.lock().unwrap().insert(key, turn);
        return turn;
    }
    store_session_turn(session_id, from_input)
}

fn store_session_turn(session_id: &str, from_input: u64) -> u64 {
    let mut sessions = TURN_STORE.sessions.lock().unwrap();
    let now = now_ms_u64();
    let prev = sessions
        .get(session_id)
        .filter(|e| now - e.last_used <= SESSION_TTL_MS)
        .map(|e| e.turn)
        .unwrap_or(0);
    let turn = if prev > 0 {
        from_input.max(prev + 1)
    } else {
        from_input
    };
    while sessions.len() >= GROK_CLI_TURN_STORE_MAX {
        if let Some(oldest) = sessions
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| k.clone())
        {
            sessions.remove(&oldest);
        } else {
            break;
        }
    }
    sessions.insert(
        session_id.to_string(),
        TurnEntry {
            turn,
            last_used: now,
        },
    );
    turn
}

/// JS _resetGrokCliTurnStore (line 115-118).
pub fn reset_grok_cli_turn_store() {
    TURN_STORE.sessions.lock().unwrap().clear();
    TURN_STORE.requests.lock().unwrap().clear();
}

/// JS normalizeGrokCliEffort (line 124-129).
pub fn normalize_grok_cli_effort(value: &str) -> String {
    let effort = value.trim().to_lowercase();
    if effort == "max" {
        return "xhigh".to_string();
    }
    if EFFORT_LEVELS.contains(&effort.as_str()) {
        return effort;
    }
    "high".to_string()
}

/// JS resolveEffortFromModel (line 328-334).
pub fn resolve_effort_from_model(model_id: &str) -> Option<String> {
    for level in EFFORT_LEVELS {
        if model_id.ends_with(&format!("-{level}")) {
            return Some((*level).to_string());
        }
    }
    None
}

fn is_native_grok_cli_item_id(id: &Value) -> bool {
    id.as_str()
        .map(|s| GROK_CLI_NATIVE_ITEM_ID.is_match(s))
        .unwrap_or(false)
}

fn stringify_grok_cli_tool_output(output: &Value) -> String {
    match output {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// JS normalizeGrokCliInputItem (line 161-207).
pub fn normalize_grok_cli_input_item(item: Value) -> Option<Value> {
    let Value::Object(obj) = item else {
        return Some(item);
    };
    let mut clean = obj.clone();
    clean.remove("internal_chat_message_metadata_passthrough");
    let t = obj
        .get("type")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();

    if t == "reasoning" {
        if !is_native_grok_cli_item_id(obj.get("id").unwrap_or(&Value::Null))
            || !obj
                .get("encrypted_content")
                .map(|c| c.is_string())
                .unwrap_or(false)
        {
            return None;
        }
        return Some(Value::Object(clean));
    }
    if t == "custom_tool_call" {
        let call_id = obj
            .get("call_id")
            .or_else(|| obj.get("id"))
            .cloned()
            .unwrap_or(Value::Null);
        if call_id.is_null() {
            return None;
        }
        let name = obj
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if name.is_empty() {
            return None;
        }
        let input = obj
            .get("input")
            .unwrap_or(obj.get("arguments").unwrap_or(&Value::Null));
        let mut out = Map::new();
        out.insert("type".into(), Value::String("function_call".into()));
        out.insert("call_id".into(), call_id);
        out.insert("name".into(), Value::String(name));
        out.insert(
            "arguments".into(),
            Value::String(
                serde_json::json!({"input": stringify_grok_cli_tool_output(input)}).to_string(),
            ),
        );
        return Some(Value::Object(out));
    }
    if t == "custom_tool_call_output" || t == "function_call_output" {
        let call_id = obj
            .get("call_id")
            .or_else(|| obj.get("id"))
            .cloned()
            .unwrap_or(Value::Null);
        if call_id.is_null() {
            return None;
        }
        let mut out = Map::new();
        out.insert("type".into(), Value::String("function_call_output".into()));
        out.insert("call_id".into(), call_id);
        out.insert(
            "output".into(),
            Value::String(stringify_grok_cli_tool_output(
                obj.get("output").unwrap_or(&Value::Null),
            )),
        );
        return Some(Value::Object(out));
    }
    if t == "function_call" {
        let call_id = obj
            .get("call_id")
            .or_else(|| obj.get("id"))
            .cloned()
            .unwrap_or(Value::Null);
        if call_id.is_null() {
            return None;
        }
        let name = obj
            .get("name")
            .and_then(|n| n.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if name.is_empty() {
            return None;
        }
        let mut out = Map::new();
        if is_native_grok_cli_item_id(obj.get("id").unwrap_or(&Value::Null)) {
            out.insert("id".into(), obj.get("id").cloned().unwrap_or(Value::Null));
        }
        out.insert("type".into(), Value::String("function_call".into()));
        out.insert("call_id".into(), call_id);
        out.insert("name".into(), Value::String(name));
        let args = match obj.get("arguments") {
            Some(Value::String(s)) => Value::String(s.clone()),
            Some(Value::Null) | None => Value::String("{}".to_string()),
            Some(other) => Value::String(other.to_string()),
        };
        out.insert("arguments".into(), args);
        if let Some(status) = obj.get("status").filter(|s| s.is_string()) {
            out.insert("status".into(), status.clone());
        }
        return Some(Value::Object(out));
    }
    Some(Value::Object(clean))
}

/// JS normalizeGrokCliInput (line 209-221): normalize items, then drop
/// function_call_output entries whose call_id has no matching function_call.
pub fn normalize_grok_cli_input(body: &mut Value) {
    if body.get("input").and_then(|i| i.as_array()).is_none() {
        return;
    }
    let input = body.get_mut("input").unwrap().take();
    let normalized: Vec<Value> = input
        .as_array()
        .unwrap()
        .iter()
        .cloned()
        .filter_map(normalize_grok_cli_input_item)
        .collect();
    let call_ids: HashSet<String> = normalized
        .iter()
        .filter(|i| i.get("type").and_then(|t| t.as_str()) == Some("function_call"))
        .filter_map(|i| i.get("call_id").and_then(|c| c.as_str()).map(String::from))
        .collect();
    let final_items: Vec<Value> = normalized
        .into_iter()
        .filter(|i| {
            i.get("type").and_then(|t| t.as_str()) != Some("function_call_output")
                || i.get("call_id")
                    .and_then(|c| c.as_str())
                    .map(|c| call_ids.contains(c))
                    .unwrap_or(false)
        })
        .collect();
    body["input"] = Value::Array(final_items);
}

/// JS stripStoredItemReferences (line 223-237).
pub fn strip_stored_item_references(body: &mut Value) {
    let Some(items) = body.get_mut("input").and_then(|i| i.as_array_mut()) else {
        return;
    };
    let mut kept: Vec<Value> = Vec::new();
    for item in items.drain(..) {
        match &item {
            Value::String(s) => {
                if SERVER_ID_RE.is_match(s) {
                    continue;
                }
                kept.push(item);
            }
            Value::Object(obj) => {
                if obj.get("type").and_then(|t| t.as_str()) == Some("item_reference") {
                    continue;
                }
                let mut obj = obj.clone();
                let native = is_native_grok_cli_item_id(obj.get("id").unwrap_or(&Value::Null));
                if let Some(id) = obj.get("id").and_then(|i| i.as_str()).map(String::from) {
                    if SERVER_ID_RE.is_match(&id) && !native {
                        obj.remove("id");
                    }
                }
                kept.push(Value::Object(obj));
            }
            other => kept.push(other.clone()),
        }
    }
    body["input"] = Value::Array(kept);
}

/// JS normalizeGrokCliTools (line 243-326).
pub fn normalize_grok_cli_tools(body: &mut Value) {
    let empty_tools = body
        .get("tools")
        .and_then(|t| t.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(true);
    if empty_tools {
        body.as_object_mut().unwrap().remove("tools");
        body.as_object_mut().unwrap().remove("tool_choice");
        return;
    }
    let mut valid_names: Vec<String> = Vec::new();
    let mut hosted_types: HashSet<String> = HashSet::new();
    let tools = body.get_mut("tools").unwrap().take();
    let mut kept: Vec<Value> = Vec::new();
    for tool in tools.as_array().unwrap().clone() {
        let obj = match tool {
            Value::Object(o) => o,
            _ => continue,
        };
        let t = obj
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();

        if t != "function" {
            if HOSTED_TOOL_TYPES.contains(t.as_str()) {
                hosted_types.insert(t.clone());
                kept.push(Value::Object(obj));
                continue;
            }
            // Nested function shape without type → fall through; bare name →
            // treat as function; otherwise drop.
            if !t.is_empty() && obj.get("function").is_none() && obj.get("name").is_none() {
                continue;
            }
        }

        let is_function = t == "function"
            || t.is_empty()
            || obj.get("function").is_some()
            || obj.get("name").is_some();
        if !is_function || HOSTED_TOOL_TYPES.contains(t.as_str()) {
            if HOSTED_TOOL_TYPES.contains(t.as_str()) {
                hosted_types.insert(t.clone());
                kept.push(Value::Object(obj));
            }
            continue;
        }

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
        let freeform = serde_json::from_str::<Value>(GROK_CLI_FREEFORM_TOOL_PARAMETERS).unwrap();
        let default_params = serde_json::json!({"type": "object", "properties": {}});
        let parameters = if t == "custom" {
            freeform
        } else {
            obj.get("parameters")
                .filter(|p| p.is_object())
                .cloned()
                .or_else(|| {
                    fn_obj
                        .and_then(|f| f.get("parameters"))
                        .filter(|p| p.is_object())
                        .cloned()
                })
                .unwrap_or(default_params)
        };
        let mut new_tool = Map::new();
        new_tool.insert("type".into(), Value::String("function".into()));
        new_tool.insert(
            "name".into(),
            Value::String(name.chars().take(128).collect()),
        );
        if let Some(d) = description {
            new_tool.insert("description".into(), Value::String(d.into()));
        }
        new_tool.insert("parameters".into(), parameters);
        valid_names.push(new_tool["name"].as_str().unwrap().to_string());
        kept.push(Value::Object(new_tool));
    }

    if kept.is_empty() {
        let obj = body.as_object_mut().unwrap();
        obj.insert("tools".into(), Value::Array(Vec::new()));
        obj.remove("tools");
        obj.remove("tool_choice");
        return;
    }
    body["tools"] = Value::Array(kept);

    // tool_choice validation (line 315-325).
    let choice = body.get("tool_choice").cloned();
    if let Some(choice) = choice {
        if choice.is_object() {
            let ct = choice
                .get("type")
                .and_then(|t| t.as_str())
                .unwrap_or("")
                .to_string();
            if ct == "function" || ct == "custom" {
                let raw_name = choice
                    .get("name")
                    .cloned()
                    .or_else(|| choice.pointer("/function/name").cloned());
                let name = raw_name
                    .and_then(|n| n.as_str().map(String::from))
                    .map(|n| n.trim().chars().take(128).collect::<String>());
                match name {
                    Some(n) if !n.is_empty() && valid_names.contains(&n) => {
                        body["tool_choice"] = serde_json::json!({"type": "function", "name": n});
                    }
                    _ => {
                        body.as_object_mut().unwrap().remove("tool_choice");
                    }
                }
            } else if !hosted_types.contains(&ct) {
                body.as_object_mut().unwrap().remove("tool_choice");
            }
        }
    }
}

/// JS resolveGrokCliSessionId (line 133-149): explicit body hints, then
/// connection/workspace. resolveSessionId internals are an external dep.
pub fn resolve_grok_cli_session_id(creds: &Credentials, body: &Value) -> String {
    for k in ["prompt_cache_key", "session_id", "conversation_id"] {
        if let Some(s) = body.get(k).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return s.trim().to_string();
            }
        }
    }
    if let Some(uid) = body.pointer("/metadata/user_id").and_then(|v| v.as_str()) {
        if !uid.trim().is_empty() {
            return uid.trim().to_string();
        }
    }
    if let Some(raw) = &creds.raw_headers {
        if let Some(s) = raw
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("x-grok-session-id"))
        {
            return s.1.clone();
        }
    }
    creds
        .provider_specific_data
        .get("connectionId")
        .and_then(|v| v.as_str())
        .or_else(|| {
            creds
                .provider_specific_data
                .get("id")
                .and_then(|v| v.as_str())
        })
        .or_else(|| {
            creds
                .provider_specific_data
                .get("workspaceId")
                .and_then(|v| v.as_str())
        })
        .unwrap_or("default")
        .to_string()
}

pub struct GrokCliExecutor {
    config: ProviderConfig,
    /// Turn index override for headers (JS this._currentTurnIdx).
    pub current_turn_idx: std::sync::Mutex<Option<u64>>,
}

impl GrokCliExecutor {
    pub fn new(config: ProviderConfig) -> Self {
        Self {
            config,
            current_turn_idx: std::sync::Mutex::new(None),
        }
    }
}

fn uuid_v4() -> String {
    let n = now_ms_u64() ^ (std::process::id() as u64) << 20;
    let hex = |v: u64, len: usize| format!("{v:016x}").chars().take(len).collect::<String>();
    format!(
        "{}-{}-4{}-a{}-{}",
        hex(n, 8),
        hex(n.rotate_left(16), 4),
        hex(n.rotate_left(32), 3),
        hex(n.rotate_left(48), 3),
        hex(n.rotate_left(1), 12)
    )
}

#[async_trait]
impl Executor for GrokCliExecutor {
    fn provider(&self) -> &str {
        "grok-cli"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// JS buildUrl (line 349-351): fixed baseUrl.
    fn build_url(
        &self,
        _model: &str,
        _stream: bool,
        _url_index: usize,
        _creds: &Credentials,
    ) -> String {
        self.config
            .base_url
            .clone()
            .unwrap_or_else(|| "https://cli-chat-proxy.grok.com/v1/responses".into())
    }

    /// JS buildHeaders (line 362-398).
    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let mut headers: HashMap<String, String> = HashMap::new();
        headers.insert("Content-Type".into(), "application/json".into());
        for (k, v) in &self.config.headers {
            headers.entry(k.clone()).or_insert_with(|| v.clone());
        }
        // Static registry fingerprint headers, never overriding set values.
        if let Some(raw) = &creds.raw_headers {
            for (k, v) in raw {
                if !k.eq_ignore_ascii_case("authorization") {
                    headers.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
        }
        if !creds.api_key.as_deref().unwrap_or("").is_empty() {
            headers.insert(
                "Authorization".into(),
                format!("Bearer {}", creds.api_key.as_deref().unwrap_or("")),
            );
        } else if let Some(t) = &creds.access_token {
            headers.insert("Authorization".into(), format!("Bearer {t}"));
        }
        if stream {
            headers.insert("Accept".into(), "text/event-stream".into());
        }
        headers
            .entry("x-grok-client-identifier".into())
            .or_insert_with(|| GROK_CLI_CLIENT_IDENTIFIER.into());
        headers
            .entry("x-grok-client-version".into())
            .or_insert_with(|| GROK_CLI_VERSION.into());

        let session_id = creds
            .provider_specific_data
            .get("_grokSessionId")
            .and_then(|s| s.as_str())
            .map(String::from)
            .unwrap_or_else(|| uuid_v4());
        let req_id = creds
            .provider_specific_data
            .get("_grokReqId")
            .and_then(|s| s.as_str())
            .map(String::from)
            .unwrap_or_else(uuid_v4);
        let turn_idx = self.current_turn_idx.lock().unwrap().unwrap_or(1).max(1);
        headers.insert("x-grok-session-id".into(), session_id.clone());
        headers.insert("x-grok-conv-id".into(), session_id);
        headers.insert("x-grok-req-id".into(), req_id);
        headers.insert("x-grok-turn-idx".into(), turn_idx.to_string());

        if let Some(agent) = creds
            .provider_specific_data
            .get("_grokAgentId")
            .and_then(|a| a.as_str())
        {
            headers.insert("x-grok-agent-id".into(), agent.to_string());
        }
        if let Some(m) = creds
            .provider_specific_data
            .get("_grokModelOverride")
            .and_then(|m| m.as_str())
        {
            headers.insert("x-grok-model-override".into(), m.to_string());
        }

        let psd = &creds.provider_specific_data;
        if let Some(email) = psd.get("email").and_then(|e| e.as_str()) {
            headers.insert("x-email".into(), email.to_string());
        }
        let user_id = psd
            .get("userId")
            .and_then(|u| u.as_str())
            .or_else(|| psd.get("providerUserId").and_then(|u| u.as_str()));
        if let Some(u) = user_id {
            headers.insert("x-userid".into(), u.to_string());
        }
        headers.into_iter().collect()
    }

    /// JS parseError (line 400-417): 402 personal-team-blocked spending limit.
    fn parse_error(&self, status: u16, body_text: &str) -> ParsedError {
        if status == 402 && !body_text.is_empty() {
            if let Ok(json) = serde_json::from_str::<Value>(body_text) {
                let code = json
                    .get("code")
                    .and_then(|c| c.as_str())
                    .unwrap_or("")
                    .to_string();
                let msg = json
                    .get("error")
                    .and_then(|e| e.as_str())
                    .or_else(|| json.get("message").and_then(|m| m.as_str()))
                    .unwrap_or(body_text);
                return ParsedError {
                    status,
                    message: if code.is_empty() {
                        msg.to_string()
                    } else {
                        format!("{msg}|code={code}")
                    },
                };
            }
        }
        // Base trait fallback inlined (self-call would re-dispatch here).
        ParsedError {
            status,
            message: if body_text.is_empty() {
                format!("HTTP {status}")
            } else {
                body_text.to_string()
            },
        }
    }

    /// JS transformRequest (line 419-526).
    fn transform_request(
        &self,
        model: &str,
        mut body: Value,
        _stream: bool,
        creds: &Credentials,
    ) -> Value {
        let session_id = resolve_grok_cli_session_id(creds, &body);

        // normalizeResponsesInput: string → message array.
        match body.get("input") {
            Some(Value::String(s)) => {
                body["input"] = serde_json::json!([{
                    "type": "message",
                    "role": "user",
                    "content": s
                }]);
            }
            _ => {}
        }

        // Empty input guard + messages[] soft fallback (line 435-447).
        let input_missing = body
            .get("input")
            .and_then(|i| i.as_array())
            .map(|a| a.is_empty())
            .unwrap_or(true);
        if input_missing {
            if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
                if !msgs.is_empty() {
                    let mapped: Vec<Value> = msgs
                        .iter()
                        .map(|m| {
                            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("user");
                            let content = match m.get("content") {
                                Some(Value::String(s)) => Value::String(s.clone()),
                                Some(Value::Null) | None => Value::String(String::new()),
                                Some(other) => Value::String(other.to_string()),
                            };
                            serde_json::json!({
                                "type": "message",
                                "role": role,
                                "content": content
                            })
                        })
                        .collect();
                    body["input"] = Value::Array(mapped);
                    body.as_object_mut().unwrap().remove("messages");
                }
            }
        }
        let still_empty = body
            .get("input")
            .and_then(|i| i.as_array())
            .map(|a| a.is_empty())
            .unwrap_or(true);
        if still_empty {
            body["input"] = serde_json::json!([{
                "type": "message",
                "role": "user",
                "content": "..."
            }]);
        }

        normalize_grok_cli_input(&mut body);
        strip_stored_item_references(&mut body);
        normalize_grok_cli_tools(&mut body);

        // Turn index after input finalization (line 456).
        let turn =
            resolve_grok_cli_turn_idx(&session_id, body.get("input").unwrap_or(&Value::Null), None);
        *self.current_turn_idx.lock().unwrap() = Some(turn);
        body.as_object_mut()
            .unwrap()
            .insert("_grokSessionId".into(), json!(session_id));
        body.as_object_mut()
            .unwrap()
            .insert("_grokReqId".into(), json!(uuid_v4()));

        body["stream"] = Value::Bool(true);
        body["store"] = Value::Bool(false);

        // Model resolution + effort suffix (line 461-473).
        let raw_model = body
            .get("model")
            .and_then(|m| m.as_str())
            .filter(|m| !m.is_empty())
            .unwrap_or(model)
            .to_string();
        let model_effort = resolve_effort_from_model(&raw_model);
        let resolved = match &model_effort {
            Some(level) => raw_model
                .strip_suffix(&format!("-{level}"))
                .unwrap_or(&raw_model)
                .to_string(),
            None => raw_model.clone(),
        };
        body["model"] = Value::String(resolved.clone());

        // Reasoning effort (line 475-493). Registry not ported: effort kept
        // only when quirk `supportsReasoningEffort` is set for this config.
        let supports_effort = self
            .config
            .quirks
            .get("supportsReasoningEffort")
            .copied()
            .unwrap_or(false);
        let reasoning_missing = body
            .get("reasoning")
            .map(|r| !r.is_object())
            .unwrap_or(true);
        if reasoning_missing {
            let mut r = serde_json::json!({"summary": "concise"});
            if supports_effort {
                let src = body
                    .get("reasoning_effort")
                    .and_then(|e| e.as_str())
                    .map(String::from)
                    .or_else(|| model_effort.clone())
                    .unwrap_or_default();
                r["effort"] = Value::String(normalize_grok_cli_effort(&src));
            }
            body["reasoning"] = r;
        } else {
            let mut r = body.get("reasoning").cloned().unwrap_or(json!({}));
            if supports_effort {
                let src = r
                    .get("effort")
                    .and_then(|e| e.as_str())
                    .map(String::from)
                    .or_else(|| {
                        body.get("reasoning_effort")
                            .and_then(|e| e.as_str())
                            .map(String::from)
                    })
                    .or_else(|| model_effort.clone())
                    .unwrap_or_default();
                r["effort"] = Value::String(normalize_grok_cli_effort(&src));
            } else {
                r.as_object_mut().unwrap().remove("effort");
            }
            if r.get("summary").is_none() {
                r["summary"] = Value::String("concise".into());
            }
            body["reasoning"] = r;
        }
        body.as_object_mut().unwrap().remove("reasoning_effort");

        // include encrypted reasoning (line 496-502).
        let effort_now = body
            .pointer("/reasoning/effort")
            .and_then(|e| e.as_str())
            .unwrap_or("")
            .to_string();
        if effort_now != "none" {
            let mut include = body
                .get("include")
                .and_then(|i| i.as_array())
                .cloned()
                .unwrap_or_default();
            if !include
                .iter()
                .any(|v| v.as_str() == Some("reasoning.encrypted_content"))
            {
                include.push(Value::String("reasoning.encrypted_content".into()));
            }
            body["include"] = Value::Array(include);
        }

        // Leftover drops + allowlist (line 504-523).
        let obj = body.as_object_mut().unwrap();
        for k in [
            "messages",
            "max_tokens",
            "max_completion_tokens",
            "n",
            "seed",
            "logprobs",
            "top_logprobs",
            "frequency_penalty",
            "presence_penalty",
            "logit_bias",
            "user",
            "stream_options",
            "prompt_cache_retention",
            "safety_identifier",
            "previous_response_id",
        ] {
            obj.remove(k);
        }
        let keys: Vec<String> = obj.keys().cloned().collect();
        for k in keys {
            if !RESPONSES_API_ALLOWLIST.contains(k.as_str()) && !k.starts_with("_grok") {
                obj.remove(&k);
            }
        }

        body
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exec() -> GrokCliExecutor {
        GrokCliExecutor::new(ProviderConfig::simple(
            "https://cli-chat-proxy.grok.com/v1/responses",
        ))
    }

    fn creds() -> Credentials {
        Credentials {
            access_token: Some("tok".into()),
            provider_specific_data: [("connectionId".to_string(), json!("conn-1"))]
                .into_iter()
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn count_user_turns_and_monotonic_turn_idx() {
        reset_grok_cli_turn_store();
        let input = json!([
            {"type": "message", "role": "user", "content": "a"},
            {"type": "message", "role": "assistant", "content": "b"},
            {"role": "user", "content": "c"}
        ]);
        assert_eq!(count_grok_cli_user_turns(&input), 2);
        assert_eq!(count_grok_cli_user_turns(&json!([])), 1);
        let ex = exec();
        let _ = ex; // store-level check
        let t1 = resolve_grok_cli_turn_idx("sess", &input, None);
        assert_eq!(t1, 2);
        // New delta request advances; never goes backwards.
        let t2 = resolve_grok_cli_turn_idx("sess", &json!([]), None);
        assert_eq!(t2, 3);
        // Retry with the same request key reuses the turn.
        let rk = json!({"x": 1});
        let t3 = resolve_grok_cli_turn_idx("sess", &json!([]), Some(&rk));
        assert_eq!(t3, 4);
        let t4 = resolve_grok_cli_turn_idx("sess", &json!([]), Some(&rk));
        assert_eq!(t4, 4, "requestKey retries reuse turn index");
    }

    #[test]
    fn transform_maps_messages_fallback_and_forces_stream() {
        reset_grok_cli_turn_store();
        let ex = exec();
        let out = ex.transform_request(
            "grok-4",
            json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100, "temperature": 0.7}),
            false,
            &creds(),
        );
        assert_eq!(out["stream"], json!(true));
        assert_eq!(out["store"], json!(false));
        let input = out["input"].as_array().unwrap();
        assert_eq!(input[0]["role"], json!("user"));
        assert_eq!(input[0]["content"], json!("hi"));
        // Chat leftovers + non-allowlisted fields dropped.
        assert!(out.get("max_tokens").is_none());
        // temperature IS allowlisted for grok-cli (JS RESPONSES_API_ALLOWLIST)
        assert_eq!(out.get("temperature"), Some(&json!(0.7)));
        assert!(out.get("messages").is_none());
        assert_eq!(out["model"], json!("grok-4"));
    }

    #[test]
    fn transform_effort_suffix_and_reasoning() {
        reset_grok_cli_turn_store();
        let ex = GrokCliExecutor::new(ProviderConfig {
            base_url: Some("https://cli-chat-proxy.grok.com/v1/responses".into()),
            quirks: [("supportsReasoningEffort".to_string(), true.into())]
                .into_iter()
                .collect(),
            ..Default::default()
        });
        let out = ex.transform_request(
            "grok-4-high",
            json!({"input": [], "reasoning_effort": "max"}),
            true,
            &creds(),
        );
        assert_eq!(out["model"], json!("grok-4"));
        assert_eq!(out["reasoning"]["effort"], json!("xhigh"));
        assert_eq!(out["reasoning"]["summary"], json!("concise"));
        assert_eq!(out["include"], json!(["reasoning.encrypted_content"]));
        assert!(out.get("reasoning_effort").is_none());
        // Unsupported effort → default high.
        let out2 = ex.transform_request(
            "grok-4",
            json!({"input": [], "reasoning_effort": "bogus"}),
            true,
            &creds(),
        );
        assert_eq!(out2["reasoning"]["effort"], json!("high"));
    }

    #[test]
    fn transform_normalizes_custom_tool_calls_and_orphan_outputs() {
        reset_grok_cli_turn_store();
        let ex = exec();
        let body = json!({
            "input": [
                {"type": "custom_tool_call", "call_id": "c1", "name": "  shell  ", "input": "ls -la"},
                {"type": "function_call_output", "call_id": "orphan", "output": {"raw": 1}},
                {"type": "function_call", "call_id": "c2", "name": "read_file", "arguments": {"path": "a"}, "status": "ok"},
                {"type": "function_call_output", "call_id": "c2", "output": "done"},
                {"type": "reasoning", "id": "not-native", "encrypted_content": "x"},
                {"type": "message", "role": "user", "content": "q", "internal_chat_message_metadata_passthrough": {"z": 1}}
            ]
        });
        let out = ex.transform_request("grok-4", body, true, &creds());
        let input = out["input"].as_array().unwrap();
        let custom = input.iter().find(|i| i["call_id"] == "c1").unwrap();
        assert_eq!(custom["type"], json!("function_call"));
        assert_eq!(custom["name"], json!("shell"));
        assert_eq!(custom["arguments"], json!("{\"input\":\"ls -la\"}"));
        assert!(
            !input.iter().any(|i| i["call_id"] == "orphan"),
            "orphan output dropped"
        );
        let c2out = input
            .iter()
            .find(|i| i["call_id"] == "c2" && i["type"] == "function_call_output")
            .unwrap();
        assert_eq!(c2out["output"], json!("done"));
        assert!(c2out["output"].is_string());
        assert!(
            !input.iter().any(|i| i["type"] == "reasoning"),
            "non-native reasoning dropped"
        );
        let msg = input.iter().find(|i| i["role"] == "user").unwrap();
        assert!(
            msg.get("internal_chat_message_metadata_passthrough")
                .is_none()
        );
    }

    #[test]
    fn headers_carry_grok_fingerprint_and_identity() {
        reset_grok_cli_turn_store();
        let ex = exec();
        let mut c = creds();
        c.provider_specific_data
            .insert("email".into(), json!("a@b.c"));
        c.provider_specific_data
            .insert("userId".into(), json!("u-9"));
        let body = ex.transform_request("grok-4", json!({"input": []}), true, &c);
        let hs: HashMap<_, _> = ex.build_headers(&c, true).into_iter().collect();
        assert_eq!(
            hs.get("x-grok-client-identifier").unwrap(),
            GROK_CLI_CLIENT_IDENTIFIER
        );
        assert_eq!(hs.get("x-grok-client-version").unwrap(), GROK_CLI_VERSION);
        let sess = hs.get("x-grok-session-id").unwrap();
        assert!(!sess.is_empty());
        assert_eq!(hs.get("x-grok-conv-id").unwrap(), sess);
        assert_eq!(hs.get("Authorization").unwrap(), "Bearer tok");
        assert_eq!(hs.get("x-email").unwrap(), "a@b.c");
        assert_eq!(hs.get("x-userid").unwrap(), "u-9");
        let idx: u64 = hs["x-grok-turn-idx"].parse().unwrap();
        assert!(idx >= 1, "turn idx ≥ 1 (body turn: {idx})");
        assert!(body.is_object());
    }

    #[test]
    fn parse_error_402_spending_limit() {
        let ex = exec();
        let e = ex.parse_error(
            402,
            r#"{"code":"personal-team-blocked:spending-limit","error":"spending limit reached"}"#,
        );
        assert_eq!(e.status, 402);
        assert!(e.message.contains("spending limit reached"));
        assert!(e.message.contains("personal-team-blocked"));
        // Fallback to base for other statuses.
        let e2 = ex.parse_error(500, "");
        assert_eq!(e2.message, "HTTP 500");
        let e3 = ex.parse_error(500, "oops");
        assert_eq!(e3.message, "oops");
    }

    #[test]
    fn tools_hosted_passthrough_and_choice_normalization() {
        let mut body = json!({
            "tools": [
                {"type": "x_search"},
                {"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object"}}},
                {"type": "unknown_kind"}
            ],
            "tool_choice": {"type": "function", "function": {"name": "run_cmd"}}
        });
        normalize_grok_cli_tools(&mut body);
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2);
        assert_eq!(tools[0]["type"], json!("x_search"));
        assert_eq!(tools[1]["name"], json!("run_cmd"));
        assert_eq!(tools[1]["type"], json!("function"));
        assert_eq!(
            body["tool_choice"],
            json!({"type": "function", "name": "run_cmd"})
        );

        // hosted choice kept; unknown dropped; empty tools cleared.
        let mut b2 = json!({"tools": [{"type": "x_search"}], "tool_choice": {"type": "x_search"}});
        normalize_grok_cli_tools(&mut b2);
        assert_eq!(b2["tool_choice"], json!({"type": "x_search"}));
        let mut b3 = json!({"tools": [], "tool_choice": "auto"});
        normalize_grok_cli_tools(&mut b3);
        assert!(b3.get("tools").is_none());
        assert!(b3.get("tool_choice").is_none());
    }

    #[test]
    fn normalize_effort_and_server_id_strip() {
        assert_eq!(normalize_grok_cli_effort("max"), "xhigh");
        assert_eq!(normalize_grok_cli_effort("  HIGH "), "high");
        assert_eq!(normalize_grok_cli_effort("junk"), "high");
        assert_eq!(
            resolve_effort_from_model("grok-4-xhigh").as_deref(),
            Some("xhigh")
        );
        assert_eq!(resolve_effort_from_model("grok-4"), None);
        let mut body = json!({"input": [
            {"type": "message", "role": "user", "id": "rs_deadbeef", "content": "x"},
            {"type": "message", "role": "user", "id": "msg_01234567-1234-4234-8234-0123456789ab", "content": "y"},
            "fc_ref"
        ]});
        strip_stored_item_references(&mut body);
        let input = body["input"].as_array().unwrap();
        assert_eq!(input.len(), 2);
        assert!(input[0].get("id").is_none(), "server id stripped");
        assert!(input[1].get("id").is_some(), "native UUID id preserved");
    }
}
