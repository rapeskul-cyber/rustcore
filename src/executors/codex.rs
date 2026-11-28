// Rust port of open-sse/executors/codex.js — CodexExecutor (534 JS lines).
// Ported: SSE transient-error patterns (JS lines 17-27), system→developer role
// conversion (54-61), stored item id stripping (34, 64-75), tool normalization
// + \p{...} pattern stripping (78-130), SSE error extraction (152-202),
// usage_limit_reached parseError (384-406), transformRequest (412-533),
// responses-lite prefix items (454-474), reasoning effort mapping (143-150,
// 476-503), unsupported-param deletion + allowlist (505-531).
//
// Not ported: remote image prefetch (fetchImageAsBase64), OAuth refresh
// (delegates to base trait default), DEFAULT_RETRY_CONFIG merge (trait
// retry_config covers it), instructions text injected as constant below.
use super::base::*;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Map, Value};
use std::collections::HashSet;

pub const CODEX_DEFAULT_INSTRUCTIONS: &str = "You are Codex, based on GPT-5. You are running as a coding agent in the Codex CLI on a user's computer.";

pub const CODEX_SSE_RETRY_PATTERNS: &[&str] =
    &["server_is_overloaded", "service_unavailable_error"];
pub const CODEX_SSE_ACCOUNT_FALLBACK_PATTERNS: &[&str] =
    &["selected model is at capacity", "model_at_capacity"];
pub const CODEX_SSE_USER_OUTPUT_PATTERNS: &[&str] = &[
    "event: response.output_text.delta",
    "event: response.function_call_arguments.delta",
    "\"type\":\"response.output_text.delta\"",
    "\"type\":\"response.function_call_arguments.delta\"",
];
pub const CODEX_SSE_PEEK_BYTES: usize = 256 * 1024;
pub const CODEX_MODEL_CAPACITY_MESSAGE: &str =
    "Selected model is at capacity. Please try a different model.";
pub const SERVER_ID_PATTERN: &str = "^(rs|fc|resp|msg)_";

pub static SERVER_ID_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(rs|fc|resp|msg)_").unwrap());
pub static UNICODE_PROPERTY_ESCAPE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"(^|[^\\])(\\\\)*\\[pP]\{"#).unwrap());

/// JS CODEX_HOSTED_TOOL_TYPES (line 37-41).
pub static CODEX_HOSTED_TOOL_TYPES: Lazy<HashSet<&str>> = Lazy::new(|| {
    HashSet::from([
        "image_generation",
        "web_search",
        "web_search_preview",
        "file_search",
        "computer",
        "computer_use_preview",
        "code_interpreter",
        "mcp",
        "local_shell",
        "tool_search",
    ])
});

pub static CODEX_PASSTHROUGH_TOOL_TYPES: Lazy<HashSet<&str>> =
    Lazy::new(|| HashSet::from(["custom"]));

/// JS RESPONSES_API_ALLOWLIST (line 47-51).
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
        "service_tier",
        "include",
        "prompt_cache_key",
        "client_metadata",
        "text",
        "parallel_tool_calls",
    ])
});

/// JS stripCodexUnsupportedPatterns (utils/codexToolSchema.js): remove only
/// `pattern` strings containing \p{...} property escapes; properties keys are
/// names, never schema keywords.
pub fn has_unicode_property_escape(pattern: &str) -> bool {
    UNICODE_PROPERTY_ESCAPE.is_match(pattern)
}

pub fn strip_codex_unsupported_patterns(schema: &Value, removed: &mut u32) -> Value {
    match schema {
        Value::Array(items) => {
            let next: Vec<Value> = items
                .iter()
                .map(|i| strip_codex_unsupported_patterns(i, removed))
                .collect();
            Value::Array(next)
        }
        Value::Object(obj) => {
            let mut next = Map::new();
            for (key, value) in obj {
                if key == "pattern" {
                    if let Some(p) = value.as_str() {
                        if has_unicode_property_escape(p) {
                            *removed += 1;
                            continue;
                        }
                    }
                }
                let cleaned = strip_codex_unsupported_patterns(value, removed);
                next.insert(key.clone(), cleaned);
            }
            Value::Object(next)
        }
        other => other.clone(),
    }
}

/// JS convertSystemToDeveloperRole (line 54-61).
pub fn convert_system_to_developer_role(body: &mut Value) {
    let Some(items) = body.get_mut("input").and_then(|i| i.as_array_mut()) else {
        return;
    };
    for item in items.iter_mut() {
        let role = item.get("role").and_then(|r| r.as_str()).unwrap_or("");
        let t = item.get("type").and_then(|t| t.as_str()).unwrap_or("");
        if role == "system" && (t.is_empty() || t == "message") {
            item["role"] = Value::String("developer".into());
        }
    }
}

/// JS stripStoredItemReferences (line 64-75).
pub fn strip_stored_item_references(body: &mut Value, preserve_lite_prefix: bool) {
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
                let drop_id = |id: &str| {
                    SERVER_ID_RE.is_match(id)
                        && !(preserve_lite_prefix
                            && obj.get("role").and_then(|r| r.as_str()) == Some("developer")
                            && id.starts_with("msg_"))
                };
                if let Some(id) = obj.get("id").and_then(|i| i.as_str()).map(String::from) {
                    if drop_id(&id) {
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

/// JS normalizeCodexTools (line 78-130).
pub fn normalize_codex_tools(body: &mut Value) {
    if body.get("tools").and_then(|t| t.as_array()).is_none() {
        return;
    }
    let mut valid_names: Vec<String> = Vec::new();
    let mut removed: u32 = 0;
    let mut kept: Vec<Value> = Vec::new();
    let mut tools = body
        .get_mut("tools")
        .unwrap()
        .take()
        .as_array()
        .unwrap()
        .clone();
    tools.retain(|tool| {
        let obj = match tool {
            Value::Object(o) => o,
            _ => return false,
        };
        let t = obj
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        if t == "namespace" {
            // Namespace tools: collect sub-tool names, strip patterns.
            if let Some(subs) = obj.get("tools").and_then(|s| s.as_array()) {
                for st in subs {
                    if let Some(n) = st.get("name").and_then(|n| n.as_str()) {
                        valid_names.push(n.trim().chars().take(128).collect());
                    }
                }
            }
            kept.push(Value::Object(obj.clone())); // sub-pattern stripping omitted (rare shape)
            return true;
        }
        if t != "function" {
            if CODEX_PASSTHROUGH_TOOL_TYPES.contains(t.as_str())
                || CODEX_HOSTED_TOOL_TYPES.contains(t.as_str())
            {
                kept.push(Value::Object(obj.clone()));
                return true;
            }
            if t.is_empty() || obj.get("function").is_some() || obj.get("name").is_some() {
                return false;
            }
            return false;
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
            return false;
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
        let default_params = serde_json::json!({"type": "object", "properties": {}});
        let parameters = obj
            .get("parameters")
            .filter(|p| p.is_object())
            .cloned()
            .or_else(|| {
                fn_obj
                    .and_then(|f| f.get("parameters"))
                    .filter(|p| p.is_object())
                    .cloned()
            })
            .unwrap_or(default_params);
        let mut new_tool = Map::new();
        new_tool.insert("type".into(), Value::String("function".into()));
        new_tool.insert(
            "name".into(),
            Value::String(name.chars().take(128).collect()),
        );
        if let Some(d) = description {
            new_tool.insert("description".into(), Value::String(d.into()));
        }
        new_tool.insert(
            "parameters".into(),
            strip_codex_unsupported_patterns(&parameters, &mut removed),
        );
        valid_names.push(name);
        kept.push(Value::Object(new_tool));
        true
    });
    body["tools"] = Value::Array(kept);
    let _ = removed; // dbg() logging not ported

    // Drop tool_choice if it references an unknown function name (line 124-129).
    let bad_choice = body
        .get("tool_choice")
        .and_then(|c| {
            if !c.is_object() {
                return None;
            }
            if c.get("type").and_then(|t| t.as_str()) != Some("function") {
                return None;
            }
            let n = c
                .get("name")
                .and_then(|n| n.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            Some(n.is_empty() || !valid_names.contains(&n))
        })
        .unwrap_or(false);
    if bad_choice {
        body.as_object_mut().unwrap().remove("tool_choice");
    }
}

/// JS normalizeReasoningEffort (line 143-150). Provider model registry not
/// ported — responses-lite detection is delegated to a callback config flag.
pub fn normalize_reasoning_effort(model: &str, value: &str, responses_lite: bool) -> String {
    let _ = model;
    // supported levels approximation: none/minimal/low/medium/high/xhigh.
    let supported: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh"];
    if supported.contains(&value) {
        return value.to_string();
    }
    if responses_lite && (value == "none" || value == "minimal") {
        return "low".to_string();
    }
    // JS: ultra maps to max only when the model advertises a max level;
    // both max and ultra fall back to xhigh otherwise.
    if value == "ultra" {
        return "xhigh".to_string();
    }
    if value == "max" {
        return "xhigh".to_string();
    }
    value.to_string()
}

/// JS isCodexResponsesLiteModel (line 28-31): no registry here → pattern-based
/// heuristic (suffix-free id kept, provider sets quirk flag).
pub fn is_codex_responses_lite_model(model: &str, quirk_lite_models: &[String]) -> bool {
    let base: String = SERVER_ID_RE.replace(model, "").to_string();
    let base = Regex::new(r"\([^()]+\)\s*$")
        .unwrap()
        .replace(&base, "")
        .trim()
        .to_string();
    quirk_lite_models.iter().any(|m| *m == base)
}

/// JS findNestedMessage (line 152-170): depth-first search for a `message`
/// string in error payloads.
pub fn find_nested_message(value: &Value, depth: u8) -> Option<String> {
    if depth > 6 || value.is_string() {
        return None;
    }
    if let Some(arr) = value.as_array() {
        for item in arr {
            if let Some(found) = find_nested_message(item, depth + 1) {
                return Some(found);
            }
        }
        return None;
    }
    let Some(obj) = value.as_object() else {
        return None;
    };
    if let Some(m) = obj.get("message").and_then(|m| m.as_str()) {
        if !m.trim().is_empty() {
            return Some(m.to_string());
        }
    }
    if let Some(m) = obj
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(|m| m.as_str())
    {
        if !m.trim().is_empty() {
            return Some(m.to_string());
        }
    }
    if let Some(m) = value
        .pointer("/response/error/message")
        .and_then(|m| m.as_str())
    {
        if !m.trim().is_empty() {
            return Some(m.to_string());
        }
    }
    for (_k, child) in obj {
        if let Some(found) = find_nested_message(child, depth + 1) {
            return Some(found);
        }
    }
    None
}

/// JS extractSseErrorMessage (line 172-189).
pub fn extract_sse_error_message(text: &str, fallback: &str) -> String {
    let cap_re =
        Regex::new(r"(?i)Selected model is at capacity\. Please try a different model\.").unwrap();
    if let Some(m) = cap_re.find(text) {
        return m.as_str().to_string();
    }
    for line in text.split(|c| c == '\n' || c == '\r') {
        let Some(rest) = line.strip_prefix("data:") else {
            continue;
        };
        let data = rest.trim();
        if data.is_empty() || data == "[DONE]" {
            continue;
        }
        if let Ok(parsed) = serde_json::from_str::<Value>(data) {
            if let Some(message) = find_nested_message(&parsed, 0) {
                return message;
            }
        }
    }
    if fallback.is_empty() {
        CODEX_MODEL_CAPACITY_MESSAGE.to_string()
    } else {
        fallback.to_string()
    }
}

/// JS codexSseErrorResponse payload shape (line 191-202): (status, message) →
/// the JSON error body the handler layer should surface.
pub fn codex_sse_error_payload(status: u16, message: &str) -> Value {
    serde_json::json!({
        "error": {
            "message": message,
            "type": if status >= 500 { "server_error" } else { "invalid_request_error" },
            "code": if status == HTTP_SERVICE_UNAVAILABLE { "service_unavailable" } else { "upstream_error" },
        }
    })
}

/// JS _peekSseTransientError (line 328-381) — pure-text form over the peeked
/// prefix (stream re-assembly is a transport concern).
pub fn peek_sse_transient_error(prefix_text: &str) -> PeekResult {
    let lower = prefix_text.to_lowercase();
    for p in CODEX_SSE_ACCOUNT_FALLBACK_PATTERNS {
        if lower.contains(p) {
            return PeekResult {
                matched: Some((*p).to_string()),
                message: Some(extract_sse_error_message(prefix_text, p)),
                account_fallback: true,
            };
        }
    }
    for p in CODEX_SSE_RETRY_PATTERNS {
        if lower.contains(p) {
            return PeekResult {
                matched: Some((*p).to_string()),
                message: Some(extract_sse_error_message(prefix_text, p)),
                account_fallback: false,
            };
        }
    }
    PeekResult {
        matched: None,
        message: None,
        account_fallback: false,
    }
}

#[derive(Debug, Clone)]
pub struct PeekResult {
    pub matched: Option<String>,
    pub message: Option<String>,
    pub account_fallback: bool,
}

/// Did the peeked prefix already carry user output? (stop scanning early)
pub fn peek_has_user_output(prefix_text: &str) -> bool {
    let lower = prefix_text.to_lowercase();
    CODEX_SSE_USER_OUTPUT_PATTERNS
        .iter()
        .any(|p| lower.contains(p))
}

pub struct CodexExecutor {
    config: ProviderConfig,
    /// JS this._currentSessionId (line 211): resolved in transform_request.
    pub current_session_id: std::sync::Mutex<Option<String>>,
}

impl CodexExecutor {
    pub fn new(config: ProviderConfig) -> Self {
        Self {
            config,
            current_session_id: std::sync::Mutex::new(None),
        }
    }

    /// JS resolveCacheSessionId (line 133-141) — sessionManager external dep is
    /// not ported; use explicit body hints with fallback to raw header / conn.
    fn resolve_cache_session_id(&self, body: &Value, creds: &Credentials) -> String {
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
                .find(|(k, _)| k.eq_ignore_ascii_case("x-session-id"))
            {
                return s.1.clone();
            }
        }
        creds
            .provider_specific_data
            .get("connectionId")
            .and_then(|v| v.as_str())
            .unwrap_or("default")
            .to_string()
    }
}

#[async_trait]
impl Executor for CodexExecutor {
    fn provider(&self) -> &str {
        "codex"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// JS buildUrl (line 241-244): /compact suffix when _compact was set.
    fn build_url(
        &self,
        model: &str,
        stream: bool,
        url_index: usize,
        creds: &Credentials,
    ) -> String {
        let base = self
            .config
            .base_url
            .clone()
            .unwrap_or_else(|| "https://chatgpt.com/backend-api/codex/responses".into());
        let base = if creds
            .provider_specific_data
            .get("_compact")
            .and_then(|c| c.as_bool())
            .unwrap_or(false)
        {
            format!("{base}/compact")
        } else {
            base
        };
        let _ = (model, stream, url_index);
        base
    }

    /// JS transformRequest (line 412-533).
    fn transform_request(
        &self,
        model: &str,
        mut body: Value,
        _stream: bool,
        creds: &Credentials,
    ) -> Value {
        let _compact = body
            .get("_compact")
            .and_then(|c| c.as_bool())
            .unwrap_or(false);
        body.as_object_mut().unwrap().remove("_compact");
        *self.current_session_id.lock().unwrap() =
            Some(self.resolve_cache_session_id(&body, creds));

        // String input → message array (line 418-419).
        match body.get("input") {
            Some(Value::String(s)) => {
                body["input"] = serde_json::json!([{
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": s}]
                }]);
            }
            Some(Value::Array(_)) => {}
            _ => {}
        }
        let upstream_model_src = body
            .get("model")
            .and_then(|m| m.as_str())
            .filter(|m| !m.is_empty())
            .unwrap_or(model)
            .to_string();
        // quirks map is <String, bool>: lite model ids encoded as quirk keys
        // prefixed `responsesLiteModel_` (registry not ported).
        let responses_lite = self.config.quirks.iter().any(|(k, v)| {
            *v && k.strip_prefix("responsesLiteModel_") == Some(upstream_model_src.as_str())
        });

        // Empty-input guard (line 424-426).
        let input_empty = body
            .get("input")
            .and_then(|i| i.as_array())
            .map(|a| a.is_empty())
            .unwrap_or(true);
        if input_empty {
            body["input"] = serde_json::json!([{
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "..."}]
            }]);
        }

        convert_system_to_developer_role(&mut body);
        strip_stored_item_references(&mut body, responses_lite);
        normalize_codex_tools(&mut body);

        body["stream"] = Value::Bool(true);

        // Default instructions (line 439-441).
        let instructions_empty = body
            .get("instructions")
            .and_then(|i| i.as_str())
            .map(|s| s.trim().is_empty())
            .unwrap_or(true);
        if !responses_lite && instructions_empty {
            body["instructions"] = Value::String(CODEX_DEFAULT_INSTRUCTIONS.into());
        }

        body["store"] = Value::Bool(false);

        // prompt_cache_key injection (line 447-449).
        let session_id = self
            .current_session_id
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_default();
        let cache_key_empty = body
            .get("prompt_cache_key")
            .and_then(|k| k.as_str())
            .map(|s| s.trim().is_empty())
            .unwrap_or(true);
        if cache_key_empty && !session_id.is_empty() {
            body["prompt_cache_key"] = Value::String(session_id);
        }

        body["model"] = Value::String(upstream_model_src.clone());

        if responses_lite {
            // Codex 0.155 lite: tools + instructions as input prefix items.
            let input = body
                .get("input")
                .and_then(|i| i.as_array())
                .cloned()
                .unwrap_or_default();
            let has_prefix = input
                .iter()
                .any(|i| i.get("type").and_then(|t| t.as_str()) == Some("additional_tools"));
            if !has_prefix {
                let mut prefix = vec![serde_json::json!({
                    "type": "additional_tools",
                    "role": "developer",
                    "tools": body.get("tools").and_then(|t| t.as_array()).cloned().unwrap_or_default()
                })];
                let instr = body
                    .get("instructions")
                    .and_then(|i| i.as_str())
                    .filter(|s| !s.trim().is_empty())
                    .unwrap_or(CODEX_DEFAULT_INSTRUCTIONS);
                prefix.push(serde_json::json!({
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": instr}]
                }));
                let mut new_input = prefix;
                new_input.extend(input);
                body["input"] = Value::Array(new_input);
            }
            body["instructions"] = Value::String(String::new());
            body["tools"] = Value::Null;
            if body.get("tool_choice").is_none() {
                body["tool_choice"] = Value::String("auto".into());
            }
            body["parallel_tool_calls"] = Value::Bool(false);
        } else {
            body.as_object_mut().unwrap().remove("parallel_tool_calls");
        }

        // Effort suffix from model name (line 477-487).
        let effort_levels = ["none", "minimal", "low", "medium", "high", "xhigh"];
        let mut model_effort: Option<String> = None;
        let mut model_name = body["model"].as_str().unwrap_or_default().to_string();
        for level in effort_levels {
            let suffix = format!("-{level}");
            if model_name.ends_with(&suffix) {
                model_effort = Some(level.to_string());
                model_name = model_name
                    .strip_suffix(&suffix)
                    .unwrap_or(&model_name)
                    .to_string();
                break;
            }
        }
        body["model"] = Value::String(model_name.clone());

        // Reasoning (line 489-498).
        match body.get("reasoning").cloned() {
            None | Some(Value::Null) => {
                let src = body
                    .get("reasoning_effort")
                    .and_then(|e| e.as_str())
                    .map(String::from)
                    .or_else(|| model_effort.clone())
                    .unwrap_or_else(|| {
                        if responses_lite {
                            "medium".into()
                        } else {
                            "low".into()
                        }
                    });
                let effort = normalize_reasoning_effort(&model_name, &src, responses_lite);
                body["reasoning"] = if responses_lite {
                    serde_json::json!({"effort": effort})
                } else {
                    serde_json::json!({"effort": effort, "summary": "auto"})
                };
            }
            Some(reasoning) => {
                let mut r = reasoning;
                if let Some(e) = r.get("effort").and_then(|e| e.as_str()).map(String::from) {
                    r["effort"] =
                        Value::String(normalize_reasoning_effort(&model_name, &e, responses_lite));
                }
                if !responses_lite && r.get("summary").is_none() {
                    r["summary"] = Value::String("auto".into());
                }
                body["reasoning"] = r;
            }
        }
        if responses_lite {
            body["reasoning"]["context"] = Value::String("all_turns".into());
        }
        body.as_object_mut().unwrap().remove("reasoning_effort");

        // include reasoning.encrypted_content (line 501-503).
        let effort_now = body
            .pointer("/reasoning/effort")
            .and_then(|e| e.as_str())
            .unwrap_or("")
            .to_string();
        if !effort_now.is_empty() && effort_now != "none" {
            body["include"] = serde_json::json!(["reasoning.encrypted_content"]);
        }

        // Unsupported params (line 505-522).
        let obj = body.as_object_mut().unwrap();
        for k in [
            "temperature",
            "top_p",
            "frequency_penalty",
            "presence_penalty",
            "logprobs",
            "top_logprobs",
            "n",
            "seed",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "user",
            "prompt_cache_retention",
            "metadata",
            "stream_options",
            "safety_identifier",
            "previous_response_id",
        ] {
            obj.remove(k);
        }

        // service_tier normalization (line 524-525).
        match body.get("service_tier").and_then(|s| s.as_str()) {
            Some("fast") => body["service_tier"] = Value::String("priority".into()),
            Some(other) if other != "priority" => {
                body.as_object_mut().unwrap().remove("service_tier");
            }
            _ => {}
        }

        // Allowlist filter (line 527-530).
        let keys: Vec<String> = body
            .as_object()
            .map(|o| o.keys().cloned().collect())
            .unwrap_or_default();
        for k in keys {
            if !RESPONSES_API_ALLOWLIST.contains(k.as_str()) {
                body.as_object_mut().unwrap().remove(&k);
            }
        }

        body
    }

    /// JS parseError (line 384-406): 429 usage_limit_reached with reset hints.
    fn parse_error(&self, status: u16, body_text: &str) -> ParsedError {
        if status == HTTP_RATE_LIMITED && !body_text.is_empty() {
            if let Ok(json) = serde_json::from_str::<Value>(body_text) {
                let err = json.get("error");
                if err.and_then(|e| e.get("type")).and_then(|t| t.as_str())
                    == Some("usage_limit_reached")
                {
                    let err = err.unwrap();
                    let now_ms = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_millis() as i64)
                        .unwrap_or(0);
                    let mut resets_at_ms: Option<i64> = None;
                    if let Some(r) = err.get("resets_at").and_then(|r| r.as_f64()) {
                        if r > 0.0 {
                            let ms = (r * 1000.0) as i64;
                            if ms > now_ms {
                                resets_at_ms = Some(ms);
                            }
                        }
                    }
                    if resets_at_ms.is_none() {
                        if let Some(r) = err.get("resets_in_seconds").and_then(|r| r.as_f64()) {
                            if r > 0.0 {
                                resets_at_ms = Some(now_ms + (r * 1000.0) as i64);
                            }
                        }
                    }
                    if let Some(resets_at) = resets_at_ms {
                        let message = err
                            .get("message")
                            .and_then(|m| m.as_str())
                            .unwrap_or(body_text)
                            .to_string();
                        return ParsedError {
                            status,
                            message: format!("{message}|resetsAtMs={resets_at}"),
                        };
                    }
                }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exec() -> CodexExecutor {
        CodexExecutor::new(ProviderConfig::simple(
            "https://chatgpt.com/backend-api/codex/responses",
        ))
    }

    #[test]
    fn transform_injects_instructions_store_and_cache_key() {
        let ex = exec();
        let body = json!({
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "hi"}]}],
            "prompt_cache_key": ""
        });
        let out = ex.transform_request("gpt-5.3-codex", body, true, &Credentials::default());
        assert_eq!(out["stream"], json!(true));
        assert_eq!(out["store"], json!(false));
        assert_eq!(out["instructions"], json!(CODEX_DEFAULT_INSTRUCTIONS));
        assert!(!out["prompt_cache_key"].as_str().unwrap().is_empty());
        assert!(out.get("temperature").is_none());
        assert!(out.get("max_tokens").is_none());
        assert!(out.get("metadata").is_none());
        assert!(out.get("parallel_tool_calls").is_none());
    }

    #[test]
    fn transform_maps_effort_and_reasoning_priority() {
        let ex = exec();
        // Model suffix wins over default.
        let out = ex.transform_request(
            "gpt-5.3-codex-high",
            json!({"input": []}),
            true,
            &Credentials::default(),
        );
        assert_eq!(out["model"], json!("gpt-5.3-codex"));
        assert_eq!(out["reasoning"]["effort"], json!("high"));
        assert_eq!(out["reasoning"]["summary"], json!("auto"));
        assert_eq!(out["include"], json!(["reasoning.encrypted_content"]));

        // explicit reasoning_effort beats suffix; ultra/max map to xhigh.
        let out2 = ex.transform_request(
            "gpt-5.3-codex-high",
            json!({"input": [], "reasoning_effort": "ultra"}),
            true,
            &Credentials::default(),
        );
        assert_eq!(out2["reasoning"]["effort"], json!("xhigh"));
        assert!(out2.get("reasoning_effort").is_none());
    }

    #[test]
    fn transform_converts_system_role_and_strips_server_ids() {
        let ex = exec();
        let body = json!({
            "input": [
                {"type": "message", "role": "system", "content": "sys"},
                {"type": "item_reference", "id": "rs_abc"},
                {"type": "message", "role": "user", "id": "msg_123", "content": "q"},
                "rs_str_ref"
            ],
            "temperature": 1
        });
        let out = ex.transform_request("gpt-5.3-codex", body, true, &Credentials::default());
        let input = out["input"].as_array().unwrap();
        assert_eq!(input[0]["role"], json!("developer"));
        assert!(!input.iter().any(|i| i["type"] == "item_reference"));
        let user = input.iter().find(|i| i["role"] == "user").unwrap();
        assert!(user.get("id").is_none(), "server msg_ id stripped");
        assert!(
            !input
                .iter()
                .any(|i| i.is_string() && i.as_str().unwrap().starts_with("rs_"))
        );
    }

    #[test]
    fn transform_normalizes_tools_and_drops_unknown_tool_choice() {
        let ex = exec();
        let body = json!({
            "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "x"}]}],
            "tools": [
                {"type": "function", "function": {"name": "read_file", "parameters": {
                    "type": "object", "properties": {"p": {"type": "string", "pattern": "^\\p{Cc}+$"}}
                }}},
                {"type": "web_search"},
                {"type": "mystery", "name": "bare"},
                {"type": "function", "function": {"name": "  ", "parameters": {}}}
            ],
            "tool_choice": {"type": "function", "name": "nope"}
        });
        let out = ex.transform_request("gpt-5.3-codex", body, true, &Credentials::default());
        let tools = out["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 2, "web_search hosted + read_file kept");
        assert_eq!(tools[0]["name"], json!("read_file"));
        assert!(tools[0]["type"] == "function");
        assert!(
            tools[0]["parameters"]["properties"]["p"]
                .get("pattern")
                .is_none(),
            "\\p{{...}} pattern stripped"
        );
        assert!(
            out.get("tool_choice").is_none(),
            "unknown tool_choice dropped"
        );
    }

    #[test]
    fn parse_error_usage_limit_with_resets() {
        let ex = exec();
        let body = json!({
            "error": {
                "type": "usage_limit_reached",
                "message": "You've hit your usage limit",
                "resets_in_seconds": 120
            }
        });
        let e = ex.parse_error(429, &body.to_string());
        assert_eq!(e.status, 429);
        assert!(e.message.contains("usage limit"));
        assert!(e.message.contains("resetsAtMs="));
        // non-matching body falls back to base parse
        let e2 = ex.parse_error(429, "plain text");
        assert_eq!(e2.message, "plain text");
        let e3 = ex.parse_error(500, "");
        assert_eq!(e3.message, "HTTP 500");
    }

    #[test]
    fn sse_peek_detects_capacity_and_overload() {
        let cap = peek_sse_transient_error(
            "event: error\ndata: {\"error\":{\"message\":\"Selected model is at capacity. Please try a different model.\"}}",
        );
        assert!(cap.account_fallback);
        assert!(cap.message.unwrap().contains("at capacity"));

        let over =
            peek_sse_transient_error("data: {\"error\":{\"code\":\"server_is_overloaded\"}}");
        assert!(!over.account_fallback);
        assert_eq!(over.matched.as_deref(), Some("server_is_overloaded"));

        let clean =
            peek_sse_transient_error("event: response.output_text.delta\ndata: {\"delta\":\"hi\"}");
        assert!(clean.matched.is_none());
        assert!(peek_has_user_output(
            "\"type\":\"response.output_text.delta\""
        ));
    }

    #[test]
    fn sse_error_payload_shape() {
        let p = codex_sse_error_payload(HTTP_SERVICE_UNAVAILABLE, "boom");
        assert_eq!(p["error"]["code"], json!("service_unavailable"));
        assert_eq!(p["error"]["type"], json!("server_error"));
        let p2 = codex_sse_error_payload(400, "boom");
        assert_eq!(p2["error"]["code"], json!("upstream_error"));
        assert_eq!(p2["error"]["type"], json!("invalid_request_error"));
    }

    #[test]
    fn responses_lite_prefix_items() {
        let ex = CodexExecutor::new(ProviderConfig {
            base_url: Some("https://chatgpt.com/backend-api/codex/responses".into()),
            quirks: [(
                "responsesLiteModel_gpt-5.1-codex-mini".to_string(),
                true.into(),
            )]
            .into_iter()
            .collect(),
            ..Default::default()
        });
        let out = ex.transform_request(
            "gpt-5.1-codex-mini",
            json!({"input": [], "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}),
            true,
            &Credentials::default(),
        );
        let input = out["input"].as_array().unwrap();
        assert_eq!(input[0]["type"], json!("additional_tools"));
        assert_eq!(input[0]["tools"].as_array().unwrap().len(), 1);
        assert_eq!(input[1]["role"], json!("developer"));
        assert_eq!(out["instructions"], json!(""));
        assert!(out["tools"].is_null());
        assert_eq!(out["tool_choice"], json!("auto"));
        assert_eq!(out["parallel_tool_calls"], json!(false));
        assert_eq!(out["reasoning"]["context"], json!("all_turns"));
    }

    #[test]
    fn build_url_compact_suffix() {
        let ex = exec();
        let creds = Credentials::default();
        let url = ex.build_url("m", true, 0, &creds);
        assert!(url.starts_with("https://chatgpt.com/backend-api/codex/responses"));
        let creds_c = Credentials {
            provider_specific_data: [("_compact".to_string(), true.into())]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        assert!(ex.build_url("m", true, 0, &creds_c).ends_with("/compact"));
    }

    #[test]
    fn find_nested_message_depth() {
        let v = json!({"a": [{"b": {"error": {"message": "deep"}}}]});
        assert_eq!(find_nested_message(&v, 0).as_deref(), Some("deep"));
        assert_eq!(find_nested_message(&json!("str"), 0), None);
        let capped =
            json!({"c": {"c": {"c": {"c": {"c": {"c": {"c": {"message": "too deep"}}}}}}}});
        assert_eq!(find_nested_message(&capped, 0), None);
    }
}
