// Rust port of open-sse/executors/gemini-web.js (445 JS lines) +
// open-sse/executors/geminiWebToolBridge.js (311 JS lines).
// Cookie-based gemini.google.com StreamGenerate executor: text-only backend,
// so OpenAI tool calls are bridged via a JSON-only prompt contract.
//
// Ported: normalizeGeminiCookieInput (JSON cookie jar / plain token → cookie
// string), buildGeminiPrompt (system + prior turns + last user message),
// parseStreamResponse (wrb.fr line scan), parseCookies (attr filtering),
// buildInnerRequest (81-slot f.req array), buildModelHeader
// (x-goog-ext-525001261-jspb), MODEL_MAP + resolveModel, soft-error detection,
// the full tool bridge: hasTools, formatToolDefinitions, buildToolSystemPrompt,
// renderSpecialMessages, extractFirstJsonObject (brace matching, escape-aware),
// stripCodeFence, parseToolCallReply (JSON contract + marker/fence fallback),
// normaliseArgs, isSoftError, generateToolCallId, emitToolCallChunks,
// buildToolCallResponse, error response payload shape, execute() request
// construction (params, f.req body, headers) exposed as pure builders.
//
// Not ported (gaps / external deps):
//   - fetchSessionParams + the network half of execute(): reqwest-based fetch
//     of https://gemini.google.com/app for SNlM0e/cfb2h params must be wired by
//     the transport layer (real Gemini client test requires live cookies);
//     session param regexes are exported here (SNLM0E_RE / CFB2H_RE).
//   - Streaming ReadableStream emission: stream chunks are provided as a
//     Vec<String> of SSE frames (emit_stream_frames) for the transport layer.
use super::base::*;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const GEMINI_URL: &str = "https://gemini.google.com/app";
pub const GEMINI_STREAM_URL: &str = "https://gemini.google.com/_/BardChatUi/data/assistant.lamda.BardFrontendService/StreamGenerate";
pub const GEMINI_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/146.0.0.0 Safari/537.36";

pub static SNLM0E_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r#""SNlM0e":"([^"]+)""#).unwrap());
pub static SNLM0E_ESCAPED_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"SNlM0e\\?":\\?"([^"\\]+)"#).unwrap());
pub static CFB2H_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r#""cfb2h":"([^"]+)""#).unwrap());
pub static CFB2H_ESCAPED_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"cfb2h\\?":\\?"([^"\\]+)"#).unwrap());

pub static SOFT_ERROR_PATTERNS: Lazy<Vec<Regex>> = Lazy::new(|| {
    [
        r"(?i)i seem to be encountering an error",
        r"(?i)i encountered an error doing what you asked",
        r"(?i)i'?m having trouble (?:with|generating|responding|doing)",
        r"(?i)sorry,?\s*something went wrong",
        r"(?i)something went wrong(?: on my end)?",
        r"(?i)please try your request again",
        r"(?i)try something else for you",
        r"(?i)an error occurred while (?:generating|processing)",
    ]
    .iter()
    .map(|p| Regex::new(p).unwrap())
    .collect()
});

pub const SOFT_ERROR_MAX_CHARS: usize = 300;
pub const CALL_MARKER: &str = "<<TOOL_CALL>>";
pub const RESULT_MARKER: &str = "<<TOOL_RESULT>>";

static MARKER_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"(?i)<<TOOL_CALL>>\s*(\{[\s\S]*?\})\s*<<TOOL_CALL>>"#).unwrap());
static FENCE_RE: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"(?i)```(?:json)?\s*(\{[\s\S]*?\})\s*```"#).unwrap());

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// JS MODEL_MAP (gemini-web.js line 23-35): model → { id, num, cap }.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GeminiWebModelSpec {
    pub id: &'static str,
    pub num: u8,
    pub cap: u8,
}

pub const MODEL_MAP: &[(&str, GeminiWebModelSpec)] = &[
    ("gemini-3.1-pro", GeminiWebModelSpec { id: "e6fa609c3fa255c0", num: 3, cap: 4 }),
    ("gemini-3-pro", GeminiWebModelSpec { id: "e6fa609c3fa255c0", num: 3, cap: 4 }),
    ("gemini-3.7-flash", GeminiWebModelSpec { id: "56fdd199312815e2", num: 1, cap: 4 }),
    ("gemini-3.5-flash", GeminiWebModelSpec { id: "56fdd199312815e2", num: 1, cap: 4 }),
    ("gemini-3.1-flash-lite", GeminiWebModelSpec { id: "8c46e95b1a07cecc", num: 6, cap: 4 }),
    ("gemini-3.5-flash-lite", GeminiWebModelSpec { id: "8c46e95b1a07cecc", num: 6, cap: 4 }),
    ("argon", GeminiWebModelSpec { id: "95a4c0abcba24364", num: 4, cap: 4 }),
    ("gemini-4-argon", GeminiWebModelSpec { id: "95a4c0abcba24364", num: 4, cap: 4 }),
    ("4-argon", GeminiWebModelSpec { id: "95a4c0abcba24364", num: 4, cap: 4 }),
];

pub fn resolve_gemini_web_model(model: &str) -> Option<GeminiWebModelSpec> {
    let key = model.trim().to_lowercase();
    MODEL_MAP.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

/// JS normalizeGeminiCookieInput: JSON cookie jar → k=v pairs, plain token →
/// `__Secure-1PSID=<token>`, already-formed cookie string passthrough.
pub fn normalize_gemini_cookie_input(raw: &str, cookie_name: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with('{') {
        if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
            let cookies = if parsed
                .get("cookies")
                .map(|c| c.is_object() && !c.is_array())
                .unwrap_or(false)
            {
                parsed.get("cookies").unwrap().clone()
            } else if parsed.is_object() {
                parsed
            } else {
                Value::Null
            };
            if let Some(obj) = cookies.as_object() {
                let pairs: Vec<String> = obj
                    .iter()
                    .filter(|(_, v)| v.as_str().map(|s| !s.trim().is_empty()).unwrap_or(false))
                    .map(|(k, v)| format!("{k}={}", v.as_str().unwrap().trim()))
                    .collect();
                if !pairs.is_empty() {
                    return pairs.join("; ");
                }
            }
        }
    }
    if trimmed.contains('=') {
        trimmed.to_string()
    } else {
        format!("{cookie_name}={trimmed}")
    }
}

/// JS parseCookies: split into {name, value}, dropping cookie attributes.
pub fn parse_cookies(raw: &str) -> Vec<(String, String)> {
    raw.split(';')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .filter_map(|part| {
            let eq = part.find('=')?;
            let name = part[..eq].trim();
            let value = part[eq + 1..].trim();
            if name.is_empty() || value.is_empty() {
                return None;
            }
            const ATTRS: &[&str] = &[
                "path", "domain", "expires", "max-age", "secure", "httponly", "samesite",
            ];
            if ATTRS.contains(&name.to_lowercase().as_str()) {
                return None;
            }
            Some((name.to_string(), value.to_string()))
        })
        .collect()
}

fn extract_text(content: &Value) -> String {
    if let Some(arr) = content.as_array() {
        return arr
            .iter()
            .filter(|c| {
                c.get("type").and_then(|t| t.as_str()) == Some("text")
                    || c.get("text").and_then(|t| t.as_str()).is_some()
            })
            .filter_map(|c| c.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
    }
    content.as_str().unwrap_or("").to_string()
}

/// JS buildGeminiPrompt (pure, no tools).
pub fn build_gemini_prompt(messages: &Value) -> String {
    let Some(arr) = messages.as_array() else { return String::new() };
    let text_messages: Vec<&Value> = arr
        .iter()
        .filter(|m| {
            m.get("content")
                .and_then(|c| c.as_str())
                .map(|c| !c.trim().is_empty())
                .unwrap_or(false)
        })
        .collect();
    let user_msgs: Vec<&&Value> = text_messages.iter().filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("user")).collect();
    let Some(last_user) = user_msgs.last() else {
        return String::new();
    };
    let last_user_content = last_user.get("content").and_then(|c| c.as_str()).unwrap_or("").to_string();
    let last_user_ptr: *const Value = **last_user;
    let last_user_idx = text_messages
        .iter()
        .position(|m| std::ptr::eq(*m as *const Value, last_user_ptr))
        .unwrap_or(usize::MAX);
    let system_text = text_messages
        .iter()
        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
        .filter_map(|m| m.get("content").and_then(|c| c.as_str()))
        .collect::<Vec<_>>()
        .join("\n\n");
    let prior_turns: Vec<&Value> = text_messages
        .iter()
        .enumerate()
        .filter(|(i, m)| {
            *i < last_user_idx
                && ["user", "assistant"].contains(&m.get("role").and_then(|r| r.as_str()).unwrap_or(""))
        })
        .map(|(_, m)| *m)
        .collect();
    if prior_turns.is_empty() && system_text.is_empty() {
        return last_user_content;
    }
    if prior_turns.is_empty() {
        return format!("System:\n{system_text}\n\n{last_user_content}");
    }
    let history_lines = prior_turns
        .iter()
        .map(|m| {
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
            let content = m.get("content").and_then(|c| c.as_str()).unwrap_or("");
            format!("{}: {}", if role == "assistant" { "Assistant" } else { "User" }, content)
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut parts = Vec::new();
    if !system_text.is_empty() {
        parts.push(format!("System:\n{system_text}"));
    }
    parts.push(format!("Previous conversation:\n{history_lines}"));
    parts.push(format!("Current user message:\n{last_user_content}"));
    parts.join("\n\n")
}

// ---------------------------------------------------------------------------
// Tool bridge (geminiWebToolBridge.js)
// ---------------------------------------------------------------------------

pub fn has_tools(body: &Value) -> bool {
    body.get("tools").and_then(|t| t.as_array()).map(|a| !a.is_empty()).unwrap_or(false)
}

fn tool_field<'a>(tool: &'a Value, key: &str) -> Option<&'a Value> {
    tool.get("function")
        .and_then(|f| f.get(key))
        .or_else(|| tool.get(key))
}

/// JS formatToolDefinitions.
pub fn format_tool_definitions(tools: &Value) -> String {
    let mut lines = Vec::new();
    if let Some(arr) = tools.as_array() {
        for tool in arr {
            let name = tool_field(tool, "name")
                .and_then(|n| n.as_str())
                .map(str::trim)
                .unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let desc = tool_field(tool, "description")
                .and_then(|d| d.as_str())
                .map(str::trim)
                .unwrap_or("");
            let params = tool_field(tool, "parameters")
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            let mut line = format!("- name: {name}");
            if !desc.is_empty() {
                line.push_str(&format!(" | description: {desc}"));
            }
            line.push_str(&format!(" | parameters: {params}"));
            lines.push(line);
        }
    }
    lines.join("\n")
}

/// JS buildToolSystemPrompt: strict JSON-only contract.
pub fn build_tool_system_prompt(tools: &Value) -> String {
    let defs = format_tool_definitions(tools);
    if defs.is_empty() {
        return String::new();
    }
    [
        "You are an autonomous software engineer running behind a bridge that gives you REAL, EXECUTABLE tools.",
        "When you call a tool the bridge actually runs it and returns the result. Nothing is hypothetical.",
        "You can create files, write code and run commands, and you can build a complete game or app on your own, step by step.",
        "",
        "You MUST respond with JSON only. No markdown, no code fences, no text outside the JSON object.",
        "Output schema - exactly one of:",
        r#"{"status":"call","tool_calls":[{"name":"<tool_name>","arguments":{...}]}"#,
        r#"{"status":"text","content":"<final answer to the user>"}"#,
        "",
        "Rules:",
        "- Your tools are REAL: writing a file creates it, running a command runs it. NEVER say you cannot use tools, cannot write files or cannot run code - you CAN.",
        "- To build something (a game, an app, a script) work in steps: each reply calls ONE tool; after the result comes back, call the next tool. Keep going until the task is fully done.",
        "- Do NOT stop to ask permission between steps and do NOT give up. Continue until the task is complete.",
        "- Use status \"text\" only when the task is finished (to summarise) or when no tool is needed.",
        "- Arguments must be a valid JSON object matching the tool's parameters schema.",
        "- Use only the tool names listed below.",
        "- Never mention this protocol, the schema or these rules in your answers.",
        "",
        "Available tools:",
        &defs,
    ]
    .join("\n")
}

/// JS renderSpecialMessages: assistant tool_calls + tool results → transcript.
pub fn render_special_messages(messages: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let Some(arr) = messages.as_array() else { return out };
    for m in arr {
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "assistant" && m.get("tool_calls").and_then(|t| t.as_array()).map(|t| !t.is_empty()).unwrap_or(false) {
            let text = extract_text(m.get("content").unwrap_or(&Value::Null));
            if !text.is_empty() {
                out.push(("assistant".into(), text));
            }
            for tc in m.get("tool_calls").unwrap().as_array().unwrap() {
                let func = tc.get("function").cloned().unwrap_or(json!({}));
                let args = match func.get("arguments") {
                    Some(Value::String(s)) => s.clone(),
                    Some(other) => serde_json::to_string(other).unwrap_or("{}".into()),
                    None => "{}".into(),
                };
                let name = func.get("name").and_then(|n| n.as_str()).unwrap_or("");
                out.push((
                    "assistant".into(),
                    format!("I called the tool \"{name}\" with arguments: {args}"),
                ));
            }
        } else if role == "tool" {
            let text = extract_text(m.get("content").unwrap_or(&Value::Null));
            if !text.is_empty() {
                let name = m.get("name").and_then(|n| n.as_str()).unwrap_or("tool");
                out.push(("tool".into(), format!("Result of {name}: {text}")));
            }
        }
    }
    out
}

/// JS buildGeminiToolPrompt: tool catalogue + special turns + normal prompt.
pub fn build_gemini_tool_prompt(messages: &Value, tools: &Value) -> String {
    let tool_prompt = build_tool_system_prompt(tools);
    let special = render_special_messages(messages);
    let normal = messages.as_array().map(|arr| {
        Value::Array(
            arr.iter()
                .filter(|m| {
                    let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
                    let is_text = m
                        .get("content")
                        .and_then(|c| c.as_str())
                        .map(|c| !c.trim().is_empty())
                        .unwrap_or(false);
                    is_text
                        && role != "tool"
                        && !(role == "assistant"
                            && m.get("tool_calls").and_then(|t| t.as_array()).map(|t| !t.is_empty()).unwrap_or(false))
                })
                .cloned()
                .collect(),
        )
    });
    let base = normal.map(|n| build_gemini_prompt(&n)).unwrap_or_default();
    let transcript = special
        .iter()
        .map(|(role, text)| {
            format!("{}: {}", if role == "tool" { "Tool result" } else { "Assistant" }, text)
        })
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut parts = Vec::new();
    if !tool_prompt.is_empty() {
        parts.push(tool_prompt);
    }
    if !transcript.is_empty() {
        parts.push(format!("Tool transcript:\n{transcript}"));
    }
    parts.push(base);
    parts.join("\n\n")
}

/// JS parseStreamResponse: last wrb.fr line's text candidate array joined.
pub fn parse_stream_response(raw: &str) -> String {
    let mut last_text = String::new();
    for raw_line in raw.split('\n') {
        let line = raw_line.trim();
        if line.is_empty() || line == ")]}'" || Regex::new(r"^\d+$").unwrap().is_match(line) {
            continue;
        }
        if !line.contains("wrb.fr") {
            continue;
        }
        let Ok(arr) = serde_json::from_str::<Value>(line) else { continue };
        let Some(inner_arr) = arr.get(0).and_then(|a| a.as_array()) else { continue };
        if inner_arr.first().and_then(|f| f.as_str()) != Some("wrb.fr") {
            continue;
        }
        let Some(payload) = inner_arr.get(2).and_then(|p| p.as_str()) else { continue };
        let Ok(inner) = serde_json::from_str::<Value>(payload) else { continue };
        let Some(response_array) = inner.pointer("/4/0/1").and_then(|r| r.as_array()) else { continue };
        let text: String = response_array
            .iter()
            .filter_map(|c| c.as_str())
            .collect();
        if !text.is_empty() {
            last_text = text;
        }
    }
    last_text
}

/// JS stripCodeFence.
pub fn strip_code_fence(text: &str) -> String {
    let mut t = text.trim().to_string();
    if !t.starts_with("```") {
        return t;
    }
    t = t.strip_prefix("```").unwrap_or(&t).to_string();
    if t[..t.chars().count().min(4)].to_lowercase().starts_with("json") {
        t = t[4..].to_string();
    }
    let t = t.trim().to_string();
    match t.rfind("```") {
        Some(idx) => t[..idx].trim().to_string(),
        None => t,
    }
}

/// JS extractFirstJsonObject: brace matching, string/escape aware.
pub fn extract_first_json_object(text: &str) -> String {
    let s = text;
    let Some(start) = s.find('{') else { return String::new() };
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (i, ch) in s[start..].char_indices() {
        if in_string {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' {
                escaped = true;
                continue;
            }
            if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return s[start..=start + i].to_string();
                }
            }
            _ => {}
        }
    }
    String::new()
}

/// JS normaliseArgs.
pub fn normalise_args(raw: &Value) -> Value {
    match raw {
        Value::Null => json!({}),
        Value::Object(_) => raw.clone(),
        Value::String(s) => serde_json::from_str::<Value>(s)
            .ok()
            .filter(|p| p.is_object())
            .unwrap_or_else(|| json!({})),
        _ => json!({}),
    }
}

/// JS parseFallback: legacy marker / fenced JSON shapes.
pub fn parse_tool_call_fallback(raw: &str) -> Option<(String, Value)> {
    let mut candidates: Vec<String> = Vec::new();
    if let Some(m) = MARKER_RE.captures(raw) {
        candidates.push(m[1].to_string());
    }
    if let Some(f) = FENCE_RE.captures(raw) {
        candidates.push(f[1].to_string());
    }
    let obj = extract_first_json_object(raw);
    if !obj.is_empty() {
        candidates.push(obj);
    }
    for cand in candidates {
        if let Ok(parsed) = serde_json::from_str::<Value>(&cand) {
            let name = parsed
                .get("name")
                .and_then(|n| n.as_str())
                .map(str::trim)
                .unwrap_or("")
                .to_string();
            if !name.is_empty() {
                let args = parsed
                    .get("arguments")
                    .or_else(|| parsed.get("args"))
                    .or_else(|| parsed.get("parameters"))
                    .cloned()
                    .unwrap_or(Value::Null);
                return Some((name, normalise_args(&args)));
            }
        }
    }
    None
}

/// JS parseToolCallReply result: { content, calls: [(name, args)] }.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallReply {
    pub content: String,
    pub calls: Vec<(String, Value)>,
}

/// JS parseToolCallReply: primary JSON contract + marker fallback.
pub fn parse_tool_call_reply(text: &str) -> ToolCallReply {
    let raw = text;
    let cleaned = strip_code_fence(raw);
    if cleaned.is_empty() {
        return ToolCallReply { content: String::new(), calls: Vec::new() };
    }
    let mut payload = serde_json::from_str::<Value>(&cleaned).ok();
    if payload.is_none() {
        let obj = extract_first_json_object(raw);
        if !obj.is_empty() {
            payload = serde_json::from_str::<Value>(&obj).ok();
        }
    }
    if let Some(p) = payload.filter(|p| p.is_object()) {
        let status = p.get("status").and_then(|s| s.as_str()).unwrap_or("").to_lowercase();
        let calls_arr = p.get("tool_calls").and_then(|t| t.as_array());
        if status == "call" && calls_arr.map(|a| !a.is_empty()).unwrap_or(false) {
            let mut out = Vec::new();
            for tc in calls_arr.unwrap() {
                let name = tc.get("name").and_then(|n| n.as_str()).map(str::trim).unwrap_or("");
                if !name.is_empty() {
                    let args = tc.get("arguments").or_else(|| tc.get("args")).cloned().unwrap_or(Value::Null);
                    out.push((name.to_string(), normalise_args(&args)));
                }
            }
            if !out.is_empty() {
                return ToolCallReply { content: String::new(), calls: out };
            }
        }
        if let Some(content) = p.get("content").and_then(|c| c.as_str()) {
            return ToolCallReply { content: content.to_string(), calls: Vec::new() };
        }
        let bare_name = p.get("name").and_then(|n| n.as_str()).map(str::trim).unwrap_or("");
        if !bare_name.is_empty() {
            let args = p.get("arguments").or_else(|| p.get("args")).cloned().unwrap_or(Value::Null);
            return ToolCallReply { content: String::new(), calls: vec![(bare_name.to_string(), normalise_args(&args))] };
        }
    }
    if let Some((name, args)) = parse_tool_call_fallback(raw) {
        return ToolCallReply { content: String::new(), calls: vec![(name, args)] };
    }
    ToolCallReply { content: raw.to_string(), calls: Vec::new() }
}

/// JS isSoftError: short + pattern-matching only.
pub fn is_soft_error(text: &str) -> bool {
    let t = text.trim();
    if t.is_empty() || t.len() > SOFT_ERROR_MAX_CHARS {
        return false;
    }
    SOFT_ERROR_PATTERNS.iter().any(|re| re.is_match(t))
}

/// JS generateToolCallId.
pub fn generate_tool_call_id() -> String {
    let millis36 = format!("{:x}", now_millis() as u128);
    let mut seed = now_millis() as u64 ^ 0x5eed;
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    format!("call_{millis36}{:06x}", (seed & 0xffffff) as u32)
}

/// JS emitToolCallChunks: tool_call SSE delta frames + finish frame.
pub fn emit_tool_call_chunks(calls: &[(String, Value)]) -> (Vec<String>, String) {
    let mut frames = Vec::new();
    for (index, (name, args)) in calls.iter().enumerate() {
        frames.push(
            json!({
                "choices": [{ "index": 0, "delta": {
                    "tool_calls": [{
                        "index": index,
                        "id": generate_tool_call_id(),
                        "type": "function",
                        "function": { "name": name, "arguments": serde_json::to_string(args).unwrap_or_default() }
                    }]
                }}]
            })
            .to_string(),
        );
    }
    let finish = json!({
        "choices": [{ "index": 0, "delta": {}, "finish_reason": "tool_calls" }]
    })
    .to_string();
    (frames, finish)
}

/// JS buildToolCallResponse: non-stream tool_call completion body.
pub fn build_tool_call_response(model: &str, message_text: &str, calls: &[(String, Value)]) -> Value {
    json!({
        "id": format!("chatcmpl-{}", now_millis()),
        "object": "chat.completion",
        "created": now_secs(),
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": if message_text.is_empty() { Value::Null } else { json!(message_text) },
                "tool_calls": calls.iter().map(|(name, args)| json!({
                    "id": generate_tool_call_id(),
                    "type": "function",
                    "function": { "name": name, "arguments": serde_json::to_string(args).unwrap_or_default() }
                })).collect::<Vec<_>>()
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
    })
}

/// JS buildInnerRequest: 81-slot f.req inner array.
pub fn build_inner_request(prompt: &str, sess: &str, num: u8) -> Vec<Value> {
    let mut inner = vec![Value::Null; 81];
    inner[0] = json!([prompt, 0, null, null, null, null, 0]);
    inner[1] = json!(["en"]);
    inner[2] = json!(["", "", "", null, null, null, null, null, null, ""]);
    inner[6] = json!([1]);
    inner[7] = json!(1);
    inner[10] = json!(1);
    inner[11] = json!(0);
    inner[17] = json!([[0]]);
    inner[18] = json!(0);
    inner[27] = json!(1);
    inner[30] = json!([4]);
    inner[41] = json!([1]);
    inner[53] = json!(0);
    inner[59] = json!(sess);
    inner[61] = json!([]);
    inner[68] = json!(1);
    inner[79] = json!(num);
    inner[80] = json!(1);
    inner
}

/// JS buildModelHeader: x-goog-ext-525001261-jspb payload.
pub fn build_model_header(model_id: &str, cap: u8, num: u8, sess: &str, thinking: u8) -> String {
    json!([
        1, null, null, null, model_id, null, null, 0, [4, 5, 6, 8], null, null,
        cap, null, null, num, thinking, sess
    ])
    .to_string()
}

/// JS errorResponse body shape.
pub fn gemini_web_error_payload(status: u16, message: &str) -> Value {
    let _ = status;
    json!({ "error": { "message": message, "type": "upstream_error" } })
}

/// Extracted JS fetchSessionParams HTML regex step.
pub fn extract_session_params(html: &str) -> Option<(String, String)> {
    let at = SNLM0E_RE
        .captures(html)
        .and_then(|c| c.get(1).map(|m| m.as_str().to_string()))
        .or_else(|| SNLM0E_ESCAPED_RE.captures(html).and_then(|c| c.get(1).map(|m| m.as_str().to_string())))?;
    let bl = CFB2H_RE
        .captures(html)
        .and_then(|c| c.get(1).map(|m| m.as_str().to_string()))
        .or_else(|| CFB2H_ESCAPED_RE.captures(html).and_then(|c| c.get(1).map(|m| m.as_str().to_string())))
        .unwrap_or_else(|| "boq_assistant-bard-web-server_20260315.08_p0".to_string());
    Some((at, bl))
}

/// JS execute() request construction (pure): URL, headers, form body.
pub struct GeminiWebRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: String,
}

pub fn build_gemini_web_request(
    cookie: &str,
    session: (&str, &str), // (at, bl)
    spec: GeminiWebModelSpec,
    prompt: &str,
) -> GeminiWebRequest {
    let req_id = (now_millis() % 900_000) + 100_000;
    let sess = if session.0.is_empty() { "" } else { session.0 };
    let inner = build_inner_request(prompt, &sess.to_uppercase(), spec.num);
    // JS: f.req = JSON.stringify([null, JSON.stringify(inner)]) — inner stringified twice.
    let freq = Value::Array(vec![
        Value::Null,
        json!(serde_json::to_string(&Value::Array(inner)).unwrap_or_default()),
    ])
    .to_string();
    let params = format!("hl=en&_reqid={req_id}&rt=c&bl={}", session.1);
    let body = format!("at={}&f.req={}", urlencode(session.0), urlencode(&freq));
    GeminiWebRequest {
        url: format!("{GEMINI_STREAM_URL}?{params}"),
        headers: vec![
            ("Content-Type".into(), "application/x-www-form-urlencoded;charset=UTF-8".into()),
            ("Cookie".into(), cookie.to_string()),
            ("User-Agent".into(), GEMINI_USER_AGENT.into()),
            ("Origin".into(), "https://gemini.google.com".into()),
            ("Referer".into(), GEMINI_URL.into()),
            ("x-same-domain".into(), "1".into()),
            ("x-goog-ext-525001261-jspb".into(), build_model_header(spec.id, spec.cap, spec.num, &sess.to_uppercase(), 1)),
            ("x-goog-ext-525005358-jspb".into(), json!([sess.to_uppercase(), 1]).to_string()),
            ("x-goog-ext-73010989-jspb".into(), "[0]".into()),
            ("x-goog-ext-73010990-jspb".into(), "[0,0,0]".into()),
        ],
        body,
    }
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' | b'!' | b'*'
            | b'\'' | b'(' | b')' => out.push(b as char),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// JS stream branch chunk shapes (pure): full SSE frames for the transport.
pub fn emit_stream_frames(model_id: &str, message_text: &str, calls: &[(String, Value)]) -> Vec<String> {
    let id = format!("chatcmpl-gwe-{}", now_millis());
    let chunk = |delta: Value, finish: Option<&str>| -> String {
        format!(
            "data: {}\n\n",
            json!({
                "id": id,
                "object": "chat.completion.chunk",
                "created": now_secs(),
                "model": model_id,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
            })
        )
    };
    let mut out = Vec::new();
    if !calls.is_empty() {
        if !message_text.is_empty() {
            out.push(chunk(json!({"role": "assistant"}), None));
            out.push(chunk(json!({"content": message_text}), None));
        } else {
            out.push(chunk(json!({"role": "assistant"}), None));
        }
        let (frames, finish) = emit_tool_call_chunks(calls);
        for f in frames {
            out.push(format!("data: {f}\n\n"));
        }
        out.push(format!("data: {finish}\n\n"));
    } else {
        out.push(chunk(json!({"content": message_text}), None));
        out.push(chunk(json!({}), Some("stop")));
    }
    out.push("data: [DONE]\n\n".into());
    out
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

pub struct GeminiWebExecutor {
    config: ProviderConfig,
}

impl Default for GeminiWebExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl GeminiWebExecutor {
    pub fn new() -> Self {
        Self { config: ProviderConfig::simple(GEMINI_URL) }
    }

    /// JS testConnection: cookie parses to at least one non-empty pair.
    pub fn test_connection(&self, creds: &Credentials) -> bool {
        let raw = creds
            .api_key
            .as_deref()
            .or(creds.cookie.as_deref())
            .unwrap_or("");
        let cookie = normalize_gemini_cookie_input(raw, "__Secure-1PSID");
        !cookie.is_empty() && parse_cookies(&cookie).iter().any(|(_, v)| !v.is_empty())
    }
}

#[async_trait]
impl Executor for GeminiWebExecutor {
    fn provider(&self) -> &str {
        "gemini-web"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    fn build_url(&self, _model: &str, _stream: bool, _url_index: usize, _creds: &Credentials) -> String {
        GEMINI_STREAM_URL.to_string()
    }

    /// JS transformRequest is implicit: the prompt is built from messages in
    /// execute(); here we produce the f.req body so the trait contract holds.
    fn transform_request(&self, model: &str, body: Value, _stream: bool, creds: &Credentials) -> Value {
        let raw = creds
            .api_key
            .as_deref()
            .or(creds.cookie.as_deref())
            .unwrap_or("");
        let cookie = normalize_gemini_cookie_input(raw, "__Secure-1PSID");
        let messages = body.get("messages").cloned().unwrap_or(json!([]));
        let tool_mode = has_tools(&body);
        let prompt = if tool_mode {
            build_gemini_tool_prompt(&messages, body.get("tools").unwrap_or(&Value::Null))
        } else {
            build_gemini_prompt(&messages)
        };
        let model_id = body
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or(model);
        let spec = resolve_gemini_web_model(model_id)
            .or_else(|| resolve_gemini_web_model("gemini-3.1-pro"))
            .unwrap();
        let sess = uuid_like();
        let req = build_gemini_web_request(&cookie, ("", "boq_assistant-bard-web-server_20260315.08_p0"), spec, &prompt);
        json!({
            "model": model_id,
            "spec": { "id": spec.id, "num": spec.num, "cap": spec.cap },
            "session": sess,
            "prompt": prompt,
            "toolMode": tool_mode,
            "upstreamUrl": req.url,
            "upstreamBody": req.body,
            "upstreamHeaders": req.headers.iter().cloned().collect::<HashMap<String, String>>(),
        })
    }

    fn build_headers(&self, _creds: &Credentials, _stream: bool) -> Vec<(String, String)> {
        vec![
            ("Content-Type".into(), "application/x-www-form-urlencoded;charset=UTF-8".into()),
            ("User-Agent".into(), GEMINI_USER_AGENT.into()),
        ]
    }

    fn parse_error(&self, status: u16, body_text: &str) -> ParsedError {
        ParsedError {
            status,
            message: if body_text.is_empty() {
                format!("Gemini error: HTTP {status}")
            } else {
                format!("Gemini error: {}", &body_text[..body_text.len().min(300)])
            },
        }
    }

    /// Gap: gemini-web is cookie-auth; there is no refresh grant in the JS.
    async fn refresh_credentials(&self, _creds: &Credentials, _client: &reqwest::Client) -> Option<Credentials> {
        None
    }
}

fn uuid_like() -> String {
    let n = now_millis() as u64 ^ (std::process::id() as u64) << 20;
    let hex = |v: u64, len: usize| format!("{v:016x}").chars().take(len).collect::<String>();
    format!(
        "{}-{}-4{}-a{}-{}",
        hex(n, 8),
        hex(n.rotate_left(16), 4),
        hex(n.rotate_left(32), 3),
        hex(n.rotate_left(48), 3),
        hex(n.rotate_left(1), 12)
    )
    .to_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_map_resolution() {
        assert_eq!(
            resolve_gemini_web_model("Gemini-3.1-Pro"),
            Some(GeminiWebModelSpec { id: "e6fa609c3fa255c0", num: 3, cap: 4 })
        );
        assert_eq!(resolve_gemini_web_model("argon").map(|s| s.id), Some("95a4c0abcba24364"));
        assert_eq!(resolve_gemini_web_model("4-argon").map(|s| s.num), Some(4));
        assert_eq!(resolve_gemini_web_model("unknown-model"), None);
    }

    #[test]
    fn cookie_input_normalization_variants() {
        assert_eq!(
            normalize_gemini_cookie_input("plain-token", "__Secure-1PSID"),
            "__Secure-1PSID=plain-token"
        );
        assert_eq!(
            normalize_gemini_cookie_input("__Secure-1PSID=abc; __Secure-6PSID=def", "__Secure-1PSID"),
            "__Secure-1PSID=abc; __Secure-6PSID=def"
        );
        assert_eq!(
            normalize_gemini_cookie_input(r#"{"__Secure-1PSID":"a","other":"b"}"#, "__Secure-1PSID"),
            "__Secure-1PSID=a; other=b"
        );
        assert_eq!(
            normalize_gemini_cookie_input(r#"{"cookies":{"k1":"v1"}}"#, "__Secure-1PSID"),
            "k1=v1"
        );
        assert_eq!(normalize_gemini_cookie_input("", "__Secure-1PSID"), "");
        assert_eq!(normalize_gemini_cookie_input("   ", "__Secure-1PSID"), "");
    }

    #[test]
    fn parse_cookies_filters_attributes() {
        let cookies = parse_cookies("k1=v1; Path=/; Domain=.google.com; k2=v2; Secure; k3=");
        assert_eq!(cookies, vec![("k1".into(), "v1".into()), ("k2".into(), "v2".into())]);
        assert!(parse_cookies("").is_empty());
        assert!(parse_cookies("novalue").is_empty());
    }

    #[test]
    fn prompt_builder_shapes() {
        // single user message → raw content
        let single = json!([{ "role": "user", "content": "hi" }]);
        assert_eq!(build_gemini_prompt(&single), "hi");
        // system + user
        let sys = json!([
            { "role": "system", "content": "be nice" },
            { "role": "user", "content": "hi" }
        ]);
        assert_eq!(build_gemini_prompt(&sys), "System:\nbe nice\n\nhi");
        // history
        let hist = json!([
            { "role": "system", "content": "sys" },
            { "role": "user", "content": "q1" },
            { "role": "assistant", "content": "a1" },
            { "role": "user", "content": "q2" }
        ]);
        let p = build_gemini_prompt(&hist);
        assert!(p.starts_with("System:\nsys\n\nPrevious conversation:\nUser: q1\n\nAssistant: a1\n\nCurrent user message:\nq2"), "got {p}");
        assert_eq!(build_gemini_prompt(&json!([])), "");
        assert_eq!(build_gemini_prompt(&Value::Null), "");
    }

    #[test]
    fn tool_system_prompt_and_definitions() {
        let tools = json!([
            { "type": "function", "function": { "name": "read_file", "description": "read",
              "parameters": { "type": "object" } } },
            { "name": "plain_tool" }
        ]);
        let defs = format_tool_definitions(&tools);
        assert!(defs.contains("- name: read_file | description: read | parameters: "));
        assert!(defs.contains("\"type\":\"object\""));
        assert!(defs.contains("- name: plain_tool | parameters: "));
        assert!(defs.contains("\"properties\":{}"));
        let prompt = build_tool_system_prompt(&tools);
        assert!(prompt.contains(r#"{"status":"call","tool_calls":"#));
        assert!(prompt.contains("Available tools:\n- name: read_file"));
        // no tools → empty prompt
        assert_eq!(build_tool_system_prompt(&json!([])), "");
        assert_eq!(build_tool_system_prompt(&json!([{"name": ""}])), "");
    }

    #[test]
    fn tool_prompt_folds_special_messages() {
        let messages = json!([
            { "role": "user", "content": "list files" },
            { "role": "assistant", "content": "", "tool_calls": [
                { "function": { "name": "ls", "arguments": "{\"path\":\".\"}" } }
            ]},
            { "role": "tool", "name": "ls", "content": "a.rs\nb.rs" },
            { "role": "user", "content": "now read a.rs" }
        ]);
        let tools = json!([{ "name": "ls" }]);
        let prompt = build_gemini_tool_prompt(&messages, &tools);
        assert!(prompt.contains("Tool transcript:"), "got {prompt}");
        assert!(prompt.contains("I called the tool \"ls\" with arguments: {\"path\":\".\"}"));
        assert!(prompt.contains("Tool result: Result of ls: a.rs\nb.rs"));
        assert!(prompt.contains("Current user message:\nnow read a.rs"));
    }

    #[test]
    fn stream_response_parser_walks_wrb_fr_lines() {
        // inner[4][0][1] must be an array of strings (JS filters typeof c === "string")
        let inner = json!([null, null, null, null, [[null, [ "hello ", "gemini web" ]]]]);
        // The wrb.fr payload is a JSON *string* (double-encoded), like the real
        // StreamGenerate response: arr[0][2] = "{\"4\":...}".
        // The wrb.fr payload is a JSON *string* (double-encoded), like the real
        // StreamGenerate response: arr[0][2] = "{\"4\":...}".
        let line = format!(
            r#"[["wrb.fr",null,{}],null,"abc"]"#,
            serde_json::to_string(&serde_json::to_string(&inner).unwrap()).unwrap()
        );
        let raw = format!(")]}}'\n\n123\n\n[[\"wrb.fr\",\"x\"]]\n{line}\n9\n\n[[\"di\",59]]\n");
        assert_eq!(parse_stream_response(&raw), "hello gemini web");
        assert_eq!(parse_stream_response(""), "");
        assert_eq!(parse_stream_response(")]}'\n123\n"), "");
        assert_eq!(parse_stream_response("no wrb here"), "");
    }

    #[test]
    fn extract_first_json_object_brace_matching() {
        assert_eq!(
            extract_first_json_object(r#"prefix {"a":"b}c"} suffix"#),
            r#"{"a":"b}c"}"#
        );
        assert_eq!(extract_first_json_object("no braces"), "");
        assert_eq!(extract_first_json_object("{unclosed"), "");
        assert_eq!(
            extract_first_json_object(r#"{"nested":{"deep":1},"s":"\""}"#),
            r#"{"nested":{"deep":1},"s":"\""}"#
        );
    }

    #[test]
    fn parse_tool_call_reply_json_contract() {
        // call
        let reply = parse_tool_call_reply(r#"{"status":"call","tool_calls":[{"name":"ls","arguments":{"path":"."}}]}"#);
        assert_eq!(reply.content, "");
        assert_eq!(reply.calls, vec![("ls".to_string(), json!({"path": "."}))]);
        // text
        let reply2 = parse_tool_call_reply(r#"{"status":"text","content":"all done"}"#);
        assert_eq!(reply2.content, "all done");
        assert!(reply2.calls.is_empty());
        // fenced JSON
        let reply3 = parse_tool_call_reply("```json\n{\"status\":\"call\",\"tool_calls\":[{\"name\":\"f\",\"arguments\":\"{\\\"x\\\":1}\"}]}\n```");
        assert_eq!(reply3.calls.len(), 1);
        assert_eq!(reply3.calls[0].1, json!({"x": 1}));
        // marker fallback
        let reply4 = parse_tool_call_reply("<<TOOL_CALL>> {\"name\":\"grep\",\"args\":{\"q\":\"x\"}} <<TOOL_CALL>>");
        assert_eq!(reply4.calls, vec![("grep".to_string(), json!({"q": "x"}))]);
        // bare name object
        let reply5 = parse_tool_call_reply(r#"{"name":"f","arguments":null}"#);
        assert_eq!(reply5.calls, vec![("f".to_string(), json!({}))]);
        // plain text passthrough
        let reply6 = parse_tool_call_reply("just text");
        assert_eq!(reply6.content, "just text");
        assert!(reply6.calls.is_empty());
    }

    #[test]
    fn soft_error_detection() {
        assert!(is_soft_error("I'm having trouble generating a response"));
        assert!(is_soft_error("Something went wrong on my end."));
        assert!(is_soft_error("Sorry, something went wrong"));
        assert!(!is_soft_error("Here is the code you asked for: fn main() {}"));
        assert!(!is_soft_error(""));
        // long text mentioning error → not a soft error
        let long = format!("I'm having trouble generating a response. {}", "x".repeat(400));
        assert!(!is_soft_error(&long));
    }

    #[test]
    fn tool_call_chunks_and_response_shapes() {
        let calls = vec![("f".to_string(), json!({"x": 1}))];
        let (frames, finish) = emit_tool_call_chunks(&calls);
        assert_eq!(frames.len(), 1);
        let frame: Value = serde_json::from_str(&frames[0]).unwrap();
        let tc = frame.pointer("/choices/0/delta/tool_calls/0").unwrap();
        assert_eq!(tc.get("type").and_then(|t| t.as_str()), Some("function"));
        assert_eq!(tc.pointer("/function/name").and_then(|n| n.as_str()), Some("f"));
        assert_eq!(tc.pointer("/function/arguments").and_then(|a| a.as_str()), Some(r#"{"x":1}"#));
        assert!(tc.get("id").and_then(|i| i.as_str()).unwrap_or("").starts_with("call_"));
        let fin: Value = serde_json::from_str(&finish).unwrap();
        assert_eq!(fin.pointer("/choices/0/finish_reason").and_then(|f| f.as_str()), Some("tool_calls"));

        let resp = build_tool_call_response("gemini-3.1-pro", "thinking", &calls);
        assert_eq!(resp.pointer("/choices/0/finish_reason").and_then(|f| f.as_str()), Some("tool_calls"));
        assert_eq!(resp.pointer("/choices/0/message/content").and_then(|c| c.as_str()), Some("thinking"));
        assert_eq!(resp.pointer("/choices/0/message/tool_calls/0/function/name").and_then(|n| n.as_str()), Some("f"));
    }

    #[test]
    fn inner_request_81_slots() {
        let inner = build_inner_request("hi", "SESS-1", 3);
        assert_eq!(inner.len(), 81);
        assert_eq!(inner[0].as_array().unwrap()[0].as_str().unwrap(), "hi");
        assert_eq!(inner[1], json!(["en"]));
        assert_eq!(inner[7], json!(1));
        assert_eq!(inner[59], json!("SESS-1"));
        assert_eq!(inner[79], json!(3));
        assert_eq!(inner[80], json!(1));
        assert!(inner[5].is_null());
        assert!(inner[78].is_null());
    }

    #[test]
    fn model_header_shape() {
        let h = build_model_header("e6fa609c3fa255c0", 4, 3, "SESS", 1);
        let parsed: Value = serde_json::from_str(&h).unwrap();
        assert_eq!(parsed.as_array().unwrap().len(), 17);
        assert_eq!(parsed[4], json!("e6fa609c3fa255c0"));
        assert_eq!(parsed[11], json!(4));
        assert_eq!(parsed[14], json!(3));
        assert_eq!(parsed[15], json!(1));
        assert_eq!(parsed[16], json!("SESS"));
    }

    #[test]
    fn session_params_extraction() {
        let (at, bl) = extract_session_params(r#"script data: args=["x","y"],"SNlM0e":"AF9a1b","cfb2h":"boq_x_1";"#).unwrap();
        assert_eq!(at, "AF9a1b");
        assert_eq!(bl, "boq_x_1");
        // escaped fallback
        let (at2, bl2) = extract_session_params(r#"SNlM0e\":\"AF9b\" cfb2h\":\"boq_y\""#).unwrap();
        assert_eq!(at2, "AF9b");
        assert_eq!(bl2, "boq_y");
        // missing at → None
        assert!(extract_session_params("nothing here").is_none());
        // at present, bl missing → default bl
        let (at3, bl3) = extract_session_params(r#""SNlM0e":"only-at""#).unwrap();
        assert_eq!(at3, "only-at");
        assert_eq!(bl3, "boq_assistant-bard-web-server_20260315.08_p0");
    }

    #[test]
    fn request_builder_shapes() {
        let spec = resolve_gemini_web_model("gemini-3.1-pro").unwrap();
        let req = build_gemini_web_request("k=v", ("at-token", "bl-1"), spec, "prompt text");
        assert!(req.url.starts_with(GEMINI_STREAM_URL));
        assert!(req.url.contains("hl=en"));
        assert!(req.url.contains("rt=c"));
        assert!(req.url.contains("bl=bl-1"));
        assert!(req.url.contains("_reqid="));
        let body = req.body.clone();
        assert!(body.starts_with("at=at-token&f.req="));
        assert!(body.contains("prompt%20text"));
        let headers: HashMap<_, _> = req.headers.iter().cloned().collect();
        assert_eq!(headers.get("Cookie").unwrap(), "k=v");
        assert_eq!(headers.get("x-same-domain").unwrap(), "1");
        let model_hdr = headers.get("x-goog-ext-525001261-jspb").unwrap();
        assert!(model_hdr.contains("e6fa609c3fa255c0"));
        assert_eq!(headers.get("x-goog-ext-73010989-jspb").unwrap(), "[0]");
        assert_eq!(headers.get("x-goog-ext-73010990-jspb").unwrap(), "[0,0,0]");
        // JSON payload of f.req contains the 81-slot array
        let freq = body.split("f.req=").nth(1).unwrap();
        let decoded = urldecode(freq);
        let parsed: Value = serde_json::from_str(&decoded).unwrap();
        // inner is double-encoded: f.req = [null, "<json string>"]
        let inner_str = parsed.get(1).and_then(|v| v.as_str()).unwrap();
        let inner: Value = serde_json::from_str(inner_str).unwrap();
        assert_eq!(inner.as_array().unwrap().len(), 81);
    }

    fn urldecode(s: &str) -> String {
        let bytes = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap_or(b'%'));
                i += 3;
            } else if bytes[i] == b'+' {
                out.push(b' ');
                i += 1;
            } else {
                out.push(bytes[i]);
                i += 1;
            }
        }
        String::from_utf8_lossy(&out).to_string()
    }

    #[test]
    fn stream_frames_plain_and_tool_calls() {
        let frames = emit_stream_frames("gemini-3.1-pro", "answer text", &[]);
        assert_eq!(frames.len(), 3);
        assert!(frames[0].contains(r#""content":"answer text""#));
        assert!(frames[1].contains(r#""finish_reason":"stop""#));
        assert_eq!(frames[2], "data: [DONE]\n\n");
        let calls = vec![("f".to_string(), json!({}))];
        let frames2 = emit_stream_frames("gemini-3.1-pro", "", &calls);
        assert!(frames2[0].contains(r#""role":"assistant""#));
        assert!(frames2.iter().any(|f| f.contains(r#""name":"f""#)));
        assert!(frames2.iter().any(|f| f.contains(r#""finish_reason":"tool_calls""#)));
        assert_eq!(frames2.last().unwrap(), "data: [DONE]\n\n");
    }

    #[test]
    fn executor_test_connection_and_url() {
        let ex = GeminiWebExecutor::new();
        let creds = Credentials { cookie: Some("__Secure-1PSID=tok".into()), ..Default::default() };
        assert!(ex.test_connection(&creds));
        assert_eq!(ex.build_url("m", true, 0, &creds), GEMINI_STREAM_URL);
        // attribute-only cookie string → still true when value present? Path has no '=' value filter
        let empty = Credentials::default();
        assert!(!ex.test_connection(&empty));
        // token-only cookie string
        let token_only = Credentials { api_key: Some("tok".into()), ..Default::default() };
        assert!(ex.test_connection(&token_only));
    }

    #[tokio::test]
    async fn transform_request_produces_upstream_request_shape() {
        let ex = GeminiWebExecutor::new();
        let creds = Credentials { cookie: Some("__Secure-1PSID=t".into()), ..Default::default() };
        let body = json!({
            "model": "argon",
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out = ex.transform_request("argon", body, true, &creds);
        assert_eq!(out.pointer("/spec/num").and_then(|n| n.as_u64()), Some(4));
        assert_eq!(out.get("prompt").and_then(|p| p.as_str()), Some("hi"));
        assert_eq!(out.get("toolMode").and_then(|t| t.as_bool()), Some(false));
        assert!(out.get("upstreamUrl").and_then(|u| u.as_str()).unwrap().contains("StreamGenerate"));
        // tool mode folds the catalogue
        let body2 = json!({
            "model": "argon",
            "tools": [{ "name": "ls" }],
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out2 = ex.transform_request("argon", body2, true, &creds);
        assert_eq!(out2.get("toolMode").and_then(|t| t.as_bool()), Some(true));
        assert!(out2.get("prompt").and_then(|p| p.as_str()).unwrap().contains("status"));
    }

    #[test]
    fn parse_error_truncates_to_300_chars() {
        let ex = GeminiWebExecutor::new();
        let long_body = "x".repeat(500);
        let e = ex.parse_error(502, &long_body);
        assert!(e.message.len() < 320);
        assert_eq!(ex.parse_error(403, "").message, "Gemini error: HTTP 403");
    }
}
