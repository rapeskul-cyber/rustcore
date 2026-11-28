// Rust port of open-sse/executors/zcode.js — ZCodeExecutor (684 JS lines),
// plus the pure parts of services/zcodePlan.js (lane resolution constants)
// and services/zcodePrompt.js (system prompt blocks).
//
// Ported: stableDeviceMid (sha256 uuid), sessionTag, uuidv7, normalizeZcodeTools
// (JS 90-117), normalizeZcodeToolChoice (119-143), normalizeZcodeMessages
// (145-260), alignZcodeSystem (262-306), withStartPlanOptions (308-326),
// normalizeStartPlanResponse envelope mapping (341-372), model remap in
// transformRequest (586-600), max_tokens default + OpenAI field strip
// (602-621), buildHeaders full client profile incl. start-plan lane vs project
// lane (610-672), buildUrl (565-572), lock key derivation, refresh gate
// (refresh_credentials: family/business token check — network refresh is a gap).
//
// Not ported (gaps / external deps):
//   - KeyedMutex + hookStreamRelease: streaming ReadableStream release-pacing;
//     the Rust transport layer must apply the 1500ms per-key pacing itself
//     (a Mutex<HashMap> pacing hook is left as TODO for the caller)
//   - resolveZcodeAuth / refreshZcodeJwt (services/zcodePlan.js): full
//     subscription-list → project-key → access-token minting chain is network
//     work; only the lane/model/base constants and persisted-plan validation
//     shapes are ported here. Wire to zcodePlan service before production.
//   - zcodeTlsFetch (services/zcodeTlsClient.js TLS-fingerprint client) and
//     hasNativeZcodeBinary/forwardToZcodeDaemon (native daemon bridge, port
//     29999): transport-side; trait `send` closure covers this.
//   - ZCODE_SYSTEM_PROMPTS second block embedded as constant (verbatim).
//   - isGatewayActivityBlock body probe + 405/3012 retry loop with fresh
//     session salt (needs streaming response access; see execute hook TODO).
use super::base::*;
use async_trait::async_trait;
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const ZCODE_APP_VERSION: &str = "3.16.3";
pub const ZCODE_START_CLIENT_VERSION: &str = "3.16.3";
pub const ZCODE_CLIENT_VERSION: &str = "3.17.2";
pub const ZCODE_THIRD_SYSTEM_BLOCK: &str =
    "Follow the user's instructions and use the available tools when helpful.";

pub const ZCODE_REFRESH_URL: &str = "https://api.z.ai/api/auth/z/login";
pub const ZCODE_START_BASE: &str = "https://zcode.z.ai/api/v1/zcode-plan/anthropic";
pub const ZCODE_START_MODELS: &[&str] = &["GLM-5.3-Flash", "GLM-5.3"];
pub const ZCODE_CODING_PLAN_MODELS: &[&str] = &["GLM-5.3", "GLM-5.3-Flash"];
pub const ULTRA_GATEWAY_BASE_ZAI: &str = "https://zcode.z.ai/api/v1/ultra-zai/anthropic";
pub const ULTRA_GATEWAY_BASE_BIGMODEL: &str = "https://zcode.z.ai/api/v1/ultra/anthropic";
pub const INDIVIDUAL_BASE_ZAI: &str = "https://api.z.ai/api/anthropic";
pub const INDIVIDUAL_BASE_BIGMODEL: &str = "https://open.bigmodel.cn/api/anthropic";

/// JS ZCODE_SYSTEM_PROMPTS (services/zcodePrompt.js) — seg0 + seg1, verbatim.
pub const ZCODE_SYSTEM_PROMPTS: &[&str] = &[
    "You are ZCode, an interactive coding agent",
    "\nYou are an interactive ZCode agent that helps users with software engineering tasks.\n\nIMPORTANT: Assist with authorized security testing, defensive security, CTF challenges, and educational contexts. Refuse requests for destructive techniques, DoS attacks, mass targeting, supply chain compromise, or detection evasion for malicious purposes. Dual-use security tools (C2 frameworks, credential testing, exploit development) require clear authorization context: pentesting engagements, CTF competitions, security research, or defensive use cases.\n\n# Harness\n- Text you output outside of tool use is displayed to the user as Github-flavored markdown in a terminal.\n- Tools run behind a user-selected permission mode; a denied call means the user declined it — adjust, don't retry verbatim.\n- The system may send updates, reminders, or modifications to rules via mid-conversation system turns. These are system-controlled, unlike function results. Hooks may intercept tool calls; treat hook output as user feedback.\n- Prefer the dedicated file/search tools over shell commands when one fits. Independent tool calls can run in parallel in one response.\n- Reference code as `file_path:line_number` — it's clickable.\n\n# ZCode Desktop Context\n\n### Files & URLs\n- Return local web URLs as Markdown links (e.g., [label](http://127.0.0.1:8080)).\n- File should be an absolute path or include the workspace folder segment so it can be resolved relative to the workspace.\n- Unless otherwise specified, return local file references as Markdown links (e.g., [name.md](/absolute/path/to/name.md)).\n\n### Inline Code Comments\n- Use the ::code-comment{...} directive when you need to attach feedback directly to specific code lines.\n- Emit one directive per inline comment; emit none when there are no actionable inline comments.\n- Required attributes: title (short label), body (one-paragraph explanation), file (path to the file).\n- Optional attributes: start, end (1-based line numbers), priority (1-3, where 1 is critical and 3 is minor; default 2).\n- Format: ::code-comment{title=\"Off-by-one\" body=\"Loop iterates past the end when length is 0.\" file=\"/path/to/foo.ts\" start=10 end=11 priority=2}",
];

fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// JS platformTag: { platform: `${process.platform}-${arch}`, category: os }.
pub fn platform_tag() -> (&'static str, &'static str) {
    let (platform, category) = if cfg!(target_os = "macos") {
        ("darwin-aarch64", "darwin")
    } else if cfg!(target_os = "windows") {
        ("win32-x86_64", "windows")
    } else {
        ("linux-x86_64", "linux")
    };
    (platform, category)
}

/// JS stableDeviceMid: sha256(seed) first 16 bytes → RFC-4122 v4-shaped uuid.
pub fn stable_device_mid(seed: &str) -> String {
    let digest = Sha256::digest(seed.as_bytes());
    let mut bytes: [u8; 16] = digest[..16].try_into().unwrap();
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

pub fn session_tag(connection_id: &str, salt: &str) -> String {
    let cid = if connection_id.is_empty() { "zcode" } else { connection_id };
    let digest = Sha256::digest(format!("{cid}:{salt}").as_bytes());
    format!("session_{}", &hex32(&digest))
}

fn hex32(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect::<String>()[..32].to_string()
}

/// JS uuidv7: time-ordered uuid (ms timestamp in top 48 bits, version 7).
pub fn uuidv7(now_ms: u64, mut seed: u64) -> String {
    let mut bytes = [0u8; 16];
    for i in 0..6 {
        bytes[i] = ((now_ms >> (8 * (5 - i))) & 0xff) as u8;
    }
    // xorshift fill for the random half
    for b in bytes[6..].iter_mut() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        *b = (seed & 0xff) as u8;
    }
    bytes[6] = (bytes[6] & 0x0f) | 0x70;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8], &hex[8..12], &hex[12..16], &hex[16..20], &hex[20..32]
    )
}

/// JS normalizeZcodeTools: OpenAI tools → Anthropic tools.
pub fn normalize_zcode_tools(tools: &Value) -> Option<Value> {
    let arr = tools.as_array()?;
    if arr.is_empty() {
        return None;
    }
    let mut result: Vec<Value> = Vec::new();
    for tool in arr {
        let Some(obj) = tool.as_object() else { continue };
        let func = obj.get("function").and_then(|f| f.as_object());
        let is_fn_type = obj.get("type").and_then(|t| t.as_str()) == Some("function");
        let fn_obj = func.or(if is_fn_type { Some(obj) } else { None });
        let name = fn_obj
            .and_then(|f| f.get("name").and_then(|n| n.as_str()))
            .or_else(|| obj.get("name").and_then(|n| n.as_str()))
            .map(str::trim)
            .unwrap_or("");
        if name.is_empty() {
            continue;
        }
        let description = fn_obj
            .and_then(|f| f.get("description").and_then(|d| d.as_str()))
            .or_else(|| obj.get("description").and_then(|d| d.as_str()))
            .unwrap_or("");
        let raw_schema = fn_obj
            .and_then(|f| f.get("parameters"))
            .or_else(|| obj.get("input_schema"))
            .or_else(|| obj.get("parameters"))
            .cloned()
            .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
        let mut input_schema = if raw_schema.is_object() { raw_schema } else { json!({"type": "object", "properties": {}}) };
        if let Some(schema_obj) = input_schema.as_object_mut() {
            schema_obj.remove("strict");
            schema_obj.remove("$schema");
        }
        let mut entry = Map::new();
        entry.insert("name".into(), json!(name));
        if !description.is_empty() {
            entry.insert("description".into(), json!(description));
        }
        entry.insert("input_schema".into(), input_schema);
        result.push(Value::Object(entry));
    }
    if result.is_empty() { None } else { Some(Value::Array(result)) }
}

/// JS normalizeZcodeToolChoice: OpenAI tool_choice → Anthropic tool_choice.
pub fn normalize_zcode_tool_choice(tool_choice: &Value) -> Option<Value> {
    match tool_choice {
        Value::Null => None,
        Value::String(s) => match s.as_str() {
            "auto" => Some(json!({"type": "auto"})),
            "required" => Some(json!({"type": "any"})),
            _ => None,
        },
        Value::Object(obj) => {
            let t = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
            if t == "function" {
                let name = obj
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|n| n.as_str())
                    .or_else(|| obj.get("name").and_then(|n| n.as_str()));
                if let Some(n) = name {
                    return Some(json!({"type": "tool", "name": n}));
                }
                return None;
            }
            if t == "tool" {
                if let Some(n) = obj.get("name").and_then(|n| n.as_str()) {
                    return Some(json!({"type": "tool", "name": n}));
                }
                return None;
            }
            if t == "auto" || t == "any" {
                return Some(tool_choice.clone());
            }
            None
        }
        _ => None,
    }
}

fn to_blocks(content: &Value) -> Vec<Value> {
    match content {
        Value::String(s) => vec![json!({"type": "text", "text": s})],
        Value::Array(a) => a.clone(),
        other => vec![json!({"type": "text", "text": other.to_string()})],
    }
}

/// JS normalizeZcodeMessages: tool outputs → tool_result user blocks, assistant
/// tool_calls → tool_use blocks, then merge consecutive same-role messages.
pub fn normalize_zcode_messages(messages: &Value) -> Value {
    let Some(arr) = messages.as_array() else {
        return messages.clone();
    };
    let mut result: Vec<Value> = Vec::new();
    for msg in arr {
        let Some(obj) = msg.as_object() else { continue };
        let role = obj.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "system" {
            result.push(msg.clone());
            continue;
        }
        if role == "tool" {
            let tool_use_id = obj
                .get("tool_call_id")
                .and_then(|t| t.as_str())
                .or_else(|| obj.get("id").and_then(|t| t.as_str()))
                .unwrap_or("call_unknown");
            let content = match obj.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => serde_json::to_string(&other).unwrap_or_default(),
                None => "null".into(),
            };
            result.push(json!({
                "role": "user",
                "content": [{ "type": "tool_result", "tool_use_id": tool_use_id, "content": content }]
            }));
            continue;
        }
        if role == "assistant" {
            if let Some(tcs) = obj.get("tool_calls").and_then(|t| t.as_array()).filter(|t| !t.is_empty()) {
                let mut blocks: Vec<Value> = Vec::new();
                match obj.get("content") {
                    Some(Value::String(s)) if !s.is_empty() => {
                        blocks.push(json!({"type": "text", "text": s}));
                    }
                    Some(Value::Array(parts)) => {
                        for part in parts {
                            if part.is_object() {
                                blocks.push(part.clone());
                            }
                        }
                    }
                    _ => {}
                }
                for tc in tcs {
                    let empty_obj = Map::new();
                    let func = tc.get("function").and_then(|f| f.as_object()).or_else(|| tc.as_object()).unwrap_or(&empty_obj);
                    let input = match func.get("arguments") {
                        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                            .unwrap_or_else(|_| json!({"raw": s})),
                        Some(other) if other.is_object() => other.clone(),
                        _ => json!({}),
                    };
                    let id = tc
                        .get("id")
                        .and_then(|i| i.as_str())
                        .map(String::from)
                        .unwrap_or_else(|| format!("call_{}", &uuidv7(now_millis(), 0x9e3779b9)[..8].replace('-', "")));
                    blocks.push(json!({"type": "tool_use", "id": id, "name": func.get("name").and_then(|n| n.as_str()).unwrap_or("unknown_tool"), "input": input}));
                }
                result.push(json!({"role": "assistant", "content": blocks}));
                continue;
            }
        }
        result.push(msg.clone());
    }
    // strictly alternating user/assistant after system is stripped
    let mut merged: Vec<Value> = Vec::new();
    for msg in &result {
        let role = msg.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "system" {
            merged.push(msg.clone());
            continue;
        }
        let same_role_as_last = merged
            .last()
            .map(|last| {
                let lr = last.get("role").and_then(|r| r.as_str()).unwrap_or("");
                lr == role && lr != "system"
            })
            .unwrap_or(false);
        if same_role_as_last {
            let last = merged.last_mut().unwrap();
            let mut blocks = to_blocks(last.get("content").unwrap_or(&Value::Null));
            blocks.extend(to_blocks(msg.get("content").unwrap_or(&Value::Null)));
            last["content"] = Value::Array(blocks);
        } else {
            merged.push(msg.clone());
        }
    }
    Value::Array(merged)
}

/// JS alignZcodeSystem: fold client system blocks + system-role messages into
/// the single third block (gateway answers a 4th block with 405 code 3012).
pub fn align_zcode_system(body: &Value) -> Value {
    if !body.is_object() {
        return body.clone();
    }
    let mut parts: Vec<String> = Vec::new();
    if let Some(existing) = body.get("system") {
        match existing {
            Value::Array(blocks) => {
                for block in blocks {
                    let text = match block {
                        Value::String(s) => s.clone(),
                        Value::Object(b) if b.get("type").and_then(|t| t.as_str()) == Some("text") => {
                            b.get("text").and_then(|t| t.as_str()).unwrap_or("").to_string()
                        }
                        _ => String::new(),
                    };
                    if !text.is_empty() {
                        parts.push(text);
                    }
                }
            }
            Value::String(s) if !s.is_empty() => parts.push(s.clone()),
            _ => {}
        }
    }

    let mut messages: Vec<Value> = Vec::new();
    let mut had_system_messages = false;
    if let Some(msgs) = body.get("messages").and_then(|m| m.as_array()) {
        for message in msgs {
            if message.get("role").and_then(|r| r.as_str()) == Some("system") {
                had_system_messages = true;
                match message.get("content") {
                    Some(Value::Array(blocks)) => {
                        for block in blocks {
                            if block.get("type").and_then(|t| t.as_str()) == Some("text") {
                                if let Some(t) = block.get("text").and_then(|t| t.as_str()) {
                                    if !t.is_empty() {
                                        parts.push(t.to_string());
                                    }
                                }
                            }
                        }
                    }
                    Some(Value::String(s)) if !s.is_empty() => parts.push(s.clone()),
                    _ => {}
                }
            } else {
                messages.push(message.clone());
            }
        }
    }

    let mut blocks: Vec<Value> = ZCODE_SYSTEM_PROMPTS
        .iter()
        .map(|text| json!({"type": "text", "text": text}))
        .collect();
    let third = if parts.is_empty() {
        ZCODE_THIRD_SYSTEM_BLOCK.to_string()
    } else {
        parts.join("\n\n")
    };
    blocks.push(json!({"type": "text", "text": third}));

    let mut next = body.clone();
    next["system"] = Value::Array(blocks);
    if had_system_messages {
        next["messages"] = Value::Array(messages);
    }
    next
}

/// JS withStartPlanOptions: carry the account identity on metadata.user_id.
pub fn with_start_plan_options(body: &Value, account_user_id: &str, device_mid: &str, session_id: &str) -> Value {
    if !body.is_object() {
        return body.clone();
    }
    let mut next = body.clone();
    let mut metadata = body
        .get("metadata")
        .and_then(|m| m.as_object())
        .cloned()
        .unwrap_or_default();
    metadata.insert(
        "user_id".into(),
        json!(serde_json::to_string(&json!({
            "device_id": if device_mid.is_empty() { if account_user_id.is_empty() { "unknown" } else { account_user_id } } else { device_mid },
            "account_uuid": "",
            "session_id": session_id,
        })).unwrap_or_default()),
    );
    next["metadata"] = Value::Object(metadata);
    next
}

/// JS normalizeStartPlanResponse envelope mapping (pure half): given a JSON
/// content-type body, decide the mapped HTTP status. Returns None when the
/// response should pass through unchanged (streamed / non-JSON / success).
pub fn normalize_start_plan_response(content_type: &str, body_text: &str) -> Option<(u16, String)> {
    if content_type.contains("event-stream") || !content_type.contains("json") {
        return None;
    }
    let json: Value = serde_json::from_str(body_text).ok()?;
    let code = json.get("code").and_then(|c| c.as_i64());
    let failed = (code.map(|c| c != 0 && c != 200).unwrap_or(false))
        || json.get("success").and_then(|s| s.as_bool()) == Some(false)
        || json.get("type").and_then(|t| t.as_str()) == Some("error");
    if !failed {
        return None;
    }
    let message = json
        .get("msg")
        .and_then(|m| m.as_str())
        .or_else(|| json.get("message").and_then(|m| m.as_str()))
        .or_else(|| json.pointer("/error/message").and_then(|m| m.as_str()))
        .unwrap_or(body_text);
    // Map 1005 (quota) AND 3009 (concurrency limit) to 429; 3006/3001 → 400.
    let status = if code == Some(1005) || code == Some(3009) {
        429
    } else if code == Some(3006) || code == Some(3001) {
        400
    } else {
        502
    };
    Some((status, message.chars().take(120).collect()))
}

/// JS lane resolution (services/zcodePlan.js): which persisted lane applies.
#[derive(Debug, Clone, PartialEq)]
pub enum ZcodeLane {
    Start,
    Project,
}

#[derive(Debug, Clone)]
pub struct ResolvedZcodeAuth {
    pub plan_kind: String,
    pub lane: ZcodeLane,
    pub client_version: String,
    pub family: String,
    pub base_url: String,
    pub api_key: String,
    pub models: Vec<String>,
}

/// Persisted-plan lookup (zcodePlan.js persistedPlan, pure half): validates
/// providerSpecificData state and returns a resolved auth when still fresh.
pub fn persisted_plan(creds: &Credentials, now_ms: i64) -> Option<ResolvedZcodeAuth> {
    let psd = &creds.provider_specific_data;
    let family = psd
        .get("zcodeFamily")
        .and_then(|f| f.as_str())
        .unwrap_or("zai")
        .to_string();
    let family = if family == "bigmodel" { "bigmodel" } else { "zai" }.to_string();
    if let Some(f) = psd.get("zcodeFamily").and_then(|f| f.as_str()) {
        if f != family {
            return None;
        }
    }
    let resolved = psd.get("zcodePlan").and_then(|p| p.as_str())?;
    let requested = psd.get("planKind").and_then(|p| p.as_str()).unwrap_or("auto");
    if requested != "auto" && requested != resolved {
        return None;
    }
    let individual_base = if family == "bigmodel" { INDIVIDUAL_BASE_BIGMODEL } else { INDIVIDUAL_BASE_ZAI };
    let models = |key: &str, default: &[&str]| -> Vec<String> {
        psd.get(key)
            .and_then(|m| m.as_array())
            .map(|a| a.iter().filter_map(|m| m.as_str().map(String::from)).collect())
            .filter(|v: &Vec<String>| !v.is_empty())
            .unwrap_or_else(|| default.iter().map(|s| s.to_string()).collect())
    };
    match resolved {
        "start-plan" => {
            if requested != "start-plan" {
                return None;
            }
            let jwt = psd.get("zcodeJwtToken").and_then(|t| t.as_str()).unwrap_or("");
            if jwt.is_empty() {
                return None;
            }
            Some(ResolvedZcodeAuth {
                plan_kind: "start-plan".into(),
                lane: ZcodeLane::Start,
                client_version: ZCODE_START_CLIENT_VERSION.into(),
                family,
                base_url: psd
                    .get("zcodeBaseUrl")
                    .and_then(|b| b.as_str())
                    .unwrap_or(ZCODE_START_BASE)
                    .to_string(),
                api_key: jwt.to_string(),
                models: models("zcodePlanModels", ZCODE_START_MODELS),
            })
        }
        "individual-coding-plan" | "team-coding-plan" => {
            let token = psd.get("zcodeProjectToken").and_then(|t| t.as_str()).unwrap_or("");
            let expires_at = psd
                .get("zcodeProjectTokenExpiresAt")
                .and_then(|t| t.as_str())
                .and_then(|s| chrono::DateTime::parse_from_rfc3339(s).ok())
                .map(|d| d.timestamp_millis())
                .unwrap_or(i64::MIN);
            if token.is_empty() || expires_at <= now_ms + 120_000 {
                return None;
            }
            let mut headers = HashMap::new();
            if resolved == "team-coding-plan" {
                if let (Some(o), Some(p)) = (
                    psd.get("zcodeOrganizationId").and_then(|v| v.as_str()),
                    psd.get("zcodeProjectId").and_then(|v| v.as_str()),
                ) {
                    headers.insert("Bigmodel-Organization".to_string(), o.to_string());
                    headers.insert("Bigmodel-Project".to_string(), p.to_string());
                }
            }
            let _ = headers; // applied by caller in build_headers_extra
            Some(ResolvedZcodeAuth {
                plan_kind: resolved.to_string(),
                lane: ZcodeLane::Project,
                client_version: ZCODE_CLIENT_VERSION.into(),
                family,
                base_url: psd
                    .get("zcodeBaseUrl")
                    .and_then(|b| b.as_str())
                    .unwrap_or(individual_base)
                    .to_string(),
                api_key: token.to_string(),
                models: models("zcodePlanModels", ZCODE_CODING_PLAN_MODELS),
            })
        }
        _ => None,
    }
}

/// JS lock key derivation (execute() top): userId → zcodeJwtToken →
/// accessToken → apiKey → connectionId → "zcode_default".
pub fn zcode_lock_key(creds: &Credentials) -> String {
    let psd = &creds.provider_specific_data;
    ["userId", "zcodeJwtToken"]
        .iter()
        .find_map(|k| psd.get(*k).and_then(|v| v.as_str()).map(String::from))
        .or_else(|| creds.access_token.clone())
        .or_else(|| creds.api_key.clone())
        .unwrap_or_else(|| "zcode_default".into())
}

pub struct ZcodeExecutor {
    config: ProviderConfig,
}

impl Default for ZcodeExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl ZcodeExecutor {
    pub fn new() -> Self {
        Self { config: ProviderConfig::simple(ZCODE_START_BASE) }
    }
}

/// JS transformRequest model remap (586-600): flash/5.2/turbo/5.3 buckets.
pub fn remap_zcode_model(raw: &str) -> &'static str {
    let lower = raw.to_lowercase();
    if lower.contains("flash") {
        "GLM-5.3-Flash"
    } else if lower.contains("5.2") {
        "GLM-5.2"
    } else if lower.contains("turbo") {
        "GLM-5-Turbo"
    } else if lower.contains("5.3") {
        "GLM-5.3"
    } else {
        "GLM-5.3-Flash"
    }
}

/// Fields stripped from the OpenAI-shaped body before sending (JS 607-613).
const STRIPPED_FIELDS: &[&str] = &[
    "context_management",
    "max_completion_tokens",
    "stream_options",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "user",
    "n",
    "seed",
];

#[async_trait]
impl Executor for ZcodeExecutor {
    fn provider(&self) -> &str {
        "zcode"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// JS buildUrl: `${resolved.baseUrl}/v1/messages` (start lane) — project
    /// lane uses the resolved base directly (anthropic surface).
    fn build_url(&self, _model: &str, _stream: bool, _url_index: usize, creds: &Credentials) -> String {
        let base = creds
            .provider_specific_data
            .get("zcodeBaseUrl")
            .and_then(|b| b.as_str())
            .unwrap_or(self.config.base_url.as_deref().unwrap_or(ZCODE_START_BASE));
        let base = base.trim_end_matches('/');
        if base.contains("zcode-plan") {
            format!("{base}/v1/messages")
        } else {
            format!("{base}/v1/messages")
        }
    }

    fn transform_request(&self, model: &str, mut body: Value, _stream: bool, creds: &Credentials) -> Value {
        // model remap
        let raw = body
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or(model)
            .to_string();
        body["model"] = json!(remap_zcode_model(&raw));

        if body.get("messages").and_then(|m| m.as_array()).is_some() {
            body["messages"] = normalize_zcode_messages(&body.get("messages").unwrap());
        }
        let mut aligned = align_zcode_system(&body);
        for field in STRIPPED_FIELDS {
            if let Some(obj) = aligned.as_object_mut() {
                obj.remove(*field);
            }
        }
        if let Some(tools) = aligned.get("tools") {
            let normalized = normalize_zcode_tools(tools);
            match normalized {
                Some(t) => aligned["tools"] = t,
                None => {
                    if let Some(obj) = aligned.as_object_mut() {
                        obj.remove("tools");
                    }
                }
            }
        }
        if let Some(choice) = aligned.get("tool_choice").cloned() {
            match normalize_zcode_tool_choice(&choice) {
                Some(c) => aligned["tool_choice"] = c,
                None => {
                    if let Some(obj) = aligned.as_object_mut() {
                        obj.remove("tool_choice");
                    }
                }
            }
        }
        // Anthropic requirement: max_tokens must be set
        let max_tokens = aligned
            .get("max_tokens")
            .and_then(|m| m.as_u64())
            .unwrap_or(0);
        if max_tokens == 0 {
            aligned["max_tokens"] = json!(4096);
        }
        // start-plan lane: attach identity metadata
        let psd = &creds.provider_specific_data;
        if persisted_plan(creds, now_millis() as i64)
            .map(|r| r.lane == ZcodeLane::Start)
            .unwrap_or(false)
        {
            let user_id = psd
                .get("userId")
                .and_then(|u| u.as_str())
                .unwrap_or("");
            let salt = psd
                .get("__zcodeSessionSalt")
                .and_then(|s| s.as_str())
                .unwrap_or("");
            let mid = stable_device_mid(
                &psd.get("userId")
                    .and_then(|u| u.as_str())
                    .or_else(|| creds.api_key.as_deref())
                    .unwrap_or("zcode")
                    .to_string(),
            );
            let sid = session_tag("", salt);
            return with_start_plan_options(&aligned, user_id, &mid, &sid);
        }
        aligned
    }

    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let mut headers: HashMap<String, String> = HashMap::new();
        headers.insert("Content-Type".into(), "application/json".into());
        for (k, v) in &self.config.headers {
            headers.entry(k.clone()).or_insert_with(|| v.clone());
        }
        let resolved = persisted_plan(creds, now_millis() as i64);
        let api_key = resolved
            .as_ref()
            .map(|r| r.api_key.clone())
            .or_else(|| creds.api_key.clone())
            .or_else(|| creds.access_token.clone());
        if let Some(key) = api_key {
            if resolved.as_ref().map(|r| r.lane == ZcodeLane::Start).unwrap_or(false) {
                headers.insert("Authorization".into(), format!("Bearer {key}"));
            } else {
                headers.insert("x-api-key".into(), key.clone());
                headers.insert("Authorization".into(), format!("Bearer {key}"));
                if let Some(jwt) = creds
                    .provider_specific_data
                    .get("zcodeJwtToken")
                    .and_then(|t| t.as_str())
                {
                    headers.insert("X-ZCode-Authorization".into(), format!("Bearer {jwt}"));
                }
            }
        }

        let version = resolved
            .as_ref()
            .map(|r| r.client_version.clone())
            .unwrap_or_else(|| ZCODE_APP_VERSION.into());
        let (platform, category) = platform_tag();
        let salt = creds
            .provider_specific_data
            .get("__zcodeSessionSalt")
            .and_then(|s| s.as_str())
            .unwrap_or("");
        let session_id = session_tag("", salt);

        if resolved.as_ref().map(|r| r.lane == ZcodeLane::Start).unwrap_or(false) {
            // Start Plan gateway: lightweight 4-header client profile.
            headers.insert(
                "User-Agent".into(),
                format!("ZCode/{version} ai-sdk/anthropic/3.0.81"),
            );
        } else {
            headers.insert("Origin".into(), "https://zcode.z.ai".into());
            headers.insert("Referer".into(), "https://zcode.z.ai/".into());
            headers.insert("User-Agent".into(), format!("ZCode/{version}"));
            headers.insert("x-zcode-app-version".into(), version.clone());
            headers.insert("x-title".into(), "Z Code@electron".into());
            headers.insert("x-release-channel".into(), "production".into());
            headers.insert("x-client-language".into(), "en-US".into());
            headers.insert("x-client-timezone".into(), "UTC".into());
            headers.insert("x-zcode-agent".into(), "glm".into());
            headers.insert("x-platform".into(), platform.into());
            headers.insert("x-os-category".into(), category.into());
            headers.insert("x-os-version".into(), "linux".into());
            headers.insert("x-request-id".into(), uuidv7(now_millis(), 1).into());
            headers.insert(
                "x-device-mid".into(),
                stable_device_mid(
                    &creds
                        .provider_specific_data
                        .get("userId")
                        .and_then(|u| u.as_str())
                        .unwrap_or("zcode"),
                ),
            );
            headers.insert("x-zcode-session-type".into(), "main".into());
            headers.insert("x-zcode-trace-id".into(), uuidv7(now_millis(), 2).into());
            headers.insert("x-query-id".into(), uuidv7(now_millis(), 3).into());
            headers.insert("x-zcode-query-source".into(), "main_turn".into());
            headers.insert("x-session-id".into(), session_id);
        }
        if stream {
            headers.insert("Accept".into(), "text/event-stream".into());
        }
        headers.into_iter().collect()
    }

    /// JS refreshCredentials: only zai family with a business token refreshes
    /// (JWT re-mint is network work — zcodePlan.js gap, see header).
    async fn refresh_credentials(&self, creds: &Credentials, _client: &reqwest::Client) -> Option<Credentials> {
        let psd = &creds.provider_specific_data;
        let family = psd.get("family").and_then(|f| f.as_str()).unwrap_or("zai");
        let business = psd
            .get("oauthAccessToken")
            .and_then(|t| t.as_str())
            .or(creds.access_token.as_deref());
        if family != "zai" || business.map(str::is_empty).unwrap_or(true) {
            return None;
        }
        // refreshZcodeJwt (services/zcodePlan.js:115): POST
        // https://api.z.ai/api/auth/z/login {token} → token/access_token.
        let business = business?;
        if business.trim().is_empty() {
            return None;
        }
        let business = business.trim().to_string();
        let client = reqwest::Client::new();
        let resp = client
            .post(ZCODE_REFRESH_URL)
            .header("Content-Type", "application/json")
            .body(json!({ "token": business }).to_string())
            .timeout(std::time::Duration::from_secs(20))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let data: Value = resp.json().await.ok()?;
        let jwt = data
            .get("token")
            .or_else(|| data.get("access_token"))
            .or_else(|| data.get("accessToken"))
            .and_then(|t| t.as_str())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())?;
        let mut next_psd = psd.clone();
        next_psd.insert("zcodeJwtToken".into(), json!(jwt));
        Some(Credentials {
            access_token: creds.access_token.clone(),
            api_key: creds.api_key.clone(),
            provider_specific_data: next_psd,
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stable_device_mid_is_uuid_shaped_and_stable() {
        let a = stable_device_mid("user-1");
        let b = stable_device_mid("user-1");
        assert_eq!(a, b, "same seed → same mid");
        assert_ne!(a, stable_device_mid("user-2"));
        assert_eq!(a.len(), 36);
        assert_eq!(&a[14..15], "4"); // version 4 nibble
        let c: char = a.chars().nth(19).unwrap();
        assert!("89ab".contains(c), "variant nibble, got {c}");
    }

    #[test]
    fn session_tag_prefixes_32_hex() {
        let t = session_tag("conn-1", "");
        assert!(t.starts_with("session_"));
        assert_eq!(t.len(), 8 + 32);
        assert_ne!(t, session_tag("conn-2", ""));
        // default connectionId "zcode"
        assert_eq!(session_tag("", ""), session_tag("zcode", ""));
    }

    #[test]
    fn uuidv7_time_ordered_and_versioned() {
        let a = uuidv7(1_700_000_000_000, 42);
        let b = uuidv7(1_700_000_000_001, 42);
        assert!(a < b, "time-ordered lexically");
        assert_eq!(&a[14..15], "7");
        let c: char = a.chars().nth(19).unwrap();
        assert!("89ab".contains(c));
    }

    #[test]
    fn normalize_zcode_tools_variants() {
        let tools = json!([
            { "type": "function", "function": { "name": " read_file ", "description": "d",
              "parameters": { "type": "object", "properties": {}, "strict": true, "$schema": "x" } } },
            { "name": "plain", "parameters": "not-an-object" },
            { "function": { "name": "" } }
        ]);
        let out = normalize_zcode_tools(&tools).unwrap();
        let arr = out.as_array().unwrap();
        assert_eq!(arr.len(), 2);
        let first = &arr[0];
        assert_eq!(first.pointer("/name").and_then(|n| n.as_str()), Some("read_file"));
        let schema = first.get("input_schema").unwrap();
        assert!(schema.get("strict").is_none() && schema.get("$schema").is_none());
        // empty → None
        assert!(normalize_zcode_tools(&json!([])).is_none());
        assert!(normalize_zcode_tools(&json!([{"name": ""}])).is_none());
        // non-array passthrough
        assert!(normalize_zcode_tools(&json!("nope")).is_none());
    }

    #[test]
    fn normalize_zcode_tool_choice_matrix() {
        assert_eq!(
            normalize_zcode_tool_choice(&json!("auto")).unwrap(),
            json!({"type": "auto"})
        );
        assert_eq!(
            normalize_zcode_tool_choice(&json!("required")).unwrap(),
            json!({"type": "any"})
        );
        assert!(normalize_zcode_tool_choice(&json!("none")).is_none());
        assert_eq!(
            normalize_zcode_tool_choice(&json!({"type": "function", "function": {"name": "f"}})).unwrap(),
            json!({"type": "tool", "name": "f"})
        );
        assert!(normalize_zcode_tool_choice(&json!({"type": "function"})).is_none());
        let tc = json!({"type": "tool", "name": "f"});
        assert_eq!(normalize_zcode_tool_choice(&tc).unwrap(), tc);
        let passthrough = json!({"type": "auto"});
        assert_eq!(normalize_zcode_tool_choice(&passthrough).unwrap(), passthrough);
        assert!(normalize_zcode_tool_choice(&Value::Null).is_none());
    }

    #[test]
    fn normalize_zcode_messages_tool_and_merging() {
        let msgs = json!([
            { "role": "system", "content": "sys" },
            { "role": "user", "content": "q1" },
            { "role": "assistant", "content": "a1" },
            { "role": "assistant", "content": "a2", "tool_calls": [
                { "id": "c1", "function": { "name": "t", "arguments": "{\"x\":1}" } }
            ]},
            { "role": "tool", "tool_call_id": "c1", "content": { "ok": true } },
            { "role": "user", "content": "q2" }
        ]);
        let out = normalize_zcode_messages(&msgs);
        let arr = out.as_array().unwrap();
        // system, user(q1), assistant(a1+a2 merged), user(tool_result + q2 merged)
        assert_eq!(arr.len(), 4, "got: {out}");
        assert_eq!(arr[0].get("role").and_then(|r| r.as_str()), Some("system"));
        let a = &arr[2];
        assert_eq!(a.get("role").and_then(|r| r.as_str()), Some("assistant"));
        let blocks = a.get("content").and_then(|c| c.as_array()).unwrap();
        assert_eq!(blocks[0].get("type").and_then(|t| t.as_str()), Some("text"));
        assert_eq!(blocks[2].get("type").and_then(|t| t.as_str()), Some("tool_use"));
        assert_eq!(blocks[2].pointer("/input/x").and_then(|x| x.as_i64()), Some(1));
        let tr = &arr[3];
        assert_eq!(tr.get("role").and_then(|r| r.as_str()), Some("user"));
        assert_eq!(
            tr.pointer("/content/0/type").and_then(|t| t.as_str()),
            Some("tool_result")
        );
        assert_eq!(tr.pointer("/content/0/tool_use_id").and_then(|t| t.as_str()), Some("c1"));
    }

    #[test]
    fn align_zcode_system_folds_everything_into_third_block() {
        let body = json!({
            "system": [ {"type": "text", "text": "one"}, "two" ],
            "messages": [
                { "role": "system", "content": "sys text" },
                { "role": "user", "content": "hi" }
            ]
        });
        let out = align_zcode_system(&body);
        let blocks = out.get("system").and_then(|s| s.as_array()).unwrap();
        assert_eq!(blocks.len(), 3, "2 prompts + 1 folded block");
        assert_eq!(
            blocks[2].get("text").and_then(|t| t.as_str()),
            Some("one\n\ntwo\n\nsys text")
        );
        let msgs = out.get("messages").and_then(|m| m.as_array()).unwrap();
        assert_eq!(msgs.len(), 1); // system message folded out
        // no system at all → third block default
        let bare = align_zcode_system(&json!({ "messages": [{ "role": "user", "content": "x" }] }));
        let b = bare.get("system").and_then(|s| s.as_array()).unwrap();
        assert_eq!(b.len(), 3);
        assert_eq!(
            b[2].get("text").and_then(|t| t.as_str()),
            Some(ZCODE_THIRD_SYSTEM_BLOCK)
        );
    }

    #[test]
    fn with_start_plan_options_embeds_identity_json() {
        let out = with_start_plan_options(
            &json!({ "model": "m", "metadata": { "keep": 1 } }),
            "user-1",
            "mid-1",
            "sid-1",
        );
        let user_id = out.pointer("/metadata/user_id").and_then(|u| u.as_str()).unwrap();
        let parsed: Value = serde_json::from_str(user_id).unwrap();
        assert_eq!(parsed.get("device_id").and_then(|d| d.as_str()), Some("mid-1"));
        assert_eq!(parsed.get("session_id").and_then(|d| d.as_str()), Some("sid-1"));
        assert_eq!(out.pointer("/metadata/keep").and_then(|k| k.as_i64()), Some(1));
    }

    #[test]
    fn normalize_start_plan_response_status_map() {
        let ct = "application/json";
        assert_eq!(
            normalize_start_plan_response(ct, r#"{"code":1005,"msg":"exceed quota limit"}"#),
            Some((429, "exceed quota limit".into()))
        );
        assert_eq!(
            normalize_start_plan_response(ct, r#"{"code":3009,"msg":"concurrency"}"#),
            Some((429, "concurrency".into()))
        );
        assert_eq!(
            normalize_start_plan_response(ct, r#"{"code":3006,"msg":"bad"}"#),
            Some((400, "bad".into()))
        );
        assert_eq!(
            normalize_start_plan_response(ct, r#"{"code":500,"msg":"oops"}"#),
            Some((502, "oops".into()))
        );
        assert_eq!(
            normalize_start_plan_response(ct, r#"{"success":false,"msg":"nope"}"#),
            Some((502, "nope".into()))
        );
        // success envelope passes through
        assert_eq!(normalize_start_plan_response(ct, r#"{"code":0,"data":{}}"#), None);
        // non-JSON / SSE passes through
        assert_eq!(normalize_start_plan_response("text/event-stream", "{}"), None);
        assert_eq!(normalize_start_plan_response("text/html", "<html>"), None);
    }

    #[test]
    fn persisted_plan_start_and_project_lanes() {
        let now: i64 = 1_700_000_000_000;
        // explicit start-plan with jwt
        let creds = Credentials {
            provider_specific_data: HashMap::from([
                ("zcodePlan".to_string(), json!("start-plan")),
                ("planKind".to_string(), json!("start-plan")),
                ("zcodeJwtToken".to_string(), json!("jwt-x")),
            ]),
            ..Default::default()
        };
        let r = persisted_plan(&creds, now).unwrap();
        assert_eq!(r.lane, ZcodeLane::Start);
        assert_eq!(r.api_key, "jwt-x");
        assert_eq!(r.base_url, ZCODE_START_BASE);
        assert_eq!(r.client_version, "3.16.3");
        // auto mode never keeps start-plan without revalidation
        let mut creds_auto = creds.clone();
        creds_auto.provider_specific_data.insert("planKind".to_string(), json!("auto"));
        assert!(persisted_plan(&creds_auto, now).is_none());
        // project lane fresh token
        let creds_p = Credentials {
            provider_specific_data: HashMap::from([
                ("zcodePlan".to_string(), json!("individual-coding-plan")),
                ("zcodeProjectToken".to_string(), json!("tok")),
                ("zcodeProjectTokenExpiresAt".to_string(), json!("2030-01-01T00:00:00Z")),
            ]),
            ..Default::default()
        };
        let rp = persisted_plan(&creds_p, now).unwrap();
        assert_eq!(rp.lane, ZcodeLane::Project);
        assert_eq!(rp.api_key, "tok");
        assert_eq!(rp.base_url, INDIVIDUAL_BASE_ZAI);
        // expired project token → None
        let mut creds_exp = creds_p.clone();
        creds_exp
            .provider_specific_data
            .insert("zcodeProjectTokenExpiresAt".to_string(), json!("2000-01-01T00:00:00Z"));
        assert!(persisted_plan(&creds_exp, now).is_none());
    }

    #[test]
    fn remap_zcode_model_buckets() {
        assert_eq!(remap_zcode_model("glm-5.3-flash"), "GLM-5.3-Flash");
        assert_eq!(remap_zcode_model("GLM-5.2"), "GLM-5.2");
        assert_eq!(remap_zcode_model("glm-5-turbo"), "GLM-5-Turbo");
        assert_eq!(remap_zcode_model("glm-5.3"), "GLM-5.3");
        assert_eq!(remap_zcode_model("glm-unknown"), "GLM-5.3-Flash");
    }

    #[tokio::test]
    async fn transform_request_end_to_end_start_lane() {
        let ex = ZcodeExecutor::new();
        let creds = Credentials {
            provider_specific_data: HashMap::from([
                ("zcodePlan".to_string(), json!("start-plan")),
                ("planKind".to_string(), json!("start-plan")),
                ("zcodeJwtToken".to_string(), json!("jwt-x")),
                ("userId".to_string(), json!("user-9")),
            ]),
            ..Default::default()
        };
        let body = json!({
            "model": "glm-5.2",
            "max_tokens": 100,
            "stream_options": { "x": 1 },
            "frequency_penalty": 0.5,
            "tools": [{ "type": "function", "function": { "name": "f", "parameters": {} } }],
            "messages": [{ "role": "user", "content": "hi" }]
        });
        let out = ex.transform_request("glm-5.2", body, true, &creds);
        assert_eq!(out.get("model").and_then(|m| m.as_str()), Some("GLM-5.2"));
        assert!(out.get("stream_options").is_none());
        assert!(out.get("frequency_penalty").is_none());
        assert_eq!(out.get("max_tokens").and_then(|m| m.as_u64()), Some(100));
        let tools = out.get("tools").and_then(|t| t.as_array()).unwrap();
        assert!(tools[0].get("input_schema").is_some());
        // start lane identity attached
        assert!(out.pointer("/metadata/user_id").is_some());
        let mid = serde_json::from_str::<Value>(
            out.pointer("/metadata/user_id").and_then(|u| u.as_str()).unwrap(),
        )
        .unwrap();
        assert_eq!(mid.get("device_id").and_then(|d| d.as_str()), Some(&stable_device_mid("user-9") as &str));
    }

    #[test]
    fn lock_key_precedence() {
        let base = Credentials::default();
        assert_eq!(zcode_lock_key(&base), "zcode_default");
        let with_key = Credentials { api_key: Some("k".into()), ..Default::default() };
        assert_eq!(zcode_lock_key(&with_key), "k");
        let with_user = Credentials {
            api_key: Some("k".into()),
            provider_specific_data: HashMap::from([("userId".to_string(), json!("u"))]),
            ..Default::default()
        };
        assert_eq!(zcode_lock_key(&with_user), "u");
    }
}
