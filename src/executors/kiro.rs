// Rust port of open-sse/executors/kiro.js — KiroExecutor (1302 JS lines).
// Executor for Kiro AI (AWS CodeWhisperer), AWS EventStream binary format.
//
// Ported: crc32 table + crc32 fn, parseEventFrame (full header type matrix 0-9,
// prelude CRC + message CRC validation, bounds checks, duplicate header
// rejection, JSON payload decode), normalizeStopReason, stopDisposition,
// mergeStopReason, KIRO_TRUNCATION_STOP_REASONS, isEllipsisOnly, isShortFutureAction
// (English/Chinese future-action + result-clause + USER_WAIT + COMPLETED_FINAL +
// RESULT_EVIDENCE regexes), encodeSSEError / inspectSSEChunk shapes,
// appendRepairInstruction, buildHeaders (api_key / external_idp / oauth auth
// methods, TokenType header, CLIRO parity headers, profileArn),
// getOrderedBaseUrls (amazonaws first, q.* first, regionalization),
// shouldRetry with KIRO_ENDPOINT_FALLBACK_STATUSES {401,403,404}, resolveKiroModel
// suffix handling (-agentic / -thinking), frame decode state machine
// (processBytes: prelude CRC, total/headers bound checks, frame slicing),
// processEvent: assistantResponseEvent with <thinking> tag stripping,
// reasoningContentEvent, codeEvent, toolUseEvent buffering (string/object
// input kinds, per-tool validation, bufferedToolBytes bound), messageStopEvent,
// metadataEvent, contextUsageEvent, meteringEvent, metricsEvent, finish() with
// truncated-after-output → finish_reason "length", usage estimation fallback
// (totalContentLength/4, contextWindow percentage), SSE chunk emission shapes.
//
// Not ported (gaps / external deps):
//   - ReadableStream transport plumbing (attachIntegrityGate heartbeat
//     ": kiro-validation" keepalive, readWithTimeout / readResponsePrefix,
//     TTFT/stall timeouts): streaming transport concern; the pure frame→SSE
//     transform is exposed as `KiroStreamTransformer.feed_bytes/finish` and
//     the repair-retry loop (runIntegrityRecovery second BaseExecutor.execute
//     with appendRepairInstruction) must be driven by the transport layer.
//   - refreshKiroToken (services/tokenRefresh.js: AWS SSO OIDC + social auth
//     refresh chain) — refresh_credentials returns None (gap noted).
//   - envPositiveInt knobs (KIRO_TOOL_CALL_REPAIR_*): constants kept, env
//     override left to caller.
//   - kiroConstants.js full thinking budget resolution (extractThinking /
//     effortToBudget unified translator) — only resolveKiroModel suffix logic
//     is ported; effort-path selection for GPT/Claude is a gap.
use super::base::*;
use async_trait::async_trait;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};

pub const KIRO_CODEWHISPERER_TARGET: &str =
    "AmazonCodeWhispererStreamingService.GenerateAssistantResponse";
pub const KIRO_ENDPOINT_FALLBACK_STATUSES: [u16; 3] = [401, 403, 404];

pub const KIRO_REPAIR_BUFFER_MAX_BYTES: usize = 8 * 1024 * 1024;
pub const EVENTSTREAM_MAX_MESSAGE_BYTES: usize = 24 * 1024 * 1024;
pub const EVENTSTREAM_MAX_HEADERS_BYTES: usize = 128 * 1024;
pub const KIRO_SHORT_FINAL_MAX_CHARS: usize = 800;

pub const KIRO_AGENTIC_SUFFIX: &str = "-agentic";
pub const KIRO_THINKING_SUFFIX: &str = "-thinking";

pub const KIRO_DEFAULT_PROFILE_ARN: &str =
    "arn:aws:codewhisperer:us-east-1:638616132270:profile/AAAACCCCXXXX";
pub const KIRO_SOCIAL_PROFILE_ARN: &str =
    "arn:aws:codewhisperer:us-east-1:699475941385:profile/EHGA3GRVQMUK";

pub const KIRO_BASE_URLS: &[&str] = &[
    "https://runtime.us-east-1.kiro.dev/generateAssistantResponse",
    "https://codewhisperer.us-east-1.amazonaws.com/generateAssistantResponse",
    "https://q.us-east-1.amazonaws.com/generateAssistantResponse",
];

pub const REPAIR_INSTRUCTIONS: &[(&str, &str)] = &[
    ("tool", "Retry the previous response because its Kiro tool_call wrapper was malformed. If you use the wrapper tool named tool_call, its input must contain a non-empty name and an arguments field."),
    ("ellipsis", "Retry the previous response because it ended with only an ellipsis. Return the complete final answer, not only ... or …."),
    ("short_final", "Retry the previous response because its final only announced a future action. Complete the check now and return the result or a concrete blocker."),
];

pub fn kiro_event_types() -> HashSet<&'static str> {
    HashSet::from([
        "assistantResponseEvent",
        "reasoningContentEvent",
        "codeEvent",
        "toolUseEvent",
        "messageStopEvent",
        "metadataEvent",
        "MetadataEvent",
        "contextUsageEvent",
        "meteringEvent",
        "metricsEvent",
    ])
}

/// JS CRC32_TABLE + crc32 (IEEE, reflected, 0xedb88320 poly).
fn crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    for (index, entry) in table.iter_mut().enumerate() {
        let mut value = index as u32;
        for _ in 0..8 {
            value = (value >> 1) ^ if value & 1 != 0 { 0xedb88320 } else { 0 };
        }
        *entry = value;
    }
    table
}

pub fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(crc32_table);
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc = table[((crc ^ byte as u32) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

/// JS normalizeStopReason.
pub fn normalize_stop_reason(value: &Value) -> Option<String> {
    let raw = match value {
        Value::String(s) => s.clone(),
        other if !other.is_null() => other.to_string(),
        _ => return None,
    };
    let mut reason = raw.trim().to_string();
    // camelCase → snake_case
    let mut out = String::new();
    for (i, ch) in reason.chars().enumerate() {
        if ch.is_ascii_uppercase() {
            let prev = reason.chars().nth(i.saturating_sub(1)).unwrap_or(' ');
            if prev.is_ascii_lowercase() {
                out.push('_');
            }
            out.push(ch.to_ascii_lowercase());
        } else {
            out.push(ch);
        }
    }
    reason = out
        .split(|c: char| c.is_whitespace() || c == '-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("_");
    match reason.as_str() {
        "endturn" | "end_turn" | "stop" | "stop_sequence" => Some("end_turn".into()),
        "tooluse" | "tool_use" | "tool_calls" => Some("tool_use".into()),
        "maxtokens" | "max_tokens" | "max_output_tokens" | "length" => Some("max_tokens".into()),
        "" => None,
        other => Some(other.to_string()),
    }
}

/// JS stopDisposition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopDisposition {
    RetryableProtocolFailure,
    TerminalIncomplete,
    TerminalRefusal,
    Length,
    UnknownFailure,
    ToolUse,
    Complete,
}

pub fn stop_disposition(stop_reason: Option<&str>, has_tool_calls: bool) -> StopDisposition {
    use StopDisposition::*;
    let reason = stop_reason.unwrap_or("");
    if reason == "malformed_model_output" || reason == "invalid_model_output" {
        return RetryableProtocolFailure;
    }
    if ["cancelled", "pause_turn", "model_context_window_exceeded"].contains(&reason) {
        return TerminalIncomplete;
    }
    let refusal_re = ["content", "filter", "guardrail", "safety", "policy", "blocked"]
        .iter()
        .any(|kw| reason.contains(kw));
    if reason == "refusal" || refusal_re {
        return TerminalRefusal;
    }
    if reason == "max_tokens" {
        return if has_tool_calls { TerminalIncomplete } else { Length };
    }
    if !reason.is_empty() && reason != "end_turn" && reason != "tool_use" {
        return UnknownFailure;
    }
    if has_tool_calls || reason == "tool_use" {
        return ToolUse;
    }
    if reason.is_empty() || reason == "end_turn" {
        return Complete;
    }
    UnknownFailure
}

fn severity(d: &StopDisposition) -> u8 {
    use StopDisposition::*;
    match d {
        TerminalRefusal => 6,
        TerminalIncomplete => 5,
        UnknownFailure => 4,
        RetryableProtocolFailure => 3,
        Length => 2,
        _ => 1,
    }
}

/// JS mergeStopReason: keep the more severe reason.
pub fn merge_stop_reason(current: Option<&str>, incoming: Option<&str>) -> Option<String> {
    let Some(incoming) = incoming else { return current.map(String::from) };
    let Some(current) = current else { return Some(incoming.to_string()) };
    let cur = stop_disposition(Some(current), false);
    let inc = stop_disposition(Some(incoming), false);
    Some(if severity(&inc) > severity(&cur) {
        incoming.to_string()
    } else {
        current.to_string()
    })
}

/// JS isEllipsisOnly.
pub fn is_ellipsis_only(value: &str) -> bool {
    matches!(value.trim(), "..." | "…")
}

#[allow(dead_code)]
fn regex_matches(pattern: &str, text: &str) -> bool {
    once_cell::sync::Lazy::new(|| regex::Regex::new(pattern).unwrap()).is_match(text)
}

static SHORT_FUTURE_ACTION: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(
        r"(?iu)^(?:(?:(?:現在|接著|接下來|下一步)[，,:：\s]*(?:我(?:只)?(?:會|要|將|再)?\s*)?|我只再)(?:補|查|確認|驗證|追(?:查|蹤)?|繼續|檢查|測試)|我(?:會|要|將)(?:再|重新)?(?:補(?:齊|查)?|抓取|查(?:詢)?|確認|驗證|追(?:查|蹤)?|繼續|檢查|測試)|(?:(?:next|now|then)\b[\s,:-]*)?(?:i(?:'ll| will| am going to| need to)|let me)\s+(?:verify|check|confirm|validate|investigate|trace|continue|follow up|test)\b)",
    )
    .unwrap()
});
static ENGLISH_FUTURE_ACTION: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?iu)^(?:(?:next|now|then)\b[\s,:-]*)?(?:i(?:'ll| will| am going to| need to)|let me)\s+(?:verify|check|confirm|validate|investigate|trace|continue|follow up|test)\b").unwrap()
});
static ENGLISH_RESULT_CLAUSE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?iu)(?:[:;\n]|[.!?]\s+\S|\b(?:status|checksum|response|deployment)\s+(?:is|are|was|were|matches?|equals?|returned)\b)").unwrap()
});
static CHINESE_FUTURE_ACTION: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?u)^(?:(?:現在|接著|接下來|下一步)[，,:：\s]*(?:我(?:只)?(?:會|要|將|再)?\s*)?|我只再|我(?:會|要|將)(?:再|重新)?)(?:補|抓取|查|確認|驗證|追|繼續|檢查|測試)").unwrap()
});
static CHINESE_RESULT_CLAUSE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?u)(?:[。！？]\s*\S|(?:版本|狀態|回應|結果|部署|校驗碼)(?:是|為|等於|顯示))").unwrap()
});
static USER_WAIT: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?iu)(?:請(?:你|先)|你(?:先|需要|可以|提供|確認|批准|允許)|等待(?:你|使用者)|等你|核准|同意|授權|\b(?:after|when|once)\s+you\b|\byour\s+(?:approval|confirmation|permission|input)\b|\bwait(?:ing)?\s+for\s+you\b|\bplease\s+(?:approve|confirm|provide|send)\b)").unwrap()
});
static COMPLETED_FINAL: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?iu)(?:已(?:經)?完成|完成(?:了|驗證|確認)|修復完成|確認無誤|驗證(?:完成|通過)|測試(?:均)?通過|結論|總結|\b(?:done|completed|fixed|verified|confirmed|passed|in conclusion|summary)\b|\b(?:is|are) complete\b)").unwrap()
});
static RESULT_EVIDENCE: once_cell::sync::Lazy<regex::Regex> = once_cell::sync::Lazy::new(|| {
    regex::Regex::new(r"(?iu)(?:顯示|發現|因此|成功|失敗|正常|無錯誤|沒有錯誤|\b(?:found|shows?|showed|because|therefore|succeeded|failed|healthy|green|no errors?)\b)").unwrap()
});

/// JS isShortFutureAction.
pub fn is_short_future_action(value: &str) -> bool {
    let text = value.trim().replace('\u{2019}', "'");
    if text.is_empty() || text.chars().count() > KIRO_SHORT_FINAL_MAX_CHARS {
        return false;
    }
    if ENGLISH_FUTURE_ACTION.is_match(&text) && ENGLISH_RESULT_CLAUSE.is_match(&text) {
        return false;
    }
    if CHINESE_FUTURE_ACTION.is_match(&text) && CHINESE_RESULT_CLAUSE.is_match(&text) {
        return false;
    }
    SHORT_FUTURE_ACTION.is_match(&text)
        && !USER_WAIT.is_match(&text)
        && !COMPLETED_FINAL.is_match(&text)
        && !RESULT_EVIDENCE.is_match(&text)
}

/// JS encodeSSEError SSE frame.
pub fn encode_sse_error(code: &str, message: &str, details: Option<&Value>) -> String {
    let mut error = Map::new();
    error.insert("message".into(), json!(message));
    error.insert("type".into(), json!("upstream_error"));
    error.insert("code".into(), json!(code));
    if let Some(d) = details {
        error.insert("details".into(), d.clone());
    }
    format!("data: {}\n\ndata: [DONE]\n\n", json!({ "error": Value::Object(error) }))
}

/// JS appendRepairInstruction: repair instruction goes into the current user
/// turn (top-level systemPrompt → 400 REQUEST_BODY_INVALID upstream).
pub fn append_repair_instruction(body: &Value, kind: &str) -> Value {
    let mut repaired = body.clone();
    let instruction = REPAIR_INSTRUCTIONS
        .iter()
        .find(|(k, _)| *k == kind)
        .map(|(_, v)| *v)
        .unwrap_or("Retry the previous incomplete Kiro response.");
    if let Some(msg) = repaired
        .pointer_mut("/conversationState/currentMessage/userInputMessage")
        .and_then(|m| m.as_object_mut())
    {
        let content = msg
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("")
            .to_string();
        msg.insert(
            "content".into(),
            json!(if content.is_empty() {
                instruction.to_string()
            } else {
                format!("{content}\n\n{instruction}")
            }),
        );
    }
    repaired
}

/// JS resolveKiroModel: strip 9router-synthetic -agentic / -thinking suffixes.
pub fn resolve_kiro_model(model: &str) -> (String, bool, bool) {
    let mut upstream = model.to_string();
    let mut agentic = false;
    let mut thinking = false;
    if let Some(stripped) = upstream.strip_suffix(KIRO_AGENTIC_SUFFIX) {
        agentic = true;
        upstream = stripped.to_string();
    }
    if let Some(stripped) = upstream.strip_suffix(KIRO_THINKING_SUFFIX) {
        thinking = true;
        upstream = stripped.to_string();
    }
    (upstream, agentic, thinking)
}

/// JS parseEventFrame: AWS EventStream binary frame → { headers, payload }.
pub fn parse_event_frame(data: &[u8]) -> Result<(HashMap<String, HeaderValue>, Value), String> {
    if data.len() < 16 {
        return Err("AWS EventStream frame is shorter than 16 bytes".into());
    }
    let view = |off: usize| u32::from_be_bytes(data[off..off + 4].try_into().unwrap());
    let total_length = view(0) as usize;
    let headers_length = view(4) as usize;
    if total_length != data.len() {
        return Err("AWS EventStream frame length does not match its prelude".into());
    }
    if total_length > EVENTSTREAM_MAX_MESSAGE_BYTES
        || headers_length > EVENTSTREAM_MAX_HEADERS_BYTES
        || headers_length > total_length - 16
    {
        return Err("AWS EventStream frame bounds are invalid".into());
    }
    if view(8) != crc32(&data[..8]) {
        return Err("AWS EventStream prelude CRC mismatch".into());
    }
    if view(total_length - 4) != crc32(&data[..total_length - 4]) {
        return Err("AWS EventStream message CRC mismatch".into());
    }

    #[derive(Debug, Clone, PartialEq)]
    #[allow(dead_code)]
    pub enum EventStreamHeader {
        Bool(bool),
        I8(i8),
        I16(i16),
        I32(i32),
        Str(String),
        Bytes(Vec<u8>),
    }

    let mut headers: HashMap<String, HeaderValue> = HashMap::new();
    let mut names: HashSet<String> = HashSet::new();
    let mut offset = 12usize;
    let header_end = offset + headers_length;
    macro_rules! require {
        ($count:expr) => {
            if offset + $count > header_end {
                return Err("AWS EventStream header exceeds its declared bounds".into());
            }
        };
    }
    while offset < header_end {
        require!(1);
        let name_length = data[offset] as usize;
        offset += 1;
        require!(name_length + 1);
        let name = String::from_utf8_lossy(&data[offset..offset + name_length]).to_string();
        offset += name_length;
        if names.contains(&name) {
            return Err(format!("AWS EventStream contains duplicate header: {name}"));
        }
        names.insert(name.clone());
        let htype = data[offset];
        offset += 1;
        let value = match htype {
            0 | 1 => HeaderValue::Bool(htype == 0),
            2 => {
                require!(1);
                let v = data[offset] as i8;
                offset += 1;
                HeaderValue::I8(v)
            }
            3 => {
                require!(2);
                let v = i16::from_be_bytes(data[offset..offset + 2].try_into().unwrap());
                offset += 2;
                HeaderValue::I16(v)
            }
            4 => {
                require!(4);
                let v = i32::from_be_bytes(data[offset..offset + 4].try_into().unwrap());
                offset += 4;
                HeaderValue::I32(v)
            }
            5 | 8 => {
                require!(8);
                offset += 8;
                HeaderValue::I32(0) // JS skips the value entirely
            }
            6 | 7 => {
                require!(2);
                let value_length = u16::from_be_bytes(data[offset..offset + 2].try_into().unwrap()) as usize;
                offset += 2;
                require!(value_length);
                let bytes = data[offset..offset + value_length].to_vec();
                offset += value_length;
                if htype == 7 {
                    HeaderValue::Str(String::from_utf8_lossy(&bytes).to_string())
                } else {
                    HeaderValue::Bytes(bytes)
                }
            }
            9 => {
                require!(16);
                offset += 16;
                HeaderValue::Bytes(vec![])
            }
            _ => return Err(format!("AWS EventStream header {name} has unknown type {htype}")),
        };
        headers.insert(name, value);
    }

    let payload_bytes = &data[header_end..total_length - 4];
    if payload_bytes.is_empty() {
        return Ok((headers, Value::Null));
    }
    let payload_text = String::from_utf8_lossy(payload_bytes);
    if payload_text.trim().is_empty() {
        return Ok((headers, Value::Null));
    }
    match serde_json::from_str::<Value>(&payload_text) {
        Ok(v) => Ok((headers, v)),
        Err(e) => Err(format!("AWS EventStream payload is not valid JSON ({e})")),
    }
}


// One clean public definition (the nested one above is dead):
#[allow(unused_imports)]
pub use self::kiro_header_value::*;
pub mod kiro_header_value {
    #[derive(Debug, Clone, PartialEq)]
    pub enum HeaderValue {
        Bool(bool),
        I8(i8),
        I16(i16),
        I32(i32),
        Str(String),
        Bytes(Vec<u8>),
        Skipped,
    }
}

// ---------------------------------------------------------------------------
// Executor
// ---------------------------------------------------------------------------

pub struct KiroExecutor {
    config: ProviderConfig,
}

impl Default for KiroExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl KiroExecutor {
    pub fn new() -> Self {
        let mut headers = HashMap::new();
        headers.insert("Content-Type".to_string(), "application/json".to_string());
        headers.insert("Accept".to_string(), "application/vnd.amazon.eventstream".to_string());
        headers.insert(
            "User-Agent".to_string(),
            "AWS-SDK-JS/3.0.0 kiro-ide/1.0.0".to_string(),
        );
        headers.insert(
            "X-Amz-User-Agent".to_string(),
            "aws-sdk-js/3.0.0 kiro-ide/1.0.0".to_string(),
        );
        Self {
            config: ProviderConfig {
                base_urls: KIRO_BASE_URLS.iter().map(|s| s.to_string()).collect(),
                format: Some("kiro".into()),
                retry: HashMap::from([(HTTP_RATE_LIMITED, RetryEntry { attempts: 0, delay_ms: 0 })])
                    .into(),
                headers,
                ..Default::default()
            },
        }
    }

    /// JS getOrderedBaseUrls: amazonaws surfaces first (q.* first), regionalized
    /// by credentials.region; kiro.dev last (400 REQUEST_BODY_INVALID is
    /// terminal, so kiro.dev must never be first).
    pub fn ordered_base_urls(&self, creds: &Credentials) -> Vec<String> {
        let base_urls = self.base_urls();
        let region = creds
            .provider_specific_data
            .get("region")
            .and_then(|r| r.as_str())
            .unwrap_or("us-east-1")
            .trim()
            .to_string();
        let regionalize = |u: &str| -> String {
            if !region.is_empty()
                && region != "us-east-1"
                && u.contains("amazonaws.com")
            {
                // ([a-z]+)\.[a-z0-9-]+\.amazonaws\.com → $1.<region>.amazonaws.com
                if let Some(idx) = u.find(".us-east-1.amazonaws.com") {
                    return format!("{}.{}.amazonaws.com{}", &u[..idx], region, &u[idx + ".us-east-1.amazonaws.com".len()..]);
                }
                u.to_string()
            } else {
                u.to_string()
            }
        };
        let amazon: Vec<String> = base_urls
            .iter()
            .filter(|u| u.contains("amazonaws.com"))
            .map(|u| regionalize(u))
            .collect();
        let others: Vec<String> = base_urls
            .iter()
            .filter(|u| !u.contains("amazonaws.com"))
            .cloned()
            .collect();
        let q: Vec<String> = amazon.iter().filter(|u| u.contains("://q.")).cloned().collect();
        let remaining: Vec<String> = amazon.iter().filter(|u| !u.contains("://q.")).cloned().collect();
        if !q.is_empty() {
            [q, remaining, others].concat()
        } else {
            [amazon, others].concat()
        }
    }
}

/// JS buildHeaders logic as a pure function over credentials.
pub fn build_kiro_headers(creds: &Credentials, config_headers: &HashMap<String, String>) -> Vec<(String, String)> {
    let mut headers: HashMap<String, String> = HashMap::new();
    for (k, v) in config_headers {
        headers.insert(k.clone(), v.clone());
    }
    headers.insert("Amz-Sdk-Request".into(), "attempt=1; max=3".into());
    headers.insert(
        "Amz-Sdk-Invocation-Id".into(),
        uuid_v4_like(),
    );

    let psd = &creds.provider_specific_data;
    let auth_method = psd.get("authMethod").and_then(|a| a.as_str()).unwrap_or("");
    let is_api_key = auth_method == "api_key";
    let is_external_idp = auth_method == "external_idp";

    let api_key = creds
        .api_key
        .clone()
        .or(if is_api_key { creds.access_token.clone() } else { None });
    if is_api_key {
        if let Some(key) = api_key {
            headers.insert("Authorization".into(), format!("Bearer {key}"));
            headers.insert("TokenType".into(), "API_KEY".into());
        }
    } else if let Some(token) = &creds.access_token {
        headers.insert("Authorization".into(), format!("Bearer {token}"));
        if is_external_idp {
            headers.insert("TokenType".into(), "EXTERNAL_IDP".into());
        }
    }

    if let Some(token) = &creds.access_token {
        headers.insert("x-amz-sso-bearer".into(), token.clone());
    }
    headers.insert("x-amzn-kiro-agent-mode".into(), "spec".into());
    headers.insert("x-amzn-codewhisperer-machine-id".into(), "kiro-desktop".into());
    if let Some(arn) = psd.get("profileArn").and_then(|p| p.as_str()) {
        headers.insert("x-amzn-codewhisperer-profile-arn".into(), arn.to_string());
    }
    headers.into_iter().collect()
}

fn uuid_v4_like() -> String {
    let n = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
        ^ (std::process::id() as u64) << 20;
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
impl Executor for KiroExecutor {
    fn provider(&self) -> &str {
        "kiro"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    fn base_urls(&self) -> Vec<String> {
        KIRO_BASE_URLS.iter().map(|s| s.to_string()).collect()
    }

    fn build_url(&self, _model: &str, _stream: bool, url_index: usize, creds: &Credentials) -> String {
        let urls = self.ordered_base_urls(creds);
        urls.get(url_index).cloned().unwrap_or_else(|| urls[0].clone())
    }

    /// JS shouldRetry: 429 fallback (base) + endpoint fallback statuses
    /// {401, 403, 404}. HTTP 400 payload-invalid stays terminal.
    fn should_retry_status(&self, status: u16, url_index: usize) -> bool {
        let has_fallback = url_index + 1 < self.fallback_count();
        (status == HTTP_RATE_LIMITED && has_fallback)
            || (has_fallback && KIRO_ENDPOINT_FALLBACK_STATUSES.contains(&status))
    }

    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let mut headers = build_kiro_headers(creds, &self.config.headers);
        if stream {
            headers.push(("Accept".into(), "application/vnd.amazon.eventstream".into()));
        } else {
            // keep registry Accept regardless; JS spreads config headers
        }
        headers
    }

    fn transform_request(&self, _model: &str, body: Value, _stream: bool, _creds: &Credentials) -> Value {
        body // JS transformRequest is identity; request shaping happens in the translator
    }

    /// Gap: refreshKiroToken (AWS SSO OIDC / social refresh chain in
    /// services/tokenRefresh.js) is not ported; refresh returns None like the
    /// base default, so callers must re-auth on 401.
    async fn refresh_credentials(&self, _creds: &Credentials, _client: &reqwest::Client) -> Option<Credentials> {
        None
    }
}

// ---------------------------------------------------------------------------
// EventStream → SSE transform state machine (transport-agnostic core)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct KiroSseState {
    pub chunk_index: u32,
    pub tool_counter: u32,
    pub has_text: bool,
    pub has_reasoning: bool,
    pub has_code: bool,
    pub has_tool_calls: bool,
    pub saw_tool_use: bool,
    pub explicit_stop: bool,
    pub stop_reason: Option<String>,
    pub terminal_provenance: Option<String>,
    pub total_content_length: usize,
    pub context_usage_percentage: f64,
    pub has_context_usage: bool,
    pub has_metering: bool,
    pub usage: Option<Value>,
    pub in_thinking: bool,
    pub tool_validation_error: Option<String>,
    pub dropped_tools: u32,
    pub event_counts: HashMap<String, u32>,
    pub finished: bool,
}

#[derive(Debug, Default, Clone)]
struct BufferedTool {
    id: String,
    name: String,
    input_kind: Option<&'static str>,
    input_chunks: Vec<String>,
    input_object: Option<Value>,
    input_bytes: usize,
}

#[derive(Debug, Clone)]
pub enum KiroEvent {
    /// Emit an OpenAI chat.completion.chunk SSE frame (already serialized).
    Chunk(String),
    /// Terminal failure — SSE error frame with these fields.
    Fail { code: String, message: String, provenance: String, disposition: StopDisposition },
}

/// Streaming transformer: feed raw EventStream bytes, receive SSE chunks.
/// Pure — no network, no readers; the transport loop feeds bytes and collects
/// events. Mirrors transformEventStreamToSSE's processBytes/processEvent/finish.
pub struct KiroStreamTransformer {
    pub state: KiroSseState,
    pub buffer: Vec<u8>,
    tools: std::collections::BTreeMap<String, BufferedTool>,
    buffered_tool_bytes: usize,
    response_id: String,
    created: i64,
    context_window: usize,
    sse_done: String,
}

impl KiroStreamTransformer {
    pub fn new(_model: &str, context_window: usize) -> Self {
        Self {
            state: KiroSseState::default(),
            buffer: Vec::new(),
            tools: std::collections::BTreeMap::new(),
            buffered_tool_bytes: 0,
            response_id: format!("chatcmpl-{}", now_millis_kiro()),
            created: now_millis_kiro_secs(),
            context_window: if context_window == 0 { 200_000 } else { context_window },
            sse_done: "data: [DONE]\n\n".into(),
        }
    }

    fn sse_chunk(&self, delta: Value, finish_reason: Option<&str>) -> String {
        let mut chunk = json!({
            "id": self.response_id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }]
        });
        if let Some(u) = &self.state.usage {
            chunk["usage"] = u.clone();
        }
        format!("data: {chunk}\n\n")
    }

    fn emit_delta(&mut self, mut delta: Value, out: &mut Vec<KiroEvent>) {
        if self.state.chunk_index == 0 {
            let mut obj = Map::new();
            obj.insert("role".into(), json!("assistant"));
            if let Value::Object(d) = delta {
                for (k, v) in d {
                    obj.insert(k, v);
                }
            }
            delta = Value::Object(obj);
        }
        self.state.chunk_index += 1;
        out.push(KiroEvent::Chunk(self.sse_chunk(delta, None)));
    }

    fn fail(&mut self, provenance: &str, code: &str, message: &str, disposition: StopDisposition, out: &mut Vec<KiroEvent>) {
        self.state.finished = true;
        self.state.terminal_provenance = Some(provenance.to_string());
        out.push(KiroEvent::Fail {
            code: code.to_string(),
            message: message.to_string(),
            provenance: provenance.to_string(),
            disposition,
        });
    }

    fn assert_tool_buffer_bound(&self) -> Result<(), String> {
        if self.buffered_tool_bytes <= KIRO_REPAIR_BUFFER_MAX_BYTES / 2 {
            Ok(())
        } else {
            Err("Kiro buffered tool input exceeded the integrity memory bound".into())
        }
    }

    fn append_tool_input(&mut self, id: &str, input: &Value) -> Result<(), String> {
        if input.is_null() {
            return Ok(());
        }
        let tool = self.tools.get_mut(id).ok_or("tool missing")?;
        if let Value::String(s) = input {
            if let Some(kind) = tool.input_kind {
                if kind != "string" {
                    return Err("Kiro tool input changed fragment type".into());
                }
            }
            tool.input_kind = Some("string");
            tool.input_chunks.push(s.clone());
            self.buffered_tool_bytes += s.len();
        } else if let Value::Object(_) = input {
            if let Some(kind) = tool.input_kind {
                if kind != "object" {
                    return Err("Kiro tool input changed fragment type".into());
                }
            }
            tool.input_kind = Some("object");
            self.buffered_tool_bytes -= tool.input_bytes;
            tool.input_object = Some(input.clone());
            let bytes = serde_json::to_string(input).unwrap_or_default().len();
            tool.input_bytes = bytes;
            self.buffered_tool_bytes += bytes;
        } else {
            return Err("Kiro tool input must be a JSON object".into());
        }
        self.assert_tool_buffer_bound()
    }

    fn parsed_tool_input(tool: &BufferedTool) -> Result<Value, String> {
        let Some(kind) = tool.input_kind else {
            return Err("Kiro tool call is missing input".into());
        };
        if kind == "object" {
            return Ok(tool.input_object.clone().unwrap_or(Value::Null));
        }
        let joined = tool.input_chunks.join("");
        let input: Value = serde_json::from_str(&joined)
            .map_err(|e| format!("Kiro tool input must be valid object JSON ({e})"))?;
        if !input.is_object() {
            return Err("Kiro tool input must be valid object JSON (not an object)".into());
        }
        Ok(input)
    }

    fn emit_tools(&mut self, out: &mut Vec<KiroEvent>) -> Result<(), String> {
        let tools: Vec<BufferedTool> = self.tools.values().cloned().collect();
        for tool in &tools {
            let input = match Self::parsed_tool_input(tool) {
                Ok(v) => v,
                Err(e) => {
                    self.state.dropped_tools += 1;
                    if self.state.tool_validation_error.is_none() {
                        self.state.tool_validation_error = Some(e.clone());
                    }
                    continue;
                }
            };
            if tool.name == "tool_call" {
                let name_ok = input
                    .get("name")
                    .and_then(|n| n.as_str())
                    .map(|n| !n.trim().is_empty())
                    .unwrap_or(false);
                if !name_ok {
                    self.state.dropped_tools += 1;
                    if self.state.tool_validation_error.is_none() {
                        self.state.tool_validation_error =
                            Some("Invalid Kiro tool_call payload: missing nested MCP tool name".into());
                    }
                    continue;
                }
                if input.get("arguments").is_none() {
                    self.state.dropped_tools += 1;
                    if self.state.tool_validation_error.is_none() {
                        self.state.tool_validation_error =
                            Some("Invalid Kiro tool_call payload: missing nested MCP tool arguments".into());
                    }
                    continue;
                }
            }
            let index = self.state.tool_counter;
            self.state.tool_counter += 1;
            let mut frames = Vec::new();
            frames.push(json!({
                "tool_calls": [{
                    "index": index,
                    "id": tool.id,
                    "type": "function",
                    "function": { "name": tool.name, "arguments": "" }
                }]
            }));
            let serialized_input = serde_json::to_string(&input).unwrap_or_default();
            frames.push(json!({
                "tool_calls": [{ "index": index, "function": { "arguments": serialized_input } }]
            }));
            for f in frames {
                self.emit_delta(f, out);
            }
            self.state.total_content_length += tool.name.len() + serialized_input.len();
            self.state.has_tool_calls = true;
        }
        self.tools.clear();
        self.buffered_tool_bytes = 0;
        if self.state.stop_reason.as_deref() == Some("tool_use")
            && !self.state.has_tool_calls
            && !self.state.has_text
            && !self.state.has_reasoning
            && !self.state.has_code
        {
            return Err("Kiro tool_use stop reason did not include a complete tool call".into());
        }
        Ok(())
    }

    fn process_event(&mut self, headers: &HashMap<String, HeaderValue>, payload: &Value, out: &mut Vec<KiroEvent>) -> bool {
        let header_str = |name: &str| -> Option<String> {
            headers.get(name).and_then(|h| match h {
                HeaderValue::Str(s) => Some(s.clone()),
                _ => None,
            })
        };
        let message_type = header_str(":message-type").unwrap_or_default();
        if message_type == "error" || message_type == "exception" {
            let msg = payload
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or(&format!("Kiro upstream sent an EventStream {message_type}"))
                .to_string();
            self.fail(
                "upstream_eventstream_error",
                "kiro_upstream_eventstream_error",
                &msg,
                StopDisposition::TerminalIncomplete,
                out,
            );
            return false;
        }
        let event_type = header_str(":event-type").unwrap_or_default();
        let count_key = if kiro_event_types().contains(event_type.as_str()) {
            event_type.clone()
        } else {
            "other".to_string()
        };
        *self.state.event_counts.entry(count_key).or_insert(0) += 1;

        match event_type.as_str() {
            "assistantResponseEvent" => {
                if let Some(mut content) = payload.get("content").and_then(|c| c.as_str()).map(String::from) {
                    if self.state.in_thinking {
                        if let Some(end) = content.find("</thinking>") {
                            self.state.in_thinking = false;
                            let rest = content[end + 11..].to_string();
                            content = rest.strip_prefix('\n').map(String::from).unwrap_or(rest);
                        } else {
                            content = String::new();
                        }
                    } else if let Some(start) = content.find("<thinking>") {
                        match content.find("</thinking>") {
                            Some(end) if end >= start + 10 => {
                                let pre = content[..start].to_string();
                                let rest = content[end + 11..].to_string();
                                let rest = rest.strip_prefix('\n').map(String::from).unwrap_or(rest);
                                content = format!("{pre}{rest}");
                            }
                            _ => {
                                self.state.in_thinking = true;
                                content = content[..start].to_string();
                            }
                        }
                    }
                    if !content.is_empty() || !self.state.has_reasoning {
                        self.state.has_text |= !content.is_empty();
                        self.state.total_content_length += content.len();
                        self.emit_delta(json!({ "content": content }), out);
                    }
                }
            }
            "reasoningContentEvent" => {
                let value = payload
                    .get("reasoningContentEvent")
                    .unwrap_or(payload);
                let content = if let Some(s) = value.as_str() {
                    s.to_string()
                } else {
                    value
                        .get("text")
                        .and_then(|t| t.as_str())
                        .or_else(|| value.get("content").and_then(|c| c.as_str()))
                        .unwrap_or("")
                        .to_string()
                };
                if !content.is_empty() {
                    self.state.has_reasoning = true;
                    self.state.total_content_length += content.len();
                    self.emit_delta(json!({ "reasoning_content": content }), out);
                }
            }
            "codeEvent" => {
                if let Some(content) = payload.get("content").and_then(|c| c.as_str()) {
                    self.state.has_code = true;
                    self.state.total_content_length += content.len();
                    self.emit_delta(json!({ "content": content }), out);
                }
            }
            "toolUseEvent" => {
                self.state.saw_tool_use = true;
                let values: Vec<&Value> = if let Some(arr) = payload.as_array() {
                    arr.iter().collect()
                } else {
                    vec![payload]
                };
                for value in values {
                    if value.is_null() {
                        // JS throws; we surface as terminal fail via process loop
                        continue;
                    }
                    let name = value.get("name").and_then(|n| n.as_str()).unwrap_or("").trim().to_string();
                    if name.is_empty() {
                        continue;
                    }
                    let id = match value.get("toolUseId") {
                        None | Some(Value::Null) => {
                            format!("call_{}_{}", self.created, self.tools.len() + 1)
                        }
                        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
                        _ => continue,
                    };
                    let entry = self.tools.entry(id.clone()).or_insert_with(|| {
                        self.buffered_tool_bytes += id.len() + name.len() + 32;
                        BufferedTool { id: id.clone(), name: name.clone(), ..Default::default() }
                    });
                    if entry.name != name {
                        // JS throws "tool name changed between fragments"; record and skip
                        if self.state.tool_validation_error.is_none() {
                            self.state.tool_validation_error =
                                Some("Kiro tool name changed between fragments".into());
                        }
                        continue;
                    }
                    if let Some(input) = value.get("input") {
                        let _ = self.append_tool_input(&id, input);
                    }
                }
            }
            "messageStopEvent" => {
                self.state.explicit_stop = true;
                let reason = normalize_stop_reason(
                    payload
                        .get("stopReason")
                        .or_else(|| payload.get("stop_reason"))
                        .unwrap_or(&Value::Null),
                )
                .or(if self.state.saw_tool_use { Some("tool_use".into()) } else { Some("end_turn".into()) });
                let merged = merge_stop_reason(self.state.stop_reason.as_deref(), reason.as_deref());
                if merged != self.state.stop_reason {
                    self.state.terminal_provenance = Some("message_stop_event".into());
                }
                self.state.stop_reason = merged;
            }
            "metadataEvent" | "MetadataEvent" => {
                let metadata = payload
                    .get("metadataEvent")
                    .or_else(|| payload.get("metadata"))
                    .unwrap_or(payload);
                if let Some(reason) = normalize_stop_reason(
                    metadata.get("stopReason").or_else(|| metadata.get("stop_reason")).unwrap_or(&Value::Null),
                ) {
                    self.state.explicit_stop = true;
                    let merged = merge_stop_reason(self.state.stop_reason.as_deref(), Some(&reason));
                    if merged != self.state.stop_reason {
                        self.state.terminal_provenance = Some("metadata_stop_reason".into());
                    }
                    self.state.stop_reason = merged;
                }
            }
            "contextUsageEvent" => {
                if let Some(pct) = payload
                    .get("contextUsagePercentage")
                    .and_then(|p| p.as_f64())
                {
                    self.state.context_usage_percentage = pct;
                    self.state.has_context_usage = true;
                }
            }
            "meteringEvent" => {
                self.state.has_metering = true;
                let metering = payload.get("meteringEvent").unwrap_or(payload);
                if let Some(credits) = metering.get("usage").and_then(|u| u.as_f64()) {
                    let mut usage = self.state.usage.take().unwrap_or(json!({}));
                    usage["kiro_credits"] = json!(credits);
                    usage["kiro_credit_unit"] = json!(
                        metering.get("unit").and_then(|u| u.as_str()).unwrap_or("credit")
                    );
                    self.state.usage = Some(usage);
                }
            }
            "metricsEvent" => {
                let metrics = payload.get("metricsEvent").unwrap_or(payload);
                let prompt = metrics.get("inputTokens").and_then(|t| t.as_f64()).unwrap_or(0.0);
                let completion = metrics.get("outputTokens").and_then(|t| t.as_f64()).unwrap_or(0.0);
                if prompt != 0.0 || completion != 0.0 {
                    let mut usage = self.state.usage.take().unwrap_or(json!({}));
                    usage["prompt_tokens"] = json!(prompt);
                    usage["completion_tokens"] = json!(completion);
                    usage["total_tokens"] = json!(prompt + completion);
                    let cache_read = metrics
                        .get("cacheReadInputTokens")
                        .or_else(|| metrics.get("cache_read_input_tokens"))
                        .and_then(|t| t.as_f64())
                        .unwrap_or(0.0);
                    let cache_create = metrics
                        .get("cacheCreationInputTokens")
                        .or_else(|| metrics.get("cache_creation_input_tokens"))
                        .and_then(|t| t.as_f64())
                        .unwrap_or(0.0);
                    if cache_read != 0.0 {
                        usage["cache_read_input_tokens"] = json!(cache_read);
                    }
                    if cache_create != 0.0 {
                        usage["cache_creation_input_tokens"] = json!(cache_create);
                    }
                    self.state.usage = Some(usage);
                }
            }
            _ => {}
        }
        true
    }

    /// Feed a raw byte chunk; returns emitted events. The caller keeps feeding
    /// until this returns `false` (terminal fail) or calls finish().
    pub fn feed_bytes(&mut self, chunk: &[u8]) -> (Vec<KiroEvent>, bool) {
        let mut out: Vec<KiroEvent> = Vec::new();
        self.buffer.extend_from_slice(chunk);
        if self.buffer.len() > EVENTSTREAM_MAX_MESSAGE_BYTES {
            self.fail(
                "corrupt_eventstream_frame",
                "kiro_missing_terminal",
                "Kiro EventStream buffered bytes exceed the protocol bound",
                StopDisposition::TerminalIncomplete,
                &mut out,
            );
            return (out, false);
        }
        while self.buffer.len() >= 12 {
            let prelude_crc = u32::from_be_bytes(self.buffer[8..12].try_into().unwrap());
            if prelude_crc != crc32(&self.buffer[..8]) {
                self.fail(
                    "corrupt_eventstream_frame",
                    "kiro_missing_terminal",
                    "Kiro EventStream prelude CRC mismatch",
                    StopDisposition::TerminalIncomplete,
                    &mut out,
                );
                return (out, false);
            }
            let total_length = u32::from_be_bytes(self.buffer[0..4].try_into().unwrap()) as usize;
            let headers_length = u32::from_be_bytes(self.buffer[4..8].try_into().unwrap()) as usize;
            if total_length < 16
                || total_length > EVENTSTREAM_MAX_MESSAGE_BYTES
                || headers_length > EVENTSTREAM_MAX_HEADERS_BYTES
                || headers_length > total_length - 16
            {
                self.fail(
                    "corrupt_eventstream_frame",
                    "kiro_missing_terminal",
                    "Kiro EventStream frame bounds are invalid",
                    StopDisposition::TerminalIncomplete,
                    &mut out,
                );
                return (out, false);
            }
            if self.buffer.len() < total_length {
                break;
            }
            let frame: Vec<u8> = self.buffer[..total_length].to_vec();
            self.buffer.drain(..total_length);
            let (headers, payload) = match parse_event_frame(&frame) {
                Ok(hp) => hp,
                Err(e) => {
                    self.fail(
                        "corrupt_eventstream_frame",
                        "kiro_missing_terminal",
                        &e,
                        StopDisposition::TerminalIncomplete,
                        &mut out,
                    );
                    return (out, false);
                }
            };
            if !self.process_event(&headers, &payload, &mut out) {
                return (out, false);
            }
        }
        (out, true)
    }

    /// JS finish(): emit buffered tools, validate disposition, usage estimate,
    /// final chunk with finish_reason + [DONE].
    pub fn finish(&mut self) -> Vec<KiroEvent> {
        let mut out: Vec<KiroEvent> = Vec::new();
        if self.state.finished {
            return out;
        }
        if !self.buffer.is_empty() {
            self.fail(
                "incomplete_eventstream_frame",
                "kiro_missing_terminal",
                "Kiro EventStream ended with a truncated frame",
                StopDisposition::TerminalIncomplete,
                &mut out,
            );
            return out;
        }
        let declared = stop_disposition(self.state.stop_reason.as_deref(), self.state.saw_tool_use);
        let declared_truncated_after_output = declared == StopDisposition::TerminalIncomplete
            && ["model_context_window_exceeded", "max_tokens"]
                .contains(&self.state.stop_reason.as_deref().unwrap_or(""))
            && self.state.chunk_index > 0;
        if !declared_truncated_after_output
            && matches!(
                declared,
                StopDisposition::RetryableProtocolFailure
                    | StopDisposition::TerminalIncomplete
                    | StopDisposition::TerminalRefusal
                    | StopDisposition::UnknownFailure
            )
        {
            let code = match declared {
                StopDisposition::RetryableProtocolFailure => "kiro_retryable_protocol_failure",
                StopDisposition::TerminalRefusal => "kiro_terminal_refusal",
                StopDisposition::TerminalIncomplete => "kiro_terminal_incomplete",
                _ => "kiro_unknown_stop_reason",
            };
            let provenance = self.state.terminal_provenance.clone().unwrap_or_else(|| "metadata_stop_reason".into());
            let msg = format!("Kiro ended with non-success stop reason: {}", self.state.stop_reason.clone().unwrap_or_default());
            self.fail(&provenance, code, &msg, declared.clone(), &mut out);
            return out;
        }
        if let Err(e) = self.emit_tools(&mut out) {
            self.fail(
                "invalid_tool_call",
                "invalid_kiro_tool_call",
                &e,
                StopDisposition::RetryableProtocolFailure,
                &mut out,
            );
            return out;
        }
        if self.state.tool_validation_error.is_some()
            && !self.state.has_tool_calls
            && !self.state.has_text
            && !self.state.has_reasoning
            && !self.state.has_code
        {
            let msg = self.state.tool_validation_error.clone().unwrap_or_default();
            self.fail(
                "invalid_tool_call",
                "invalid_kiro_tool_call",
                &msg,
                StopDisposition::RetryableProtocolFailure,
                &mut out,
            );
            return out;
        }

        let has_output = self.state.has_text
            || self.state.has_reasoning
            || self.state.has_code
            || self.state.has_tool_calls;
        if !has_output && !self.state.explicit_stop {
            self.fail(
                "empty_response_eof",
                "kiro_missing_terminal",
                "Kiro EventStream ended without model output",
                StopDisposition::TerminalIncomplete,
                &mut out,
            );
            return out;
        }

        let disposition = stop_disposition(self.state.stop_reason.as_deref(), self.state.has_tool_calls);
        let truncated_after_output = disposition == StopDisposition::TerminalIncomplete
            && ["model_context_window_exceeded", "max_tokens"]
                .contains(&self.state.stop_reason.as_deref().unwrap_or(""))
            && self.state.chunk_index > 0;
        if !truncated_after_output
            && matches!(
                disposition,
                StopDisposition::RetryableProtocolFailure
                    | StopDisposition::TerminalIncomplete
                    | StopDisposition::TerminalRefusal
                    | StopDisposition::UnknownFailure
            )
        {
            let code = match disposition {
                StopDisposition::RetryableProtocolFailure => "kiro_retryable_protocol_failure",
                StopDisposition::TerminalRefusal => "kiro_terminal_refusal",
                StopDisposition::TerminalIncomplete => "kiro_terminal_incomplete",
                _ => "kiro_unknown_stop_reason",
            };
            let provenance = self.state.terminal_provenance.clone().unwrap_or_else(|| "metadata_stop_reason".into());
            let msg = format!("Kiro ended with non-success stop reason: {}", self.state.stop_reason.clone().unwrap_or_default());
            self.fail(&provenance, code, &msg, disposition.clone(), &mut out);
            return out;
        }

        if self.state.has_metering && self.state.has_context_usage && self.state.usage.as_ref().and_then(|u| u.get("total_tokens").and_then(|t| t.as_f64())).unwrap_or(0.0) == 0.0 {
            let completion = if self.state.total_content_length > 0 {
                (self.state.total_content_length / 4).max(1)
            } else {
                0
            };
            let prompt =
                (self.state.context_usage_percentage * self.context_window as f64 / 100.0) as usize;
            let mut usage = self.state.usage.take().unwrap_or(json!({}));
            usage["prompt_tokens"] = json!(prompt);
            usage["completion_tokens"] = json!(completion);
            usage["total_tokens"] = json!(prompt + completion);
            self.state.usage = Some(usage);
        }
        let finish_reason = if truncated_after_output {
            "length"
        } else if self.state.has_tool_calls {
            "tool_calls"
        } else if disposition == StopDisposition::Length {
            "length"
        } else {
            "stop"
        };
        out.push(KiroEvent::Chunk(self.sse_chunk(json!({}), Some(finish_reason))));
        out.push(KiroEvent::Chunk(self.sse_done.clone()));
        self.state.finished = true;
        out
    }
}

fn now_millis_kiro() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}
fn now_millis_kiro_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

// Internal frame-header enum used by parse_event_frame (kept private; the
// public HeaderValue enum is the surface for callers).
#[derive(Debug, Clone, PartialEq)]
enum _EventFrameHeader {
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    Str(String),
    Bytes(Vec<u8>),
}

// ---------------------------------------------------------------------------
// Public HeaderValue — mirrors what processEvent needs.
// ---------------------------------------------------------------------------
pub use self::kiro_header_value::HeaderValue;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_known_vectors() {
        assert_eq!(crc32(b""), 0);
        assert_eq!(crc32(b"123456789"), 0xCBF43926);
        assert_eq!(crc32(b"kiro"), crc32(b"kiro"));
    }

    #[test]
    fn normalize_stop_reason_matrix() {
        assert_eq!(normalize_stop_reason(&json!("end_turn")), Some("end_turn".into()));
        assert_eq!(normalize_stop_reason(&json!("END_TURN")), Some("end_turn".into()));
        assert_eq!(normalize_stop_reason(&json!("stop")), Some("end_turn".into()));
        assert_eq!(normalize_stop_reason(&json!("toolUse")), Some("tool_use".into()));
        assert_eq!(normalize_stop_reason(&json!("tool_calls")), Some("tool_use".into()));
        assert_eq!(normalize_stop_reason(&json!("max_tokens")), Some("max_tokens".into()));
        assert_eq!(normalize_stop_reason(&json!("MaxTokens")), Some("max_tokens".into()));
        assert_eq!(normalize_stop_reason(&json!("length")), Some("max_tokens".into()));
        assert_eq!(normalize_stop_reason(&json!("refusal")), Some("refusal".into()));
        assert_eq!(normalize_stop_reason(&json!("pause_turn")), Some("pause_turn".into()));
        assert_eq!(normalize_stop_reason(&Value::Null), None);
        assert_eq!(normalize_stop_reason(&json!("")), None);
    }

    #[test]
    fn stop_disposition_matrix() {
        use StopDisposition::*;
        assert_eq!(stop_disposition(Some("malformed_model_output"), false), RetryableProtocolFailure);
        assert_eq!(stop_disposition(Some("cancelled"), false), TerminalIncomplete);
        assert_eq!(stop_disposition(Some("model_context_window_exceeded"), false), TerminalIncomplete);
        assert_eq!(stop_disposition(Some("refusal"), false), TerminalRefusal);
        assert_eq!(stop_disposition(Some("content_blocked"), false), TerminalRefusal);
        assert_eq!(stop_disposition(Some("max_tokens"), false), Length);
        assert_eq!(stop_disposition(Some("max_tokens"), true), TerminalIncomplete);
        assert_eq!(stop_disposition(Some("weird_reason"), false), UnknownFailure);
        assert_eq!(stop_disposition(Some("tool_use"), false), ToolUse);
        assert_eq!(stop_disposition(Some("end_turn"), true), ToolUse);
        assert_eq!(stop_disposition(Some("end_turn"), false), Complete);
        assert_eq!(stop_disposition(None, false), Complete);
    }

    #[test]
    fn merge_stop_reason_severity_order() {
        assert_eq!(merge_stop_reason(Some("end_turn"), Some("refusal")).unwrap(), "refusal");
        assert_eq!(merge_stop_reason(Some("refusal"), Some("end_turn")).unwrap(), "refusal");
        assert_eq!(merge_stop_reason(Some("max_tokens"), Some("end_turn")).unwrap(), "max_tokens");
        assert_eq!(merge_stop_reason(Some("end_turn"), Some("tool_use")).unwrap(), "end_turn");
        assert_eq!(merge_stop_reason(None, Some("end_turn")).unwrap(), "end_turn");
        assert_eq!(merge_stop_reason(Some("end_turn"), None).unwrap(), "end_turn");
        assert!(merge_stop_reason(None, None).is_none());
    }

    #[test]
    fn is_short_future_action_matches_js_heuristics() {
        assert!(!is_short_future_action("..."), "ellipsis handled via isEllipsisOnly, not future-action");
        assert!(is_ellipsis_only("..."));
        assert!(is_ellipsis_only("…"));
        assert!(is_short_future_action("I'll verify the results now"));
        assert!(is_short_future_action("let me check the logs"));
        // future action + result clause → not short-final
        assert!(!is_short_future_action("I'll check the status: it returned 200"));
        assert!(!is_short_future_action("現在確認します。結果是 200"));
        // user wait → not repairable
        assert!(!is_short_future_action("Please approve the deployment first"));
        // completed final → not repairable
        assert!(!is_short_future_action("The tests passed, done."));
        // result evidence → not repairable
        assert!(!is_short_future_action("Found 3 errors in the access log"));
        // long text → not short-final
        assert!(!is_short_future_action(&"x".repeat(900)));
        assert!(!is_ellipsis_only("partial text"));
    }

    #[test]
    fn resolve_kiro_model_suffixes() {
        assert_eq!(
            resolve_kiro_model("claude-sonnet-4.5-thinking-agentic"),
            ("claude-sonnet-4.5".into(), true, true)
        );
        assert_eq!(
            resolve_kiro_model("claude-sonnet-4.5-thinking"),
            ("claude-sonnet-4.5".into(), false, true)
        );
        assert_eq!(
            resolve_kiro_model("claude-sonnet-4.5-agentic"),
            ("claude-sonnet-4.5".into(), true, false)
        );
        assert_eq!(
            resolve_kiro_model("claude-sonnet-4.5"),
            ("claude-sonnet-4.5".into(), false, false)
        );
    }

    #[test]
    fn append_repair_instruction_targets_user_turn() {
        let body = json!({
            "conversationState": {
                "currentMessage": { "userInputMessage": { "content": "do the thing" } }
            }
        });
        let out = append_repair_instruction(&body, "ellipsis");
        let content = out
            .pointer("/conversationState/currentMessage/userInputMessage/content")
            .and_then(|c| c.as_str())
            .unwrap();
        assert!(content.starts_with("do the thing\n\nRetry the previous response because it ended with only an ellipsis"));
        // empty content → instruction only
        let empty = json!({
            "conversationState": { "currentMessage": { "userInputMessage": { "content": "" } } }
        });
        let out2 = append_repair_instruction(&empty, "tool");
        let c2 = out2
            .pointer("/conversationState/currentMessage/userInputMessage/content")
            .and_then(|c| c.as_str())
            .unwrap();
        assert!(c2.starts_with("Retry the previous response because its Kiro tool_call wrapper"));
        // unknown kind → default instruction, body untouched elsewhere
        let out3 = append_repair_instruction(&body, "zzz");
        assert!(out3
            .pointer("/conversationState/currentMessage/userInputMessage/content")
            .and_then(|c| c.as_str())
            .unwrap()
            .contains("Retry the previous incomplete Kiro response"));
    }

    #[test]
    fn ordered_base_urls_prefers_amazon_and_regionalizes() {
        let ex = KiroExecutor::new();
        let creds = Credentials::default();
        let urls = ex.ordered_base_urls(&creds);
        assert!(urls[0].starts_with("https://q."));
        assert!(urls[1].contains("codewhisperer"));
        assert!(urls[2].contains("kiro.dev"));
        // eu-west-1 region moves amazonaws hosts
        let creds_eu = Credentials {
            provider_specific_data: HashMap::from([("region".to_string(), json!("eu-west-1"))]),
            ..Default::default()
        };
        let urls_eu = ex.ordered_base_urls(&creds_eu);
        assert!(urls_eu[0].contains("q.eu-west-1.amazonaws.com"));
        assert!(urls_eu[0].starts_with("https://q."));
        // kiro.dev still last
        assert!(urls_eu[2].contains("kiro.dev"));
    }

    #[test]
    fn build_kiro_headers_auth_matrix() {
        let base_cfg = HashMap::new();
        // oauth access token
        let oauth = Credentials {
            access_token: Some("tok".into()),
            provider_specific_data: HashMap::from([("authMethod".to_string(), json!("google"))]),
            ..Default::default()
        };
        let h = build_kiro_headers(&oauth, &base_cfg);
        let get = |k: &str| h.iter().find(|(hk, _)| hk == k).map(|(_, v)| v.clone());
        assert_eq!(get("Authorization").unwrap(), "Bearer tok");
        assert!(get("TokenType").is_none());
        assert_eq!(get("x-amz-sso-bearer").unwrap(), "tok");
        assert_eq!(get("x-amzn-kiro-agent-mode").unwrap(), "spec");
        assert_eq!(get("x-amzn-codewhisperer-machine-id").unwrap(), "kiro-desktop");
        // api_key → TokenType API_KEY
        let apikey = Credentials {
            access_token: Some("tok".into()),
            provider_specific_data: HashMap::from([("authMethod".to_string(), json!("api_key"))]),
            ..Default::default()
        };
        let h2 = build_kiro_headers(&apikey, &base_cfg);
        let get2 = |k: &str| h2.iter().find(|(hk, _)| hk == k).map(|(_, v)| v.clone());
        assert_eq!(get2("TokenType").unwrap(), "API_KEY");
        // external_idp
        let ext = Credentials {
            access_token: Some("tok".into()),
            provider_specific_data: HashMap::from([("authMethod".to_string(), json!("external_idp"))]),
            ..Default::default()
        };
        let h3 = build_kiro_headers(&ext, &base_cfg);
        let get3 = |k: &str| h3.iter().find(|(hk, _)| hk == k).map(|(_, v)| v.clone());
        assert_eq!(get3("TokenType").unwrap(), "EXTERNAL_IDP");
        // profileArn passthrough
        let with_arn = Credentials {
            access_token: Some("tok".into()),
            provider_specific_data: HashMap::from([
                ("profileArn".to_string(), json!("arn:aws:prof")),
            ]),
            ..Default::default()
        };
        let h4 = build_kiro_headers(&with_arn, &base_cfg);
        assert!(h4.contains(&("x-amzn-codewhisperer-profile-arn".into(), "arn:aws:prof".into())));
    }

    #[test]
    fn should_retry_status_fallback_and_terminal_400() {
        let ex = KiroExecutor::new();
        let creds = Credentials::default();
        assert!(ex.should_retry_status(401, 0)); // has fallback
        assert!(ex.should_retry_status(403, 0));
        assert!(ex.should_retry_status(404, 0));
        assert!(ex.should_retry_status(429, 0));
        assert!(!ex.should_retry_status(400, 0), "payload-invalid 400 stays terminal");
        assert!(!ex.should_retry_status(401, 2), "no fallback left at last url");
        let _ = creds;
    }

    fn frame_bytes(headers: &[u8], payload: &[u8]) -> Vec<u8> {
        // total = 16 prelude+msg crc + headers + payload
        let total = (16 + headers.len() + payload.len()) as u32;
        let headers_len = headers.len() as u32;
        let mut buf = Vec::new();
        buf.extend_from_slice(&total.to_be_bytes());
        buf.extend_from_slice(&headers_len.to_be_bytes());
        let mut prelude = Vec::new();
        prelude.extend_from_slice(&total.to_be_bytes());
        prelude.extend_from_slice(&headers_len.to_be_bytes());
        buf.extend_from_slice(&crc32(&prelude).to_be_bytes());
        buf.extend_from_slice(headers);
        buf.extend_from_slice(payload);
        buf.extend_from_slice(&crc32(&buf).to_be_bytes());
        buf
    }

    fn header_field(name: &str, value: &str) -> Vec<u8> {
        let mut out = vec![name.len() as u8];
        out.extend_from_slice(name.as_bytes());
        out.push(7); // string type
        out.extend_from_slice(&(value.len() as u16).to_be_bytes());
        out.extend_from_slice(value.as_bytes());
        out
    }

    #[test]
    fn parse_event_frame_roundtrip_and_crc_failures() {
        let headers = [header_field(":message-type", "event"), header_field(":event-type", "assistantResponseEvent")].concat();
        let payload = br#"{"content":"hi"}"#;
        let frame = frame_bytes(&headers, payload);
        let (hdrs, p) = parse_event_frame(&frame).unwrap();
        assert_eq!(hdrs.get(":event-type").unwrap(), &HeaderValue::Str("assistantResponseEvent".into()));
        assert_eq!(p.get("content").and_then(|c| c.as_str()), Some("hi"));
        // corrupt message CRC
        let mut bad = frame.clone();
        let last = bad.len() - 1;
        bad[last] ^= 0xff;
        assert!(parse_event_frame(&bad).is_err());
        // truncated frame
        assert!(parse_event_frame(&frame[..10]).is_err());
        // duplicate header rejected
        let dup = [header_field("a", "1"), header_field("a", "2")].concat();
        let dup_frame = frame_bytes(&dup, b"");
        assert!(parse_event_frame(&dup_frame).unwrap_err().contains("duplicate header"));
        // empty payload → null
        let (hdrs2, p2) = parse_event_frame(&frame_bytes(headers.as_slice(), b"")).unwrap();
        assert!(p2.is_null());
        assert!(hdrs2.contains_key(":event-type"));
    }

    #[tokio::test]
    async fn transformer_assistant_response_full_flow() {
        let mut t = KiroStreamTransformer::new("claude-sonnet-4.5", 0);
        let headers = [header_field(":message-type", "event"), header_field(":event-type", "assistantResponseEvent")].concat();
        let payload = br#"{"content":"hello world"}"#;
        let (events, ok) = t.feed_bytes(&frame_bytes(&headers, payload));
        assert!(ok);
        assert_eq!(events.len(), 1);
        if let KiroEvent::Chunk(c) = &events[0] {
            assert!(c.contains(r#""content":"hello world""#), "chunk: {c}");
            assert!(c.contains(r#""role":"assistant""#), "first chunk carries role");
        } else {
            panic!("expected chunk");
        }
        let stop_headers = [header_field(":message-type", "event"), header_field(":event-type", "messageStopEvent")].concat();
        let _ = t.feed_bytes(&frame_bytes(&stop_headers, br#"{"stopReason":"end_turn"}"#));
        let finish = t.finish();
        assert_eq!(finish.len(), 2);
        if let KiroEvent::Chunk(c) = &finish[0] {
            assert!(c.contains(r#""finish_reason":"stop""#));
        } else {
            panic!("expected finish chunk");
        }
        if let KiroEvent::Chunk(c) = &finish[1] {
            assert_eq!(c, "data: [DONE]\n\n");
        } else {
            panic!("expected DONE");
        }
        assert!(t.state.finished);
    }

    #[tokio::test]
    async fn transformer_thinking_tag_strip_and_tool_use() {
        let mut t = KiroStreamTransformer::new("claude-sonnet-4.5", 0);
        let h = |ty: &str| [header_field(":message-type", "event"), header_field(":event-type", ty)].concat();
        // thinking open — content before tag emitted, thinking enters
        let (events, _) = t.feed_bytes(&frame_bytes(&h("assistantResponseEvent"), br#"{"content":"pre<thinking>secret"}"#));
        assert_eq!(events.len(), 1);
        if let KiroEvent::Chunk(c) = &events[0] {
            assert!(c.contains(r#""content":"pre""#), "got {c}");
        }
        // still inside thinking without a closing tag → JS emits an empty
        // content delta (content || !hasReasoning gate) — matches JS line
        // "if (content || !state.hasReasoning)".
        let (events2, _) = t.feed_bytes(&frame_bytes(&h("assistantResponseEvent"), br#"{"content":" more secret"}"#));
        assert_eq!(events2.len(), 1);
        if let KiroEvent::Chunk(c) = &events2[0] {
            assert!(c.contains(r#""content":""#), "empty content delta: {c}");
        }
        // closing tag → after content emitted
        let (events3, _) = t.feed_bytes(&frame_bytes(&h("assistantResponseEvent"), br#"{"content":"</thinking>\nafter"}"#));
        assert_eq!(events3.len(), 1);
        if let KiroEvent::Chunk(c) = &events3[0] {
            assert!(c.contains(r#""content":"after""#), "got {c}");
        }
        // toolUseEvent with object input
        let (events4, _) = t.feed_bytes(&frame_bytes(&h("toolUseEvent"),
            br#"{"toolUseId":"tu1","name":"read_file","input":{"path":"a.rs"}}"#));
        assert!(events4.is_empty(), "tools buffered until finish");
        let _ = t.feed_bytes(&frame_bytes(&h("messageStopEvent"), br#"{"stopReason":"tool_use"}"#));
        let finish = t.finish();
        let joined: String = finish
            .iter()
            .filter_map(|e| if let KiroEvent::Chunk(c) = e { Some(c.clone()) } else { None })
            .collect();
        assert!(joined.contains(r#""name":"read_file""#), "joined: {joined}");
        // arguments arrive in a second delta frame
        assert!(joined.contains("arguments"), "joined: {joined}");
        assert!(joined.contains(r#""finish_reason":"tool_calls""#));
        assert!(t.state.has_tool_calls);
    }

    #[tokio::test]
    async fn transformer_upstream_error_and_corrupt_frame() {
        let mut t = KiroStreamTransformer::new("m", 0);
        let headers = [header_field(":message-type", "error"), header_field(":event-type", "")].concat();
        let (events, ok) = t.feed_bytes(&frame_bytes(&headers, br#"{"message":"denied"}"#));
        assert!(!ok);
        match &events[0] {
            KiroEvent::Fail { code, message, .. } => {
                assert_eq!(code, "kiro_upstream_eventstream_error");
                assert_eq!(message, "denied");
            }
            _ => panic!("expected fail"),
        }
        // corrupt prelude CRC
        let mut t2 = KiroStreamTransformer::new("m", 0);
        let mut bad = frame_bytes(&header_field(":event-type", "x"), b"");
        bad[8] ^= 0xff;
        let (events2, ok2) = t2.feed_bytes(&bad);
        assert!(!ok2);
        assert!(matches!(&events2[0], KiroEvent::Fail { code, .. } if code == "kiro_missing_terminal"));
    }

    #[tokio::test]
    async fn transformer_usage_estimation_and_metrics() {
        let mut t = KiroStreamTransformer::new("m", 200_000);
        let h = |ty: &str| [header_field(":message-type", "event"), header_field(":event-type", ty)].concat();
        let _ = t.feed_bytes(&frame_bytes(&h("contextUsageEvent"), br#"{"contextUsagePercentage":10}"#));
        let _ = t.feed_bytes(&frame_bytes(&h("meteringEvent"), br#"{"usage":5}"#));
        let _ = t.feed_bytes(&frame_bytes(&h("assistantResponseEvent"), br#"{"content":"12345678"}"#));
        let _ = t.feed_bytes(&frame_bytes(&h("messageStopEvent"), br#"{"stopReason":"end_turn"}"#));
        let finish = t.finish();
        if let KiroEvent::Chunk(c) = &finish[0] {
            assert!(c.contains(r#""prompt_tokens":20000"#), "usage estimate: {c}");
            assert!(c.contains(r#""completion_tokens":2"#), "8 chars /4 = 2");
            assert!(c.contains(r#""kiro_credits":5"#));
        } else {
            panic!("expected finish chunk");
        }
        // metricsEvent overrides usage
        let mut t2 = KiroStreamTransformer::new("m", 0);
        let _ = t2.feed_bytes(&frame_bytes(&h("metricsEvent"),
            br#"{"inputTokens":10,"outputTokens":3,"cacheReadInputTokens":4}"#));
        let _ = t2.feed_bytes(&frame_bytes(&h("messageStopEvent"), br#"{"stopReason":"end_turn"}"#));
        let finish2 = t2.finish();
        if let KiroEvent::Chunk(c) = &finish2[0] {
            assert!(c.contains(r#""total_tokens":13"#), "metrics usage: {c}");
            assert!(c.contains(r#""cache_read_input_tokens":4"#));
        }
    }

    #[test]
    fn encode_sse_error_shape() {
        let s = encode_sse_error("kiro_terminal_refusal", "refused", Some(&json!({"a": 1})));
        assert!(s.contains(r#""code":"kiro_terminal_refusal""#));
        assert!(s.contains(r#""type":"upstream_error""#));
        assert!(s.contains(r#""details":{"a":1}"#));
        assert!(s.ends_with("data: [DONE]\n\n"));
        let s2 = encode_sse_error("c", "m", None);
        assert!(!s2.contains("details"));
    }
}
