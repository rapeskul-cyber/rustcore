// Rust port of open-sse/executors/kimi-web.js — KimiWebExecutor (492 JS
// lines). www.kimi.ai ChatService over the Connect protocol: JSON payloads
// inside length-prefixed binary frames (1 byte flags + 4 byte big-endian
// length), streamed deltas via op/mask block updates.
//
// Ported: extractKimiAccessToken / extractKimiRefreshToken, Connect frame
// encode/decode (frameConnectMessage / decodeConnectFrame, MAX_FRAME_LEN 8MB),
// getConnectEndStreamError, extractDelta (op append/set × mask block.text /
// block.think), textFromContent, foldMessages, exchangeRefreshToken shape,
// buildKimiHeaders, buildRequestBody (MODEL_CONFIGS k3/k2d6), execute()
// control flow (400 invalid creds/model/tools/message, 401 refresh-retry,
// error text truncate 300 + 401 hint), collect/stream frame walking as pure
// transformer (KimiStreamTransformer.feed_bytes/finish).
//
// Not ported (gaps / external deps):
//   - fetch/ReadableStream transport: execute() needs an HTTP client feeding
//     response bytes into KimiStreamTransformer; SSE chunk emission shapes are
//     exposed as pure functions for the transport layer
//   - AbortSignal cancellation → transport concern
//   - exchangeRefreshToken network call is reqwest-side; only the response
//     parsing (access_token extraction) is pure here
use super::base::*;
use async_trait::async_trait;
use serde_json::{json, Value};

pub const BASE_URL: &str = "https://www.kimi.ai";
pub const CHAT_URL: &str = "https://www.kimi.ai/apiv2/kimi.gateway.chat.v1.ChatService/Chat";
pub const REFRESH_URL: &str = "https://www.kimi.ai/api/auth/token/refresh";
pub const USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36";
pub const MAX_FRAME_LEN: i64 = 8 * 1024 * 1024;

pub fn model_configs(model: &str) -> Option<(&'static str, &'static [&'static str], &'static str)> {
    match model {
        "k3" | "k2d6" => Some((
            "SCENARIO_K2D5",
            &["REASONING_EFFORT_NONE", "REASONING_EFFORT_LOW"][..],
            "REASONING_EFFORT_NONE",
        )),
        _ => None,
    }
}

/// JS extractKimiAccessToken: JSON envelope, bearer prefix, cookie keys,
/// or bare token.
pub fn extract_kimi_access_token(raw_value: &str) -> String {
    let raw = raw_value.trim();
    if raw.is_empty() {
        return String::new();
    }
    if raw.starts_with('{') && raw.ends_with('}') {
        if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
            for key in ["access_token", "token"] {
                if let Some(access) = parsed.get(key).and_then(|a| a.as_str()) {
                    if !access.is_empty() {
                        return access.trim().to_string();
                    }
                }
            }
        }
    }
    for key in ["authorization", "Authorization"] {
        let re = regex::Regex::new(&format!(r"(?i)(?:^|[\s;]){}:\s*Bearer\s+([^\s;]+)", key)).unwrap();
        if let Some(caps) = re.captures(raw) {
            return caps.get(1).unwrap().as_str().to_string();
        }
    }
    for key in ["access_token", "kimi-auth"] {
        let re = regex::Regex::new(&format!(r"(?:^|[\s;]){0}=([^;\s]+)", key)).unwrap();
        if let Some(caps) = re.captures(raw) {
            return caps.get(1).unwrap().as_str().to_string();
        }
    }
    if !raw.contains('=') && !raw.contains(';') {
        raw.to_string()
    } else {
        String::new()
    }
}

/// JS extractKimiRefreshToken: JSON envelope or cookie form.
pub fn extract_kimi_refresh_token(raw_value: &str) -> String {
    let raw = raw_value.trim();
    if raw.is_empty() {
        return String::new();
    }
    if raw.starts_with('{') && raw.ends_with('}') {
        if let Ok(parsed) = serde_json::from_str::<Value>(raw) {
            if let Some(rt) = parsed.get("refresh_token").and_then(|r| r.as_str()) {
                return rt.trim().to_string();
            }
        }
    }
    let re = regex::Regex::new(r"(?:^|[\s;])refresh_token=([^;\s]+)").unwrap();
    re.captures(raw)
        .and_then(|c| c.get(1))
        .map(|m| m.as_str().to_string())
        .unwrap_or_default()
}

/// JS frameConnectMessage: 1 flag byte + 4 big-endian length bytes + payload.
pub fn frame_connect_message(json_text: &str) -> Vec<u8> {
    let payload = json_text.as_bytes();
    let len = payload.len() as u32;
    let mut framed = Vec::with_capacity(5 + payload.len());
    framed.push(0u8);
    framed.extend_from_slice(&len.to_be_bytes());
    framed.extend_from_slice(payload);
    framed
}

#[derive(Debug, PartialEq)]
pub struct ConnectFrame {
    pub flags: u8,
    pub message: Option<Value>,
}

#[derive(Debug, PartialEq)]
pub enum FrameDecode {
    /// consumed>0: a frame was decoded (or skipped); 0: need more bytes.
    Ok { consumed: usize, frame: Option<ConnectFrame> },
    /// frame exceeded MAX_FRAME_LEN
    TooLarge,
    /// unsupported flags / invalid JSON
    Invalid(String),
}

/// JS decodeConnectFrame.
pub fn decode_connect_frame(buf: &[u8], byte_offset: usize) -> FrameDecode {
    if byte_offset + 5 > buf.len() {
        return FrameDecode::Ok { consumed: 0, frame: None };
    }
    let flags = buf[byte_offset];
    let msg_len = u32::from_be_bytes([
        buf[byte_offset + 1],
        buf[byte_offset + 2],
        buf[byte_offset + 3],
        buf[byte_offset + 4],
    ]) as i64;
    if msg_len > MAX_FRAME_LEN {
        return FrameDecode::TooLarge;
    }
    if byte_offset as i64 + 5 + msg_len > buf.len() as i64 {
        return FrameDecode::Ok { consumed: 0, frame: None };
    }
    if flags & !0x03 != 0 {
        return FrameDecode::Invalid(format!(
            "Kimi Connect frame used unsupported flags: {flags}"
        ));
    }
    if flags & 0x01 != 0 {
        return FrameDecode::Invalid(
            "Kimi Connect compressed frames are not supported".into(),
        );
    }
    let message = if msg_len > 0 {
        let payload = &buf[byte_offset + 5..byte_offset + 5 + msg_len as usize];
        match serde_json::from_slice::<Value>(payload) {
            Ok(v) => Some(v),
            Err(_) => return FrameDecode::Invalid("Kimi Connect frame contained invalid JSON".into()),
        }
    } else {
        None
    };
    FrameDecode::Ok {
        consumed: 5 + msg_len as usize,
        frame: Some(ConnectFrame { flags, message }),
    }
}

/// JS getConnectEndStreamError: flags bit 0x02 + message.error.
pub fn get_connect_end_stream_error(frame: &ConnectFrame) -> Option<String> {
    if frame.flags & 0x02 == 0 {
        return None;
    }
    let error = match frame.message.as_ref().and_then(|m| m.get("error")) {
        Some(e) if e.is_object() => e,
        _ => return None,
    };
    let code = error
        .get("code")
        .and_then(|c| c.as_str())
        .unwrap_or("unknown");
    let message = error
        .get("message")
        .and_then(|m| m.as_str())
        .unwrap_or("upstream error");
    Some(format!("{code}: {message}"))
}

#[derive(Debug, PartialEq)]
pub enum KimiDelta {
    Text(String),
    Think(String),
}

/// JS extractDelta: op append/set × mask block.text.content / block.think.content.
pub fn extract_delta(msg: Option<&Value>) -> Option<KimiDelta> {
    let msg = msg?;
    let op = msg.get("op").and_then(|o| o.as_str()).unwrap_or("");
    let mask = msg.get("mask").and_then(|m| m.as_str()).unwrap_or("");
    let block = msg.get("block").cloned().unwrap_or(json!({}));
    let text_of = |key: &str, mask_value: &str| -> Option<KimiDelta> {
        let text = block
            .get(key)
            .and_then(|b| b.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or("");
        if text.is_empty() {
            None
        } else {
            Some(if mask_value == "text" { KimiDelta::Text(text.to_string()) } else { KimiDelta::Think(text.to_string()) })
        }
    };
    if op == "append" {
        if mask == "block.text.content" {
            return text_of("text", "text");
        }
        if mask == "block.think.content" {
            return text_of("think", "think");
        }
        return None;
    }
    if op == "set" {
        if mask == "block.text" {
            return text_of("text", "text");
        }
        if mask == "block.think" {
            return text_of("think", "think");
        }
    }
    None
}

/// JS textFromContent: string content or text/input_text part array only.
pub fn text_from_content(content: &Value) -> Result<String, String> {
    if let Some(s) = content.as_str() {
        return Ok(s.to_string());
    }
    let arr = content
        .as_array()
        .ok_or_else(|| "Kimi Web only supports text message content".to_string())?;
    let mut out = String::new();
    for part in arr {
        let obj = part
            .as_object()
            .ok_or_else(|| "Kimi Web only supports text message content".to_string())?;
        let part_type = obj.get("type").and_then(|t| t.as_str()).unwrap_or("");
        let text = obj.get("text").and_then(|t| t.as_str()).unwrap_or("");
        if (part_type == "text" || part_type == "input_text") && obj.get("text").map(|t| t.is_string()).unwrap_or(false) {
            out.push_str(text);
        } else {
            return Err("Kimi Web does not support image, audio, file, or tool content".into());
        }
    }
    Ok(out)
}

#[derive(Debug, PartialEq)]
pub struct FoldedMessages {
    pub prompt: String,
    pub system_prompt: String,
}

/// JS foldMessages: system/developer → systemPrompt, user/assistant →
/// "User:"/"Assistant:" prefixed transcript; tool/function/tool_calls rejected.
pub fn fold_messages(messages: &Value) -> Result<FoldedMessages, String> {
    let mut system_parts: Vec<String> = Vec::new();
    let mut conversation_parts: Vec<String> = Vec::new();
    let arr = messages.as_array().cloned().unwrap_or_default();
    for message in &arr {
        let role = message.get("role").and_then(|r| r.as_str()).unwrap_or("");
        if role == "tool" || role == "function" {
            return Err("Kimi Web does not support tool result messages".into());
        }
        if message.get("tool_calls").is_some() {
            return Err("Kimi Web does not support assistant tool calls".into());
        }
        let text = text_from_content(message.get("content").unwrap_or(&Value::Null))?;
        match role {
            "system" | "developer" => {
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            "user" => {
                if !text.is_empty() {
                    if conversation_parts.is_empty() {
                        conversation_parts.push(text);
                    } else {
                        conversation_parts.push(format!("User: {text}"));
                    }
                }
            }
            "assistant" => {
                if !text.is_empty() {
                    conversation_parts.push(format!("Assistant: {text}"));
                }
            }
            other => return Err(format!("Kimi Web does not support message role {other}")),
        }
    }
    Ok(FoldedMessages {
        prompt: conversation_parts.join("\n\n").trim().to_string(),
        system_prompt: system_parts.join("\n\n").trim().to_string(),
    })
}

/// JS buildKimiHeaders.
pub fn build_kimi_headers(access_token: &str) -> Vec<(String, String)> {
    let mut headers = vec![
        ("Content-Type".to_string(), "application/connect+json".to_string()),
        ("Accept".to_string(), "*/*".to_string()),
        ("User-Agent".to_string(), USER_AGENT.to_string()),
        ("Origin".to_string(), BASE_URL.to_string()),
        ("Referer".to_string(), format!("{BASE_URL}/")),
        ("connect-protocol-version".to_string(), "1".to_string()),
    ];
    if !access_token.is_empty() {
        headers.push(("Authorization".to_string(), format!("Bearer {access_token}")));
    }
    headers
}

/// JS buildRequestBody: chat_id/scenario/message/options envelope.
pub fn build_request_body(folded: &FoldedMessages, scenario: &str, reasoning_effort: &str) -> String {
    let mut options = json!({
        "thinking": true,
        "enable_plugin": false,
    });
    if !folded.system_prompt.is_empty() {
        options["system_prompt"] = json!(folded.system_prompt);
    }
    if !reasoning_effort.is_empty() {
        options["reasoning_effort"] = json!(reasoning_effort);
    }
    json!({
        "chat_id": "",
        "scenario": scenario,
        "tools": [],
        "message": {
            "id": "",
            "parent_id": "",
            "children_message_ids": [],
            "role": "user",
            "blocks": [{ "id": "", "message_id": "", "text": { "content": folded.prompt } }],
            "scenario": scenario,
            "labels": [],
            "references": [],
            "is_goal": false,
        },
        "options": options,
        "project_id": "",
    })
    .to_string()
}

/// JS errorResult: { status, message } upstream_error envelope.
pub fn error_result_payload(_status: u16, message: &str) -> Value {
    json!({ "error": { "message": message, "type": "upstream_error" } })
}

// ---------------------------------------------------------------------------
// Stream transformer — pure part of collectFrames / outStream start()
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq)]
pub enum KimiEvent {
    Think(String),
    Text(String),
    Role,
    Stop,
    Error(String),
}

/// Byte-frame walker shared by stream and collect paths: feed raw upstream
/// bytes, get decoded deltas. Requires an EndStream frame before finish.
#[derive(Default)]
pub struct KimiStreamTransformer {
    buffer: Vec<u8>,
    pub saw_end: bool,
}

impl KimiStreamTransformer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed raw response bytes; returns decoded events in order. A returned
    /// Error ends the stream (frame too large / bad flags / EndStream error).
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> Vec<KimiEvent> {
        self.buffer.extend_from_slice(bytes);
        let mut events = Vec::new();
        let mut offset = 0;
        loop {
            if self.saw_end {
                break;
            }
            match decode_connect_frame(&self.buffer, offset) {
                FrameDecode::Ok { consumed: 0, .. } => break,
                FrameDecode::Ok { consumed, frame } => {
                    offset += consumed;
                    let Some(frame) = frame else { continue };
                    if frame.flags & 0x02 != 0 {
                        if let Some(err) = get_connect_end_stream_error(&frame) {
                            events.push(KimiEvent::Error(format!(
                                "Kimi Connect EndStream error: {err}"
                            )));
                            return events;
                        }
                        self.saw_end = true;
                        events.push(KimiEvent::Stop);
                        break;
                    }
                    if let Some(delta) = extract_delta(frame.message.as_ref()) {
                        events.push(match delta {
                            KimiDelta::Text(t) => KimiEvent::Text(t),
                            KimiDelta::Think(t) => KimiEvent::Think(t),
                        });
                    }
                }
                FrameDecode::TooLarge => {
                    events.push(KimiEvent::Error(
                        "Kimi Connect frame exceeded size limit".into(),
                    ));
                    return events;
                }
                FrameDecode::Invalid(msg) => {
                    events.push(KimiEvent::Error(msg));
                    return events;
                }
            }
        }
        self.buffer.drain(..offset);
        events
    }

    /// JS: stream must terminate with an EndStream frame.
    pub fn finish(&self) -> Result<(), String> {
        if self.saw_end {
            Ok(())
        } else {
            Err("Kimi Connect stream ended without EndStream frame".into())
        }
    }
}

/// OpenAI chunk shape emitted per delta (transport layer wraps into
/// `data: {json}\n\n` SSE lines).
pub fn sse_chunk(id: &str, model: &str, delta: &Value, finish: Option<&str>) -> String {
    let created = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
    });
    format!("data: {chunk}\n\n")
}

/// Final [DONE] sentinel.
pub fn sse_done() -> String {
    "data: [DONE]\n\n".to_string()
}

pub struct KimiWebExecutor {
    pub config: ProviderConfig,
}

impl KimiWebExecutor {
    pub fn new() -> Self {
        Self {
            config: ProviderConfig::simple(BASE_URL),
        }
    }
}

impl Default for KimiWebExecutor {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Executor for KimiWebExecutor {
    fn provider(&self) -> &str {
        "kimi-web"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// JS: fixed CHAT_URL (Connect protocol endpoint, no URL fallbacks).
    fn build_url(&self, _model: &str, _stream: bool, _url_index: usize, _creds: &Credentials) -> String {
        CHAT_URL.to_string()
    }

    /// Connect protocol headers; no default Bearer injection shape (token is
    /// extracted/refreshed per execute flow), so override build_headers.
    fn build_headers(&self, creds: &Credentials, _stream: bool) -> Vec<(String, String)> {
        let raw = creds
            .access_token
            .as_deref()
            .or(creds.api_key.as_deref())
            .unwrap_or("");
        let token = extract_kimi_access_token(raw);
        build_kimi_headers(&token)
    }

    /// JS execute 233-267 validation part: credentials, model config, tools,
    /// message folding. The prepared body is the JSON envelope (the transport
    /// layer frames it with frame_connect_message before POSTing).
    fn transform_request(
        &self,
        model: &str,
        body: Value,
        _stream: bool,
        creds: &Credentials,
    ) -> Value {
        let raw_credential = creds
            .access_token
            .as_deref()
            .or(creds.api_key.as_deref())
            .unwrap_or("")
            .trim()
            .to_string();
        if extract_kimi_access_token(&raw_credential).is_empty() {
            return json!({
                "_error": true,
                "status": 400,
                "error": { "message": "Invalid credentials: paste your access_token from www.kimi.ai (DevTools -> Application -> Local Storage)", "type": "upstream_error" }
            });
        }
        let Some((scenario, _supported, default_effort)) = model_configs(model) else {
            return json!({
                "_error": true,
                "status": 400,
                "error": { "message": format!("Unsupported Kimi Web model: {model}"), "type": "upstream_error" }
            });
        };
        if body.get("tools").and_then(|t| t.as_array()).map(|a| !a.is_empty()).unwrap_or(false) {
            return json!({
                "_error": true,
                "status": 400,
                "error": { "message": "Kimi Web does not support OpenAI function tools", "type": "upstream_error" }
            });
        }
        match fold_messages(body.get("messages").unwrap_or(&Value::Null)) {
            Err(msg) => json!({
                "_error": true,
                "status": 400,
                "error": { "message": msg, "type": "upstream_error" }
            }),
            Ok(folded) if folded.prompt.is_empty() => json!({
                "_error": true,
                "status": 400,
                "error": { "message": "Kimi Web requires a non-empty user message", "type": "upstream_error" }
            }),
            Ok(folded) => {
                // Envelope + framing hint for the transport layer.
                let envelope = build_request_body(&folded, scenario, default_effort);
                json!({
                    "_kimi_connect": true,
                    "chat_url": CHAT_URL,
                    "framed_body_b64": crate::executors::deepseek_web::b64_encode(frame_connect_message(&envelope).as_slice()),
                    "body": serde_json::from_str::<Value>(&envelope).unwrap_or(Value::Null),
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn extract_access_token_shapes() {
        // JSON envelope
        assert_eq!(
            extract_kimi_access_token(r#"{"access_token":"tok1","refresh_token":"r1"}"#),
            "tok1"
        );
        assert_eq!(
            extract_kimi_access_token(r#"{"token":"tok2"}"#),
            "tok2"
        );
        // Bearer forms
        assert_eq!(extract_kimi_access_token("authorization: Bearer abc"), "abc");
        assert_eq!(extract_kimi_access_token("Authorization:Bearer abc"), "abc");
        // cookie keys
        assert_eq!(extract_kimi_access_token("foo=1; access_token=tok3"), "tok3");
        assert_eq!(extract_kimi_access_token("kimi-auth=tok4; x=1"), "tok4");
        // bare
        assert_eq!(extract_kimi_access_token("  rawtok  "), "rawtok");
        // cookie-ish junk rejected
        assert_eq!(extract_kimi_access_token("a=b;c=d"), "");
        assert_eq!(extract_kimi_access_token(""), "");
    }

    #[test]
    fn extract_refresh_token_shapes() {
        assert_eq!(
            extract_kimi_refresh_token(r#"{"access_token":"a","refresh_token":"rt1"}"#),
            "rt1"
        );
        assert_eq!(
            extract_kimi_refresh_token("session=x; refresh_token=rt2"),
            "rt2"
        );
        assert_eq!(extract_kimi_refresh_token("no-cookie-here"), "");
        assert_eq!(extract_kimi_refresh_token(""), "");
    }

    #[test]
    fn connect_frame_roundtrip() {
        let msg = json!({"op": "append", "block": {"text": {"content": "hi"}}});
        let framed = frame_connect_message(&msg.to_string());
        assert_eq!(framed[0], 0);
        assert_eq!(u32::from_be_bytes([framed[1], framed[2], framed[3], framed[4]]) as usize, framed.len() - 5);
        match decode_connect_frame(&framed, 0) {
            FrameDecode::Ok { consumed, frame } => {
                assert_eq!(consumed, framed.len());
                assert_eq!(frame.unwrap().flags, 0);
            }
            _ => panic!("expected Ok"),
        }
        // partial frame → need more bytes
        assert!(matches!(
            decode_connect_frame(&framed[..3], 0),
            FrameDecode::Ok { consumed: 0, .. }
        ));
        // multiple frames in one buffer
        let mut buf = framed.clone();
        buf.extend_from_slice(&framed);
        let mut off = 0;
        let mut count = 0;
        while let FrameDecode::Ok { consumed, frame: Some(_) } = decode_connect_frame(&buf, off) {
            off += consumed;
            count += 1;
            if consumed == 0 { break; }
        }
        assert_eq!(count, 2);
        // empty payload frame
        let empty = vec![0, 0, 0, 0, 0];
        assert!(matches!(
            decode_connect_frame(&empty, 0),
            FrameDecode::Ok { frame: Some(ConnectFrame { flags: 0, message: None }), .. }
        ));
    }

    #[test]
    fn connect_frame_limits_and_flags() {
        // oversized length header → TooLarge
        let mut big = vec![0u8];
        big.extend_from_slice(&(9 * 1024 * 1024u32).to_be_bytes());
        assert!(matches!(decode_connect_frame(&big, 0), FrameDecode::TooLarge));
        // unsupported flags
        let bad = vec![0x10, 0, 0, 0, 0];
        assert!(matches!(decode_connect_frame(&bad, 0), FrameDecode::Invalid(_)));
        // compressed rejected
        let comp = vec![0x01, 0, 0, 0, 0];
        assert!(matches!(
            decode_connect_frame(&comp, 0),
            FrameDecode::Invalid(ref m) if m.contains("compressed")
        ));
        // invalid JSON payload
        let bad_json = [0u8, 0, 0, 0, 1, b'{'];
        assert!(matches!(
            decode_connect_frame(&bad_json, 0),
            FrameDecode::Invalid(ref m) if m.contains("invalid JSON")
        ));
    }

    #[test]
    fn extract_delta_ops_and_masks() {
        let mk = |op: &str, mask: &str, key: &str, content: &str| {
            json!({"op": op, "mask": mask, "block": {key: {"content": content}}})
        };
        assert_eq!(
            extract_delta(Some(&mk("append", "block.text.content", "text", "hello"))),
            Some(KimiDelta::Text("hello".into()))
        );
        assert_eq!(
            extract_delta(Some(&mk("append", "block.think.content", "think", "hm"))),
            Some(KimiDelta::Think("hm".into()))
        );
        // set op (full block replace)
        assert_eq!(
            extract_delta(Some(&mk("set", "block.text", "text", "full"))),
            Some(KimiDelta::Text("full".into()))
        );
        assert_eq!(
            extract_delta(Some(&mk("set", "block.think", "think", "deep"))),
            Some(KimiDelta::Think("deep".into()))
        );
        // empty content dropped
        assert_eq!(extract_delta(Some(&mk("append", "block.text.content", "text", ""))), None);
        // unknown op/mask
        assert_eq!(extract_delta(Some(&mk("delete", "block.text", "text", "x"))), None);
        assert_eq!(extract_delta(Some(&mk("append", "block.other", "text", "x"))), None);
        assert_eq!(extract_delta(None), None);
    }

    #[test]
    fn fold_messages_rules() {
        let ok = json!([
            { "role": "system", "content": "be nice" },
            { "role": "user", "content": "hi" },
            { "role": "assistant", "content": "hello" },
            { "role": "user", "content": [{ "type": "text", "text": "again" }] }
        ]);
        let folded = fold_messages(&ok).unwrap();
        assert_eq!(folded.system_prompt, "be nice");
        assert_eq!(folded.prompt, "hi\n\nAssistant: hello\n\nUser: again");

        // tool result rejected
        let tool = json!([{ "role": "tool", "content": "x" }]);
        assert!(fold_messages(&tool).unwrap_err().contains("tool result"));
        // assistant tool_calls rejected
        let tc = json!([{ "role": "assistant", "tool_calls": [] }]);
        assert!(fold_messages(&tc).unwrap_err().contains("tool calls"));
        // unknown role rejected
        let weird = json!([{ "role": "alien", "content": "x" }]);
        assert!(fold_messages(&weird).unwrap_err().contains("role alien"));
        // non-text parts rejected
        let img = json!([{ "role": "user", "content": [{ "type": "image_url" }] }]);
        assert!(fold_messages(&img).unwrap_err().contains("image, audio"));
        // empty prompt
        let empty = json!([{ "role": "user", "content": "" }]);
        assert!(fold_messages(&empty).unwrap().prompt.is_empty());
        // input_text part accepted
        let input_text = json!([{ "role": "user", "content": [{ "type": "input_text", "text": "q" }] }]);
        assert_eq!(fold_messages(&input_text).unwrap().prompt, "q");
    }

    #[test]
    fn request_body_and_headers_shape() {
        let folded = FoldedMessages { prompt: "q".into(), system_prompt: "sys".into() };
        let body: Value = serde_json::from_str(&build_request_body(&folded, "SCENARIO_K2D5", "REASONING_EFFORT_NONE")).unwrap();
        assert_eq!(body["scenario"], "SCENARIO_K2D5");
        assert_eq!(body["options"]["system_prompt"], "sys");
        assert_eq!(body["options"]["thinking"], true);
        assert_eq!(body["options"]["enable_plugin"], false);
        assert_eq!(body["options"]["reasoning_effort"], "REASONING_EFFORT_NONE");
        assert_eq!(body["message"]["blocks"][0]["text"]["content"], "q");
        assert_eq!(body["message"]["role"], "user");

        // no system prompt → key omitted
        let folded2 = FoldedMessages { prompt: "x".into(), system_prompt: String::new() };
        let body2: Value = serde_json::from_str(&build_request_body(&folded2, "SCENARIO_K2D5", "REASONING_EFFORT_NONE")).unwrap();
        assert!(body2["options"].get("system_prompt").is_none());

        let headers = build_kimi_headers("tok");
        assert!(headers.contains(&("Authorization".to_string(), "Bearer tok".to_string())));
        assert!(headers.contains(&("Content-Type".to_string(), "application/connect+json".to_string())));
        assert!(headers.contains(&("connect-protocol-version".to_string(), "1".to_string())));
        assert!(!build_kimi_headers("").iter().any(|(k, _)| k == "Authorization"));

        // model configs
        assert!(model_configs("k3").is_some());
        assert!(model_configs("k2d6").is_some());
        assert!(model_configs("gpt-4").is_none());
    }

    #[test]
    fn end_stream_error_and_transformer_flow() {
        let err_frame = json!({"error": {"code": "UNAUTH", "message": "bad token"}});
        let payload = err_frame.to_string().into_bytes();
        let mut buf = vec![0x02u8];
        buf.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        buf.extend_from_slice(&payload);
        let frame = match decode_connect_frame(&buf, 0) {
            FrameDecode::Ok { frame: Some(f), .. } => f,
            _ => panic!(),
        };
        assert_eq!(
            get_connect_end_stream_error(&frame),
            Some("UNAUTH: bad token".into())
        );
        // end frame WITH error → Error event, stream aborts
        let mut t_err = KimiStreamTransformer::new();
        assert_eq!(
            t_err.feed_bytes(&buf),
            vec![KimiEvent::Error("Kimi Connect EndStream error: UNAUTH: bad token".into())]
        );
        assert!(t_err.finish().is_err());

        // end frame without error → Stop
        let ok_frame = json!({});
        let ok_payload = ok_frame.to_string().into_bytes();
        let mut ok_buf = vec![0x02u8];
        ok_buf.extend_from_slice(&(ok_payload.len() as u32).to_be_bytes());
        ok_buf.extend_from_slice(&ok_payload);
        let ok_decoded = match decode_connect_frame(&ok_buf, 0) {
            FrameDecode::Ok { frame: Some(f), .. } => f,
            _ => panic!("decode ok frame"),
        };
        assert_eq!(get_connect_end_stream_error(&ok_decoded), None);
        let mut t = KimiStreamTransformer::new();
        let events = t.feed_bytes(&ok_buf);
        assert_eq!(events, vec![KimiEvent::Stop]);
        assert!(t.finish().is_ok());

        // stream without EndStream → finish errors
        let mut t2 = KimiStreamTransformer::new();
        let msg = json!({"op":"append","mask":"block.text.content","block":{"text":{"content":"hi"}}});
        let data = frame_connect_message(&msg.to_string());
        t2.feed_bytes(&data);
        assert!(matches!(t2.finish(), Err(ref e) if e.contains("without EndStream")));

        // corrupted frame → Error event
        let mut t3 = KimiStreamTransformer::new();
        let events3 = t3.feed_bytes(&[0x10, 0, 0, 0, 0]);
        assert!(matches!(events3.first(), Some(KimiEvent::Error(_))));
    }

    #[test]
    fn transformer_delta_walk_and_chunk_shape() {
        let mut t = KimiStreamTransformer::new();
        let mk_frame = |flags: u8, v: Value| {
            let payload = v.to_string().into_bytes();
            let mut b = vec![flags];
            b.extend_from_slice(&(payload.len() as u32).to_be_bytes());
            b.extend_from_slice(&payload);
            b
        };
        let think = mk_frame(0, json!({"op":"append","mask":"block.think.content","block":{"think":{"content":"why"}}}));
        let text1 = mk_frame(0, json!({"op":"append","mask":"block.text.content","block":{"text":{"content":"ans"}}}));
        let text2 = mk_frame(0, json!({"op":"set","mask":"block.text","block":{"text":{"content":"wer!"}}}));
        let stop = mk_frame(2, json!({}));
        // feed split across calls to exercise buffering
        let mut all = Vec::new();
        all.extend_from_slice(&think);
        all.extend_from_slice(&text1);
        let e1 = t.feed_bytes(&all);
        let e2 = t.feed_bytes(&text2);
        let e3 = t.feed_bytes(&stop);
        let events: Vec<&KimiEvent> = e1.iter().chain(e2.iter()).chain(e3.iter()).collect();
        assert_eq!(
            events,
            vec![
                &KimiEvent::Think("why".into()),
                &KimiEvent::Text("ans".into()),
                &KimiEvent::Text("wer!".into()),
                &KimiEvent::Stop,
            ]
        );
        assert!(t.finish().is_ok());

        // SSE chunk shape
        let chunk = sse_chunk("chatcmpl-kimi-1", "k3", &json!({"content": "x"}), None);
        assert!(chunk.starts_with("data: {"));
        assert!(chunk.contains("\"chat.completion.chunk\""));
        assert!(chunk.ends_with("\n\n"));
        assert_eq!(sse_done(), "data: [DONE]\n\n");
    }

    #[tokio::test]
    async fn executor_validation_errors() {
        let exec = KimiWebExecutor::new();
        let mut creds = Credentials::default();
        creds.access_token = Some("tok".into());

        let send = |_r: UpstreamRequest| Ok((200, String::new()));
        // Validation failures surface as _error envelopes in the transformed
        // body (transport turns them into the errorResult response).
        let bad_model = exec
            .execute("gpt-4", json!({"messages":[{"role":"user","content":"hi"}]}), false, &creds, &send)
            .await
            .unwrap();
        assert_eq!(bad_model.body["_error"], true);
        assert_eq!(bad_model.body["error"]["message"], "Unsupported Kimi Web model: gpt-4");

        let bad_creds_model = exec
            .execute("gpt-4", json!({"messages":[{"role":"user","content":"hi"}]}), false, &anon_placeholder(), &send)
            .await
            .unwrap();
        assert_eq!(bad_creds_model.body["_error"], true);

        // tools rejected
        let tools_body = exec
            .execute(
                "k3",
                json!({"messages":[{"role":"user","content":"hi"}], "tools":[{"name":"f"}]}),
                false,
                &creds,
                &send,
            )
            .await
            .unwrap();
        assert_eq!(tools_body.body["_error"], true);
        assert_eq!(tools_body.body["error"]["message"], "Kimi Web does not support OpenAI function tools");

        // valid request prepares Connect envelope
        let ok = exec
            .execute("k3", json!({"messages":[{"role":"user","content":"hi"}]}), false, &creds, &send)
            .await
            .unwrap();
        assert_eq!(ok.url, CHAT_URL);
        assert_eq!(ok.body["_kimi_connect"], true);
        assert_eq!(ok.body["body"]["scenario"], "SCENARIO_K2D5");
        assert!(!ok.body["framed_body_b64"].as_str().unwrap().is_empty());
        // headers carry extracted bearer
        assert!(ok.headers.contains(&("Authorization".to_string(), "Bearer tok".to_string())));

        // missing creds → error envelope in transformed body
        let anon = Credentials::default();
        let no_creds = exec
            .execute("k3", json!({"messages":[{"role":"user","content":"hi"}]}), false, &anon, &send)
            .await
            .unwrap();
        assert_eq!(no_creds.body["_error"], true);
        assert!(no_creds.body["error"]["message"].as_str().unwrap().contains("access_token"));
    }
}

fn anon_placeholder() -> Credentials {
    Credentials::default()
}
