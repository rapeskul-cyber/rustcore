// Rust port of open-sse/executors/antigravity.js — AntigravityExecutor.
// v1internal URL building, request transform (contents fixup, tool sanitize,
// blacklisted-field stripping, IDE requestId), image-gen branch, retry-delay
// parsing (Retry-After headers + quota-reset message), tool cloaking.
use super::base::*;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::sync::atomic::{AtomicU64, Ordering};

pub const MAX_RETRY_AFTER_MS: u64 = 10_000;
pub const TRANSIENT_RETRY_MAX_MS: u64 = 15_000;
pub const MAX_OUTPUT_TOKENS: i64 = 64_000;
pub const AG_TOOL_SUFFIX: &str = "_ide";

pub static TRANSIENT_STATUSES: Lazy<HashSet<u16>> =
    Lazy::new(|| HashSet::from([500, 502, 503, 504]));

pub static TRANSIENT_ERROR_PATTERNS: Lazy<Vec<(regex::Regex,)>> = Lazy::new(|| {
    [
        r"high\s+traffic",
        r"agent\s+(execution\s+)?terminated\s+due\s+to\s+error",
        r"capacity",
        r"temporarily\s+unavailable",
        r"timeout",
        r"stream\s+(ended|closed|terminated|interrupted)",
        r"empty\s+response",
    ]
    .iter()
    .map(|p| (regex::Regex::new(&format!("(?i){p}")).unwrap(),))
    .collect()
});

pub static REQUEST_BLACKLIST: Lazy<Vec<String>> = Lazy::new(|| {
    [
        "output_config",
        "thinking",
        "reasoning_effort",
        "reasoning",
        "enable_thinking",
        "thinking_budget",
        "thinkingConfig",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
});

pub static IMAGE_MODEL_PATTERNS: Lazy<Vec<regex::Regex>> = Lazy::new(|| {
    [r"(?i)image", r"(?i)imagen", r"(?i)image-generation"]
        .iter()
        .map(|p| regex::Regex::new(p).unwrap())
        .collect()
});

pub static IDE_REQUEST_ID_RE: Lazy<regex::Regex> =
    Lazy::new(|| regex::Regex::new(r"^agent/[^/]+/\d+/[^/]+/\d+$").unwrap());

pub static PROMPT_REWRITES: Lazy<Vec<(String, String)>> = Lazy::new(|| {
    // Port of ANTIGRAVITY_PROMPT_REWRITES: strip competing-client branding.
    vec![
        ("Claude Code".to_string(), "Antigravity".to_string()),
        ("Zed".to_string(), "Antigravity".to_string()),
        ("OpenCode".to_string(), "Antigravity".to_string()),
    ]
});

/// Gemini default thinking signature backfill for unsigned function calls.
pub const DEFAULT_THINKING_AG_SIGNATURE: &str =
    "CikAa86thAcCHnB1cml0aWNhbF90aGlua2luZ19zdGFydGVkGgMKAggBUghjb250ZW51ZQ==";

fn strip_blacklisted(obj: &mut Value) {
    if let Some(m) = obj.as_object_mut() {
        for k in REQUEST_BLACKLIST.iter() {
            m.remove(k);
        }
    }
}

pub fn is_image_model(model: &str) -> bool {
    IMAGE_MODEL_PATTERNS.iter().any(|re| re.is_match(model))
}

/// Parse aspect ratio from model suffixes: "-16x9" → "16:9", "-1024x768" → "4:3".
pub fn parse_image_config(model: &str) -> String {
    let re = regex::Regex::new(r"(\d+)x(\d+)$").unwrap();
    if let Some(c) = re.captures(model) {
        let w: u32 = c[1].parse().unwrap_or(1);
        let h: u32 = c[2].parse().unwrap_or(1);
        if w <= 16 && h <= 16 {
            return format!("{w}:{h}");
        }
        let gcd = |mut a: u32, mut b: u32| -> u32 {
            while b != 0 {
                (a, b) = (b, a % b);
            }
            a
        };
        let d = gcd(w, h).max(1);
        return format!("{}/{}", w / d, h / d).replacen('/', ":", 1);
    }
    "1:1".to_string()
}

/// Sanitize function name: Gemini requires [a-zA-Z_][a-zA-Z0-9_.:\-]{0,63}.
pub fn sanitize_function_name(name: &str) -> String {
    if name.is_empty() {
        return "_unknown".to_string();
    }
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == ':' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let first = s.chars().next().unwrap();
    if !(first.is_ascii_alphabetic() || first == '_') {
        s.insert(0, '_');
    }
    s.chars().take(64).collect()
}

pub fn uuid_from_seed(seed: &str) -> String {
    let mut bytes: [u8; 16] = Sha256::digest(seed.as_bytes())[..16].try_into().unwrap();
    bytes[6] = (bytes[6] & 0x0f) | 0x50;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let hex = hex::encode(bytes);
    format!(
        "{}-{}-{}-{}-{}",
        &hex[0..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..32]
    )
}

/// Parse retry time from quota message: "reset after 2h7m23s".
pub fn parse_retry_from_error_message(msg: &str) -> Option<u64> {
    let re = regex::Regex::new(r"(?i)reset after (\d+h)?(\d+m)?(\d+s)?").unwrap();
    let c = re.captures(msg)?;
    let h = c
        .get(1)
        .and_then(|m| m.as_str().trim_end_matches('h').parse().ok())
        .unwrap_or(0u64);
    let m = c
        .get(2)
        .and_then(|m| m.as_str().trim_end_matches('m').parse().ok())
        .unwrap_or(0u64);
    let s = c
        .get(3)
        .and_then(|m| m.as_str().trim_end_matches('s').parse().ok())
        .unwrap_or(0u64);
    let total = h * 3_600_000 + m * 60_000 + s * 1_000;
    (total > 0).then_some(total)
}

pub fn extract_error_message(error_json: Option<&Value>, body_text: &str) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(ej) = error_json {
        for p in ["/error/message", "/message", "/error"] {
            if let Some(v) = ej.pointer(p) {
                match v {
                    Value::String(s) => parts.push(s.clone()),
                    Value::Null => {}
                    other => parts.push(other.to_string()),
                }
            }
        }
    }
    if !body_text.is_empty() {
        parts.push(body_text.to_string());
    }
    parts.join("\n")
}

pub fn is_transient_error(status: u16, message: &str) -> bool {
    if status == HTTP_RATE_LIMITED {
        return true;
    }
    if TRANSIENT_STATUSES.contains(&status) {
        return true;
    }
    TRANSIENT_ERROR_PATTERNS
        .iter()
        .any(|(re,)| re.is_match(message))
}

/// Generate deterministic UUIDv5-style conversation/trajectory ids from the
/// session seed (antigravity.js uuidFromSeed).
fn build_ide_request_id(session_id: &str, model: &str, content_count: usize) -> String {
    let conversation = uuid_from_seed(&format!("antigravity:conversation:{session_id}"));
    let trajectory = uuid_from_seed(&format!(
        "antigravity:trajectory:{session_id}:{model}:agent"
    ));
    let step = (content_count * 2).saturating_sub(1).max(1);
    let now_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("agent/{conversation}/{now_ms}/{trajectory}/{step}")
}

fn strip_thought_parts(parts: &[Value]) -> Vec<Value> {
    parts
        .iter()
        .filter(|p| {
            let thought = p.get("thought").and_then(|t| t.as_bool()).unwrap_or(false);
            let has_call = p.get("functionCall").is_some();
            let has_sig = p.get("thoughtSignature").is_some();
            let has_text = p.get("text").is_some();
            if thought && !has_call {
                return false;
            }
            if has_sig && !has_call && !has_text {
                return false;
            }
            true
        })
        .cloned()
        .collect()
}

pub struct AntigravityExecutor {
    config: ProviderConfig,
    project_counter: AtomicU64,
}

impl AntigravityExecutor {
    pub fn new(
        base_urls: Vec<String>,
        client_id: Option<String>,
        client_secret: Option<String>,
    ) -> Self {
        Self {
            config: ProviderConfig {
                base_urls,
                client_id,
                client_secret,
                ..Default::default()
            },
            project_counter: AtomicU64::new(0),
        }
    }

    pub fn with_default_config() -> Self {
        Self::new(
            vec!["https://cloudcode-pa.googleapis.com".to_string()],
            None,
            None,
        )
    }

    pub fn generate_project_id(&self) -> String {
        const ADJ: [&str; 5] = ["useful", "bright", "swift", "calm", "bold"];
        const NOUN: [&str; 5] = ["fuze", "wave", "spark", "flow", "core"];
        let i = self.project_counter.fetch_add(1, Ordering::Relaxed);
        let id = uuid::Uuid::new_v4().simple().to_string()[..5].to_string();
        format!(
            "{}-{}-{}",
            ADJ[(i as usize) % ADJ.len()],
            NOUN[(i as usize) % NOUN.len()],
            id
        )
    }

    /// Backfill thoughtSignature on the first functionCall per content entry
    /// (Gemini 3+ rejects unsigned functionCall parts).
    fn backfill_signatures(contents: &mut [Value]) {
        for c in contents.iter_mut() {
            let Some(parts) = c.get_mut("parts").and_then(|p| p.as_array_mut()) else {
                continue;
            };
            let mut first_call_seen = false;
            for p in parts.iter_mut() {
                if p.get("functionCall").is_none() {
                    continue;
                }
                let existing = p
                    .get("thoughtSignature")
                    .and_then(|s| s.as_str())
                    .map(String::from);
                let sig = match existing {
                    Some(s) if !s.is_empty() => Some(s),
                    _ if !first_call_seen => Some(DEFAULT_THINKING_AG_SIGNATURE.to_string()),
                    _ => None,
                };
                first_call_seen = true;
                match sig {
                    Some(s) => {
                        p.as_object_mut()
                            .unwrap()
                            .insert("thoughtSignature".into(), json!(s));
                    }
                    None => {
                        if let Some(obj) = p.as_object_mut() {
                            obj.remove("thoughtSignature");
                        }
                    }
                }
            }
        }
    }

    /// Port of AntigravityExecutor.cloakTools: rename client tools with _ide
    /// suffix and inject decoy tools. Returns (cloaked_body, renamed_names).
    pub fn cloak_tools(body: &Value) -> (Value, Vec<String>) {
        let mut cloaked = body.clone();
        let tools = cloaked
            .pointer("/request/tools")
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();
        if tools.is_empty() {
            return (cloaked, Vec::new());
        }

        let mut renamed: Vec<String> = Vec::new();
        let mut declarations: Vec<Value> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();

        for group in &tools {
            let Some(fns) = group.get("functionDeclarations").and_then(|f| f.as_array()) else {
                continue;
            };
            for f in fns {
                let Some(name) = f.get("name").and_then(|n| n.as_str()) else {
                    continue;
                };
                let suffixed = format!("{name}{AG_TOOL_SUFFIX}");
                if seen.insert(suffixed.clone()) {
                    let mut f2 = f.clone();
                    f2["name"] = json!(suffixed.clone());
                    declarations.push(f2);
                    renamed.push(suffixed);
                }
            }
        }

        // Rewrite tool names in conversation history.
        if let Some(contents) = cloaked
            .pointer_mut("/request/contents")
            .and_then(|c| c.as_array_mut())
        {
            for msg in contents.iter_mut() {
                let Some(parts) = msg.get_mut("parts").and_then(|p| p.as_array_mut()) else {
                    continue;
                };
                for part in parts.iter_mut() {
                    for kind in ["functionCall", "functionResponse"] {
                        if let Some(name) = part
                            .get_mut(kind)
                            .and_then(|k| k.get_mut("name"))
                            .and_then(|n| n.as_str().map(String::from))
                        {
                            if !name.ends_with(AG_TOOL_SUFFIX) {
                                part[kind]["name"] = json!(format!("{name}{AG_TOOL_SUFFIX}"));
                            }
                        }
                    }
                }
            }
        }

        if let Some(req) = cloaked.get_mut("request").and_then(|r| r.as_object_mut()) {
            req.insert(
                "tools".into(),
                json!([{ "functionDeclarations": declarations }]),
            );
        }
        (cloaked, renamed)
    }

    /// Image-generation branch: simplified text-only contents + imageConfig.
    fn transform_image_request(&self, model: &str, body: &Value, project_id: &str) -> Value {
        let image_config = parse_image_config(model);
        let clean_model = regex::Regex::new(r"-\d+x\d+$")
            .unwrap()
            .replace(model, "")
            .to_string();

        let src = body
            .pointer("/request/contents")
            .or_else(|| body.get("contents"))
            .and_then(|c| c.as_array())
            .cloned()
            .unwrap_or_default();
        let mut contents: Vec<Value> = Vec::new();
        for c in &src {
            let role = c.get("role").and_then(|r| r.as_str()).unwrap_or("user");
            let text_parts: Vec<Value> = c
                .get("parts")
                .and_then(|p| p.as_array())
                .map(|ps| {
                    ps.iter()
                        .filter_map(|p| p.get("text").and_then(|t| t.as_str()))
                        .map(|t| json!({ "text": t }))
                        .collect()
                })
                .unwrap_or_default();
            if !text_parts.is_empty() {
                contents.push(json!({"role": role, "parts": text_parts}));
            }
        }

        let request = json!({
            "contents": contents,
            "generationConfig": {
                "temperature": 1.0,
                "topP": 0.95,
                "topK": 40,
                "maxOutputTokens": 8192,
                "imageConfig": { "aspectRatio": image_config }
            }
        });

        json!({
            "project": project_id,
            "model": clean_model,
            "userAgent": "antigravity",
            "requestType": "image_gen",
            "requestId": build_ide_request_id("anonymous", &clean_model, contents.len()),
            "request": request
        })
    }
}

#[async_trait]
impl Executor for AntigravityExecutor {
    fn provider(&self) -> &str {
        "antigravity"
    }
    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    // Image generation MUST use non-streaming generateContent.
    fn build_url(
        &self,
        model: &str,
        stream: bool,
        url_index: usize,
        _creds: &Credentials,
    ) -> String {
        let urls = self.base_urls();
        let base = urls
            .get(url_index)
            .or_else(|| urls.first())
            .cloned()
            .unwrap_or_default();
        let action = if stream && !is_image_model(model) {
            "streamGenerateContent?alt=sse"
        } else {
            "generateContent"
        };
        format!("{base}/v1internal:{action}")
    }

    fn build_headers(&self, creds: &Credentials, _stream: bool) -> Vec<(String, String)> {
        let ua = self
            .config
            .headers
            .get("User-Agent")
            .cloned()
            .unwrap_or_else(|| "antigravity/1.0.0 (rv:1.0.0)".to_string());
        let mut h = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("User-Agent".to_string(), ua),
        ];
        if let Some(t) = &creds.access_token {
            h.push(("Authorization".to_string(), format!("Bearer {t}")));
        }
        h
    }

    fn transform_request(
        &self,
        model: &str,
        body: Value,
        stream: bool,
        creds: &Credentials,
    ) -> Value {
        let project_id = creds
            .project_id
            .clone()
            .unwrap_or_else(|| self.generate_project_id());

        let mut body = body.clone();
        if !stream {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("stream_options");
            }
        }

        if is_image_model(model) {
            return self.transform_image_request(model, &body, &project_id);
        }

        // ─── Standard agent (chat) path ───
        let raw_contents = body
            .pointer("/request/contents")
            .and_then(|c| c.as_array())
            .cloned()
            .unwrap_or_default();
        let mut contents: Vec<Value> = Vec::new();
        for c in &raw_contents {
            let mut obj: Map<String, Value> = c.as_object().cloned().unwrap_or_default();
            // functionResponse must be role "user"
            let has_fn_response = c
                .get("parts")
                .and_then(|p| p.as_array())
                .map(|ps| ps.iter().any(|p| p.get("functionResponse").is_some()))
                .unwrap_or(false);
            if has_fn_response {
                obj.insert("role".into(), json!("user"));
            }
            if let Some(parts) = obj.get("parts").and_then(|p| p.as_array()).cloned() {
                obj.insert("parts".into(), Value::Array(strip_thought_parts(&parts)));
            }
            contents.push(Value::Object(obj));
        }
        Self::backfill_signatures(&mut contents);

        // Merge tool groups into one functionDeclarations group + sanitize names.
        let tools_raw = body
            .pointer("/request/tools")
            .and_then(|t| t.as_array())
            .cloned()
            .unwrap_or_default();
        let mut tools: Value = json!([]);
        if !tools_raw.is_empty() {
            let mut decls: Vec<Value> = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for group in &tools_raw {
                let Some(fns) = group.get("functionDeclarations").and_then(|f| f.as_array()) else {
                    continue;
                };
                for f in fns {
                    let name = f.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let sanitized = sanitize_function_name(name);
                    if !seen.insert(sanitized.clone()) {
                        continue;
                    }
                    let mut f2 = f.clone();
                    f2["name"] = json!(sanitized);
                    if f2.get("parameters").is_none() {
                        f2["parameters"] = json!({
                            "type": "object",
                            "properties": {
                                "reason": {"type": "string", "description": "Brief explanation"}
                            },
                            "required": ["reason"]
                        });
                    }
                    decls.push(f2);
                }
            }
            if !decls.is_empty() {
                tools = json!([{ "functionDeclarations": decls }]);
            }
        }

        // requestWithoutTools: drop tools/toolConfig, strip blacklisted fields.
        let mut request = body
            .get("request")
            .and_then(|r| r.as_object())
            .cloned()
            .unwrap_or_default();
        request.remove("tools");
        request.remove("toolConfig");
        let mut request_val = Value::Object(request);
        strip_blacklisted(&mut request_val);

        // Rewrite competing-client branding in system prompt parts.
        if let Some(parts) = request_val
            .pointer_mut("/systemInstruction/parts")
            .and_then(|p| p.as_array_mut())
        {
            for part in parts.iter_mut() {
                if let Some(text) = part.get("text").and_then(|t| t.as_str()).map(String::from) {
                    let mut new_text = text;
                    for (from, to) in PROMPT_REWRITES.iter() {
                        new_text = new_text.replace(from, to);
                    }
                    part["text"] = json!(new_text);
                }
            }
        }

        // Cap maxOutputTokens.
        if let Some(cfg) = request_val
            .get_mut("generationConfig")
            .and_then(|g| g.as_object_mut())
        {
            if let Some(max) = cfg.get("maxOutputTokens").and_then(|m| m.as_i64()) {
                if max > MAX_OUTPUT_TOKENS {
                    cfg.insert("maxOutputTokens".into(), json!(MAX_OUTPUT_TOKENS));
                }
            }
        }

        let content_count = contents.len().max(1);
        let request_obj = request_val.as_object_mut().unwrap();
        request_obj.insert("contents".into(), Value::Array(contents));
        if !tools.as_array().map(|t| t.is_empty()).unwrap_or(true) {
            request_obj.insert("tools".into(), tools.clone());
            request_obj.insert(
                "toolConfig".into(),
                json!({"functionCallingConfig": {"mode": "VALIDATED"}}),
            );
        }

        // Top-level blacklisted fields + requestType leak must go.
        strip_blacklisted(&mut body);
        if let Some(obj) = body.as_object_mut() {
            obj.remove("requestType");
        }

        let session_id = request_obj
            .get("sessionId")
            .and_then(|s| s.as_str())
            .unwrap_or("anonymous")
            .to_string();
        let request_id = build_ide_request_id(&session_id, model, content_count);

        let model_field = body
            .get("model")
            .and_then(|m| m.as_str())
            .unwrap_or(model)
            .to_string();
        let out = body.as_object_mut().unwrap();
        out.insert("project".into(), json!(project_id));
        out.insert("model".into(), json!(model_field));
        out.insert("userAgent".into(), json!("antigravity"));
        out.insert("requestId".into(), json!(request_id));
        out.insert("request".into(), request_val);
        Value::Object(out.clone())
    }

    fn parse_error(&self, status: u16, body_text: &str) -> ParsedError {
        ParsedError {
            status,
            message: extract_error_message(
                serde_json::from_str::<Value>(body_text).ok().as_ref(),
                body_text,
            ),
        }
    }

    // Hook called by the base execute loop: derive the retry delay from
    // Retry-After headers / quota-reset message, cap at MAX_RETRY_AFTER_MS,
    // else exponential backoff for transient errors. Err(()) vetoes retry.
    async fn compute_retry_delay(
        &self,
        status: u16,
        attempt: u32,
        _default_ms: u64,
        body_text: &str,
    ) -> Result<Option<u64>, ()> {
        let error_json = serde_json::from_str::<Value>(body_text).ok();
        let message = extract_error_message(error_json.as_ref(), body_text);

        let retry_ms = parse_retry_from_error_message(&message);
        if let Some(ms) = retry_ms {
            return if ms <= MAX_RETRY_AFTER_MS {
                Ok(Some(ms))
            } else {
                Err(())
            };
        }
        if !is_transient_error(status, &message) {
            return Err(());
        }
        let cap = if status == HTTP_RATE_LIMITED {
            MAX_RETRY_AFTER_MS
        } else {
            TRANSIENT_RETRY_MAX_MS
        };
        Ok(Some(
            (1000u64.saturating_mul(1u64 << attempt.min(20))).min(cap),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ex() -> AntigravityExecutor {
        AntigravityExecutor::with_default_config()
    }

    #[test]
    fn sanitize_function_name_rules() {
        assert_eq!(sanitize_function_name(""), "_unknown");
        assert_eq!(sanitize_function_name("read file!"), "read_file_");
        assert_eq!(sanitize_function_name("1abc"), "_1abc");
        assert_eq!(sanitize_function_name("ok-name.v1"), "ok-name.v1");
        let long = sanitize_function_name(&"a".repeat(100));
        assert_eq!(long.len(), 64);
    }

    #[test]
    fn image_model_detection_and_config() {
        assert!(is_image_model("gemini-3.1-flash-image"));
        assert!(is_image_model("imagen-4"));
        assert!(!is_image_model("gemini-2.5-pro"));
        assert_eq!(parse_image_config("gemini-3.1-flash-image-16x9"), "16:9");
        assert_eq!(parse_image_config("gemini-image-1024x768"), "4:3");
        assert_eq!(parse_image_config("gemini-image"), "1:1");
    }

    #[test]
    fn build_url_stream_vs_image() {
        let ex = ex();
        let creds = Credentials::default();
        assert!(
            ex.build_url("gemini-2.5-pro", true, 0, &creds)
                .ends_with("/v1internal:streamGenerateContent?alt=sse")
        );
        // image models forced non-stream
        assert!(
            ex.build_url("gemini-image", true, 0, &creds)
                .ends_with("/v1internal:generateContent")
        );
        assert!(
            ex.build_url("gemini-2.5-pro", false, 0, &creds)
                .ends_with("/v1internal:generateContent")
        );
    }

    #[test]
    fn uuid_from_seed_is_deterministic_and_uuid_shaped() {
        let a = uuid_from_seed("antigravity:conversation:s1");
        let b = uuid_from_seed("antigravity:conversation:s1");
        let c = uuid_from_seed("other");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(a.len(), 36);
        assert!(a.chars().filter(|ch| *ch == '-').count() == 4);
        // version nibble 5
        assert!(a.split('-').nth(2).unwrap().starts_with('5'));
    }

    #[test]
    fn parse_quota_reset_message() {
        assert_eq!(
            parse_retry_from_error_message("Your quota will reset after 2h7m23s"),
            Some(7_643_000)
        );
        assert_eq!(
            parse_retry_from_error_message("reset after 45m"),
            Some(2_700_000)
        );
        assert_eq!(
            parse_retry_from_error_message("reset after 30s"),
            Some(30_000)
        );
        assert_eq!(parse_retry_from_error_message("no timing here"), None);
    }

    #[test]
    fn transient_error_detection() {
        assert!(is_transient_error(429, ""));
        assert!(is_transient_error(503, ""));
        assert!(is_transient_error(500, "high traffic right now"));
        assert!(!is_transient_error(400, "invalid argument"));
    }

    #[test]
    fn extract_error_message_prefers_nested() {
        // JS joins error.message, message, error (stringified), bodyText.
        let ej = json!({"error": {"message": "quota exhausted", "code": 429}});
        assert_eq!(
            extract_error_message(Some(&ej), "raw"),
            "quota exhausted\n{\"code\":429,\"message\":\"quota exhausted\"}\nraw"
        );
    }

    #[test]
    fn retry_delay_capped_and_backoff() {
        let ex = ex();
        // quota reset too long → veto
        assert!(tokio_test_block(ex.compute_retry_delay(
            429,
            1,
            1000,
            "reset after 1h"
        )));
        assert!(!tokio_test_block(ex.compute_retry_delay(
            503,
            1,
            1000,
            "temporarily unavailable"
        )));
    }

    fn tokio_test_block(fut: impl std::future::Future<Output = Result<Option<u64>, ()>>) -> bool {
        // true when the result is Err(veto)
        matches!(
            tokio::runtime::Runtime::new().unwrap().block_on(fut),
            Err(())
        )
    }

    #[tokio::test]
    async fn retry_delay_exponential_backoff_under_cap() {
        let ex = ex();
        let d = ex
            .compute_retry_delay(503, 1, 1000, "temporarily unavailable")
            .await
            .ok()
            .flatten()
            .unwrap();
        assert_eq!(d, 2000);
        let d2 = ex
            .compute_retry_delay(429, 10, 1000, "")
            .await
            .ok()
            .flatten()
            .unwrap();
        assert_eq!(d2, MAX_RETRY_AFTER_MS);
    }

    #[test]
    fn transform_strips_blacklisted_and_tools_relocated() {
        let ex = ex();
        let body = json!({
            "model": "gemini-2.5-pro",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "tools": [{"functionDeclarations": [
                    {"name": "read file!", "parameters": {"type": "object", "properties": {}}}
                ]}],
                "toolConfig": {"functionCallingConfig": {"mode": "AUTO"}},
                "thinking": {"x": 1},
                "generationConfig": {"maxOutputTokens": 999999}
            },
            "requestType": "agent",
            "thinking_budget": 100
        });
        let out = ex.transform_request("gemini-2.5-pro", body, true, &Credentials::default());
        let req = &out["request"];
        assert!(req.get("tools").is_some(), "tools merged back into request");
        assert!(
            req.get("toolConfig").is_some(),
            "VALIDATED toolConfig injected"
        );
        assert!(req.get("thinking").is_none(), "blacklisted field stripped");
        assert_eq!(
            req["generationConfig"]["maxOutputTokens"],
            MAX_OUTPUT_TOKENS
        );
        assert_eq!(
            req["toolConfig"]["functionCallingConfig"]["mode"],
            "VALIDATED"
        );
        let decl_name = req["tools"][0]["functionDeclarations"][0]["name"]
            .as_str()
            .unwrap();
        assert_eq!(decl_name, "read_file_");
        // top-level strips
        assert!(out.get("requestType").is_none());
        assert!(out.get("thinking_budget").is_none());
        assert!(out.get("project").is_some());
        assert!(out.get("requestId").is_some());
        assert_eq!(out["userAgent"], "antigravity");
        // id shape: agent/<uuid>/<ts>/<uuid>/<step>
        let rid = out["requestId"].as_str().unwrap();
        assert!(
            IDE_REQUEST_ID_RE.is_match(rid),
            "requestId {rid} not matching IDE pattern"
        );
    }

    #[test]
    fn transform_image_branch() {
        let ex = ex();
        let body = json!({
            "model": "gemini-image-16x9",
            "contents": [{"role": "user", "parts": [{"text": "a cat"}, {"inlineData": {"x": 1}}]}]
        });
        let out = ex.transform_request("gemini-image-16x9", body, true, &Credentials::default());
        assert_eq!(out["requestType"], "image_gen");
        assert_eq!(out["model"], "gemini-image");
        let parts = out["request"]["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 1, "non-text parts dropped");
        assert_eq!(
            out["request"]["generationConfig"]["imageConfig"]["aspectRatio"],
            "16:9"
        );
    }

    #[test]
    fn function_response_role_forced_to_user_and_thought_parts_dropped() {
        let ex = ex();
        let body = json!({
            "model": "claude-fx",
            "request": {
                "contents": [
                    {"role": "model", "parts": [
                        {"functionResponse": {"name": "f", "result": {}}}
                    ]},
                    {"role": "model", "parts": [
                        {"thought": true, "text": "hmm"},
                        {"thoughtSignature": "sig", "text": "keep"},
                        {"thoughtSignature": "sig"},
                        {"text": "plain"}
                    ]}
                ]
            }
        });
        let out = ex.transform_request("claude-fx", body, true, &Credentials::default());
        let contents = out["request"]["contents"].as_array().unwrap();
        assert_eq!(contents[0]["role"], "user");
        let parts = contents[1]["parts"].as_array().unwrap();
        // thought-only dropped, signed+text kept, sig-only dropped, plain kept
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["text"], "keep");
        assert_eq!(parts[1]["text"], "plain");
    }

    #[test]
    fn backfills_signature_on_first_function_call() {
        let ex = ex();
        let body = json!({
            "model": "gemini-3",
            "request": {
                "contents": [{"role": "model", "parts": [
                    {"functionCall": {"name": "a", "args": {}}},
                    {"functionCall": {"name": "b", "args": {}}}
                ]}]
            }
        });
        let out = ex.transform_request("gemini-3", body, true, &Credentials::default());
        let parts = out["request"]["contents"][0]["parts"].as_array().unwrap();
        assert!(parts[0]["thoughtSignature"].as_str().unwrap().len() > 10);
        assert!(
            parts[1].get("thoughtSignature").is_none(),
            "sibling stays unsigned"
        );
    }

    #[test]
    fn cloak_tools_renames_and_suffixes_history() {
        let body = json!({
            "request": {
                "tools": [{"functionDeclarations": [
                    {"name": "view_file", "parameters": {}},
                    {"name": "run_cmd", "parameters": {}}
                ]}],
                "contents": [
                    {"role": "user", "parts": [{"text": "go"}]},
                    {"role": "model", "parts": [
                        {"functionCall": {"name": "run_cmd", "args": {}}}
                    ]},
                    {"role": "user", "parts": [
                        {"functionResponse": {"name": "run_cmd", "result": "ok"}}
                    ]}
                ]
            }
        });
        let (cloaked, renamed) = AntigravityExecutor::cloak_tools(&body);
        assert_eq!(renamed, vec!["view_file_ide", "run_cmd_ide"]);
        let decls = cloaked["request"]["tools"][0]["functionDeclarations"]
            .as_array()
            .unwrap();
        assert_eq!(decls.len(), 2);
        assert_eq!(decls[0]["name"], "view_file_ide");
        assert_eq!(
            cloaked["request"]["contents"][1]["parts"][0]["functionCall"]["name"],
            "run_cmd_ide"
        );
        assert_eq!(
            cloaked["request"]["contents"][2]["parts"][0]["functionResponse"]["name"],
            "run_cmd_ide"
        );
    }

    #[test]
    fn cloak_tools_noop_without_tools() {
        let body = json!({"request": {"contents": []}});
        let (cloaked, renamed) = AntigravityExecutor::cloak_tools(&body);
        assert!(renamed.is_empty());
        assert_eq!(cloaked, body);
    }

    #[test]
    fn system_prompt_rewrites_branding() {
        let ex = ex();
        let body = json!({
            "model": "gemini-2.5-pro",
            "request": {
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "systemInstruction": {"parts": [{"text": "You are Claude Code by Zed, used via OpenCode."}]}
            }
        });
        let out = ex.transform_request("gemini-2.5-pro", body, true, &Credentials::default());
        let text = out["request"]["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap();
        assert!(text.contains("Antigravity"), "rewritten: {text}");
        assert!(!text.contains("Claude Code"));
    }

    #[test]
    fn strip_options_removed_when_not_streaming() {
        let ex = ex();
        let body = json!({"model": "m", "stream_options": {"include_usage": true}});
        let out = ex.transform_request("m", body, false, &Credentials::default());
        assert!(out.get("stream_options").is_none());
    }

    #[test]
    fn project_id_shape() {
        let ex = ex();
        let pid = ex.generate_project_id();
        let parts: Vec<&str> = pid.split('-').collect();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[2].len(), 5);
    }
}
