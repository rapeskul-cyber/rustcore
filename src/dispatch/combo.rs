// Rust port of open-sse/services/combo.js:
//   handleComboChat, handleFusionChat, detectRequiredCapabilities,
//   reorderByCapabilities, getRotatedModels (round-robin + sticky).
//
// Gaps vs Node:
// - Fusion panel collection uses a simple join (no quorum-grace straggler
//   timer); callers pass non-streaming bodies, tools are stripped.
// - SSE streaming through combos is not ported: single-model dispatch is
//   transport-stubbed in mod.rs, so combo results are OpenAI-format JSON
//   values rather than streaming Responses.
// - Gemini `contents` / Responses `input` capability scanning is ported, but
//   the deep-copy covers only OpenAI-style `messages` payloads.

use serde_json::{json, Value};
use std::collections::HashMap;

use super::{
    check_fallback_error, format_retry_after, parse_upstream_error, resolve_model_info,
    DispatchOutcome, DispatchSettings,
};

/// Hard capabilities = input modalities; missing one drops request data.
const HARD_CAPS: &[&str] = &["vision", "pdf", "audioInput", "videoInput", "tools"];

// ---------------------------------------------------------------------------
// Required-capability detection
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RequiredCapabilities {
    pub vision: bool,
    pub pdf: bool,
    pub audio_input: bool,
    pub video_input: bool,
    pub tools: bool,
}

impl RequiredCapabilities {
    pub fn names(&self) -> Vec<&'static str> {
        let mut v = vec![];
        if self.vision { v.push("vision"); }
        if self.pdf { v.push("pdf"); }
        if self.audio_input { v.push("audioInput"); }
        if self.video_input { v.push("videoInput"); }
        if self.tools { v.push("tools"); }
        v
    }

    pub fn is_empty(&self) -> bool {
        !(self.vision || self.pdf || self.audio_input || self.video_input || self.tools)
    }

    fn hard_satisfied(&self, caps: &ModelCapabilities) -> bool {
        (!self.vision || caps.vision)
            && (!self.pdf || caps.pdf)
            && (!self.audio_input || caps.audio_input)
            && (!self.video_input || caps.video_input)
            && (!self.tools || caps.tools)
    }

    fn soft_satisfied(&self, caps: &ModelCapabilities) -> bool {
        !self.tools || caps.tools // only "search" is soft today; not detected
    }
}

/// Per-model capability table (port of getCapabilitiesForModel; caller or test
/// supplies the map provider/model -> caps).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelCapabilities {
    pub vision: bool,
    pub pdf: bool,
    pub audio_input: bool,
    pub video_input: bool,
    pub tools: bool,
    pub search: bool,
}

pub type CapabilityMap = HashMap<String, ModelCapabilities>;

fn cap_key(provider: &str, model: &str) -> String {
    format!("{provider}/{model}")
}

fn add_by_mime(mime: Option<&str>, req: &mut RequiredCapabilities) {
    let Some(mime) = mime else { return };
    if mime.starts_with("image/") {
        req.vision = true;
    } else if mime == "application/pdf" {
        req.pdf = true;
    } else if mime.starts_with("audio/") {
        req.audio_input = true;
    } else if mime.starts_with("video/") {
        req.video_input = true;
    }
}

fn scan_block(b: &Value, req: &mut RequiredCapabilities) {
    let t = b.get("type").and_then(|t| t.as_str()).unwrap_or("");
    match t {
        "image_url" | "image" | "input_image" => req.vision = true,
        "input_audio" | "audio_url" | "audio" => req.audio_input = true,
        "input_video" | "video_url" | "video" => req.video_input = true,
        "file" | "document" | "input_file" => {
            let mut fmime: Option<String> = None;
            if let Some(f) = b.get("file") {
                if let Some(fd) = f.get("file_data").and_then(|v| v.as_str()) {
                    if let Some(rest) = fd.strip_prefix("data:") {
                        fmime = rest.split([';', ',']).next().map(String::from);
                    }
                }
            }
            if fmime.is_none() {
                if let Some(s) = b.get("source") {
                    if let Some(mt) = s.get("media_type").and_then(|v| v.as_str()) {
                        fmime = Some(mt.to_string());
                    } else if let Some(d) = s.get("data").and_then(|v| v.as_str()) {
                        if let Some(rest) = d.strip_prefix("data:") {
                            fmime = rest.split([';', ',']).next().map(String::from);
                        }
                    }
                }
            }
            match fmime {
                Some(m) => add_by_mime(Some(&m), req),
                None => req.pdf = true,
            }
        }
        _ => {}
    }
    // gemini parts: inlineData/fileData carry a mime
    add_by_mime(
        b.get("inlineData").and_then(|v| v.get("mimeType")).and_then(|v| v.as_str()),
        req,
    );
    add_by_mime(
        b.get("fileData").and_then(|v| v.get("mimeType")).and_then(|v| v.as_str()),
        req,
    );
}

fn scan_content(content: &Value, req: &mut RequiredCapabilities) {
    if let Some(blocks) = content.as_array() {
        for b in blocks {
            scan_block(b, req);
        }
    }
}

fn scan_message(m: &Value, req: &mut RequiredCapabilities) {
    // Ollama / Hermes images array
    if m.get("images").and_then(|v| v.as_array()).map(|a| !a.is_empty()).unwrap_or(false) {
        req.vision = true;
    }
    // Vercel AI SDK / Hermes attachments
    for key in ["experimental_attachments", "attachments"] {
        if let Some(atts) = m.get(key).and_then(|v| v.as_array()) {
            for att in atts {
                let mime = att
                    .get("contentType")
                    .or_else(|| att.get("mediaType"))
                    .and_then(|v| v.as_str())
                    .or_else(|| {
                        att.get("url")
                            .and_then(|v| v.as_str())
                            .and_then(|u| u.strip_prefix("data:"))
                            .and_then(|rest| rest.split([';', ',']).next())
                    });
                match mime {
                    Some(m) => add_by_mime(Some(m), req),
                    None => {
                        if att.get("url").is_some() || att.get("data").is_some() {
                            req.vision = true;
                        }
                    }
                }
            }
        }
    }
    if m.get("image_url").is_some() || m.get("image").is_some() {
        req.vision = true;
    }
    if m.get("audio_url").is_some() || m.get("audio").is_some() {
        req.audio_input = true;
    }
    scan_content(m.get("content").unwrap_or(&Value::Null), req);
    if let Some(text) = m.get("content").and_then(|v| v.as_str()) {
        if text.contains("data:image/") {
            req.vision = true;
        } else if text.contains("data:audio/") {
            req.audio_input = true;
        } else if text.contains("data:application/pdf") {
            req.pdf = true;
        }
    }
}

fn is_assistant_role(role: &str) -> bool {
    role == "assistant" || role == "model"
}

/// Trailing run after the last assistant/model turn = current user turn.
fn trailing_user_items<'a>(arr: &'a [Value]) -> &'a [Value] {
    let mut i = arr.len();
    while i > 0 {
        let role = arr[i - 1].get("role").and_then(|r| r.as_str()).unwrap_or("");
        if is_assistant_role(role) {
            break;
        }
        i -= 1;
    }
    &arr[i..]
}

/// Port of detectRequiredCapabilities.
pub fn detect_required_capabilities(body: &Value) -> RequiredCapabilities {
    let mut req = RequiredCapabilities::default();
    if !body.is_object() {
        return req;
    }

    if let Some(messages) = body.get("messages").and_then(|v| v.as_array()) {
        for m in trailing_user_items(messages) {
            scan_message(m, &mut req);
        }
    }
    if let Some(input) = body.get("input").and_then(|v| v.as_array()) {
        for it in trailing_user_items(input) {
            scan_content(it.get("content").unwrap_or(&Value::Null), &mut req);
        }
    }
    let contents = body
        .get("contents")
        .or_else(|| body.get("request").and_then(|r| r.get("contents")))
        .and_then(|v| v.as_array());
    if let Some(contents) = contents {
        for c in trailing_user_items(contents) {
            scan_content(c.get("parts").unwrap_or(&Value::Null), &mut req);
        }
    }

    // tools: non-empty tools array or a present tool_choice.
    let has_tools = body
        .get("tools")
        .and_then(|v| v.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if has_tools || body.get("tool_choice").map(|v| !v.is_null()).unwrap_or(false) {
        req.tools = true;
    }

    req
}

// ---------------------------------------------------------------------------
// Capability-based reordering (reorderByCapabilities)
// ---------------------------------------------------------------------------

/// Stable re-order: tier 0 = hard+soft satisfied, 1 = hard only, 2 = rest.
pub fn reorder_by_capabilities(
    models: &[String],
    required: &RequiredCapabilities,
    caps: &CapabilityMap,
) -> Vec<String> {
    if required.is_empty() || models.len() <= 1 {
        return models.to_vec();
    }
    let mut indexed: Vec<(usize, u8, String)> = models
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let (prov, model) = resolve_model_info(m, &HashMap::new());
            let c = caps
                .get(&cap_key(prov.as_deref().unwrap_or(""), &model))
                .cloned()
                .unwrap_or_default();
            let tier = if !required.hard_satisfied(&c) {
                2u8
            } else if required.soft_satisfied(&c) {
                0
            } else {
                1
            };
            (i, tier, m.clone())
        })
        .collect();
    indexed.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
    indexed.into_iter().map(|(_, _, m)| m).collect()
}

// ---------------------------------------------------------------------------
// Rotation: round-robin with sticky limit (getRotatedModels)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RotationOutcome {
    pub models: Vec<String>,
    pub next_index: usize,
    pub consecutive_use_count: u32,
}

/// Pure rotation computation (testable version of getRotatedModels inner logic).
pub fn rotate_models_from_index(models: &[String], current_index: usize) -> Vec<String> {
    if models.is_empty() {
        return vec![];
    }
    let n = models.len();
    let start = current_index % n;
    (0..n).map(|i| models[(start + i) % n].clone()).collect()
}

pub fn compute_rotation(
    models: &[String],
    strategy: &str,
    sticky_limit: u32,
    state: (usize, u32),
) -> RotationOutcome {
    if models.len() <= 1 || strategy != "round-robin" {
        return RotationOutcome { models: models.to_vec(), next_index: state.0, consecutive_use_count: state.1 };
    }
    let sticky = if sticky_limit > 0 { sticky_limit } else { 1 };
    let n = models.len();
    let current = state.0 % n;
    let rotated = rotate_models_from_index(models, current);
    let next_use = state.1 + 1;
    if next_use >= sticky {
        RotationOutcome {
            models: rotated,
            next_index: (current + 1) % n,
            consecutive_use_count: 0,
        }
    } else {
        RotationOutcome { models: rotated, next_index: current, consecutive_use_count: next_use }
    }
}

/// Get combo models from settings (getComboModelsFromData port).
pub fn get_combo_models_from_data(model_str: &str, settings: &DispatchSettings) -> Option<Vec<String>> {
    settings.combo_models(model_str)
}

// ---------------------------------------------------------------------------
// Combo chat with fallback (handleComboChat)
// ---------------------------------------------------------------------------

/// Handler for one single-model attempt: (body, model_str) -> DispatchOutcome.
pub type SingleModelHandler<'a> = dyn Fn(&Value, &str) -> DispatchOutcome + 'a;

#[derive(Debug, Clone)]
pub struct ComboResult {
    pub outcome: DispatchOutcome,
    /// How many models were attempted before this result (>=1 on success).
    pub attempts: u32,
}

fn error_text_from(outcome: &DispatchOutcome) -> String {
    match outcome {
        DispatchOutcome::Success(_) => String::new(),
        DispatchOutcome::Failure { message, status, .. } => {
            if message.is_empty() {
                status.to_string()
            } else {
                message.clone()
            }
        }
    }
}

/// Port of handleComboChat (sync, transport-stubbed dispatch).
pub fn handle_combo_chat(
    body: &Value,
    models: &[String],
    handler: &SingleModelHandler<'_>,
    combo_name: Option<&str>,
    strategy: &str,
    sticky_limit: u32,
    auto_switch: bool,
    caps: &CapabilityMap,
) -> ComboResult {
    let (rotated, _next_state) = {
        let state = super::COMBO_ROTATION
            .inner
            .lock()
            .unwrap()
            .get(combo_name.unwrap_or("__default__"))
            .copied()
            .unwrap_or((0, 0));
        let out = compute_rotation(models, strategy, sticky_limit, state);
        let out2 = if let Some(name) = combo_name {
            super::COMBO_ROTATION
                .inner
                .lock()
                .unwrap()
                .insert(name.to_string(), (out.next_index, out.consecutive_use_count));
            out
        } else {
            out
        };
        (out2.models, out2.next_index)
    };

    let mut rotated = rotated;
    if auto_switch {
        let required = detect_required_capabilities(body);
        if !required.is_empty() {
            let reordered = reorder_by_capabilities(&rotated, &required, caps);
            rotated = reordered;
        }
    }

    let mut attempts = 0u32;
    let mut last_error = String::new();
    let mut last_status: Option<u16> = None;
    let mut earliest_retry_after: Option<u64> = None;

    for model_str in &rotated {
        attempts += 1;
        let result = handler(body, model_str);
        match result {
            DispatchOutcome::Success(_) => {
                return ComboResult { outcome: result, attempts };
            }
            DispatchOutcome::Failure { status, message, retry_after_until_ms } => {
                if let Some(ra) = retry_after_until_ms {
                    earliest_retry_after = Some(match earliest_retry_after {
                        Some(cur) => cur.min(ra),
                        None => ra,
                    });
                }
                let text = if message.is_empty() {
                    parse_upstream_error(status, "").message
                } else {
                    message.clone()
                };
                let decision = check_fallback_error(status, &text, 0);
                if !decision.should_fallback {
                    return ComboResult { outcome: DispatchOutcome::Failure { status, message: text, retry_after_until_ms }, attempts };
                }
                last_error = if text.is_empty() { status.to_string() } else { text };
                if last_status.is_none() {
                    last_status = Some(status);
                }
            }
        }
    }

    let all_disabled = last_error.to_lowercase().contains("no credentials");
    let status = if all_disabled { 503 } else { last_status.unwrap_or(503) };
    let msg = if last_error.is_empty() { "All combo models unavailable".to_string() } else { last_error };
    ComboResult {
        outcome: DispatchOutcome::Failure {
            status,
            message: if earliest_retry_after.is_some() {
                format!("{msg} ({})", format_retry_after(earliest_retry_after.unwrap(), super::now_epoch_ms()))
            } else {
                msg
            },
            retry_after_until_ms: earliest_retry_after,
        },
        attempts,
    }
}

// ---------------------------------------------------------------------------
// Fusion (handleFusionChat) — judge synthesis over a parallel panel
// ---------------------------------------------------------------------------

/// Extract assistant text from a non-stream completion across formats
/// (extractPanelText: OpenAI chat, Claude, Gemini, Responses).
pub fn extract_panel_text(json: &Value) -> String {
    if let Some(choice) = json.get("choices").and_then(|c| c.get(0)) {
        let msg = choice.get("message").or_else(|| choice.get("delta")).cloned().unwrap_or(json!({}));
        let t = extract_text_content(msg.get("content").unwrap_or(&Value::Null));
        if !t.trim().is_empty() {
            return t;
        }
        if let Some(text) = choice.get("text").and_then(|v| v.as_str()) {
            if !text.trim().is_empty() {
                return text.to_string();
            }
        }
    }
    let claude = extract_text_content(json.get("content").unwrap_or(&Value::Null));
    if !claude.trim().is_empty() {
        return claude;
    }
    if let Some(parts) = json
        .get("candidates")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("content"))
        .and_then(|c| c.get("parts"))
        .and_then(|p| p.as_array())
    {
        let t: String = parts.iter().filter_map(|p| p.get("text").and_then(|v| v.as_str())).collect();
        if !t.trim().is_empty() {
            return t;
        }
    }
    if let Some(output) = json.get("output").and_then(|o| o.as_array()) {
        let t: String = output
            .iter()
            .filter_map(|o| o.get("content").and_then(|c| c.as_array()))
            .flat_map(|blocks| blocks.iter())
            .filter_map(|b| b.get("text").and_then(|v| v.as_str()))
            .collect();
        if !t.trim().is_empty() {
            return t;
        }
    }
    String::new()
}

/// Port of extractTextContent for {type:"text"} blocks / plain strings.
pub fn extract_text_content(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(blocks) => blocks
            .iter()
            .filter_map(|b| {
                if b.get("type").and_then(|t| t.as_str()) == Some("text") {
                    b.get("text").and_then(|t| t.as_str())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

/// Append a synthesized user turn to whichever message array the format uses.
pub fn append_user_turn(body: &Value, text: &str) -> Value {
    let mut next = body.clone();
    if next.get("messages").and_then(|v| v.as_array()).is_some() {
        next["messages"] = {
            let mut msgs = next["messages"].as_array().cloned().unwrap_or_default();
            msgs.push(json!({ "role": "user", "content": text }));
            Value::Array(msgs)
        };
    } else if next.get("input").and_then(|v| v.as_array()).is_some() {
        next["input"] = {
            let mut msgs = next["input"].as_array().cloned().unwrap_or_default();
            msgs.push(json!({ "role": "user", "content": text }));
            Value::Array(msgs)
        };
    } else if next.get("contents").and_then(|v| v.as_array()).is_some() {
        next["contents"] = {
            let mut msgs = next["contents"].as_array().cloned().unwrap_or_default();
            msgs.push(json!({ "role": "user", "parts": [{ "text": text }] }));
            Value::Array(msgs)
        };
    } else {
        next["messages"] = json!([{ "role": "user", "content": text }]);
    }
    next
}

/// Build the anonymized judge directive (buildJudgePrompt).
pub fn build_judge_prompt(answers: &[String]) -> String {
    let panel = answers
        .iter()
        .enumerate()
        .map(|(i, a)| format!("[Source {}]\n{}", i + 1, a))
        .collect::<Vec<_>>()
        .join("\n\n");
    [
        format!(
            "You are the JUDGE in a model-fusion panel. {} expert models independently answered the user's most recent request. Their responses are below, anonymized by source.",
            answers.len()
        ),
        String::new(),
        "Do NOT mention that multiple models were used, and do NOT refer to the sources. Produce ONE authoritative final answer addressed directly to the user.".to_string(),
        String::new(),
        "First, internally analyze the panel along these dimensions: consensus (points most sources agree on — treat as higher-confidence), contradictions (where they disagree — resolve with your own judgment), partial coverage, unique insights only one source surfaced, and blind spots every source missed. Then write the best possible final answer grounded in that analysis — more complete and correct than any single response, with no filler.".to_string(),
        String::new(),
        "=== PANEL RESPONSES ===".to_string(),
        panel,
        "=== END PANEL RESPONSES ===".to_string(),
        String::new(),
        "Now write the final answer to the user's original request.".to_string(),
    ]
    .join("\n")
}

/// Strip tools/tool_choice/stream_options and force stream:false for panel calls.
pub fn build_panel_body(body: &Value) -> Value {
    let mut panel = body.clone();
    if let Some(obj) = panel.as_object_mut() {
        obj.remove("tools");
        obj.remove("tool_choice");
        obj.remove("stream_options");
        obj.insert("stream".to_string(), Value::Bool(false));
    }
    panel
}

/// Port of handleFusionChat (sync): run the panel sequentially via `handler`
/// (Node fans out in parallel; Rust callers with tokio should spawn tasks and
/// call `judge_fusion` on the collected answers), then synthesize with the
/// judge model.
pub fn handle_fusion_chat(
    body: &Value,
    models: &[String],
    handler: &SingleModelHandler<'_>,
    judge_model: Option<&str>,
    _caps: &CapabilityMap,
) -> ComboResult {
    let panel: Vec<String> = models.iter().filter(|m| !m.is_empty()).cloned().collect();
    if panel.is_empty() {
        return ComboResult {
            outcome: DispatchOutcome::Failure { status: 400, message: "Fusion combo has no models".to_string(), retry_after_until_ms: None },
            attempts: 0,
        };
    }
    if panel.len() == 1 {
        return ComboResult { outcome: handler(body, &panel[0]), attempts: 1 };
    }

    let panel_body = build_panel_body(body);
    let mut answers = Vec::new();
    for m in &panel {
        if let DispatchOutcome::Success(v) = handler(&panel_body, m) {
            let t = extract_panel_text(&v);
            if !t.trim().is_empty() {
                answers.push(t);
            }
        }
    }

    match answers.len() {
        0 => ComboResult {
            outcome: DispatchOutcome::Failure { status: 503, message: "All fusion panel models failed".to_string(), retry_after_until_ms: None },
            attempts: panel.len() as u32,
        },
        1 => {
            // Degraded: single answer returned directly via the judge model (or panel[0]).
            let judge = judge_model.unwrap_or(panel[0].as_str());
            let judge_body = append_user_turn(body, &answers[0]);
            ComboResult { outcome: handler(&judge_body, judge), attempts: panel.len() as u32 }
        }
        _ => {
            let judge = judge_model.unwrap_or(panel[0].as_str());
            let prompt = build_judge_prompt(&answers);
            let judge_body = append_user_turn(body, &prompt);
            ComboResult { outcome: handler(&judge_body, judge), attempts: panel.len() as u32 }
        }
    }
}

// keep capability table referenced even when tests are compiled out
#[allow(dead_code)]
fn _cap_witness(caps: &CapabilityMap) -> Option<&ModelCapabilities> {
    caps.get("x/y")
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::{
        build_model_lock_update, check_fallback_error,
        dispatch_single_model, format_retry_after, get_earliest_rate_limited_until,
        get_quota_cooldown, is_account_unavailable, is_model_lock_active, parse_model,
        parse_upstream_error, resolve_model_info,
        resolve_provider_alias, select_connection, sse_done_frame, sse_frame_from_chunk, ComboConfig,
        DispatchOutcome, DispatchSettings,
    };
    use crate::dispatch::combo::{
        build_judge_prompt, build_panel_body, extract_panel_text, handle_combo_chat,
        handle_fusion_chat, compute_rotation, detect_required_capabilities,
        reorder_by_capabilities, RequiredCapabilities, CapabilityMap, ModelCapabilities,
    };
    use crate::dispatch::ProviderConnection;
    use serde_json::json;
    use std::collections::HashMap;

    fn caps(vision: bool, tools: bool) -> ModelCapabilities {
        ModelCapabilities { vision, pdf: false, audio_input: false, video_input: false, tools, search: false }
    }

    // --- 1. Model resolve: explicit prefix ---
    #[test]
    fn parse_model_explicit_prefix() {
        let p = parse_model("ag/gemini-3-pro");
        assert_eq!(p.provider.as_deref(), Some("antigravity"));
        assert_eq!(p.model.as_deref(), Some("gemini-3-pro"));
        assert!(!p.is_alias);
        assert_eq!(p.provider_alias.as_deref(), Some("ag"));
    }

    // --- 2. Model resolve: alias map + builtin + name inference ---
    #[test]
    fn resolve_model_info_aliases_and_inference() {
        let mut aliases = HashMap::new();
        aliases.insert("fast".to_string(), "oc/gpt-5-mini".to_string());
        let (prov, model) = resolve_model_info("fast", &aliases);
        assert_eq!((prov.as_deref(), model.as_str()), (Some("opencode"), "gpt-5-mini"));

        let (prov, model) = resolve_model_info("grok-build", &HashMap::new());
        assert_eq!((prov.as_deref(), model.as_str()), (Some("gemini-cli"), "grok-build"));

        let (prov, model) = resolve_model_info("claude-sonnet-4", &HashMap::new());
        assert_eq!((prov.as_deref(), model.as_str()), (Some("anthropic"), "claude-sonnet-4"));

        let (prov, _) = resolve_model_info("mystery-model", &HashMap::new());
        assert_eq!(prov.as_deref(), Some("openai"));
    }

    // --- 3. Provider match: alias table ---
    #[test]
    fn provider_alias_matching() {
        assert_eq!(resolve_provider_alias("oc"), "opencode");
        assert_eq!(resolve_provider_alias("cx"), "codex");
        assert_eq!(resolve_provider_alias("zc"), "zcode");
        assert_eq!(resolve_provider_alias("gweb"), "gemini-web");
        assert_eq!(resolve_provider_alias("unknown-x"), "unknown-x");
    }

    // --- 4. Strategy round-robin rotation order ---
    #[test]
    fn round_robin_rotation() {
        let models: Vec<String> = ["a/m1", "b/m2", "c/m3"].iter().map(|s| s.to_string()).collect();
        let out = compute_rotation(&models, "round-robin", 1, (0, 0));
        assert_eq!(out.models, models);
        assert_eq!((out.next_index, out.consecutive_use_count), (1, 0));
        let out = compute_rotation(&models, "round-robin", 1, (1, 0));
        assert_eq!(out.models[0], "b/m2");
        // wraps
        let out = compute_rotation(&models, "round-robin", 1, (2, 0));
        assert_eq!(out.models[0], "c/m3");
        assert_eq!(out.next_index, 0);
    }

    // --- 5. Sticky limit holds index ---
    #[test]
    fn sticky_limit_rotation() {
        let models: Vec<String> = ["a/m1", "b/m2"].iter().map(|s| s.to_string()).collect();
        let out = compute_rotation(&models, "round-robin", 3, (0, 0));
        assert_eq!((out.next_index, out.consecutive_use_count), (0, 1));
        let out = compute_rotation(&models, "round-robin", 3, (0, 1));
        assert_eq!((out.next_index, out.consecutive_use_count), (0, 2));
        let out = compute_rotation(&models, "round-robin", 3, (0, 2));
        assert_eq!((out.next_index, out.consecutive_use_count), (1, 0));
    }

    // --- 6. Fallback strategy never rotates ---
    #[test]
    fn fallback_strategy_is_static() {
        let models: Vec<String> = ["a/m1", "b/m2"].iter().map(|s| s.to_string()).collect();
        let out = compute_rotation(&models, "fallback", 1, (0, 5));
        assert_eq!(out.models, models);
        assert_eq!((out.next_index, out.consecutive_use_count), (0, 5));
    }

    // --- 7. Capability detect: vision via image block, trailing-user-turn only ---
    #[test]
    fn detect_capabilities_vision_trailing_turn() {
        let body = json!({
            "messages": [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/img.png"}}]},
                {"role": "assistant", "content": "seen"},
                {"role": "user", "content": "just text now"}
            ]
        });
        let req = detect_required_capabilities(&body);
        assert!(!req.vision, "history image must not pin the combo");
        assert!(req.is_empty());

        let body_now = json!({
            "messages": [
                {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/png;base64,x"}]}
            ]
        });
        assert!(detect_required_capabilities(&body_now).vision);
    }

    // --- 8. Capability detect: pdf mime, attachments, tools ---
    #[test]
    fn detect_capabilities_pdf_and_tools() {
        let body = json!({
            "messages": [{"role": "user", "content": "see data:application/pdf;base64,abc"}],
            "tools": [{"type": "function", "function": {"name": "f"}}]
        });
        let req = detect_required_capabilities(&body);
        assert!(req.pdf);
        assert!(req.tools);

        let choice_only = json!({"tool_choice": "auto"});
        assert!(detect_required_capabilities(&choice_only).tools);
    }

    // --- 9. Reorder by capabilities (tiers, stable) ---
    #[test]
    fn reorder_by_capabilities_tiers() {
        let models: Vec<String> = ["p/text1", "q/text2", "r/vision1"].iter().map(|s| s.to_string()).collect();
        let mut caps_map = CapabilityMap::new();
        caps_map.insert("p/text1".into(), caps(false, false));
        caps_map.insert("q/text2".into(), caps(false, true));
        caps_map.insert("r/vision1".into(), caps(true, true));

        let mut req = RequiredCapabilities::default();
        req.vision = true;
        req.tools = true;
        let reordered = reorder_by_capabilities(&models, &req, &caps_map);
        assert_eq!(reordered, vec!["r/vision1".to_string(), "p/text1".to_string(), "q/text2".to_string()]);
        // stability: equal tiers keep order
        let mut req2 = RequiredCapabilities::default();
        req2.vision = true;
        let reordered2 = reorder_by_capabilities(&models, &req2, &caps_map);
        assert_eq!(reordered2, vec!["r/vision1".to_string(), "p/text1".to_string(), "q/text2".to_string()]);
    }

    // --- 10. Fallback chain: 503 -> next model, 400 -> no fallback ---
    #[test]
    fn combo_fallback_chain() {
        let models: Vec<String> = ["p/a", "q/b"].iter().map(|s| s.to_string()).collect();
        let body = json!({"messages": [{"role": "user", "content": "hi"}]});
        let failures = std::cell::RefCell::new(0u32);
        let handler = |_b: &Value, m: &str| -> DispatchOutcome {
            if m == "p/a" {
                *failures.borrow_mut() += 1;
                DispatchOutcome::Failure { status: 503, message: "overloaded".into(), retry_after_until_ms: None }
            } else {
                DispatchOutcome::Success(json!({"choices": [{"message": {"content": format!("from {m}")}}]}))
            }
        };
        let result = handle_combo_chat(&body, &models, &handler, Some("combo1"), "fallback", 1, false, &CapabilityMap::new());
        assert!(matches!(result.outcome, DispatchOutcome::Success(_)));
        assert_eq!(result.attempts, 2);

        // Non-fallbackable 400 returns immediately.
        let handler400 = |_b: &Value, _m: &str| -> DispatchOutcome {
            DispatchOutcome::Failure { status: 400, message: "bad request".into(), retry_after_until_ms: None }
        };
        let result = handle_combo_chat(&body, &models, &handler400, Some("combo2"), "fallback", 1, false, &CapabilityMap::new());
        assert_eq!(result.attempts, 1);
        match result.outcome {
            DispatchOutcome::Failure { status, .. } => assert_eq!(status, 400),
            _ => panic!("expected failure"),
        }
    }

    // --- 11. Combo exhaust -> 503 with retryAfter; no-credentials normalization ---
    #[test]
    fn combo_all_fail_returns_503() {
        let models: Vec<String> = ["p/a", "q/b"].iter().map(|s| s.to_string()).collect();
        let body = json!({"messages": [{"role": "user", "content": "hi"}]});
        let handler = |_b: &Value, _m: &str| -> DispatchOutcome {
            DispatchOutcome::Failure { status: 429, message: "rate limit".into(), retry_after_until_ms: Some(9_999_999_999) }
        };
        let result = handle_combo_chat(&body, &models, &handler, Some("combo3"), "fallback", 1, false, &CapabilityMap::new());
        match result.outcome {
            DispatchOutcome::Failure { status, message, retry_after_until_ms } => {
                // Mirrors Node: status = lastStatus (429), not forced 503.
                assert_eq!(status, 429);
                assert!(message.contains("reset after"));
                assert!(retry_after_until_ms.is_some());
            }
            _ => panic!("expected failure"),
        }
    }

    // --- 12. check_fallback_error rules + backoff ---
    #[test]
    fn fallback_error_rules() {
        let d = check_fallback_error(429, "rate limited", 0);
        assert!(d.should_fallback);
        assert_eq!(d.cooldown_ms, get_quota_cooldown(1)); // 1s
        let d2 = check_fallback_error(429, "quota exceeded", 1);
        assert_eq!(d2.cooldown_ms, get_quota_cooldown(2)); // 2s
        assert_eq!(d2.new_backoff_level, Some(2));
        let d3 = check_fallback_error(400, "context overflow", 0);
        assert!(!d3.should_fallback);
        let d4 = check_fallback_error(503, "", 0);
        assert!(d4.should_fallback);
        let d5 = check_fallback_error(500, "no credentials for antigravity", 0);
        assert!(d5.should_fallback);
        assert_eq!(d5.cooldown_ms, 0);
    }

    // --- 13. Combo models from data (bare name only) ---
    #[test]
    fn combo_models_from_data() {
        let settings = DispatchSettings {
            combos: vec![ComboConfig {
                name: "ultra".into(),
                models: vec!["ag/m1".into(), "oc/m2".into()],
                strategy: "fallback".into(),
                sticky_limit: 1,
                judge_model: None,
            }],
            ..Default::default()
        };
        assert!(settings.combo_models("ultra").is_some());
        assert!(settings.combo_models("ag/m1").is_none(), "provider/model must not be a combo");
        assert!(settings.combo_models("nope").is_none());
    }

    // --- 14. Connection selection: priority, active, quota strikes, model locks ---
    #[test]
    fn connection_selection_priority_and_strikes() {
        use crate::dispatch::{ProviderConnection, ProviderStrategy};
        let mk = |id: &str, active: bool, prio: u32, limited: Option<u64>| ProviderConnection {
            id: id.into(),
            provider: "antigravity".into(),
            active,
            priority: prio,
            credentials: Default::default(),
            rate_limited_until: limited,
            model_locks: HashMap::new(),
            backoff_level: 0,
        };
        let settings = DispatchSettings {
            provider_strategy: [("antigravity".to_string(), "fallback".to_string())].into_iter().collect(),
            provider_connections: vec![
                mk("c-low", true, 10, None),
                mk("c-high", true, 1, None),
                mk("c-dead", false, 0, None),
            ],
            ..Default::default()
        };
        let counters: HashMap<String, std::sync::atomic::AtomicU64> = HashMap::new();
        let conn = select_connection(&settings, "antigravity", "m", &counters, 1000).unwrap();
        assert_eq!(conn.id, "c-high");

        // Strike the high-priority connection; low becomes the pick.
        let mut settings = settings;
        settings.provider_connections[1].rate_limited_until = Some(2000);
        let conn = select_connection(&settings, "antigravity", "m", &counters, 1500).unwrap();
        assert_eq!(conn.id, "c-low");
        // after cooldown expiry it's available again
        let conn = select_connection(&settings, "antigravity", "m", &counters, 2500).unwrap();
        assert_eq!(conn.id, "c-high");

        // no usable connection at all
        settings.provider_connections[0].active = false;
        settings.provider_connections[1].active = false;
        assert!(select_connection(&settings, "antigravity", "m", &counters, 1000).is_none());
        assert_eq!(settings.strategy_for("antigravity"), ProviderStrategy::Sticky);
    }

    // --- 15. Model lock blocks a connection ---
    #[test]
    fn model_lock_blocks_connection() {
        let mut locks = HashMap::new();
        locks.insert("modelLock_m1".to_string(), 5000u64);
        assert!(is_model_lock_active(&locks, Some("m1"), 1000));
        assert!(!is_model_lock_active(&locks, Some("m1"), 6000));
        assert!(!is_model_lock_active(&locks, Some("m2"), 1000));
        let (key, until) = build_model_lock_update(Some("m1"), 1000, 2000);
        assert_eq!(key, "modelLock_m1");
        assert_eq!(until, 3000);
    }

    // --- 16. Fusion: panel text extraction + judge prompt ---
    #[test]
    fn fusion_panel_text_and_judge() {
        let openai = json!({"choices": [{"message": {"content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]}}]});
        assert_eq!(extract_panel_text(&openai), "AB");
        let claude = json!({"content": [{"type": "text", "text": "C"}]});
        assert_eq!(extract_panel_text(&claude), "C");
        let gemini = json!({"candidates": [{"content": {"parts": [{"text": "D"}, {"text": "E"}]}}]});
        assert_eq!(extract_panel_text(&gemini), "DE");
        let responses = json!({"output": [{"content": [{"text": "F"}]}]});
        assert_eq!(extract_panel_text(&responses), "F");

        let prompt = build_judge_prompt(&["one".into(), "two".into()]);
        assert!(prompt.contains("[Source 1]"));
        assert!(prompt.contains("[Source 2]"));
        assert!(prompt.contains("JUDGE"));
    }

    // --- 17. Fusion handling: quorum to judge, zero answers -> 503 ---
    #[test]
    fn fusion_handling() {
        let body = json!({"messages": [{"role": "user", "content": "q"}]});
        let models: Vec<String> = ["p/a", "q/b"].iter().map(|s| s.to_string()).collect();
        let seen_models = std::cell::RefCell::new(vec![]);
        let handler = |_b: &Value, m: &str| -> DispatchOutcome {
            seen_models.borrow_mut().push(m.to_string());
            if m == "q/b" {
                DispatchOutcome::Failure { status: 503, message: "down".into(), retry_after_until_ms: None }
            } else {
                DispatchOutcome::Success(json!({"choices": [{"message": {"content": "answer"}}]}))
            }
        };
        let result = handle_fusion_chat(&body, &models, &handler, Some("p/judge"), &CapabilityMap::new());
        assert!(matches!(result.outcome, DispatchOutcome::Success(_)));
        // panel (2) + judge; panel body was non-streaming w/o tools for the failed one too
        assert_eq!(seen_models.borrow().len(), 3);
        assert_eq!(seen_models.borrow()[2], "p/judge");

        let handler_fail = |_b: &Value, _m: &str| -> DispatchOutcome {
            DispatchOutcome::Failure { status: 503, message: "down".into(), retry_after_until_ms: None }
        };
        let result = handle_fusion_chat(&body, &models, &handler_fail, None, &CapabilityMap::new());
        match result.outcome {
            DispatchOutcome::Failure { status, .. } => assert_eq!(status, 503),
            _ => panic!("expected failure"),
        }

        // empty combo
        let result = handle_fusion_chat(&body, &[], &handler, None, &CapabilityMap::new());
        match result.outcome {
            DispatchOutcome::Failure { status, .. } => assert_eq!(status, 400),
            _ => panic!("expected failure"),
        }
    }

    // --- 18. Panel body strips tools and forces non-streaming ---
    #[test]
    fn panel_body_stripped() {
        let body = json!({"stream": true, "stream_options": {"x": 1}, "tools": [{"t": 1}], "tool_choice": "auto", "messages": []});
        let panel = build_panel_body(&body);
        assert_eq!(panel["stream"], false);
        assert!(panel.get("tools").is_none());
        assert!(panel.get("tool_choice").is_none());
        assert!(panel.get("stream_options").is_none());
    }

    // --- 19. retry-after formatting + account unavailability ---
    #[test]
    fn retry_after_and_unavailability() {
        assert_eq!(format_retry_after(90_000, 0), "reset after 1m 30s");
        assert_eq!(format_retry_after(0, 1000), "reset after 0s");
        assert!(is_account_unavailable(Some(2000), 1000));
        assert!(!is_account_unavailable(Some(1000), 1000));
        assert!(!is_account_unavailable(None, 1000));
        assert_eq!(get_earliest_rate_limited_until(&[Some(3000), Some(2000), None], 1000), Some(2000));
        assert_eq!(get_earliest_rate_limited_until(&[Some(500)], 1000), None);
    }

    // --- 20. dispatch_single_model: no connection -> 503; with connection -> success payload ---
    #[test]
    fn dispatch_single_model_paths() {
        let settings = DispatchSettings::default();
        let counters: HashMap<String, std::sync::atomic::AtomicU64> = HashMap::new();
        let body = json!({"messages": []});
        match dispatch_single_model(&settings, "claude-3", body.clone(), &counters) {
            DispatchOutcome::Failure { status, message, .. } => {
                assert_eq!(status, 503);
                assert!(message.contains("no credentials"));
            }
            _ => panic!("expected failure"),
        }
        let mut settings = DispatchSettings::default();
        settings.provider_connections.push(ProviderConnection {
            id: "c1".into(),
            provider: "anthropic".into(),
            active: true,
            priority: 1,
            credentials: Default::default(),
            rate_limited_until: None,
            model_locks: HashMap::new(),
            backoff_level: 0,
        });
        match dispatch_single_model(&settings, "claude-3", body, &counters) {
            DispatchOutcome::Success(v) => {
                assert_eq!(v["object"], "chat.completion");
                assert_eq!(v["dispatch"]["provider"], "anthropic");
                assert_eq!(v["dispatch"]["connection_id"], "c1");
            }
            _ => panic!("expected success"),
        }
    }

    // --- 21. SSE frame helpers + upstream error parse ---
    #[test]
    fn sse_frames_and_error_parse() {
        let chunk = json!({"choices": [{"delta": {"content": "hi"}}]});
        let frame = sse_frame_from_chunk(&chunk);
        assert!(frame.starts_with("data: {"));
        assert!(frame.ends_with("\n\n") || frame.ends_with("

"));
        assert_eq!(sse_done_frame(), "data: [DONE]\n\n");
        let err = parse_upstream_error(429, r#"{"error":{"message":"slow down"}}"#);
        assert_eq!(err.status, 429);
        assert_eq!(err.message, "slow down");
        let err = parse_upstream_error(500, "");
        assert_eq!(err.message, "HTTP 500");
    }
}
