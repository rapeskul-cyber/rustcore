// Rust port of open-sse/executors/default.js — DefaultExecutor.
// Config-driven executor for registry providers: URL building (openai/anthropic/
// gemini formats), auth descriptors, json_schema fallback, OAuth refresh grants.
use super::base::*;
use async_trait::async_trait;
use serde_json::{Value, json};
use std::collections::HashMap;

/// Internal routing tags + agent-injected params stripped before sending
/// upstream (base.js execute loop, CPA standard).
pub const STRIPPED_BODY_KEYS: &[&str] = &[
    "_appliedPromptInjections",
    "_skipSystemPrompt",
    "_compact",
    "enable_thinking",
    "thinking_budget",
    "thinking_config",
    "return_citations",
];

pub fn strip_internal_params(body: &mut Value) {
    if let Some(obj) = body.as_object_mut() {
        for k in STRIPPED_BODY_KEYS {
            obj.remove(*k);
        }
    }
}

#[derive(Debug, Clone)]
pub struct AuthSpec {
    pub header: String,
    /// "bearer" → `Bearer <token>`, "raw" → token as-is.
    pub scheme: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct AuthDescriptor {
    /// Combined: always set the header (cookie || apiKey || accessToken).
    pub combined: Option<AuthSpec>,
    /// Split: set only the matching branch.
    pub api_key: Option<AuthSpec>,
    pub oauth: Option<AuthSpec>,
    pub anthropic_version: bool,
}

impl AuthDescriptor {
    pub fn bearer() -> Self {
        Self {
            combined: Some(AuthSpec {
                header: "Authorization".into(),
                scheme: "bearer",
            }),
            ..Default::default()
        }
    }
    pub fn x_api_key() -> Self {
        Self {
            combined: Some(AuthSpec {
                header: "x-api-key".into(),
                scheme: "raw",
            }),
            anthropic_version: true,
            ..Default::default()
        }
    }
    pub fn anthropic_compatible() -> Self {
        Self {
            api_key: Some(AuthSpec {
                header: "x-api-key".into(),
                scheme: "raw",
            }),
            oauth: Some(AuthSpec {
                header: "Authorization".into(),
                scheme: "bearer",
            }),
            anthropic_version: true,
            ..Default::default()
        }
    }
}

pub const OPENAI_COMPAT_BASE: &str = "https://api.openai.com/v1";
pub const ANTHROPIC_COMPAT_BASE: &str = "https://api.anthropic.com";

pub struct DefaultExecutor {
    provider: String,
    config: ProviderConfig,
    auth: AuthDescriptor,
}

impl DefaultExecutor {
    pub fn new(provider: &str, config: ProviderConfig) -> Self {
        let auth = Self::default_auth_descriptor(provider, &config);
        Self {
            provider: provider.to_string(),
            config,
            auth,
        }
    }

    fn default_auth_descriptor(provider: &str, cfg: &ProviderConfig) -> AuthDescriptor {
        if provider.starts_with("anthropic-compatible-") {
            return AuthDescriptor::anthropic_compatible();
        }
        if cfg.format.as_deref() == Some("claude") {
            return AuthDescriptor::x_api_key();
        }
        AuthDescriptor::bearer()
    }

    /// Fallback json_schema → json_object for openai-compatible providers
    /// without native Structured Output (default.js applyJsonSchemaFallback).
    pub fn apply_json_schema_fallback(&self, body: &mut Value) {
        if !self.provider.starts_with("openai-compatible-") {
            return;
        }
        let rf_type = body
            .get("response_format")
            .and_then(|rf| rf.get("type"))
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_string();
        let schema = body.pointer("/response_format/json_schema/schema").cloned();
        if rf_type != "json_schema" {
            return;
        }
        let Some(schema) = schema else { return };
        let schema_json = serde_json::to_string_pretty(&schema).unwrap_or_default();
        let prompt = format!(
            "You must respond with valid JSON that strictly follows this JSON schema:\n```json\n{schema_json}\n```\nRespond ONLY with the JSON object, no other text."
        );

        let obj = body.as_object_mut().unwrap();
        let mut messages = obj
            .get("messages")
            .and_then(|m| m.as_array())
            .cloned()
            .unwrap_or_default();
        // find system message
        let mut injected = false;
        for m in messages.iter_mut() {
            if m.get("role").and_then(|r| r.as_str()) == Some("system") {
                if let Some(c) = m.get("content").and_then(|c| c.as_str()) {
                    let new = format!("{c}\n\n{prompt}");
                    m["content"] = Value::String(new);
                } else if let Some(parts) = m.get_mut("content").and_then(|c| c.as_array_mut()) {
                    parts.push(json!({"type": "text", "text": format!("\n\n{prompt}")}));
                }
                injected = true;
                break;
            }
        }
        if !injected {
            messages.insert(0, json!({"role": "system", "content": prompt}));
        }
        obj.insert("messages".into(), Value::Array(messages));
        obj.insert("response_format".into(), json!({"type": "json_object"}));
    }

    fn resolve_auth_token(creds: &Credentials, _desc: &AuthDescriptor) -> Option<String> {
        if let Some(c) = &creds.cookie {
            return Some(c.clone());
        }
        if let Some(k) = &creds.api_key {
            return Some(k.clone());
        }
        creds.access_token.clone()
    }

    fn set_auth(headers: &mut HashMap<String, String>, spec: &AuthSpec, token: &str) {
        let v = if spec.scheme == "bearer" {
            format!("Bearer {token}")
        } else {
            token.to_string()
        };
        headers.insert(spec.header.clone(), v);
    }

    fn apply_auth(&self, headers: &mut HashMap<String, String>, creds: &Credentials) {
        let desc = &self.auth;
        let token = Self::resolve_auth_token(creds, desc);
        if let Some(spec) = &desc.combined {
            if let Some(t) = &token {
                Self::set_auth(headers, spec, t);
            }
            if desc.anthropic_version && !headers.contains_key("anthropic-version") {
                headers.insert(
                    "anthropic-version".into(),
                    ANTHROPIC_API_VERSION.to_string(),
                );
            }
            return;
        }
        if let Some(spec) = &desc.api_key {
            if let Some(t) = creds.cookie.as_deref().or(creds.api_key.as_deref()) {
                Self::set_auth(headers, spec, t);
            }
        } else if let Some(spec) = &desc.oauth {
            if let Some(t) = &creds.access_token {
                Self::set_auth(headers, spec, t);
            }
        }
        if desc.anthropic_version && !headers.contains_key("anthropic-version") {
            headers.insert(
                "anthropic-version".into(),
                ANTHROPIC_API_VERSION.to_string(),
            );
        }
    }

    fn is_openai_compat(&self) -> bool {
        self.provider.starts_with("openai-compatible-")
    }
    fn is_anthropic_compat(&self) -> bool {
        self.provider.starts_with("anthropic-compatible-")
    }
}

#[async_trait]
impl Executor for DefaultExecutor {
    fn provider(&self) -> &str {
        &self.provider
    }
    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    // Mirrors default.js buildUrl: runtimeTransport → compat prefixes → gemini
    // format → urlSuffix → {accountId} templating → plain baseUrl.
    fn build_url(
        &self,
        model: &str,
        stream: bool,
        _url_index: usize,
        creds: &Credentials,
    ) -> String {
        if let Some(base) = creds
            .provider_specific_data
            .get("baseUrl")
            .and_then(|b| b.as_str())
        {
            if self.is_openai_compat() {
                return format!("{}/chat/completions", base.trim_end_matches('/'));
            }
            if self.is_anthropic_compat() {
                return format!("{}/messages", base.trim_end_matches('/'));
            }
        }
        if self.is_openai_compat() {
            return format!("{OPENAI_COMPAT_BASE}/chat/completions");
        }
        if self.is_anthropic_compat() {
            return format!("{ANTHROPIC_COMPAT_BASE}/messages");
        }
        if self.config.format.as_deref() == Some("gemini") {
            let base = self.config.base_url.as_deref().unwrap_or_default();
            let action = if stream {
                "streamGenerateContent?alt=sse"
            } else {
                "generateContent"
            };
            return format!("{base}/{model}:{action}");
        }
        if let Some(suffix) = &self.config.url_suffix {
            return format!(
                "{}{}",
                self.config.base_url.as_deref().unwrap_or_default(),
                suffix
            );
        }
        let url = self.config.base_url.clone().unwrap_or_default();
        if url.contains("{accountId}") {
            let account_id = creds
                .provider_specific_data
                .get("accountId")
                .and_then(|a| a.as_str())
                .unwrap_or_default();
            return url.replace("{accountId}", account_id);
        }
        url
    }

    fn transform_request(
        &self,
        _model: &str,
        mut body: Value,
        _stream: bool,
        _creds: &Credentials,
    ) -> Value {
        self.apply_json_schema_fallback(&mut body);
        // quirk: some openai-compatible providers reject client_metadata
        if self
            .config
            .quirks
            .get("dropClientMetadata")
            .copied()
            .unwrap_or(false)
        {
            if let Some(obj) = body.as_object_mut() {
                obj.remove("client_metadata");
            }
        }
        strip_internal_params(&mut body);
        body
    }

    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let mut map: HashMap<String, String> = HashMap::new();
        map.insert("Content-Type".into(), "application/json".into());
        for (k, v) in &self.config.headers {
            map.insert(k.clone(), v.clone());
        }
        self.apply_auth(&mut map, creds);

        if stream {
            map.insert("Accept".into(), "text/event-stream".into());
        }
        map.into_iter().collect()
    }
}

/// Generic OAuth refresh (default.js refreshWithForm / refreshWithJSON shape):
/// POST grant_type=refresh_token, return the token pair. Provider-specific
/// endpoints are passed in by callers/registry.
pub async fn refresh_with_form(
    client: &reqwest::Client,
    token_url: &str,
    params: &[(&str, &str)],
) -> Option<Credentials> {
    let form: Vec<(String, String)> = params
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    let resp = client
        .post(token_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .form(&form)
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let tokens: Value = resp.json().await.ok()?;
    let access = tokens.get("access_token")?.as_str()?.to_string();
    Some(Credentials {
        access_token: Some(access),
        refresh_token: tokens
            .get("refresh_token")
            .and_then(|t| t.as_str())
            .map(String::from),
        expires_in: tokens.get("expires_in").and_then(|e| e.as_i64()),
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn exec(provider: &str, cfg: ProviderConfig) -> DefaultExecutor {
        DefaultExecutor::new(provider, cfg)
    }

    #[test]
    fn build_url_openai_compat() {
        let ex = exec("openai-compatible-x", ProviderConfig::default());
        let creds = Credentials {
            provider_specific_data: HashMap::from([(
                "baseUrl".into(),
                json!("https://example.com/v1/"),
            )]),
            ..Default::default()
        };
        assert_eq!(
            ex.build_url("m", true, 0, &creds),
            "https://example.com/v1/chat/completions"
        );
    }

    #[test]
    fn build_url_anthropic_compat() {
        let ex = exec("anthropic-compatible-x", ProviderConfig::default());
        assert_eq!(
            ex.build_url("m", true, 0, &Credentials::default()),
            format!("{ANTHROPIC_COMPAT_BASE}/messages")
        );
    }

    #[test]
    fn build_url_gemini_format() {
        let cfg = ProviderConfig {
            base_url: Some("https://gen.googleapis.com".into()),
            format: Some("gemini".into()),
            ..Default::default()
        };
        let ex = exec("gemini", cfg);
        assert_eq!(
            ex.build_url("gemini-2.0", true, 0, &Credentials::default()),
            "https://gen.googleapis.com/gemini-2.0:streamGenerateContent?alt=sse"
        );
        assert_eq!(
            ex.build_url("gemini-2.0", false, 0, &Credentials::default()),
            "https://gen.googleapis.com/gemini-2.0:generateContent"
        );
    }

    #[test]
    fn build_url_account_id_template() {
        let cfg = ProviderConfig {
            base_url: Some("https://api.x.com/v1/accounts/{accountId}/messages".into()),
            ..Default::default()
        };
        let ex = exec("x", cfg);
        let creds = Credentials {
            provider_specific_data: HashMap::from([("accountId".into(), json!("acc123"))]),
            ..Default::default()
        };
        assert_eq!(
            ex.build_url("m", true, 0, &creds),
            "https://api.x.com/v1/accounts/acc123/messages"
        );
    }

    #[test]
    fn headers_bearer_auth() {
        let ex = exec("kimi", ProviderConfig::default());
        let creds = Credentials {
            access_token: Some("tok".into()),
            ..Default::default()
        };
        let hs: HashMap<_, _> = ex.build_headers(&creds, true).into_iter().collect();
        assert_eq!(hs.get("Authorization").unwrap(), "Bearer tok");
        assert_eq!(hs.get("Accept").unwrap(), "text/event-stream");
    }

    #[test]
    fn headers_anthropic_version_and_api_key() {
        let ex = exec("anthropic-compatible-x", ProviderConfig::default());
        let creds = Credentials {
            api_key: Some("sk".into()),
            ..Default::default()
        };
        let hs: HashMap<_, _> = ex.build_headers(&creds, false).into_iter().collect();
        assert_eq!(hs.get("x-api-key").unwrap(), "sk");
        assert_eq!(hs.get("anthropic-version").unwrap(), ANTHROPIC_API_VERSION);
        assert!(!hs.contains_key("Accept"));
    }

    #[test]
    fn json_schema_fallback_injects_system_prompt() {
        let ex = exec("openai-compatible-x", ProviderConfig::default());
        let mut body = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": {"type": "object"}}
            }
        });
        ex.apply_json_schema_fallback(&mut body);
        assert_eq!(body["response_format"]["type"], "json_object");
        assert_eq!(body["messages"][0]["role"], "system");
        assert!(
            body["messages"][0]["content"]
                .as_str()
                .unwrap()
                .contains("JSON schema")
        );
    }

    #[test]
    fn json_schema_fallback_noop_for_plain_providers() {
        let ex = exec("claude", ProviderConfig::default());
        let mut body = json!({
            "messages": [],
            "response_format": {"type": "json_schema"}
        });
        ex.apply_json_schema_fallback(&mut body);
        assert_eq!(body["response_format"]["type"], "json_schema");
    }

    #[test]
    fn transform_strips_internal_params() {
        let ex = exec("kimi", ProviderConfig::default());
        let body = json!({
            "messages": [],
            "_compact": true,
            "enable_thinking": true,
            "thinking_budget": 100,
            "_skipSystemPrompt": true
        });
        let out = ex.transform_request("m", body, true, &Credentials::default());
        for k in [
            "_compact",
            "enable_thinking",
            "thinking_budget",
            "_skipSystemPrompt",
        ] {
            assert!(out.get(k).is_none(), "{k} should be stripped");
        }
    }

    #[test]
    fn strip_internal_params_removes_routing_tags() {
        let mut v = json!({"_appliedPromptInjections": 1, "return_citations": true, "keep": 1});
        strip_internal_params(&mut v);
        assert!(v.as_object().unwrap().contains_key("keep"));
        assert_eq!(v.as_object().unwrap().len(), 1);
    }
}
