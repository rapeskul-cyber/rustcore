// Rust port of open-sse/executors/base.js — BaseExecutor.
// Trait Executor + shared retry/fallback engine used by all provider executors.
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::time::Duration;

pub const HTTP_RATE_LIMITED: u16 = 429;
pub const HTTP_BAD_GATEWAY: u16 = 502;
pub const HTTP_SERVER_ERROR: u16 = 500;
pub const HTTP_SERVICE_UNAVAILABLE: u16 = 503;
pub const HTTP_GATEWAY_TIMEOUT: u16 = 504;

pub const FETCH_CONNECT_TIMEOUT_MS: u64 = 30_000;
pub const ANTHROPIC_API_VERSION: &str = "2023-06-01";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Credentials {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_token: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cookie: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub project_id: Option<String>,
    #[serde(default)]
    pub provider_specific_data: HashMap<String, Value>,
    /// Token lifetime hint from refresh responses (seconds).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_in: Option<i64>,
    /// Raw incoming client headers (e.g. anthropic-beta passthrough).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_headers: Option<HashMap<String, String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RetryEntry {
    #[serde(default)]
    pub attempts: u32,
    #[serde(default)]
    pub delay_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProviderConfig {
    #[serde(default)]
    pub base_urls: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_url: Option<String>,
    #[serde(default)]
    pub headers: HashMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub url_suffix: Option<String>,
    #[serde(default)]
    pub quirks: HashMap<String, bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry: Option<HashMap<u16, RetryEntry>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub no_auth: bool,
    // OAuth client creds used by refresh grants (gemini/antigravity etc.)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub client_secret: Option<String>,
}

impl ProviderConfig {
    pub fn simple(base_url: &str) -> Self {
        Self {
            base_url: Some(base_url.to_string()),
            ..Default::default()
        }
    }
}

/// Default retry config, mirrors DEFAULT_RETRY_CONFIG in runtimeConfig.js.
pub fn default_retry_config() -> HashMap<u16, RetryEntry> {
    HashMap::from([
        (
            HTTP_RATE_LIMITED,
            RetryEntry {
                attempts: 3,
                delay_ms: 1_000,
            },
        ),
        (
            HTTP_SERVER_ERROR,
            RetryEntry {
                attempts: 2,
                delay_ms: 1_000,
            },
        ),
        (
            HTTP_BAD_GATEWAY,
            RetryEntry {
                attempts: 2,
                delay_ms: 1_000,
            },
        ),
        (
            HTTP_SERVICE_UNAVAILABLE,
            RetryEntry {
                attempts: 2,
                delay_ms: 1_000,
            },
        ),
        (
            HTTP_GATEWAY_TIMEOUT,
            RetryEntry {
                attempts: 2,
                delay_ms: 1_000,
            },
        ),
    ])
}

fn resolve_retry_entry(entry: Option<&RetryEntry>) -> RetryEntry {
    entry.cloned().unwrap_or(RetryEntry {
        attempts: 1,
        delay_ms: 500,
    })
}

/// Outcome of execute(): the prepared upstream request.
#[derive(Debug, Clone)]
pub struct UpstreamRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParsedError {
    pub status: u16,
    pub message: String,
}

#[async_trait]
pub trait Executor: Send + Sync {
    fn provider(&self) -> &str;
    fn config(&self) -> &ProviderConfig;

    /// All fallback base URLs, in order.
    fn base_urls(&self) -> Vec<String> {
        let cfg = self.config();
        if !cfg.base_urls.is_empty() {
            cfg.base_urls.clone()
        } else if let Some(b) = &cfg.base_url {
            vec![b.clone()]
        } else {
            vec![]
        }
    }

    fn fallback_count(&self) -> usize {
        self.base_urls().len().max(1)
    }

    /// Build the upstream URL for this attempt. Mirrors BaseExecutor.buildUrl.
    fn build_url(&self, model: &str, stream: bool, url_index: usize, creds: &Credentials)
    -> String;

    /// Provider-specific request transformation (default: identity).
    fn transform_request(
        &self,
        model: &str,
        body: Value,
        stream: bool,
        creds: &Credentials,
    ) -> Value {
        let _ = (model, stream, creds);
        body
    }

    /// Auth + content headers for the request.
    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let mut headers: Vec<(String, String)> =
            vec![("Content-Type".to_string(), "application/json".to_string())];
        for (k, v) in &self.config().headers {
            headers.push((k.clone(), v.clone()));
        }
        if !self.config().no_auth {
            let token = creds.access_token.as_deref().or(creds.api_key.as_deref());
            if let Some(t) = token {
                headers.push(("Authorization".to_string(), format!("Bearer {t}")));
            }
        }
        if stream {
            headers.push(("Accept".to_string(), "text/event-stream".to_string()));
        }
        headers
    }

    /// Retry across fallback URLs when the current URL returns a rate limit.
    fn should_retry_status(&self, status: u16, url_index: usize) -> bool {
        status == HTTP_RATE_LIMITED && url_index + 1 < self.fallback_count()
    }

    fn parse_error(&self, status: u16, body_text: &str) -> ParsedError {
        ParsedError {
            status,
            message: if body_text.is_empty() {
                format!("HTTP {status}")
            } else {
                body_text.to_string()
            },
        }
    }

    /// Per-status retry config: { status -> (attempts, delay_ms) }.
    fn retry_config(&self) -> HashMap<u16, RetryEntry> {
        let mut cfg = default_retry_config();
        if let Some(over) = &self.config().retry {
            for (k, v) in over {
                cfg.insert(*k, v.clone());
            }
        }
        cfg
    }

    /// Hook: compute a dynamic retry delay from the upstream response.
    /// Ok(Some(ms)) → wait ms then retry same URL; Ok(None) → no dynamic hook;
    /// Err(()) → veto retry (use fallback / propagate error).
    async fn compute_retry_delay(
        &self,
        _status: u16,
        _attempt: u32,
        _default_ms: u64,
        _body_text: &str,
    ) -> Result<Option<u64>, ()> {
        Ok(None)
    }

    /// Refresh OAuth credentials; returns new credentials or None.
    async fn refresh_credentials(
        &self,
        creds: &Credentials,
        _client: &reqwest::Client,
    ) -> Option<Credentials> {
        let _ = creds;
        None
    }

    /// Does the access token need a proactive refresh? (Heuristic port of
    /// shouldRefreshCredentials: refresh when the token is absent.)
    fn needs_refresh(&self, creds: &Credentials) -> bool {
        creds.access_token.is_none() && creds.refresh_token.is_some()
    }

    /// The core execute loop: per-URL retry with per-status attempt budget,
    /// fallback traversal, connect timeout. Returns the prepared upstream
    /// request (URL + headers + transformed body) on success.
    ///
    /// `send` is the transport function so the trait stays testable without
    /// a real network; it receives the prepared request and returns
    /// (status, body_text).
    async fn execute(
        &self,
        model: &str,
        body: Value,
        stream: bool,
        creds: &Credentials,
        send: &(dyn Fn(UpstreamRequest) -> Result<(u16, String), String> + Send + Sync),
    ) -> Result<UpstreamRequest, ExecutorError> {
        let fallback_count = self.fallback_count();
        let retry_cfg = self.retry_config();
        let mut attempts_by_url: HashMap<usize, u32> = HashMap::new();
        let mut last_error: Option<String> = None;
        let mut last_status: u16 = 0;
        let mut last_prepared: Option<UpstreamRequest> = None;
        let timeout_ms = self.config().timeout_ms.unwrap_or(FETCH_CONNECT_TIMEOUT_MS);

        let _ = timeout_ms; // transport-side concern; connect timeout applied by caller

        let mut url_index = 0usize;
        while url_index < fallback_count {
            let url = self.build_url(model, stream, url_index, creds);
            let transformed = self.transform_request(model, body.clone(), stream, creds);
            let headers = self.build_headers(creds, stream);
            let prepared = UpstreamRequest {
                url: url.clone(),
                headers,
                body: transformed,
            };
            let entry = attempts_by_url.entry(url_index).or_insert(0);

            match send(prepared.clone()) {
                Ok((status, body_text)) => {
                    // tryRetry: status-keyed retry budget on the same URL.
                    let re = resolve_retry_entry(retry_cfg.get(&status));
                    if re.attempts > 0 && *entry < re.attempts {
                        let default_ms = re.delay_ms;
                        let attempt = *entry + 1;
                        match self
                            .compute_retry_delay(status, attempt, default_ms, &body_text)
                            .await
                        {
                            Ok(Some(ms)) => {
                                *entry += 1;
                                tokio::time::sleep(Duration::from_millis(ms)).await;
                                continue;
                            }
                            Ok(None) => {}
                            Err(()) => {}
                        }
                    }
                    if self.should_retry_status(status, url_index) {
                        last_status = status;
                        last_prepared = Some(prepared);
                        url_index += 1;
                        continue;
                    }
                    if status >= 400 {
                        let err = self.parse_error(status, &body_text);
                        last_status = status;
                        last_error = Some(err.message);
                        last_prepared = Some(prepared);
                        url_index += 1;
                        continue;
                    }
                    return Ok(prepared);
                }
                Err(e) => {
                    // Map network errors to the 502 retry config (base.js behavior).
                    last_error = Some(e.clone());
                    let entry = attempts_by_url.entry(url_index).or_insert(0);
                    let re = resolve_retry_entry(retry_cfg.get(&HTTP_BAD_GATEWAY));
                    if re.attempts > 0 && *entry < re.attempts {
                        *entry += 1;
                        tokio::time::sleep(Duration::from_millis(re.delay_ms)).await;
                        continue;
                    }
                    if url_index + 1 < fallback_count {
                        url_index += 1;
                        continue;
                    }
                    return Err(ExecutorError::Network(e));
                }
            }
        }
        Err(ExecutorError::AllUrlsFailed {
            count: fallback_count,
            status: last_status,
            message: last_error.unwrap_or_else(|| "unknown".to_string()),
            _last_prepared: last_prepared.map(Box::new),
        })
    }
}

#[derive(Debug)]
pub enum ExecutorError {
    Network(String),
    AllUrlsFailed {
        count: usize,
        status: u16,
        message: String,
        _last_prepared: Option<Box<UpstreamRequest>>,
    },
}

impl std::fmt::Display for ExecutorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExecutorError::Network(e) => write!(f, "network error: {e}"),
            ExecutorError::AllUrlsFailed {
                count,
                status,
                message,
                ..
            } => {
                write!(
                    f,
                    "all {count} URLs failed (last status {status}): {message}"
                )
            }
        }
    }
}
impl std::error::Error for ExecutorError {}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct TestExecutor {
        cfg: ProviderConfig,
        provider: String,
    }

    impl TestExecutor {
        fn new(urls: Vec<&str>) -> Self {
            Self {
                cfg: ProviderConfig {
                    base_urls: urls.into_iter().map(String::from).collect(),
                    ..Default::default()
                },
                provider: "test".into(),
            }
        }
    }

    #[async_trait]
    impl Executor for TestExecutor {
        fn provider(&self) -> &str {
            &self.provider
        }
        fn config(&self) -> &ProviderConfig {
            &self.cfg
        }
        fn build_url(&self, _m: &str, _s: bool, i: usize, _c: &Credentials) -> String {
            self.base_urls()[i.min(self.base_urls().len() - 1)].clone()
        }
    }

    fn creds() -> Credentials {
        Credentials {
            access_token: Some("tok".into()),
            ..Default::default()
        }
    }

    fn body() -> Value {
        json!({"model": "m", "messages": []})
    }

    fn sender(
        statuses: Vec<(String, u16, &str)>,
    ) -> impl Fn(UpstreamRequest) -> Result<(u16, String), String> + Send + Sync {
        // Match by URL substring; last entry is the default.
        move |req: UpstreamRequest| {
            for (url_part, st, txt) in &statuses {
                if req.url.contains(url_part.as_str()) {
                    return Ok((*st, txt.to_string()));
                }
            }
            let (_, st, txt) = statuses.last().unwrap();
            Ok((*st, txt.to_string()))
        }
    }

    #[tokio::test]
    async fn returns_first_success() {
        let ex = TestExecutor::new(vec!["https://a", "https://b"]);
        let send = sender(vec![("a".into(), 200, "ok")]);
        let out = ex
            .execute("m", body(), true, &creds(), &send)
            .await
            .unwrap();
        assert!(out.url.starts_with("https://a"));
    }

    #[tokio::test]
    async fn falls_back_to_second_url_on_429() {
        let ex = TestExecutor::new(vec!["https://a", "https://b"]);
        let send = sender(vec![("a".into(), 429, "rl"), ("b".into(), 200, "ok")]);
        let out = ex
            .execute("m", body(), true, &creds(), &send)
            .await
            .unwrap();
        assert!(out.url.starts_with("https://b"));
    }

    #[tokio::test]
    async fn all_urls_fail_yields_error() {
        let ex = TestExecutor::new(vec!["https://a"]);
        let send = sender(vec![("a".into(), 500, "boom")]);
        let err = ex
            .execute("m", body(), true, &creds(), &send)
            .await
            .unwrap_err();
        assert!(matches!(err, ExecutorError::AllUrlsFailed { .. }));
    }

    #[tokio::test]
    async fn network_error_maps_to_502_retry_then_fallback() {
        let ex = TestExecutor::new(vec!["https://a", "https://b"]);
        let send = |req: UpstreamRequest| {
            if req.url.contains("a") {
                Err("conn refused".into())
            } else {
                Ok((200, "ok".into()))
            }
        };
        let out = ex
            .execute("m", body(), true, &creds(), &send)
            .await
            .unwrap();
        assert!(out.url.starts_with("https://b"));
    }

    #[test]
    fn default_retry_config_covers_key_statuses() {
        let cfg = default_retry_config();
        assert!(cfg.contains_key(&429));
        assert!(cfg.contains_key(&502));
    }

    #[test]
    fn parse_error_falls_back_to_http_status() {
        let ex = TestExecutor::new(vec!["https://a"]);
        let e = ex.parse_error(500, "");
        assert_eq!(e.message, "HTTP 500");
        let e = ex.parse_error(503, "detail");
        assert_eq!(e.message, "detail");
    }
}
