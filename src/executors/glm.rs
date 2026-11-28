// Rust port of:
//   - /opt/9router/src/lib/oauth/providers/glm.js (Zai GLM Coding OAuth,
//     ZCode CLI polling flow)
//   - /opt/9router/open-sse/providers/registry/glm.js (transport + models)
//
// There is no dedicated executor JS for provider "glm": the executor registry
// maps glm / glm-cn onto ZCodeExecutor("glm") (open-sse/executors/index.js:79).
// The request path is therefore zcode.rs — this module carries the OAuth
// device-flow state machine and the GLM registry constants.
//
// Ported: isSuccessCode, relativeSeconds, isDefaultName, pickOrgAndProject,
// fetchBusinessJson envelope validation (pure part), mapTokens, requestDeviceCode
// response parsing, pollToken state machine, resolveCodingPlanApiKey flow
// (network via reqwest), GLM registry config (endpoints, transport, models).
//
// Not ported (gaps):
//   - open-sse/utils/proxyFetch.js proxyAwareFetch (proxy-aware transport; plain
//     reqwest used here — wire a proxy-capable client before production use)
//   - crypto.randomBytes poll-token generation is delegated to the caller via
//     request_device_code(poll_token) so tests stay deterministic
//   - AbortSignal.timeout(10000) — reqwest timeout configured instead
use super::base::*;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::time::{SystemTime, UNIX_EPOCH};

pub const GLM_CLI_INIT_URL: &str = "https://zcode.z.ai/api/v1/oauth/cli/init";
pub const GLM_CLI_POLL_URL: &str = "https://zcode.z.ai/api/v1/oauth/cli/poll";
pub const GLM_BUSINESS_LOGIN_URL: &str = "https://api.z.ai/api/auth/z/login";
pub const GLM_API_BASE_URL: &str = "https://api.z.ai";
pub const GLM_PLAN_API_KEY_NAME: &str = "zcode-api-key";
pub const GLM_PROVIDER_ID: &str = "zai";

pub const GLM_TRANSPORT_BASE_URL: &str =
    "https://zcode.z.ai/api/v1/zcode-plan/anthropic/v1/messages";
pub const GLM_ANTHROPIC_VERSION: &str = "2023-06-01";
pub const GLM_USER_AGENT: &str = "ZCode/3.16.3";

pub const GLM_MODELS: &[(&str, &str)] = &[
    ("glm-5.3", "GLM 5.3"),
    ("glm-5.3-flash", "GLM 5.3 Flash (Vision)"),
    ("GLM-5.3", "GLM-5.3"),
    ("GLM-5.3-Flash", "GLM-5.3 Flash"),
    ("glm-5.2", "GLM 5.2"),
    ("glm-5.1", "GLM 5.1"),
    ("glm-5-turbo", "GLM 5 Turbo"),
    ("glm-5", "GLM 5"),
    ("glm-4.7", "GLM 4.7"),
    ("glm-4.6v", "GLM 4.6V (Vision)"),
];

pub const GLM_SEARCH_BASE_URL: &str = "https://api.z.ai/api/mcp/web_search_prime/mcp";

#[allow(dead_code)]
fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

/// JS isSuccessCode: code 0/200 (or absent) = success, string variants allowed.
pub fn is_success_code(code: &Value) -> bool {
    if code.is_null() {
        return true;
    }
    matches!(code, Value::Number(n) if n.as_i64() == Some(0) || n.as_i64() == Some(200))
        || code.as_str() == Some("0")
        || code.as_str() == Some("200")
}

/// JS relativeSeconds: absolute epoch (s or ms) → seconds from now; None when
/// absent/invalid or already expired.
pub fn relative_seconds(expires_at: &Value, now_ms: i64) -> Option<i64> {
    let raw = match expires_at {
        Value::Number(n) => n.as_f64()?,
        _ => return None,
    };
    if !raw.is_finite() || raw <= 0.0 {
        return None;
    }
    let ms = if raw > 1e12 { raw } else { raw * 1000.0 };
    let seconds = ((ms as i64) - now_ms) / 1000;
    if seconds > 0 {
        Some(seconds)
    } else {
        None
    }
}

/// JS isDefaultName: "默认机构"/"默认项目"/"default".
pub fn is_default_name(name: &str) -> bool {
    let normalized = name.trim().to_lowercase();
    normalized.contains("默认机构") || normalized.contains("默认项目") || normalized == "default"
}

/// JS pickOrgAndProject: prefer the org named 默认机构/default and the
/// non-team (projectType != "2") project named 默认项目/default, falling back
/// to the first entries. Returns (organizationId, projectId) or None.
pub fn pick_org_and_project(customer_info: &Value) -> Option<(String, String)> {
    let orgs = customer_info.get("organizations").and_then(|o| o.as_array())?;
    let mut personal_orgs: Vec<(&Value, Vec<&Value>)> = Vec::new();
    for org in orgs {
        let org_id = org.get("organizationId").and_then(|v| v.as_str());
        if org_id.is_none() || org_id.unwrap().trim().is_empty() {
            continue;
        }
        let projects: Vec<&Value> = org
            .get("projects")
            .and_then(|p| p.as_array())
            .map(|ps| {
                ps.iter()
                    .filter(|p| {
                        p.get("projectType")
                            .map(|t| t.as_str() != Some("2") && t.as_i64() != Some(2))
                            .unwrap_or(true)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !projects.is_empty() {
            personal_orgs.push((org, projects));
        }
    }
    if personal_orgs.is_empty() {
        return None;
    }
    let org = personal_orgs
        .iter()
        .find(|(o, _)| {
            o.get("organizationName")
                .and_then(|n| n.as_str())
                .map(is_default_name)
                .unwrap_or(false)
        })
        .unwrap_or(&personal_orgs[0]);
    let project = org
        .1
        .iter()
        .find(|p| {
            p.get("projectName")
                .and_then(|n| n.as_str())
                .map(is_default_name)
                .unwrap_or(false)
        })
        .cloned()
        .unwrap_or_else(|| &org.1[0]);
    let org_id = org.0.get("organizationId")?.as_str()?.to_string();
    let project_id = project.get("projectId")?.as_str()?.to_string();
    Some((org_id, project_id))
}

/// JS fetchBusinessJson envelope validation (pure half): Some(data) when the
/// {code, msg, data} envelope is a success; None otherwise. The JS returns
/// `data ?? payload`; here Ok(Value) mirrors that fallback.
pub fn validate_business_envelope(payload: &Value) -> Result<Value, String> {
    let ok_code = payload
        .get("code")
        .map(is_success_code)
        .unwrap_or(true)
        && payload.get("success").and_then(|s| s.as_bool()) != Some(false);
    if !ok_code {
        return Err(
            payload
                .get("msg")
                .and_then(|m| m.as_str())
                .unwrap_or("business error")
                .to_string(),
        );
    }
    Ok(payload
        .get("data")
        .cloned()
        .filter(|d| !d.is_null())
        .unwrap_or_else(|| payload.clone()))
}

/// Parsed JS requestDeviceCode response.
#[derive(Debug, Clone)]
pub struct DeviceCodeResponse {
    pub device_code: String,
    pub verification_uri: String,
    pub expires_in: i64,
    pub interval: i64,
}

/// JS requestDeviceCode response parsing (network part lives in the client).
pub fn parse_device_code_response(payload: &Value, now_ms: i64) -> Result<DeviceCodeResponse, String> {
    if !payload.get("code").map(is_success_code).unwrap_or(true) {
        return Err(
            payload
                .get("msg")
                .and_then(|m| m.as_str())
                .unwrap_or("ZCode OAuth init returned no data")
                .to_string(),
        );
    }
    let data = payload
        .get("data")
        .ok_or("ZCode OAuth init returned no data")?;
    let flow_id = data
        .get("flow_id")
        .and_then(|f| f.as_str())
        .ok_or("ZCode OAuth init response missing flow_id/authorize_url")?;
    let authorize_url = data
        .get("authorize_url")
        .and_then(|f| f.as_str())
        .ok_or("ZCode OAuth init response missing flow_id/authorize_url")?;
    Ok(DeviceCodeResponse {
        device_code: flow_id.to_string(),
        verification_uri: authorize_url.to_string(),
        expires_in: relative_seconds(data.get("expires_at").unwrap_or(&Value::Null), now_ms)
            .unwrap_or(300),
        interval: data
            .get("poll_interval_sec")
            .and_then(|p| p.as_i64())
            .unwrap_or(3),
    })
}

/// Outcome of the JS pollToken state machine.
#[derive(Debug, Clone, PartialEq)]
pub enum PollOutcome {
    /// status "pending" / unknown / HTTP error → authorization_pending
    AuthorizationPending { description: Option<String> },
    /// status "failed" / missing poll token / missing access token
    AccessDenied { description: String },
    /// status "ready" → resolved credential payload
    Ready {
        access_token: String,
        zcode_jwt_token: String,
        zai_business_token: String,
        zai_refresh_token: String,
        zcode_user: Value,
    },
}

/// JS pollToken decision logic, given the poll response body (or HTTP status)
/// and whether the poll token was present.
pub fn poll_token_decision(
    poll_token_present: bool,
    http_ok: bool,
    payload: &Value,
    plan_api_key: Option<(&str, &str)>, // (planApiKey, businessToken) when resolved
) -> PollOutcome {
    if !poll_token_present {
        return PollOutcome::AccessDenied {
            description: "Missing ZCode poll token — restart the login flow".into(),
        };
    }
    if !http_ok {
        return PollOutcome::AccessDenied {
            description: format!(
                "ZCode poll failed (HTTP {})",
                payload.get("status").and_then(|s| s.as_u64()).unwrap_or(0)
            ),
        };
    }
    if !payload.get("code").map(is_success_code).unwrap_or(true) {
        return PollOutcome::AccessDenied {
            description: payload
                .get("msg")
                .and_then(|m| m.as_str())
                .unwrap_or("ZCode poll failed")
                .to_string(),
        };
    }
    let data = payload.get("data").cloned().unwrap_or(Value::Null);
    let status = data.get("status").and_then(|s| s.as_str()).unwrap_or("");
    match status {
        "pending" => PollOutcome::AuthorizationPending { description: None },
        "failed" => PollOutcome::AccessDenied {
            description: "ZCode authorization failed or was cancelled".into(),
        },
        "ready" => {
            // ready payload nests the ZAI OAuth tokens under data[providerId];
            // fall back to top-level fields for resilience against payload drift.
            let provider_data = data
                .get(GLM_PROVIDER_ID)
                .or_else(|| data.get("providerId").and_then(|p| data.get(p.as_str()?)))
                .cloned()
                .unwrap_or(Value::Null);
            let get_str = |v: &Value, k1: &str, k2: &str| -> Option<String> {
                v.get(k1)
                    .and_then(|x| x.as_str())
                    .or_else(|| v.get(k2).and_then(|x| x.as_str()))
                    .map(String::from)
            };
            let zai_access = get_str(&provider_data, "access_token", "accessToken")
                .or_else(|| get_str(&data, "accessToken", "access_token"));
            let Some(_zai_access) = zai_access else {
                return PollOutcome::AccessDenied {
                    description: "ZCode poll response missing access token".into(),
                };
            };
            match plan_api_key {
                Some((key, business)) => PollOutcome::Ready {
                    access_token: key.to_string(),
                    zcode_jwt_token: data
                        .get("token")
                        .and_then(|t| t.as_str())
                        .unwrap_or("")
                        .to_string(),
                    zai_business_token: business.to_string(),
                    zai_refresh_token: get_str(&provider_data, "refresh_token", "refreshToken")
                        .or_else(|| get_str(&data, "refresh_token", "refreshToken"))
                        .unwrap_or_default(),
                    zcode_user: data.get("user").cloned().unwrap_or(json!({})),
                },
                None => PollOutcome::AccessDenied {
                    description: "Gagal membuat Z.ai Coding Plan Key".into(),
                },
            }
        }
        other => PollOutcome::AuthorizationPending {
            description: Some(format!("Unknown status: {other}")),
        },
    }
}

/// JS mapTokens → credential fields + providerSpecificData.
pub fn map_tokens(access_token: &str, zcode_user: &Value, psd: &Value) -> Value {
    let display = zcode_user
        .get("name")
        .and_then(|n| n.as_str())
        .or_else(|| zcode_user.get("email").and_then(|e| e.as_str()));
    let mut psd_obj = serde_json::Map::new();
    psd_obj.insert("authMethod".into(), json!("cli_poll"));
    if let Some(u) = zcode_user.get("name").and_then(|n| n.as_str()) {
        psd_obj.insert("username".into(), json!(u));
    }
    if let Some(id) = zcode_user.get("user_id").and_then(|i| i.as_str()) {
        psd_obj.insert("userId".into(), json!(id));
    }
    for (src, dst) in [
        ("zcodeJwtToken", "zcodeJwtToken"),
        ("zaiBusinessToken", "zaiBusinessToken"),
        ("zaiRefreshToken", "zaiRefreshToken"),
    ] {
        if let Some(v) = psd.get(src).filter(|v| !v.as_str().unwrap_or("").is_empty()) {
            psd_obj.insert(dst.into(), v.clone());
        }
    }
    json!({
        "accessToken": access_token,
        "refreshToken": Value::Null,
        "email": zcode_user.get("email").and_then(|e| e.as_str()),
        "displayName": display,
        "providerSpecificData": Value::Object(psd_obj),
    })
}

/// Zai GLM executor. The request path delegates to the ZCode executor shape
/// (registry maps glm → ZCodeExecutor); buildUrl/headers mirror the GLM
/// transport block from providers/registry/glm.js.
pub struct GlmExecutor {
    config: ProviderConfig,
}

impl Default for GlmExecutor {
    fn default() -> Self {
        Self::new()
    }
}

impl GlmExecutor {
    pub fn new() -> Self {
        let mut headers = std::collections::HashMap::new();
        headers.insert("anthropic-version".into(), GLM_ANTHROPIC_VERSION.into());
        headers.insert("User-Agent".into(), GLM_USER_AGENT.into());
        Self {
            config: ProviderConfig {
                base_url: Some(GLM_TRANSPORT_BASE_URL.into()),
                format: Some("claude".into()),
                url_suffix: Some("?beta=true".into()),
                headers,
                ..Default::default()
            },
        }
    }
}

#[async_trait]
impl Executor for GlmExecutor {
    fn provider(&self) -> &str {
        "glm"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    /// Registry transport: baseUrl + "?beta=true". ZCode.js buildUrl appends
    /// /v1/messages to a plan base; the GLM registry base already carries it.
    fn build_url(&self, _model: &str, _stream: bool, _url_index: usize, _creds: &Credentials) -> String {
        let base = self.config.base_url.as_deref().unwrap_or(GLM_TRANSPORT_BASE_URL);
        let suffix = self.config.url_suffix.as_deref().unwrap_or("");
        format!("{base}{suffix}")
    }

    /// GLM uses x-api-key (combined raw) per registry auth block.
    fn build_headers(&self, creds: &Credentials, stream: bool) -> Vec<(String, String)> {
        let mut headers: Vec<(String, String)> =
            vec![("Content-Type".into(), "application/json".into())];
        for (k, v) in &self.config.headers {
            headers.push((k.clone(), v.clone()));
        }
        let token = creds
            .api_key
            .as_deref()
            .or(creds.access_token.as_deref());
        if let Some(t) = token {
            headers.push(("x-api-key".into(), t.to_string()));
            headers.push(("Authorization".into(), format!("Bearer {t}")));
        }
        if stream {
            headers.push(("Accept".into(), "text/event-stream".into()));
        }
        headers
    }
}

/// Network client for the OAuth chain (JS resolveCodingPlanApiKey chain).
pub struct GlmOAuthClient {
    pub client: reqwest::Client,
}

impl Default for GlmOAuthClient {
    fn default() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(10))
                .build()
                .unwrap_or_default(),
        }
    }
}

async fn business_json(
    client: &reqwest::Client,
    url: &str,
    method: reqwest::Method,
    auth: Option<&str>,
    body: Option<Value>,
) -> Result<Value, String> {
    let mut req = client.request(method, url);
    if let Some(a) = auth {
        req = req.header("Authorization", format!("Bearer {a}"));
    }
    req = req.header("Content-Type", "application/json");
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| format!("Z.ai network error: {e}"))?;
    let status = resp.status();
    let text = resp.text().await.map_err(|e| format!("Z.ai network error: {e}"))?;
    if !status.is_success() {
        return Err(format!(
            "Z.ai request failed (HTTP {}): {}",
            status.as_u16(),
            &text[..text.len().min(200)]
        ));
    }
    let payload: Value =
        serde_json::from_str(&text).map_err(|_| "Z.ai response is not valid JSON".to_string())?;
    validate_business_envelope(&payload)
}

impl GlmOAuthClient {
    /// JS exchangeBusinessToken: POST businessLoginUrl {token} → access_token.
    pub async fn exchange_business_token(&self, zai_access_token: &str) -> Result<String, String> {
        let payload = business_json(
            &self.client,
            GLM_BUSINESS_LOGIN_URL,
            reqwest::Method::POST,
            None,
            Some(json!({ "token": zai_access_token })),
        )
        .await?;
        let token = payload
            .get("access_token")
            .and_then(|t| t.as_str())
            .or_else(|| payload.get("accessToken").and_then(|t| t.as_str()))
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .ok_or("Z.ai business login response is missing access_token")?;
        Ok(token.to_string())
    }

    /// JS resolveCodingPlanApiKey: getCustomerInfo → api_keys list/create →
    /// copy → "apiKey.secretKey".
    pub async fn resolve_coding_plan_api_key(
        &self,
        zai_access_token: &str,
    ) -> Result<(String, String), String> {
        let business_token = self.exchange_business_token(zai_access_token).await?;
        let info = business_json(
            &self.client,
            &format!("{GLM_API_BASE_URL}/api/biz/customer/getCustomerInfo"),
            reqwest::Method::GET,
            Some(&business_token),
            None,
        )
        .await?;
        let (org_id, project_id) = pick_org_and_project(&info)
            .ok_or("Unable to resolve Z.ai organization and project for the coding plan")?;
        let list_url = format!(
            "{GLM_API_BASE_URL}/api/biz/v1/organization/{org_id}/projects/{project_id}/api_keys"
        );
        let keys = business_json(&self.client, &list_url, reqwest::Method::GET, Some(&business_token), None)
            .await?;
        let mut key_entry = keys
            .as_array()
            .and_then(|arr| {
                arr.iter()
                    .find(|item| item.get("name").and_then(|n| n.as_str()) == Some(GLM_PLAN_API_KEY_NAME))
                    .cloned()
            });
        if key_entry.is_none() {
            key_entry = Some(
                business_json(
                    &self.client,
                    &list_url,
                    reqwest::Method::POST,
                    Some(&business_token),
                    Some(json!({ "name": GLM_PLAN_API_KEY_NAME })),
                )
                .await?,
            );
        }
        let api_key = key_entry
            .as_ref()
            .and_then(|k| k.get("apiKey"))
            .and_then(|a| a.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Z.ai api_keys response is missing apiKey")?;
        let secret = business_json(
            &self.client,
            &format!("{list_url}/copy/{api_key}"),
            reqwest::Method::GET,
            Some(&business_token),
            None,
        )
        .await?;
        let secret_key = secret
            .get("secretKey")
            .and_then(|s| s.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("Z.ai api key copy response is missing secretKey")?;
        Ok((format!("{api_key}.{secret_key}"), business_token))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_success_code_matches_js_matrix() {
        assert!(is_success_code(&Value::Null));
        assert!(is_success_code(&json!(0)));
        assert!(is_success_code(&json!(200)));
        assert!(is_success_code(&json!("0")));
        assert!(is_success_code(&json!("200")));
        assert!(!is_success_code(&json!(1005)));
        assert!(!is_success_code(&json!("500")));
        assert!(!is_success_code(&json!(1)));
    }

    #[test]
    fn relative_seconds_seconds_vs_millis() {
        let now = 1_700_000_000_000i64; // ms
        assert_eq!(relative_seconds(&json!(1_700_000_300), now), Some(300));
        assert_eq!(relative_seconds(&json!(1_700_000_300_000i64), now), Some(300));
        assert_eq!(relative_seconds(&json!(1_699_999_000), now), None);
        assert_eq!(relative_seconds(&json!(0), now), None);
        assert_eq!(relative_seconds(&Value::Null, now), None);
        assert_eq!(relative_seconds(&json!("abc"), now), None);
    }

    #[test]
    fn pick_org_and_project_prefers_defaults_and_skips_team() {
        let info = json!({
            "organizations": [
                { "organizationId": "orgB", "organizationName": "Work Org",
                  "projects": [{ "projectId": "pB", "projectType": "2" }] },
                { "organizationId": "orgA", "organizationName": "默认机构",
                  "projects": [{ "projectId": "p1", "projectName": "Scratch" },
                               { "projectId": "p2", "projectName": "默认项目" }] }
            ]
        });
        assert_eq!(
            pick_org_and_project(&info),
            Some(("orgA".into(), "p2".into()))
        );
        // team-only projects → None
        let team_only = json!({
            "organizations": [
                { "organizationId": "orgB",
                  "projects": [{ "projectId": "pB", "projectType": "2" }] }
            ]
        });
        assert_eq!(pick_org_and_project(&team_only), None);
        assert_eq!(pick_org_and_project(&json!({})), None);
    }

    #[test]
    fn poll_token_decision_full_state_machine() {
        let ready = json!({
            "code": 0,
            "data": {
                "status": "ready",
                "token": "jwt-tok",
                "user": { "name": "alice", "email": "a@b.c" },
                "zai": { "access_token": "zai-tok", "refresh_token": "r-tok" }
            }
        });
        let out = poll_token_decision(true, true, &ready, Some(("plan.key", "biz-tok")));
        match out {
            PollOutcome::Ready { access_token, zcode_jwt_token, zai_refresh_token, zcode_user, .. } => {
                assert_eq!(access_token, "plan.key");
                assert_eq!(zcode_jwt_token, "jwt-tok");
                assert_eq!(zai_refresh_token, "r-tok");
                assert_eq!(zcode_user.get("name").and_then(|n| n.as_str()), Some("alice"));
            }
            other => panic!("expected ready, got {other:?}"),
        }
        // missing poll token
        assert!(matches!(
            poll_token_decision(false, true, &ready, None),
            PollOutcome::AccessDenied { .. }
        ));
        // pending
        let pending = json!({ "code": 0, "data": { "status": "pending" } });
        assert!(matches!(
            poll_token_decision(true, true, &pending, None),
            PollOutcome::AuthorizationPending { .. }
        ));
        // failed
        let failed = json!({ "code": 0, "data": { "status": "failed" } });
        assert!(matches!(
            poll_token_decision(true, true, &failed, None),
            PollOutcome::AccessDenied { .. }
        ));
        // HTTP error
        assert!(matches!(
            poll_token_decision(true, false, &json!({ "status": 403 }), None),
            PollOutcome::AccessDenied { .. }
        ));
        // business code error
        let biz_err = json!({ "code": 1005, "msg": "quota" });
        assert!(matches!(
            poll_token_decision(true, true, &biz_err, None),
            PollOutcome::AccessDenied { .. }
        ));
        // ready but no resolved plan key
        assert!(matches!(
            poll_token_decision(true, true, &ready, None),
            PollOutcome::AccessDenied { .. }
        ));
    }

    #[test]
    fn parse_device_code_response_and_errors() {
        let ok = json!({
            "code": 0,
            "data": {
                "flow_id": "flow-1",
                "authorize_url": "https://z.ai/auth",
                "expires_at": 1_700_000_300,
                "poll_interval_sec": 5
            }
        });
        let now = 1_700_000_000_000i64;
        let parsed = parse_device_code_response(&ok, now).unwrap();
        assert_eq!(parsed.device_code, "flow-1");
        assert_eq!(parsed.verification_uri, "https://z.ai/auth");
        assert_eq!(parsed.expires_in, 300);
        assert_eq!(parsed.interval, 5);
        // missing flow_id
        let bad = json!({ "code": 0, "data": { "authorize_url": "x" } });
        assert!(parse_device_code_response(&bad, now).is_err());
        // business error
        let err = json!({ "code": 500, "msg": "boom" });
        assert_eq!(
            parse_device_code_response(&err, now).unwrap_err(),
            "boom"
        );
    }

    #[test]
    fn map_tokens_shapes_provider_specific_data() {
        let out = map_tokens(
            "plan.key",
            &json!({ "name": "alice", "email": "a@b.c", "user_id": "u1" }),
            &json!({ "zcodeJwtToken": "jwt", "zaiBusinessToken": "biz", "zaiRefreshToken": "" }),
        );
        assert_eq!(out.get("accessToken").and_then(|v| v.as_str()), Some("plan.key"));
        assert_eq!(out.get("displayName").and_then(|v| v.as_str()), Some("alice"));
        assert!(out.get("refreshToken").unwrap().is_null());
        let psd = out.get("providerSpecificData").unwrap();
        assert_eq!(psd.get("authMethod").and_then(|v| v.as_str()), Some("cli_poll"));
        assert_eq!(psd.get("zcodeJwtToken").and_then(|v| v.as_str()), Some("jwt"));
        assert_eq!(psd.get("zaiBusinessToken").and_then(|v| v.as_str()), Some("biz"));
        assert!(psd.get("zaiRefreshToken").is_none()); // empty → omitted
    }

    #[test]
    fn glm_executor_url_and_headers() {
        let ex = GlmExecutor::new();
        let creds = Credentials { api_key: Some("k".into()), ..Default::default() };
        assert_eq!(
            ex.build_url("glm-5.3", true, 0, &creds),
            format!("{GLM_TRANSPORT_BASE_URL}?beta=true")
        );
        let headers = ex.build_headers(&creds, true);
        assert!(headers.contains(&("x-api-key".into(), "k".into())));
        assert!(headers.contains(&("Authorization".into(), "Bearer k".into())));
        assert!(headers.contains(&("anthropic-version".into(), "2023-06-01".into())));
        assert!(headers.contains(&("Accept".into(), "text/event-stream".into())));
    }

    #[test]
    fn business_envelope_validation() {
        let ok = json!({ "code": 0, "msg": "", "data": { "token": "t" } });
        assert_eq!(validate_business_envelope(&ok).unwrap(), json!({ "token": "t" }));
        let ok_no_data = json!({ "code": 200 });
        assert_eq!(validate_business_envelope(&ok_no_data).unwrap(), json!({ "code": 200 }));
        let err = json!({ "code": 1005, "msg": "exceed quota limit" });
        assert_eq!(validate_business_envelope(&err).unwrap_err(), "exceed quota limit");
        let fail_flag = json!({ "code": 0, "success": false });
        assert!(validate_business_envelope(&fail_flag).is_err());
    }
}
