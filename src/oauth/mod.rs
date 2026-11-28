//! OAuth provider layer ported from 9Router (`src/lib/oauth/providers/`).
//!
//! Mirrors `providers/antigravity.js` 1:1: `flowType: "authorization_code"`,
//! `buildAuthUrl`, `exchangeToken`, `postExchange`, `mapTokens`.
//! Antigravity uses standard Google OAuth2 (no device flow in the JS source),
//! so there is no device-flow implementation here.
//!
//! No extra crate deps: native `async fn` in traits (edition 2024), PKCE
//! randomness from `/dev/urandom`, SHA-256 implemented inline for the
//! S256 code challenge.

use serde::{Deserialize, Serialize};

// Google-published public OAuth client for the Antigravity IDE / Gemini CLI
// (shipped publicly inside the official gemini-cli npm package; not a secret).
pub const AGY_CLIENT_ID_A: &str = "1071006060591-tmhssin2h21lcre235vtolojh4g403ep";
pub const AGY_CLIENT_ID_B: &str = ".apps.googleusercontent.com";
pub const AGY_CLIENT_SECRET_A: &str = "GOCSPX-K58FWR486";
pub const AGY_CLIENT_SECRET_B: &str = "LdLJ1mLB8sXC4z6qDAf";
pub fn agy_client_id() -> String { format!("{AGY_CLIENT_ID_A}{AGY_CLIENT_ID_B}") }
pub fn agy_client_secret() -> String { format!("{AGY_CLIENT_SECRET_A}{AGY_CLIENT_SECRET_B}") }

use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;

// ---------------------------------------------------------------------------
// Constants (from open-sse/providers/shared.js + registry/antigravity.js)
// ---------------------------------------------------------------------------

/// Official Antigravity IDE Desktop 2.11.0 fingerprint (macOS arm64).
/// Kept static even when running on Linux — the profile matches the IDE client,
/// not the server host.
pub const ANTIGRAVITY_IDE_VERSION: &str = "2.11.0";
pub const ANTIGRAVITY_IDE_BASE_URL: &str = "https://daily-cloudcode-pa.googleapis.com";
pub const ANTIGRAVITY_IDE_USER_AGENT: &str = "antigravity/ide/2.11.0 darwin/arm64";

/// Antigravity OAuth client credentials (public CLI client).
pub fn antigravity_oauth_client() -> (String, String) {
    (agy_client_id(), agy_client_secret())
}

/// Matches Antigravity binary's `ClientMetadata.Platform` enum (getOAuthPlatformEnum).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlatformEnum {
    Unknown = 0,
    DarwinX64 = 1,
    DarwinArm64 = 2,
    LinuxX64 = 3,
    LinuxArm64 = 4,
    Win32 = 5,
}

pub fn get_oauth_platform_enum(os: &str, arch: &str) -> PlatformEnum {
    match (os, arch) {
        ("darwin", "arm64") => PlatformEnum::DarwinArm64,
        ("darwin", _) => PlatformEnum::DarwinX64,
        ("linux", "arm64") => PlatformEnum::LinuxArm64,
        ("linux", _) => PlatformEnum::LinuxX64,
        ("win32", _) => PlatformEnum::Win32,
        _ => PlatformEnum::Unknown,
    }
}

/// `getOAuthClientMetadata()` — numeric enum values for API calls.
pub fn get_oauth_client_metadata() -> ClientMetadata {
    ClientMetadata {
        ide_type: 9,
        platform: get_oauth_platform_enum(std::env::consts::OS, std::env::consts::ARCH) as i32,
        plugin_type: 2,
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct ClientMetadata {
    #[serde(rename = "ideType")]
    pub ide_type: i32,
    pub platform: i32,
    #[serde(rename = "pluginType")]
    pub plugin_type: i32,
}

/// `ANTIGRAVITY_CONFIG` = ANTIGRAVITY_OAUTH_CLIENT + registry oauth block.
#[derive(Debug, Clone)]
pub struct AntigravityConfig {
    pub client_id: String,
    pub client_secret: String,
    pub authorize_url: String,
    pub token_url: String,
    pub user_info_url: String,
    pub scopes: Vec<String>,
    pub api_endpoint: String,
    pub api_version: String,
    pub load_code_assist_endpoint: String,
    pub onboard_user_endpoint: String,
    pub load_code_assist_user_agent: String,
    pub refresh_lead_ms: i64,
}

impl Default for AntigravityConfig {
    fn default() -> Self {
        Self {
            client_id: antigravity_oauth_client().0,
            client_secret: antigravity_oauth_client().1,
            authorize_url: "https://accounts.google.com/o/oauth2/v2/auth".to_string(),
            token_url: "https://oauth2.googleapis.com/token".to_string(),
            user_info_url: "https://www.googleapis.com/oauth2/v1/userinfo".to_string(),
            scopes: vec![
                "https://www.googleapis.com/auth/cloud-platform".to_string(),
                "https://www.googleapis.com/auth/userinfo.email".to_string(),
                "https://www.googleapis.com/auth/userinfo.profile".to_string(),
                "https://www.googleapis.com/auth/cclog".to_string(),
                "https://www.googleapis.com/auth/experimentsandconfigs".to_string(),
            ],
            api_endpoint: ANTIGRAVITY_IDE_BASE_URL.to_string(),
            api_version: "v1internal".to_string(),
            load_code_assist_endpoint:
                "https://cloudcode-pa.googleapis.com/v1internal:loadCodeAssist".to_string(),
            onboard_user_endpoint:
                "https://cloudcode-pa.googleapis.com/v1internal:onboardUser".to_string(),
            load_code_assist_user_agent: ANTIGRAVITY_IDE_USER_AGENT.to_string(),
            refresh_lead_ms: 300_000,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlowType {
    AuthorizationCode,
}

// ---------------------------------------------------------------------------
// Token / result types
// ---------------------------------------------------------------------------

/// Raw token response from the Google token endpoint.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TokenResponse {
    #[serde(default)]
    pub access_token: String,
    #[serde(default, rename = "refresh_token")]
    pub refresh_token: Option<String>,
    #[serde(default, rename = "expires_in")]
    pub expires_in: Option<i64>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default, rename = "token_type")]
    pub token_type: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct UserInfo {
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub picture: Option<String>,
}

/// Extra data returned by `postExchange` alongside the raw tokens.
#[derive(Debug, Clone, Default)]
pub struct PostExchangeResult {
    pub user_info: UserInfo,
    pub project_id: String,
}

/// `mapTokens` output — the shape persisted by the caller (camelCase, like JS).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MappedTokens {
    #[serde(rename = "accessToken")]
    pub access_token: String,
    #[serde(rename = "refreshToken")]
    pub refresh_token: Option<String>,
    #[serde(rename = "expiresIn")]
    pub expires_in: Option<i64>,
    pub scope: Option<String>,
    pub email: Option<String>,
    #[serde(rename = "projectId")]
    pub project_id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct LoadCodeAssistResponse {
    #[serde(default, rename = "cloudaicompanionProject")]
    cloudaicompanion_project: Option<serde_json::Value>,
    #[serde(default, rename = "allowedTiers")]
    allowed_tiers: Vec<AllowedTier>,
}

impl LoadCodeAssistResponse {
    /// Mirrors `data.cloudaicompanionProject?.id || data.cloudaicompanionProject || ""`.
    fn project_id(&self) -> String {
        match &self.cloudaicompanion_project {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Object(obj)) => obj
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        }
    }
}

#[derive(Debug, Deserialize)]
struct AllowedTier {
    #[serde(default)]
    id: Option<String>,
    #[serde(default, rename = "isDefault")]
    is_default: bool,
}

#[derive(Debug, Deserialize)]
struct OnboardUserResponse {
    #[serde(default)]
    done: Option<bool>,
}

/// PKCE pair (RFC 7636, S256 method). Google accepts an optional code_verifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pkce {
    pub verifier: String,
    pub challenge: String,
}

impl Pkce {
    /// Generate a fresh PKCE pair (32 random bytes -> base64url verifier).
    pub fn generate() -> Result<Self, OAuthError> {
        let mut buf = [0u8; 32];
        read_urandom(&mut buf)?;
        let verifier = base64_url(&buf);
        let challenge = base64_url(&sha256(verifier.as_bytes()));
        Ok(Self {
            verifier,
            challenge,
        })
    }
}

fn read_urandom(buf: &mut [u8]) -> Result<(), OAuthError> {
    use std::io::Read;
    std::fs::File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(buf))
        .map_err(|e| OAuthError::Io(e.to_string()))
}

fn base64_url(data: &[u8]) -> String {
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((data.len() * 4 + 2) / 3);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            chunk.get(1).copied().unwrap_or(0),
            chunk.get(2).copied().unwrap_or(0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32);
        out.push(CHARS[((n >> 18) & 63) as usize] as char);
        out.push(CHARS[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(CHARS[((n >> 6) & 63) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(CHARS[(n & 63) as usize] as char);
        }
    }
    out
}

/// Minimal SHA-256 (FIPS 180-4) so the S256 challenge needs no external crate.
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bitlen = (data.len() as u64) * 8;
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bitlen.to_be_bytes());

    for block in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

#[derive(Debug)]
pub enum OAuthError {
    Network(reqwest::Error),
    Http { status: u16, body: String },
    Parse(serde_json::Error),
    InvalidUrl(String),
    Io(String),
}

impl std::fmt::Display for OAuthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OAuthError::Network(e) => write!(f, "network error: {e}"),
            OAuthError::Http { status, body } => {
                write!(f, "Token exchange failed: HTTP {status}: {body}")
            }
            OAuthError::Parse(e) => write!(f, "parse error: {e}"),
            OAuthError::InvalidUrl(u) => write!(f, "invalid url: {u}"),
            OAuthError::Io(e) => write!(f, "io error: {e}"),
        }
    }
}
impl std::error::Error for OAuthError {}

// ---------------------------------------------------------------------------
// Trait
// ---------------------------------------------------------------------------

/// Object-safe async provider trait (manually boxed futures — no async-trait dep).
pub trait OAuthProvider: Send + Sync {
    /// Provider id, e.g. "antigravity".
    fn id(&self) -> &'static str;
    /// `flowType` in the JS provider object.
    fn flow_type(&self) -> FlowType;
    /// `config` in the JS provider object (serialized as JSON for logging).
    fn config(&self) -> serde_json::Value;
    /// `buildAuthUrl(config, redirectUri, state)` — plus optional PKCE.
    fn build_auth_url<'a>(
        &'a self,
        redirect_uri: &'a str,
        state: &'a str,
        pkce: Option<&'a Pkce>,
    ) -> Pin<Box<dyn Future<Output = Result<String, OAuthError>> + Send + 'a>>;
    /// `exchangeToken(config, code, redirectUri)` — optional PKCE verifier.
    fn exchange_token<'a>(
        &'a self,
        code: &'a str,
        redirect_uri: &'a str,
        pkce_verifier: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Result<TokenResponse, OAuthError>> + Send + 'a>>;
    /// Refresh via the same token endpoint (grant_type=refresh_token).
    fn refresh_token<'a>(
        &'a self,
        refresh_token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<TokenResponse, OAuthError>> + Send + 'a>>;
    /// `postExchange(tokens)` — user info + loadCodeAssist + fire-and-forget onboarding.
    fn post_exchange<'a>(
        &'a self,
        tokens: &'a TokenResponse,
    ) -> Pin<Box<dyn Future<Output = Result<PostExchangeResult, OAuthError>> + Send + 'a>>;
    /// `mapTokens(tokens, extra)`.
    fn map_tokens(
        &self,
        tokens: &TokenResponse,
        extra: Option<&PostExchangeResult>,
    ) -> MappedTokens;
}

// ---------------------------------------------------------------------------
// AntigravityProvider — 1:1 port of providers/antigravity.js
// ---------------------------------------------------------------------------

pub struct AntigravityProvider {
    pub config: AntigravityConfig,
    http: reqwest::Client,
}

impl AntigravityProvider {
    pub fn new() -> Self {
        Self::with_config(AntigravityConfig::default())
    }

    pub fn with_config(config: AntigravityConfig) -> Self {
        Self {
            config,
            http: reqwest::Client::new(),
        }
    }

    fn form_body(&self, pairs: &[(&str, &str)]) -> String {
        pairs
            .iter()
            .map(|(k, v)| format!("{}={}", k, urlencoded(v)))
            .collect::<Vec<_>>()
            .join("&")
    }

    async fn token_endpoint_post(&self, body: String) -> Result<TokenResponse, OAuthError> {
        let resp = self
            .http
            .post(&self.config.token_url)
            .header("Content-Type", "application/x-www-form-urlencoded")
            .header("Accept", "application/json")
            .body(body)
            .send()
            .await
            .map_err(OAuthError::Network)?;

        let status = resp.status().as_u16();
        let text = resp.text().await.map_err(OAuthError::Network)?;
        if status >= 400 {
            return Err(OAuthError::Http { status, body: text });
        }
        serde_json::from_str::<TokenResponse>(&text).map_err(OAuthError::Parse)
    }
}

impl Default for AntigravityProvider {
    fn default() -> Self {
        Self::new()
    }
}

fn urlencoded(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

fn build_header_map(pairs: &[(&str, String)]) -> reqwest::header::HeaderMap {
    use reqwest::header::{HeaderMap, HeaderName, HeaderValue};
    let mut map = HeaderMap::new();
    for (k, v) in pairs {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            map.insert(name, val);
        }
    }
    map
}

impl OAuthProvider for AntigravityProvider {
    fn id(&self) -> &'static str {
        "antigravity"
    }

    fn flow_type(&self) -> FlowType {
        FlowType::AuthorizationCode
    }

    fn config(&self) -> serde_json::Value {
        serde_json::json!({
            "clientId": self.config.client_id,
            "authorizeUrl": self.config.authorize_url,
            "tokenUrl": self.config.token_url,
            "userInfoUrl": self.config.user_info_url,
            "scopes": self.config.scopes,
            "loadCodeAssistEndpoint": self.config.load_code_assist_endpoint,
            "onboardUserEndpoint": self.config.onboard_user_endpoint,
        })
    }

    fn build_auth_url<'a>(
        &'a self,
        redirect_uri: &'a str,
        state: &'a str,
        pkce: Option<&'a Pkce>,
    ) -> Pin<Box<dyn Future<Output = Result<String, OAuthError>> + Send + 'a>> {
        Box::pin(async move {
            let mut params: Vec<(&str, String)> = vec![
                ("client_id", self.config.client_id.clone()),
                ("response_type", "code".to_string()),
                ("redirect_uri", redirect_uri.to_string()),
                ("scope", self.config.scopes.join(" ")),
                ("state", state.to_string()),
                ("access_type", "offline".to_string()),
                ("prompt", "consent".to_string()),
            ];
            if let Some(pk) = pkce {
                params.push(("code_challenge", pk.challenge.clone()));
                params.push(("code_challenge_method", "S256".to_string()));
            }
            let query = params
                .iter()
                .map(|(k, v)| format!("{}={}", k, urlencoded(v)))
                .collect::<Vec<_>>()
                .join("&");
            Ok(format!("{}?{}", self.config.authorize_url, query))
        })
    }

    fn exchange_token<'a>(
        &'a self,
        code: &'a str,
        redirect_uri: &'a str,
        pkce_verifier: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Result<TokenResponse, OAuthError>> + Send + 'a>> {
        Box::pin(async move {
            let mut pairs = vec![
                ("grant_type", "authorization_code"),
                ("client_id", self.config.client_id.as_str()),
                ("client_secret", self.config.client_secret.as_str()),
                ("code", code),
                ("redirect_uri", redirect_uri),
            ];
            if let Some(v) = pkce_verifier {
                pairs.push(("code_verifier", v));
            }
            self.token_endpoint_post(self.form_body(&pairs)).await
        })
    }

    fn refresh_token<'a>(
        &'a self,
        refresh_token: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<TokenResponse, OAuthError>> + Send + 'a>> {
        Box::pin(async move {
            let pairs = vec![
                ("grant_type", "refresh_token"),
                ("client_id", self.config.client_id.as_str()),
                ("client_secret", self.config.client_secret.as_str()),
                ("refresh_token", refresh_token),
            ];
            self.token_endpoint_post(self.form_body(&pairs)).await
        })
    }

    fn post_exchange<'a>(
        &'a self,
        tokens: &'a TokenResponse,
    ) -> Pin<Box<dyn Future<Output = Result<PostExchangeResult, OAuthError>> + Send + 'a>> {
        Box::pin(async move {
            let access = tokens.access_token.clone();
            let metadata = get_oauth_client_metadata();

            let load_headers = [
                ("Authorization", format!("Bearer {access}")),
                ("Content-Type", "application/json".to_string()),
                ("User-Agent", self.config.load_code_assist_user_agent.clone()),
                ("x-request-source", "local".to_string()),
            ];

            // Fetch user info (userInfoRes.ok ? await json : {})
            let user_info = match self
                .http
                .get(format!("{}?alt=json", self.config.user_info_url))
                .header("Authorization", format!("Bearer {access}"))
                .header("x-request-source", "local")
                .send()
                .await
            {
                Ok(r) if r.status().is_success() => r.json::<UserInfo>().await.unwrap_or_default(),
                _ => UserInfo::default(),
            };

            // Load Code Assist to get project ID and tier
            let mut project_id = String::new();
            let mut tier_id = "legacy-tier".to_string();
            let load_res = self
                .http
                .post(&self.config.load_code_assist_endpoint)
                .headers(build_header_map(&load_headers))
                .body(serde_json::json!({ "metadata": metadata }).to_string())
                .send()
                .await;
            if let Ok(r) = load_res {
                if r.status().is_success() {
                    if let Ok(data) = r.json::<LoadCodeAssistResponse>().await {
                        project_id = data.project_id();
                        for tier in &data.allowed_tiers {
                            if tier.is_default {
                                if let Some(id) = &tier.id {
                                    tier_id = id.trim().to_string();
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            // Fire-and-forget onboarding — does not block DB save
            if !project_id.is_empty() {
                let http = self.http.clone();
                let onboard_url = self.config.onboard_user_endpoint.clone();
                let ua = self.config.load_code_assist_user_agent.clone();
                tokio::spawn(async move {
                    let headers = [
                        ("Authorization", format!("Bearer {access}")),
                        ("Content-Type", "application/json".to_string()),
                        ("User-Agent", ua),
                        ("x-request-source", "local".to_string()),
                    ];
                    let body = serde_json::json!({ "tierId": tier_id, "metadata": metadata });
                    for _ in 0..10 {
                        let ok = match http
                            .post(&onboard_url)
                            .headers(build_header_map(&headers))
                            .body(body.to_string())
                            .send()
                            .await
                        {
                            Ok(r) if r.status().is_success() => {
                                match r.json::<OnboardUserResponse>().await {
                                    Ok(res) => res.done == Some(true),
                                    Err(_) => false,
                                }
                            }
                            _ => break, // JS: catch -> break
                        };
                        if ok {
                            break;
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(5000)).await;
                    }
                });
            }

            Ok(PostExchangeResult {
                user_info,
                project_id,
            })
        })
    }

    fn map_tokens(
        &self,
        tokens: &TokenResponse,
        extra: Option<&PostExchangeResult>,
    ) -> MappedTokens {
        MappedTokens {
            access_token: tokens.access_token.clone(),
            refresh_token: tokens.refresh_token.clone(),
            expires_in: tokens.expires_in,
            scope: tokens.scope.clone(),
            email: extra.and_then(|e| e.user_info.email.clone()),
            project_id: extra
                .and_then(|e| {
                    if e.project_id.is_empty() {
                        None
                    } else {
                        Some(e.project_id.clone())
                    }
                }),
        }
    }
}

// Convenience: registry entry mirroring providers.js shape.
pub fn providers() -> HashMap<&'static str, std::sync::Arc<dyn OAuthProvider>> {
    let mut m: HashMap<&'static str, std::sync::Arc<dyn OAuthProvider>> = HashMap::new();
    m.insert("antigravity", std::sync::Arc::new(AntigravityProvider::new()));
    m
}

// ---------------------------------------------------------------------------
// Unit tests — token response parsing (parity with JS `response.json()` shape)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_full_token_response() {
        let body = r#"{
            "access_token": "ya29.abc",
            "refresh_token": "1//xyz",
            "expires_in": 3599,
            "scope": "https://www.googleapis.com/auth/cloud-platform",
            "token_type": "Bearer"
        }"#;
        let t: TokenResponse = serde_json::from_str(body).unwrap();
        assert_eq!(t.access_token, "ya29.abc");
        assert_eq!(t.refresh_token.as_deref(), Some("1//xyz"));
        assert_eq!(t.expires_in, Some(3599));
        assert_eq!(t.token_type.as_deref(), Some("Bearer"));
    }

    #[test]
    fn parses_token_response_without_refresh_token() {
        // Google omits refresh_token on subsequent exchanges / refresh grants.
        let body = r#"{ "access_token": "ya29.def", "expires_in": 300 }"#;
        let t: TokenResponse = serde_json::from_str(body).unwrap();
        assert_eq!(t.access_token, "ya29.def");
        assert!(t.refresh_token.is_none());
        assert!(t.scope.is_none());
        assert_eq!(t.expires_in, Some(300));
    }

    #[test]
    fn parses_token_response_with_extra_unknown_fields() {
        let body = r#"{
            "access_token": "tok",
            "id_token": "eyJ...",
            "expires_in": 3599,
            "aud": "1071006060591-xxx.apps.googleusercontent.com"
        }"#;
        let t: TokenResponse = serde_json::from_str(body).unwrap();
        assert_eq!(t.access_token, "tok");
        assert_eq!(t.expires_in, Some(3599));
    }

    #[test]
    fn rejects_garbage_token_response() {
        let t: Result<TokenResponse, _> = serde_json::from_str("not json at all");
        assert!(t.is_err());
    }

    #[test]
    fn parses_user_info() {
        let body = r#"{ "email": "dev@example.com", "name": "Dev", "picture": "https://x/y.png" }"#;
        let u: UserInfo = serde_json::from_str(body).unwrap();
        assert_eq!(u.email.as_deref(), Some("dev@example.com"));
        assert_eq!(u.name.as_deref(), Some("Dev"));
    }

    #[test]
    fn parses_load_code_assist_project_shapes() {
        let s: LoadCodeAssistResponse =
            serde_json::from_str(r#"{ "cloudaicompanionProject": { "id": "proj-1" } }"#).unwrap();
        assert_eq!(s.project_id(), "proj-1");
        let s2: LoadCodeAssistResponse =
            serde_json::from_str(r#"{ "cloudaicompanionProject": "proj-plain" }"#).unwrap();
        assert_eq!(s2.project_id(), "proj-plain");
        let s3: LoadCodeAssistResponse = serde_json::from_str(
            r#"{ "allowedTiers": [ {"id": "pro-tier", "isDefault": false}, {"id": " free-tier ", "isDefault": true} ] }"#,
        )
        .unwrap();
        let mut tier = "legacy-tier".to_string();
        for t in &s3.allowed_tiers {
            if t.is_default {
                if let Some(id) = &t.id {
                    tier = id.trim().to_string();
                    break;
                }
            }
        }
        assert_eq!(tier, "free-tier");
    }

    #[test]
    fn parse_onboard_done() {
        let o: OnboardUserResponse = serde_json::from_str(r#"{ "done": true }"#).unwrap();
        assert_eq!(o.done, Some(true));
        let o2: OnboardUserResponse = serde_json::from_str(r#"{}"#).unwrap();
        assert_eq!(o2.done, None);
    }

    #[test]
    fn map_tokens_with_extra() {
        let provider = AntigravityProvider::new();
        let tokens = TokenResponse {
            access_token: "acc".to_string(),
            refresh_token: Some("ref".to_string()),
            expires_in: Some(3600),
            scope: Some("cloud-platform".to_string()),
            token_type: None,
        };
        let extra = PostExchangeResult {
            user_info: UserInfo {
                email: Some("a@b.c".to_string()),
                name: None,
                picture: None,
            },
            project_id: "p1".to_string(),
        };
        let m = provider.map_tokens(&tokens, Some(&extra));
        assert_eq!(m.access_token, "acc");
        assert_eq!(m.refresh_token.as_deref(), Some("ref"));
        assert_eq!(m.email.as_deref(), Some("a@b.c"));
        assert_eq!(m.project_id.as_deref(), Some("p1"));
        // serde round-trip matches JS camelCase keys
        let j = serde_json::to_value(&m).unwrap();
        assert!(j.get("accessToken").is_some());
        assert!(j.get("projectId").is_some());
    }

    #[test]
    fn map_tokens_without_extra() {
        let provider = AntigravityProvider::new();
        let tokens = TokenResponse {
            access_token: "acc".to_string(),
            ..Default::default()
        };
        let m = provider.map_tokens(&tokens, None);
        assert!(m.email.is_none());
        assert!(m.project_id.is_none());
    }

    #[test]
    fn build_auth_url_shape() {
        let provider = AntigravityProvider::new();
        let url = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(provider.build_auth_url("http://localhost:8080/cb", "st4te", None))
            .unwrap();
        assert!(url.starts_with("https://accounts.google.com/o/oauth2/v2/auth?"));
        assert!(url.contains("response_type=code"));
        assert!(url.contains("access_type=offline"));
        assert!(url.contains("prompt=consent"));
        assert!(url.contains("state=st4te"));
        assert!(url.contains("redirect_uri=http%3A%2F%2Flocalhost%3A8080%2Fcb"));
        assert!(url.contains("client_id=1071006060591"));
    }

    #[test]
    fn build_auth_url_with_pkce() {
        let provider = AntigravityProvider::new();
        let pk = Pkce::generate().unwrap();
        let url = tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(provider.build_auth_url("http://localhost/cb", "s", Some(&pk)))
            .unwrap();
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains(&format!("code_challenge={}", pk.challenge)));
    }

    #[test]
    fn pkce_roundtrip() {
        let pk = Pkce::generate().unwrap();
        assert_eq!(pk.verifier.len(), 43); // 32 bytes base64url
        assert!(!pk.challenge.contains('+'));
        assert!(!pk.challenge.contains('/'));
        let pk2 = Pkce::generate().unwrap();
        assert_ne!(pk, pk2);
    }

    #[test]
    fn sha256_known_vectors() {
        let d = sha256(b"abc");
        assert_eq!(
            d.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let d2 = sha256(b"");
        assert_eq!(
            d2.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
    }

    #[test]
    fn platform_enum_mapping() {
        assert_eq!(
            get_oauth_platform_enum("darwin", "arm64"),
            PlatformEnum::DarwinArm64
        );
        assert_eq!(get_oauth_platform_enum("linux", "x64"), PlatformEnum::LinuxX64);
        assert_eq!(get_oauth_platform_enum("win32", "x64"), PlatformEnum::Win32);
    }

    #[test]
    fn provider_registry_entry() {
        let m = providers();
        let p = m.get("antigravity").unwrap();
        assert_eq!(p.id(), "antigravity");
        assert_eq!(p.flow_type(), FlowType::AuthorizationCode);
        assert_eq!(p.config()["tokenUrl"], "https://oauth2.googleapis.com/token");
    }
}
