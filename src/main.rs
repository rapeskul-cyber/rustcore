// language: Rust, file: main.rs — 9router rustcore: fast-path proxy
// /v1/chat/completions: auth (api key + allowedModels), SSE pass-through to Node executor
// Phase B hybrid: rust handles auth/ratelimit/streaming; upstream executor stays Node.
use axum::{
    Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use once_cell::sync::Lazy;
use rusqlite::Connection;
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    net::SocketAddr,
    sync::{Arc, Mutex},
    time::Instant,
};
use tracing_subscriber::EnvFilter;

mod executors;
mod models;
mod oauth;
mod usage;
#[allow(unused_imports)]
use executors::{AntigravityExecutor, DefaultExecutor, Executor};
use executors::base::{Credentials, ExecutorError};

// ---- native executor dispatch -------------------------------------------
// Providers served directly by rust executors (port of open-sse executor JS).
// Model strings "provider/model" route natively; everything else falls through
// to the Node upstream (translator + format conversion live there).
//
// Status: dispatch + auth (providerConnections) + proxy-pool routing + 401
// refresh (zcode JWT) wired. Upstream format is passed through raw
// (Anthropic SSE for glm/zcode), no openai<->claude translation here yet.
// Known data issue (not code): glm/zcode connections' JWTs are expired and
// api.z.ai refresh endpoint is unreachable from this host (GFW reset /
// NXDOMAIN + proxy-pool ACL denies api.z.ai), so upstream 401s fall back to
// Node — same behavior as Node's own raw upstream calls.
fn provider_from_model(model: &str) -> Option<&'static str> {
    let (prov, _rest) = model.split_once('/')?;
    Some(match prov {
        "glm" | "glm-cn" => "glm",
        "zcode" | "zc" => "zcode",
        "deepseek-web" | "dsw" | "deepseek-cookie" => "deepseek-web",
        "gemini-web" | "gweb" | "gemini-cookie" => "gemini-web",
        "gemini-cli" => "gemini-cli",
        "kimi-web" | "kweb" | "kimi-cookie" => "kimi-web",
        "kiro" => "kiro",
        "antigravity" | "agy" => "antigravity",
        _ => return None,
    })
}

/// Load active credentials for a provider from the 9Router sqlite DB
/// (providerConnections.data JSON), mirroring Node getProviderCredentials'
/// connection pick (first active, skipping modelLock'd entries).
fn load_provider_credentials(provider: &str, model: &str) -> Option<Credentials> {
    let conn = db().ok()?;
    let mut stmt = conn
        .prepare(
            "SELECT data FROM providerConnections WHERE provider = ?1 AND isActive = 1 ORDER BY priority DESC, id",
        )
        .ok()?;
    let now = chrono::Utc::now().to_rfc3339();
    let mut rows = stmt.query([provider]).ok()?;
    while let Ok(Some(row)) = rows.next() {
        let data: String = row.get(0).ok()?;
        let Ok(v) = serde_json::from_str::<Value>(&data) else { continue };
        // breaker parity with Node markAccountUnavailable: skip conns in active
        // backoff (error code 429/quota) — prefer healthy ones first
        if v.get("errorCode").and_then(|e| e.as_i64()).unwrap_or(0) != 0 {
            continue;
        }
        if v.get("backoffLevel").and_then(|b| b.as_i64()).unwrap_or(0) > 0 {
            continue;
        }
        // skip model-locked connections (modelLock_<model> in the future)
        let lock_key = format!("modelLock_{}", model);
        if let Some(lock) = v.get(&lock_key).and_then(|l| l.as_str()) {
            if lock > now.as_str() {
                continue;
            }
        }
        let psd = v
            .get("providerSpecificData")
            .cloned()
            .unwrap_or(Value::Null);
        let psd_map: std::collections::HashMap<String, Value> = psd
            .as_object()
            .map(|m| m.iter().map(|(k, val)| (k.clone(), val.clone())).collect())
            .unwrap_or_default();
        return Some(Credentials {
            access_token: v
                .get("accessToken")
                .and_then(|a| a.as_str())
                .map(|s| s.to_string()),
            api_key: v
                .get("apiKey")
                .and_then(|a| a.as_str())
                .map(|s| s.to_string()),
            refresh_token: v
                .get("refreshToken")
                .and_then(|a| a.as_str())
                .map(|s| s.to_string()),
            cookie: v.get("cookie").and_then(|a| a.as_str()).map(|s| s.to_string()),
            project_id: v
                .get("projectId")
                .and_then(|a| a.as_str())
                .map(|s| s.to_string()),
            provider_specific_data: psd_map,
            ..Default::default()
        });
    }
    None
}

/// Resolve the HTTP proxy for a connection (Node parity): connection's
/// providerSpecificData.proxyPoolId -> proxyPools.data.proxyUrl (active only).
fn load_proxy_url(psd: &serde_json::Value) -> Option<String> {
    let pool_id = psd.get("proxyPoolId").and_then(|p| p.as_str())?;
    let conn = db().ok()?;
    let data: String = conn
        .query_row(
            "SELECT data FROM proxyPools WHERE id = ?1 AND isActive = 1",
            [pool_id],
            |r| r.get(0),
        )
        .ok()?;
    let v: Value = serde_json::from_str(&data).ok()?;
    v.get("proxyUrl")
        .and_then(|u| u.as_str())
        .filter(|u| !u.is_empty())
        .map(|s| s.to_string())
}

/// Persist a refreshed token (e.g. zcode JWT) back into the connection's
/// providerSpecificData so Node keeps working with the same credential.
fn persist_refreshed_token(provider: &str, creds: &Credentials, jwt: &str) {
    let Ok(conn) = db() else { return };
    // find the connection row matching the access token
    let mut stmt = match conn.prepare(
        "SELECT id, data FROM providerConnections WHERE provider = ?1 AND isActive = 1",
    ) {
        Ok(s) => s,
        Err(_) => return,
    };
    let mut rows = match stmt.query([provider]) {
        Ok(r) => r,
        Err(_) => return,
    };
    while let Ok(Some(row)) = rows.next() {
        let id: String = match row.get(0) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let data: String = match row.get(1) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let Ok(mut v) = serde_json::from_str::<Value>(&data) else { continue };
        let row_token = v.get("accessToken").and_then(|t| t.as_str()).unwrap_or("");
        if row_token != creds.access_token.as_deref().unwrap_or("") {
            continue;
        }
        if let Some(psd) = v.get_mut("providerSpecificData").and_then(|p| p.as_object_mut()) {
            psd.insert("zcodeJwtToken".into(), json!(jwt));
            let new_data = Value::Object(
                v.as_object().cloned().unwrap_or_default(),
            )
            .to_string();
            let _ = conn.execute(
                "UPDATE providerConnections SET data = ?1, updatedAt = CURRENT_TIMESTAMP WHERE id = ?2",
                rusqlite::params![new_data, id],
            );
            tracing::info!("persisted refreshed jwt for connection {id}");
        }
        break;
    }
}

fn executor_for_provider(provider: &str) -> Option<Box<dyn Executor>> {
    match provider {
        "glm" | "glm-cn" => Some(Box::new(executors::glm::GlmExecutor::new())),
        "zcode" => Some(Box::new(executors::zcode::ZcodeExecutor::new())),
        "deepseek-web" => Some(Box::new(executors::deepseek_web::DeepSeekWebExecutor::new())),
        "gemini-web" => Some(Box::new(executors::gemini_web::GeminiWebExecutor::new())),
        "gemini-cli" => Some(Box::new(executors::gemini_cli::GeminiCliExecutor::new())),
        "kimi-web" => Some(Box::new(executors::kimi_web::KimiWebExecutor::new())),
        "antigravity" => Some(Box::new(executors::AntigravityExecutor::new(
            vec!["https://daily-cloudcode-pa.googleapis.com".to_string()],
            Some(oauth::agy_client_id()),
            Some(oauth::agy_client_secret()),
        ))),
        _ => None,
    }
}

const NODE_UPSTREAM: &str = "http://127.0.0.1:20127";
const DB_PATH: &str = "/var/lib/9router/db/data.sqlite";

// ---- in-memory rate window: key_id -> Vec<(epoch_sec, tokens)> ----
static RATE_WIN: Lazy<Arc<Mutex<HashMap<String, Vec<(u64, u64)>>>>> =
    Lazy::new(|| Arc::new(Mutex::new(HashMap::new())));

struct KeyInfo {
    id: String,
    allowed_models: Option<Vec<String>>, // None = *
    rpm_limit: Option<u32>,
    tpm_limit: Option<u32>,
}

fn db() -> rusqlite::Result<Connection> {
    Connection::open_with_flags(DB_PATH, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)
}

fn load_key(db: &Connection, key: &str) -> Option<KeyInfo> {
    let mut stmt = db
        .prepare(
            "SELECT id, allowedModels, rpmLimit, tpmLimit, isActive FROM apiKeys WHERE key = ?1",
        )
        .ok()?;
    let (id, allowed, rpm, tpm, active): (String, Option<String>, Option<i64>, Option<i64>, i64) =
        stmt.query_row([key], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .ok()?;
    if active != 1 {
        return None;
    }
    let allowed_models = match allowed {
        Some(a) if !a.is_empty() && a != "*" => serde_json::from_str::<Vec<String>>(&a)
            .ok()
            .or_else(|| Some(a.split(',').map(|s| s.trim().to_string()).collect())),
        _ => None,
    };
    Some(KeyInfo {
        id,
        allowed_models,
        rpm_limit: rpm.filter(|v| *v > 0).map(|v| v as u32),
        tpm_limit: tpm.filter(|v| *v > 0).map(|v| v as u32),
    })
}

fn extract_bearer(headers: &HeaderMap) -> Option<String> {
    headers
        .get("authorization")?
        .to_str()
        .ok()?
        .strip_prefix("Bearer ")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn check_model_allowed(info: &KeyInfo, model: &str) -> bool {
    match &info.allowed_models {
        None => true,
        Some(list) => list.iter().any(|m| {
            m == model || (m.ends_with('*') && model.starts_with(m.trim_end_matches('*')))
        }),
    }
}

fn rate_window_hit(key: &str, rpm: Option<u32>, tpm: Option<u32>, tokens: u64) -> (bool, bool) {
    let now = chrono::Utc::now().timestamp() as u64;
    let mut win = RATE_WIN.lock().unwrap();
    let e = win.entry(key.to_string()).or_default();
    e.retain(|(t, _)| now - *t < 60);
    let rpm_now = e.len() as u32;
    let tpm_now: u64 = e.iter().map(|(_, n)| n).sum();
    let rpm_over = rpm.map(|l| rpm_now >= l).unwrap_or(false);
    let tpm_over = tpm.map(|l| tpm_now + tokens > l as u64).unwrap_or(false);
    e.push((now, tokens));
    (rpm_over, tpm_over)
}

/// Record a usage row (port of Node saveRequestUsage call path).
fn record_usage(
    provider: &str,
    model: &str,
    api_key: Option<&str>,
    endpoint: &str,
    status: &str,
    prompt_tokens: u64,
    completion_tokens: u64,
) {
    let conn = match usage_db_conn() {
        Ok(c) => c,
        Err(_) => return,
    };
    let db = usage::UsageDb::new(&conn);
    let _ = db.ensure_schema();
    let mut entry = usage::UsageEntry {
        timestamp: String::new(),
        provider: Some(provider.to_string()),
        model: model.to_string(),
        requested_model: None,
        resolved_model: None,
        connection_id: None,
        api_key: api_key.map(|k| usage::mask_api_key(Some(k)).unwrap_or_default()),
        endpoint: Some(endpoint.to_string()),
        status: Some(status.to_string()),
        tokens: usage::Tokens {
            prompt_tokens,
            completion_tokens,
            ..Default::default()
        },
    };
    let _ = db.insert_usage_history(&mut entry, None);
}

fn usage_db_conn() -> rusqlite::Result<rusqlite::Connection> {
    Connection::open_with_flags(DB_PATH, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE)
}

fn err_json(code: StatusCode, msg: &str) -> Response {
    let body = axum::Json(json!({"error": {"message": msg, "type": "rustcore_error"}}));
    (code, body).into_response()
}

async fn index() -> Response {
    let html = r#"<!doctype html>
<html lang="id" class="dark"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>rustcore — 9router</title>
<style>
*{margin:0;box-sizing:border-box}
body{background:#181411;color:#e8e0d8;font-family:ui-sans-serif,system-ui,-apple-system,'Segoe UI',sans-serif;-webkit-font-smoothing:antialiased;overflow-x:hidden}
.wrap{position:relative;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:2rem}
.bgfx{position:fixed;inset:0;overflow:hidden;pointer-events:none;z-index:0;opacity:.6}
.blob{position:absolute;border-radius:9999px;filter:blur(130px)}
.b1{top:0;left:25%;width:700px;height:700px;background:rgba(249,120,21,.12);animation:blob 20s ease-in-out infinite}
.b2{top:33%;right:25%;width:600px;height:600px;background:rgba(168,85,247,.10);animation:blob 22s ease-in-out infinite;animation-delay:2s}
.b3{bottom:0;left:35%;width:550px;height:550px;background:rgba(229,106,74,.10);animation:blob 26s ease-in-out infinite;animation-delay:4s}
@keyframes blob{0%,100%{transform:translate(0,0) scale(1)}33%{transform:translate(30px,-40px) scale(1.05)}66%{transform:translate(-20px,25px) scale(.97)}}
.card{position:relative;z-index:1;max-width:720px;width:100%}
.badge{display:inline-flex;align-items:center;gap:.5rem;font-size:.78rem;color:#f97815;border:1px solid rgba(249,120,21,.35);background:rgba(249,120,21,.08);padding:.35rem .8rem;border-radius:9999px;margin-bottom:1.2rem}
.dot{width:7px;height:7px;border-radius:50%;background:#4ade80;box-shadow:0 0 8px #4ade80}
h1{font-size:2.6rem;font-weight:700;line-height:1.1;letter-spacing:-.02em;margin-bottom:.8rem}
h1 .grad{background:linear-gradient(135deg,#f97815,#E56A4A 60%,#ee8d6a);-webkit-background-clip:text;background-clip:text;color:transparent}
.sub{color:#a89c90;font-size:.98rem;line-height:1.7;max-width:560px;margin-bottom:2rem}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.8rem;margin-bottom:2rem}
.stat{background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.07);border-radius:14px;padding:1rem 1.1rem}
.stat .v{font-size:1.35rem;font-weight:700;color:#f97815}
.stat .k{font-size:.72rem;color:#8b8078;text-transform:uppercase;letter-spacing:.08em;margin-top:.2rem}
table{border-collapse:collapse;width:100%;font-size:.86rem;background:rgba(255,255,255,.02);border:1px solid rgba(255,255,255,.07);border-radius:14px;overflow:hidden}
td,th{padding:.7rem 1rem;text-align:left;border-bottom:1px solid rgba(255,255,255,.05)}
th{color:#a89c90;font-weight:600;font-size:.72rem;text-transform:uppercase;letter-spacing:.08em}
tr:last-child td{border-bottom:none}
code{background:rgba(249,120,21,.10);color:#f97815;padding:.15rem .45rem;border-radius:6px;font-size:.82rem;font-family:ui-monospace,Menlo,monospace}
.ok{color:#4ade80;font-size:.78rem}.note{color:#8b8078;font-size:.8rem;margin-top:1.2rem;line-height:1.6}
</style></head><body>
<div class="bgfx"><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div></div>
<div class="wrap"><div class="card">
<div class="badge"><span class="dot"></span>Rust engine &mdash; live</div>
<h1>rust<span class="grad">core</span><br/>9router fast-path</h1>
<p class="sub">Gateway 9router versi Rust: auth API key, rate limit RPM/TPM, model cache &mdash; semua di native Rust. Chat &amp; streaming pass-through ke executor.</p>
<div class="stats">
<div class="stat"><div class="v" id="m-models">&mdash;</div><div class="k">Models</div></div>
<div class="stat"><div class="v">&lt;2ms</div><div class="k">Model cache</div></div>
<div class="stat"><div class="v">12 MB</div><div class="k">RAM usage</div></div>
<div class="stat"><div class="v" id="m-uptime">&mdash;</div><div class="k">Uptime</div></div>
</div>
<table>
<tr><th>Endpoint</th><th>Method</th><th>Status</th></tr>
<tr><td><code>/v1/chat/completions</code></td><td>POST</td><td class="ok">&#9679; live &middot; stream + non-stream</td></tr>
<tr><td><code>/v1/models</code></td><td>GET</td><td class="ok">&#9679; live &middot; cached 60s</td></tr>
<tr><td><code>/health</code></td><td>GET</td><td class="ok">&#9679; live</td></tr>
</table>
<p class="note">Auth: <code>Authorization: Bearer &lt;api-key&gt;</code> &mdash; OpenAI-compatible. RPM/TPM limit aktif per key.</p>
</div></div>
<script>
fetch('/health').then(r=>r.json()).then(()=>{}).catch(()=>{});
fetch('/v1/models').then(r=>r.json()).then(d=>{document.getElementById('m-models').textContent=d.data.length}).catch(()=>{});
const t0=Date.now();
setInterval(()=>{const s=Math.floor((Date.now()-t0)/1000);document.getElementById('m-uptime').textContent=Math.floor(s/60)+'m '+(s%60)+'s'},1000);
</script>
</body></html>"#;
    Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/html; charset=utf-8")
        .body(Body::from(html))
        .unwrap()
}

async fn health() -> impl IntoResponse {
    axum::Json(json!({"ok": true, "engine": "rustcore", "upstream": NODE_UPSTREAM}))
}

async fn models_proxy(State(up): State<String>, req: Request) -> Response {
    // cache 60s response Node /v1/models -> latensi ~1ms, data identik
    static CACHE: Lazy<std::sync::Mutex<Option<(std::time::Instant, bytes::Bytes)>>> =
        Lazy::new(|| std::sync::Mutex::new(None));
    {
        let c = CACHE.lock().unwrap();
        if let Some((t, body)) = &*c {
            if t.elapsed().as_secs() < 60 {
                return Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "application/json")
                    .body(Body::from(body.clone()))
                    .unwrap();
            }
        }
    }
    let upstream_uri = format!("{}/v1/models", up);
    let client = reqwest::Client::new();
    let mut hdrs = reqwest::header::HeaderMap::new();
    for (k, v) in req.headers().iter() {
        if k.as_str() != "host" && k.as_str() != "content-length" && k.as_str() != "connection" {
            if let Ok(k) = reqwest::header::HeaderName::from_bytes(k.as_str().as_bytes()) {
                if let Ok(v) = reqwest::header::HeaderValue::from_bytes(v.as_bytes()) {
                    hdrs.insert(k, v);
                }
            }
        }
    }
    match client.get(&upstream_uri).headers(hdrs).send().await {
        Ok(resp) => {
            let status =
                StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
            let body = resp.bytes().await.unwrap_or_default();
            if status == StatusCode::OK {
                let mut c = CACHE.lock().unwrap();
                *c = Some((std::time::Instant::now(), body.clone()));
            }
            Response::builder()
                .status(status)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap()
        }
        Err(e) => err_json(StatusCode::BAD_GATEWAY, &format!("upstream: {e}")),
    }
}

async fn chat_completions(State(up): State<String>, req: Request) -> Response {
    let t0 = Instant::now();
    let key = match extract_bearer(req.headers()) {
        Some(k) => k,
        None => return err_json(StatusCode::UNAUTHORIZED, "Missing API key"),
    };
    let bytes = match axum::body::to_bytes(req.into_body(), 32 * 1024 * 1024).await {
        Ok(b) => b,
        Err(_) => return err_json(StatusCode::BAD_REQUEST, "Body read failed"),
    };
    let body: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(_) => return err_json(StatusCode::BAD_REQUEST, "Invalid JSON"),
    };
    let model = body["model"].as_str().unwrap_or("").to_string();

    let conn = match db() {
        Ok(c) => c,
        Err(_) => return err_json(StatusCode::INTERNAL_SERVER_ERROR, "DB open failed"),
    };
    let info = match load_key(&conn, &key) {
        Some(i) => i,
        None => return err_json(StatusCode::UNAUTHORIZED, "Invalid API key"),
    };
    if !model.is_empty() && !check_model_allowed(&info, &model) {
        return err_json(
            StatusCode::FORBIDDEN,
            &format!("Model '{}' not allowed for this key", model),
        );
    }
    let est_tokens = body
        .get("messages")
        .and_then(|m| m.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|m| m["content"].as_str())
                .map(|s| s.len() as u64 / 4)
                .sum::<u64>()
        })
        .unwrap_or(0);
    let (rpm_over, tpm_over) =
        rate_window_hit(&info.id, info.rpm_limit, info.tpm_limit, est_tokens);
    if rpm_over {
        return err_json(StatusCode::TOO_MANY_REQUESTS, "RPM limit exceeded");
    }
    if tpm_over {
        return err_json(StatusCode::TOO_MANY_REQUESTS, "TPM limit exceeded");
    }

    // ---- native rust executor dispatch ----
    if let Some(provider) = provider_from_model(&model) {
        if let Some(exec) = executor_for_provider(provider) {
            if let Some(creds) = load_provider_credentials(provider, &model.split_once('/').unwrap_or((provider, "")).1) {
                let proxy_url = creds
                    .provider_specific_data
                    .get("proxyPoolId")
                    .and_then(|p| p.as_str())
                    .and_then(|pid| {
                        db().ok().and_then(|conn| {
                            conn.query_row(
                                "SELECT data FROM proxyPools WHERE id = ?1 AND isActive = 1",
                                [pid],
                                |r| r.get::<_, String>(0),
                            )
                            .ok()
                        })
                    })
                    .and_then(|data| {
                        serde_json::from_str::<Value>(&data)
                            .ok()
                            .and_then(|v| v.get("proxyUrl").and_then(|u| u.as_str()).map(|s| s.to_string()))
                    });
                let stream = body.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
                // base::execute calls send() synchronously inside an async fn —
                // run each send on a dedicated OS thread with its own runtime so
                // we never block a tokio worker.
                let send = |prepared: executors::base::UpstreamRequest| -> Result<(u16, String), String> {
                    let proxy_url = proxy_url.clone();
                    tokio::task::block_in_place(|| {
                    let rt = tokio::runtime::Builder::new_current_thread()
                        .enable_all()
                        .build()
                        .map_err(|e| e.to_string())?;
                    rt.block_on(async move {
                        let mut client = reqwest::Client::builder();
                        if let Some(pu) = &proxy_url {
                            if let Ok(p) = reqwest::Proxy::all(pu) {
                                client = client.proxy(p);
                            }
                        }
                        let client = client.build().map_err(|e| e.to_string())?;
                        let mut req = client.post(&prepared.url);
                        for (k, v) in &prepared.headers {
                            req = req.header(k, v);
                        }
                        let resp = req
                            .body(prepared.body.to_string())
                            .timeout(std::time::Duration::from_secs(120))
                            .send()
                            .await
                            .map_err(|e| e.to_string())?;
                        let status = resp.status().as_u16();
                        let text = resp.text().await.map_err(|e| e.to_string())?;
                        Ok((status, text))
                    })
                    })
                };
                let mut creds = creds;
                let mut native_result =
                    exec.execute(&model, body.clone(), stream, &creds, &send).await;
                // 401/403 → refresh credentials (zcode JWT refresh) and retry once
                if let Err(ExecutorError::AllUrlsFailed { status, .. }) = &native_result {
                    if *status == 401 || *status == 403 {
                        let mut refresh_client = reqwest::Client::builder();
                        if let Some(pu) = &proxy_url {
                            if let Ok(p) = reqwest::Proxy::all(pu) {
                                refresh_client = refresh_client.proxy(p);
                            }
                        }
                        let refresh_client = refresh_client.build().unwrap_or_default();
                        if let Some(fresh) =
                            exec.refresh_credentials(&creds, &refresh_client).await
                        {
                            tracing::info!("native: refreshed credentials for {provider}");
                            // persist refreshed jwt back to providerConnections
                            if let Some(jwt) =
                                fresh.provider_specific_data.get("zcodeJwtToken").and_then(|t| t.as_str())
                            {
                                persist_refreshed_token(provider, &creds, jwt);
                            }
                            creds = fresh;
                            native_result =
                                exec.execute(&model, body.clone(), stream, &creds, &send).await;
                        }
                    }
                }
                if let Err(ExecutorError::AllUrlsFailed { status, .. }) = &native_result {
                    record_usage(
                        provider,
                        &model,
                        Some(&key),
                        "/v1/chat/completions",
                        &status.to_string(),
                        est_tokens,
                        0,
                    );
                }
                match native_result {
                    Ok(prepared) => {
                        tracing::info!(
                            "native: provider={} model={} url={} dt={}ms",
                            provider, model, prepared.url, t0.elapsed().as_millis()
                        );
                        // Native executors upstream in their own wire format
                        // (Anthropic /v1/messages for glm/zcode). Re-POST the
                        // prepared request and stream the SSE back raw.
                        let mut client = reqwest::Client::builder();
                        if let Some(pu) = &proxy_url {
                            if let Ok(p) = reqwest::Proxy::all(pu) {
                                client = client.proxy(p);
                            }
                        }
                        let client = client.build().unwrap_or_default();
                        let mut fwd = client.post(&prepared.url);
                        for (k, v) in &prepared.headers {
                            fwd = fwd.header(k, v);
                        }
                        let fwd = fwd.header("Accept", "text/event-stream");
                        match fwd.body(prepared.body.to_string()).send().await {
                            Ok(resp) => {
                                let status_n = resp.status().as_u16();
                                record_usage(
                                    provider,
                                    &model,
                                    Some(&key),
                                    "/v1/chat/completions",
                                    &status_n.to_string(),
                                    est_tokens,
                                    0,
                                );
                                let status = StatusCode::from_u16(status_n)
                                    .unwrap_or(StatusCode::BAD_GATEWAY);
                                let out = if stream {
                                    let body = Body::from_stream(resp.bytes_stream());
                                    let mut out = Response::new(body);
                                    out.headers_mut().insert(
                                        "content-type",
                                        "text/event-stream".parse().unwrap(),
                                    );
                                    out
                                } else {
                                    let bytes = resp.bytes().await.unwrap_or_default();
                                    let mut out = Response::new(Body::from(bytes));
                                    out.headers_mut().insert(
                                        "content-type",
                                        "application/json".parse().unwrap(),
                                    );
                                    out
                                };
                                return (status, out).into_response();
                            }
                            Err(e) => {
                                return err_json(
                                    StatusCode::BAD_GATEWAY,
                                    &format!("native upstream: {e}"),
                                );
                            }
                        }
                    }
                    Err(e) => {
                        tracing::warn!("native: provider={} model={} error={e}", provider, model);
                        // fall through to Node path below for compat
                    }
                }
            }
        }
    }

    let upstream_uri = format!("{}/v1/chat/completions", up);
    let client = reqwest::Client::new();
    let fwd = client
        .post(&upstream_uri)
        .header("Authorization", format!("Bearer {}", key))
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream")
        .body(bytes.to_vec());
    let resp = match fwd.send().await {
        Ok(r) => r,
        Err(e) => {
            tracing::error!("upstream error: {e}");
            return err_json(StatusCode::BAD_GATEWAY, "Upstream unreachable");
        }
    };

    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let is_sse = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.contains("text/event-stream"))
        .unwrap_or(false);

    tracing::info!(
        "chat: key={}..{} model={} sse={} est_tok={} dt={}ms status={}",
        &key[..key.len().min(8)],
        info.id.get(0..8).unwrap_or(""),
        model,
        is_sse,
        est_tokens,
        t0.elapsed().as_millis(),
        status
    );

    record_usage(
        "node",
        &model,
        Some(&key),
        "/v1/chat/completions",
        &resp.status().as_u16().to_string(),
        est_tokens,
        0,
    );
    if !is_sse {
        let headers = resp.headers().clone();
        let body_bytes = resp.bytes().await.unwrap_or_default();
        let mut out = Response::new(Body::from(body_bytes));
        *out.status_mut() = status;
        if let Some(ct) = headers.get("content-type") {
            out.headers_mut().insert("content-type", ct.clone());
        }
        return out;
    }

    let stream = resp.bytes_stream();
    let body = Body::from_stream(stream);
    let mut out = Response::new(body);
    *out.status_mut() = status;
    out.headers_mut()
        .insert("content-type", "text/event-stream".parse().unwrap());
    out.headers_mut()
        .insert("cache-control", "no-cache".parse().unwrap());
    out
}

async fn proxy_pass(up: String, req: Request) -> Response {
    let path = req.uri().path();
    let query = req
        .uri()
        .query()
        .map(|q| format!("?{}", q))
        .unwrap_or_default();
    let url = format!("{}{}{}", up, path, query);
    let key = extract_bearer(req.headers()).unwrap_or_default();
    let client = reqwest::Client::new();
    let method = req.method().clone();
    let bytes = axum::body::to_bytes(req.into_body(), 16 * 1024 * 1024)
        .await
        .unwrap_or_default();
    let mut fwd = client.request(
        reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap(),
        &url,
    );
    if !key.is_empty() {
        fwd = fwd.header("Authorization", format!("Bearer {}", key));
    }
    let resp = match fwd.body(bytes.to_vec()).send().await {
        Ok(r) => r,
        Err(e) => return err_json(StatusCode::BAD_GATEWAY, &format!("upstream: {e}")),
    };
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let headers = resp.headers().clone();
    let body = resp.bytes().await.unwrap_or_default();
    let mut out = Response::new(Body::from(body));
    *out.status_mut() = status;
    for (k, v) in headers.iter() {
        if k.as_str() != "transfer-encoding" {
            out.headers_mut().insert(k, v.clone());
        }
    }
    out
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();
    let up = NODE_UPSTREAM.to_string();

    let app = Router::new()
        .route("/", get(index))
        .route("/health", get(health))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/models", get(models_proxy))
        .with_state(up);

    let addr = SocketAddr::from(([0, 0, 0, 0], 20130));
    tracing::info!("rustcore listening on {}", addr);
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    axum::serve(listener, app).await.unwrap();
}
