// Model registry & resolver — Rust port of 9Router model resolution layer.
// Sources ported:
//   open-sse/services/model.js                (parseModel, resolveProviderAlias, aliases map, inferProviderFromModelName)
//   src/sse/services/model.js                 (LOCAL_PROVIDER_ALIASES, MAX_STUDIO_HOPS, getModelInfo orchestration, getComboModels)
//   src/lib/db/repos/combosRepo.js            (combos table access)
//   src/lib/db/repos/aliasRepo.js             (modelAliases kv scope)
//   src/lib/db/repos/modelEditorRepo.js       (studio models in kv scope `modelOverrides`)
//   src/lib/db/repos/nodesRepo.js             (providerNodes custom prefixes)
//   src/shared/constants/providers.js         (NO_AUTH providers = category "free")
//
// GAPS vs the JS original (kept simple deliberately for the fast-path proxy):
//  - Provider registry is a static snapshot of open-sse/providers/registry (built 2026-11-27,
//    236 alias→id entries). JS derives it live from REGISTRY; here it is a compile-time table.
//    New providers added to Node require regenerating PROVIDER_ALIAS_TO_ID.
//  - `uiAlias` and per-provider display metadata are not ported (not needed for routing).
//  - normalizeProviderSpecificData / isXaiModel / normalizeProviderId (providerNormalization.js)
//    not ported: they belong to the executor request path, not the resolver.
//  - BUILTIN_MODEL_ALIASES: only `grok-build -> gcli/grok-build` ported.
//  - getModelInfo: DB-dependent steps (openai-compatible/anthropic-compatible/custom-embedding
//    node prefixes, combos, studio models, alias kv) are live via rusqlite readonly.
//    JS swallows all errors (`try/catch`); here DB errors degrade to the static fallback path.
//  - MODEL_PREFIX_PROVIDERS inference ported verbatim (codex-auto-review, claude-, gemini-,
//    gpt-, o1/o3/o4, deepseek- → openrouter, else openai).
#![allow(dead_code)]

use rusqlite::{Connection, OpenFlags};
use serde_json::Value;
use std::collections::HashMap;

pub const DB_PATH: &str = "/var/lib/9router/db/data.sqlite";

/// How many studio names one request may chain through before it looks like a loop.
pub const MAX_STUDIO_HOPS: u32 = 3;

/// Local provider alias overrides (JS: LOCAL_PROVIDER_ALIASES — applied on top of the registry map).
pub const LOCAL_PROVIDER_ALIASES: &[(&str, &str)] = &[("xmtp", "xiaomi-tokenplan")];

/// Builtin model aliases (JS: BUILTIN_MODEL_ALIASES in open-sse/services/model.js).
pub const BUILTIN_MODEL_ALIASES: &[(&str, &str)] = &[("grok-build", "gcli/grok-build")];

/// Providers that require no stored credentials (JS: FREE_PROVIDERS, category "free").
pub const NO_AUTH_PROVIDERS: &[&str] = &["devin-cli", "gemini-cli", "kiro", "mimocode", "opencode"];

// ---- registry snapshot: alias -> provider id (from open-sse/providers/registry) ----

const REGISTRY_ALIAS_TO_ID: &[(&str, &str)] = &[
    ("agnes", "agnes"),
    ("agnes-ai", "agnes"),
    ("alicode-intl", "alicode-intl"),
    ("alicode", "alicode"),
    ("alims-intl", "alims-intl"),
    ("alitp-intl", "alitp-intl"),
    ("anthropic", "anthropic"),
    ("antigravity", "antigravity"),
    ("ag", "antigravity"),
    ("api-airforce", "api-airforce"),
    ("af", "api-airforce"),
    ("airforce", "api-airforce"),
    ("assemblyai", "assemblyai"),
    ("aai", "assemblyai"),
    ("atria", "atria"),
    ("atria-asi", "atria"),
    ("aws-polly", "aws-polly"),
    ("polly", "aws-polly"),
    ("azure", "azure"),
    ("bai", "bai"),
    ("b-ai", "bai"),
    ("baidu", "baidu"),
    ("qianfan", "baidu"),
    ("ernie", "baidu"),
    ("baidu-qianfan", "baidu"),
    ("bazaarlink", "bazaarlink"),
    ("bzl", "bazaarlink"),
    ("bazaar-link", "bazaarlink"),
    ("blackbox", "blackbox"),
    ("bb", "blackbox"),
    ("black-forest-labs", "black-forest-labs"),
    ("bfl", "black-forest-labs"),
    ("bluesminds", "bluesminds"),
    ("bm", "bluesminds"),
    ("blue-sminds", "bluesminds"),
    ("brave-search", "brave-search"),
    ("brave", "brave-search"),
    ("byteplus", "byteplus"),
    ("bpm", "byteplus"),
    ("cartesia", "cartesia"),
    ("cerebras", "cerebras"),
    ("chutes", "chutes"),
    ("ch", "chutes"),
    ("claude", "claude"),
    ("cc", "claude"),
    ("cline", "cline"),
    ("cl", "cline"),
    ("clinepass", "clinepass"),
    ("cloudflare-ai", "cloudflare-ai"),
    ("cf", "cloudflare-ai"),
    ("codebuddy-cn", "codebuddy-cn"),
    ("cbcn", "codebuddy-cn"),
    ("codebuddy-intl", "codebuddy-intl"),
    ("cbai", "codebuddy-intl"),
    ("codex", "codex"),
    ("cx", "codex"),
    ("cohere", "cohere"),
    ("comfyui", "comfyui"),
    ("commandcode", "commandcode"),
    ("cmc", "commandcode"),
    ("coqui", "coqui"),
    ("cursor", "cursor"),
    ("cu", "cursor"),
    ("dahl", "dahl"),
    ("dahl-inference", "dahl"),
    ("deepgram", "deepgram"),
    ("dg", "deepgram"),
    ("deepseek", "deepseek"),
    ("ds", "deepseek"),
    ("deepseek-web", "deepseek-web"),
    ("dsw", "deepseek-web"),
    ("deepseek-cookie", "deepseek-web"),
    ("devin-cli", "devin-cli"),
    ("dv", "devin-cli"),
    ("devin", "devin-cli"),
    ("edge-tts", "edge-tts"),
    ("elevenlabs", "elevenlabs"),
    ("el", "elevenlabs"),
    ("exa", "exa"),
    ("fal-ai", "fal-ai"),
    ("fal", "fal-ai"),
    ("featherless", "featherless"),
    ("fl", "featherless"),
    ("firecrawl", "firecrawl"),
    ("fireworks", "fireworks"),
    ("fish-audio", "fish-audio"),
    ("fish", "fish-audio"),
    ("gemini-cli", "gemini-cli"),
    ("gc", "gemini-cli"),
    ("gemini", "gemini"),
    ("gemini-web", "gemini-web"),
    ("gweb", "gemini-web"),
    ("gemini-cookie", "gemini-web"),
    ("github", "github"),
    ("gh", "github"),
    ("gitlab", "gitlab"),
    ("glm-cn", "glm-cn"),
    ("glm", "glm"),
    ("google-pse", "google-pse"),
    ("gpse", "google-pse"),
    ("google-tts", "google-tts"),
    ("grok-cli", "grok-cli"),
    ("gcli", "grok-cli"),
    ("grok-build", "grok-cli"),
    ("gb", "grok-cli"),
    ("groq", "groq"),
    ("huggingface", "huggingface"),
    ("hf", "huggingface"),
    ("hyperbolic", "hyperbolic"),
    ("hyp", "hyperbolic"),
    ("iflow", "iflow"),
    ("if", "iflow"),
    ("inworld", "inworld"),
    ("jina-ai", "jina-ai"),
    ("jina", "jina-ai"),
    ("jina-reader", "jina-reader"),
    ("kilo-gateway", "kilo-gateway"),
    ("kgw", "kilo-gateway"),
    ("kilogateway", "kilo-gateway"),
    ("kilocode", "kilocode"),
    ("kc", "kilocode"),
    ("kimchi", "kimchi"),
    ("kimi", "kimi"),
    ("kimi-coding", "kimi"),
    ("kmc", "kimi"),
    ("kimi-web", "kimi-web"),
    ("kweb", "kimi-web"),
    ("kimi-cookie", "kimi-web"),
    ("kiro", "kiro"),
    ("kr", "kiro"),
    ("linkup", "linkup"),
    ("llm7", "llm7"),
    ("llm-7", "llm7"),
    ("local-device", "local-device"),
    ("mimocode", "mimocode"),
    ("mimocode-free", "mimocode"),
    ("mimo-auto", "mimocode"),
    ("mmf", "mimocode"),
    ("mimo-free", "mimocode"),
    ("minimax", "minimax"),
    ("minimax-cn", "minimax-cn"),
    ("mistral", "mistral"),
    ("morph", "morph"),
    ("morphllm", "morph"),
    ("muse", "muse"),
    ("muse-ai", "muse"),
    ("meta-model-api", "muse"),
    ("muse-code", "muse"),
    ("muse-subscription", "muse"),
    ("nanobanana", "nanobanana"),
    ("nb", "nanobanana"),
    ("nebius", "nebius"),
    ("nvidia", "nvidia"),
    ("ollama", "ollama"),
    ("ollama-local", "ollama-local"),
    ("ollama-search", "ollama-search"),
    ("openai", "openai"),
    ("opencode", "opencode"),
    ("oc", "opencode"),
    ("opencode-go", "opencode-go"),
    ("ocg", "opencode-go"),
    ("opencode-zen", "opencode-zen"),
    ("ocz", "opencode-zen"),
    ("openrouter", "openrouter"),
    ("perplexity", "perplexity"),
    ("pplx", "perplexity"),
    ("perplexity-agent", "perplexity-agent"),
    ("pplx-agent", "perplexity-agent"),
    ("pplx-responses", "perplexity-agent"),
    ("playht", "playht"),
    ("poolside", "poolside"),
    ("ps", "poolside"),
    ("qoder", "qoder"),
    ("qd", "qoder"),
    ("qoder-cn", "qoder-cn"),
    ("qdcn", "qoder-cn"),
    ("recraft", "recraft"),
    ("runwayml", "runwayml"),
    ("runway", "runwayml"),
    ("sambanova", "sambanova"),
    ("samba", "sambanova"),
    ("sambanova-ai", "sambanova"),
    ("sdwebui", "sdwebui"),
    ("searchapi", "searchapi"),
    ("searxng", "searxng"),
    ("selfhosted-embedding", "selfhosted-embedding"),
    ("selfhosted-stt", "selfhosted-stt"),
    ("selfhosted-tts", "selfhosted-tts"),
    ("serper", "serper"),
    ("siliconflow", "siliconflow"),
    ("stability-ai", "stability-ai"),
    ("stability", "stability-ai"),
    ("tavily", "tavily"),
    ("tencent", "tencent"),
    ("hunyuan", "tencent"),
    ("tencent-hunyuan", "tencent"),
    ("tinyfish", "tinyfish"),
    ("together", "together"),
    ("tokenharbor", "tokenharbor"),
    ("th", "tokenharbor"),
    ("thh", "tokenharbor"),
    ("tokenrouter", "tokenrouter"),
    ("topaz", "topaz"),
    ("tortoise", "tortoise"),
    ("trae", "trae"),
    ("tr", "trae"),
    ("marscode", "trae"),
    ("v1m", "v1m"),
    ("systemone", "v1m"),
    ("jev", "v1m"),
    ("venice", "venice"),
    ("vn", "venice"),
    ("vercel-ai-gateway", "vercel-ai-gateway"),
    ("vercel", "vercel-ai-gateway"),
    ("vertex", "vertex"),
    ("vx", "vertex"),
    ("vertex-partner", "vertex-partner"),
    ("vxp", "vertex-partner"),
    ("volcengine-ark", "volcengine-ark"),
    ("ark", "volcengine-ark"),
    ("voyage-ai", "voyage-ai"),
    ("windsurf", "windsurf"),
    ("ws", "windsurf"),
    ("xai", "xai"),
    ("xiaomi-mimo", "xiaomi-mimo"),
    ("mimo", "xiaomi-mimo"),
    ("mimo-desktop", "xiaomi-mimo"),
    ("xmd", "xiaomi-mimo"),
    ("xiaomi-tokenplan", "xiaomi-tokenplan"),
    ("xmtp", "xiaomi-tokenplan"),
    ("xquik", "xquik"),
    ("youcom", "youcom"),
    ("zcode", "zcode"),
    ("zc", "zcode"),
    ("zed", "zed"),
    ("zd", "zed"),
];

/// PROVIDER_ID_TO_ALIAS: inverse view of the registry (id → its short aliases).
/// JS builds this in sse/services/model.js as RESERVED_PROVIDER_PREFIXES; here exposed
/// as a lookup for display + prefix matching.
pub fn provider_id_to_aliases() -> HashMap<&'static str, Vec<&'static str>> {
    let mut map: HashMap<&'static str, Vec<&'static str>> = HashMap::new();
    for (alias, id) in REGISTRY_ALIAS_TO_ID {
        if *alias != *id {
            map.entry(id).or_default().push(alias);
        }
    }
    map
}

/// Resolve provider alias to provider ID (JS: resolveProviderAlias).
pub fn resolve_provider_alias(alias_or_id: &str) -> &str {
    for (alias, id) in REGISTRY_ALIAS_TO_ID {
        if *alias == alias_or_id {
            return id;
        }
    }
    alias_or_id
}

fn local_provider_alias(alias: &str) -> Option<&'static str> {
    LOCAL_PROVIDER_ALIASES
        .iter()
        .find(|(a, _)| *a == alias)
        .map(|(_, id)| *id)
}

/// True if the prefix is a built-in provider id or alias (JS: RESERVED_PROVIDER_PREFIXES).
pub fn is_reserved_provider_prefix(prefix: &str) -> bool {
    REGISTRY_ALIAS_TO_ID.iter().any(|(a, _)| *a == prefix)
        || LOCAL_PROVIDER_ALIASES.iter().any(|(a, _)| *a == prefix)
}

pub fn is_no_auth_provider(provider: &str) -> bool {
    NO_AUTH_PROVIDERS.contains(&provider)
}

// ---- parseModel ----

#[derive(Debug, Clone, PartialEq)]
pub struct ParsedModel {
    /// Fully resolved provider id (e.g. "antigravity"), or None for alias-only strings.
    pub provider: Option<String>,
    /// Model part after the slash; the raw name for alias strings.
    pub model: String,
    /// True when the string had no "/" (model alias / combo / bare model name).
    pub is_alias: bool,
    /// The prefix as written (e.g. "ag"), before alias resolution.
    pub provider_alias: Option<String>,
}

impl ParsedModel {
    fn empty() -> Self {
        Self {
            provider: None,
            model: String::new(),
            is_alias: false,
            provider_alias: None,
        }
    }
}

/// Parse model string: "alias/model" | "provider/model" | bare name (JS: parseModel).
/// Example: "ag/gemini-3.8-flash-low" → provider "antigravity", model "gemini-3.8-flash-low".
pub fn parse_model(model_str: &str) -> ParsedModel {
    let s = model_str.trim();
    if s.is_empty() {
        return ParsedModel::empty();
    }
    if let Some(pos) = s.find('/') {
        let prefix = &s[..pos];
        let model = s[pos + 1..].to_string();
        let mut provider = resolve_provider_alias(prefix).to_string();
        // Local overrides win over the registry map (JS: LOCAL_PROVIDER_ALIASES).
        if let Some(local) = local_provider_alias(prefix) {
            provider = local.to_string();
        }
        return ParsedModel {
            provider: Some(provider),
            model,
            is_alias: false,
            provider_alias: Some(prefix.to_string()),
        };
    }
    ParsedModel {
        provider: None,
        model: s.to_string(),
        is_alias: true,
        provider_alias: None,
    }
}

// ---- aliases ----

/// Alias map loaded from the kv scope `modelAliases` (key=alias, value=model string).
pub fn load_model_aliases(db: &Connection) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if let Ok(mut stmt) = db.prepare("SELECT key, value FROM kv WHERE scope = 'modelAliases'") {
        if let Ok(rows) =
            stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))
        {
            for row in rows.flatten() {
                if let Ok(Value::String(s)) = serde_json::from_str::<Value>(&row.1) {
                    out.insert(row.0, s);
                } else {
                    out.insert(row.0, row.1);
                }
            }
        }
    }
    out
}

/// Resolve model alias against a map (JS: resolveModelAliasFromMap).
/// Value is either "provider/model" or {provider, model}.
pub fn resolve_model_alias_from_map(
    alias: &str,
    aliases: &HashMap<String, String>,
) -> Option<(String, String)> {
    let resolved = aliases.get(alias)?;
    if let Some(pos) = resolved.find('/') {
        return Some((
            resolve_provider_alias(&resolved[..pos]).to_string(),
            resolved[pos + 1..].to_string(),
        ));
    }
    // object form {"provider": "...", "model": "..."}
    if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(resolved) {
        if let (Some(Value::String(p)), Some(Value::String(m))) =
            (map.get("provider"), map.get("model"))
        {
            return Some((resolve_provider_alias(p).to_string(), m.clone()));
        }
    }
    None
}

/// Resolve a model alias from the DB (JS: resolveModelAlias).
pub fn resolve_model_alias(alias: &str, db: &Connection) -> Option<(String, String)> {
    let aliases = load_model_aliases(db);
    resolve_model_alias_from_map(alias, &aliases).or_else(|| {
        // builtin fallback
        for (a, target) in BUILTIN_MODEL_ALIASES {
            if *a == alias {
                if let Some(pos) = target.find('/') {
                    return Some((
                        resolve_provider_alias(&target[..pos]).to_string(),
                        target[pos + 1..].to_string(),
                    ));
                }
            }
        }
        None
    })
}

// ---- combos ----

#[derive(Debug, Clone)]
pub struct Combo {
    pub id: String,
    pub name: String,
    pub kind: Option<String>,
    pub models: Vec<String>,
    pub context_window: i64,
}

fn row_to_combo(
    id: String,
    name: String,
    kind: Option<String>,
    models: Option<String>,
    ctx: i64,
) -> Combo {
    let parsed: Vec<String> = models
        .and_then(|m| serde_json::from_str::<Vec<String>>(&m).ok())
        .unwrap_or_default();
    Combo {
        id,
        name,
        kind,
        models: parsed,
        context_window: if ctx > 0 { ctx } else { 0 },
    }
}

/// Combos from the SQLite `combos` table (JS: getCombos).
pub fn get_combos(db: &Connection) -> Vec<Combo> {
    let mut out = Vec::new();
    if let Ok(mut stmt) = db
        .prepare("SELECT id, name, kind, models, contextWindow FROM combos ORDER BY createdAt ASC")
    {
        if let Ok(rows) = stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, Option<String>>(2)?,
                r.get::<_, Option<String>>(3)?,
                r.get::<_, i64>(4)?,
            ))
        }) {
            for row in rows.flatten() {
                out.push(row_to_combo(row.0, row.1, row.2, row.3, row.4));
            }
        }
    }
    out
}

/// Get a combo by name (JS: getComboByName).
pub fn get_combo_by_name(db: &Connection, name: &str) -> Option<Combo> {
    db.query_row(
        "SELECT id, name, kind, models, contextWindow FROM combos WHERE name = ?1",
        [name],
        |r| {
            Ok(row_to_combo(
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
            ))
        },
    )
    .ok()
}

/// Check if model is a combo and get its models list (JS: getComboModels).
/// Returns None when the string is in provider/model form or not a known combo.
pub fn get_combo_models(db: &Connection, model_str: &str) -> Option<Vec<String>> {
    if model_str.contains('/') {
        return None;
    }
    let combo = get_combo_by_name(db, model_str)?;
    if combo.models.is_empty() {
        return None;
    }
    Some(combo.models)
}

// ---- custom provider nodes ----

#[derive(Debug, Clone)]
pub struct ProviderNode {
    pub id: String,
    pub node_type: String,
    pub prefix: Option<String>,
}

fn load_provider_nodes(db: &Connection, node_type: &str) -> Vec<ProviderNode> {
    let mut out = Vec::new();
    let mut stmt = match db.prepare("SELECT id, type, data FROM providerNodes WHERE type = ?1") {
        Ok(s) => s,
        Err(_) => return out,
    };
    if let Ok(rows) = stmt.query_map([node_type], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
        ))
    }) {
        for (id, ty, data) in rows.flatten() {
            let prefix = serde_json::from_str::<Value>(&data)
                .ok()
                .and_then(|v| v.get("prefix").and_then(|p| p.as_str().map(String::from)));
            out.push(ProviderNode {
                id,
                node_type: ty,
                prefix,
            });
        }
    }
    out
}

// ---- studio models ----

#[derive(Debug, Clone)]
pub struct StudioModel {
    pub call_name: String,
    pub target_model: String,
    pub is_combo_target: bool,
}

/// Studio model by callable name, from kv scope `modelOverrides` (JS: getStudioModel).
pub fn get_studio_model(db: &Connection, call_name: &str) -> Option<StudioModel> {
    if call_name.is_empty() || call_name.contains('|') || call_name.contains('/') {
        return None;
    }
    let value: String = db
        .query_row(
            "SELECT value FROM kv WHERE scope = 'modelOverrides' AND key = ?1",
            [call_name],
            |r| r.get(0),
        )
        .ok()?;
    let v: Value = serde_json::from_str(&value).ok()?;
    let target = v.get("targetModel")?.as_str()?.trim().to_string();
    if target.is_empty() {
        return None;
    }
    // JS: a target that isn't provider/model form is treated as a combo name target.
    let is_combo_target = !target.contains('/');
    Some(StudioModel {
        call_name: call_name.to_string(),
        target_model: target,
        is_combo_target,
    })
}

// ---- getModelInfo ----

#[derive(Debug, Clone, PartialEq)]
pub struct ModelInfo {
    /// None means "combo — caller must handle as combo" (JS returns provider: null).
    pub provider: Option<String>,
    pub model: String,
}

/// Config-driven prefix → provider inference, first match wins, fallback "openai".
fn infer_provider_from_model_name(model_name: &str) -> String {
    let m = model_name.to_lowercase();
    if m == "codex-auto-review" {
        "codex".into()
    } else if m.starts_with("claude-") {
        "anthropic".into()
    } else if m.starts_with("gemini-") {
        "gemini".into()
    } else if m.starts_with("gpt-") {
        "openai".into()
    } else if m.starts_with("o1") || m.starts_with("o3") || m.starts_with("o4") {
        "openai".into()
    } else if m.starts_with("deepseek-") {
        "openrouter".into()
    } else {
        "openai".into()
    }
}

/// Full model resolution (JS: getModelInfo). Degrades to static resolution when the
/// DB is unavailable (JS swallows errors equivalently).
pub fn get_model_info(model_str: &str, db: &Connection) -> ModelInfo {
    get_model_info_with_hops(model_str, db, 0)
}

fn get_model_info_with_hops(model_str: &str, db: &Connection, studio_hops: u32) -> ModelInfo {
    let parsed = parse_model(model_str);

    if !parsed.is_alias {
        let prefix = parsed.provider_alias.as_deref().unwrap_or("");
        // Provider-node prefixes are user-defined; they must not override built-in ids/aliases.
        if !prefix.is_empty() && !is_reserved_provider_prefix(prefix) {
            for node_type in [
                "openai-compatible",
                "anthropic-compatible",
                "custom-embedding",
            ] {
                if let Some(node) = load_provider_nodes(db, node_type)
                    .into_iter()
                    .find(|n| n.prefix.as_deref() == Some(prefix))
                {
                    return ModelInfo {
                        provider: Some(node.id),
                        model: parsed.model,
                    };
                }
            }
        }
        return ModelInfo {
            provider: parsed.provider,
            model: parsed.model,
        };
    }

    // Combo names must not be routed to providers.
    if let Some(_combo) = get_combo_by_name(db, &parsed.model) {
        return ModelInfo {
            provider: None,
            model: parsed.model,
        };
    }

    // Studio models (bounded hops to avoid loops).
    if studio_hops < MAX_STUDIO_HOPS {
        if let Some(studio) = get_studio_model(db, &parsed.model) {
            if studio.is_combo_target {
                return ModelInfo {
                    provider: None,
                    model: studio.target_model,
                };
            }
            if studio.target_model.contains('/') {
                // Target may itself carry a custom node prefix; resolve recursively.
                return get_model_info_with_hops(&studio.target_model, db, studio_hops + 1);
            }
        }
    }

    // Alias resolution (user aliases, then builtin), then prefix inference fallback.
    if let Some((provider, model)) = resolve_model_alias(&parsed.model, db) {
        return ModelInfo {
            provider: Some(provider),
            model,
        };
    }

    ModelInfo {
        provider: Some(infer_provider_from_model_name(&parsed.model)),
        model: parsed.model,
    }
}

/// Open the router DB read-only (same pattern as main.rs).
pub fn db() -> rusqlite::Result<Connection> {
    Connection::open_with_flags(DB_PATH, OpenFlags::SQLITE_OPEN_READ_ONLY)
}

// ---- tests ----

#[cfg(test)]
mod tests {
    use super::*;

    fn test_db() -> Connection {
        Connection::open_in_memory().unwrap()
    }

    fn seed(db: &Connection) {
        db.execute_batch(
            r#"
            CREATE TABLE combos (id TEXT PRIMARY KEY, name TEXT, kind TEXT, models TEXT, contextWindow INTEGER, createdAt TEXT, updatedAt TEXT);
            CREATE TABLE providerNodes (id TEXT PRIMARY KEY, type TEXT, name TEXT, data TEXT, createdAt TEXT, updatedAt TEXT);
            CREATE TABLE kv (scope TEXT, key TEXT, value TEXT, PRIMARY KEY (scope, key));
            INSERT INTO combos VALUES ('c1','Gemini',NULL,'["ag/gemini-3.8-flash-high","ag/gemini-3.8-flash-medium","ag/gemini-3.8-flash-low"]',0,'2026-01-01','2026-01-01');
            INSERT INTO combos VALUES ('c2','Empty',NULL,'[]',0,'2026-01-01','2026-01-01');
            INSERT INTO providerNodes (id,type,name,data) VALUES ('node-1','openai-compatible','Vyce','{"prefix":"vyce","baseUrl":"https://vyceai.com/v1"}');
            INSERT INTO providerNodes (id,type,name,data) VALUES ('node-2','anthropic-compatible','Anth','{"prefix":"anthx"}');
            INSERT INTO providerNodes (id,type,name,data) VALUES ('node-3','custom-embedding','Emb','{"prefix":"embx"}');
            INSERT INTO kv VALUES ('modelAliases','mybot','"gcli/grok-build"');
            INSERT INTO kv VALUES ('modelAliases','objform','{"provider":"ag","model":"gemini-3.8-flash-low"}');
            INSERT INTO kv VALUES ('modelOverrides','fast','{"targetModel":"vyce/gpt-x"}');
            INSERT INTO kv VALUES ('modelOverrides','duplex','{"targetModel":"Gemini"}');
            "#,
        )
        .unwrap();
    }

    // --- parseModel: every prefix shape ---

    #[test]
    fn parse_model_ag_prefix_maps_to_antigravity() {
        let p = parse_model("ag/gemini-3.8-flash-low");
        assert_eq!(p.provider.as_deref(), Some("antigravity"));
        assert_eq!(p.model, "gemini-3.8-flash-low");
        assert!(!p.is_alias);
        assert_eq!(p.provider_alias.as_deref(), Some("ag"));
    }

    #[test]
    fn parse_model_full_provider_id() {
        let p = parse_model("antigravity/gemini-3.8-flash-low");
        assert_eq!(p.provider.as_deref(), Some("antigravity"));
        assert_eq!(p.model, "gemini-3.8-flash-low");
    }

    #[test]
    fn parse_model_xmtp_local_override() {
        let p = parse_model("xmtp/mimo-v2.6");
        // LOCAL_PROVIDER_ALIASES applies on top of the registry (both map to the same id here).
        assert_eq!(p.provider.as_deref(), Some("xiaomi-tokenplan"));
    }

    #[test]
    fn parse_model_model_with_slashes_keeps_first_split() {
        let p = parse_model("openai-compatible-chat-7d35/kaer/laguna-s-2.1");
        assert_eq!(
            p.provider_alias.as_deref(),
            Some("openai-compatible-chat-7d35")
        );
        assert_eq!(p.model, "kaer/laguna-s-2.1");
    }

    #[test]
    fn parse_model_bare_name_is_alias() {
        let p = parse_model("Gemini");
        assert!(p.is_alias);
        assert_eq!(p.provider, None);
        assert_eq!(p.model, "Gemini");
    }

    #[test]
    fn parse_model_empty() {
        assert_eq!(parse_model("").model, "");
        assert_eq!(parse_model("").provider, None);
    }

    // --- alias resolution ---

    #[test]
    fn resolve_model_alias_string_value() {
        let db = test_db();
        seed(&db);
        let r = resolve_model_alias("mybot", &db).unwrap();
        assert_eq!(r.0, "grok-cli"); // gcli -> grok-cli
        assert_eq!(r.1, "grok-build");
    }

    #[test]
    fn resolve_model_alias_object_value() {
        let db = test_db();
        seed(&db);
        let r = resolve_model_alias("objform", &db).unwrap();
        assert_eq!(r.0, "antigravity");
        assert_eq!(r.1, "gemini-3.8-flash-low");
    }

    #[test]
    fn resolve_model_alias_unknown_returns_none() {
        let db = test_db();
        seed(&db);
        assert!(resolve_model_alias("nope", &db).is_none());
    }

    #[test]
    fn resolve_model_alias_builtin_fallback() {
        let db = test_db(); // no kv rows
        let r = resolve_model_alias("grok-build", &db).unwrap();
        assert_eq!(r.0, "grok-cli");
        assert_eq!(r.1, "grok-build");
    }

    // --- combo parsing from JSON column ---

    #[test]
    fn get_combo_models_parses_json_string() {
        let db = test_db();
        seed(&db);
        let models = get_combo_models(&db, "Gemini").unwrap();
        assert_eq!(models.len(), 3);
        assert_eq!(models[0], "ag/gemini-3.8-flash-high");
        assert_eq!(models[2], "ag/gemini-3.8-flash-low");
    }

    #[test]
    fn get_combo_models_none_for_provider_model_format() {
        let db = test_db();
        seed(&db);
        assert!(get_combo_models(&db, "ag/gemini-3.8-flash-low").is_none());
    }

    #[test]
    fn get_combo_models_none_for_unknown_or_empty() {
        let db = test_db();
        seed(&db);
        assert!(get_combo_models(&db, "NotACombo").is_none());
        assert!(get_combo_models(&db, "Empty").is_none()); // models == []
    }

    // --- getModelInfo ---

    #[test]
    fn get_model_info_direct_provider_model() {
        let db = test_db();
        seed(&db);
        let info = get_model_info("ag/gemini-3.8-flash-low", &db);
        assert_eq!(info.provider.as_deref(), Some("antigravity"));
        assert_eq!(info.model, "gemini-3.8-flash-low");
    }

    #[test]
    fn get_model_info_custom_node_prefix() {
        let db = test_db();
        seed(&db);
        let info = get_model_info("vyce/gpt-x", &db);
        assert_eq!(info.provider.as_deref(), Some("node-1"));
        assert_eq!(info.model, "gpt-x");
    }

    #[test]
    fn get_model_info_combo_name_returns_null_provider() {
        let db = test_db();
        seed(&db);
        let info = get_model_info("Gemini", &db);
        assert_eq!(info.provider, None); // combo signal
        assert_eq!(info.model, "Gemini");
    }

    #[test]
    fn get_model_info_alias_resolves() {
        let db = test_db();
        seed(&db);
        let info = get_model_info("mybot", &db);
        assert_eq!(info.provider.as_deref(), Some("grok-cli"));
        assert_eq!(info.model, "grok-build");
    }

    #[test]
    fn get_model_info_studio_hops_and_inference_fallback() {
        let db = test_db();
        seed(&db);
        // studio target "vyce/gpt-x" resolves through the node prefix
        let info = get_model_info("fast", &db);
        assert_eq!(info.provider.as_deref(), Some("node-1"));
        // studio target that is a combo name
        let info2 = get_model_info("duplex", &db);
        assert_eq!(info2.provider, None);
        assert_eq!(info2.model, "Gemini");
        // bare unknown claude model → prefix inference
        let info3 = get_model_info("claude-sonnet-5", &db);
        assert_eq!(info3.provider.as_deref(), Some("anthropic"));
        assert_eq!(info3.model, "claude-sonnet-5");
    }

    // --- misc ---

    #[test]
    fn provider_alias_bidirectional() {
        assert_eq!(resolve_provider_alias("ag"), "antigravity");
        assert_eq!(resolve_provider_alias("antigravity"), "antigravity");
        assert_eq!(
            resolve_provider_alias("unknown-provider"),
            "unknown-provider"
        );
        let inv = provider_id_to_aliases();
        assert!(inv["antigravity"].contains(&"ag"));
    }

    #[test]
    fn reserved_prefixes_and_no_auth() {
        assert!(is_reserved_provider_prefix("ag"));
        assert!(is_reserved_provider_prefix("cf"));
        assert!(!is_reserved_provider_prefix("vyce"));
        assert!(is_no_auth_provider("opencode"));
        assert!(!is_no_auth_provider("antigravity"));
    }
}
