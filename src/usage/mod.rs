//! Ported from /opt/9router/src/lib/usageDb.js → usageRepo.js (SQLite layer).
//!
//! Public surface (subset relevant to usage accounting):
//! - `insert_usage_history`   — port of saveRequestUsage(): dedup check, cost calc,
//!   single-transaction insert into usageHistory + usageDaily rollup + lifetime counter.
//! - `usage_daily` aggregation — port of aggregateEntryToDay(): per-day JSON blob with
//!   byProvider / byModel / byAccount / byApiKey / byEndpoint counters.
//! - `calculate_cost` / `calculate_cost_from_tokens` — port of open-sse/providers/pricing.js
//!   calculateCostFromTokens(): cache-inclusive prompt_tokens convention
//!   (nonCachedInput = input - cached - cache_creation).
//! - `mask_api_key` — port of maskApiKey(): first 8 + "***" + last 4 (<=12 chars → first char + "***").
//! - `token_savings` — cached-token savings: what cached+cache_creation tokens would have
//!   cost at the full input rate minus what they actually cost (cached + cache_creation rate).
//!
//! Schema (matches /opt/9router/src/lib/db/schema.js):
//!   usageHistory(id INTEGER PK AUTOINCREMENT, timestamp TEXT NOT NULL, provider TEXT,
//!     model TEXT, connectionId TEXT, apiKey TEXT, endpoint TEXT,
//!     promptTokens INTEGER DEFAULT 0, completionTokens INTEGER DEFAULT 0,
//!     cost REAL DEFAULT 0, status TEXT, tokens TEXT, meta TEXT)
//!   usageDaily(dateKey TEXT PRIMARY KEY, data TEXT NOT NULL)
//!   _meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)
//!
//! GAPS vs JS original (documented, not ported):
//! - statsEmitter / trackPendingRequest / getActiveRequests / getSparks /
//!   getChartData / getRecentLogs: live-UI concerns (EventEmitter, in-memory rings,
//!   pending-request timers) — not part of the write-path accounting; not ported.
//! - getUsageStats full dashboard rollup (connection-name / api-key-name joins to
//!   connectionsRepo/apiKeysRepo/nodesRepo) — not ported; only daily aggregation here.
//! - pricingRepo / MODEL_PRICING table not ported; cost is caller-supplied or computed
//!   from a `Pricing` struct passed in (rates in $/1M tokens, same shape as JS).
//! - AG_DAYCAP per-connection daily prompt-token auto-disable (touches
//!   connectionsRepo + global limit) — not ported.
//! - API-key usedTokens / sliding-window updates (apiKeysRepo) — not ported.
//! - requestedModel flip (display model vs billed model) is ported as `resolved_model`
//!   in meta, but no live model-alias resolution.
//! - JS writes via a pluggable adapter (better-sqlite3 / cloud); here directly rusqlite.
//! - getLocalDateKey uses server-local time in JS; Rust version takes a chrono Local
//!   date (equivalent semantics).

use chrono::{DateTime, Local, TimeZone, Utc};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::HashMap;


/// Cache-inclusive token accounting, ported from canonicalizeUsage consumers.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Tokens {
    #[serde(default, alias = "input_tokens")]
    pub prompt_tokens: u64,
    #[serde(default, alias = "output_tokens")]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default, alias = "cache_read_input_tokens")]
    pub cache_read_input_tokens: u64,
    #[serde(default)]
    pub cache_creation_input_tokens: u64,
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl Tokens {
    fn cached_total(&self) -> u64 {
        self.cached_tokens + self.cache_read_input_tokens
    }
}

/// Model pricing rates in $/1M tokens (same shape as open-sse pricing entries).
#[derive(Debug, Clone, Copy)]
pub struct Pricing {
    pub input: f64,
    pub output: f64,
    pub cached: Option<f64>,
    pub reasoning: Option<f64>,
    pub cache_creation: Option<f64>,
}

impl Pricing {
    pub const fn new(input: f64, output: f64) -> Self {
        Self {
            input,
            output,
            cached: None,
            reasoning: None,
            cache_creation: None,
        }
    }
}

/// Port of maskApiKey() — keeps the tail so team keys sharing a machine-id
/// prefix never collide on display.
pub fn mask_api_key(key: Option<&str>) -> Option<String> {
    let key = key?;
    if key.is_empty() {
        return None;
    }
    if key.len() <= 12 {
        return Some(format!("{}***", &key[..1]));
    }
    Some(format!("{}***{}", &key[..8], &key[key.len() - 4..]))
}

/// Port of calculateCostFromTokens() — prompt_tokens is cache-inclusive.
pub fn calculate_cost_from_tokens(tokens: &Tokens, pricing: &Pricing) -> f64 {
    let input = tokens.prompt_tokens as f64;
    let cached = tokens.cached_total() as f64;
    let cache_creation = tokens.cache_creation_input_tokens as f64;
    let non_cached_input = (input - cached - cache_creation).max(0.0);

    let mut cost = non_cached_input * (pricing.input / 1_000_000.0);
    if cached > 0.0 {
        cost += cached * (pricing.cached.unwrap_or(pricing.input) / 1_000_000.0);
    }
    cost += (tokens.completion_tokens as f64) * (pricing.output / 1_000_000.0);
    if tokens.reasoning_tokens > 0 {
        cost += (tokens.reasoning_tokens as f64)
            * (pricing.reasoning.unwrap_or(pricing.output) / 1_000_000.0);
    }
    if cache_creation > 0.0 {
        cost += cache_creation * (pricing.cache_creation.unwrap_or(pricing.input) / 1_000_000.0);
    }
    cost
}

/// Cached-token savings: dollars NOT spent because of caching — what the
/// cached + cache_creation tokens would have cost at the full input rate,
/// minus what they actually cost. Negative savings clamp to 0.
pub fn token_savings(tokens: &Tokens, pricing: &Pricing) -> f64 {
    let cached = tokens.cached_total() as f64;
    let creation = tokens.cache_creation_input_tokens as f64;
    if cached + creation <= 0.0 {
        return 0.0;
    }
    let full = (cached + creation) * (pricing.input / 1_000_000.0);
    let actual = cached * (pricing.cached.unwrap_or(pricing.input) / 1_000_000.0)
        + creation * (pricing.cache_creation.unwrap_or(pricing.input) / 1_000_000.0);
    (full - actual).max(0.0)
}

fn local_date_key(ts_ms: i64) -> String {
    let d = Local
        .timestamp_millis_opt(ts_ms)
        .single()
        .unwrap_or_else(Local::now);
    d.format("%Y-%m-%d").to_string()
}

/// One aggregation counter bucket (requests, tokens, cost) — port of addToCounter.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bucket {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub cost: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
}

fn add_to_counter(target: &mut HashMap<String, Bucket>, key: &str, b: &Bucket) {
    let e = target.entry(key.to_string()).or_default();
    e.requests += b.requests;
    e.prompt_tokens += b.prompt_tokens;
    e.completion_tokens += b.completion_tokens;
    e.cached_tokens += b.cached_tokens;
    e.cost += b.cost;
    if let Some(meta) = &b.meta {
        let m = e.meta.get_or_insert_with(Map::new);
        for (k, v) in meta {
            m.insert(k.clone(), v.clone());
        }
    }
}

/// Per-day rollup document stored as JSON in usageDaily.data — port of the
/// aggregateEntryToDay shape.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DailyUsage {
    #[serde(default)]
    pub requests: u64,
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub cached_tokens: u64,
    #[serde(default)]
    pub cost: f64,
    #[serde(default)]
    pub by_provider: HashMap<String, Bucket>,
    #[serde(default)]
    pub by_model: HashMap<String, Bucket>,
    #[serde(default)]
    pub by_account: HashMap<String, Bucket>,
    #[serde(default)]
    pub by_api_key: HashMap<String, Bucket>,
    #[serde(default)]
    pub by_endpoint: HashMap<String, Bucket>,
}

impl DailyUsage {
    /// Port of aggregateEntryToDay(): fold one history entry into the day doc.
    pub fn aggregate_entry(&mut self, e: &UsageEntry, cost: f64) {
        let vals = Bucket {
            requests: 1,
            prompt_tokens: e.tokens.prompt_tokens,
            completion_tokens: e.tokens.completion_tokens,
            cached_tokens: e.tokens.cached_total(),
            cost,
            meta: None,
        };
        self.requests += 1;
        self.prompt_tokens += e.tokens.prompt_tokens;
        self.completion_tokens += e.tokens.completion_tokens;
        self.cached_tokens += e.tokens.cached_total();
        self.cost += cost;

        if let Some(p) = &e.provider {
            add_to_counter(&mut self.by_provider, p, &vals);
        }
        let model_key = match &e.provider {
            Some(p) => format!("{}|{}", e.model, p),
            None => e.model.clone(),
        };
        let mut mm = Map::new();
        mm.insert("rawModel".into(), json!(e.model));
        mm.insert("provider".into(), json!(e.provider));
        mm.insert("resolvedModel".into(), json!(e.resolved_model));
        add_to_counter(
            &mut self.by_model,
            &model_key,
            &Bucket {
                meta: Some(mm),
                ..vals.clone()
            },
        );

        if let Some(conn) = &e.connection_id {
            let mut mm = Map::new();
            mm.insert("rawModel".into(), json!(e.model));
            mm.insert("provider".into(), json!(e.provider));
            add_to_counter(
                &mut self.by_account,
                conn,
                &Bucket {
                    meta: Some(mm),
                    ..vals.clone()
                },
            );
        }

        let ak_key = format!(
            "{}|{}|{}",
            e.api_key.as_deref().unwrap_or("local-no-key"),
            e.model,
            e.provider.as_deref().unwrap_or("unknown")
        );
        let mut mm = Map::new();
        mm.insert("rawModel".into(), json!(e.model));
        mm.insert("provider".into(), json!(e.provider));
        mm.insert("apiKey".into(), json!(e.api_key));
        add_to_counter(
            &mut self.by_api_key,
            &ak_key,
            &Bucket {
                meta: Some(mm),
                ..vals.clone()
            },
        );

        let endpoint = e.endpoint.clone().unwrap_or_else(|| "Unknown".into());
        let ep_key = format!(
            "{}|{}|{}",
            endpoint,
            e.model,
            e.provider.as_deref().unwrap_or("unknown")
        );
        let mut mm = Map::new();
        mm.insert("endpoint".into(), json!(endpoint));
        mm.insert("rawModel".into(), json!(e.model));
        mm.insert("provider".into(), json!(e.provider));
        add_to_counter(
            &mut self.by_endpoint,
            &ep_key,
            &Bucket {
                meta: Some(mm),
                ..vals
            },
        );
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".into())
    }

    pub fn from_json(s: &str) -> Self {
        serde_json::from_str(s).unwrap_or_default()
    }
}

/// One usage-history request entry (mirrors the JS `entry` object).
#[derive(Debug, Clone, Default)]
pub struct UsageEntry {
    pub timestamp: String, // ISO-8601; empty → now
    pub provider: Option<String>,
    pub model: String,
    pub requested_model: Option<String>,
    pub resolved_model: Option<String>,
    pub connection_id: Option<String>,
    pub api_key: Option<String>,
    pub endpoint: Option<String>,
    pub status: Option<String>,
    pub tokens: Tokens,
}

pub struct UsageDb<'a> {
    conn: &'a Connection,
}

/// Schema DDL — matches schema.js column names/types.
pub const SCHEMA_SQL: &str = r#"
CREATE TABLE IF NOT EXISTS usageHistory (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  timestamp TEXT NOT NULL,
  provider TEXT,
  model TEXT,
  connectionId TEXT,
  apiKey TEXT,
  endpoint TEXT,
  promptTokens INTEGER DEFAULT 0,
  completionTokens INTEGER DEFAULT 0,
  cost REAL DEFAULT 0,
  status TEXT,
  tokens TEXT,
  meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_uh_ts ON usageHistory(timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_uh_provider ON usageHistory(provider);
CREATE INDEX IF NOT EXISTS idx_uh_model ON usageHistory(model);
CREATE INDEX IF NOT EXISTS idx_uh_conn ON usageHistory(connectionId);
CREATE TABLE IF NOT EXISTS usageDaily (
  dateKey TEXT PRIMARY KEY,
  data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS _meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"#;

fn stringify_json(v: &Value) -> String {
    v.to_string()
}

impl<'a> UsageDb<'a> {
    pub fn new(conn: &'a Connection) -> Self {
        Self { conn }
    }

    pub fn ensure_schema(&self) -> rusqlite::Result<()> {
        self.conn.execute_batch(SCHEMA_SQL)
    }

    /// Port of saveRequestUsage(): in one transaction —
    /// dedup lookup, history insert, daily rollup, lifetime counter.
    /// Returns (inserted, cost).
    pub fn insert_usage_history(
        &self,
        entry: &mut UsageEntry,
        pricing: Option<&Pricing>,
    ) -> rusqlite::Result<(bool, f64)> {
        if entry.timestamp.is_empty() {
            entry.timestamp =
                Utc::now().to_rfc3339_opts(chrono::format::SecondsFormat::Millis, true);
        }
        let cost = match pricing {
            Some(p) => calculate_cost_from_tokens(&entry.tokens, p),
            None => 0.0,
        };

        // Cost priced from the REAL model; requested_model only changes display.
        let resolved_model = entry.model.clone();
        let has_requested = entry.requested_model.is_some();
        let stored_model = entry
            .requested_model
            .take()
            .unwrap_or_else(|| resolved_model.clone());
        entry.resolved_model = if has_requested {
            Some(resolved_model.clone())
        } else {
            entry.resolved_model.clone()
        };
        entry.model = stored_model;

        let prompt = entry.tokens.prompt_tokens;
        let completion = entry.tokens.completion_tokens;
        let tokens_json = stringify_json(&serde_json::to_value(&entry.tokens).unwrap_or(json!({})));
        let mut meta = Map::new();
        if entry.resolved_model.is_some() {
            meta.insert("resolvedModel".into(), json!(resolved_model));
        }
        let meta_json = stringify_json(&Value::Object(meta));

        let mut inserted = false;
        self.conn.execute_batch("BEGIN IMMEDIATE")?;
        let result = (|| -> rusqlite::Result<()> {
            // Dedup: same timestamp/provider/model/conn/key + token counts.
            let existing: Option<i64> = self
                .conn
                .query_row(
                    "SELECT id FROM usageHistory WHERE timestamp = ?1
                       AND COALESCE(provider,'') = COALESCE(?2,'')
                       AND COALESCE(model,'') = COALESCE(?3,'')
                       AND COALESCE(connectionId,'') = COALESCE(?4,'')
                       AND COALESCE(apiKey,'') = COALESCE(?5,'')
                       AND promptTokens = ?6 AND completionTokens = ?7
                     ORDER BY id DESC LIMIT 1",
                    params![
                        entry.timestamp,
                        entry.provider,
                        entry.model,
                        entry.connection_id,
                        entry.api_key,
                        prompt,
                        completion
                    ],
                    |r| r.get(0),
                )
                .optional()?;
            if let Some(_id) = existing {
                return Ok(());
            }

            self.conn.execute(
                "INSERT INTO usageHistory(timestamp, provider, model, connectionId, apiKey, endpoint, promptTokens, completionTokens, cost, status, tokens, meta)
                 VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)",
                params![
                    entry.timestamp,
                    entry.provider,
                    entry.model,
                    entry.connection_id,
                    entry.api_key,
                    entry.endpoint,
                    prompt,
                    completion,
                    cost,
                    entry.status.clone().unwrap_or_else(|| "ok".into()),
                    tokens_json,
                    meta_json
                ],
            )?;

            // Daily rollup
            let date_key = local_date_key(
                DateTime::parse_from_rfc3339(&entry.timestamp)
                    .map(|d| d.with_timezone(&Utc).timestamp_millis())
                    .unwrap_or_else(|_| Utc::now().timestamp_millis()),
            );
            let day_json: Option<String> = self
                .conn
                .query_row(
                    "SELECT data FROM usageDaily WHERE dateKey = ?1",
                    params![date_key],
                    |r| r.get(0),
                )
                .optional()?;
            let mut day = day_json
                .map(|s| DailyUsage::from_json(&s))
                .unwrap_or_default();
            day.aggregate_entry(entry, cost);
            self.conn.execute(
                "INSERT INTO usageDaily(dateKey, data) VALUES(?1, ?2)
                 ON CONFLICT(dateKey) DO UPDATE SET data = excluded.data",
                params![date_key, day.to_json()],
            )?;

            // Lifetime counter
            let cur: Option<String> = self
                .conn
                .query_row(
                    "SELECT value FROM _meta WHERE key = 'totalRequestsLifetime'",
                    [],
                    |r| r.get(0),
                )
                .optional()?;
            let next: i64 = cur.and_then(|v| v.parse().ok()).unwrap_or(0) + 1;
            self.conn.execute(
                "INSERT INTO _meta(key, value) VALUES('totalRequestsLifetime', ?1)
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                params![next.to_string()],
            )?;
            inserted = true;
            Ok(())
        })();

        match result {
            Ok(()) => self.conn.execute_batch("COMMIT")?,
            Err(e) => {
                let _ = self.conn.execute_batch("ROLLBACK");
                return Err(e);
            }
        }
        Ok((inserted, cost))
    }

    /// Port of getUsageHistory() (subset of filters).
    pub fn get_usage_history(
        &self,
        provider: Option<&str>,
        model: Option<&str>,
        api_key: Option<&str>,
    ) -> rusqlite::Result<Vec<Value>> {
        let mut sql = String::from(
            "SELECT timestamp, provider, model, connectionId, apiKey, endpoint, cost, status, tokens, meta FROM usageHistory",
        );
        let mut conds: Vec<String> = Vec::new();
        let mut bind: Vec<String> = Vec::new();
        if let Some(p) = provider {
            conds.push("provider = ?".into());
            bind.push(p.into());
        }
        if let Some(m) = model {
            conds.push("model = ?".into());
            bind.push(m.into());
        }
        if let Some(k) = api_key {
            conds.push("apiKey = ?".into());
            bind.push(k.into());
        }
        if !conds.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&conds.join(" AND "));
        }
        sql.push_str(" ORDER BY id ASC");
        let mut stmt = self.conn.prepare(&sql)?;
        let mut rows = stmt.query(rusqlite::params_from_iter(bind.iter()))?;
        let mut out = Vec::new();
        while let Some(r) = rows.next()? {
            let raw_key: Option<String> = r.get("apiKey")?;
            let tokens_raw: Option<String> = r.get("tokens")?;
            let meta_raw: Option<String> = r.get("meta")?;
            let resolved = meta_raw
                .as_deref()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .and_then(|v| v.get("resolvedModel").cloned())
                .filter(|v| !v.is_null());
            out.push(json!({
                "timestamp": r.get::<_, Option<String>>("timestamp")?,
                "provider": r.get::<_, Option<String>>("provider")?,
                "model": r.get::<_, Option<String>>("model")?,
                "connectionId": r.get::<_, Option<String>>("connectionId")?,
                "apiKeyMasked": mask_api_key(raw_key.as_deref()),
                "endpoint": r.get::<_, Option<String>>("endpoint")?,
                "cost": r.get::<_, Option<f64>>("cost")?,
                "status": r.get::<_, Option<String>>("status")?,
                "tokens": tokens_raw
                    .and_then(|s| serde_json::from_str::<Value>(&s).ok())
                    .unwrap_or_else(|| json!({})),
                "resolvedModel": resolved,
            }));
        }
        Ok(out)
    }

    /// Load a day rollup by dateKey ("YYYY-MM-DD").
    pub fn get_usage_daily(&self, date_key: &str) -> rusqlite::Result<Option<DailyUsage>> {
        let data: Option<String> = self
            .conn
            .query_row(
                "SELECT data FROM usageDaily WHERE dateKey = ?1",
                params![date_key],
                |r| r.get(0),
            )
            .optional()?;
        Ok(data.map(|s| DailyUsage::from_json(&s)))
    }

    pub fn lifetime_requests(&self) -> rusqlite::Result<i64> {
        Ok(self
            .conn
            .query_row(
                "SELECT value FROM _meta WHERE key = 'totalRequestsLifetime'",
                [],
                |r| r.get::<_, String>(0),
            )
            .optional()?
            .and_then(|v| v.parse().ok())
            .unwrap_or(0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pricing() -> Pricing {
        Pricing {
            cached: Some(0.5),
            reasoning: Some(25.0),
            cache_creation: Some(6.25),
            ..Pricing::new(5.0, 25.0)
        }
    }

    fn mem_db() -> UsageDb<'static> {
        // Leak a Connection per test — simple, isolated, fine for unit tests.
        let conn = Box::leak(Box::new(Connection::open_in_memory().unwrap()));
        let db = UsageDb::new(conn);
        db.ensure_schema().unwrap();
        db
    }

    // 1. Masking: normal key keeps head 8 + tail 4.
    #[test]
    fn test_mask_api_key_normal() {
        let key = "sk-abcdefgh12345678";
        assert_eq!(mask_api_key(Some(key)).unwrap(), "sk-abcde***5678");
    }

    // 2. Masking: short / empty / None.
    #[test]
    fn test_mask_api_key_edge_cases() {
        assert_eq!(mask_api_key(Some("shortkey12")).unwrap(), "s***");
        assert_eq!(mask_api_key(Some("a")).unwrap(), "a***");
        assert_eq!(mask_api_key(Some("")), None);
        assert_eq!(mask_api_key(None), None);
    }

    // 3. Cost calc: cache-inclusive prompt tokens, cached at lower rate.
    #[test]
    fn test_cost_calc_cache_inclusive() {
        let t = Tokens {
            prompt_tokens: 1_000_000,
            completion_tokens: 100_000,
            cached_tokens: 400_000,
            ..Default::default()
        };
        let p = pricing();
        // nonCached = 600k * 5 = $3.0; cached 400k * 0.5 = $0.2; out 100k * 25 = $2.5
        let c = calculate_cost_from_tokens(&t, &p);
        assert!((c - 5.7).abs() < 1e-9, "got {c}");
    }

    // 4. Cost calc: cache_creation subtracted from input and charged at its own rate.
    #[test]
    fn test_cost_calc_cache_creation_and_reasoning() {
        let t = Tokens {
            prompt_tokens: 1_000_000,
            completion_tokens: 0,
            cache_creation_input_tokens: 200_000,
            reasoning_tokens: 100_000,
            ..Default::default()
        };
        let p = pricing();
        // nonCached 800k*5=4.0 + creation 200k*6.25=1.25 + reasoning 100k*25=2.5
        let c = calculate_cost_from_tokens(&t, &p);
        assert!((c - 7.75).abs() < 1e-9, "got {c}");
    }

    // 5. Token savings: cached tokens billed at cached rate instead of input rate.
    #[test]
    fn test_token_savings() {
        let t = Tokens {
            prompt_tokens: 1_000_000,
            cached_tokens: 500_000,
            ..Default::default()
        };
        let p = pricing();
        // 500k would cost 500k*5=$2.5 at input rate; actual 500k*0.5=$0.25
        let s = token_savings(&t, &p);
        assert!((s - 2.25).abs() < 1e-9, "got {s}");
        // No cached tokens → no savings.
        assert_eq!(token_savings(&Tokens::default(), &p), 0.0);
    }

    // 6. Daily aggregation grouping: provider/model/apiKey/endpoint keys.
    #[test]
    fn test_daily_aggregation_grouping() {
        let mut day = DailyUsage::default();
        let e1 = UsageEntry {
            model: "claude-sonnet-4".into(),
            provider: Some("anthropic".into()),
            connection_id: Some("conn-1".into()),
            api_key: Some("sk-abcdefgh12345678".into()),
            endpoint: Some("/v1/messages".into()),
            tokens: Tokens {
                prompt_tokens: 100,
                completion_tokens: 50,
                cached_tokens: 10,
                ..Default::default()
            },
            ..Default::default()
        };
        let e2 = UsageEntry {
            model: "gpt-5".into(),
            provider: Some("openai".into()),
            tokens: Tokens {
                prompt_tokens: 200,
                completion_tokens: 10,
                ..Default::default()
            },
            ..Default::default()
        };
        day.aggregate_entry(&e1, 0.01);
        day.aggregate_entry(&e2, 0.02);

        assert_eq!(day.requests, 2);
        assert_eq!(day.prompt_tokens, 300);
        assert_eq!(day.completion_tokens, 60);
        assert!((day.cost - 0.03).abs() < 1e-12);

        assert!(day.by_provider.contains_key("anthropic"));
        assert!(day.by_model.contains_key("claude-sonnet-4|anthropic"));
        assert!(day.by_model.contains_key("gpt-5|openai"));
        assert!(day.by_account.contains_key("conn-1"));
        let ak = day
            .by_api_key
            .get("sk-abcdefgh12345678|claude-sonnet-4|anthropic")
            .unwrap();
        assert_eq!(ak.requests, 1);
        assert!(
            day.by_endpoint
                .contains_key("/v1/messages|claude-sonnet-4|anthropic")
        );
        // Entry without endpoint falls back to "Unknown".
        assert!(day.by_endpoint.contains_key("Unknown|gpt-5|openai"));
    }

    // 7. Daily aggregation: repeat entries accumulate in the same bucket.
    #[test]
    fn test_daily_aggregation_accumulates() {
        let mut day = DailyUsage::default();
        let e = UsageEntry {
            model: "gpt-5".into(),
            provider: Some("openai".into()),
            tokens: Tokens {
                prompt_tokens: 10,
                completion_tokens: 5,
                ..Default::default()
            },
            ..Default::default()
        };
        for _ in 0..3 {
            day.aggregate_entry(&e, 0.001);
        }
        let b = &day.by_model["gpt-5|openai"];
        assert_eq!(b.requests, 3);
        assert_eq!(b.prompt_tokens, 30);
        assert_eq!(b.completion_tokens, 15);
        assert!((b.cost - 0.003).abs() < 1e-15);
    }

    // 8. JSON token serialization round-trip incl. aliases (input_tokens / output_tokens).
    #[test]
    fn test_json_token_serialization() {
        let t = Tokens {
            prompt_tokens: 42,
            completion_tokens: 7,
            cached_tokens: 3,
            cache_read_input_tokens: 4,
            cache_creation_input_tokens: 5,
            reasoning_tokens: 6,
        };
        let s = serde_json::to_string(&t).unwrap();
        assert!(s.contains("\"prompt_tokens\":42"));
        let t2: Tokens = serde_json::from_str(&s).unwrap();
        assert_eq!(t, t2);
        // Aliases from upstream payloads.
        let aliased: Tokens = serde_json::from_str(
            r#"{"input_tokens":10,"output_tokens":2,"cache_read_input_tokens":1}"#,
        )
        .unwrap();
        assert_eq!(aliased.prompt_tokens, 10);
        assert_eq!(aliased.completion_tokens, 2);
        assert_eq!(aliased.cached_total(), 1);
        // DailyUsage JSON round-trip (usageDaily.data blob).
        let mut day = DailyUsage::default();
        day.aggregate_entry(
            &UsageEntry {
                model: "m".into(),
                tokens: aliased,
                ..Default::default()
            },
            0.5,
        );
        let rt = DailyUsage::from_json(&day.to_json());
        assert_eq!(rt.requests, 1);
        assert_eq!(rt.prompt_tokens, 10);
    }

    // 9. Insert + dedup: identical entry inserted twice counts once; lifetime counter.
    #[test]
    fn test_insert_and_dedup_and_lifetime() {
        let db = mem_db();
        let mut e = UsageEntry {
            timestamp: "2026-11-27T01:02:03.000Z".into(),
            model: "gpt-5".into(),
            provider: Some("openai".into()),
            connection_id: Some("c1".into()),
            api_key: Some("sk-abcdefgh12345678".into()),
            tokens: Tokens {
                prompt_tokens: 100,
                completion_tokens: 20,
                ..Default::default()
            },
            ..Default::default()
        };
        let p = Pricing::new(1.0, 2.0);
        let (ins1, cost1) = db.insert_usage_history(&mut e, Some(&p)).unwrap();
        assert!(ins1);
        assert!((cost1 - (100.0 * 1.0 + 20.0 * 2.0) / 1e6).abs() < 1e-15);
        let (ins2, _) = db.insert_usage_history(&mut e, Some(&p)).unwrap();
        assert!(!ins2, "duplicate must be skipped");
        assert_eq!(db.lifetime_requests().unwrap(), 1);

        let day = db.get_usage_daily("2026-11-27").unwrap().unwrap();
        assert_eq!(day.requests, 1);
        assert_eq!(day.prompt_tokens, 100);

        let hist = db
            .get_usage_history(Some("openai"), None, Some("sk-abcdefgh12345678"))
            .unwrap();
        assert_eq!(hist.len(), 1);
        assert_eq!(hist[0]["apiKeyMasked"], "sk-abcde***5678");
        assert_eq!(hist[0]["status"], "ok");
    }

    // 10. requestedModel flip: billed on real model, resolvedModel recorded in meta.
    #[test]
    fn test_requested_model_flip() {
        let db = mem_db();
        let mut e = UsageEntry {
            timestamp: "2026-11-27T05:00:00.000Z".into(),
            model: "claude-sonnet-4-6".into(),
            requested_model: Some("alias-claude".into()),
            tokens: Tokens {
                completion_tokens: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let p = pricing();
        db.insert_usage_history(&mut e, Some(&p)).unwrap();
        let hist = db.get_usage_history(None, None, None).unwrap();
        assert_eq!(hist[0]["model"], "alias-claude");
        assert_eq!(hist[0]["resolvedModel"], "claude-sonnet-4-6");
        // Cost billed at the REAL model rate even though stored model is the alias.
        let day = db.get_usage_daily("2026-11-27").unwrap().unwrap();
        assert!((day.cost - 25.0 / 1e6).abs() < 1e-12);
    }

    // 11. Meta/transaction safety: failure mid-transaction leaves no partial state.
    #[test]
    fn test_no_partial_state_without_schema() {
        let conn = Box::leak(Box::new(Connection::open_in_memory().unwrap()));
        let db = UsageDb::new(conn); // no ensure_schema → insert fails cleanly
        let mut e = UsageEntry {
            model: "m".into(),
            ..Default::default()
        };
        assert!(db.insert_usage_history(&mut e, None).is_err());
    }
}
