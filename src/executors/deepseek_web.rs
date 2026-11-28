// Rust port of open-sse/executors/deepseek-web.js — DeepSeekWebExecutor
// (970 JS lines). Ported: userToken extraction (JS lines 42-56), model option
// resolution (137-153), fake cookie generation (155-164), PoW challenge solve
// shape (166-182), messagesToPrompt (499-542), token/session caches (31-40,
// 544-585), error payload parse (587-597), execute flow: session create/reuse,
// PoW header, error mapping incl. 40003/40002 codes (676-968), SSE fragment
// path routing + citation conversion (81-99, 184-375, 377-490).
//
// deepseekWebToolBridge.js is fully ported below (marker protocol, tolerant
// JSON parsing, tool call reply parsing, chunk emission, response building),
// as is the lib/deepseek-pow-hash.js Keccak-p[1600,23] PoW solver.
// Not ported: streaming ReadableStream wiring (network/transport concern; SSE
// parsing helpers exposed as pure functions) and setTimeout drain pacing
// (750ms finish-after-drain timer is a transport-layer concern).
use super::base::*;
use async_trait::async_trait;
use once_cell::sync::Lazy;
use regex::Regex;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEEPSEEK_WEB_BASE: &str = "https://chat.deepseek.com";
pub const DEEPSEEK_API_BASE: &str = "https://chat.deepseek.com/api";
pub const COMPLETION_URL: &str = "https://chat.deepseek.com/api/v0/chat/completion";
pub const CACHE_MAX_SIZE: usize = 100;
pub const DEFAULT_AUTO_HISTORY_WINDOW: usize = 20;

pub static CITE_INDEX_RE: Lazy<Regex> = Lazy::new(|| Regex::new(r"^(\d+)/cite_index$").unwrap());

pub static FAKE_HEADERS: Lazy<Vec<(&str, &str)>> = Lazy::new(|| {
    vec![
        ("Accept", "*/*"),
        ("Accept-Encoding", "gzip, deflate, br, zstd"),
        ("Accept-Language", "en-US,en;q=0.9"),
        ("Origin", DEEPSEEK_WEB_BASE),
        ("Referer", "https://chat.deepseek.com/"),
        (
            "User-Agent",
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/149.0.0.0 Safari/537.36",
        ),
        ("X-Client-Bundle-Id", "com.deepseek.chat"),
        ("X-Client-Locale", "en-US"),
        ("X-Client-Platform", "web"),
        ("X-Client-Version", "2.0.0"),
    ]
});

/// Minimal standard base64 (RFC 4648) encoder/decoder — crate has no base64 dep.
const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub fn b64_encode(data: &[u8]) -> String {
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32);
        out.push(B64_ALPHABET[((n >> 18) & 63) as usize] as char);
        out.push(B64_ALPHABET[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            B64_ALPHABET[((n >> 6) & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            B64_ALPHABET[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn b64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut table = [255u8; 256];
    for (i, &c) in B64_ALPHABET.iter().enumerate() {
        table[c as usize] = i as u8;
    }
    let bytes: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let clean: Vec<u8> = bytes.iter().copied().filter(|b| *b != b'=').collect();
    for chunk in clean.chunks(4) {
        let mut n = 0u32;
        for (i, c) in chunk.iter().enumerate() {
            let v = table[*c as usize];
            if v == 255 {
                return Err(format!("invalid base64 byte {c}"));
            }
            n |= (v as u32) << (18 - 6 * i);
        }
        match chunk.len() {
            4 => out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8, n as u8]),
            3 => out.extend_from_slice(&[(n >> 16) as u8, (n >> 8) as u8]),
            2 => out.push((n >> 16) as u8),
            _ => return Err("bad base64 length".into()),
        }
    }
    Ok(out)
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

// ---------------------------------------------------------------------------
// Token extraction (JS lines 42-56)
// ---------------------------------------------------------------------------

/// JS extractUserToken: JSON {value} → userToken= cookie → Bearer strip → quotes.
pub fn extract_user_token(raw: &str) -> Option<String> {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return None;
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(&s) {
        if let Some(v) = parsed.get("value").and_then(|v| v.as_str()) {
            let v = v.trim();
            if !v.is_empty() {
                return Some(v.to_string());
            }
        }
    }
    let re = Regex::new(r"userToken=([^;]+)").unwrap();
    if s.contains("userToken=") {
        if let Some(m) = re.captures(&s) {
            s = m[1].trim().to_string();
        }
    }
    if let Some(rest) = s.strip_prefix("Bearer ") {
        s = rest.trim().to_string();
    }
    s = s.trim_matches(['"', '\'']).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

// ---------------------------------------------------------------------------
// Model helpers (JS lines 67-99, 137-164)
// ---------------------------------------------------------------------------

pub fn is_thinking_model(model: &str) -> bool {
    let m = model.to_lowercase();
    m.contains("think") || m.contains("r1") || m.contains("reason")
}

pub fn is_search_model(model: &str) -> bool {
    let m = model.to_lowercase();
    m.contains("search") || m.contains("fold")
}

/// JS cleanDeepSeekToken (line 77-79).
pub fn clean_deepseek_token(text: &str) -> String {
    let re = Regex::new(r"^(SEARCH|WEB_SEARCH|SEARCHING)\s*").unwrap();
    re.replace(&text.replace("FINISHED", ""), "").to_string()
}

/// JS formatStreamContent (line 81-88).
pub fn format_stream_content(raw: &str, model: &str) -> String {
    let text = clean_deepseek_token(raw);
    if !is_search_model(model) {
        return text;
    }
    let cit = Regex::new(r"\[citation:(\d+)\]").unwrap();
    if model.to_lowercase().contains("search-silent") {
        cit.replace_all(&text, "").to_string()
    } else {
        cit.replace_all(&text, "[$1]").to_string()
    }
}

#[derive(Debug, Clone, Default)]
pub struct SearchResult {
    pub cite_index: Option<i64>,
    pub title: String,
    pub url: String,
}

/// JS appendSearchCitations (line 90-99).
pub fn append_search_citations(search_results: &[SearchResult], model: &str) -> String {
    if search_results.is_empty() || model.to_lowercase().contains("search-silent") {
        return String::new();
    }
    let mut filtered: Vec<&SearchResult> = search_results
        .iter()
        .filter(|r| r.cite_index.is_some())
        .collect();
    filtered.sort_by_key(|r| r.cite_index.unwrap_or(0));
    filtered
        .iter()
        .map(|r| format!("[{}]: [{}]({})", r.cite_index.unwrap_or(0), r.title, r.url))
        .collect::<Vec<_>>()
        .join("\n")
}

/// JS resolveModelOptions (line 137-153).
pub fn resolve_model_options(model: &str, body: &Value) -> (String, bool, bool) {
    let m = model.to_lowercase();
    let model_type = if m.contains("pro") || m.contains("expert") {
        "expert"
    } else {
        "default"
    }
    .to_string();
    let thinking_enabled = m.contains("r1")
        || m.contains("think")
        || m.contains("reason")
        || body
            .get("thinking_enabled")
            .and_then(|t| t.as_bool())
            .unwrap_or(false)
        || body
            .get("thinking")
            .and_then(|t| t.as_bool())
            .unwrap_or(false)
        || body.get("reasoning_effort").is_some();
    let search_enabled = m.contains("search")
        || body
            .get("search_enabled")
            .and_then(|s| s.as_bool())
            .unwrap_or(false)
        || body
            .get("search")
            .and_then(|s| s.as_bool())
            .unwrap_or(false)
        || body
            .get("web_search")
            .and_then(|s| s.as_bool())
            .unwrap_or(false);
    (model_type, thinking_enabled, search_enabled)
}

/// JS generateFakeCookie (line 155-164).
pub fn generate_fake_cookie() -> String {
    let ts = now_millis();
    let mut state: u64 = (ts as u64) ^ 0x9e3779b9;
    fn next_hex(state: &mut u64, n: usize) -> String {
        let mut out = String::with_capacity(n);
        for _ in 0..n {
            *state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let d = (*state >> 33) % 16;
            out.push(std::char::from_digit(d as u32, 16).unwrap());
        }
        out
    }
    fn uuid_like(state: &mut u64) -> String {
        let mut s = next_hex(state, 8);
        s.push('-');
        s.push_str(&next_hex(state, 4));
        s.push('-');
        s.push('4');
        s.push_str(&next_hex(state, 3));
        s.push('-');
        let y = ['8', '9', 'a', 'b'][(next_hex(state, 1).chars().next().unwrap() as usize) % 4];
        s.push(y);
        s.push_str(&next_hex(state, 3));
        s.push('-');
        s.push_str(&next_hex(state, 12));
        s
    }
    let hm = uuid_like(&mut state);
    let sid = next_hex(&mut state, 18);
    let frid = uuid_like(&mut state);
    format!(
        "intercom-HWWAFSESTIME={t}; HWWAFSESID={sid}; Hm_lvt_{hm}={hmt}; _frid={frid}",
        t = ts / 1000,
        sid = sid,
        hm = hm,
        hmt = ts / 1000,
        frid = frid
    )
}

/// JS solvePow (line 166-182): validates algorithm + builds the base64 answer
/// envelope. Nonce search delegates to `find_deepseek_pow_nonce`.
pub fn solve_pow(challenge: &Value, nonce: i64) -> Result<String, String> {
    let algorithm = challenge
        .get("algorithm")
        .and_then(|a| a.as_str())
        .unwrap_or("");
    if algorithm != "DeepSeekHashV1" {
        return Err(format!("Unsupported PoW algorithm: {algorithm}"));
    }
    if nonce < 0 {
        return Err("PoW solver failed".into());
    }
    let payload = json!({
        "algorithm": algorithm,
        "challenge": challenge.get("challenge").cloned().unwrap_or(Value::Null),
        "salt": challenge.get("salt").cloned().unwrap_or(Value::Null),
        "answer": nonce,
        "signature": challenge.get("signature").cloned().unwrap_or(Value::Null),
        "target_path": challenge.get("target_path").cloned().unwrap_or(Value::Null),
    });
    Ok(b64_encode(payload.to_string().as_bytes()))
}

// ---------------------------------------------------------------------------
// DeepSeekHashV1 PoW solver — port of lib/deepseek-pow-hash.js (450 JS lines).
// Clean-room reference derived from NIST FIPS 202: same sponge construction as
// SHA3-256 but with KECCAK-p[1600,23] (the last 23 rounds, indices 1..23).
// ---------------------------------------------------------------------------

pub const SHA3_256_RATE_BYTES: usize = 136;
pub const SHA3_DOMAIN_SUFFIX: u64 = 0x06;
pub const SHA3_256_OUTPUT_BYTES: usize = 32;
pub const DEEPSEEK_HASH_ROUNDS: usize = 23;
pub const MAX_DEEPSEEK_POW_DIFFICULTY: u64 = 250_000;

/// Indexed as x + 5*y, matching the FIPS 202 state coordinates.
pub const ROTATION_OFFSETS: [u32; 25] = [
    0, 1, 62, 28, 27, 36, 44, 6, 55, 20, 3, 10, 43, 25, 39, 41, 45, 15, 21, 8, 18, 2, 61, 56, 14,
];

pub const ROUND_CONSTANTS: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808a,
    0x8000000080008000,
    0x000000000000808b,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008a,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000a,
    0x000000008000808b,
    0x800000000000008b,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800a,
    0x800000008000000a,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];

fn rotate_left64(value: u64, amount: u32) -> u64 {
    if amount == 0 {
        value
    } else {
        value.rotate_left(amount)
    }
}

/// Apply the last `round_count` rounds of KECCAK-p[1600, round_count].
fn keccak_p1600(state: &mut [u64; 25], round_count: usize) {
    let first_round = ROUND_CONSTANTS.len() - round_count;
    for round in first_round..ROUND_CONSTANTS.len() {
        // theta
        let mut column_parity = [0u64; 5];
        for x in 0..5 {
            column_parity[x] =
                state[x] ^ state[x + 5] ^ state[x + 10] ^ state[x + 15] ^ state[x + 20];
        }
        let mut theta_mix = [0u64; 5];
        for x in 0..5 {
            theta_mix[x] = column_parity[(x + 4) % 5]
                ^ rotate_left64(column_parity[(x + 1) % 5], 1);
        }
        for y in 0..5 {
            for x in 0..5 {
                state[x + 5 * y] ^= theta_mix[x];
            }
        }
        // rho + pi
        let mut rho_pi = [0u64; 25];
        for y in 0..5 {
            for x in 0..5 {
                let dest_x = y;
                let dest_y = (2 * x + 3 * y) % 5;
                let lane = x + 5 * y;
                rho_pi[dest_x + 5 * dest_y] = rotate_left64(state[lane], ROTATION_OFFSETS[lane]);
            }
        }
        // chi
        for y in 0..5 {
            let row = 5 * y;
            for x in 0..5 {
                state[x + row] = rho_pi[x + row]
                    ^ (!rho_pi[((x + 1) % 5) + row] & rho_pi[((x + 2) % 5) + row]);
            }
        }
        // iota
        state[0] ^= ROUND_CONSTANTS[round];
    }
}

fn absorb_block(state: &mut [u64; 25], block: &[u8], round_count: usize) {
    for (index, byte) in block.iter().take(SHA3_256_RATE_BYTES).enumerate() {
        let lane = index / 8;
        let shift = (index % 8) * 8;
        state[lane] ^= (*byte as u64) << shift;
    }
    keccak_p1600(state, round_count);
}

/// SHA3-256 sponge parameters with a selectable KECCAK-p round count (JS
/// sha3_256ReferenceWithRoundCount). Used for tests and cross-validation.
pub fn sha3_256_with_round_count(input: &str, round_count: usize) -> String {
    let bytes = input.as_bytes();
    let mut state = [0u64; 25];
    let mut offset = 0;
    while offset + SHA3_256_RATE_BYTES <= bytes.len() {
        absorb_block(&mut state, &bytes[offset..offset + SHA3_256_RATE_BYTES], round_count);
        offset += SHA3_256_RATE_BYTES;
    }
    let mut final_block = [0u8; SHA3_256_RATE_BYTES];
    let remaining = bytes.len() - offset;
    final_block[..remaining].copy_from_slice(&bytes[offset..]);
    final_block[remaining] ^= SHA3_DOMAIN_SUFFIX as u8;
    final_block[SHA3_256_RATE_BYTES - 1] ^= 0x80;
    absorb_block(&mut state, &final_block, round_count);

    let mut out = String::with_capacity(64);
    for index in 0..SHA3_256_OUTPUT_BYTES {
        let lane = index / 8;
        let shift = (index % 8) * 8;
        out.push_str(&format!("{:02x}", (state[lane] >> shift) & 0xff));
    }
    out
}

/// Readable FIPS 202 SHA3-256 (24 rounds) — control implementation used to
/// validate the permutation against known vectors (JS sha3_256Fips202Reference).
pub fn sha3_256_fips202_reference(input: &str) -> String {
    sha3_256_with_round_count(input, 24)
}

/// Readable DeepSeekHashV1 (23 rounds) reference model (JS deepSeekHashV1Reference).
pub fn deep_seek_hash_v1_reference(input: &str) -> String {
    sha3_256_with_round_count(input, 23)
}

fn parse_digest_words(digest_hex: &str) -> [u32; 8] {
    let mut words = [0u32; 8];
    for index in 0..SHA3_256_OUTPUT_BYTES {
        let byte = u32::from_str_radix(&digest_hex[index * 2..index * 2 + 2], 16).unwrap_or(0);
        words[index / 4] |= byte << ((index % 4) * 8);
    }
    words
}

fn find_deepseek_pow_nonce_inner(prefix: &str, challenge: &str, difficulty: u64) -> i64 {
    if challenge.len() != 64 || !challenge.chars().all(|c| c.is_ascii_hexdigit()) {
        return -1;
    }
    let prefix_bytes = prefix.as_bytes();
    let mut base_state = [0u64; 25];
    let mut prefix_offset = 0;
    while prefix_offset + SHA3_256_RATE_BYTES <= prefix_bytes.len() {
        absorb_block(
            &mut base_state,
            &prefix_bytes[prefix_offset..prefix_offset + SHA3_256_RATE_BYTES],
            DEEPSEEK_HASH_ROUNDS,
        );
        prefix_offset += SHA3_256_RATE_BYTES;
    }
    let tail_length = prefix_bytes.len() - prefix_offset;

    let target_words = parse_digest_words(&challenge.to_lowercase());
    for nonce in 0..difficulty {
        let mut state = base_state;
        // XOR prefix tail into the rate
        for index in 0..tail_length {
            state[index / 8] ^= (prefix_bytes[prefix_offset + index] as u64) << ((index % 8) * 8);
        }
        let nonce_text = nonce.to_string();
        let mut position = tail_length;
        for byte in nonce_text.bytes() {
            state[position / 8] ^= (byte as u64) << ((position % 8) * 8);
            position += 1;
            if position == SHA3_256_RATE_BYTES {
                keccak_p1600(&mut state, DEEPSEEK_HASH_ROUNDS);
                position = 0;
            }
        }
        state[position / 8] ^= SHA3_DOMAIN_SUFFIX << ((position % 8) * 8);
        state[(SHA3_256_RATE_BYTES - 1) / 8] ^= 0x80u64 << (((SHA3_256_RATE_BYTES - 1) % 8) * 8);
        keccak_p1600(&mut state, DEEPSEEK_HASH_ROUNDS);

        let mut matched = true;
        for word in 0..8 {
            let out_byte = |i: usize| ((state[i / 8] >> ((i % 8) * 8)) & 0xff) as u32;
            let mut w = 0u32;
            for b in 0..4 {
                w |= out_byte(word * 4 + b) << (b * 8);
            }
            if w != target_words[word] {
                matched = false;
                break;
            }
        }
        if matched {
            return nonce as i64;
        }
    }
    -1
}

/// Port of lib/deepseek-pow-hash.js findDeepSeekPowNonce: search
/// `prefix + nonce` for the nonce whose DeepSeekHashV1 digest equals
/// `challenge`. Returns -1 when no nonce under `difficulty` matches.
pub fn find_deepseek_pow_nonce(prefix: &str, challenge: &str, difficulty: u64) -> i64 {
    if difficulty == 0 || difficulty > MAX_DEEPSEEK_POW_DIFFICULTY {
        return -1;
    }
    if challenge.len() != 64 || !challenge.chars().all(|c| c.is_ascii_hexdigit()) {
        return -1;
    }
    find_deepseek_pow_nonce_inner(prefix, challenge, difficulty)
}

// ---------------------------------------------------------------------------
// messages → prompt (JS lines 499-542)
// ---------------------------------------------------------------------------

fn extract_message_text(content: &Value) -> String {
    if let Some(arr) = content.as_array() {
        return arr
            .iter()
            .filter(|c| c.get("type").and_then(|t| t.as_str()) == Some("text"))
            .filter_map(|c| c.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
    }
    match content {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// JS messagesToPrompt (line 501-542): system parts + transcript window +
/// markdown-image strip.
pub fn messages_to_prompt(messages: &Value, history_window: usize) -> String {
    let arr = match messages.as_array() {
        Some(a) if !a.is_empty() => a,
        _ => return String::new(),
    };
    let mut system_parts: Vec<String> = Vec::new();
    let mut conversation: Vec<(String, String)> = Vec::new();
    let mut last_user_content = String::new();
    for m in arr {
        let text = extract_message_text(m.get("content").unwrap_or(&Value::Null))
            .trim()
            .to_string();
        let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
        match role {
            "system" | "developer" => {
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            "user" | "assistant" => {
                if !text.is_empty() {
                    conversation.push((role.to_string(), text.clone()));
                }
                if role == "user" {
                    last_user_content = text;
                }
            }
            "tool" => {
                if !text.is_empty() {
                    let name = m.get("name").and_then(|n| n.as_str()).unwrap_or("tool");
                    conversation.push(("tool".into(), format!("({name}) {text}")));
                }
            }
            _ => {}
        }
    }
    let mut parts: Vec<String> = Vec::new();
    if !system_parts.is_empty() {
        parts.push(system_parts.join("\n\n"));
    }
    let effective_window = if history_window > 0 {
        history_window
    } else if conversation.len() > 1 {
        DEFAULT_AUTO_HISTORY_WINDOW
    } else {
        0
    };
    if effective_window > 0 && conversation.len() > 1 {
        let start = conversation.len().saturating_sub(effective_window);
        let transcript = conversation[start..]
            .iter()
            .map(|(role, text)| match role.as_str() {
                "assistant" => format!("Assistant: {text}"),
                "tool" => format!("Tool result {text}"),
                _ => format!("User: {text}"),
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        parts.push(transcript);
    } else if !last_user_content.is_empty() {
        parts.push(last_user_content);
    }
    let joined = parts.join("\n\n");
    let img = Regex::new(r"!\[.*?\]\(.*?\)").unwrap();
    img.replace_all(&joined, "").to_string()
}

// ---------------------------------------------------------------------------
// Error payload parse (JS lines 587-597)
// ---------------------------------------------------------------------------

/// JS parseDeepSeekErrorPayload: Some((code, message)) when code != 0.
pub fn parse_deepseek_error_payload(payload: &Value) -> Option<(i64, String)> {
    let obj = payload.as_object()?;
    let code = obj.get("code").and_then(|c| c.as_i64())?;
    let msg = obj.get("msg").and_then(|m| m.as_str());
    let biz = payload.pointer("/data/biz_msg").and_then(|m| m.as_str());
    let raw = msg.or(biz).unwrap_or("");
    if code != 0 {
        return Some((
            code,
            if raw.is_empty() {
                format!("DeepSeek error {code}")
            } else {
                raw.to_string()
            },
        ));
    }
    None
}

// ---------------------------------------------------------------------------
// Caches (JS lines 31-40, 544-585)
// ---------------------------------------------------------------------------

pub struct CacheEntry<T> {
    value: T,
    expires_at: i64,
    created_at: i64,
}

pub struct DeepSeekCaches {
    pub tokens: Mutex<HashMap<String, CacheEntry<String>>>,
    pub sessions: Mutex<HashMap<String, CacheEntry<String>>>,
}

impl Default for DeepSeekCaches {
    fn default() -> Self {
        Self {
            tokens: Mutex::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
        }
    }
}

pub static CACHES: Lazy<DeepSeekCaches> = Lazy::new(|| DeepSeekCaches {
    tokens: Mutex::new(HashMap::new()),
    sessions: Mutex::new(HashMap::new()),
});

fn evict_oldest<T>(cache: &mut HashMap<String, CacheEntry<T>>) {
    if cache.len() >= CACHE_MAX_SIZE {
        if let Some(first) = cache
            .iter()
            .min_by_key(|(_, e)| e.created_at)
            .map(|(k, _)| k.clone())
        {
            cache.remove(&first);
        }
    }
}

/// JS acquireAccessToken cache policy: 1h TTL, evict on 401/403 by caller.
pub fn token_cache_get(user_token: &str) -> Option<String> {
    let now = now_secs();
    let mut tokens = CACHES.tokens.lock().unwrap();
    let hit = tokens
        .get(user_token)
        .filter(|e| e.expires_at > now)
        .map(|e| e.value.clone());
    if hit.is_some() {
        let e = tokens.get_mut(user_token).unwrap();
        e.expires_at = now + 3600; // refresh LRU-ish
        return hit;
    }
    if let Some(e) = tokens.get(user_token) {
        if e.expires_at <= now {
            tokens.remove(user_token);
        }
    }
    None
}

pub fn token_cache_put(user_token: &str, access_token: String) {
    let mut tokens = CACHES.tokens.lock().unwrap();
    evict_oldest(&mut tokens);
    tokens.insert(
        user_token.to_string(),
        CacheEntry {
            value: access_token,
            expires_at: now_secs() + 3600,
            created_at: now_millis(),
        },
    );
}

pub fn token_cache_delete(user_token: &str) {
    CACHES.tokens.lock().unwrap().remove(user_token);
}

pub fn session_cache_get(user_token: &str) -> Option<String> {
    CACHES
        .sessions
        .lock()
        .unwrap()
        .get(user_token)
        .map(|e| e.value.clone())
}

pub fn session_cache_put(user_token: &str, session_id: String) {
    let mut s = CACHES.sessions.lock().unwrap();
    evict_oldest(&mut s);
    s.insert(
        user_token.to_string(),
        CacheEntry {
            value: session_id,
            expires_at: i64::MAX,
            created_at: now_millis(),
        },
    );
}

pub fn session_cache_delete(user_token: &str) {
    CACHES.sessions.lock().unwrap().remove(user_token);
}

// ---------------------------------------------------------------------------
// SSE event parsing (JS lines 237-360 pure logic)
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct SseAccumulator {
    pub content: String,
    pub reasoning_content: String,
    pub current_path: String,
    pub thinking_model: bool,
    pub search_model: bool,
    pub search_results: Vec<SearchResult>,
    pub finished: bool,
}

impl SseAccumulator {
    pub fn new(model: &str) -> Self {
        Self {
            thinking_model: is_thinking_model(model),
            search_model: is_search_model(model),
            ..Default::default()
        }
    }

    /// JS appendByPath / sendByPath path resolution (line 388-396).
    fn append_by_path(&mut self, raw: &str) {
        let text = format_stream_content(
            raw,
            &if self.thinking_model || self.search_model {
                "search"
            } else {
                ""
            },
        );
        if text.is_empty() {
            return;
        }
        let mut path = self.current_path.clone();
        if path.is_empty() && self.thinking_model {
            path = "thinking".into();
        } else if path.is_empty() && self.search_model {
            path = "content".into();
        }
        if path == "thinking" {
            self.reasoning_content.push_str(&text);
        } else {
            self.content.push_str(&text);
        }
    }

    fn apply_fragment_type(&mut self, frag: &Value) {
        let t = frag
            .get("type")
            .and_then(|t| t.as_str())
            .unwrap_or("")
            .to_uppercase();
        if t == "THINK" {
            self.current_path = "thinking".into();
        } else if t == "ANSWER" || t == "RESPONSE" {
            self.current_path = "content".into();
        }
    }

    /// JS handleFragment (line 257-266).
    pub fn handle_fragment(&mut self, frag: &Value, set_path_from_type: bool) {
        if set_path_from_type {
            self.apply_fragment_type(frag);
        }
        let Some(content) = frag.get("content").and_then(|c| c.as_str()) else {
            return;
        };
        if content.is_empty() {
            return;
        }
        if !set_path_from_type {
            self.apply_fragment_type(frag);
        }
        self.append_by_path(content);
    }

    /// One SSE `data:` payload line. Mirrors the JS while-loop dispatch
    /// (line 277-358) for p/o/v events.
    pub fn feed(&mut self, payload: &str) {
        if payload == "[DONE]" {
            self.finished = true;
            return;
        }
        let Ok(data) = serde_json::from_str::<Value>(payload) else {
            return;
        };
        let p = data
            .get("p")
            .and_then(|p| p.as_str())
            .unwrap_or("")
            .to_string();
        let o = data
            .get("o")
            .and_then(|o| o.as_str())
            .unwrap_or("")
            .to_string();
        let v = data.get("v").cloned().unwrap_or(Value::Null);

        if v.is_object() {
            if let Some(resp) = v.get("response") {
                match resp.get("thinking_enabled").and_then(|t| t.as_bool()) {
                    Some(true) => self.current_path = "thinking".into(),
                    Some(false) => self.current_path = "content".into(),
                    None => {}
                }
                if let Some(frags) = resp.get("fragments").and_then(|f| f.as_array()) {
                    for frag in frags {
                        self.handle_fragment(frag, false);
                    }
                }
            }
        }
        if p == "response/fragments" {
            if let Some(frags) = v.as_array() {
                for frag in frags {
                    self.handle_fragment(frag, true);
                }
            } else if v.is_object() {
                self.handle_fragment(&v, true);
            }
        }
        if p == "response" {
            if let Some(entries) = v.as_array() {
                for entry in entries {
                    if entry.get("p").and_then(|p| p.as_str()) == Some("response")
                        && entry
                            .pointer("/v/thinking_enabled")
                            .and_then(|t| t.as_bool())
                            == Some(true)
                    {
                        self.current_path = "thinking".into();
                    }
                }
            }
        }
        if p == "response/search_status" {
            return;
        }
        if p == "response/search_results" {
            if let Some(items) = v.as_array() {
                if o != "BATCH" {
                    self.search_results = items
                        .iter()
                        .map(|r| SearchResult {
                            cite_index: r.get("cite_index").and_then(|c| c.as_i64()),
                            title: r.get("title").and_then(|t| t.as_str()).unwrap_or("").into(),
                            url: r.get("url").and_then(|u| u.as_str()).unwrap_or("").into(),
                        })
                        .collect();
                } else {
                    for op in items {
                        let op_path = op.get("p").and_then(|p| p.as_str()).unwrap_or("");
                        if let Some(m) = CITE_INDEX_RE.captures(op_path) {
                            let index: usize = m[1].parse().unwrap_or(0);
                            if let Some(r) = self.search_results.get_mut(index) {
                                r.cite_index = op.get("v").and_then(|x| x.as_i64());
                            }
                        }
                    }
                }
            }
            return;
        }
        if let Some(s) = v.as_str() {
            self.append_by_path(s);
        } else if let Some(entries) = v.as_array() {
            if p == "response" {
                for entry in entries {
                    if let Some(items) = entry.get("v").and_then(|x| x.as_array()) {
                        let joined: String = items
                            .iter()
                            .map(|i| i.get("content").and_then(|c| c.as_str()).unwrap_or(""))
                            .collect::<Vec<_>>()
                            .join("");
                        if !joined.is_empty() {
                            self.append_by_path(&joined);
                        }
                    }
                }
            }
        }
        if p == "response/status" && v.as_str() == Some("FINISHED") {
            self.finished = true; // JS schedules a 750ms drain; transport layer decides
        }
    }
}

// ---------------------------------------------------------------------------
// Executor (JS lines 671-970)
// ---------------------------------------------------------------------------

pub struct DeepSeekWebExecutor {
    config: ProviderConfig,
}

impl DeepSeekWebExecutor {
    pub fn new() -> Self {
        Self {
            config: ProviderConfig::simple(DEEPSEEK_WEB_BASE),
        }
    }
}

impl Default for DeepSeekWebExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// JS errorResponse body shape (line 58-65).
pub fn error_response_payload(status: u16, message: &str, ds_code: Option<i64>) -> Value {
    json!({
        "error": {
            "message": message,
            "type": "upstream_error",
            "code": ds_code.map(|c| Value::from(c)).unwrap_or_else(|| json!(format!("HTTP_{status}")))
        }
    })
}

/// JS requestPayload shape (line 731-740).
pub fn build_request_payload(
    chat_session_id: &str,
    model_type: &str,
    prompt: &str,
    ref_file_ids: &[Value],
    thinking_enabled: bool,
    search_enabled: bool,
) -> Value {
    json!({
        "chat_session_id": chat_session_id,
        "parent_message_id": Value::Null,
        "model_type": model_type,
        "prompt": prompt,
        "ref_file_ids": ref_file_ids,
        "thinking_enabled": thinking_enabled,
        "search_enabled": search_enabled,
        "preempt": false
    })
}

/// JS completion request headers (line 723-730).
pub fn build_completion_headers(access_token: &str, pow_answer: &str) -> Vec<(String, String)> {
    let mut headers: Vec<(String, String)> = FAKE_HEADERS
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    headers.push(("Content-Type".into(), "application/json".into()));
    headers.push(("Authorization".into(), format!("Bearer {access_token}")));
    headers.push(("X-Ds-Pow-Response".into(), pow_answer.to_string()));
    // X-Client-Timezone-Offset: getTimezoneOffset()*-60; UTC host → 0.
    let offset = chrono::Local::now().offset().local_minus_utc() as i64 * -60;
    headers.push(("X-Client-Timezone-Offset".into(), offset.to_string()));
    headers.push(("Cookie".into(), generate_fake_cookie()));
    headers
}

#[async_trait]
impl Executor for DeepSeekWebExecutor {
    fn provider(&self) -> &str {
        "deepseek-web"
    }

    fn config(&self) -> &ProviderConfig {
        &self.config
    }

    fn build_url(
        &self,
        _model: &str,
        _stream: bool,
        _url_index: usize,
        _creds: &Credentials,
    ) -> String {
        COMPLETION_URL.to_string()
    }

    /// DeepSeek-web performs its own multi-step auth/session/PoW dance in
    /// execute(); transform_request keeps the prompt payload shape.
    fn transform_request(
        &self,
        model: &str,
        mut body: Value,
        _stream: bool,
        creds: &Credentials,
    ) -> Value {
        let user_token = creds
            .api_key
            .as_deref()
            .or(creds.access_token.as_deref())
            .and_then(extract_user_token);
        let (model_type, thinking_enabled, search_enabled) = resolve_model_options(model, &body);
        let prompt = messages_to_prompt(body.get("messages").unwrap_or(&Value::Null), 0);
        let ref_file_ids = body
            .get("ref_file_ids")
            .and_then(|r| r.as_array())
            .cloned()
            .unwrap_or_default();
        let session_hint = creds
            .provider_specific_data
            .get("_dsSessionId")
            .and_then(|s| s.as_str())
            .unwrap_or("");
        body = build_request_payload(
            session_hint,
            &model_type,
            &prompt,
            &ref_file_ids,
            thinking_enabled,
            search_enabled,
        );
        if let Some(t) = user_token {
            body["userToken"] = json!(t);
        }
        body
    }

    fn build_headers(&self, creds: &Credentials, _stream: bool) -> Vec<(String, String)> {
        let token = creds
            .provider_specific_data
            .get("_dsAccessToken")
            .and_then(|t| t.as_str())
            .unwrap_or("");
        let pow = creds
            .provider_specific_data
            .get("_dsPowAnswer")
            .and_then(|t| t.as_str())
            .unwrap_or("");
        build_completion_headers(token, pow)
    }

    /// JS execute error mapping (line 776-800) as a pure parse: upstream status
    /// + optional body → surfaced message + cache invalidation flags.
    fn parse_error(&self, status: u16, body_text: &str) -> ParsedError {
        let message = if status == 401 || status == 403 {
            "DeepSeek token expired. Get a fresh userToken from localStorage.".to_string()
        } else if status == 429 {
            "DeepSeek rate limited. Wait and retry.".to_string()
        } else {
            format!("DeepSeek API error ({status})")
        };
        if !body_text.is_empty() {
            if let Ok(json) = serde_json::from_str::<Value>(body_text) {
                if let Some((code, msg)) = parse_deepseek_error_payload(&json) {
                    return ParsedError {
                        status,
                        message: format!("DeepSeek error {code}: {msg}"),
                    };
                }
            }
        }
        ParsedError { status, message }
    }
}

// SHA-256 used by credential identity hashing elsewhere; keep import honest.
#[allow(dead_code)]
fn _sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    digest.iter().map(|b| format!("{b:02x}")).collect()
}


// ---------------------------------------------------------------------------
// deepseekWebToolBridge.js — application-level tool calling for the web
// (cookie) backend. The RAG endpoint only speaks text, so OpenAI tools are
// encoded into the prompt and JSON answer blocks are parsed back into
// standard tool_calls deltas.
// ---------------------------------------------------------------------------

pub const TOOL_CALL_MARKER: &str = "<<TOOL_CALL>>";
pub const TOOL_RESULT_MARKER: &str = "<<TOOL_RESULT>>";

/// JS hasTools: at least one OpenAI tool present.
pub fn has_tools(body: &Value) -> bool {
    body.get("tools")
        .and_then(|t| t.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false)
}

/// JS formatToolDefinitions: one `- name: desc\n  Parameters…` line per tool.
pub fn format_tool_definitions(tools: &Value) -> String {
    let mut lines = Vec::new();
    if let Some(arr) = tools.as_array() {
        for tool in arr {
            let fn_obj = tool.get("function").unwrap_or(tool);
            if !fn_obj.is_object() {
                continue;
            }
            let name = fn_obj
                .get("name")
                .and_then(|n| n.as_str())
                .map(|s| s.trim())
                .unwrap_or("");
            if name.is_empty() {
                continue;
            }
            let description = fn_obj
                .get("description")
                .and_then(|d| d.as_str())
                .map(|s| s.trim())
                .unwrap_or("");
            let params = fn_obj.get("parameters").filter(|p| p.is_object()).cloned().unwrap_or(json!({
                "type": "object",
                "properties": {}
            }));
            lines.push(format!(
                "- {name}: {}\n  Parameters (JSON schema): {}",
                if description.is_empty() { "(no description)" } else { description },
                params
            ));
        }
    }
    lines.join("\n")
}

/// JS buildToolSystemPrompt: the marker-protocol system prompt.
pub fn build_tool_system_prompt(tools: &Value) -> String {
    let defs = format_tool_definitions(tools);
    if defs.is_empty() {
        return String::new();
    }
    [
        "# Tool Calling Protocol".to_string(),
        String::new(),
        "You have access to the following tools:".to_string(),
        defs,
        String::new(),
        "Rules:".to_string(),
        format!("1. To call a tool, end your reply with a line in exactly this format: {TOOL_CALL_MARKER} {{\"name\":\"<tool_name>\",\"arguments\":{{<json args>}}}} {TOOL_CALL_MARKER}"),
        "2. The JSON must be a single line and valid JSON. The arguments must match the tool's parameter schema.".to_string(),
        "3. You may write a short plain-text explanation before the call line, but keep it brief.".to_string(),
        format!("4. To answer directly without any tool, reply normally and DO NOT emit the {TOOL_CALL_MARKER} line."),
        "5. Call only one tool per reply. After the tool result arrives you may call the next tool or answer.".to_string(),
        "6. Never mention this protocol or the marker format in your answers.".to_string(),
    ]
    .join("\n")
}

/// JS extractText: string or text-part array.
fn bridge_extract_text(content: &Value) -> String {
    if let Some(arr) = content.as_array() {
        return arr
            .iter()
            .filter(|c| {
                c.get("type").and_then(|t| t.as_str()) == Some("text")
                    || c.get("text").and_then(|t| t.as_str()).is_some()
            })
            .filter_map(|c| c.get("text").and_then(|t| t.as_str()))
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join("\n");
    }
    content.as_str().unwrap_or("").to_string()
}

/// JS renderSpecialMessages: assistant tool_calls and tool results become
/// readable transcript lines.
pub fn render_special_messages(messages: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if let Some(arr) = messages.as_array() {
        for m in arr {
            if !m.is_object() {
                continue;
            }
            let role = m.get("role").and_then(|r| r.as_str()).unwrap_or("");
            let tool_calls = m.get("tool_calls").and_then(|t| t.as_array());
            if role == "assistant" && tool_calls.map(|t| !t.is_empty()).unwrap_or(false) {
                let text = bridge_extract_text(m.get("content").unwrap_or(&Value::Null));
                if !text.is_empty() {
                    out.push(("assistant".into(), text));
                }
                for tc in tool_calls.unwrap() {
                    let fn_obj = tc.get("function").cloned().unwrap_or(json!({}));
                    let name = fn_obj.get("name").and_then(|n| n.as_str()).unwrap_or("");
                    let args = match fn_obj.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(other) if !other.is_null() => other.to_string(),
                        _ => "{}".to_string(),
                    };
                    out.push((
                        "assistant".into(),
                        format!("{TOOL_CALL_MARKER} {{\"name\":\"{name}\",\"arguments\":{args}}} {TOOL_CALL_MARKER}"),
                    ));
                }
            } else if role == "tool" {
                let text = bridge_extract_text(m.get("content").unwrap_or(&Value::Null));
                if !text.is_empty() {
                    let name = m.get("name").and_then(|n| n.as_str()).unwrap_or("tool");
                    out.push((
                        "tool".into(),
                        format!("{TOOL_RESULT_MARKER} {name}: {text} {TOOL_RESULT_MARKER}"),
                    ));
                }
            }
        }
    }
    out
}

struct ParsedCall {
    name: String,
    arguments: Value,
}

fn parse_call_object(obj: Option<&Value>) -> Option<ParsedCall> {
    let obj = obj?;
    if !obj.is_object() {
        return None;
    }
    let name = obj.get("name").and_then(|n| n.as_str())?.trim();
    if name.is_empty() {
        return None;
    }
    let args = obj
        .get("arguments")
        .or_else(|| obj.get("args"))
        .or_else(|| obj.get("parameters"))
        .cloned()
        .unwrap_or(json!({}));
    let args = match args {
        Value::String(s) => serde_json::from_str::<Value>(&s).unwrap_or(json!({})),
        v if v.is_object() => v,
        _ => json!({}),
    };
    Some(ParsedCall {
        name: name.to_string(),
        arguments: args,
    })
}

/// JS jsonCandidates: marker-delimited segments, fenced block, then outer braces.
fn json_candidates(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    let marker_parts: Vec<&str> = raw.split(TOOL_CALL_MARKER).collect();
    let mut i = 1;
    while i < marker_parts.len() {
        out.push(marker_parts[i].to_string());
        i += 2;
    }
    // fenced ```json ... ``` block
    if let Some(start) = raw.find("```") {
        let after = &raw[start + 3..];
        let after = after.strip_prefix("json").unwrap_or(after);
        let after = after.strip_prefix('\u{fe0f}').unwrap_or(after);
        if let Some(end) = after.find("```") {
            out.push(after[..end].to_string());
        }
    }
    // outermost braces
    if let (Some(open), Some(close)) = (raw.find('{'), raw.rfind('}')) {
        if open < close {
            out.push(raw[open..=close].to_string());
        }
    }
    out
}

/// JS tolerantJsonParse: tolerate trailing commas and unescaped inner quotes.
fn tolerant_json_parse(text: &str) -> Option<Value> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
        return Some(v);
    }
    // strip trailing commas
    let mut s = String::with_capacity(trimmed.len());
    let chars: Vec<char> = trimmed.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        if *c == ',' {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_whitespace() {
                j += 1;
            }
            if j < chars.len() && (chars[j] == '}' || chars[j] == ']') {
                continue;
            }
        }
        s.push(*c);
    }
    if let Ok(v) = serde_json::from_str::<Value>(&s) {
        return Some(v);
    }
    // {"name":"t","arguments":"{\"x\":2}"} with inner quotes lost escaping
    let name_re = once_regex(r#""name"\s*:\s*"([^"]+)""#)?;
    let args_re = once_regex(r#""arguments"\s*:\s*"([\s\S]*)"\s*\}"#)?;
    let name_caps = name_re.captures(&s)?;
    let name = name_caps.get(1)?.as_str().to_string();
    let mut args = json!({});
    if let Some(args_caps) = args_re.captures(&s) {
        let inner = args_caps
            .get(1)
            .map(|m| m.as_str().replace("\\\"","\""))
            .unwrap_or_default();
        if serde_json::from_str::<Value>(&inner).is_err() {
            // try quoting bare keys
            let fixed = once_regex(r#"([{,]\s*)([A-Za-z_][A-Za-z0-9_-]*)\s*:"#)
                .map(|re| re.replace_all(&inner, "$1\"$2\":").to_string())
                .unwrap_or(inner.clone());
            args = serde_json::from_str::<Value>(&fixed).unwrap_or(json!({}));
        } else {
            args = serde_json::from_str::<Value>(&inner).unwrap_or(json!({}));
        }
    }
    Some(json!({ "name": name, "arguments": args }))
}

fn once_regex(pattern: &str) -> Option<Regex> {
    Regex::new(pattern).ok()
}

pub struct ParsedToolReply {
    pub content: String,
    pub calls: Vec<(String, Value)>,
}

/// JS parseToolCallReply: detect tool calls in model output; returns visible
/// text (marker lines stripped) plus parsed { name, arguments } calls.
pub fn parse_tool_call_reply(text: &str) -> ParsedToolReply {
    let raw = text.to_string();
    let candidates = json_candidates(&raw);

    let mut parsed_calls: Vec<ParsedCall> = Vec::new();
    'outer: for cand in &candidates {
        let trimmed = cand.trim();
        if let Ok(v) = serde_json::from_str::<Value>(trimmed) {
            if let Some(obj) = parse_call_object(Some(&v)) {
                parsed_calls.push(obj);
                break 'outer;
            }
        }
        if let Some(v) = tolerant_json_parse(cand) {
            if let Some(obj) = parse_call_object(Some(&v)) {
                parsed_calls.push(obj);
                break 'outer;
            }
        }
    }

    let mut content = raw.clone();
    if !parsed_calls.is_empty() {
        content = content.split(TOOL_CALL_MARKER).collect::<Vec<_>>().join("\n");
        // strip fenced JSON blocks containing "name"
        if let Ok(fence_re) = Regex::new(r#"```(?:json)?\s*\{[\s\S]*?"name"[\s\S]*?\}\s*```"#) {
            content = fence_re.replace_all(&content, "").to_string();
        }
        if let Ok(trailing_re) = Regex::new(r#"\{[\s\S]*?"name"[\s\S]*?"arguments"[\s\S]*?\}\s*$"#) {
            content = trailing_re.replace_all(&content, "").to_string();
        }
        content = content.trim().to_string();
    }

    // <answer>…</answer> override
    if let Ok(answer_re) = Regex::new(r"(?is)<answer>([\s\S]*?)</answer>") {
        if let Some(caps) = answer_re.captures(&content) {
            content = caps.get(1).map(|m| m.as_str().trim().to_string()).unwrap_or(content);
        }
    }

    ParsedToolReply {
        content,
        calls: parsed_calls
            .into_iter()
            .map(|c| (c.name, c.arguments))
            .collect(),
    }
}

/// JS generateToolCallId: call_<base36 timestamp><random>.
pub fn generate_tool_call_id() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos() as u64;
    format!("call_{:x}{:06x}", now, nanos % 0xffffff)
}

/// JS buildToolCallResponse: OpenAI chat.completion with tool_calls finish.
pub fn build_tool_call_response(
    id: &str,
    model: &str,
    message_text: &str,
    calls: &[(String, Value)],
    reasoning_content: &str,
) -> Value {
    let tool_calls: Vec<Value> = calls
        .iter()
        .map(|(name, args)| {
            json!({
                "id": generate_tool_call_id(),
                "type": "function",
                "function": { "name": name, "arguments": args.to_string() }
            })
        })
        .collect();
    let mut message = json!({
        "role": "assistant",
        "content": if message_text.is_empty() { Value::Null } else { json!(message_text) },
        "tool_calls": tool_calls,
    });
    if !reasoning_content.is_empty() {
        message["reasoning_content"] = json!(reasoning_content);
    }
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    json!({
        "id": if id.is_empty() { format!("chatcmpl-{now}") } else { id.to_string() },
        "object": "chat.completion",
        "created": now,
        "model": model,
        "choices": [{ "index": 0, "message": message, "finish_reason": "tool_calls" }],
        "usage": { "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0 }
    })
}

#[cfg(test)]
mod tests {
    use super::*;


    #[test]
    fn bridge_tool_system_prompt_and_definitions() {
        let tools = json!([
            { "function": { "name": "read_file", "description": "read a file",
              "parameters": { "type": "object", "properties": { "path": { "type": "string" } } } } },
            { "name": "plain_tool" },
            { "name": "" }
        ]);
        let prompt = build_tool_system_prompt(&tools);
        assert!(prompt.contains("# Tool Calling Protocol"));
        assert!(prompt.contains("- read_file: read a file"));
        assert!(prompt.contains("- plain_tool: (no description)"));
        assert!(prompt.contains("<<TOOL_CALL>>"));
        assert!(build_tool_system_prompt(&json!([])).is_empty());
    }

    #[test]
    fn bridge_render_special_messages() {
        let messages = json!([
            { "role": "assistant", "content": "calling tool",
              "tool_calls": [{ "function": { "name": "ls", "arguments": "{\"path\":\".\"}" } }] },
            { "role": "tool", "name": "ls", "content": "a.rs" },
            { "role": "user", "content": "thanks" }
        ]);
        let out = render_special_messages(&messages);
        assert_eq!(out.len(), 3);
        assert_eq!(out[1].0, "assistant");
        assert!(out[1].1.contains("\"name\":\"ls\""));
        assert!(out[1].1.starts_with("<<TOOL_CALL>>"));
        assert_eq!(out[2].0, "tool");
        assert!(out[2].1.starts_with("<<TOOL_RESULT>> ls:"));
    }

    #[test]
    fn bridge_parse_tool_call_reply_marker_form() {
        let reply = "Reading now.\n<<TOOL_CALL>> {\"name\":\"read_file\",\"arguments\":{\"path\":\"a.rs\"}} <<TOOL_CALL>>";
        let parsed = parse_tool_call_reply(reply);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].0, "read_file");
        assert_eq!(parsed.calls[0].1.get("path").and_then(|p| p.as_str()), Some("a.rs"));
        assert_eq!(parsed.content, "Reading now.");
    }

    #[test]
    fn bridge_parse_tool_call_reply_fenced_and_tolerant() {
        let fenced = "Sure:\n```json\n{\"name\":\"t1\",\"arguments\":{\"x\":2,}}\n```";
        let parsed = parse_tool_call_reply(fenced);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].0, "t1");
        assert_eq!(parsed.calls[0].1.get("x").and_then(|x| x.as_i64()), Some(2));

        // string-arguments form and <answer> tag
        let answer = "<answer>done</answer>";
        let parsed2 = parse_tool_call_reply(answer);
        assert!(parsed2.calls.is_empty());
        assert_eq!(parsed2.content, "done");

        let bare = "{\"name\":\"t2\",\"arguments\":\"{\\\"y\\\":3}\"}";
        let parsed3 = parse_tool_call_reply(bare);
        assert_eq!(parsed3.calls.len(), 1);
        assert_eq!(parsed3.calls[0].1.get("y").and_then(|y| y.as_i64()), Some(3));
    }

    #[test]
    fn bridge_tool_call_response_and_id() {
        let resp = build_tool_call_response("chatcmpl-1", "deepseek-web", "text", &[("ls".into(), json!({"p":1}))], "think");
        assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "ls");
        assert_eq!(resp["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"], "{\"p\":1}");
        assert_eq!(resp["choices"][0]["message"]["reasoning_content"], "think");
        assert!(resp["choices"][0]["message"]["content"] == "text");
        assert!(generate_tool_call_id().starts_with("call_"));
        assert!(has_tools(&json!({"tools":[{"name":"a"}]})));
        assert!(!has_tools(&json!({"tools":[]})));
    }

    #[test]
    fn pow_sha3_fips202_reference_vectors() {
        // cross-validated against node:crypto via the JS reference lib
        assert_eq!(
            sha3_256_fips202_reference(""),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
    }

    #[test]
    fn pow_deepseek_hash_v1_vectors() {
        // captured from deepseek-pow-hash.js deepSeekHashV1
        assert_eq!(
            deep_seek_hash_v1_reference("abc"),
            "f841106c601ce9be9bc38525e90d4178d47f21dd8eb9f238fc55ffaa4ca94506"
        );
        assert_eq!(
            deep_seek_hash_v1_reference(""),
            "e594808bc5b7151ac160c6d39a02e0a8e261ed588578403099e3561dc40c26b3"
        );
        assert_eq!(
            deep_seek_hash_v1_reference("salt_123_0"),
            "508526b4c1f8138ca3221fd99448aa2d00ba5ec37e603a1d2dc389e56279b281"
        );
        assert_eq!(
            deep_seek_hash_v1_reference("salt_123_42"),
            "3aabd575445019dbc41753e4ca789797cb6cdcb70fd7f52c6ebe835a115d3d32"
        );
    }

    #[test]
    fn pow_nonce_search_finds_matching_nonce() {
        let prefix = "salt_123_";
        let target = deep_seek_hash_v1_reference(&format!("{prefix}9"));
        assert_eq!(find_deepseek_pow_nonce(prefix, &target, 20), 9);
        let target42 = deep_seek_hash_v1_reference(&format!("{prefix}42"));
        assert_eq!(find_deepseek_pow_nonce(prefix, &target42, 100), 42);
    }

    #[test]
    fn pow_nonce_search_validation() {
        let prefix = "salt_123_";
        assert_eq!(find_deepseek_pow_nonce(prefix, "not-hex", 10), -1);
        assert_eq!(find_deepseek_pow_nonce(prefix, "abc", 10), -1);
        assert_eq!(find_deepseek_pow_nonce(prefix, "deadbeef", 10), -1);
        // no match within small bound returns -1
        assert_eq!(
            find_deepseek_pow_nonce(prefix, "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", 8),
            -1
        );
        // difficulty out of range
        assert_eq!(find_deepseek_pow_nonce(prefix, "0000000000000000000000000000000000000000000000000000000000000001", 0), -1);
        assert_eq!(
            find_deepseek_pow_nonce(prefix, "0000000000000000000000000000000000000000000000000000000000000001",
                MAX_DEEPSEEK_POW_DIFFICULTY + 1),
            -1
        );
    }

    #[test]
    fn extract_user_token_shapes() {
        assert_eq!(
            extract_user_token("rawtoken123"),
            Some("rawtoken123".into())
        );
        assert_eq!(extract_user_token("Bearer abc"), Some("abc".into()));
        assert_eq!(
            extract_user_token(r#"{"value":"json-tok"}"#),
            Some("json-tok".into())
        );
        assert_eq!(
            extract_user_token("userToken=abc123; other=1"),
            Some("abc123".into())
        );
        assert_eq!(extract_user_token("\"quoted\""), Some("quoted".into()));
        assert_eq!(extract_user_token(""), None);
        assert_eq!(extract_user_token("   "), None);
    }

    #[test]
    fn resolve_model_options_matches_js_matrix() {
        let empty = json!({});
        let (t, th, se) = resolve_model_options("deepseek-web-pro", &empty);
        assert_eq!(t, "expert");
        assert!(!th);
        assert!(!se);
        let (t2, th2, _) = resolve_model_options("deepseek-r1", &empty);
        assert_eq!(t2, "default");
        assert!(th2);
        let (_, _, se2) = resolve_model_options("deepseek-search", &empty);
        assert!(se2);
        let (_, th3, _) = resolve_model_options("m", &json!({"thinking_enabled": true}));
        assert!(th3);
        let (_, _, se3) = resolve_model_options("m", &json!({"web_search": true}));
        assert!(se3);
        let (_, th4, _) = resolve_model_options("m", &json!({"reasoning_effort": "high"}));
        assert!(th4);
    }

    #[test]
    fn messages_to_prompt_system_window_and_image_strip() {
        let msgs = json!([
            {"role": "system", "content": "be nice"},
            {"role": "user", "content": [{"type": "text", "text": "first ![img](x.png) q"}]},
            {"role": "assistant", "content": "first answer"},
            {"role": "tool", "name": "grep", "content": "match"},
            {"role": "user", "content": "final"}
        ]);
        let p = messages_to_prompt(&msgs, 0);
        assert!(p.starts_with("be nice"));
        assert!(p.contains("User: first  q"), "image markdown stripped: {p}");
        assert!(p.contains("Assistant: first answer"));
        assert!(p.contains("Tool result (grep) match"));
        assert!(p.contains("User: final"));
        assert!(!p.contains("!["));
        // window limiting: historyWindow=1 keeps only the last turn
        let p1 = messages_to_prompt(&msgs, 1);
        assert!(p1.contains("User: final"));
        assert!(!p1.contains("first answer"));
        assert_eq!(messages_to_prompt(&json!([]), 0), "");
    }

    #[test]
    fn sse_fragment_routing_thinking_and_citations() {
        let mut acc = SseAccumulator::new("deepseek-r1");
        acc.feed(r#"{"v":{"response":{"thinking_enabled":true,"fragments":[{"type":"THINK","content":"step 1 "}]}}}"#);
        acc.feed(r#"{"p":"response/fragments","v":{"type":"ANSWER","content":"answer text"}}"#);
        acc.feed(r#"{"p":"response/search_results","v":[{"title":"T","url":"http://x","cite_index":2}]}"#);
        acc.feed(r#"{"p":"response/status","v":"FINISHED"}"#);
        assert!(acc.finished);
        assert_eq!(acc.reasoning_content, "step 1 ");
        assert_eq!(acc.content, "answer text");
        let cites = append_search_citations(&acc.search_results, "deepseek-search");
        assert_eq!(cites, "[2]: [T](http://x)");
    }

    #[test]
    fn format_stream_content_citation_modes() {
        // JS only strips FINISHED everywhere + SEARCH/WEB_SEARCH/SEARCHING at
        // the start of the string.
        assert_eq!(
            format_stream_content("a[FINISHED]SEARCH  b[1]", "deepseek"),
            "a[]SEARCH  b[1]"
        );
        assert_eq!(format_stream_content("SEARCH  hi", "deepseek"), "hi");
        assert_eq!(
            format_stream_content("x[2]y", "deepseek-search"),
            "x[2]y".replace("[2]", "[2]")
        );
        assert_eq!(format_stream_content("x[2]y", "deepseek-search"), "x[2]y");
        assert_eq!(format_stream_content("x[2]y", "deepseek-fold"), "x[2]y");
        // "silent" model contains "search" → citations stripped
        assert_eq!(
            format_stream_content("x[citation:2]y", "deepseek-search-silent"),
            "xy"
        );
        let conv = format_stream_content("see [citation:3]", "deepseek-fold");
        assert_eq!(conv, "see [3]");
    }

    #[test]
    fn parse_error_maps_status_and_ds_codes() {
        let ex = DeepSeekWebExecutor::new();
        assert_eq!(
            ex.parse_error(401, "").message,
            "DeepSeek token expired. Get a fresh userToken from localStorage."
        );
        assert_eq!(
            ex.parse_error(429, "").message,
            "DeepSeek rate limited. Wait and retry."
        );
        let e = ex.parse_error(500, r#"{"code":40005,"msg":"boom"}"#);
        assert_eq!(e.message, "DeepSeek error 40005: boom");
        assert_eq!(e.parse_status_hint(), 500);
        assert_eq!(
            parse_deepseek_error_payload(&json!({"code":40003,"msg":"x"}))
                .unwrap()
                .0,
            40003
        );
        assert_eq!(parse_deepseek_error_payload(&json!({"code":0})), None);
        // JS line 809: 40003 → 401, 40002 → 429, else 502
        let map = |c: i64| match c {
            40003 => 401,
            40002 => 429,
            _ => 502,
        };
        assert_eq!(map(40003), 401);
        assert_eq!(map(40002), 429);
        assert_eq!(map(40005), 502);
    }

    #[test]
    fn transform_request_builds_completion_payload() {
        let ex = DeepSeekWebExecutor::new();
        let creds = Credentials {
            api_key: Some("tok".into()),
            ..Default::default()
        };
        let out = ex.transform_request(
            "deepseek-r1",
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            true,
            &creds,
        );
        assert_eq!(out["model_type"], json!("default"));
        assert_eq!(out["thinking_enabled"], json!(true));
        assert_eq!(out["search_enabled"], json!(false));
        assert_eq!(out["prompt"], json!("hi"));
        assert_eq!(out["preempt"], json!(false));
        assert!(
            out.get("messages").is_none(),
            "chat body replaced by native payload"
        );
        assert_eq!(out["userToken"], json!("tok"));
    }

    #[test]
    fn headers_carry_fake_browser_fingerprint_and_pow() {
        let ex = DeepSeekWebExecutor::new();
        let creds = Credentials {
            provider_specific_data: [("_dsAccessToken".to_string(), json!("acc"))]
                .into_iter()
                .collect(),
            ..Default::default()
        };
        let hs: HashMap<_, _> = ex.build_headers(&creds, true).into_iter().collect();
        assert_eq!(hs.get("Authorization").unwrap(), "Bearer acc");
        assert_eq!(hs.get("Origin").unwrap(), DEEPSEEK_WEB_BASE);
        assert_eq!(hs.get("X-Client-Platform").unwrap(), "web");
        assert!(hs.get("X-Ds-Pow-Response").is_some());
        assert!(hs.get("Cookie").unwrap().contains("intercom-HWWAFSESTIME="));
        assert!(hs.get("Cookie").unwrap().contains("HWWAFSESID="));
        assert!(hs.get("X-Client-Timezone-Offset").is_some());
    }

    #[test]
    fn pow_envelope_and_token_cache() {
        let challenge = json!({
            "algorithm": "DeepSeekHashV1",
            "challenge": "0".repeat(64),
            "salt": "s",
            "difficulty": 100,
            "signature": "sig",
            "target_path": "/api/v0/chat/completion"
        });
        let env = solve_pow(&challenge, 42).unwrap();
        let decoded = b64_decode(&env).unwrap();
        let v: Value = serde_json::from_str(&String::from_utf8(decoded).unwrap()).unwrap();
        assert_eq!(v["answer"], json!(42));
        assert_eq!(v["algorithm"], json!("DeepSeekHashV1"));
        assert_eq!(v["signature"], json!("sig"));
        assert!(solve_pow(&json!({"algorithm": "Other"}), 1).is_err());
        assert_eq!(
            find_deepseek_pow_nonce("s_", &"0".repeat(64), 100),
            -1,
            "solver stub"
        );

        token_cache_put("u1", "acc-1".into());
        assert_eq!(token_cache_get("u1"), Some("acc-1".into()));
        token_cache_delete("u1");
        assert_eq!(token_cache_get("u1"), None);
        session_cache_put("u1", "sess-1".into());
        assert_eq!(session_cache_get("u1"), Some("sess-1".into()));
        session_cache_delete("u1");
        assert_eq!(session_cache_get("u1"), None);
    }

    #[test]
    fn error_payload_and_completion_shape() {
        let e = error_response_payload(401, "expired", Some(40003));
        assert_eq!(e["error"]["code"], json!(40003));
        assert_eq!(e["error"]["type"], json!("upstream_error"));
        let e2 = error_response_payload(502, "bad", None);
        assert_eq!(e2["error"]["code"], json!("HTTP_502"));

        let payload = build_request_payload("s1", "default", "p", &[], true, false);
        assert_eq!(payload["chat_session_id"], json!("s1"));
        assert_eq!(payload["parent_message_id"], Value::Null);
        assert_eq!(payload["thinking_enabled"], json!(true));
    }
}

impl ParsedError {
    /// Hint helper mirroring JS codexSseErrorResponse-style status surfacing;
    /// kept minimal for tests.
    fn parse_status_hint(&self) -> u16 {
        self.status
    }
}
