# rustcore — 9Router Rust fast-path

Native Rust rewrite of the 9Router gateway hot path + executor layer ported 1:1
from `open-sse/executors` (Node/JS).

## What's here

- **Gateway** (`main.rs`): `/v1/chat/completions` with API-key auth (SQLite
  `apiKeys`, per-key `allowedModels`), RPM/TPM rate limiting, SSE streaming
  pass-through, native executor dispatch with Node fallback.
- **Executor trait + retry engine** (`executors/base.rs`): port of
  `open-sse/executors/base.js` — per-status retry budgets, URL fallback
  traversal, error parsing.
- **Ported executors** (`executors/*.rs`), each with unit tests:
  | module | JS source | lines |
  |---|---|---|
  | `glm.rs` | oauth/providers/glm.js + registry | OAuth device flow |
  | `zcode.rs` | zcode.js | 684 |
  | `kiro.rs` | kiro.js (AWS EventStream binary protocol) | 1302 |
  | `gemini_cli.rs` | gemini-cli.js | 89 |
  | `gemini_web.rs` | gemini-web.js + geminiWebToolBridge.js | 756 |
  | `deepseek_web.rs` | deepseek-web.js + tool bridge + Keccak-p[1600,23] PoW solver | 1177 |
  | `kimi_web.rs` | kimi-web.js (Connect protocol framing) | 492 |
  | plus `antigravity.rs`, `codex.rs`, `grok_cli.rs`, `opencode.rs`, `default.rs` |
- **Usage accounting** (`usage/mod.rs`): port of `usageDb.js` — insert with
  dedup, daily rollup, cost calc, cache-token savings.
- **OAuth** (`oauth/mod.rs`): port of `providers/antigravity.js` — PKCE S256,
  token exchange, project onboarding.
- **Model registry** (`models/`).

## Status

- 202 unit tests, all green.
- Native dispatch: glm / zcode / deepseek-web / gemini-web / gemini-cli /
  kimi-web / kiro / antigravity. Credentials + proxy-pool routing + 401
  refresh (zcode JWT) read from the same SQLite DB as Node.
- Not yet native: OpenAI↔Claude format translation (upstream wire format is
  passed through raw); exact token counts from SSE (request-time estimate).

## Build

```bash
cargo build --release
cargo test
RUSTCORE_DB=/path/to/data.sqlite ./target/release/rustcore
```

Gaps per module are documented in each file's header comment.
