# Configuration

Resolution order: **environment variables > CLI flags > `harness.toml`**.

## Environment variables

- `HARNESS_PROVIDER` — model provider (`anthropic`, `openai`, ...). Defaults to `anthropic`.
- `HARNESS_MODEL` — model name. **Required** if not provided another way.
- `HARNESS_BASE_URL` — custom base URL for OpenAI-compatible endpoints.
- `HARNESS_API_KEY` — explicit API key.
- `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` — used as API-key fallbacks.
- `HARNESS_DATABASE_URL` — Postgres DSN for server/session storage. When
  unset the server uses SQLite under `<cwd>/.harness`. Applies to `serve` and
  `db init`; local `run`/`sessions`/`memory` still use SQLite.
- `HARNESS_DATABASE_POOL_SIZE` — Postgres connection pool size (default 10).
- `HARNESS_SERVER_WORKSPACE` — default `--workspace` for `serve`; the CLI flag wins.
- `HARNESS_EVAL_MODEL` — judge model for `eval`; see [Turn metrics and eval](./observability.md).
- `HARNESS_APP_VERSION` — build identifier written to metrics and eval records.

## CLI flags

- `--provider`, `--model`, `--base-url`, `--api-key`
- `--workspace <path>` — working folder to run in (equivalent to `cd <path> && harness`). Discovery, `harness.toml`, `sessions.db`, and the agent backend all follow it. A relative path resolves against the current directory, and `~` expands. Applies to `run`, `sessions`, `memory`, `eval`, `db init`, and `serve`.

## `harness.toml`

```toml
[model]
provider = "openai"
model = "gpt-4o"
base_url = "https://api.example.com/v1"
# api_key = "..."   # better to use env vars

[compaction]
# trigger_tokens and trigger_messages are mutually exclusive
trigger_tokens = 12000
keep_messages = 20
```

## Compaction configuration

The harness can optionally replace deepagents' default summarization thresholds with explicit ones. Set **either** `trigger_tokens` **or** `trigger_messages`, not both.

| key | env override | default | meaning |
| --- | --- | --- | --- |
| `trigger_tokens` | `HARNESS_COMPACTION_TRIGGER_TOKENS` | unset | summarize after this many tokens |
| `trigger_messages` | `HARNESS_COMPACTION_TRIGGER_MESSAGES` | unset | summarize after this many messages |
| `keep_messages` | `HARNESS_COMPACTION_KEEP_MESSAGES` | `20` | messages retained after summarization |

When compaction is configured, the harness adds a `compact_conversation` tool to the model.

## Cache configuration

The harness caches answers per workspace and, on an exact or near match, injects the earlier turn's full work (question, tool calls, tool results, and answer) into the prompt as a bootstrap reference. The agent always runs and re-executes tools against current data, so cached material is context, never a verbatim result.

```toml
[cache]
response_cache = true
response_cache_ttl_seconds = 3600
response_cache_threshold = 0.9
# embeddings_model = "text-embedding-3-small"
```

| key | env override | default | meaning |
| --- | --- | --- | --- |
| `response_cache` | `HARNESS_RESPONSE_CACHE` | `true` | enable the answer cache |
| `response_cache_ttl_seconds` | `HARNESS_RESPONSE_CACHE_TTL_SECONDS` | `3600` | seconds before an entry expires |
| `response_cache_threshold` | `HARNESS_RESPONSE_CACHE_THRESHOLD` | `0.9` | similarity needed to reuse (clamped to 0–1) |
| `embeddings_model` | `HARNESS_EMBEDDINGS_MODEL` | unset | optional embedding model for semantic near-matches |

Per-request overrides: the API `use_cache: false` request field and the CLI `--no-cache` flag skip lookup/store for that turn. `response_cache` still decides whether the cache instance is built at all, so a per-request "on" cannot conjure a cache that configuration disabled.

Server-specific configuration lives in [Server mode](./server.md), and the judge model in [Turn metrics and eval](./observability.md).

### Caching and prompt stability

Prompt caching (Anthropic prefix caching, built into deepagents) keys on an exact prefix: tools, then the system prompt, then conversation. Anything that varies per turn or per request re-prices that prefix as fresh input. To keep cache hits:

- Keep prompt-authored content **static**: `GUARDRAILS.md`, `CLAUDE.md`/memory files, agent system prompts, and the harness `prompts.system` override must not embed dates, timestamps, session ids, or counters. A single "Today is {date}" line invalidates the prefix every turn. If the agent needs the current date, take it from the user's question or a tool result, not the prompt.
- `inject_request_context = true` appends per-request context to the system prompt, so it defeats prefix caching for every request that carries different context. Enable it only when the per-request context is worth more than the cache miss; stable per-user context is fine, varying per-request context is not.
- The answer cache does not depend on prompt authorship: it keys on the question text alone, so agents need no special instructions for it. Editing memory files mid-session changes the system prefix and costs one cache miss, after which caching resumes.
