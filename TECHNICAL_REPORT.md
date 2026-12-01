# Technical Analysis & Implementation Report: Gemini 3.x / Gemma 4 / Hydrogen 1M / AI Studio Antigravity Integration

## Executive Summary

Across Google AI Studio's 35 active project API keys (`C:\Users\avich\.omniroute\storage.sqlite`) and OmniRoute `3.8.54` (`127.0.0.1:20128`), we diagnosed and resolved all runtime compatibility gaps for `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemma-4-26b-a4b-it`, and `gemini-4-hydrogen`, while empirically benchmarking `gemma-4-31b-it` and building a zero-leak Python 3.12 toolkit (`C:\Users\avich\.gemini\antigravity\scratch\gemini-pool-toolkit\`) that unlocks Google AI Studio's `Antigravity` (`antigravity-preview-09-2026` on `/v1beta/interactions`), `gemini-4-hydrogen` Long Decode (`>65,536` up to `1,048,576` output tokens), Explicit Context Caching (`3.x`), Files API, and Batch API offload.

| Model / Agent | Per-Key AI Studio Quota | 35-Key Pool Aggregate | Context / Output | Supported `thinkingLevel` | Routing & Inclusion Verdict |
|---|---|---|---|---|---|
| `gemini-4-hydrogen` | 5 RPM / 250K TPM / 20 RPD | 175 RPM / 8.75M TPM / 700 RPD | 1,048,576 unified / 65,536 sync (1,048,576 Long Decode) | `low`, `medium`, `high` (def), `xhigh` (`minimal` -> 400) | **Include** in IDE (`240K` safe ceiling), OmniRoute, & Toolkit |
| `gemini-3.8-flash` | 5 RPM / 250K TPM / 20 RPD | 175 RPM / 8.75M TPM / 700 RPD | 1,048,576 in / 65,536 out | `low`, `medium` (def), `high` (`minimal` -> 400) | **Include** in IDE (`240K`), OmniRoute, & Toolkit |
| `gemini-3.6-flash` | 5 RPM / 250K TPM / 20 RPD | 175 RPM / 8.75M TPM / 700 RPD | 1,048,576 in / 65,536 out | `minimal`, `low`, `medium` (def), `high` | **Include** in IDE (`240K`), OmniRoute, & Toolkit |
| `gemini-3.5-flash-lite` | 15 RPM / 250K TPM / 500 RPD | 525 RPM / 8.75M TPM / 17.5K RPD | 1,048,576 in / 65,536 out | `minimal` (def), `low`, `medium`, `high` | **Include** in IDE (`240K`), OmniRoute, & Toolkit |
| `gemma-4-26b-a4b-it` | 30 RPM / **16K TPM** / 14.4K RPD | 1,050 RPM / 560K TPM / 504K RPD | 262,144 in / 32,768 out | `minimal`, `high` only (or omitted; `low`/`med`/`xhigh`/`thinkingBudget` -> 400) | **Include** in OmniRoute & Toolkit (16K input guard); **Exclude** from IDE |
| `gemma-4-31b-it` | 30 RPM / **16K TPM** / 14.4K RPD | 1,050 RPM / 560K TPM / 504K RPD | 262,144 in / 32,768 out | `minimal`, `high` only (or omitted) | **Exclude** from IDE & active OmniRoute registry (`21–37s` latency + 16K TPM); opt-in only in Toolkit (`--allow-excluded`) |
| `antigravity-preview-09-2026` | 60 RPM / 100K TPM / 100 RPD | 2,100 RPM / 3.5M TPM / 3,500 RPD | 1,048,576 (~135K compact) / 65,536 out | Managed by `agent_config.model` | **Toolkit (`/v1beta/interactions`)**; separate from local IDE OAuth |

---

## R1. Model Support, `gemma-4-31b-it` Viability & OmniRoute Compatibility Fixes

### 1.1 Empirical Gemma 4 Viability Analysis (`gemma-4-26b-a4b-it` vs `gemma-4-31b-it`)

Live probes against `generativelanguage.googleapis.com/v1beta` (`x-goog-api-key`) resolved two ambiguities from static inspection:

1. **Free Tier Input TPM Ceiling (`16,000` TPM/key)**: Sending a ~17.2K-token synthetic prompt to either model on an unthrottled key immediately triggered HTTP `429 RESOURCE_EXHAUSTED`:
   - `gemma-4-26b-a4b-it` (`231 ms`): `"Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 16000, model: gemma-4-26b, description: Generate"`
   - `gemma-4-31b-it` (`242 ms`): `"Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_input_token_count, limit: 16000, model: gemma-4-31b, description: Generate"`
   - Both models are Free-Tier-only on the Gemini Developer API (`pricing.md#gemma-4`: Paid Tier `Not available`).

2. **Thinking Parameter Behavior**:
   - Both models accept `thinkingLevel: "minimal"` (suppresses thinking tokens; `thoughtsTokenCount` absent) and `thinkingLevel: "high"`, and default to thinking when `thinkingConfig` is omitted.
   - Both models reject `thinkingLevel: "low"`, `"medium"`, `"xhigh"` (`400 INVALID_ARGUMENT: "Thinking level is not supported for this model."`) and reject `thinkingBudget` (`400 INVALID_ARGUMENT: "Thinking budget is not supported for this model."`). `includeThoughts: false` acts as a no-op when thinking is enabled.

3. **Latency & Throughput (`gemma-4-31b-it` vs `gemma-4-26b-a4b-it`)** on `"Reply with OK."` (5 prompt tokens):
   - `gemma-4-26b-a4b-it` (MoE, ~4B active): `1,008 ms` (`minimal`), `1,624 ms` (`high`), `2,551 ms` (default sync), `1,074 ms` TTFT (`2,758 ms` total SSE stream).
   - `gemma-4-31b-it` (Dense 31B): **`20,731 ms`** (`minimal`), **`21,052 ms`** (default sync), **`25,268 ms` TTFT** (`25,553 ms` total SSE), **`32,411 ms`** (`high`), **`37,373 ms`** (`includeThoughts: true`), plus occasional `503 UNAVAILABLE`.

**Viability Verdict**:
- **Exclude `gemma-4-31b-it` from Antigravity IDE (`custom_models.json`) and OmniRoute's active `gemini` registry**: `21–37s` tiny-prompt latency (`25.3s` TTFT) paired with a hard `16,000` input TPM/key cap makes it unusable for interactive IDE or general gateway routing, while `gemma-4-26b-a4b-it` is ~10x faster and `gemini-3.5-flash-lite` (`500` RPD, `250K` TPM, `0.6–1.1s`) dominates it on speed, context, and quota. `gemma-4-31b-it` remains available in `gemini-pool-toolkit` strictly behind an explicit opt-in (`--allow-excluded` / `allow_excluded=True`).
- **Exclude `gemma-4-26b-a4b-it` from Antigravity IDE `custom_models.json`**, because IDE system prompts + tool schemas routinely exceed 16K tokens per request. Include it in OmniRoute (`262,144` context spec, `30 RPM / 16K TPM / 14.4K RPD` per key) and `gemini-pool-toolkit` (with a 16K input token guard) for fast short-prompt classification/extraction across the 504K RPD pool.

### 1.2 OmniRoute Runtime Architecture & Patches 17–22

OmniRoute `3.8.54` (`C:\Users\avich\AppData\Roaming\npm\node_modules\omniroute\`) runs as a prebuilt Next.js standalone bundle (`dist\server-ws.mjs` -> `dist\server.js` -> `dist\.build\next\server\chunks\*.js`, 22,539 chunks). `geminiRateLimits.json` is compiled directly into JS chunks (`dist\open-sse\config\geminiRateLimits.json` does not exist on disk). The Windows Scheduled Task `OmniRoute Session Sync` (`C:\omni\scripts\integrated-runtime.mjs:150-152`) injects `NODE_OPTIONS=--require=C:\omni\bridge\omniroute-gemini-web-argon.cjs`, which hooks `Module._extensions[".js"]` and invokes `applyHydrogenAndPoolPatches()` in `C:\omni\bridge\omniroute-hydrogen-fix.cjs`.

We implemented **Patches 17–22** in `C:\omni\bridge\omniroute-hydrogen-fix.cjs` (keeping all prior `gemini-4-hydrogen*` Patches 1–16 intact):

| Patch | Target Module (Source Equivalent) | Compiled Chunks | Fix Applied |
|---|---|---|---|
| **17** | `open-sse/config/providers/registry/gemini/index.ts` | 8 | Registered `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemma-4-26b-a4b-it`, and enriched `gemini-3.8-flash` (`low/medium/high`, `65536` out); excluded `gemma-4-31b-it`. Guarded specifically against the `gemini` entry so existing `openrouter`/`nvidia` entries never mask injection. |
| **18** | `src/shared/constants/modelSpecs.ts` | 4 | Fixed `GEMINI_36_FLASH_MODEL_SPEC` (`supportsThinking: !0`, `["minimal","low","medium","high"]`, default `"medium"`), added bare `"gemini-3.6-flash"`, added `geminiThinkingLevels: ["low","medium","high"]` + tier defaults (`high`/`medium`/`low`, never `minimal`) to all 5 `gemini-3.8-flash*` entries, and added `"gemma-4-26b-a4b-it"` (`contextWindow: 262144`, `maxOutputTokens: 32768`, `supportsThinking: !1`). |
| **19** | `open-sse/services/thinkingBudget.ts` | 2 | Updated `isGeminiThinkingLevelModel` regex from `3\.8` to `3\.(?:5-flash-lite|6|8)` so `3.5-flash-lite` and `3.6-flash` match natively. |
| **20** | `open-sse/config/geminiRateLimits.json` | 4 | Fixed `"gemma-4-26b-it"` typo -> `"gemma-4-26b-a4b-it"` and `rpm: 16000` -> `30` (`rpm: 30, rpd: 14400, tpm: 16e3`), fixed `gemma-4-31b-it`, and added `gemini-3.8-flash` (`5/20/25e4`), `gemini-3.6-flash` (`5/20/25e4`), `gemini-3.5-flash-lite` (`15/500/25e4`), and `gemini-4-hydrogen` (`5/20/25e4`). |
| **21** | `open-sse/services/geminiRateLimitTracker.ts` + `chatCore.ts` / `executeProviderRequest.ts` / `nonStreamingResponse.ts` / `streamingTail.ts` | 4 tracker + 5 `chatCore` | **Fixed critical global pool throttle**: previously `dailyCounts`/`minuteWindows`/`tokenWindows` were module-local `Map`s keyed only by stripped model ID, meaning `tpm: 16e3` or `25e4` capped all 35 keys combined to 1 key's limit. Replaced the tracker across all 4 chunks with a `globalThis[Symbol.for("__omniroute_gemini_rl__")]` store keyed by `connId ? "${connId}::${stripped}" : stripped` (normalizing `gemini-4-hydrogen-*` -> `gemini-4-hydrogen`) and threaded `connectionId` through all 4 `chatCore` call sites (`isTpmExhausted`, `incrementRequestCount`, non-streaming `incrementTokenUsage`, streaming `incrementTokenUsage`). |
| **22** | `openai-to-gemini.ts`, `claude-to-gemini.ts`, `src/shared/constants/visionModels.ts` | 6 translator + 13 vision | Replaced `model.startsWith("gemma-4")` with `/^(?:gemini\/)?gemma-4/i.test(model)` so `gemini/gemma-4-*` suppresses invalid `thinkingConfig` injection; added `"gemma-4"` to `VISION_MODEL_ID_FRAGMENTS`. |

---

## R2. Standalone Full-Capability Environment (`gemini-pool-toolkit`)

Built at `C:\Users\avich\.gemini\antigravity\scratch\gemini-pool-toolkit\` using `uv` with **Python `3.12.10`** (`sqlite3 3.49.1`):
- **Why Python 3.12+ is mandatory**: `C:\Users\avich\.omniroute\storage.sqlite` defines FTS triggers (`memory_fts_au`) using SQLite `IS DISTINCT FROM` syntax (`>= 3.39.0`). Default system Python `3.10.5` bundles `sqlite3 3.37.2` and fails with `sqlite3.DatabaseError: malformed database schema (memory_fts_au) - near "DISTINCT": syntax error`.
- **Installed packages**: `google-genai==3.6.1`, `cryptography==50.0.2`, `httpx==0.29.0`, `pytest==9.2.0`.
- **Modules**:
  - `pool.py`: Read-only SQLite access (`file:...?mode=ro`), in-memory AES-256-GCM decryption (`scrypt` salt `"omniroute-field-encryption-v1"` + legacy dynamic-salt fallback matching `src/lib/db/encryption.ts`), `PoolKey` secret redaction, and per-`(key_index, model_id)` cooldowns (`503` 15s fast-rotate, `429` TPM/RPM 62s vs RPD next midnight `America/Los_Angeles`).
  - `models.py`: Verified thinking-level and quota matrix (`validate_thinking_level`, `guard_input_budget` enforcing `gemma-4-31b-it` exclusion and `16,000`-token Gemma 4 input guard).
  - `interactions.py`: `v1beta/interactions` client for `antigravity-preview-09-2026` and `gemini-4-hydrogen` Long Decode (`>65,536` up to `1,048,576` output tokens via `background=True` + `continuation_token` stitching).
  - `context_ops.py`: `google-genai` wrapper with `HttpRetryOptions(attempts=1)` (so 503 rotates across 35 keys immediately instead of retrying one key), `files.upload`, `caches.create` (`3.x` only), and `batches.create`.
  - `cli.py`: `gemini-pool` CLI (`pool-status`, `models`, `chat`, `agent`, `long-decode`, `files`, `cache`, `batch`).

---

## R3. Context Window & Output Optimization (`240K` Ceiling vs `1M` Input / `65,536` Output)

### 3.1 Why AI Studio IDE Slots Use `contextWindow: 240000` + `75%` Auto-Compaction

Per `gemini-api-guides/rate-limits.md` and AI Studio quota telemetry:
- Google AI Studio enforces **`250,000` input TPM per GCP project** on Free Tier (`gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`).
- Across 35 keys/projects, OmniRoute's round-robin pool yields **`8,750,000` aggregate TPM** (`35 × 250K`), **but cannot split a single >250K-token prompt across multiple keys**. Any single request exceeding 250K input tokens hits `429 RESOURCE_EXHAUSTED` on whichever key receives it.
- Setting `contextWindow: 240000` with `compactionThresholdPercent: 75` (~180K compaction trigger) in `C:\Users\avich\.gemini\antigravity\custom_models.json` keeps single-turn IDE requests safely below the 250K per-key wall while leaving headroom for system instructions, tool schemas, and intra-turn growth.
- Note on `gemini-4-hydrogen` vs `3.x`: `gemini-4-hydrogen` (`models/gemini-4-hydrogen.md`) has a **unified `1,048,576`-token window** shared across `input + thinking + output` (and supports **implicit caching only** with a 95% discount above 4,096 prefix tokens + >=2,050 new tokens), whereas `gemini-3.8-flash`, `3.6-flash`, and `3.5-flash-lite` provide separate `1,048,576` input / `65,536` output budgets and support explicit `caches.create`.

### 3.2 How to Utilize the Full `1,048,576` Input & `65,536`–`1,048,576` Output Capacity

1. **Interactive IDE >240K–1M Context**: Use the preserved `models/agy/gemini-4-hydrogen` / `models/agy/gemini-4-hydrogen-xhigh` (`contextWindow: 1048576`, `maxOutputTokens: 262144`, backed by 8 active `agy` OAuth accounts) or `models/gemini-web/gemini-4-hydrogen` (`:8765`, `1048576`) in `custom_models.json`.
2. **>65,536 up to 1,048,576 Output (Long Decode)**: Standard OpenAI `/v1/chat/completions` caps at `65,536` synchronous output tokens (`background=False`). `gemini-pool long-decode` calls `POST /v1beta/interactions` on `gemini-4-hydrogen` with `background=True`, `max_output_tokens > 65536`, and `continuation_token` stitching across hops on the same pinned key, tracking true context growth via `initial_input_tokens + total_output_tokens + total_thought_tokens` (avoiding `total_input_tokens` double-counting across hops per `long-decode.md`).
3. **>250K Input / Bulk 1M Workloads**:
   - **Batch API (`gemini-pool batch create`)**: Offloads `generateContent` workloads to the separate Batch API enqueued token pool (3M+ Tier-1 enqueued TPM, 50% cost reduction on paid tier, 24h SLA).
   - **Files API (`gemini-pool files upload`)**: Uploads multimodal/large files up to `2 GB/file` (`20 GB/project`, `48h TTL`) pinned to a single pool key.
   - **35-Project Sharding**: Splits large corpus analysis into `<=240K`-token slices dispatched concurrently across the 35 projects (`8.75M` aggregate TPM).

---

## R4. Deep Dive & Utilization of AI Studio `Antigravity` (`Agents`)

### 4.1 What It Is vs Local Antigravity IDE

Per official Gemini API documentation (`antigravity-agent.md`, `models/antigravity-preview-09-2026.md`, `agent-environment.md`) and live API probes:
- Google AI Studio's **Antigravity** (`Agents`: **60 RPM / 100K TPM / 100 RPD** per project) is the hosted/self-hosted Managed Agent `antigravity-preview-09-2026` exposed on **`POST /v1beta/interactions`**.
- Official documentation states: *"It is built with Gemini 4 Hydrogen and uses the same harness as the Antigravity IDE."* It executes bash/Python/Node inside a Google-hosted Linux sandbox (`environment="remote"`) or self-hosted worker (`POST /v1beta/environments {"mode": "self_hosted"}`), reads `.agents/AGENTS.md` and `.agents/skills/<name>/SKILL.md`, compacts context at ~135K within a `1,048,576` input / `65,536` output window, and supports `gemini-4-hydrogen` (default), `gemini-4-carbon`, `gemini-4-argon`, `gemini-4-neon`, `gemini-3.8-flash`, `gemini-3.6-flash`, and `gemini-3.5-flash-lite`.
- **Does it supply quota to the local Antigravity IDE?** **No.** The local Antigravity IDE's `agy` quota comes from the 8 Google OAuth accounts in `storage.sqlite`, whereas AI Studio `Antigravity` is a remote API endpoint authenticated via `x-goog-api-key` across the 35 GCP projects (**`2,100 RPM / 3.5M TPM / 3,500 RPD`** aggregate pool capacity). Sandbox compute is free during preview; inference bills against the `Agents` quota.

### 4.2 Observed API Contract & Pool Invocation

Live probes on `POST /v1beta/interactions`:
- Omitting `environment` immediately fails (`400`, `invalid_request`: `"Missing required field 'environment'"`).
- Calling with `{"agent": "antigravity-preview-09-2026", "environment": "remote", "input": "Reply with OK only."}`:
  - Sync mode completed in **`33,492 ms`** (`status: "completed"`, `environment_id`, `total_input_tokens: 5451` base harness overhead, `total_thought_tokens: 21`, `total_output_tokens: 5`).
  - `background=True` returned `in_progress` in **`6,329 ms`** and completed on poll 10 (~33s) with `3,402` cached tokens (62.4% implicit cache hit).
- Unsupported parameters (`temperature`, `top_p`, `top_k`, `stop_sequences`, `max_output_tokens`, structured JSON output, audio/video/PDF inputs, uppercase MCP server names) return `400 Bad Request`; use `agent_config.max_total_tokens` instead, and always pin `previous_interaction_id` to the originating pool key (`gemini-pool agent --key-index N --previous-interaction-id ...`).

---

## R5. Secret & Credential Hygiene

- `storage.sqlite` and `.env` (`STORAGE_ENCRYPTION_KEY`) are read strictly in-memory (`pool.py`); `PoolKey.__repr__`, `__str__`, `status_summary()`, and `redact_secrets()` strip `AIza...`, `enc:v1:...`, and `sk-...` patterns from outputs and errors.
- `C:\Users\avich\.gemini\antigravity\custom_models.json` reused the existing `:20128` `encrypted: true` + `apiKey` block verbatim in JSON without decrypting or logging it.
- Zero decrypted API keys, `.env` secrets, JWTs, or encrypted key strings appear in any source file, test file, CLI output, or this report.
