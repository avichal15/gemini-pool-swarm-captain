# Gemini Pool Toolkit

Zero-leak Python 3.12 library and CLI (`gemini-pool`) utilizing OmniRoute's 35 active Google AI Studio keys in-memory for capabilities beyond single-turn OpenAI-compatible chat completions:

- **AI Studio Managed Agent (`antigravity-preview-09-2026`)** on `POST /v1beta/interactions` (`environment="remote"`, `background=True` + polling, key-pinned `previous_interaction_id`; **2,100 RPM / 3.5M TPM / 3,500 RPD** across 35 keys).
- **`gemini-4-hydrogen` Long Decode** (`> 65,536` up to `1,048,576` output tokens via `/v1beta/interactions` continuation hops and accurate context tracking via `initial_input_tokens + total_output_tokens + total_thought_tokens`).
- **Gemini 3.x & Gemma 4 Pool Execution** (`gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-3.5-flash-lite`, `gemma-4-26b-a4b-it` with 16K input TPM guard, and `gemma-4-31b-it` excluded by default unless `--allow-excluded`).
- **Files API (`files.upload`), Explicit Context Caching (`3.x`), and Batch API (`batches.create`)** pinned to the owning pool key.

## Setup (`uv`, Python 3.12+)

> **Why Python 3.12+?** OmniRoute's `storage.sqlite` uses SQLite FTS triggers with `IS DISTINCT FROM`, which requires `sqlite3 >= 3.39` (bundled in Python 3.12+, whereas Python 3.10's SQLite 3.37.2 cannot open it).

```powershell
cd C:\Users\avich\.gemini\antigravity\scratch\gemini-pool-toolkit
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
```

## CLI Usage

```powershell
# Inspect active pool metadata (counts & cooldowns only — zero secrets printed)
.\.venv\Scripts\gemini-pool.exe pool-status --json

# Inspect model matrix & 35x pool quotas
.\.venv\Scripts\gemini-pool.exe models

# Single-turn generateContent with pool rotation & per-model thinking validation
.\.venv\Scripts\gemini-pool.exe chat --model gemini-3.6-flash --thinking-level medium --prompt "Reply with OK."
.\.venv\Scripts\gemini-pool.exe chat --model gemma-4-26b-a4b-it --thinking-level minimal --prompt "Reply with OK."

# AI Studio Managed Agent (antigravity-preview-09-2026) via v1beta/interactions
.\.venv\Scripts\gemini-pool.exe agent --model gemini-4-hydrogen --environment remote --prompt "Reply with OK only."

# Gemini 4 Hydrogen Long Decode (>65K up to 1M output tokens)
.\.venv\Scripts\gemini-pool.exe long-decode --max-output-tokens 131072 --thinking-level high --prompt "Generate..."

# Files, Explicit Context Cache (3.x only), and Batch API offload
.\.venv\Scripts\gemini-pool.exe files upload .\large_doc.txt
.\.venv\Scripts\gemini-pool.exe cache create --model gemini-3.6-flash --prompt-file .\large_context.txt --ttl 3600s
# Batch & Long Decode
.\.venv\Scripts\gemini-pool.exe batch create --model gemini-4-hydrogen --prompt "Summarize..."
```

## MCP Server (`gemini-pool`) & `/swarm-captain`

- **MCP Entrypoint**: `gemini-pool-mcp` (`python -m gemini_pool_toolkit.mcp_server`) exposes `pool_status`, `pool_models`, `pool_antigravity_agent`, `pool_chat`, `pool_long_decode`, `pool_batch_submit`, and `pool_batch_status` over `stdio`.
- **Lean Orchestration Skill**: [skills/swarm-captain/SKILL.md](skills/swarm-captain/SKILL.md) (installed globally at `~/.gemini/config/skills/swarm-captain/SKILL.md`) works in two modes — **Real `/swarm` Pane Hybrid** (live Swarm Overview + `swarm` board workers using `custom-*` 35-key models & `gemini-pool` MCP tools, wired via [reference/AGENTS-swarm-hybrid-rule.md](reference/AGENTS-swarm-hybrid-rule.md)) and **Standalone Captain** (`gemini-pool` MCP + `invoke_subagent(TypeName="self")` + Verifier Gate) — without touching built-in `/swarm` (archived under `reference/native_swarm-baseline/`).
- **Self-Hosted Docker Worker**: See [docker/README.md](docker/README.md) (`gemini-pool env-create` + `docker compose`).

## Tests

```powershell
# Offline unit tests + real 35-key read-only pool load check (zero network calls)
.\.venv\Scripts\pytest.exe -v

# Include live non-destructive AI Studio & antigravity-preview-09-2026 smoke checks
$env:GEMINI_POOL_LIVE = "1"
.\.venv\Scripts\pytest.exe -v
```
