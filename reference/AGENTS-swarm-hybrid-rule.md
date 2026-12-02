# Global Coordinator Rule for Real `/swarm` + `gemini-pool` Hybrid

Mirrors the active section in `C:\Users\avich\.gemini\config\AGENTS.md`:

- Keep built-in `native_swarm` untouched (`reference/native_swarm-baseline/` holds a read-only copy).
- When running `/swarm` with `gemini-pool`:
  - Keep `swarm_pane` (`plan.json`) active for the live Swarm Overview UI.
  - Pass `all:true` to `swarm{action:"models", all:true}` to inspect `custom-*` 35-key OmniRoute workers (`gemini-3.5-flash-lite`, `gemini-3.8-flash`, `gemini-3.6-flash`, `gemini-4-hydrogen`).
  - Instruct `/swarm` research/extraction workers to call `gemini-pool` MCP tools (`pool_antigravity_agent` 3,500 RPD, `pool_chat` 504K RPD on Gemma 4 26B / 17.5K RPD on 3.5 Flash Lite, `pool_long_decode`).
  - Use `workspace:"share"` with disjoint `1–2` file ownership for concurrent authors, plus a dedicated `verifier` (`workspace:"inherit"`), and use `swarm{action:"model"}` on quota/503 errors.
