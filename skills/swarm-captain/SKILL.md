---
name: swarm-captain
description: >-
  Dual-mode multi-agent workflow combining the 35-key AI Studio `gemini-pool`
  MCP server with either the real Antigravity `/swarm` pane UI (Option 3 hybrid)
  or lean `invoke_subagent(TypeName="self")` workers, mandatory independent
  verification, and automatic 3-layer fallback. Leaves built-in `/swarm` intact.
---

# Swarm Captain (`gemini-pool` + Real `/swarm` Pane Support)

Keep the coordinator context small, avoid endless loops, and enforce independent verification while using your 35 AI Studio keys and local edit workers.

## Mode Selection

- **Real `/swarm` Pane Mode (Default when `swarm` tools are present / user invokes `/swarm` with `gemini-pool`)**:
  1. Run normal `/swarm` coordination (`swarm{action:"title"}`, `swarm_pane` `plan.json` for the live Overview pane, `swarm{action:"add"}`, `post_message`, `swarm_wait`, `read_board`) — built-in `native_swarm` rules stay authoritative.
  2. Call `swarm{action:"models", all:true}` to inspect live quotas + `custom-*` models (`gemini-3.5-flash-lite` 17.5K RPD / `gemini-3.8-flash` / `gemini-3.6-flash` on OmniRoute `:20128`) and assign lighter worker models when requested or when conserving primary model quota.
  3. In scout/research/bulk worker briefs, instruct workers to call `gemini-pool` MCP tools (`pool_antigravity_agent` `3,500 RPD`, `pool_chat` with `gemma-4-26b-a4b-it` `<=15K` `504K RPD` or `gemini-3.5-flash-lite` `17.5K RPD`, `pool_long_decode`).
  4. Give parallel local file-edit authors `workspace:"share"` with disjoint `1–2` file ownership, always include a `/swarm` `verifier` worker (`workspace:"inherit"`) that runs real tests before `@coordinator [done]`, and use `swarm{action:"model"}` (never `kill`+`add`) if any worker hits quota/`503`.

- **Standalone Captain Mode (When `swarm` tools are absent, e.g. `/swarm-captain` alone)**:
  1. **Coordinator Context Guard**: Only plan splits, dispatch micro-tasks, and read `<=8`-line summaries.
  2. **Scout & Micro-Tasks (`gemini-pool` MCP)**: `pool_antigravity_agent` (`environment="remote"` or self-hosted Docker `env_id`), `pool_chat` (`gemma-4-26b-a4b-it` `<=15K` / `gemini-3.5-flash-lite`), `pool_long_decode`. Note: pass `pinned_key_index` when continuing `previous_interaction_id`.
  3. **Local Edit Micro-Workers**: `invoke_subagent(TypeName="self", Role="Local Edit Worker (<slice>)", Model="flash"|"inherit")` with `1–2` disjoint files per worker (`run_workflow` for 5+ files).
  4. **Mandatory Independent Verifier Gate**: Fresh `invoke_subagent(TypeName="self", Role="Independent Verifier Gate", Model="inherit")` running real tests/lint/build commands before completion.

## 3-Layer Fallback (Never Terminate on Upstream Failures)
1. `gemini-pool` rotates across all 35 keys on `429`/`503`.
2. If all 35 keys fail on one model, `pool_chat` and `pool_antigravity_agent` (`allow_fallback=True`) fail over (`gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite`) and report `fallback_used: true` + `model_used`.
3. If AI Studio is unreachable, `/swarm` switches workers via `swarm{action:"model"}` and standalone mode continues with `invoke_subagent(TypeName="self", Model="inherit")` (active IDE model, e.g. Gemini 4 Hydrogen), noting any fallback clearly.
