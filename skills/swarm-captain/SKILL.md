---
name: swarm-captain
description: >-
  Resilient, context-light multi-agent coordinator that combines 35-key AI
  Studio pool offloading (`gemini-pool` MCP) with local `invoke_subagent`
  micro-workers for laptop file edits, a mandatory independent verifier gate,
  and automatic native Gemini 4 Hydrogen / IDE fallback. Leaves built-in `/swarm` untouched.
---

# Swarm Captain

Keep the coordinating agent's context tiny and sharp while handling real projects on your laptop with many small, focused workers, strict verification, and zero single-point-of-failure stops.

## Core Architecture (4 Compact Stages)

### 1. Coordinator Context Protection (Never Do Heavy Work Inline)
- As coordinator, **only** plan the split, dispatch small scoped slices, read compact summaries (`<=8` lines per worker), and invoke the verifier.
- Never read huge files or write large multi-file implementations inline in the coordinator thread.

### 2. Scout & Research Micro-Tasks (AI Studio 35-Key Pool)
- **Web research, docs, scripts, isolated data analysis**: Call `pool_antigravity_agent` (`environment="remote"` or self-hosted Docker `env_id`, `3,500 RPD` pool + auto fallback). Note: always pass `pinned_key_index` when continuing via `previous_interaction_id`.
- **High-volume short micro-prompts (`<=15K` input)**: Fan out parallel `pool_chat` calls using `model="gemma-4-26b-a4b-it", thinking_level="minimal"` (**504K RPD** pool) or `model="gemini-3.5-flash-lite", thinking_level="minimal"` (**17.5K RPD** pool, 1M context).
- **`>65K` output generation**: Use `pool_long_decode`.

### 3. Local File-Edit Micro-Workers (`invoke_subagent` on Laptop Projects)
- Split local codebase edits into **small disjoint slices** (`1–2` files per worker, clear ownership, zero overlapping edits).
- Spawn parallel local workers using:
  - `invoke_subagent(TypeName="self", Role="Local Edit Worker (<slice>)", Model="flash")` (or `Model="inherit"` for complex edits; `"self"` is always verified to carry `read_file`, `write_file`, `edit_file`, `run_command`, `send_message`).
  - Or for large programmatic fan-outs across 5+ files, use `run_workflow` (`model="flash"` / `"flash_lite"` / `"inherit"`).
- **Mandatory Worker Standard**: Every edit worker must read target line ranges before editing and produce zero placeholders (`// TODO`, stubs).

### 4. Mandatory Verifier Gate & Resilience Fallback
- **Never skip verification**: Before claiming done on any code/config change, spawn a fresh independent verifier (`invoke_subagent(TypeName="self", Role="Independent Verifier Gate", Model="inherit")`) — never let an edit worker grade itself. The verifier must run real project tests/lint/build commands and report exact exit codes and edge cases.
- **Resilient 3-Layer Fallback (Never Terminate on Upstream Failures)**:
  1. `gemini-pool` rotates across all 35 keys on `429`/`503`.
  2. If all 35 keys fail on a model, `pool_chat` and `pool_antigravity_agent` (`allow_fallback=True`) automatically fail over (`gemini-4-hydrogen -> gemini-3.8-flash -> gemini-3.6-flash -> gemini-3.5-flash-lite`) and return `fallback_used: true` + `model_used`.
  3. If AI Studio is completely unavailable or a task needs local IDE access when MCP fails, **immediately continue using native `invoke_subagent(TypeName="self", Model="inherit")`** (which runs on your active Antigravity model such as Gemini 4 Hydrogen / Claude Opus) and note any fallback clearly in the final summary.

## Hard Stop
- Deliver concise verified results (`<=12` lines). Do not enter endless self-audit loops once the Verifier reports `PASS`.
