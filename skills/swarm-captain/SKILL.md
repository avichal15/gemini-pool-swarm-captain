---
name: swarm-captain
description: >-
  Fast, lean coordinator workflow that offloads research, micro-tasks, and
  long-decode work across the 35-key AI Studio Gemini Pool MCP server
  (`pool_antigravity_agent`, `pool_chat`, `pool_long_decode`) so the main
  coordinating agent keeps its context tiny. Does not modify built-in `/swarm`.
---

# Swarm Captain

Coordinate work in three tight steps without bloating your own context window or launching endless verification loops.

## 1. Route Each Slice to the Cheapest Capable Lane

| Workload | Tool / Lane | Why & Pool Capacity |
|---|---|---|
| Deep web research, doc synthesis, data scripts, isolated code checks | `pool_antigravity_agent` (`environment="remote"` or self-hosted Docker `env_id`) | **2,100 RPM / 3.5M TPM / 3,500 RPD**. Heavy multi-step loops and ~135K compaction run remotely; zero coordinator tokens spent. |
| High-volume short prompts (`<=15K` input: classification, extraction, summaries) | `pool_chat` (`model="gemma-4-26b-a4b-it"`, `thinking_level="minimal"`) | **1,050 RPM / 504K RPD**. Keep prompts `<15K` tokens (16K TPM/key cap). |
| Medium-context micro-workers (`>15K` input, 1M ctx) | `pool_chat` (`model="gemini-3.5-flash-lite"`, `thinking_level="minimal"`) | **525 RPM / 8.75M TPM / 17.5K RPD**. Ideal high-RPD subagent lane. |
| Long output (`>65K` up to `1M` tokens) | `pool_long_decode` (`model="gemini-4-hydrogen"`) | Automated continuation stitching on `/v1beta/interactions`. |
| Local workspace multi-file edits | `invoke_subagent` (`TypeName: "ag-mesh-worker"`, `Model: "flash"` / `"inherit"`) or self-hosted `environment_id` | Assign disjoint file ownership; never let two workers edit the same file. |

## 2. Keep Fan-Out Lean & Parallel

- Split independent items into self-contained briefs (`<=12` lines each).
- For `pool_antigravity_agent` with follow-ups (`previous_interaction_id`), always pass the returning `pinned_key_index` so state stays on the originating GCP project.
- Never paste raw secrets (`AIza...`, `.env` keys) into briefs or outputs.

## 3. Synthesize and Stop

- Verify changed files/tests once after worker completion (if local files were edited).
- Reply in concise bullets (`<=10` lines). Stop immediately once criteria are met.
