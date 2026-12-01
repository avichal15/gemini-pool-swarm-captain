"""Stdio MCP server exposing 35-key AI Studio Pool, Antigravity Agent, and Long Decode tools."""

from __future__ import annotations

import threading
from typing import Any

from mcp.server.mcpserver import MCPServer

from .context_ops import generate_content_with_pool, get_batch_status, submit_batch
from .interactions import run_antigravity_agent, run_long_decode
from .models import AGENT_SPECS, list_models
from .pool import GeminiKeyPool, redact_secrets

mcp = MCPServer("gemini-pool")
_POOL_LOCK = threading.Lock()
_POOL: GeminiKeyPool | None = None


def _get_pool() -> GeminiKeyPool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = GeminiKeyPool.from_omniroute()
        return _POOL


@mcp.tool()
def pool_status() -> dict[str, Any]:
    """Return active 35-key pool size and per-(key, model) cooldown metadata (zero secrets)."""
    return _get_pool().status_summary()


@mcp.tool()
def pool_models(include_excluded: bool = False) -> dict[str, Any]:
    """List supported Gemini/Gemma models, thinking levels, and 35-key pool quotas."""
    models = list_models(include_excluded=include_excluded)
    return {
        "models": [
            {
                "model_id": m.model_id,
                "context_window": m.context_window,
                "sync_max_output": m.sync_max_output,
                "long_decode_max_output": m.long_decode_max_output,
                "thinking_levels": list(m.thinking_levels),
                "default_thinking_level": m.default_thinking_level,
                "viable_for_ide": m.viable_for_ide,
                "excluded_by_default": m.excluded_by_default,
                "pool_35x_quota": {"rpm": m.pool_rpm, "tpm": m.pool_tpm, "rpd": m.pool_rpd},
            }
            for m in models
        ],
        "agents": {
            aid: {
                "agent_id": a.agent_id,
                "context_window": a.context_window,
                "max_output_tokens": a.max_output_tokens,
                "supported_models": list(a.supported_models),
                "pool_35x_quota": {"rpm": a.pool_rpm, "tpm": a.pool_tpm, "rpd": a.pool_rpd},
            }
            for aid, a in AGENT_SPECS.items()
        },
    }


@mcp.tool()
def pool_antigravity_agent(
    prompt: str,
    model: str = "gemini-4-hydrogen",
    environment: str = "remote",
    max_total_tokens: int | None = None,
    previous_interaction_id: str | None = None,
    pinned_key_index: int | None = None,
    background: bool = True,
    timeout_s: float = 300.0,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Delegate an autonomous task to AI Studio Antigravity (2,100 RPM / 3.5M TPM / 3,500 RPD pool).

    Keeps heavy reasoning, search, URL reading, and sandbox execution out of coordinator context.
    Pass `environment="remote"` (cloud sandbox) or a self-hosted `environment_id`.
    """
    pool = _get_pool()
    res = run_antigravity_agent(
        pool,
        prompt,
        model=model,
        environment=environment,
        max_total_tokens=max_total_tokens,
        previous_interaction_id=previous_interaction_id,
        pinned_key_index=pinned_key_index,
        background=background,
        timeout_s=timeout_s,
        allow_fallback=allow_fallback,
    )
    return {
        "interaction_id": res.interaction_id,
        "status": res.status,
        "model_used": res.model_used,
        "fallback_used": res.fallback_used,
        "key_index": res.key_index,
        "environment_id": res.environment_id,
        "context_tokens_accurate": res.context_tokens_accurate,
        "text": pool.redact(res.text),
    }


@mcp.tool()
def pool_chat(
    prompt: str,
    model: str = "gemini-3.5-flash-lite",
    thinking_level: str | None = None,
    system_instruction: str | None = None,
    max_output_tokens: int | None = None,
    pinned_key_index: int | None = None,
    allow_fallback: bool = True,
) -> dict[str, Any]:
    """Run fast generation across the 35-key pool (3.5-flash-lite, gemma-4-26b, 3.6/3.8/4)."""
    pool = _get_pool()
    res = generate_content_with_pool(
        pool,
        model,
        prompt,
        thinking_level=thinking_level,
        system_instruction=system_instruction,
        max_output_tokens=max_output_tokens,
        pinned_key_index=pinned_key_index,
        allow_fallback=allow_fallback,
    )
    return {
        "requested_model": res.requested_model,
        "model_id": res.model_id,
        "fallback_used": res.fallback_used,
        "key_index": res.key_index,
        "latency_ms": res.latency_ms,
        "prompt_tokens": res.prompt_tokens,
        "thoughts_tokens": res.thoughts_tokens,
        "output_tokens": res.output_tokens,
        "text": redact_secrets(res.text),
    }


@mcp.tool()
def pool_long_decode(
    prompt: str,
    model: str = "gemini-4-hydrogen",
    max_output_tokens: int = 131_072,
    thinking_level: str = "high",
    pinned_key_index: int | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run >65,536 up to 1,048,576 output token Long Decode via Interactions continuation."""
    pool = _get_pool()
    res = run_long_decode(
        pool,
        prompt,
        model=model,
        max_output_tokens=max_output_tokens,
        thinking_level=thinking_level,
        pinned_key_index=pinned_key_index,
        timeout_s=timeout_s,
    )
    return {
        "interaction_id": res.interaction_id,
        "status": res.status,
        "key_index": res.key_index,
        "hops": res.hops,
        "context_tokens_accurate": res.context_tokens_accurate,
        "text": pool.redact(res.text),
    }


@mcp.tool()
def pool_batch_submit(
    model: str,
    prompts: list[str],
    display_name: str | None = None,
    pinned_key_index: int | None = None,
) -> dict[str, Any]:
    """Submit a Batch API job to offload large prompt sets to Google's async Batch queue."""
    return submit_batch(
        _get_pool(),
        model,
        prompts,
        display_name=display_name,
        key_index=pinned_key_index,
    )


@mcp.tool()
def pool_batch_status(batch_name: str, key_index: int) -> dict[str, Any]:
    """Check status of an async Batch API job on its owning pool key."""
    return get_batch_status(_get_pool(), batch_name, key_index=key_index)


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
