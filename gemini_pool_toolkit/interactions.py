"""Interactions API client for AI Studio Antigravity Agent & Gemini 4 Hydrogen Long Decode."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import httpx

from .models import (
    AGENT_SPECS,
    get_fallback_models,
    get_model_spec,
    validate_thinking_level,
)
from .pool import GeminiKeyPool, PoolExhaustedError, PoolKey

INTERACTIONS_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
ENVIRONMENTS_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/environments"
TERMINAL_STATUSES = {"completed", "failed", "cancelled", "incomplete"}


class InteractionHTTPError(RuntimeError):
    """Typed HTTP error carrying upstream status_code for pool cooldown rotation."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class InteractionResult:
    interaction_id: str
    status: str
    text: str
    key_index: int
    environment_id: str | None
    usage: dict[str, Any]
    context_tokens_accurate: int
    hops: int
    raw: dict[str, Any]
    model_used: str = ""
    fallback_used: bool = False


def extract_interaction_text(payload: dict[str, Any]) -> str:
    """Extract assistant text from Interactions API `outputs` or `steps`."""
    chunks: list[str] = []
    # Check both `outputs` (model interactions) and `steps` (agent interactions)
    for field_name in ("outputs", "steps"):
        items = payload.get(field_name)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type in ("thought",):
                continue
            if item_type == "text" and isinstance(item.get("text"), str):
                chunks.append(item["text"])
                continue
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        txt = part.get("text")
                        if isinstance(txt, str):
                            chunks.append(txt)
            elif isinstance(content, str):
                chunks.append(content)
    return "".join(chunks)


def compute_accurate_context_tokens(usage: dict[str, Any]) -> int:
    """Compute true context window usage avoiding multi-hop input double-counting."""
    if not isinstance(usage, dict):
        return 0
    initial_in = usage.get("initial_input_tokens")
    if isinstance(initial_in, int):
        out_tok = int(usage.get("total_output_tokens") or 0)
        thought_tok = int(usage.get("total_thought_tokens") or 0)
        return initial_in + out_tok + thought_tok
    in_tok = int(usage.get("total_input_tokens") or 0)
    out_tok = int(usage.get("total_output_tokens") or 0)
    thought_tok = int(usage.get("total_thought_tokens") or 0)
    return in_tok + out_tok + thought_tok


def _http_post_interaction(
    api_key: str,
    body: dict[str, Any],
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.post(
            INTERACTIONS_BASE_URL,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json=body,
        )
    if resp.status_code >= 400:
        raise InteractionHTTPError(resp.status_code, f"HTTP {resp.status_code}: {resp.text[:500]}")
    return resp.json()


def _http_get_interaction(
    api_key: str,
    interaction_id: str,
    timeout_s: float = 60.0,
) -> dict[str, Any]:
    url = f"{INTERACTIONS_BASE_URL}/{interaction_id}"
    with httpx.Client(timeout=timeout_s) as client:
        resp = client.get(url, headers={"x-goog-api-key": api_key})
    if resp.status_code >= 400:
        raise InteractionHTTPError(resp.status_code, f"HTTP {resp.status_code}: {resp.text[:500]}")
    return resp.json()


def poll_interaction(
    pool_key: PoolKey,
    interaction_id: str,
    *,
    poll_interval_s: float = 3.0,
    timeout_s: float = 300.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while True:
        data = _http_get_interaction(pool_key.api_key, interaction_id)
        status = str(data.get("status") or "")
        if status in TERMINAL_STATUSES or status == "requires_continuation":
            return data
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Interaction {interaction_id} did not reach terminal state within {timeout_s}s "
                f"(last status={status!r})"
            )
        time.sleep(poll_interval_s)


def run_antigravity_agent(
    pool: GeminiKeyPool,
    prompt: str,
    *,
    agent_id: str = "antigravity-preview-09-2026",
    model: str = "gemini-4-hydrogen",
    environment: str | dict[str, Any] = "remote",
    max_total_tokens: int | None = None,
    previous_interaction_id: str | None = None,
    pinned_key_index: int | None = None,
    background: bool = True,
    poll_interval_s: float = 3.0,
    timeout_s: float = 300.0,
    allow_fallback: bool = True,
) -> InteractionResult:
    """Invoke AI Studio Antigravity Managed Agent via v1beta/interactions across the 35-key pool."""
    agent_spec = AGENT_SPECS.get(agent_id)
    if agent_spec and model not in agent_spec.supported_models:
        raise ValueError(
            f"Model '{model}' is not supported by {agent_id}. "
            f"Supported: {', '.join(agent_spec.supported_models)}"
        )
    if not environment:
        raise ValueError("environment is required for Antigravity agent (e.g. 'remote' or env ID)")
    if previous_interaction_id and pinned_key_index is None:
        raise ValueError(
            "pinned_key_index is required when passing previous_interaction_id "
            "because Interactions state is scoped to the originating GCP project key."
        )

    candidates = [model]
    if allow_fallback and pinned_key_index is None and not previous_interaction_id:
        for fb in get_fallback_models(model):
            if not agent_spec or fb in agent_spec.supported_models:
                candidates.append(fb)

    last_exhausted: PoolExhaustedError | None = None
    for idx, candidate_model in enumerate(candidates):
        agent_cfg: dict[str, Any] = {"type": "antigravity", "model": candidate_model}
        if max_total_tokens is not None:
            agent_cfg["max_total_tokens"] = int(max_total_tokens)

        body: dict[str, Any] = {
            "agent": agent_id,
            "environment": environment,
            "agent_config": agent_cfg,
            "input": prompt,
            "background": bool(background),
        }
        if previous_interaction_id:
            body["previous_interaction_id"] = previous_interaction_id

        try:
            pool_key, initial = pool.execute_with_rotation(
                f"{agent_id}:{candidate_model}" if idx > 0 else agent_id,
                lambda k, b=body: _http_post_interaction(
                    k.api_key, b, timeout_s=max(60.0, timeout_s)
                ),
                pinned_key_index=pinned_key_index,
            )
        except PoolExhaustedError as exc:
            last_exhausted = exc
            continue

        final_payload = initial
        if background and str(initial.get("status") or "") not in TERMINAL_STATUSES:
            final_payload = poll_interaction(
                pool_key,
                str(initial["id"]),
                poll_interval_s=poll_interval_s,
                timeout_s=timeout_s,
            )

        usage = dict(final_payload.get("usage") or {})
        return InteractionResult(
            interaction_id=str(final_payload.get("id") or initial.get("id") or ""),
            status=str(final_payload.get("status") or ""),
            text=pool.redact(extract_interaction_text(final_payload)),
            key_index=pool_key.index,
            environment_id=final_payload.get("environment_id"),
            usage=usage,
            context_tokens_accurate=compute_accurate_context_tokens(usage),
            hops=1,
            raw=final_payload,
            model_used=candidate_model,
            fallback_used=idx > 0,
        )

    assert last_exhausted is not None
    raise last_exhausted


def run_long_decode(
    pool: GeminiKeyPool,
    prompt: str,
    *,
    model: str = "gemini-4-hydrogen",
    max_output_tokens: int = 131_072,
    thinking_level: str | None = "high",
    pinned_key_index: int | None = None,
    poll_interval_s: float = 3.0,
    timeout_s: float = 600.0,
    max_hops: int = 20,
) -> InteractionResult:
    """Execute >65,536 up to 1,048,576 output Long Decode via Interactions API continuation."""
    spec = get_model_spec(model)
    if not spec.supports_long_decode:
        raise ValueError(
            f"Model '{spec.model_id}' does not support Interactions Long Decode >65,536 tokens."
        )
    if max_output_tokens < 1 or max_output_tokens > spec.long_decode_max_output:
        raise ValueError(
            f"max_output_tokens must be in [1, {spec.long_decode_max_output}] for {spec.model_id}"
        )
    validated_level = validate_thinking_level(spec.model_id, thinking_level)

    gen_cfg: dict[str, Any] = {"max_output_tokens": int(max_output_tokens)}
    if validated_level is not None:
        gen_cfg["thinking_level"] = validated_level

    initial_body: dict[str, Any] = {
        "model": spec.model_id,
        "input": prompt,
        "generation_config": gen_cfg,
        "background": True,
    }

    pool_key, current = pool.execute_with_rotation(
        spec.model_id,
        lambda k: _http_post_interaction(k.api_key, initial_body, timeout_s=120.0),
        pinned_key_index=pinned_key_index,
    )

    text_parts: list[str] = []
    hops = 1
    deadline = time.monotonic() + timeout_s

    while True:
        status = str(current.get("status") or "")
        if status not in TERMINAL_STATUSES and status != "requires_continuation":
            remaining = max(10.0, deadline - time.monotonic())
            current = poll_interaction(
                pool_key,
                str(current["id"]),
                poll_interval_s=poll_interval_s,
                timeout_s=remaining,
            )
            status = str(current.get("status") or "")

        part_text = extract_interaction_text(current)
        if part_text:
            text_parts.append(part_text)

        cont_token = current.get("continuation_token")
        if status == "requires_continuation" and cont_token and hops < max_hops:
            hops += 1
            cont_body: dict[str, Any] = {
                "model": spec.model_id,
                "previous_interaction_id": str(current["id"]),
                "continuation_token": cont_token,
                "generation_config": gen_cfg,
                "background": True,
            }
            current = _http_post_interaction(pool_key.api_key, cont_body, timeout_s=120.0)
            continue
        break

    usage = dict(current.get("usage") or {})
    return InteractionResult(
        interaction_id=str(current.get("id") or ""),
        status=str(current.get("status") or ""),
        text=pool.redact("".join(text_parts)),
        key_index=pool_key.index,
        environment_id=current.get("environment_id"),
        usage=usage,
        context_tokens_accurate=compute_accurate_context_tokens(usage),
        hops=hops,
        raw=current,
    )


def create_self_hosted_environment(
    pool: GeminiKeyPool,
    *,
    pinned_key_index: int | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Provision a `self_hosted` environment via POST /v1beta/environments."""

    def _create(k: PoolKey) -> dict[str, Any]:
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(
                ENVIRONMENTS_BASE_URL,
                headers={
                    "x-goog-api-key": k.api_key,
                    "Content-Type": "application/json",
                },
                json={"mode": "self_hosted"},
            )
        if resp.status_code >= 400:
            raise InteractionHTTPError(
                resp.status_code, f"HTTP {resp.status_code}: {resp.text[:500]}"
            )
        return dict(resp.json())

    used_key, payload = pool.execute_with_rotation(
        "environments-api",
        _create,
        pinned_key_index=pinned_key_index,
    )
    env_key = str(payload.get("environment_key") or payload.get("environmentKey") or "")
    return {
        "key_index": used_key.index,
        "id": str(payload.get("id") or payload.get("name") or ""),
        "status": str(payload.get("status") or ""),
        "environment_key": env_key,
    }
