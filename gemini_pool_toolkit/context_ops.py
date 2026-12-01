"""Google GenAI SDK operations (generateContent, Files API, Explicit Caching, Batch API)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from .models import (
    coerce_thinking_level_for_model,
    get_fallback_models,
    get_model_spec,
    guard_input_budget,
    validate_thinking_level,
)
from .pool import GeminiKeyPool, PoolExhaustedError, PoolKey


@dataclass(frozen=True)
class ChatResult:
    model_id: str
    key_index: int
    text: str
    prompt_tokens: int
    thoughts_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    requested_model: str = ""
    fallback_used: bool = False


def make_genai_client(pool_key: PoolKey, *, api_version: str = "v1beta") -> genai.Client:
    return genai.Client(
        api_key=pool_key.api_key,
        http_options=types.HttpOptions(
            api_version=api_version,
            timeout=60_000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def estimate_tokens_rough(text: str) -> int:
    """Conservative token estimate (~4 chars/token) for pre-flight TPM guards."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_text_and_usage(response: Any) -> tuple[str, int, int, int, int]:
    parts_text: list[str] = []
    candidates = getattr(response, "candidates", None) or []
    for cand in candidates:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            txt = getattr(part, "text", None)
            if isinstance(txt, str):
                parts_text.append(txt)
    text = "".join(parts_text) or str(getattr(response, "text", None) or "")

    usage = getattr(response, "usage_metadata", None)
    prompt_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
    thought_tok = int(getattr(usage, "thoughts_token_count", 0) or 0)
    out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
    total_tok = int(getattr(usage, "total_token_count", 0) or 0)
    return text, prompt_tok, thought_tok, out_tok, total_tok


def generate_content_with_pool(
    pool: GeminiKeyPool,
    model_id: str,
    prompt: str,
    *,
    thinking_level: str | None = None,
    system_instruction: str | None = None,
    cached_content: str | None = None,
    file_uris: list[tuple[str, str]] | None = None,
    max_output_tokens: int | None = None,
    allow_excluded: bool = False,
    override_input_guard: bool = False,
    pinned_key_index: int | None = None,
    allow_fallback: bool = True,
) -> ChatResult:
    """Call `client.models.generate_content` across the 35-key pool with model fallback."""
    est_tokens = estimate_tokens_rough(prompt) + estimate_tokens_rough(system_instruction or "")
    primary_spec = guard_input_budget(
        model_id,
        est_tokens,
        allow_excluded=allow_excluded,
        override_input_guard=override_input_guard,
    )
    validate_thinking_level(primary_spec.model_id, thinking_level)

    if (cached_content or file_uris) and pinned_key_index is None:
        raise ValueError(
            "pinned_key_index is required when using cached_content or uploaded file_uris "
            "because caches and files belong to a single GCP project key."
        )

    candidates = [primary_spec.model_id]
    if allow_fallback and pinned_key_index is None and not cached_content and not file_uris:
        candidates.extend(get_fallback_models(primary_spec.model_id))

    last_exhausted: PoolExhaustedError | None = None
    for idx, candidate_id in enumerate(candidates):
        spec = guard_input_budget(
            candidate_id,
            est_tokens,
            allow_excluded=allow_excluded,
            override_input_guard=override_input_guard,
        )
        eff_level = coerce_thinking_level_for_model(spec.model_id, thinking_level)
        if eff_level is None and spec.family != "gemma-4":
            eff_level = spec.default_thinking_level

        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if cached_content:
            config_kwargs["cached_content"] = cached_content
        if max_output_tokens is not None:
            config_kwargs["max_output_tokens"] = int(max_output_tokens)
        if eff_level is not None:
            config_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_level=types.ThinkingLevel(eff_level.upper())
            )

        contents: Any = prompt
        if file_uris:
            contents = [
                *[types.Part.from_uri(file_uri=uri, mime_type=mime) for uri, mime in file_uris],
                prompt,
            ]

        cfg = types.GenerateContentConfig(**config_kwargs) if config_kwargs else None
        started = time.perf_counter()

        def _call(
            k: PoolKey,
            m_id: str = spec.model_id,
            c_payload: Any = contents,
            c_cfg: Any = cfg,
        ) -> Any:
            return make_genai_client(k).models.generate_content(
                model=m_id,
                contents=c_payload,
                config=c_cfg,
            )

        try:
            used_key, resp = pool.execute_with_rotation(
                spec.model_id,
                _call,
                pinned_key_index=pinned_key_index,
            )
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            text, p_tok, t_tok, o_tok, tot_tok = _extract_text_and_usage(resp)
            return ChatResult(
                model_id=spec.model_id,
                key_index=used_key.index,
                text=pool.redact(text),
                prompt_tokens=p_tok,
                thoughts_tokens=t_tok,
                output_tokens=o_tok,
                total_tokens=tot_tok,
                latency_ms=elapsed_ms,
                requested_model=primary_spec.model_id,
                fallback_used=idx > 0,
            )
        except PoolExhaustedError as exc:
            last_exhausted = exc
            continue

    assert last_exhausted is not None
    raise last_exhausted


def upload_file(
    pool: GeminiKeyPool,
    file_path: Path | str,
    *,
    mime_type: str | None = None,
    display_name: str | None = None,
    key_index: int | None = None,
) -> dict[str, Any]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    cfg = types.UploadFileConfig(
        mime_type=mime_type,
        display_name=display_name or path.name,
    )
    used_key, uploaded = pool.execute_with_rotation(
        "files-api",
        lambda k: make_genai_client(k).files.upload(file=str(path), config=cfg),
        pinned_key_index=key_index,
    )
    return {
        "key_index": used_key.index,
        "name": getattr(uploaded, "name", None),
        "uri": getattr(uploaded, "uri", None),
        "mime_type": getattr(uploaded, "mime_type", mime_type),
        "size_bytes": getattr(uploaded, "size_bytes", path.stat().st_size),
    }


def list_files(pool: GeminiKeyPool, *, key_index: int) -> list[dict[str, Any]]:
    k = pool.get_key(key_index)
    client = make_genai_client(k)
    items = []
    for f in client.files.list():
        items.append(
            {
                "name": getattr(f, "name", None),
                "uri": getattr(f, "uri", None),
                "mime_type": getattr(f, "mime_type", None),
                "size_bytes": getattr(f, "size_bytes", None),
            }
        )
    return items


def create_explicit_cache(
    pool: GeminiKeyPool,
    model_id: str,
    contents: list[Any] | str,
    *,
    system_instruction: str | None = None,
    ttl: str = "3600s",
    display_name: str | None = None,
    key_index: int | None = None,
) -> dict[str, Any]:
    spec = get_model_spec(model_id)
    if not spec.supports_explicit_caching:
        raise ValueError(
            f"Model '{spec.model_id}' does not support explicit Context Caching "
            "(Gemini 4 uses automatic implicit caching with 95% discount; "
            "use Gemini 3.8 Flash / 3.6 Flash / 3.5 Flash Lite for explicit caches)."
        )
    cfg = types.CreateCachedContentConfig(
        contents=contents,
        system_instruction=system_instruction,
        ttl=ttl,
        display_name=display_name,
    )
    used_key, cache = pool.execute_with_rotation(
        spec.model_id,
        lambda k: make_genai_client(k).caches.create(model=spec.model_id, config=cfg),
        pinned_key_index=key_index,
    )
    return {
        "key_index": used_key.index,
        "name": getattr(cache, "name", None),
        "model": getattr(cache, "model", spec.model_id),
        "expire_time": str(getattr(cache, "expire_time", "")),
        "usage_metadata": str(getattr(cache, "usage_metadata", "")),
    }


def submit_batch(
    pool: GeminiKeyPool,
    model_id: str,
    prompts: list[str],
    *,
    display_name: str | None = None,
    key_index: int | None = None,
    allow_excluded: bool = False,
) -> dict[str, Any]:
    spec = guard_input_budget(
        model_id,
        0,
        allow_excluded=allow_excluded,
        override_input_guard=True,
    )
    if not spec.supports_batch:
        raise ValueError(f"Model '{spec.model_id}' does not support the Gemini Batch API.")
    inlined = [
        {"contents": [{"role": "user", "parts": [{"text": p}]}]}
        for p in prompts
    ]
    cfg = types.CreateBatchJobConfig(display_name=display_name or f"pool-batch-{spec.model_id}")
    used_key, job = pool.execute_with_rotation(
        spec.model_id,
        lambda k: make_genai_client(k).batches.create(
            model=spec.model_id,
            src=inlined,
            config=cfg,
        ),
        pinned_key_index=key_index,
    )
    return {
        "key_index": used_key.index,
        "name": getattr(job, "name", None),
        "state": str(getattr(job, "state", "")),
        "model": spec.model_id,
    }


def get_batch_status(pool: GeminiKeyPool, batch_name: str, *, key_index: int) -> dict[str, Any]:
    k = pool.get_key(key_index)
    job = make_genai_client(k).batches.get(name=batch_name)
    return {
        "key_index": key_index,
        "name": getattr(job, "name", batch_name),
        "state": str(getattr(job, "state", "")),
        "error": str(getattr(job, "error", "")) if getattr(job, "error", None) else None,
    }
