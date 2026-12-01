"""Verified model & agent capability, thinking-level, and AI Studio quota matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ThinkingLevel = Literal["minimal", "low", "medium", "high", "xhigh"]


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    family: str
    context_window: int
    sync_max_output: int
    long_decode_max_output: int
    unified_window: bool
    thinking_levels: tuple[str, ...]
    default_thinking_level: str | None
    supports_thinking_budget: bool
    supports_explicit_caching: bool
    supports_implicit_caching: bool
    supports_long_decode: bool
    supports_batch: bool
    supports_vision: bool
    supports_tools: bool
    rpm: int
    tpm: int
    rpd: int
    pool_size: int = 35
    max_safe_input_tokens: int | None = None
    viable_for_ide: bool = True
    excluded_by_default: bool = False
    notes: str = ""

    @property
    def pool_rpm(self) -> int:
        return self.rpm * self.pool_size

    @property
    def pool_tpm(self) -> int:
        return self.tpm * self.pool_size

    @property
    def pool_rpd(self) -> int:
        return self.rpd * self.pool_size


@dataclass(frozen=True)
class AgentSpec:
    agent_id: str
    context_window: int
    compaction_trigger_tokens: int
    max_output_tokens: int
    requires_environment: bool
    supported_models: tuple[str, ...]
    default_model: str
    rpm: int
    tpm: int
    rpd: int
    pool_size: int = 35
    notes: str = ""

    @property
    def pool_rpm(self) -> int:
        return self.rpm * self.pool_size

    @property
    def pool_tpm(self) -> int:
        return self.tpm * self.pool_size

    @property
    def pool_rpd(self) -> int:
        return self.rpd * self.pool_size


MODEL_SPECS: dict[str, ModelSpec] = {
    "gemini-4-hydrogen": ModelSpec(
        model_id="gemini-4-hydrogen",
        family="gemini-4",
        context_window=1_048_576,
        sync_max_output=65_536,
        long_decode_max_output=1_048_576,
        unified_window=True,
        thinking_levels=("low", "medium", "high", "xhigh"),
        default_thinking_level="high",
        supports_thinking_budget=False,
        supports_explicit_caching=False,
        supports_implicit_caching=True,
        supports_long_decode=True,
        supports_batch=True,
        supports_vision=True,
        supports_tools=True,
        rpm=5,
        tpm=250_000,
        rpd=20,
        viable_for_ide=True,
        excluded_by_default=False,
        notes=(
            "Unified 1,048,576 window shared across input + thinking + output. "
            "Sync cap 65,536; >65,536 up to 1,048,576 via Interactions Long Decode. "
            "IDE safe contextWindow=240,000 due to 250K TPM/key free-tier cap."
        ),
    ),
    "gemini-3.8-flash": ModelSpec(
        model_id="gemini-3.8-flash",
        family="gemini-3",
        context_window=1_048_576,
        sync_max_output=65_536,
        long_decode_max_output=65_536,
        unified_window=False,
        thinking_levels=("low", "medium", "high"),
        default_thinking_level="medium",
        supports_thinking_budget=False,
        supports_explicit_caching=True,
        supports_implicit_caching=True,
        supports_long_decode=False,
        supports_batch=True,
        supports_vision=True,
        supports_tools=True,
        rpm=5,
        tpm=250_000,
        rpd=20,
        viable_for_ide=True,
        excluded_by_default=False,
        notes="minimal thinkingLevel is NOT supported and returns 400 INVALID_ARGUMENT.",
    ),
    "gemini-3.6-flash": ModelSpec(
        model_id="gemini-3.6-flash",
        family="gemini-3",
        context_window=1_048_576,
        sync_max_output=65_536,
        long_decode_max_output=65_536,
        unified_window=False,
        thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="medium",
        supports_thinking_budget=False,
        supports_explicit_caching=True,
        supports_implicit_caching=True,
        supports_long_decode=False,
        supports_batch=True,
        supports_vision=True,
        supports_tools=True,
        rpm=5,
        tpm=250_000,
        rpd=20,
        viable_for_ide=True,
        excluded_by_default=False,
        notes="Supports minimal..high thinkingLevel and explicit context caching.",
    ),
    "gemini-3.5-flash-lite": ModelSpec(
        model_id="gemini-3.5-flash-lite",
        family="gemini-3",
        context_window=1_048_576,
        sync_max_output=65_536,
        long_decode_max_output=65_536,
        unified_window=False,
        thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="minimal",
        supports_thinking_budget=False,
        supports_explicit_caching=True,
        supports_implicit_caching=True,
        supports_long_decode=False,
        supports_batch=True,
        supports_vision=True,
        supports_tools=True,
        rpm=15,
        tpm=250_000,
        rpd=500,
        viable_for_ide=True,
        excluded_by_default=False,
        notes="High RPD workhorse (500 RPD/key = 17,500 RPD pool) with minimal default thinking.",
    ),
    "gemma-4-26b-a4b-it": ModelSpec(
        model_id="gemma-4-26b-a4b-it",
        family="gemma-4",
        context_window=262_144,
        sync_max_output=32_768,
        long_decode_max_output=32_768,
        unified_window=False,
        thinking_levels=("minimal", "high"),
        default_thinking_level=None,
        supports_thinking_budget=False,
        supports_explicit_caching=False,
        supports_implicit_caching=False,
        supports_long_decode=False,
        supports_batch=False,
        supports_vision=True,
        supports_tools=True,
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        max_safe_input_tokens=16_000,
        viable_for_ide=False,
        excluded_by_default=False,
        notes=(
            "MoE (~4B active). Fast (1.0-2.8s) for short prompts <=16K input tokens. "
            "Rejects thinkingBudget and low/medium/xhigh thinkingLevel (only minimal/high or omitted). "
            "Excluded from IDE custom_models.json due to 16K TPM/key cap."
        ),
    ),
    "gemma-4-31b-it": ModelSpec(
        model_id="gemma-4-31b-it",
        family="gemma-4",
        context_window=262_144,
        sync_max_output=32_768,
        long_decode_max_output=32_768,
        unified_window=False,
        thinking_levels=("minimal", "high"),
        default_thinking_level=None,
        supports_thinking_budget=False,
        supports_explicit_caching=False,
        supports_implicit_caching=False,
        supports_long_decode=False,
        supports_batch=False,
        supports_vision=True,
        supports_tools=True,
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        max_safe_input_tokens=16_000,
        viable_for_ide=False,
        excluded_by_default=True,
        notes=(
            "Dense 31B. Excluded by default due to empirical 21-37s tiny-prompt latency "
            "(25.3s TTFT) combined with 16K input TPM/key cap. Requires explicit override."
        ),
    ),
}


AGENT_SPECS: dict[str, AgentSpec] = {
    "antigravity-preview-09-2026": AgentSpec(
        agent_id="antigravity-preview-09-2026",
        context_window=1_048_576,
        compaction_trigger_tokens=135_000,
        max_output_tokens=65_536,
        requires_environment=True,
        supported_models=(
            "gemini-4-hydrogen",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-4-neon",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
        ),
        default_model="gemini-4-hydrogen",
        rpm=60,
        tpm=100_000,
        rpd=100,
        notes=(
            "Hosted/self-hosted Interactions API managed agent sharing the Antigravity IDE harness. "
            "Requires environment='remote' (or environment ID). Base harness overhead ~5.45K tokens; "
            "~33s sync latency -> default to background=True + polling."
        ),
    ),
}


def strip_model_prefix(model_id: str) -> str:
    value = model_id.strip()
    if "/" in value:
        return value.split("/", 1)[1].strip()
    return value


def get_model_spec(model_id: str) -> ModelSpec:
    normalized = strip_model_prefix(model_id)
    if normalized not in MODEL_SPECS:
        raise KeyError(
            f"Unsupported model '{model_id}'. Known models: {', '.join(sorted(MODEL_SPECS))}"
        )
    return MODEL_SPECS[normalized]


def list_models(*, include_excluded: bool = False) -> list[ModelSpec]:
    return [
        spec
        for spec in MODEL_SPECS.values()
        if include_excluded or not spec.excluded_by_default
    ]


def validate_thinking_level(model_id: str, thinking_level: str | None) -> str | None:
    if thinking_level is None:
        return None
    spec = get_model_spec(model_id)
    lvl = thinking_level.strip().lower()
    if lvl not in spec.thinking_levels:
        raise ValueError(
            f"thinking_level='{lvl}' is not supported by '{spec.model_id}'. "
            f"Supported levels: {', '.join(spec.thinking_levels)}"
        )
    return lvl


def guard_input_budget(
    model_id: str,
    estimated_tokens: int,
    *,
    allow_excluded: bool = False,
    override_input_guard: bool = False,
) -> ModelSpec:
    spec = get_model_spec(model_id)
    if spec.excluded_by_default and not allow_excluded:
        raise ValueError(
            f"Model '{spec.model_id}' is excluded by default ({spec.notes}). "
            "Pass allow_excluded=True / --allow-excluded to explicitly opt in."
        )
    if (
        spec.max_safe_input_tokens is not None
        and estimated_tokens > spec.max_safe_input_tokens
        and not override_input_guard
    ):
        raise ValueError(
            f"Estimated input ({estimated_tokens} tokens) exceeds '{spec.model_id}' "
            f"per-key free-tier input TPM guard ({spec.max_safe_input_tokens} tokens). "
            "Shorten the prompt or pass override_input_guard=True / --force-input."
        )
    return spec


FALLBACK_CHAINS: dict[str, tuple[str, ...]] = {
    "gemini-4-hydrogen": ("gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"),
    "gemini-3.8-flash": ("gemini-3.6-flash", "gemini-3.5-flash-lite"),
    "gemini-3.6-flash": ("gemini-3.8-flash", "gemini-3.5-flash-lite"),
    "gemini-3.5-flash-lite": ("gemini-3.6-flash", "gemini-3.8-flash"),
    "gemma-4-26b-a4b-it": ("gemini-3.5-flash-lite", "gemini-3.6-flash"),
}


def get_fallback_models(model_id: str) -> tuple[str, ...]:
    """Return ordered same-pool fallback model IDs when all 35 keys fail for `model_id`."""
    normalized = strip_model_prefix(model_id)
    return FALLBACK_CHAINS.get(normalized, ())


def coerce_thinking_level_for_model(model_id: str, thinking_level: str | None) -> str | None:
    """Map `thinking_level` to the closest valid level when failing over across models."""
    if thinking_level is None:
        return None
    spec = get_model_spec(model_id)
    lvl = thinking_level.strip().lower()
    if lvl in spec.thinking_levels:
        return lvl
    if spec.family == "gemma-4":
        return "minimal" if lvl in ("none", "minimal", "low", "medium") else "high"
    if lvl == "xhigh" and "high" in spec.thinking_levels:
        return "high"
    if lvl == "minimal" and "low" in spec.thinking_levels:
        return "low"
    return spec.default_thinking_level
