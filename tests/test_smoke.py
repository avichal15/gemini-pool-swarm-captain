"""Offline unit tests and live non-destructive smoke tests for gemini_pool_toolkit."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Self
from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from gemini_pool_toolkit.context_ops import create_explicit_cache, generate_content_with_pool
from gemini_pool_toolkit.interactions import (
    InteractionHTTPError,
    compute_accurate_context_tokens,
    create_self_hosted_environment,
    extract_interaction_text,
    run_antigravity_agent,
    run_long_decode,
)
from gemini_pool_toolkit.mcp_server import mcp as pool_mcp_server
from gemini_pool_toolkit.models import (
    AGENT_SPECS,
    get_model_spec,
    guard_input_budget,
    list_models,
    validate_thinking_level,
)
from gemini_pool_toolkit.pool import (
    DEFAULT_DB_PATH,
    DEFAULT_ENV_PATH,
    GeminiKeyPool,
    PoolExhaustedError,
    PoolKey,
    classify_rate_limit_error,
    decrypt_omniroute_secret,
    parse_dotenv_var,
    redact_secrets,
)


def _make_fake_pool(n: int = 3) -> GeminiKeyPool:
    return GeminiKeyPool(
        [
            PoolKey(
                index=i,
                connection_id=f"conn-{i}",
                name=f"main-{i}",
                _api_key=f"AIzaSyFakeTestKeyPlaceholder{i:04d}XYZ123456",
            )
            for i in range(n)
        ]
    )


def test_dotenv_and_aes_gcm_roundtrip_synthetic() -> None:
    secret_pass = "synthetic-test-passphrase"
    plaintext_key = "AIzaSySyntheticRoundtripTestKey0001"
    iv = b"\x01" * 16
    kdf_key = hashlib.scrypt(
        secret_pass.encode("utf-8"),
        salt=b"omniroute-field-encryption-v1",
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    ct_tag = AESGCM(kdf_key).encrypt(iv, plaintext_key.encode("utf-8"), None)
    ct, tag = ct_tag[:-16], ct_tag[-16:]
    enc_blob = f"enc:v1:{iv.hex()}:{ct.hex()}:{tag.hex()}"

    with tempfile.TemporaryDirectory() as tmp:
        env_file = Path(tmp) / ".env"
        env_file.write_text(
            f"# comment\nSTORAGE_ENCRYPTION_KEY='{secret_pass}=='\nOTHER=1\n",
            encoding="utf-8",
        )
        assert parse_dotenv_var(env_file, "STORAGE_ENCRYPTION_KEY") == f"{secret_pass}=="

    assert decrypt_omniroute_secret(enc_blob, secret_pass) == plaintext_key
    assert "[REDACTED]" in redact_secrets(f"error with {plaintext_key} and {enc_blob}")


def test_pool_key_repr_and_rotation_cooldown_isolation() -> None:
    pool = _make_fake_pool(3)
    k0 = pool.get_key(0)
    assert "AIza" not in repr(k0)
    assert "AIza" not in str(k0)
    assert "AIza" not in str(pool.status_summary())

    # Simulate 503 on key 0 for gemma-4-26b-a4b-it; rotation succeeds on key 1
    attempts: list[int] = []

    def _op(k: PoolKey) -> str:
        attempts.append(k.index)
        if k.index == 0:
            raise InteractionHTTPError(503, f"503 unavailable for {k.api_key}")
        return f"ok-{k.index}"

    used, res = pool.execute_with_rotation("gemma-4-26b-a4b-it", _op)
    assert attempts == [0, 1]
    assert used.index == 1
    assert res == "ok-1"

    # Key 0 is cooled on gemma-4-26b-a4b-it, but MUST still be available for gemini-3.6-flash
    avail_gemma = pool.next_available_key("gemma-4-26b-a4b-it")
    assert avail_gemma is not None and avail_gemma.index != 0
    avail_36 = pool.next_available_key("gemini-3.6-flash", pinned_key_index=0)
    assert avail_36 is not None and avail_36.index == 0


def test_rate_limit_classification_and_exhaustion() -> None:
    tpm = classify_rate_limit_error(
        429,
        (
            "Quota exceeded for metric: generativelanguage.googleapis.com/"
            "generate_content_free_tier_input_token_count, limit: 16000"
        ),
        now=1_700_000_000.0,
    )
    assert tpm.kind == "tpm"
    assert 55 <= tpm.cooldown_seconds <= 65

    rpd = classify_rate_limit_error(
        429,
        "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        now=1_700_000_000.0,
    )
    assert rpd.kind == "rpd"
    assert rpd.cooldown_seconds >= 60.0

    pool = _make_fake_pool(2)

    def _always_429(k: PoolKey) -> str:
        raise InteractionHTTPError(429, "429 RESOURCE_EXHAUSTED")

    with pytest.raises(PoolExhaustedError):
        pool.execute_with_rotation("gemini-3.8-flash", _always_429)


def test_model_matrix_and_guards() -> None:
    active_ids = {m.model_id for m in list_models(include_excluded=False)}
    assert "gemini-4-hydrogen" in active_ids
    assert "gemini-3.8-flash" in active_ids
    assert "gemini-3.6-flash" in active_ids
    assert "gemini-3.5-flash-lite" in active_ids
    assert "gemma-4-26b-a4b-it" in active_ids
    assert "gemma-4-31b-it" not in active_ids

    with pytest.raises(ValueError, match="minimal"):
        validate_thinking_level("gemini-3.8-flash", "minimal")
    with pytest.raises(ValueError, match="minimal"):
        validate_thinking_level("gemini-4-hydrogen", "minimal")
    assert validate_thinking_level("gemini-4-hydrogen", "xhigh") == "xhigh"
    assert validate_thinking_level("gemini-3.6-flash", "minimal") == "minimal"
    assert validate_thinking_level("gemma-4-26b-a4b-it", "high") == "high"
    with pytest.raises(ValueError, match="Supported levels"):
        validate_thinking_level("gemma-4-26b-a4b-it", "medium")

    with pytest.raises(ValueError, match="excluded by default"):
        guard_input_budget("gemma-4-31b-it", 100)
    assert (
        guard_input_budget("gemma-4-31b-it", 100, allow_excluded=True).model_id
        == "gemma-4-31b-it"
    )

    with pytest.raises(ValueError, match="16000"):
        guard_input_budget("gemma-4-26b-a4b-it", 17_000)
    assert (
        guard_input_budget("gemma-4-26b-a4b-it", 17_000, override_input_guard=True).model_id
        == "gemma-4-26b-a4b-it"
    )

    agent = AGENT_SPECS["antigravity-preview-09-2026"]
    assert agent.requires_environment is True
    assert agent.pool_rpm == 2100
    assert agent.pool_tpm == 3_500_000
    assert agent.pool_rpd == 3500


def test_interactions_long_decode_stitching_and_context_math() -> None:
    usage = {
        "initial_input_tokens": 1200,
        "total_input_tokens": 99999,
        "total_output_tokens": 70000,
        "total_thought_tokens": 4000,
    }
    assert compute_accurate_context_tokens(usage) == 75200

    pool = _make_fake_pool(2)
    with pytest.raises(ValueError, match="environment"):
        run_antigravity_agent(pool, "hi", environment="")
    with pytest.raises(ValueError, match="pinned_key_index"):
        run_antigravity_agent(pool, "follow up", previous_interaction_id="int-1")

    with pytest.raises(ValueError, match="explicit Context Caching"):
        create_explicit_cache(pool, "gemini-4-hydrogen", "hello")
    with pytest.raises(ValueError, match="pinned_key_index"):
        generate_content_with_pool(
            pool,
            "gemini-3.6-flash",
            "hi",
            cached_content="cachedContents/123",
        )

    responses = [
        {"id": "int-1", "status": "in_progress"},
        {
            "id": "int-1",
            "status": "requires_continuation",
            "continuation_token": "tok-1",
            "outputs": [{"type": "text", "text": "Part1 "}],
        },
        {
            "id": "int-2",
            "status": "completed",
            "outputs": [{"type": "text", "text": "Part2"}],
            "usage": {
                "initial_input_tokens": 100,
                "total_output_tokens": 66000,
                "total_thought_tokens": 500,
            },
        },
    ]

    def fake_post(api_key: str, body: dict, timeout_s: float = 120.0) -> dict:
        if "continuation_token" not in body:
            return responses[0]
        return responses[2]

    def fake_get(api_key: str, interaction_id: str, timeout_s: float = 60.0) -> dict:
        return responses[1]

    with (
        patch("gemini_pool_toolkit.interactions._http_post_interaction", side_effect=fake_post),
        patch("gemini_pool_toolkit.interactions._http_get_interaction", side_effect=fake_get),
    ):
        res = run_long_decode(
            pool,
            "Write long text",
            max_output_tokens=131072,
            poll_interval_s=0.01,
        )
    assert res.status == "completed"
    assert res.hops == 2
    assert res.text == "Part1 Part2"
    assert res.context_tokens_accurate == 66600
    steps_payload = {
        "steps": [
            {"type": "thought", "signature": "x"},
            {"type": "model_output", "content": [{"type": "text", "text": "Done"}]},
        ]
    }
    assert extract_interaction_text(steps_payload) == "Done"


@pytest.mark.skipif(
    not (DEFAULT_DB_PATH.exists() and DEFAULT_ENV_PATH.exists()),
    reason="OmniRoute storage.sqlite or .env not present",
)
def test_real_pool_loads_35_keys_without_secret_leaks() -> None:
    pool = GeminiKeyPool.from_omniroute()
    assert pool.size == 35
    summary = str(pool.status_summary())
    assert not re.search(r"AIza[0-9A-Za-z\-_]{10,}", summary)
    assert not re.search(r"enc:v1:", summary)
    assert get_model_spec("gemini-4-hydrogen").pool_tpm == 8_750_000


@pytest.mark.skipif(
    os.environ.get("GEMINI_POOL_LIVE") != "1",
    reason="Set GEMINI_POOL_LIVE=1 to execute live non-destructive AI Studio smoke checks",
)
def test_live_non_destructive_pool_smoke() -> None:
    pool = GeminiKeyPool.from_omniroute()
    for model_id, lvl in [
        ("gemini-3.6-flash", "medium"),
        ("gemini-3.5-flash-lite", "minimal"),
        ("gemma-4-26b-a4b-it", "minimal"),
    ]:
        res = generate_content_with_pool(
            pool,
            model_id,
            "Reply with OK only.",
            thinking_level=lvl,
            max_output_tokens=64,
        )
        assert res.text.strip()
        assert not re.search(r"AIza[0-9A-Za-z\-_]{10,}", res.text)

    agent_res = run_antigravity_agent(
        pool,
        "Reply with OK only.",
        model="gemini-4-hydrogen",
        environment="remote",
        background=True,
        poll_interval_s=3.0,
        timeout_s=180.0,
    )
    assert agent_res.status == "completed"
    assert agent_res.text.strip()
    assert not re.search(r"AIza[0-9A-Za-z\-_]{10,}", agent_res.text)


def test_mcp_server_tools_and_self_hosted_env_helper() -> None:
    tool_names = {t.name for t in pool_mcp_server._tool_manager.list_tools()}
    assert {
        "pool_status",
        "pool_models",
        "pool_antigravity_agent",
        "pool_chat",
        "pool_long_decode",
        "pool_batch_submit",
        "pool_batch_status",
    }.issubset(tool_names)

    pool = _make_fake_pool(2)

    class _FakeResp:
        status_code = 200

        def json(self) -> dict[str, str]:
            return {"id": "env_sh_001", "status": "pending", "environment_key": "envkey_test_123"}

    class _FakeClient:
        def __init__(self, timeout: float = 30.0) -> None:
            self.timeout = timeout

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def post(self, url: str, headers: dict[str, str], json: dict[str, str]) -> _FakeResp:
            assert json == {"mode": "self_hosted"}
            return _FakeResp()

    with patch("gemini_pool_toolkit.interactions.httpx.Client", _FakeClient):
        env = create_self_hosted_environment(pool, pinned_key_index=1)
    assert env == {
        "key_index": 1,
        "id": "env_sh_001",
        "status": "pending",
        "environment_key": "envkey_test_123",
    }


def test_pool_fallback_chain_on_exhaustion() -> None:
    pool = _make_fake_pool(2)
    attempted_models: list[str] = []

    class _FakeResp:
        candidates = ()
        text = "FALLBACK_OK"
        usage_metadata = None

    class _FakeModels:
        def generate_content(self, *, model: str, contents: object, config: object) -> _FakeResp:
            attempted_models.append(model)
            if model == "gemini-4-hydrogen":
                raise InteractionHTTPError(503, "503 UNAVAILABLE")
            return _FakeResp()

    class _FakeGenAIClient:
        models = _FakeModels()

    with patch(
        "gemini_pool_toolkit.context_ops.make_genai_client",
        return_value=_FakeGenAIClient(),
    ):
        res = generate_content_with_pool(
            pool,
            "gemini-4-hydrogen",
            "hi",
            thinking_level="xhigh",
            allow_fallback=True,
        )
    assert res.fallback_used is True
    assert res.requested_model == "gemini-4-hydrogen"
    assert res.model_id == "gemini-3.8-flash"
    assert res.text == "FALLBACK_OK"
    assert attempted_models == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]

    agent_models: list[str] = []

    def _fake_agent_post(api_key: str, body: dict, timeout_s: float = 120.0) -> dict:
        m = body["agent_config"]["model"]
        agent_models.append(m)
        if m == "gemini-4-hydrogen":
            raise InteractionHTTPError(503, "503 UNAVAILABLE")
        return {
            "id": "int-fb",
            "status": "completed",
            "outputs": [{"type": "text", "text": "OK"}],
        }

    with patch(
        "gemini_pool_toolkit.interactions._http_post_interaction",
        side_effect=_fake_agent_post,
    ):
        agent_res = run_antigravity_agent(
            pool,
            "hi",
            model="gemini-4-hydrogen",
            allow_fallback=True,
        )
    assert agent_res.fallback_used is True
    assert agent_res.model_used == "gemini-3.8-flash"
    assert agent_res.text == "OK"
    assert agent_models == ["gemini-4-hydrogen", "gemini-4-hydrogen", "gemini-3.8-flash"]
