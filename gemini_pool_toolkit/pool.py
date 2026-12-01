"""Zero-leak in-memory 35-key pool loader and per-(key_index, model) cooldown router."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypeVar
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from google.genai import errors as genai_errors

DEFAULT_ENV_PATH = Path(r"C:\Users\avich\.omniroute\.env")
DEFAULT_DB_PATH = Path(r"C:\Users\avich\.omniroute\storage.sqlite")
STATIC_KDF_SALT = b"omniroute-field-encryption-v1"
ENC_PREFIX = "enc:v1:"

T = TypeVar("T")

_SECRET_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"enc:v1:[0-9a-fA-F]+:[0-9a-fA-F]+:[0-9a-fA-F]+"),
    re.compile(r"sk-[0-9A-Za-z\-_]{16,}"),
)


def redact_secrets(text: str, known_secrets: Iterable[str] = ()) -> str:
    """Scrub API keys, encrypted blobs, and known secret values from strings."""
    if not text:
        return text
    out = str(text)
    for secret in known_secrets:
        if secret and len(secret) >= 8 and secret in out:
            out = out.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub("[REDACTED]", out)
    return out


def parse_dotenv_var(env_path: Path | str, key_name: str) -> str:
    """Parse a variable from .env matching OmniRoute's parseEnvValue.mjs semantics."""
    path = Path(env_path)
    if not path.exists():
        raise FileNotFoundError(f"OmniRoute .env not found at {path}")
    raw_text = path.read_text(encoding="utf-8")
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        name, raw_val = line.split("=", 1)
        if name.strip() != key_name:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            return val[1:-1]
        # Unquoted values: strip inline ` #comment`
        val = re.sub(r"\s+#.*$", "", val).strip()
        return val
    raise KeyError(f"Variable '{key_name}' not found in {path}")


def _derive_static_key(secret: str) -> bytes:
    return hashlib.scrypt(
        secret.encode("utf-8"),
        salt=STATIC_KDF_SALT,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )


def _derive_legacy_dynamic_key(secret: str) -> bytes:
    salt = hashlib.sha256(secret.encode("utf-8")).digest()[:16]
    return hashlib.scrypt(
        secret.encode("utf-8"),
        salt=salt,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )


def decrypt_omniroute_secret(ciphertext: str, encryption_secret: str) -> str:
    """Decrypt OmniRoute `enc:v1:<iv_hex>:<ct_hex>:<tag_hex>` in memory."""
    if not ciphertext.startswith(ENC_PREFIX):
        return ciphertext
    body = ciphertext[len(ENC_PREFIX) :]
    parts = body.split(":")
    if len(parts) != 3:
        raise ValueError("Invalid encrypted secret envelope format")
    iv_hex, ct_hex, tag_hex = parts
    iv = bytes.fromhex(iv_hex)
    ct = bytes.fromhex(ct_hex)
    tag = bytes.fromhex(tag_hex)
    if len(iv) != 16 or len(tag) != 16:
        raise ValueError("Invalid AES-256-GCM IV or auth tag length")

    for kdf in (_derive_static_key, _derive_legacy_dynamic_key):
        try:
            key_bytes = kdf(encryption_secret)
            plaintext = AESGCM(key_bytes).decrypt(iv, ct + tag, None)
            return plaintext.decode("utf-8")
        except (InvalidTag, UnicodeDecodeError, ValueError):
            continue
    raise ValueError("Failed to decrypt OmniRoute secret with static or legacy key")


@dataclass(frozen=True)
class PoolKey:
    """In-memory credential handle whose repr/str never reveals key material."""

    index: int
    connection_id: str
    name: str
    _api_key: str = field(repr=False, compare=False)

    @property
    def api_key(self) -> str:
        return self._api_key

    def metadata(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "connection_id": self.connection_id,
            "name": self.name,
            "key_present": bool(self._api_key),
        }

    def __repr__(self) -> str:
        return (
            f"PoolKey(index={self.index}, connection_id={self.connection_id!r}, "
            f"name={self.name!r}, api_key='[REDACTED]')"
        )

    def __str__(self) -> str:
        return f"PoolKey#{self.index}({self.name})"


@dataclass(frozen=True)
class QuotaClassification:
    kind: str  # "503" | "rpd" | "tpm" | "rpm" | "rate_limit"
    cooldown_seconds: float
    reset_at_epoch: float


def next_pacific_midnight_epoch(now: float | None = None) -> float:
    """Compute next midnight America/Los_Angeles (Google AI Studio RPD reset)."""
    current = time.time() if now is None else now
    try:
        pt = ZoneInfo("America/Los_Angeles")
        dt = datetime.fromtimestamp(current, tz=pt)
        next_day = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
        return next_day.timestamp()
    except (ZoneInfoNotFoundError, KeyError, OSError):
        # Fallback if tzdata unavailable: UTC-8 conservative
        pt_fallback = timezone(timedelta(hours=-8))
        dt = datetime.fromtimestamp(current, tz=pt_fallback)
        next_day = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=5, microsecond=0)
        return next_day.timestamp()


def classify_rate_limit_error(
    status_code: int | None,
    error_text: str = "",
    *,
    now: float | None = None,
) -> QuotaClassification:
    current = time.time() if now is None else now
    lower = (error_text or "").lower()

    if status_code == 503:
        return QuotaClassification(kind="503", cooldown_seconds=15.0, reset_at_epoch=current + 15.0)

    if status_code == 429 or "resource_exhausted" in lower or "quota exceeded" in lower:
        if (
            "_per_day" in lower
            or "per day" in lower
            or "perday" in lower
            or "per_day" in lower
            or "rpd" in lower
            or "daily" in lower
        ):
            reset_ts = next_pacific_midnight_epoch(current)
            return QuotaClassification(
                kind="rpd",
                cooldown_seconds=max(60.0, reset_ts - current),
                reset_at_epoch=reset_ts,
            )
        if "input_token_count" in lower or "token_count" in lower or "tpm" in lower:
            return QuotaClassification(
                kind="tpm", cooldown_seconds=62.0, reset_at_epoch=current + 62.0
            )
        return QuotaClassification(
            kind="rpm", cooldown_seconds=62.0, reset_at_epoch=current + 62.0
        )

    return QuotaClassification(
        kind="transient", cooldown_seconds=10.0, reset_at_epoch=current + 10.0
    )


class PoolExhaustedError(RuntimeError):
    """Raised when every non-cooled pool key fails or is on cooldown."""


class GeminiKeyPool:
    """Round-robin + per-(key_index, model) cooldown manager over OmniRoute's 35 keys."""

    def __init__(self, keys: list[PoolKey]) -> None:
        if not keys:
            raise ValueError("GeminiKeyPool requires at least one key")
        self._keys = list(keys)
        self._cursor = 0
        self._lock = threading.Lock()
        # (key_index, model_id) -> {"until": float, "kind": str, "status": int}
        self._cooldowns: dict[tuple[int, str], dict[str, Any]] = {}

    @classmethod
    def from_omniroute(
        cls,
        db_path: Path | str = DEFAULT_DB_PATH,
        env_path: Path | str = DEFAULT_ENV_PATH,
        *,
        provider: str = "gemini",
    ) -> GeminiKeyPool:
        if sqlite3.sqlite_version_info < (3, 39, 0):
            raise RuntimeError(
                f"SQLite >= 3.39.0 required for OmniRoute storage.sqlite "
                f"(found {sqlite3.sqlite_version}). Run with Python 3.12+."
            )
        enc_secret = os.environ.get("STORAGE_ENCRYPTION_KEY") or parse_dotenv_var(
            env_path, "STORAGE_ENCRYPTION_KEY"
        )
        resolved_db = Path(db_path).resolve()
        if not resolved_db.exists():
            raise FileNotFoundError(f"OmniRoute SQLite DB not found at {resolved_db}")

        uri = f"file:{quote(resolved_db.as_posix())}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        try:
            rows = conn.execute(
                """
                SELECT id, name, api_key
                FROM provider_connections
                WHERE provider = ? AND is_active = 1 AND auth_type = 'apikey'
                ORDER BY priority ASC, name ASC
                """,
                (provider,),
            ).fetchall()
        finally:
            conn.close()

        keys: list[PoolKey] = []
        for idx, (conn_id, name, enc_api_key) in enumerate(rows):
            if not enc_api_key:
                continue
            plaintext = decrypt_omniroute_secret(str(enc_api_key), enc_secret)
            keys.append(
                PoolKey(
                    index=idx,
                    connection_id=str(conn_id),
                    name=str(name or f"key-{idx}"),
                    _api_key=plaintext,
                )
            )
        if not keys:
            raise RuntimeError(
                f"No active '{provider}' apikey connections found in {resolved_db}"
            )
        return cls(keys)

    @property
    def size(self) -> int:
        return len(self._keys)

    def _known_secrets(self) -> list[str]:
        return [k.api_key for k in self._keys]

    def redact(self, text: str) -> str:
        return redact_secrets(text, self._known_secrets())

    def get_key(self, key_index: int) -> PoolKey:
        return self._keys[key_index]

    def next_available_key(
        self,
        model_id: str,
        *,
        pinned_key_index: int | None = None,
        exclude: set[int] | None = None,
        now: float | None = None,
    ) -> PoolKey | None:
        current = time.time() if now is None else now
        excluded = exclude or set()
        with self._lock:
            self._prune_expired_locked(current)
            if pinned_key_index is not None:
                if pinned_key_index in excluded:
                    return None
                cd = self._cooldowns.get((pinned_key_index, model_id))
                if cd and cd["until"] > current:
                    return None
                return self._keys[pinned_key_index]

            n = len(self._keys)
            for offset in range(n):
                idx = (self._cursor + offset) % n
                if idx in excluded:
                    continue
                cd = self._cooldowns.get((idx, model_id))
                if cd and cd["until"] > current:
                    continue
                self._cursor = (idx + 1) % n
                return self._keys[idx]
            return None

    def mark_cooldown(
        self,
        key_index: int,
        model_id: str,
        status_code: int | None,
        error_text: str = "",
        *,
        now: float | None = None,
    ) -> QuotaClassification:
        classification = classify_rate_limit_error(status_code, error_text, now=now)
        with self._lock:
            self._cooldowns[(key_index, model_id)] = {
                "until": classification.reset_at_epoch,
                "kind": classification.kind,
                "status": status_code,
            }
        return classification

    def _prune_expired_locked(self, now: float) -> None:
        expired = [k for k, v in self._cooldowns.items() if v["until"] <= now]
        for k in expired:
            del self._cooldowns[k]

    def status_summary(self, *, now: float | None = None) -> dict[str, Any]:
        current = time.time() if now is None else now
        with self._lock:
            self._prune_expired_locked(current)
            active_cooldowns = [
                {
                    "key_index": idx,
                    "key_name": self._keys[idx].name,
                    "model_id": model,
                    "kind": info["kind"],
                    "status": info["status"],
                    "remaining_seconds": round(max(0.0, info["until"] - current), 1),
                }
                for (idx, model), info in sorted(self._cooldowns.items())
            ]
        return {
            "total_keys": len(self._keys),
            "keys": [k.metadata() for k in self._keys],
            "active_cooldowns": active_cooldowns,
        }

    def execute_with_rotation(
        self,
        model_id: str,
        fn: Callable[[PoolKey], T],
        *,
        pinned_key_index: int | None = None,
        max_attempts: int | None = None,
    ) -> tuple[PoolKey, T]:
        """Run `fn(pool_key)` with per-(key_index, model) 429/503 cooldown & rotation."""
        limit = (
            1
            if pinned_key_index is not None
            else min(len(self._keys), max_attempts or len(self._keys))
        )
        tried: set[int] = set()
        errors: list[str] = []

        for _ in range(limit):
            key = self.next_available_key(
                model_id,
                pinned_key_index=pinned_key_index,
                exclude=tried,
            )
            if key is None:
                break
            tried.add(key.index)
            try:
                result = fn(key)
                return key, result
            except (
                genai_errors.APIError,
                httpx.HTTPError,
                RuntimeError,
                OSError,
                TimeoutError,
            ) as exc:
                status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                resp = getattr(exc, "response", None)
                if status is None and resp is not None:
                    status = getattr(resp, "status_code", None)
                msg = self.redact(str(exc))

                is_rotatable = (
                    status in (429, 500, 502, 503, 504)
                    or "429" in msg
                    or "503" in msg
                    or "resource_exhausted" in msg.lower()
                    or "unavailable" in msg.lower()
                )
                if is_rotatable:
                    eff_status = (
                        status if isinstance(status, int) else (429 if "429" in msg else 503)
                    )
                    self.mark_cooldown(key.index, model_id, eff_status, msg)
                    errors.append(f"key#{key.index}({status}): {msg[:180]}")
                    continue
                raise RuntimeError(f"Non-rotatable error on key#{key.index}: {msg}") from None

        summary = "; ".join(errors[-5:]) if errors else "all keys currently in cooldown"
        raise PoolExhaustedError(
            f"Pool exhausted for model '{model_id}' after {len(tried)} attempt(s): {summary}"
        )

    def __repr__(self) -> str:
        return f"GeminiKeyPool(size={len(self._keys)}, cursor={self._cursor})"
