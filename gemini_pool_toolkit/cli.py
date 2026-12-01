"""CLI entrypoint (`gemini-pool`) for the 35-key AI Studio GenAI & Interactions toolkit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .context_ops import (
    create_explicit_cache,
    generate_content_with_pool,
    get_batch_status,
    list_files,
    submit_batch,
    upload_file,
)
from .interactions import (
    create_self_hosted_environment,
    run_antigravity_agent,
    run_long_decode,
)
from .models import AGENT_SPECS, list_models
from .pool import DEFAULT_DB_PATH, DEFAULT_ENV_PATH, GeminiKeyPool, redact_secrets


def _print_json(data: Any, pool: GeminiKeyPool | None = None) -> None:
    dumped = json.dumps(data, indent=2, default=str)
    print(pool.redact(dumped) if pool else redact_secrets(dumped))


def _load_pool(args: argparse.Namespace) -> GeminiKeyPool:
    return GeminiKeyPool.from_omniroute(db_path=args.db_path, env_path=args.env_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gemini-pool",
        description="Zero-leak 35-key Google AI Studio GenAI SDK, Interactions & Long-Decode CLI",
    )
    parser.add_argument("--db-path", default=str(DEFAULT_DB_PATH), help="Path to storage.sqlite")
    parser.add_argument("--env-path", default=str(DEFAULT_ENV_PATH), help="Path to OmniRoute .env")

    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser(
        "pool-status", help="Show active pool key count & cooldowns (no secrets)"
    )
    p_status.add_argument("--json", action="store_true", help="Output JSON")

    p_models = sub.add_parser(
        "models", help="Show supported models, thinking levels & pool quotas"
    )
    p_models.add_argument("--include-excluded", action="store_true", help="Include gemma-4-31b-it")
    p_models.add_argument("--json", action="store_true", help="Output JSON")

    p_chat = sub.add_parser("chat", help="Run generateContent across the 35-key pool")
    p_chat.add_argument("--model", required=True)
    p_chat.add_argument("--prompt", required=True)
    p_chat.add_argument("--thinking-level", default=None)
    p_chat.add_argument("--system", default=None)
    p_chat.add_argument("--max-output-tokens", type=int, default=None)
    p_chat.add_argument("--cached-content", default=None)
    p_chat.add_argument("--key-index", type=int, default=None)
    p_chat.add_argument("--allow-excluded", action="store_true")
    p_chat.add_argument("--force-input", action="store_true")
    p_chat.add_argument("--json", action="store_true")

    p_agent = sub.add_parser(
        "agent", help="Run AI Studio Antigravity Agent via v1beta/interactions"
    )
    p_agent.add_argument("--prompt", required=True)
    p_agent.add_argument("--agent", default="antigravity-preview-09-2026")
    p_agent.add_argument("--model", default="gemini-4-hydrogen")
    p_agent.add_argument("--environment", default="remote")
    p_agent.add_argument("--max-total-tokens", type=int, default=None)
    p_agent.add_argument("--previous-interaction-id", default=None)
    p_agent.add_argument("--key-index", type=int, default=None)
    p_agent.add_argument(
        "--sync", action="store_true", help="Use background=False synchronous mode"
    )
    p_agent.add_argument("--timeout", type=float, default=300.0)
    p_agent.add_argument("--json", action="store_true")

    p_ld = sub.add_parser(
        "long-decode", help="Run >65K up to 1M output Long Decode on Interactions API"
    )
    p_ld.add_argument("--prompt", required=True)
    p_ld.add_argument("--model", default="gemini-4-hydrogen")
    p_ld.add_argument("--max-output-tokens", type=int, default=131_072)
    p_ld.add_argument("--thinking-level", default="high")
    p_ld.add_argument("--key-index", type=int, default=None)
    p_ld.add_argument("--timeout", type=float, default=600.0)
    p_ld.add_argument("--json", action="store_true")

    p_files = sub.add_parser("files", help="Upload or list files on a pinned pool key")
    files_sub = p_files.add_subparsers(dest="files_cmd", required=True)
    p_fu = files_sub.add_parser("upload")
    p_fu.add_argument("path")
    p_fu.add_argument("--mime-type", default=None)
    p_fu.add_argument("--key-index", type=int, default=None)
    p_fl = files_sub.add_parser("list")
    p_fl.add_argument("--key-index", type=int, required=True)

    p_cache = sub.add_parser("cache", help="Create explicit Context Cache (Gemini 3.x only)")
    cache_sub = p_cache.add_subparsers(dest="cache_cmd", required=True)
    p_cc = cache_sub.add_parser("create")
    p_cc.add_argument("--model", required=True)
    p_cc.add_argument("--prompt-file", required=True)
    p_cc.add_argument("--ttl", default="3600s")
    p_cc.add_argument("--key-index", type=int, default=None)

    p_batch = sub.add_parser(
        "batch", help="Submit or inspect Gemini Batch API jobs (1M/65K offload)"
    )
    batch_sub = p_batch.add_subparsers(dest="batch_cmd", required=True)
    p_bc = batch_sub.add_parser("create")
    p_bc.add_argument("--model", required=True)
    p_bc.add_argument("--prompt", action="append", required=True)
    p_bc.add_argument("--key-index", type=int, default=None)
    p_bs = batch_sub.add_parser("status")
    p_bs.add_argument("name")
    p_bs.add_argument("--key-index", type=int, required=True)

    p_env = sub.add_parser(
        "env-create",
        help="Provision a self-hosted environment and write scoped key to docker/.env.worker",
    )
    p_env.add_argument("--key-index", type=int, default=None)
    p_env.add_argument(
        "--env-file",
        default="docker/.env.worker",
        help="Destination file for GEMINI_ENVIRONMENT_KEY (never printed to stdout)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        models = list_models(include_excluded=args.include_excluded)
        if args.json:
            _print_json(
                {
                    "models": [
                        {
                            "model_id": m.model_id,
                            "context_window": m.context_window,
                            "sync_max_output": m.sync_max_output,
                            "long_decode_max_output": m.long_decode_max_output,
                            "thinking_levels": list(m.thinking_levels),
                            "default_thinking_level": m.default_thinking_level,
                            "supports_explicit_caching": m.supports_explicit_caching,
                            "viable_for_ide": m.viable_for_ide,
                            "excluded_by_default": m.excluded_by_default,
                            "per_key_quota": {"rpm": m.rpm, "tpm": m.tpm, "rpd": m.rpd},
                            "pool_35x_quota": {
                                "rpm": m.pool_rpm,
                                "tpm": m.pool_tpm,
                                "rpd": m.pool_rpd,
                            },
                        }
                        for m in models
                    ],
                    "agents": {
                        aid: {
                            "agent_id": a.agent_id,
                            "context_window": a.context_window,
                            "max_output_tokens": a.max_output_tokens,
                            "supported_models": list(a.supported_models),
                            "per_key_quota": {"rpm": a.rpm, "tpm": a.tpm, "rpd": a.rpd},
                            "pool_35x_quota": {
                                "rpm": a.pool_rpm,
                                "tpm": a.pool_tpm,
                                "rpd": a.pool_rpd,
                            },
                        }
                        for aid, a in AGENT_SPECS.items()
                    },
                }
            )
        else:
            for m in models:
                tag = " [EXCLUDED-BY-DEFAULT]" if m.excluded_by_default else ""
                print(
                    f"{m.model_id}{tag}: ctx={m.context_window}, "
                    f"out={m.sync_max_output}/{m.long_decode_max_output}, "
                    f"thinking={','.join(m.thinking_levels)} (default={m.default_thinking_level}), "
                    f"quota={m.rpm}RPM/{m.tpm}TPM/{m.rpd}RPD "
                    f"(35x: {m.pool_rpm}RPM/{m.pool_tpm}TPM/{m.pool_rpd}RPD)"
                )
            for aid, a in AGENT_SPECS.items():
                print(
                    f"[AGENT] {aid}: ctx={a.context_window}, out={a.max_output_tokens}, "
                    f"quota={a.rpm}RPM/{a.tpm}TPM/{a.rpd}RPD "
                    f"(35x: {a.pool_rpm}RPM/{a.pool_tpm}TPM/{a.pool_rpd}RPD)"
                )
        return 0

    pool = _load_pool(args)

    if args.command == "pool-status":
        summary = pool.status_summary()
        if args.json:
            _print_json(summary, pool)
        else:
            print(f"Active Gemini pool keys: {summary['total_keys']}")
            print(f"Active cooldowns: {len(summary['active_cooldowns'])}")
            for k in summary["keys"]:
                print(
                    f"  [{k['index']:02d}] {k['name']} "
                    f"(id={k['connection_id']}, key_present={k['key_present']})"
                )
        return 0

    if args.command == "chat":
        res = generate_content_with_pool(
            pool,
            args.model,
            args.prompt,
            thinking_level=args.thinking_level,
            system_instruction=args.system,
            cached_content=args.cached_content,
            max_output_tokens=args.max_output_tokens,
            allow_excluded=args.allow_excluded,
            override_input_guard=args.force_input,
            pinned_key_index=args.key_index,
        )
        if args.json:
            _print_json(res.__dict__, pool)
        else:
            print(
                f"[{res.model_id} | key#{res.key_index} | {res.latency_ms}ms | "
                f"prompt={res.prompt_tokens} thoughts={res.thoughts_tokens} "
                f"out={res.output_tokens}]"
            )
            print(res.text)
        return 0

    if args.command == "agent":
        res = run_antigravity_agent(
            pool,
            args.prompt,
            agent_id=args.agent,
            model=args.model,
            environment=args.environment,
            max_total_tokens=args.max_total_tokens,
            previous_interaction_id=args.previous_interaction_id,
            pinned_key_index=args.key_index,
            background=not args.sync,
            timeout_s=args.timeout,
        )
        if args.json:
            _print_json(
                {
                    "interaction_id": res.interaction_id,
                    "status": res.status,
                    "key_index": res.key_index,
                    "environment_id": res.environment_id,
                    "usage": res.usage,
                    "context_tokens_accurate": res.context_tokens_accurate,
                    "text": res.text,
                },
                pool,
            )
        else:
            print(
                f"[{args.agent} ({args.model}) | id={res.interaction_id} | status={res.status} | "
                f"key#{res.key_index} | ctx_tokens={res.context_tokens_accurate}]"
            )
            print(res.text)
        return 0

    if args.command == "long-decode":
        res = run_long_decode(
            pool,
            args.prompt,
            model=args.model,
            max_output_tokens=args.max_output_tokens,
            thinking_level=args.thinking_level,
            pinned_key_index=args.key_index,
            timeout_s=args.timeout,
        )
        if args.json:
            _print_json(
                {
                    "interaction_id": res.interaction_id,
                    "status": res.status,
                    "key_index": res.key_index,
                    "hops": res.hops,
                    "usage": res.usage,
                    "context_tokens_accurate": res.context_tokens_accurate,
                    "text": res.text,
                },
                pool,
            )
        else:
            print(
                f"[{args.model} long-decode | id={res.interaction_id} | status={res.status} | "
                f"hops={res.hops} | key#{res.key_index} | ctx_tokens={res.context_tokens_accurate}]"
            )
            print(res.text)
        return 0

    if args.command == "files":
        if args.files_cmd == "upload":
            _print_json(
                upload_file(pool, args.path, mime_type=args.mime_type, key_index=args.key_index),
                pool,
            )
        else:
            _print_json(list_files(pool, key_index=args.key_index), pool)
        return 0

    if args.command == "cache":
        content_text = Path(args.prompt_file).read_text(encoding="utf-8")
        _print_json(
            create_explicit_cache(
                pool,
                args.model,
                content_text,
                ttl=args.ttl,
                key_index=args.key_index,
            ),
            pool,
        )
        return 0

    if args.command == "batch":
        if args.batch_cmd == "create":
            _print_json(
                submit_batch(pool, args.model, args.prompt, key_index=args.key_index),
                pool,
            )
        else:
            _print_json(
                get_batch_status(pool, args.name, key_index=args.key_index),
                pool,
            )
        return 0

    if args.command == "env-create":
        created = create_self_hosted_environment(pool, pinned_key_index=args.key_index)
        env_key = created.pop("environment_key", "")
        dest = Path(args.env_file)
        dest.parent.mkdir(parents=True, exist_ok=True)
        existing_lines: list[str] = []
        if dest.exists():
            existing_lines = [
                line
                for line in dest.read_text(encoding="utf-8").splitlines()
                if not line.startswith("GEMINI_ENVIRONMENT_KEY=")
                and not line.startswith("GEMINI_ENVIRONMENT_ID=")
                and not line.startswith("GEMINI_POOL_KEY_INDEX=")
            ]
        new_lines = existing_lines + [
            f"GEMINI_ENVIRONMENT_ID={created['id']}",
            f"GEMINI_POOL_KEY_INDEX={created['key_index']}",
            f"GEMINI_ENVIRONMENT_KEY={env_key}",
        ]
        dest.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        _print_json(
            {
                "id": created["id"],
                "key_index": created["key_index"],
                "status": created["status"],
                "env_file": str(dest),
                "environment_key_saved": bool(env_key),
            },
            pool,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
