# Self-Hosted Docker Worker for AI Studio Antigravity

Connects an isolated local container to `antigravity-preview-09-2026` over outbound HTTPS (`gemini-api environments connect`) without exposing inbound ports or putting your master Gemini API keys inside the container.

## Quick Start (after starting Docker Desktop)

1. Provision a self-hosted environment using your 35-key pool (writes `GEMINI_ENVIRONMENT_ID`, `GEMINI_POOL_KEY_INDEX`, and scoped `GEMINI_ENVIRONMENT_KEY` into `docker/.env.worker` without printing secrets):
   ```powershell
   cd C:\Users\avich\.gemini\antigravity\scratch\gemini-pool-toolkit
   .\.venv\Scripts\gemini-pool.exe env-create
   ```
2. Start the worker mounted to the target workspace (defaults to `gemini-pool-toolkit` if `WORKSPACE_DIR` is omitted):
   ```powershell
   $env:WORKSPACE_DIR = "C:\path\to\your\project"
   docker compose -f docker/docker-compose.yml up -d --build
   ```
3. Run AI Studio Antigravity against the mounted container (always pin `--key-index` to `GEMINI_POOL_KEY_INDEX` from `.env.worker`):
   ```powershell
   .\.venv\Scripts\gemini-pool.exe agent --environment "<GEMINI_ENVIRONMENT_ID>" --key-index <GEMINI_POOL_KEY_INDEX> --prompt "Run tests in /workspace and summarize results."
   ```
