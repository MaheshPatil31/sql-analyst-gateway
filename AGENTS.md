# sql-analyst-gateway — Operational Rules

## Running Locally (Windows)
- Start the gateway with `python -m gateway.main` (not bare `uvicorn gateway.main:app`). On Windows, `psycopg` async pools require `SelectorEventLoop`, which `gateway/main.py` configures in `__main__`.
- Run tests and linting via the venv: `.venv\Scripts\python.exe -m pytest evals -v` and `.venv\Scripts\ruff.exe check .`.

## Supabase & Postgres
- Never pass `options="-c statement_timeout=..."` in `psycopg.connect(...)` when connecting through Supavisor. Connect cleanly, set `conn.read_only = True`, and execute `SET statement_timeout = <ms>` inside the cursor.
- Install `pgvector` in the `extensions` schema (not `public`), and keep `search_path = public, extensions` for admin roles.
- Keep RLS enabled on `public.calls`, `public.cache_entries`, `public.judgments`, and `public.eval_runs`, with `REVOKE ALL` from `anon` and `authenticated`. Grant access only to dedicated roles (e.g., `gateway_admin`).
- Never hardcode or commit real credentials/passwords in `db/init.sql`, `apply_migration`, or source files; keep secrets in `.env` (gitignored).
- Keep the `analyst` role strictly read-only (`default_transaction_read_only = on`, `search_path = shop`, no access to `public`).

## Gemini Free-Tier & OpenAI-Compat Endpoint
- Put the real Gemini API key in `UPSTREAM_API_KEY` (with `UPSTREAM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai`) and keep `LLM_API_KEY=local-gateway` for the agent.
- Default to `gemini-3.5-flash-lite` for both `LLM_MODEL` and `JUDGE_MODEL` on the free tier (`gemini-2.5-flash*` may return `404` for new accounts, and `gemini-3-flash-preview` has a 20 req/day free-tier cap).
- Preserve full assistant message dicts (including `extra_content` / `thought_signature`) when replaying tool-calling turns.
- Use `evals.run_eval --delay <seconds>` (e.g., `--delay 5`) and bounded gateway retries on `429`/`503` when running against free-tier quotas.
