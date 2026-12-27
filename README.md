# SQL Analyst Gateway

A sub-second, schema-portable natural-language-to-SQL platform for PostgreSQL. Requests flow through a 3-tier pipeline—**Tier-0 Direct DB router** (declarative `semantic_layer.yaml`, 0 LLM calls), **Tier-1 Local ONNX Semantic Cache** (`fastembed` `BAAI/bge-small-en-v1.5` + pgvector HNSW, 0 external embedding calls), and **Tier-2 Fast Schema-Aware LLM**—all executing read-only SQL over a persistent, connection-pooled **MCP server** (Streamable HTTP + stdio fallback).

## Architecture

```text
                       +-------------------------------------------+
  User / Dashboard --> |  FastAPI Gateway (gateway/main.py)        |
  /ask, /v1/*          |  - Bearer auth & per-tenant rate limiting |
                       |  - Tier-0 Direct Router (semantic_layer)  |
                       |  - Tier-1 Local ONNX + pgvector HNSW      |
                       |  - Background cache pruning & re-judge    |
                       |  - Slack/Discord/JSON drift webhooks      |
                       |  - Mounted Streamable HTTP MCP (/mcp)     |
                       +-----+-------------------------------+-----+
                             |                               |
          Pooled read-only   |                               | HTTPS (Tier-2 miss only)
          psycopg_pool       v                               v
             +----------------------------------+   +---------------+
             |   PostgreSQL / Supabase          |   | Upstream LLM  |
             |   pgvector HNSW (384 & 1536 dim) |   | (OpenAI-comp) |
             |   <schema>.* | calls, cache, ... |   +---------------+
             +-----------------+----------------+
                               ^
                      +--------+--------+
                      | dashboard/app.py|
                      | (Streamlit)     |
                      +-----------------+
```

## Key Features

- **Sub-Second Persistent MCP & Connection Pooling:** `mcp_server/server.py` uses a persistent read-only `psycopg_pool.ConnectionPool` (`SET statement_timeout` per connection, `sqlglot` AST validation, `EXPLAIN` cost cap, 8s resource TTL cache) exposed via Streamable HTTP (mounted inside `/mcp` on the gateway or standalone on `:8001`, with `stdio` fallback for `mcp dev` and tests).
- **Zero-API Local Embeddings:** `EMBED_MODE=local` runs `BAAI/bge-small-en-v1.5` (384-dim ONNX via `fastembed`) in ~6 ms with 0 external embedding API calls, backed by dedicated 384-dim partial pgvector HNSW indexes and a constraint-aware semantic guard (0% false-positive rate on near-miss opposites).
- **Schema-Portable via `semantic_layer.yaml`:** Tables, joins, metrics, dimensions, synonyms, watermark queries, allowed MCP schema, and Tier-2 LLM domain notes are all driven declaratively from `semantic_layer.yaml` (override via `SEMANTIC_LAYER_PATH`).
- **Production Hardening & Automation:** Background expired-cache pruning, automated webhook drift alerts (Slack / Discord / generic JSON) on judge `drift` or eval accuracy drops `> 2.0` pts, multi-mode `Dockerfile`, `render.yaml`, `railway.toml`, Cloud Run & Streamlit Cloud guides, and GitHub Actions CI/CD.

## Layout

- `semantic_layer.yaml` — Declarative schema, metrics, joins, dimensions, watermark & LLM notes
- `mcp_server/server.py` — Read-only pooled MCP server (Streamable HTTP + stdio)
- `agent/agent.py`, `router.py`, `semantic_layer.py` — 3-tier NL-to-SQL pipeline & YAML loader
- `gateway/main.py`, `cache.py`, `judge.py`, `alerts.py`, `pricing.py` — FastAPI gateway, local ONNX + pgvector cache, background pruner, re-judge, and drift webhooks
- `db/init.sql` — Sample `shop` schema + seed data, read-only `analyst` role, RLS-hardened gateway/eval tables & partial HNSW indexes (`384` and `1536` dim)
- `evals/` — 32-question eval suite (`gold.json`, `run_eval.py`) and offline/benchmark pytest suites
- `dashboard/app.py` — Streamlit + Plotly monitoring and Ask AI UI
- `Dockerfile`, `docker-entrypoint.sh`, `render.yaml`, `railway.toml`, `docs/deploy.md` — Production packaging & one-click HTTPS deployment

## Quick Start (Local)

1. **Start PostgreSQL 16 + pgvector** (or point `.env` at Supabase):
   ```bash
   docker compose up -d
   ```

2. **Create virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   pip install -e ".[dev,dashboard]"
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
   Fill in `UPSTREAM_API_KEY` (and your Postgres/Supabase URLs). `EMBED_MODE=local` works out of the box with zero external embedding API keys.

4. **Start the gateway (includes mounted `/mcp`):**
   ```bash
   python -m gateway.main
   ```
   *(Optional)* Run MCP as a standalone HTTP server instead:
   ```bash
   python -m mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8001
   ```
   Or inspect with `mcp dev mcp_server/server.py` (stdio).

5. **Ask questions, launch the dashboard, or run evals:**
   ```bash
   python -m agent.agent "Who is the top buyer?"
   streamlit run dashboard/app.py
   python -m evals.run_eval --cache both --delay 5
   ```

6. **Run linting and tests:**
   ```bash
   ruff check .
   pytest evals -v
   ```

## Production Deployment

See [docs/deploy.md](docs/deploy.md) for one-click deployment instructions for **Render**, **Railway**, **Google Cloud Run**, and **Streamlit Community Cloud**, plus how to swap `semantic_layer.yaml` for any Postgres database.
