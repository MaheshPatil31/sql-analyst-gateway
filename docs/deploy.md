# Production Deployment Guide

SQL Analyst Gateway ships with a single multi-mode Linux `Dockerfile` (`python:3.12-slim`) with pre-baked `BAAI/bge-small-en-v1.5` ONNX embedding weights (~67 MB) so container cold starts require zero HuggingFace downloads.

## Container Modes (`SERVICE_MODE`)

| `SERVICE_MODE` | Default Port | What It Runs |
| --- | --- | --- |
| `gateway` (default) | `8000` (`$PORT`) | FastAPI gateway (`/ask`, `/v1/*`, `/stats`, `/healthz`) + mounted persistent Streamable HTTP MCP (`/mcp`) |
| `mcp` | `8001` (`$PORT`) | Standalone persistent Streamable HTTP MCP server (`/mcp`) with pooled read-only Postgres connections |
| `dashboard` | `8501` (`$PORT`) | Streamlit observability & Ask AI dashboard (`dashboard/app.py`) |

## Required Secrets (Environment Variables)

Set these secrets in your cloud host (never commit them):

- `ADMIN_DATABASE_URL` — Postgres/Supabase admin connection string (gateway cache, calls, judgments, evals)
- `ANALYST_DATABASE_URL` — Strictly read-only Postgres/Supabase analyst connection string
- `UPSTREAM_BASE_URL` — e.g. `https://generativelanguage.googleapis.com/v1beta/openai` or `https://api.openai.com/v1`
- `UPSTREAM_API_KEY` — Upstream LLM provider API key
- `GATEWAY_API_KEY` — Strong random bearer token protecting `/ask`, `/v1/*`, `/stats`, `/feedback`, and `/mcp`
- `ALERT_WEBHOOK_URL` — *(Optional)* Slack, Discord, or generic JSON webhook URL for cache drift & eval drop alerts

Recommended production defaults (already set in `render.yaml`):

```env
EMBED_MODE=local
EMBED_MODEL=BAAI/bge-small-en-v1.5
EMBED_DIM=384
SEMANTIC_THRESHOLD=0.88
QUESTION_SEMANTIC_THRESHOLD=0.88
MOUNT_MCP=true
CACHE_TTL_SECONDS=3600
CACHE_PRUNE_INTERVAL_SECONDS=300
RESOURCE_CACHE_TTL_S=8
```

---

## Option 1: Render (One-Click Blueprint)

1. Connect this GitHub repository in the Render dashboard (**New -> Blueprint**).
2. Render automatically reads `render.yaml`, builds `Dockerfile`, and configures `/healthz`.
3. Fill in the `sync: false` secrets (`ADMIN_DATABASE_URL`, `ANALYST_DATABASE_URL`, `UPSTREAM_API_KEY`, `GATEWAY_API_KEY`, optional `ALERT_WEBHOOK_URL`).
4. Click **Apply** — your HTTPS gateway + mounted `/mcp` server is live.

## Option 2: Railway

1. Create a **New Project -> Deploy from GitHub Repo** and select this repository.
2. Railway reads `railway.toml` (`builder = "DOCKERFILE"`, `healthcheckPath = "/healthz"`).
3. Add the required environment variables under **Variables** and deploy.
4. *(Optional)* Add a second service from the same repo with `SERVICE_MODE=dashboard` and `GATEWAY_URL=https://<your-gateway>.up.railway.app` to host Streamlit alongside it.

## Option 3: Google Cloud Run

Build and deploy the unified Gateway + MCP container directly from source:

```bash
gcloud run deploy sql-analyst-gateway \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 5 \
  --set-env-vars "SERVICE_MODE=gateway,MOUNT_MCP=true,EMBED_MODE=local,EMBED_MODEL=BAAI/bge-small-en-v1.5,EMBED_DIM=384,SEMANTIC_THRESHOLD=0.88,QUESTION_SEMANTIC_THRESHOLD=0.88,LLM_MODEL=gemini-3.5-flash-lite,JUDGE_MODEL=gemini-3.5-flash-lite,UPSTREAM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai" \
  --set-secrets "ADMIN_DATABASE_URL=ADMIN_DATABASE_URL:latest,ANALYST_DATABASE_URL=ANALYST_DATABASE_URL:latest,UPSTREAM_API_KEY=UPSTREAM_API_KEY:latest,GATEWAY_API_KEY=GATEWAY_API_KEY:latest,ALERT_WEBHOOK_URL=ALERT_WEBHOOK_URL:latest"
```

## Option 4: Streamlit Community Cloud (Dashboard)

1. Go to [share.streamlit.io](https://share.streamlit.io) -> **New app**.
2. Select this repository, branch `main`, and main file path `dashboard/app.py`.
3. Under **Advanced settings -> Secrets**, add:
   ```toml
   ADMIN_DATABASE_URL = "postgresql://..."
   GATEWAY_URL = "https://<your-deployed-gateway-url>"
   GATEWAY_API_KEY = "<your-gateway-bearer-token>"
   ```
4. Streamlit Community Cloud installs `requirements-dashboard.txt` (or `pyproject.toml`) and launches the live dashboard over HTTPS.

---

## Connecting Any Postgres Database (`semantic_layer.yaml`)

To point SQL Analyst Gateway at a different Postgres schema with zero Python changes:

1. Create a read-only DB role (`default_transaction_read_only = on`) scoped to your schema.
2. Copy `semantic_layer.yaml` (e.g. to `my_schema.yaml`) and define:
   - `schema`: your Postgres schema name
   - `llm_notes`: domain caveats injected into the Tier-2 LLM prompt
   - `watermark`: tables/columns tracked by `schema://watermark`
   - `entities`, `joins`, `dimensions`, `metrics`, `rankings`, and `guardrails`
3. Set `SEMANTIC_LAYER_PATH=my_schema.yaml` and restart the gateway.
