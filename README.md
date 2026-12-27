<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="SQL Analyst Gateway — Sub-second, Read-Only NL-to-SQL Platform for PostgreSQL" width="100%" />
</p>

<p align="center">
  <a href="https://maheshpatil31.github.io/sql-analyst-gateway/"><img src="https://img.shields.io/badge/Interactive_Simulator_%26_ROI_Calculator-Live_Demo-8B5CF6?style=for-the-badge" alt="Interactive Simulator & ROI Calculator" /></a>
  <a href="https://www.figma.com/board/RRsmyjosPW33Hdb41gt6W6"><img src="https://img.shields.io/badge/FigJam_Architecture_Board-Open_in_Figma-06B6D4?style=for-the-badge" alt="FigJam Architecture Board" /></a>
  <a href="docs/architecture.md"><img src="https://img.shields.io/badge/Architecture-Deep_Dive-10B981?style=for-the-badge" alt="Architecture Deep Dive" /></a>
  <a href="docs/deploy.md"><img src="https://img.shields.io/badge/Deploy-Render_%7C_Railway_%7C_Cloud_Run-334155?style=for-the-badge" alt="Deployment Guide" /></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white" alt="Python 3.12+" />
  <img src="https://img.shields.io/badge/FastAPI-Gateway-009688?logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector_HNSW-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL + pgvector" />
  <img src="https://img.shields.io/badge/MCP-Streamable_HTTP-10B981" alt="MCP Streamable HTTP" />
  <img src="https://img.shields.io/badge/Tests-105%2F105_Passing-10B981" alt="105/105 Tests Passing" />
</p>

---

## Why Companies Need This (The Business Problem)

Every company sits on valuable PostgreSQL data, yet non-technical teams (founders, finance, ops, support, product) still wait days for ad-hoc SQL tickets. Naive "connect ChatGPT to Postgres" prototypes almost always fail in production for four reasons:

| Production Challenge | Naive Text-to-SQL Prototype | **SQL Analyst Gateway** |
| :--- | :--- | :--- |
| **LLM Cost at Scale** | Sends full schema + multi-step reasoning to an LLM on **100%** of queries | **3-Tier Cascade** resolves ~80% of recurring queries at **$0 LLM cost** (`57.7%` Tier-0 direct DB + Tier-1 local semantic cache) |
| **Slow UX (3–5s waits)** | Every question waits on external embedding + multi-turn LLM roundtrips | **0.28 ms** Tier-0 route (`~25 ms` e2e) · **6.7 ms** local ONNX embed (`0` embedding API calls) |
| **Database Safety Risk** | Prompt injection can run `DROP`/`DELETE`, scan huge tables, or leak `auth.users` & PII | **6-Layer Read-Only MCP + PII Firewall** (`sqlglot` AST, schema lock, column-level PII blocking/masking, `EXPLAIN` cap, `read_only` role) |
| **Silent Cache Drift** | Naive vector caches confuse *"US vs UK"* or keep serving bad answers | **Constraint Guard (`0%` opposite FP)** + **live watermarks** + **5% re-judge** + **feedback self-healing** (👎 auto-evicts cache, 👍 pins SQL) |
| **Schema Lock-In** | Hardcoded prompts & table names per database | **1-Command Scaffolder (`python -m agent.scaffold`)** introspects any Postgres DB (via O(1) `pg_stats`, partitions & MVs) and emits a validated `semantic_layer.yaml` in seconds |
| **Million-Row DB Scans** | Full `COUNT(*)` watermarks, unindexed `Seq Scan`s, wide-schema prompt bloat & O(N) stats loads | **Full-Stack DB Read Engine**: O(1) `pg_stat_user_tables` watermarks, composite/covering/BRIN indexes, declarative `CONCURRENTLY` MV rollups with fallback, plan-tree `EXPLAIN` self-correction, top-K schema pruning & SQL-pushed `/stats` |

> **Try it interactively:** Open the **[Interactive Architecture Simulator & Company ROI Calculator](https://maheshpatil31.github.io/sql-analyst-gateway/)** to trace live questions through all 3 tiers and model your team's monthly LLM savings.

---

## Company ROI & Verified Benchmarks

<p align="center">
  <img src="docs/assets/roi-benchmarks.svg" alt="Company ROI and Verified Repository Benchmarks" width="100%" />
</p>

### How Any Company Uses It (Real Team Playbooks)

- **E-Commerce & Retail Ops** *(built-in `shop` schema)* — Merchandising and finance ask *"Top 5 customers by revenue"*, *"Revenue by category for completed orders"*, or *"Cancelled order count"* in ~25 ms at `$0` LLM cost while payment/PII tables remain inaccessible.
- **B2B SaaS & RevOps** *(swap `SEMANTIC_LAYER_PATH=billing.yaml`)* — Founders and PMs self-serve MRR, active seats, and cohort questions over a read-only replica; live watermarks automatically invalidate cached answers whenever new invoices arrive.
- **FinTech & Support Operations** *(swap `SEMANTIC_LAYER_PATH=ops.yaml`)* — Support leads check SLA breaches and ticket backlogs with per-tenant rate limits, RLS-locked audit telemetry (`calls`, `judgments`, `eval_runs`, `feedback`), and an `EXPLAIN` cost cap that protects production latency.

### Measured Repository Benchmarks

All numbers below are measured directly against this codebase (`pytest evals -v` + local `fastembed` ONNX benchmark):

| Metric | Verified Result | Source |
| :--- | :--- | :--- |
| Automated Test & Lint Suite | **105 / 105 passed**, `0` ruff errors | `evals/test_*.py` |
| Tier-0 Direct DB Coverage (`gold.json`) | **15 / 26 (57.7%)** analytical queries at **0.28 ms** p50 (`0` LLM calls) | `agent/router.py` |
| Local ONNX Embedding Speed (`384-dim`) | **6.69 ms** p50 / **7.39 ms** p95 (`0` external embedding API calls) | `gateway/cache.py` |
| Semantic Precision (Paraphrase vs Opposites) | **100% (5/5)** paraphrase recall · **0% (0/10)** near-miss opposite false positives | `evals/test_semantic_precision.py` |
| SQL & Column-Level PII Security | **23 / 23 (100%)** SQLi, DDL/DML, cross-schema & PII column/star probes blocked + row masking | `evals/test_guardrails.py`, `test_pii_firewall.py` |

---

## System Architecture

<p align="center">
  <img src="docs/assets/architecture-cascade.svg" alt="End-to-End 3-Tier NL-to-SQL Architecture" width="100%" />
</p>

> Prefer an interactive whiteboard? View or copy the editable diagrams on **[FigJam: SQL Analyst Gateway Architecture & Flows](https://www.figma.com/board/RRsmyjosPW33Hdb41gt6W6)**, or read the full technical breakdown in **[docs/architecture.md](docs/architecture.md)**.

### Request Lifecycle (GitHub Mermaid View)

```mermaid
sequenceDiagram
    autonumber
    actor User as Analyst / App / Dashboard
    participant GW as FastAPI Gateway<br/>(Auth, RPM, Watermark)
    participant T0 as Tier-0 Router<br/>(semantic_layer.yaml)
    participant T1 as Tier-1 Cache<br/>(Local ONNX + pgvector)
    participant T2 as Tier-2 Agent<br/>(Schema-Aware LLM)
    participant MCP as Read-Only MCP<br/>(sqlglot + EXPLAIN + Pool)
    participant PG as PostgreSQL / Supabase

    User->>GW: POST /ask ("Top 5 customers by revenue?")
    GW->>MCP: Read schema://watermark (8s TTL)
    GW->>T0: Check declarative YAML intents
    alt Tier-0 Match (57.7% of gold queries · 0.28ms · $0)
        T0->>MCP: run_query(direct_sql)
        MCP->>PG: Pooled read-only SELECT (5s timeout)
        PG-->>User: Fresh answer + SQL ($0 LLM)
    else Tier-0 Escalation
        GW->>T1: Local BGE ONNX embed (6.7ms) + pgvector HNSW
        alt Tier-1 Hit & Constraint Guard PASS ($0 LLM)
            T1->>MCP: Replay verified SQL live
            MCP->>PG: Pooled read-only SELECT
            PG-->>User: Fresh answer + SQL ($0 LLM)
            GW-->>T2: Async 5% sampled re-judge → Slack/Discord on drift
        else True Novel Query (Miss)
            GW->>T2: Pre-injected schema + domain notes
            T2->>MCP: run_query(generated_sql)
            MCP->>PG: Validate AST + EXPLAIN cap + Execute
            PG-->>T1: Store verified trajectory in pgvector
            PG-->>User: Answer + SQL
        end
    end
```

---

## 6-Layer Defense-in-Depth Security

<p align="center">
  <img src="docs/assets/security-defense.svg" alt="6-Layer Enterprise SQL Security and Zero-Drift Architecture" width="100%" />
</p>

---

## Repository Layout

| Path | Responsibility |
| :--- | :--- |
| `semantic_layer.yaml` | Declarative schema, entities, joins, metrics, dimensions, watermarks & LLM domain notes |
| `gateway/main.py` | FastAPI gateway (`/ask`, `/v1/*`, `/stats`, `/feedback`, `/healthz`), Bearer auth, per-tenant RPM, mounted `/mcp`, background pruner |
| `gateway/cache.py` | Local ONNX `fastembed` (`BAAI/bge-small-en-v1.5`), pgvector HNSW (384d & 1536d), constraint-aware semantic guard |
| `gateway/judge.py`, `alerts.py`, `pricing.py` | 5% sampled LLM re-judge, Slack/Discord/JSON drift webhooks, per-model token cost estimator |
| `agent/agent.py`, `router.py`, `semantic_layer.py`, `scaffold.py`, `charts.py` | 3-tier NL-to-SQL pipeline, multi-turn follow-ups, 1-command Postgres→YAML scaffolder & auto-chart inference |
| `mcp_server/server.py` | Persistent `psycopg_pool` read-only MCP server (`sqlglot` AST + column PII firewall/masker, schema lock, `EXPLAIN` cap, 8s TTL cache) |
| `dashboard/app.py` | Streamlit + Plotly multi-turn Ask AI playground with auto-charts, CSV export, cache savings, latency & self-healing feedback |
| `db/init.sql` | Sample `shop` schema + seed data, read-only `analyst` role, RLS-hardened telemetry tables & partial HNSW indexes |
| `evals/` | 32-question gold eval suite (`gold.json`, `run_eval.py`) + 105 automated pytest guardrail, PII, scaffolder & flywheel tests |
| `docs/` | Interactive simulator (`index.html`), architecture deep-dive (`architecture.md`), deployment guide (`deploy.md`), vector SVGs (`assets/`) |

---

## Quick Start (Local)

1. **Start PostgreSQL 16 + pgvector** (or point `.env` at Supabase):
   ```bash
   docker compose up -d
   ```

2. **Create virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate   # macOS/Linux: source .venv/bin/activate
   pip install -e ".[dev,dashboard]"
   ```

3. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
   Fill in `UPSTREAM_API_KEY` (and your Postgres/Supabase URLs). `EMBED_MODE=local` runs `BAAI/bge-small-en-v1.5` locally with **zero** external embedding API keys.

4. **Start the gateway (includes mounted `/mcp`):**
   ```bash
   python -m gateway.main
   ```
   *(Optional)* Run MCP standalone via Streamable HTTP (`python -m mcp_server.server --transport streamable-http --host 127.0.0.1 --port 8001`) or inspect via `mcp dev mcp_server/server.py`.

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

---

## Production Deployment & Onboarding Any Postgres Database

- **One-click HTTPS deployment** for **Render**, **Railway**, **Google Cloud Run**, and **Streamlit Community Cloud** (with pre-baked ONNX weights in `Dockerfile` for instant cold starts): see **[docs/deploy.md](docs/deploy.md)**.
- **Auto-scaffold `semantic_layer.yaml` from any Postgres schema in 1 command** (introspects tables, FKs, metrics, dimensions & auto-detects PII columns):
  ```bash
  python -m agent.scaffold --schema billing --sample-values --out billing.yaml
  ```
  Then set `SEMANTIC_LAYER_PATH=billing.yaml`, point `ANALYST_DATABASE_URL` at a read-only role, and restart — zero Python edits required.
