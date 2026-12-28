<p align="center">
  <img src="docs/assets/hero-banner.svg" alt="SQL Analyst Gateway — Sub-second, Read-Only NL-to-SQL Platform for PostgreSQL" width="100%" />
</p>

<p align="center">
  <a href="https://sql-analyst-gateway.streamlit.app/"><img src="docs/assets/badges/live-dashboard.svg" alt="Live Dashboard on Streamlit Cloud" /></a>
  <a href="https://maheshpatil31.github.io/sql-analyst-gateway/"><img src="docs/assets/badges/interactive-simulator.svg" alt="Interactive Simulator & ROI Calculator" /></a>
  <a href="https://maheshpatil31.github.io/sql-analyst-gateway/evolution.html"><img src="docs/assets/badges/agent-evolution.svg" alt="Agent Evolution & Future Scope" /></a>
  <a href="https://www.figma.com/board/RRsmyjosPW33Hdb41gt6W6"><img src="docs/assets/badges/figjam-board.svg" alt="FigJam Architecture Board" /></a>
  <a href="docs/architecture.md"><img src="docs/assets/badges/architecture.svg" alt="Architecture Deep Dive" /></a>
  <a href="docs/deploy.md"><img src="docs/assets/badges/deploy.svg" alt="Deployment Guide" /></a>
</p>

<p align="center">
  <img src="docs/assets/badges/python.svg" alt="Python 3.12+" />
  <img src="docs/assets/badges/fastapi.svg" alt="FastAPI" />
  <img src="docs/assets/badges/postgres.svg" alt="PostgreSQL + pgvector" />
  <img src="docs/assets/badges/mcp.svg" alt="MCP Streamable HTTP" />
  <img src="docs/assets/badges/tests.svg" alt="116/116 Tests Passing" />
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

> **Try it live:**
> - **Live Observability & Ask AI Dashboard:** **[sql-analyst-gateway.streamlit.app](https://sql-analyst-gateway.streamlit.app/)**
> - **Interactive Architecture Simulator & ROI Calculator:** **[maheshpatil31.github.io/sql-analyst-gateway](https://maheshpatil31.github.io/sql-analyst-gateway/)**
> - **Step-by-Step Agent Evolution & Future Scope:** **[maheshpatil31.github.io/sql-analyst-gateway/evolution.html](https://maheshpatil31.github.io/sql-analyst-gateway/evolution.html)**

### Live Dashboard Stack & Models Under Test

The public live deployment at **[https://sql-analyst-gateway.streamlit.app/](https://sql-analyst-gateway.streamlit.app/)** runs the full production stack end-to-end:

| Layer | Live Configuration |
| :--- | :--- |
| **Frontend Dashboard** | Streamlit Community Cloud (`dashboard/app.py`, Obsidian Telemetry UI, 15s auto-refresh) |
| **Gateway & Mounted `/mcp`** | Render Web Service (`render.yaml`, Docker `SERVICE_MODE=gateway`, `MOUNT_MCP=true`) |
| **Database & Vector Store** | Supabase PostgreSQL + `pgvector` HNSW (`shop` sample schema via read-only `analyst` role + RLS-hardened `public` telemetry tables) |
| **Tier-2 LLM & Drift Judge** | **`gemini-3.5-flash-lite`** via Google Gemini's OpenAI-compatible API (`LLM_MODEL` & `JUDGE_MODEL` on Gemini free tier with bounded `429`/`503` retries) |
| **Tier-1 Semantic Embeddings** | **`BAAI/bge-small-en-v1.5`** (`384`-dim local ONNX via `fastembed`, pre-baked in Docker — `0` external embedding API calls) |

> [!WARNING]
> **Render Cold Start Limitations — Better Suited to Run Locally**
>
> The public demo's FastAPI gateway runs on **Render's free tier**, which automatically spins down idle containers after ~15 minutes of inactivity. Waking a cold Render instance—re-initializing the container, Postgres connection pools, and local ONNX runtime—can take **~30–60+ seconds** (and the very first request after sleep may time out or feel sluggish before subsequent requests return in milliseconds).
>
> Because of these Render cold start limitations, **this project is much better suited to [run locally](#quick-start-local)** (or on an always-on host) to experience its true sub-second Tier-0/Tier-1 latency and run evals reliably.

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
| Automated Test & Lint Suite | **116 / 116 passed**, `0` ruff errors | `evals/test_*.py` |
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

## How We Built & Iterated on the Agent (Step-by-Step) & Future Scope

We evolved SQL Analyst Gateway through **5 measured iteration cycles**—observing latency, cache precision, security probes, million-row DB read plans, and cloud deployment behavior at each step before building the next upgrade:

| Phase | Observed Bottleneck / Result | Engineering Upgrade Shipped | Verified Outcome |
| :--- | :--- | :--- | :--- |
| **1 · v1.0 Core** | Slow stdio MCP cold starts (~400–800 ms), external embedding latency, naive vector opposite collisions (*US vs UK*), and 100% LLM spend | Persistent pooled `/mcp`, local ONNX `bge-small` (`fastembed`), Constraint-Aware Semantic Guard, live watermarks, declarative Tier-0 YAML router & 5% LLM re-judge | **80 tests** · **57.7%** Tier-0 (`0.28 ms`, `$0`) · **6.69 ms** local embed · **0%** opposite FP |
| **2 · Visual Docs** | Stakeholders couldn't easily trace the 3-tier cascade or model savings from code alone | Interactive simulator & ROI calculator (`docs/index.html`), 4 vector SVGs, FigJam board & `docs/architecture.md` | Zero-setup live demo & ROI explorer on GitHub Pages |
| **3 · v1.1 Enterprise** | Manual YAML setup, `SELECT *` PII leaks, single-turn UX, and slow cache correction on bad answers | 1-cmd Postgres→YAML scaffolder (`agent/scaffold.py`), column-level PII AST blocker & masker, 5-turn memory, auto-charts/CSV & 👎 evict / 👍 pin flywheel | **105 tests (+25)** · **23/23** SQLi & PII probes blocked/masked |
| **4 · 1M-Row Scale** | Full `COUNT(*)` watermarks, unindexed `Seq Scan`s, 100-table prompt bloat, O(N) `/stats` & flaky CI VM TTL clocks | O(1) `pg_stat_user_tables` watermarks, `pg_stats` sampling, composite/covering/BRIN indexes, `CONCURRENTLY` MV rollups, recursive `EXPLAIN` self-correction hints, top-K schema pruning & deterministic `BoundedTTLCache` | **116 tests (+11)** · O(1) metadata & `/stats` · isolated 1M-row bench (`evals/bench_scale.py`) |
| **5 · Cloud & UI** | Render free-plan & Streamlit Cloud `st.secrets`/package friction, plus utilitarian default dashboard styling | Render & Streamlit Cloud deploy hardening + **Obsidian Telemetry** dark dashboard overhaul (zero logic changes) verified in live browser QA | Live Render + Streamlit Cloud auto-deploys · **116/116 tests** · `0` ruff |

> **Full Engineering Log & Feature Map:** Read **[docs/evolution.md](docs/evolution.md)** (Markdown) or explore the **[Interactive Evolution & Roadmap Page](https://maheshpatil31.github.io/sql-analyst-gateway/evolution.html)** on GitHub Pages.

### What's Not Built Yet (Future Scope)

- **Streaming `/ask` Progress & Tokens (SSE):** Stream live tier/SQL/`EXPLAIN` progress and answer tokens instead of waiting for full turn completion.
- **Dynamic Few-Shot RAG from Verified Feedback:** Retrieve top-K thumbs-up `(question, SQL)` pairs into Tier-2 prompts for brand-new queries (beyond exact/paraphrase pinning).
- **End-User SSO & Postgres RLS Pass-Through:** Replace shared bearer token + single `analyst` role with OIDC/JWT user identity and per-request `SET LOCAL app.user_id` RLS enforcement.
- **Ambiguity Detection & Clarifications:** Prompt users with quick 1-click clarifications when questions are underspecified (e.g., timeframe or metric definition).
- **Multi-Warehouse Connectors & Schema-Drift Sync:** Pluggable `sqlglot` dialect adapters (Snowflake, BigQuery, DuckDB, ClickHouse, MySQL) and automated schema-drift PR alerts.
- **Observability, FinOps & Deeper Analytics:** OpenTelemetry (`OTLP`) traces, Prometheus `/metrics`, per-tenant USD spend budgets, multi-step root-cause/Python sandbox analysis, richer multi-series charts, Slack/Teams bots, and complexity-aware Tier-2 model routing.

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
| `evals/` | 32-question gold eval suite (`gold.json`, `run_eval.py`) + 116 automated pytest guardrail, PII, scaffolder, flywheel, scale & ops tests + 1M-row benchmarker |
| `docs/` | Interactive simulator (`index.html`), evolution & future scope (`evolution.md`, `evolution.html`), architecture (`architecture.md`), deploy guide (`deploy.md`), SVGs (`assets/`) |

---

## Quick Start (Local)

> [!TIP]
> **Recommended way to run this project:** Running locally avoids Render's free-tier spin-down cold starts and delivers the gateway's true sub-second Tier-0 (~25 ms e2e) and Tier-1 (~7 ms local ONNX embed) performance.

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

- **One-click HTTPS deployment** for **Render**, **Railway**, **Google Cloud Run**, and **Streamlit Community Cloud** (pre-baked ONNX weights in `Dockerfile` reduce startup overhead, though **Render's free tier still incurs ~30–60s cold starts after idle spin-down**—prefer running locally or using an always-on instance for sub-second latency): see **[docs/deploy.md](docs/deploy.md)**.
- **Auto-scaffold `semantic_layer.yaml` from any Postgres schema in 1 command** (introspects tables, FKs, metrics, dimensions & auto-detects PII columns):
  ```bash
  python -m agent.scaffold --schema billing --sample-values --out billing.yaml
  ```
  Then set `SEMANTIC_LAYER_PATH=billing.yaml`, point `ANALYST_DATABASE_URL` at a read-only role, and restart — zero Python edits required.
