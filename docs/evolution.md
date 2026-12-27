# Agent Evolution, Complete Feature Map & Future Scope

This page documents **how SQL Analyst Gateway evolved step by step**—what bottleneck, failure mode, or benchmark result we observed at each stage, what we changed in response, and the measured impact—followed by a complete inventory of current capabilities and an honest **Future Scope** roadmap of what is not built yet.

- **Live Dashboard (Streamlit Cloud):** [sql-analyst-gateway.streamlit.app](https://sql-analyst-gateway.streamlit.app/) *(backed by Render Gateway + Supabase Postgres/pgvector + `gemini-3.5-flash-lite` + local ONNX `BAAI/bge-small-en-v1.5`)*
- **Interactive Web Version (GitHub Pages):** [maheshpatil31.github.io/sql-analyst-gateway/evolution.html](https://maheshpatil31.github.io/sql-analyst-gateway/evolution.html)
- **Interactive 3-Tier Simulator & ROI Explorer:** [maheshpatil31.github.io/sql-analyst-gateway](https://maheshpatil31.github.io/sql-analyst-gateway/)
- **Architecture Deep-Dive:** [docs/architecture.md](architecture.md) · **Deployment Guide:** [docs/deploy.md](deploy.md)

---

## Evolution at a Glance (Measure -> Upgrade -> Verify)

```mermaid
flowchart LR
    P1["Phase 1 · v1.0 Core<br/>3-Tier Cascade + Local ONNX<br/>80 tests · 57.7% Tier-0"] --> P2["Phase 2 · Visual Docs<br/>Interactive Simulator & ROI<br/>FigJam + 4 SVG diagrams"]
    P2 --> P3["Phase 3 · v1.1 Enterprise UX<br/>Scaffolder, PII Firewall,<br/>Multi-Turn & Self-Healing<br/>105 tests (+25)"]
    P3 --> P4["Phase 4 · Million-Row Scale<br/>O(1) Watermarks, MV Rollups,<br/>Plan-Tree EXPLAIN & Pruning<br/>116 tests (+11)"]
    P4 --> P5["Phase 5 · Cloud & UI Polish<br/>Render + Streamlit Cloud<br/>Obsidian Telemetry Dashboard<br/>116/116 tests · 0 ruff"]
```

### Measured Progression Across Releases

| Milestone | Commit(s) | Automated Tests | Key Bottleneck / Observation Solved | Verified Result |
| :--- | :--- | :---: | :--- | :--- |
| **Phase 1: v1.0 Core Platform** | `60b2e2f` | **80** | Naive LLM-to-SQL was slow (3–5s), expensive (100% LLM calls), unsafe against SQLi, and vector caches collided on opposite filters (*US vs UK*) | **57.7%** Tier-0 at **0.28 ms** (`$0`), **6.69 ms** local ONNX embed, **0% opposite FP**, **26** SQL guardrail tests |
| **Phase 2: Visual Explorer & ROI** | `63fbae0` | **80** | Reviewers couldn't easily trace the 3-tier cascade or estimate business ROI from code alone | Interactive simulator + ROI calculator (`docs/index.html`), 4 vector SVGs, FigJam architecture board |
| **Phase 3: v1.1 Enterprise & Flywheel** | `41fa5c0` | **105** *(+25)* | Manual YAML authoring, `SELECT *` PII exposure, single-turn-only UX, and no user-driven cache eviction | 1-cmd Postgres->YAML scaffolder, **23/23** SQL + PII probes blocked & masked, 5-turn memory, auto-charts, 👎 evict / 👍 pin |
| **Phase 4: Million-Row DB Scale** | `adc0893`, `0a6a9f1`, `7e81a7c` | **116** *(+11)* | Full `COUNT(*)` watermarks, unindexed `Seq Scan`s, wide 100-table prompts, O(N) `/stats`, and flaky CI VM monotonic clocks | O(1) `pg_stat_user_tables` watermarks, `CONCURRENTLY` MV rollups, recursive `EXPLAIN` hints, top-K schema pruning, deterministic TTL cache |
| **Phase 5: Cloud Deploy & UI Overhaul** | `05852de`, `eb0797d`, `885203a` | **116** | Card-free Render deploy, Streamlit Cloud `st.secrets` & package resolution, and generic default dashboard styling | Live Render + Streamlit Cloud deploys, Obsidian Telemetry dark dashboard verified across all 4 tabs in browser QA |

---

## Step-by-Step Build & Iteration Log

Every major addition came directly from inspecting test results, latency profiles, cache behavior, or deployment runs.

### Phase 1 — Core 3-Tier Agent, SQL Firewall & Zero-Drift Semantic Cache (`60b2e2f`)

1. **Started with the safety boundary first (Read-Only MCP Firewall)**
   - *Observation:* Letting an LLM execute raw SQL against Postgres exposes `DROP`/`DELETE`, CTE write-sneaks (`WITH d AS (DELETE ...)`), multi-statement injection, cross-schema reads (`public.calls`, `auth.users`), and runaway cartesian joins.
   - *Upgrade:* Built `mcp_server/server.py` with `sqlglot` Postgres AST validation (single `SELECT`/`WITH`/`UNION` only), strict schema allowlisting, `EXPLAIN (FORMAT JSON)` cost caps, automatic `LIMIT 200` wrapping, a dedicated read-only `analyst` DB role, and Supavisor-safe `conn.read_only = True` + cursor `SET statement_timeout`.
   - *Result:* **26 / 26** guardrail tests passing (`evals/test_guardrails.py`).

2. **Eliminated subprocess & external embedding overhead**
   - *Observation:* Stdio-only MCP spawned a fresh Python subprocess and cold Postgres connection per question (~400–800 ms overhead), and calling external embedding endpoints added network latency, API key management, and rate-limit friction.
   - *Upgrade:* Mounted persistent Streamable HTTP `/mcp` directly inside FastAPI with `psycopg_pool.ConnectionPool` + an 8s resource TTL cache, and switched semantic embeddings to local ONNX `BAAI/bge-small-en-v1.5` (`fastembed`, 384-dim) pre-baked into `Dockerfile`.
   - *Result:* **6.69 ms p50 / 7.39 ms p95** local embedding latency with **0 external embedding API calls** (`evals/test_semantic_precision.py`).

3. **Caught and fixed semantic cache false positives & stale data**
   - *Observation:* Pure cosine similarity on vector embeddings scored near-miss opposites (*"completed orders"* vs *"cancelled orders"*, *"US"* vs *"UK"*, *"top 5"* vs *"bottom 5"*) above threshold—returning silently wrong answers. Static answer caches also went stale whenever new rows arrived.
   - *Upgrade:* Added the **Constraint-Aware Semantic Guard** in `gateway/cache.py` (extracts and compares entities, filters, sort direction, numeric thresholds, and dates before accepting a vector hit), scoped cache keys to `(tenant_id, model, schema_hash, watermark)`, replayed cached SQL live against Postgres for fresh numbers, and added **5% background LLM re-judging** (`gateway/judge.py`) + Slack/Discord/JSON drift webhooks (`gateway/alerts.py`).
   - *Result:* **100% (5/5) paraphrase recall** with **0% (0/10) near-miss opposite false positives**, plus automated drift detection.

4. **Replaced repeated LLM calls with a declarative Tier-0 router**
   - *Observation:* Running `evals/gold.json` (32 questions: 26 analytical + 6 adversarial) showed more than half of recurring business questions follow predictable analytical intents (top-N rankings, counts, grouped revenue, category listings) that don't require LLM reasoning at all—and hardcoding schema details in Python broke portability.
   - *Upgrade:* Externalized schema metadata, joins, dimensions, metrics, rankings, guardrails, and `llm_notes` into `semantic_layer.yaml`, and built `agent/router.py` (Tier 0) + schema-pre-injected `agent/agent.py` (Tier 2).
   - *Result:* **15 / 26 (57.7%)** of analytical gold queries resolved in **0.28 ms p50** at **$0 LLM cost**, declining 100% of unsafe/out-of-schema probes (`34` router tests passing, including portability against a second mock YAML schema).

---

### Phase 2 — Interactive Architecture Explorer & Business ROI Simulator (`63fbae0`)

- *Observation:* Technical code and terminal evals alone didn't communicate *why* a 3-tier cascade matters to founders, engineering managers, or hiring reviewers.
- *Upgrade:* Built a static GitHub Pages explorer (`docs/index.html`), 4 custom vector architecture & benchmark SVGs (`docs/assets/*.svg`), an editable FigJam whiteboard, and `docs/architecture.md`.
- *Result:* Anyone can trace live queries through Tier 0 / Tier 1 / Tier 2, inspect the 6-layer security pipeline, and model monthly LLM savings in the browser with zero setup.

---

### Phase 3 — Enterprise Onboarding, Column PII Firewall, Multi-Turn UX & Feedback Flywheel (`41fa5c0`)

Looking at what stood between v1.0 and real day-to-day company usage surfaced four clear gaps:

1. **Zero-boilerplate onboarding (`agent/scaffold.py`)**
   - *Observation:* Hand-writing `semantic_layer.yaml` for a new company database was tedious and error-prone.
   - *Upgrade:* Built `python -m agent.scaffold --schema <name> --sample-values --out <file>.yaml` to introspect tables, PKs/FKs, date markers, metrics, dimensions, and PII column heuristics, validating the output through `parse_semantic_layer()`.
   - *Result:* New Postgres schemas onboard in seconds (`4` scaffolder tests).

2. **Column-level PII firewall & redaction (`mcp_server/server.py`)**
   - *Observation:* Table/schema allowlists still permitted `SELECT email FROM shop.customers` or `SELECT *` leaks on tables containing sensitive columns.
   - *Upgrade:* Added `pii.blocked_columns` (AST-blocked, including `SELECT *` on tables with blocked columns) and `pii.masked_columns` (post-execution redaction via `email`, `last4`, or `hash` strategies).
   - *Result:* **16** new PII firewall tests (**23/23** combined security & PII probes blocked/masked).

3. **Multi-turn conversations & instant visual answers (`agent/agent.py`, `agent/charts.py`, `dashboard/app.py`)**
   - *Observation:* Real analysts immediately ask follow-ups (*"Now filter to US only"*) and want charts + CSV exports instead of raw text walls.
   - *Upgrade:* Added per-tenant 5-turn sliding-window `SessionHistoryStore` (`POST /ask` with `session_id` + `DELETE /sessions/{id}`), follow-up detection (`is_followup_question`), structured `data` payloads (`columns`, `rows`, `chart_spec`, `pii_masked_columns`), zero-dependency auto-chart inference (`kpi`, `line`, `bar`), and CSV export.

4. **Self-healing feedback flywheel (`POST /feedback`)**
   - *Observation:* When a user spots an imprecise cached answer, waiting for a 5% random judge sample or TTL expiry is too slow.
   - *Upgrade:* Wired thumbs-down (`rating: "down"`) to immediately evict matching tenant cache entries (and fire an optional webhook), and thumbs-up (`rating: "up"`) to pin verified SQL in `question_cache` with a 24h+ TTL and exportable `evals/gold.json` snippets.
   - *Result:* Test suite expanded from **80 -> 105 tests**, all passing.

---

### Phase 4 — Scaling Database Reads for Million-Row Production Schemas (`adc0893`, `0a6a9f1`, `7e81a7c`)

Auditing how the agent behaves on a **1M–100M+ row** database with **50–300 tables** revealed five database-layer bottlenecks that LLM caching alone wouldn't fix:

1. **O(1) Watermarks & Zero-Scan Introspection**
   - Replaced full-table `SELECT COUNT(*)` watermarks with `pg_stat_user_tables` counters (`n_live_tup`, `n_tup_ins`, `n_tup_upd`, `n_tup_del`) + indexed `MAX(...)` markers (`watermark.mode: fast`).
   - Switched `agent/scaffold.py --sample-values` to read `pg_stats.most_common_vals` in O(1) (with `TABLESAMPLE SYSTEM (1)` fallback and partition leaf exclusion).
   - Pushed `/stats` aggregations (`COUNT(*) FILTER`, `SUM`, `percentile_cont(0.50 / 0.95)`) into Postgres for O(1) gateway memory.

2. **Physical Indexes & Declarative Materialized View Rollups**
   - Added FK, composite equality-before-range, covering `INCLUDE`, BRIN, and `public.judgments(call_id)` covering indexes (`db/init.sql`).
   - Added `CONCURRENTLY`-refreshable rollups (`mv_daily_sales_summary`, `mv_customer_revenue`, `mv_product_sales`) managed by `db/refresh_rollups.py` and routed transparently by Tier-0 with automatic fallback to indexed base tables (`bypass_rollups` supported).

3. **Recursive Plan-Tree `EXPLAIN` Guardrails & Self-Correction**
   - Upgraded `EXPLAIN` inspection to walk the entire Postgres plan tree, blocking large unindexed `Seq Scan`s (`MAX_SEQ_SCAN_ROWS`) and missing `required_filter_columns` on guarded fact tables—returning actionable hints (indexed columns, partition keys, rollups) so Tier-2 fixes its own SQL in 1 retry.

4. **Wide-Schema Top-K Pruning & Hardened Runtime Limits**
   - Built single-roundtrip `schema://main` annotating `~approx_rows`, partition keys, and indexed columns, paired with `prune_schema_for_question()` (`MAX_PROMPT_TABLES=20` + 1-hop FK neighbors).
   - Replaced unbounded query dict caching with thread-safe `BoundedTTLCache` (`QUERY_CACHE_MAX_ENTRIES=512`), added Supavisor-safe `work_mem` / `idle_in_transaction_session_timeout`, read-replica lag reporting in `/healthz`, and an isolated 1M-row benchmarker (`evals/bench_scale.py`).

5. **CI Determinism Fix (`7e81a7c`)**
   - *Observation:* Freshly booted GitHub Actions VMs had low `time.monotonic()` uptime values, causing a TTL boundary edge case in `BoundedTTLCache` tests.
   - *Fix:* Injected a deterministic clock seam into `BoundedTTLCache` and verified all **116 / 116** tests pass reliably across local and CI environments.

---

### Phase 5 — Production Cloud Deploys & Dashboard UI Overhaul (`05852de`, `eb0797d`, `885203a`)

- *Observation:* Deploying live surfaced platform-specific friction—Render Blueprint needed `plan: free` for card-free provisioning, Streamlit Community Cloud needed root `requirements.txt` + `st.secrets` fallback + repo-root path setup, and the default Streamlit UI looked plain compared to the landing page.
- *Upgrade:* Shipped cloud deploy fixes (`render.yaml`, `requirements.txt`, `pyproject.toml`, `dashboard/app.py`), then overhauled the dashboard into the **Obsidian Telemetry** dark glass design (hero header, live status ribbon, uniform-height bento KPI cards with SVG icons and tabular monospace metrics, Control Center sidebar, framed Query Composer, unified dark Plotly charts, and PASS/FAIL accuracy gate banner) with **zero logic changes**.
- *Verification:* Audited all 4 tabs in a live desktop browser (`1440x900`), caught and fixed 4 layout details (KPI height uniformity, `Bypass cache` toggle width, chart legend/title overlap, and outside bar-label clipping), and verified **116 / 116 pytest** + **0 ruff** warnings.

---

## Complete Feature Inventory (What Is Built Today)

| Area | Implemented Capabilities | Primary Modules |
| :--- | :--- | :--- |
| **3-Tier Query Pipeline** | Tier-0 YAML deterministic router (`0.28 ms`, `$0`), Tier-1 local ONNX semantic cache (`6.7 ms`, `$0` + live SQL replay), Tier-2 schema-aware LLM agent with Gemini `thought_signature` preservation & bounded `429`/`503` retries | `agent/router.py`, `gateway/cache.py`, `agent/agent.py` |
| **Zero-Drift Caching** | Exact prompt hash cache, pgvector HNSW (384d & 1536d) semantic cache, Constraint-Aware Semantic Guard (`0%` opposite FP), live DB watermarks, background TTL pruner, 5% async LLM re-judge, Slack/Discord/JSON drift webhooks | `gateway/cache.py`, `gateway/judge.py`, `gateway/alerts.py` |
| **6-Layer Security & PII** | `sqlglot` AST allowlist, schema lock, column-level `blocked_columns` (incl. `SELECT *`), post-execution `masked_columns` (`email`/`last4`/`hash`), recursive `EXPLAIN` cost & seq-scan caps, `LIMIT 200`, read-only DB role, RLS-locked telemetry tables, constant-time Bearer auth & per-tenant RPM limits | `mcp_server/server.py`, `gateway/main.py`, `db/init.sql` |
| **Database Scale Engine** | O(1) `pg_stat_user_tables` watermarks, O(1) `pg_stats` scaffolder sampling, composite/covering/BRIN/FK indexes, `CONCURRENTLY` MV rollups + fallback, `required_filter_columns` guard, wide-schema top-K pruning, SQL-pushed `/stats`, `BoundedTTLCache`, read-replica lag in `/healthz`, 1M-row benchmarker | `db/init.sql`, `db/refresh_rollups.py`, `mcp_server/server.py`, `evals/bench_scale.py` |
| **Onboarding & Multi-Turn UX** | 1-command Postgres->YAML scaffolder, per-tenant 5-turn conversation memory, follow-up detection, auto-chart inference (`kpi`/`line`/`bar`), CSV export, thumbs-up pin / thumbs-down auto-evict flywheel, Obsidian Telemetry Streamlit dashboard | `agent/scaffold.py`, `agent/charts.py`, `dashboard/app.py` |
| **Testing, Eval & Deploy** | 116 pytest tests across 9 suites, 32-question `gold.json` accuracy harness (Cache OFF vs ON `<= 2.0` pt gate), GitHub Actions CI & eval workflows, multi-mode `Dockerfile` with pre-baked ONNX weights, Render / Railway / Cloud Run / Streamlit Cloud configs | `evals/`, `.github/workflows/`, `Dockerfile`, `render.yaml` |

---

## Future Scope — What We Can Improve Next (Not Built Yet)

Being transparent about what is **not** in the codebase yet helps prioritize the highest-leverage next iterations:

### 1. High-Impact Next Upgrades (P0)
- **Streaming `/ask` Progress & Tokens (SSE):** Today `POST /ask` blocks until all tool steps finish. Streaming server-sent events (`tier_checked` -> `sql_generated` -> `explain_ok` -> `rows_ready` -> `answer_delta`) will make Tier-2 misses feel instantaneous and show users live execution stages.
- **Dynamic Few-Shot RAG from Verified Feedback:** Today thumbs-up (`rating: "up"`) pins exact/paraphrase matches to `question_cache` and exports snippets for `evals/gold.json`, but doesn't yet retrieve the top-3 semantically similar verified `(question, sql)` pairs as dynamic few-shot examples when Tier-2 tackles *novel* queries.
- **Ambiguity Detection & Clarifying Questions:** When a user asks an underspecified question (*"Show revenue growth"* without timeframe or gross vs net), the agent currently makes a best guess instead of asking a quick 1-click clarifying question.
- **End-User Identity & Postgres RLS Pass-Through:** Today authentication uses a shared `GATEWAY_API_KEY` + `X-Tenant-Id` header and one read-only `analyst` DB role. Production multi-user SaaS needs OIDC/JWT user identity verification and per-request `SET LOCAL app.user_id` / `SET LOCAL app.tenant_id` so Postgres RLS enforces row-level data isolation per user.

### 2. Enterprise Scale & Data Ecosystem (P1)
- **Multi-Warehouse & Dialect Adapters:** Currently Postgres/Supabase-only. Because `sqlglot` already supports dialect AST parsing, abstracting the MCP connector enables Snowflake, BigQuery, DuckDB, ClickHouse, MySQL, and SQL Server under the exact same 3-tier gateway.
- **Automated Schema-Drift Detection:** Detect when upstream production tables add, rename, or drop columns and automatically flag stale `semantic_layer.yaml` entries (or open a refresh PR via `agent.scaffold`).
- **Per-Tenant Token/USD Budgets & Circuit Breakers:** Enforce soft/hard daily or monthly LLM spend caps per `tenant_id` alongside the existing RPM rate limiter.
- **OpenTelemetry & Prometheus Observability:** Emit `OTLP` distributed traces across `Gateway -> Tier-0 -> ONNX -> pgvector -> MCP -> Postgres` plus a `/metrics` scrape endpoint for Grafana/Datadog.

### 3. Deeper Analytics & Product UX (P2)
- **Multi-Step Analytical & Root-Cause Reasoning:** Add an optional sandboxed Python/DuckDB analysis step for multi-query workflows (*"Why did revenue drop in March?"*, anomaly detection, cohort retention matrices, and forecasting).
- **Richer Auto-Visualizations & Natural-Language Charting:** Expand `agent/charts.py` beyond single KPI / 1-series bar / 1-series line to support multi-series comparisons, stacked bars, scatter plots, heatmaps, and user chart overrides (*"Show this as a stacked bar chart by region"*).
- **Scheduled Insights & ChatOps Connectors:** Deliver scheduled KPI digests and threshold alerts directly into Slack, Microsoft Teams, or email, plus interactive Slack slash-command `/ask` support.
- **Model Tiering & Larger Gold Eval Suites:** Route easy Tier-2 misses to fast/cheap models and escalate only complex multi-CTE queries to stronger reasoning models, backed by a 100+ question multi-turn & cross-schema evaluation benchmark.
