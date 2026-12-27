"""Standalone million-row PostgreSQL read-efficiency benchmark CLI.

Creates an isolated benchmark schema (never touches `shop` or `public`), seeds `--rows`
synthetic orders (~2x order_items), and compares latency + planner cost across:
  1. Watermarks: full COUNT(*) vs O(1) pg_stat_user_tables + indexed MAX(id)
  2. Schema sampling: SELECT DISTINCT vs O(1) pg_stats.most_common_vals
  3. Analytical queries: unindexed raw tables vs composite/covering/BRIN indexes vs MV rollups
  4. Partition pruning: unpartitioned vs monthly RANGE-partitioned single-month scan
  5. MCP EXPLAIN plan-tree guard blocking a runaway unindexed Seq Scan before execution

Usage:
    python -m evals.bench_scale --rows 250000 --cleanup
    python -m evals.bench_scale --rows 1000000 --include-partitioned --cleanup
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from dataclasses import dataclass

import psycopg
from dotenv import load_dotenv

from mcp_server.server import analyze_explain_plan, extract_plan_cost

load_dotenv()

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class BenchMeasurement:
    category: str
    label: str
    baseline_ms: float
    optimized_ms: float
    baseline_cost: float | None = None
    optimized_cost: float | None = None

    @property
    def speedup(self) -> float:
        if self.optimized_ms <= 0:
            return 0.0
        return self.baseline_ms / self.optimized_ms


def validate_bench_schema(schema: str) -> str:
    cleaned = (schema or "").strip()
    if not cleaned or not _IDENT_RE.match(cleaned):
        raise ValueError(f"Invalid benchmark schema name: {schema!r}")
    if cleaned.lower() in ("public", "shop", "pg_catalog", "information_schema", "extensions"):
        raise ValueError(
            f"Refusing to run destructive benchmark in protected schema '{cleaned}'. "
            "Use an isolated schema like 'bench_scale'."
        )
    return cleaned


def _time_query(cur: psycopg.Cursor, sql: str, runs: int = 3) -> tuple[float, float | None]:
    """Return (median_ms, explain_total_cost) for a read query."""
    cur.execute(f"EXPLAIN (FORMAT JSON) {sql}")
    cost = extract_plan_cost(cur.fetchall())
    times: list[float] = []
    for _ in range(max(1, runs)):
        t0 = time.perf_counter()
        cur.execute(sql)
        cur.fetchall()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2], cost


def format_benchmark_report(rows: int, measurements: list[BenchMeasurement]) -> str:
    """Format benchmark results into a readable Markdown summary table."""
    lines = [
        f"### Million-Row Database Read Efficiency Benchmark ({rows:,} orders / ~{rows * 2:,} order_items)",
        "",
        "| Category | Workload | Baseline (ms) | Optimized (ms) | Speedup | Plan Cost (Before -> After) |",
        "| :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for m in measurements:
        cost_str = (
            f"{m.baseline_cost:,.0f} -> {m.optimized_cost:,.0f}"
            if m.baseline_cost is not None and m.optimized_cost is not None
            else "n/a"
        )
        lines.append(
            f"| {m.category} | {m.label} | {m.baseline_ms:.2f} | {m.optimized_ms:.2f} "
            f"| **{m.speedup:.1f}x** | {cost_str} |"
        )
    return "\n".join(lines)


def run_benchmark(
    dsn: str,
    *,
    rows: int = 250_000,
    schema: str = "bench_scale",
    include_partitioned: bool = True,
    cleanup: bool = True,
    runs: int = 3,
) -> list[BenchMeasurement]:
    """Seed an isolated schema, benchmark before/after database reads, and optionally clean up."""
    s = validate_bench_schema(schema)
    n_orders = max(1_000, int(rows))
    n_customers = max(500, min(50_000, n_orders // 10))
    n_products = 200
    measurements: list[BenchMeasurement] = []

    with psycopg.connect(dsn, autocommit=True) as conn, conn.cursor() as cur:
        cur.execute("SET statement_timeout = 0")
        try:
            print(f"[bench] Creating isolated schema '{s}' with {n_orders:,} orders...", file=sys.stderr)
            cur.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
            cur.execute(f"CREATE SCHEMA {s}")

            cur.execute(
                f"""
                CREATE TABLE {s}.customers (
                    id int PRIMARY KEY,
                    name text NOT NULL,
                    country text NOT NULL,
                    created_at date NOT NULL
                );
                CREATE TABLE {s}.products (
                    id int PRIMARY KEY,
                    name text NOT NULL,
                    category text NOT NULL,
                    price numeric(10, 2) NOT NULL
                );
                CREATE TABLE {s}.orders (
                    id int PRIMARY KEY,
                    customer_id int NOT NULL,
                    order_date date NOT NULL,
                    status text NOT NULL
                );
                CREATE TABLE {s}.order_items (
                    order_id int NOT NULL,
                    product_id int NOT NULL,
                    quantity int NOT NULL,
                    unit_price numeric(10, 2) NOT NULL,
                    PRIMARY KEY (order_id, product_id)
                );
                """
            )

            t_seed = time.perf_counter()
            cur.execute(
                f"""INSERT INTO {s}.customers (id, name, country, created_at)
                    SELECT i, 'Customer ' || i,
                           (ARRAY['US','UK','DE','IN','JP'])[i % 5 + 1],
                           DATE '2024-01-01' + (i % 365)
                    FROM generate_series(1, %s) AS i""",
                (n_customers,),
            )
            cur.execute(
                f"""INSERT INTO {s}.products (id, name, category, price)
                    SELECT i, 'Product ' || i,
                           (ARRAY['books','toys','tech','home'])[i % 4 + 1],
                           round((5 + (i % 50) * 3.5)::numeric, 2)
                    FROM generate_series(1, %s) AS i""",
                (n_products,),
            )
            cur.execute(
                f"""INSERT INTO {s}.orders (id, customer_id, order_date, status)
                    SELECT i,
                           ((i * 7) % %s) + 1,
                           DATE '2025-01-01' + (i % 365),
                           CASE WHEN i % 10 = 0 THEN 'cancelled' ELSE 'completed' END
                    FROM generate_series(1, %s) AS i""",
                (n_customers, n_orders),
            )
            cur.execute(
                f"""INSERT INTO {s}.order_items (order_id, product_id, quantity, unit_price)
                    SELECT o, ((o + k * 13) % %s) + 1, 1 + (o + k) % 4,
                           round((10 + ((o + k) % 50) * 2.5)::numeric, 2)
                    FROM generate_series(1, %s) AS o,
                         LATERAL generate_series(1, 2) AS k""",
                (n_products, n_orders),
            )
            cur.execute(
                f"ANALYZE {s}.customers; ANALYZE {s}.products; "
                f"ANALYZE {s}.orders; ANALYZE {s}.order_items;"
            )
            print(
                f"[bench] Seeded {n_orders:,} orders + {n_orders * 2:,} order_items "
                f"in {time.perf_counter() - t_seed:.1f}s.",
                file=sys.stderr,
            )

            # 1. Watermark: exact COUNT(*) vs O(1) pg_stat_user_tables + indexed MAX(id)
            exact_wm_sql = (
                f"SELECT (SELECT COUNT(*) FROM {s}.customers), "
                f"(SELECT COUNT(*) FROM {s}.products), "
                f"(SELECT COUNT(*) FROM {s}.orders), "
                f"(SELECT COUNT(*) FROM {s}.order_items), "
                f"(SELECT COALESCE(MAX(id), 0) FROM {s}.orders)"
            )
            fast_wm_sql = (
                "SELECT "
                f"(SELECT COALESCE((SELECT n_live_tup::text || ':' || n_tup_ins::text "
                f"FROM pg_stat_user_tables WHERE relid = to_regclass('{s}.customers')), '0')), "
                f"(SELECT COALESCE((SELECT n_live_tup::text || ':' || n_tup_ins::text "
                f"FROM pg_stat_user_tables WHERE relid = to_regclass('{s}.products')), '0')), "
                f"(SELECT COALESCE((SELECT n_live_tup::text || ':' || n_tup_ins::text "
                f"FROM pg_stat_user_tables WHERE relid = to_regclass('{s}.orders')), '0')), "
                f"(SELECT COALESCE((SELECT n_live_tup::text || ':' || n_tup_ins::text "
                f"FROM pg_stat_user_tables WHERE relid = to_regclass('{s}.order_items')), '0')), "
                f"(SELECT COALESCE(MAX(id), 0) FROM {s}.orders)"
            )
            wm_base_ms, wm_base_cost = _time_query(cur, exact_wm_sql, runs=runs)
            wm_fast_ms, wm_fast_cost = _time_query(cur, fast_wm_sql, runs=runs)
            measurements.append(
                BenchMeasurement(
                    "Metadata",
                    "Watermark: COUNT(*) vs O(1) pg_stat_user_tables",
                    wm_base_ms,
                    wm_fast_ms,
                    wm_base_cost,
                    wm_fast_cost,
                )
            )

            # 2. Schema sampling: SELECT DISTINCT vs O(1) pg_stats
            distinct_sql = f"SELECT DISTINCT status FROM {s}.orders WHERE status IS NOT NULL ORDER BY 1 LIMIT 21"
            pg_stats_sql = (
                f"SELECT most_common_vals::text[] FROM pg_stats "
                f"WHERE schemaname = '{s}' AND tablename = 'orders' AND attname = 'status'"
            )
            samp_base_ms, samp_base_cost = _time_query(cur, distinct_sql, runs=runs)
            samp_fast_ms, samp_fast_cost = _time_query(cur, pg_stats_sql, runs=runs)
            measurements.append(
                BenchMeasurement(
                    "Scaffolder",
                    "Sampling: SELECT DISTINCT vs O(1) pg_stats",
                    samp_base_ms,
                    samp_fast_ms,
                    samp_base_cost,
                    samp_fast_cost,
                )
            )

            # 3. Baseline unindexed analytical queries
            q_rev_cat = (
                f"SELECT p.category, SUM(oi.quantity * oi.unit_price) AS revenue "
                f"FROM {s}.products p "
                f"JOIN {s}.order_items oi ON oi.product_id = p.id "
                f"JOIN {s}.orders o ON o.id = oi.order_id "
                f"WHERE o.status = 'completed' GROUP BY p.category ORDER BY revenue DESC"
            )
            q_top_cust = (
                f"SELECT c.id, c.name, SUM(oi.quantity * oi.unit_price) AS revenue "
                f"FROM {s}.customers c "
                f"JOIN {s}.orders o ON o.customer_id = c.id "
                f"JOIN {s}.order_items oi ON oi.order_id = o.id "
                f"WHERE o.status = 'completed' GROUP BY c.id, c.name "
                f"ORDER BY revenue DESC, c.id ASC LIMIT 5"
            )
            q_month_orders = (
                f"SELECT COUNT(*) FROM {s}.orders "
                f"WHERE status = 'completed' AND order_date >= DATE '2025-06-01' "
                f"AND order_date < DATE '2025-07-01'"
            )

            # Verify MCP EXPLAIN plan-tree guard catches an unindexed Seq Scan before execution
            cur.execute(f"EXPLAIN (FORMAT JSON) SELECT * FROM ({q_month_orders}) AS _q LIMIT 200")
            guard_msg = analyze_explain_plan(
                cur.fetchall(), max_cost=10_000, max_seq_scan_rows=min(50_000, n_orders // 2)
            )
            print(
                f"[bench] EXPLAIN guard check (unindexed): {'BLOCKED -> ' + guard_msg if guard_msg else 'ALLOWED'}",
                file=sys.stderr,
            )

            rev_base_ms, rev_base_cost = _time_query(cur, q_rev_cat, runs=runs)
            top_base_ms, top_base_cost = _time_query(cur, q_top_cust, runs=runs)
            month_base_ms, month_base_cost = _time_query(cur, q_month_orders, runs=runs)

            # Apply production indexes + Materialized Views
            print("[bench] Building composite/covering/BRIN indexes and MV rollups...", file=sys.stderr)
            cur.execute(
                f"""
                CREATE INDEX idx_b_customers_country ON {s}.customers (country) INCLUDE (name);
                CREATE INDEX idx_b_products_cat_price ON {s}.products (category, price DESC) INCLUDE (name);
                CREATE INDEX idx_b_orders_cust_status ON {s}.orders (customer_id, status) INCLUDE (order_date);
                CREATE INDEX idx_b_orders_status_date ON {s}.orders (status, order_date) INCLUDE (customer_id);
                CREATE INDEX idx_b_orders_date_brin ON {s}.orders USING brin (order_date);
                CREATE INDEX idx_b_oi_order_cov ON {s}.order_items (order_id) INCLUDE (product_id, quantity, unit_price);
                CREATE INDEX idx_b_oi_prod_cov ON {s}.order_items (product_id) INCLUDE (order_id, quantity, unit_price);

                CREATE MATERIALIZED VIEW {s}.mv_daily_sales_summary AS
                SELECT o.order_date, o.status, c.country, p.category,
                       COUNT(DISTINCT o.id) AS order_count,
                       SUM(oi.quantity) AS total_quantity,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM {s}.orders o
                JOIN {s}.customers c ON c.id = o.customer_id
                JOIN {s}.order_items oi ON oi.order_id = o.id
                JOIN {s}.products p ON p.id = oi.product_id
                GROUP BY o.order_date, o.status, c.country, p.category;
                CREATE UNIQUE INDEX idx_b_mv_daily_pk
                  ON {s}.mv_daily_sales_summary (order_date, status, country, category);

                CREATE MATERIALIZED VIEW {s}.mv_customer_revenue AS
                SELECT c.id AS customer_id, c.name AS customer_name, c.country, o.status,
                       COUNT(DISTINCT o.id) AS order_count,
                       SUM(oi.quantity * oi.unit_price) AS revenue
                FROM {s}.customers c
                JOIN {s}.orders o ON o.customer_id = c.id
                JOIN {s}.order_items oi ON oi.order_id = o.id
                GROUP BY c.id, c.name, c.country, o.status;
                CREATE UNIQUE INDEX idx_b_mv_cust_pk
                  ON {s}.mv_customer_revenue (customer_id, status);
                CREATE INDEX idx_b_mv_cust_rank
                  ON {s}.mv_customer_revenue (status, revenue DESC, customer_id ASC)
                  INCLUDE (customer_name, country);

                ANALYZE {s}.orders;
                ANALYZE {s}.order_items;
                ANALYZE {s}.mv_daily_sales_summary;
                ANALYZE {s}.mv_customer_revenue;
                """
            )

            # Indexed date-range query
            month_idx_ms, month_idx_cost = _time_query(cur, q_month_orders, runs=runs)
            measurements.append(
                BenchMeasurement(
                    "Indexes",
                    "1-month filtered count: Unindexed vs Composite Index",
                    month_base_ms,
                    month_idx_ms,
                    month_base_cost,
                    month_idx_cost,
                )
            )

            # Materialized View rollup queries
            q_rev_cat_mv = (
                f"SELECT category, SUM(revenue) AS revenue FROM {s}.mv_daily_sales_summary "
                f"WHERE status = 'completed' GROUP BY category ORDER BY revenue DESC"
            )
            q_top_cust_mv = (
                f"SELECT customer_id AS id, customer_name AS name, revenue "
                f"FROM {s}.mv_customer_revenue WHERE status = 'completed' "
                f"ORDER BY revenue DESC, customer_id ASC LIMIT 5"
            )
            rev_mv_ms, rev_mv_cost = _time_query(cur, q_rev_cat_mv, runs=runs)
            top_mv_ms, top_mv_cost = _time_query(cur, q_top_cust_mv, runs=runs)
            measurements.append(
                BenchMeasurement(
                    "Rollup MV",
                    "Revenue by category: Raw 3-way JOIN vs mv_daily_sales_summary",
                    rev_base_ms,
                    rev_mv_ms,
                    rev_base_cost,
                    rev_mv_cost,
                )
            )
            measurements.append(
                BenchMeasurement(
                    "Rollup MV",
                    "Top 5 customers: Raw 3-way JOIN vs mv_customer_revenue",
                    top_base_ms,
                    top_mv_ms,
                    top_base_cost,
                    top_mv_cost,
                )
            )

            # 4. Optional monthly RANGE partitioning pruning comparison
            if include_partitioned:
                cur.execute(
                    f"""
                    CREATE TABLE {s}.orders_part (
                        id int NOT NULL,
                        customer_id int NOT NULL,
                        order_date date NOT NULL,
                        status text NOT NULL,
                        PRIMARY KEY (id, order_date)
                    ) PARTITION BY RANGE (order_date);
                    """
                )
                for m in range(1, 13):
                    start = f"2025-{m:02d}-01"
                    end = f"2025-{m + 1:02d}-01" if m < 12 else "2026-01-01"
                    cur.execute(
                        f"CREATE TABLE {s}.orders_part_2025_{m:02d} "
                        f"PARTITION OF {s}.orders_part FOR VALUES FROM ('{start}') TO ('{end}')"
                    )
                cur.execute(
                    f"INSERT INTO {s}.orders_part SELECT id, customer_id, order_date, status FROM {s}.orders"
                )
                cur.execute(
                    f"CREATE INDEX idx_b_orders_part_status_date ON {s}.orders_part (status, order_date)"
                )
                cur.execute(f"ANALYZE {s}.orders_part")
                q_part_month = (
                    f"SELECT COUNT(*) FROM {s}.orders_part "
                    f"WHERE status = 'completed' AND order_date >= DATE '2025-06-01' "
                    f"AND order_date < DATE '2025-07-01'"
                )
                part_ms, part_cost = _time_query(cur, q_part_month, runs=runs)
                measurements.append(
                    BenchMeasurement(
                        "Partitioning",
                        "1-month count: Unindexed table vs Monthly Partition Pruning",
                        month_base_ms,
                        part_ms,
                        month_base_cost,
                        part_cost,
                    )
                )
        finally:
            if cleanup:
                cur.execute(f"DROP SCHEMA IF EXISTS {s} CASCADE")
                print(f"[bench] Cleaned up schema '{s}'.", file=sys.stderr)

    return measurements


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark database read efficiency optimizations on synthetic scale data."
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("ADMIN_DATABASE_URL", ""),
        help="Admin Postgres connection URL (defaults to ADMIN_DATABASE_URL).",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=250_000,
        help="Number of synthetic orders to seed (~2x order_items; default: 250000).",
    )
    parser.add_argument(
        "--schema",
        default="bench_scale",
        help="Isolated schema name for benchmark tables (default: bench_scale).",
    )
    parser.add_argument(
        "--include-partitioned",
        action="store_true",
        help="Also benchmark monthly RANGE partitioning pruning.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Drop the isolated benchmark schema after finishing.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=3,
        help="Measured runs per query (reports median; default: 3).",
    )
    args = parser.parse_args(argv)

    if not args.database_url:
        print("ERROR: Provide --database-url or set ADMIN_DATABASE_URL.", file=sys.stderr)
        return 1

    measurements = run_benchmark(
        args.database_url,
        rows=args.rows,
        schema=args.schema,
        include_partitioned=args.include_partitioned,
        cleanup=args.cleanup,
        runs=args.runs,
    )
    print(format_benchmark_report(args.rows, measurements))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
