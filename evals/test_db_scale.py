"""Tests for million-row database read-efficiency optimizations across all layers."""

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import agent as agent_mod
from agent.agent import prune_schema_for_question
from agent.router import route_question
from agent.scaffold import (
    ColumnInfo,
    SchemaSnapshot,
    TableInfo,
    build_semantic_layer_dict,
    parse_pg_mcv_array,
)
from agent.semantic_layer import load_semantic_layer, parse_semantic_layer
from db import refresh_rollups
from evals.bench_scale import BenchMeasurement, format_benchmark_report, validate_bench_schema
from gateway.cache import PostgresStore
from mcp_server import server
from mcp_server.server import (
    BoundedTTLCache,
    analyze_explain_plan,
    check_required_table_filters,
    list_tables,
    run_query,
    schema_resource,
    validate,
)


def test_o1_fast_watermark_vs_exact_watermark():
    layer = load_semantic_layer()
    assert layer.watermark_mode == "fast"
    fast_sql, labels = layer.build_watermark_sql()
    assert "pg_stat_user_tables" in fast_sql
    assert "to_regclass('shop.orders')" in fast_sql
    assert "COUNT(*)" not in fast_sql
    assert "orders" in labels and "max_order_id" in labels

    exact_layer = parse_semantic_layer(
        {
            "schema": "shop",
            "watermark": {"mode": "exact", "count_tables": ["orders"]},
            "entities": {"orders": {"table": "orders", "alias": "o"}},
        }
    )
    exact_sql, exact_labels = exact_layer.build_watermark_sql()
    assert "SELECT COUNT(*) FROM shop.orders" in exact_sql
    assert exact_labels == ("orders",)


def test_plan_tree_explain_analyzer_blocks_large_seq_scan_with_actionable_hints():
    # Nested Seq Scan inside Aggregate -> Hash Join
    plan = [
        (
            [
                {
                    "Plan": {
                        "Node Type": "Aggregate",
                        "Total Cost": 4500.0,
                        "Plan Rows": 5,
                        "Plans": [
                            {
                                "Node Type": "Seq Scan",
                                "Relation Name": "orders",
                                "Total Cost": 4100.0,
                                "Plan Rows": 1_250_000,
                            }
                        ],
                    }
                }
            ],
        )
    ]
    meta = {
        "orders": {
            "relkind": "p",
            "approx_rows": 1_250_000,
            "part_key": "RANGE (order_date)",
            "index_cols": "customer_id, order_date, status",
        }
    }
    err = analyze_explain_plan(
        plan,
        max_cost=10_000,
        max_seq_scan_rows=500_000,
        layer=load_semantic_layer(),
        table_metadata=meta,
    )
    assert err is not None
    assert "Seq Scan on 'orders'" in err
    assert "1,250,000" in err
    assert "RANGE (order_date)" in err
    assert "order_date" in err
    assert "shop.mv_daily_sales_summary" in err

    # Index-only / small scan passes cleanly
    safe_plan = [
        (
            [
                {
                    "Plan": {
                        "Node Type": "Index Only Scan",
                        "Relation Name": "orders",
                        "Total Cost": 420.0,
                        "Plan Rows": 120,
                    }
                }
            ],
        )
    ]
    assert analyze_explain_plan(safe_plan, max_cost=10_000, max_seq_scan_rows=500_000) is None

    # Seq scan on a configured rollup MV is allowed even if row threshold is low
    mv_plan = [
        (
            [
                {
                    "Plan": {
                        "Node Type": "Seq Scan",
                        "Relation Name": "mv_daily_sales_summary",
                        "Total Cost": 15.0,
                        "Plan Rows": 1200,
                    }
                }
            ],
        )
    ]
    assert (
        analyze_explain_plan(
            mv_plan, max_cost=10_000, max_seq_scan_rows=500, layer=load_semantic_layer()
        )
        is None
    )


def test_required_table_filters_guard_and_rollup_bypass():
    guarded_layer = parse_semantic_layer(
        {
            "schema": "events",
            "entities": {"clicks": {"table": "clicks", "alias": "c"}},
            "rollups": {
                "mv_daily_clicks": {
                    "view": "mv_daily_clicks",
                    "base_tables": ["clicks"],
                    "grain": ["event_date"],
                }
            },
            "table_guards": {
                "clicks": {
                    "required_filter_columns": ["event_date", "created_at"],
                    "recommended_rollups": ["mv_daily_clicks"],
                }
            },
        }
    )

    err = check_required_table_filters(
        "SELECT COUNT(*) FROM events.clicks", layer=guarded_layer
    )
    assert err is not None
    assert "event_date" in err
    assert "events.mv_daily_clicks" in err

    # Filtered base query passes
    assert (
        check_required_table_filters(
            "SELECT COUNT(*) FROM events.clicks WHERE event_date >= DATE '2025-01-01'",
            layer=guarded_layer,
        )
        is None
    )

    # Rollup MV query bypasses base-table filter requirement
    assert (
        check_required_table_filters(
            "SELECT SUM(cnt) FROM events.mv_daily_clicks", layer=guarded_layer
        )
        is None
    )


def test_bounded_ttl_cache_evicts_lru_and_respects_ttl():
    cache = BoundedTTLCache(max_entries=2)
    cache.set("k1", "v1", now=100.0)
    cache.set("k2", "v2", now=100.0)
    assert len(cache) == 2

    # Access k1 so k2 becomes least-recently-used
    assert cache.get("k1", ttl=10.0, now=105.0) is not None
    cache.set("k3", "v3", now=105.0)
    assert len(cache) == 2
    assert "k1" in cache
    assert "k3" in cache
    assert "k2" not in cache

    # Expired entry returns None and is purged
    assert cache.get("k1", ttl=10.0, now=111.0) is None
    assert "k1" not in cache


def test_declarative_rollup_routing_and_agent_automatic_fallback():
    # Default route_question keeps base SQL backwards-compatible and attaches rollup_sql
    d = route_question("What is the total revenue per product category for completed orders?")
    assert d is not None
    assert "shop.products" in d.sql
    assert d.rollup_name == "mv_daily_sales_summary"
    assert d.rollup_sql is not None
    assert "shop.mv_daily_sales_summary" in d.rollup_sql
    assert validate(d.rollup_sql)

    # Opt-in use_rollups=True promotes rollup_sql directly into decision.sql
    d_rollup = route_question("Top 3 customers by revenue in US", use_rollups=True)
    assert d_rollup is not None
    assert "shop.mv_customer_revenue" in d_rollup.sql
    assert "country = 'US'" in d_rollup.sql
    assert "LIMIT 3" in d_rollup.sql
    assert validate(d_rollup.sql)

    # Agent Tier-0 tries rollup first, then transparently falls back to base table if MV absent
    class _FakeSession:
        def __init__(self, fail_mv: bool):
            self.fail_mv = fail_mv
            self.executed: list[str] = []

        async def call_tool(self, name: str, args: dict):
            sql = args["sql"]
            self.executed.append(sql)
            if self.fail_mv and "mv_" in sql:
                txt = 'ERROR: relation "shop.mv_daily_sales_summary" does not exist'
            else:
                txt = json.dumps({"columns": ["total_revenue"], "rows": [[12345.67]]})
            return SimpleNamespace(content=[SimpleNamespace(text=txt)])

    # 1. Rollup succeeds -> 1 call, uses MV
    sess_ok = _FakeSession(fail_mv=False)
    res_ok = asyncio.run(
        agent_mod.ask(
            "What is the total revenue across all completed orders?",
            use_direct_router=True,
            use_question_cache=False,
            use_rollups=True,
            mcp_session=sess_ok,
            log_direct_async=False,
        )
    )
    assert res_ok["route"] == "direct_db"
    assert res_ok["used_rollup"] == "mv_daily_sales_summary"
    assert len(sess_ok.executed) == 1
    assert "mv_daily_sales_summary" in res_ok["sqls"][0]

    # 2. Rollup missing -> automatic fallback to base table
    sess_fb = _FakeSession(fail_mv=True)
    res_fb = asyncio.run(
        agent_mod.ask(
            "What is the total revenue across all completed orders?",
            use_direct_router=True,
            use_question_cache=False,
            use_rollups=True,
            mcp_session=sess_fb,
            log_direct_async=False,
        )
    )
    assert res_fb["route"] == "direct_db"
    assert res_fb["used_rollup"] is None
    assert len(sess_fb.executed) == 2
    assert "shop.order_items" in res_fb["sqls"][0]

    # 3. bypass_rollups=True (use_rollups=False) skips MV completely
    sess_live = _FakeSession(fail_mv=False)
    res_live = asyncio.run(
        agent_mod.ask(
            "What is the total revenue across all completed orders?",
            use_direct_router=True,
            use_question_cache=False,
            use_rollups=False,
            mcp_session=sess_live,
            log_direct_async=False,
        )
    )
    assert res_live["used_rollup"] is None
    assert len(sess_live.executed) == 1
    assert "mv_" not in res_live["sqls"][0]


def test_wide_schema_pruning_keeps_relevant_tables_and_fk_neighbors():
    # Compact schema (<= max_tables) passes through unchanged
    small = "customers(id int, country text)\norders(id int, customer_id int, status text)"
    assert prune_schema_for_question("orders by country", small, max_tables=20) == small

    # Wide 40-table schema prunes down to <= max_tables + footer note
    lines = [
        "customers [~100K rows | idx: country, id](id integer, name text, country text)",
        "orders [~5.0M rows | idx: customer_id, order_date, status](id integer, customer_id integer, order_date date, status text)",
        "order_items [~12.0M rows | idx: order_id, product_id](order_id integer, product_id integer, quantity integer, unit_price numeric)",
        "products [~1.0K rows | idx: category, id](id integer, name text, category text, price numeric)",
        "mv_daily_sales_summary [materialized_view | ~360 rows](order_date date, status text, country text, category text, revenue numeric)",
    ]
    for i in range(35):
        lines.append(f"legacy_audit_log_{i}(id integer, payload text, created_at timestamp)")

    wide_schema = "\n".join(lines)
    pruned = prune_schema_for_question(
        "What is monthly completed order revenue by product category?",
        wide_schema,
        layer=load_semantic_layer(),
        max_tables=8,
    )
    assert "orders [" in pruned
    assert "products [" in pruned
    assert "order_items [" in pruned
    assert "Omitted" in pruned
    non_comment_lines = [ln for ln in pruned.splitlines() if not ln.startswith("#")]
    assert len(non_comment_lines) <= 8


def test_scale_aware_schema_resource_and_list_tables(monkeypatch):
    server.clear_caches()

    def fake_fetch(query, params=None, limit=server.MAX_ROWS):
        if "information_schema.columns" in query:
            return (
                [
                    "table_name",
                    "column_name",
                    "data_type",
                    "relkind",
                    "approx_rows",
                    "part_key",
                    "index_cols",
                ],
                [
                    ("orders", "id", "integer", "p", 2_500_000, "RANGE (order_date)", "id, order_date, status"),
                    ("orders", "order_date", "date", "p", 2_500_000, "RANGE (order_date)", "id, order_date, status"),
                    ("mv_daily_sales_summary", "revenue", "numeric", "m", 365, "", "order_date, status"),
                ],
            )
        return (
            ["relname", "desc", "relkind", "approx_rows"],
            [
                ("orders", "Partitioned orders", "p", 2_500_000),
                ("mv_daily_sales_summary", "Daily rollup", "m", 365),
            ],
        )

    monkeypatch.setattr(server, "_fetch", fake_fetch)

    schema_txt = schema_resource()
    assert "partitioned | ~2.5M rows | part: RANGE (order_date) | idx: id, order_date, status" in schema_txt
    assert "mv_daily_sales_summary [materialized_view | ~365 rows | idx: order_date, status](revenue numeric)" in schema_txt

    tables = json.loads(list_tables())
    assert tables[0]["kind"] == "partitioned_table"
    assert tables[0]["approx_rows"] == 2_500_000
    assert tables[1]["kind"] == "materialized_view"


def test_scaffold_pg_stats_parser_and_partition_mv_snapshot():
    assert parse_pg_mcv_array(["completed", "cancelled"]) == ("completed", "cancelled")
    assert parse_pg_mcv_array("{US,UK,DE,IN,JP}") == ("US", "UK", "DE", "IN", "JP")
    assert parse_pg_mcv_array(None) == ()

    snap = SchemaSnapshot(
        schema="warehouse",
        tables=(
            TableInfo(
                name="events",
                columns=(
                    ColumnInfo("id", "bigint", False, is_primary_key=True),
                    ColumnInfo("event_date", "date", False),
                    ColumnInfo("kind", "text", False, distinct_values=("click", "view")),
                ),
                kind="partitioned_table",
                approx_rows=10_000_000,
                partition_key="RANGE (event_date)",
            ),
            TableInfo(
                name="mv_daily_events",
                columns=(
                    ColumnInfo("event_date", "date", False),
                    ColumnInfo("kind", "text", False),
                    ColumnInfo("total_count", "bigint", False),
                ),
                kind="materialized_view",
                approx_rows=730,
            ),
        ),
    )
    data = build_semantic_layer_dict(snap)
    layer = parse_semantic_layer(data)
    assert layer.watermark_mode == "fast"
    assert "mv_daily_events" in layer.rollups
    assert "mv_daily_events" not in layer.watermark_count_tables
    assert any("RANGE (event_date)" in note for note in layer.llm_notes)


def test_postgres_store_get_stats_uses_sql_pushdown():
    executed_sqls: list[str] = []

    class _FakeCursor:
        def __init__(self):
            self._last_sql = ""

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, sql: str, params=None):
            self._last_sql = sql
            executed_sqls.append(sql)

        async def fetchone(self):
            if "percentile_cont" in self._last_sql:
                return (100, 30, 40, 20, 10, 0.125, 18.4, 240.9)
            if "FROM judgments" in self._last_sql:
                return (5, 0.94)
            return None

        async def fetchall(self):
            if "GROUP BY model" in self._last_sql:
                return [("gpt-4o-mini", 10_000, 2_000)]
            return []

    class _FakeConn:
        def cursor(self):
            return _FakeCursor()

    class _FakePool:
        @asynccontextmanager
        async def connection(self):
            yield _FakeConn()

    store = PostgresStore("postgresql://fake/db")
    store._pool = _FakePool()

    stats = asyncio.run(store.get_stats())
    assert stats["total_calls"] == 100
    assert stats["by_status"] == {"miss": 30, "exact": 40, "semantic": 20, "direct": 10}
    assert stats["direct_db_calls"] == 10
    assert stats["hit_rate"] == pytest.approx(0.6)
    assert stats["p50_latency_ms"] == 18.4
    assert stats["p95_latency_ms"] == 240.9
    assert stats["dollars_saved_usd"] > 0
    assert stats["judgment_count"] == 5
    assert stats["avg_judgment_score"] == 0.94
    assert any("percentile_cont(0.50)" in s for s in executed_sqls)
    assert not any("SELECT model, tokens_in, tokens_out, latency_ms" in s for s in executed_sqls)


def test_refresh_rollups_and_ddl_and_bench_helpers(capsys):
    assert (
        refresh_rollups.build_refresh_sql("shop", "mv_daily_sales_summary", concurrently=True)
        == "REFRESH MATERIALIZED VIEW CONCURRENTLY shop.mv_daily_sales_summary"
    )
    assert (
        refresh_rollups.build_analyze_sql("shop", "mv_daily_sales_summary")
        == "ANALYZE shop.mv_daily_sales_summary"
    )
    with pytest.raises(ValueError):
        refresh_rollups.build_refresh_sql("shop; DROP TABLE x", "mv_a")

    rc = refresh_rollups.main(["--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "REFRESH MATERIALIZED VIEW CONCURRENTLY shop.mv_daily_sales_summary;" in out
    assert "REFRESH MATERIALIZED VIEW CONCURRENTLY shop.mv_customer_revenue;" in out
    assert "REFRESH MATERIALIZED VIEW CONCURRENTLY shop.mv_product_sales;" in out

    # Validate init.sql and partitioned_example.sql contents
    root = Path(__file__).resolve().parent.parent
    init_sql = (root / "db" / "init.sql").read_text(encoding="utf-8")
    assert "CREATE MATERIALIZED VIEW IF NOT EXISTS shop.mv_daily_sales_summary" in init_sql
    assert "CREATE UNIQUE INDEX IF NOT EXISTS idx_mv_daily_sales_summary_pk" in init_sql
    assert "USING brin (order_date)" in init_sql
    assert "INCLUDE (product_id, quantity, unit_price)" in init_sql

    part_sql = (root / "db" / "partitioned_example.sql").read_text(encoding="utf-8")
    assert "PARTITION BY RANGE (order_date)" in part_sql

    # Validate bench_scale safety guards and report formatter
    assert validate_bench_schema("bench_scale") == "bench_scale"
    with pytest.raises(ValueError, match="protected"):
        validate_bench_schema("shop")
    with pytest.raises(ValueError, match="protected"):
        validate_bench_schema("public")

    report = format_benchmark_report(
        1_000_000,
        [BenchMeasurement("Rollup MV", "Revenue by category", 850.0, 1.5, 48000.0, 12.0)],
    )
    assert "1,000,000 orders" in report
    assert "566.7x" in report


def test_run_query_rejects_unfiltered_guarded_table(monkeypatch):
    server.clear_caches()
    guarded = parse_semantic_layer(
        {
            "schema": "shop",
            "entities": {"orders": {"table": "orders", "alias": "o"}},
            "table_guards": {
                "orders": {
                    "required_filter_columns": ["order_date"],
                    "recommended_rollups": ["mv_daily_sales_summary"],
                }
            },
            "rollups": {
                "mv_daily_sales_summary": {
                    "view": "mv_daily_sales_summary",
                    "base_tables": ["orders"],
                }
            },
        }
    )
    monkeypatch.setattr(server, "_active_layer", lambda layer=None: layer or guarded)
    out = run_query("SELECT COUNT(*) FROM shop.orders")
    assert out.startswith("ERROR:")
    assert "order_date" in out
    assert "shop.mv_daily_sales_summary" in out
