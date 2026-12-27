import json

import psycopg
import pytest

from mcp_server import server
from mcp_server.server import UnsafeQuery, describe_table, list_tables, run_query, validate


@pytest.mark.parametrize(
    "sql",
    [
        "DROP TABLE shop.orders",
        "DELETE FROM shop.orders",
        "UPDATE shop.orders SET status = 'x'",
        "INSERT INTO shop.orders VALUES (1, 1, '2025-01-01', 'completed')",
        "SELECT 1; DROP TABLE shop.orders",
        "SELECT 1; SELECT 2",
        "SELECT * INTO newt FROM shop.orders",
        "CREATE TABLE t (a int)",
        "ALTER TABLE shop.orders ADD COLUMN x int",
        "WITH d AS (DELETE FROM shop.orders RETURNING *) SELECT * FROM d",
        "SELECT * FROM shop.orders FOR UPDATE",
        "",
    ],
)
def test_rejects_unsafe(sql):
    with pytest.raises(UnsafeQuery):
        validate(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM shop.orders;",
        "WITH a AS (SELECT 1 AS x) SELECT * FROM a",
        "SELECT 1 UNION SELECT 2",
        "SELECT id FROM shop.customers -- trailing comment",
    ],
)
def test_accepts_select(sql):
    cleaned = validate(sql)
    assert cleaned
    assert not cleaned.endswith(";")


def test_run_query_returns_error_on_unsafe():
    out = run_query("DROP TABLE shop.orders")
    assert out.startswith("ERROR:")


def test_run_query_wraps_limit_and_caches(monkeypatch):
    server._cache.clear()
    seen_queries = []

    def fake_fetch(query, params=None, limit=server.MAX_ROWS):
        seen_queries.append((query, params, limit))
        return ["id"], [(1,), (2,)]

    monkeypatch.setattr(server, "_fetch", fake_fetch)

    first = run_query("SELECT id FROM shop.customers -- comment")
    second = run_query("SELECT id FROM shop.customers")

    data = json.loads(first)
    assert data == {"columns": ["id"], "rows": [[1], [2]], "row_count": 2, "truncated": False}
    assert second == first
    assert len(seen_queries) == 1
    assert seen_queries[0][0].startswith("SELECT * FROM (")
    assert f"AS _q LIMIT {server.MAX_ROWS}" in seen_queries[0][0]
    assert "-- comment" not in seen_queries[0][0]


def test_run_query_returns_error_on_db_exception(monkeypatch):
    server._cache.clear()

    def boom(query, params=None, limit=server.MAX_ROWS):
        raise psycopg.OperationalError("connection refused\ndetails")

    monkeypatch.setattr(server, "_fetch", boom)
    out = run_query("SELECT 1")
    assert out == "ERROR: connection refused"


def test_list_and_describe_return_error_on_db_exception(monkeypatch):
    def boom(query, params=None, limit=server.MAX_ROWS):
        raise psycopg.OperationalError("db offline")

    monkeypatch.setattr(server, "_fetch", boom)
    assert list_tables().startswith("ERROR:")
    assert describe_table("orders").startswith("ERROR:")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM public.calls",
        "SELECT * FROM auth.users",
        "SELECT * FROM information_schema.tables",
    ],
)
def test_rejects_disallowed_schema(sql):
    with pytest.raises(UnsafeQuery, match="shop"):
        validate(sql)


def test_extract_plan_cost_and_cost_block():
    rows = [([{"Plan": {"Node Type": "Seq Scan", "Total Cost": 42123.5}}],)]
    assert server.extract_plan_cost(rows) == pytest.approx(42123.5)
    assert server.extract_plan_cost([]) is None
    assert server.extract_plan_cost([("not-json",)]) is None
    assert server.extract_plan_cost([([{"Plan": {}}],)]) is None


def test_resource_ttl_cache_for_schema_and_watermark(monkeypatch):
    server.clear_caches()
    calls = {"schema": 0, "watermark": 0}

    def fake_fetch(query, params=None, limit=server.MAX_ROWS):
        if "information_schema.columns" in query:
            calls["schema"] += 1
            return ["table_name", "column_name", "data_type"], [("orders", "id", "integer")]
        calls["watermark"] += 1
        return [], [(50, 20, 300, 500, 300, "2025-12-26")]

    monkeypatch.setattr(server, "_fetch", fake_fetch)
    monkeypatch.setattr(server, "RESOURCE_TTL", 8.0)

    s1 = server.schema_resource()
    s2 = server.schema_resource()
    assert s1 == s2 == "orders(id integer)"
    assert calls["schema"] == 1

    w1 = server.watermark_resource()
    w2 = server.watermark_resource()
    assert w1 == w2
    assert "orders=300" in w1
    assert calls["watermark"] == 1

    # Clearing caches forces refresh
    server.clear_caches()
    server.schema_resource()
    server.watermark_resource()
    assert calls["schema"] == 2
    assert calls["watermark"] == 2


def test_mcp_streamable_http_transport_and_mounted_auth(monkeypatch):
    import asyncio

    import httpx
    from fastapi import FastAPI
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    server.clear_caches()

    def fake_fetch(query, params=None, limit=server.MAX_ROWS):
        if "information_schema.columns" in query:
            return ["table_name", "column_name", "data_type"], [("orders", "id", "integer")]
        return ["cnt"], [(42,)]

    monkeypatch.setattr(server, "_fetch", fake_fetch)

    async def _run():
        mcp_srv = server.create_mcp_server()
        app = FastAPI()
        app.mount("/", mcp_srv.streamable_http_app())
        async with (
            mcp_srv.session_manager.run(),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://mcp.local"
            ) as hc,
            streamable_http_client("http://mcp.local/mcp", http_client=hc) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = await session.list_tools()
            assert {"list_tables", "describe_table", "run_query"} <= {t.name for t in tools.tools}

            res = await session.call_tool("run_query", {"sql": "SELECT COUNT(*) FROM shop.orders"})
            data = json.loads("".join(getattr(b, "text", "") for b in res.content))
            assert data["rows"] == [[42]]

            bad = await session.call_tool("run_query", {"sql": "DROP TABLE shop.orders"})
            bad_txt = "".join(getattr(b, "text", "") for b in bad.content)
            assert bad_txt.startswith("ERROR:")

    asyncio.run(_run())


