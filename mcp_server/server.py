"""Read-only SQL MCP server supporting Streamable HTTP (persistent pool) and stdio."""

import argparse
import atexit
import json
import os
import sys
import threading
import time
from typing import Any

import psycopg
import sqlglot
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from psycopg_pool import ConnectionPool
from sqlglot import exp

from agent.semantic_layer import SemanticLayer, load_semantic_layer

load_dotenv()

DB_URL = os.environ.get(
    "ANALYST_DATABASE_URL", "postgresql://analyst:analyst@localhost:5432/analyst_db"
)
MAX_ROWS = int(os.environ.get("MAX_ROWS", "200"))
MAX_QUERY_COST = float(os.environ.get("MAX_QUERY_COST", "10000"))
TIMEOUT_MS = int(os.environ.get("STATEMENT_TIMEOUT_MS", "5000"))
TTL = float(os.environ.get("QUERY_CACHE_TTL_S", "60"))
RESOURCE_TTL = float(os.environ.get("RESOURCE_CACHE_TTL_S", "8"))
POOL_MIN_SIZE = int(os.environ.get("MCP_POOL_MIN_SIZE", "1"))
POOL_MAX_SIZE = int(os.environ.get("MCP_POOL_MAX_SIZE", "4"))
SCHEMA = os.environ.get("ANALYST_SCHEMA", "").strip()

_cache: dict[str, tuple[float, str]] = {}
_resource_cache: dict[str, tuple[float, str]] = {}
_pool_lock = threading.Lock()
_pool: ConnectionPool | None = None

BANNED_NODES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.Command,
    exp.Into,
    exp.Lock,
)


class UnsafeQuery(ValueError):
    """Raised when SQL violates read-only single-statement guardrails."""


def _active_layer(layer: SemanticLayer | None = None) -> SemanticLayer | None:
    if layer is not None:
        return layer
    try:
        return load_semantic_layer()
    except Exception:  # noqa: BLE001 - fall back to env/default if YAML missing
        return None


def get_allowed_schema(layer: SemanticLayer | None = None) -> str:
    """Return the active read-only Postgres schema name (env override or semantic_layer.yaml)."""
    env_override = os.environ.get("ANALYST_SCHEMA", "").strip() or SCHEMA
    if env_override:
        return env_override
    sem = _active_layer(layer)
    return sem.schema if sem is not None else "shop"


def get_watermark_sql(layer: SemanticLayer | None = None) -> tuple[str, tuple[str, ...]]:
    """Build the SQL query and labels used by schema://watermark from semantic_layer.yaml."""
    sem = _active_layer(layer)
    if sem is not None:
        return sem.build_watermark_sql()
    schema = get_allowed_schema()
    return (
        (
            "SELECT "
            f"(SELECT COUNT(*) FROM {schema}.customers), "
            f"(SELECT COUNT(*) FROM {schema}.products), "
            f"(SELECT COUNT(*) FROM {schema}.orders), "
            f"(SELECT COUNT(*) FROM {schema}.order_items), "
            f"(SELECT COALESCE(MAX(id), 0) FROM {schema}.orders), "
            f"(SELECT COALESCE(MAX(order_date)::text, '') FROM {schema}.orders)"
        ),
        ("customers", "products", "orders", "order_items", "max_order_id", "max_order_date"),
    )


def format_watermark_row(row: tuple[Any, ...], labels: tuple[str, ...] = ()) -> str:
    """Format a watermark query row into a stable fingerprint string."""
    if labels and len(labels) == len(row):
        return ";".join(f"{k}={v}" for k, v in zip(labels, row, strict=True))
    return ";".join(str(v) for v in row)


def clear_caches() -> None:
    """Clear in-memory query and resource TTL caches."""
    _cache.clear()
    _resource_cache.clear()


def validate(sql: str, *, allowed_schema: str | None = None) -> str:
    """Return a normalized single SELECT/WITH/UNION statement or raise UnsafeQuery."""
    schema = (allowed_schema or get_allowed_schema()).lower()
    raw = sql.strip().rstrip(";").strip()
    if not raw:
        raise UnsafeQuery("Empty query.")
    try:
        stmts = sqlglot.parse(raw, read="postgres")
    except sqlglot.errors.ParseError as e:
        raise UnsafeQuery(f"Could not parse SQL: {e}") from e
    if len(stmts) != 1 or stmts[0] is None:
        raise UnsafeQuery("Exactly one statement is allowed.")
    tree = stmts[0]
    if not isinstance(tree, exp.Query):
        raise UnsafeQuery("Only SELECT queries are allowed.")
    if tree.find(*BANNED_NODES):
        raise UnsafeQuery("Query contains a write, DDL, or disallowed operation.")
    for tbl in tree.find_all(exp.Table):
        if tbl.db and tbl.db.lower() != schema:
            raise UnsafeQuery(
                f"Only the '{schema}' schema is allowed (disallowed schema '{tbl.db}')."
            )
    return tree.sql(dialect="postgres", comments=False)


def extract_plan_cost(explain_rows: list) -> float | None:
    """Extract planner Total Cost from Postgres EXPLAIN (FORMAT JSON) rows."""
    if not explain_rows or not explain_rows[0]:
        return None
    raw = explain_rows[0][0]
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        return float(data[0]["Plan"]["Total Cost"])
    except (ValueError, KeyError, IndexError, TypeError):
        return None


def _configure_connection(conn: psycopg.Connection) -> None:
    """Configure each pooled analyst connection as read-only with statement_timeout."""
    conn.read_only = True
    with conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = {int(TIMEOUT_MS)}")
    conn.commit()


def _get_pool() -> ConnectionPool:
    """Lazily create and return the persistent read-only psycopg connection pool."""
    global _pool
    if _pool is not None and not _pool.closed:
        return _pool
    with _pool_lock:
        if _pool is None or _pool.closed:
            pool = ConnectionPool(
                conninfo=DB_URL,
                min_size=max(1, POOL_MIN_SIZE),
                max_size=max(POOL_MIN_SIZE, POOL_MAX_SIZE),
                configure=_configure_connection,
                max_lifetime=1800,
                max_idle=300,
                open=False,
            )
            pool.open(wait=True, timeout=15.0)
            _pool = pool
    return _pool


def warm_pool() -> bool:
    """Best-effort eager pool, sqlglot, and semantic-layer warmup for HTTP startup."""
    try:
        load_semantic_layer()
        validate("SELECT 1")
    except Exception as e:  # noqa: BLE001 - best-effort warmup
        print(f"[mcp] semantic warmup skipped: {e}", file=sys.stderr)
    try:
        pool = _get_pool()
        with pool.connection() as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        schema_resource()
        watermark_resource()
        return True
    except Exception as e:  # noqa: BLE001 - startup warmup is best-effort
        print(f"[mcp] pool warmup skipped: {e}", file=sys.stderr)
        return False


def close_pool() -> None:
    """Close the persistent connection pool cleanly."""
    global _pool
    with _pool_lock:
        if _pool is not None:
            try:
                _pool.close()
            finally:
                _pool = None


atexit.register(close_pool)


def _fetch(query: str, params=None, limit: int = MAX_ROWS):
    pool = _get_pool()
    for attempt in range(2):
        try:
            with pool.connection() as conn, conn.cursor() as cur:
                if MAX_QUERY_COST > 0 and query.startswith("SELECT * FROM ("):
                    cur.execute(f"EXPLAIN (FORMAT JSON) {query}", params)
                    cost = extract_plan_cost(cur.fetchall())
                    if cost is not None and cost > MAX_QUERY_COST:
                        raise UnsafeQuery(
                            f"Estimated query cost {cost:.1f} exceeds limit {MAX_QUERY_COST:.1f}."
                        )
                cur.execute(query, params)
                cols = [d.name for d in cur.description] if cur.description else []
                rows = cur.fetchmany(limit)
                return cols, rows
        except psycopg.OperationalError:
            if attempt == 1:
                raise
            # Discard stale idle connection (e.g. Supavisor idle close) and retry once.
            continue
    return [], []


def list_tables() -> str:
    """List tables in the configured read-only schema with their descriptions."""
    schema = get_allowed_schema()
    try:
        _cols, rows = _fetch(
            """SELECT c.relname, coalesce(obj_description(c.oid), '')
               FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
               WHERE n.nspname = %s AND c.relkind = 'r' ORDER BY 1""",
            (schema,),
        )
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    return json.dumps([{"table": r[0], "description": r[1]} for r in rows])


def describe_table(table: str) -> str:
    """Describe columns (name, type, nullable) of a table in the configured schema."""
    schema = get_allowed_schema()
    try:
        _cols, rows = _fetch(
            """SELECT column_name, data_type, is_nullable FROM information_schema.columns
               WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position""",
            (schema, table),
        )
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    if not rows:
        return f"Unknown table '{table}'. Call list_tables first."
    return json.dumps([{"column": r[0], "type": r[1], "nullable": r[2]} for r in rows])


def run_query(sql: str) -> str:
    """Run ONE read-only SELECT (Postgres dialect) against the allowed schema.
    Results are capped at MAX_ROWS rows. Call describe_table first to check column names."""
    try:
        clean = validate(sql)
    except UnsafeQuery as e:
        return f"ERROR: {e}"
    hit = _cache.get(clean)
    if hit and time.monotonic() - hit[0] < TTL:
        return hit[1]
    try:
        cols, rows = _fetch(f"SELECT * FROM ({clean}) AS _q LIMIT {MAX_ROWS}")
    except UnsafeQuery as e:
        return f"ERROR: {e}"
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    out = json.dumps(
        {
            "columns": cols,
            "rows": rows,
            "row_count": len(rows),
            "truncated": len(rows) >= MAX_ROWS,
        },
        default=str,
    )
    _cache[clean] = (time.monotonic(), out)
    return out


def schema_resource() -> str:
    """Full schema: every table with its columns (short TTL cached)."""
    cache_key = f"schema://main:{get_allowed_schema()}"
    now = time.monotonic()
    hit = _resource_cache.get(cache_key)
    if hit and now - hit[0] < RESOURCE_TTL:
        return hit[1]
    try:
        _cols, rows = _fetch(
            """SELECT table_name, column_name, data_type FROM information_schema.columns
               WHERE table_schema = %s ORDER BY table_name, ordinal_position""",
            (get_allowed_schema(),),
            limit=10_000,
        )
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    schema: dict[str, list[str]] = {}
    for t, c, d in rows:
        schema.setdefault(t, []).append(f"{c} {d}")
    out = "\n".join(f"{t}({', '.join(c)})" for t, c in schema.items())
    _resource_cache[cache_key] = (now, out)
    return out


def watermark_resource() -> str:
    """Data freshness watermark: row counts and latest markers (short TTL cached)."""
    cache_key = f"schema://watermark:{get_allowed_schema()}"
    now = time.monotonic()
    hit = _resource_cache.get(cache_key)
    if hit and now - hit[0] < RESOURCE_TTL:
        return hit[1]
    try:
        wm_sql, wm_labels = get_watermark_sql()
        _cols, rows = _fetch(wm_sql, limit=1)
    except (UnsafeQuery, psycopg.Error) as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    if not rows:
        out = "empty"
    else:
        out = format_watermark_row(rows[0], wm_labels)
    _resource_cache[cache_key] = (now, out)
    return out


def create_mcp_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8001,
    streamable_http_path: str = "/mcp",
    stateless_http: bool = True,
    json_response: bool = True,
) -> FastMCP:
    """Create a FastMCP instance wired to the read-only SQL tools and resources."""
    server = FastMCP(
        "sql-analyst",
        host=host,
        port=port,
        streamable_http_path=streamable_http_path,
        stateless_http=stateless_http,
        json_response=json_response,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )
    server.tool()(list_tables)
    server.tool()(describe_table)
    server.tool()(run_query)
    server.resource("schema://main")(schema_resource)
    server.resource("schema://watermark")(watermark_resource)
    return server


mcp = create_mcp_server()


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only SQL Analyst MCP server.")
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default=os.environ.get("MCP_TRANSPORT", "stdio"),
        help="MCP transport mode (default: stdio or MCP_TRANSPORT env).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("MCP_HOST", "127.0.0.1"),
        help="Bind host for streamable-http transport.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("MCP_PORT", "8001")),
        help="Bind port for streamable-http transport.",
    )
    args = parser.parse_args()

    if args.transport == "streamable-http":
        warm_pool()
        server = create_mcp_server(host=args.host, port=args.port)
        print(
            f"sql-analyst MCP server starting on http://{args.host}:{args.port}/mcp",
            file=sys.stderr,
        )
        try:
            server.run(transport="streamable-http")
        finally:
            close_pool()
    else:
        print("sql-analyst MCP server starting (stdio)", file=sys.stderr)
        try:
            mcp.run(transport="stdio")
        finally:
            close_pool()


if __name__ == "__main__":
    main()
