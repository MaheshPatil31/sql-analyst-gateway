"""Read-only SQL MCP server supporting Streamable HTTP (persistent pool) and stdio."""

import argparse
import asyncio
import atexit
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from typing import Any

import psycopg
import sqlglot
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from psycopg_pool import ConnectionPool
from sqlglot import exp

from agent.semantic_layer import PIISpec, SemanticLayer, load_semantic_layer

load_dotenv()

DB_URL = os.environ.get(
    "ANALYST_DATABASE_URL", "postgresql://analyst:analyst@localhost:5432/analyst_db"
)
MAX_ROWS = int(os.environ.get("MAX_ROWS", "200"))
MAX_QUERY_COST = float(os.environ.get("MAX_QUERY_COST", "10000"))
MAX_SEQ_SCAN_ROWS = int(os.environ.get("MAX_SEQ_SCAN_ROWS", "500000"))
TIMEOUT_MS = int(os.environ.get("STATEMENT_TIMEOUT_MS", "5000"))
TTL = float(os.environ.get("QUERY_CACHE_TTL_S", "60"))
QUERY_CACHE_MAX_ENTRIES = int(os.environ.get("QUERY_CACHE_MAX_ENTRIES", "512"))
RESOURCE_TTL = float(os.environ.get("RESOURCE_CACHE_TTL_S", "8"))
POOL_MIN_SIZE = int(os.environ.get("MCP_POOL_MIN_SIZE", "1"))
POOL_MAX_SIZE = int(os.environ.get("MCP_POOL_MAX_SIZE", "4"))
ANALYST_WORK_MEM = os.environ.get("ANALYST_WORK_MEM", "").strip()
ANALYST_IDLE_IN_TX_TIMEOUT_MS = int(os.environ.get("ANALYST_IDLE_IN_TX_TIMEOUT_MS", "10000"))
ANALYST_APPLICATION_NAME = os.environ.get("ANALYST_APPLICATION_NAME", "sql-analyst-mcp").strip()
SCHEMA = os.environ.get("ANALYST_SCHEMA", "").strip()

_WORK_MEM_RE = re.compile(r"^[0-9]+(kB|MB|GB)$")
_APP_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,63}$")


class BoundedTTLCache:
    """Thread-safe LRU + TTL cache to prevent unbounded memory growth under heavy traffic."""

    def __init__(self, max_entries: int = 512):
        self.max_entries = max(1, int(max_entries))
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()

    def get(
        self, key: str, ttl: float | None = None, *, now: float | None = None
    ) -> tuple[float, str] | None:
        current = time.monotonic() if now is None else now
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            ts, val = entry
            if ttl is not None and (current - ts) >= ttl:
                self._data.pop(key, None)
                return None
            self._data.move_to_end(key)
            return ts, val

    def set(self, key: str, value: str, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (ts, value)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def __setitem__(self, key: str, item: tuple[float, str]) -> None:
        ts, val = item
        self.set(key, val, now=ts)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data


_cache = BoundedTTLCache(max_entries=QUERY_CACHE_MAX_ENTRIES)
_resource_cache: dict[str, tuple[float, str]] = {}
_table_meta_cache: dict[str, dict[str, dict[str, Any]]] = {}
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
    """Clear in-memory query, metadata, and resource TTL caches."""
    _cache.clear()
    _resource_cache.clear()
    _table_meta_cache.clear()


def _active_pii(layer: SemanticLayer | None = None) -> PIISpec:
    sem = _active_layer(layer)
    return sem.pii if sem is not None else PIISpec()


def mask_pii_value(value: Any, strategy: str = "redact") -> Any:
    """Mask a single cell value according to a declarative PII strategy."""
    if value is None:
        return None
    text = str(value)
    strat = (strategy or "redact").strip().lower()
    if strat == "email":
        if "@" in text:
            local, domain = text.split("@", 1)
            prefix = local[:1] if local else ""
            return f"{prefix}***@{domain}"
        return "***@***"
    if strat == "last4":
        digits_or_chars = text.strip()
        if len(digits_or_chars) <= 4:
            return "***"
        return f"***{digits_or_chars[-4:]}"
    if strat == "hash":
        return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]
    return "***REDACTED***"


def sanitize_result_rows(
    cols: list[str],
    rows: list[Any],
    *,
    pii: PIISpec | None = None,
    tables: set[str] | None = None,
) -> tuple[list[list[Any]], list[str]]:
    """Belt-and-suspenders post-execution PII sanitizer for blocked & masked columns."""
    spec = pii if pii is not None else _active_pii()
    blocked: set[str] = set(spec.blocked_for(None))
    masked: dict[str, str] = dict(spec.masked_for(None))
    for tbl in tables or ():
        blocked.update(spec.blocked_for(tbl))
        masked.update(spec.masked_for(tbl))

    if not blocked and not masked:
        return [list(r) for r in rows], []

    col_actions: dict[int, tuple[str, str]] = {}
    masked_col_names: list[str] = []
    for idx, col_name in enumerate(cols):
        low = col_name.lower()
        if low in blocked:
            col_actions[idx] = ("block", "redact")
            masked_col_names.append(col_name)
        elif low in masked:
            col_actions[idx] = ("mask", masked[low])
            masked_col_names.append(col_name)

    if not col_actions:
        return [list(r) for r in rows], []

    sanitized: list[list[Any]] = []
    for row in rows:
        out_row = list(row)
        for idx, (mode, strategy) in col_actions.items():
            if idx < len(out_row):
                out_row[idx] = "[BLOCKED]" if mode == "block" else mask_pii_value(
                    out_row[idx], strategy
                )
        sanitized.append(out_row)
    return sanitized, masked_col_names


def _extract_tables_and_aliases(tree: exp.Expression) -> tuple[set[str], dict[str, str]]:
    """Return (referenced_table_names, alias_to_table_name) in lowercase."""
    tables: set[str] = set()
    alias_map: dict[str, str] = {}
    for tbl in tree.find_all(exp.Table):
        tname = (tbl.name or "").strip().lower()
        if not tname:
            continue
        tables.add(tname)
        alias_map[tname] = tname
        if tbl.alias:
            alias_map[tbl.alias.strip().lower()] = tname
    return tables, alias_map


def validate(
    sql: str,
    *,
    allowed_schema: str | None = None,
    layer: SemanticLayer | None = None,
) -> str:
    """Return a normalized single SELECT/WITH/UNION statement or raise UnsafeQuery."""
    schema = (allowed_schema or get_allowed_schema(layer)).lower()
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

    pii = _active_pii(layer)
    ref_tables, alias_map = _extract_tables_and_aliases(tree)

    # Layer 2b: Column-level PII AST firewall (explicit column refs)
    if pii.blocked_columns:
        global_blocked = pii.blocked_for(None)
        for col in tree.find_all(exp.Column):
            col_name = (col.name or "").strip().lower()
            if not col_name:
                continue
            qual = (col.table or "").strip().lower()
            if qual:
                target_tbl = alias_map.get(qual, qual)
                if col_name in pii.blocked_for(target_tbl):
                    raise UnsafeQuery(
                        f"Column '{target_tbl}.{col_name}' is blocked by PII policy."
                    )
            else:
                if col_name in global_blocked:
                    raise UnsafeQuery(f"Column '{col_name}' is blocked by PII policy.")
                for tbl in ref_tables:
                    if col_name in pii.blocked_for(tbl):
                        raise UnsafeQuery(
                            f"Column '{tbl}.{col_name}' is blocked by PII policy."
                        )

        # Reject SELECT * / SELECT alias.* when targeting any table with table-specific PII blocks
        for star in tree.find_all(exp.Star):
            parent = star.parent
            if isinstance(parent, exp.AggFunc):
                continue
            # Qualified table.* appears as exp.Column(this=exp.Star(), table=alias)
            if isinstance(parent, exp.Column) and parent.table:
                qual = parent.table.strip().lower()
                target_tbl = alias_map.get(qual, qual)
                if pii.table_specific_blocked(target_tbl):
                    raise UnsafeQuery(
                        f"SELECT * is blocked on table '{target_tbl}' because it contains "
                        "restricted PII columns. Select explicit non-PII columns instead."
                    )
            else:
                for tbl in sorted(ref_tables):
                    if pii.table_specific_blocked(tbl):
                        raise UnsafeQuery(
                            f"SELECT * is blocked on table '{tbl}' because it contains "
                            "restricted PII columns. Select explicit non-PII columns instead."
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


def _format_approx_rows(rows: int) -> str:
    if rows >= 1_000_000:
        return f"~{rows / 1_000_000:.1f}M rows"
    if rows >= 1_000:
        return f"~{rows / 1_000:.1f}K rows"
    return f"~{rows} rows"


def _walk_plan_nodes(node: dict[str, Any]):
    """Yield every node in a Postgres EXPLAIN (FORMAT JSON) plan tree."""
    yield node
    for child in node.get("Plans") or ():
        if isinstance(child, dict):
            yield from _walk_plan_nodes(child)


def _extract_predicate_columns(tree: exp.Expression) -> set[str]:
    """Return lowercase column names referenced inside WHERE or JOIN ON predicates."""
    cols: set[str] = set()
    for where in tree.find_all(exp.Where):
        for col in where.find_all(exp.Column):
            if col.name:
                cols.add(col.name.strip().lower())
    for join in tree.find_all(exp.Join):
        on_clause = join.args.get("on")
        if on_clause is not None:
            for col in on_clause.find_all(exp.Column):
                if col.name:
                    cols.add(col.name.strip().lower())
    return cols


def _build_rewrite_hint(
    tables: list[str],
    *,
    layer: SemanticLayer | None = None,
    table_metadata: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Compose actionable rewrite hints (indexes, partition keys, rollups) for Tier-2 retry."""
    sem = _active_layer(layer)
    meta = table_metadata if table_metadata is not None else _table_meta_cache.get(
        get_allowed_schema(sem), {}
    )
    hints: list[str] = []
    seen_rollups: list[str] = []

    for tbl in tables:
        low = tbl.lower()
        tinfo = meta.get(low) or {}
        part_key = str(tinfo.get("part_key") or "").strip()
        if part_key:
            hints.append(f"filter on partition key {part_key} of '{low}'")
        idx_cols = str(tinfo.get("index_cols") or "").strip()
        if idx_cols:
            hints.append(f"filter on indexed column(s) [{idx_cols}] of '{low}'")
        if sem is not None:
            guard = sem.table_guards.get(low)
            if guard and guard.required_filter_columns:
                req = ", ".join(guard.required_filter_columns)
                hints.append(f"include a WHERE filter on [{req}] for '{low}'")
            for rollup in sem.rollups_for_table(low):
                qname = f"{sem.schema}.{rollup.view}"
                if qname not in seen_rollups:
                    seen_rollups.append(qname)

    if seen_rollups:
        hints.append(f"query pre-aggregated rollup(s): {', '.join(seen_rollups)}")
    if not hints:
        return "Tip: Add a selective WHERE filter on an indexed column, reduce join scope, or aggregate in SQL."
    return "Tip: " + "; or ".join(hints) + "."


def check_required_table_filters(
    sql: str,
    *,
    layer: SemanticLayer | None = None,
    table_metadata: dict[str, dict[str, Any]] | None = None,
) -> str | None:
    """Return an actionable error message if a query omits required filter columns on guarded tables."""
    sem = _active_layer(layer)
    if sem is None or not sem.table_guards:
        return None
    try:
        tree = sqlglot.parse_one(sql, read="postgres")
    except sqlglot.errors.ParseError:
        return None

    ref_tables, _ = _extract_tables_and_aliases(tree)
    rollup_views = {r.view.lower() for r in sem.rollups.values()}
    # If query exclusively uses rollup views, bypass base-table guards.
    if ref_tables and ref_tables <= rollup_views:
        return None

    pred_cols = _extract_predicate_columns(tree)
    for tbl in sorted(ref_tables):
        guard = sem.table_guards.get(tbl)
        if not guard or not guard.required_filter_columns:
            continue
        if not any(req in pred_cols for req in guard.required_filter_columns):
            req_str = ", ".join(guard.required_filter_columns)
            hint = _build_rewrite_hint([tbl], layer=sem, table_metadata=table_metadata)
            return (
                f"Query on large table '{tbl}' requires a WHERE filter on one of "
                f"[{req_str}]. {hint}"
            )
    return None


def analyze_explain_plan(
    explain_rows: list,
    *,
    max_cost: float | None = None,
    max_seq_scan_rows: int | None = None,
    layer: SemanticLayer | None = None,
    table_metadata: dict[str, dict[str, Any]] | None = None,
) -> str | None:
    """Inspect full Postgres EXPLAIN (FORMAT JSON) plan tree for cost and large Seq Scans.

    Returns None when the plan is safe, or an actionable error message when blocked.
    """
    if not explain_rows or not explain_rows[0]:
        return None
    raw = explain_rows[0][0]
    try:
        data = json.loads(raw) if isinstance(raw, str) else raw
        root = data[0]["Plan"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None

    sem = _active_layer(layer)
    cost_limit = MAX_QUERY_COST if max_cost is None else max_cost
    seq_limit = MAX_SEQ_SCAN_ROWS if max_seq_scan_rows is None else max_seq_scan_rows
    rollup_views = {r.view.lower() for r in sem.rollups.values()} if sem else set()

    total_cost = float(root.get("Total Cost", 0.0) or 0.0)
    seq_scans: list[tuple[str, int]] = []
    worst_seq_tables: list[str] = []

    for node in _walk_plan_nodes(root):
        if node.get("Node Type") == "Seq Scan":
            rel = str(node.get("Relation Name") or "").strip().lower()
            plan_rows = int(float(node.get("Plan Rows", 0) or 0))
            if rel:
                seq_scans.append((rel, plan_rows))
                if rel in rollup_views:
                    continue
                eff_limit = seq_limit
                if sem is not None and rel in sem.table_guards:
                    tbl_override = sem.table_guards[rel].max_seq_scan_rows
                    if tbl_override is not None:
                        eff_limit = tbl_override
                if eff_limit > 0 and plan_rows > eff_limit:
                    worst_seq_tables.append(rel)

    if worst_seq_tables:
        rel_name, row_est = max(
            ((r, n) for r, n in seq_scans if r in worst_seq_tables), key=lambda x: x[1]
        )
        hint = _build_rewrite_hint(
            list(dict.fromkeys(worst_seq_tables)), layer=sem, table_metadata=table_metadata
        )
        return (
            f"Query blocked: full Seq Scan on '{rel_name}' estimated at "
            f"{row_est:,} rows (limit {seq_limit:,}). {hint}"
        )

    if cost_limit > 0 and total_cost > cost_limit:
        scanned_tables = list(dict.fromkeys(r for r, _ in seq_scans if r not in rollup_views))
        bottleneck = ""
        if seq_scans:
            top_rel, top_rows = max(seq_scans, key=lambda x: x[1])
            bottleneck = f" (bottleneck: Seq Scan on '{top_rel}' {_format_approx_rows(top_rows)})"
        hint = _build_rewrite_hint(scanned_tables, layer=sem, table_metadata=table_metadata)
        return (
            f"Estimated query cost {total_cost:.1f} exceeds limit {cost_limit:.1f}"
            f"{bottleneck}. {hint}"
        )

    return None


def _configure_connection(conn: psycopg.Connection) -> None:
    """Configure each pooled analyst connection as read-only with safe analytical timeouts."""
    conn.read_only = True
    with conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = {int(TIMEOUT_MS)}")
        if ANALYST_IDLE_IN_TX_TIMEOUT_MS > 0:
            cur.execute(
                f"SET idle_in_transaction_session_timeout = {int(ANALYST_IDLE_IN_TX_TIMEOUT_MS)}"
            )
        if ANALYST_WORK_MEM and _WORK_MEM_RE.match(ANALYST_WORK_MEM):
            cur.execute(f"SET work_mem = '{ANALYST_WORK_MEM}'")
        if ANALYST_APPLICATION_NAME and _APP_NAME_RE.match(ANALYST_APPLICATION_NAME):
            cur.execute(f"SET application_name = '{ANALYST_APPLICATION_NAME}'")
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
                timeout=10.0,
                max_lifetime=1800,
                max_idle=120,
                kwargs={
                    "connect_timeout": 5,
                    "keepalives": 1,
                    "keepalives_idle": 30,
                    "keepalives_interval": 10,
                    "keepalives_count": 3,
                },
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
                if (MAX_QUERY_COST > 0 or MAX_SEQ_SCAN_ROWS > 0) and query.startswith(
                    "SELECT * FROM ("
                ):
                    cur.execute(f"EXPLAIN (FORMAT JSON) {query}", params)
                    violation = analyze_explain_plan(cur.fetchall())
                    if violation is not None:
                        raise UnsafeQuery(violation)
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
    """List tables, partitioned tables, views, and materialized views with approx row counts."""
    schema = get_allowed_schema()
    kind_map = {
        "r": "table",
        "p": "partitioned_table",
        "m": "materialized_view",
        "v": "view",
    }
    try:
        _cols, rows = _fetch(
            """SELECT c.relname,
                      coalesce(obj_description(c.oid), ''),
                      c.relkind::text,
                      GREATEST(COALESCE(c.reltuples, 0)::bigint, 0)
               FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
               WHERE n.nspname = %s
                 AND c.relkind IN ('r', 'p', 'm', 'v')
                 AND NOT c.relispartition
               ORDER BY 1""",
            (schema,),
        )
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    out = []
    for r in rows:
        item: dict[str, Any] = {"table": r[0], "description": r[1]}
        if len(r) >= 4:
            item["kind"] = kind_map.get(str(r[2]), "table")
            item["approx_rows"] = int(r[3] or 0)
        out.append(item)
    return json.dumps(out)


def describe_table(table: str) -> str:
    """Describe columns (name, type, nullable) of a table, view, or materialized view."""
    schema = get_allowed_schema()
    pii = _active_pii()
    blocked = pii.blocked_for(table)
    masked = pii.masked_for(table)
    try:
        _cols, rows = _fetch(
            """SELECT a.attname::text AS column_name,
                      format_type(a.atttypid, a.atttypmod) AS data_type,
                      CASE WHEN a.attnotnull THEN 'NO' ELSE 'YES' END AS is_nullable
               FROM pg_attribute a
               JOIN pg_class c ON c.oid = a.attrelid
               JOIN pg_namespace n ON n.oid = c.relnamespace
               WHERE n.nspname = %s
                 AND c.relname = %s
                 AND c.relkind IN ('r', 'p', 'm', 'v')
                 AND a.attnum > 0
                 AND NOT a.attisdropped
               ORDER BY a.attnum""",
            (schema, table),
        )
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    if not rows:
        return f"Unknown table '{table}'. Call list_tables first."
    out = []
    for r in rows:
        col_name = str(r[0])
        if col_name.lower() in blocked:
            continue
        item: dict[str, Any] = {"column": col_name, "type": r[1], "nullable": r[2]}
        if col_name.lower() in masked:
            item["masked"] = True
        out.append(item)
    return json.dumps(out)


def run_query(sql: str) -> str:
    """Run ONE read-only SELECT (Postgres dialect) against the allowed schema.
    Results are capped at MAX_ROWS rows. Call describe_table first to check column names."""
    try:
        clean = validate(sql)
    except UnsafeQuery as e:
        return f"ERROR: {e}"
    filter_err = check_required_table_filters(clean)
    if filter_err is not None:
        return f"ERROR: {filter_err}"
    hit = _cache.get(clean, ttl=TTL)
    if hit is not None:
        return hit[1]
    try:
        cols, rows = _fetch(f"SELECT * FROM ({clean}) AS _q LIMIT {MAX_ROWS}")
    except UnsafeQuery as e:
        return f"ERROR: {e}"
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"
    ref_tables, _ = _extract_tables_and_aliases(sqlglot.parse_one(clean, read="postgres"))
    safe_rows, masked_cols = sanitize_result_rows(cols, rows, tables=ref_tables)
    payload: dict[str, Any] = {
        "columns": cols,
        "rows": safe_rows,
        "row_count": len(safe_rows),
        "truncated": len(safe_rows) >= MAX_ROWS,
    }
    if masked_cols:
        payload["pii_masked_columns"] = masked_cols
    out = json.dumps(payload, default=str)
    _cache.set(clean, out)
    return out


def schema_resource() -> str:
    """Scale-aware schema: tables, MVs, columns, row counts, indexes, and partition keys."""
    schema_name = get_allowed_schema()
    cache_key = f"schema://main:{schema_name}"
    now = time.monotonic()
    hit = _resource_cache.get(cache_key)
    if hit and now - hit[0] < RESOURCE_TTL:
        return hit[1]
    pii = _active_pii()
    try:
        _cols, rows = _fetch(
            """WITH rels AS (
                   SELECT c.oid,
                          c.relname::text AS relname,
                          c.relkind::text AS relkind,
                          GREATEST(COALESCE(c.reltuples, 0)::bigint, 0) AS approx_rows,
                          COALESCE(pg_get_partkeydef(c.oid), '') AS part_key,
                          COALESCE(
                              (SELECT string_agg(DISTINCT ia.attname, ', ' ORDER BY ia.attname)
                               FROM pg_index ix
                               JOIN pg_attribute ia
                                 ON ia.attrelid = c.oid
                                AND ia.attnum = ANY(ix.indkey)
                                AND ia.attnum > 0
                               WHERE ix.indrelid = c.oid
                                 AND ix.indisvalid),
                              ''
                          ) AS index_cols
                   FROM pg_class c
                   JOIN pg_namespace n ON n.oid = c.relnamespace
                   WHERE n.nspname = %s
                     AND c.relkind IN ('r', 'p', 'm', 'v')
                     AND NOT c.relispartition
               ),
               std_cols AS (
                   SELECT table_name::text AS table_name,
                          column_name::text AS column_name,
                          data_type::text AS data_type,
                          ordinal_position::int AS ordinal_position
                   FROM information_schema.columns
                   WHERE table_schema = %s
               ),
               mv_cols AS (
                   SELECT r.relname AS table_name,
                          a.attname::text AS column_name,
                          format_type(a.atttypid, a.atttypmod) AS data_type,
                          a.attnum::int AS ordinal_position
                   FROM rels r
                   JOIN pg_attribute a ON a.attrelid = r.oid
                   WHERE r.relkind = 'm'
                     AND a.attnum > 0
                     AND NOT a.attisdropped
               ),
               all_cols AS (
                   SELECT * FROM std_cols
                   UNION ALL
                   SELECT * FROM mv_cols
               )
               SELECT ac.table_name,
                      ac.column_name,
                      ac.data_type,
                      r.relkind,
                      r.approx_rows,
                      r.part_key,
                      r.index_cols
               FROM all_cols ac
               JOIN rels r ON r.relname = ac.table_name
               ORDER BY ac.table_name, ac.ordinal_position""",
            (schema_name, schema_name),
            limit=10_000,
        )
    except psycopg.Error as e:
        return f"ERROR: {str(e).splitlines()[0]}"

    schema_cols: dict[str, list[str]] = {}
    meta_by_table: dict[str, dict[str, Any]] = {}
    for row in rows:
        t_str, c_str, d_str = str(row[0]), str(row[1]), str(row[2])
        if len(row) >= 7 and t_str.lower() not in meta_by_table:
            meta_by_table[t_str.lower()] = {
                "relkind": str(row[3] or "r"),
                "approx_rows": int(row[4] or 0),
                "part_key": str(row[5] or ""),
                "index_cols": str(row[6] or ""),
            }
        if c_str.lower() in pii.blocked_for(t_str):
            continue
        suffix = " [masked]" if c_str.lower() in pii.masked_for(t_str) else ""
        schema_cols.setdefault(t_str, []).append(f"{c_str} {d_str}{suffix}")

    if meta_by_table:
        _table_meta_cache[schema_name] = meta_by_table

    lines: list[str] = []
    for t_name, col_list in schema_cols.items():
        meta = meta_by_table.get(t_name.lower())
        if meta:
            tags: list[str] = []
            if meta["relkind"] == "m":
                tags.append("materialized_view")
            elif meta["relkind"] == "p":
                tags.append("partitioned")
            elif meta["relkind"] == "v":
                tags.append("view")
            tags.append(_format_approx_rows(meta["approx_rows"]))
            if meta["part_key"]:
                tags.append(f"part: {meta['part_key']}")
            if meta["index_cols"]:
                tags.append(f"idx: {meta['index_cols']}")
            lines.append(f"{t_name} [{' | '.join(tags)}]({', '.join(col_list)})")
        else:
            lines.append(f"{t_name}({', '.join(col_list)})")

    out = "\n".join(lines)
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
    async def _list_tables_tool() -> str:
        return await asyncio.to_thread(list_tables)

    async def _describe_table_tool(table: str) -> str:
        return await asyncio.to_thread(describe_table, table)

    async def _run_query_tool(sql: str) -> str:
        return await asyncio.to_thread(run_query, sql)

    async def _schema_resource_async() -> str:
        return await asyncio.to_thread(schema_resource)

    async def _watermark_resource_async() -> str:
        return await asyncio.to_thread(watermark_resource)

    server.tool(name="list_tables", description=list_tables.__doc__)(_list_tables_tool)
    server.tool(name="describe_table", description=describe_table.__doc__)(_describe_table_tool)
    server.tool(name="run_query", description=run_query.__doc__)(_run_query_tool)
    server.resource("schema://main", name="schema_resource", description=schema_resource.__doc__)(
        _schema_resource_async
    )
    server.resource(
        "schema://watermark", name="watermark_resource", description=watermark_resource.__doc__
    )(_watermark_resource_async)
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
