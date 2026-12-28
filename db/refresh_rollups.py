"""Refresh PostgreSQL Materialized View rollups safely with CONCURRENTLY fallback.

Usage:
    python -m db.refresh_rollups
    python -m db.refresh_rollups --schema shop --views mv_daily_sales_summary mv_customer_revenue
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass

import psycopg
from dotenv import load_dotenv

load_dotenv()

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class RefreshResult:
    view: str
    concurrent: bool
    elapsed_ms: float
    ok: bool
    error: str | None = None


def _validate_ident(name: str, kind: str) -> str:
    cleaned = (name or "").strip()
    if not cleaned or not _IDENT_RE.match(cleaned):
        raise ValueError(f"Invalid SQL {kind} identifier: {name!r}")
    return cleaned


def build_refresh_sql(schema: str, view: str, *, concurrently: bool = True) -> str:
    """Return a validated REFRESH MATERIALIZED VIEW SQL statement."""
    s = _validate_ident(schema, "schema")
    v = _validate_ident(view, "view")
    mode = "CONCURRENTLY " if concurrently else ""
    return f"REFRESH MATERIALIZED VIEW {mode}{s}.{v}"


def build_analyze_sql(schema: str, view: str) -> str:
    """Return a validated ANALYZE SQL statement for a materialized view."""
    s = _validate_ident(schema, "schema")
    v = _validate_ident(view, "view")
    return f"ANALYZE {s}.{v}"


def configured_rollup_views(semantic_layer_path: str | None = None) -> tuple[str, list[str]]:
    """Return (schema, [view_names]) from semantic_layer.yaml."""
    from agent.semantic_layer import load_semantic_layer

    layer = load_semantic_layer(semantic_layer_path)
    views: list[str] = []
    for rollup in layer.rollups.values():
        if rollup.view not in views:
            views.append(rollup.view)
    return layer.schema, views


def refresh_materialized_views_sync(
    dsn: str,
    schema: str,
    views: Iterable[str],
    *,
    concurrently: bool = True,
    analyze: bool = True,
    statement_timeout_ms: int = 120_000,
) -> list[RefreshResult]:
    """Synchronously refresh each materialized view, falling back if CONCURRENTLY is disallowed."""
    safe_schema = _validate_ident(schema, "schema")
    safe_views = [_validate_ident(v, "view") for v in views]
    if not safe_views:
        return []

    results: list[RefreshResult] = []
    # REFRESH MATERIALIZED VIEW CONCURRENTLY cannot run inside an open transaction block
    # alongside other DDL/DML if autocommit=False; use autocommit=True safely.
    with psycopg.connect(dsn, autocommit=True, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(f"SET statement_timeout = {int(statement_timeout_ms)}")
        for view in safe_views:
            t0 = time.perf_counter()
            used_concurrent = concurrently
            try:
                cur.execute(build_refresh_sql(safe_schema, view, concurrently=concurrently))
                if analyze:
                    cur.execute(build_analyze_sql(safe_schema, view))
                results.append(
                    RefreshResult(
                        view=f"{safe_schema}.{view}",
                        concurrent=used_concurrent,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        ok=True,
                    )
                )
            except psycopg.Error as first_exc:
                err_msg = str(first_exc).splitlines()[0]
                # If CONCURRENTLY fails (e.g., unpopulated MV or missing unique index), retry once
                if concurrently:
                    used_concurrent = False
                    try:
                        cur.execute(build_refresh_sql(safe_schema, view, concurrently=False))
                        if analyze:
                            cur.execute(build_analyze_sql(safe_schema, view))
                        results.append(
                            RefreshResult(
                                view=f"{safe_schema}.{view}",
                                concurrent=False,
                                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                                ok=True,
                            )
                        )
                        continue
                    except psycopg.Error as retry_exc:
                        err_msg = str(retry_exc).splitlines()[0]
                results.append(
                    RefreshResult(
                        view=f"{safe_schema}.{view}",
                        concurrent=used_concurrent,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                        ok=False,
                        error=err_msg,
                    )
                )
    return results


async def refresh_materialized_views_async(
    dsn: str,
    schema: str,
    views: Iterable[str],
    *,
    concurrently: bool = True,
    analyze: bool = True,
    statement_timeout_ms: int = 120_000,
) -> list[RefreshResult]:
    """Run materialized view refreshes asynchronously off the event loop."""
    import asyncio

    return await asyncio.to_thread(
        refresh_materialized_views_sync,
        dsn,
        schema,
        list(views),
        concurrently=concurrently,
        analyze=analyze,
        statement_timeout_ms=statement_timeout_ms,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refresh PostgreSQL Materialized View rollups declared in semantic_layer.yaml."
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("ADMIN_DATABASE_URL", ""),
        help="Admin Postgres connection URL (defaults to ADMIN_DATABASE_URL).",
    )
    parser.add_argument(
        "--schema",
        default="",
        help="Target schema (defaults to schema in semantic_layer.yaml).",
    )
    parser.add_argument(
        "--views",
        nargs="*",
        default=None,
        help="Explicit materialized view names to refresh (defaults to rollups in YAML).",
    )
    parser.add_argument(
        "--no-concurrent",
        action="store_true",
        help="Use blocking REFRESH MATERIALIZED VIEW instead of CONCURRENTLY.",
    )
    parser.add_argument(
        "--no-analyze",
        action="store_true",
        help="Skip running ANALYZE after each refresh.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned REFRESH SQL statements without connecting to Postgres.",
    )
    args = parser.parse_args(argv)

    default_schema, default_views = configured_rollup_views()
    schema = (args.schema or default_schema).strip()
    views = list(args.views) if args.views is not None else default_views
    if not views:
        print("No rollup materialized views configured.", file=sys.stderr)
        return 0

    concurrently = not args.no_concurrent
    if args.dry_run:
        for view in views:
            print(build_refresh_sql(schema, view, concurrently=concurrently) + ";")
            if not args.no_analyze:
                print(build_analyze_sql(schema, view) + ";")
        return 0

    if not args.database_url:
        print(
            "ERROR: Provide --database-url or set ADMIN_DATABASE_URL.",
            file=sys.stderr,
        )
        return 1

    results = refresh_materialized_views_sync(
        args.database_url,
        schema,
        views,
        concurrently=concurrently,
        analyze=not args.no_analyze,
    )
    failed = 0
    for r in results:
        mode = "CONCURRENTLY" if r.concurrent else "STANDARD"
        if r.ok:
            print(f"[OK] {r.view} ({mode}) in {r.elapsed_ms:.1f} ms")
        else:
            failed += 1
            print(f"[ERR] {r.view} ({mode}): {r.error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
