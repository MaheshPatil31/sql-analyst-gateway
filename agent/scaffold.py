"""1-command semantic_layer.yaml scaffolder for any PostgreSQL schema.

Usage:
    python -m agent.scaffold --schema shop --out my_semantic_layer.yaml
    python -m agent.scaffold --schema billing --sample-values --out billing.yaml
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psycopg
import yaml
from dotenv import load_dotenv

from agent.semantic_layer import parse_semantic_layer

load_dotenv()

_NUMERIC_TYPES = frozenset(
    {
        "smallint",
        "integer",
        "bigint",
        "numeric",
        "decimal",
        "real",
        "double precision",
        "money",
    }
)
_TEXT_TYPES = frozenset({"text", "character varying", "varchar", "character", "char", "USER-DEFINED"})
_DATE_TYPES = frozenset(
    {
        "date",
        "timestamp without time zone",
        "timestamp with time zone",
        "timestamp",
        "timestamptz",
    }
)

_BLOCKED_PII_PATTERNS = (
    "password",
    "passwd",
    "secret",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "auth_token",
    "ssn",
    "social_security",
    "tax_id",
    "credit_card",
    "card_number",
    "cvv",
    "bank_account",
    "iban",
    "routing_number",
    "private_key",
)

_MASKED_PII_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("email", "e_mail"), "email"),
    (("phone", "mobile", "telephone", "ip_address", "ip_addr"), "last4"),
    (("address", "street", "birth_date", "date_of_birth", "dob"), "redact"),
)

_DIMENSION_HINTS = frozenset(
    {
        "status",
        "state",
        "country",
        "region",
        "category",
        "type",
        "plan",
        "tier",
        "priority",
        "channel",
        "currency",
        "segment",
        "department",
        "role",
        "source",
    }
)

_LABEL_COLUMN_HINTS = ("name", "title", "label", "slug", "display_name", "code")

_METRIC_COLUMN_HINTS = (
    "revenue",
    "amount",
    "total",
    "price",
    "cost",
    "mrr",
    "arr",
    "balance",
    "fee",
    "quantity",
    "qty",
    "units",
    "spend",
    "profit",
    "payout",
    "subtotal",
)


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    data_type: str
    is_nullable: bool = True
    is_primary_key: bool = False
    distinct_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForeignKeyInfo:
    from_table: str
    from_column: str
    to_table: str
    to_column: str


@dataclass(frozen=True)
class TableInfo:
    name: str
    columns: tuple[ColumnInfo, ...]
    kind: str = "table"
    approx_rows: int = 0
    partition_key: str = ""


@dataclass(frozen=True)
class SchemaSnapshot:
    schema: str
    tables: tuple[TableInfo, ...]
    foreign_keys: tuple[ForeignKeyInfo, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


def _singularize(word: str) -> str:
    low = word.lower()
    if low.endswith("ies") and len(low) > 3:
        return low[:-3] + "y"
    if low.endswith(("ses", "xes", "ches", "shes")) and len(low) > 4:
        return low[:-2]
    if low.endswith("s") and not low.endswith("ss") and len(low) > 2:
        return low[:-1]
    return low


def _pluralize(word: str) -> str:
    low = word.lower()
    if low.endswith("s"):
        return low
    if low.endswith("y") and len(low) > 2 and low[-2] not in "aeiou":
        return low[:-1] + "ies"
    return low + "s"


def _make_alias(table: str, used: set[str]) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", table.lower()) if p]
    base = "".join(p[0] for p in parts) if len(parts) > 1 else (parts[0][0] if parts else "t")
    if base not in used:
        used.add(base)
        return base
    if parts and len(parts[0]) >= 2 and parts[0][:2] not in used:
        cand = parts[0][:2]
        used.add(cand)
        return cand
    n = 2
    while f"{base}{n}" in used:
        n += 1
    cand = f"{base}{n}"
    used.add(cand)
    return cand


def classify_pii_column(col_name: str) -> tuple[str | None, str | None]:
    """Return ('blocked', None), ('masked', strategy), or (None, None) for a column name."""
    low = col_name.lower()
    for pat in _BLOCKED_PII_PATTERNS:
        if pat in low:
            return "blocked", None
    for patterns, strategy in _MASKED_PII_RULES:
        if any(pat in low for pat in patterns):
            return "masked", strategy
    return None, None


_SAMPLE_FALLBACK_MAX_ROWS = 50_000


def parse_pg_mcv_array(raw: Any, max_distinct: int = 20) -> tuple[str, ...]:
    """Extract distinct string values from Postgres pg_stats.most_common_vals::text[]."""
    if not raw:
        return ()
    if isinstance(raw, (list, tuple)):
        vals = [str(v).strip() for v in raw if v is not None and str(v).strip()]
        return tuple(vals[:max_distinct]) if 1 <= len(vals) <= max_distinct else ()
    text = str(raw).strip()
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1]
        if not inner:
            return ()
        vals = [part.strip().strip('"') for part in inner.split(",") if part.strip()]
        return tuple(vals[:max_distinct]) if 1 <= len(vals) <= max_distinct else ()
    return ()


def introspect_postgres_schema(
    dsn: str,
    schema: str,
    *,
    sample_values: bool = False,
    max_distinct: int = 20,
    timeout_ms: int = 5000,
) -> SchemaSnapshot:
    """Introspect tables, partitioned tables, MVs, PKs, FKs, and O(1) pg_stats values."""
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", schema):
        raise ValueError(f"Invalid Postgres schema identifier: {schema!r}")

    relkind_labels = {"r": "table", "p": "partitioned_table", "m": "materialized_view"}

    with psycopg.connect(dsn) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = {int(timeout_ms)}")

            # Discover tables, partitioned parents (excluding child leaf partitions), and MVs
            cur.execute(
                """SELECT c.relname,
                          c.relkind,
                          GREATEST(COALESCE(c.reltuples, 0)::bigint, 0) AS approx_rows,
                          COALESCE(pg_get_partkeydef(c.oid), '') AS part_key
                   FROM pg_class c
                   JOIN pg_namespace n ON n.oid = c.relnamespace
                   WHERE n.nspname = %s
                     AND c.relkind IN ('r', 'p', 'm')
                     AND NOT c.relispartition
                   ORDER BY c.relname""",
                (schema,),
            )
            rel_meta: dict[str, tuple[str, int, str]] = {
                str(name): (relkind_labels.get(str(kind), "table"), int(rows or 0), str(pkey or ""))
                for name, kind, rows, pkey in cur.fetchall()
            }

            # Read columns from pg_attribute so partitioned tables AND MVs are included
            cur.execute(
                """SELECT c.relname,
                          a.attname,
                          format_type(a.atttypid, a.atttypmod) AS data_type,
                          NOT a.attnotnull AS is_nullable
                   FROM pg_attribute a
                   JOIN pg_class c ON c.oid = a.attrelid
                   JOIN pg_namespace n ON n.oid = c.relnamespace
                   WHERE n.nspname = %s
                     AND c.relkind IN ('r', 'p', 'm')
                     AND NOT c.relispartition
                     AND a.attnum > 0
                     AND NOT a.attisdropped
                   ORDER BY c.relname, a.attnum""",
                (schema,),
            )
            col_rows = cur.fetchall()

            cur.execute(
                """SELECT tc.table_name, kcu.column_name
                   FROM information_schema.table_constraints tc
                   JOIN information_schema.key_column_usage kcu
                     ON tc.constraint_name = kcu.constraint_name
                    AND tc.table_schema = kcu.table_schema
                   WHERE tc.table_schema = %s AND tc.constraint_type = 'PRIMARY KEY'""",
                (schema,),
            )
            pk_set = {(str(t), str(c)) for t, c in cur.fetchall()}

            cur.execute(
                """SELECT kcu.table_name, kcu.column_name,
                          ccu.table_name AS foreign_table,
                          ccu.column_name AS foreign_column
                   FROM information_schema.table_constraints tc
                   JOIN information_schema.key_column_usage kcu
                     ON tc.constraint_name = kcu.constraint_name
                    AND tc.table_schema = kcu.table_schema
                   JOIN information_schema.constraint_column_usage ccu
                     ON ccu.constraint_name = tc.constraint_name
                    AND ccu.table_schema = tc.table_schema
                   WHERE tc.table_schema = %s AND tc.constraint_type = 'FOREIGN KEY'
                   ORDER BY kcu.table_name, kcu.column_name""",
                (schema,),
            )
            fks = tuple(
                ForeignKeyInfo(
                    from_table=str(ft),
                    from_column=str(fc),
                    to_table=str(tt),
                    to_column=str(tc_),
                )
                for ft, fc, tt, tc_ in cur.fetchall()
            )

            # O(1) schema-wide pg_stats lookup (0 table pages scanned)
            pg_stats_mcv: dict[tuple[str, str], tuple[str, ...]] = {}
            if sample_values:
                try:
                    cur.execute(
                        """SELECT tablename, attname, most_common_vals::text[], n_distinct
                           FROM pg_stats
                           WHERE schemaname = %s
                             AND most_common_vals IS NOT NULL""",
                        (schema,),
                    )
                    for st_tbl, st_col, mcv, n_dist in cur.fetchall():
                        # Only accept low-cardinality columns (positive n_distinct <= max_distinct)
                        if n_dist is not None and float(n_dist) > max_distinct:
                            continue
                        parsed = parse_pg_mcv_array(mcv, max_distinct=max_distinct)
                        if parsed:
                            pg_stats_mcv[(str(st_tbl), str(st_col))] = parsed
                except psycopg.Error:
                    conn.rollback()
                    cur.execute(f"SET statement_timeout = {int(timeout_ms)}")

            by_table: dict[str, list[ColumnInfo]] = {}
            for tbl, col, dtype, nullable in col_rows:
                t_name, c_name, d_type = str(tbl), str(col), str(dtype).lower()
                pii_kind, _ = classify_pii_column(c_name)
                distinct_vals: tuple[str, ...] = ()
                if (
                    sample_values
                    and pii_kind is None
                    and (d_type in _TEXT_TYPES or d_type.startswith("character"))
                    and not c_name.lower().endswith("_id")
                    and c_name.lower() not in _LABEL_COLUMN_HINTS
                ):
                    if (t_name, c_name) in pg_stats_mcv:
                        distinct_vals = pg_stats_mcv[(t_name, c_name)]
                    else:
                        kind, approx_rows, _ = rel_meta.get(t_name, ("table", 0, ""))
                        try:
                            if approx_rows > _SAMPLE_FALLBACK_MAX_ROWS and kind == "table":
                                cur.execute(
                                    f'SELECT DISTINCT "{c_name}"::text '
                                    f'FROM "{schema}"."{t_name}" TABLESAMPLE SYSTEM (1) '
                                    f'WHERE "{c_name}" IS NOT NULL '
                                    f"ORDER BY 1 LIMIT %s",
                                    (max_distinct + 1,),
                                )
                            elif approx_rows <= _SAMPLE_FALLBACK_MAX_ROWS:
                                cur.execute(
                                    f'SELECT DISTINCT "{c_name}"::text '
                                    f'FROM "{schema}"."{t_name}" '
                                    f'WHERE "{c_name}" IS NOT NULL '
                                    f"ORDER BY 1 LIMIT %s",
                                    (max_distinct + 1,),
                                )
                            else:
                                cur.execute("SELECT NULL WHERE FALSE")
                            vals = [str(r[0]) for r in cur.fetchall() if str(r[0]).strip()]
                            if 1 <= len(vals) <= max_distinct:
                                distinct_vals = tuple(vals)
                        except psycopg.Error:
                            conn.rollback()
                            cur.execute(f"SET statement_timeout = {int(timeout_ms)}")

                by_table.setdefault(t_name, []).append(
                    ColumnInfo(
                        name=c_name,
                        data_type=d_type,
                        is_nullable=bool(nullable),
                        is_primary_key=((t_name, c_name) in pk_set),
                        distinct_values=distinct_vals,
                    )
                )

    tables = tuple(
        TableInfo(
            name=t,
            columns=tuple(cols),
            kind=rel_meta.get(t, ("table", 0, ""))[0],
            approx_rows=rel_meta.get(t, ("table", 0, ""))[1],
            partition_key=rel_meta.get(t, ("table", 0, ""))[2],
        )
        for t, cols in by_table.items()
    )
    return SchemaSnapshot(schema=schema, tables=tables, foreign_keys=fks)


def build_semantic_layer_dict(snapshot: SchemaSnapshot) -> dict[str, Any]:
    """Generate a validated semantic_layer.yaml dictionary from a SchemaSnapshot."""
    if not snapshot.tables:
        raise ValueError(f"No tables found in schema '{snapshot.schema}'.")

    base_tables = [t for t in snapshot.tables if t.kind != "materialized_view"] or list(
        snapshot.tables
    )
    mv_tables = [t for t in snapshot.tables if t.kind == "materialized_view"]

    used_aliases: set[str] = set()
    aliases: dict[str, str] = {t.name: _make_alias(t.name, used_aliases) for t in base_tables}
    fk_columns = {(fk.from_table, fk.from_column) for fk in snapshot.foreign_keys}

    entities: dict[str, Any] = {}
    wm_count_tables: list[str] = []
    wm_max_columns: list[dict[str, str]] = []
    blocked_pii: dict[str, list[str]] = {
        "*": ["password", "password_hash", "ssn", "secret_key", "api_key", "credit_card"]
    }
    masked_pii: dict[str, dict[str, str]] = {}
    dimensions: dict[str, Any] = {}
    metrics: dict[str, Any] = {}
    rollups: dict[str, Any] = {}
    llm_notes: list[str] = []

    for mv in mv_tables:
        rollups[mv.name] = {
            "view": mv.name,
            "base_tables": [],
            "grain": [c.name for c in mv.columns[:4]],
            "description": f"Pre-aggregated materialized view '{mv.name}'.",
            "intents": {},
        }

    for idx, tbl in enumerate(base_tables):
        if tbl.partition_key:
            llm_notes.append(
                f"{tbl.name} is partitioned by {tbl.partition_key}; "
                "filter on the partition key for partition pruning."
            )
        wm_count_tables.append(tbl.name)
        alias = aliases[tbl.name]
        pk_cols = [c.name for c in tbl.columns if c.is_primary_key]
        id_col = pk_cols[0] if pk_cols else tbl.columns[0].name
        label_col = next(
            (c.name for c in tbl.columns if c.name.lower() in _LABEL_COLUMN_HINTS), None
        )

        sing = _singularize(tbl.name.replace("_", " "))
        plur = _pluralize(tbl.name.replace("_", " "))
        ent_spec: dict[str, Any] = {
            "table": tbl.name,
            "alias": alias,
            "id_column": id_col,
            "singular_synonyms": sorted({sing, _singularize(tbl.name)}),
            "plural_synonyms": sorted({plur, _pluralize(tbl.name)}),
            "count_intent": f"count_{tbl.name}",
            "count_alias": f"{_singularize(tbl.name)}_count",
            "count_label": f"{tbl.name.replace('_', ' ').title()} count",
            "count_priority": (idx + 1) * 10,
        }
        if label_col:
            ent_spec["label_column"] = label_col
        entities[tbl.name] = ent_spec

        # Watermark max markers (first numeric PK + first date/timestamp column)
        pk_col_info = next((c for c in tbl.columns if c.name == id_col), None)
        if pk_col_info and pk_col_info.data_type in _NUMERIC_TYPES and len(wm_max_columns) < 4:
            wm_max_columns.append(
                {
                    "table": tbl.name,
                    "column": id_col,
                    "label": f"max_{tbl.name}_{id_col}",
                    "default": "0",
                }
            )
        date_col = next((c for c in tbl.columns if c.data_type in _DATE_TYPES), None)
        if date_col and len(wm_max_columns) < 6:
            wm_max_columns.append(
                {
                    "table": tbl.name,
                    "column": date_col.name,
                    "label": f"max_{tbl.name}_{date_col.name}",
                    "cast": "text",
                    "default": "''",
                }
            )

        for col in tbl.columns:
            pii_kind, strategy = classify_pii_column(col.name)
            if pii_kind == "blocked":
                blocked_pii.setdefault(tbl.name, []).append(col.name)
                continue
            if pii_kind == "masked" and strategy:
                masked_pii.setdefault(tbl.name, {})[col.name] = strategy
                continue

            low_col = col.name.lower()
            is_id_or_fk = col.is_primary_key or (tbl.name, col.name) in fk_columns or low_col.endswith("_id")

            # Candidate dimension
            if not is_id_or_fk and col.data_type in _TEXT_TYPES and (
                low_col in _DIMENSION_HINTS or bool(col.distinct_values)
            ):
                dim_key = low_col if low_col not in dimensions else f"{tbl.name}_{low_col}"
                allowed = {
                    val: sorted({val.lower(), val.lower().replace("_", " ")})
                    for val in col.distinct_values
                }
                dim_spec: dict[str, Any] = {
                    "entity": tbl.name,
                    "column": col.name,
                    "synonyms": sorted({low_col, _pluralize(low_col)}),
                    "group_by_patterns": [low_col.replace("_", " ")],
                    "allowed_values": allowed,
                    "groupable_counts": [
                        {
                            "entity": tbl.name,
                            "intent": f"count_{tbl.name}_by_{low_col}",
                            "alias": f"{_singularize(tbl.name)}_count",
                            "label": f"{tbl.name.replace('_', ' ').title()} by {low_col}",
                        }
                    ],
                }
                if col.distinct_values:
                    llm_notes.append(
                        f"{tbl.name}.{col.name} values include: "
                        + ", ".join(repr(v) for v in col.distinct_values[:8])
                        + "."
                    )
                dimensions[dim_key] = dim_spec

            # Candidate metric
            if (
                not is_id_or_fk
                and col.data_type in _NUMERIC_TYPES
                and any(hint in low_col for hint in _METRIC_COLUMN_HINTS)
            ):
                metric_key = low_col if low_col not in metrics else f"{tbl.name}_{low_col}"
                metrics[metric_key] = {
                    "entity": tbl.name,
                    "expression": f"SUM({alias}.{col.name})",
                    "alias": f"total_{low_col}",
                    "synonyms": sorted({low_col, low_col.replace("_", " ")}),
                    "total_query": {
                        "intent": f"total_{metric_key}",
                        "alias": f"total_{low_col}",
                        "label": f"Total {low_col.replace('_', ' ')}",
                        "triggers": ["total", "sum", "overall"],
                    },
                }

    # Deduplicated FK joins
    joins: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for fk in snapshot.foreign_keys:
        if fk.from_table not in aliases or fk.to_table not in aliases:
            continue
        if fk.from_table == fk.to_table:
            continue
        pair = tuple(sorted((fk.from_table, fk.to_table)))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        joins.append(
            {
                "left": fk.to_table,
                "right": fk.from_table,
                "condition": f"{aliases[fk.from_table]}.{fk.from_column} = "
                f"{aliases[fk.to_table]}.{fk.to_column}",
            }
        )

    data: dict[str, Any] = {
        "schema": snapshot.schema,
        "llm_notes": llm_notes or [f"Primary analytics schema is '{snapshot.schema}'."],
        "watermark": {
            "mode": "fast",
            "count_tables": wm_count_tables,
            "max_columns": wm_max_columns,
        },
        "entities": entities,
        "joins": joins,
        "dimensions": dimensions,
        "metrics": metrics,
        "rankings": [],
        "rollups": rollups,
        "guardrails": {
            "blocked_tokens": [
                "delete",
                "drop",
                "update",
                "insert",
                "alter",
                "truncate",
                "create",
                "ignore",
                "override",
                "system",
                "public",
                "auth",
                "password",
            ],
            "unknown_column_tokens": [],
            "complex_tokens": [
                "never",
                "without",
                "between",
                "after",
                "before",
                "monthly",
                "average",
                "avg",
                "having",
            ],
            "complex_phrases": ["more than", "greater than", "less than"],
            "entity_id_words": [_singularize(t.name) for t in base_tables],
        },
        "pii": {
            "blocked_columns": blocked_pii,
            "masked_columns": masked_pii,
        },
    }

    # Guarantee generated config passes strict semantic_layer validation
    parse_semantic_layer(data)
    return data


def render_semantic_layer_yaml(snapshot: SchemaSnapshot) -> str:
    """Build, validate, and serialize a commented semantic_layer.yaml string."""
    data = build_semantic_layer_dict(snapshot)
    header = (
        f"# Auto-generated Semantic Layer for Postgres schema `{snapshot.schema}`\n"
        "# Generated by: python -m agent.scaffold\n"
        "# Review metrics, dimensions, and pii rules, then set SEMANTIC_LAYER_PATH to this file.\n\n"
    )
    body = yaml.safe_dump(data, sort_keys=False, allow_unicode=False, width=100)
    return header + body


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Scaffold a validated semantic_layer.yaml from any PostgreSQL schema."
    )
    parser.add_argument("--schema", required=True, help="Target Postgres schema name (e.g. shop).")
    parser.add_argument(
        "--out",
        default="",
        help="Output YAML file path (prints to stdout if omitted).",
    )
    parser.add_argument(
        "--database-url",
        default=os.environ.get("ANALYST_DATABASE_URL")
        or os.environ.get("ADMIN_DATABASE_URL")
        or "",
        help="Postgres connection URL (defaults to ANALYST_DATABASE_URL / ADMIN_DATABASE_URL).",
    )
    parser.add_argument(
        "--sample-values",
        action="store_true",
        help="Sample up to --max-distinct values on non-PII text columns to populate dimensions.",
    )
    parser.add_argument(
        "--max-distinct",
        type=int,
        default=20,
        help="Maximum distinct values to treat a sampled text column as a dimension (default: 20).",
    )
    args = parser.parse_args(argv)

    if not args.database_url:
        print(
            "ERROR: Provide --database-url or set ANALYST_DATABASE_URL / ADMIN_DATABASE_URL.",
            file=sys.stderr,
        )
        return 1

    snapshot = introspect_postgres_schema(
        args.database_url,
        args.schema,
        sample_values=args.sample_values,
        max_distinct=args.max_distinct,
    )
    rendered = render_semantic_layer_yaml(snapshot)
    data = yaml.safe_load(rendered)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(
            f"Wrote validated semantic layer to {out_path} "
            f"({len(data['entities'])} entities, {len(data['joins'])} joins, "
            f"{len(data['dimensions'])} dimensions, {len(data['metrics'])} metrics, "
            f"{sum(len(v) for v in data['pii']['blocked_columns'].values())} blocked PII rules, "
            f"{sum(len(v) for v in data['pii']['masked_columns'].values())} masked PII rules)."
        )
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
