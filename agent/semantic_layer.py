"""Declarative semantic layer loader, join graph solver, and prompt/watermark helpers."""

from __future__ import annotations

import os
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_PATH = Path(__file__).resolve().parent.parent / "semantic_layer.yaml"
_CACHE: dict[str, tuple[float, SemanticLayer]] = {}


def _validate_ident(name: str, kind: str) -> str:
    if not name or not _IDENT_RE.match(name):
        raise ValueError(f"Invalid SQL {kind} identifier in semantic layer: {name!r}")
    return name


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


@dataclass(frozen=True)
class EntitySpec:
    name: str
    table: str
    alias: str
    id_column: str = "id"
    label_column: str | None = None
    singular_synonyms: tuple[str, ...] = ()
    plural_synonyms: tuple[str, ...] = ()
    count_intent: str | None = None
    count_alias: str | None = None
    count_label: str | None = None
    count_priority: int = 100
    list_intent: str | None = None
    list_label: str | None = None

    @property
    def all_synonyms(self) -> frozenset[str]:
        return frozenset(self.singular_synonyms) | frozenset(self.plural_synonyms)


@dataclass(frozen=True)
class JoinEdge:
    left: str
    right: str
    on: str


@dataclass(frozen=True)
class DimensionSpec:
    name: str
    entity: str
    column: str
    synonyms: tuple[str, ...] = ()
    group_by_patterns: tuple[str, ...] = ()
    default_value: str | None = None
    allowed_values: dict[str, tuple[str, ...]] = field(default_factory=dict)
    distinct_list: dict[str, Any] | None = None
    groupable_counts: tuple[dict[str, Any], ...] = ()
    groupable_metrics: tuple[dict[str, Any], ...] = ()
    listable_entity: str | None = None


@dataclass(frozen=True)
class MetricSpec:
    name: str
    entity: str
    expression: str
    alias: str
    synonyms: tuple[str, ...] = ()
    default_filters: dict[str, str] = field(default_factory=dict)
    total_query: dict[str, Any] | None = None


@dataclass(frozen=True)
class PIISpec:
    blocked_columns: dict[str, frozenset[str]] = field(default_factory=dict)
    masked_columns: dict[str, dict[str, str]] = field(default_factory=dict)

    def blocked_for(self, table: str | None = None) -> frozenset[str]:
        cols = set(self.blocked_columns.get("*", ()))
        if table:
            cols.update(self.blocked_columns.get(table.lower(), ()))
        return frozenset(cols)

    def table_specific_blocked(self, table: str) -> frozenset[str]:
        return self.blocked_columns.get(table.lower(), frozenset())

    def masked_for(self, table: str | None = None) -> dict[str, str]:
        cols = dict(self.masked_columns.get("*", {}))
        if table:
            cols.update(self.masked_columns.get(table.lower(), {}))
        return cols

    def all_blocked(self) -> frozenset[str]:
        out: set[str] = set()
        for cols in self.blocked_columns.values():
            out.update(cols)
        return frozenset(out)

    def all_masked(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for mapping in self.masked_columns.values():
            out.update(mapping)
        return out


@dataclass(frozen=True)
class RollupSpec:
    name: str
    view: str
    base_tables: tuple[str, ...] = ()
    grain: tuple[str, ...] = ()
    description: str = ""
    intent_templates: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class TableGuardSpec:
    table: str
    required_filter_columns: tuple[str, ...] = ()
    recommended_rollups: tuple[str, ...] = ()
    max_seq_scan_rows: int | None = None


@dataclass(frozen=True)
class SemanticLayer:
    schema: str
    llm_notes: tuple[str, ...]
    watermark_count_tables: tuple[str, ...]
    watermark_max_columns: tuple[dict[str, str], ...]
    entities: dict[str, EntitySpec]
    joins: tuple[JoinEdge, ...]
    dimensions: dict[str, DimensionSpec]
    metrics: dict[str, MetricSpec]
    rankings: tuple[dict[str, Any], ...]
    blocked_tokens: frozenset[str]
    unknown_column_tokens: frozenset[str]
    complex_tokens: frozenset[str]
    complex_phrases: tuple[str, ...]
    entity_id_words: tuple[str, ...]
    pii: PIISpec = field(default_factory=PIISpec)
    watermark_mode: str = "fast"
    rollups: dict[str, RollupSpec] = field(default_factory=dict)
    table_guards: dict[str, TableGuardSpec] = field(default_factory=dict)

    def qualified_table(self, entity_name: str, *, include_alias: bool = True) -> str:
        ent = self.entities[entity_name]
        base = f"{self.schema}.{ent.table}"
        return f"{base} {ent.alias}" if include_alias else base

    def join_path(self, start: str, targets: list[str] | set[str]) -> list[tuple[str, str]]:
        """Return ordered list of (entity_name, join_on_clause) to connect start to all targets."""
        included = {start}
        ordered_joins: list[tuple[str, str]] = []
        adj: dict[str, list[tuple[str, str]]] = {}
        for edge in self.joins:
            adj.setdefault(edge.left, []).append((edge.right, edge.on))
            adj.setdefault(edge.right, []).append((edge.left, edge.on))

        for target in targets:
            if target in included:
                continue
            q: deque[tuple[str, list[tuple[str, str]]]] = deque((node, []) for node in included)
            visited = set(included)
            found: list[tuple[str, str]] | None = None
            while q:
                cur, path = q.popleft()
                if cur == target:
                    found = path
                    break
                for nxt, on_clause in adj.get(cur, ()):
                    if nxt in visited:
                        continue
                    visited.add(nxt)
                    q.append((nxt, [*path, (nxt, on_clause)]))
            if found is None:
                raise ValueError(
                    f"No join path between '{start}' and '{target}' in schema '{self.schema}'."
                )
            for node, on_clause in found:
                if node not in included:
                    included.add(node)
                    ordered_joins.append((node, on_clause))
        return ordered_joins

    def build_from_joins(self, base_entity: str, needed_entities: list[str] | set[str]) -> str:
        """Build `FROM schema.base alias JOIN ...` for the required entity set."""
        parts = [f"FROM {self.qualified_table(base_entity, include_alias=True)}"]
        for ent_name, on_clause in self.join_path(base_entity, needed_entities):
            parts.append(f"JOIN {self.qualified_table(ent_name, include_alias=True)} ON {on_clause}")
        return " ".join(parts)

    def build_watermark_sql(self) -> tuple[str, tuple[str, ...]]:
        """Build a safe single-row watermark SQL statement and labels from YAML config.

        In default ``fast`` mode, table row/write counters are read in O(1) time from
        ``pg_stat_user_tables`` (zero table pages scanned) instead of full-table ``COUNT(*)``.
        Set ``watermark.mode: exact`` in semantic_layer.yaml to opt into exact ``COUNT(*)``.
        """
        exprs: list[str] = []
        labels: list[str] = []
        use_exact = self.watermark_mode.strip().lower() == "exact"
        for tbl in self.watermark_count_tables:
            safe_tbl = _validate_ident(tbl, "table")
            if use_exact:
                exprs.append(f"(SELECT COUNT(*) FROM {self.schema}.{safe_tbl})")
            else:
                exprs.append(
                    "(SELECT COALESCE("
                    "(SELECT s.n_live_tup::text || ':' || s.n_tup_ins::text || ':' "
                    "|| s.n_tup_upd::text || ':' || s.n_tup_del::text "
                    "FROM pg_stat_user_tables s "
                    f"WHERE s.relid = to_regclass('{self.schema}.{safe_tbl}')), '0'))"
                )
            labels.append(safe_tbl)
        for item in self.watermark_max_columns:
            safe_tbl = _validate_ident(item["table"], "table")
            safe_col = _validate_ident(item["column"], "column")
            cast = item.get("cast", "").strip()
            cast_sql = f"::{_validate_ident(cast, 'type')}" if cast else ""
            default_expr = item.get("default", "''")
            exprs.append(
                f"(SELECT COALESCE(MAX({safe_col}){cast_sql}, {default_expr}) "
                f"FROM {self.schema}.{safe_tbl})"
            )
            labels.append(item.get("label") or f"max_{safe_tbl}_{safe_col}")
        if not exprs:
            return "SELECT 1", ("ok",)
        return "SELECT " + ", ".join(exprs), tuple(labels)

    def rollup_for_intent(self, intent: str) -> tuple[RollupSpec, str] | None:
        """Return (RollupSpec, template_sql) if a declarative rollup handles this intent."""
        for spec in self.rollups.values():
            tpl = spec.intent_templates.get(intent)
            if tpl:
                return spec, tpl
        return None

    def rollups_for_table(self, table: str) -> list[RollupSpec]:
        """Return configured rollup views that pre-aggregate the given base table."""
        low = table.strip().lower()
        out: list[RollupSpec] = []
        seen: set[str] = set()
        guard = self.table_guards.get(low)
        if guard:
            for rname in guard.recommended_rollups:
                spec = self.rollups.get(rname)
                if spec and spec.name not in seen:
                    seen.add(spec.name)
                    out.append(spec)
        for spec in self.rollups.values():
            if low in spec.base_tables and spec.name not in seen:
                seen.add(spec.name)
                out.append(spec)
        return out

    def build_llm_system_prompt(self, schema_text: str) -> str:
        """Build the Tier-2 schema-aware system prompt for this semantic layer."""
        notes = " ".join(self.llm_notes).strip()
        notes_line = f"Note: {notes} " if notes else ""
        pii_blocked = sorted(self.pii.all_blocked())
        pii_line = (
            f"Never reference restricted PII columns ({', '.join(pii_blocked)}) or SELECT * "
            "on tables with restricted columns. "
            if pii_blocked
            else ""
        )
        rollup_line = ""
        if self.rollups:
            rollup_names = ", ".join(
                f"{self.schema}.{r.view} ({', '.join(r.grain)})" if r.grain else f"{self.schema}.{r.view}"
                for r in self.rollups.values()
            )
            rollup_line = (
                f"Pre-aggregated materialized views available for fast full-history aggregations: "
                f"{rollup_names}. Prefer them over scanning huge raw fact tables when their grain "
                "matches the question. "
            )
        scale_line = (
            "For large tables, always aggregate in SQL, filter on indexed or partitioned columns, "
            "and if run_query returns an EXPLAIN guardrail error, follow its hint to rewrite the "
            "query rather than retrying the same full scan. "
        )
        return (
            f"You are a careful data analyst working on the Postgres `{self.schema}` schema.\n"
            "Here is the exact schema (do NOT waste steps calling list_tables or "
            "describe_table unless you need clarification):\n"
            f"{schema_text}\n"
            f"{notes_line}{rollup_line}{scale_line}{pii_line}"
            "Call run_query directly with a single Postgres SELECT, then answer concisely "
            "using only query results and include the final SQL."
        )

    def all_dimension_value_aliases(self) -> dict[str, dict[str, tuple[str, ...]]]:
        """Return {dimension_name: {canonical_value: (aliases...)}} for semantic guard."""
        return {name: dim.allowed_values for name, dim in self.dimensions.items()}


def parse_semantic_layer(data: dict[str, Any]) -> SemanticLayer:
    """Parse and validate a semantic layer dictionary (loaded from YAML)."""
    schema = _validate_ident(str(data.get("schema") or "shop").strip(), "schema")
    llm_notes = tuple(str(n).strip() for n in (data.get("llm_notes") or []) if str(n).strip())

    wm = data.get("watermark") or {}
    wm_mode = str(wm.get("mode") or "fast").strip().lower()
    if wm_mode not in ("fast", "exact"):
        raise ValueError(f"Invalid watermark.mode {wm_mode!r}; expected 'fast' or 'exact'.")
    wm_tables = tuple(
        _validate_ident(str(t).strip(), "table") for t in (wm.get("count_tables") or [])
    )
    wm_max: list[dict[str, str]] = []
    for entry in wm.get("max_columns") or []:
        _validate_ident(str(entry["table"]), "table")
        _validate_ident(str(entry["column"]), "column")
        wm_max.append({k: str(v) for k, v in entry.items()})

    entities: dict[str, EntitySpec] = {}
    for name, raw in (data.get("entities") or {}).items():
        table = _validate_ident(str(raw.get("table") or name), "table")
        alias = _validate_ident(str(raw.get("alias") or name[0]), "alias")
        id_col = _validate_ident(str(raw.get("id_column") or "id"), "column")
        lbl_col = raw.get("label_column")
        if lbl_col is not None:
            lbl_col = _validate_ident(str(lbl_col), "column")
        entities[name] = EntitySpec(
            name=name,
            table=table,
            alias=alias,
            id_column=id_col,
            label_column=lbl_col,
            singular_synonyms=tuple(str(s).lower() for s in (raw.get("singular_synonyms") or [])),
            plural_synonyms=tuple(str(s).lower() for s in (raw.get("plural_synonyms") or [])),
            count_intent=raw.get("count_intent"),
            count_alias=raw.get("count_alias"),
            count_label=raw.get("count_label"),
            count_priority=int(raw.get("count_priority", 100)),
            list_intent=raw.get("list_intent"),
            list_label=raw.get("list_label"),
        )

    joins = tuple(
        JoinEdge(
            left=str(j["left"]),
            right=str(j["right"]),
            on=str(j.get("condition") or j.get("on") or j[True]),
        )
        for j in (data.get("joins") or [])
    )

    dimensions: dict[str, DimensionSpec] = {}
    for name, raw in (data.get("dimensions") or {}).items():
        col = _validate_ident(str(raw.get("column") or name), "column")
        allowed: dict[str, tuple[str, ...]] = {}
        for canon, aliases in (raw.get("allowed_values") or {}).items():
            allowed[str(canon)] = tuple(str(a).lower() for a in aliases)
        dimensions[name] = DimensionSpec(
            name=name,
            entity=str(raw["entity"]),
            column=col,
            synonyms=tuple(str(s).lower() for s in (raw.get("synonyms") or [name])),
            group_by_patterns=tuple(
                str(p).lower() for p in (raw.get("group_by_patterns") or [name])
            ),
            default_value=raw.get("default_value"),
            allowed_values=allowed,
            distinct_list=raw.get("distinct_list"),
            groupable_counts=tuple(raw.get("groupable_counts") or ()),
            groupable_metrics=tuple(raw.get("groupable_metrics") or ()),
            listable_entity=raw.get("listable_entity"),
        )

    metrics: dict[str, MetricSpec] = {}
    for name, raw in (data.get("metrics") or {}).items():
        metrics[name] = MetricSpec(
            name=name,
            entity=str(raw["entity"]),
            expression=str(raw["expression"]),
            alias=_validate_ident(str(raw.get("alias") or name), "alias"),
            synonyms=tuple(str(s).lower() for s in (raw.get("synonyms") or [name])),
            default_filters={k: str(v) for k, v in (raw.get("default_filters") or {}).items()},
            total_query=raw.get("total_query"),
        )

    rankings = tuple(data.get("rankings") or ())
    guards = data.get("guardrails") or {}
    raw_pii = data.get("pii") or {}
    blocked_cols: dict[str, frozenset[str]] = {}
    for tbl_key, cols in (raw_pii.get("blocked_columns") or {}).items():
        key_norm = "*" if str(tbl_key).strip() == "*" else _validate_ident(
            str(tbl_key).strip(), "table"
        ).lower()
        blocked_cols[key_norm] = frozenset(
            _validate_ident(str(c).strip(), "column").lower() for c in (cols or []) if str(c).strip()
        )
    masked_cols: dict[str, dict[str, str]] = {}
    valid_strategies = {"redact", "email", "last4", "hash"}
    for tbl_key, col_map in (raw_pii.get("masked_columns") or {}).items():
        key_norm = "*" if str(tbl_key).strip() == "*" else _validate_ident(
            str(tbl_key).strip(), "table"
        ).lower()
        parsed_map: dict[str, str] = {}
        if isinstance(col_map, list):
            for c in col_map:
                parsed_map[_validate_ident(str(c).strip(), "column").lower()] = "redact"
        elif isinstance(col_map, dict):
            for c, strat in col_map.items():
                strat_norm = str(strat or "redact").strip().lower()
                if strat_norm not in valid_strategies:
                    raise ValueError(
                        f"Invalid PII masking strategy {strat!r} for column {c!r}; "
                        f"expected one of {sorted(valid_strategies)}."
                    )
                parsed_map[_validate_ident(str(c).strip(), "column").lower()] = strat_norm
        masked_cols[key_norm] = parsed_map

    rollups: dict[str, RollupSpec] = {}
    for r_name, raw_r in (data.get("rollups") or {}).items():
        r_key = _validate_ident(str(r_name).strip(), "rollup")
        view_name = _validate_ident(str(raw_r.get("view") or r_key).strip(), "view")
        base_tables = tuple(
            _validate_ident(str(t).strip(), "table").lower()
            for t in (raw_r.get("base_tables") or [])
        )
        grain = tuple(
            _validate_ident(str(g).strip(), "column").lower()
            for g in (raw_r.get("grain") or [])
        )
        intents = {
            str(k).strip(): str(v).strip()
            for k, v in (raw_r.get("intents") or {}).items()
            if str(k).strip() and str(v).strip()
        }
        rollups[r_key] = RollupSpec(
            name=r_key,
            view=view_name,
            base_tables=base_tables,
            grain=grain,
            description=str(raw_r.get("description") or "").strip(),
            intent_templates=intents,
        )

    table_guards: dict[str, TableGuardSpec] = {}
    for t_name, raw_g in (data.get("table_guards") or {}).items():
        safe_tbl = _validate_ident(str(t_name).strip(), "table").lower()
        req_cols = tuple(
            _validate_ident(str(c).strip(), "column").lower()
            for c in (raw_g.get("required_filter_columns") or [])
        )
        rec_rollups = tuple(
            _validate_ident(str(r).strip(), "rollup")
            for r in (raw_g.get("recommended_rollups") or [])
        )
        raw_max_rows = raw_g.get("max_seq_scan_rows")
        max_scan = int(raw_max_rows) if raw_max_rows is not None else None
        table_guards[safe_tbl] = TableGuardSpec(
            table=safe_tbl,
            required_filter_columns=req_cols,
            recommended_rollups=rec_rollups,
            max_seq_scan_rows=max_scan,
        )

    return SemanticLayer(
        schema=schema,
        llm_notes=llm_notes,
        watermark_count_tables=wm_tables,
        watermark_max_columns=tuple(wm_max),
        entities=entities,
        joins=joins,
        dimensions=dimensions,
        metrics=metrics,
        rankings=rankings,
        blocked_tokens=frozenset(str(t).lower() for t in (guards.get("blocked_tokens") or [])),
        unknown_column_tokens=frozenset(
            str(t).lower() for t in (guards.get("unknown_column_tokens") or [])
        ),
        complex_tokens=frozenset(str(t).lower() for t in (guards.get("complex_tokens") or [])),
        complex_phrases=tuple(str(p).lower() for p in (guards.get("complex_phrases") or [])),
        entity_id_words=tuple(str(w).lower() for w in (guards.get("entity_id_words") or [])),
        pii=PIISpec(blocked_columns=blocked_cols, masked_columns=masked_cols),
        watermark_mode=wm_mode,
        rollups=rollups,
        table_guards=table_guards,
    )


def load_semantic_layer(path: str | Path | None = None) -> SemanticLayer:
    """Load and mtime-cache a SemanticLayer YAML file."""
    resolved = Path(
        path or os.environ.get("SEMANTIC_LAYER_PATH", "").strip() or _DEFAULT_PATH
    ).resolve()
    key = str(resolved)
    mtime = resolved.stat().st_mtime
    cached = _CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    raw = yaml.safe_load(resolved.read_text(encoding="utf-8")) or {}
    layer = parse_semantic_layer(raw)
    _CACHE[key] = (mtime, layer)
    return layer


def clear_semantic_layer_cache() -> None:
    """Clear the cached semantic layer definitions (for tests)."""
    _CACHE.clear()


def sql_literal(value: str) -> str:
    """Safely quote a validated dimension filter value for Postgres SQL."""
    return _sql_quote(value)
