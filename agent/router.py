"""Tier-0 deterministic token/intent router driven by declarative semantic_layer.yaml."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from agent.semantic_layer import (
    DimensionSpec,
    EntitySpec,
    MetricSpec,
    SemanticLayer,
    load_semantic_layer,
    sql_literal,
)


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    sql: str
    slots: dict[str, Any]
    label: str
    rollup_sql: str | None = None
    rollup_name: str | None = None


_SAFE_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _attach_rollup(
    decision: RouteDecision,
    layer: SemanticLayer,
    *,
    use_rollups: bool = False,
) -> RouteDecision:
    """Attach a pre-aggregated materialized view SQL query when a rollup handles this intent."""
    match = layer.rollup_for_intent(decision.intent)
    if match is None:
        return decision
    spec, template = match

    ctx: dict[str, Any] = {"schema": layer.schema}
    for dim_name, dim_spec in layer.dimensions.items():
        if dim_name in decision.slots and decision.slots[dim_name] is not None:
            val_sql = sql_literal(str(decision.slots[dim_name]))
            ctx[dim_name] = val_sql
            ctx[f"{dim_name}_and"] = f" AND {dim_spec.column} = {val_sql}"
        else:
            default_val = dim_spec.default_value
            ctx[dim_name] = sql_literal(default_val) if default_val is not None else ""
            ctx[f"{dim_name}_and"] = ""

    raw_limit = decision.slots.get("limit")
    if raw_limit is not None:
        ctx["limit"] = max(1, min(int(raw_limit), 50))
    else:
        ctx["limit"] = 5

    metric_alias = str(decision.slots.get("metric") or "revenue").strip()
    if not _SAFE_IDENT_RE.match(metric_alias):
        return decision
    ctx["metric_alias"] = metric_alias
    ctx["metric_col"] = metric_alias

    try:
        rendered = template.format(**ctx).strip()
    except (KeyError, ValueError):
        return decision
    if not rendered:
        return decision

    return RouteDecision(
        intent=decision.intent,
        sql=rendered if use_rollups else decision.sql,
        slots=decision.slots,
        label=decision.label,
        rollup_sql=rendered,
        rollup_name=spec.view,
    )


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _is_blocked_or_complex(norm: str, tokens: list[str], layer: SemanticLayer) -> bool:
    tset = set(tokens)
    if tset & layer.blocked_tokens:
        return True
    if tset & layer.unknown_column_tokens:
        return True
    if tset & layer.complex_tokens:
        return True
    if any(phrase in norm for phrase in layer.complex_phrases):
        return True
    if layer.entity_id_words:
        words_pat = "|".join(re.escape(w) for w in layer.entity_id_words)
        if re.search(rf"\b(?:{words_pat})\s+\d+\b", norm):
            return True
    return bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", norm))


def _extract_dimension_value(
    norm: str, tokens: list[str], dim: DimensionSpec
) -> str | None:
    tset = set(tokens)
    # Check multi-word phrases first, then single-token aliases.
    for canonical, aliases in dim.allowed_values.items():
        for alias in aliases:
            if " " in alias and alias in norm:
                return canonical
    for canonical, aliases in dim.allowed_values.items():
        for alias in aliases:
            if " " not in alias and alias in tset:
                return canonical
    return None


def _extract_all_dimensions(
    norm: str, tokens: list[str], layer: SemanticLayer
) -> dict[str, str]:
    found: dict[str, str] = {}
    for name, dim in layer.dimensions.items():
        val = _extract_dimension_value(norm, tokens, dim)
        if val is not None:
            found[name] = val
    return found


def _extract_limit(norm: str, *, default: int = 5, singular: bool = False) -> int:
    m = re.search(
        r"\b(?:top|best|bottom|cheapest|first|highest|lowest|which|list|show)\s+(\d{1,2})\b",
        norm,
    )
    if not m:
        m = re.search(r"\b(\d{1,2})\s+(?:most\s+expensive|expensive|cheapest|top|best)\b", norm)
    if m:
        n = int(m.group(1))
        return max(1, min(n, 50))
    return 1 if singular else default


def _is_count_question(norm: str, tokens: list[str], layer: SemanticLayer) -> bool:
    tset = set(tokens)
    metric_tokens: set[str] = set()
    for metric in layer.metrics.values():
        metric_tokens.update(metric.synonyms)
    metric_tokens.add("qty")
    return (
        "how many" in norm
        or "number of" in norm
        or "count" in tset
        or ("total" in tset and not (tset & metric_tokens))
    )


def _is_grouped_by_dimension(norm: str, dim: DimensionSpec) -> bool:
    for pat in dim.group_by_patterns:
        phrases = (
            f"each {pat}",
            f"every {pat}",
            f"per {pat}",
            f"by {pat}",
            f"grouped by {pat}",
        )
        if any(p in norm for p in phrases):
            return True
    return False


def _match_distinct_list(
    norm: str, tset: set[str], layer: SemanticLayer
) -> RouteDecision | None:
    for dim in layer.dimensions.values():
        cfg = dim.distinct_list
        if not cfg:
            continue
        if not (tset & set(dim.synonyms)):
            continue
        if not ({"distinct", "list", "what", "which"} & tset):
            continue
        excluded = {str(t).lower() for t in (cfg.get("exclude_tokens") or [])}
        if tset & excluded:
            continue
        table_sql = layer.qualified_table(dim.entity, include_alias=False)
        if "how many" in norm or "count" in tset:
            return RouteDecision(
                intent=str(cfg["count_intent"]),
                sql=f"SELECT COUNT(DISTINCT {dim.column}) AS {cfg['count_alias']} FROM {table_sql}",
                slots={},
                label=str(cfg["count_label"]),
            )
        return RouteDecision(
            intent=str(cfg["list_intent"]),
            sql=f"SELECT DISTINCT {dim.column} FROM {table_sql} ORDER BY {dim.column}",
            slots={},
            label=str(cfg["list_label"]),
        )
    return None


def _match_grouped_counts(
    norm: str, tokens: list[str], tset: set[str], layer: SemanticLayer
) -> RouteDecision | None:
    if not _is_count_question(norm, tokens, layer):
        return None
    for dim in layer.dimensions.values():
        if not dim.groupable_counts or not _is_grouped_by_dimension(norm, dim):
            continue
        for spec in dim.groupable_counts:
            ent = layer.entities.get(str(spec["entity"]))
            if ent is None or not (tset & ent.all_synonyms):
                continue
            if dim.entity == ent.name:
                table_sql = layer.qualified_table(ent.name, include_alias=False)
                sql = (
                    f"SELECT {dim.column}, COUNT(*) AS {spec['alias']} "
                    f"FROM {table_sql} GROUP BY {dim.column} ORDER BY {dim.column}"
                )
            else:
                dim_ent = layer.entities[dim.entity]
                from_sql = layer.build_from_joins(ent.name, [dim.entity])
                col_ref = f"{dim_ent.alias}.{dim.column}"
                sql = (
                    f"SELECT {col_ref}, COUNT(*) AS {spec['alias']} "
                    f"{from_sql} GROUP BY {col_ref} ORDER BY {col_ref}"
                )
            return RouteDecision(
                intent=str(spec["intent"]),
                sql=sql,
                slots={},
                label=str(spec["label"]),
            )
    return None


def _build_where_and_entities(
    layer: SemanticLayer,
    filter_values: dict[str, str],
) -> tuple[list[str], list[str]]:
    where_parts: list[str] = []
    needed_entities: list[str] = []
    for dim_name, val in filter_values.items():
        dim = layer.dimensions[dim_name]
        ent = layer.entities[dim.entity]
        where_parts.append(f"{ent.alias}.{dim.column} = {sql_literal(val)}")
        needed_entities.append(dim.entity)
    return where_parts, needed_entities


def _match_grouped_metrics(
    norm: str, tset: set[str], extracted: dict[str, str], layer: SemanticLayer
) -> RouteDecision | None:
    for dim in layer.dimensions.values():
        if not dim.groupable_metrics or not _is_grouped_by_dimension(norm, dim):
            continue
        for spec in dim.groupable_metrics:
            metric: MetricSpec | None = layer.metrics.get(str(spec["metric"]))
            if metric is None or not (tset & set(metric.synonyms)):
                continue
            filters: dict[str, str] = {}
            for f_dim, f_default in metric.default_filters.items():
                filters[f_dim] = extracted.get(f_dim, f_default)
            where_parts, filter_entities = _build_where_and_entities(layer, filters)
            dim_ent = layer.entities[dim.entity]
            from_sql = layer.build_from_joins(dim.entity, [metric.entity, *filter_entities])
            where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            col_ref = f"{dim_ent.alias}.{dim.column}"
            sql = (
                f"SELECT {col_ref}, {metric.expression} AS {metric.alias} "
                f"{from_sql}{where_sql} "
                f"GROUP BY {col_ref} ORDER BY {metric.alias} DESC"
            )
            label = str(spec["label"]).format(**filters)
            return RouteDecision(
                intent=str(spec["intent"]),
                sql=sql,
                slots=dict(filters),
                label=label,
            )
    return None


def _match_rankings(
    norm: str, tset: set[str], extracted: dict[str, str], layer: SemanticLayer
) -> RouteDecision | None:
    for cfg in layer.rankings:
        entity_name = str(cfg["entity"])
        aggregated = bool(cfg.get("aggregated", True))

        if not aggregated:
            high_tokens = {str(t).lower() for t in (cfg.get("high_tokens") or [])}
            low_tokens = {str(t).lower() for t in (cfg.get("low_tokens") or [])}
            singular_toks = {str(t).lower() for t in (cfg.get("entity_singular_tokens") or [])}
            plural_toks = {str(t).lower() for t in (cfg.get("entity_plural_tokens") or [])}
            if not ((high_tokens | low_tokens) & tset):
                continue
            if not ((singular_toks | plural_toks) & tset):
                continue
            singular = bool(singular_toks & tset) and not bool(plural_toks & tset)
            limit = _extract_limit(
                norm, default=int(cfg.get("default_limit", 5)), singular=singular
            )
            direction = "ASC" if (low_tokens & tset) else "DESC"
            where_parts: list[str] = []
            slots: dict[str, Any] = {"order": direction, "limit": limit}
            for opt_dim in cfg.get("optional_filters") or []:
                if opt_dim in extracted:
                    dim = layer.dimensions[str(opt_dim)]
                    where_parts.append(f"{dim.column} = {sql_literal(extracted[opt_dim])}")
                    slots[str(opt_dim)] = extracted[opt_dim]
            where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            select_cols = ", ".join(str(c) for c in cfg["select_columns"])
            table_sql = layer.qualified_table(entity_name, include_alias=False)
            order_col = str(cfg["order_column"])
            tiebreaker = str(cfg.get("order_tiebreaker") or "")
            order_sql = f"{order_col} {direction}" + (f", {tiebreaker}" if tiebreaker else "")
            return RouteDecision(
                intent=str(cfg["intent"]),
                sql=f"SELECT {select_cols} FROM {table_sql}{where_sql} ORDER BY {order_sql} LIMIT {limit}",
                slots=slots,
                label=str(cfg["label"]).format(limit=limit, direction=direction),
            )

        trigger_tokens = {str(t).lower() for t in (cfg.get("trigger_tokens") or [])}
        if not (trigger_tokens & tset):
            continue

        direct_entity = {str(t).lower() for t in (cfg.get("direct_entity_tokens") or [])}
        paired_entity = {str(t).lower() for t in (cfg.get("paired_entity_tokens") or [])}
        paired_metric = {str(t).lower() for t in (cfg.get("paired_metric_tokens") or [])}
        singular_toks = {str(t).lower() for t in (cfg.get("entity_singular_tokens") or [])}
        plural_toks = {str(t).lower() for t in (cfg.get("entity_plural_tokens") or [])}

        if direct_entity or paired_entity:
            matched_direct = bool(direct_entity & tset)
            matched_paired = bool((paired_entity & tset) and (paired_metric & tset))
            if not (matched_direct or matched_paired):
                continue
            d_sing = {str(t).lower() for t in (cfg.get("direct_singular_tokens") or [])}
            d_plur = {str(t).lower() for t in (cfg.get("direct_plural_tokens") or [])}
            singular = bool(d_sing & tset) and not bool(d_plur & tset)
        else:
            if not ((singular_toks | plural_toks) & tset):
                continue
            singular = bool(singular_toks & tset) and not bool(plural_toks & tset)

        limit = _extract_limit(
            norm, default=int(cfg.get("default_limit", 5)), singular=singular
        )
        metric_name = str(cfg["metric"])
        alt_cfg = cfg.get("alt_metric")
        has_alt = False
        if alt_cfg:
            alt_triggers = {str(t).lower() for t in (alt_cfg.get("trigger_tokens") or [])}
            if alt_triggers & tset:
                metric_name = str(alt_cfg["metric"])
                has_alt = True
        metric = layer.metrics[metric_name]

        filters: dict[str, str] = {}
        for f_dim, f_default in (cfg.get("default_filters") or {}).items():
            filters[str(f_dim)] = extracted.get(str(f_dim), str(f_default))
        for opt_dim in cfg.get("optional_filters") or []:
            if str(opt_dim) in extracted:
                filters[str(opt_dim)] = extracted[str(opt_dim)]

        where_parts, filter_entities = _build_where_and_entities(layer, filters)
        from_sql = layer.build_from_joins(entity_name, [metric.entity, *filter_entities])
        where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
        select_cols = ", ".join(str(c) for c in cfg["select_columns"])
        group_cols = ", ".join(str(c) for c in cfg["group_by"])
        tiebreaker = str(cfg.get("order_tiebreaker") or "")
        order_sql = f"{metric.alias} DESC" + (f", {tiebreaker}" if tiebreaker else "")

        slots = {**filters, "limit": limit}
        if alt_cfg or has_alt:
            slots["metric"] = metric.alias
        return RouteDecision(
            intent=str(cfg["intent"]),
            sql=(
                f"SELECT {select_cols}, {metric.expression} AS {metric.alias} "
                f"{from_sql}{where_sql} "
                f"GROUP BY {group_cols} ORDER BY {order_sql} LIMIT {limit}"
            ),
            slots=slots,
            label=str(cfg["label"]).format(limit=limit, metric_alias=metric.alias, **filters),
        )
    return None


def _match_total_metrics(
    tset: set[str], extracted: dict[str, str], layer: SemanticLayer
) -> RouteDecision | None:
    # Check specific require_tokens metrics (like quantity) before broader ones.
    ordered = sorted(
        layer.metrics.values(),
        key=lambda m: 0 if (m.total_query and m.total_query.get("require_tokens")) else 1,
    )
    for metric in ordered:
        cfg = metric.total_query
        if not cfg:
            continue
        req = {str(t).lower() for t in (cfg.get("require_tokens") or metric.synonyms)}
        triggers = {str(t).lower() for t in (cfg.get("triggers") or ["total"])}
        if not ((req & tset) and (triggers & tset)):
            continue
        filters: dict[str, str] = {}
        for f_dim, f_default in metric.default_filters.items():
            filters[f_dim] = extracted.get(f_dim, f_default)
        alias = str(cfg.get("alias") or metric.alias)
        expr = str(cfg.get("expression") or metric.expression)
        if filters:
            where_parts, filter_entities = _build_where_and_entities(layer, filters)
            from_sql = layer.build_from_joins(metric.entity, filter_entities)
            sql = f"SELECT {expr} AS {alias} {from_sql} WHERE {' AND '.join(where_parts)}"
        else:
            table_sql = layer.qualified_table(metric.entity, include_alias=False)
            sql = f"SELECT {expr} AS {alias} FROM {table_sql}"
        return RouteDecision(
            intent=str(cfg["intent"]),
            sql=sql,
            slots=dict(filters),
            label=str(cfg["label"]).format(**filters),
        )
    return None


def _match_simple_counts(
    norm: str,
    tokens: list[str],
    tset: set[str],
    extracted: dict[str, str],
    layer: SemanticLayer,
) -> RouteDecision | None:
    if not _is_count_question(norm, tokens, layer):
        return None
    countable: list[EntitySpec] = sorted(
        (e for e in layer.entities.values() if e.count_intent),
        key=lambda e: e.count_priority,
    )
    for ent in countable:
        if not (tset & ent.all_synonyms):
            continue
        # Only apply filters whose dimension can join to this entity.
        applicable: dict[str, str] = {}
        for dim_name, val in extracted.items():
            dim = layer.dimensions[dim_name]
            if dim.entity == ent.name:
                applicable[dim_name] = val
            else:
                try:
                    layer.join_path(ent.name, [dim.entity])
                    # Only join across entities if filter dimension entity is distinct and
                    # base entity is not a leaf-only lookup for an unrelated filter.
                    if ent.count_priority <= layer.entities[dim.entity].count_priority:
                        applicable[dim_name] = val
                except ValueError:
                    continue

        needs_join = any(
            layer.dimensions[d].entity != ent.name for d in applicable
        )
        alias = ent.count_alias or f"{ent.name}_count"
        if needs_join:
            where_parts, filter_entities = _build_where_and_entities(layer, applicable)
            from_sql = layer.build_from_joins(ent.name, filter_entities)
            where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            sql = f"SELECT COUNT(*) AS {alias} {from_sql}{where_sql}"
        else:
            table_sql = layer.qualified_table(ent.name, include_alias=False)
            where_parts = [
                f"{layer.dimensions[d].column} = {sql_literal(v)}" for d, v in applicable.items()
            ]
            where_sql = f" WHERE {' AND '.join(where_parts)}" if where_parts else ""
            sql = f"SELECT COUNT(*) AS {alias} FROM {table_sql}{where_sql}"
        return RouteDecision(
            intent=str(ent.count_intent),
            sql=sql,
            slots=dict(applicable),
            label=str(ent.count_label or f"{ent.name} count"),
        )
    return None


def _match_entity_list(
    tset: set[str], extracted: dict[str, str], layer: SemanticLayer
) -> RouteDecision | None:
    if not ({"which", "list", "show", "who", "from"} & tset):
        return None
    for dim_name, val in extracted.items():
        dim = layer.dimensions[dim_name]
        if not dim.listable_entity:
            continue
        ent = layer.entities.get(dim.listable_entity)
        if ent is None or not (tset & ent.all_synonyms):
            continue
        cols = [ent.id_column]
        if ent.label_column:
            cols.append(ent.label_column)
        table_sql = layer.qualified_table(ent.name, include_alias=False)
        intent = (ent.list_intent or f"list_{ent.name}_by_{dim.name}").format(dimension=dim.name)
        label = (ent.list_label or f"{ent.name} in {val}").format(value=val, dimension=dim.name)
        return RouteDecision(
            intent=intent,
            sql=(
                f"SELECT {', '.join(cols)} FROM {table_sql} "
                f"WHERE {dim.column} = {sql_literal(val)} ORDER BY {ent.id_column}"
            ),
            slots={dim.name: val},
            label=label,
        )
    return None


def route_question(
    question: str,
    *,
    layer: SemanticLayer | None = None,
    use_rollups: bool = False,
) -> RouteDecision | None:
    """Map a simple analytics question to safe read-only SQL, or None to defer to cache/LLM."""
    raw = (question or "").strip()
    if not raw:
        return None
    sem = layer or load_semantic_layer()
    norm = re.sub(r"\s+", " ", raw.lower()).strip(" ?!.,;")
    tokens = _tokenize(norm)
    if not tokens or _is_blocked_or_complex(norm, tokens, sem):
        return None

    tset = set(tokens)
    extracted = _extract_all_dimensions(norm, tokens, sem)

    for matcher in (
        lambda: _match_distinct_list(norm, tset, sem),
        lambda: _match_grouped_counts(norm, tokens, tset, sem),
        lambda: _match_grouped_metrics(norm, tset, extracted, sem),
        lambda: _match_rankings(norm, tset, extracted, sem),
        lambda: _match_total_metrics(tset, extracted, sem),
        lambda: _match_simple_counts(norm, tokens, tset, extracted, sem),
        lambda: _match_entity_list(tset, extracted, sem),
    ):
        decision = matcher()
        if decision is not None:
            return _attach_rollup(decision, sem, use_rollups=use_rollups)
    return None


def format_direct_answer(
    decision: RouteDecision,
    raw_mcp_json: str,
    *,
    executed_sql: str | None = None,
) -> str:
    """Format MCP run_query JSON into a concise Markdown answer with executed SQL."""
    shown_sql = executed_sql or decision.sql
    try:
        data = json.loads(raw_mcp_json)
    except ValueError:
        return f"{raw_mcp_json}\n\n```sql\n{shown_sql}\n```"

    cols = list(data.get("columns") or [])
    rows = list(data.get("rows") or [])
    if not rows:
        body = "No matching rows found."
    elif len(rows) == 1 and len(cols) == 1:
        val = rows[0][0]
        body = f"**{val}** ({decision.label})"
    else:
        header = "| " + " | ".join(str(c) for c in cols) + " |"
        sep = "| " + " | ".join(":---" for _ in cols) + " |"
        lines = [header, sep]
        for row in rows[:50]:
            lines.append("| " + " | ".join(str(v) for v in row) + " |")
        body = f"{decision.label}:\n\n" + "\n".join(lines)
        if len(rows) > 50:
            body += f"\n\n_(Showing 50 of {len(rows)} rows.)_"

    return f"{body}\n\n```sql\n{shown_sql}\n```"
