"""Zero-dependency chart recommendation helper for tabular SQL query results."""

from __future__ import annotations

from typing import Any

_DATE_HINTS = ("date", "month", "year", "day", "time", "created", "week", "quarter")


def _try_float(val: Any) -> float | None:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    text = str(val).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def infer_chart_spec(columns: list[str], rows: list[list[Any]]) -> dict[str, Any] | None:
    """Infer an automatic KPI, line, or bar chart spec from SQL (columns, rows)."""
    if not columns or not rows:
        return None

    numeric_cols: list[tuple[int, str]] = []
    date_cols: list[tuple[int, str]] = []
    cat_cols: list[tuple[int, str]] = []

    for idx, col in enumerate(columns):
        low = str(col).lower()
        values = [row[idx] if idx < len(row) else None for row in rows]
        parsed = [_try_float(v) for v in values]
        if all(p is not None for p in parsed) and not low.endswith("id"):
            numeric_cols.append((idx, col))
            continue
        if any(tok in low for tok in _DATE_HINTS):
            date_cols.append((idx, col))
            continue
        cat_cols.append((idx, col))

    if len(rows) == 1 and len(numeric_cols) == 1 and not cat_cols and not date_cols:
        idx, col = numeric_cols[0]
        val = _try_float(rows[0][idx])
        if val is not None:
            return {"kind": "kpi", "label": col, "value": val}

    if len(rows) >= 2 and date_cols and numeric_cols:
        return {"kind": "line", "x": date_cols[0][1], "y": numeric_cols[0][1]}

    if 2 <= len(rows) <= 30 and cat_cols and numeric_cols:
        return {"kind": "bar", "x": cat_cols[0][1], "y": numeric_cols[0][1]}

    return None
