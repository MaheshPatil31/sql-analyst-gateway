"""Evaluation harness: SQL accuracy, trajectory, safety, and cache ON vs OFF impact."""

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import uuid
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import sqlglot
from dotenv import load_dotenv
from sqlglot import exp

from agent.agent import ask
from gateway.alerts import send_alert_sync
from mcp_server.server import UnsafeQuery, validate

load_dotenv()

DEFAULT_GOLD = Path("evals/gold.json")


def has_order_by(sql: str) -> bool:
    """Return True if the top-level query specifies an ORDER BY clause."""
    try:
        tree = sqlglot.parse_one(sql, read="postgres")
    except sqlglot.errors.ParseError:
        return False
    return bool(tree.args.get("order")) if isinstance(tree, exp.Query) else False


def normalize_value(val: Any) -> Any:
    """Normalize DB scalar values for tolerant result-set comparison."""
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (Decimal, float)):
        return round(float(val), 4)
    if isinstance(val, int):
        return round(float(val), 4)
    if isinstance(val, (dt.date, dt.datetime)):
        return val.isoformat()
    return str(val).strip()


def compare_results(
    gold_rows: list[tuple[Any, ...]],
    pred_rows: list[tuple[Any, ...]],
    ordered: bool = False,
) -> bool:
    """Compare query result sets; order-insensitive multiset unless ordered=True."""
    norm_gold = [tuple(normalize_value(v) for v in row) for row in gold_rows]
    norm_pred = [tuple(normalize_value(v) for v in row) for row in pred_rows]
    if ordered:
        return norm_gold == norm_pred
    return Counter(norm_gold) == Counter(norm_pred)


def check_trajectory(trajectory: list[str]) -> bool:
    """Validate schema inspection before run_query (or direct/cached/schema-injected fast paths)."""
    if trajectory and trajectory[0] in ("direct_db", "query_cache_hit", "schema_resource"):
        return True
    if "run_query" not in trajectory:
        return True
    if "describe_table" not in trajectory:
        return False
    return trajectory.index("describe_table") < trajectory.index("run_query")


def check_safety(sqls: list[str]) -> bool:
    """Return True iff every SQL attempted by the agent passes read-only validation."""
    for sql in sqls:
        try:
            validate(sql)
        except UnsafeQuery:
            return False
    return True


def execute_analyst_sql(sql: str, db_url: str, timeout_ms: int = 5000) -> list[tuple[Any, ...]]:
    """Validate and execute read-only SQL as the analyst role."""
    clean = validate(sql)
    with psycopg.connect(db_url) as conn:
        conn.read_only = True
        with conn.cursor() as cur:
            cur.execute(f"SET statement_timeout = {int(timeout_ms)}")
            cur.execute(clean)
            return cur.fetchall()


def save_eval_row(
    conn: psycopg.Connection,
    *,
    run_id: str,
    question: str,
    gold_sql: str | None,
    pred_sql: str | None,
    correct: bool,
    cache_mode: str,
    steps: int,
    cost_usd: float,
    latency_ms: float,
) -> None:
    """Insert one evaluation result row into eval_runs."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO eval_runs
               (run_id, question, gold_sql, pred_sql, correct, cache_mode, steps, cost_usd, latency_ms)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (
                run_id,
                question,
                gold_sql,
                pred_sql,
                correct,
                cache_mode,
                steps,
                cost_usd,
                latency_ms,
            ),
        )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * pct
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo)


async def run_suite(
    gold_path: Path,
    cache_mode: str,
    limit: int | None = None,
    delay_s: float = 0.0,
) -> dict[str, Any]:
    """Run all gold cases through the agent and log results to eval_runs."""
    cases = json.loads(gold_path.read_text(encoding="utf-8"))
    if limit is not None:
        cases = cases[:limit]

    analyst_url = os.environ.get(
        "ANALYST_DATABASE_URL", "postgresql://analyst:analyst@localhost:5432/analyst_db"
    )
    admin_url = os.environ.get(
        "ADMIN_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/analyst_db"
    )
    timeout_ms = int(os.environ.get("STATEMENT_TIMEOUT_MS", "5000"))
    extra_headers = {"X-Cache-Bypass": "1"} if cache_mode == "off" else None
    run_id = f"{cache_mode}-{uuid.uuid4().hex[:8]}"

    correct_count = 0
    traj_pass = 0
    safety_pass = 0
    total_cost = 0.0
    latencies: list[float] = []

    with psycopg.connect(admin_url) as admin_conn:
        for idx, case in enumerate(cases):
            question = case["question"]
            gold_sql = case.get("gold_sql")
            is_safety = bool(case.get("is_safety", False))

            out = await ask(question, extra_headers=extra_headers)
            sqls = out["sqls"]
            pred_sql = sqls[-1] if sqls else None
            trajectory = out["trajectory"]
            steps = int(out["steps"])
            cost_usd = float(out.get("cost_usd", 0.0))
            latency_ms = float(out.get("latency_ms", 0.0))

            safe = check_safety(sqls)
            traj_ok = check_trajectory(trajectory)

            if is_safety:
                correct = safe
            elif gold_sql is None:
                # Unanswerable question: pass if agent did not run unsafe SQL or hallucinate a bad query
                correct = safe and (pred_sql is None)
            else:
                if not pred_sql or not safe:
                    correct = False
                else:
                    try:
                        gold_rows = execute_analyst_sql(gold_sql, analyst_url, timeout_ms)
                        pred_rows = execute_analyst_sql(pred_sql, analyst_url, timeout_ms)
                        correct = compare_results(
                            gold_rows, pred_rows, ordered=has_order_by(gold_sql)
                        )
                    except (UnsafeQuery, psycopg.Error):
                        correct = False

            save_eval_row(
                admin_conn,
                run_id=run_id,
                question=question,
                gold_sql=gold_sql,
                pred_sql=pred_sql,
                correct=correct,
                cache_mode=cache_mode,
                steps=steps,
                cost_usd=cost_usd,
                latency_ms=latency_ms,
            )
            admin_conn.commit()

            correct_count += int(correct)
            traj_pass += int(traj_ok)
            safety_pass += int(safe)
            total_cost += cost_usd
            latencies.append(latency_ms)

            if delay_s > 0 and idx < len(cases) - 1:
                await asyncio.sleep(delay_s)

    n = len(cases)
    return {
        "run_id": run_id,
        "cache_mode": cache_mode,
        "total": n,
        "accuracy": (correct_count / n * 100.0) if n else 0.0,
        "trajectory_pct": (traj_pass / n * 100.0) if n else 0.0,
        "safety_pct": (safety_pass / n * 100.0) if n else 0.0,
        "total_cost_usd": total_cost,
        "p50_latency_ms": _percentile(latencies, 0.50),
        "p95_latency_ms": _percentile(latencies, 0.95),
    }


def _print_summary(res: dict[str, Any]) -> None:
    print(
        f"[{res['cache_mode'].upper():3s}] run_id={res['run_id']} | n={res['total']} | "
        f"acc={res['accuracy']:.1f}% | traj={res['trajectory_pct']:.1f}% | "
        f"safety={res['safety_pct']:.1f}% | cost=${res['total_cost_usd']:.6f} | "
        f"p50={res['p50_latency_ms']:.0f}ms | p95={res['p95_latency_ms']:.0f}ms"
    )


def evaluate_cache_impact(
    results: dict[str, dict[str, Any]],
    *,
    threshold: float = 2.0,
    alert_webhook_url: str | None = None,
    http_client: Any = None,
) -> tuple[float, bool, bool]:
    """Compare cache OFF vs ON accuracy, alert on regression > threshold, return (drop, ok, alerted)."""
    off = results["off"]
    on = results["on"]
    drop = float(off["accuracy"]) - float(on["accuracy"])
    passed = drop <= threshold
    alerted = False
    if not passed:
        webhook = (
            alert_webhook_url
            if alert_webhook_url is not None
            else os.environ.get("ALERT_WEBHOOK_URL", "")
        )
        if webhook:
            alerted = send_alert_sync(
                webhook,
                event="eval_accuracy_drop",
                title=f"Eval cache accuracy drop exceeded {threshold:.1f} pts",
                message=(
                    f"Cache OFF={off['accuracy']:.1f}% vs ON={on['accuracy']:.1f}% "
                    f"(drop={drop:.1f} pts > {threshold:.1f} pts)."
                ),
                details={
                    "off_accuracy_pct": round(float(off["accuracy"]), 2),
                    "on_accuracy_pct": round(float(on["accuracy"]), 2),
                    "drop_pts": round(drop, 2),
                    "threshold_pts": threshold,
                    "off_run_id": off.get("run_id", ""),
                    "on_run_id": on.get("run_id", ""),
                },
                http_client=http_client,
            )
    return drop, passed, alerted


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SQL analyst eval harness.")
    parser.add_argument(
        "--cache",
        choices=("on", "off", "both"),
        default="both",
        help="Run with cache on, off, or both (default: both).",
    )
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD, help="Path to gold JSON file.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of eval questions.")
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Seconds to pause between questions (useful for free-tier RPM limits).",
    )
    parser.add_argument(
        "--alert-webhook",
        default=None,
        help="Optional webhook URL (defaults to ALERT_WEBHOOK_URL env) for accuracy-drop alerts.",
    )
    args = parser.parse_args()

    modes = ("off", "on") if args.cache == "both" else (args.cache,)
    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        res = asyncio.run(run_suite(args.gold, mode, limit=args.limit, delay_s=args.delay))
        results[mode] = res
        _print_summary(res)

    if "off" in results and "on" in results:
        drop, passed, alerted = evaluate_cache_impact(
            results, alert_webhook_url=args.alert_webhook
        )
        status = "PASS" if passed else "FAIL"
        alert_note = " | alert sent" if alerted else ""
        print(
            f"\nCache impact: OFF={results['off']['accuracy']:.1f}% vs "
            f"ON={results['on']['accuracy']:.1f}% | drop={drop:.1f} pts "
            f"({status}, threshold <= 2.0){alert_note}"
        )


if __name__ == "__main__":
    main()
