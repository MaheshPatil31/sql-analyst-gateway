"""Streamlit dashboard for SQL Analyst Gateway: Ask AI, caching, accuracy, and drift."""

import json
import os
import uuid

import httpx
import pandas as pd
import plotly.express as px
import psycopg
import streamlit as st
from dotenv import load_dotenv

from agent.charts import infer_chart_spec as _infer_chart_spec_raw
from gateway.pricing import estimate_cost

load_dotenv()

DB_URL = os.environ.get(
    "ADMIN_DATABASE_URL", "postgresql://postgres:postgres@localhost:5432/analyst_db"
)
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")
GATEWAY_API_KEY = os.environ.get("GATEWAY_API_KEY", "")

_STATUS_LABELS = {
    "direct": "Direct DB (0 LLM)",
    "miss": "Miss (Live LLM)",
    "exact": "Exact Cache ($0)",
    "semantic": "Semantic Cache ($0)",
}
_STATUS_COLORS = {
    "Direct DB (0 LLM)": "#8B5CF6",
    "Miss (Live LLM)": "#64748B",
    "Exact Cache ($0)": "#10B981",
    "Semantic Cache ($0)": "#06B6D4",
}
_VERDICT_COLORS = {
    "equivalent": "#10B981",
    "minor_diff": "#F59E0B",
    "drift": "#EF4444",
}
_CACHE_MODE_COLORS = {
    "off": "#64748B",
    "on": "#10B981",
}


def _query_df(conn: psycopg.Connection, sql: str) -> pd.DataFrame:
    with conn.cursor() as cur:
        cur.execute(sql)
        cols = [d.name for d in cur.description] if cur.description else []
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=cols)


@st.cache_data(ttl=15)
def load_tables(
    db_url: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with psycopg.connect(db_url) as conn:
        calls = _query_df(
            conn,
            """SELECT id, model, tokens_in, tokens_out, latency_ms, cost_usd, cache_status,
                      prompt_hash, tenant_id, cache_lookup_ms, upstream_ms, created_at
               FROM calls ORDER BY created_at""",
        )
        judgments = _query_df(
            conn,
            """SELECT id, call_id, fresh_response, cached_response, score, verdict, created_at
               FROM judgments ORDER BY created_at""",
        )
        eval_runs = _query_df(
            conn,
            """SELECT id, run_id, question, gold_sql, pred_sql, correct, cache_mode, steps,
                      cost_usd, latency_ms, created_at
               FROM eval_runs ORDER BY created_at""",
        )
        feedback = _query_df(
            conn,
            """SELECT id, tenant_id, question, sql, answer, rating, comment, cache_status,
                      created_at
               FROM feedback ORDER BY created_at DESC""",
        )
    return calls, judgments, eval_runs, feedback


def _fmt_latency(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f} s"
    return f"{ms:.0f} ms"


def _gateway_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    if GATEWAY_API_KEY:
        headers["Authorization"] = f"Bearer {GATEWAY_API_KEY}"
    return headers


def _render_sidebar() -> None:
    with st.sidebar:
        st.header("Guide & Controls")
        if st.button("Refresh now", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption("Data auto-refreshes every 15 seconds.")
        st.divider()
        st.subheader("Quick Glossary")
        st.markdown(
            """
- **Direct DB (0 LLM)**: Simple question answered straight from Postgres without calling Gemini (`$0`).
- **Miss**: Called Gemini live (costs money).
- **Exact hit**: Identical prompt served from cache (`$0`).
- **Semantic hit**: Similar phrasing matched via vector similarity (`$0`).
- **Question Cache hit**: Paraphrase skipped all LLM steps and re-ran SQL live (`$0`).
- **Typical (p50)**: Half of calls finish faster than this.
- **Slowest 5% (p95)**: Tail latency for slow calls.
- **Judge score**: `0.0–1.0` agreement between cached and fresh Gemini replies (`1.0` = identical).
"""
        )


def _render_status_banner(
    total_calls: int,
    hits: int,
    hit_rate: float,
    dollars_saved: float,
    eval_acc: float | None,
    avg_score: float | None,
    drift_count: int,
) -> None:
    if total_calls == 0:
        st.info("No gateway calls yet. Ask a question in **Ask AI** or run evals.")
        return

    parts = [
        (
            f"**{total_calls:,} calls logged** · **{hits:,} served from cache ({hit_rate:.1f}%)**"
            f" · **${dollars_saved:.4f} saved**"
        )
    ]
    if eval_acc is not None:
        parts.append(f"Eval accuracy: **{eval_acc:.1f}%**")
    if avg_score is not None:
        parts.append(f"Judge agreement: **{avg_score:.2f}/1.00**")

    summary = "  \n".join(parts)
    if drift_count > 0:
        st.warning(f"Quality drift detected ({drift_count} flagged).\n\n{summary}")
    elif (eval_acc is None or eval_acc >= 90.0) and (avg_score is None or avg_score >= 0.8):
        st.success(f"System healthy — caching is saving cost with no accuracy drop.\n\n{summary}")
    else:
        st.info(summary)


def _cache_badge_for_result(res: dict) -> tuple[str, str]:
    if res.get("route") == "direct_db":
        intent = res.get("intent") or "direct"
        return "success", f"Direct DB — 0 LLM Calls ($0) · intent: {intent}"
    if res.get("question_cache_hit"):
        sim = res.get("similarity")
        sim_txt = f" (sim {sim:.3f})" if sim is not None else ""
        return "success", f"Question Semantic Hit ($0 LLM){sim_txt}"
    statuses = [s for s in (res.get("cache_statuses") or []) if s]
    if statuses and all(s == "exact" for s in statuses):
        return "success", "Exact Cache Hit ($0)"
    if any(s in ("exact", "semantic") for s in statuses):
        return "info", f"Partial Cache Hit ({', '.join(statuses)})"
    return "warning", "Live Gemini (Miss)"


def infer_chart_spec(df: pd.DataFrame) -> dict | None:
    """Infer an automatic Plotly chart or KPI card from a SQL result DataFrame."""
    if df is None or df.empty:
        return None
    return _infer_chart_spec_raw(list(df.columns), df.values.tolist())


def _render_result_visuals(data_payload: dict | None) -> None:
    """Render auto-detected KPI/Plotly chart, interactive dataframe, and CSV export."""
    if not data_payload or not data_payload.get("columns"):
        return
    cols = list(data_payload.get("columns") or [])
    rows = list(data_payload.get("rows") or [])
    if not rows:
        return
    df = pd.DataFrame(rows, columns=cols)
    masked_cols = data_payload.get("pii_masked_columns") or []
    if masked_cols:
        st.info(f"PII masking applied to column(s): `{'`, `'.join(masked_cols)}`")

    spec = data_payload.get("chart_spec") or infer_chart_spec(df)
    if spec:
        if spec["kind"] == "kpi":
            st.metric(spec["label"].replace("_", " ").title(), f"{spec['value']:,.2f}")
        elif spec["kind"] == "line":
            plot_df = df.copy()
            plot_df[spec["y"]] = pd.to_numeric(plot_df[spec["y"]], errors="coerce")
            fig = px.line(
                plot_df,
                x=spec["x"],
                y=spec["y"],
                markers=True,
                color_discrete_sequence=["#06B6D4"],
            )
            fig.update_layout(margin={"l": 10, "r": 10, "t": 20, "b": 10}, height=300)
            st.plotly_chart(fig, use_container_width=True)
        elif spec["kind"] == "bar":
            plot_df = df.copy()
            plot_df[spec["y"]] = pd.to_numeric(plot_df[spec["y"]], errors="coerce")
            fig = px.bar(
                plot_df,
                x=spec["x"],
                y=spec["y"],
                color_discrete_sequence=["#8B5CF6"],
            )
            fig.update_layout(margin={"l": 10, "r": 10, "t": 20, "b": 10}, height=300)
            st.plotly_chart(fig, use_container_width=True)

    st.dataframe(df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="sql_analyst_result.csv",
        mime="text/csv",
    )


def _render_ask_tab(feedback_df: pd.DataFrame) -> None:
    st.caption(
        "Ask plain-English analytics questions (including multi-turn follow-ups like "
        "'Now filter to US only'). Requests route through the secured FastAPI gateway "
        "with tenant-scoped caching, PII masking, and self-healing feedback."
    )
    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = f"st-{uuid.uuid4().hex[:10]}"
    if "chat_turns" not in st.session_state:
        st.session_state["chat_turns"] = []

    col_q, col_t, col_b, col_r = st.columns([4, 1, 1, 1])
    with col_q:
        question = st.text_input(
            "Question",
            placeholder="e.g., Top 5 customers by revenue on completed orders?",
            label_visibility="collapsed",
        )
    with col_t:
        tenant_id = st.selectbox("Tenant", ["default", "sales", "finance"], index=0)
    with col_b:
        bypass = st.toggle("Bypass cache", value=False)
    with col_r:
        if st.button("New chat", use_container_width=True):
            old_sid = st.session_state["chat_session_id"]
            try:
                httpx.delete(
                    f"{GATEWAY_URL}/sessions/{old_sid}",
                    headers={**_gateway_headers(), "X-Tenant-Id": tenant_id},
                    timeout=10,
                )
            except httpx.HTTPError:
                pass
            st.session_state["chat_session_id"] = f"st-{uuid.uuid4().hex[:10]}"
            st.session_state["chat_turns"] = []
            st.session_state.pop("last_ask", None)
            st.rerun()

    if st.button("Ask", type="primary"):
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner("Running SQL analyst agent..."):
                try:
                    resp = httpx.post(
                        f"{GATEWAY_URL}/ask",
                        headers=_gateway_headers(),
                        json={
                            "question": question.strip(),
                            "tenant_id": tenant_id,
                            "bypass_cache": bypass,
                            "session_id": st.session_state["chat_session_id"],
                        },
                        timeout=120,
                    )
                    if resp.status_code != 200:
                        st.error(f"Gateway returned HTTP {resp.status_code}: {resp.text[:300]}")
                    else:
                        data = resp.json()
                        data["_question"] = question.strip()
                        st.session_state["last_ask"] = data
                        st.session_state["chat_turns"].append(
                            {
                                "question": question.strip(),
                                "answer": data.get("answer") or "",
                                "route": data.get("route") or "",
                                "used_history": bool(data.get("used_history", False)),
                            }
                        )
                        st.cache_data.clear()
                except httpx.HTTPError as e:
                    st.error(f"Could not reach gateway at {GATEWAY_URL}: {e}")

    res = st.session_state.get("last_ask")
    if res:
        level, badge = _cache_badge_for_result(res)
        ctx_tag = " · Follow-up context" if res.get("used_history") else ""
        getattr(st, level)(
            f"**{badge}{ctx_tag}** · Tenant: `{res.get('tenant_id', 'default')}` · "
            f"Steps: **{res.get('steps', 0)}** · "
            f"Cost: **${float(res.get('cost_usd', 0.0)):.6f}** · "
            f"Latency: **{_fmt_latency(float(res.get('latency_ms', 0.0)))}**"
        )
        st.markdown(res.get("answer") or "_No answer returned._")
        _render_result_visuals(res.get("data"))
        sqls = res.get("sqls") or []
        last_sql = sqls[-1] if sqls else ""
        if last_sql:
            st.code(last_sql, language="sql")

        st.divider()
        comment = st.text_input("Optional feedback note", key="fb_note")
        b_up, b_down, _spacer = st.columns([1, 1, 4])
        cache_status = ",".join(str(s) for s in (res.get("cache_statuses") or []) if s)
        for btn, rating, label in (
            (b_up, "up", "Helpful (Pin SQL)"),
            (b_down, "down", "Needs work (Evict Cache)"),
        ):
            with btn:
                if st.button(label, key=f"fb_{rating}", use_container_width=True):
                    try:
                        fb_resp = httpx.post(
                            f"{GATEWAY_URL}/feedback",
                            headers=_gateway_headers(),
                            json={
                                "tenant_id": res.get("tenant_id", "default"),
                                "question": res.get("_question", ""),
                                "sql": last_sql,
                                "answer": res.get("answer", ""),
                                "rating": rating,
                                "comment": comment,
                                "cache_status": cache_status,
                                "cache_scope": res.get("cache_scope", ""),
                            },
                            timeout=15,
                        )
                        if fb_resp.status_code == 200:
                            fb_json = fb_resp.json()
                            action = fb_json.get("cache_action", "none")
                            if action == "evicted":
                                st.warning(
                                    f"Feedback saved · Evicted {fb_json.get('evicted_count', 0)} "
                                    "cached entry(s) so future queries refresh live."
                                )
                            elif action == "pinned":
                                st.success("Feedback saved · Verified SQL pinned to cache.")
                            else:
                                st.success("Feedback saved.")
                            st.cache_data.clear()
                        else:
                            st.error(f"Could not save feedback: HTTP {fb_resp.status_code}")
                    except httpx.HTTPError as e:
                        st.error(f"Feedback request failed: {e}")

    if len(st.session_state.get("chat_turns", [])) > 1:
        with st.expander(
            f"Conversation history ({len(st.session_state['chat_turns'])} turns · "
            f"session `{st.session_state['chat_session_id']}`)"
        ):
            for idx, turn in enumerate(st.session_state["chat_turns"], start=1):
                st.markdown(f"**Turn {idx}:** {turn['question']}")
                st.caption(f"Route: `{turn['route']}` · Follow-up: `{turn['used_history']}`")
                st.markdown(turn["answer"])
                st.divider()

    with st.expander("Saved feedback & gold.json export preview"):
        if feedback_df.empty:
            st.info("No feedback submitted yet.")
        else:
            view = feedback_df.head(30).rename(
                columns={
                    "created_at": "Time",
                    "tenant_id": "Tenant",
                    "rating": "Rating",
                    "question": "Question",
                    "sql": "SQL",
                    "comment": "Note",
                }
            )
            st.dataframe(
                view[["Time", "Tenant", "Rating", "Question", "SQL", "Note"]],
                use_container_width=True,
                hide_index=True,
            )
            up_rows = feedback_df[
                (feedback_df["rating"] == "up") & feedback_df["sql"].notna()
            ].head(10)
            if not up_rows.empty:
                preview = [
                    {
                        "id": f"fb_{int(r['id'])}",
                        "category": "feedback",
                        "question": str(r["question"]),
                        "gold_sql": str(r["sql"]),
                        "is_safety": False,
                    }
                    for _, r in up_rows.iterrows()
                ]
                st.caption("Copy verified thumbs-up entries into `evals/gold.json`:")
                st.code(json.dumps(preview, indent=2), language="json")


def _render_cost_tab(calls_df: pd.DataFrame) -> None:
    st.caption(
        "Each request either calls Gemini live (**Miss**), reuses an identical prompt "
        "(**Exact Cache**), or matches a paraphrase via pgvector (**Semantic Cache**)."
    )
    if calls_df.empty:
        st.info("No gateway calls logged yet.")
        return

    tenants = sorted(calls_df["tenant_id"].dropna().astype(str).unique().tolist())
    selected_tenant = st.selectbox(
        "Filter by tenant", ["All tenants", *tenants], index=0, key="cost_tenant_filter"
    )
    scoped_df = (
        calls_df
        if selected_tenant == "All tenants"
        else calls_df[calls_df["tenant_id"] == selected_tenant]
    )
    if scoped_df.empty:
        st.info("No calls for this tenant yet.")
        return

    left, right = st.columns(2)
    status_order = ["direct", "exact", "semantic", "miss"]
    ordered_labels = [_STATUS_LABELS[k] for k in status_order]

    with left:
        status_counts = (
            scoped_df["cache_status"]
            .value_counts()
            .reindex(status_order, fill_value=0)
            .reset_index()
        )
        status_counts.columns = ["cache_status", "count"]
        status_counts["Result"] = status_counts["cache_status"].map(_STATUS_LABELS)
        fig_hits = px.bar(
            status_counts,
            x="Result",
            y="count",
            color="Result",
            text_auto=True,
            color_discrete_map=_STATUS_COLORS,
            category_orders={"Result": ordered_labels},
            title="Calls by Cache Result",
            labels={"count": "Number of Calls", "Result": ""},
        )
        fig_hits.update_layout(showlegend=False, margin={"t": 50, "b": 30})
        st.plotly_chart(fig_hits, use_container_width=True)

    with right:
        lat_rows = []
        for status in status_order:
            grp = scoped_df[scoped_df["cache_status"] == status]
            if grp.empty:
                continue
            label = _STATUS_LABELS[status]
            lat_rows.append(
                {
                    "Result": label,
                    "Metric": "Typical (p50)",
                    "latency_ms": float(grp["latency_ms"].quantile(0.50)),
                }
            )
            lat_rows.append(
                {
                    "Result": label,
                    "Metric": "Slowest 5% (p95)",
                    "latency_ms": float(grp["latency_ms"].quantile(0.95)),
                }
            )
        fig_lat = px.bar(
            pd.DataFrame(lat_rows),
            x="Result",
            y="latency_ms",
            color="Metric",
            barmode="group",
            text_auto=".0f",
            color_discrete_map={"Typical (p50)": "#06B6D4", "Slowest 5% (p95)": "#64748B"},
            category_orders={"Result": ordered_labels},
            title="Response Time: Typical vs Slowest 5%",
            labels={"latency_ms": "Latency (ms)", "Result": ""},
        )
        fig_lat.update_layout(legend_title_text="", margin={"t": 50, "b": 30})
        st.plotly_chart(fig_lat, use_container_width=True)

    bd_rows = []
    for status in status_order:
        grp = scoped_df[scoped_df["cache_status"] == status]
        if grp.empty:
            continue
        label = _STATUS_LABELS[status]
        avg_total = float(grp["latency_ms"].mean())
        avg_cache = float(grp["cache_lookup_ms"].mean())
        avg_up = float(grp["upstream_ms"].mean())
        avg_overhead = max(0.0, avg_total - avg_cache - avg_up)
        bd_rows.extend(
            [
                {"Result": label, "Phase": "Cache Lookup (ms)", "ms": avg_cache},
                {"Result": label, "Phase": "Upstream LLM (ms)", "ms": avg_up},
                {"Result": label, "Phase": "Overhead (ms)", "ms": avg_overhead},
            ]
        )
    if bd_rows:
        fig_bd = px.bar(
            pd.DataFrame(bd_rows),
            x="Result",
            y="ms",
            color="Phase",
            barmode="stack",
            color_discrete_map={
                "Cache Lookup (ms)": "#06B6D4",
                "Upstream LLM (ms)": "#64748B",
                "Overhead (ms)": "#CBD5E1",
            },
            category_orders={"Result": ordered_labels},
            title="Average Latency Breakdown by Phase",
            labels={"ms": "Avg Latency (ms)", "Result": ""},
        )
        fig_bd.update_layout(legend_title_text="", margin={"t": 50, "b": 30})
        st.plotly_chart(fig_bd, use_container_width=True)

    with st.expander("View recent gateway calls"):
        recent = scoped_df.sort_values("created_at", ascending=False).head(25).copy()
        recent["Status"] = recent["cache_status"].map(_STATUS_LABELS).fillna(recent["cache_status"])
        recent["Latency"] = recent["latency_ms"].apply(lambda v: _fmt_latency(float(v)))
        recent["Cache (ms)"] = recent["cache_lookup_ms"].apply(lambda v: f"{float(v):.0f}")
        recent["Upstream (ms)"] = recent["upstream_ms"].apply(lambda v: f"{float(v):.0f}")
        recent["Cost ($)"] = recent["cost_usd"].apply(lambda v: f"{float(v):.6f}")
        recent = recent.rename(
            columns={"created_at": "Time", "tenant_id": "Tenant", "model": "Model"}
        )
        st.dataframe(
            recent[
                [
                    "Time",
                    "Tenant",
                    "Model",
                    "Status",
                    "Latency",
                    "Cache (ms)",
                    "Upstream (ms)",
                    "Cost ($)",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )


def _render_accuracy_tab(eval_df: pd.DataFrame) -> None:
    st.caption(
        "Verifies that turning caching ON does not reduce SQL accuracy "
        "(target: drop ≤ 2.0 percentage points)."
    )
    if eval_df.empty:
        st.info("No eval runs recorded yet. Run `python -m evals.run_eval`.")
        return

    run_summary = (
        eval_df.groupby(["run_id", "cache_mode"], as_index=False)
        .agg(
            questions=("id", "count"),
            accuracy_pct=("correct", lambda s: float(s.mean() * 100.0)),
            avg_steps=("steps", "mean"),
            total_cost_usd=("cost_usd", "sum"),
            p50_latency_ms=("latency_ms", lambda s: float(s.quantile(0.50))),
            latest_at=("created_at", "max"),
        )
        .sort_values("latest_at")
    )

    off_runs = run_summary[run_summary["cache_mode"] == "off"]
    on_runs = run_summary[run_summary["cache_mode"] == "on"]
    if not off_runs.empty and not on_runs.empty:
        off_acc = float(off_runs.iloc[-1]["accuracy_pct"])
        on_acc = float(on_runs.iloc[-1]["accuracy_pct"])
        drop = off_acc - on_acc
        if drop <= 2.0:
            st.success(
                f"**PASS** — Latest Cache OFF: **{off_acc:.1f}%** vs Cache ON: **{on_acc:.1f}%** "
                f"(drop: **{drop:.1f} pts**, target ≤ 2.0 pts)."
            )
        else:
            st.error(
                f"**FAIL** — Latest Cache OFF: **{off_acc:.1f}%** vs Cache ON: **{on_acc:.1f}%** "
                f"(drop: **{drop:.1f} pts**, target ≤ 2.0 pts)."
            )

    fig_eval = px.bar(
        run_summary,
        x="run_id",
        y="accuracy_pct",
        color="cache_mode",
        barmode="group",
        text_auto=".1f",
        color_discrete_map=_CACHE_MODE_COLORS,
        range_y=[0, 108],
        title="SQL Accuracy (%) by Eval Run and Cache Mode",
        labels={"run_id": "Run ID", "accuracy_pct": "Accuracy (%)", "cache_mode": "Cache"},
    )
    fig_eval.update_layout(margin={"t": 50, "b": 30})
    st.plotly_chart(fig_eval, use_container_width=True)

    table = run_summary.copy()
    table["Median Latency"] = table["p50_latency_ms"].apply(lambda v: _fmt_latency(float(v)))
    table["Avg Steps"] = table["avg_steps"].round(1)
    table["Cost ($)"] = table["total_cost_usd"].apply(lambda v: f"{float(v):.6f}")
    table["Accuracy (%)"] = table["accuracy_pct"].round(1)
    table = table.rename(
        columns={"run_id": "Run ID", "cache_mode": "Cache", "questions": "Questions"}
    )
    cols = ["Run ID", "Cache", "Questions", "Accuracy (%)", "Avg Steps", "Cost ($)"]
    cols.append("Median Latency")
    st.dataframe(table[cols], use_container_width=True, hide_index=True)

    with st.expander("Inspect individual eval questions & SQL"):
        details = eval_df.sort_values("created_at", ascending=False).copy()
        details["Result"] = details["correct"].apply(lambda ok: "PASS" if ok else "FAIL")
        details = details.rename(
            columns={
                "run_id": "Run ID",
                "cache_mode": "Cache",
                "question": "Question",
                "pred_sql": "Agent SQL",
                "gold_sql": "Gold SQL",
            }
        )
        st.dataframe(
            details[["Run ID", "Cache", "Result", "Question", "Agent SQL", "Gold SQL"]],
            use_container_width=True,
            hide_index=True,
        )


def _render_quality_tab(judgments_df: pd.DataFrame) -> None:
    st.caption(
        "On a random sample of cache hits, the gateway re-asks Gemini in the background "
        "and scores whether the cached answer still agrees with a fresh reply."
    )
    if judgments_df.empty:
        st.info("No sampled re-judgments recorded yet.")
        return

    checks_run = len(judgments_df)
    avg_score = float(judgments_df["score"].mean())
    verdict_counts = judgments_df["verdict"].value_counts()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Checks Run", f"{checks_run:,}")
    m2.metric("Average Score", f"{avg_score:.2f} / 1.00")
    m3.metric("Equivalent", f"{int(verdict_counts.get('equivalent', 0)):,}")
    m4.metric("Drift Flagged", f"{int(verdict_counts.get('drift', 0)):,}")

    fig_drift = px.scatter(
        judgments_df,
        x="created_at",
        y="score",
        color="verdict",
        color_discrete_map=_VERDICT_COLORS,
        range_y=[0, 1.08],
        title="Agreement Score Over Time",
        labels={"created_at": "Time", "score": "Agreement Score (0–1)", "verdict": "Verdict"},
        hover_data=["call_id", "verdict"],
    )
    fig_drift.update_traces(marker={"size": 12})
    fig_drift.update_layout(margin={"t": 50, "b": 30})
    st.plotly_chart(fig_drift, use_container_width=True)

    with st.expander("Inspect re-judge comparisons"):
        view = (
            judgments_df.sort_values("created_at", ascending=False)
            .head(50)
            .rename(
                columns={
                    "created_at": "Time",
                    "call_id": "Call ID",
                    "score": "Score",
                    "verdict": "Verdict",
                    "cached_response": "Cached",
                    "fresh_response": "Fresh",
                }
            )
        )
        st.dataframe(
            view[["Time", "Call ID", "Score", "Verdict", "Cached", "Fresh"]],
            use_container_width=True,
            hide_index=True,
        )


def main() -> None:
    st.set_page_config(page_title="SQL Analyst Gateway", layout="wide")
    _render_sidebar()

    st.title("SQL Analyst Gateway")
    st.caption("Live overview of caching savings, speed, SQL accuracy, and answer quality.")

    try:
        calls_df, judgments_df, eval_df, feedback_df = load_tables(DB_URL)
    except Exception as e:  # noqa: BLE001 - show friendly message when Postgres is offline
        st.warning(f"Could not connect to Postgres at configured ADMIN_DATABASE_URL: {e}")
        st.info("Start Postgres / check `.env`, run the gateway/evals, then click Refresh now.")
        return

    if not calls_df.empty:
        calls_df["would_cost_usd"] = calls_df.apply(
            lambda r: estimate_cost(str(r["model"]), int(r["tokens_in"]), int(r["tokens_out"])),
            axis=1,
        )
        calls_df["dollars_saved"] = calls_df.apply(
            lambda r: r["would_cost_usd"] if r["cache_status"] in ("exact", "semantic") else 0.0,
            axis=1,
        )
        total_calls = len(calls_df)
        hits = int(calls_df["cache_status"].isin(["exact", "semantic", "direct"]).sum())
        direct_calls = int((calls_df["cache_status"] == "direct").sum())
        hit_rate = (hits / total_calls) * 100.0 if total_calls else 0.0
        total_spend = float(calls_df["cost_usd"].sum())
        dollars_saved = float(calls_df["dollars_saved"].sum())
        p50 = float(calls_df["latency_ms"].quantile(0.50))
        p95 = float(calls_df["latency_ms"].quantile(0.95))
    else:
        total_calls = 0
        hits = 0
        direct_calls = 0
        hit_rate = 0.0
        total_spend = 0.0
        dollars_saved = 0.0
        p50 = 0.0
        p95 = 0.0

    eval_acc = float(eval_df["correct"].mean() * 100.0) if not eval_df.empty else None
    avg_score = float(judgments_df["score"].mean()) if not judgments_df.empty else None
    drift_count = (
        int((judgments_df["verdict"] == "drift").sum()) if not judgments_df.empty else 0
    )

    _render_status_banner(
        total_calls=total_calls,
        hits=hits,
        hit_rate=hit_rate,
        dollars_saved=dollars_saved,
        eval_acc=eval_acc,
        avg_score=avg_score,
        drift_count=drift_count,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "LLM Avoided Rate",
        f"{hit_rate:.1f}%",
        delta=f"{hits} of {total_calls} avoided ({direct_calls} direct DB)",
        delta_color="off",
        help="Share of calls answered via Direct DB router or cache without calling Gemini.",
    )
    c2.metric(
        "Money Saved",
        f"${dollars_saved:.4f}",
        delta=f"${total_spend:.4f} spent",
        delta_color="off",
        help="Estimated USD avoided by serving exact and semantic cache hits.",
    )
    c3.metric(
        "Typical Response Speed",
        _fmt_latency(p50),
        delta=f"95% under {_fmt_latency(p95)}",
        delta_color="off",
        help="Median (p50) gateway call duration; p95 covers the slowest 5%.",
    )
    c4.metric(
        "Eval Accuracy",
        f"{eval_acc:.1f}%" if eval_acc is not None else "No runs",
        delta=f"Judge: {avg_score:.2f} / 1.00" if avg_score is not None else "No judge samples",
        delta_color="off",
        help="Share of evaluated SQL questions matching the gold query results.",
    )

    tab_ask, tab_cost, tab_accuracy, tab_quality = st.tabs(
        ["Ask AI", "Cost & Caching", "Accuracy (Cache OFF vs ON)", "Quality & Drift"]
    )
    with tab_ask:
        _render_ask_tab(feedback_df)
    with tab_cost:
        _render_cost_tab(calls_df)
    with tab_accuracy:
        _render_accuracy_tab(eval_df)
    with tab_quality:
        _render_quality_tab(judgments_df)


if __name__ == "__main__":
    main()
