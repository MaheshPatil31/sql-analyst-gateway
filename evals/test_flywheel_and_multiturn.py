"""Tests for Multi-Turn /ask sessions, Feedback-Driven Cache Self-Healing, and Auto-Charts."""

import json

import httpx
from fastapi.testclient import TestClient

from agent.agent import is_followup_question
from agent.charts import infer_chart_spec
from gateway.cache import MemoryStore, SessionHistoryStore
from gateway.main import GatewaySettings, create_app
from mcp_server import server as mcp_server_mod


def test_session_history_store_window_ttl_and_tenant_isolation():
    store = SessionHistoryStore(max_turns=2, ttl_seconds=60.0)
    assert store.append_turn("sales", "s1", "q1", "SELECT 1", "a1", now=100.0) == 1
    assert store.append_turn("sales", "s1", "q2", "SELECT 2", "a2", now=110.0) == 2
    assert store.append_turn("sales", "s1", "q3", "SELECT 3", "a3", now=120.0) == 2

    hist = store.get_history("sales", "s1", now=130.0)
    assert [t["question"] for t in hist] == ["q2", "q3"]
    # Different tenant with same session_id sees empty history
    assert store.get_history("finance", "s1", now=130.0) == []
    # Expired after TTL
    assert store.get_history("sales", "s1", now=200.0) == []

    store.append_turn("sales", "s2", "q1", "SELECT 1", "a1", now=300.0)
    assert store.clear_session("sales", "s2") is True
    assert store.clear_session("sales", "s2") is False


def test_is_followup_question_heuristics():
    assert is_followup_question("Now filter that to US only") is True
    assert is_followup_question("Break it down by category") is True
    assert is_followup_question("What about cancelled orders?") is True
    assert is_followup_question("Exclude Germany instead") is True
    assert is_followup_question("How many customers are in the database?") is False
    assert is_followup_question("Top 5 customers by revenue on completed orders?") is False


def test_multiturn_ask_and_structured_data_end_to_end(monkeypatch):
    mcp_server_mod.clear_caches()

    def fake_fetch(query, params=None, limit=mcp_server_mod.MAX_ROWS):
        if "information_schema.columns" in query:
            return ["table_name", "column_name", "data_type"], [
                ("customers", "id", "integer"),
                ("customers", "name", "text"),
                ("customers", "country", "text"),
            ]
        if "country = 'US'" in query:
            return ["country", "customer_count"], [("US", 12)]
        return ["country", "customer_count"], [("DE", 8), ("IN", 10), ("US", 12)]

    monkeypatch.setattr(mcp_server_mod, "_fetch", fake_fetch)

    seen_llm_messages = []

    def upstream_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body["messages"]
        seen_llm_messages.append(msgs)
        if any(m.get("role") == "tool" for m in msgs):
            return httpx.Response(
                200,
                json={
                    "id": "cmpl-2",
                    "object": "chat.completion",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "There are 12 customers in the US.",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "chat.completion",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_query",
                                        "arguments": json.dumps(
                                            {
                                                "sql": (
                                                    "SELECT country, COUNT(*) AS customer_count "
                                                    "FROM shop.customers WHERE country = 'US' "
                                                    "GROUP BY country"
                                                )
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60},
            },
        )

    store = MemoryStore()
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="test-key",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=64,
        sample_rate=0.0,
        mount_mcp=True,
        cache_prune_interval_seconds=0.0,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream_handler))
    app = create_app(settings=settings, store=store, http_client=client)

    with TestClient(app) as tc:
        # Turn 1: standalone Tier-0 Direct DB query returns structured rows + session_id
        r1 = tc.post(
            "/ask",
            json={
                "question": "How many customers are there in each country?",
                "tenant_id": "sales",
                "session_id": "sess-42",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["route"] == "direct_db"
        assert d1["turn_count"] == 1
        assert d1["used_history"] is False
        assert d1["data"]["columns"] == ["country", "customer_count"]
        assert len(d1["data"]["rows"]) == 3
        assert d1["data"]["chart_spec"] == {
            "kind": "bar",
            "x": "country",
            "y": "customer_count",
        }

        # Turn 2: contextual follow-up escalates with Turn 1 history injected into Tier-2 LLM
        r2 = tc.post(
            "/ask",
            json={
                "question": "Now filter that to US only",
                "tenant_id": "sales",
                "session_id": "sess-42",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["route"] == "llm"
        assert d2["used_history"] is True
        assert d2["turn_count"] == 2
        assert d2["data"]["rows"] == [["US", 12]]
        # Confirm Turn 1 question & SQL were passed to the LLM
        first_llm_call = seen_llm_messages[0]
        assert any(
            m["role"] == "user" and "each country" in str(m.get("content", ""))
            for m in first_llm_call
        )
        assert any(
            m["role"] == "assistant" and "GROUP BY country" in str(m.get("content", ""))
            for m in first_llm_call
        )

        # Clear session via DELETE endpoint
        r_del = tc.delete("/sessions/sess-42", headers={"X-Tenant-Id": "sales"})
        assert r_del.status_code == 200
        assert r_del.json()["cleared"] is True


def test_feedback_flywheel_evicts_on_thumbs_down_and_pins_on_thumbs_up():
    webhook_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "hooks.slack.com" in str(request.url):
            webhook_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(200, json={"ok": True})

    store = MemoryStore()
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="test-key",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=64,
        sample_rate=0.0,
        mount_mcp=False,
        cache_prune_interval_seconds=0.0,
        alert_webhook_url="https://hooks.slack.com/services/T000/B000/XXX",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(settings=settings, store=store, http_client=client)

    with TestClient(app) as tc:
        scope = "acme:gpt-4o-mini:s1:w1"
        q = "What is the average order value for completed orders?"
        bad_sql = "SELECT 999 AS wrong"
        good_sql = "SELECT ROUND(AVG(total), 2) FROM shop.orders"

        # 1. Seed a cached entry and verify it hits
        tc.post(
            "/v1/query-cache/store",
            headers={"X-Tenant-Id": "acme"},
            json={"question": q, "sql": bad_sql, "answer": "$999", "scope": scope},
        )
        hit1 = tc.post(
            "/v1/query-cache/lookup",
            headers={"X-Tenant-Id": "acme"},
            json={"question": q, "scope": scope},
        ).json()
        assert hit1["hit"] is True

        # 2. Thumbs-down immediately evicts the bad cache entry & fires webhook alert
        fb_down = tc.post(
            "/feedback",
            json={
                "tenant_id": "acme",
                "question": q,
                "sql": bad_sql,
                "answer": "$999",
                "rating": "down",
                "comment": "Wrong average",
            },
        )
        assert fb_down.status_code == 200
        down_body = fb_down.json()
        assert down_body["cache_action"] == "evicted"
        assert down_body["evicted_count"] == 1
        assert len(webhook_payloads) == 1
        assert "FEEDBACK_NEGATIVE" in webhook_payloads[0]["text"]

        # Cache lookup is now a clean miss
        hit_after_down = tc.post(
            "/v1/query-cache/lookup",
            headers={"X-Tenant-Id": "acme"},
            json={"question": q, "scope": scope},
        ).json()
        assert hit_after_down["hit"] is False

        # 3. Thumbs-up pins the verified SQL into the active scope
        fb_up = tc.post(
            "/feedback",
            json={
                "tenant_id": "acme",
                "question": q,
                "sql": good_sql,
                "answer": "$142.50",
                "rating": "up",
                "cache_scope": scope,
            },
        )
        assert fb_up.status_code == 200
        assert fb_up.json()["cache_action"] == "pinned"

        # Immediately hits the pinned verified SQL!
        hit_after_up = tc.post(
            "/v1/query-cache/lookup",
            headers={"X-Tenant-Id": "acme"},
            json={"question": q, "scope": scope},
        ).json()
        assert hit_after_up["hit"] is True
        assert hit_after_up["sql"] == good_sql


def test_infer_chart_spec_kpi_line_bar_and_none():
    assert infer_chart_spec(["total_revenue"], [["48250.75"]]) == {
        "kind": "kpi",
        "label": "total_revenue",
        "value": 48250.75,
    }

    assert infer_chart_spec(
        ["order_month", "revenue"],
        [["2025-01", 1200], ["2025-02", 1850]],
    ) == {"kind": "line", "x": "order_month", "y": "revenue"}

    assert infer_chart_spec(
        ["category", "revenue"],
        [["tech", 9500], ["books", 4200], ["toys", 3100]],
    ) == {"kind": "bar", "x": "category", "y": "revenue"}

    assert infer_chart_spec(["name"], [["Alice"], ["Bob"]]) is None
    assert infer_chart_spec([], []) is None
