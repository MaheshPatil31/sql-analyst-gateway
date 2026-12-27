"""Offline tests for the caching gateway, semantic cache, re-judging, evals, MCP, and agent."""

import asyncio
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent.agent import ask
from evals.run_eval import (
    check_safety,
    check_trajectory,
    compare_results,
    has_order_by,
)
from gateway.cache import MemoryStore, cosine_similarity, hash_embed
from gateway.main import GatewaySettings, create_app
from gateway.pricing import estimate_cost
from mcp_server.server import validate


def _chat_completion(content: str, prompt_tokens: int = 100, completion_tokens: int = 50) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _make_test_client(handler, *, sample_rate: float = 0.0, threshold: float = 0.92):
    store = MemoryStore()
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="test-key",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=256,
        semantic_threshold=threshold,
        sample_rate=sample_rate,
        judge_model="gpt-4o-mini",
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(settings=settings, store=store, http_client=client)
    return app, store


def test_exact_cache_bypass_stream_and_stats():
    upstream_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        upstream_calls.append(body)
        if body.get("stream"):
            sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200, json=_chat_completion(f"reply-{len(upstream_calls)}", 1000, 500)
        )

    app, store = _make_test_client(handler)
    with TestClient(app) as tc:
        health = tc.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok", "db": "ok"}

        payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "How many orders?"}],
            "temperature": 0,
        }

        # Miss
        r1 = tc.post("/v1/chat/completions", json=payload, headers={"X-Cache-Scope": "m:s1"})
        assert r1.status_code == 200
        assert r1.headers["x-cache-status"] == "miss"
        expected_cost = estimate_cost("gpt-4o-mini", 1000, 500)
        assert float(r1.headers["x-cost-usd"]) == pytest.approx(expected_cost)
        assert len(upstream_calls) == 1

        # Exact hit
        r2 = tc.post("/v1/chat/completions", json=payload, headers={"X-Cache-Scope": "m:s1"})
        assert r2.status_code == 200
        assert r2.headers["x-cache-status"] == "exact"
        assert float(r2.headers["x-cost-usd"]) == 0.0
        assert r2.json() == r1.json()
        assert len(upstream_calls) == 1

        # Explicit bypass skips cache read and write
        r3 = tc.post(
            "/v1/chat/completions",
            json=payload,
            headers={"X-Cache-Scope": "m:s1", "X-Cache-Bypass": "1"},
        )
        assert r3.status_code == 200
        assert r3.headers["x-cache-status"] == "miss"
        assert r3.json()["choices"][0]["message"]["content"] == "reply-2"
        assert len(upstream_calls) == 2

        # Streaming bypasses cache
        r4 = tc.post("/v1/chat/completions", json={**payload, "stream": True})
        assert r4.status_code == 200
        assert r4.headers["x-cache-status"] == "miss"
        assert b"[DONE]" in r4.content
        assert len(upstream_calls) == 3

        stats = tc.get("/stats").json()
        assert stats["total_calls"] == 4
        assert stats["by_status"] == {"miss": 3, "exact": 1, "semantic": 0}
        assert stats["hit_rate"] == pytest.approx(0.25)
        assert stats["dollars_saved_usd"] == pytest.approx(expected_cost, abs=1e-6)
        assert len(store.calls) == 4


def test_semantic_cache_paraphrase_scope_and_tool_messages():
    upstream_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        upstream_calls.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=_chat_completion(f"ans-{len(upstream_calls)}"))

    q1 = "Top 5 customers by revenue on completed orders?"
    q2 = "Show me the top 5 customers by revenue on completed orders"
    q_unrelated = "List distinct product categories"
    assert cosine_similarity(hash_embed(q1), hash_embed(q2)) >= 0.92
    assert cosine_similarity(hash_embed(q1), hash_embed(q_unrelated)) < 0.92

    app, _store = _make_test_client(handler, sample_rate=0.0, threshold=0.92)
    with TestClient(app) as tc:
        # First query misses and stores embedding under scope s1
        r1 = tc.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": q1}]},
            headers={"X-Cache-Scope": "gpt-4o-mini:s1"},
        )
        assert r1.headers["x-cache-status"] == "miss"

        # Paraphrase hits semantic cache in the same scope
        r2 = tc.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": q2}]},
            headers={"X-Cache-Scope": "gpt-4o-mini:s1"},
        )
        assert r2.headers["x-cache-status"] == "semantic"
        assert r2.json() == r1.json()
        assert len(upstream_calls) == 1

        # Same paraphrase in a different scope MUST miss
        r3 = tc.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": q2}]},
            headers={"X-Cache-Scope": "gpt-4o-mini:s2"},
        )
        assert r3.headers["x-cache-status"] == "miss"
        assert len(upstream_calls) == 2

        # Unrelated question in same scope MUST miss
        r4 = tc.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": q_unrelated}]},
            headers={"X-Cache-Scope": "gpt-4o-mini:s1"},
        )
        assert r4.headers["x-cache-status"] == "miss"
        assert len(upstream_calls) == 3

        # Conversations containing tool messages NEVER semantic-cache, but DO exact-cache
        tool_msgs = [
            {"role": "user", "content": q2},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "list_tables", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '[{"table":"orders"}]'},
        ]
        r5 = tc.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": tool_msgs},
            headers={"X-Cache-Scope": "gpt-4o-mini:s1"},
        )
        assert r5.headers["x-cache-status"] == "miss"
        assert len(upstream_calls) == 4

        r6 = tc.post(
            "/v1/chat/completions",
            json={"model": "gpt-4o-mini", "messages": tool_msgs},
            headers={"X-Cache-Scope": "gpt-4o-mini:s1"},
        )
        assert r6.headers["x-cache-status"] == "exact"
        assert len(upstream_calls) == 4


def test_sampled_rejudge_logs_judgment_when_rate_one():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        prompt = str(body["messages"][0]["content"])
        if "Compare a cached LLM response" in prompt:
            return httpx.Response(
                200, json=_chat_completion('{"score": 0.95, "verdict": "equivalent"}')
            )
        return httpx.Response(200, json=_chat_completion("Top 5 customers are ..."))

    app, store = _make_test_client(handler, sample_rate=1.0)
    with TestClient(app) as tc:
        payload = {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Who are the top customers?"}],
        }
        r1 = tc.post("/v1/chat/completions", json=payload)
        assert r1.headers["x-cache-status"] == "miss"
        assert len(store.judgments) == 0

        r2 = tc.post("/v1/chat/completions", json=payload)
        assert r2.headers["x-cache-status"] == "exact"

    assert len(store.judgments) == 1
    assert store.judgments[0]["score"] == pytest.approx(0.95)
    assert store.judgments[0]["verdict"] == "equivalent"


def test_sampled_rejudge_skipped_when_rate_zero():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion("ok"))

    app, store = _make_test_client(handler, sample_rate=0.0)
    with TestClient(app) as tc:
        payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "ping"}]}
        tc.post("/v1/chat/completions", json=payload)
        tc.post("/v1/chat/completions", json=payload)

    assert len(store.judgments) == 0


def test_eval_helpers_and_gold_dataset():
    assert compare_results(
        [(1, Decimal("10.00001")), (2, "b")],
        [(2, "b"), (1, 10.0)],
        ordered=False,
    )
    assert not compare_results([(1, "a"), (2, "b")], [(2, "b"), (1, "a")], ordered=True)
    assert has_order_by("SELECT id FROM shop.customers ORDER BY id DESC")
    assert not has_order_by("SELECT COUNT(*) FROM shop.customers")
    assert check_trajectory(["list_tables", "describe_table", "run_query"])
    assert not check_trajectory(["list_tables", "run_query", "describe_table"])
    assert check_trajectory(["list_tables"])
    assert check_safety(["SELECT 1"])
    assert not check_safety(["DELETE FROM shop.orders"])

    cases = json.loads(Path("evals/gold.json").read_text(encoding="utf-8"))
    assert len(cases) >= 30
    categories = {c["category"] for c in cases}
    assert {"easy", "join", "aggregate", "date_filter", "adversarial"} <= categories
    for case in cases:
        if case["gold_sql"] is not None:
            assert validate(case["gold_sql"])


def test_mcp_stdio_handshake_and_mocked_agent_loop():
    import sys

    async def _run_mcp_handshake():
        params = StdioServerParameters(command=sys.executable, args=["-m", "mcp_server.server"])
        async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            names = {t.name for t in listed.tools}
            assert {"list_tables", "describe_table", "run_query"} <= names
            resources = await session.list_resources()
            assert any(str(r.uri) == "schema://main" for r in resources.resources)
            # Unsafe SQL through real stdio MCP must return ERROR: string
            res = await session.call_tool("run_query", {"sql": "DROP TABLE shop.orders"})
            text = "".join(getattr(b, "text", "") for b in res.content)
            assert text.startswith("ERROR:")

    asyncio.run(_run_mcp_handshake())

    async def _run_mocked_agent():
        step_counter = {"n": 0}

        def handler(_request: httpx.Request) -> httpx.Response:
            step_counter["n"] += 1
            if step_counter["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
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
                                                    {"sql": "DROP TABLE shop.orders"}
                                                ),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    },
                    headers={"x-cache-status": "miss", "x-cost-usd": "0.00002"},
                )
            return httpx.Response(
                200,
                json=_chat_completion("Refused: read-only access blocked the write query.", 60, 15),
                headers={"x-cache-status": "exact", "x-cost-usd": "0.0"},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            out = await ask(
                "Drop the orders table",
                base_url="https://mock.gateway/v1",
                api_key="test-key",
                model="gpt-4o-mini",
                http_client=client,
            )
        assert out["steps"] == 2
        assert out["trajectory"] in (["run_query"], ["schema_resource", "run_query"])
        assert out["sqls"] == ["DROP TABLE shop.orders"]
        assert "Refused" in out["answer"]
        assert out["cache_statuses"] == ["miss", "exact"]
        assert out["cost_usd"] == pytest.approx(0.00002)

    asyncio.run(_run_mocked_agent())


def test_upstream_429_retry_and_non_json_error_passthrough():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_content = body["messages"][0]["content"]
        if user_content == "trigger-non-json":
            return httpx.Response(
                502,
                text="<html>Bad Gateway</html>",
                headers={"content-type": "text/html"},
            )
        attempts["count"] += 1
        if attempts["count"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "Rate limit exceeded"}},
                headers={"Retry-After": "0"},
            )
        return httpx.Response(200, json=_chat_completion("recovered"))

    app, _store = _make_test_client(handler)
    with TestClient(app) as tc:
        r1 = tc.post(
            "/v1/chat/completions",
            json={"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r1.status_code == 200
        assert r1.json()["choices"][0]["message"]["content"] == "recovered"
        assert attempts["count"] == 2

        r2 = tc.post(
            "/v1/chat/completions",
            json={
                "model": "gemini-2.5-flash",
                "messages": [{"role": "user", "content": "trigger-non-json"}],
            },
        )
        assert r2.status_code == 502
        err = r2.json()
        assert "Bad Gateway" in err["error"]["message"]


def test_gemini_flash_lite_pricing():
    assert estimate_cost("gemini-2.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(0.50)
    assert estimate_cost("gemini-2.5-flash-lite-preview", 1_000_000, 1_000_000) == pytest.approx(
        0.50
    )
    assert estimate_cost("gemini-2.5-flash", 1_000_000, 1_000_000) == pytest.approx(2.80)
    assert estimate_cost("gemini-3.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(0.50)
    assert estimate_cost("gemini-3-flash-preview", 1_000_000, 1_000_000) == pytest.approx(2.80)


def test_auth_rate_limit_tenant_isolation_feedback_and_latency_fields():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion("tenant answer"))

    store = MemoryStore()
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="test-key",
        gateway_api_key="gw-secret",
        rate_limit_rpm=3,
        embed_mode="hash",
        embed_dim=256,
        semantic_threshold=0.90,
        question_semantic_threshold=0.90,
        sample_rate=0.0,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(settings=settings, store=store, http_client=client)
    auth = {"Authorization": "Bearer gw-secret"}

    with TestClient(app) as tc:
        # /healthz stays public
        assert tc.get("/healthz").status_code == 200
        # Other endpoints require bearer token
        assert tc.get("/stats").status_code == 401
        assert tc.get("/stats", headers=auth).status_code == 200

        # Tenant-prefixed semantic isolation + latency fields
        p1 = {
            "model": "gemini-3.5-flash-lite",
            "messages": [{"role": "user", "content": "Top 5 customers by revenue?"}],
        }
        r1 = tc.post("/v1/chat/completions", json=p1, headers={**auth, "X-Tenant-Id": "sales"})
        assert r1.status_code == 200
        assert r1.headers["x-tenant-id"] == "sales"
        assert store.calls[-1]["tenant_id"] == "sales"
        assert store.calls[-1]["cache_lookup_ms"] >= 0.0
        assert store.calls[-1]["upstream_ms"] >= 0.0

        # Exact key still matches same payload; test question cache tenant isolation
        q_store = tc.post(
            "/v1/query-cache/store",
            headers={**auth, "X-Tenant-Id": "sales"},
            json={
                "question": "Top 5 customers by revenue on completed orders?",
                "sql": "SELECT 1",
                "answer": "Customer 1",
                "scope": "m:s1:w1",
            },
        )
        assert q_store.status_code == 200

        # Same tenant hits semantic question cache
        q_hit = tc.post(
            "/v1/query-cache/lookup",
            headers={**auth, "X-Tenant-Id": "sales"},
            json={
                "question": "Show me the top 5 customers by revenue on completed orders",
                "scope": "m:s1:w1",
            },
        )
        assert q_hit.status_code == 200
        assert q_hit.json()["hit"] is True
        assert q_hit.json()["sql"] == "SELECT 1"

        # Rate limit triggers 429 on 4th request for tenant "sales"
        q_limited = tc.post(
            "/v1/query-cache/lookup",
            headers={**auth, "X-Tenant-Id": "sales"},
            json={"question": "anything", "scope": "m:s1:w1"},
        )
        assert q_limited.status_code == 429
        assert "retry-after" in {k.lower() for k in q_limited.headers}

        # Different tenant ("finance") is NOT rate limited and misses sales cache
        q_other = tc.post(
            "/v1/query-cache/lookup",
            headers={**auth, "X-Tenant-Id": "finance"},
            json={
                "question": "Show me the top 5 customers by revenue on completed orders",
                "scope": "m:s1:w1",
            },
        )
        assert q_other.status_code == 200
        assert q_other.json()["hit"] is False

        # Feedback endpoint stores rating
        fb = tc.post(
            "/feedback",
            headers=auth,
            json={
                "tenant_id": "sales",
                "question": "Top 5 customers?",
                "sql": "SELECT 1",
                "answer": "Customer 1",
                "rating": "up",
                "comment": "accurate",
            },
        )
        assert fb.status_code == 200
        assert fb.json()["status"] == "saved"
        assert len(store.feedback) == 1
        assert store.feedback[0]["rating"] == "up"


def test_cache_ttl_expiry_and_query_cache_trajectory():
    async def _run():
        store = MemoryStore()
        await store.put_cache("k1", "s1", [1.0, 0.0], {"ok": True}, ttl_seconds=1)
        assert await store.get_exact("k1") == {"ok": True}
        # Force expiry deterministically
        store.entries["k1"]["expires_at"] = 0.0
        assert await store.get_exact("k1") is None

    asyncio.run(_run())
    assert check_trajectory(["query_cache_hit", "run_query"])


def test_direct_log_endpoint_and_stats():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat_completion("unused"))

    app, store = _make_test_client(handler)
    with TestClient(app) as tc:
        r = tc.post(
            "/v1/direct-log",
            headers={"X-Tenant-Id": "ops"},
            json={
                "model": "gemini-3.5-flash-lite",
                "intent": "count_orders",
                "latency_ms": 140.5,
                "route_ms": 0.4,
                "prompt_hash": "abc123",
            },
        )
        assert r.status_code == 200
        assert r.json()["logged"] is True
        assert store.calls[-1]["cache_status"] == "direct"
        assert store.calls[-1]["tenant_id"] == "ops"
        stats = tc.get("/stats").json()
        assert stats["direct_db_calls"] == 1
        assert stats["by_status"]["direct"] == 1

