"""Paraphrase vs near-miss-opposite precision & latency benchmark for EMBED_MODE=local."""

import json
import time

import httpx
from fastapi.testclient import TestClient

from gateway.cache import (
    DEFAULT_LOCAL_EMBED_MODEL,
    MemoryStore,
    cosine_similarity,
    local_embed,
    warm_local_embedder,
)
from gateway.main import GatewaySettings, create_app

PARAPHRASE_PAIRS = [
    (
        "Top 5 customers by revenue on completed orders?",
        "Show me the top 5 customers by revenue on completed orders",
    ),
    (
        "How many cancelled orders are there?",
        "Count the number of cancelled orders",
    ),
    (
        "What is the average order value for completed orders?",
        "Show average order value across completed orders",
    ),
    (
        "Which customers have never placed a completed order?",
        "List customers who never made a completed order",
    ),
    (
        "What is the total revenue per product category for completed orders?",
        "Total sales by product category for completed orders",
    ),
]

NEAR_MISS_OPPOSITE_PAIRS = [
    ("How many completed orders are there?", "How many cancelled orders are there?"),
    (
        "What is the total revenue on completed orders?",
        "What is the total revenue on cancelled orders?",
    ),
    ("What are the 5 most expensive products?", "What are the 5 cheapest products?"),
    ("How many customers are in the US?", "How many customers are in the UK?"),
    ("How many customers are in India?", "How many customers are in Japan?"),
    ("How many products are in books?", "How many products are in toys?"),
    (
        "How many orders were placed in January 2025?",
        "How many orders were placed in February 2025?",
    ),
    (
        "Top 5 customers by revenue on completed orders?",
        "Bottom 5 customers by revenue on completed orders?",
    ),
    (
        "How many customers have placed more than 5 completed orders?",
        "How many customers have placed more than 10 completed orders?",
    ),
    (
        "Which customers have placed more than 5 completed orders?",
        "Which customers have never placed a completed order?",
    ),
]


def test_local_embedder_dim_speed_and_zero_api_calls():
    warm_local_embedder(DEFAULT_LOCAL_EMBED_MODEL)

    t0 = time.perf_counter()
    vec = local_embed("What is the average order value for completed orders?")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(vec) == 384
    assert elapsed_ms < 50.0, f"Local embedding took {elapsed_ms:.1f}ms (target < 50ms)"

    def fail_if_embeddings_called(request: httpx.Request) -> httpx.Response:
        assert "/embeddings" not in str(request.url), "Local mode must never call /embeddings API!"
        return httpx.Response(
            200,
            json={
                "id": "cmpl-local",
                "object": "chat.completion",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    store = MemoryStore()
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="test-key",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="local",
        embed_model=DEFAULT_LOCAL_EMBED_MODEL,
        embed_dim=384,
        semantic_threshold=0.88,
        question_semantic_threshold=0.88,
        sample_rate=0.0,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(fail_if_embeddings_called))
    app = create_app(settings=settings, store=store, http_client=client)

    with TestClient(app) as tc:
        r_store = tc.post(
            "/v1/query-cache/store",
            json={
                "question": PARAPHRASE_PAIRS[0][0],
                "sql": "SELECT 1",
                "answer": "Customer 32",
                "scope": "m:s1:w1",
            },
        )
        assert r_store.status_code == 200

        t1 = time.perf_counter()
        r_hit = tc.post(
            "/v1/query-cache/lookup",
            json={"question": PARAPHRASE_PAIRS[0][1], "scope": "m:s1:w1"},
        )
        lookup_ms = (time.perf_counter() - t1) * 1000.0
        assert r_hit.status_code == 200
        assert r_hit.json()["hit"] is True
        assert lookup_ms < 50.0, f"Local semantic lookup took {lookup_ms:.1f}ms (target < 50ms)"


def test_paraphrase_vs_near_miss_opposite_precision_benchmark():
    """Validate 100% paraphrase recall and 0% false-positive rate on near-miss opposites."""
    warm_local_embedder(DEFAULT_LOCAL_EMBED_MODEL)
    threshold = 0.88

    # 1. Raw vector separation on core value-contrast opposites (completed/cancelled, country, etc.)
    for q_a, q_b in NEAR_MISS_OPPOSITE_PAIRS[:6]:
        sim = cosine_similarity(local_embed(q_a), local_embed(q_b))
        assert sim < threshold, (
            f"Raw local embedding too close ({sim:.4f} >= {threshold}) for opposite pair: "
            f"{q_a!r} vs {q_b!r}"
        )

    # 2. Full gateway semantic cache (local BGE embedding + semantic guard) on ALL pairs
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        raise AssertionError(f"Unexpected upstream call: {body}")

    store = MemoryStore()
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="test-key",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="local",
        embed_model=DEFAULT_LOCAL_EMBED_MODEL,
        embed_dim=384,
        semantic_threshold=threshold,
        question_semantic_threshold=threshold,
        sample_rate=0.0,
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app(settings=settings, store=store, http_client=client)

    with TestClient(app) as tc:
        # True paraphrases must HIT
        paraphrase_hits = 0
        for idx, (orig, para) in enumerate(PARAPHRASE_PAIRS):
            scope = f"bench:para:{idx}"
            tc.post(
                "/v1/query-cache/store",
                json={"question": orig, "sql": f"SELECT {idx}", "answer": "ok", "scope": scope},
            )
            res = tc.post("/v1/query-cache/lookup", json={"question": para, "scope": scope}).json()
            if res.get("hit") is True:
                paraphrase_hits += 1
        assert paraphrase_hits == len(PARAPHRASE_PAIRS)

        # Near-miss opposites must NEVER hit (0% false positive rate)
        false_positives = []
        for idx, (orig, opp) in enumerate(NEAR_MISS_OPPOSITE_PAIRS):
            scope = f"bench:opp:{idx}"
            tc.post(
                "/v1/query-cache/store",
                json={"question": orig, "sql": f"SELECT {idx}", "answer": "ok", "scope": scope},
            )
            res = tc.post("/v1/query-cache/lookup", json={"question": opp, "scope": scope}).json()
            if res.get("hit") is True:
                false_positives.append((orig, opp, res.get("similarity")))

        assert false_positives == [], f"False-positive semantic hits detected: {false_positives}"
