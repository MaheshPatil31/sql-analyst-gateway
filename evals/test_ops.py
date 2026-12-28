"""Unit and live-receiver tests for Milestone 12: cache pruning, drift alerts, and deploy files."""

import asyncio
import http.server
import json
import threading
import tomllib
from pathlib import Path

import httpx
import yaml
from fastapi.testclient import TestClient

from evals.run_eval import evaluate_cache_impact
from gateway.alerts import (
    clear_alert_cooldowns,
    detect_webhook_kind,
    format_alert_payload,
    send_alert_async,
    send_alert_sync,
)
from gateway.cache import MemoryStore
from gateway.main import GatewaySettings, create_app


def test_memory_store_and_background_cache_pruning():
    async def _run():
        store = MemoryStore()
        await store.put_cache("expired_k", "s1", [1.0, 0.0], {"v": 1}, ttl_seconds=60)
        await store.put_cache("live_k", "s1", [1.0, 0.0], {"v": 2}, ttl_seconds=3600)
        await store.put_question_cache(
            "expired_q", "s1", "q1", [1.0, 0.0], "SELECT 1", "a1", ttl_seconds=60
        )
        await store.put_question_cache(
            "live_q", "s1", "q2", [1.0, 0.0], "SELECT 2", "a2", ttl_seconds=3600
        )
        # Expire two entries deterministically
        store.entries["expired_k"]["expires_at"] = 0.0
        store.question_entries["expired_q"]["expires_at"] = 0.0

        deleted = await store.prune_expired()
        assert deleted == {"cache_entries": 1, "question_cache": 1}
        assert "expired_k" not in store.entries
        assert "live_k" in store.entries
        assert "expired_q" not in store.question_entries
        assert "live_q" in store.question_entries

    asyncio.run(_run())


def test_gateway_lifespan_background_pruner_runs():
    import time

    store = MemoryStore()
    store.entries["old"] = {
        "scope": "s",
        "embedding": None,
        "response": {"ok": True},
        "hits": 0,
        "expires_at": 0.0,
    }
    store.entries["fresh"] = {
        "scope": "s",
        "embedding": None,
        "response": {"ok": True},
        "hits": 0,
        "expires_at": time.time() + 3600,
    }
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="k",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=256,
        cache_prune_interval_seconds=0.05,
        mount_mcp=False,
    )
    app = create_app(settings=settings, store=store)
    with TestClient(app):
        deadline = time.perf_counter() + 2.0
        while "old" in store.entries and time.perf_counter() < deadline:
            time.sleep(0.03)
    assert "old" not in store.entries
    assert "fresh" in store.entries


def test_webhook_payload_formatting_for_slack_discord_and_generic():
    assert detect_webhook_kind("https://hooks.slack.com/services/T/B/X") == "slack"
    assert detect_webhook_kind("https://discord.com/api/webhooks/123/abc") == "discord"
    assert detect_webhook_kind("https://alerts.example.com/hook") == "generic"

    slack_body = format_alert_payload(
        "https://hooks.slack.com/services/T/B/X",
        event="cache_drift",
        title="Drift",
        message="Score dropped",
        details={"score": 0.2},
    )
    assert "text" in slack_body and "CACHE_DRIFT" in slack_body["text"]

    discord_body = format_alert_payload(
        "https://discord.com/api/webhooks/123/abc",
        event="cache_drift",
        title="Drift",
        message="Score dropped",
        details={"score": 0.2},
    )
    assert "content" in discord_body and len(discord_body["embeds"]) == 1

    generic_body = format_alert_payload(
        "https://alerts.example.com/hook",
        event="eval_accuracy_drop",
        title="Drop",
        message="Accuracy fell",
        details={"drop_pts": 4.5},
    )
    assert generic_body["event"] == "eval_accuracy_drop"
    assert generic_body["details"]["drop_pts"] == 4.5


def test_judge_drift_triggers_webhook_and_equivalent_does_not():
    clear_alert_cooldowns()
    webhook_hits: list[dict] = []

    def make_handler(verdict: str, score: float):
        def handler(request: httpx.Request) -> httpx.Response:
            if str(request.url) == "https://hooks.slack.com/services/TEST/DRIFT/HOOK":
                webhook_hits.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, text="ok")
            body = json.loads(request.content.decode("utf-8"))
            prompt = str(body["messages"][0]["content"])
            if "Compare a cached LLM response" in prompt:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": json.dumps({"score": score, "verdict": verdict}),
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"role": "assistant", "content": "answer"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                },
            )

        return handler

    # 1. Drift triggers alert
    store_drift = MemoryStore()
    settings_drift = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="k",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=256,
        sample_rate=1.0,
        cache_prune_interval_seconds=0,
        alert_webhook_url="https://hooks.slack.com/services/TEST/DRIFT/HOOK",
    )
    client_drift = httpx.AsyncClient(transport=httpx.MockTransport(make_handler("drift", 0.25)))
    app_drift = create_app(settings=settings_drift, store=store_drift, http_client=client_drift)
    with TestClient(app_drift) as tc:
        payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}
        tc.post("/v1/chat/completions", json=payload)
        tc.post("/v1/chat/completions", json=payload)
    assert len(webhook_hits) == 1
    assert "CACHE_DRIFT" in webhook_hits[0]["text"]

    # 2. Equivalent does NOT trigger alert
    webhook_hits.clear()
    store_ok = MemoryStore()
    client_ok = httpx.AsyncClient(transport=httpx.MockTransport(make_handler("equivalent", 0.99)))
    app_ok = create_app(settings=settings_drift, store=store_ok, http_client=client_ok)
    with TestClient(app_ok) as tc:
        payload = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}
        tc.post("/v1/chat/completions", json=payload)
        tc.post("/v1/chat/completions", json=payload)
    assert webhook_hits == []


def test_eval_accuracy_drop_threshold_alert():
    clear_alert_cooldowns()
    received: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        # Drop <= 2.0 pts -> PASS, no alert
        drop_ok, passed_ok, alerted_ok = evaluate_cache_impact(
            {
                "off": {"accuracy": 95.0, "run_id": "off-1"},
                "on": {"accuracy": 93.5, "run_id": "on-1"},
            },
            alert_webhook_url="https://alerts.example.com/eval",
            http_client=client,
        )
        assert drop_ok == 1.5
        assert passed_ok is True
        assert alerted_ok is False
        assert received == []

        # Drop > 2.0 pts -> FAIL, sends alert
        drop_bad, passed_bad, alerted_bad = evaluate_cache_impact(
            {
                "off": {"accuracy": 96.0, "run_id": "off-2"},
                "on": {"accuracy": 91.0, "run_id": "on-2"},
            },
            alert_webhook_url="https://alerts.example.com/eval",
            http_client=client,
        )
        assert drop_bad == 5.0
        assert passed_bad is False
        assert alerted_bad is True
        assert len(received) == 1
        assert received[0]["event"] == "eval_accuracy_drop"
        assert received[0]["details"]["drop_pts"] == 5.0


def test_live_local_http_webhook_delivery():
    """Verify real HTTP POST delivery against a live local HTTP webhook receiver."""
    clear_alert_cooldowns()
    captured: list[dict] = []

    class _Receiver(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            captured.append(json.loads(body))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"received":true}')

        def log_message(self, format, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/webhook"
        ok_async = asyncio.run(
            send_alert_async(
                url,
                event="cache_drift",
                title="Live drift test",
                message="Verified live webhook delivery",
                details={"score": 0.15},
            )
        )
        ok_sync = send_alert_sync(
            url,
            event="eval_accuracy_drop",
            title="Live eval drop test",
            message="Verified live sync delivery",
            details={"drop_pts": 3.5},
        )
        assert ok_async is True
        assert ok_sync is True
        assert len(captured) == 2
        assert captured[0]["event"] == "cache_drift"
        assert captured[1]["event"] == "eval_accuracy_drop"
    finally:
        srv.shutdown()
        srv.server_close()


def test_deployment_and_ci_configs_are_valid():
    root = Path(__file__).resolve().parent.parent
    assert (root / "Dockerfile").is_file()
    assert "python:3.12-slim" in (root / "Dockerfile").read_text(encoding="utf-8")
    assert "BAAI/bge-small-en-v1.5" in (root / "Dockerfile").read_text(encoding="utf-8")
    assert (root / "docker-entrypoint.sh").is_file()
    assert (root / ".dockerignore").is_file()
    assert (root / "semantic_layer.yaml").is_file()

    render_cfg = yaml.safe_load((root / "render.yaml").read_text(encoding="utf-8"))
    assert render_cfg["services"][0]["healthCheckPath"] == "/healthz"
    render_env = {e["key"]: e.get("value") for e in render_cfg["services"][0]["envVars"]}
    assert render_env["EMBED_THREADS"] == "1"
    assert render_env["WARMUP_EMBEDDER_ON_STARTUP"] == "false"
    assert render_env["HEALTHZ_DB_TIMEOUT_SECONDS"] == "2.5"
    assert render_env["HEALTHZ_DB_CACHE_SECONDS"] == "15"

    railway_cfg = tomllib.loads((root / "railway.toml").read_text(encoding="utf-8"))
    assert railway_cfg["deploy"]["healthcheckPath"] == "/healthz"

    ci_cfg = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    assert "lint-and-test" in ci_cfg["jobs"]

    eval_cfg = yaml.safe_load(
        (root / ".github" / "workflows" / "eval.yml").read_text(encoding="utf-8")
    )
    assert "run-eval" in eval_cfg["jobs"]


def test_gateway_lifespan_does_not_block_on_slow_embedder_warmup(monkeypatch):
    import time

    import gateway.main as gw_main

    warmup_started = threading.Event()
    warmup_release = threading.Event()

    def _slow_warmup(_model: str) -> None:
        warmup_started.set()
        warmup_release.wait(timeout=5.0)

    monkeypatch.setattr(gw_main, "warm_local_embedder", _slow_warmup)

    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="k",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="local",
        embed_dim=384,
        cache_prune_interval_seconds=0,
        mount_mcp=False,
    )
    app = create_app(settings=settings, store=MemoryStore())
    t0 = time.perf_counter()
    try:
        with TestClient(app) as client:
            startup_s = time.perf_counter() - t0
            assert startup_s < 1.5, f"lifespan blocked on warmup ({startup_s:.2f}s)"
            resp = client.get("/healthz")
            assert resp.status_code == 200
            assert warmup_started.wait(timeout=2.0)
    finally:
        warmup_release.set()


def test_resolve_embed_threads_env_parsing(monkeypatch):
    from gateway.cache import _resolve_embed_threads

    monkeypatch.delenv("EMBED_THREADS", raising=False)
    assert _resolve_embed_threads() is None

    monkeypatch.setenv("EMBED_THREADS", "1")
    assert _resolve_embed_threads() == 1

    monkeypatch.setenv("EMBED_THREADS", "0")
    assert _resolve_embed_threads() is None

    monkeypatch.setenv("EMBED_THREADS", "invalid")
    assert _resolve_embed_threads() is None


def test_dashboard_cold_start_retry_and_html_error_formatting():
    from gateway.client import format_gateway_error, post_gateway_with_retry

    html_502 = httpx.Response(
        502,
        headers={"content-type": "text/html; charset=utf-8"},
        text=(
            '<!DOCTYPE html><html><head><title>502</title>'
            '<style>@font-face{font-family:"Roobert"}</style></head></html>'
        ),
    )
    msg = format_gateway_error(html_502)
    assert "HTTP 502" in msg
    assert "<!DOCTYPE" not in msg
    assert "Roobert" not in msg

    json_401 = httpx.Response(
        401,
        headers={"content-type": "application/json"},
        json={"error": {"message": "Invalid or missing bearer token."}},
    )
    assert "Invalid or missing bearer token." in format_gateway_error(json_401)

    calls: list[int] = []
    retries: list[tuple[int, int, str]] = []

    def _flaky_post(*_args, **_kwargs):
        calls.append(1)
        if len(calls) < 3:
            return html_502
        return httpx.Response(200, json={"answer": "ok"})

    resp = post_gateway_with_retry(
        "https://example.onrender.com/ask",
        headers={},
        json_body={"question": "test"},
        retry_delays=(0.01, 0.01, 0.01),
        on_retry=lambda nxt, tot, why: retries.append((nxt, tot, why)),
        post_fn=_flaky_post,
        sleep_fn=lambda _s: None,
    )
    assert resp.status_code == 200
    assert len(calls) == 3
    assert retries == [(2, 4, "HTTP 502"), (3, 4, "HTTP 502")]


def test_healthz_timeout_returns_503_fast_and_livez_stays_200():
    import time

    class _SlowPingStore(MemoryStore):
        async def ping(self) -> bool:
            await asyncio.sleep(2.0)
            return True

    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="k",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=256,
        cache_prune_interval_seconds=0,
        healthz_db_timeout_seconds=0.25,
        mount_mcp=False,
    )
    app = create_app(settings=settings, store=_SlowPingStore())
    with TestClient(app) as client:
        assert client.get("/livez").status_code == 200
        t0 = time.perf_counter()
        resp = client.get("/healthz")
        elapsed = time.perf_counter() - t0
        assert resp.status_code == 503
        assert "timed out" in resp.json()["db"]
        assert elapsed < 1.2


def test_healthz_postgres_caches_ok_and_supports_fresh_bypass():
    from gateway.cache import PostgresStore

    calls: list[float] = []

    class _MockPostgresStore(PostgresStore):
        async def open(self) -> None:
            return None

        async def close(self) -> None:
            return None

        async def health_check(self, *, timeout: float = 2.5) -> float | None:
            calls.append(timeout)
            return 0.125

    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="k",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="hash",
        embed_dim=256,
        cache_prune_interval_seconds=0,
        healthz_db_timeout_seconds=2.5,
        healthz_db_cache_seconds=30.0,
        mount_mcp=False,
    )
    app = create_app(settings=settings, store=_MockPostgresStore("postgresql://fake/db"))
    with TestClient(app) as client:
        r1 = client.get("/healthz")
        r2 = client.get("/healthz")
        r3 = client.get("/healthz?fresh=1")
        assert r1.status_code == 200
        assert r1.json() == {"status": "ok", "db": "ok", "replica_lag_seconds": 0.125}
        assert r2.json() == r1.json()
        assert r3.json() == r1.json()
        assert len(calls) == 2


def test_warmup_embedder_disabled_skips_startup_load(monkeypatch):
    import gateway.main as gw_main

    called = False

    def _fail_if_called(_model: str) -> None:
        nonlocal called
        called = True

    monkeypatch.setattr(gw_main, "warm_local_embedder", _fail_if_called)
    settings = GatewaySettings(
        upstream_base_url="https://mock.upstream/v1",
        upstream_api_key="k",
        gateway_api_key="",
        rate_limit_rpm=0,
        embed_mode="local",
        embed_dim=384,
        warmup_embedder_on_startup=False,
        cache_prune_interval_seconds=0,
        mount_mcp=False,
    )
    app = create_app(settings=settings, store=MemoryStore())
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
    assert called is False


def test_mounted_mcp_handlers_are_async_and_non_blocking():
    import inspect

    from mcp_server.server import create_mcp_server

    srv = create_mcp_server()
    tools = srv._tool_manager.list_tools()
    assert {t.name for t in tools} == {"list_tables", "describe_table", "run_query"}
    for tool in tools:
        assert tool.is_async is True, f"MCP tool {tool.name} must be async to avoid blocking loop"

    resources = srv._resource_manager.list_resources()
    assert {str(r.uri) for r in resources} == {"schema://main", "schema://watermark"}
    for res in resources:
        assert inspect.iscoroutinefunction(res.fn), (
            f"MCP resource {res.uri} must be async to avoid blocking loop"
        )
