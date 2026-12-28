"""OpenAI-compatible FastAPI gateway with caching, auth, rate limiting, and re-judging."""

import asyncio
import hashlib
import hmac
import math
import random
import sys
import time
from contextlib import asynccontextmanager, suppress
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import BackgroundTasks, FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic_settings import BaseSettings, SettingsConfigDict

from agent.agent import ask as agent_ask
from db.refresh_rollups import configured_rollup_views, refresh_materialized_views_async
from gateway.alerts import send_alert_async
from gateway.cache import (
    PostgresStore,
    SessionHistoryStore,
    SlidingWindowLimiter,
    embed_text,
    first_user_message,
    has_tool_messages,
    make_exact_key,
    post_with_retry,
    scoped_semantic_key,
    warm_local_embedder,
)
from gateway.judge import rejudge_cache_hit
from gateway.pricing import estimate_cost
from mcp_server.server import close_pool as close_mcp_pool
from mcp_server.server import create_mcp_server
from mcp_server.server import warm_pool as warm_mcp_pool

load_dotenv()


class GatewaySettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    admin_database_url: str = "postgresql://postgres:postgres@localhost:5432/analyst_db"
    upstream_base_url: str = ""
    upstream_api_key: str = ""
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    gateway_api_key: str = ""
    rate_limit_rpm: int = 60
    cache_ttl_seconds: int = 3600
    embed_mode: str = "hash"
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 1536
    semantic_threshold: float = 0.92
    question_semantic_threshold: float = 0.92
    sample_rate: float = 0.05
    judge_model: str = "gpt-4o-mini"
    upstream_max_retries: int = 3
    upstream_retry_base_delay: float = 1.5
    mcp_server_url: str = ""
    mount_mcp: bool = True
    cache_prune_interval_seconds: float = 300.0
    rollup_refresh_interval_seconds: float = 0.0
    warmup_embedder_on_startup: bool = True
    healthz_db_timeout_seconds: float = 2.5
    healthz_db_cache_seconds: float = 15.0
    alert_webhook_url: str = ""

    @property
    def resolved_upstream_base_url(self) -> str:
        return (self.upstream_base_url or self.llm_base_url or "https://api.openai.com/v1").rstrip(
            "/"
        )

    @property
    def resolved_upstream_api_key(self) -> str:
        return self.upstream_api_key or self.llm_api_key or ""


def _usage_tokens(body: dict[str, Any]) -> tuple[int, int]:
    usage = body.get("usage") or {}
    return int(usage.get("prompt_tokens", 0) or 0), int(usage.get("completion_tokens", 0) or 0)


def _run_agent_in_thread(**kwargs: Any) -> dict[str, Any]:
    """Run agent.ask in a fresh default event loop so stdio MCP works on Windows."""
    return asyncio.run(agent_ask(**kwargs))


class _MCPAuthASGI:
    """ASGI wrapper enforcing Gateway Bearer token on mounted /mcp when configured."""

    def __init__(self, inner_app: Any, api_key: str):
        self._inner = inner_app
        self._api_key = api_key

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if self._api_key and scope.get("type") == "http":
            headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
            raw_auth = headers.get(b"authorization", b"").decode("latin-1")
            token = raw_auth[7:].strip() if raw_auth.lower().startswith("bearer ") else ""
            if not token or not hmac.compare_digest(token, self._api_key):
                resp = JSONResponse(
                    status_code=401,
                    content={"error": {"message": "Invalid or missing bearer token."}},
                )
                await resp(scope, receive, send)
                return
        await self._inner(scope, receive, send)


def create_app(
    settings: GatewaySettings | None = None,
    store: Any = None,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = settings or GatewaySettings()
    backing_store = store or PostgresStore(cfg.admin_database_url)
    limiter = SlidingWindowLimiter(cfg.rate_limit_rpm, window_seconds=60.0)
    session_store = SessionHistoryStore(max_turns=5, ttl_seconds=1800.0)
    owns_client = http_client is None
    client = http_client
    mcp_srv = create_mcp_server() if cfg.mount_mcp else None
    mcp_http_app = mcp_srv.streamable_http_app() if mcp_srv is not None else None
    internal_client: httpx.AsyncClient | None = None
    external_mcp_client: httpx.AsyncClient | None = None
    healthz_cache: tuple[float, dict[str, Any]] | None = None

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        nonlocal client, internal_client, external_mcp_client
        await backing_store.open()
        if owns_client:
            client = httpx.AsyncClient(timeout=120)
        internal_headers: dict[str, str] = {}
        if cfg.gateway_api_key:
            internal_headers["Authorization"] = f"Bearer {cfg.gateway_api_key}"
        internal_client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=fastapi_app),
            base_url="http://gateway.local",
            headers=internal_headers,
            timeout=120,
        )
        if cfg.mcp_server_url:
            external_mcp_client = httpx.AsyncClient(headers=internal_headers, timeout=60)
        async def _startup_warmup() -> None:
            if mcp_srv is not None and isinstance(backing_store, PostgresStore):
                try:
                    await asyncio.to_thread(warm_mcp_pool)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - best-effort warmup
                    print(f"[gateway] mcp warmup skipped: {e}", file=sys.stderr)
            if cfg.warmup_embedder_on_startup and cfg.embed_mode.strip().lower() == "local":
                try:
                    await asyncio.to_thread(warm_local_embedder, cfg.embed_model)
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - best-effort warmup
                    print(f"[gateway] local embedder warmup skipped: {e}", file=sys.stderr)

        async def _prune_loop() -> None:
            while True:
                await asyncio.sleep(cfg.cache_prune_interval_seconds)
                try:
                    await backing_store.prune_expired()
                    session_store.prune_expired()
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - background pruning must never crash gateway
                    print(f"[gateway] cache prune failed: {e}", file=sys.stderr)

        async def _rollup_refresh_loop() -> None:
            while True:
                await asyncio.sleep(cfg.rollup_refresh_interval_seconds)
                try:
                    schema, views = configured_rollup_views()
                    if views:
                        await refresh_materialized_views_async(
                            cfg.admin_database_url, schema, views, concurrently=True
                        )
                except asyncio.CancelledError:
                    raise
                except Exception as e:  # noqa: BLE001 - background refresh must never crash gateway
                    print(f"[gateway] rollup refresh failed: {e}", file=sys.stderr)

        warmup_needed = (mcp_srv is not None and isinstance(backing_store, PostgresStore)) or (
            cfg.warmup_embedder_on_startup and cfg.embed_mode.strip().lower() == "local"
        )
        warmup_task = asyncio.create_task(_startup_warmup()) if warmup_needed else None
        prune_task = (
            asyncio.create_task(_prune_loop()) if cfg.cache_prune_interval_seconds > 0 else None
        )
        rollup_task = (
            asyncio.create_task(_rollup_refresh_loop())
            if cfg.rollup_refresh_interval_seconds > 0 and isinstance(backing_store, PostgresStore)
            else None
        )
        try:
            if mcp_srv is not None:
                async with mcp_srv.session_manager.run():
                    yield
            else:
                yield
        finally:
            for bg_task in (warmup_task, prune_task, rollup_task):
                if bg_task is not None:
                    bg_task.cancel()
                    with suppress(asyncio.CancelledError):
                        await bg_task
            if external_mcp_client is not None:
                await external_mcp_client.aclose()
                external_mcp_client = None
            if internal_client is not None:
                await internal_client.aclose()
                internal_client = None
            if owns_client and client is not None:
                await client.aclose()
            if mcp_srv is not None and isinstance(backing_store, PostgresStore):
                await asyncio.to_thread(close_mcp_pool)
            await backing_store.close()

    app = FastAPI(title="SQL Analyst Gateway", lifespan=lifespan)

    def _get_client() -> httpx.AsyncClient:
        nonlocal client
        if client is None:
            client = httpx.AsyncClient(timeout=120)
        return client

    def _check_auth(request: Request) -> JSONResponse | None:
        if not cfg.gateway_api_key:
            return None
        auth = request.headers.get("authorization", "")
        token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
        if not token or not hmac.compare_digest(token, cfg.gateway_api_key):
            return JSONResponse(
                status_code=401,
                content={"error": {"message": "Invalid or missing bearer token."}},
            )
        return None

    def _resolve_tenant_and_scope(request: Request, fallback_scope: str) -> tuple[str, str]:
        tenant_id = (request.headers.get("x-tenant-id") or "default").strip() or "default"
        raw_scope = (request.headers.get("x-cache-scope") or fallback_scope).strip()
        prefix = f"{tenant_id}:"
        scope = raw_scope if raw_scope.startswith(prefix) else f"{prefix}{raw_scope}"
        return tenant_id, scope

    def _check_rate_limit(tenant_id: str) -> JSONResponse | None:
        allowed, retry_after = limiter.allow(tenant_id)
        if not allowed:
            retry_s = str(max(1, math.ceil(retry_after)))
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": retry_s},
                content={
                    "error": {
                        "message": f"Rate limit exceeded for tenant '{tenant_id}'. "
                        f"Retry in {retry_s}s."
                    }
                },
            )
        return None

    @app.get("/livez")
    async def livez():
        return {"status": "ok"}

    @app.get("/healthz")
    async def healthz(request: Request):
        nonlocal healthz_cache
        fresh = request.query_params.get("fresh", "").strip().lower() in ("1", "true", "yes")
        now = time.monotonic()
        if (
            not fresh
            and isinstance(backing_store, PostgresStore)
            and cfg.healthz_db_cache_seconds > 0
            and healthz_cache is not None
            and (now - healthz_cache[0]) < cfg.healthz_db_cache_seconds
        ):
            return dict(healthz_cache[1])

        timeout_s = max(0.2, float(cfg.healthz_db_timeout_seconds))
        lag: float | None = None
        try:
            if isinstance(backing_store, PostgresStore):
                lag = await backing_store.health_check(timeout=timeout_s)
            else:
                await asyncio.wait_for(backing_store.ping(), timeout=timeout_s)
        except TimeoutError:
            healthz_cache = None
            return JSONResponse(
                status_code=503,
                content={"status": "error", "db": f"health check timed out after {timeout_s:.1f}s"},
            )
        except Exception as e:  # noqa: BLE001 - surface any DB error as 503 health check
            healthz_cache = None
            return JSONResponse(status_code=503, content={"status": "error", "db": str(e)})

        body: dict[str, Any] = {"status": "ok", "db": "ok"}
        if lag is not None:
            body["replica_lag_seconds"] = round(lag, 3)
        if isinstance(backing_store, PostgresStore) and cfg.healthz_db_cache_seconds > 0:
            healthz_cache = (time.monotonic(), dict(body))
        return body

    @app.get("/stats")
    async def stats(request: Request):
        if (err := _check_auth(request)) is not None:
            return err
        return await backing_store.get_stats()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, background_tasks: BackgroundTasks):
        if (err := _check_auth(request)) is not None:
            return err
        t0 = time.perf_counter()
        payload = await request.json()
        model = str(payload.get("model") or "gpt-4o-mini")
        messages = list(payload.get("messages") or [])
        temperature = payload.get("temperature")
        tools = payload.get("tools")
        stream = bool(payload.get("stream", False))

        tenant_id, scope = _resolve_tenant_and_scope(request, model)
        if (err := _check_rate_limit(tenant_id)) is not None:
            return err

        bypass_hdr = request.headers.get("x-cache-bypass", "").strip().lower()
        bypass = bypass_hdr in ("1", "true", "yes")
        prompt_hash = make_exact_key(model, messages, temperature, tools)
        upstream_url = f"{cfg.resolved_upstream_base_url}/chat/completions"
        upstream_headers = {"Authorization": f"Bearer {cfg.resolved_upstream_api_key}"}
        active_client = _get_client()

        if stream:
            async def _stream_proxy():
                t_up = time.perf_counter()
                try:
                    async with active_client.stream(
                        "POST", upstream_url, headers=upstream_headers, json=payload
                    ) as resp:
                        resp.raise_for_status()
                        async for chunk in resp.aiter_bytes():
                            yield chunk
                finally:
                    now = time.perf_counter()
                    await backing_store.log_call(
                        model,
                        0,
                        0,
                        (now - t0) * 1000.0,
                        0.0,
                        "miss",
                        prompt_hash,
                        tenant_id=tenant_id,
                        cache_lookup_ms=0.0,
                        upstream_ms=(now - t_up) * 1000.0,
                    )

            return StreamingResponse(
                _stream_proxy(),
                media_type="text/event-stream",
                headers={
                    "X-Cache-Status": "miss",
                    "X-Cost-Usd": "0.0",
                    "X-Tenant-Id": tenant_id,
                },
            )

        allow_semantic = not has_tool_messages(messages)
        user_text = first_user_message(messages)
        semantic_scope = scoped_semantic_key(scope, user_text) if user_text else scope
        embedding: list[float] | None = None

        cached_response: dict[str, Any] | None = None
        cache_status = "miss"
        cache_lookup_ms = 0.0

        if not bypass:
            t_cache = time.perf_counter()
            cached_response = await backing_store.get_exact(prompt_hash)
            if cached_response is not None:
                cache_status = "exact"
            elif allow_semantic and user_text:
                embedding = await embed_text(
                    user_text,
                    mode=cfg.embed_mode,
                    model=cfg.embed_model,
                    base_url=cfg.resolved_upstream_base_url,
                    api_key=cfg.resolved_upstream_api_key,
                    dim=cfg.embed_dim,
                    client=active_client,
                    max_retries=cfg.upstream_max_retries,
                    retry_base_delay=cfg.upstream_retry_base_delay,
                )
                sem_hit = await backing_store.get_semantic(
                    semantic_scope, embedding, cfg.semantic_threshold
                )
                if sem_hit is not None:
                    _hit_key, cached_response, _sim = sem_hit
                    cache_status = "semantic"
            cache_lookup_ms = (time.perf_counter() - t_cache) * 1000.0

        if cached_response is not None:
            tokens_in, tokens_out = _usage_tokens(cached_response)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            cost_usd = 0.0
            call_id = await backing_store.log_call(
                model,
                tokens_in,
                tokens_out,
                latency_ms,
                cost_usd,
                cache_status,
                prompt_hash,
                tenant_id=tenant_id,
                cache_lookup_ms=cache_lookup_ms,
                upstream_ms=0.0,
            )
            if cfg.sample_rate > 0 and random.random() < cfg.sample_rate:
                background_tasks.add_task(
                    rejudge_cache_hit,
                    call_id,
                    payload,
                    cached_response,
                    upstream_base_url=cfg.resolved_upstream_base_url,
                    upstream_api_key=cfg.resolved_upstream_api_key,
                    judge_model=cfg.judge_model,
                    store=backing_store,
                    http_client=active_client,
                    alert_webhook_url=cfg.alert_webhook_url,
                )
            return JSONResponse(
                content=cached_response,
                headers={
                    "X-Cache-Status": cache_status,
                    "X-Call-Id": str(call_id),
                    "X-Cost-Usd": "0.0",
                    "X-Tenant-Id": tenant_id,
                },
            )

        t_up = time.perf_counter()
        resp = await post_with_retry(
            active_client,
            upstream_url,
            headers=upstream_headers,
            json_body=payload,
            max_retries=cfg.upstream_max_retries,
            base_delay=cfg.upstream_retry_base_delay,
        )
        upstream_ms = (time.perf_counter() - t_up) * 1000.0
        if resp.status_code >= 400:
            try:
                err_body: Any = resp.json()
            except ValueError:
                err_body = {"error": {"message": resp.text or f"Upstream HTTP {resp.status_code}"}}
            if not isinstance(err_body, (dict, list)):
                err_body = {"error": {"message": str(err_body)}}
            return JSONResponse(status_code=resp.status_code, content=err_body)

        body = resp.json()
        tokens_in, tokens_out = _usage_tokens(body)
        cost_usd = estimate_cost(model, tokens_in, tokens_out)

        if not bypass:
            if allow_semantic and user_text and embedding is None:
                embedding = await embed_text(
                    user_text,
                    mode=cfg.embed_mode,
                    model=cfg.embed_model,
                    base_url=cfg.resolved_upstream_base_url,
                    api_key=cfg.resolved_upstream_api_key,
                    dim=cfg.embed_dim,
                    client=active_client,
                    max_retries=cfg.upstream_max_retries,
                    retry_base_delay=cfg.upstream_retry_base_delay,
                )
            await backing_store.put_cache(
                prompt_hash,
                semantic_scope if allow_semantic else scope,
                embedding if allow_semantic else None,
                body,
                ttl_seconds=cfg.cache_ttl_seconds,
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0
        call_id = await backing_store.log_call(
            model,
            tokens_in,
            tokens_out,
            latency_ms,
            cost_usd,
            "miss",
            prompt_hash,
            tenant_id=tenant_id,
            cache_lookup_ms=cache_lookup_ms,
            upstream_ms=upstream_ms,
        )
        return JSONResponse(
            content=body,
            headers={
                "X-Cache-Status": "miss",
                "X-Call-Id": str(call_id),
                "X-Cost-Usd": f"{cost_usd:.8f}",
                "X-Tenant-Id": tenant_id,
            },
        )

    @app.post("/v1/query-cache/lookup")
    async def query_cache_lookup(request: Request, background_tasks: BackgroundTasks):
        if (err := _check_auth(request)) is not None:
            return err
        t0 = time.perf_counter()
        payload = await request.json()
        question = str(payload.get("question") or "").strip()
        model = str(payload.get("model") or cfg.llm_model)
        tenant_id, scope = _resolve_tenant_and_scope(
            request, str(payload.get("scope") or model)
        )
        if (err := _check_rate_limit(tenant_id)) is not None:
            return err
        if not question:
            return {"hit": False}

        active_client = _get_client()
        embedding = await embed_text(
            question,
            mode=cfg.embed_mode,
            model=cfg.embed_model,
            base_url=cfg.resolved_upstream_base_url,
            api_key=cfg.resolved_upstream_api_key,
            dim=cfg.embed_dim,
            client=active_client,
            max_retries=cfg.upstream_max_retries,
            retry_base_delay=cfg.upstream_retry_base_delay,
        )
        threshold = float(payload.get("threshold") or cfg.question_semantic_threshold)
        semantic_scope = scoped_semantic_key(scope, question)
        hit = await backing_store.get_question_cache(semantic_scope, embedding, threshold)
        cache_lookup_ms = (time.perf_counter() - t0) * 1000.0
        if hit is None:
            return {"hit": False}

        key, sql, answer, sim = hit
        background_tasks.add_task(
            backing_store.log_call,
            model,
            0,
            0,
            cache_lookup_ms,
            0.0,
            "semantic",
            key,
            tenant_id=tenant_id,
            cache_lookup_ms=cache_lookup_ms,
            upstream_ms=0.0,
        )
        return {
            "hit": True,
            "key": key,
            "sql": sql,
            "answer": answer,
            "similarity": round(sim, 4),
        }

    @app.post("/v1/query-cache/store")
    async def query_cache_store(request: Request):
        if (err := _check_auth(request)) is not None:
            return err
        payload = await request.json()
        question = str(payload.get("question") or "").strip()
        sql = str(payload.get("sql") or "").strip()
        answer = str(payload.get("answer") or "").strip()
        model = str(payload.get("model") or cfg.llm_model)
        tenant_id, scope = _resolve_tenant_and_scope(
            request, str(payload.get("scope") or model)
        )
        if (err := _check_rate_limit(tenant_id)) is not None:
            return err
        if not question or not sql or not answer:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "question, sql, and answer are required."}},
            )

        active_client = _get_client()
        embedding = await embed_text(
            question,
            mode=cfg.embed_mode,
            model=cfg.embed_model,
            base_url=cfg.resolved_upstream_base_url,
            api_key=cfg.resolved_upstream_api_key,
            dim=cfg.embed_dim,
            client=active_client,
            max_retries=cfg.upstream_max_retries,
            retry_base_delay=cfg.upstream_retry_base_delay,
        )
        semantic_scope = scoped_semantic_key(scope, question)
        key = hashlib.sha256(f"{semantic_scope}\n{question.lower()}".encode()).hexdigest()
        await backing_store.put_question_cache(
            key,
            semantic_scope,
            question,
            embedding,
            sql,
            answer,
            ttl_seconds=cfg.cache_ttl_seconds,
        )
        return {"stored": True, "key": key, "scope": scope}

    @app.post("/v1/direct-log")
    async def direct_log(request: Request):
        if (err := _check_auth(request)) is not None:
            return err
        payload = await request.json()
        tenant_id = (request.headers.get("x-tenant-id") or "default").strip() or "default"
        model = str(payload.get("model") or cfg.llm_model)
        latency_ms = float(payload.get("latency_ms") or 0.0)
        route_ms = float(payload.get("route_ms") or 0.0)
        prompt_hash = str(payload.get("prompt_hash") or payload.get("intent") or "direct")
        call_id = await backing_store.log_call(
            model,
            0,
            0,
            latency_ms,
            0.0,
            "direct",
            prompt_hash,
            tenant_id=tenant_id,
            cache_lookup_ms=route_ms,
            upstream_ms=0.0,
        )
        return {"logged": True, "call_id": call_id}

    @app.post("/ask")
    async def ask_endpoint(request: Request, background_tasks: BackgroundTasks):
        if (err := _check_auth(request)) is not None:
            return err
        payload = await request.json()
        question = str(payload.get("question") or "").strip()
        if not question:
            return JSONResponse(
                status_code=400, content={"error": {"message": "question is required."}}
            )
        tenant_id = str(payload.get("tenant_id") or "default").strip() or "default"
        if (err := _check_rate_limit(tenant_id)) is not None:
            return err
        session_id = str(payload.get("session_id") or "").strip()
        if bool(payload.get("reset_session", False)) and session_id:
            session_store.clear_session(tenant_id, session_id)
        history = session_store.get_history(tenant_id, session_id) if session_id else []
        bypass_cache = bool(payload.get("bypass_cache", False))
        bypass_rollups = bool(payload.get("bypass_rollups", False))
        extra_headers: dict[str, str] = {}
        if bypass_cache:
            extra_headers["X-Cache-Bypass"] = "1"
        if bypass_rollups:
            extra_headers["X-Rollup-Bypass"] = "1"
        resolved_extra_headers = extra_headers or None
        api_key = cfg.gateway_api_key or cfg.llm_api_key or "local-gateway"
        mcp_url = cfg.mcp_server_url.strip()

        if mcp_url:
            result = await agent_ask(
                question=question,
                extra_headers=resolved_extra_headers,
                base_url="http://gateway.local/v1",
                api_key=api_key,
                model=cfg.llm_model,
                tenant_id=tenant_id,
                use_question_cache=True,
                use_direct_router=True,
                use_rollups=not bypass_rollups,
                http_client=internal_client,
                mcp_server_url=mcp_url,
                mcp_http_client=external_mcp_client,
                log_direct_async=False,
                history=history,
            )
        elif cfg.mount_mcp and internal_client is not None:
            result = await agent_ask(
                question=question,
                extra_headers=resolved_extra_headers,
                base_url="http://gateway.local/v1",
                api_key=api_key,
                model=cfg.llm_model,
                tenant_id=tenant_id,
                use_question_cache=True,
                use_direct_router=True,
                use_rollups=not bypass_rollups,
                http_client=internal_client,
                mcp_server_url="http://gateway.local/mcp",
                mcp_http_client=internal_client,
                log_direct_async=False,
                history=history,
            )
        else:
            self_base = f"{str(request.base_url).rstrip('/')}/v1"
            result = await asyncio.to_thread(
                _run_agent_in_thread,
                question=question,
                extra_headers=resolved_extra_headers,
                base_url=self_base,
                api_key=api_key,
                model=cfg.llm_model,
                tenant_id=tenant_id,
                use_rollups=not bypass_rollups,
                history=history,
            )
        if result.get("route") == "direct_db" and (mcp_url or cfg.mount_mcp):
            background_tasks.add_task(
                backing_store.log_call,
                cfg.llm_model,
                0,
                0,
                float(result.get("latency_ms") or 0.0),
                0.0,
                "direct",
                hashlib.sha256(question.lower().encode()).hexdigest(),
                tenant_id=tenant_id,
                cache_lookup_ms=float(result.get("route_ms") or 0.0),
                upstream_ms=0.0,
            )
        if session_id:
            sqls = result.get("sqls") or []
            turn_count = session_store.append_turn(
                tenant_id,
                session_id,
                question,
                str(sqls[-1]) if sqls else "",
                str(result.get("answer") or ""),
            )
            result["session_id"] = session_id
            result["turn_count"] = turn_count
        result["tenant_id"] = tenant_id
        return result

    @app.delete("/sessions/{session_id}")
    async def delete_session(session_id: str, request: Request):
        if (err := _check_auth(request)) is not None:
            return err
        tenant_id = (
            request.headers.get("x-tenant-id")
            or request.query_params.get("tenant_id")
            or "default"
        ).strip() or "default"
        cleared = session_store.clear_session(tenant_id, session_id)
        return {"session_id": session_id, "tenant_id": tenant_id, "cleared": cleared}

    @app.post("/feedback")
    async def feedback_endpoint(request: Request, background_tasks: BackgroundTasks):
        if (err := _check_auth(request)) is not None:
            return err
        payload = await request.json()
        question = str(payload.get("question") or "").strip()
        rating = str(payload.get("rating") or "").strip().lower()
        if not question or rating not in ("up", "down"):
            return JSONResponse(
                status_code=400,
                content={"error": {"message": "question and rating ('up'|'down') are required."}},
            )
        tenant_id = str(payload.get("tenant_id") or "default").strip() or "default"
        sql = payload.get("sql")
        answer = payload.get("answer")
        comment = str(payload.get("comment") or "")
        cache_status = str(payload.get("cache_status") or "")
        row_id = await backing_store.save_feedback(
            tenant_id=tenant_id,
            question=question,
            sql=sql,
            answer=answer,
            rating=rating,
            comment=comment,
            cache_status=cache_status,
        )

        response_body: dict[str, Any] = {"id": row_id, "status": "saved", "cache_action": "none"}

        if rating == "down":
            evicted = await backing_store.evict_question_cache(
                tenant_id=tenant_id, question=question, sql=str(sql) if sql else None
            )
            response_body["cache_action"] = "evicted"
            response_body["evicted_count"] = evicted
            if cfg.alert_webhook_url:
                background_tasks.add_task(
                    send_alert_async,
                    cfg.alert_webhook_url,
                    event="feedback_negative",
                    title=f"Negative feedback received (tenant={tenant_id})",
                    message=(
                        f"User flagged answer for '{question[:120]}' as thumbs-down; "
                        f"evicted {evicted} cached entry(s)."
                    ),
                    details={
                        "tenant_id": tenant_id,
                        "evicted_count": evicted,
                        "comment": comment[:200] if comment else "(none)",
                    },
                    http_client=_get_client(),
                )
        elif rating == "up" and sql and answer:
            raw_scope = str(payload.get("cache_scope") or f"{tenant_id}:{cfg.llm_model}:verified")
            prefix = f"{tenant_id}:"
            pin_scope = raw_scope if raw_scope.startswith(prefix) else f"{prefix}{raw_scope}"
            semantic_scope = scoped_semantic_key(pin_scope, question)
            embedding = await embed_text(
                question,
                mode=cfg.embed_mode,
                model=cfg.embed_model,
                base_url=cfg.resolved_upstream_base_url,
                api_key=cfg.resolved_upstream_api_key,
                dim=cfg.embed_dim,
                client=_get_client(),
                max_retries=cfg.upstream_max_retries,
                retry_base_delay=cfg.upstream_retry_base_delay,
            )
            pin_key = hashlib.sha256(f"{semantic_scope}\n{question.lower()}".encode()).hexdigest()
            pin_ttl = max(cfg.cache_ttl_seconds * 24, 86400)
            await backing_store.put_question_cache(
                pin_key,
                semantic_scope,
                question,
                embedding,
                str(sql),
                str(answer),
                ttl_seconds=pin_ttl,
            )
            response_body["cache_action"] = "pinned"
            response_body["pinned_key"] = pin_key

        return response_body

    if mcp_http_app is not None:
        app.mount("/", _MCPAuthASGI(mcp_http_app, cfg.gateway_api_key))

    return app


app = create_app()


if __name__ == "__main__":
    import os
    import selectors
    import sys

    import uvicorn

    host = os.environ.get("GATEWAY_HOST", "127.0.0.1")
    port = int(os.environ.get("GATEWAY_PORT", "8000"))
    if sys.platform == "win32":
        config = uvicorn.Config("gateway.main:app", host=host, port=port)
        server = uvicorn.Server(config)
        asyncio.run(
            server.serve(),
            loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector()),
        )
    else:
        uvicorn.run("gateway.main:app", host=host, port=port)
