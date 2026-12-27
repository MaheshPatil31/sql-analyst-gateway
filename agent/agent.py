"""Agent: OpenAI-compatible LLM + MCP client (Streamable HTTP or stdio).

Usage: python -m agent.agent "your question"
"""

import asyncio
import hashlib
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Any

import httpx
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from agent.router import format_direct_answer, route_question
from agent.semantic_layer import SemanticLayer, load_semantic_layer
from gateway.pricing import estimate_cost

load_dotenv()

MAX_STEPS = 8

SYSTEM = (
    "You are a careful data analyst. Use the tools to inspect the schema (list_tables, "
    "describe_table) before writing SQL, then use run_query with a single Postgres SELECT. "
    "Answer concisely using only query results, and include the final SQL."
)


def _config(
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> tuple[str, str, str]:
    resolved_base = (
        base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    ).rstrip("/")
    resolved_key = api_key if api_key is not None else os.environ.get("LLM_API_KEY", "")
    resolved_model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
    return resolved_base, resolved_key, resolved_model


def _resolve_mcp_url(mcp_server_url: str | None = None) -> str:
    if mcp_server_url is not None:
        return mcp_server_url.strip()
    return os.environ.get("MCP_SERVER_URL", "").strip()


def _build_tier2_system_prompt(schema_text: str, layer: SemanticLayer | None = None) -> str:
    """Build the schema-aware Tier-2 system prompt from semantic_layer.yaml."""
    if not schema_text:
        return SYSTEM
    try:
        sem = layer or load_semantic_layer()
        return sem.build_llm_system_prompt(schema_text)
    except Exception:  # noqa: BLE001 - safe fallback if YAML unavailable
        return (
            "You are a careful data analyst.\n"
            "Here is the exact schema (do NOT waste steps calling list_tables or "
            "describe_table unless you need clarification):\n"
            f"{schema_text}\n"
            "Call run_query directly with a single Postgres SELECT, then answer concisely "
            "using only query results and include the final SQL."
        )


async def llm(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    extra_headers: dict[str, str] | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[dict[str, Any], float, str | None]:
    """Call /chat/completions and return (assistant_message, cost_usd, cache_status)."""
    resolved_base, resolved_key, resolved_model = _config(base_url, api_key, model)
    headers = {"Authorization": f"Bearer {resolved_key}", **(extra_headers or {})}
    payload = {"model": resolved_model, "messages": messages, "tools": tools, "temperature": 0}

    async def _send(client: httpx.AsyncClient) -> httpx.Response:
        resp = await client.post(
            f"{resolved_base}/chat/completions", headers=headers, json=payload
        )
        resp.raise_for_status()
        return resp

    if http_client is not None:
        resp = await _send(http_client)
    else:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await _send(client)

    body = resp.json()
    msg = body["choices"][0]["message"]
    cache_status = resp.headers.get("x-cache-status")
    cost_hdr = resp.headers.get("x-cost-usd")
    if cost_hdr is not None:
        try:
            cost_usd = float(cost_hdr)
        except ValueError:
            cost_usd = 0.0
    else:
        usage = body.get("usage") or {}
        cost_usd = estimate_cost(
            resolved_model,
            int(usage.get("prompt_tokens", 0) or 0),
            int(usage.get("completion_tokens", 0) or 0),
        )
    return msg, cost_usd, cache_status


async def _read_schema_text(session: ClientSession) -> tuple[str, str]:
    try:
        res = await session.read_resource("schema://main")
        text = "".join(getattr(item, "text", "") for item in res.contents).strip()
        if not text or text.startswith("ERROR:"):
            return "", "unknown"
    except Exception:  # noqa: BLE001 - fall back if MCP resource unavailable
        return "", "unknown"
    return text, hashlib.sha256(text.encode()).hexdigest()[:12]


async def _read_resource_hash(session: ClientSession, uri: str, fallback: str) -> str:
    try:
        res = await session.read_resource(uri)
        text = "".join(getattr(item, "text", "") for item in res.contents)
        if not text or text.startswith("ERROR:"):
            return fallback
    except Exception:  # noqa: BLE001 - fall back if MCP resource unavailable
        return fallback
    return hashlib.sha256(text.encode()).hexdigest()[:12]


async def _watermark_hash(session: ClientSession) -> str:
    return await _read_resource_hash(session, "schema://watermark", "none")


async def _log_direct_call(
    base_url: str,
    api_key: str,
    headers: dict[str, str],
    model: str,
    intent: str,
    latency_ms: float,
    route_ms: float,
    question: str,
    http_client: httpx.AsyncClient | None = None,
) -> None:
    payload = {
        "model": model,
        "intent": intent,
        "latency_ms": latency_ms,
        "route_ms": route_ms,
        "prompt_hash": hashlib.sha256(question.lower().encode()).hexdigest(),
    }
    req_headers = {"Authorization": f"Bearer {api_key}", **headers}
    try:
        if http_client is not None:
            await http_client.post(f"{base_url}/direct-log", headers=req_headers, json=payload)
        else:
            async with httpx.AsyncClient(timeout=15) as client:
                await client.post(f"{base_url}/direct-log", headers=req_headers, json=payload)
    except Exception:  # noqa: BLE001 - direct logging failure must not block agent
        return


async def _lookup_question_cache(
    base_url: str,
    api_key: str,
    headers: dict[str, str],
    question: str,
    scope: str,
    model: str,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, Any] | None:
    payload = {"question": question, "scope": scope, "model": model}
    req_headers = {"Authorization": f"Bearer {api_key}", **headers}
    try:
        if http_client is not None:
            resp = await http_client.post(
                f"{base_url}/query-cache/lookup", headers=req_headers, json=payload
            )
        else:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.post(
                    f"{base_url}/query-cache/lookup", headers=req_headers, json=payload
                )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("hit") is True and data.get("sql"):
                return data
    except Exception:  # noqa: BLE001 - cache lookup failure must not block agent
        return None
    return None


async def _store_question_cache(
    base_url: str,
    api_key: str,
    headers: dict[str, str],
    question: str,
    scope: str,
    model: str,
    sql: str,
    answer: str,
    http_client: httpx.AsyncClient | None = None,
) -> None:
    payload = {
        "question": question,
        "scope": scope,
        "model": model,
        "sql": sql,
        "answer": answer,
    }
    req_headers = {"Authorization": f"Bearer {api_key}", **headers}
    try:
        if http_client is not None:
            await http_client.post(
                f"{base_url}/query-cache/store", headers=req_headers, json=payload
            )
        else:
            async with httpx.AsyncClient(timeout=30) as client:
                await client.post(
                    f"{base_url}/query-cache/store", headers=req_headers, json=payload
                )
    except Exception:  # noqa: BLE001 - cache store failure must not block agent
        return


@asynccontextmanager
async def open_mcp_session(
    *,
    mcp_server_url: str | None = None,
    mcp_session: ClientSession | None = None,
    mcp_http_client: httpx.AsyncClient | None = None,
    mcp_headers: dict[str, str] | None = None,
):
    """Yield an initialized MCP ClientSession over existing session, Streamable HTTP, or stdio."""
    if mcp_session is not None:
        yield mcp_session
        return

    resolved_url = _resolve_mcp_url(mcp_server_url)
    if resolved_url:
        headers = dict(mcp_headers or {})
        mcp_token = os.environ.get("MCP_API_KEY") or os.environ.get("GATEWAY_API_KEY") or ""
        if mcp_token and not any(k.lower() == "authorization" for k in headers):
            headers["Authorization"] = f"Bearer {mcp_token}"

        if mcp_http_client is not None:
            async with (
                streamable_http_client(
                    resolved_url, http_client=mcp_http_client, terminate_on_close=False
                ) as (read, write, _get_session_id),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                yield session
                return

        async with (
            httpx.AsyncClient(headers=headers, timeout=60) as owned_client,
            streamable_http_client(
                resolved_url, http_client=owned_client, terminate_on_close=False
            ) as (read, write, _get_session_id),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session
            return

    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.server"],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def ask(
    question: str,
    extra_headers: dict[str, str] | None = None,
    *,
    base_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    tenant_id: str | None = None,
    use_question_cache: bool | None = None,
    use_direct_router: bool | None = None,
    http_client: httpx.AsyncClient | None = None,
    mcp_server_url: str | None = None,
    mcp_session: ClientSession | None = None,
    mcp_http_client: httpx.AsyncClient | None = None,
    mcp_headers: dict[str, str] | None = None,
    log_direct_async: bool = True,
) -> dict[str, Any]:
    """Run the 3-tier analyst pipeline: Tier-0 Direct DB -> Tier-1 Cache -> Tier-2 Fast LLM."""
    t0 = time.perf_counter()
    resolved_base, resolved_key, resolved_model = _config(base_url, api_key, model)
    resolved_tenant = (tenant_id or os.environ.get("TENANT_ID", "default")).strip() or "default"
    q_cache_enabled = (http_client is None) if use_question_cache is None else use_question_cache
    direct_enabled = (http_client is None) if use_direct_router is None else use_direct_router
    bypass = bool(
        extra_headers
        and str(extra_headers.get("X-Cache-Bypass", "")).strip().lower() in ("1", "true", "yes")
    )

    async with open_mcp_session(
        mcp_server_url=mcp_server_url,
        mcp_session=mcp_session,
        mcp_http_client=mcp_http_client,
        mcp_headers=mcp_headers,
    ) as session:
        # Tier 0: deterministic token/intent router -> live MCP run_query (0 LLM calls,
        # skips schema://main and schema://watermark reads for sub-second speed)
        if direct_enabled and not bypass:
            t_route = time.perf_counter()
            decision = route_question(question)
            route_ms = (time.perf_counter() - t_route) * 1000.0
            if decision is not None:
                res = await session.call_tool("run_query", {"sql": decision.sql})
                raw_text = "".join(getattr(b, "text", "") for b in res.content)
                if raw_text and not raw_text.startswith("ERROR:"):
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    direct_headers = {"X-Tenant-Id": resolved_tenant}
                    if extra_headers:
                        direct_headers.update(extra_headers)
                    if log_direct_async:
                        await _log_direct_call(
                            resolved_base,
                            resolved_key,
                            direct_headers,
                            resolved_model,
                            decision.intent,
                            latency_ms,
                            route_ms,
                            question,
                            http_client=http_client,
                        )
                    return {
                        "answer": format_direct_answer(decision, raw_text),
                        "sqls": [decision.sql],
                        "trajectory": ["direct_db", "run_query"],
                        "steps": 0,
                        "cost_usd": 0.0,
                        "latency_ms": latency_ms,
                        "route_ms": route_ms,
                        "cache_statuses": ["direct"],
                        "route": "direct_db",
                        "intent": decision.intent,
                        "question_cache_hit": False,
                        "tenant_id": resolved_tenant,
                    }

        (schema_text, s_hash), w_hash = await asyncio.gather(
            _read_schema_text(session), _watermark_hash(session)
        )
        scope = f"{resolved_tenant}:{resolved_model}:{s_hash}:{w_hash}"
        headers = {
            "X-Tenant-Id": resolved_tenant,
            "X-Cache-Scope": scope,
        }
        if extra_headers:
            headers.update(extra_headers)

        # Tier 1: full-question semantic cache -> live MCP run_query (0 LLM calls)
        if q_cache_enabled and not bypass:
            hit = await _lookup_question_cache(
                resolved_base,
                resolved_key,
                headers,
                question,
                scope,
                resolved_model,
                http_client=http_client,
            )
            if hit is not None:
                cached_sql = str(hit["sql"])
                res = await session.call_tool("run_query", {"sql": cached_sql})
                text = "".join(getattr(b, "text", "") for b in res.content)
                if not text.startswith("ERROR:"):
                    return {
                        "answer": str(hit["answer"]),
                        "sqls": [cached_sql],
                        "trajectory": ["query_cache_hit", "run_query"],
                        "steps": 0,
                        "cost_usd": 0.0,
                        "latency_ms": (time.perf_counter() - t0) * 1000.0,
                        "cache_statuses": ["question_semantic"],
                        "route": "question_cache",
                        "question_cache_hit": True,
                        "similarity": hit.get("similarity"),
                        "tenant_id": resolved_tenant,
                    }

        # Tier 2: fast schema-aware LLM fallback (inject schema://main to avoid extra round-trips)
        listed = await session.list_tools()
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema,
                },
            }
            for t in listed.tools
        ]
        sys_prompt = _build_tier2_system_prompt(schema_text)
        trajectory: list[str] = ["schema_resource"] if schema_text else []

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": question},
        ]
        sqls: list[str] = []
        last_query_ok = False
        cache_statuses: list[str | None] = []
        total_cost = 0.0

        for step in range(MAX_STEPS):
            msg, step_cost, cache_status = await llm(
                messages,
                tools,
                headers,
                base_url=resolved_base,
                api_key=resolved_key,
                model=resolved_model,
                http_client=http_client,
            )
            total_cost += step_cost
            cache_statuses.append(cache_status)
            messages.append(msg)

            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                answer = msg.get("content") or ""
                if q_cache_enabled and not bypass and sqls and last_query_ok and answer:
                    await _store_question_cache(
                        resolved_base,
                        resolved_key,
                        headers,
                        question,
                        scope,
                        resolved_model,
                        sqls[-1],
                        answer,
                        http_client=http_client,
                    )
                return {
                    "answer": answer,
                    "sqls": sqls,
                    "trajectory": trajectory,
                    "steps": step + 1,
                    "cost_usd": total_cost,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "cache_statuses": cache_statuses,
                    "route": "llm",
                    "question_cache_hit": False,
                    "tenant_id": resolved_tenant,
                }
            for call in tool_calls:
                name = call["function"]["name"]
                args = json.loads(call["function"]["arguments"] or "{}")
                trajectory.append(name)
                if name == "run_query":
                    sqls.append(args.get("sql", ""))
                result = await session.call_tool(name, args)
                text = "".join(getattr(b, "text", "") for b in result.content)
                if name == "run_query":
                    last_query_ok = not text.startswith("ERROR:")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})

        return {
            "answer": "Stopped: step limit reached.",
            "sqls": sqls,
            "trajectory": trajectory,
            "steps": MAX_STEPS,
            "cost_usd": total_cost,
            "latency_ms": (time.perf_counter() - t0) * 1000.0,
            "cache_statuses": cache_statuses,
            "route": "llm",
            "question_cache_hit": False,
            "tenant_id": resolved_tenant,
        }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Which 5 customers spent the most on completed orders?"
    out = asyncio.run(ask(q))
    print(out["answer"])
    if out["sqls"]:
        print("\nSQL:", out["sqls"][-1])
    print("\nTools:", " -> ".join(out["trajectory"]))
    print(f"Steps: {out['steps']} | Cost: ${out['cost_usd']:.6f} | Latency: {out['latency_ms']:.0f}ms")
