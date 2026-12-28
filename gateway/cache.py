"""Exact/semantic caching helpers, hash embedder, and Postgres/memory stores."""

import asyncio
import datetime as dt
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import deque
from typing import Any

import httpx
import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from gateway.pricing import estimate_cost

DEFAULT_LOCAL_EMBED_MODEL = "BAAI/bge-small-en-v1.5"
_INDEXED_VECTOR_DIMS = frozenset({384, 1536})
_LOCAL_EMBED_LOCK = threading.Lock()
_LOCAL_EMBEDDERS: dict[str, Any] = {}

_MONTH_ALIASES: dict[str, str] = {
    "jan": "january",
    "january": "january",
    "feb": "february",
    "february": "february",
    "mar": "march",
    "march": "march",
    "apr": "april",
    "april": "april",
    "may": "may",
    "jun": "june",
    "june": "june",
    "jul": "july",
    "july": "july",
    "aug": "august",
    "august": "august",
    "sep": "september",
    "sept": "september",
    "september": "september",
    "oct": "october",
    "october": "october",
    "nov": "november",
    "november": "november",
    "dec": "december",
    "december": "december",
    "q1": "q1",
    "q2": "q2",
    "q3": "q3",
    "q4": "q4",
}

_POLARITY_GROUPS: tuple[tuple[str, frozenset[str]], ...] = (
    (
        "high",
        frozenset(
            {
                "top",
                "best",
                "highest",
                "biggest",
                "most",
                "expensive",
                "priciest",
                "costliest",
                "max",
                "maximum",
                "largest",
            }
        ),
    ),
    (
        "low",
        frozenset(
            {"bottom", "worst", "lowest", "smallest", "least", "cheapest", "min", "minimum"}
        ),
    ),
    ("neg", frozenset({"never", "without", "not", "none", "zero"})),
    ("gt", frozenset({"more", "greater", "over", "above", "exceeding", "after", "since"})),
    ("lt", frozenset({"less", "fewer", "under", "below", "before", "until"})),
    ("earliest", frozenset({"earliest", "oldest"})),
    ("latest", frozenset({"latest", "newest", "recent"})),
)


def semantic_guard_signature(text: str) -> str:
    """Compute a deterministic constraint fingerprint to prevent near-miss opposite cache hits."""
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if not norm:
        return "none"
    tokens = re.findall(r"[a-z0-9]+", norm)
    tset = set(tokens)
    parts: list[str] = []

    dates = sorted(set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", norm)))
    if dates:
        parts.append("d=" + ",".join(dates))

    nums = sorted(set(re.findall(r"\b\d+(?:\.\d+)?\b", norm)))
    if nums:
        parts.append("n=" + ",".join(nums))

    months = sorted({_MONTH_ALIASES[t] for t in tset if t in _MONTH_ALIASES})
    if months:
        parts.append("m=" + ",".join(months))

    pols = [label for label, vocab in _POLARITY_GROUPS if vocab & tset]
    if pols:
        parts.append("p=" + ",".join(pols))

    # Include dynamic domain filter values from semantic_layer.yaml if available.
    try:
        from agent.semantic_layer import load_semantic_layer

        layer = load_semantic_layer()
        for dim_name, val_map in sorted(layer.all_dimension_value_aliases().items()):
            matched_vals: set[str] = set()
            for canonical, aliases in val_map.items():
                for alias in aliases:
                    if (" " in alias and alias in norm) or (" " not in alias and alias in tset):
                        matched_vals.add(canonical)
            if matched_vals:
                parts.append(f"f:{dim_name}=" + ",".join(sorted(matched_vals)))
    except Exception:  # noqa: BLE001 - guard still works without YAML
        parts.extend(())

    if not parts:
        return "none"
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:10]


def scoped_semantic_key(scope: str, text: str) -> str:
    """Bind semantic cache scope to the query's constraint signature."""
    return f"{scope}:g={semantic_guard_signature(text)}"

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "me",
        "my",
        "please",
        "can",
        "you",
        "show",
        "give",
        "list",
        "tell",
        "what",
        "which",
        "who",
        "of",
        "for",
        "in",
        "on",
        "to",
        "do",
        "does",
        "did",
        "get",
        "find",
    }
)


def make_exact_key(
    model: str,
    messages: list[dict[str, Any]],
    temperature: float | None,
    tools: list[dict[str, Any]] | None,
) -> str:
    """Compute SHA-256 hex key over canonical request fields."""
    canonical = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "tools": tools,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def has_tool_messages(messages: list[dict[str, Any]]) -> bool:
    """Return True if the conversation contains any tool result messages."""
    return any(m.get("role") == "tool" for m in messages)


def first_user_message(messages: list[dict[str, Any]]) -> str | None:
    """Extract text content of the first user message, if any."""
    for m in messages:
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
            ]
            joined = " ".join(p for p in parts if p).strip()
            return joined or None
        return None
    return None


def _hash_feature(vec: list[float], feature: str, weight: float) -> None:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % len(vec)
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    vec[idx] += sign * weight


def hash_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic L2-normalized signed feature-hashing embedding for offline tests."""
    vec = [0.0] * max(dim, 1)
    raw_tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens
    for tok in tokens:
        norm = tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok
        _hash_feature(vec, f"w:{norm}", 1.0)
        if len(norm) >= 4:
            for i in range(len(norm) - 2):
                _hash_feature(vec, f"c:{norm[i : i + 3]}", 0.35)
    magnitude = math.sqrt(sum(v * v for v in vec))
    if magnitude == 0.0:
        return vec
    return [v / magnitude for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def format_pgvector(vec: list[float]) -> str:
    """Format float vector as pgvector literal string."""
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


class SlidingWindowLimiter:
    """In-memory per-key sliding-window rate limiter."""

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Return (allowed, retry_after_seconds)."""
        if self.max_requests <= 0:
            return True, 0.0
        ts = time.monotonic() if now is None else now
        bucket = self._buckets.setdefault(key, deque())
        cutoff = ts - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(0.0, self.window_seconds - (ts - bucket[0]))
            return False, retry_after
        bucket.append(ts)
        return True, 0.0


class SessionHistoryStore:
    """In-memory per-(tenant, session_id) TTL store for multi-turn /ask follow-ups."""

    def __init__(self, max_turns: int = 5, ttl_seconds: float = 1800.0):
        self.max_turns = max(1, max_turns)
        self.ttl_seconds = max(1.0, ttl_seconds)
        self._sessions: dict[tuple[str, str], tuple[float, list[dict[str, str]]]] = {}

    def get_history(
        self, tenant_id: str, session_id: str, now: float | None = None
    ) -> list[dict[str, str]]:
        if not session_id:
            return []
        ts = time.monotonic() if now is None else now
        key = (tenant_id, session_id)
        entry = self._sessions.get(key)
        if not entry:
            return []
        updated_at, turns = entry
        if ts - updated_at > self.ttl_seconds:
            self._sessions.pop(key, None)
            return []
        return [dict(t) for t in turns]

    def append_turn(
        self,
        tenant_id: str,
        session_id: str,
        question: str,
        sql: str,
        answer: str,
        now: float | None = None,
    ) -> int:
        if not session_id:
            return 0
        ts = time.monotonic() if now is None else now
        turns = self.get_history(tenant_id, session_id, now=ts)
        turns.append({"question": question, "sql": sql, "answer": answer})
        if len(turns) > self.max_turns:
            turns = turns[-self.max_turns :]
        self._sessions[(tenant_id, session_id)] = (ts, turns)
        return len(turns)

    def clear_session(self, tenant_id: str, session_id: str) -> bool:
        return self._sessions.pop((tenant_id, session_id), None) is not None

    def prune_expired(self, now: float | None = None) -> int:
        ts = time.monotonic() if now is None else now
        expired = [
            key
            for key, (updated_at, _) in self._sessions.items()
            if ts - updated_at > self.ttl_seconds
        ]
        for key in expired:
            self._sessions.pop(key, None)
        return len(expired)


_RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})


async def post_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any],
    max_retries: int = 3,
    base_delay: float = 1.5,
    max_delay: float = 20.0,
) -> httpx.Response:
    """POST JSON with bounded exponential backoff on rate-limit/transient HTTP errors."""
    attempt = 0
    while True:
        resp = await client.post(url, headers=headers, json=json_body)
        if resp.status_code not in _RETRY_STATUSES or attempt >= max_retries:
            return resp
        retry_after = resp.headers.get("retry-after", "").strip()
        try:
            wait = float(retry_after)
            wait = max(0.0, min(wait, max_delay))
        except ValueError:
            wait = min(base_delay * (2**attempt), max_delay)
        await asyncio.sleep(wait)
        attempt += 1


def resolve_local_embed_model(model: str | None = None) -> str:
    """Resolve the local fastembed model name, falling back from OpenAI defaults."""
    candidate = (model or "").strip()
    if not candidate or candidate.startswith(("text-embedding-", "gemini-")):
        return DEFAULT_LOCAL_EMBED_MODEL
    return candidate


def _resolve_embed_threads() -> int | None:
    """Return bounded ONNX thread count from EMBED_THREADS env var (None = runtime default)."""
    raw = os.environ.get("EMBED_THREADS", "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def _get_local_embedder(model_name: str) -> Any:
    """Lazily load and cache a fastembed TextEmbedding ONNX instance."""
    resolved = resolve_local_embed_model(model_name)
    embedder = _LOCAL_EMBEDDERS.get(resolved)
    if embedder is not None:
        return embedder
    with _LOCAL_EMBED_LOCK:
        embedder = _LOCAL_EMBEDDERS.get(resolved)
        if embedder is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed import TextEmbedding

            cache_dir = os.environ.get("FASTEMBED_CACHE_PATH", "").strip() or None
            embedder = TextEmbedding(
                model_name=resolved,
                cache_dir=cache_dir,
                threads=_resolve_embed_threads(),
                extra_session_options={"enable_cpu_mem_arena": False},
            )
            _LOCAL_EMBEDDERS[resolved] = embedder
    return embedder


def local_embed(text: str, model: str = DEFAULT_LOCAL_EMBED_MODEL) -> list[float]:
    """Compute a normalized local ONNX embedding vector via fastembed (0 API calls)."""
    embedder = _get_local_embedder(model)
    vec = next(iter(embedder.embed([text or ""])))
    return [float(x) for x in vec]


def warm_local_embedder(model: str = DEFAULT_LOCAL_EMBED_MODEL) -> None:
    """Pre-load the local ONNX embedder so the first semantic request is sub-50ms."""
    local_embed("warmup", model=model)


async def embed_text(
    text: str,
    *,
    mode: str,
    model: str,
    base_url: str,
    api_key: str,
    dim: int,
    client: httpx.AsyncClient,
    max_retries: int = 3,
    retry_base_delay: float = 1.5,
) -> list[float]:
    """Embed text using local ONNX (fastembed), deterministic hash, or /embeddings API."""
    mode_norm = mode.strip().lower()
    if mode_norm == "hash":
        return hash_embed(text, dim=dim)
    if mode_norm == "local":
        return await asyncio.to_thread(local_embed, text, resolve_local_embed_model(model))
    payload: dict[str, Any] = {"model": model, "input": text}
    if dim > 0:
        payload["dimensions"] = dim
    resp = await post_with_retry(
        client,
        f"{base_url.rstrip('/')}/embeddings",
        headers={"Authorization": f"Bearer {api_key}"},
        json_body=payload,
        max_retries=max_retries,
        base_delay=retry_base_delay,
    )
    resp.raise_for_status()
    return [float(x) for x in resp.json()["data"][0]["embedding"]]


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


class PostgresStore:
    """Async Postgres + pgvector backing store for gateway cache, calls, and judgments."""

    def __init__(self, dsn: str):
        self._dsn = dsn
        self._pool: AsyncConnectionPool | None = None

    async def open(self) -> None:
        if self._pool is None:
            self._pool = AsyncConnectionPool(
                self._dsn,
                min_size=1,
                max_size=5,
                timeout=10.0,
                max_lifetime=1800.0,
                max_idle=120.0,
                kwargs={
                    "connect_timeout": 5,
                    "keepalives": 1,
                    "keepalives_idle": 30,
                    "keepalives_interval": 10,
                    "keepalives_count": 3,
                },
                open=False,
            )
            await self._pool.open()

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def _require_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise RuntimeError("PostgresStore pool is not open.")
        return self._pool

    async def ping(self) -> bool:
        pool = self._require_pool()
        for attempt in range(2):
            try:
                async with pool.connection() as conn, conn.cursor() as cur:
                    await cur.execute("SELECT 1")
                    await cur.fetchone()
                return True
            except psycopg.OperationalError:
                if attempt == 1:
                    raise
        return True

    async def health_check(self, *, timeout: float = 2.5) -> float | None:
        """Single-round-trip bounded DB liveness + optional replica lag check."""
        pool = self._require_pool()

        async def _probe() -> float | None:
            for attempt in range(2):
                try:
                    async with pool.connection(timeout=timeout) as conn, conn.cursor() as cur:
                        await cur.execute(
                            """SELECT 1,
                                      CASE WHEN pg_is_in_recovery()
                                           THEN EXTRACT(EPOCH FROM (now() - pg_last_xact_replay_timestamp()))
                                           ELSE NULL END"""
                        )
                        row = await cur.fetchone()
                    return float(row[1]) if row and len(row) > 1 and row[1] is not None else None
                except psycopg.OperationalError:
                    if attempt == 1:
                        raise
            return None

        return await asyncio.wait_for(_probe(), timeout=timeout)

    async def replica_lag_seconds(self) -> float | None:
        """Return replication lag in seconds when connected to a read replica, else None."""
        pool = self._require_pool()
        try:
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """SELECT CASE WHEN pg_is_in_recovery()
                                   THEN EXTRACT(EPOCH FROM (now() - pg_last_xact_replay_timestamp()))
                                   ELSE NULL END"""
                )
                row = await cur.fetchone()
            return float(row[0]) if row and row[0] is not None else None
        except Exception:  # noqa: BLE001 - best-effort health metric
            return None

    async def get_exact(self, key: str) -> dict[str, Any] | None:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """UPDATE cache_entries SET hits = hits + 1
                   WHERE key = %s AND (expires_at IS NULL OR expires_at > now())
                   RETURNING response""",
                (key,),
            )
            row = await cur.fetchone()
        return row[0] if row else None

    async def get_semantic(
        self, scope: str, embedding: list[float], threshold: float
    ) -> tuple[str, dict[str, Any], float] | None:
        vec_lit = format_pgvector(embedding)
        dim = len(embedding)
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            if dim in _INDEXED_VECTOR_DIMS:
                await cur.execute(
                    f"""WITH best AS (
                            SELECT key, response,
                                   1 - ((embedding::vector({dim})) <=> %s::vector({dim})) AS sim
                            FROM cache_entries
                            WHERE scope = %s
                              AND embedding IS NOT NULL
                              AND vector_dims(embedding) = {dim}
                              AND (expires_at IS NULL OR expires_at > now())
                            ORDER BY (embedding::vector({dim})) <=> %s::vector({dim})
                            LIMIT 1
                        ),
                        bumped AS (
                            UPDATE cache_entries c
                            SET hits = c.hits + 1
                            FROM best
                            WHERE c.key = best.key AND best.sim >= %s
                            RETURNING c.key, c.response, best.sim
                        )
                        SELECT key, response, sim FROM bumped""",
                    (vec_lit, scope, vec_lit, threshold),
                )
            else:
                await cur.execute(
                    """WITH best AS (
                           SELECT key, response, 1 - (embedding <=> %s::vector) AS sim
                           FROM cache_entries
                           WHERE scope = %s
                             AND embedding IS NOT NULL
                             AND vector_dims(embedding) = vector_dims(%s::vector)
                             AND (expires_at IS NULL OR expires_at > now())
                           ORDER BY embedding <=> %s::vector
                           LIMIT 1
                       ),
                       bumped AS (
                           UPDATE cache_entries c
                           SET hits = c.hits + 1
                           FROM best
                           WHERE c.key = best.key AND best.sim >= %s
                           RETURNING c.key, c.response, best.sim
                       )
                       SELECT key, response, sim FROM bumped""",
                    (vec_lit, scope, vec_lit, vec_lit, threshold),
                )
            row = await cur.fetchone()
            if not row:
                return None
            return row[0], row[1], float(row[2])

    async def put_cache(
        self,
        key: str,
        scope: str,
        embedding: list[float] | None,
        response: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        vec_lit = format_pgvector(embedding) if embedding is not None else None
        expires_at = (
            dt.datetime.now(dt.UTC) + dt.timedelta(seconds=ttl_seconds)
            if ttl_seconds and ttl_seconds > 0
            else None
        )
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO cache_entries (key, scope, embedding, response, expires_at)
                   VALUES (%s, %s, %s::vector, %s, %s)
                   ON CONFLICT (key) DO UPDATE
                     SET scope = EXCLUDED.scope,
                         embedding = COALESCE(EXCLUDED.embedding, cache_entries.embedding),
                         response = EXCLUDED.response,
                         expires_at = EXCLUDED.expires_at""",
                (key, scope, vec_lit, Jsonb(response), expires_at),
            )

    async def get_question_cache(
        self, scope: str, embedding: list[float], threshold: float
    ) -> tuple[str, str, str, float] | None:
        """Return (key, sql, answer, similarity) for a matching cached question."""
        vec_lit = format_pgvector(embedding)
        dim = len(embedding)
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            if dim in _INDEXED_VECTOR_DIMS:
                await cur.execute(
                    f"""WITH best AS (
                            SELECT key, sql, answer,
                                   1 - ((embedding::vector({dim})) <=> %s::vector({dim})) AS sim
                            FROM question_cache
                            WHERE scope = %s
                              AND embedding IS NOT NULL
                              AND vector_dims(embedding) = {dim}
                              AND (expires_at IS NULL OR expires_at > now())
                            ORDER BY (embedding::vector({dim})) <=> %s::vector({dim})
                            LIMIT 1
                        ),
                        bumped AS (
                            UPDATE question_cache q
                            SET hits = q.hits + 1
                            FROM best
                            WHERE q.key = best.key AND best.sim >= %s
                            RETURNING q.key, q.sql, q.answer, best.sim
                        )
                        SELECT key, sql, answer, sim FROM bumped""",
                    (vec_lit, scope, vec_lit, threshold),
                )
            else:
                await cur.execute(
                    """WITH best AS (
                           SELECT key, sql, answer, 1 - (embedding <=> %s::vector) AS sim
                           FROM question_cache
                           WHERE scope = %s
                             AND embedding IS NOT NULL
                             AND vector_dims(embedding) = vector_dims(%s::vector)
                             AND (expires_at IS NULL OR expires_at > now())
                           ORDER BY embedding <=> %s::vector
                           LIMIT 1
                       ),
                       bumped AS (
                           UPDATE question_cache q
                           SET hits = q.hits + 1
                           FROM best
                           WHERE q.key = best.key AND best.sim >= %s
                           RETURNING q.key, q.sql, q.answer, best.sim
                       )
                       SELECT key, sql, answer, sim FROM bumped""",
                    (vec_lit, scope, vec_lit, vec_lit, threshold),
                )
            row = await cur.fetchone()
            if not row:
                return None
            return str(row[0]), str(row[1]), str(row[2]), float(row[3])

    async def put_question_cache(
        self,
        key: str,
        scope: str,
        question: str,
        embedding: list[float],
        sql: str,
        answer: str,
        ttl_seconds: int | None = None,
    ) -> None:
        vec_lit = format_pgvector(embedding)
        expires_at = (
            dt.datetime.now(dt.UTC) + dt.timedelta(seconds=ttl_seconds)
            if ttl_seconds and ttl_seconds > 0
            else None
        )
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO question_cache
                   (key, scope, question, embedding, sql, answer, expires_at)
                   VALUES (%s, %s, %s, %s::vector, %s, %s, %s)
                   ON CONFLICT (key) DO UPDATE
                     SET scope = EXCLUDED.scope,
                         question = EXCLUDED.question,
                         embedding = EXCLUDED.embedding,
                         sql = EXCLUDED.sql,
                         answer = EXCLUDED.answer,
                         expires_at = EXCLUDED.expires_at""",
                (key, scope, question, vec_lit, sql, answer, expires_at),
            )

    async def log_call(
        self,
        model: str,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
        cost_usd: float,
        cache_status: str,
        prompt_hash: str,
        *,
        tenant_id: str = "default",
        cache_lookup_ms: float = 0.0,
        upstream_ms: float = 0.0,
    ) -> int:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO calls
                   (model, tokens_in, tokens_out, latency_ms, cost_usd, cache_status,
                    prompt_hash, tenant_id, cache_lookup_ms, upstream_ms)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                   RETURNING id""",
                (
                    model,
                    tokens_in,
                    tokens_out,
                    latency_ms,
                    cost_usd,
                    cache_status,
                    prompt_hash,
                    tenant_id,
                    cache_lookup_ms,
                    upstream_ms,
                ),
            )
            row = await cur.fetchone()
        return int(row[0])

    async def save_feedback(
        self,
        *,
        tenant_id: str = "default",
        question: str,
        sql: str | None = None,
        answer: str | None = None,
        rating: str,
        comment: str = "",
        cache_status: str = "",
    ) -> int:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO feedback
                   (tenant_id, question, sql, answer, rating, comment, cache_status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)
                   RETURNING id""",
                (tenant_id, question, sql, answer, rating, comment, cache_status),
            )
            row = await cur.fetchone()
        return int(row[0])

    async def log_judgment(
        self,
        call_id: int,
        fresh_response: str,
        cached_response: str,
        score: float,
        verdict: str,
    ) -> None:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """INSERT INTO judgments (call_id, fresh_response, cached_response, score, verdict)
                   VALUES (%s, %s, %s, %s, %s)""",
                (call_id, fresh_response, cached_response, score, verdict),
            )

    async def get_stats(self) -> dict[str, Any]:
        """Compute gateway telemetry via SQL pushdown (O(1) memory even with millions of calls)."""
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """SELECT COUNT(*) AS total_calls,
                          COUNT(*) FILTER (WHERE cache_status = 'miss') AS miss_count,
                          COUNT(*) FILTER (WHERE cache_status = 'exact') AS exact_count,
                          COUNT(*) FILTER (WHERE cache_status = 'semantic') AS semantic_count,
                          COUNT(*) FILTER (WHERE cache_status = 'direct') AS direct_count,
                          COALESCE(SUM(cost_usd), 0.0) AS total_cost_usd,
                          COALESCE(
                              percentile_cont(0.50) WITHIN GROUP (ORDER BY latency_ms), 0.0
                          ) AS p50_ms,
                          COALESCE(
                              percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms), 0.0
                          ) AS p95_ms
                   FROM calls"""
            )
            agg = await cur.fetchone()
            await cur.execute(
                """SELECT model,
                          COALESCE(SUM(tokens_in), 0),
                          COALESCE(SUM(tokens_out), 0)
                   FROM calls
                   WHERE cache_status IN ('exact', 'semantic')
                   GROUP BY model"""
            )
            saved_rows = await cur.fetchall()
            await cur.execute("SELECT COUNT(*), AVG(score) FROM judgments")
            j_count, j_avg = await cur.fetchone()

        total = int(agg[0] or 0) if agg else 0
        miss_count = int(agg[1] or 0) if agg else 0
        exact_count = int(agg[2] or 0) if agg else 0
        semantic_count = int(agg[3] or 0) if agg else 0
        direct_count = int(agg[4] or 0) if agg else 0
        total_cost = float(agg[5] or 0.0) if agg else 0.0
        p50_ms = float(agg[6] or 0.0) if agg else 0.0
        p95_ms = float(agg[7] or 0.0) if agg else 0.0

        by_status: dict[str, int] = {
            "miss": miss_count,
            "exact": exact_count,
            "semantic": semantic_count,
        }
        if direct_count > 0:
            by_status["direct"] = direct_count

        dollars_saved = sum(
            estimate_cost(str(model), int(t_in), int(t_out))
            for model, t_in, t_out in saved_rows
        )
        hits = exact_count + semantic_count
        return {
            "total_calls": total,
            "by_status": by_status,
            "direct_db_calls": direct_count,
            "hit_rate": (hits / total) if total else 0.0,
            "total_cost_usd": round(total_cost, 6),
            "dollars_saved_usd": round(dollars_saved, 6),
            "p50_latency_ms": round(p50_ms, 2),
            "p95_latency_ms": round(p95_ms, 2),
            "judgment_count": int(j_count or 0),
            "avg_judgment_score": round(float(j_avg), 4) if j_avg is not None else None,
        }

    async def evict_question_cache(
        self, tenant_id: str, question: str, sql: str | None = None
    ) -> int:
        """Delete tenant question_cache rows matching the question or SQL (feedback self-heal)."""
        pool = self._require_pool()
        prefix = f"{tenant_id}:%"
        async with pool.connection() as conn, conn.cursor() as cur:
            if sql and sql.strip():
                await cur.execute(
                    """DELETE FROM question_cache
                       WHERE scope LIKE %s
                         AND (LOWER(question) = LOWER(%s) OR sql = %s)""",
                    (prefix, question.strip(), sql.strip()),
                )
            else:
                await cur.execute(
                    """DELETE FROM question_cache
                       WHERE scope LIKE %s AND LOWER(question) = LOWER(%s)""",
                    (prefix, question.strip()),
                )
            return int(cur.rowcount or 0)

    async def prune_expired(self) -> dict[str, int]:
        """Delete expired rows from cache_entries and question_cache."""
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "DELETE FROM cache_entries WHERE expires_at IS NOT NULL AND expires_at <= now()"
            )
            deleted_cache = int(cur.rowcount or 0)
            await cur.execute(
                "DELETE FROM question_cache WHERE expires_at IS NOT NULL AND expires_at <= now()"
            )
            deleted_q = int(cur.rowcount or 0)
        return {"cache_entries": deleted_cache, "question_cache": deleted_q}


class MemoryStore:
    """In-memory async store matching PostgresStore for offline unit tests."""

    def __init__(self):
        self.entries: dict[str, dict[str, Any]] = {}
        self.question_entries: dict[str, dict[str, Any]] = {}
        self.calls: list[dict[str, Any]] = []
        self.judgments: list[dict[str, Any]] = []
        self.feedback: list[dict[str, Any]] = []

    @staticmethod
    def _is_expired(expires_at: float | None) -> bool:
        return expires_at is not None and time.time() >= expires_at

    async def open(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def ping(self) -> bool:
        return True

    async def get_exact(self, key: str) -> dict[str, Any] | None:
        entry = self.entries.get(key)
        if not entry or self._is_expired(entry.get("expires_at")):
            return None
        entry["hits"] += 1
        return entry["response"]

    async def get_semantic(
        self, scope: str, embedding: list[float], threshold: float
    ) -> tuple[str, dict[str, Any], float] | None:
        best_key: str | None = None
        best_sim = -1.0
        for key, entry in self.entries.items():
            if entry["scope"] != scope or entry["embedding"] is None:
                continue
            if self._is_expired(entry.get("expires_at")):
                continue
            if len(entry["embedding"]) != len(embedding):
                continue
            sim = cosine_similarity(embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_key = key
        if best_key is None or best_sim < threshold:
            return None
        self.entries[best_key]["hits"] += 1
        return best_key, self.entries[best_key]["response"], best_sim

    async def put_cache(
        self,
        key: str,
        scope: str,
        embedding: list[float] | None,
        response: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        prev = self.entries.get(key)
        expires_at = (
            time.time() + ttl_seconds if ttl_seconds and ttl_seconds > 0 else None
        )
        self.entries[key] = {
            "scope": scope,
            "embedding": embedding
            if embedding is not None
            else (prev["embedding"] if prev else None),
            "response": response,
            "hits": prev["hits"] if prev else 0,
            "expires_at": expires_at,
        }

    async def get_question_cache(
        self, scope: str, embedding: list[float], threshold: float
    ) -> tuple[str, str, str, float] | None:
        best_key: str | None = None
        best_sim = -1.0
        for key, entry in self.question_entries.items():
            if entry["scope"] != scope or entry["embedding"] is None:
                continue
            if self._is_expired(entry.get("expires_at")):
                continue
            if len(entry["embedding"]) != len(embedding):
                continue
            sim = cosine_similarity(embedding, entry["embedding"])
            if sim > best_sim:
                best_sim = sim
                best_key = key
        if best_key is None or best_sim < threshold:
            return None
        hit = self.question_entries[best_key]
        hit["hits"] += 1
        return best_key, hit["sql"], hit["answer"], best_sim

    async def put_question_cache(
        self,
        key: str,
        scope: str,
        question: str,
        embedding: list[float],
        sql: str,
        answer: str,
        ttl_seconds: int | None = None,
    ) -> None:
        prev = self.question_entries.get(key)
        expires_at = (
            time.time() + ttl_seconds if ttl_seconds and ttl_seconds > 0 else None
        )
        self.question_entries[key] = {
            "scope": scope,
            "question": question,
            "embedding": embedding,
            "sql": sql,
            "answer": answer,
            "hits": prev["hits"] if prev else 0,
            "expires_at": expires_at,
        }

    async def log_call(
        self,
        model: str,
        tokens_in: int,
        tokens_out: int,
        latency_ms: float,
        cost_usd: float,
        cache_status: str,
        prompt_hash: str,
        *,
        tenant_id: str = "default",
        cache_lookup_ms: float = 0.0,
        upstream_ms: float = 0.0,
    ) -> int:
        call_id = len(self.calls) + 1
        self.calls.append(
            {
                "id": call_id,
                "model": model,
                "tokens_in": tokens_in,
                "tokens_out": tokens_out,
                "latency_ms": latency_ms,
                "cost_usd": cost_usd,
                "cache_status": cache_status,
                "prompt_hash": prompt_hash,
                "tenant_id": tenant_id,
                "cache_lookup_ms": cache_lookup_ms,
                "upstream_ms": upstream_ms,
            }
        )
        return call_id

    async def save_feedback(
        self,
        *,
        tenant_id: str = "default",
        question: str,
        sql: str | None = None,
        answer: str | None = None,
        rating: str,
        comment: str = "",
        cache_status: str = "",
    ) -> int:
        row_id = len(self.feedback) + 1
        self.feedback.append(
            {
                "id": row_id,
                "tenant_id": tenant_id,
                "question": question,
                "sql": sql,
                "answer": answer,
                "rating": rating,
                "comment": comment,
                "cache_status": cache_status,
            }
        )
        return row_id

    async def log_judgment(
        self,
        call_id: int,
        fresh_response: str,
        cached_response: str,
        score: float,
        verdict: str,
    ) -> None:
        self.judgments.append(
            {
                "call_id": call_id,
                "fresh_response": fresh_response,
                "cached_response": cached_response,
                "score": score,
                "verdict": verdict,
            }
        )

    async def get_stats(self) -> dict[str, Any]:
        by_status: dict[str, int] = {"miss": 0, "exact": 0, "semantic": 0}
        direct_count = 0
        latencies: list[float] = []
        total_cost = 0.0
        dollars_saved = 0.0
        for row in self.calls:
            status = row["cache_status"]
            if status == "direct":
                direct_count += 1
            by_status[status] = by_status.get(status, 0) + 1
            latencies.append(float(row["latency_ms"]))
            total_cost += float(row["cost_usd"])
            if status in ("exact", "semantic"):
                dollars_saved += estimate_cost(row["model"], row["tokens_in"], row["tokens_out"])
        total = len(self.calls)
        hits = by_status.get("exact", 0) + by_status.get("semantic", 0)
        j_count = len(self.judgments)
        j_avg = (
            sum(j["score"] for j in self.judgments) / j_count if j_count else None
        )
        return {
            "total_calls": total,
            "by_status": by_status,
            "direct_db_calls": direct_count,
            "hit_rate": (hits / total) if total else 0.0,
            "total_cost_usd": round(total_cost, 6),
            "dollars_saved_usd": round(dollars_saved, 6),
            "p50_latency_ms": round(_percentile(latencies, 0.50), 2),
            "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
            "judgment_count": j_count,
            "avg_judgment_score": round(j_avg, 4) if j_avg is not None else None,
        }

    async def evict_question_cache(
        self, tenant_id: str, question: str, sql: str | None = None
    ) -> int:
        """Delete matching tenant question_cache entries from memory."""
        prefix = f"{tenant_id}:"
        q_low = question.strip().lower()
        sql_clean = (sql or "").strip()
        to_delete = [
            key
            for key, entry in self.question_entries.items()
            if str(entry.get("scope", "")).startswith(prefix)
            and (
                str(entry.get("question", "")).strip().lower() == q_low
                or (bool(sql_clean) and str(entry.get("sql", "")).strip() == sql_clean)
            )
        ]
        for key in to_delete:
            self.question_entries.pop(key, None)
        return len(to_delete)

    async def prune_expired(self) -> dict[str, int]:
        """Delete expired rows from in-memory cache stores."""
        expired_cache = [k for k, v in self.entries.items() if self._is_expired(v.get("expires_at"))]
        for k in expired_cache:
            self.entries.pop(k, None)
        expired_q = [
            k for k, v in self.question_entries.items() if self._is_expired(v.get("expires_at"))
        ]
        for k in expired_q:
            self.question_entries.pop(k, None)
        return {"cache_entries": len(expired_cache), "question_cache": len(expired_q)}
