"""Resilient HTTP helpers for calling SQL Analyst Gateway across cold starts."""

import time
from collections.abc import Callable
from typing import Any

import httpx

TRANSIENT_GATEWAY_STATUSES = frozenset({502, 503, 504})


def format_gateway_error(resp: httpx.Response) -> str:
    """Return a clean human-readable error message without dumping raw HTML pages."""
    content_type = (resp.headers.get("content-type") or "").lower()
    raw = (resp.text or "").strip()
    if "application/json" in content_type or raw.startswith("{"):
        try:
            body = resp.json()
            if isinstance(body, dict):
                err = body.get("error")
                if isinstance(err, dict) and err.get("message"):
                    return f"Gateway returned HTTP {resp.status_code}: {err['message']}"
                if body.get("detail"):
                    return f"Gateway returned HTTP {resp.status_code}: {body['detail']}"
        except ValueError:
            pass
    if "text/html" in content_type or raw.lower().startswith(("<!doctype", "<html")):
        if resp.status_code in TRANSIENT_GATEWAY_STATUSES:
            return (
                f"Gateway returned HTTP {resp.status_code} (service is still waking up or "
                "restarting on Render). Please wait a few seconds and retry."
            )
        return f"Gateway returned HTTP {resp.status_code} (HTML error page)."
    snippet = raw[:300] if raw else "empty response"
    return f"Gateway returned HTTP {resp.status_code}: {snippet}"


def post_gateway_with_retry(
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any],
    timeout: float = 120.0,
    retry_delays: tuple[float, ...] = (5.0, 10.0, 15.0),
    on_retry: Callable[[int, int, str], None] | None = None,
    post_fn: Callable[..., httpx.Response] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """POST to the gateway with automatic retry through cloud cold-start 502/503/504s."""
    sender = post_fn or httpx.post
    total_attempts = len(retry_delays) + 1
    last_exc: httpx.HTTPError | None = None
    last_resp: httpx.Response | None = None

    for attempt in range(total_attempts):
        try:
            resp = sender(url, headers=headers, json=json_body, timeout=timeout)
            if resp.status_code not in TRANSIENT_GATEWAY_STATUSES:
                return resp
            last_resp = resp
            reason = f"HTTP {resp.status_code}"
        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_exc = exc
            reason = type(exc).__name__

        if attempt < len(retry_delays):
            delay = retry_delays[attempt]
            if on_retry is not None:
                on_retry(attempt + 2, total_attempts, reason)
            sleep_fn(delay)

    if last_resp is not None:
        return last_resp
    assert last_exc is not None
    raise last_exc
