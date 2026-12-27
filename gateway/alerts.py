"""Optional webhook alerting for cache quality drift and eval accuracy regressions."""

from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
from typing import Any

import httpx

_LAST_ALERT_AT: dict[str, float] = {}


def clear_alert_cooldowns() -> None:
    """Clear per-event cooldown state (for tests)."""
    _LAST_ALERT_AT.clear()


def detect_webhook_kind(webhook_url: str) -> str:
    """Detect webhook provider format from URL ('slack', 'discord', or 'generic')."""
    low = (webhook_url or "").strip().lower()
    if "hooks.slack.com" in low or "slack.com/api/" in low:
        return "slack"
    if "discord.com/api/webhooks" in low or "discordapp.com/api/webhooks" in low:
        return "discord"
    return "generic"


def format_alert_payload(
    webhook_url: str,
    *,
    event: str,
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Slack, Discord, or generic JSON webhook payload."""
    kind = detect_webhook_kind(webhook_url)
    info = details or {}
    ts = dt.datetime.now(dt.UTC).isoformat()
    detail_lines = [f"- {k}: {v}" for k, v in info.items()]
    detail_block = "\n".join(detail_lines)

    if kind == "slack":
        text = f"*[{event.upper()}] {title}*\n{message}"
        if detail_block:
            text += f"\n{detail_block}"
        return {"text": text}

    if kind == "discord":
        content = f"**[{event.upper()}] {title}**\n{message}"
        embed: dict[str, Any] = {
            "title": title,
            "description": message,
            "color": 15158332,  # red
            "timestamp": ts,
            "fields": [
                {"name": str(k), "value": str(v)[:1024], "inline": True} for k, v in info.items()
            ],
        }
        return {"content": content, "embeds": [embed]}

    return {
        "event": event,
        "title": title,
        "message": message,
        "details": info,
        "timestamp": ts,
    }


def _cooldown_allows(event: str, min_interval_s: float) -> bool:
    if min_interval_s <= 0:
        return True
    now = time.monotonic()
    last = _LAST_ALERT_AT.get(event)
    if last is not None and (now - last) < min_interval_s:
        return False
    _LAST_ALERT_AT[event] = now
    return True


async def send_alert_async(
    webhook_url: str | None,
    *,
    event: str,
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
    http_client: httpx.AsyncClient | None = None,
    min_interval_seconds: float | None = None,
    timeout: float = 10.0,
) -> bool:
    """POST an alert payload to ALERT_WEBHOOK_URL without raising on failure."""
    url = (webhook_url or "").strip()
    if not url:
        return False
    cooldown = (
        float(os.environ.get("ALERT_MIN_INTERVAL_SECONDS", "0") or 0)
        if min_interval_seconds is None
        else float(min_interval_seconds)
    )
    if not _cooldown_allows(event, cooldown):
        return False

    payload = format_alert_payload(
        url, event=event, title=title, message=message, details=details
    )
    try:
        if http_client is not None:
            resp = await http_client.post(url, json=payload)
        else:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, json=payload)
        if 200 <= resp.status_code < 300:
            return True
        print(
            f"[alerts] webhook HTTP {resp.status_code} for {event}: {resp.text[:200]}",
            file=sys.stderr,
        )
        return False
    except Exception as e:  # noqa: BLE001 - alerting must never crash caller
        print(f"[alerts] webhook failed for {event}: {e}", file=sys.stderr)
        return False


def send_alert_sync(
    webhook_url: str | None,
    *,
    event: str,
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
    http_client: httpx.Client | None = None,
    min_interval_seconds: float | None = None,
    timeout: float = 10.0,
) -> bool:
    """Synchronous webhook POST helper for CLI scripts like evals/run_eval.py."""
    url = (webhook_url or "").strip()
    if not url:
        return False
    cooldown = (
        float(os.environ.get("ALERT_MIN_INTERVAL_SECONDS", "0") or 0)
        if min_interval_seconds is None
        else float(min_interval_seconds)
    )
    if not _cooldown_allows(event, cooldown):
        return False

    payload = format_alert_payload(
        url, event=event, title=title, message=message, details=details
    )
    try:
        if http_client is not None:
            resp = http_client.post(url, json=payload)
        else:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(url, json=payload)
        if 200 <= resp.status_code < 300:
            return True
        print(
            f"[alerts] webhook HTTP {resp.status_code} for {event}: "
            f"{json.dumps(payload)[:120]}",
            file=sys.stderr,
        )
        return False
    except Exception as e:  # noqa: BLE001 - alerting must never crash caller
        print(f"[alerts] webhook failed for {event}: {e}", file=sys.stderr)
        return False
