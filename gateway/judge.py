"""Background sampled re-judging of cached LLM responses."""

import json
import sys
from typing import Any

import httpx

from gateway.alerts import send_alert_async
from gateway.cache import post_with_retry


def extract_text(response: dict[str, Any]) -> str:
    """Extract assistant content or serialized tool_calls from a chat completion."""
    choices = response.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if content:
        return str(content)
    tool_calls = msg.get("tool_calls")
    if tool_calls:
        return json.dumps(tool_calls, sort_keys=True)
    return ""


def parse_judge_output(raw: str) -> tuple[float, str]:
    """Parse JSON {"score": 0..1, "verdict": str} from judge model output."""
    text = (raw or "").strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        data = json.loads(text)
        score = float(data["score"])
        score = max(0.0, min(1.0, score))
        verdict = str(data.get("verdict") or "unknown").strip() or "unknown"
        return score, verdict
    except (ValueError, KeyError, TypeError):
        return 0.0, "unknown"


async def rejudge_cache_hit(
    call_id: int,
    payload: dict[str, Any],
    cached_response: dict[str, Any],
    *,
    upstream_base_url: str,
    upstream_api_key: str,
    judge_model: str,
    store: Any,
    http_client: httpx.AsyncClient,
    alert_webhook_url: str = "",
) -> None:
    """Fetch a fresh upstream completion, score agreement with cache, and log judgment."""
    headers = {"Authorization": f"Bearer {upstream_api_key}"}
    base = upstream_base_url.rstrip("/")
    try:
        fresh_resp = await post_with_retry(
            http_client,
            f"{base}/chat/completions",
            headers=headers,
            json_body=payload,
            max_retries=2,
        )
        fresh_resp.raise_for_status()
        fresh_text = extract_text(fresh_resp.json())
        cached_text = extract_text(cached_response)

        judge_prompt = (
            "Compare a cached LLM response against a fresh LLM response to the same prompt. "
            'Respond ONLY with JSON: {"score": <float 0 to 1>, "verdict": "<equivalent|minor_diff|drift>"}.\n\n'
            f"CACHED:\n{cached_text}\n\nFRESH:\n{fresh_text}"
        )
        judge_resp = await post_with_retry(
            http_client,
            f"{base}/chat/completions",
            headers=headers,
            json_body={
                "model": judge_model,
                "messages": [{"role": "user", "content": judge_prompt}],
                "temperature": 0,
            },
            max_retries=2,
        )
        judge_resp.raise_for_status()
        score, verdict = parse_judge_output(extract_text(judge_resp.json()))
        await store.log_judgment(call_id, fresh_text, cached_text, score, verdict)
        if verdict.lower() == "drift" and alert_webhook_url:
            await send_alert_async(
                alert_webhook_url,
                event="cache_drift",
                title=f"Cache quality drift detected (call_id={call_id})",
                message=(
                    f"Sampled re-judge flagged verdict='{verdict}' with score={score:.2f}."
                ),
                details={
                    "call_id": call_id,
                    "score": round(score, 4),
                    "verdict": verdict,
                    "judge_model": judge_model,
                    "cached_preview": cached_text[:200],
                    "fresh_preview": fresh_text[:200],
                },
                http_client=http_client,
            )
    except Exception as e:  # noqa: BLE001 - background judge must never crash server
        print(f"[judge] rejudge failed for call_id={call_id}: {e}", file=sys.stderr)
