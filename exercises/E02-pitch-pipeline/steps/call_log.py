"""Reusable per-call logging: one JSON line per model call, plus a summary.

Used by step 6 onwards. Import it from a step script:
    from call_log import cost, log_call, summarize

What gets logged is METADATA only (tokens, timings, cost, stop reason), never
prompt or answer text. That mirrors OpenTelemetry's "content capture off"
default: logs are copied around and kept, so keep content out of them.

Field names loosely follow the OpenTelemetry GenAI conventions (gen_ai.*), so
moving to real OTel later (E17) is a rename, not a redesign.
"""

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "calls.jsonl"

# USD per million tokens. Prices change: check the provider's pricing page and
# record when you did. Haiku 5.5 has a long-prompt tier above 100k prompt tokens.
PRICES = {
    "claude-haiku-5-5": {
        "checked": "2026-11-27",
        "tier_threshold": 100_000,  # prompt tokens (uncached + cache read + cache write)
        "base": {"input": 0.10, "output": 0.50},
        "long": {"input": 0.50, "output": 2.50},
        "cache_write_multiplier": 1.25,  # 5-minute cache write costs 1.25x input
        "cache_read_multiplier": 0.10,   # cache read costs 0.1x input
    },
}


def cost(model: str, input_tokens: int, output_tokens: int,
         cache_read: int = 0, cache_write: int = 0) -> float | None:
    """Cost of one call in USD, or None if the model isn't in the price table.

    None, not 0: an unknown price must show up as "unknown" in reports. Silently
    counting it as free is how cost dashboards end up wrong.
    """
    p = PRICES.get(model)
    if p is None:
        return None
    prompt_tokens = input_tokens + cache_read + cache_write
    rates = p["long"] if prompt_tokens > p["tier_threshold"] else p["base"]
    usd = (input_tokens * rates["input"]
           + cache_write * rates["input"] * p["cache_write_multiplier"]
           + cache_read * rates["input"] * p["cache_read_multiplier"]
           + output_tokens * rates["output"])  # output includes thinking tokens
    return usd / 1_000_000


def log_call(record: dict) -> None:
    """Append one call record to the JSONL log."""
    LOG_PATH.parent.mkdir(exist_ok=True)
    record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **record}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def streamed_call(client, label: str, **request) -> tuple[object | None, dict]:
    """Stream one request, log it, and return (final_message, record).

    Measures time to first answer token (TTFT) and total latency. Errors are
    logged too (a failed call is still a call), then re-raised.
    """
    model = request["model"]
    record = {"label": label, "provider": "anthropic", "request_model": model}
    start = time.perf_counter()
    ttft = None
    try:
        with client.messages.stream(**request) as stream:
            for event in stream:
                if (ttft is None and event.type == "content_block_delta"
                        and event.delta.type == "text_delta"):
                    ttft = time.perf_counter() - start
            final = stream.get_final_message()
    except Exception as e:  # log, then let the caller decide (retries are step 7)
        record.update(
            error=type(e).__name__,                       # e.g. RateLimitError, APITimeoutError
            status_code=getattr(e, "status_code", None),  # None for timeouts/connection errors
            request_id=getattr(e, "request_id", None),    # quote this in a support ticket
            latency_s=round(time.perf_counter() - start, 3),  # includes the SDK's hidden retries
        )
        log_call(record)
        raise

    u = final.usage
    cache_read = u.cache_read_input_tokens or 0
    cache_write = u.cache_creation_input_tokens or 0
    thinking = getattr(u.output_tokens_details, "thinking_tokens", 0) or 0
    record.update(
        response_id=final.id,
        response_model=final.model,
        stop_reason=final.stop_reason,
        input_tokens=u.input_tokens,        # uncached input only (Anthropic)
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        output_tokens=u.output_tokens,      # includes thinking
        thinking_tokens=thinking,
        ttft_s=round(ttft, 3) if ttft is not None else None,
        latency_s=round(time.perf_counter() - start, 3),
        cost_usd=cost(final.model, u.input_tokens, u.output_tokens, cache_read, cache_write),
    )
    log_call(record)
    return final, record


def _pct(values: list[float], p: float) -> float:
    """Nearest-rank percentile. Fine for small samples."""
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def summarize(path: Path = LOG_PATH) -> None:
    """Print the questions you'd ask of a production LLM app's logs."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    ok = [r for r in rows if "error" not in r]
    errors = len(rows) - len(ok)
    print(f"\n=== Summary of {path.name}: {len(rows)} calls, {errors} errors ===")
    if not ok:
        return

    costs = [r["cost_usd"] for r in ok if r["cost_usd"] is not None]
    unknown = len(ok) - len(costs)
    print(f"cost        : ${sum(costs):.6f} total, ${sum(costs) / len(costs):.6f} per call"
          + (f"  ({unknown} calls with UNKNOWN price)" if unknown else ""))

    lat = [r["latency_s"] for r in ok]
    ttft = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    print(f"latency     : p50 {_pct(lat, 50):.2f}s, p95 {_pct(lat, 95):.2f}s, max {max(lat):.2f}s")
    if ttft:
        print(f"TTFT        : p50 {_pct(ttft, 50):.2f}s, p95 {_pct(ttft, 95):.2f}s")

    inp = sum(r["input_tokens"] for r in ok)
    cr = sum(r["cache_read_tokens"] for r in ok)
    cw = sum(r["cache_write_tokens"] for r in ok)
    out = sum(r["output_tokens"] for r in ok)
    think = sum(r["thinking_tokens"] for r in ok)
    prompt = inp + cr + cw
    print(f"tokens      : prompt {prompt:,} (uncached {inp:,}, cache read {cr:,}, cache write {cw:,}), "
          f"output {out:,}")
    print(f"cache hit   : {cr / prompt:.0%} of prompt tokens read from cache")
    print(f"thinking    : {think / out:.0%} of output tokens" if out else "thinking    : n/a")

    stops: dict[str, int] = {}
    for r in ok:
        stops[r["stop_reason"]] = stops.get(r["stop_reason"], 0) + 1
    print(f"stop reasons: {stops}")
    truncated = [r["label"] for r in ok if r["stop_reason"] == "max_tokens"]
    if truncated:
        print(f"  ⚠ truncated (max_tokens): {truncated}")
