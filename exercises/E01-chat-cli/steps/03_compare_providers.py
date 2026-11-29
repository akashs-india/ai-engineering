"""Step 3: the same conversation on every available provider, through one interface.

Run:  python -m uv run python steps/03_compare_providers.py

Runs Claude now; also runs Foundry once FOUNDRY_* is set in .env (after Dec 6).
Each call is logged to logs/calls.jsonl with its provider, so
`06_call_log.py --summary` covers both.

Compare (with Foundry):
  - stop reason names before/after normalising
  - prompt tokens: Claude reports uncached only, OpenAI-style reports the total
  - reasoning: Claude returns thinking blocks; OpenAI-style returns only a count
  - deployment name vs the model that actually answered
And with Claude alone, compare turn-2 input with step 6 (thinking blocks resent)
vs here (plain-text history, thinking dropped).
"""

from dotenv import load_dotenv

from call_log import cost, log_call
from providers import available_providers

load_dotenv()

SYSTEM = "You are a concise assistant for on-call engineers. Keep answers under 120 words."
TURNS = [
    "An alert fires daily at 02:00 UTC for 3 minutes. Three likely causes?",
    "Which one would you check first, and with what command?",
]

rows = []
for p in available_providers():
    history: list[dict] = []
    for i, question in enumerate(TURNS, 1):
        history.append({"role": "user", "content": question})
        r = p.chat(SYSTEM, history, max_tokens=2000)
        history.append({"role": "assistant", "content": r.text})  # plain text only
        # Cost: the price table only knows Claude models; others log None (unknown).
        uncached = r.prompt_tokens - r.cached_tokens
        usd = cost(r.model, uncached, r.output_tokens, cache_read=r.cached_tokens)
        log_call({"label": f"compare-turn-{i}", "provider": r.provider,
                  "request_model": getattr(p, "model", None), "response_model": r.model,
                  "response_id": r.response_id, "stop_reason": r.stop, "raw_stop": r.raw_stop,
                  "input_tokens": uncached, "cache_read_tokens": r.cached_tokens,
                  "cache_write_tokens": 0, "output_tokens": r.output_tokens,
                  "thinking_tokens": r.reasoning_tokens,
                  "ttft_s": round(r.ttft_s, 3) if r.ttft_s is not None else None,
                  "latency_s": round(r.latency_s, 3), "cost_usd": usd})
        rows.append((p.name, i, r, usd))
        print(f"\n[{p.name} turn {i}] {r.text}")

print("\n| provider | turn | model | prompt tok | cached | out (reasoning) | stop (raw) | TTFT | latency | cost |")
print("|---|---|---|---|---|---|---|---|---|---|")
for name, i, r, usd in rows:
    ttft = f"{r.ttft_s:.2f}s" if r.ttft_s is not None else "none"
    c = f"${usd:.6f}" if usd is not None else "unknown"
    print(f"| {name} | {i} | {r.model} | {r.prompt_tokens:,} | {r.cached_tokens:,} | "
          f"{r.output_tokens} ({r.reasoning_tokens}) | {r.stop} ({r.raw_stop}) | {ttft} | "
          f"{r.latency_s:.2f}s | {c} |")
