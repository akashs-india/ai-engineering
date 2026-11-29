"""Step 8: prompt caching. Make the provider reuse a long, identical prompt prefix.

Run:  python -m uv run python steps/08_prompt_caching.py

Before running, read: https://platform.claude.com/docs/en/build-with-claude/prompt-caching

What the docs say (checked 2026-11-28):
  - Opt-in per request. Either ONE top-level `cache_control={"type": "ephemeral"}`
    (automatic caching: the breakpoint goes on the last cacheable block and moves
    forward as a conversation grows) or `cache_control` on up to 4 blocks.
  - Prefix order is tools -> system -> messages. Change anything early in the
    prefix and everything after it misses.
  - Minimum cacheable prompt on Haiku 5.5: 512 tokens. Shorter prompts are simply
    not cached, with NO error. Only the usage fields tell you.
  - Default lifetime 5 minutes, refreshed free on each hit; "ttl": "1h" costs 2x.
  - Prices relative to base input: 5-min write 1.25x, 1-hour write 2x, read 0.1x.
  - usage.input_tokens = only tokens AFTER the last breakpoint. Total prompt =
    input_tokens + cache_read_input_tokens + cache_creation_input_tokens.
  - A cache entry becomes available only after the first response STARTS, so
    parallel requests fired at once all miss.
  - Caches are isolated per organisation and, on the Claude API, per workspace.

Experiments (about 10 calls, roughly $0.003 in total):
  A) no cache_control, same prompt twice         -> no cache fields at all
  B) automatic caching, same prompt twice        -> write, then read
  C) change ONE early line (a version stamp)      -> miss: writes again
  D) same prefix, different question             -> read (only the end changed)
  E) a 3-turn chat with automatic caching         -> each turn reads the last one's prefix
Every call goes through call_log, so `06_call_log.py --summary` shows the hit rate.
"""

import os
import secrets

from anthropic import Anthropic
from dotenv import load_dotenv

from call_log import streamed_call

load_dotenv()
client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
CACHE = {"type": "ephemeral"}  # 5-minute lifetime


def runbook(version: str) -> str:
    """A long system prompt (~3k tokens), like a real assistant's instructions.

    The version stamp goes FIRST on purpose. A fresh random stamp each run means
    a rerun within 5 minutes doesn't read the previous run's cache. Experiment C
    changes it to show what an early change does.
    """
    services = ["checkout-api", "payments-worker", "search-indexer", "auth-gateway",
                "notifications", "inventory-sync", "reporting-etl", "edge-cache"]
    checks = [
        "recent deploys and config changes in the last 2 hours",
        "error rate and latency (p50, p95, p99) against the 7-day baseline",
        "saturation: CPU, memory, connection pools, queue depth",
        "dependency health: database, cache, message bus, third-party APIs",
        "scheduled jobs (cron, timers, batch) that overlap the alert window",
        "certificate, token and secret expiry dates",
        "the on-call handoff log for known issues and open mitigations",
    ]
    lines = [f"Runbook version: {version}",
             "You are an assistant for on-call engineers. Answer in under 80 words.",
             "Use this runbook. Cite the service and check you relied on."]
    for s in services:
        lines.append(f"\n## Service: {s}")
        for i, c in enumerate(checks, 1):
            lines.append(f"{s} step {i}: check {c}. If abnormal, record the finding, "
                         f"link the dashboard, and escalate to the {s} owners if the "
                         f"customer impact lasts more than 15 minutes.")
    return "\n".join(lines)


SYSTEM = runbook(secrets.token_hex(4))
size = client.messages.count_tokens(model=MODEL, system=SYSTEM,
                                    messages=[{"role": "user", "content": "x"}]).input_tokens
print(f"System prompt: {size:,} tokens (Haiku 5.5's cache minimum is 512)\n")

rows = []


def ask(label: str, question: str, system: str = SYSTEM, cache: bool = True,
        history: list | None = None):
    messages = (history or []) + [{"role": "user", "content": question}]
    extra = {"cache_control": CACHE} if cache else {}
    final, r = streamed_call(client, label, model=MODEL, max_tokens=400,
                             system=system, messages=messages, **extra)
    rows.append(r)
    return final, messages


Q1 = "An alert fires daily at 02:00 UTC on checkout-api. What do I check first?"
Q2 = "payments-worker latency doubled after lunch. Where do I start?"

print("A) no cache_control")
ask("A1 no-cache", Q1, cache=False)
ask("A2 no-cache", Q1, cache=False)

print("B) automatic caching, identical requests")
ask("B1 write", Q1)
ask("B2 read", Q1)

print("C) one early line changed (new version stamp)")
ask("C1 changed-prefix", Q1, system=runbook("changed"))

print("D) same prefix, different question")
ask("D1 new-question", Q2)

print("E) 3-turn chat with automatic caching")
history: list = []
for i, q in enumerate([Q1, "And if that looks normal?", "Summarise as a 2-line handoff note."], 1):
    final, sent = ask(f"E{i} turn", q, history=history)
    history = sent + [{"role": "assistant", "content": final.content}]

print("\n| call | uncached in | cache write | cache read | out | TTFT | cost |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['label']} | {r['input_tokens']:,} | {r['cache_write_tokens']:,} | "
          f"{r['cache_read_tokens']:,} | {r['output_tokens']} | {r['ttft_s']}s | "
          f"${r['cost_usd']:.6f} |")

a = rows[0]["cost_usd"]
b2 = rows[3]["cost_usd"]
print(f"\nSame request, uncached vs cache read: ${a:.6f} vs ${b2:.6f} "
      f"({(1 - b2 / a):.0%} cheaper; output tokens are never discounted)")
