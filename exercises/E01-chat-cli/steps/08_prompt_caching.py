"""Step 8: prompt caching. Make the provider reuse a long, identical prompt prefix.

Run:  python -m uv run python steps/08_prompt_caching.py

Before running, read: https://platform.claude.com/docs/en/build-with-claude/prompt-caching

What the docs say (checked 2026-11-28):
  - Opt-in per request. Either ONE top-level `cache_control={"type": "ephemeral"}`
    (automatic caching: the breakpoint goes on the last cacheable block and moves
    forward as a conversation grows) or `cache_control` on up to 4 blocks.
    Automatic uses one of the 4 slots; with 4 explicit ones already, it is a 400.
  - A write happens ONLY at a breakpoint: one entry, keyed by a hash of everything
    up to that block. A read walks back up to 20 blocks looking for an entry an
    EARLIER request wrote. It never caches stable content behind the breakpoint.
    So if the marked block changes every request (e.g. the new question), nothing
    is ever reused: put the marker on the last block that stays the same.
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

Experiments (about 12 calls, roughly $0.004 in total; F runs before E):
  A) no cache_control, same prompt twice         -> no cache fields at all
  B) automatic caching, same prompt twice        -> write, then read
  C) change ONE early line (a version stamp)      -> miss: writes again
  D) same system prompt, different question, AUTOMATIC caching -> predict first!
     (B wrote its entry at the end of question 1; is there an entry for the
      system prompt alone?)
  F) explicit breakpoint on the system prompt, two different questions
     -> F1 writes the system prompt, F2 reads it although the question changed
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
        history: list | None = None, pin_system: bool = False):
    messages = (history or []) + [{"role": "user", "content": question}]
    extra = {"cache_control": CACHE} if cache else {}
    sys_arg = system
    if pin_system:  # explicit breakpoint on the system block instead of automatic
        extra = {}
        sys_arg = [{"type": "text", "text": system, "cache_control": CACHE}]
    final, r = streamed_call(client, label, model=MODEL, max_tokens=400,
                             system=sys_arg, messages=messages, **extra)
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

print("D) same system prompt, different question (automatic caching)")
ask("D1 new-question", Q2)

print("F) explicit breakpoint on the system prompt, different questions")
FRESH = runbook("pinned-" + secrets.token_hex(4))  # new prefix, so F1 must write
ask("F1 pinned-write", Q1, system=FRESH, pin_system=True)
ask("F2 pinned-read", Q2, system=FRESH, pin_system=True)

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


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-05, claude-haiku-5-5, anthropic SDK 2.14.0, system prompt 4,683 tokens
#
# | exp | call               | uncached | write | read  | what happened                                  |
# |-----|--------------------|----------|-------|-------|------------------------------------------------|
# | A   | A1, A2 no cache    | 4,711    | 0     | 0     | no caching without cache_control               |
# | B   | B1 write           | 4        | 4,707 | 0     | automatic: whole prompt written                |
# | B   | B2 read            | 4        | 0     | 4,707 | identical request: whole prompt read           |
# | C   | C1 changed stamp   | 4        | 4,702 | 0     | one early line changed: full miss              |
# | D   | D1 new question    | 4        | 4,699 | 0     | automatic + new question: FULL MISS            |
# | F   | F1 pinned write    | 35       | 4,678 | 0     | explicit on system: system written, Q after BP |
# | F   | F2 pinned read     | 27       | 0     | 4,678 | new question still reads the system prompt     |
# | E   | E1 turn 1          | 4        | 0     | 4,707 | same as B1, so it read B's entry               |
# | E   | E2 turn 2          | 4        | 414   | 4,707 | reads turn 1, writes reply + new question      |
# | E   | E3 turn 3          | 4        | 372   | 5,121 | reads 4,707 + 414 = 5,121: the chain holds     |
# Same request uncached vs read (A1 vs B2): $0.000616 vs $0.000214, 65% cheaper in total.
#
# Observations:
# - Prediction for D: ______ (fill in what you expected before the run)
# - D is the key result: with automatic caching, a different question on the SAME
#   system prompt missed completely (read 0, write 4,699). B wrote its only entry
#   at the end of question 1; no request ever wrote one at "system prompt only",
#   and the lookback only finds earlier writes. Automatic caching shares a cache
#   within one conversation, never across conversations or one-shot questions.
# - F is the fix: an explicit breakpoint on the system block. F2 read all 4,678
#   system tokens although its question was new. The question now shows up as
#   uncached input (35 and 27 tokens) because it sits AFTER the breakpoint.
# - C: changing one line at the top (the version stamp) invalidated everything
#   after it. The hash covers the whole prefix, so an early change is a full miss.
# - E: the conversation chain works as documented. Each turn reads the previous
#   turn's prefix and writes only the new reply + question (E3's read 5,121 =
#   E2's 4,707 + 414). E1 was byte-identical to B1, so it read B's entry: caches
#   are shared by any request with the same prefix, not per "experiment" or chat.
# - input_tokens is 4 whenever the breakpoint is on the last block, never 0 (same
#   as step 8b): a few formatting tokens always follow the breakpoint.
# - Cost: input went from $0.000471 (A1) to $0.000048 (B2), 90% less, exactly the
#   0.1x read price. The total dropped only 65% because output is not discounted:
#   in B2, output was ~78% of the bill. Once the prompt is cached, output dominates.
# - The write premium is real but small: B1 cost $0.000765 vs A1 $0.000616
#   (+1.25x on input). It pays back on the first read.
# - TTFT showed no clear gain at 4.7k tokens (A ~1.1-1.3s, B2 1.04s). Prefill of
#   4.7k tokens is ~30 ms (step 5: ~150k tok/s); TTFT here is mostly thinking time,
#   which caching doesn't touch. The latency win needs much longer prompts.
# - C1 and E1 hit max_tokens (out = 400): thinking used the budget, answers were
#   cut off. Irrelevant to caching, but check stop_reason in real code.
#
# Raw output:
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python .\steps\08_prompt_caching.py
# System prompt: 4,683 tokens (Haiku 5.5's cache minimum is 512)
#
# A) no cache_control
# B) automatic caching, identical requests
# C) one early line changed (new version stamp)
# D) same system prompt, different question (automatic caching)
# F) explicit breakpoint on the system prompt, different questions
# E) 3-turn chat with automatic caching
#
# | call | uncached in | cache write | cache read | out | TTFT | cost |
# |---|---|---|---|---|---|---|
# | A1 no-cache | 4,711 | 0 | 0 | 289 | 1.104s | $0.000616 |
# | A2 no-cache | 4,711 | 0 | 0 | 322 | 1.256s | $0.000632 |
# | B1 write | 4 | 4,707 | 0 | 352 | 1.118s | $0.000765 |
# | B2 read | 4 | 0 | 4,707 | 333 | 1.043s | $0.000214 |
# | C1 changed-prefix | 4 | 4,702 | 0 | 400 | 2.1s | $0.000788 |
# | D1 new-question | 4 | 4,699 | 0 | 248 | 0.771s | $0.000712 |
# | F1 pinned-write | 35 | 4,678 | 0 | 382 | 1.548s | $0.000779 |
# | F2 pinned-read | 27 | 0 | 4,678 | 253 | 0.734s | $0.000176 |
# | E1 turn | 4 | 0 | 4,707 | 400 | 1.615s | $0.000247 |
# | E2 turn | 4 | 414 | 4,707 | 353 | 0.832s | $0.000276 |
# | E3 turn | 4 | 372 | 5,121 | 75 | 0.374s | $0.000136 |
#
# Same request, uncached vs cache read: $0.000616 vs $0.000214 (65% cheaper; output tokens are never discounted)