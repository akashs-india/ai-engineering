"""Step 6: log every call (tokens, latency, cost, stop reason) and summarise.

Run:  python -m uv run python steps/06_call_log.py
      python -m uv run python steps/06_call_log.py --summary   (summary only)

Each call appends one JSON line to logs/calls.jsonl (gitignored). The log is
metadata only, never prompt or answer text. The logic lives in call_log.py
so later steps can reuse it.

What this run does:
  - a scripted 3-turn chat (history resent each turn, as in step 4)
  - one deliberately truncated call (max_tokens=60), so the log has a
    max_tokens stop for the summary to flag
Then it prints the summary over the WHOLE log, so it accumulates across runs.
"""

import os
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from call_log import LOG_PATH, streamed_call, summarize

load_dotenv()

if "--summary" in sys.argv:
    summarize()
    sys.exit()

client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
SYSTEM = "You are a concise assistant for on-call engineers. Keep answers under 120 words."

TURNS = [
    "An alert fires daily at 02:00 UTC for 3 minutes. Three likely causes?",
    "Which one would you check first, and with what command?",
    "Write a 3-line handoff note for the next on-call engineer.",
]

history: list[dict] = []
print(f"Logging to {LOG_PATH}\n")
print("| call | in | out (thinking) | TTFT | latency | cost | stop |")
print("|---|---|---|---|---|---|---|")


def show(r: dict) -> None:
    ttft = f"{r['ttft_s']:.2f}s" if r["ttft_s"] is not None else "none"
    cost = f"${r['cost_usd']:.6f}" if r["cost_usd"] is not None else "unknown"
    print(f"| {r['label']} | {r['input_tokens']:,} | {r['output_tokens']} ({r['thinking_tokens']}) | "
          f"{ttft} | {r['latency_s']:.2f}s | {cost} | {r['stop_reason']} |")


for i, question in enumerate(TURNS, 1):
    history.append({"role": "user", "content": question})
    final, record = streamed_call(client, f"turn-{i}", model=MODEL, max_tokens=2000,
                                  system=SYSTEM, messages=history)
    history.append({"role": "assistant", "content": final.content})
    show(record)

# A deliberately tight limit: thinking can eat the whole budget (step 1, call 2).
final, record = streamed_call(client, "tight-limit", model=MODEL, max_tokens=60, system=SYSTEM,
                              messages=[{"role": "user", "content": TURNS[0]}])
show(record)

summarize()


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-11-28, claude-haiku-5-5 (first run; log started empty)
#
# | call        | in  | out (thinking) | TTFT  | latency | cost      | stop       |
# |-------------|-----|----------------|-------|---------|-----------|------------|
# | turn-1      |  67 | 223 (0)        | 0.70s | 1.73s   | $0.000118 | end_turn   |
# | turn-2      | 305 | 369 (164)      | 1.32s | 2.30s   | $0.000215 | end_turn   |
# | turn-3      | 699 | 236 (73)       | 0.89s | 1.55s   | $0.000188 | end_turn   |
# | tight-limit |  67 | 60 (0)         | 0.49s | 0.70s   | $0.000037 | max_tokens |
# Summary: 4 calls, $0.000558, p50 latency 1.55s, TTFT p50 0.70s, cache hit 0%,
#   thinking 27% of output.
#
# Observations:
# - TTFT tracks thinking: roughly 0.5s fixed + thinking tokens / ~200 tok/s.
#     turn-1: 0 thinking   -> 0.70s
#     turn-3: 73 thinking  -> 0.89s  (0.5 + 0.37)
#     turn-2: 164 thinking -> 1.32s  (0.5 + 0.82)
#   The log alone explains latency once it records thinking tokens.
# - The tight-limit call DID return text this time (0 thinking), unlike step 1's
#   50-token call (all thinking, no text). Both are failures, just different
#   ones: here a truncated answer that LOOKS valid. Only stop_reason tells you,
#   which is why the summary flags max_tokens stops.
# - Adaptive thinking is unpredictable per call: the same question got 0 thinking
#   here (twice) but 122 and 561 tokens in steps 1 and 4. So budget max_tokens
#   for the worst case, not the typical one.
# - Input growth again includes previous full output (thinking too):
#     turn-3 699 ≈ 305 + 369 + new message.
# - "Under 120 words" in the system prompt kept answers at 223-369 tokens vs
#   1,301 in step 4, so the history grew ~4x slower. Answer length is a cost lever.
# - Cache hit 0%: no cache_control sent. Also, only turn-3 (699 tokens) is over
#   Haiku 5.5's 512-token minimum cacheable prompt, so most calls couldn't be
#   cached anyway. Step 8 uses a prompt big enough to cache.
# - p95 over 4 calls is just the max. Percentiles need many samples to mean much.
# - Scale check: $0.00014 per call ≈ $140 per million calls at this size.
#
# Raw output (verbatim, Run 1):
# ----------------------------------------
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/06_call_log.py
# Logging to C:\Development\Learning\ai-engineering\exercises\E01-chat-cli\logs\calls.jsonl
#
# | call | in | out (thinking) | TTFT | latency | cost | stop |
# |---|---|---|---|---|---|---|
# | turn-1 | 67 | 223 (0) | 0.70s | 1.73s | $0.000118 | end_turn |
# | turn-2 | 305 | 369 (164) | 1.32s | 2.30s | $0.000215 | end_turn |
# | turn-3 | 699 | 236 (73) | 0.89s | 1.55s | $0.000188 | end_turn |
# | tight-limit | 67 | 60 (0) | 0.49s | 0.70s | $0.000037 | max_tokens |
#
# === Summary of calls.jsonl: 4 calls, 0 errors ===
# cost        : $0.000558 total, $0.000139 per call
# latency     : p50 1.55s, p95 2.30s, max 2.30s
# TTFT        : p50 0.70s, p95 1.32s
# tokens      : prompt 1,138 (uncached 1,138, cache read 0, cache write 0), output 888
# cache hit   : 0% of prompt tokens read from cache
# thinking    : 27% of output tokens
# stop reasons: {'end_turn': 3, 'max_tokens': 1}
#   ⚠ truncated (max_tokens): ['tight-limit']
# ----------------------------------------

# Run 2: 2026-11-28, --summary only (no API calls)
#
# Observations:
# - Identical numbers to Run 1: the summary is computed purely from
#   logs/calls.jsonl, with no API calls and no cost. The log is the source of
#   truth; analysis can happen later, offline, or in another tool.
#
# Raw output (verbatim, Run 2):
# ----------------------------------------
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/06_call_log.py --summary
#
# === Summary of calls.jsonl: 4 calls, 0 errors ===
# cost        : $0.000558 total, $0.000139 per call
# latency     : p50 1.55s, p95 2.30s, max 2.30s
# TTFT        : p50 0.70s, p95 1.32s
# tokens      : prompt 1,138 (uncached 1,138, cache read 0, cache write 0), output 888
# cache hit   : 0% of prompt tokens read from cache
# thinking    : 27% of output tokens
# stop reasons: {'end_turn': 3, 'max_tokens': 1}
#   ⚠ truncated (max_tokens): ['tight-limit']
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> 
# ----------------------------------------
