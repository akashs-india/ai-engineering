"""Step 5b (side experiment): does asking for summarized thinking make the model think more?

Run:  python -m uv run python steps/05b_display_experiment.py          (10 runs per setting)
      python -m uv run python steps/05b_display_experiment.py 20       (20 runs per setting)

Why: in steps 1 and 5 the summarized call thought ~2x as much (243 vs 122, 394 vs 216).
Two pairs can't separate cause from call-to-call variation. The docs say billing RULES
are the same for every display setting; this tests whether the AMOUNT of thinking is.

Three settings, because the earlier "default" runs sent NO thinking parameter while the
summarized runs sent one. The thinking config is rendered into the prompt, so sending
it at all might matter:
  none        no `thinking` parameter (Claude 5 default: adaptive, omitted)
  omitted     thinking={"type": "adaptive", "display": "omitted"}
  summarized  thinking={"type": "adaptive", "display": "summarized"}

Runs are interleaved (none, omitted, summarized, none, ...) so any drift over time
hits all settings equally. ~$0.007 for 10 per setting. All calls go to logs/calls.jsonl.
"""

import os
import random
import statistics
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from call_log import streamed_call

load_dotenv()
client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 10

QUESTION = ("An alert fires every day at 02:00 UTC for about 3 minutes, then clears on its "
            "own. Give the three most likely causes, ranked, one line each.")  # same as step 1

SETTINGS = {
    "none": {},
    "omitted": {"thinking": {"type": "adaptive", "display": "omitted"}},
    "summarized": {"thinking": {"type": "adaptive", "display": "summarized"}},
}
data: dict[str, list[dict]] = {name: [] for name in SETTINGS}

for i in range(N):
    for name, extra in SETTINGS.items():
        _, r = streamed_call(client, f"display-{name}", model=MODEL, max_tokens=2000,
                             messages=[{"role": "user", "content": QUESTION}], **extra)
        data[name].append(r)
    print(f"round {i + 1}/{N}: " + ", ".join(
        f"{n} {data[n][-1]['thinking_tokens']}" for n in SETTINGS))


def stats(values: list[float]) -> str:
    return (f"{statistics.mean(values):7.1f} | {statistics.median(values):6.1f} | "
            f"{statistics.stdev(values) if len(values) > 1 else 0:6.1f} | "
            f"{min(values):5.0f}-{max(values):<5.0f}")


print(f"\n| setting | metric | mean | median | stdev | range |")
print("|---|---|---|---|---|---|")
for name, rows in data.items():
    think = [r["thinking_tokens"] for r in rows]
    answer = [r["output_tokens"] - r["thinking_tokens"] for r in rows]
    ttft = [r["ttft_s"] for r in rows if r["ttft_s"] is not None]
    print(f"| {name} | thinking tokens | {stats(think)} |")
    print(f"| {name} | answer tokens | {stats(answer)} |")
    print(f"| {name} | first answer word (s) | {stats(ttft)} |")
    print(f"| {name} | calls with 0 thinking | {sum(t == 0 for t in think)} of {len(think)} | | | |")

total = sum(r["cost_usd"] for rows in data.values() for r in rows)
print(f"\nTotal cost: ${total:.4f} for {N * len(SETTINGS)} calls")


def permutation_p(a: list[float], b: list[float], iterations: int = 20_000) -> float:
    """How often a random relabelling gives a mean difference at least this big.

    Small p (say < 0.05) = the difference is unlikely to be call-to-call noise.
    No libraries needed: shuffle the pooled values, split, compare.
    """
    observed = abs(statistics.mean(a) - statistics.mean(b))
    pooled, hits = a + b, 0
    for _ in range(iterations):
        random.shuffle(pooled)
        if abs(statistics.mean(pooled[:len(a)]) - statistics.mean(pooled[len(a):])) >= observed:
            hits += 1
    return hits / iterations


think = {n: [r["thinking_tokens"] for r in rows] for n, rows in data.items()}
print("\nThinking tokens, mean difference and permutation-test p-value:")
for a, b in [("omitted", "summarized"), ("none", "omitted"), ("none", "summarized")]:
    diff = statistics.mean(think[b]) - statistics.mean(think[a])
    print(f"  {b} vs {a}: {diff:+.1f} tokens "
          f"({diff / statistics.mean(think[a]):+.0%})  p = {permutation_p(think[a], think[b]):.3f}"
          if statistics.mean(think[a]) else f"  {b} vs {a}: {diff:+.1f} tokens")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-11-29, claude-haiku-5-5, 20 runs per setting (60 calls, $0.0135)
#
# | setting    | thinking mean (sd, range) | answer mean | first answer word | total time |
# |------------|---------------------------|-------------|-------------------|------------|
# | none       | 233 (63, 157-337)         | 194         | 1.70 s            | 2.67 s     |
# | omitted    | 254 (53, 161-400)         | 203         | 1.84 s            | 2.87 s     |
# | summarized | 242 (55, 156-341)         | 192         | 2.73 s (2.41-3.01)| 2.81 s     |
# (first-answer-word and total-time means computed afterwards from logs/calls.jsonl)
#
# Observations:
# - NO effect of display on the AMOUNT of thinking: differences within +-9%,
#   permutation p = 0.27-0.63. The earlier "summarized thinks 2x" (243 vs 122,
#   394 vs 216) was two single calls landing at different points of the spread.
#   Lesson: one pair of calls proves nothing; it took 60 calls to find that out.
# - Sending an explicit thinking config vs none: no effect either (p = 0.27).
# - BIG effect on WHEN the answer starts: summarized first answer word 2.73 s vs
#   1.84 s omitted (+0.9 s). Even the fastest summarized call (2.41 s) was slower
#   than the omitted mean. Permutation p < 0.0001 (0 of 20,000 shuffles).
#   Total time is about the same, so the answer just starts later and arrives in
#   a burst after the summary has streamed.
# - Identical requests: 156-400 thinking tokens (2.5x spread). No call skipped
#   thinking on this question (0 of 60), unlike step 6 where a system prompt
#   with "under 120 words" got 0 thinking on turn 1.
# - Answer length doesn't depend on display either (~190-200 tokens).
#
# Raw output (verbatim, Run 1):
# ----------------------------------------
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/05b_display_experiment.py 20
# round 1/20: none 178, omitted 298, summarized 239
# round 2/20: none 335, omitted 239, summarized 257
# round 3/20: none 167, omitted 281, summarized 333
# round 4/20: none 250, omitted 223, summarized 193
# round 5/20: none 174, omitted 314, summarized 254
# round 6/20: none 289, omitted 183, summarized 165
# round 7/20: none 236, omitted 189, summarized 271
# round 8/20: none 279, omitted 161, summarized 302
# round 9/20: none 310, omitted 254, summarized 283
# round 10/20: none 300, omitted 203, summarized 341
# round 11/20: none 337, omitted 284, summarized 227
# round 12/20: none 162, omitted 229, summarized 156
# round 13/20: none 254, omitted 276, summarized 233
# round 14/20: none 216, omitted 272, summarized 257
# round 15/20: none 163, omitted 400, summarized 177
# round 16/20: none 176, omitted 272, summarized 201
# round 17/20: none 213, omitted 253, summarized 298
# round 18/20: none 157, omitted 220, summarized 162
# round 19/20: none 174, omitted 244, summarized 225
# round 20/20: none 292, omitted 282, summarized 269
#
# | setting | metric | mean | median | stdev | range |
# |---|---|---|---|---|---|
# | none | thinking tokens |   233.1 |  226.0 |   62.9 |   157-337   |
# | none | answer tokens |   194.1 |  194.5 |   19.9 |   160-237   |
# | none | first answer word (s) |     1.7 |    1.7 |    0.4 |     1-2     |
# | none | calls with 0 thinking | 0 of 20 | | | |
# | omitted | thinking tokens |   253.8 |  253.5 |   53.3 |   161-400   |
# | omitted | answer tokens |   202.6 |  202.5 |   21.2 |   160-236   |
# | omitted | first answer word (s) |     1.8 |    1.7 |    0.3 |     1-3     |
# | omitted | calls with 0 thinking | 0 of 20 | | | |
# | summarized | thinking tokens |   242.2 |  246.5 |   54.9 |   156-341   |
# | summarized | answer tokens |   191.9 |  189.5 |   13.0 |   175-218   |
# | summarized | first answer word (s) |     2.7 |    2.7 |    0.2 |     2-3     |
# | summarized | calls with 0 thinking | 0 of 20 | | | |
#
# Total cost: $0.0135 for 60 calls
#
# Thinking tokens, mean difference and permutation-test p-value:
#   summarized vs omitted: -11.7 tokens (-5%)  p = 0.507
#   omitted vs none: +20.8 tokens (+9%)  p = 0.270
#   summarized vs none: +9.1 tokens (+4%)  p = 0.629
# ----------------------------------------
