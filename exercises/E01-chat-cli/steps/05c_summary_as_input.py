"""Step 5c (side experiment): is the thinking SUMMARY counted as input on the next turn?

Run:  python -m uv run python steps/05c_summary_as_input.py        (5 chats per setting)
      python -m uv run python steps/05c_summary_as_input.py 10     (10 chats per setting)

When you send turn 1's assistant content back, its thinking block carries the visible
`thinking` text (a summary, or empty when omitted) AND the encrypted `signature` (the
full thinking). Which one becomes input on turn 2?

Method: a 2-turn chat, appending turn 1's content unchanged. Then
    residual = turn-2 input - (turn-1 input + turn-1 full output)
The residual is the new user message plus formatting, so it should be about the same
for every setting. If the summary text were ALSO counted, the summarized residual
would be larger by roughly the summary's own token count, which we measure with
count_tokens.

Both settings think for real; omitted returns empty text, summarized returns a summary.
~$0.005 for 5 chats per setting. All calls go to logs/calls.jsonl.
"""

import os
import statistics
import sys

from anthropic import Anthropic
from dotenv import load_dotenv

from call_log import streamed_call

load_dotenv()
client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 5

Q1 = ("An alert fires every day at 02:00 UTC for about 3 minutes, then clears on its "
      "own. Give the three most likely causes, ranked, one line each.")  # same as step 1
Q2 = "Which one would you check first? One line."

SETTINGS = {
    "omitted": {"type": "adaptive", "display": "omitted"},
    "summarized": {"type": "adaptive", "display": "summarized"},
}


def tokens_of(text: str) -> int:
    """Tokens a piece of text adds, measured as the difference vs an empty-ish message."""
    if not text:
        return 0
    count = lambda t: client.messages.count_tokens(  # noqa: E731
        model=MODEL, messages=[{"role": "user", "content": t}]).input_tokens
    return count("x " + text) - count("x")


rows = []
for i in range(N):
    for name, thinking in SETTINGS.items():
        history = [{"role": "user", "content": Q1}]
        final1, r1 = streamed_call(client, f"5c-{name}-t1", model=MODEL, max_tokens=2000,
                                   thinking=thinking, messages=history)
        visible = "".join(b.thinking for b in final1.content if b.type == "thinking")
        history += [{"role": "assistant", "content": final1.content},  # unchanged
                    {"role": "user", "content": Q2}]
        _, r2 = streamed_call(client, f"5c-{name}-t2", model=MODEL, max_tokens=2000,
                              thinking=thinking, messages=history)
        row = {
            "setting": name,
            "in1": r1["input_tokens"], "out1": r1["output_tokens"], "think1": r1["thinking_tokens"],
            "visible_thinking": tokens_of(visible), "in2": r2["input_tokens"],
        }
        row["residual"] = row["in2"] - (row["in1"] + row["out1"])
        rows.append(row)
        print(f"chat {i + 1}/{N} {name:10}: turn-1 in {row['in1']}, out {row['out1']} "
              f"(thinking {row['think1']}, visible thinking text {row['visible_thinking']} tok) "
              f"-> turn-2 in {row['in2']}, residual {row['residual']}")

print("\n| setting | turn-1 thinking (billed) | visible thinking text | residual: mean (range) |")
print("|---|---|---|---|")
means = {}
for name in SETTINGS:
    rs = [r for r in rows if r["setting"] == name]
    res = [r["residual"] for r in rs]
    means[name] = statistics.mean(res)
    print(f"| {name} | {statistics.mean(r['think1'] for r in rs):.0f} | "
          f"{statistics.mean(r['visible_thinking'] for r in rs):.0f} | "
          f"{means[name]:.1f} ({min(res)} to {max(res)}) |")

summary_tokens = statistics.mean(r["visible_thinking"] for r in rows if r["setting"] == "summarized")
extra = means["summarized"] - means["omitted"]
print(f"\nSummarized residual minus omitted residual: {extra:+.1f} tokens")
print(f"Average summary size: {summary_tokens:.0f} tokens")
print("-> If the difference is near 0, the summary is NOT added as input: the API uses the")
print("   full thinking from the signature. If it's near the summary size, the summary IS added.")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-11-29, claude-haiku-5-5, 5 two-turn chats per setting (20 calls)
#
# | setting    | turn-1 thinking (billed) | visible thinking text | residual         |
# |------------|--------------------------|-----------------------|------------------|
# | omitted    | 228 (mean)               | 0                     | 15 in all 5 chats|
# | summarized | 267 (mean)               | 201 (mean)            | 15 in all 5 chats|
#
# Observations:
# - The summary is NOT counted as input. In all 10 chats:
#     turn-2 input = turn-1 input + turn-1 FULL output (all billed thinking) + 15
#   The 15 is the new user message plus formatting, identical for both settings.
#   If the summary were added, summarized residuals would be ~201 tokens higher.
# - So on later turns you pay for the full thinking (from the signature), never the
#   summary. The summary is display-only; it travels back in the request (the block
#   must be returned unchanged) but adds no tokens.
# - A summary can be LONGER than the thinking it summarises: chat 4 had 159 billed
#   thinking tokens and a 166-token summary.
# - Thinking amounts varied again (159-380), consistent with step 5b.
#
# Raw output (verbatim, Run 1):
# ----------------------------------------
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/05c_summary_as_input.py
# chat 1/5 omitted   : turn-1 in 58, out 358 (thinking 169, visible thinking text 0 tok) -> turn-2 in 431, residual 15
# chat 1/5 summarized: turn-1 in 58, out 610 (thinking 380, visible thinking text 239 tok) -> turn-2 in 683, residual 15
# chat 2/5 omitted   : turn-1 in 58, out 346 (thinking 160, visible thinking text 0 tok) -> turn-2 in 419, residual 15
# chat 2/5 summarized: turn-1 in 58, out 435 (thinking 246, visible thinking text 178 tok) -> turn-2 in 508, residual 15
# chat 3/5 omitted   : turn-1 in 58, out 391 (thinking 186, visible thinking text 0 tok) -> turn-2 in 464, residual 15
# chat 3/5 summarized: turn-1 in 58, out 441 (thinking 246, visible thinking text 190 tok) -> turn-2 in 514, residual 15
# chat 4/5 omitted   : turn-1 in 58, out 665 (thinking 345, visible thinking text 0 tok) -> turn-2 in 738, residual 15
# chat 4/5 summarized: turn-1 in 58, out 352 (thinking 159, visible thinking text 166 tok) -> turn-2 in 425, residual 15
# chat 5/5 omitted   : turn-1 in 58, out 504 (thinking 279, visible thinking text 0 tok) -> turn-2 in 577, residual 15
# chat 5/5 summarized: turn-1 in 58, out 508 (thinking 304, visible thinking text 230 tok) -> turn-2 in 581, residual 15
#
# | setting | turn-1 thinking (billed) | visible thinking text | residual: mean (range) |
# |---|---|---|---|
# | omitted | 228 | 0 | 15.0 (15 to 15) |
# | summarized | 267 | 201 | 15.0 (15 to 15) |
#
# Summarized residual minus omitted residual: +0.0 tokens
# Average summary size: 201 tokens
# -> If the difference is near 0, the summary is NOT added as input: the API uses the
#    full thinking from the signature. If it's near the summary size, the summary IS added.
# ----------------------------------------
