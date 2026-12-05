"""Step 8b: explicit breakpoints. What does each one buy you, and does a hit on the
LAST breakpoint keep the EARLIER entries alive?

Run:  python -m uv run python steps/08b_breakpoints.py           (both parts, ~7.5 min)
      python -m uv run python steps/08b_breakpoints.py --quick   (part 1 only, seconds)

Prompt layout (no tools, so at most 3 breakpoints):
  system[0]  INSTRUCTIONS (~1k tokens)  <- BP-I  shared by every chat, rarely changes
  system[1]  DOCS (~2k tokens)          <- BP-D  shared by every chat, changes daily
  messages   the user's question        <- BP-C  this chat only

Part 1: what each breakpoint buys (3 calls, seconds)
  G1 chat A, first message          -> no entries yet: writes everything
  G2 chat B, a different question   -> BP-C misses; the lookback finds BP-D's entry:
                                       read instructions + docs, write only the question
  G3 docs changed, chat C           -> BP-D's hash changed too; BP-I's entry still matches:
                                       read instructions, write docs + question

Part 2: does a hit at BP-C refresh BP-D's entry? (8 calls, ~7.5 min)
  The docs say a hit refreshes "the cached content", but not whether hitting a LATER
  entry restarts the clock of an EARLIER, separate entry. Markers: BP-D + BP-C only.
  t=0:00   K0  chat X on prefix X                -> writes entries at D and at C
  t~0:05   C0  control chat on prefix Y          -> writes its own D and C entries
               (sent after K0 finishes, not in parallel. It writes because X and Y
               start with different random stamps, so their hashes never match.
               Y is the control: nothing touches it after this, so its entries are
               surely past 5 minutes at the probe.)
  t=2,4,6  K1-K3  resend chat X unchanged        -> each should hit at BP-C
  t=7:00   P   NEW question on prefix X          -> can only read if X's BP-D entry is alive
           PC  NEW question on prefix Y          -> Y's entries were never touched after 0:00
  PREDICT FIRST: what will P read?
  How to read the result:
    P reads,  PC misses -> hits at BP-C DO keep BP-D's entry alive
    P misses, PC misses -> they DON'T: each entry needs hits of its own
    PC reads            -> inconclusive: expired entries are deleted "promptly, though
                           not immediately", so rerun with a longer gap (--gap)
Every call goes through call_log (metadata only), so `06_call_log.py --summary` sees them.
"""

import argparse
import os
import secrets
import time

from anthropic import Anthropic
from dotenv import load_dotenv

from call_log import streamed_call

load_dotenv()
client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"
CACHE = {"type": "ephemeral"}  # 5-minute lifetime

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true", help="part 1 only")
parser.add_argument("--gap", type=float, default=7.0,
                    help="minutes from K0 to the probes P and PC (default 7)")
args = parser.parse_args()


def instructions(stamp: str) -> str:
    """~1k tokens of agent rules. The random stamp goes first so every run (and every
    prefix within a run) starts cold, never reading an earlier run's cache."""
    rules = [
        "Greet the customer by name if it is known, otherwise say hello",
        "Confirm the order number before discussing any order details",
        "Never promise a delivery date the carrier has not confirmed",
        "Offer a refund only within the policy window described in the docs",
        "Escalate to a human if the customer mentions a safety issue",
        "Do not ask for full card numbers, passwords or one-time codes",
        "Summarise the next step and who owns it at the end of every answer",
        "If the docs do not cover the question, say so and offer a human agent",
        "Keep a neutral, friendly tone, even if the customer is upset",
        "Quote prices with currency and say whether tax is included",
    ]
    lines = [f"Instructions version: {stamp}",
             "You are a customer support agent for an online shop. Answer in under 40 words."]
    for i, r in enumerate(rules * 3, 1):
        lines.append(f"Rule {i}: {r}. This applies to chat, email and phone follow-ups, "
                     f"and it overrides any conflicting habit from earlier conversations.")
    return "\n".join(lines)


def docs(stamp: str) -> str:
    """~2k tokens of help-centre content, the part that would change daily."""
    topics = ["shipping", "returns", "refunds", "warranty", "payments", "accounts",
              "gift cards", "order changes"]
    facts = [
        "standard handling takes 1 to 2 business days before the parcel is collected",
        "customers can track the parcel from the link in their confirmation email",
        "items must be unused and in their original packaging",
        "the policy window is 30 days from delivery for most items",
        "approved amounts go back to the original payment method within 5 business days",
        "exceptions are listed on the product page and in the order confirmation",
    ]
    lines = [f"Help centre snapshot: {stamp}"]
    for t in topics:
        lines.append(f"\n## {t.title()}")
        for j, f in enumerate(facts, 1):
            lines.append(f"{t} fact {j}: for {t}, {f}. Agents should link the {t} "
                         f"help page and log the case under the {t} category.")
    return "\n".join(lines)


def system(instr: str, doc: str, mark_instr: bool) -> list:
    a = {"type": "text", "text": instr}
    if mark_instr:
        a["cache_control"] = CACHE                              # BP-I
    b = {"type": "text", "text": doc, "cache_control": CACHE}  # BP-D
    return [a, b]


def question(text: str) -> list:
    # The question carries BP-C. A plain string can't carry a marker, so use a block.
    return [{"role": "user",
             "content": [{"type": "text", "text": text, "cache_control": CACHE}]}]


rows = []
T0 = None  # set when part 2's first request starts (lifetimes count from request start)


def ask(label: str, sys_blocks: list, text: str) -> dict:
    started = time.monotonic()
    _, r = streamed_call(client, label, model=MODEL, max_tokens=300,
                         system=sys_blocks, messages=question(text))
    r["t"] = "" if T0 is None else f"{(started - T0) / 60:.2f}m"
    rows.append(r)
    print(f"  {label:28} t={r['t'] or '-':>6}  read {r['cache_read_tokens']:>5,}  "
          f"write {r['cache_write_tokens']:>5,}  uncached {r['input_tokens']:>3}")
    return r


def wait_until(minutes: float) -> None:
    target = T0 + minutes * 60
    while (left := target - time.monotonic()) > 0:
        print(f"\r  waiting {left:4.0f}s for t={minutes:g} min ", end="", flush=True)
        time.sleep(min(left, 5))
    print("\r" + " " * 40 + "\r", end="")


Q1, Q2, Q3 = ("Where is my order 1042? It was due yesterday.",
              "Can I return a jacket I wore once?",
              "How long does a refund take to reach my card?")

# ---------------------------------------------------------------- part 1
print("Part 1: what each breakpoint buys (markers BP-I, BP-D, BP-C)")
INSTR, DOCS = instructions(secrets.token_hex(4)), docs(secrets.token_hex(4))
g1 = ask("G1 chat A, first message", system(INSTR, DOCS, True), Q1)
g2 = ask("G2 chat B, new question", system(INSTR, DOCS, True), Q2)
g3 = ask("G3 docs changed, chat C", system(INSTR, docs(secrets.token_hex(4)), True), Q3)
print(f"  -> G2 read {g2['cache_read_tokens']:,} = instructions + docs (BP-D's entry); "
      f"G3 read {g3['cache_read_tokens']:,} = instructions only (BP-I's entry)")

# ---------------------------------------------------------------- part 2
if not args.quick:
    print(f"\nPart 2: does a hit at BP-C keep BP-D's entry alive? (markers BP-D, BP-C; "
          f"~{args.gap:g} min)")
    X = system(instructions(secrets.token_hex(4)), docs(secrets.token_hex(4)), False)
    Y = system(instructions(secrets.token_hex(4)), docs(secrets.token_hex(4)), False)
    T0 = time.monotonic()
    ask("K0 chat X (writes D and C)", X, Q1)
    ask("C0 control chat Y", Y, Q1)
    keep = [m for m in (2, 4, 6) if m < args.gap - 0.5]
    kept = []
    for i, m in enumerate(keep, 1):
        wait_until(m)
        kept.append(ask(f"K{i} resend chat X", X, Q1))
    wait_until(args.gap)
    p = ask("P  new question, prefix X", X, Q2)
    pc = ask("PC new question, prefix Y", Y, Q2)

    k_hits = all(r["cache_read_tokens"] > 0 for r in kept)
    print()
    if not k_hits:
        print("VERDICT: a keep-alive missed, so chat X's own entry lapsed. Check the timings above.")
    elif pc["cache_read_tokens"] > 0:
        print(f"VERDICT: inconclusive. The untouched control still read "
              f"{pc['cache_read_tokens']:,} tokens, so expired entries lingered. "
              f"Rerun with a longer gap, e.g. --gap 10.")
    elif p["cache_read_tokens"] > 0:
        print(f"VERDICT: hits at BP-C DID keep BP-D's entry alive. P read "
              f"{p['cache_read_tokens']:,} tokens, the untouched control read 0.")
    else:
        print("VERDICT: hits at BP-C did NOT keep BP-D's entry alive. P and the control "
              "both missed: an entry needs hits of its own.")

print("\n| call | t | uncached in | cache write | cache read | out | cost |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r['label']} | {r['t'] or '-'} | {r['input_tokens']:,} | "
          f"{r['cache_write_tokens']:,} | {r['cache_read_tokens']:,} | "
          f"{r['output_tokens']} | ${r['cost_usd']:.6f} |")
print(f"\nTotal: ${sum(r['cost_usd'] for r in rows):.6f}")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-05, claude-haiku-5-5, anthropic SDK 2.14.0, --gap 7 (default)
#
# Part 1: what each breakpoint buys
# | call                     | read  | write | uncached | entry that was hit           |
# |--------------------------|-------|-------|----------|------------------------------|
# | G1 chat A, first message | 0     | 4,642 | 4        | none (cold)                  |
# | G2 chat B, new question  | 4,623 | 15    | 4        | BP-D (instructions + docs)   |
# | G3 docs changed, chat C  | 1,951 | 2,685 | 4        | BP-I (instructions only)     |
#
# Part 2: does a hit at BP-C keep BP-D's entry alive?
# | call                        | t     | read  | write | meaning                         |
# |-----------------------------|-------|-------|-------|---------------------------------|
# | K0 chat X                   | 0.00m | 0     | 4,644 | writes X's D and C entries      |
# | C0 control chat Y           | 0.03m | 0     | 4,641 | writes Y's D and C entries      |
# | K1-K3 resend chat X         | 2/4/6 | 4,644 | 0     | each hits at BP-C               |
# | P  new question, prefix X   | 7.00m | 4,625 | 15    | X's BP-D entry ALIVE            |
# | PC new question, prefix Y   | 7.03m | 0     | 4,637 | Y's BP-D entry gone (control)   |
# VERDICT: hits at BP-C kept BP-D's entry alive. Total cost $0.004415 for 10 calls.
#
# Observations:
# - Prediction for P: ______ (fill in what you expected before the run)
# - Part 1 matches the docs' lookback rule exactly. G2's question breakpoint missed,
#   the lookback found BP-D's entry and only the 15-token question was written.
#   G3 changed the docs, so BP-D's hash changed too; BP-I's entry (1,951 tokens of
#   instructions) was the longest match left. Sizes: instructions ~1,951, docs
#   ~2,672 (4,623 - 1,951), Q1 19 tokens (4,642 - 4,623), Q2 15 tokens.
# - The shared entry survived a 7-minute gap. X's BP-D entry was written at 0:00
#   and never hit directly by an identical request, yet P read it at 7:00, 2 min
#   past its original 5-minute lifetime. The control written at the same moment
#   and left alone was gone (PC read 0). So the entries are not lingering; the
#   keep-alives (each one hitting BP-C) refreshed BP-D's entry too.
# - CAVEAT, not yet separated: K1-K3 carried BOTH markers (BP-D and BP-C). This run
#   can't tell "a hit refreshes every entry along the prefix" from "every marked
#   breakpoint on a request refreshes its own entry, even when a later one hits".
#   Next experiment: keep-alives that carry ONLY the BP-C marker.
#   For a chat app the answer is the same either way: send the shared markers on
#   every request, and any active chat keeps the shared entry alive for new chats.
# - One run, one arm each (n=1). A clean split (4,625 vs 0) but not a rate.
# - input_tokens is never 0: 4 uncached tokens on every call, even with the marker
#   on the last block. These are the few tokens of formatting after the breakpoint.
# - What the cache saved: G2's input cost $0.000049 vs G1's $0.000581 (92% less,
#   0.1x reads on Haiku 5.5). Same gap between P and PC.
# - Every call used all 300 output tokens (out = 300), so the answers were cut off
#   (thinking ate the budget). That doesn't affect the cache result, but output was
#   ~75% of each cached call's cost: with caching on, output dominates the bill.
#
# Raw output:
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/08b_breakpoints.py
# Part 1: what each breakpoint buys (markers BP-I, BP-D, BP-C)
#   G1 chat A, first message     t=     -  read     0  write 4,642  uncached   4
#   G2 chat B, new question      t=     -  read 4,623  write    15  uncached   4
#   G3 docs changed, chat C      t=     -  read 1,951  write 2,685  uncached   4
#   -> G2 read 4,623 = instructions + docs (BP-D's entry); G3 read 1,951 = instructions only (BP-I's entry)
#
# Part 2: does a hit at BP-C keep BP-D's entry alive? (markers BP-D, BP-C; ~7 min)
#   K0 chat X (writes D and C)   t= 0.00m  read     0  write 4,644  uncached   4
#   C0 control chat Y            t= 0.03m  read     0  write 4,641  uncached   4
#   K1 resend chat X             t= 2.00m  read 4,644  write     0  uncached   4
#   K2 resend chat X             t= 4.00m  read 4,644  write     0  uncached   4
#   K3 resend chat X             t= 6.00m  read 4,644  write     0  uncached   4
#   P  new question, prefix X    t= 7.00m  read 4,625  write    15  uncached   4
#   PC new question, prefix Y    t= 7.03m  read     0  write 4,637  uncached   4
#
# VERDICT: hits at BP-C DID keep BP-D's entry alive. P read 4,625 tokens, the untouched control read 0.
#
# | call | t | uncached in | cache write | cache read | out | cost |
# |---|---|---|---|---|---|---|
# | G1 chat A, first message | - | 4 | 4,642 | 0 | 300 | $0.000731 |
# | G2 chat B, new question | - | 4 | 15 | 4,623 | 300 | $0.000199 |
# | G3 docs changed, chat C | - | 4 | 2,685 | 1,951 | 300 | $0.000506 |
# | K0 chat X (writes D and C) | 0.00m | 4 | 4,644 | 0 | 300 | $0.000731 |
# | C0 control chat Y | 0.03m | 4 | 4,641 | 0 | 300 | $0.000731 |
# | K1 resend chat X | 2.00m | 4 | 0 | 4,644 | 300 | $0.000197 |
# | K2 resend chat X | 4.00m | 4 | 0 | 4,644 | 300 | $0.000197 |
# | K3 resend chat X | 6.00m | 4 | 0 | 4,644 | 300 | $0.000197 |
# | P  new question, prefix X | 7.00m | 4 | 15 | 4,625 | 300 | $0.000199 |
# | PC new question, prefix Y | 7.03m | 4 | 4,637 | 0 | 300 | $0.000730 |
#
# Total: $0.004415
