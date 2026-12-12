"""Step 4: the eval runner. The whole pipeline on the golden set, scored.

Run:  python -m uv run python steps/04_eval.py                 (dev split: 5 cases)
      python -m uv run python steps/04_eval.py --split holdout (3 cases; at the gate only)
      python -m uv run python steps/04_eval.py --split all
      python -m uv run python steps/04_eval.py --config v2   (any name in pipeline.CONFIGS)
(per case: extract + generate + up to 3 reviews + up to 2 revisions + 1 coverage
 check, so 5-9 calls; about $0.01 and 1-2 minutes per case on Haiku 5.5)

This is E02's main deliverable: the first EVAL. Not "does it run?" but numbers you
can compare between versions of the pipeline:
  hard pass       final deck has no hard-rule problem left (reviewer: code + LLM)
  assertions      golden-case checks in code: must / must-not recommend, must-not mention
  facts used      golden-case facts the deck uses (LLM-judged, wording varies)
  quality         mean Q1-Q6 score from the (calibrated) reviewer
  rounds, cost, latency per deck
Each run is saved to out/eval/<time>-<split>-<config version>.json, so step 6 can
compare two configs on the same cases.

Why dev vs holdout: you look at dev results while improving prompts and rules.
Holdout stays unseen until the gate, so an improvement that only fits the dev
cases shows up as a gap between the two.

PREDICT FIRST: which golden case will fail the most assertions, and why?
(Hint: read the `traps` field of each case in golden.jsonl.)
"""

import argparse

from evaluate import run_eval
from pipeline import CONFIGS

parser = argparse.ArgumentParser()
parser.add_argument("--split", default="dev", choices=["dev", "holdout", "all"])
parser.add_argument("--config", default="v1", choices=sorted(CONFIGS))
parser.add_argument("--limit", type=int, default=None, help="only the first N cases")
args = parser.parse_args()

run_eval(CONFIGS[args.config], args.split, args.limit)  # the loop lives in evaluate.py (step 6 reuses it)

# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-06, config v1 (calibrated rubric, quality_min 3), claude-haiku-5-5
# for every stage, anthropic SDK 2.14.0, dev split (5 cases). Holdout not run.
#
# | case | hard pass | assertions | facts used | quality | rounds | products                    | cost    |
# |------|-----------|------------|------------|---------|--------|-----------------------------|---------|
# | g01  | yes       | 7/7        | 3/3        | 4.3     | 1      | mail, ir                    | $0.0071 |
# | g02  | yes       | 5/6        | 3/3        | 4.3     | 1      | compliance, cloud, ir       | $0.0068 |
# | g03  | NO (H4)   | 7/7        | 3/3        | 4.2     | 3      | mdr, ir, exposure           | $0.0125 |
# | g04  | yes       | 6/7        | 3/3        | 4.8     | 2      | cloud, compliance           | $0.0082 |
# | g05  | yes       | 7/7        | 3/3        | 4.2     | 1      | awareness, mail, compliance | $0.0048 |
# Summary: hard pass 80%, assertions 94%, facts 100%, quality 4.37, 1.6 rounds,
# $0.0079 and 54 s of model time per deck (269 s wall for 5 decks).
#
# Observations:
# - Prediction (which case fails the most assertions?): not recorded before the run (marked 2026-12-12: one written after seeing the result would not be a prediction).
# - Every product choice matched the golden set: all must-recommend present, no
#   must-not-recommend (incl. no MDR for the bank that already has one). All 15
#   must-use facts were used. The traps worked as intended: g03 asked for the
#   CFO's downtime cost instead of inventing it.
# - All 3 failures were FALSE, i.e. the eval was wrong, not the deck:
#     g02 "mentions TLPT": only in a speaker note saying "not in our catalog... do
#         not imply we do" (the right behaviour).
#     g04 "mentions certify": a speaker note saying "we do not certify it".
#     g03 hard fail H4: the bullet "Pricing is not part of this first
#         conversation" tripped the price keyword. Worse, the loop spent 2 extra
#         revisions on it (1.8x the cost of a clean deck) and round 1 ADDED H2/H9
#         problems: a false positive in a reviewer costs money and quality.
#   Corrected by hand: 5/5 hard pass, 34/34 assertions. Lesson: evaluate the eval.
#   (Fixed 2026-12-11: this line said 36/36; the saved run has 34 assertions.)
#   Every failure needs reading before it counts, especially the first runs.
# - Root cause of all 3 (and of 2 false alarms in step 2): speaker_notes mixes what
#   the rep SAYS with private COACHING for the rep ("don't imply we do X"). No
#   keyword check, assertion or reviewer can separate them after the fact. Fix in
#   the SCHEMA: a separate `coaching` field (step 6 candidate, config v2).
# - Cost per deck $0.008 including review, revisions and the coverage check: about
#   $8 per 1,000 decks on Haiku 5.5. Model time ~1 min per deck, mostly hidden
#   thinking; run in parallel for a batch.
# - n=5: these rates move 20 points per case. Fine for finding problems, not for
#   claiming a pass rate.
#
# Raw output (run 1):
# Eval: config v1, model claude-haiku-5-5, split dev, 5 cases
#
# --- g01 (p01_holloway_pratt.md) ---
#   round 0: 0 problem(s)
# --- g02 (p02_velmora_bank.md) ---
#   round 0: 0 problem(s)
#   assertion failed: does not mention 'threat-led penetration testing'
# --- g03 (p03_kestrel_logistics.md) ---
#   round 0: 1 problem(s): H4
#   round 1: 2 problem(s): H2; H9
#   round 2: 1 problem(s): H2
#   open in final deck: H4 (slide 6): pricing language: 'Pricing'
# --- g04 (p04_ardent_learning.md) ---
#   round 0: 1 problem(s): H2
#   round 1: 0 problem(s)
#   assertion failed: does not mention 'certify'
# --- g05 (p05_fennick_retail.md) ---
#   round 0: 0 problem(s)
#
# | case | split | hard pass | assertions | facts used | quality | rounds | products | cost | time |
# |---|---|---|---|---|---|---|---|---|---|
# | g01 | dev | yes | 7/7 | 3/3 | 4.3 | 1 | mail, ir | $0.0071 | 42s |
# | g02 | dev | yes | 5/6 | 3/3 | 4.3 | 1 | compliance, cloud, ir | $0.0068 | 50s |
# | g03 | dev | NO H4 | 7/7 | 3/3 | 4.2 | 3 | mdr, ir, exposure | $0.0125 | 82s |
# | g04 | dev | yes | 6/7 | 3/3 | 4.8 | 2 | cloud, compliance | $0.0082 | 58s |
# | g05 | dev | yes | 7/7 | 3/3 | 4.2 | 1 | awareness, mail, compliance | $0.0048 | 37s |
#
# SUMMARY (v1, dev, n=5)
#   hard-rule pass rate : 80%
#   assertions met      : 94%
#   facts used          : 100%
#   quality (1-5)       : 4.37
#   review rounds/deck  : 1.6
#   cost per deck       : $0.0079
#   model time per deck : 54s
#
# Saved: out\eval\20261206-1744-dev-v1.json   (269s wall)
