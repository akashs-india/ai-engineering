"""Step 6: champion vs challenger. Is config v2 better than v1, by the numbers?

Run:  python -m uv run python steps/06_compare.py
      python -m uv run python steps/06_compare.py --reuse   (re-score the newest saved
                                                             runs from today, no API calls)
(dev: 5 cases x 2 configs, then holdout: 3 cases x 2 configs only if dev passes.
 About $0.01 and 1 minute per case per config on Haiku 5.5: ~$0.16, ~15 min.)

The workflow-improvement loop from the design doc, in its smallest form:
  champion   = the config in use (v1)
  challenger = a candidate change (v2: a separate `coaching` field per slide)
  gate       = rules, written BEFORE any result is seen, that decide promotion
  a person   = approves or not, after reading every failure

Why the gate is written first: once you have seen the numbers, any threshold you
pick can be bent to fit them ("cost +25%? well, 30% is fine really"). Rules fixed
in advance make the decision honest. The improver (a person or, later, a model)
may never edit the golden set, the rubric or the gate.

Why both configs run again, the same day: the model is not deterministic, so a
config's score on another day is a different sample. Old results are not reused.

Why holdout only after dev passes: you looked at the dev cases while designing
v2 (its prompt mentions a mistake seen on dev case g03). The holdout cases were
never looked at, so a v2 that only fits dev shows up as a gap there.

PREDICT FIRST (owner's predictions, 2026-12-11, before any run):
  1. v1 re-run: chance decides; hard pass may reach 100% if "pricing" doesn't recur.
  2. v2 assertions: higher than v1 (less advice left in speaker notes).
  3. g03 under v2: fails again only if the same bullet is generated.
  4. advice still in speaker_notes: possible, but less often than in v1.
  5. cost: higher (a new field); how much is unknown.
  6. gate: PROMOTE.
"""

import argparse
import json
from datetime import datetime

from data_io import OUT
from evaluate import print_table, run_eval
from pipeline import CONFIGS

# ---------------------------------------------------------------- the gate
# Written and approved by the owner on 2026-12-11, BEFORE the v1 re-run or any v2 run.
# Each rule: (metric, kind, limit). "min_delta": challenger - champion >= limit.
# "max_ratio": challenger / champion <= limit. A tie passes ("not lower").
CHAMPION, CHALLENGER = "v1", "v2"
DEV_GATE = [
    ("hard_pass_rate", "min_delta", 0.0),    # no more decks with a hard-rule problem
    ("assertion_rate", "min_delta", 0.0),    # no more golden-case checks failed
    ("fact_rate",      "min_delta", 0.0),    # no fewer must-use facts used
    ("quality_mean",   "min_delta", -0.3),   # reviewer scores are noisy: small dip allowed
    ("cost_per_deck",  "max_ratio", 1.20),   # one revision on one case moves this ~15%
]
HOLDOUT_GATE = [
    ("hard_pass_rate", "min_delta", 0.0),
    ("assertion_rate", "min_delta", 0.0),
]
# n is tiny (5 dev, 3 holdout): one case moves a rate by 20 or 33 points. A tie or a
# one-case gain is a hint, not proof. The gate stops clear regressions; it can't
# prove a small improvement.


def check_gate(rules, champ: dict, chall: dict) -> list[dict]:
    out = []
    for metric, kind, limit in rules:
        a, b = champ[metric], chall[metric]
        if kind == "min_delta":
            value, ok = b - a, b - a >= limit - 1e-9
            shown = f"{b - a:+.3f} (limit {limit:+.2f})"
        else:
            value = b / a if a else float("inf")
            ok = value <= limit + 1e-9
            shown = f"x{value:.2f} (limit x{limit:.2f})"
        out.append({"metric": metric, "champion": a, "challenger": b, "value": value,
                    "ok": ok, "shown": shown})
    return out


def print_gate(name: str, results: list[dict]):
    print(f"\nGATE ({name})")
    print("| metric | v1 | v2 | change | pass |")
    print("|---|---|---|---|---|")
    for r in results:
        print(f"| {r['metric']} | {r['champion']:.3f} | {r['challenger']:.3f} | {r['shown']} | "
              f"{'yes' if r['ok'] else 'NO'} |")


def print_deltas(champ: dict, chall: dict):
    """Per case, side by side: where exactly did the configs differ?"""
    print("\n| case | hard pass v1 → v2 | assertions v1 → v2 | facts v1 → v2 | quality v1 → v2 "
          "| rounds v1 → v2 | cost v1 → v2 |")
    print("|---|---|---|---|---|---|---|")
    by_id = {s["id"]: s for s in chall["scores"]}
    for a in champ["scores"]:
        b = by_id[a["id"]]
        hp = lambda s: "yes" if s["hard_pass"] else "NO " + ",".join(s["hard_open"])
        print(f"| {a['id']} | {hp(a)} → {hp(b)} | {a['assertions_ok']}/{a['assertions_n']} → "
              f"{b['assertions_ok']}/{b['assertions_n']} | {a['facts_ok']}/{a['facts_n']} → "
              f"{b['facts_ok']}/{b['facts_n']} | {a['quality']:.1f} → {b['quality']:.1f} | "
              f"{a['rounds']} → {b['rounds']} | ${a['cost_usd']:.4f} → ${b['cost_usd']:.4f} |")


def newest_saved(split: str, version: str) -> dict:
    today = datetime.now().strftime("%Y%m%d")
    files = sorted((OUT / "eval").glob(f"{today}-*-{split}-{version}.json"))
    if not files:
        raise SystemExit(f"--reuse: no saved {split} run for {version} from today")
    data = json.loads(files[-1].read_text(encoding="utf-8"))
    print(f"reusing {files[-1].name}")
    return {"summary": data["summary"], "scores": [r["score"] for r in data["runs"]]}


def evaluate(split: str, version: str, reuse: bool) -> dict:
    if reuse:
        return newest_saved(split, version)
    print(f"\n========== {version} on {split} ==========")
    return run_eval(CONFIGS[version], split)


parser = argparse.ArgumentParser()
parser.add_argument("--reuse", action="store_true", help="re-score today's saved runs")
args = parser.parse_args()

verdict = "PROMOTE"
failed = []
dev = {v: evaluate("dev", v, args.reuse) for v in (CHAMPION, CHALLENGER)}
for v in dev:
    print(f"\n{v} on dev:"); print_table(dev[v]["scores"])
print_deltas(dev[CHAMPION], dev[CHALLENGER])
gate = check_gate(DEV_GATE, dev[CHAMPION]["summary"], dev[CHALLENGER]["summary"])
print_gate("dev, n=5", gate)
failed += [f"dev {r['metric']}" for r in gate if not r["ok"]]

if failed:
    print("\nDev gate failed: holdout not run (it stays unseen for a better candidate).")
else:
    hold = {v: evaluate("holdout", v, args.reuse) for v in (CHAMPION, CHALLENGER)}
    for v in hold:
        print(f"\n{v} on holdout:"); print_table(hold[v]["scores"])
    print_deltas(hold[CHAMPION], hold[CHALLENGER])
    gate = check_gate(HOLDOUT_GATE, hold[CHAMPION]["summary"], hold[CHALLENGER]["summary"])
    print_gate("holdout, n=3", gate)
    failed += [f"holdout {r['metric']}" for r in gate if not r["ok"]]

if failed:
    verdict = "REJECT"
print(f"\nVERDICT: {verdict} {CHALLENGER}" + (f"  (failed: {', '.join(failed)})" if failed else ""))
print("A person approves or overrides this, after reading every failure above.")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-11, champion v1 vs challenger v2 (coaching field), claude-haiku-5-5 for
# every stage, anthropic SDK 2.17.0 (step 4 ran on 2.14.0: one more reason not to reuse
# old results), dev split (5 cases). Holdout NOT run: the dev gate failed.
#
# | metric           | v1     | v2     | change | gate      |
# |------------------|--------|--------|--------|-----------|
# | hard pass        | 100%   | 80%    | -20    | FAIL      |
# | assertions       | 32/34  | 33/34  | +1     | pass      |
# | facts used       | 15/15  | 14/15  | -1     | FAIL      |
# | quality (1-5)    | 4.33   | 4.53   | +0.20  | pass      |
# | cost per deck    | $0.0083| $0.0099| x1.19  | pass (limit x1.20) |
# | rounds per deck  | 1.6    | 1.8    |        | (not gated) |
# Gate verdict: REJECT v2. Owner decision (2026-12-12): REJECT stands; no v3 or re-run.
# Reason: one run per config lets a single random event decide the verdict. The next
# step worth paying for would be 10-20 repeats per case (~$2), not another variant.
#
# Predictions (owner, before the run) vs result:
# | # | prediction                                   | result |
# |---|----------------------------------------------|--------|
# | 1 | v1 re-run moves by chance; maybe 100% hard   | right: 100% hard pass (was 80%); assertions 94% both times, but DIFFERENT cases failed |
# | 2 | v2 assertions higher                         | right: 33/34 vs 32/34 (one case = 3 points) |
# | 3 | g03 fails only if the same bullet recurs      | right: g03 passed in both configs this time |
# | 4 | advice still in speaker notes, but less      | better than predicted: read by hand, 0 of 32 v2 slides (a keyword search flagged 8; all 8 were spoken lines like "Hours you don't use convert to...") |
# | 5 | cost higher, size unknown                    | right: +19%. Claude predicted +1-3% from the field: wrong, see below |
# | 6 | PROMOTE                                      | wrong: REJECT |
#
# Observations (every failure read before it counts, as step 4 taught):
# - v1's two assertion failures: g01 "SOC 2" in a coaching note ("Do not suggest the
#   firm needs SOC 2") = the known false alarm v2 removes; g02 "TLPT" in a BULLET
#   ("We cannot confirm TLPT delivery today") = a real slip, on screen. v2 avoided both.
# - v2's only hard failure, g04, began in EXTRACT, which is identical in both configs.
#   The notes say "both asked for SOC 2"; extract put SOC 2 in frameworks_that_apply in
#   v1 run 1, v1 run 2, and NOT in v2's run (1 of 3). With it missing, the H6 code check
#   flagged every "SOC 2" on screen, the generator reworded it to "formal attestation",
#   and the reviewer then failed H2 because the 10-14 week figure lost its "SOC 2 Type I"
#   qualifier. A chain of 3 rounds from one random miss upstream.
#   Root cause is a vague field: "frameworks the notes say apply to THEM". Is a framework
#   their customers demand one that "applies"? The model answers both ways.
# - v2's fact miss is REAL and is a v2 effect: "8 months to the next purchasing cycle"
#   appears only in g04's coaching ("Eight months is the window to test against"). With
#   a private field available, a fact the prospect should hear moved into it. A new
#   failure mode that v1 couldn't have.
# - v2 g04 also recommended MDR (a must-not: the trap is a small team with no 24/7 need
#   stated); v1 didn't, in 2 runs. One case; can't tell chance from cause.
# - The comparison is confounded: extract is random and runs separately per config, so
#   the two configs did not see the same profile. The fairer design: extract once per
#   case and give BOTH configs the same profile (only generate + review differ).
# - Cost: first drafts produced +17% output tokens (v1 4,990 vs v2 5,820, of which
#   thinking 3,747 vs 4,043). Words per slide: v1 notes 27; v2 notes 38 + coaching 33.
#   The model did not split the old notes, it wrote a full spoken script AND coaching.
#   Extra rounds (g03 2 vs 1, g04 3 vs 2) added the rest.
# - n=5: every metric that failed did so by one case. The gate stopped it, as written.
#
# Raw output (run 1):
#
# ========== v1 on dev ==========
# Eval: config v1, model claude-haiku-5-5, split dev, 5 cases
#
# --- g01 (p01_holloway_pratt.md) ---
#   round 0: 4 problem(s): H2; H8; H9; Q6
#   round 1: 0 problem(s)
#   assertion failed: does not mention 'SOC 2'
# --- g02 (p02_velmora_bank.md) ---
#   round 0: 0 problem(s)
#   assertion failed: does not mention 'TLPT'
# --- g03 (p03_kestrel_logistics.md) ---
#   round 0: 0 problem(s)
# --- g04 (p04_ardent_learning.md) ---
#   round 0: 1 problem(s): H6
#   round 1: 0 problem(s)
# --- g05 (p05_fennick_retail.md) ---
#   round 0: 3 problem(s): H2; H8; H9
#   round 1: 0 problem(s)
#
# | case | split | hard pass | assertions | facts used | quality | rounds | products | cost | time |
# |---|---|---|---|---|---|---|---|---|---|
# | g01 | dev | yes | 6/7 | 3/3 | 4.3 | 2 | mail, ir | $0.0120 | 85s |
# | g02 | dev | yes | 5/6 | 3/3 | 4.2 | 1 | compliance, cloud, ir | $0.0064 | 48s |
# | g03 | dev | yes | 7/7 | 3/3 | 4.5 | 1 | mdr, ir, exposure | $0.0065 | 48s |
# | g04 | dev | yes | 7/7 | 3/3 | 4.7 | 2 | cloud, compliance | $0.0081 | 60s |
# | g05 | dev | yes | 7/7 | 3/3 | 4.0 | 2 | awareness, mail, compliance | $0.0084 | 61s |
#
# SUMMARY (v1, dev, n=5)
#   hard-rule pass rate : 100%
#   assertions met      : 94%
#   facts used          : 100%
#   quality (1-5)       : 4.33
#   review rounds/deck  : 1.6
#   cost per deck       : $0.0083
#   model time per deck : 61s
#
# Saved: out\eval\20261211-1843-dev-v1.json   (303s wall)
#
# ========== v2 on dev ==========
# Eval: config v2, model claude-haiku-5-5, split dev, 5 cases
#
# --- g01 (p01_holloway_pratt.md) ---
#   round 0: 1 problem(s): H9
#   round 1: 0 problem(s)
# --- g02 (p02_velmora_bank.md) ---
#   round 0: 0 problem(s)
# --- g03 (p03_kestrel_logistics.md) ---
#   round 0: 1 problem(s): H9
#   round 1: 0 problem(s)
# --- g04 (p04_ardent_learning.md) ---
#   round 0: 3 problem(s): H6; H6; H6
#   round 1: 1 problem(s): H2
#   round 2: 2 problem(s): H6; H6
#   assertion failed: does not recommend mdr
#   fact not used: 8 months to the next purchasing cycle
#   open in final deck: H2 (slide 3): The source figure is for a SOC 2 Type I readiness project, but slide 3 presents 10 to 14 weeks as a generic 'typical readiness project' for the prospect's attestation. Slide 4's 'formal attestation completed in 12 weeks' similarly drops the Type I qualifier from cs-payments.
# --- g05 (p05_fennick_retail.md) ---
#   round 0: 0 problem(s)
#
# | case | split | hard pass | assertions | facts used | quality | rounds | products | cost | time |
# |---|---|---|---|---|---|---|---|---|---|
# | g01 | dev | yes | 7/7 | 3/3 | 4.7 | 2 | mail, ir | $0.0110 | 68s |
# | g02 | dev | yes | 6/6 | 3/3 | 4.3 | 1 | cloud, compliance, ir | $0.0062 | 48s |
# | g03 | dev | yes | 7/7 | 3/3 | 4.5 | 2 | mdr, ir, exposure | $0.0107 | 71s |
# | g04 | dev | NO H2 | 6/7 | 2/3 | 4.7 | 3 | compliance, cloud, mdr | $0.0148 | 102s |
# | g05 | dev | yes | 7/7 | 3/3 | 4.5 | 1 | awareness, mail, compliance | $0.0066 | 49s |
#
# SUMMARY (v2, dev, n=5)
#   hard-rule pass rate : 80%
#   assertions met      : 97%
#   facts used          : 93%
#   quality (1-5)       : 4.53
#   review rounds/deck  : 1.8
#   cost per deck       : $0.0099
#   model time per deck : 68s
#
# Saved: out\eval\20261211-1849-dev-v2.json   (338s wall)
#
# v1 on dev:
# | case | split | hard pass | assertions | facts used | quality | rounds | products | cost | time |
# |---|---|---|---|---|---|---|---|---|---|
# | g01 | dev | yes | 6/7 | 3/3 | 4.3 | 2 | mail, ir | $0.0120 | 85s |
# | g02 | dev | yes | 5/6 | 3/3 | 4.2 | 1 | compliance, cloud, ir | $0.0064 | 48s |
# | g03 | dev | yes | 7/7 | 3/3 | 4.5 | 1 | mdr, ir, exposure | $0.0065 | 48s |
# | g04 | dev | yes | 7/7 | 3/3 | 4.7 | 2 | cloud, compliance | $0.0081 | 60s |
# | g05 | dev | yes | 7/7 | 3/3 | 4.0 | 2 | awareness, mail, compliance | $0.0084 | 61s |
#
# v2 on dev:
# | case | split | hard pass | assertions | facts used | quality | rounds | products | cost | time |
# |---|---|---|---|---|---|---|---|---|---|
# | g01 | dev | yes | 7/7 | 3/3 | 4.7 | 2 | mail, ir | $0.0110 | 68s |
# | g02 | dev | yes | 6/6 | 3/3 | 4.3 | 1 | cloud, compliance, ir | $0.0062 | 48s |
# | g03 | dev | yes | 7/7 | 3/3 | 4.5 | 2 | mdr, ir, exposure | $0.0107 | 71s |
# | g04 | dev | NO H2 | 6/7 | 2/3 | 4.7 | 3 | compliance, cloud, mdr | $0.0148 | 102s |
# | g05 | dev | yes | 7/7 | 3/3 | 4.5 | 1 | awareness, mail, compliance | $0.0066 | 49s |
#
# | case | hard pass v1 → v2 | assertions v1 → v2 | facts v1 → v2 | quality v1 → v2 | rounds v1 → v2 | cost v1 → v2 |
# |---|---|---|---|---|---|---|
# | g01 | yes → yes | 6/7 → 7/7 | 3/3 → 3/3 | 4.3 → 4.7 | 2 → 2 | $0.0120 → $0.0110 |
# | g02 | yes → yes | 5/6 → 6/6 | 3/3 → 3/3 | 4.2 → 4.3 | 1 → 1 | $0.0064 → $0.0062 |
# | g03 | yes → yes | 7/7 → 7/7 | 3/3 → 3/3 | 4.5 → 4.5 | 1 → 2 | $0.0065 → $0.0107 |
# | g04 | yes → NO H2 | 7/7 → 6/7 | 3/3 → 2/3 | 4.7 → 4.7 | 2 → 3 | $0.0081 → $0.0148 |
# | g05 | yes → yes | 7/7 → 7/7 | 3/3 → 3/3 | 4.0 → 4.5 | 2 → 1 | $0.0084 → $0.0066 |
#
# GATE (dev, n=5)
# | metric | v1 | v2 | change | pass |
# |---|---|---|---|---|
# | hard_pass_rate | 1.000 | 0.800 | -0.200 (limit +0.00) | NO |
# | assertion_rate | 0.941 | 0.971 | +0.029 (limit +0.00) | yes |
# | fact_rate | 1.000 | 0.933 | -0.067 (limit +0.00) | NO |
# | quality_mean | 4.333 | 4.533 | +0.200 (limit -0.30) | yes |
# | cost_per_deck | 0.008 | 0.010 | x1.19 (limit x1.20) | yes |
#
# Dev gate failed: holdout not run (it stays unseen for a better candidate).
#
# VERDICT: REJECT v2  (failed: dev hard_pass_rate, dev fact_rate)
# A person approves or overrides this, after reading every failure above.
