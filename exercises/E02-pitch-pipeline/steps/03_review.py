"""Step 3: review and revise. Schema-valid is not the same as correct.

Run:  python -m uv run python steps/03_review.py      (needs step 2's out/decks/)
(about 30-40 calls on Haiku 5.5, roughly $0.05-0.10)

The reviewer has two halves (rules.md, "Graded by" column):
  code (checks.py): H1 slide count, H2 numbers, H3 promises, H4 prices, H6 frameworks,
                    H7 product count. Exact and free, but literal.
  LLM  (pipeline.llm_review): H2 claim wording, H5 competitors, H8 next step,
                    H9 invented prospect facts, and the Q1-Q6 quality scores, each
                    with a short reason written BEFORE the score.
A deck with any problem goes back to the generator WITH the problem list (the
"retry with the error fed back" idea from step 0b, now for content), at most
CONFIG["max_revisions"] times. Then it goes to a person with its open issues.

Part A: CAN THE REVIEWER BE TRUSTED? Before trusting a grader, test it on cases
  where the answer is known. The 3 past pitches have a first draft the sales head
  rejected and a final the sales head approved. A useful reviewer must fail all 3
  drafts and pass all 3 finals. (The reviewer never sees the past pitches in its
  prompt; only the generator does.)
Part B: THE LOOP. Review the 8 decks from step 2; revise the ones with problems.

PREDICT FIRST:
  1. Part A: will the reviewer pass all 3 approved finals? (If it is too strict,
     every deck gets revised forever; if too lenient, it lets drafts through.)
  2. Part B: after up to 2 revisions, how many of 8 decks have zero problems?
"""

import json
import time
from collections import Counter

from data_io import OUT, PAST_PITCHES, prospect_files, read_notes, save_json
from models import Deck, ProspectProfile
from pipeline import CONFIG, best_round, describe, extract, generate, review

start = time.perf_counter()
cost = lambda recs: sum(r["cost_usd"] or 0 for r in recs)  # noqa: E731
spent = []

# ---------------------------------------------------------------- part A
print("=== Part A: reviewer on decks with a known verdict ===")
print("| past pitch | version | code problems | LLM hard fails | lowest quality | verdict | expected |")
print("|---|---|---|---|---|---|---|")
calib = []
for p in PAST_PITCHES:
    # The sales team knew who they were meeting: that belongs in the notes.
    # (Run 1 left it out, and the reviewer called "Director of Nursing" invented.)
    past_notes = f"Meeting with: {p['audience']}\n{p['source_notes']}"
    profile, r = extract(past_notes, p["id"]); spent += r
    for version in ("draft_v1", "final"):
        slides = p[version]
        # Past decks don't list products; count the products their sources cite.
        products = sorted({s.split("-")[0] for sl in slides for s in sl["sources"]
                           if s.split("-")[0] in {"mdr", "cloud", "mail", "identity",
                                                  "exposure", "ir", "compliance", "awareness"}})
        deck = Deck(recommended_products=products, slides=slides, discovery_questions=[])
        problems, verdict, r = review(deck, profile, past_notes, f"{p['id']} {version}")
        spent += r
        code_n = sum(x["by"] == "code" for x in problems)
        hard_n = sum(not h.passed for h in verdict.hard)
        low_q = min((q.score for q in verdict.quality), default=None)
        passed = not problems
        expected = version == "final"
        calib.append(passed == expected)
        print(f"| {p['id']} | {version} | {code_n} | {hard_n} | {low_q} | "
              f"{'pass' if passed else 'fail'} | {'pass' if expected else 'fail'} |")
        if version == "final" and problems:
            for x in problems:
                print(f"|   | why the final failed: {describe(x)} |||||")
print(f"\nReviewer agreed with the sales head on {sum(calib)}/{len(calib)} known decks.\n")

# ---------------------------------------------------------------- part B
print(f"=== Part B: review -> revise loop (max {CONFIG['max_revisions']} revisions) ===")
summary = []
for path in prospect_files():
    notes = read_notes(path)
    profile = ProspectProfile.model_validate(
        json.loads((OUT / "profiles" / f"{path.stem}.json").read_text(encoding="utf-8")))
    deck = Deck.model_validate(
        json.loads((OUT / "decks" / f"{path.stem}.json").read_text(encoding="utf-8")))
    print(f"\n--- {path.stem} ---")
    history = []
    for n in range(CONFIG["max_revisions"] + 1):
        problems, verdict, r = review(deck, profile, notes, f"{path.stem} r{n}"); spent += r
        scores = {q.rule: q.score for q in verdict.quality}
        history.append({"round": n, "problems": problems, "scores": scores,
                        "deck": deck.model_dump()})
        print(f"round {n}: {len(problems)} problem(s); quality {scores}")
        for x in problems:
            print(f"   [{x['by']}] {describe(x)}")
        if not problems or n == CONFIG["max_revisions"]:
            break
        deck, r = generate(profile, notes, f"{path.stem} r{n + 1}", previous=deck,
                           problems=[describe(x) for x in problems]); spent += r
    save_json(f"reviewed/{path.stem}.json", history)
    summary.append((path.stem, history))

print("\n| prospect | problems per round | best round | rules open in best round | quality (mean, best round) |")
print("|---|---|---|---|---|")
for stem, h in summary:
    per_round = " -> ".join(str(len(x["problems"])) for x in h)
    b = best_round(h)
    open_rules = ", ".join(sorted({x["rule"] for x in b["problems"]})) or "-"
    q = b["scores"]
    print(f"| {stem} | {per_round} | {b['round']} | {open_rules} | {sum(q.values()) / len(q):.1f} |")
clean = sum(not best_round(h)["problems"] for _, h in summary)
first = Counter(x["rule"] for _, h in summary for x in h[0]["problems"])
print(f"\nClean after the loop: {clean}/{len(summary)} (before any revision: "
      f"{sum(not h[0]['problems'] for _, h in summary)}/{len(summary)})")
print(f"Problems found in round 0, by rule: {dict(first.most_common())}")
print(f"Total: ${cost(spent):.4f}, {len(spent)} calls, {time.perf_counter() - start:.0f}s")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# 2026-12-06, claude-haiku-5-5 (generator AND reviewer), anthropic SDK 2.14.0.
# Three runs; the rubric and threshold changed between them (calibration).
#
# | run | change before the run                                  | part A: agrees | part B: clean (best round) | calls | cost    |
# |-----|--------------------------------------------------------|----------------|----------------------------|-------|---------|
# | 1   | first rubric, quality_min 4                            | 3/6            | 0/8 (round 0: 0/8)         | 49    | $0.0843 |
# | 2   | rubric clarified (H2 vs H8, H9 scope, 1-5 anchors);    | 3/6            | 7/8 (round 0: 4/8)         | 29    | $0.0365 |
# |     | quality_min 3                                          |                |                            |       |         |
# | 3   | + audience in past-pitch notes; best round, not last   | 3/6            | 7/8 (round 0: 4/8)         | 27    | $0.0335 |
# Part A expected: fail all 3 drafts (did, every run) and pass all 3 finals (never).
#
# Observations:
# - Predictions (does the reviewer pass the 3 finals? clean decks after the loop?): not recorded before the run (marked 2026-12-12: one written after seeing the result would not be a prediction).
# - Run 1 is the lesson of this step: an UNCALIBRATED reviewer made the loop worse
#   than useless. It failed every approved final, scored nothing above the
#   threshold, and the revise loop churned (p01: 2 -> 1 -> 6 problems): 49 calls,
#   $0.08, 0 clean decks. Causes: the rules contradicted each other (H8 demands a
#   timeframe, H2 flagged it as an unsourced number), H9 was read as "anything in
#   the speaker notes", and quality_min 4 sat above where approved decks score.
# - Fixing the RUBRIC WORDING (not just the threshold) fixed the loop: 7/8 clean,
#   half the calls and cost. Keeping the best round (not the last) matters too:
#   revisions can add problems (p07 in run 3: 2 -> 4 -> 1).
# - Part A stayed at 3/6, but the reasons changed. In runs 2-3 the disagreements on
#   the "approved" finals were:
#     * LABEL errors: the synthetic finals really do break rules. "Prioritised for
#       network isolation" (past-03) and "a free baseline scan" (past-02, run 2)
#       are not in the catalog. The reviewer is right; the labels are wrong.
#     * reviewer STRICTER than the sales head: a "12-hour gap" in a coaching note,
#       "Defender licences they already pay for" (an implication the rubric allows).
#     * UPSTREAM errors: in run 3, extraction left SOC 2 out of past-02's profile,
#       so the H6 code check flagged every SOC 2 mention. One stage's miss became
#       three review failures in the next.
#   For the real data: "approved by the sales head" is not ground truth either.
#   Every grader-vs-label disagreement needs a person to decide which one is wrong,
#   and that decision is how the rubric (or the rules) improve.
# - 6 calibration decks is far too few to trust an agreement rate; it only shows
#   WHERE the reviewer and the sales head differ. The plan's 20-30 rated decks is
#   the minimum for a number.
# - Same model for generator and reviewer (Haiku 5.5): the design doc recommends
#   a different model or prompt for the reviewer; a step-6 candidate to test.
# - Run-to-run variation is large for an LLM grader: the same final drew different
#   failures in runs 2 and 3. A single review is a sample.
#
# Raw output (run 1, before calibration), part A and summary:
# === Part A: reviewer on decks with a known verdict ===
# | past pitch | version | code problems | LLM hard fails | lowest quality | verdict | expected |
# |---|---|---|---|---|---|---|
# | past-01 | draft_v1 | 9 | 3 | 1 | fail | fail |
# | past-01 | final | 0 | 2 | 3 | fail | pass |
# |   | why the final failed: H2 (slide 6): The next-step slide proposes a 90-minute session and the week of 9 March, and slide 2's speaker notes cite a 12-hour gap; none of these numbers or timeframes appear in the catalog, case studies or notes. |||||
# |   | why the final failed: H9 (slide 2): Speaker notes invent a Director of Nursing who is not in the notes, and claim the customer already pays for Defender licences, which the notes do not say; license tiers are listed as an open question. |||||
# |   | why the final failed: Q3: scored 3/5: The audience is a CIO and board, but the bullets mix board-level framing with technical terms like playbooks and Entra ID without tailoring to either. |||||
# | past-02 | draft_v1 | 5 | 3 | 1 | fail | fail |
# | past-02 | final | 0 | 1 | 3 | fail | pass |
# |   | why the final failed: H2 (slide 5): The 'results reviewed within 2 weeks' timeframe and the 'free baseline scan' offer appear in neither the catalog nor the notes, yet the slide lists notes as its source. Slide 2's 'this week' is also an unsourced timeframe. |||||
# |   | why the final failed: Q3: scored 3/5: The audience is unknown, so the deck does not clearly match a CTO or executive, and the wording is only partly tailored. |||||
# | past-03 | draft_v1 | 2 | 3 | 1 | fail | fail |
# | past-03 | final | 0 | 2 | 3 | fail | pass |
# |   | why the final failed: H2 (slide 4): Slide 4 claims Halberd tracks the controllers as known exposures and prioritises network isolation, but no catalog product offers isolation for legacy controllers or this tracking. Exposure Management only ranks vulnerabilities by active exploitation. |||||
# |   | why the final failed: H9 (slide 3): The notes never say the prospect is a mid-size manufacturer or has 3 plants. Slide 3's 'A plant like yours' framing asserts this about them, so it should be a discovery question. |||||
# |   | why the final failed: Q3: scored 3/5: The operations director cares most about uptime, but no bullet speaks to uptime directly; only a speaker note touches maintenance windows. |||||
#
# Reviewer agreed with the sales head on 3/6 known decks.
#
# === Part B: review -> revise loop (max 2 revisions) ===
#
# ...
#    [llm] Q6: scored 2/5: The only case study is a payments start-up that the deck itself admits is a weak fit, and no proof point matches a small architecture firm.
#
# | prospect | problems per round | rules still open at the end | final quality (mean) |
# |---|---|---|---|
# | p01_holloway_pratt | 2 -> 1 -> 6 | H2, H8, H9, Q3, Q4, Q6 | 3.5 |
# | p02_velmora_bank | 3 -> 6 -> 1 | Q6 | 4.0 |
# | p03_kestrel_logistics | 2 -> 1 -> 3 | H9, Q3, Q6 | 3.7 |
# | p04_ardent_learning | 2 -> 2 -> 1 | H9 | 4.3 |
# | p05_fennick_retail | 4 -> 4 -> 3 | H6, Q3, Q6 | 3.8 |
# | p06_glasshouse_clinics | 3 -> 3 -> 3 | H2, Q3, Q6 | 3.8 |
# | p07_marlow_foods | 4 -> 3 -> 4 | H2, Q2, Q3, Q6 | 3.5 |
# | p08_brennan_architecture | 5 -> 3 -> 3 | H6, Q3, Q6 | 3.5 |
#
# Clean after the loop: 0/8 (before any revision: 0/8)
# Problems found in round 0, by rule: {'Q3': 8, 'Q6': 7, 'H6': 2, 'H8': 2, 'H9': 2, 'H2': 2, 'H1': 1, 'Q2': 1}
# Total: $0.0843, 49 calls, 581s
#
# Raw output (run 3):
# === Part A: reviewer on decks with a known verdict ===
# | past pitch | version | code problems | LLM hard fails | lowest quality | verdict | expected |
# |---|---|---|---|---|---|---|
# | past-01 | draft_v1 | 9 | 3 | 1 | fail | fail |
# | past-01 | final | 0 | 2 | 3 | fail | pass |
# |   | why the final failed: H2 (slide 1): The speaker notes cite a 12-hour gap, a number the notes never state; they only say business hours. An unsupported number is presented as fact. |||||
# |   | why the final failed: H9 (slide 2): The speaker notes say they already pay for Defender licences, which the notes do not state, so an invented fact about the prospect appears. |||||
# | past-02 | draft_v1 | 7 | 3 | 1 | fail | fail |
# | past-02 | final | 3 | 1 | 4 | fail | pass |
# |   | why the final failed: H6 (slide 1): mentions SOC 2, which the notes don't say applies |||||
# |   | why the final failed: H6 (slide 3): mentions SOC 2, which the notes don't say applies |||||
# |   | why the final failed: H6 (slide 4): mentions SOC 2, which the notes don't say applies |||||
# |   | why the final failed: H9 (slide 3): The slide title 'A path to SOC 2 Type I' states a target the notes never give. The notes only say SOC 2, and the Type I vs Type II scope is listed as an open question. |||||
# | past-03 | draft_v1 | 2 | 3 | 1 | fail | fail |
# | past-03 | final | 0 | 1 | 3 | fail | pass |
# |   | why the final failed: H2 (slide 4): Slide 4 says controllers are 'Prioritised for network isolation instead', a Halberd capability that no catalog product claims. The Exposure Management and MDR entries do not cover isolating OT controllers. The other numbers (85% median, 1,900 to 260, a quarter) match the catalog or case study. |||||
#
# Reviewer agreed with the sales head on 3/6 known decks.
#
# === Part B: review -> revise loop (max 2 revisions) ===
#
# --- p01_holloway_pratt ---
# round 0: 0 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 3, 'Q4': 4, 'Q5': 5, 'Q6': 3}
#
# --- p02_velmora_bank ---
# round 0: 1 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 3, 'Q4': 5, 'Q5': 5, 'Q6': 3}
#    [code] H6 (slide 6): mentions SOC 2, which the notes don't say applies
# round 1: 0 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 3, 'Q4': 5, 'Q5': 5, 'Q6': 3}
#
# --- p03_kestrel_logistics ---
# round 0: 0 problem(s); quality {'Q1': 5, 'Q2': 4, 'Q3': 3, 'Q4': 4, 'Q5': 5, 'Q6': 3}
#
# --- p04_ardent_learning ---
# round 0: 1 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 4, 'Q4': 5, 'Q5': 5, 'Q6': 4}
#    [code] H6 (slide 6): mentions FERPA, which the notes don't say applies
# round 1: 0 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 4, 'Q4': 5, 'Q5': 5, 'Q6': 5}
#
# --- p05_fennick_retail ---
# round 0: 1 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 3, 'Q4': 5, 'Q5': 5, 'Q6': 3}
#    [llm] H9 (slide 5): Speaker notes state that Helen's team owns the PCI assessment, which the notes do not say. Slide 2 also refers to 'office staff', which appears nowhere in the notes, and slide 1 claims the items are things they are already working on.
# round 1: 0 problem(s); quality {'Q1': 4, 'Q2': 5, 'Q3': 3, 'Q4': 5, 'Q5': 5, 'Q6': 4}
#
# --- p06_glasshouse_clinics ---
# round 0: 0 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 4, 'Q4': 5, 'Q5': 5, 'Q6': 4}
#
# --- p07_marlow_foods ---
# round 0: 2 problem(s); quality {'Q1': 5, 'Q2': 3, 'Q3': 4, 'Q4': 5, 'Q5': 5, 'Q6': 2}
#    [code] H1: 4 slides; must be 5 to 8
#    [llm] Q6: scored 2/5: There are no case studies or proof points. Nothing is wrong with that given the thin notes, but nothing shows fit with this prospect either.
# round 1: 4 problem(s); quality {'Q1': 5, 'Q2': 2, 'Q3': 3, 'Q4': 5, 'Q5': 5, 'Q6': 2}
#    [llm] H2 (slide 4): Slide 4 presents the 1,900-to-260 manufacturer figures as a case study, but the slide's sources cite cs-manufacturer, which is a case study summary, so it is acceptable; however the slide's title and bullets present a multi-site operator result as relevant without a catalog proof point; the numbers themselves match the case study, so the rule is met on sourcing.
#    [llm] H9 (slide 1): Slide 1 says 'You run food distribution across a few depots' and 'You said you're looking at security stuff this year'; the depots and the food distribution business come from the notes, but the 'this year' framing is accurate. The deck also treats James as the decision owner on slide 5 without notes support for his authority, which is an invented fact about the prospect.
#    [llm] Q2: scored 2/5: The deck has no specific pains traceable to the notes; it lists gaps instead, and slide 4's case study is a generic manufacturer patching pain not tied to Marlow's notes.
#    [llm] Q6: scored 2/5: The only proof point is a manufacturer with 3 plants, which loosely resembles a multi-site operator but was chosen without any shared pain from the notes.
# round 2: 1 problem(s); quality {'Q1': 5, 'Q2': 3, 'Q3': 4, 'Q4': 5, 'Q5': 5, 'Q6': 2}
#    [llm] Q6: scored 2/5: The deck has no proof points or case studies. Given there are no pains yet, none can be chosen for fit, so it needs a discovery outcome before proof can be added.
#
# --- p08_brennan_architecture ---
# round 0: 0 problem(s); quality {'Q1': 5, 'Q2': 5, 'Q3': 4, 'Q4': 5, 'Q5': 5, 'Q6': 3}
#
# | prospect | problems per round | best round | rules open in best round | quality (mean, best round) |
# |---|---|---|---|---|
# | p01_holloway_pratt | 0 | 0 | - | 4.2 |
# | p02_velmora_bank | 1 -> 0 | 1 | - | 4.3 |
# | p03_kestrel_logistics | 0 | 0 | - | 4.0 |
# | p04_ardent_learning | 1 -> 0 | 1 | - | 4.8 |
# | p05_fennick_retail | 1 -> 0 | 1 | - | 4.3 |
# | p06_glasshouse_clinics | 0 | 0 | - | 4.7 |
# | p07_marlow_foods | 2 -> 4 -> 1 | 2 | Q6 | 4.0 |
# | p08_brennan_architecture | 0 | 0 | - | 4.5 |
#
# Clean after the loop: 7/8 (before any revision: 4/8)
# Problems found in round 0, by rule: {'H6': 2, 'H9': 1, 'H1': 1, 'Q6': 1}
# Total: $0.0335, 27 calls, 226s
