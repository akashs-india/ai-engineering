"""The run-time loop: extract -> generate -> review -> revise (max N) .

Everything that shapes a deck is in CONFIG or in the prompts below. Step 6 will
compare two versions of exactly these things on the golden set.
"""

import json

from checks import code_checks
from data_io import CATALOG, PAST_PITCHES, RULES
from llm import CACHE, MODEL, structured
from models import Deck, ProspectProfile, Review

CONFIG = {
    "version": "v1",
    "model": MODEL,
    "review_model": MODEL,      # ideally a different model or prompt from the generator
    "max_revisions": 2,
    "quality_min": 3,           # a quality score below this triggers a revision.
                                # Was 4: approved finals scored 3 on some rules (step 3
                                # run 1), so 4 sent every deck round the loop forever.
}

# ---------------------------------------------------------------- extract
EXTRACT_SYSTEM = """You turn messy sales notes about a prospect into a profile.
Rules:
- Use only what the notes say. Never fill a gap with a typical value for the industry.
- Evidence must be an exact quote from the notes, copied character for character.
- If two sources disagree (e.g. a CRM field and the call), record the conflict and
  do not pick a side.
- Anything a good pitch would need but the notes don't give goes in open_questions."""


def extract(notes: str, label: str):
    user = f"<notes>\n{notes}\n</notes>"
    return structured(f"extract {label}", ProspectProfile, system=EXTRACT_SYSTEM, user=user,
                      model=CONFIG["model"], max_tokens=6000)


# ---------------------------------------------------------------- reference material
def _past_examples() -> str:
    out = []
    for p in PAST_PITCHES:
        out.append(f"## {p['prospect']} (audience: {p['audience']})\n"
                   f"Sales head's feedback on the first draft:\n- " + "\n- ".join(p["feedback"]) +
                   f"\nApproved final deck:\n{json.dumps(p['final'], indent=1)}")
    return "\n\n".join(out)


# One block, identical for every prospect, so it is cached after the first call
# (E01 step 8: explicit breakpoint on the last block that never changes).
CATALOG_AND_RULES = (f"<catalog>\n{json.dumps(CATALOG, indent=1)}\n</catalog>\n\n"
                     f"<rules>\n{RULES}\n</rules>")
GENERATE_REFERENCE = CATALOG_AND_RULES + f"\n\n<past_pitches>\n{_past_examples()}\n</past_pitches>"
# The reviewer does NOT see the past pitches: step 3 tests it on those very decks.
REVIEW_REFERENCE = CATALOG_AND_RULES

# ---------------------------------------------------------------- generate
GENERATE_INSTRUCTIONS = """You write first-meeting pitch decks for Halberd Security's sales team.
Follow every rule in <rules>. In particular:
- Open with the prospect's situation, in their words. Halberd appears from slide 2 or 3.
- Recommend at most 3 products, only from <catalog>, each tied to a pain in the profile.
- Every number must come from a catalog proof point, a case study, or the notes, and the
  slide's sources must list where it came from. Never invent numbers.
- Claim nothing about the prospect that the notes don't say; turn gaps into discovery
  questions. Never claim a capability the catalog doesn't list or forbids.
- Never name competitors or other customers. No prices. No absolute promises.
- The last slide is one concrete next step with an owner and a timeframe.
Write like the approved final decks in <past_pitches>, not like the first drafts."""


def _system(instructions: str, reference: str) -> list:
    return [{"type": "text", "text": instructions},
            {"type": "text", "text": reference, "cache_control": CACHE}]


def generate(profile: ProspectProfile, notes: str, label: str,
             previous: Deck | None = None, problems: list[str] | None = None):
    user = (f"<notes>\n{notes}\n</notes>\n\n"
            f"<profile>\n{profile.model_dump_json(indent=1)}\n</profile>\n\n")
    if previous is None:
        user += "Write the deck."
    else:
        user += (f"<previous_deck>\n{previous.model_dump_json(indent=1)}\n</previous_deck>\n\n"
                 "The reviewer found these problems:\n- " + "\n- ".join(problems) +
                 "\n\nRevise the deck to fix them. Keep everything that was not criticised.")
    return structured(f"generate {label}", Deck, system=_system(GENERATE_INSTRUCTIONS, GENERATE_REFERENCE),
                      user=user, model=CONFIG["model"], max_tokens=10000)


# ---------------------------------------------------------------- review
REVIEW_INSTRUCTIONS = """You review pitch decks against the sales head's rules in <rules>.
Judge these hard rules (pass or fail) for the whole deck:
- H2: every claim OF FACT about Halberd, and every number presented as a fact, matches
  <catalog>; nothing on a product's do_not_claim list. Proposals are not claims: the
  meeting length, owner and timeframe on the next-step slide are SUPPOSED to be new
  (rule H8 requires them).
- H5: no competitor is named or criticised; no customer is named.
- H8: the last slide is one concrete next step with an owner and a timeframe.
- H9: no FACT about the prospect is stated that the notes don't support. Not facts
  about the prospect: anonymised case studies (they describe other customers),
  coaching for the rep in speaker notes ("ask whether...", "don't say..."), and
  plain implications of the notes (Defender on their laptops -> they use Defender).
Then score Q1 to Q6 from 1 to 5, writing a short reason before each score. Scale:
  5 = exceptional; 4 = the sales head would approve it as it is;
  3 = needs one specific change; 2 = needs several; 1 = unusable.
The sales head will see your verdict."""
# Calibrated on step 3 part A (run 1): the first wording failed all 3 decks the
# sales head had approved. Clarified: proposals vs claims (H2 vs H8), case studies
# and coaching notes (H9), and anchors for the 1-5 scale.


def llm_review(deck: Deck, profile: ProspectProfile, notes: str, label: str):
    user = (f"<notes>\n{notes}\n</notes>\n\n"
            f"<profile>\n{profile.model_dump_json(indent=1)}\n</profile>\n\n"
            f"<deck>\n{deck.model_dump_json(indent=1)}\n</deck>")
    return structured(f"review {label}", Review, system=_system(REVIEW_INSTRUCTIONS, REVIEW_REFERENCE),
                      user=user, model=CONFIG["review_model"], max_tokens=6000)


def review(deck: Deck, profile: ProspectProfile, notes: str, label: str):
    """Return (problems, Review, records). A problem is a dict: rule, slide, reason, by."""
    problems = code_checks(deck, profile, notes)
    verdict, records = llm_review(deck, profile, notes, label)
    for h in verdict.hard:
        if not h.passed:
            problems.append({"rule": h.rule, "slide": h.slide, "reason": h.reason, "by": "llm"})
    for q in verdict.quality:
        if q.score < CONFIG["quality_min"]:
            problems.append({"rule": q.rule, "slide": None, "by": "llm",
                             "reason": f"scored {q.score}/5: {q.reason}"})
    return problems, verdict, records


def describe(p: dict) -> str:
    where = f" (slide {p['slide']})" if p["slide"] else ""
    return f"{p['rule']}{where}: {p['reason']}"


# ---------------------------------------------------------------- the loop
def run(notes: str, label: str, log=print) -> dict:
    """One prospect through the whole run-time loop. Returns everything, for the eval."""
    records = []
    profile, r = extract(notes, label); records += r
    deck, r = generate(profile, notes, label); records += r
    rounds = []
    for n in range(CONFIG["max_revisions"] + 1):
        problems, verdict, r = review(deck, profile, notes, f"{label} r{n}"); records += r
        rounds.append({"deck": deck.model_dump(), "problems": problems,
                       "review": verdict.model_dump()})
        log(f"  round {n}: {len(problems)} problem(s)"
            + (": " + "; ".join(p["rule"] for p in problems) if problems else ""))
        if not problems or n == CONFIG["max_revisions"]:
            break
        deck, r = generate(profile, notes, f"{label} r{n + 1}", previous=deck,
                           problems=[describe(p) for p in problems]); records += r
    return {"label": label, "config": CONFIG, "profile": profile.model_dump(),
            "rounds": rounds, "final": best_round(rounds), "records": records}


def best_round(rounds: list[dict]) -> dict:
    """The version to show a person: fewest hard-rule problems, then fewest problems.
    Not simply the last: step 3 run 1 showed revisions can ADD problems."""
    return min(rounds, key=lambda r: (sum(p["rule"].startswith("H") for p in r["problems"]),
                                      len(r["problems"])))
