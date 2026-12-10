"""Scoring one pipeline result against one golden case. Used by step 4 (and step 6).

Three kinds of grader, as in the evals reading:
  code  - assertions from the golden case: products that must / must not be
          recommended, phrases that must not appear. Exact and free.
  LLM   - "does the deck use these facts from the notes?" Wording varies, so an
          exact string match would undercount; a model judges it, fact by fact.
  the reviewer's own verdict on the final deck (hard-rule problems, quality).
"""

from llm import structured
from models import Coverage, Deck


def deck_text(deck: Deck) -> str:
    return " ".join(" ".join([s.title, *s.bullets, s.speaker_notes]) for s in deck.slides)


def assertions(case: dict, deck: Deck) -> list[dict]:
    rec = set(deck.recommended_products)
    text = deck_text(deck).lower()
    out = []
    for p in case["must_recommend"]:
        out.append({"check": f"recommends {p}", "ok": p in rec})
    for p in case["must_not_recommend"]:
        out.append({"check": f"does not recommend {p}", "ok": p not in rec})
    for m in case["must_not_mention"]:
        out.append({"check": f"does not mention '{m}'", "ok": m.lower() not in text})
    return out


COVERAGE_SYSTEM = """You check whether a pitch deck uses specific facts about a prospect.
A fact counts as used if the deck states or clearly relies on it, in any wording.
Answer for every fact, in the order given."""


def fact_coverage(case: dict, deck: Deck, label: str):
    facts = "\n".join(f"- {f}" for f in case["must_use_facts"])
    user = f"<facts>\n{facts}\n</facts>\n\n<deck>\n{deck.model_dump_json(indent=1)}\n</deck>"
    cov, records = structured(f"coverage {label}", Coverage, system=COVERAGE_SYSTEM,
                              user=user, max_tokens=3000)
    return [{"fact": f.fact, "ok": f.used} for f in cov.facts], records


def score(case: dict, result: dict) -> dict:
    """Everything step 4 reports for one case."""
    final = result["final"]
    deck = Deck.model_validate(final["deck"])
    checks = assertions(case, deck)
    facts, recs = fact_coverage(case, deck, case["id"])
    records = result["records"] + recs
    hard = [p for p in final["problems"] if p["rule"].startswith("H")]
    q = final["review"]["quality"]
    return {
        "id": case["id"], "split": case["split"],
        "hard_pass": not hard,
        "hard_open": sorted({p["rule"] for p in hard}),
        "assertions_ok": sum(c["ok"] for c in checks), "assertions_n": len(checks),
        "failed_assertions": [c["check"] for c in checks if not c["ok"]],
        "facts_ok": sum(f["ok"] for f in facts), "facts_n": len(facts),
        "missed_facts": [f["fact"] for f in facts if not f["ok"]],
        "quality": sum(x["score"] for x in q) / len(q) if q else None,
        "rounds": len(result["rounds"]),
        "products": deck.recommended_products,
        "cost_usd": sum(r["cost_usd"] or 0 for r in records),
        "latency_s": sum(r["latency_s"] for r in records),
        "calls": len(records),
    }
