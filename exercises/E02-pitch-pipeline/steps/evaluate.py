"""Scoring pipeline results against the golden set. Used by step 4 and step 6.

Three kinds of grader, as in the evals reading:
  code  - assertions from the golden case: products that must / must not be
          recommended, phrases that must not appear. Exact and free.
  LLM   - "does the deck use these facts from the notes?" Wording varies, so an
          exact string match would undercount; a model judges it, fact by fact.
  the reviewer's own verdict on the final deck (hard-rule problems, quality).

Every grader looks only at what the PROSPECT sees or hears: title, bullets and
speaker notes. Config v2's `coaching` field is private advice to the rep, never
shown or said, so it is excluded everywhere (a fact used only in coaching is not
used in the pitch; a banned phrase in "don't say X" coaching is not said).
"""

import time
from datetime import datetime

from data_io import DATA, golden_cases, read_notes, save_json
from llm import structured
from models import DECK_SCHEMAS, Coverage
from pipeline import describe, run

PRIVATE = {"slides": {"__all__": {"coaching"}}}  # pydantic exclude: ignored if absent (v1)


def deck_text(deck) -> str:
    """What the prospect sees or hears. Never coaching."""
    return " ".join(" ".join([s.title, *s.bullets, s.speaker_notes]) for s in deck.slides)


def assertions(case: dict, deck) -> list[dict]:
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


def fact_coverage(case: dict, deck, label: str):
    facts = "\n".join(f"- {f}" for f in case["must_use_facts"])
    shown = deck.model_dump_json(indent=1, exclude=PRIVATE)
    user = f"<facts>\n{facts}\n</facts>\n\n<deck>\n{shown}\n</deck>"
    cov, records = structured(f"coverage {label}", Coverage, system=COVERAGE_SYSTEM,
                              user=user, max_tokens=3000)
    return [{"fact": f.fact, "ok": f.used} for f in cov.facts], records


def score(case: dict, result: dict) -> dict:
    """Everything step 4 reports for one case."""
    final = result["final"]
    deck = DECK_SCHEMAS[result["config"]["deck_schema"]].model_validate(final["deck"])
    checks = assertions(case, deck)
    facts, recs = fact_coverage(case, deck, f"{case['id']} {result['config']['version']}")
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


def summarise(scores: list[dict], version: str, split: str) -> dict:
    n = len(scores)
    return {
        "config": version, "split": split, "cases": n,
        "hard_pass_rate": sum(s["hard_pass"] for s in scores) / n,
        "assertion_rate": sum(s["assertions_ok"] for s in scores) / sum(s["assertions_n"] for s in scores),
        "fact_rate": sum(s["facts_ok"] for s in scores) / sum(s["facts_n"] for s in scores),
        "quality_mean": sum(s["quality"] for s in scores) / n,
        "rounds_mean": sum(s["rounds"] for s in scores) / n,
        "cost_per_deck": sum(s["cost_usd"] for s in scores) / n,
        "seconds_per_deck": sum(s["latency_s"] for s in scores) / n,
    }


def print_table(scores: list[dict]):
    print("| case | split | hard pass | assertions | facts used | quality | rounds | products | cost | time |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in scores:
        print(f"| {s['id']} | {s['split']} | {'yes' if s['hard_pass'] else 'NO ' + ','.join(s['hard_open'])} | "
              f"{s['assertions_ok']}/{s['assertions_n']} | {s['facts_ok']}/{s['facts_n']} | "
              f"{s['quality']:.1f} | {s['rounds']} | {', '.join(s['products']) or '-'} | "
              f"${s['cost_usd']:.4f} | {s['latency_s']:.0f}s |")


def print_summary(summary: dict):
    print(f"\nSUMMARY ({summary['config']}, {summary['split']}, n={summary['cases']})")
    print(f"  hard-rule pass rate : {summary['hard_pass_rate']:.0%}")
    print(f"  assertions met      : {summary['assertion_rate']:.0%}")
    print(f"  facts used          : {summary['fact_rate']:.0%}")
    print(f"  quality (1-5)       : {summary['quality_mean']:.2f}")
    print(f"  review rounds/deck  : {summary['rounds_mean']:.1f}")
    print(f"  cost per deck       : ${summary['cost_per_deck']:.4f}")
    print(f"  model time per deck : {summary['seconds_per_deck']:.0f}s")


def run_eval(cfg: dict, split: str, limit: int | None = None) -> dict:
    """Run one config on one split of the golden set; print progress; save everything
    to out/eval/<time>-<split>-<version>.json. Returns summary, scores and the path."""
    cases = golden_cases(split)[:limit]
    print(f"Eval: config {cfg['version']}, model {cfg['model']}, split {split}, {len(cases)} cases\n")
    start = time.perf_counter()
    scores, results = [], []
    for case in cases:
        notes = read_notes(DATA / "prospects" / case["prospect"])
        print(f"--- {case['id']} ({case['prospect']}) ---")
        result = run(notes, case["id"], log=print, cfg=cfg)
        s = score(case, result)
        scores.append(s)
        results.append({"case": case, "result": result, "score": s})
        for f in s["failed_assertions"]:
            print(f"  assertion failed: {f}")
        for f in s["missed_facts"]:
            print(f"  fact not used: {f}")
        for p in result["final"]["problems"]:
            print(f"  open in final deck: {describe(p)}")
    summary = summarise(scores, cfg["version"], split)
    print()
    print_table(scores)
    print_summary(summary)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = save_json(f"eval/{stamp}-{split}-{cfg['version']}.json",
                     {"summary": summary, "config": cfg, "runs": results})
    print(f"\nSaved: {path.relative_to(path.parents[2])}   ({time.perf_counter() - start:.0f}s wall)")
    return {"summary": summary, "scores": scores, "path": path}
