"""Loads the pipeline's data: catalog, rules, past pitches, prospects, golden set.

Everything reads from one folder, `data/synthetic/` by default. To use real data
later, put it in `data/private/` (gitignored) with the same file names and set
PITCH_DATA_DIR=data/private in .env. The code does not change, only the files.
"""

import json
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / (os.environ.get("PITCH_DATA_DIR") or "data/synthetic")
OUT = ROOT / "out"  # pipeline outputs; gitignored

CATALOG = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))
RULES = (DATA / "rules.md").read_text(encoding="utf-8")
PAST_PITCHES = json.loads((DATA / "past_pitches.json").read_text(encoding="utf-8"))["pitches"]

PRODUCT_IDS = tuple(p["id"] for p in CATALOG["products"])

# Every id a slide may cite, mapped to the text it stands for. The number check
# in checks.py looks up these texts, so "cited" can be verified, not just claimed.
SOURCE_TEXT: dict[str, str] = {}
for _p in CATALOG["products"]:
    SOURCE_TEXT[_p["id"]] = f"{_p['name']}: {_p['what_it_does']}"
    for _q in _p["proof_points"]:
        SOURCE_TEXT[_q["id"]] = _q["claim"]
for _c in CATALOG["case_studies"]:
    SOURCE_TEXT[_c["id"]] = _c["summary"]
SOURCE_IDS = tuple(SOURCE_TEXT) + ("notes",)  # "notes" = the prospect's own notes


def read_notes(path: Path) -> str:
    """A prospect's notes, minus the 'SYNTHETIC' marker line."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return "\n".join(l for l in lines if not l.startswith("SYNTHETIC")).strip()


def prospect_files() -> list[Path]:
    return sorted((DATA / "prospects").glob("*.md"))


def golden_cases(split: str = "dev") -> list[dict]:
    cases = [json.loads(l) for l in (DATA / "golden.jsonl").read_text(encoding="utf-8").splitlines() if l]
    return cases if split == "all" else [c for c in cases if c["split"] == split]


def save_json(rel: str, obj) -> Path:
    path = OUT / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
