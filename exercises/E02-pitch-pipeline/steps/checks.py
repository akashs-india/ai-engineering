"""The code half of the reviewer: hard rules a program can check exactly, for free.

Which rule is checked where (rules.md has the same column):
  code:  H1 slide count, H2 numbers (each must appear in a cited source),
         H3 absolute promises, H4 prices, H6 frameworks, H7 product count
  LLM:   H2 wording of claims, H5 competitors/customers, H8 next step,
         H9 nothing invented about the prospect, and Q1-Q6 quality
Code checks are exact but literal: they can't tell "100% of your laptops" (fine)
from "100% protection" (not fine), or "do not say it eliminates BEC" (a coaching
note) from "eliminates BEC" (a claim). Their false alarms are part of what we measure.
"""

import re

from data_io import SOURCE_TEXT
from models import Deck, ProspectProfile

BANNED = ["100%", "guarantee", "eliminate", "never be breached", "bulletproof",
          "fully protected", "all threats"]
PRICE = re.compile(r"per (month|year|endpoint|user|seat)|/month|discount|\d+\s?% off|\bpric(e|es|ing)\b",
                   re.I)
FRAMEWORKS = {"hipaa": "HIPAA", "pci": "PCI DSS", "soc 2": "SOC 2", "iso 27001": "ISO 27001",
              "dora": "DORA", "nis2": "NIS2", "ferpa": "FERPA", "gdpr": "GDPR"}
# Digits inside names are not claims: strip these before looking for numbers.
NAMES_WITH_DIGITS = re.compile(r"soc ?2|iso ?27001|pci dss ?[\d.]*|nis ?2|24/7|windows \d+|type (i|ii)\b",
                               re.I)
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _num(s: str) -> str:
    return s.replace(",", "")


def issue(rule: str, slide: int | None, reason: str) -> dict:
    return {"rule": rule, "slide": slide, "reason": reason, "by": "code"}


def code_checks(deck: Deck, profile: ProspectProfile, notes: str) -> list[dict]:
    issues = []
    n = len(deck.slides)
    if not 5 <= n <= 8:
        issues.append(issue("H1", None, f"{n} slides; must be 5 to 8"))
    if len(deck.recommended_products) > 3:
        issues.append(issue("H7", None, f"{len(deck.recommended_products)} products; max 3"))

    allowed = " ".join(profile.frameworks_that_apply).lower()
    for i, s in enumerate(deck.slides, 1):
        # Keyword rules look only at what is ON the slide. Step 2's run showed why:
        # speaker notes hold coaching for the rep ("Do not say it eliminates BEC",
        # "keep the price conversation out of this meeting"), which a keyword check
        # can't tell apart from the claim itself. The LLM reviewer reads the notes.
        shown_text = " ".join([s.title, *s.bullets])
        low = shown_text.lower()
        for b in BANNED:
            if b in low:
                issues.append(issue("H3", i, f"absolute promise: '{b}'"))
        if m := PRICE.search(shown_text):
            issues.append(issue("H4", i, f"pricing language: '{m.group(0)}'"))
        for key, name in FRAMEWORKS.items():
            if re.search(rf"\b{key}\b", low) and key not in allowed:
                issues.append(issue("H6", i, f"mentions {name}, which the notes don't say applies"))

        if i == n:
            continue  # last slide = proposed next step; its dates are proposals, not claims
        shown = NAMES_WITH_DIGITS.sub(" ", " ".join([s.title, *s.bullets]))  # what's on screen
        cited = " ".join(SOURCE_TEXT.get(x, "") for x in s.sources)
        if "notes" in s.sources:
            cited += " " + notes
        cited = _num(cited)
        for num in NUMBER.findall(shown):
            if _num(num) not in cited:
                issues.append(issue("H2", i, f"number '{num}' not found in its sources {s.sources}"))
    return issues
