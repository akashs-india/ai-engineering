"""The schemas every stage uses. Field descriptions are sent to the model: they are
instructions, so they say what to do when information is missing.

Design choices (see step 0b for why they matter):
- Every field is REQUIRED (no defaults): optional fields count toward the API's
  limit of 24 and roughly double part of the grammar each. "Nothing found" is an
  empty list or null, not a missing key.
- Product and source ids are enums (Literal) built from the catalog. The GRAMMAR
  then guarantees a deck can only name real products and real sources.
- Limits the grammar can't enforce (1-3 products, score 1-5) are Pydantic
  constraints: only hinted to the model, checked in our code.
"""

from typing import Literal

from pydantic import BaseModel, Field

from data_io import PRODUCT_IDS, SOURCE_IDS

ProductId = Literal[PRODUCT_IDS]  # Literal[("a", "b")] == Literal["a", "b"]
SourceId = Literal[SOURCE_IDS]


# ---------------------------------------------------------------- step 1: extract
class Contact(BaseModel):
    name: str = Field(description="As written in the notes; 'unknown' if not given")
    role: str = Field(description="Job title or role; 'unknown' if not given")


class Pain(BaseModel):
    pain: str = Field(description="The problem, in plain words")
    evidence: str = Field(description="An EXACT quote from the notes showing this pain, "
                                      "copied character for character (keep typos)")


class ProspectProfile(BaseModel):
    company: str
    industry: str
    employees: int | None = Field(description="Only if the notes state it and all sources "
                                              "agree; otherwise null (say why in conflicts "
                                              "or open_questions)")
    region: str = Field(description="'unknown' if not given")
    contacts: list[Contact]
    audience_type: Literal["business_executive", "technical_leader", "mixed", "unknown"]
    tech_in_use: list[str] = Field(description="Systems and platforms the notes name")
    security_vendors_in_use: list[str] = Field(
        description="Security products or providers they already use or have under contract")
    pains: list[Pain]
    incidents: list[str] = Field(description="Security incidents or near-misses in the notes")
    frameworks_that_apply: list[str] = Field(
        description="Compliance frameworks or regulations the notes say apply to THEM. Empty "
                    "if none is mentioned. Never infer one from the industry")
    constraints: list[str] = Field(
        description="What limits a proposal: contracts, budget timing, 'not changing X', deadlines")
    requests: list[str] = Field(description="Specific things the prospect asked for")
    conflicts: list[str] = Field(description="Places where the notes contradict each other")
    open_questions: list[str] = Field(
        description="Facts a good pitch needs that the notes do not give")


# ---------------------------------------------------------------- step 2: generate
class Slide(BaseModel):
    title: str
    bullets: list[str] = Field(description="2 to 4 bullets, under 40 words in total")
    speaker_notes: str
    sources: list[SourceId] = Field(
        description="Ids of everything this slide's claims rely on: catalog products, proof "
                    "points, case studies, or 'notes' for the prospect's own notes")


class Deck(BaseModel):
    recommended_products: list[ProductId] = Field(
        description="1 to 3 product ids, each tied to a pain from the notes; empty only if "
                    "the notes are too thin to recommend anything")
    slides: list[Slide] = Field(description="5 to 8 slides; the last one is the next step")
    discovery_questions: list[str] = Field(
        description="Questions for the meeting, covering the profile's open questions")


# ---------------------------------------------------------------- config v2 (step 6)
# v1's speaker_notes mixed two things: what the rep SAYS, and private advice TO the
# rep ("do not imply we do TLPT"). No check can tell them apart afterwards, which
# caused every false alarm in steps 2 and 4. v2 gives each its own field.
# Slide/Deck above stay exactly as they were: v1 must still run, unchanged, for step 6.
class SlideV2(BaseModel):
    title: str
    bullets: list[str] = Field(description="2 to 4 bullets, under 40 words in total")
    speaker_notes: str = Field(
        description="Only what the rep SAYS aloud to the prospect on this slide, in full "
                    "sentences. Never instructions or advice to the rep")
    coaching: str = Field(
        description="Private advice to the rep, never shown or said: what to stress, what "
                    "to ask, what to avoid and why. Empty string if none")
    sources: list[SourceId] = Field(
        description="Ids of everything this slide's claims rely on: catalog products, proof "
                    "points, case studies, or 'notes' for the prospect's own notes")


class DeckV2(BaseModel):
    recommended_products: list[ProductId] = Field(
        description="1 to 3 product ids, each tied to a pain from the notes; empty only if "
                    "the notes are too thin to recommend anything")
    slides: list[SlideV2] = Field(description="5 to 8 slides; the last one is the next step")
    discovery_questions: list[str] = Field(
        description="Questions for the meeting, covering the profile's open questions")


DECK_SCHEMAS = {"Deck": Deck, "DeckV2": DeckV2}  # a config names its schema by key


# ---------------------------------------------------------------- step 3: review
class RuleCheck(BaseModel):
    rule: Literal["H2", "H5", "H8", "H9"]
    passed: bool
    slide: int | None = Field(description="1-based slide number of the problem, or null")
    reason: str = Field(description="One or two sentences")


class QualityScore(BaseModel):
    rule: Literal["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]
    reason: str = Field(description="One or two sentences, written BEFORE the score")
    score: int = Field(ge=1, le=5)  # range: hint only, checked by Pydantic


class Review(BaseModel):
    hard: list[RuleCheck] = Field(description="Exactly one entry for each of H2, H5, H8, H9")
    quality: list[QualityScore] = Field(description="Exactly one entry for each of Q1 to Q6")


# ---------------------------------------------------------------- step 4: eval
class FactCheck(BaseModel):
    fact: str
    used: bool = Field(description="True if the deck uses this fact, in any wording")


class Coverage(BaseModel):
    facts: list[FactCheck]
