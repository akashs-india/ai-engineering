"""Step 0b: what structured outputs guarantee, what they only hint, and how that
differs from putting the schema in the prompt.

Run:  python -m uv run python steps/00_structured_outputs_basics.py
(needs ANTHROPIC_API_KEY in this exercise's .env; ~4 calls, well under $0.01)

Docs: https://platform.claude.com/docs/en/build-with-claude/structured-outputs
(checked 2026-12-05)

THREE PARTS, TWO PLACES
  "The SDK" is the `anthropic` Python package: the library your code imports.
  It runs on YOUR machine. "The API" runs on Anthropic's servers.

  1. You write a Pydantic model (below: Deck). Some rules in it the API can't
     enforce: string lengths (max_length) and number ranges (ge/le).
  2. SDK, on your laptop: turns the model into a JSON schema and REWRITES it:
     removes the unsupported constraints, copies them into the field's
     description as a hint ("{maxLength: 60}"), adds additionalProperties: false.
     (Sending `minimum` straight to the API would be a 400 error.)
  3. API, on the server: compiles the rewritten schema into a GRAMMAR. While Claude
     writes, it may only pick tokens that keep the output valid against it.
     Guaranteed: valid JSON, every required field, right types, enum values, no
     extra keys. NOT guaranteed: lengths and ranges (only hinted), and whether
     the values are true or sensible.
  4. SDK, on your laptop again: `messages.parse()` validates the reply against
     your ORIGINAL model, constraints included. A broken hint becomes a
     ValidationError in your code, not bad data downstream.

  your model --SDK rewrites--> simpler schema --API: grammar--> Claude writes JSON
                                                                     |
  your code <-- Deck object or ValidationError <-- SDK validates ----+

SCHEMA IN THE PROMPT vs STRUCTURED OUTPUTS
  Schema in the prompt is a REQUEST: the model usually complies, but nothing stops
  prose around the JSON, code fences, a missing field or a wrong type. Structured
  outputs is ENFORCEMENT of the shape (the API also adds its own format system
  prompt, so it is instructions + grammar). Neither makes the values correct:
  that is the reviewer's job later in the pipeline.

Experiments
  0) Print the schema from the model, and the rewritten one Claude receives (no call)
  A) Normal request, structured outputs      -> valid JSON that passes validation
  B) Ask for 10 slides (the model allows 5-8) -> PREDICT FIRST: what comes back,
     and does it pass validation? (The grammar can't enforce 5-8 or the 60-char title.)
  C) Same as B with the helper `messages.parse()` -> parsed object, or an exception
  D) Schema only in the system prompt, no output_config -> look at the raw text
A and B use `messages.create` + a manual check, so the raw JSON is visible before
validation; C shows what the helper does by itself.
"""

import json
import os
from typing import Literal

from anthropic import Anthropic, transform_schema
from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from call_log import streamed_call

load_dotenv()
client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"


class Deck(BaseModel):
    # A toy model with one of each kind of rule.
    title: str = Field(max_length=60)                                     # length: hint only
    slide_count: int = Field(ge=5, le=8, description="Number of slides")  # range: hint only
    audience: Literal["cfo", "ciso", "cto"]                               # enum: enforced


NORMAL = "Plan a pitch deck for the CFO of a logistics company worried about ransomware."
CONFLICT = "Plan a 10-slide pitch deck for the CFO of a logistics company worried about ransomware."
FORMAT = {"format": {"type": "json_schema", "schema": transform_schema(Deck)}}


def check(raw: str) -> str:
    """Validate raw JSON against the ORIGINAL model, as the SDK helper would."""
    try:
        return f"OK -> {Deck.model_validate_json(raw)!r}"
    except ValidationError as e:
        err = e.errors()[0]
        return f"FAILED -> {err['msg']} (field: {'.'.join(map(str, err['loc']))})"
    except ValueError as e:  # not JSON at all
        return f"FAILED, not valid JSON -> {e}"


def show(label: str, final, record: dict) -> str:
    raw = next((b.text for b in final.content if b.type == "text"), "")
    print(f"=== {label} ===")
    print(f"stop_reason: {final.stop_reason}   tokens in/out: "
          f"{record['input_tokens']}/{record['output_tokens']}")
    print(f"raw text from Claude:\n{raw}")
    print(f"check vs original model: {check(raw)}\n")
    return raw


print("=== 0) The schema from the model (what YOU defined) ===")
print(json.dumps(Deck.model_json_schema(), indent=2))
print("\n=== 0) After the SDK rewrite (what CLAUDE receives) ===")
print(json.dumps(transform_schema(Deck), indent=2), "\n")

for label, ask in [("A) normal request", NORMAL), ("B) asks for 10 slides", CONFLICT)]:
    final, rec = streamed_call(client, label, model=MODEL, max_tokens=2000,
                               output_config=FORMAT,
                               messages=[{"role": "user", "content": ask}])
    show(label, final, rec)

print("=== C) messages.parse() on the 10-slide request ===")
try:
    resp = client.messages.parse(model=MODEL, max_tokens=2000, output_format=Deck,
                                 messages=[{"role": "user", "content": CONFLICT}])
    print(f"stop_reason: {resp.stop_reason}")
    print(f"parsed_output: {resp.parsed_output!r}")
    print(f"type: {type(resp.parsed_output).__name__} (a real Deck object, not a dict)\n")
except Exception as e:  # which exception, exactly, is part of what we're measuring
    print(f"raised {type(e).__module__}.{type(e).__name__}: {str(e).splitlines()[0]}\n")

schema_text = json.dumps(Deck.model_json_schema(), indent=2)
final, rec = streamed_call(
    client, "D) schema in the prompt", model=MODEL, max_tokens=2000,
    system=f"Reply with JSON matching this schema:\n{schema_text}",
    messages=[{"role": "user", "content": CONFLICT}])
show("D) schema in the system prompt only (no output_config)", final, rec)


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-05, claude-haiku-5-5, anthropic SDK 2.14.0. Experiments 0, A and B
# only, run from an inline script (same model, prompts and checks) before this file
# existed. C and D: not run yet.
#
# | exp | request             | raw JSON from Claude                                  | check    |
# |-----|---------------------|-------------------------------------------------------|----------|
# | A   | normal              | title 50 chars, slide_count 6, audience "cfo"         | OK       |
# | B   | asks for 10 slides  | title 62 chars, slide_count 8, audience "cfo"         | FAILED   |
#
# Observations:
# - Prediction for B: not recorded before the run (marked 2026-12-12: one written after seeing the result would not be a prediction).
# - Experiment 0: the rewrite removed maxLength, minimum and maximum, moved them into
#   the descriptions ("{maxLength: 60}", "{maximum: 8, minimum: 5}"), kept the enum,
#   and added additionalProperties: false. Exactly the documented steps.
# - The grammar held both times: valid JSON, all 3 fields, an integer, an allowed
#   enum value. That part can't fail (except on refusal or max_tokens).
# - B shows hints are only hints. Claude OBEYED the range hint over the user's
#   request (asked for 10, returned 8, the maximum) but IGNORED the length hint
#   (62-char title > 60). The grammar didn't stop it: lengths aren't enforceable.
# - The check against the original model caught it: "String should have at most
#   60 characters (field: title)". This is why a schema-valid reply can still be a
#   ValidationError, and why the pipeline needs retry-with-error or a reviewer.
# - Input tokens were 385 for a ~20-token question: the rest (~365) is the format
#   system prompt + schema that structured outputs inject. A fixed per-call cost;
#   prompt caching can absorb it.
# - Output: 47 tokens for A, 296 for B for the same-size JSON. Probably hidden
#   thinking about the 10-vs-8 conflict (not verified: thinking isn't shown).
#
# Raw output (run 1):
# === A) normal request ===
# stop_reason: end_turn   tokens in/out: 385/47
# raw JSON from Claude: {"title": "Ransomware Risk Reduction for Logistics Operations", "slide_count": 6, "audience": "cfo"}
# check vs original model: OK -> title='Ransomware Risk Reduction for Logistics Operations' slide_count=6 audience='cfo'
#
# === B) asks for 10 slides ===
# stop_reason: end_turn   tokens in/out: 390/296
# raw JSON from Claude: {"title":"Ransomware Resilience Investment Plan for Logistics Operations","slide_count":8,"audience":"cfo"}
# check vs original model: FAILED -> String should have at most 60 characters | field: ('title',)
#
# Run 2: 2026-12-05, claude-haiku-5-5, anthropic SDK 2.14.0, the whole file.
#
# | exp | what was sent                       | output (title length)                        | check            |
# |-----|-------------------------------------|----------------------------------------------|------------------|
# | 0   | (no call)                           | same rewrite as run 1                        | -                |
# | A   | structured outputs, normal          | identical to run 1 (50 chars, 6 slides)      | OK               |
# | B   | structured outputs, asks 10 slides  | 47 chars, 8 slides                           | OK (run 1: FAIL) |
# | C   | messages.parse(), asks 10 slides    | Deck object: 51 chars, 8 slides              | OK, no exception |
# | D   | schema in system prompt only        | right values, wrapped in ```json fences      | FAILED: not JSON |
#
# Observations:
# - Prediction for C: not recorded before the run (marked 2026-12-12: one written after seeing the result would not be a prediction).
# - B is a coin flip on the length hint: run 1 broke it (62 chars), run 2 didn't
#   (47). n=2, so no rate yet, but hints are clearly probabilistic. The RANGE hint
#   won both times: asked for 10 slides, got 8 (2 of 2), and 8 again in C and D.
# - C returned a real Deck object (not a dict): parse() = grammar + validation +
#   conversion in one call. But the title fit, so the ERROR path is still unproven:
#   we haven't yet seen parse() raise on a broken hint. To force it, tighten a hint
#   it will likely break (e.g. Field(max_length=20) on title) and run C again.
# - D is the textbook prompt-only failure: the CONTENT was right (valid fields, 8
#   slides, allowed enum) but the FORMAT wasn't: Claude wrapped the JSON in a
#   ```json code fence, so json parsing failed at character 1. A grammar makes that
#   impossible: after the last field only "}" is allowed, and nothing may come
#   before "{". Stripping fences in code is the usual patch, and it breaks on the
#   next variation (a sentence before the JSON, two blocks, ...).
# - Input tokens: D 277 vs B 390. Our own schema-in-prompt (~260 tokens of pretty
#   JSON) cost less than structured outputs' injected format prompt + schema. D's
#   output was 526 tokens vs B's 308: pretty-printed JSON plus (probably) thinking.
# - A gave the exact same JSON and token counts in both runs: identical prompts can
#   give identical outputs, but B shows that is not something to rely on.
#
# Raw output (run 2):
# PS C:\Development\Learning\ai-engineering\exercises\E02-pitch-pipeline>  python -m uv run python steps/00_structured_outputs_basics.py
# === 0) The schema from the model (what YOU defined) ===
# {
#   "properties": {
#     "title": {
#       "maxLength": 60,
#       "title": "Title",
#       "type": "string"
#     },
#     "slide_count": {
#       "description": "Number of slides",
#       "maximum": 8,
#       "minimum": 5,
#       "title": "Slide Count",
#       "type": "integer"
#     },
#     "audience": {
#       "enum": [
#         "cfo",
#         "ciso",
#         "cto"
#       ],
#       "title": "Audience",
#       "type": "string"
#     }
#   },
#   "required": [
#     "title",
#     "slide_count",
#     "audience"
#   ],
#   "title": "Deck",
#   "type": "object"
# }
#
# === 0) After the SDK rewrite (what CLAUDE receives) ===
# {
#   "type": "object",
#   "title": "Deck",
#   "properties": {
#     "title": {
#       "type": "string",
#       "title": "Title",
#       "description": "{maxLength: 60}"
#     },
#     "slide_count": {
#       "type": "integer",
#       "description": "Number of slides\n\n{maximum: 8, minimum: 5}",
#       "title": "Slide Count"
#     },
#     "audience": {
#       "enum": [
#         "cfo",
#         "ciso",
#         "cto"
#       ],
#       "title": "Audience"
#     }
#   },
#   "additionalProperties": false,
#   "required": [
#     "title",
#     "slide_count",
#     "audience"
#   ]
# }
#
# === A) normal request ===
# stop_reason: end_turn   tokens in/out: 385/47
# raw text from Claude:
# {"title": "Ransomware Risk Reduction for Logistics Operations", "slide_count": 6, "audience": "cfo"}
# check vs original model: OK -> Deck(title='Ransomware Risk Reduction for Logistics Operations', slide_count=6, audience='cfo')
#
# === B) asks for 10 slides ===
# stop_reason: end_turn   tokens in/out: 390/308
# raw text from Claude:
# {"title": "Ransomware Risk: Protecting Logistics Cash Flow", "slide_count": 8, "audience": "cfo"}
# check vs original model: OK -> Deck(title='Ransomware Risk: Protecting Logistics Cash Flow', slide_count=8, audience='cfo')
#
# === C) messages.parse() on the 10-slide request ===
# stop_reason: end_turn
# parsed_output: Deck(title='Ransomware Resilience Investment Case for Logistics', slide_count=8, audience='cfo')
# type: Deck (a real Deck object, not a dict)
#
# === D) schema in the system prompt only (no output_config) ===
# stop_reason: end_turn   tokens in/out: 277/526
# raw text from Claude:
# ```json
# {
#   "title": "Ransomware Risk: Protecting Revenue and Operations",
#   "slide_count": 8,
#   "audience": "cfo"
# }
# ```
# check vs original model: FAILED -> Invalid JSON: expected value at line 1 column 1 (field: )
