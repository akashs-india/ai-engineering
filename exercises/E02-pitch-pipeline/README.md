# E02: pitch-pipeline

**Goal:** a working pipeline that turns messy prospect notes into a first-meeting
pitch deck for a (fictional) cybersecurity vendor, reviews it against the sales
head's rules, and measures itself on a golden set. Two loops:

- **Run time, per pitch:** extract → generate → review → revise (max 2) → sales head,
  who can comment or edit the deck directly; feedback produces the next version at
  once (edited text locked) and is logged as a signal for the offline loop.
- **Offline, per workflow change:** a candidate config is compared with the
  current one on the golden set and promoted only if it wins, breaks no hard
  rule, and a person approves.

Design doc (shared with the requirement owner): https://claude.ai/artifact/4omvxbV5QDiw9ynS23moWq

This is E02's learning goal on a real problem: **typed extraction with structured
outputs, correctness beyond the schema, and the first eval.**

**Status:** steps 1-4 and 6 done on synthetic data (run-time loop, first eval, champion vs challenger
with a gate); step 5 (.pptx + feedback) dropped as low priority (2026-12-27). No real data for now: E02 is finished on synthetic data.

## Steps
| Step | File | What | E02 concept | Status |
|---|---|---|---|---|
| 0 | `data/synthetic/` | Catalog, rules, 8 prospects, 3 past pitches, golden set (5 dev, 3 held-out) | The dataset comes before the code | ✅ |
| 0b | [`steps/00_structured_outputs_basics.py`](steps/00_structured_outputs_basics.py) | What the grammar guarantees vs what the SDK only hints and then checks; schema-in-prompt vs structured outputs | SDK schema rewrite; client-side validation | ✅ runs 1-2: grammar guarantees shape; hints are probabilistic (title hint broken 1 of 2); schema-in-prompt broke JSON with a code fence |
| 1 | [`steps/01_extract.py`](steps/01_extract.py) | Notes → `ProspectProfile` | Structured outputs; gaps become questions, not guesses | ✅ 63/63 evidence quotes verbatim; conflicts and thin notes handled |
| 2 | [`steps/02_generate.py`](steps/02_generate.py) | Profile → `Deck` with sources per slide | Structured outputs + prompt caching of catalog/rules/examples | ✅ 8,177-token prefix written once, read 7×; 2 of 5 code flags were false alarms |
| 3 | [`steps/03_review.py`](steps/03_review.py) | Code checks + LLM rubric → verdict; revise loop | Schema-valid is not correct; retry with the error fed back | ✅ uncalibrated reviewer: 0/8 clean, $0.08; calibrated: 7/8 clean, $0.03 |
| 4 | [`steps/04_eval.py`](steps/04_eval.py) | Golden-set runner: hard-rule pass rate, assertions, quality, cost, latency | Your first eval harness | ✅ dev: 80% hard pass, 94% assertions, 100% facts, $0.008/deck; all 3 failures were the eval's own false alarms |
| 5 | `steps/05_feedback.py` | Write the .pptx; re-import manual edits (diff + lock); apply comments; log every event | Human feedback as data | |
| 6 | [`steps/06_compare.py`](steps/06_compare.py) | Champion vs challenger config, with the gate | Every claim needs a number | ✅ v2 (separate `coaching` field) REJECTED by the gate: assertions 97% vs 94%, but hard pass 80% vs 100% and facts 14/15 vs 15/15, all on one case (g04) whose failure began in the shared extract step. Write-up: https://claude.ai/artifact/Q2mX9pmXaP58buNvC5JfXx |

## Data (all synthetic: fictional vendor, prospects and numbers)
- [`data/synthetic/catalog.json`](data/synthetic/catalog.json): 8 products with proof points and what may not be claimed; 3 anonymised case studies.
- [`data/synthetic/rules.md`](data/synthetic/rules.md): the sales head's hard rules (H1–H9) and quality rubric (Q1–Q6).
- [`data/synthetic/prospects/`](data/synthetic/prospects/): 8 messy notes, each with a trap (competitor named, missing info, conflicting CRM data, a request outside the catalog).
- [`data/synthetic/past_pitches.json`](data/synthetic/past_pitches.json): 3 past pitches: draft, feedback, final.
- [`data/synthetic/golden.jsonl`](data/synthetic/golden.jsonl): 8 eval cases: must/may/must-not recommend, facts to use, things not to mention, traps; `split` = dev or holdout.

Real pitches and prospect data must **never** be committed: this repo is public.
Put them in `data/private/` (gitignored).

## Structured outputs: facts (Claude docs, checked 2026-12-05)

Source: https://platform.claude.com/docs/en/build-with-claude/structured-outputs

- Request shape: `output_config={"format": {"type": "json_schema", "schema": ...}}`.
  Python helper: `client.messages.parse(..., output_format=Incident)` returns
  `response.parsed_output`. Passing a **dict** as `output_format` raises
  `TypeError` in SDK v1+; use `output_config` for raw schemas.
- Constrained decoding: output always matches the schema, **except** on
  `stop_reason: "refusal"` or `"max_tokens"`. Check `stop_reason` first.
- The SDK strips unsupported constraints (`minimum`, `maxLength`, ...), moves
  them into the field description, and **validates the response client-side**
  against the original model. So a schema-valid reply can still raise a
  Pydantic `ValidationError`. That is a failure category for step 5.
- Supported: basic types, `enum`/`const`, `anyOf`/`allOf` (mostly), `$ref`/`$defs`,
  `default`, string formats incl. `date-time`, `date`, `email`, `uuid`; array
  `minItems` of 0 or 1 only; simple regex `pattern`s.
- Not supported (400 error): recursion, `oneOf`, `not`, numeric and string-length
  constraints, `additionalProperties` other than `false`.
- A `dict` field can only come back `{}`. Use a list of `{key, value}` items.
- Enum **capitalisation is not guaranteed** ("Sev2" for "sev2"), with no error:
  compare case-insensitively, or normalise before validating.
- Required properties come first in the output, then optional ones.
- Limits per request: 24 optional parameters, 16 parameters with union types
  (`X | None` counts), 20 strict tools. Each optional field roughly doubles part
  of the grammar; prefer required fields.
- First use of a schema compiles a grammar (extra latency); cached 24 h from
  last use. Changing only `name`/`description` doesn't recompile.
- Structured outputs add an injected system prompt (more input tokens), and
  changing the format invalidates the prompt cache.
- A field that asks for step-by-step reasoning can trigger a refusal
  (`reasoning_extraction`): ask for a short explanation instead, or let thinking
  do the reasoning (grammars don't apply to thinking blocks).
- Incompatible with citations and with assistant-message prefill. Works with
  batches (50% off), streaming and token counting.

## Results
_To fill in._
