# E02 handoff context

Read this and the repo's `.github/copilot-instructions.md` before working on E02,
so a new session (or another machine) can pick up without earlier chats.

## Where things stand (2026-12-05)
- E02 was re-scoped from incident extraction to a **cybersecurity sales pitch
  pipeline**: the owner's real problem, used to learn E02's concepts. The plan,
  steps and data are in `README.md`; the design is in the doc linked there.
- Steps 1-4 done (2026-12-06): extract, generate (cached prefix), review + revise
  (calibrated), eval runner. Modules: data_io, models, llm, checks, pipeline,
  evaluate. Next: config v2 = a separate `coaching` field on Slide (speaker notes
  mixed spoken text with rep coaching, causing every false alarm so far), then
  step 5 (feedback) and step 6 (compare configs with the gate).
- 2026-12-07: owner walked through the built pipeline (trace of eval case g03
  station by station, the module layers, then the code of models, llm, pipeline,
  checks and evaluate), plus parts of the code in the editor. Walkthrough page:
  https://claude.ai/artifact/P9gcoYM77nNuYfmve5pHxT (synthetic data only). Understanding of
  steps 1-4 is done; the code is not yet committed. Still open: the prediction
  blanks in the RUN LOGs, the holdout run, config v2, steps 5-6.
- Learning plan agreed 2026-12-08: finish E02's learning core (config v2 + step 6)
  BEFORE E03. After that, E03 (tokenizer) and E02 step 5 (.pptx + feedback)
  run in parallel. Decided 2026-12-10: no real data is coming for now, so ALL of
  E02 is finished on synthetic data, with our own simple .pptx layout. Blog candidate: "my eval said 80%, the truth was 100%" + the
  v1 → v2 result.

## Done 2026-12-11/12: config v2 + step 6
- `pipeline.CONFIGS` holds v1 and v2 side by side (config = data; a name picks it, like a
  feature flag). `04_eval.py --config`, eval loop in `evaluate.run_eval`, gate in `06_compare.py`.
- Gate (approved before any run) REJECTED v2 on dev: hard pass 80% vs 100%, facts 14/15 vs 15/15,
  both on g04; holdout not run. Failures read: g04 began with extract missing SOC 2 (1 of 3 runs,
  shared stage); one real v2 problem (a fact moved into coaching). Owner decision 2026-12-12: REJECT
  stands, no v3 or re-run; next step worth doing would be 10-20 repeats per case, shared extract.
- Write-up doc: https://claude.ai/artifact/Q2mX9pmXaP58buNvC5JfXx
- Committed 2026-12-12. PREDICT blanks in RUN LOGs 0b, 01-04 marked "not recorded before the run"
  (not back-filled). Still open: step 5 (.pptx + feedback), in parallel with E03.

## Next session plan (config v2 + step 6) [DONE, kept for history]
1. Config v2 = `coaching: str` on `Slide` (private notes for the rep; never
   shown or said). Places that change together:
   - `models.py` Slide (+ field description: what goes in speaker_notes vs coaching)
   - `pipeline.py` GENERATE_INSTRUCTIONS (where coaching goes) and
     REVIEW_INSTRUCTIONS (H9/H2 wording that today excuses coaching in notes)
   - `evaluate.py` deck_text (line ~16): assertions read title + bullets +
     speaker_notes, never coaching
   - `checks.py` already reads slide text only: no change expected
   Design point to decide first: v1 and v2 must BOTH be runnable for a fair
   comparison (same day, same cases). So the config selects the schema and
   prompts (e.g. `run(notes, label, config=...)` with DeckV1/DeckV2), instead of
   editing v1 in place. Re-run v1 rather than reuse the 2026-12-06 file.
2. `steps/06_compare.py`: run champion (v1) and challenger (v2) on dev, table of
   metric deltas per case, then the gate: holdout run for the challenger, rules
   written BEFORE looking (e.g. hard pass not lower, assertions not lower, cost
   ≤ +20%). Print PROMOTE / REJECT; a person approves.
3. Fill the PREDICT blanks in RUN LOGs (0b, 01-04); update the E02 line in the
   root README with the measured result.
Remember n=5 dev / 3 holdout: a difference of one case is 20-33 points.

- No real data (2026-12-10): E02 is completed on synthetic data. If real past
  pitches ever arrive, they go in gitignored `data/private/` (PITCH_DATA_DIR) and
  the same eval reruns on them. Known synthetic weak spots: we wrote the labels
  ourselves (step 3 found errors in 2 finals), notes are tidier than real ones,
  and n=8 is small.

## Decisions so far
- Fixed chain (extract → generate → review → revise) plus a capped revise loop;
  no free-roaming agent.
- Every slide carries `sources` (catalog proof-point ids, case-study ids, or
  `notes`), so grounding can be checked by code.
- Reviewer = code checks for mechanical rules + an LLM rubric for judgement rules,
  calibrated against the sales head's ratings before it is trusted.
- Workflow improvement = champion/challenger on the golden set; the improver may
  never edit the golden set, the rubric or the gate. A person approves promotion.
- Human feedback: comments and direct edits (in PowerPoint, re-imported and
  diffed). It revises the current deck at once, with edited text locked and hard
  rules still checked (overrides need a reason and are logged). Every event is
  logged; it changes future decks only via the improvement loop and the gate. A
  per-comment "apply to future pitches" tick box sends it to a rules queue.
- Hosting: prototype locally now. Pilot = a local tool per user + a PRIVATE company
  git repo as the shared store (configs and golden set change by pull request, the
  golden-set eval is a required check, promotion = approved merge; decks as JSON
  versions; feedback as append-only files per person per day; .pptx never
  committed). Internal hosting only if users grow, access must differ per account,
  or retention/deletion rules apply. Security team to confirm.
- Confidential data never enters this public repo: `data/private/` is gitignored.

## Lessons from E01 that apply
| Lesson | Here |
|---|---|
| Hidden thinking counts against `max_tokens` | Decks are long: leave headroom, check `stop_reason` on every call |
| Find text by block type, never `content[0]` | Thinking blocks come first |
| Cache the stable prefix with an explicit breakpoint | Catalog + rules + example decks are identical for every prospect; the notes vary |
| Output dominates cost once input is cached | Cost per deck is mostly the deck itself plus revisions |
| Log metadata for every call | Eval needs cost and latency per deck: copy E01's `call_log.py` |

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

