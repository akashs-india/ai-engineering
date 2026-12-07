# E02 handoff context

Read this and the repo's `.github/copilot-instructions.md` before working on E02,
so a new session (or another machine) can pick up without earlier chats.

## Where things stand (2026-12-05)
- E02 was re-scoped from incident extraction to a **cybersecurity sales pitch
  pipeline**: the owner's real problem, used to learn E02's concepts. The plan,
  steps and data are in `README.md`; the design is in the doc linked there.
- Synthetic data is done (`data/synthetic/`). Next: step 1, `steps/01_extract.py`.
- The requirement owner sync is pending. Expected real data: past pitches with the
  sales team's first draft, the sales head's version after feedback, and maybe the
  data the team had. Open questions for them are in the design doc.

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

