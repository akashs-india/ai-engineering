# E02: structured-extraction

**Goal:** turn messy text into typed, validated data, and measure how often it
works. This is the first exercise with an **eval**: a dataset, a runner and a
success-rate metric. Every later exercise reuses that habit.

**Status:** planned (Stage 1, after E01).

## The task
Extract an `Incident` record from messy, synthetic on-call notes (chat
fragments, half sentences, mixed time zones):

```python
class Incident(BaseModel):
    title: str
    severity: Literal["sev1", "sev2", "sev3", "sev4"]
    service: str
    started_at: datetime        # normalised to UTC
    detected_by: Literal["alert", "customer", "engineer", "unknown"]
    suspected_causes: list[str]
    customer_impact: bool
    next_steps: list[str]
```

All data is **synthetic**: generated or hand-written, never real incidents.

## Steps
| Step | What | Concept |
|---|---|---|
| 1 | Write 50 synthetic notes + the expected `Incident` for each (`data/golden.jsonl`). Write 10 by hand first | The dataset comes before the code |
| 2 | Prompt-only extraction ("reply in JSON"), parse with `json.loads` + Pydantic | Baseline: how often does free-form JSON break? |
| 3 | Structured outputs: `client.messages.parse(output_format=Incident)` (sends `output_config.format`) | Constrained decoding: always-valid JSON |
| 4 | Validation beyond the schema (UTC, severity rules) and retry with the error message fed back | Schema-valid is not the same as correct |
| 5 | The eval runner: field-level accuracy, whole-record exact match, failure categories, cost and latency per record | Your first eval harness (grows into E05) |
| 6 | Compare: prompt-only vs structured outputs vs + retry, and Haiku vs a bigger model | Every claim needs a number |

## Facts to know (Claude docs, checked 2026-11-28)
- `output_config.format` with `type: "json_schema"`; Python helper
  `client.messages.parse(..., output_format=Model)` returns `response.parsed_output`.
- Valid JSON is guaranteed **except** on `stop_reason: "refusal"` or
  `"max_tokens"` (output cut off), so always check `stop_reason`.
- Not supported in the schema: `minimum`/`maximum`, `minLength`/`maxLength`,
  `oneOf`, recursion. The SDK moves those constraints into descriptions and
  validates them client-side.
- `additionalProperties` must be `false`; a `dict` field can only come back `{}`
  (use a list of key/value items instead).
- Enum capitalisation isn't guaranteed: compare case-insensitively.
- First use of a schema adds grammar-compile latency; compiled grammars are
  cached for 24 hours. The format instructions add input tokens, and changing the
  schema invalidates the prompt cache.
- Required properties come first in the output, then optional ones.

## Results
_To fill in._
