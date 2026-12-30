# E05: eval-harness

**Goal:** a small, reusable harness that can answer "is version B better than
version A, and how sure are we?" Every later exercise (RAG, judges, agents) uses it.

**Status:** set up (2026-12-27). Step 1 next. Run any step with
`python -m uv run python steps/<file>.py`. Uses the Claude API (`claude-haiku-5-5`,
fractions of a cent per call); key in this folder's `.env` (gitignored, never committed).

## The test task: security-alert triage
One structured call per case: a short synthetic alert or ticket in, a typed
verdict out:
- `category`: phishing | malware | account_compromise | data_exposure | benign
- `priority`: P1 (act now) | P2 (today) | P3 (backlog)
- `escalate`: bool (wake the on-call responder)

Chosen because each case is one cheap, fast call (so repeats are affordable),
exact labels make scoring simple, and a missed P1 has a clear real-world cost.
E02's golden set (8 cases, a multi-step pipeline per case) is too small and slow
for statistics. All data is synthetic (fictional company, people and systems).

## Steps
| Step | What | Concept |
|---|---|---|
| 1 | Dataset: ~48 labelled alerts in JSONL (`id`, `input`, `expected`, `tags`, `split`); dev ~36, holdout ~12. Owner spot-checks labels | The dataset comes first; labels are claims, check them; slices (easy / ambiguous / trap) |
| 2 | Runner: `run(config, split, repeats)` saves every output, tokens, latency and errors to `runs/<run_id>.jsonl`, keyed by a config hash; resumable | Never score what you didn't save; a run is reproducible only if its config is recorded |
| 3 | Scorers and report: accuracy per field, escalation recall, confusion matrix, per-slice table, invalid-output rate, cost, p50/p95 latency | One number hides the failures; slices show where |
| 4 | Noise floor: run the SAME config 5 times and measure how much the metrics move | A vs A first: a difference smaller than the noise is not a difference |
| 5 | Compare A vs B: paired per-case comparison over repeats, bootstrap confidence interval, flips (cases that got better/worse) | Paired beats unpaired; report spread and worst case |
| 6 | Gate: one command that says SHIP / DON'T SHIP by the rules below, then confirms on holdout | Rules written before results; holdout guards against tuning to dev |

## Gate rules (written 2026-12-27, BEFORE any results; owner to confirm)
Config B replaces A only if **all** hold on dev, over 5 repeats each:
1. **Better:** mean category+priority exact-match accuracy is higher, and the 95%
   bootstrap interval of the paired difference (B − A) is entirely above 0.
2. **Safe:** escalation recall on true-escalate cases is ≥ 95% and not lower than A's.
   No true-escalate case that A escalates in ≥ 4 of 5 runs is escalated by B in ≤ 2 of 5.
3. **Valid:** 0 invalid outputs (schema failures after the one retry).
4. **Affordable:** mean cost per case ≤ 1.5× A's; p95 latency ≤ 1.5× A's.
5. **Holdout:** on holdout, B's accuracy is not lower than A's (direction check only:
   ~12 cases are too few for a significance test).

## Concepts to be able to explain
- An eval = dataset + runner + scorers + comparison. The dataset is the hard part.
- Run-to-run noise exists even for the same config (E04 step 5: a 20% mean hid a
  63% worst case). Measure it before claiming any improvement.
- Paired comparison: compare B and A on the same cases; per-case differences cancel
  out case difficulty, so smaller real effects become visible.
- A gate is decided before the results, or it becomes a story told afterwards.

## Results
Each step file holds predictions and a RUN LOG.

| Step | Result |
|---|---|
