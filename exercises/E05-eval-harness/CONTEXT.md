# E05 handoff context

Read this, the repo's `.github/copilot-instructions.md` and this folder's
`README.md` before working on E05, so a new session (or another machine) can pick
up without earlier chats.

## How the owner works (keep doing this)
- The owner is learning: **teach as you go**. Before each step, explain the
  concept, then ask the owner to **PREDICT** the result. Then build, run, and
  compare the results with the prediction.
- Record predictions **verbatim** in the step file's docstring (`PREDICT FIRST`).
  If the owner skips one, log "not answered". If the owner saw the answer before
  predicting, note it and don't count it.
- Every step file ends with a **RUN LOG**: the real numbers, a prediction-vs-result
  table, and observations. Then update the README results row, the README's
  "Learned so far" bullets, and the topic cheat sheet in `learnings/` (the
  owner wants revision material: wrong predictions are the best of it).
- **Gate rules are written before any results** and confirmed by the owner.
- Synthetic data only. Never commit `.env` or anything in `data/private/`.
- **Commit or push only when the owner asks.** One branch per exercise
  (`e05-eval-harness`), fast-forward merged into `main` when the exercise is done.
- Run a step: `python -m uv run python steps/<file>.py` from this folder.
- Windows consoles: call `sys.stdout.reconfigure(encoding="utf-8")` in scripts
  that print non-ASCII.

## Where things stand (2026-12-29)
- Stage 1 is closed: E01 (Claude API only), E02, E03 and E04 are done. E01-obs,
  E01's second provider and E02 step 5 were moved to the owner's private
  someday list. Cheat sheets: `learnings/tokenization.md`, `learnings/sampling.md`.
- E05 is **set up, no steps built yet**: README with the 6-step plan, draft gate
  rules, `pyproject.toml` (anthropic, pydantic, python-dotenv), `steps/call_log.py`
  copied from E02 (prices checked 2026-11-27). A `.env` with the API key is needed
  in this folder: copy it from E02's `.env` (gitignored).
- **Test task:** security-alert triage (`category`, `priority`, `escalate`), one
  structured call per case. Chosen over E02's golden set, which has 8 cases and a
  multi-step pipeline per case: too few and too slow for repeats and statistics.

## Open, in order
1. **Owner to confirm the gate rules** in the README (rule 2's thresholds are the
   most arguable: escalation recall >= 95%, and "A escalates in >= 4 of 5 runs,
   B in <= 2 of 5" counts as a regression). The owner asked what rule 1 means and
   got it explained: exact match = both fields right; paired difference = B minus
   A per case, averaged; bootstrap = resample the cases with replacement 10,000
   times and take the middle 95% of the mean differences; "entirely above 0" =
   B still wins on a different draw of cases.
2. **Step 1 prediction** (not yet asked): "in a 10-case spot check of my labels,
   how many will you disagree with?"
3. **Step 1 build:** ~48 synthetic alerts in `data/alerts.jsonl` (`id`, `input`,
   `expected`, `tags` easy/ambiguous/trap, `split` dev ~36 / holdout ~12). Claude
   writes the labels and the owner spot-checks 10.
4. Steps 2-6 as in the README. Reuse E02's `llm.py` pattern for structured calls
   (grammar + client-side validation + one retry), and E01 step 5b's permutation
   test idea alongside the bootstrap.

## Plan for a study day (agreed 2026-12-27, ~7 hours)
E05 complete (steps 1-6, RUN LOGs, `learnings/evals.md` cheat sheet), then start
E06 by hand-writing the first 25 of 50-100 golden Q&A pairs (the plan says golden
set before RAG), then a deep read (e.g. Hamel Husain, "Your AI Product Needs
Evals") and the weekly LOG entry. If short on time, cut E06, not E05's repeats.

## Lessons this exercise builds on
- E02: one run per config decides nothing (the gate rejected v2 on one case).
- E04 step 5: sampling gives a distribution; a 20% mean hid a 63% worst case.
  Evaluate on many samples at the real output length; report spread and worst case.
- E01 step 5b: 20 runs per setting + a permutation test.

## Elsewhere (not E05)
- Owner's private plan folder (next to the repo, not on GitHub) has PLAN, LOG,
  SOMEDAY and a printable revision guide that covers only E01-E02: offer to add
  E03 and E04 chapters from the two cheat sheets.
- Weekly LOG entries are behind.
