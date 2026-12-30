# Instructions for AI assistants in this repo

This is a **public** learning repo: hands-on AI-engineering exercises, each small,
runnable, and ending in a measured result. The owner is learning, so the goal is
understanding, not just working code. Explain what you change and why.

## Confidentiality (read first)

This repo is public. It may be opened on a work machine, so:

- Never add employer code, data, names, internal systems, hostnames, tickets,
  customer details or anything copied from work material. Exercise content uses
  only **synthetic** data (made up or generated) with generic service names
  such as `checkout-api` or `payments-worker`.
- Never commit secrets. Keys live in each exercise's `.env` (gitignored); only
  `.env.example` is committed. Logs go to `logs/` (gitignored) and hold
  metadata only (tokens, latency, cost, stop reason), never prompt or answer text.
- Private notes go in `data/private/` (gitignored), not in tracked files.

## Layout

- Before working on an exercise, read its `CONTEXT.md` if it has one: the
  session-to-session handoff (state, open items, how the owner works).

- `exercises/E<NN>-<name>/`: one exercise each, its own `pyproject.toml` (uv),
  `.env.example`, `README.md` (goal, steps table, facts, results) and `steps/`.
- `learnings/`: reference pages that outlive one exercise.
- Run a step from its exercise folder: `python -m uv run python steps/<file>.py`.
  Python 3.12+. Default model: `claude-haiku-5-5` (cheap; override with
  `ANTHROPIC_MODEL` in `.env`).

## How a step file looks

1. A docstring: what the step shows, the `Run:` line, the doc facts it relies on
   (with the date they were checked), and the experiments with what to expect.
   For a surprising result, ask the reader to **predict first**.
2. Plain, top-to-bottom code. No framework. Comments explain *why*.
3. Every model call is logged (see E01's `steps/call_log.py`: copy it into the
   exercise's `steps/` when needed).
4. After a run, a `# RUN LOG` comment block at the end: date, model, SDK version,
   a results table, observations (what the numbers show, caveats, n), then the
   raw output pasted verbatim. Never invent numbers: the log holds only what a
   real run printed.

Then update the exercise README's steps table (status column) and results.

## API habits learned in E01 (apply everywhere)

- Find the answer by block type (`block.type == "text"`), never `content[0]`.
- Always check `stop_reason`. `max_tokens` cuts output silently; leave headroom,
  since hidden thinking counts against `max_tokens`.
- Prices change: keep them in one table with the date checked; an unknown price
  is `None`, not `0`.
- Prompt caching: put `cache_control` on the last block that stays identical
  across requests (e.g. the system prompt), not on the varying question.
- Verify API facts against the official docs before relying on them
  (https://platform.claude.com/docs). Say when something is undocumented.

## Writing style

Plain English, short sentences, no filler. Tables for results. Name units.
Numbers with their source (a run, or a doc and its date).
