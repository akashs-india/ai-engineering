# E01: chat-cli

**Goal:** understand what an LLM API call really is (messages, tokens, thinking,
stop reasons, cost, latency) by building a chat CLI on the raw API, without a
framework.

**Status:** done (2026-12-27) on the Claude API (`claude-haiku-5-5`): steps 1, 4-8b.
The second provider (Foundry, steps 1b and 3) was dropped as low priority: the
concepts were covered on one API, and `providers.py` stays as written, untested.

## Steps

| Step | File | What it shows | Status |
|---|---|---|---|
| 1 | [`steps/01_first_call.py`](steps/01_first_call.py) | One raw call: response fields, hidden thinking, truncation | ✅ |
| 1b | [`steps/01b_first_call_foundry.py`](steps/01b_first_call_foundry.py) | The same call on Foundry (OpenAI-style API, Entra ID auth) | skipped |
| 2 | [`steps/providers.py`](steps/providers.py) | A provider-neutral interface (Claude + Foundry): normalised stop reasons and token counts | written, untested on Foundry |
| 3 | [`steps/03_compare_providers.py`](steps/03_compare_providers.py) | The same chat on every provider; runs Claude now, Foundry after Dec 6 | skipped |
| 4 | [`steps/04_multi_turn.py`](steps/04_multi_turn.py) | Multi-turn chat: the history is resent, input grows | ✅ |
| 5 | [`steps/05_streaming.py`](steps/05_streaming.py) | Streaming, time to first token, prefill vs decode | ✅ |
| 5b | [`steps/05b_display_experiment.py`](steps/05b_display_experiment.py) | Does summarized thinking change thinking tokens or latency? 20 runs per setting, permutation test | ✅ |
| 5c | [`steps/05c_summary_as_input.py`](steps/05c_summary_as_input.py) | Is the thinking summary counted as input on the next turn? (No: 10 of 10 chats) | ✅ |
| 6 | [`steps/06_call_log.py`](steps/06_call_log.py) + [`call_log.py`](steps/call_log.py) | Per-call JSONL log and summary: tokens, latency, cost, stop reasons | ✅ |
| 7 | [`steps/07_retries.py`](steps/07_retries.py) | Retries, timeouts, rate limits (a local fake server fails on purpose) | done: retries hidden from caller; timeout is per attempt; mid-stream errors not retried; output tokens/min is the tightest limit |
| 8 | [`steps/08_prompt_caching.py`](steps/08_prompt_caching.py) | Prompt caching: write vs read, what breaks it, multi-turn | done: reads cut input cost 90%; automatic caching misses a new question on the same system prompt; an explicit system breakpoint fixes it |
| 8b | [`steps/08b_breakpoints.py`](steps/08b_breakpoints.py) | Explicit breakpoints: what each one buys; does a hit on the last one keep earlier entries alive? | done: new chats read the shared prefix; hits at the last breakpoint kept the shared entry alive past 5 min (control expired) |

Each step file ends with a **RUN LOG** comment block: the measured results, what
they showed, and the raw output.

## How to run

```
cp .env.example .env     # add ANTHROPIC_API_KEY
python -m uv run python steps/01_first_call.py
```

## Results so far

| Finding | Evidence |
|---|---|
| Thinking is hidden but billed | Empty thinking text plus a signature; 122 of 286 output tokens were thinking (43%) |
| A small `max_tokens` fails silently | `max_tokens=50`: all 50 tokens went to thinking, there was no text block, and the call still "succeeded" |
| Summarised thinking ≠ billed thinking | 243 thinking tokens billed for a shorter visible summary |
| History is resent every turn | Input per turn: 55 → 1,372 → 1,984 → 2,105, each time the previous input + output + new message |
| Earlier thinking is resent too | Turn 2 input includes turn 1's 561 thinking tokens |
| Thinking is adaptive | 561 thinking tokens on a diagnosis, 0 on a summary |
| Output speed | About 125-210 tokens/s; short answers are dominated by fixed overhead |
| Time to first token = overhead + thinking | ~0.5s fixed + thinking tokens ÷ ~200 tok/s (216 thinking tokens → 1.81s) |
| Summarised thinking delays the answer | First answer word at 3.34s vs 1.81s with thinking omitted |
| Input is cheap in time, not money | 77k input tokens added only ~0.4s (prefill ~150k tok/s vs decode ~200 tok/s) |
| Truncation can look valid | `max_tokens=60` with 0 thinking returned a cut-off answer; only `stop_reason` shows it |
| Cost | About $0.0004 for step 1's three calls; $0.0018 for a 4-turn chat; ~$0.00014 per short call |

## What I learned
- Check `stop_reason` and find the answer by **block type**, never `content[0]`.
- Leave `max_tokens` headroom for thinking.
- Append the assistant's content **unchanged**, thinking blocks included.
- In multi-turn chats input cost overtakes output cost quickly, and long answers
  make every later turn more expensive.
- Treat an empty config value as missing (`os.environ.get(...) or default`).
- Keep thinking omitted unless users read it; it gets the answer to them fastest.
- Log every call as metadata (no content); unknown prices are `None`, not `0`.
