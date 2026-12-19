# AI Engineering, Built in Public

Hands-on exercises in building reliable AI systems: retrieval, agents, LLM platform
and infra, all backed by evals.

Each exercise is small, runnable, and ends with a measured result. Write-ups are on
my blog: [sharmaakash.com/blogs](https://sharmaakash.com/blogs/)

Reference notes: [learnings/](learnings/) (e.g. [metrics for LLM applications](learnings/metrics-for-llm-apps.md))

Tools: [`tools/session_usage.py`](tools/session_usage.py) summarises token and
prompt-cache usage from a Claude Code session transcript.

## Exercises

| # | Exercise | Result | Write-up |
|---|---|---|---|
| E01-obs | [observe coding assistants](exercises/E01-obs/) | Planned: OpenTelemetry traces from Copilot and Claude Code | |
| E01 | [chat-cli](exercises/E01-chat-cli/) | In progress: hidden thinking was 43% of output tokens; a 50-token limit gave no answer at all; a 4-turn chat's input grew 55 → 2,105 tokens; time to first token ≈ 0.5s + hidden thinking; 77k input tokens added only 0.4s | |
| E02 | [pitch-pipeline](exercises/E02-pitch-pipeline/) | Steps 1-4 and 6 done (synthetic data; step 5 .pptx feedback open): messy prospect notes → reviewed pitch deck. The first eval said 80% hard-rule pass; reading the failures showed 100% (all 3 were the eval's own false alarms). A separate `coaching` field removed that class of error (assertions 94% → 97%), but the gate rejected it: with one run per config, one random miss in a shared step decided the result. Next fix is the measurement (repeats, shared upstream steps), not the prompt | |
| E03 | [bpe-tokenizer](exercises/E03-bpe-tokenizer/) | Steps 1-5 done: BPE trained from scratch (bytes, merges, encode/decode), then on a real book with a regex pre-split (held-out tokens/word 2.67 / 1.70 / 1.40 at vocab 500 / 2k / 8k), and on other text (JSON 1.31 chars/token, Hindi 0.39: byte-level). Text → IDs → text is always lossless; IDs → text → IDs is not (half characters, non-canonical IDs), which is where � in real output comes from. Step 6 (real tokenizer) next | |
| E04 | [sampling](exercises/E04-sampling/) | Planned: greedy, temperature, top-k, top-p on a local model | |
