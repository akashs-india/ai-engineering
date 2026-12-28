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
| E01-obs | [observe coding assistants](exercises/E01-obs/) | Moved to someday (low priority; E17 covers OpenTelemetry): traces from Copilot and Claude Code | |
| E01 | [chat-cli](exercises/E01-chat-cli/) | Done (Claude API only): hidden thinking was 43% of output tokens; a 50-token limit gave no answer at all; a 4-turn chat's input grew 55 → 2,105 tokens; time to first token ≈ 0.5s + hidden thinking; 77k input tokens added only 0.4s | |
| E02 | [pitch-pipeline](exercises/E02-pitch-pipeline/) | Done on synthetic data (steps 1-4 and 6; step 5 .pptx feedback dropped as low priority): messy prospect notes → reviewed pitch deck. The first eval said 80% hard-rule pass; reading the failures showed 100% (all 3 were the eval's own false alarms). A separate `coaching` field removed that class of error (assertions 94% → 97%), but the gate rejected it: with one run per config, one random miss in a shared step decided the result. Next fix is the measurement (repeats, shared upstream steps), not the prompt | |
| E03 | [bpe-tokenizer](exercises/E03-bpe-tokenizer/) | Done: BPE trained from scratch (bytes, merges, encode/decode), then on a real book with a regex pre-split, then compared with GPT-4/GPT-4o tokenizers. Text → IDs → text is lossless; IDs → text → IDs is not (that's where � comes from). Price follows training data: same Hindi message costs 8.3x / 3.5x / 1.0x English with ours / GPT-4 / GPT-4o; JSON is the priciest ASCII text in all three | |
| E04 | [sampling](exercises/E04-sampling/) | Done on Qwen2.5-0.5B (CPU): logits → softmax → temperature → top-k/top-p, all by hand. ' Paris' is only 30% for a raw prompt (99% in chat format); greedy loops at 300 tokens (34% repeated 4-grams); top-p 0.9 after T 1.5 keeps 4,600+ tokens (word salad) while top-k 20 stays readable; variety and junk rise together. Prefill ~50x cheaper per token than decode; no KV cache = 11.7x slower for 50 tokens | |
