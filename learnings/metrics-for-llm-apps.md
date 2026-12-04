# Metrics for LLM applications

A reference page, not a daily note. Three tiers:

1. **User-experience metrics:** what users feel. Put these on the main dashboard.
2. **Cost and profitability metrics:** what it costs and whether it pays.
3. **Diagnostic metrics:** what you dig into when tier 1 or 2 looks bad.

Then a **symptom → where to look** map that connects them, and the fields every call
should log so all of this can be computed later.

Numbers marked *measured* come from my own E01 runs (`claude-haiku-5-5`, Nov 2026).
They illustrate scale; they are not benchmarks.

---

## The one rule

**Report per completed task, not per call.** An agent that is cheap per call can be
expensive per task, and fast calls can still add up to a slow answer. Tie every call
to a request/task ID so you can roll up.

---

## Tier 1: User-experience metrics

*Does it feel fast, does it work, and do people actually use what it produces?*

### Speed (what users wait for)

| Metric | Definition | Why it matters |
|---|---|---|
| **Time to first token (TTFT)** | Request sent → first answer text visible | The "does it feel fast" metric for streaming UIs |
| **Total latency** (p50 / p95 / p99) | Request sent → answer complete | Percentiles, not averages: the slow tail is what users remember |
| **Time to completed task** | User request → final result (all model calls, tool calls, retries) | For agents, the only latency users actually experience |

*Measured:* TTFT ≈ ~0.5 s fixed overhead + thinking time (thinking at ~200 tokens/s).
Showing a thinking summary delayed the first answer word by ~0.9 s (20 runs each).

### Did it work?

| Metric | Definition | Why it matters |
|---|---|---|
| **Task success rate** | Tasks that reached a correct/accepted result ÷ all tasks | The headline metric for agents |
| **Visible failure rate** | Errors, timeouts or empty answers users actually saw | Different from API error rate: retries hide some failures |
| **Truncation rate** | Answers stopped by the token limit (`max_tokens` / `length`) | A cut-off answer looks complete to users |
| **Refusal rate** | Answers the model declined (`refusal`, content filter) | Too high = users blocked on legitimate work |
| **Quality score (online evals)** | A judge model or rubric scores a daily sample of real traffic | Catches quality drops that latency charts never show |

### Do people use it? (the most valuable signals)

| Metric | Definition | Example |
|---|---|---|
| **Acceptance rate** | Suggestions kept ÷ suggestions shown | Copilot's best-known metric: completion acceptance rate |
| **Edit distance** | How much users change an AI draft before using it | A generated handoff note sent nearly as-is = good; fully rewritten = not |
| **Regenerate / retry rate** | Users asking again for the same thing | A direct "that wasn't good enough" signal |
| **Explicit feedback** | Thumbs up/down, ratings, comments | Sparse and biased, but specific |
| **Turns to resolution** | Back-and-forths before the user got what they needed | More turns = more friction (and more cost) |
| **Abandonment** | Sessions ended before a result | Often the silent failure mode |
| **Adoption and retention** | Active users, returning users | Whether it's worth anything at all |

---

## Tier 2: Cost and profitability metrics

*What does it cost, what drives that, and does the value cover it?*

### Usage and cost

| Metric | Definition | Notes |
|---|---|---|
| **Tokens by type** | Uncached input, cache write, cache read, output, thinking/reasoning | Each has a different price; thinking is billed as output |
| **Cost per call** | Tokens × a *dated* price table | *Measured:* ~$0.00014 for a short call ≈ $140 per million calls |
| **Cost per request / task** | Sum over all calls for one user request | The number that matters for agents |
| **Cost per successful task** | Total cost ÷ successful tasks | Failed tasks still cost money; this exposes it |
| **Cost per user / feature / team / day** | Roll-ups for budgets and attribution | Needs user/feature tags on every call |
| **Model calls per request** | How many model calls one user request triggers | *Measured:* a Claude Code session averaged ~2.8 model calls per answer |
| **Cache hit rate** | Cache-read tokens ÷ total prompt tokens | Biggest cost lever for chats and agents. *Measured:* 95% in a long Claude Code session |
| **Wasted tokens** | Tokens spent on calls that failed, were truncated or retried | Pure waste; usually invisible without tracking |
| **Routing mix and escalation rate** | Share of traffic on small vs large models; how often small hands off to large | Cost vs quality trade-off |

### Profitability (for a product)

| Metric | Definition | Notes |
|---|---|---|
| **Gross margin per feature** | (Revenue attributed to the feature − its model + infra cost) ÷ revenue | Needs cost attribution per feature |
| **Cost per user vs revenue per user** | Especially for flat subscriptions | Heavy users can cost more than they pay; that's why products move to usage-based credits (Copilot did) |
| **Cost per unit of value** | Cost per resolved ticket, per accepted suggestion, per completed handoff | Ties spend to outcomes instead of tokens |

**Context: how providers make money.** Analyst estimates (not company disclosures)
put model providers' margins on *paid API traffic* well above zero, from roughly 35%
to over 80% depending on the source and definition. Companies can still lose money
overall because training, research, free users and subsidised subscriptions sit on
top. What drives a provider's cost per request: GPU utilisation and batching, prefill
vs decode (why output costs ~5× input), caching (why cache reads are cheap), long
contexts (KV-cache memory; why >100k-token prompts cost more). Designing to their
pricing (stable prefixes, batch jobs for offline work) lowers your bill because it
lowers their cost.

---

## Tier 3: Diagnostic metrics (dig in when tier 1 or 2 looks bad)

*Why is it slow, wrong or expensive?*

### Latency breakdown

| Metric | What it isolates |
|---|---|
| **Fixed overhead** (network, queueing) | TTFT of a tiny request with no thinking. *Measured:* ~0.5 s |
| **Thinking tokens per call** | Hidden reasoning time before the first word |
| **Input size and prefill time** | Usually small: *measured* ~0.4 s extra for 77k input tokens |
| **Output tokens and output speed** | *Measured:* ~200 tokens/s; long answers = long waits |
| **Tool call latency** (per tool) | Slow search, slow APIs |
| **Retry count and backoff time** | SDK retries are invisible: two failures + a success look like one slow call |
| **Queue / rate-limit wait** | Time spent waiting for capacity |

### Agent behaviour

| Metric | What it reveals |
|---|---|
| **Steps per task** (p50 / p95) | How hard the agent works; many steps = unclear instructions or weak tools |
| **Steps to success vs steps to failure** | Failures usually take *more* steps: the agent flails |
| **Step-budget hit rate** | How often the agent hit the maximum steps |
| **Tool calls per task, by tool** | Which tools do the work; which get called pointlessly |
| **Tool error rate** | Broken or unhelpful tools |
| **Repeated identical calls** | Loop detection (same tool, same arguments) |
| **Parallel tool calls per step** | Good: fewer round trips |
| **Sub-agent calls per task** | Hidden fan-out |
| **Context size per step, compaction events** | How fast history grows; when the agent ran out of room |
| **Human-intervention rate** | How often a person had to approve, correct or take over |

### Model behaviour

| Metric | What it reveals |
|---|---|
| **Stop-reason distribution** | `end_turn` vs `max_tokens` vs `refusal` vs `tool_use` |
| **Thinking share of output** | *Measured:* 0 to 561 thinking tokens on similar questions; 156–400 on 60 identical ones |
| **Answer length over time** | A sudden shift usually means a prompt or model change |
| **Structured-output failure rate** | Responses that fail to parse or validate (E02) |

### Retrieval (RAG)

| Metric | What it reveals |
|---|---|
| **Empty-retrieval rate** | Searches that found nothing relevant |
| **Retrieval recall@k** (on a golden set) | Did the right document come back? |
| **Citation coverage / groundedness** | How much of the answer is supported by retrieved sources |

### Reliability and capacity

| Metric | What it reveals |
|---|---|
| **Error rate by type** | 429 rate limit, 529 overloaded, 5xx, timeouts, 400 bad request |
| **Retry rate and provider fallback rate** | Hidden instability |
| **Rate-limit headroom** | Remaining requests/tokens from the `anthropic-ratelimit-*` headers |
| **Cache miss reasons** | Prefix changed? Idle gap longer than the cache lifetime? Below the minimum size? |

### Safety and security

| Metric | What it reveals |
|---|---|
| **Prompt-injection detections** | Attacks via documents or tool output |
| **Content-filter triggers** | Foundry reports these per response |
| **PII redactions** | Sensitive data flowing through |
| **Tool permission denials** | The agent trying things it shouldn't |

### Change tracking (makes everything else useful)

| Field | Why |
|---|---|
| **Prompt version** | Most regressions come from a prompt edit |
| **Model version (requested and resolved)** | Aliases resolve to new models silently |
| **Config version** (effort, thinking display, tools) | Settings change behaviour and break caches |

Split any metric "before vs after" a version change to find the cause.

---

## Symptom → where to look

| Symptom (tier 1 or 2) | Check first (tier 3) |
|---|---|
| **First word is slow** | Thinking tokens → retries → queue/rate-limit wait → input size (rarely the cause) |
| **Whole answer is slow** | Output length → steps per task → tool latency → retries |
| **Answers cut off or empty** | Stop reasons (`max_tokens`) → thinking tokens vs `max_tokens` budget |
| **Answers are wrong** | Retrieval recall / empty retrievals → prompt version change → model version change → online eval scores by topic |
| **Users rewrite or regenerate a lot** | Edit distance by feature → online evals → answer length and format drift |
| **Agent fails tasks** | Steps to failure → tool error rate → repeated calls (loops) → step-budget hits → context size / compaction |
| **Cost went up** | Model calls per request → cache hit rate → context growth per step → routing mix → answer length → wasted tokens |
| **Cache hit rate dropped** | Prefix changes (timestamps, tool order, prompt edits) → idle gaps vs cache lifetime → config changes (effort, thinking) |
| **Errors spiked** | Error type split (429 vs 529 vs 5xx vs timeout) → rate-limit headroom → provider status |
| **Cost per user too high** | Heavy-user distribution → turns per session → calls per request → cache hit rate |

---

## What to log on every call

Without these fields, most of the metrics above can't be computed later.

| Field | Used for |
|---|---|
| `trace_id` / `task_id`, `step` | Roll-ups per request/task, steps per task |
| `user_id` / `feature` / `team` (or hashed) | Cost attribution |
| `request_model`, `response_model` | Model change tracking |
| `prompt_version`, config (effort, thinking display) | Regression analysis |
| Tokens: uncached input, cache read, cache write, output, thinking | Cost, cache hit rate, thinking share |
| `ttft_s`, `latency_s` | Speed |
| `stop_reason` | Truncation, refusal rate |
| `cost_usd` (at log time, dated price table; unknown = null) | Cost; never let unknown look free |
| `error`, `status_code`, `request_id`, retry count | Reliability, support tickets |
| Tool name, tool latency, tool error (for tool calls) | Agent diagnostics |

Metadata only by default, no prompt or answer text: logs get copied and kept. My E01
`call_log.py` logs most of these; `task_id`, `step`, `prompt_version` and retry count
come in E10/E17. The standard names are the **OpenTelemetry GenAI semantic
conventions** (`gen_ai.*`), which Copilot and Claude Code already export.

---

## Where each tier gets built in this repo

| Exercise | Metrics |
|---|---|
| E01 (done) | Per-call tokens, TTFT, latency, cost, stop reasons, thinking, cache fields |
| E01-obs | Model calls per request, tool calls, cache hit rate, TTFT, read from Copilot/Claude Code traces |
| E02 | Structured-output failure rate, extraction accuracy |
| E05, E08 | Online evals, judge agreement |
| E06, E07 | Retrieval recall, empty retrievals, groundedness |
| E10, E14 | Steps per task, task success, cost per successful task, loops, step budgets |
| E16, E17 | Cost attribution, routing mix, fallbacks, dashboards via OpenTelemetry |
| E19 | Prompt-injection attack success rate |
