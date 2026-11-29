"""Step 5: streaming, and measuring time to first token (TTFT) separately from total time.

Run:  python -m uv run python steps/05_streaming.py

Streaming doesn't change cost; it changes when you see the first words.
The server sends server-sent events (SSE) as the model generates.
"""

import os
import time

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

client = Anthropic()
MODEL = os.environ.get("ANTHROPIC_MODEL") or "claude-haiku-5-5"

SYSTEM = "You are a concise assistant for on-call engineers."
QUESTION = "Explain prompt caching to an on-call engineer in about 120 words."

results = []


def stream_once(label: str, system: str, question: str, display: str | None = None,
                max_tokens: int = 2000, show: bool = True) -> None:
    extra = {"thinking": {"type": "adaptive", "display": display}} if display else {}

    start = time.perf_counter()
    first_event = first_thinking_text = first_text = None
    event_counts: dict[str, int] = {}

    with client.messages.stream(
        model=MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": question}],
        **extra,
    ) as stream:
        for event in stream:
            now = time.perf_counter() - start
            if first_event is None:
                first_event = now  # usually message_start: the server has begun
            event_counts[event.type] = event_counts.get(event.type, 0) + 1

            # Raw SSE events: content_block_delta carries the text as it's generated.
            if event.type == "content_block_delta":
                if event.delta.type == "thinking_delta" and event.delta.thinking:
                    if first_thinking_text is None:
                        first_thinking_text = now
                        if show:
                            print("[thinking] ", end="", flush=True)
                    if show:
                        print(event.delta.thinking, end="", flush=True)
                elif event.delta.type == "text_delta":
                    if first_text is None:
                        first_text = now
                        if show:
                            print("\n[answer] ", end="", flush=True)
                    if show:
                        print(event.delta.text, end="", flush=True)

        final = stream.get_final_message()  # the SDK reassembles the full message
    total = time.perf_counter() - start

    usage = final.usage
    thinking = getattr(usage.output_tokens_details, "thinking_tokens", 0) or 0
    # Decode speed: all output tokens (thinking included) over the time after the
    # first event, since thinking tokens are generated even when not shown.
    decode_tps = usage.output_tokens / (total - first_event) if total > first_event else 0
    results.append({
        "label": label, "input": usage.input_tokens, "output": usage.output_tokens,
        "thinking": thinking, "first_event": first_event, "first_text": first_text,
        "total": total, "tps": decode_tps, "stop": final.stop_reason,
    })
    if show:
        print()
    print(f"  [{label}] events: {event_counts}")


# 1) Default display (thinking omitted): you wait through the hidden thinking
#    before the first answer token arrives.
print("=== 1) default display ===")
stream_once("default", SYSTEM, QUESTION)

# 2) Summarized thinking: thinking text starts streaming early, but the answer
#    still waits for it. Compare first event vs first answer token.
print("\n=== 2) display=summarized ===")
stream_once("summarized", SYSTEM, QUESTION, display="summarized")

# 3) Does TTFT grow with input length? Pad the system prompt to about 1k, 10k
#    and 50k tokens and ask for a tiny answer, so only prefill differs.
#    (About $0.006 in total at Haiku prices. No caching, so each is a full prefill.)
RUNBOOK_LINE = (
    "Runbook note: when an alert fires, check recent deploys, config changes, "
    "dependency health, error rates, saturation, and the on-call handoff log. "
)  # roughly 30 tokens
print("\n=== 3) TTFT vs input length (answers hidden) ===")
for repeats in (30, 330, 1650):  # about 1k, 10k, 50k tokens
    padded = SYSTEM + "\n\n" + RUNBOOK_LINE * repeats
    stream_once(f"input~{repeats * 30:,}", padded,
                "Reply with exactly the word OK.", max_tokens=200, show=False)

print("\n| run | input | output (thinking) | first event | first answer token | total | out tok/s | stop |")
print("|---|---|---|---|---|---|---|---|")
for r in results:
    first_text = f"{r['first_text']:.2f}s" if r["first_text"] is not None else "none"
    print(f"| {r['label']} | {r['input']:,} | {r['output']} ({r['thinking']}) | "
          f"{r['first_event']:.2f}s | {first_text} | {r['total']:.2f}s | {r['tps']:.0f} | {r['stop']} |")


# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-11-28, claude-haiku-5-5
#
# | run          | input  | output (thinking) | first event | first answer token | total | out tok/s |
# |--------------|--------|-------------------|-------------|--------------------|-------|-----------|
# | default      |     48 | 498 (216)         | 0.81s       | 1.81s              | 3.25s | 204       |
# | summarized   |     48 | 648 (394)         | 0.44s       | 3.34s              | 3.55s | 208       |
# | input ~1.4k  |  1,448 | 4 (0)             | 0.56s       | 0.56s              | 0.59s | n/a*      |
# | input ~15.5k | 15,548 | 4 (0)             | 0.55s       | 0.55s              | 0.55s | n/a*      |
# | input ~77.6k | 77,588 | 4 (0)             | 0.95s       | 0.95s              | 0.95s | n/a*      |
# * tok/s is meaningless for 4-token answers (the script printed 127 / 10,023 / 9,537).
#
# Answers (abridged): both runs explained prompt caching (exact prefix match,
#   static content first, TTL expiry, check cache read/write usage fields).
#
# Observations:
# - Time to first answer token = server start + hidden thinking. Default run:
#   0.81s to the first event, then ~1.0s of thinking before the first word.
#   216 thinking tokens at ~200 tok/s ≈ 1.06s, which matches.
# - Omitted thinking arrives as ONE empty thinking delta plus ONE signature delta;
#   it isn't streamed (72 deltas = 70 text + 1 thinking + 1 signature).
# - Summarized: the first event comes sooner (0.44s) and thinking text streams
#   early, so it *feels* responsive, but the first answer word came much later
#   (3.34s vs 1.81s). [Correction, step 5b: NOT more thinking; 20 runs each showed
#   no difference in thinking tokens, but a consistent ~0.9s later first answer
#   word.] The answer then
#   arrived in a burst (~250 tokens in 0.21s), suggesting it was generated while
#   the summary was still streaming. Rule: use omitted when users don't see the
#   reasoning; it gets the answer to them fastest.
# - The SDK yields BOTH raw SSE events (content_block_delta, ...) and helper events
#   (text, thinking, signature). Handle one family, or you'll print text twice.
# - TTFT vs input length: 1.4k → 15.5k tokens made no difference (~0.55s; fixed
#   network/queue overhead dominates). 77.6k added ~0.4s, so prefill ran at
#   roughly 150k tokens/s vs ~200 tok/s decode: input is processed in parallel,
#   output one token at a time. Long prompts cost money far more than time.
# - Token estimate was off: each padding line was ~47 tokens, not 30 (the newer
#   tokenizer counts ~30% more). Count tokens; don't guess.
# - Pricing tier: 77.6k stays under Haiku's 100k-token prompt tier. Above it,
#   input costs 5x ($0.50 vs $0.10 per MTok). Big prompts can cross price tiers.
# - Adaptive thinking: 0 thinking tokens for "Reply with exactly the word OK".
# - Cost of experiment 3: about $0.009 (input-dominated); whole run about $0.011.

#
# Raw output (verbatim, Run 1):
# Note: run 1 shows no [thinking] line because display defaults to "omitted": the
# model did think (216 tokens), but the stream carried one EMPTY thinking delta plus
# one signature delta, and the script only prints non-empty thinking text. Run 2
# (display="summarized") shows [thinking] text. Runs 3-5 had 0 thinking tokens.
# ----------------------------------------
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli> python -m uv run python steps/05_streaming.py
# === 1) default display ===
#
# [answer] **Prompt caching** lets an LLM provider reuse the processed form of a repeated prompt prefix, such as a long system prompt, tool definitions, or reference documents. When a later request starts with the same prefix, the model skips reprocessing those tokens, which cuts latency and input cost.
#
# Key points for on-call:
#
# - **The prefix must match exactly.** Any change early in the prompt, including a timestamp or request ID, causes a miss.
# - **Put static content first** and dynamic content (user input, IDs) last.
# - **Entries expire** after a short TTL, so low-traffic paths often miss.
# - **Check usage fields** in responses (e.g., cache creation vs. cache read tokens) to confirm hits.
#
# If latency or cost spiked, look for a recent prompt change that broke the prefix, or a drop in traffic that let the cache expire.
#   [default] events: {'message_start': 1, 'content_block_start': 2, 'content_block_delta': 72, 'thinking': 1, 'signature': 1, 'content_block_stop': 2, 'text': 70, 'message_delta': 1, 'message_stop': 1}
#
# === 2) display=summarized ===
# [thinking] I'm working out how to explain prompt caching to an on-call engineer in about 120 words. I'll keep it practical: what it is, why it matters for latency and cost, what breaks it, and what to check during an incident. I'm drafting now.
#
# I'm checking the cache-related gotchas next: exact prefix matching means an early change like a timestamp or reordered tools causes misses, and short TTLs make low-traffic endpoints rarely hit. For incidents, I'll point to cache hit metrics and recent prompt template changes.
#
#
# [answer] Prompt caching lets an LLM provider reuse the processed form of a repeated prompt prefix instead of recomputing it on every request. When consecutive requests share the same leading content, such as a system prompt, tool definitions, or a long document, the provider serves that prefix from cache. This reduces latency and input token cost, and only the changed suffix is fully processed.
#
# For on-call work, remember that caches match exact prefixes. A timestamp, random ID, or reordered tool list near the top of the prompt causes misses on every request. Caches also expire after a short time, so low-traffic endpoints rarely benefit. If you see sudden latency or cost increases, check cache hit metrics in the usage response (cache read vs. cache write tokens) and look for recent changes to prompt templates.
#   [summarized] events: {'message_start': 1, 'content_block_start': 2, 'content_block_delta': 87, 'thinking': 36, 'signature': 1, 'content_block_stop': 2, 'text': 50, 'message_delta': 1, 'message_stop': 1}
#
# === 3) TTFT vs input length (answers hidden) ===
#   [input~900] events: {'message_start': 1, 'content_block_start': 1, 'content_block_delta': 1, 'text': 1, 'content_block_stop': 1, 'message_delta': 1, 'message_stop': 1}
#   [input~9,900] events: {'message_start': 1, 'content_block_start': 1, 'content_block_delta': 1, 'text': 1, 'content_block_stop': 1, 'message_delta': 1, 'message_stop': 1}
#   [input~49,500] events: {'message_start': 1, 'content_block_start': 1, 'content_block_delta': 1, 'text': 1, 'content_block_stop': 1, 'message_delta': 1, 'message_stop': 1}
#
# | run | input | output (thinking) | first event | first answer token | total | out tok/s | stop |
# |---|---|---|---|---|---|---|---|
# | default | 48 | 498 (216) | 0.81s | 1.81s | 3.25s | 204 | end_turn |
# | summarized | 48 | 648 (394) | 0.44s | 3.34s | 3.55s | 208 | end_turn |
# | input~900 | 1,448 | 4 (0) | 0.56s | 0.56s | 0.59s | 127 | end_turn |
# | input~9,900 | 15,548 | 4 (0) | 0.55s | 0.55s | 0.55s | 10023 | end_turn |
# | input~49,500 | 77,588 | 4 (0) | 0.95s | 0.95s | 0.95s | 9537 | end_turn |
# PS C:\Development\Learning\ai-engineering\exercises\E01-chat-cli>
# ----------------------------------------
