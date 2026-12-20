"""Step 6: prefill vs decode, and the KV cache on and off.

Run:  python -m uv run python steps/06_prefill_decode.py
(local model, no API calls, no cost; a few minutes on CPU)

Concept: prefill runs the whole prompt through the model in ONE parallel pass.
Decode then makes one token per pass, because each token depends on the last.
Inside the model every token produces attention keys and values (K, V) that
later tokens read. The KV cache keeps them, so a decode pass only processes the
new token. Without it, every step re-runs the whole text. E01 (Claude API) saw
~150k tokens/s prefill vs ~200 tokens/s decode. Timings here are CPU float32,
8 threads, median of 3 runs where repeated.

PREDICT FIRST (owner's predictions, 2026-12-20):
  1. Longer: prefill 1,000-token prompt or generate 50 tokens (cache on)?
     "generating 50 tokens"
  2. Speeds:  decode ~200 tokens/s, prefill ~1,000 tokens/s (prefill ~5x faster)
  3. 50 tokens after a 500-token prompt WITHOUT the cache:  ~5x slower
  4. With the cache, time per token grows as the text gets longer:  "not much"
"""

import statistics
import time

import torch

from model import model, tok

# Synthetic filler text, cut to exact token counts.
PARA = ("The committee reviewed the quarterly results and agreed to expand the pilot "
        "to three more regions. Each region will report weekly on adoption, support "
        "tickets and cost, and the group will meet again in six weeks to decide on a "
        "wider rollout. ")
BASE = tok(PARA * 60).input_ids


def prompt(n: int) -> list[int]:
    return BASE[:n]


def timed(fn, repeats: int = 3) -> tuple[float, object]:
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), out


def prefill(ids: list[int]):
    with torch.no_grad():
        return model(torch.tensor([ids]), use_cache=True)


def decode_cached(ids: list[int], n: int) -> tuple[list[int], list[float]]:
    """Prefill once, then feed ONLY the new token each step, reusing the cache."""
    out = prefill(ids)
    past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
    new, step_s = [nxt], []
    for _ in range(n - 1):
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(torch.tensor([[nxt]]), past_key_values=past, use_cache=True)
        past, nxt = out.past_key_values, int(out.logits[0, -1].argmax())
        step_s.append(time.perf_counter() - t0)
        new.append(nxt)
    return new, step_s


def decode_uncached(ids: list[int], n: int) -> list[int]:
    """Re-run the WHOLE sequence every step (what steps 2-4 did)."""
    ids, new = list(ids), []
    for _ in range(n):
        with torch.no_grad():
            nxt = int(model(torch.tensor([ids]), use_cache=False).logits[0, -1].argmax())
        ids.append(nxt)
        new.append(nxt)
    return new


prefill(prompt(16))  # warm-up: first call pays one-off setup costs

print("=== 1. Prefill: one forward pass over the whole prompt ===")
print(f"  {'prompt tokens':>13} {'time':>8} {'tokens/s':>9}")
prefill_s = {}
for n in [10, 100, 500, 1000, 2000]:
    s, _ = timed(lambda: prefill(prompt(n)))
    prefill_s[n] = s
    print(f"  {n:13,} {s * 1000:7.0f}ms {n / s:9,.0f}")

print("\n=== 2. Decode 50 tokens after a 500-token prompt ===")
P = prompt(500)
t_cached, (cached_tokens, step_s) = timed(lambda: decode_cached(P, 50))
t_uncached, uncached_tokens = timed(lambda: decode_uncached(P, 50), repeats=1)
pre = prefill_s[500]
print(f"  cache ON : {t_cached:6.1f}s total (incl. {pre:.2f}s prefill); "
      f"decode {49 / (t_cached - pre):5.1f} tokens/s, {statistics.median(step_s) * 1000:.0f}ms per token")
print(f"  cache OFF: {t_uncached:6.1f}s total; {50 / t_uncached:5.1f} tokens/s")
print(f"  cache OFF is {t_uncached / t_cached:.1f}x slower; same 50 tokens: {cached_tokens == uncached_tokens}")

print("\n=== 3. Question 1: prefill 1,000 tokens vs generate 50 (cache on) ===")
t_gen50 = t_cached - pre
print(f"  prefill 1,000 tokens: {prefill_s[1000]:.2f}s   generate 50 tokens: {t_gen50:.2f}s")
print(f"  per token: prefill {prefill_s[1000] / 1000 * 1000:.1f}ms vs decode {t_gen50 / 49 * 1000:.0f}ms "
      f"-> prefill is {(t_gen50 / 49) / (prefill_s[1000] / 1000):.0f}x faster per token")

print("\n=== 4. Cache on: does each decode step slow down as the text grows? ===")
for n_prompt in [10, 1000, 2000]:
    _, steps = decode_cached(prompt(n_prompt), 41)
    print(f"  after a {n_prompt:5,}-token prompt: median {statistics.median(steps) * 1000:5.0f}ms per token "
          f"(first 10: {statistics.median(steps[:10]) * 1000:.0f}ms, last 10: {statistics.median(steps[-10:]) * 1000:.0f}ms)")

kv_bytes = sum(t.numel() * t.element_size() for layer in prefill(prompt(1000)).past_key_values.layers
               for t in (layer.keys, layer.values))
print(f"\n  KV cache size for 1,000 tokens: {kv_bytes / 1e6:.1f} MB "
      f"({kv_bytes / 1000 / 1024:.1f} KB per token, float32)")

# RUN LOG
# 2026-12-20, Qwen2.5-0.5B-Instruct, float32, CPU (8 torch threads), greedy
#
# Prefill (one pass, median of 3):
# | prompt tokens | time     | tokens/s |
# |---------------|----------|----------|
# | 10            | 341 ms   | 29       |
# | 100           | 674 ms   | 148      |
# | 500           | 2,470 ms | 202      |
# | 1,000         | 4,405 ms | 227      |
# | 2,000         | 11,936 ms| 168      |
#
# Decode 50 tokens after a 500-token prompt:
#   cache ON : 12.9 s total (2.47 s prefill); 4.7 tokens/s, 178 ms per token
#   cache OFF: 151.6 s total; 0.3 tokens/s -> 11.7x slower; same 50 tokens: True
# Prefill 1,000 tokens 4.40 s vs generate 50 tokens 10.47 s.
# Per token: prefill 4.4 ms vs decode 214 ms -> prefill 49x faster per token.
# Cache ON, per decode step: after 10 tokens 198 ms, after 1,000 192 ms,
#   after 2,000 174 ms (first vs last 10 steps within 10-30 ms either way).
# KV cache: 24.6 MB for 1,000 tokens = 24.0 KB per token (float32).
#
# | prediction                             | result                                    |
# |----------------------------------------|-------------------------------------------|
# | 1. generating 50 takes longer than     | right: 10.5 s vs 4.4 s                    |
# |    prefilling 1,000                    |                                           |
# | 2. decode ~200/s, prefill ~1,000/s,    | speeds far lower on this CPU (decode 4.7, |
# |    prefill ~5x faster                  | prefill ~200/s); ratio 49x, not 5x        |
# | 3. no cache ~5x slower                 | 11.7x, and it grows with length           |
# | 4. cache on: per-token time grows      | right: flat at ~175-200 ms from 10 to     |
# |    "not much"                          | 2,000 tokens of context                   |
#
# Observations:
# - Prefill is ~50x cheaper per token than decode even on a CPU: one pass does
#   all positions at once (matrix x matrix), while decode does one position per
#   pass (matrix x vector) and must re-read every weight for each token.
# - Decode speed is set by reading the weights: 494M params x 4 bytes ≈ 2 GB per
#   token; at ~0.18 s per token that is ~11 GB/s, consistent with laptop memory
#   bandwidth. This is why decode is "memory-bound" and why smaller numbers
#   (bf16, int8, int4) make decode faster.
# - On the Claude API (E01) the ratio was ~750x (150k vs 200 tokens/s): a GPU
#   makes prefill massively parallel, while decode stays one token at a time.
#   My prediction scaled the API numbers down evenly; the ratio is hardware-
#   dependent, but prefill >> decode holds everywhere.
# - No cache = every step is a fresh prefill of the whole text (~3 s each here),
#   so total cost grows with the square of the length. Same tokens, 11.7x the
#   time for just 50 tokens; worse for longer outputs.
# - With the cache, per-token time did not grow from 10 to 2,000 tokens: at this
#   size the 2 GB of weights dominate, and the cache is small (2,000 tokens x
#   24 KB = 49 MB). At 100k tokens it would be 2.4 GB, larger than the weights,
#   and long-context decode slows down.
# - 24 KB per token = 24 layers x (K + V) x 2 KV heads x 64 dims x 4 bytes. The
#   model has 14 query heads but only 2 KV heads (grouped-query attention), which
#   makes the cache 7x smaller.
# - Prefill per token got WORSE at 2,000 tokens (168/s vs 227/s): attention cost
#   grows with the square of the prompt length.
# - Cost on APIs mirrors this: input (prefill) tokens are priced several times
#   lower than output (decode) tokens, and prompt caching (E01 step 8) skips
#   prefill for a repeated prefix.
