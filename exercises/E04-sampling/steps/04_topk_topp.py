"""Step 4: top-k and top-p (nucleus): cut the tail off, renormalise, then sample.

Run:  python -m uv run python steps/04_topk_topp.py
(local model, no API calls, no cost; ~3 minutes on CPU)

Concept: temperature only shrinks the tail; these remove it.
  top-k: keep the k highest-scoring tokens (a fixed count).
  top-p: keep the smallest set of top tokens whose probabilities add up to >= p
         (the count adapts: few when the model is sure, many when it is not).
The kept tokens' probabilities are rescaled to sum to 1, then one is drawn.
Order, as in Hugging Face and most APIs: temperature first, then top-k, then
top-p. So top-p at T=1.5 is measured on the already-flattened distribution.

PREDICT FIRST (owner's predictions, 2026-12-20):
  1. top-p 0.9 at T=1, tokens kept:  France 25, food 293
     (step 1 had printed 25 and 263; logged as given)
  2. T=1.5 story with top-k 20:  "slightly odd"
  3. T=1.5 story with top-p 0.9:  better than top-k 20
  4. top-k 1 is the same as:  "deterministic" (greedy)
"""

import torch

from model import logits_for, model, tok

torch.manual_seed(0)


def filtered_probs(logits: torch.Tensor, T: float = 1.0, k: int | None = None,
                   p: float | None = None) -> torch.Tensor:
    """Temperature, then top-k, then top-p. Returns renormalised probabilities."""
    x = logits / T
    if k is not None:
        kth = torch.topk(x, k).values[-1]
        x = x.masked_fill(x < kth, float("-inf"))     # e^-inf = 0: removed
    if p is not None:
        probs = torch.softmax(x, -1)
        sorted_p, order = torch.sort(probs, descending=True)
        cum = torch.cumsum(sorted_p, 0)
        keep_n = int((cum < p).sum()) + 1                # smallest set reaching p
        drop = order[keep_n:]
        x = x.clone()
        x[drop] = float("-inf")
    return torch.softmax(x, -1)


def story(prompt: str, n: int = 50, **cfg) -> tuple[str, list[float], list[int]]:
    ids = tok(prompt).input_ids
    raw_p, kept = [], []
    for _ in range(n):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, -1]
        probs = filtered_probs(logits, **cfg)
        nxt = int(torch.multinomial(probs, 1))
        raw_p.append(float(torch.softmax(logits, -1)[nxt]))
        kept.append(int((probs > 0).sum()))
        ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
    return tok.decode(ids[len(tok(prompt).input_ids):]), raw_p, kept


print("=== 1. How many tokens does each rule keep? ===")
for prompt in ["The capital of France is", "My favourite food is"]:
    _, lg = logits_for(prompt)
    last = lg[-1]
    row = []
    for label, cfg in [("top-p 0.9, T=1", dict(p=0.9)), ("top-p 0.8, T=1", dict(p=0.8)),
                       ("top-p 0.9, T=1.5", dict(T=1.5, p=0.9)), ("top-k 20", dict(k=20)),
                       ("Qwen default T0.7 k20 p0.8", dict(T=0.7, k=20, p=0.8))]:
        row.append(f"{label}: {int((filtered_probs(last, **cfg) > 0).sum()):,}")
    print(f"  {prompt!r}\n    " + "\n    ".join(row))

print("\n=== 2-3. 50-token stories from 'Once upon a time', 2 runs each ===")
SETTINGS = [
    ("T=1.5, no cut", dict(T=1.5)),
    ("T=1.5, top-k 20", dict(T=1.5, k=20)),
    ("T=1.5, top-p 0.9", dict(T=1.5, p=0.9)),
    ("T=1.5, top-p 0.5", dict(T=1.5, p=0.5)),
    ("Qwen default (T=0.7, k=20, p=0.8)", dict(T=0.7, k=20, p=0.8)),
]
for label, cfg in SETTINGS:
    for r in range(2):
        text, raw_p, kept = story("Once upon a time", **cfg)
        rare = sum(q < 0.01 for q in raw_p)
        print(f"  {label}, run {r + 1}: raw p < 1%: {rare}/{len(raw_p)}; tokens kept per "
              f"step: median {sorted(kept)[len(kept) // 2]:,}, max {max(kept):,}")
        print(f"    {text!r}")

print("\n=== 4. top-k 1 vs greedy ===")
ids = tok("Once upon a time").input_ids
greedy_ids, k1_ids = list(ids), list(ids)
for _ in range(30):
    with torch.no_grad():
        greedy_ids.append(int(model(torch.tensor([greedy_ids])).logits[0, -1].argmax()))
        lg = model(torch.tensor([k1_ids])).logits[0, -1]
    k1_ids.append(int(torch.multinomial(filtered_probs(lg, T=1.5, k=1), 1)))
print(f"  30 tokens, top-k 1 at T=1.5 (sampled) == greedy: {greedy_ids == k1_ids}")

# RUN LOG
# 2026-12-20, Qwen2.5-0.5B-Instruct, float32, CPU, torch.manual_seed(0)
#
# Tokens kept (the rest set to probability 0):
# | rule                             | France | food   |
# |----------------------------------|--------|--------|
# | top-p 0.9, T=1                   | 25     | 263    |
# | top-p 0.8, T=1                   | 12     | 90     |
# | top-p 0.9, T=1.5                 | 4,612  | 10,528 |
# | top-k 20                         | 20     | 20     |
# | Qwen default (T 0.7, k 20, p 0.8)| 5      | 8      |
#
# 50-token stories from 'Once upon a time' (2 runs each):
# | setting               | raw p < 1%  | kept per step (median) | reads as                  |
# |-----------------------|-------------|------------------------|---------------------------|
# | T=1.5, no cut         | 47, 47 /50  | 151,936                | word salad, 6+ scripts    |
# | T=1.5, top-k 20       | 7, 5 /50    | 20                     | readable, slightly odd    |
# | T=1.5, top-p 0.9      | 41, 37 /50  | 24,565 / 17,292        | word salad, Chinese mixed |
# | T=1.5, top-p 0.5      | 27, 21 /50  | 224 / 196              | grammatical-ish, florid,  |
# |                       |             |                        | full-width commas         |
# | Qwen default          | 0, 0 /50    | 2 / 2                  | clean, generic (Lily,     |
# |                       |             |                        | Alice)                    |
#   top-k 20, run 1: ' there lived an old gentleman. Once upon a time he was very
#     sickly. His legs and face had gotten much worse due to old age. ...'
#   top-p 0.9, run 1: ' in Betamax Paragon movie stations Tick stepped into
#     rehabilitation. Typically,枯unistd and kip+-technology lurks around ...'
#   Qwen default, run 1: ', there was a young girl named Lily who loved to read
#     books. She had a special interest in science ...'
# top-k 1 at T=1.5 (sampled) == greedy over 30 tokens: True.
#
# | prediction                          | result                                    |
# |-------------------------------------|-------------------------------------------|
# | 1. top-p 0.9 keeps 25 / 293         | 25 right; food 263 (step 1 number)        |
# | 2. T=1.5 + top-k 20: slightly odd   | right: 5-7 rare tokens of 50, readable    |
# | 3. top-p 0.9 better than top-k 20   | wrong: much WORSE. 37-41 rare tokens of   |
# |                                     | 50, word salad                            |
# | 4. top-k 1 = deterministic          | right: identical to greedy, at any T      |
#
# Observations:
# - Order matters. Temperature is applied BEFORE the cut, so at T=1.5 the
#   distribution is already flat and 90% of it spans 4,612-63,000 tokens. Top-p
#   then keeps almost the whole junk tail. Top-k 20 is a hard cap whatever the
#   shape, so it survives a high T.
# - Top-p's strength is adapting to confidence (25 vs 263 at T=1), which only
#   helps at sensible temperatures. With a high T, use a low p or add top-k.
# - Combining all three is what production defaults do: Qwen's T 0.7 + k 20 +
#   p 0.8 kept a median of 2 tokens per step (max 13) and produced 0 rare tokens
#   in 100. The price: bland, familiar stories (another 'Lily who loved to read
#   books', as in step 3's T=0.7 run).
# - top-k 1 leaves one token with probability 1, so sampling is greedy, and T
#   no longer matters.
# - The tail cut is the real safety: T=1.5 + top-k 20 (5-7 rare tokens) beat
#   T=1.0 with no cut (step 3: 10 rare tokens).
