# Sampling: how a model picks the next token (cheat sheet)

A reference page, built from E04 (sampling by hand on `Qwen2.5-0.5B-Instruct`,
CPU). Numbers marked *measured* are from my own runs; they illustrate scale, not
benchmarks.

---

## The loop

1. Run the tokens through the model → one **logit** (unbounded score) per
   vocabulary entry, at **every** position. Shape `(n_tokens, vocab)`; only the
   last row is used to pick the next token.
2. Turn the last row into probabilities: **softmax** (optionally after ÷ T).
3. Optionally cut the tail: **top-k**, **top-p**.
4. Pick one: **argmax** (greedy) or a weighted random draw (**sampling**).
5. Append it; repeat until an end token or a length limit.

Generation is a loop of single-token choices. Nothing plans the sentence.

---

## Softmax

`p_i = e^(logit_i) / Σ_j e^(logit_j)`

- Only **gaps** between logits matter: a lead of *g* = e^g times more likely.
  *Measured:* ' Paris' 17.22 vs ' ______' 16.32 → gap 0.90 → 2.46× (30.2% vs 12.3%).
- Implementations subtract the max first: same result, no overflow (float32 tops
  out near e^88).
- The per-position rows are why training is efficient: one sentence of n tokens
  = n next-token lessons.

---

## Temperature

Divide every logit by T, then softmax.

| T | Effect on gaps | Result |
|---|---|---|
| → 0 | infinite | greedy (libraries treat T=0 as argmax) |
| < 1 | stretched | top token takes over |
| 1 | unchanged | the model's own distribution |
| > 1 | shrunk | probability leaks into the ~152k-token tail |

*Measured,* 'The capital of France is', P(' Paris'):

| T | 3.0 | 2.0 | 1.5 | 1.0 | 0.7 | 0.5 | 0.2 |
|---|---|---|---|---|---|---|---|
| P(Paris) | 0.3% | 2.4% | 9.9% | 30.2% | 52.3% | 73.4% | 98.8% |

- **Lowering T moves probability from lower-scored to higher-scored tokens.** The
  leader only gains, the tail only loses; middle tokens rise then fall
  (' ______': 0.2% at T 3 → 14.5% at T 0.7 → 1.1% at T 0.2).
- The ranking never changes with T; only the shares do.
- Interactive chart: https://claude.ai/artifact/WyeN7ZYDCfH6N6ktmFU9kU

---

## Greedy vs sampling

| | Greedy | Sampling |
|---|---|---|
| Picks | the top token, always | a weighted random draw (`torch.multinomial`) |
| Same prompt twice | identical | different (*measured:* two T 0.7 stories split at token 5) |
| Failure mode | **loops** (*measured:* 42% repeated 4-grams at 300 tokens, exact cycle) | **drift** into the tail (*measured:* T 1.5 broke at token 4) |

- Greedy is not "the most likely text": chosen tokens averaged ~57%, some 7%.
- Why greedy loops: repeated text makes itself likelier; once in a cycle, every
  token of it is the argmax again.
- Why sampling drifts: an odd token becomes context, making the next
  distribution odder. Errors compound.
- 9.9% per draw ≠ "2 of 20": it is ~2 **on average**; 20 draws gave 1, 1,000 gave 111.

---

## Top-k and top-p

| Rule | Keeps | Strength | Weakness |
|---|---|---|---|
| **top-k** | the k best tokens | hard cap, robust at any T | same k whether the model is sure or not |
| **top-p** (nucleus) | smallest set with total ≥ p | adapts: *measured* 25 tokens (France) vs 263 (food) at p 0.9 | useless after a high T |

After cutting, the survivors are rescaled to sum to 1, then sampled.

**Order: temperature first, then top-k, then top-p** (Hugging Face and most APIs).
*Measured* at T 1.5: top-p 0.9 kept 4,612-63,000 tokens per step → word salad;
top-k 20 kept 20 → readable. Top-k 1 = greedy at any T.

*Measured* stories ('Once upon a time', 50 tokens, tokens the raw model gave < 1%):

| Setting | Rare tokens of 50 |
|---|---|
| T 1.5, no cut | 47 |
| T 1.5, top-p 0.9 | 37-41 |
| T 1.0, no cut | 10 |
| T 1.5, top-k 20 | 5-7 |
| T 0.7 + k 20 + p 0.8 (Qwen default) | 0 (but bland) |

---

## Variety vs quality (*measured*, 10 samples per setting)

| Setting | Distinct cat names | Rare tokens per 100-token story | Repeated 4-grams at 300 tokens (mean / worst) |
|---|---|---|---|
| greedy | 1 (Max ×10) | 0 | 34% / 34% |
| T 0.7, k 20, p 0.8 | 4 (Max ×5) | 0 | 20% / 63% |
| T 1.0, top-p 0.9 | 10 | 9.0 | 9% / 24% |
| T 1.0, no cut | 9 (a third junk) | 20.2 | 2% / 13% |

- One dial: more randomness = more variety **and** more junk; less = clean, samey, loops.
- Top-p 0.9 halves junk vs no cut at no cost in variety.
- **Loops are a length problem:** every setting was 0-2% at 100 tokens. Test at the
  length you ship.
- Report the spread: a 20% mean hid a 63% worst case. One sample decides nothing.

---

## Prefill, decode and the KV cache (*measured*, CPU float32)

| Phase | What happens | Speed here |
|---|---|---|
| **Prefill** | whole prompt in one parallel pass | ~200 tokens/s (4.4 ms per token) |
| **Decode** | one token per pass; re-reads all ~2 GB of weights each time | 4.7 tokens/s (~200 ms per token) |

- Prefill is ~50× cheaper per token here, ~750× on the Claude API (E01: 150k vs 200
  tokens/s). The ratio depends on hardware; prefill ≫ decode holds everywhere.
- **Decode is memory-bound:** 2 GB of weights per token at ~0.18 s ≈ 11 GB/s. Smaller
  number formats (bf16, int8, int4) speed up decode.
- **KV cache:** keeps each token's attention keys/values so a decode pass only
  processes the new token. Off: every step is a fresh prefill, cost grows with
  length² (*measured:* 50 tokens 11.7× slower, identical output).
- With the cache, per-token time stayed flat from 10 to 2,000 tokens of context.
  Cache size = layers × 2 (K, V) × KV heads × head dim × bytes = 24 × 2 × 2 × 64 × 4
  = **24 KB per token**. Grouped-query attention (2 KV heads vs 14 query heads) makes
  it 7× smaller. At 100k tokens it would be 2.4 GB: more than the weights.
- Same economics on APIs: input tokens (prefill) are priced lower than output
  tokens (decode); prompt caching skips prefill for a repeated prefix.

---

## Things that surprised me

- The model predicts the next token of a **document**, not an answer:
  'The capital of France is' → ' Paris' only 30%; the rest is blanks (' ______'),
  colons, ' located'. A raw prompt looks like a worksheet.
- **Format beats decoding:** the chat template took ' Paris' from 30% to 99% and
  the model stopped by itself. Raw greedy text was fluent and false ("largest city
  in Europe", "south of France").
- **Models ship sampling defaults.** Qwen's `generation_config.json`:
  T 0.7, top-k 20, top-p 0.8, `repetition_penalty` 1.1, which `generate()`
  applies even with `do_sample=False`. Check the config before comparing.
- Without the KV cache my hand-written loops ran at ~3 tokens/s; generation
  speed is mostly an engineering problem, not a model problem.
- Current Claude models fix sampling (no `temperature`/`top_p`/`top_k`); control
  comes from prompts, effort and structured outputs.

Source exercise: [E04-sampling](../exercises/E04-sampling/).
