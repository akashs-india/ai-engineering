# E04: sampling (internals)

**Goal:** see how a model turns raw scores into the next token, by implementing
the sampling strategies yourself on a small local model.

**Status:** steps 1-4 done (2026-12-20). Model: `Qwen/Qwen2.5-0.5B-Instruct` (494M
parameters, float32, CPU; ~1 GB in the Hugging Face cache, outside the repo). Run any
step with `python -m uv run python steps/<file>.py` (local, no API calls).
Shared code: `steps/model.py`.

## Steps
| Step | What | Concept |
|---|---|---|
| 1 | Run a prompt through the model and print the top 10 next tokens with probabilities | Logits, softmax: a probability for every vocabulary entry |
| 2 | Greedy decoding: always take the top token; generate 50 tokens | Deterministic, but often repetitive |
| 3 | Temperature: divide logits by T (0.2, 0.7, 1.0, 1.5) and sample | Low T sharpens, high T flattens the distribution |
| 4 | Top-k and top-p (nucleus): keep only the best k tokens, or the smallest set with total probability of at least p | Cut the long tail of unlikely tokens |
| 5 | Generate the same prompt 10 times per setting; measure diversity and repetition | Why the same API call gives different answers |
| 6 | Time prefill vs per-token decode on the local model, with the KV cache on and off | Prefill is parallel, decode is sequential (E01 step 5: ~150k vs ~200 tok/s) |

## Concepts to be able to explain
- The model outputs one score (logit) per vocabulary token; softmax turns them
  into probabilities; a sampler picks one; repeat. Generation is a loop.
- Temperature 0 is roughly greedy. Even then, API outputs can vary (batching,
  hardware non-determinism).
- Current Claude models (for example Haiku 5.5) don't accept `temperature`,
  `top_p` or `top_k`: the provider fixes sampling. Control comes from prompts,
  effort and structured outputs instead.
- The KV cache stores each processed token's attention keys and values so decode
  doesn't recompute the prefix. Prompt caching (E01 step 8) keeps that work
  across requests.

## Results
Each step file holds predictions and a RUN LOG.

| Step | Result |
|---|---|
| 1 | 'The capital of France is' -> ' Paris' 30.2% (predicted 75%); the rest is other ways to continue the text (' ______' 12.3%, ':\n', ' located'). 90% of probability = 25 tokens here vs 263 for 'My favourite food is'. One forward pass predicts at every position |
| 2 | Greedy by hand: deterministic (2 runs identical), no loops at 50 tokens, but 34% / 42% repeated 4-grams at 300 (France ends in an exact cycle). Raw France text fluent but false; chat format gives 'Paris.' at 99% and stops. Qwen ships repetition_penalty 1.1, temp 0.7, top_p 0.8, top_k 20 |
| 3 | Temperature + sampling. 1,000 first-token draws: T=0.2 985 Paris / 2 distinct; T=1.0 305 / 92; T=1.5 111 / 413. Stories: 0.7 readable but two runs split at token 5; 1.0 wanders; 1.5 breaks at token 4 and drifts into Chinese/Arabic. Interactive chart: https://claude.ai/artifact/WyeN7ZYDCfH6N6ktmFU9kU |
| 4 | Top-k / top-p by hand (temperature first, then cut). At T=1.5: top-k 20 readable (5-7 rare tokens of 50) but top-p 0.9 keeps 4,612-63,000 tokens and is word salad. Qwen default (T 0.7, k 20, p 0.8) keeps ~2 tokens per step: 0 rare tokens, bland. top-k 1 = greedy |

Learned so far (cheat sheet: [learnings/sampling.md](../../learnings/sampling.md)):
- The model outputs scores for every token at every position; generation reads only
  the last row, picks one token, appends it and runs again.
- Temperature moves probability from lower-scored to higher-scored tokens (T < 1) or
  back into the tail (T > 1). Only gaps between scores matter.
- Greedy loops; sampling drifts. Production defaults combine T + top-k + top-p.
- Temperature is applied before the cut, so top-p fails after a high T; top-k doesn't.
- Prompt format matters more than decoding: chat format took ' Paris' from 30% to 99%.
