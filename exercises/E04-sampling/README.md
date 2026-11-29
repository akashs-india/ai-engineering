# E04: sampling (internals)

**Goal:** see how a model turns raw scores into the next token, by implementing
the sampling strategies yourself on a small local model.

**Status:** planned (Stage 1 internals slot). Needs a small model that runs on a
laptop (for example `Qwen2.5-0.5B` or `SmolLM2-360M` via Hugging Face
`transformers`).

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
_To fill in._
