"""Step 1: the model's raw output: one score (logit) per vocabulary token; softmax.

Run:  python -m uv run python steps/01_logits.py
(local model, no API calls, no cost)

Concept: for every input token the model returns ~152k scores (logits), one per
vocabulary entry. Softmax turns the last position's scores into probabilities:
p_i = exp(logit_i) / sum_j exp(logit_j). Generation = pick one token, append it,
run again. The prompts are fed as raw text (no chat template), so the
instruct model simply continues them.

PREDICT FIRST (owner's predictions, 2026-12-20):
  1. 'The capital of France is' -> P(' Paris'):  75%
  2. 'My favourite food is' -> top token and P:  'Pizza', 17%
  3. Tokens above 1% probability:  7 (one number given for both prompts)
  4. Why 5 rows of logits for 5 input tokens?  "Activations are computed at each
     layer, but we only learn from the last cell?"
"""

import torch

from model import logits_for, show, tok

PROMPTS = ["The capital of France is", "My favourite food is"]

for prompt in PROMPTS:
    ids, logits = logits_for(prompt)
    last = logits[-1]
    probs = torch.softmax(last, dim=-1)

    print(f"=== {prompt!r} ===")
    print(f"  input tokens: {[tok.decode([i]) for i in ids]}  -> logits shape {tuple(logits.shape)}")
    print(f"  last-position logits: min {last.min():.1f}, max {last.max():.1f}, mean {last.mean():.1f}")

    manual = torch.exp(last - last.max()) / torch.exp(last - last.max()).sum()
    print(f"  softmax by hand vs torch.softmax: largest difference {(manual - probs).abs().max():.1e}; "
          f"sum of all probs = {probs.sum():.4f}")

    top = torch.topk(probs, 10)
    cum = 0.0
    print(f"  {'rank':>4} {'token':>14} {'logit':>7} {'prob':>7} {'cumulative':>10}")
    for r, (p, i) in enumerate(zip(top.values.tolist(), top.indices.tolist()), 1):
        cum += p
        print(f"  {r:4} {show(i):>14} {last[i]:7.2f} {p:7.2%} {cum:10.2%}")

    for thr in [0.01, 0.001]:
        print(f"  tokens with p > {thr:.1%}: {(probs > thr).sum().item()}")
    k90 = (torch.cumsum(torch.sort(probs, descending=True).values, 0) < 0.9).sum().item() + 1
    print(f"  smallest set of tokens covering 90% of probability: {k90}")
    print(f"  probability left on the other {probs.numel() - 10:,} tokens: {1 - cum:.2%}")

    print("  what the model predicted at EVERY position (row i = guess for token i+1):")
    for pos in range(len(ids)):
        p = torch.softmax(logits[pos], -1)
        best = p.argmax().item()
        seen = tok.decode(ids[: pos + 1])
        actual = show(ids[pos + 1]) if pos + 1 < len(ids) else "(next)"
        print(f"    after {seen!r:30} -> {show(best):12} {p[best]:6.1%}   actual next: {actual}")
    print()

# RUN LOG
# 2026-12-20, Qwen2.5-0.5B-Instruct, float32, CPU, torch 2.16, transformers 5.27
# logits shape (5, 151936) for 5 input tokens: vocab 151,665, output layer padded.
# softmax by hand vs torch.softmax: max difference 8e-6 (float32 rounding over a
# 152k-term sum); probabilities sum to 1.0000.
#
# 'The capital of France is' (logits -14.5 .. 17.2)
#   ' Paris' 30.2% | ' ______' 12.3% | ':\n' 6.6% | ':\n\n' 5.8% | ' __' 4.9% |
#   ' ____' 4.5% | ' located' 4.3% | ' the' 3.5% | ' (' 2.4% | ' [' 2.1%
#   p > 1%: 15 tokens; p > 0.1%: 48; 90% of the probability: 25 tokens
# 'My favourite food is' (logits -16.4 .. 13.8)
#   ' ______' 13.9% | '____' 6.4% | ' ____' 4.3% | ' pizza' 4.1% | ' __' 3.7% |
#   ' _____' 3.4% | ' fish' 3.3% | '________' 3.2% | ' a' 3.1% | ' the' 2.0%
#   p > 1%: 15 tokens; p > 0.1%: 106; 90% of the probability: 263 tokens
#
# Every position's guess (row i predicts token i+1):
#   'The' -> ' following' 44.8% | 'The capital' -> ' of' 72.8% (right) |
#   'The capital of' -> ' the' 18.8% | '... France' -> ' is' 69.9% (right) |
#   '... is' -> ' Paris' 30.2%
#
# | prediction                         | result                                     |
# |------------------------------------|--------------------------------------------|
# | 1. P(' Paris') = 75%               | 30.2%: top-1, but far less sure than      |
# |                                    | expected                                   |
# | 2. top food 'Pizza' 17%            | ' pizza' is the top FOOD at 4.1% (rank 4); |
# |                                    | the top token is a blank ' ______' 13.9%   |
# | 3. 7 tokens above 1%               | 15 for both prompts                        |
# | 4. 5 rows: "computed at each layer,| half right: every position gets a full    |
# |    we only learn from the last"    | prediction; we only USE the last one when |
# |                                    | generating. In TRAINING all rows are used |
#
# Observations:
# - The model is less sure than a human: ' Paris' gets 30%, not ~100%. The rest
#   goes to OTHER WAYS TO CONTINUE THE TEXT, not to other cities: a blank
#   (' ______'), a colon and newline, ' located', ' the' ("the city of Paris").
#   The model predicts the next TOKEN of a document, not the answer to a question.
# - Blanks win for 'My favourite food is': raw text with no chat template looks
#   like a fill-in-the-blank worksheet, which this model saw often in training.
#   The prompt format changes the distribution (steps 2-5 use it on purpose).
# - Confident vs open prompts: 90% of the probability sits on 25 tokens for the
#   France prompt and on 263 for the food prompt. Top-p (step 4) uses exactly this:
#   a fixed p keeps few tokens when the model is sure and many when it is not.
# - 5 rows: the model is causal (each position sees only tokens before it), so one
#   forward pass makes a prediction at EVERY position at once. In training each
#   row is compared with the real next token: 5 lessons from one sentence. In
#   generation we read only the last row; the earlier rows' work is what the KV
#   cache keeps (step 6).
# - Logits are unbounded scores (-16 .. 17), not probabilities. Only differences
#   matter: softmax(x + c) = softmax(x), so subtracting the max (as done by hand)
#   avoids overflow without changing the result.
