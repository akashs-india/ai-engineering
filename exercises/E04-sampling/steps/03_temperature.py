"""Step 3: temperature: divide the logits by T, softmax, then SAMPLE (a weighted draw).

Run:  python -m uv run python steps/03_temperature.py
(local model, no API calls, no cost; ~2 minutes on CPU)

Concept: logits / T, then softmax. T < 1 stretches the gaps between scores (the
top token takes over); T > 1 shrinks them (probability leaks into the tail).
Sampling draws one token at random with those probabilities (torch.multinomial),
so the same prompt can give different text. One random seed is set at the start
so this whole script is repeatable, but each draw inside it is a fresh draw.
Interactive chart of the probabilities: https://claude.ai/artifact/WyeN7ZYDCfH6N6ktmFU9kU

PREDICT FIRST (owner's predictions, 2026-12-20). The P(' Paris') question was
answered by the chart and the e^(x/T) tables before predicting, so it is not
counted (T=0.2: 98.8%, T=1.5: 9.9%).
  1. 20 separate first-token draws at T=1.5 for 'The capital of France is':
     a. ' Paris' comes up:  2 times (20 x 9.9%)
     b. distinct tokens:    15
  2. Same 20 draws at T=0.2, distinct tokens:  1
  3. 50-token story from 'Once upon a time':  T=0.7 readable (implied, not
     stated), T=1.0 slightly odd, T=1.5 falling apart from about the 7th token
  4. Two T=0.7 stories identical:  "a good chance it might be the same"
"""

from collections import Counter

import torch

from model import logits_for, model, show, tok

torch.manual_seed(0)


def sample(logits: torch.Tensor, T: float) -> int:
    probs = torch.softmax(logits / T, -1)
    return int(torch.multinomial(probs, 1))


def story(prompt: str, T: float, n: int = 50) -> tuple[str, list[float]]:
    """Sample n tokens. Also record each chosen token's probability under the
    model's raw distribution (T=1), to measure how unusual the choices were."""
    ids = tok(prompt).input_ids
    raw_p = []
    for _ in range(n):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, -1]
        nxt = sample(logits, T)
        raw_p.append(float(torch.softmax(logits, -1)[nxt]))
        ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
    return tok.decode(ids[len(tok(prompt).input_ids):]), raw_p


print("=== 1-2. Separate first-token draws for 'The capital of France is' ===")
_, lg = logits_for("The capital of France is")
last = lg[-1]
for T in [1.5, 1.0, 0.2]:
    draws = [sample(last, T) for _ in range(20)]
    c = Counter(draws)
    paris = c.get(tok(" Paris").input_ids[0], 0)
    print(f"  T={T}: 20 draws -> ' Paris' x{paris}, {len(c)} distinct tokens")
    print("     ", " ".join(show(t) for t in draws))
    big = Counter(sample(last, T) for _ in range(1000))
    print(f"      1,000 draws: ' Paris' x{big.get(tok(' Paris').input_ids[0], 0)}, "
          f"{len(big)} distinct; most common: "
          + ", ".join(f"{show(t)} x{k}" for t, k in big.most_common(4)))

print("\n=== 3-4. 50-token stories from 'Once upon a time' ===")
for T, runs in [(0.7, 2), (1.0, 1), (1.5, 1)]:
    for r in range(runs):
        text, raw_p = story("Once upon a time", T)
        rare = sum(p < 0.01 for p in raw_p)
        first_rare = next((i + 1 for i, p in enumerate(raw_p) if p < 0.01), None)
        print(f"  T={T} run {r + 1}: {text!r}")
        print(f"      tokens the raw model gave < 1%: {rare} of {len(raw_p)}"
              f" (first at token {first_rare}); median raw p "
              f"{sorted(raw_p)[len(raw_p) // 2]:.0%}")

# RUN LOG
# 2026-12-20, Qwen2.5-0.5B-Instruct, float32, CPU, torch.manual_seed(0)
#
# Separate first-token draws for 'The capital of France is':
# | T   | P(' Paris') | 20 draws: Paris / distinct | 1,000 draws: Paris / distinct |
# |-----|-------------|----------------------------|-------------------------------|
# | 1.5 | 9.9%        | 1 / 15                     | 111 / 413                     |
# | 1.0 | 30.2%       | 6 / 11                     | 305 / 92                      |
# | 0.2 | 98.8%       | 20 / 1                     | 985 / 2                       |
#   T=1.5 draws: ' ______' 'AAA' ' (' ' ______' ' mainly' ' ______' ' deform' ' ('
#   ' ???' ' ___' ' ____' ':\n\n' ' deficient' ' _____' ' :\n' ':\n' ' lined'
#   ' Paris' ' ______' ' ______'
#   T=1.0 also drew ' Brussels' once.
#
# 50-token stories from 'Once upon a time' (raw p = chosen token's probability at T=1):
# | T   | run | raw p < 1%  | median raw p | text                                       |
# |-----|-----|-------------|--------------|--------------------------------------------|
# | 0.7 | 1   | 1 (tok 45)  | 55%          | ', there was a little girl named Lily. She |
# |     |     |             |              | lived in a small village far away from the |
# |     |     |             |              | big city. Lily loved to read books ...'    |
# | 0.7 | 2   | 2 (tok 7)   | 38%          | ', there was a man named Jim. He worked as |
# |     |     |             |              | a waiter at a small restaurant. ...'       |
# | 1.0 | 1   | 10 (tok 3)  | 8%           | ', the sky was suddenly gray with heavy    |
# |     |     |             |              | clouds ... Annoyed, the loss-prone         |
# |     |     |             |              | employees started feeling impatient,       |
# |     |     |             |              | impatient and desperate. Entranced,'       |
# | 1.5 | 1   | 41 (tok 4)  | 0%           | ' there was a gun slow leather bodies\n\n  |
# |     |     |             |              | Add images adjacent for labeling groups    |
# |     |     |             |              | or difficult-to的文章 Title:\nDeclutter宏大  |
# |     |     |             |              | 历史发展Window ... Jehovah Hيئةར mirrored     |
# |     |     |             |              | hands死去 before'                           |
#
# | prediction                              | result                                   |
# |-----------------------------------------|------------------------------------------|
# | 1a. T=1.5: ' Paris' 2 of 20             | 1 of 20 (expected ~2; 111 per 1,000)     |
# | 1b. T=1.5: 15 distinct                  | right: exactly 15                        |
# | 2.  T=0.2: 1 distinct                   | right: 20/20 Paris (1,000 draws: 2       |
# |                                         | distinct, 985 Paris)                     |
# | 3.  0.7 readable, 1.0 slightly odd,     | right on all three; 1.5 broke at token 4 |
# |     1.5 falls apart ~token 7            | (' gun slow leather bodies')             |
# | 4.  two T=0.7 runs probably the same    | wrong: Lily vs Jim, different from token |
# |                                         | 5 on                                     |
#
# Observations:
# - 9.9% per draw means ~2 in 20 on average, not exactly 2: we got 1. Over 1,000
#   draws it was 111 (11.1%), close to 9.9%. Small samples are noisy.
# - At T=1.5 the top 15 tokens hold only ~43% of the probability; the other
#   ~152k tokens share 57%. Each tail token is very unlikely, but together they
#   are the most likely outcome: 413 distinct tokens in 1,000 draws, including
#   'AAA', ' deform', ' deficient'.
# - Errors compound: one odd token becomes context for the next draw, which makes
#   the next distribution odder. At T=1.5 the story left English within ~20
#   tokens (Chinese, Arabic, Tibetan: the multilingual tail of a 152k vocab).
#   41 of 50 tokens were ones the raw model gave under 1%.
# - T=1.0 is the model's own distribution, yet it already wanders ('loss-prone
#   employees ... impatient, impatient'): median chosen token only 8%.
# - Sampling at T=0.7 is not "almost greedy" for a story: both runs open with
#   ', there was a' and split at token 5 ('little girl' vs 'man'), then never
#   meet again. One different token changes everything after it. This is why
#   the same API call gives different answers.
# - Lowering T trims the tail only softly; T=1.5 shows the real risk is the
#   57% of junk mass. Step 4 cuts the tail off directly (top-k, top-p).
