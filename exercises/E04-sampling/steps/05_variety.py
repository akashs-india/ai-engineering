"""Step 5: generate 10 times per setting; measure variety and repetition.

Run:  python -m uv run python steps/05_variety.py
(local model, no API calls, no cost; a few minutes on CPU)

Concept: one sample says little. To judge a sampling setting, generate many
times and measure: how many outputs differ, how many share an opening, how much
each output repeats itself, and how many tokens the raw model found unlikely.
Uses generate() with the KV cache and 10 samples per batch (step 4 checked the
mechanism by hand). The model's shipped generation_config is replaced by a blank
one, so only the settings passed here apply (step 2: Qwen's defaults include
repetition_penalty 1.1, applied even without sampling).

PREDICT FIRST (owner's predictions, 2026-12-20):
  1. Distinct cat names out of 10:  greedy 1, Qwen default 8, T 1.0 no cut 10
  2. Qwen default stories sharing the same first 5 tokens:  0
  3. Repetition inside one story, most -> least:  greedy, Qwen default,
     T 1.0 top-p 0.9, T 1.0 no cut
"""

from collections import Counter

import torch
from transformers import GenerationConfig

from model import model, tok

torch.manual_seed(0)
model.generation_config = GenerationConfig(
    bos_token_id=tok.bos_token_id, eos_token_id=[tok.eos_token_id, tok.pad_token_id],
    pad_token_id=tok.pad_token_id)

N = 10
SETTINGS = {
    "greedy": dict(do_sample=False),
    "Qwen default (T0.7 k20 p0.8)": dict(do_sample=True, temperature=0.7, top_k=20, top_p=0.8),
    "T1.0, no cut": dict(do_sample=True, temperature=1.0, top_k=0, top_p=1.0),
    "T1.0, top-p 0.9": dict(do_sample=True, temperature=1.0, top_k=0, top_p=0.9),
}


def generate(prompt_ids: list[int], n_new: int, cfg: dict) -> list[list[int]]:
    ids = torch.tensor([prompt_ids])
    n = N if cfg["do_sample"] else 1                       # greedy: one is enough...
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=n_new, num_return_sequences=n,
                             repetition_penalty=1.0, **cfg)
    seqs = [row[len(prompt_ids):].tolist() for row in out]
    seqs = [[t for t in s if t != tok.pad_token_id] for s in seqs]
    return seqs * (N // n)                                 # ...it is identical every time


def repeated_4grams(ids: list[int]) -> float:
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def rare_tokens(prompt_ids: list[int], new: list[int]) -> int:
    """How many generated tokens had raw (T=1) probability < 1%. One forward pass."""
    full = torch.tensor([prompt_ids + new])
    with torch.no_grad():
        probs = torch.softmax(model(full).logits[0], -1)
    n = len(prompt_ids)
    return sum(float(probs[n - 1 + i, t]) < 0.01 for i, t in enumerate(new))


print("=== 1. 'Suggest one name for a pet cat. Reply with just the name.' (chat format) ===")
chat = tok.apply_chat_template(
    [{"role": "user", "content": "Suggest one name for a pet cat. Reply with just the name."}],
    tokenize=False, add_generation_prompt=True)
chat_ids = tok(chat).input_ids
for name, cfg in SETTINGS.items():
    names = [tok.decode(s, skip_special_tokens=True).strip().strip(".!\"'") for s in generate(chat_ids, 12, cfg)]
    c = Counter(names)
    print(f"  {name:30} {len(c):2} distinct: " + ", ".join(f"{k} x{v}" for k, v in c.most_common()))

print("\n=== 2-3. 'Once upon a time', 100 new tokens, 10 samples per setting ===")
story_ids = tok("Once upon a time").input_ids
print(f"  {'setting':30} {'distinct':>8} {'same first-5':>12} {'rep. 4-grams':>13} "
      f"{'rare tok':>9} {'distinct-2':>10}")
samples = {}
for name, cfg in SETTINGS.items():
    seqs = generate(story_ids, 100, cfg)
    samples[name] = seqs
    openings = Counter(tuple(s[:5]) for s in seqs)
    top_open, top_n = openings.most_common(1)[0]
    rep = sum(repeated_4grams(s) for s in seqs) / N
    rare = sum(rare_tokens(story_ids, s) for s in seqs) / N
    bigrams = [tuple(s[i:i + 2]) for s in seqs for i in range(len(s) - 1)]
    d2 = len(set(bigrams)) / len(bigrams)
    print(f"  {name:30} {len({tuple(s) for s in seqs}):8} {top_n:12} {rep:13.0%} {rare:9.1f} {d2:10.0%}")
    samples[name + " opening"] = (tok.decode(list(top_open)), top_n)

print("\n  most common opening (first 5 tokens) per setting:")
for name in SETTINGS:
    text, n = samples[name + " opening"]
    print(f"    {name:30} {text!r} x{n}")
print("\n  first 3 stories at Qwen default (first 120 chars):")
for s in samples["Qwen default (T0.7 k20 p0.8)"][:3]:
    print(f"    {tok.decode(s)[:120]!r}")
print("\n  first 2 stories at T1.0, no cut (first 120 chars):")
for s in samples["T1.0, no cut"][:2]:
    print(f"    {tok.decode(s)[:120]!r}")

print("\n=== 3b. Repetition needs length: 300 new tokens, 10 samples per setting ===")
for name, cfg in SETTINGS.items():
    seqs = generate(story_ids, 300, cfg)
    reps = sorted(repeated_4grams(x) for x in seqs)
    print(f"  {name:30} repeated 4-grams: mean {sum(reps) / N:.0%}, worst {reps[-1]:.0%}")

# RUN LOG
# 2026-12-20, Qwen2.5-0.5B-Instruct, float32, CPU, torch.manual_seed(0); full run 11.5 min
#
# 1. Cat names (chat format), 10 per setting:
# | setting           | distinct | names                                                   |
# |-------------------|----------|---------------------------------------------------------|
# | greedy            | 1        | Max x10                                                 |
# | Qwen default      | 4        | Max x5, Bella x2, Mittens x2, Luna                      |
# | T1.0, no cut      | 9        | Mia x2, Mi Chang, Rufus, Miya, NtextAlignIDAala, Helena,|
# |                   |          | Maxiceen, Whisker Requirement, Max                      |
# | T1.0, top-p 0.9   | 10       | fluffy white flame fierceroth, Bella, Fluffyfavorite,   |
# |                   |          | Mi Dog, Fido, Jenny, Matty, Max, Mi-Mi, Fluffy Fuzzy    |
#
# 2-3. 'Once upon a time', 10 samples per setting:
# | setting         | distinct | most common opening      | rare tok | distinct-2 | rep 4-grams  | rep 4-grams     |
# |                 | (100 tok)| (first 5 tokens)         | per story| (100 tok)  | 100 tok mean | 300 tok mean/max|
# |-----------------|----------|--------------------------|----------|------------|--------------|-----------------|
# | greedy          | 1        | ', there was a young' x10| 0.0      | 9%         | 0%           | 34% / 34%       |
# | Qwen default    | 10       | ', there was a young' x3 | 0.0      | 72%        | 1%           | 20% / 63%       |
# | T1.0, no cut    | 10       | all different (x1)       | 20.2     | 87%        | 2%           | 2% / 13%        |
# | T1.0, top-p 0.9 | 10       | all different (x1)       | 9.0      | 86%        | 1%           | 9% / 24%        |
# (greedy distinct-2 is low by construction: 10 identical copies)
#
# Qwen default stories: '... a group of 30 students who were preparing for a math
# competition', '... a young boy named Tom who loved to explore the woods',
# '... a little boy named Max who loved to play with his toys'.
# T1.0 no cut: '\n\n\n\n\n\n\nThis was 1353, and King Edward III was marching on this
# small outpost of a hostile British tribe.', '..., near the Midway Atoll, Australia, ...'
#
# | prediction                                | result                                |
# |-------------------------------------------|---------------------------------------|
# | 1. names: greedy 1, default 8, T1.0 10    | 1 right; default 4 (half were Max);   |
# |                                           | T1.0 9, about a third not names       |
# | 2. default stories sharing first 5: 0     | wrong: 3 of 10 open ', there was a    |
# |                                           | young'                                |
# | 3. repetition most -> least: greedy,      | right at 300 tokens: 34% > 20% > 9% > |
# |    default, top-p 0.9, no cut             | 2%. At 100 tokens all were 0-2%       |
#
# Observations:
# - Variety vs quality is one dial. More randomness: more distinct outputs, but
#   also more junk (rare tokens 0 -> 9 -> 20 per story; 'NtextAlignIDAala').
#   Less: clean but samey (Max x5, the same opening x3) and loops in long text.
# - Cutting only the bottom 10% (top-p 0.9) halved rare tokens (20.2 -> 9.0)
#   with no loss of variety (10 distinct, distinct-2 86% vs 87%).
# - Loops are a length problem: 0-2% at 100 tokens for every setting, 34% for
#   greedy at 300. Short tests hide them; evaluate at the lengths you ship.
# - The "safe" default loops too: mean 20%, and one sample hit 63%. Low T plus
#   a tight cut (~2 tokens kept per step) is close to greedy. That is why Qwen
#   also ships repetition_penalty 1.1, which this step turned off.
# - Report spread, not one run: Qwen default's mean 20% hides a 63% worst case
#   (the E02 lesson again: one run per config decides nothing).
# - For an API this means: the same prompt gives a distribution of answers.
#   Evaluate settings on many samples (distinct, junk, repetition), not one.
