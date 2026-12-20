"""Step 2: greedy decoding, written by hand: score, take the top token, append, repeat.

Run:  python -m uv run python steps/02_greedy.py
(local model, no API calls, no cost)

Concept: generation is a loop. Greedy takes the argmax at every step, so there is
no randomness: the same prompt should give the same text. The loop here re-runs
the whole sequence every step (no KV cache; step 6 measures what that costs).

PREDICT FIRST (owner's predictions, 2026-12-20):
  1. Two runs of the same prompt give exactly the same text:  yes
  2. Repetition within 50 tokens:  "not sure why there should be repetition"
  3. 'The capital of France is' gives a sensible first sentence:  "should be sensible"
"""

import time

import torch

from model import model, show, tok

N_NEW = 50


def greedy(ids: list[int], n: int) -> tuple[list[int], list[float]]:
    ids = list(ids)
    chosen_p = []
    for _ in range(n):
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0, -1]
        probs = torch.softmax(logits, -1)
        nxt = int(probs.argmax())
        chosen_p.append(float(probs[nxt]))
        ids.append(nxt)
        if nxt == tok.eos_token_id:
            break
    return ids, chosen_p


def repeated_ngrams(ids: list[int], n: int = 4) -> float:
    """Share of n-token windows that already appeared earlier in the output."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / max(len(grams), 1)


chat = tok.apply_chat_template([{"role": "user", "content": "What is the capital of France?"}],
                               tokenize=False, add_generation_prompt=True)
PROMPTS = {
    "story (raw text)": "Once upon a time",
    "France (raw text)": "The capital of France is",
    "France (chat format)": chat,
}

for name, text in PROMPTS.items():
    prompt_ids = tok(text).input_ids
    runs = []
    for _ in range(2):
        t0 = time.perf_counter()
        out, ps = greedy(prompt_ids, N_NEW)
        runs.append((out, ps, time.perf_counter() - t0))
    (a, ps, secs), (b, _, _) = runs
    new = a[len(prompt_ids):]
    print(f"=== {name}: {len(prompt_ids)} prompt tokens ===")
    if name.endswith("(chat format)"):
        print(f"  prompt as the model sees it: {text!r}")
    print(f"  output: {tok.decode(new)!r}")
    print(f"  {len(new)} new tokens in {secs:.1f}s ({len(new) / secs:.1f} tok/s); "
          f"run 2 identical: {a == b}")
    print(f"  repeated 4-grams: {repeated_ngrams(new):.0%};  chosen-token prob: "
          f"mean {sum(ps) / len(ps):.0%}, min {min(ps):.0%}")
    print("  first 10 steps:", " ".join(f"{show(t)}({p:.0%})" for t, p in zip(new[:10], ps[:10])))
    print()

# Check against the library's own greedy decoding (do_sample=False).
# Qwen's generation_config.json ships repetition_penalty=1.1, which generate()
# applies even without sampling, so turn it off for a like-for-like comparison.
ids = torch.tensor([tok(PROMPTS["story (raw text)"]).input_ids])
mine, _ = greedy(ids[0].tolist(), N_NEW)
for rp in [1.1, 1.0]:
    with torch.no_grad():
        lib = model.generate(ids, max_new_tokens=N_NEW, do_sample=False, repetition_penalty=rp)[0].tolist()
    print(f"my greedy loop == model.generate(do_sample=False, repetition_penalty={rp}): {lib == mine}")

# Longer runs: does pure greedy (no penalty) start to loop? generate() uses the
# KV cache, so 300 tokens is quick.
print()
for name in ["story (raw text)", "France (raw text)"]:
    ids = torch.tensor([tok(PROMPTS[name]).input_ids])
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=300, do_sample=False, repetition_penalty=1.0)[0]
    new = out[ids.shape[1]:].tolist()
    text = tok.decode(new)
    print(f"=== {name}, 300 greedy tokens: repeated 4-grams {repeated_ngrams(new):.0%} ===")
    print(f"  last 300 chars: {text[-300:]!r}")

# RUN LOG
# 2026-12-20, Qwen2.5-0.5B-Instruct, float32, CPU (8 threads), no KV cache in my loop
#
# | prompt               | new tok | tok/s | run 2 same | repeated 4-grams | mean / min p |
# |----------------------|---------|-------|------------|------------------|--------------|
# | story (raw text)     | 50      | 3.4   | yes        | 0%               | 58% / 7%     |
# | France (raw text)    | 50      | 3.2   | yes        | 0%               | 57% / 14%    |
# | France (chat format) | 8 (eos) | 3.0   | yes        | 0%               | 96% / 87%    |
# | story, 300 tokens    | 300     |       |            | 34%              |              |
# | France, 300 tokens   | 300     |       |            | 42%              |              |
#
# story:  ', there was a young man named John who lived in a small village. John was
#          very curious about the world around him and always wanted to learn more. One
#          day, John decided to go on a journey to a faraway place to explore the world'
# France raw:  ' Paris. It is the largest city in Europe and the third largest city in the
#          world. It is located in the south of France, on the banks of the Seine River.
#          It is situated on the Île de la Cité, which is'
# France chat: 'The capital of France is Paris.<|im_end|>'
# France, end of 300 greedy tokens: '... It is a city of dreams, and it is a city of
#          reality. It is a city of beauty, and it is a city of wonder. Paris is a city
#          of love, and it is a city of hope. It is a city of dreams, and it is a city of
#          reality. It is a city of beauty, ...'   (an exact cycle)
#
# my loop == generate(do_sample=False): False with the shipped repetition_penalty=1.1,
# True with repetition_penalty=1.0. Qwen's generation_config.json also ships
# do_sample=true, temperature 0.7, top_p 0.8, top_k 20.
#
# | prediction                     | result                                          |
# |--------------------------------|-------------------------------------------------|
# | 1. both runs identical         | right: 3/3 prompts, token for token             |
# | 2. "not sure why it'd repeat"  | right at 50 tokens (0%); wrong at 300: 34% and  |
# |                                | 42% repeated 4-grams, France in an exact cycle  |
# | 3. France answer sensible      | fluent but WRONG (raw text): 'largest city in   |
# |                                | Europe', 'third largest in the world', 'south   |
# |                                | of France'. Chat format: correct and it stops   |
#
# Observations:
# - Greedy is deterministic: no randomness anywhere in argmax.
# - Why greedy loops: each step takes the single likeliest token, and text that
#   already appeared makes itself likelier (the model copies patterns from its own
#   context). Once a cycle starts, every token of it is the argmax again, and
#   greedy has no way out. The model's makers know: they ship
#   repetition_penalty=1.1, which generate() applies even with sampling off, so
#   "greedy" in the library was not pure greedy until I set it to 1.0.
# - Greedy is not "the most likely text": the chosen tokens averaged only ~57% for
#   raw prompts, with steps as low as 7% (' John'). Picking the top token at each
#   step is a local choice, not the best whole sentence.
# - Fluent and confident is not correct: every word of the raw France text is a
#   likely continuation, yet three claims are false. A 0.5B model has little room
#   for facts; the sampling method cannot add knowledge.
# - Format beats decoding: the chat template turned a 30% 'Paris' into a 99%
#   'Paris' and an end-of-turn token at 90%. The model was trained to answer and
#   stop inside that format; raw text just continues a document.
# - Speed: 3.0-3.4 tokens/s on CPU while re-running the whole sequence each step.
#   The 300-token runs used generate() with the KV cache (step 6 measures it).
