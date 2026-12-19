"""Step 6: our book tokenizer vs real ones (GPT-4 and GPT-4o) on the same texts.

Run:  python -m uv run python steps/06_real_tokenizer.py
(no API calls, no cost; tiktoken downloads each vocabulary file once, then caches it)

Concept: real tokenizers use the same algorithm we built (byte-level BPE with a
regex pre-split), but they are trained on a huge mix of web text, code and many
languages, with vocabularies of ~100k (cl100k_base, GPT-4) and ~200k
(o200k_base, GPT-4o) instead of our 8k from one novel. Same text, different
tokenizer, different token count: this is why counts (and cost) differ between
models. Claude's tokenizer is not public; count it with the count_tokens API.

PREDICT FIRST (owner's predictions, 2026-12-19):
  1. Book held-out text: ours (4.04 chars/token, trained on this book) vs GPT-4:
     "ours will win"
  2. GPT-4 chars/token:  JSON 3.5,  Hindi 3.5   (ours: 1.31 and 0.39)
  3. GPT-4 -> GPT-4o (2x vocab), Hindi improves:  "a little"
"""

import sys

import tiktoken

from bpe import SAMPLES, book_body, chunks, encode, train_chunked

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

# English meaning of SAMPLES["Hindi"], to compare the price of the same message.
HINDI_IN_ENGLISH = ("Today the weather is very nice. In the evening we will go for a walk "
                    "in the park and then eat together.")

body = book_body()
cut = body.index("\n\n", int(len(body) * 0.9))     # same split as steps 4 and 5
held_out = body[cut:]
merges, vocab, _ = train_chunked(body[:cut], 8_000)

TOKENIZERS = {
    "ours 8k": (lambda t: [i for c in chunks(t) for i in encode(c, merges)],
                lambda i: vocab[i]),
}
for name, enc_name in [("GPT-4", "cl100k_base"), ("GPT-4o", "o200k_base")]:
    enc = tiktoken.get_encoding(enc_name)
    TOKENIZERS[name] = (lambda t, e=enc: e.encode(t), lambda i, e=enc: e.decode_single_token_bytes(i))

print("vocab sizes: ours 8,000 | GPT-4 "
      f"{tiktoken.get_encoding('cl100k_base').n_vocab:,} | GPT-4o {tiktoken.get_encoding('o200k_base').n_vocab:,}")

print("\n=== 1. Characters per token (higher = cheaper) ===")
texts = {"book, held out": held_out, **SAMPLES, "Hindi in English": HINDI_IN_ENGLISH}
print(f"  {'text':17} {'chars':>6}" + "".join(f" {n + ' tok':>11} {'c/t':>5}" for n in TOKENIZERS))
counts: dict[tuple[str, str], int] = {}
for tname, text in texts.items():
    line = f"  {tname:17} {len(text):6,}"
    for name, (enc, _) in TOKENIZERS.items():
        n = len(enc(text))
        counts[tname, name] = n
        line += f" {n:11,} {len(text) / n:5.2f}"
    print(line)

print("\n  Same message, Hindi tokens / English tokens:")
for name in TOKENIZERS:
    h, e = counts["Hindi", name], counts["Hindi in English", name]
    print(f"    {name:8} {h:4} / {e:3} = {h / e:.1f}x")

print("\n=== 2. What the pieces look like ===")
PREVIEW = {
    "JSON": SAMPLES["JSON"].split("\n")[1],
    "code indent": "\n        if item[\"qty\"] > 0:",
    "Hindi": "आज मौसम बहुत अच्छा है।",
    "prose": "Users can now upload photos",
    "emoji": "🎉🚀👋",
}
for label, text in PREVIEW.items():
    print(f"  {label}: {text!r}")
    for name, (enc, piece) in TOKENIZERS.items():
        ids = enc(text)
        shown = "|".join(repr(piece(i).decode("utf-8", "replace"))[1:-1] for i in ids)
        print(f"    {name:8} {len(ids):3} |{shown}|")

# RUN LOG
# 2026-12-19, tiktoken 0.14.0; vocab: ours 8,000 | cl100k 100,277 | o200k 200,019
#
# | text             | chars  | ours 8k        | GPT-4 (cl100k) | GPT-4o (o200k) |
# |                  |        | tokens   c/t   | tokens   c/t   | tokens   c/t   |
# |------------------|--------|----------------|----------------|----------------|
# | book, held out   | 72,310 | 17,906   4.04  | 17,179   4.21  | 17,090   4.23  |
# | modern prose     | 233    | 70       3.33  | 44       5.30  | 44       5.30  |
# | Python code      | 206    | 106      1.94  | 61       3.38  | 61       3.38  |
# | JSON             | 148    | 113      1.31  | 63       2.35  | 63       2.35  |
# | Hindi            | 83     | 215      0.39  | 84       0.99  | 24       3.46  |
# | emoji            | 11     | 42       0.26  | 29       0.38  | 17       0.65  |
# | Hindi in English | 103    | 26       3.96  | 24       4.29  | 24       4.29  |
#
# Same message, Hindi / English tokens:  ours 8.3x | GPT-4 3.5x | GPT-4o 1.0x
#
# Pieces:
#   Hindi 'आज मौसम बहुत अच्छा है।'  ours 58 (all bytes) | GPT-4 26 (bytes + some letters)
#                                    | GPT-4o 6: |आज| मौसम| बहुत| अच्छा| है|।|
#   JSON line   ours 43 | GPT-4 24: | "|user|":| {"|id|":| |482|1|,| ... |email|_verified|":|
#   code indent ours 16 | GPT-4 11: |\n|       | if| item|["|qty|"]| >| |0|:|
#   'Users can now upload photos'  ours 13 | GPT-4 5 (one token per word)
#
# | prediction                         | result                                       |
# |------------------------------------|----------------------------------------------|
# | 1. ours wins on the book           | wrong, but close: GPT-4 4.21 vs ours 4.04    |
# |                                    | (4% fewer tokens with 12x the vocab)         |
# | 2. GPT-4 JSON 3.5, Hindi 3.5       | both too high: JSON 2.35, Hindi 0.99.        |
# |                                    | (GPT-4o's Hindi is 3.46, almost your number) |
# | 3. GPT-4 -> GPT-4o Hindi: a little | wrong: a lot. 84 -> 24 tokens (3.5x fewer);  |
# |                                    | Hindi/English 3.5x -> 1.0x                   |
#
# Observations:
# - On its home turf our 8k tokenizer is within 4% of GPT-4's 100k one: matching
#   the training data buys about as much as 12x the vocabulary. Off its home turf
#   (modern prose, code, JSON) GPT-4 needs 40-45% fewer tokens.
# - Real tokenizers learn code and JSON on purpose: '":', '{"', '["', '"]' and
#   '_verified' are single tokens; whitespace runs are tokens. JSON is still the
#   most expensive ASCII text (2.35): structure costs tokens in every tokenizer.
#   Lesson for prompts/tool output: compact JSON or plain text is cheaper.
# - GPT-4's cl100k is still mostly byte-level for Hindi (0.99 chars/token, 3.5x
#   English for the same message). GPT-4o doubled the vocab largely to add other
#   languages, and its regex includes \p{M}, so whole Hindi words are one token
#   (|अच्छा|) and Hindi costs the same as English: 1.0x.
# - Prediction 3 assumed doubling the vocab spreads evenly. It doesn't: the new
#   100k tokens went where the old tokenizer was worst. Vocab size matters less
#   than WHAT the vocab was trained on (step 4's "diminishing returns" holds for
#   one kind of text; a new language is a new curve).
# - Emoji are still byte-level-ish everywhere (GPT-4o: 2 tokens per emoji).
# - English prose and the Hindi-in-English line get identical counts from GPT-4
#   and GPT-4o: the extra vocab did not change English at all.
# - Same text, three tokenizers, three counts (e.g. JSON 113 / 63 / 63, Hindi
#   215 / 84 / 24). Never estimate one model's tokens with another's tokenizer;
#   for Claude, use the count_tokens API (E01 saw ~47 tokens for a "30-token" line).
