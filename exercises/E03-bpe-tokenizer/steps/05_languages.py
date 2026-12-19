"""Step 5: what the book tokenizer charges for text that does not look like the book.

Run:  python -m uv run python steps/05_languages.py
(no API calls, no cost; retrains step 4's 8k tokenizer in ~2s)

Concept: a tokenizer is cheap only on text like its training data. Merges are
learned from pair counts in the training text, so anything rare there (code
symbols, JSON quoting, Devanagari, emoji) never gets merged and falls back to
small pieces, in the worst case one token per byte. Characters per token
(higher = cheaper) is the price tag. Every sample below is synthetic, written
for this exercise.

PREDICT FIRST (owner's predictions, 2026-12-19, tokenizer = step 4's vocab 8,000):
  1. Cheapest to most expensive (characters per token):
     modern prose, Python code, JSON, Hindi, emoji
  2. Hindi:  "mostly character-level tokens"
  3. 4-space indents in the code:  "they should be one token"
"""

import sys

from bpe import book_body, chunks, encode, train_chunked

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

SAMPLES = {
    "modern prose": (
        "The startup shipped a new mobile app last week. Users can now upload photos, "
        "track their orders, and chat with support from their phones. Early reviews "
        "praise the clean design, but some people reported that notifications arrive late."
    ),
    "Python code": (
        "def total_price(items, tax_rate=0.08):\n"
        "    subtotal = 0\n"
        "    for item in items:\n"
        "        if item[\"qty\"] > 0:\n"
        "            subtotal += item[\"price\"] * item[\"qty\"]\n"
        "    return round(subtotal * (1 + tax_rate), 2)\n"
    ),
    "JSON": (
        '{\n  "user": {"id": 4821, "name": "Priya", "email_verified": true},\n'
        '  "orders": [\n    {"sku": "A-102", "qty": 2},\n    {"sku": "B-77", "qty": 1}\n  ]\n}'
    ),
    "Hindi": "आज मौसम बहुत अच्छा है। हम शाम को पार्क में टहलने जाएंगे और फिर साथ में खाना खाएंगे।",
    "emoji": "🎉🚀👋😊🔥👍🙏🎂🌧️☕",
}

body = book_body()
cut = body.index("\n\n", int(len(body) * 0.9))     # same split as step 4
train_text, held_out = body[:cut], body[cut:]
merges, vocab, _ = train_chunked(train_text, 8_000)


def tokenize(text: str) -> list[int]:
    return [i for c in chunks(text) for i in encode(c, merges)]


def show(ids: list[int]) -> str:
    return "|" + "|".join(repr(vocab[i].decode("utf-8", "replace"))[1:-1] for i in ids) + "|"


print("=== 1. Price per kind of text (vocab 8,000, trained on the book) ===")
print(f"  {'text':14} {'chars':>6} {'bytes':>6} {'tokens':>7} {'chars/token':>12} {'bytes/token':>12}")
rows = {"book, held out": held_out, **SAMPLES}
for name, text in rows.items():
    ids = tokenize(text)
    nb = len(text.encode("utf-8"))
    print(f"  {name:14} {len(text):6,} {nb:6,} {len(ids):7,} {len(text) / len(ids):12.2f} {nb / len(ids):12.2f}")

print("\n=== 2. What the pieces look like ===")
PREVIEW = {"modern prose": SAMPLES["modern prose"][:60], "Python code": SAMPLES["Python code"].split("\n")[3],
           "JSON": SAMPLES["JSON"].split("\n")[1], "Hindi": "आज मौसम", "emoji": "🎉🚀"}
for name, first in PREVIEW.items():
    ids = tokenize(first)
    print(f"  {name}: {first!r}  ({len(ids)} tokens)\n    {show(ids)}")
    if name in ("Hindi", "emoji"):
        print(f"    ids: {ids}   (each id < 256 is one raw byte; printed alone it is not valid UTF-8)")

print("\n=== 3. Hindi: the regex and the bytes ===")
word = "अच्छा"
print(f"  {word!r}: code points {[f'U+{ord(c):04X}' for c in word]}")
print(f"  regex chunks: {chunks(word)}   (vowel signs and the virama are marks, \\p{{M}}, not letters)")
print(f"  bytes {len(word.encode())}, tokens {len(tokenize(word))}: {tokenize(word)}")
hindi_tokens = [vocab[i] for i in vocab if b"\xe0\xa4" in vocab[i] or b"\xe0\xa5" in vocab[i]]
print(f"  tokens in the 8k vocab containing Devanagari bytes (E0 A4 / E0 A5): {len(hindi_tokens)}")

print("\n=== 4. Indentation ===")
for line in ["\n    subtotal = 0", "\n        if x:", "\n            y"]:
    print(f"  {line!r:22} chunks {chunks(line)}\n  {'':22} tokens {show(tokenize(line))}")
space_runs = sorted(len(vocab[i]) for i in vocab if set(vocab[i]) == {32} and len(vocab[i]) > 1)
nl_space = [vocab[i] for i in vocab if vocab[i].startswith(b"\n") and len(vocab[i]) > 1]
print(f"  space-only tokens in vocab: {len(space_runs)}, lengths {space_runs[:12]}...")
print(f"  tokens starting with newline: {nl_space[:8]}")

# RUN LOG
# 2026-12-19, tokenizer = step 4's 8k vocab (book, first 90%)
#
# | text           | chars  | bytes  | tokens | chars/token | bytes/token |
# |----------------|--------|--------|--------|-------------|-------------|
# | book, held out | 72,310 | 73,334 | 17,906 | 4.04        | 4.10        |
# | modern prose   | 233    | 233    | 70     | 3.33        | 3.33        |
# | Python code    | 206    | 206    | 106    | 1.94        | 1.94        |
# | JSON           | 148    | 148    | 113    | 1.31        | 1.31        |
# | Hindi          | 83     | 215    | 215    | 0.39        | 1.00        |
# | emoji          | 11     | 42     | 42     | 0.26        | 1.00        |
#
# Pieces:  prose  |The| start|up| sh|i|pped| ... | m|ob|ile| app| ... |U|ser|s|
#          JSON   |"|us|er|"|:| |{|"|id|"|:| 4|8|2|1|,| ... |"|em|ail|_|ver|ified|"|
#          Hindi  'आज मौसम' -> 19 tokens, all raw bytes: [224,164,134, 224,164,156, 32, ...]
#          emoji  '🎉🚀' -> 8 tokens: [240,159,142,137, 240,159,154,128]
# Devanagari tokens in the 8k vocab: 0.
# Regex on 'अच्छा': ['अच', '्', 'छ', 'ा']: the word is cut at every vowel sign/virama.
# Indents: '\n    subtotal' -> chunks '\n   ' + ' subtotal' -> |\n|   | sub|t|ot|al|
#          8 spaces -> |\n    |   | if|,  12 spaces -> |\n|           | y|
#
# | prediction                               | result                                   |
# |------------------------------------------|------------------------------------------|
# | 1. prose > code > JSON > Hindi > emoji   | right, exactly: 3.33 > 1.94 > 1.31 >     |
# |                                          | 0.39 > 0.26 chars/token                  |
# | 2. Hindi mostly character-level tokens   | worse: byte-level. 3 tokens per letter,  |
# |                                          | 1.00 bytes/token, 0 Devanagari merges    |
# | 3. 4-space indent = one token            | wrong in detail: always 2 tokens (newline|
# |                                          | + spaces), and the last space moves onto |
# |                                          | the next word. Cheap, but not one        |
#
# Observations:
# - Price follows similarity to the training text: the book's own held-out 4.04,
#   modern prose 3.33 (Austen never wrote 'startup', 'mobile', 'app'), code 1.94,
#   JSON 1.31. JSON is worst of the ASCII texts: every quote, colon and brace is
#   its own token, and keys like "email_verified" split into 6 pieces.
# - Hindi is not "one token per character", it is one token per BYTE: the book
#   has no Devanagari, so no merge ever touched bytes E0 A4 / E0 A5. Each letter
#   costs 3 tokens. The same sentence in English ('Today the weather is very
#   nice. In the evening we will go for a walk in the park and then eat
#   together.') is 26 tokens vs 215: Hindi costs ~8x for the same meaning.
#   Real tokenizers are trained on multilingual data, which narrows this gap
#   but rarely closes it (step 6).
# - The GPT-2 regex also hurts Hindi: \p{L} does not include vowel signs and the
#   virama (\p{M}, combining marks), so 'अच्छा' is cut into 4 chunks and merges
#   can never rebuild the whole word. Newer patterns (GPT-4o's) add \p{M}.
# - Emoji: 4 bytes each, 4 tokens each, 0.26 chars/token. '🌧️' is two code points
#   (cloud + variation selector U+FE0F), 7 bytes.
# - Indents: `\s+(?!\S)` takes all spaces but the last, which rides on the next
#   word (' subtotal'). The spaces get tokens only because the title page had
#   space runs; '\n    ' (4) is a token but '\n   ' (3) is not. A code-trained
#   tokenizer learns indents on purpose (GPT-4 has whitespace runs as tokens).
# - Context, cost and rate limits are counted in tokens, so the same content in
#   JSON or Hindi uses ~3-8x more of all three than plain English does.
