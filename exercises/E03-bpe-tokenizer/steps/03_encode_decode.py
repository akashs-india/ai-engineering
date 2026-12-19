"""Step 3: encode() and decode(); check the round trip.

Run:  python -m uv run python steps/03_encode_decode.py
(no API calls, no cost)

Concept: the merge list from step 2 is the tokenizer. decode unpacks each token
into its bytes and reads them as UTF-8. encode turns text into bytes and replays
the merges in the order they were learned (earliest first), because later merges
are built from earlier ones (' the' needs ' t' and 'he' to exist first).
The test that matters: decode(encode(x)) == x for any text. Lossless.

PREDICT FIRST (owner's predictions, 2026-12-18, tokenizer = step 2's 20 merges):
  1. decode(encode(x)) == x for every text, Hindi and emoji too:  yes
  2. encode(decode(ids)) == ids for every list of IDs:  yes ("if encode and decode
     use the same token set, the same ids should come back"), hedged: "hard to say
     without working through the example"
  3. a new sentence compresses better / worse / same as the paragraph (1.47 bytes
     per token):  not answered ("hard to say without working through the example")
  4. tokens for नमस्ते:  "likely 18 itself, unless one of the new tokens made by
     joining 2 bytes is luckily one of the Hindi characters"
"""

import sys

from bpe import ENGLISH, decode, encode, train

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

merges, vocab, _ = train(ENGLISH, 20)


def show(ids: list[int]) -> str:
    return "|" + "|".join(vocab[i].decode("utf-8", errors="replace") for i in ids) + "|"


print("=== 1. Round trip: decode(encode(x)) == x ===")
TEXTS = {
    "training paragraph": ENGLISH,
    "new sentence": "The attackers sent the report to the team.",
    "unseen words": "Zebras quickly jumped over vexing fjords.",
    "Hindi": "नमस्ते",
    "emoji": "👋 hello 🔐",
    "code": 'def f(x):\n    return {"id": x}',
}
for name, text in TEXTS.items():
    ids = encode(text, merges)
    n_bytes = len(text.encode("utf-8"))
    ok = decode(ids, vocab) == text
    print(f"  {name:19} {n_bytes:4} bytes -> {len(ids):4} tokens "
          f"({n_bytes / len(ids):.2f} bytes/token)  round trip {'OK' if ok else 'FAILED'}")
    if len(text) < 60:
        print(f"  {'':19} {show(ids)}")

print("\n=== 2. The other direction: encode(decode(ids)) == ids ? ===")
CASES = {
    "encoder's own output": encode("the report", merges),
    "half of न: [224, 164]": [224, 164],
    "' t' as two bytes: [32, 116]": [32, 116],
}
for name, ids in CASES.items():
    text = decode(ids, vocab)
    back = encode(text, merges)
    print(f"  {name:30} ids {ids} -> text {text!r} -> ids {back}  "
          f"{'same' if back == ids else 'DIFFERENT'}")

# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-18, Python 3.12.10, no dependencies; 20-merge tokenizer from step 2.
#
# | text               | bytes | tokens | bytes/token | round trip |
# |--------------------|-------|--------|-------------|------------|
# | training paragraph | 380   | 258    | 1.47        | OK         |
# | new sentence       | 42    | 26     | 1.62        | OK         |
# | unseen words       | 41    | 38     | 1.08        | OK         |
# | Hindi नमस्ते         | 18    | 18     | 1.00        | OK         |
# | emoji              | 15    | 14     | 1.07        | OK         |
# | code               | 30    | 29     | 1.03        | OK         |
#
# encode(decode(ids)):  own output -> same;  [224, 164] -> '\ufffd' -> [239, 191, 189];
#                       [32, 116] -> ' t' -> [256].
#
# | prediction                          | result                                    |
# |-------------------------------------|-------------------------------------------|
# | 1. text round trip always holds     | right: 6/6, incl. Hindi, emoji, code      |
# | 2. ids round trip always holds      | wrong: 2 of 3 cases came back DIFFERENT   |
# | 3. new sentence compression         | not answered; it compressed BETTER (1.62) |
# | 4. नमस्ते = 18 unless lucky merge      | right: 18 (no merge touched bytes >= 128) |
#
# Observations:
# - text -> ids -> text is lossless for ANY text: bytes cover everything, and every
#   token unpacks to exact bytes. Unseen text just gets fewer merges, never errors.
# - ids -> text -> ids is NOT guaranteed, two ways:
#   a) invalid UTF-8: [224, 164] is half of न; decode turns it into the replacement
#      character U+FFFD, whose own bytes are 239 191 189. The original is lost.
#      A model can generate such ids one token at a time, so streaming output
#      must buffer bytes until a character is complete.
#   b) non-canonical ids: [32, 116] is valid but the encoder would never produce it
#      (it always merges to 256 ' t'). Many id lists spell the same text; encode
#      returns only one of them. So "same text" does not mean "same ids".
# - Prediction 4's reasoning was exactly right: the 20 merges were all ASCII pairs,
#   so Hindi bytes (all >= 128) and emoji bytes stay one token each.
# - The new sentence did better than the training paragraph because it reuses the
#   paragraph's commonest phrases (' the ', 'The', ' to', 'report'). Unseen words
#   ("Zebras quickly...") got almost nothing: 1.08. Compression = overlap with the
#   training text, which is why the tokenizer's training mix decides who pays more.
# - 'the report' (no leading space) became |t|he| |re|p|or|t|: ' the' exists only
#   with a leading space. Same word, different tokens, depending on position.
# - The code's 4-space indent is 4 tokens. GPT-4's tokenizer learned whitespace runs
#   as single tokens for exactly this reason (step 5/6).
