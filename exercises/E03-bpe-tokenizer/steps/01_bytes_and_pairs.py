"""Step 1: text to UTF-8 bytes; count adjacent byte pairs.

Run:  python -m uv run python steps/01_bytes_and_pairs.py
(no API calls, no cost)

Concept: a tokenizer never sees "characters". Text is first turned into UTF-8
bytes (numbers 0-255), so ANY text is encodable with a starting vocabulary of
just 256 tokens. UTF-8 uses 1 byte for ASCII, 2-4 bytes for everything else.
BPE then looks for the most frequent ADJACENT pair of tokens and merges it into
a new token (step 2). This step only does the counting.

PREDICT FIRST (owner's predictions, 2026-12-12, after 45 min of the video):
  bytes in "hello":   5
  bytes in "héllo":   6
  bytes in "नमस्ते":   at least 12 (assumed at least 2 bytes per symbol); wants to
                      see every value
  bytes in "👋":      4
  most common adjacent byte pair in English:  not given
  why Hindi costs more tokens than English:   "the tokenizer is trained on English
                      text, so most Hindi characters don't get merged into higher-
                      level word tokens and we get a token per character" (sent
                      after the run; owner had not seen the answer)
"""

import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252, which has no Hindi

SAMPLES = ["hello", "héllo", "नमस्ते", "👋"]

# A small synthetic English paragraph (written for this exercise).
ENGLISH = (
    "The team met on Monday to review the security report. The report showed that "
    "the attackers used a phishing email to steal a password, and then moved through "
    "the network for three weeks before anyone noticed. The team agreed that the "
    "first fix is training, and the second is to turn on two-factor sign-in for "
    "every account. They will meet again in the morning to check the results."
)
HINDI = "टीम ने सोमवार को सुरक्षा रिपोर्ट की समीक्षा की। रिपोर्ट से पता चला कि हमलावरों ने पासवर्ड चुराने के लिए फ़िशिंग ईमेल का इस्तेमाल किया।"


def show(text: str) -> None:
    """Every code point (what Unicode calls a character) and its UTF-8 bytes."""
    data = text.encode("utf-8")
    print(f"\n{text!r}: {len(text)} code points -> {len(data)} bytes")
    for ch in text:
        b = ch.encode("utf-8")
        print(f"  {ch!r:8} U+{ord(ch):05X}  {len(b)} byte(s)  {list(b)}")


def pair_counts(ids: list[int]) -> Counter:
    """Count each adjacent pair: [a, b, c] -> (a, b), (b, c)."""
    return Counter(zip(ids, ids[1:]))


def label(pair: tuple[int, int]) -> str:
    return repr(bytes(pair).decode("utf-8", errors="replace"))


print("=== 1. Bytes per sample ===")
for s in SAMPLES:
    show(s)

print("\n=== 2. Adjacent byte pairs in an English paragraph ===")
ids = list(ENGLISH.encode("utf-8"))
counts = pair_counts(ids)
print(f"{len(ENGLISH)} characters, {len(ids)} bytes, {len(counts)} distinct pairs")
for pair, n in counts.most_common(10):
    print(f"  {str(pair):12} {label(pair):8} x{n}")

print("\n=== 3. Same idea, English vs Hindi ===")
for name, text in [("English", ENGLISH), ("Hindi", HINDI)]:
    data = text.encode("utf-8")
    print(f"  {name:8} {len(text):4} code points  {len(data):4} bytes  "
          f"{len(data) / len(text):.2f} bytes per code point")

# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-12, Python 3.12.10, no dependencies.
#
# | sample  | predicted          | actual                        |
# |---------|--------------------|-------------------------------|
# | hello   | 5                  | 5   (5 code points x 1 byte)  |
# | héllo   | 6                  | 6   (é = 2 bytes: 195 169)    |
# | नमस्ते    | at least 12        | 18  (6 code points x 3 bytes) |
# | 👋      | 4                  | 4   (1 code point, 4 bytes)   |
#
# Top pairs in the English paragraph (380 bytes, 162 distinct pairs):
#   ' t' x21, 'he' x13, 'e ' x13, 'th' x12, 'or' x9, ' a' x9
#   ('. ' x3, ', ' x2: the owner's guess for the top pair, sent while the run was
#   in progress, before seeing its output)
# English 1.00 bytes per code point; Hindi 2.64 (spaces and the danda are 1 byte,
# Devanagari letters 3).
#
# Observations:
# - All four byte counts right. The Hindi miss was in the unit: the word LOOKS like
#   3-4 letters but is 6 code points (स + ् + त render together as one glyph "स्त";
#   े is a vowel sign attached to त), and every Devanagari code point is 3 bytes.
#   What a reader sees as a letter, what Unicode counts and what UTF-8 stores are
#   three different counts.
# - Every non-ASCII byte is 128-255 and every Devanagari letter starts 224, 164 or
#   224, 165. Checked on the Hindi sentence: (224,164) x84, (224,165) x26,
#   (32,224) x24. So in Hindi the top pairs are pieces of single letters:
#   BPE's first merges on Hindi rebuild single LETTERS, where on English they
#   already build word pieces (' t', 'he', 'th' -> ' the').
# - Top-pair guess '. ' or ', ' was wrong but reasonable: punctuation is followed
#   by a space every time, but there are only 5 sentences (the last period ends the text). A space before a word
#   starting with t (' the', ' that', ' to', ' team') occurs 21 times. Pair counts
#   reward what is frequent, not what is regular.
# - Why Hindi costs more: prediction right on the cause (few Hindi merges learned
#   from mostly-English training text). Refinement: with NO Hindi merges it falls
#   back to bytes, so up to a token per BYTE (18 for नमस्ते), not per character.
#   Plus 2.6x more bytes per character to start with. Step 5 measures it.
# - The first crash was the Windows console (cp1252) failing to PRINT Hindi: an old
#   256-symbol encoding that cannot hold it. UTF-8 bytes avoid exactly this.
