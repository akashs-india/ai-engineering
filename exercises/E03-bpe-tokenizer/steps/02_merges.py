"""Step 2: merge the most frequent pair into a new token; repeat N times.

Run:  python -m uv run python steps/02_merges.py
(no API calls, no cost)

Concept: training a BPE tokenizer is just step 1 in a loop. Count adjacent pairs,
give the most frequent pair a new ID (256, 257, ...), replace it everywhere, and
repeat. The ordered list of merges IS the trained tokenizer. Each merge makes the
text shorter by the number of times that pair occurred. Merges can build on
earlier merges ("th" + "e" -> "the"), so tokens grow into word pieces.
The code lives in bpe.py so steps 3-5 can reuse it.

PREDICT FIRST (owner's predictions, 2026-12-18, on the 380-byte paragraph, 20 merges):
  tokens left after 20 merges (~340, ~280 or ~190):  ~280
  will " the" become a single token within 20 merges:  yes
  will any merge join the end of one word to the start of the next ("e t"):
                      "could, but hard to predict manually"
"""

from bpe import ENGLISH, train

NUM_MERGES = 20

print(f"Training on {len(ENGLISH.encode('utf-8'))} bytes, {NUM_MERGES} merges:\n")
merges, vocab, ids = train(ENGLISH, NUM_MERGES, verbose=True)

start = len(ENGLISH.encode("utf-8"))
print(f"\n{start} tokens -> {len(ids)} tokens ({len(ids) / start:.0%} left, "
      f"{start / len(ids):.2f} bytes per token), vocabulary 256 -> {len(vocab)}")

print("\nThe paragraph as tokens (| marks token boundaries):")
print("|" + "|".join(vocab[i].decode("utf-8", errors="replace") for i in ids) + "|")

# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-18, Python 3.12.10, no dependencies.
#
# | question                          | predicted | actual                                   |
# |-----------------------------------|-----------|------------------------------------------|
# | tokens left after 20 merges       | ~280      | 258 (68%; 1.47 bytes per token)           |
# | " the" one token within 20?       | yes       | yes, merge 5 (' t' + 'he'), x8            |
# | merge across a word boundary?     | "could"   | yes: ' the ' (8), ' to ' (17), '. ' then  |
# |                                   |           | '. The' (19), 'ed th' (20)                |
#
# Merges 1-20: ' t', 'he', 'or', ' a', ' the', 'in', 're', ' the ', 'on', 'ed',
# 'The', ' to', ' th', 'ea', ' m', 'et', ' to ', '. ', '. The', 'ed th'.
#
# Observations:
# - Shrinkage right (closest option). It slows down: merge 1 saved 21 tokens,
#   merge 20 saved 3. Each merge saves only as many tokens as its pair occurs, and
#   the frequent pairs go first. That is why real tokenizers need ~50k-200k merges.
# - Merges build on merges: 256 ' t' + 257 'he' -> 260 ' the' -> 263 ' the '.
# - Cross-word merges happen as soon as a phrase repeats: ' the ', ' to ', '. The'
#   and 'ed th' ("showed that", "moved through", "agreed that"). 'ed th' is pure
#   overfitting to this paragraph. Real tokenizers (GPT-2 onwards) first SPLIT the
#   text into words with a regex and merge only inside a piece, so a token never
#   spans two words. That is the part of the video after encode/decode (step 5).
# - 'The' (merge 11) and ' the' (merge 5) are different tokens: capital letter
#   and leading space each make a new token.
# - The token view shows rare words stay as single letters: |s|e|c|u|r|i|t|y|.
#   20 merges on 380 bytes learn only this paragraph's commonest pieces.
