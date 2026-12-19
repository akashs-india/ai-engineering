"""Step 4: vocabulary size vs compression, on a real book, with a regex pre-split.

Run:  python -m uv run python steps/04_vocab_sizes.py
(no API calls, no cost; trains 7,744 merges in well under a minute)

Concept: GPT-2 does not run BPE on raw text. A regex first cuts the text into
word-like chunks (a word with its leading space, a run of digits, a run of
punctuation, whitespace) and merges happen only INSIDE a chunk. So no token can
span two words ('ed th' from step 2 becomes impossible), and training gets fast:
the book has ~127k words but far fewer DISTINCT chunks, so each distinct chunk
is processed once and its pair counts are weighted by how often it occurs.

Data: Pride and Prejudice (Project Gutenberg, public domain), body text only,
first 90% for training, last 10% held out. Tokens per word is measured on the
held-out part, so it tests the tokenizer on text it has not seen.

PREDICT FIRST (owner's predictions, 2026-12-19):
  1. GPT-2 regex split of 'Mr. Bennet’s daughter, aged 21.' (curly ’):
     Mr | . | Bennet | ’ | s | daughter | , | aged | 21 | .
     (written without the spaces, so whether a chunk keeps its leading space
     was not stated)
  2. Can 'ed th' still become a token?  "Yes, because during training we don't
     necessarily use regex"
  3. Held-out tokens per word (bytes only ~5.5):  500 -> 4.5,  2,000 -> 3.5,
     8,000 -> 2.7
  4. Gain from 2k to 8k vs from 500 to 2k:  smaller
"""

import sys
import time
from collections import Counter
from pathlib import Path

import regex

from bpe import encode

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
BOOK = Path(__file__).parent.parent / "data" / "pride_and_prejudice.txt"
SIZES = [500, 2_000, 8_000]


def book_body() -> str:
    """The text between Gutenberg's START and END markers, with \\n line endings."""
    text = BOOK.read_text(encoding="utf-8").replace("\r\n", "\n")
    start = text.index("\n", text.index("*** START OF")) + 1
    end = text.index("*** END OF")
    return text[start:end].strip()


def chunks(text: str) -> list[str]:
    return regex.findall(GPT2_PATTERN, text)


def train_chunked(text: str, vocab_size: int):
    """BPE on regex chunks. Each distinct chunk is stored once with its count.
    Pair counts are updated only for chunks that contain the merged pair."""
    counts = Counter(chunks(text))
    words = [list(c.encode("utf-8")) for c in counts]
    freq = list(counts.values())

    pair_count: Counter = Counter()
    where: dict[tuple[int, int], set[int]] = {}
    for w, (ids, f) in enumerate(zip(words, freq)):
        for p in zip(ids, ids[1:]):
            pair_count[p] += f
            where.setdefault(p, set()).add(w)

    merges: dict[tuple[int, int], int] = {}
    vocab = {i: bytes([i]) for i in range(256)}
    for new_id in range(256, vocab_size):
        if not pair_count:
            break
        pair = max(pair_count, key=pair_count.get)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        for w in where.pop(pair, ()):
            ids, f = words[w], freq[w]
            for p in zip(ids, ids[1:]):          # remove this chunk's old pairs
                pair_count[p] -= f
                if pair_count[p] <= 0:
                    del pair_count[p]
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            words[w] = out
            for p in zip(out, out[1:]):          # add its new pairs
                pair_count[p] += f
                where.setdefault(p, set()).add(w)
    return merges, vocab, len(counts)


def tokens_per_word(text: str, merges: dict) -> tuple[int, float]:
    cache: dict[str, int] = {}
    n = 0
    for c in chunks(text):
        if c not in cache:
            cache[c] = len(encode(c, merges))
        n += cache[c]
    return n, n / len(text.split())


def show(b: bytes) -> str:
    return repr(b.decode("utf-8", errors="replace"))


body = book_body()
cut = body.index("\n\n", int(len(body) * 0.9))     # split at a paragraph break
train_text, held_out = body[:cut], body[cut:]

print("=== 1. The regex split ===")
for s in ["Mr. Bennet’s daughter, aged 21.", "Mr. Bennet's daughter, aged 21."]:
    print(f"  {s!r}\n    -> {chunks(s)}")

print("\n=== 2. Data ===")
for name, t in [("train", train_text), ("held out", held_out)]:
    print(f"  {name:9} {len(t):8,} chars {len(t.encode()):8,} bytes {len(t.split()):7,} words "
          f"{len(chunks(t)):7,} chunks")

t0 = time.perf_counter()
merges, vocab, n_distinct = train_chunked(train_text, max(SIZES))
print(f"  distinct chunks in train: {n_distinct:,}  (trained {len(merges):,} merges "
      f"in {time.perf_counter() - t0:.1f}s)")

print("\n=== 3. Tokens per word on held-out text ===")
n_bytes = len(held_out.encode())
print(f"  {'tokenizer':18} {'tokens':>8} {'tok/word held out':>18} {'tok/word train':>15}")
print(f"  {'bytes only (256)':18} {n_bytes:8,} {n_bytes / len(held_out.split()):18.2f}")
for size in SIZES:
    sub = {p: i for p, i in merges.items() if i < size}
    n, tpw = tokens_per_word(held_out, sub)
    _, tpw_train = tokens_per_word(train_text, sub)
    print(f"  {f'vocab {size:,}':18} {n:8,} {tpw:18.2f} {tpw_train:15.2f}")

print("\n=== 4. Did any token cross a word boundary? ===")
crossing = [vocab[i] for i in vocab
            if regex.search(rb"[A-Za-z][ \n]|[ \n].*[ \n][A-Za-z]", vocab[i])]
print(f"  tokens with a letter followed by a space/newline: {len(crossing)}  {crossing[:5]}")

print("\n=== 5. What got learned ===")
print("  first 20 merges:", " ".join(show(vocab[256 + k]) for k in range(20)))
for q in ["“", "”", "’"]:
    tid = next((i for i in vocab if vocab[i] == q.encode()), None)
    print(f"  curly {q} ({' '.join(map(str, q.encode()))}) became one token at id {tid}")
longest = sorted(vocab.values(), key=len, reverse=True)[:12]
print("  longest tokens:", " ".join(show(b) for b in longest))
for size in [500, 2_000, 8_000]:
    print(f"  tokens {size - 5}..{size - 1}:", " ".join(show(vocab[i]) for i in range(size - 5, size)))
sample = "Elizabeth was surprised; Mr. Darcy’s letter changed everything."
for size in SIZES:
    sub = {p: i for p, i in merges.items() if i < size}
    ids = [i for c in chunks(sample) for i in encode(c, sub)]
    print(f"  vocab {size:>5,}: {len(ids):2} tokens |" + "|".join(vocab[i].decode('utf-8', 'replace') for i in ids) + "|")

# RUN LOG
# 2026-12-19, regex 2026.12.19, 7,744 merges trained in 2.4s on 9,321 distinct chunks
#
# Split: 'Mr. Bennet’s daughter, aged 21.'
#   -> 'Mr' '.' ' Bennet' '’' 's' ' daughter' ',' ' aged' ' 21' '.'
#   with a straight ' the regex keeps "'s" together: ... ' Bennet' "'s" ' daughter' ...
#
# Data: train 664,579 bytes / 114,559 words;  held out 73,334 bytes / 12,801 words.
#
# | tokenizer        | held-out tokens | tok/word held out | tok/word train |
# |------------------|-----------------|-------------------|----------------|
# | bytes only (256) | 73,334          | 5.73              |                |
# | vocab 500        | 34,176          | 2.67              | 2.70           |
# | vocab 2,000      | 21,768          | 1.70              | 1.69           |
# | vocab 8,000      | 17,906          | 1.40              | 1.37           |
#
# Tokens with a letter followed by a space or newline: 0.
# Curly “ ” ’ (3 bytes each) became single tokens at ids 311, 312, 378.
# vocab 8,000 on a new sentence: |Elizabeth| was| surprised|;| Mr|.| Darcy|’|s|
#   letter| changed| everything|.|  (13 tokens, 8 words)
#
# | prediction                                  | result                                   |
# |---------------------------------------------|------------------------------------------|
# | 1. split Mr|.|Bennet|’|s|daughter|,|aged|21|. | right on every boundary, incl. ’ and s   |
# |                                             | split apart; words keep a leading space  |
# | 2. 'ed th' can still be a token: yes        | wrong: 0 tokens cross a word boundary    |
# | 3. tok/word 4.5 / 3.5 / 2.7                 | much better: 2.67 / 1.70 / 1.40          |
# | 4. 2k->8k gain smaller than 500->2k         | right: -0.30 vs -0.97, for 4x more vocab |
# |                                             | both times                               |
#
# Observations:
# - Prediction 2's reasoning ("training doesn't necessarily use regex") is the
#   key misunderstanding: the regex IS the first step of training (and of encode).
#   Pairs are counted only inside chunks, so a merge can never join two words.
# - Prediction 3 was too pessimistic by ~2x because of Zipf's law: a few hundred
#   words ( the, and, of, to, her, was ...) are most of the running text. 244
#   merges (vocab 500) already turn them into single tokens; 'Elizabeth' and
#   ' Darcy' are one token even at 500, because the book says them constantly.
# - Diminishing returns: each 4x vocab buys less. 500->2k takes in common
#   words (' surprised', ' letter'); 2k->8k mostly adds rarer words and
#   endings (' covered', 'welcomed', 'cordi'). Bigger vocab also costs a bigger
#   embedding table and output layer, which is why real vocabs stop at ~50k-200k.
# - Held out ≈ train (1.40 vs 1.37): no overfitting here, but the held-out part
#   is the same author and the same characters. Step 5 tests other kinds of text.
# - The longest tokens are runs of spaces, from the centred title page and
#   illustration captions (e.g. 28 spaces before '[Illustration:'). \s+ is its own
#   chunk, so BPE builds space runs of every length it sees. Junk tokens like these
#   come from the training data's formatting, not from the language.
# - The curly apostrophe defeats the 's rule (it only knows the ASCII '), so
#   "Darcy’s" costs an extra token. The tokenizer depends on the exact characters.
# - Training took 2.4s because the regex shrinks 150k chunks to 9,321 distinct ones
#   and only chunks containing the merged pair are updated.
