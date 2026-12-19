"""Step 3b: where the ugly characters (� and Ã©) in real output come from.

Run:  python -m uv run python steps/03b_where_garbage_comes_from.py
(no API calls, no cost)

Step 3 showed decode(encode(text)) == text always holds. So garbage never comes
from a clean round trip. It comes from something BETWEEN encode and decode that
cuts, reorders or misreads the bytes. Each scenario below reproduces one cause
with the 20-merge tokenizer from step 2 (or plain Python codecs).
"""

import codecs
import sys

from bpe import ENGLISH, decode, encode, train

sys.stdout.reconfigure(encoding="utf-8")
merges, vocab, _ = train(ENGLISH, 20)


def toks(ids):
    return "|" + "|".join(vocab[i].decode("utf-8", errors="replace") for i in ids) + "|"


print("=== A. Output cut off at max_tokens, mid-character ===")
ids = encode("Thanks, see you soon 👋", merges)
print(f"  full: {len(ids)} tokens -> {decode(ids, vocab)!r}")
for cut in (1, 2, 3):
    print(f"  stop {cut} token(s) early: {ids[:-cut][-4:]} -> {decode(ids[:-cut], vocab)!r}")

print("\n=== B. Splitting text into chunks by token count (e.g. RAG chunking) ===")
text = "नमस्ते दुनिया"
ids = encode(text, merges)
size = 4
chunks = [ids[i:i + size] for i in range(0, len(ids), size)]
print(f"  {text!r}: {len(ids)} tokens, chunks of {size}")
for c in chunks:
    print(f"    {c} -> {decode(c, vocab)!r}")
print(f"  chunks decoded and joined: {''.join(decode(c, vocab) for c in chunks)!r}")

print("\n=== C. Showing tokens one by one (token viewers, logprob tables) ===")
for text in ["héllo", "नमस्ते", "👋"]:
    ids = encode(text, merges)
    print(f"  {text!r}: {[decode([i], vocab) for i in ids]}")

print("\n=== D. Streaming: decoding each token as it arrives ===")
ids = encode("ok 👋", merges)
naive = "".join(decode([i], vocab) for i in ids)
dec = codecs.getincrementaldecoder("utf-8")()
buffered = "".join(dec.decode(vocab[i]) for i in ids)
print(f"  naive: {naive!r}    buffered: {buffered!r}")

print("\n=== E. The model generates bytes in an invalid order ===")
for ids in ([224, 164, 168], [164, 224, 168], [224, 168], [240, 159, 145, 32]):
    print(f"  {ids} -> {decode(ids, vocab)!r}")

print("\n=== F. Right bytes, wrong codec (mojibake): not the tokenizer at all ===")
for text in ["héllo", "naïve café", "👋", "नमस्ते"]:
    raw = text.encode("utf-8")
    print(f"  {text!r}: bytes {list(raw)}")
    print(f"     read as cp1252: {raw.decode('cp1252', errors='replace')!r}")

print("\n=== G. A tokenizer WITHOUT byte fallback (vocabulary = known characters) ===")
known = sorted(set(ENGLISH))  # every character in the training paragraph
unk = len(known)
def char_encode(text):
    return [known.index(ch) if ch in known else unk for ch in text]
def char_decode(ids):
    return "".join(known[i] if i < unk else "[UNK]" for i in ids)
for text in ["the team", "héllo", "नमस्ते 👋"]:
    ids = char_encode(text)
    print(f"  {text!r} -> {ids} -> {char_decode(ids)!r}")
print(f"  byte-level BPE on the same: {decode(encode('नमस्ते 👋', merges), vocab)!r}")

# ---------------------------------------------------------------------------
# RUN LOG
# ---------------------------------------------------------------------------
# Run 1: 2026-12-19, Python 3.12.10; 20-merge tokenizer from step 2. Added after the
# owner asked for real scenarios that produce garbage output (no predictions taken:
# this is a demonstration, not an experiment).
#
# | scenario                          | example result                                   |
# |-----------------------------------|--------------------------------------------------|
# | A. cut off at max_tokens          | 'Thanks, see you soon 👋' minus 1-3 tokens -> '... �' |
# | B. chunk by 4 tokens, join        | 'नमस्ते दुनिया' -> 'न�����्त��� �����नि�����'          |
# | C. decode one token at a time     | 'héllo' -> h � � l l o;  👋 -> � � � �           |
# | D. naive streaming                | 'ok 👋' -> 'ok ����' (buffered: 'ok 👋')          |
# | E. model emits bad byte order     | [164, 224, 168] -> '��'                           |
# | F. right bytes, wrong codec       | 'héllo' read as cp1252 -> 'hÃ©llo'; 👋 -> 'ðŸ‘‹'   |
# | G. no byte fallback (char vocab)  | 'héllo' -> 'h[UNK]llo'; byte BPE keeps 'नमस्ते 👋'  |
#
# Observations:
# - A-E all produce U+FFFD (�): token IDs whose bytes are not complete UTF-8 at
#   the moment they are decoded. The bytes were fine; they were cut (A, B),
#   decoded too early (C, D) or generated wrong (E).
# - F produces DIFFERENT garbage (Ã©, ðŸ‘‹): valid bytes read with the wrong
#   codec. Not a tokenizer problem; the same cp1252 that crashed step 1's print.
# - G is the "vocabulary doesn't know the character" case. It only exists in
#   tokenizers without byte fallback (old word/char vocabularies, [UNK]); the
#   information is lost at ENCODE time. Byte-level BPE cannot have it.
# - B is the one most likely to bite in E06/E07 (RAG): chunk on text, or on token
#   boundaries that decode cleanly, never on raw token counts alone.
