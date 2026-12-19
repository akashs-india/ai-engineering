"""Shared BPE pieces, built up step by step (step 1 counted pairs; step 2 merges;
step 3 encode/decode; step 4 regex pre-split and chunked training on the book)."""

from collections import Counter
from pathlib import Path

import regex

# A small synthetic English paragraph (written for this exercise; same as step 1).
ENGLISH = (
    "The team met on Monday to review the security report. The report showed that "
    "the attackers used a phishing email to steal a password, and then moved through "
    "the network for three weeks before anyone noticed. The team agreed that the "
    "first fix is training, and the second is to turn on two-factor sign-in for "
    "every account. They will meet again in the morning to check the results."
)


def pair_counts(ids: list[int]) -> Counter:
    """Count each adjacent pair: [a, b, c] -> (a, b), (b, c)."""
    return Counter(zip(ids, ids[1:]))


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(text: str, num_merges: int, verbose: bool = False):
    """Learn `num_merges` merges. Returns (merges {pair: new_id}, vocab {id: bytes})."""
    ids = list(text.encode("utf-8"))
    merges: dict[tuple[int, int], int] = {}
    vocab = {i: bytes([i]) for i in range(256)}
    for k in range(num_merges):
        counts = pair_counts(ids)
        if not counts:
            break
        pair, n = counts.most_common(1)[0]  # ties: the pair seen first wins
        new_id = 256 + k
        ids = merge(ids, pair, new_id)
        merges[pair] = new_id
        vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]
        if verbose:
            print(f"  merge {k + 1:2}: {pair!s:11} -> {new_id}  "
                  f"{vocab[new_id].decode('utf-8', errors='replace')!r:10} x{n:<3} "
                  f"tokens left {len(ids)}")
    return merges, vocab, ids


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    """Token IDs -> text: look up each token's bytes, join, read as UTF-8.
    errors="replace": a byte sequence that is not valid UTF-8 (half a character)
    becomes U+FFFD instead of crashing."""
    return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")


def encode(text: str, merges: dict[tuple[int, int], int]) -> list[int]:
    """Text -> token IDs: start from bytes, then apply merges in the ORDER LEARNED.
    At each round, of the pairs present, merge the one learned earliest (lowest
    new ID), not the most frequent one in this text. Stop when no pair has a merge."""
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        pairs = set(zip(ids, ids[1:]))
        pair = min(pairs, key=lambda p: merges.get(p, float("inf")))
        if pair not in merges:
            break
        ids = merge(ids, pair, merges[pair])
    return ids


# --- Step 4: GPT-2 regex pre-split, chunked training on a real book ---

GPT2_PATTERN = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
BOOK = Path(__file__).parent.parent / "data" / "pride_and_prejudice.txt"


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


# --- Step 5/6: short synthetic samples of other kinds of text ---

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
