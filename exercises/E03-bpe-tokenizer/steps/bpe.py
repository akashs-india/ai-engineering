"""Shared BPE pieces, built up step by step (step 1 counted pairs; step 2 merges)."""

from collections import Counter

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
