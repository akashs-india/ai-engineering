# Tokenization (cheat sheet)

A reference page, built from E03 (BPE tokenizer from scratch). Numbers marked
*measured* are from my own runs; they illustrate scale, not benchmarks.

---

## The one-paragraph version

Text becomes UTF-8 bytes (1-4 per character). A BPE tokenizer starts from 256
byte tokens and learns **merges**: repeatedly join the most frequent adjacent pair
into a new token. A regex first cuts text into word-like chunks so merges never
cross words. Encoding replays the merges in the order learned; decoding joins the
tokens' bytes and reads them as UTF-8. Any text can be encoded (bytes cover
everything); what changes between tokenizers is **how many tokens** it costs, and
that depends on what the tokenizer was trained on.

---

## UTF-8 in one table

| Bytes | Pattern | Code points | Examples |
|---|---|---|---|
| 1 | `0xxxxxxx` | ASCII | `h` = 104 |
| 2 | `110xxxxx 10xxxxxx` | Latin accents, Greek, Cyrillic, Arabic | `é` = 195 169 |
| 3 | `1110xxxx 10xxxxxx 10xxxxxx` | Devanagari, Chinese, curly quotes | `न` = 224 164 168, `“` = 226 128 156 |
| 4 | `11110xxx` + 3 × `10xxxxxx` | emoji, rare scripts | `👋` = 240 159 145 139 |

- Continuation bytes are always 128-191 (`10xxxxxx`); bytes 248-255 are never valid.
- A "letter" can be several code points: `नमस्ते` is 6 code points, 18 bytes.

---

## BPE in four lines

1. Start with 256 tokens, one per byte.
2. Count adjacent pairs; merge the most common into a new token. Repeat N times.
3. **Encode:** text → bytes → apply merges in the order learned (earliest first).
4. **Decode:** join each token's bytes → read as UTF-8 (`errors="replace"`).

Regex pre-split (GPT-2 style): `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
Words keep their leading space (`' the'` ≠ `'the'`). Training on distinct chunks
weighted by count is fast (*measured:* 7,744 merges in 2.4 s on a whole novel).

---

## Round trips

| Direction | Always lossless? | Why not |
|---|---|---|
| text → IDs → text | **Yes** | every token unpacks to exact bytes |
| IDs → text → IDs | **No** | half a character → `�` (U+FFFD); non-canonical IDs (`[32,116]` re-encodes to `[256]`) |

---

## Where `�` and garbage come from

| Cause | What happens | Fix |
|---|---|---|
| `max_tokens` cut mid-character | last bytes of an emoji/Hindi letter missing | expect it; trim the trailing `�` |
| Chunking by token count (RAG) | chunk boundary splits a character | split on text boundaries, not token counts |
| Decoding one token at a time | each token alone is not valid UTF-8 | decode the whole list, once |
| Naive streaming | same, per chunk | `codecs.getincrementaldecoder("utf-8")` buffers partial characters |
| Model emits a bad byte order | invalid sequence | rare; replace and move on |
| Wrong codec (mojibake) | `é` → `Ã©`, `👋` → `ðŸ‘‹` | not the tokenizer: read the bytes as UTF-8 |
| `[UNK]` | only in tokenizers without byte fallback | byte-level BPE never needs it |

---

## Vocabulary size (*measured*, novel, held-out text)

| Vocab | Tokens per word |
|---|---|
| bytes only (256) | 5.73 |
| 500 | 2.67 |
| 2,000 | 1.70 |
| 8,000 | 1.40 |

Diminishing returns: each 4× of vocab saves less (−0.97, then −0.30). A few
hundred tokens cover most running English (Zipf). Bigger vocab = shorter
sequences but a bigger embedding and output layer.

---

## Price depends on training data (*measured*, characters per token, higher = cheaper)

| Text | Ours (8k, one novel) | GPT-4 `cl100k` | GPT-4o `o200k` |
|---|---|---|---|
| The novel itself | 4.04 | 4.21 | 4.23 |
| Modern prose | 3.33 | 5.30 | 5.30 |
| Python code | 1.94 | 3.38 | 3.38 |
| JSON | 1.31 | 2.35 | 2.35 |
| Hindi | 0.39 | 0.99 | 3.46 |
| Emoji | 0.26 | 0.38 | 0.65 |

Same Hindi message vs English: **8.3× / 3.5× / 1.0×** the tokens.

- Unseen scripts fall back to **bytes**: Hindi = 3 tokens per letter, emoji = 4.
- JSON is the priciest ASCII text in every tokenizer: quotes, colons and braces cost tokens.
- The GPT-2 regex cuts Hindi words at vowel signs (`\p{M}` is not `\p{L}`); GPT-4o's pattern fixes that.
- A bigger vocab does not help evenly: GPT-4o's extra 100k tokens went to other
  languages; English counts did not change at all.

---

## Rules of thumb

- Context, cost and rate limits are all in tokens: count with **the target model's
  own tokenizer** (Claude: `count_tokens` API). Never estimate with another model's.
- Keep text, or whole ID lists; decode once, at the end.
- Compact JSON or plain text is cheaper than pretty JSON.
- Non-English users can pay several times more for the same message, depending on the model.
- Tokenizer quirks explain model quirks: spelling, counting letters, long-number
  arithmetic, leading spaces.

Source exercise: [E03-bpe-tokenizer](../exercises/E03-bpe-tokenizer/). Reference:
Andrej Karpathy, "Let's build the GPT Tokenizer".
