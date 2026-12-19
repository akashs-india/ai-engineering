# E03: bpe-tokenizer (internals)

**Goal:** understand where tokens come from by training a byte-pair-encoding
(BPE) tokenizer from scratch, then compare it with a real one.

**Status:** done (2026-12-19), steps 1-6. Run any step with
`python -m uv run python steps/<file>.py` (no API calls). Shared code: `steps/bpe.py`.

## Steps
| Step | What | Concept |
|---|---|---|
| 1 | Text to UTF-8 bytes; count adjacent byte pairs | Tokenizers work on bytes, so any text is encodable |
| 2 | Merge the most frequent pair into a new token; repeat N times | Training = learning a merge list |
| 3 | `encode()` and `decode()`; check `decode(encode(x)) == x` | The round trip must be lossless |
| 4 | Train on Pride and Prejudice (90/10 split, GPT-2 regex pre-split) with vocab sizes 500 / 2k / 8k; tokens per word on held-out text | Bigger vocabulary: fewer tokens per text, bigger embedding table |
| 5 | Encode English, code, JSON, Hindi and emoji; compare characters per token | Why non-English text and code cost more |
| 6 | Compare with a real tokenizer (`tiktoken`, or Claude's `count_tokens` API) on the same texts | Why counts differ between models (E01: ~47 tokens for a "30-token" line) |

## Concepts to be able to explain
- A token is a vocabulary entry (often a word piece), about 4 English characters
  on average. Models see token IDs, never characters.
- BPE starts from 256 byte tokens and greedily merges frequent pairs.
- Trade-off: a larger vocabulary means shorter sequences (cheaper, more context)
  but a larger embedding/output layer and rare tokens that are trained less.
- Tokenizer quirks explain model quirks: counting letters, arithmetic on long
  numbers, leading spaces (" the" and "the" are different tokens).
- Cost, context limits and rate limits are all in tokens, and each model family
  counts differently: always count with the provider's tokenizer.

Reference: Andrej Karpathy, "Let's build the GPT Tokenizer" (video) and `minbpe`.

## Results
Each step file holds predictions and a RUN LOG. Teaching deck (UTF-8 bits, encode/
decode, where garbage output comes from): https://claude.ai/artifact/LtPLJP4wsDaZ1Cfwb3ZRiG

| Step | Result |
|---|---|
| 1 | hello 5 bytes, héllo 6, नमस्ते 18 (6 code points x 3, not "3 letters"), 👋 4. Top English pair ' t' x21. Hindi 2.64 bytes per code point vs 1.00 |
| 2 | 20 merges: 380 -> 258 tokens (68%). ' the' at merge 5; merges cross word boundaries (' the ', '. The', 'ed th') because there is no regex pre-split yet |
| 3 | decode(encode(x)) == x for all 6 texts incl. Hindi, emoji, code. encode(decode(ids)) != ids for invalid UTF-8 ([224,164] -> � -> [239,191,189]) and non-canonical ids ([32,116] -> [256]). New text compresses only as well as it overlaps the training text |
| 3b | Where � comes from in practice (demo, no predictions): max_tokens cut, chunking by token count, per-token display, naive streaming, invalid generation; Ã© is a codec error, not the tokenizer; [UNK] only without byte fallback |
| 4 | Held-out tokens/word: bytes 5.73, vocab 500 2.67, 2k 1.70, 8k 1.40 (predicted 4.5/3.5/2.7). Diminishing returns (-0.97 then -0.30 per 4x). Regex pre-split: 0 tokens cross a word; 7,744 merges in 2.4s on 9,321 distinct chunks. Curly ’ breaks the 's rule |
| 5 | Book tokenizer on other text, chars/token: book 4.04, modern prose 3.33, code 1.94, JSON 1.31, Hindi 0.39 (one token per BYTE, 0 Devanagari merges; the regex also cuts words at vowel signs), emoji 0.26. Indents = 2 tokens, not 1 |
| 6 | Same texts in tiktoken. Chars/token ours / GPT-4 / GPT-4o: book 4.04 / 4.21 / 4.23, JSON 1.31 / 2.35 / 2.35, Hindi 0.39 / 0.99 / 3.46. Hindi vs English for the same message: 8.3x / 3.5x / 1.0x. Training data matters as much as vocab size |

Learned so far:
- Text -> IDs -> text is always lossless with a byte-level tokenizer; IDs -> text -> IDs
  is not. Keep text or whole ID lists; decode once, at the end, on complete characters.
- For RAG (E06/E07): never cut chunks at raw token counts; cut on text boundaries.
- A few hundred tokens cover most running English (Zipf), so small vocabs already
  compress well and each 4x of vocab buys less. The regex pre-split is part of
  training and encoding: merges never join two words.
- Price follows similarity to the training data. Text the tokenizer never saw
  falls back to bytes: Hindi 3 tokens per letter, emoji 4.
- Real tokenizers differ mostly by training data, not algorithm. GPT-4o's bigger
  vocab made Hindi 3.5x cheaper and left English unchanged. Always count tokens
  with the target model's own tokenizer (Claude: count_tokens API).
