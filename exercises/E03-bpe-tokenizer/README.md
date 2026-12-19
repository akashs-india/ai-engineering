# E03: bpe-tokenizer (internals)

**Goal:** understand where tokens come from by training a byte-pair-encoding
(BPE) tokenizer from scratch, then compare it with a real one.

**Status:** steps 1-3 done (2026-12-19); steps 4-6 next. Run any step with
`python -m uv run python steps/<file>.py` (no API calls). Shared code: `steps/bpe.py`.

## Steps
| Step | What | Concept |
|---|---|---|
| 1 | Text to UTF-8 bytes; count adjacent byte pairs | Tokenizers work on bytes, so any text is encodable |
| 2 | Merge the most frequent pair into a new token; repeat N times | Training = learning a merge list |
| 3 | `encode()` and `decode()`; check `decode(encode(x)) == x` | The round trip must be lossless |
| 4 | Train on a small English corpus with vocab sizes 500 / 2k / 8k; plot tokens per word | Bigger vocabulary: fewer tokens per text, bigger embedding table |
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

Learned so far:
- Text -> IDs -> text is always lossless with a byte-level tokenizer; IDs -> text -> IDs
  is not. Keep text or whole ID lists; decode once, at the end, on complete characters.
- For RAG (E06/E07): never cut chunks at raw token counts; cut on text boundaries.
