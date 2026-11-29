# E03: bpe-tokenizer (internals)

**Goal:** understand where tokens come from by training a byte-pair-encoding
(BPE) tokenizer from scratch, then compare it with a real one.

**Status:** planned (Stage 1 internals slot).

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
_To fill in._
