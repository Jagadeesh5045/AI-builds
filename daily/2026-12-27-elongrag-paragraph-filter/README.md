# E-LongRAG paragraph filtering, in miniature

Daily experiment, 27 December 2026. Stdlib-only Python, no dependencies.

## Why this, why now

Coverage on 27 December 2026 highlighted E-LongRAG (arXiv:2612.39410,
posted 23 December 2026, by Pranav Vinodh): instead of forcing one chunk
size to serve both retrieval recall and prompt efficiency, retrieve long
chunks (around 4,000 tokens) with hybrid search, then prune at paragraph
level before assembling the prompt. The pipeline fuses multi-passage
pooled dense indexing with Okapi BM25 via Reciprocal Rank Fusion, scores
each paragraph against the query with a 22M-parameter MiniLM
cross-encoder, and filters with a query-adaptive threshold
`tau(q) = max(tau_min, mu - alpha * sigma)` plus cosine deduplication.
On 200 HotpotQA validation queries with Qwen2.5-1.5B-Instruct the paper
reports about 70 percent prompt reduction, 1.8x lower end-to-end GPU
latency, preserved exact match (46.0 percent) and answer token F1 rising
from 25.0 to 34.0 percent. Those are the paper's figures on its setup;
nothing here reproduces them.

## What this code does

`elongrag_filter.py` rebuilds the mechanism with stand-ins, so the shape
of the trade-off can be inspected end to end:

1. **Hybrid long-chunk retrieval.** BM25 plus a hashed bag-of-words dense
   index over long chunks (8 paragraphs each), fused with RRF.
2. **Paragraph slicing.** Retrieved chunks are split back into paragraphs;
   the retrieval unit and the prompt unit are deliberately different.
3. **Paragraph scoring.** A cross-encoder stand-in (TF cosine plus exact
   query-term coverage) scores query and paragraph together.
4. **Adaptive pruning.** `tau(q) = max(tau_min, mu - alpha * sigma)` over
   that query's paragraph scores, then cosine deduplication so a
   near-copy of a kept paragraph cannot spend prompt budget twice.

The synthetic corpus has 60 queries, each with two gold paragraphs buried
in long chunks of topical filler, plus a planted near-duplicate of one
gold paragraph in another chunk. Four prompt strategies run on identical
retrieved chunks: no filtering, fixed top-6 paragraphs, a fixed score
threshold, and the adaptive threshold with deduplication.

## Results (synthetic corpus, this run)

```text
corpus: 60 queries, 142 long chunks, mean chunk tokens 175
strategy   prompt tok gold recall precision  ans F1*
none              869       0.700     0.050    0.007   (0% smaller than none)
topk              127       0.700     0.331    0.049   (85% smaller than none)
fixed             107       0.700     0.394    0.059   (88% smaller than none)
adaptive           55       0.700     0.640    0.113   (94% smaller than none)
```

Three honest observations:

- **Filtering lost no gold.** Every strategy keeps the same 0.700 gold
  recall, because that ceiling is set earlier, by chunk retrieval: in
  30 percent of cases a gold paragraph never enters the top-5 chunks.
  Paragraph pruning cannot recover evidence retrieval missed, which is
  exactly why E-LongRAG retrieves long and coarse first.
- **Deduplication never keeps both copies.** Across all 60 queries the
  adaptive strategy kept a planted duplicate 44 times, but never
  alongside its original; a duplicate only survives when the original
  was not retrieved, where it is genuinely useful evidence.
- **The floor does much of the work here.** The stand-in scorer separates
  gold (mean 0.571) from filler (mean 0.089) so cleanly that the tuned
  `tau_min` floor dominates the `mu - alpha * sigma` term. With a real
  cross-encoder, score distributions shift per query and the adaptive
  term earns its keep; a fixed threshold tuned on one distribution is
  the brittle option. Treat the 94 percent figure as an artefact of a
  clean synthetic separation, not a claim about real corpora.

`ans F1*` is an extractive proxy (answer tokens present versus prompt
size), not an LLM score. No model is run and no real corpus is measured.

## Run it

```bash
python3 elongrag_filter.py
python3 -m unittest test_elongrag_filter -v
```

## Relevance to my stack

Prompt-token cost is the recurring bill in production RAG, and the
retrieve-long, prompt-short split is a cheap architectural lever: keep
recall-friendly chunking in the index, pay for precision only at prompt
assembly, and make the cut threshold a per-query statistic rather than a
global constant that silently rots as the corpus drifts.
