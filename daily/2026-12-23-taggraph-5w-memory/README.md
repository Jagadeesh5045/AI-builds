# TAGGRAPH-style 5W filtering for auditable agent memory

Daily experiment, 23 Dec 2026.

## Why this topic

TAGGRAPH v2, "Hierarchical 5W Filtering for Auditable Agent Memory
Retrieval" (arXiv:2612.36145, 22 Dec 2026), tackles a failure mode every
long-term agent memory system hits: the right interaction was preserved,
but retrieval or context selection excluded it, and nobody can see why.
The paper indexes each interaction with grounded Who, What, When, Where,
Why and Extra tags, then makes candidate admission, ranking and whole-body
packing explicit stages. On 325 Qwen-ingested LongMemEval-S-cleaned
questions the authors report 84.62% QA accuracy, against 76.62% for BM25,
74.46% for MiniLM dense retrieval and 81.85% for hybrid retrieval. Those
are the authors' figures on their setup, and they disclose that some
evaluation questions had informed earlier filter development.

## What this code shows

A pure-stdlib miniature of the pipeline shape, with no LLM and no
embeddings:

- `Memory` carries a body plus Who / What / When / Where / Why / Extra tags.
- Admission is hierarchical: Who and When gate first, then Where and What,
  then Why and Extra. An unspecified facet admits everything at its stage.
  The first failing stage is the one blamed in the trace.
- Every memory in the store gets an audit record with the deciding stage
  and the exact reason, so no evidence is ever silently dropped.
- Admitted memories are ranked by weighted tag agreement plus lexical
  overlap, with a mild recency tie-break.
- Packing is whole-body under a token budget: a body is included complete
  or skipped whole, never truncated, and a smaller lower-ranked body can
  still fit after a large one is skipped.
- A TF-IDF keyword baseline (the lexical family BM25 belongs to) runs on
  the same store for comparison.

## Synthetic evaluation

The store holds 96 memories: 4 people x 4 topics x 6 weeks. Bodies share
vocabulary across people and weeks by construction, so keywords alone
cannot separate the right memory from same-topic distractors belonging to
the wrong person or the wrong week. That is exactly the confusion the 5W
filter exists to resolve, and it is also why these numbers say nothing
about real LongMemEval performance. They only show the mechanism working.

Four faceted queries, 220-token reader budget, keyword baseline top-5:

| Query facet set | Gold | 5W precision / recall | Keyword precision / recall |
| --- | ---: | ---: | ---: |
| Priya, appointment, week of 16 Nov | 1 | 1.00 / 1.00 | 0.20 / 1.00 |
| Marcus, invoice, payment, 3 weeks | 3 | 1.00 / 1.00 | 0.60 / 1.00 |
| Elena, experiment, week4 tag | 1 | 1.00 / 1.00 | 0.20 / 1.00 |
| Tom, delivery, first 2 weeks | 2 | 1.00 / 1.00 | 0.40 / 1.00 |

Each query also produces 96 audit records, with 93 to 95 rejections
carrying a named stage and reason, for example
`who: who=Tom != query who=Priya` or
`when: when=2026-12-01 outside window`.

## Run it

```bash
python3 taggraph_5w_memory.py
python3 -m unittest -v
```

17 tests cover hierarchical admission order, inclusive date windows,
whole-body packing (including the oversized-body skip), audit completeness,
and the precision gap against the keyword baseline.

## Honest limits

Tags here are given, not extracted; the hard part of the real system is
grounding those tags from raw interactions without inventing facts. The
synthetic store also makes gold definitional (match every facet), so the
perfect 5W scores are a property of the setup, not a benchmark result.
What transfers to real RAG and agent-memory work is the discipline:
explicit admission stages, a reason for every exclusion, and packing that
never silently truncates evidence.
