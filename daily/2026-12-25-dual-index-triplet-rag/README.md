# Dual-index triplet retrieval: GraphRAG without a graph database

A small, standard-library-only miniature of the delivery-form question
in Noh, Kim, Han, Jeon and Lee, "GraphRAG Without a Graph Database:
Dual-Index Triplet Retrieval on a Standard Search Engine"
(arXiv:2612.40121, submitted 24 December 2026).

The paper asks whether LLM-extracted (subject, relation, object)
triplets can be stored as a second index inside an ordinary text
search engine, retrieved by the same hybrid pipeline as the text,
instead of adding a graph database. On their 26K-document Korean
customer-support corpus the authors report that inlining the identical
verbalised triplets into document bodies lowered retrieval below the
text-only baseline, while indexing them separately raised recall@10
by 9.1 percentage points on a 762-query gold set, with answer accuracy
up 4.6 points on average across four GPT-5.1 runs. Those are the
authors' figures, from an offline feasibility study, not live traffic.

## What this code does

It isolates the one variable, delivery form, with a from-scratch BM25
implementation over a synthetic 24-document support corpus carrying
97 hand-written triplets, including short keyword-dense distractor
pages (glossary, changelog, pricing FAQ) that mention the same terms
without stating the relation.

Three modes index the same material three ways:

- **text-only**: BM25 over document bodies.
- **inline**: BM25 over body plus every verbalised triplet appended.
- **dual**: BM25 over bodies and a separate BM25 over individual
  triplet records, fused with reciprocal rank fusion. A document's
  triplet rank is the rank of its best-matching triplet, and the hit
  maps back to the parent document.

Inline and dual index exactly the same tokens (1,143 here). Only the
partitioning differs: mean record length is 47.6 tokens for an inline
body against 5.1 tokens for a triplet record, so a strong relation is
not diluted by the rest of its document, and unrelated triplets do not
compete inside one long body.

## Measured here

12 relation-style queries, worded in triplet vocabulary
("which plan supports SAML single sign-on"):

| mode | recall@1 | recall@3 | MRR | mean gold rank |
| --- | --- | --- | --- | --- |
| text-only | 0.25 | 0.67 | 0.519 | 2.67 |
| inline | 0.83 | 1.00 | 0.917 | 1.17 |
| dual | 0.92 | 1.00 | 0.958 | 1.08 |

6 control queries worded like the bodies themselves: recall@1 is 1.00
for all three modes, so the second index does not hurt ordinary text
search on this corpus.

The dual mode also returns evidence. For the SAML query the gold
document sits at body rank 5 but triplet rank 1, and the code names
the exact triplet that lifted it ("enterprise plan supports SAML
single sign-on"). Once triplets are merged into a body, a hit cannot
say which relation matched.

## Honest limits

- The corpus and triplets are synthetic and hand-written. There is no
  LLM extraction step, and relation queries are written against the
  triplet vocabulary, so the gold is partly definitional.
- BM25 stands in for the paper's BM25 + dense + reranker pipeline.
- At this small scale inlining still helps over text-only, so the
  paper's inline harm is **not** reproduced here. What is reproduced
  is that partitioning the same tokens into a second index does at
  least as well, leaves the body index untouched, can be updated
  independently when extraction improves, and keeps an audit trail.
- Numbers here show the mechanism, not an estimate of the paper's
  effect size.

## Run

```bash
python3 dual_index_triplet_rag.py
python3 -m unittest -v
```

15 tests cover tokenisation, BM25 behaviour, the equal-token
invariant between inline and dual, duplicate-free dual rankings,
control-query safety, and the evidence trail.
