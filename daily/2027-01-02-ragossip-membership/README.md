# RAGossip membership inference, in miniature

Daily experiment, 2 January 2027.

## Trending trigger

"RAGossip: Inferring Document Membership in RAG through Target Fact
Recovery" (arXiv:2612.50902, announced 2 January 2027). As reported, the
attack is black-box: the attacker specifies the facts a complete answer
should contain, then measures the fraction of those target facts recovered
in each response, combined with lexical overlap after removing
question-supplied terms. A document inside the retrieval index leaks its
facts through answers; a document outside it cannot.

## What this code does

`ragossip_membership.py` (stdlib only, seeded, synthetic data) rebuilds
that mechanism at toy scale:

- 80 synthetic documents, each with 6 unique made-up fact values. Half are
  in the retrieval index, half are not. Membership is the secret.
- The attacker probes each document by its title, which they already know.
  A toy RAG answerer retrieves the best-matching indexed document and
  states each of its facts with probability 0.8.
- The attacker scores responses by target-fact recovery plus cleaned
  lexical overlap, averaged over 3 rounds per document.
- Two defences are measured for leakage (attack AUROC) and usefulness
  (facts a legitimate answer still delivers): capping specific facts per
  answer, and redacting fact values to their category.

## Results from running it

```
Corpus: 80 synthetic documents, 40 in the index, 6 target facts each
no defence               AUROC 1.000  best accuracy 1.000  member score 0.883  non-member score 0.094  useful facts/answer 4.75
cap answers at 2 facts   AUROC 1.000  best accuracy 1.000  member score 0.372  non-member score 0.039  useful facts/answer 2.00
cap answers at 1 fact    AUROC 1.000  best accuracy 1.000  member score 0.186  non-member score 0.019  useful facts/answer 1.00
redact fact values       AUROC 0.432  best accuracy 0.537  member score 0.091  non-member score 0.094  useful facts/answer 0.00
```

The point worth keeping: capping facts per answer does not defend at all
in this setup. The member signal shrinks in proportion to the cap, but so
does the non-member baseline, so separation stays perfect while usefulness
falls. Only removing the specific values themselves (redaction) breaks the
attack, and it also removes the answer's usefulness. The real design
question for a RAG system holding sensitive documents is therefore who may
receive specific values, not how many an answer may carry.

## Honest limits

This is a mechanism miniature, not a reproduction. Retrieval is keyword
matching, the answerer is a probability, facts are unique tokens, and
there is no language model. Real systems blur all of these: paraphrase
hides exact values, near-duplicate documents share facts, and membership
signals are weaker and noisier. The numbers above describe this toy only.

## Run it

```
python3 ragossip_membership.py
python3 -m unittest
```

12 tests cover corpus balance and uniqueness, retrieval staying inside the
index, non-member facts never appearing, the cap and redaction behaviours,
and the attack and defence outcomes above.
