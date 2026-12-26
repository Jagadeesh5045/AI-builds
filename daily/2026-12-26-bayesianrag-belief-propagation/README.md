# BayesianRAG miniature: expand the bottleneck, not the shiniest passage

Daily experiment, 26 Dec 2026. Stdlib-only Python, synthetic data, 15 tests.

## Why this topic

Mu, Zhao and Xu, "BayesianRAG: Community-Grounded Belief Propagation for
Adaptive Multi-Hop Retrieval-Augmented Generation" (arXiv:2612.38516,
submitted 23 Dec 2026, covered in the 25 Dec AI briefs) argues that graph
and decomposition based RAG often suffers from weakly grounded
subquestion decomposition, local confidence based expansion, and noisy
graph retrieval. Their framework models multi-hop RAG as adaptive
answerability estimation over a query tree: graph communities guide
decomposition and retrieval, each node carries a local answerability
belief and a root-level contribution, beliefs propagate to a root
posterior, and Expected Posterior Improvement (EPI) selects the node
whose further retrieval is globally most useful. The authors report
better answer quality and evidence recall than strong RAG and reasoning
baselines on four multi-hop QA benchmarks. Those are their figures on
their benchmarks; nothing here reproduces them.

## What the code shows

The transferable idea is the selection rule, so the miniature isolates it:

- A root question decomposes into four required hops. The root posterior
  is a weighted noisy-AND of hop beliefs, so one weak hop caps the whole
  answer however confident the other hops look.
- Each question also carries two cross-community distractor passages with
  high local retrieval confidence. They are not part of the decomposition,
  so expanding them cannot raise the true root posterior.
- Greedy expansion picks the highest local confidence next, which is the
  failure mode the paper names.
- EPI expansion picks the candidate with the largest expected increase in
  the root posterior. The estimator does not know the true decomposition:
  it propagates over estimated contributions (distractors get a small
  estimated weight, not zero), and the expected belief after retrieval is
  discounted by community coherence, so cross-community evidence is
  expected to convert poorly.
- Both strategies get the same budget of two expansions per question, on
  identical starting beliefs, across 60 seeded synthetic questions.

## Measured result (synthetic, seeded)

```text
mean root posterior before any expansion: 0.526

strategy    root posterior  gold hops picked  wasted expansions
greedy               0.532          40/120                   80
epi                  0.868         120/120                    0
```

Greedy mostly spends its budget re-confirming what already looks
confident, including distractors, and the bottleneck hop stays weak, so
the root barely moves. EPI spends the same budget on the bottleneck and
middling hops, where the expected root gain is largest.

## Honest caveats

- The asymmetry is built in on purpose: distractors are given high local
  confidence and zero true contribution, and one hop is made the
  bottleneck. That is the paper's named failure mode constructed in
  miniature, so the size of the gap is a property of this synthetic
  setup, not an estimate of any real system gain.
- Beliefs, ceilings and community coherence are hand-set parameters, not
  learned or calibrated. A real system has to estimate answerability and
  contribution from retrieval signals, and estimation error is where this
  idea would live or die.
- There is no LLM, no embeddings and no real corpus here. This isolates
  one decision rule; it does not evaluate BayesianRAG itself.

## Run it

```bash
python3 bayesian_rag.py
python3 -m unittest -v
```
