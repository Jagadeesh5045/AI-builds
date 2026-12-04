# Semantic Collapse Loop

A stdlib-only simulation of **multi-LLM semantic collapse**: what happens to
diversity when language models talk only to each other, round after round,
with no fresh human input and no external grounding.

## Why this, why now

On 4 December 2026, coverage of a Nature Machine Intelligence study from
researchers at the University of Chicago and the University of Toronto
reported that when LLMs converse in a closed loop, **semantic diversity
collapses even as surface vocabulary keeps growing**, and that 13
intervention strategies did not reliably fix the pattern across model
families. Those are the study's reported findings, not results measured
here.

## What this code does (and does not do)

This is **not** a run of real LLMs. It is a transparent mechanism simulation:
12 agents rewrite messages each round by sampling words from the previous
round only, with linear preferential attachment (a word's sampling weight is
its frequency, the toy analogue of favouring high-probability continuations).
Diversity is measured every round with three metrics:

- **distinct-1**: unique tokens / total tokens
- **topic entropy**: entropy (bits) over each message's dominant topic,
  across six seed topics (cooking, astronomy, gardening, finance, music,
  medicine)
- **mean pairwise distance**: 1 minus mean Jaccard similarity between
  message token sets

Three intervention families are compared against the plain closed loop:
fresh human **seed injection** every 3 rounds, **grounding** (mixing the
fixed original corpus back into the sampling pool, the RAG-style anchor),
and a **novelty bonus** (flattening the sampling distribution to uniform
over word types, so rare words stop being crowded out).

## Results (seed 7, 12 rounds, verified by running the code)

| Run | distinct-1 | Topic entropy (bits) | Pairwise distance |
|---|---|---|---|
| Start (all runs) | 0.743 | 2.585 | 0.918 |
| Closed loop, no intervention | 0.156 | 1.252 | 0.675 |
| Seed injection | 0.292 | 1.252 | 0.778 |
| Grounding (fixed corpus) | 0.469 | 1.959 | 0.894 |
| Novelty bonus (uniform types) | 0.292 | 1.730 | 0.854 |

Reading: the closed loop loses roughly half its topic entropy and most of
its lexical diversity in 12 rounds. Grounding against a fixed external
corpus retains the most diversity on every metric, which is the practical
argument for retrieval anchors in multi-agent systems. Seed injection helps
lexical diversity and distance but its final-round topic entropy is no
better than the plain loop here, a small echo of the reported finding that
interventions do not reliably fix collapse. One seed, one toy sampler:
treat the ordering as illustrative, not as a benchmark.

## Run it

```bash
python3 collapse.py            # round-by-round summary per intervention
python3 -m unittest test_collapse.py -v   # 12 tests
```

## Files

- `collapse.py` - metrics, preferential-attachment sampler, loop runner
  with the three interventions, CLI summary
- `test_collapse.py` - 12 tests: metric bounds and edge cases, collapse
  direction, determinism, and grounding / novelty retaining more
  diversity than the plain closed loop
