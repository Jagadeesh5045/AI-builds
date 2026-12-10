# AlgoPilot Router: steer each problem to the solver that fits it

**Trending topic (10 Dec 2026):** MIT News reported AlgoPilot, a reasoning
system from researchers at MIT, Harvard and the MIT-IBM Computing Research
Lab, to be presented at the Conference on Neural Information Processing
Systems. Instead of asking one LLM to answer everything in prose,
AlgoPilot routes each problem to the right solving strategy.

All figures below are the researchers' own reported results, not
independently reproduced here: on 13 benchmark datasets spanning 66
problem domains, average accuracy for one LLM rose from about 38% to
about 72%, beating a leading prompting method by nearly 12%.

## How AlgoPilot works (as reported)

- **SteerLLM** reads the problem and picks one of five paradigms:
  natural language reasoning, code generation, or one of three kinds of
  engineering solver. It also decides whether formulation guidance is
  needed at all.
- **GuideLLM**, when guidance is needed, writes step-by-step directions
  that turn the problem's variables, goals and limits into a form the
  solver can read.
- **ExecuteLLM** applies that formulation and runs the solver.
- Skipping guidance on easy problems is deliberate: the lead author notes
  added guidance can raise cost or even derail reasoning there.

## What this miniature does

A deterministic, standard-library-only analogue in `algopilot.py`:

- `steer()` is a transparent feature scorer over the same five paradigm
  families (natural language, code generation, optimisation, planning,
  constraint). Every score is explainable by the cues that fired, and a
  structured payload counts as stronger evidence than wording alone.
- `guide()` formulates only hard, structured problems (explicit
  objective, rule or grid fields, with assertions), and passes easy
  problems through unchanged, mirroring the reported design choice.
- Five exact executors: word counting and sentiment scoring, a safe AST
  arithmetic evaluator (no `eval`, unsafe nodes rejected), exhaustive
  integer optimisation, breadth-first grid planning, and backtracking
  constraint satisfaction.
- `greedy_baseline()` is the one-method-fits-all contrast: value-density
  greedy for optimisation, wall-blind Manhattan distance for planning,
  and first-fit with no backtracking for constraints.

## Verified results (run it yourself)

```
python3 demo.py
python3 -m unittest
```

On the six-problem suite in `demo.py`, the routed solver scores **6/6**
while the greedy baseline scores **4/6**: it picks a sub-optimal knapsack
(180 by value density vs the optimal 220) and reports a planning distance
of 4 where the wall forces a real detour of 12. 11 unit tests pass,
covering routing, guidance gating, each solver, the unreachable-grid
case (honestly returns `None`), and rejection of unsafe expressions.

## Why this matters for production LLM systems

The practical lesson generalises beyond one paper: a router plus small
exact tools often beats a bigger prompt. Formulation is a separate,
testable step, guidance is a cost to spend only where it pays, and every
routed answer here is verifiable by construction rather than by trusting
generated prose.

## Files

- `algopilot.py`: steer, guide, five executors, greedy baseline
- `demo.py`: the six-problem benchmark suite
- `test_algopilot.py`: 11 unit tests

Source checked 2026-12-10: MIT News, "Reasoning system guides LLMs to
choose the best problem-solving strategy" (via secondary coverage
summarising the MIT News report; figures labelled as the researchers'
own above).
