# Answer-space-guided questioning (SCOPE miniature)

Daily experiment, 1 January 2027. Stdlib only, no dependencies.

## Why this topic

SCOPE (Guan and Deng, "SCOPE: Answer-Space-Guided Information Acquisition for
LLM Agents", arXiv:2612.50002, submitted 31 December 2026,
https://arxiv.org/abs/2612.50002v1) targets a familiar agent failure: guessing
the answer before the evidence supports it, or keeping asking questions after
the answer is already clear. Final accuracy alone hides both errors. Their
fix is to translate the task rules into executable constraints, track which
answers remain consistent with the evidence after each reply, ask questions
that distinguish those answers, and stop when only one answer remains, even
if some facts are still unknown.

Figures from the paper, labelled as theirs: on Logic-Q-MT with Qwen3.5-9B,
replacing the model's own stopping decision with the solver test improved
correct, evidence-supported completion by 41.3 to 61.3 percentage points
across two query policies. I have not reproduced their benchmarks; the code
here is a small synthetic miniature of the mechanism.

## What the code does

`scope_agent.py` builds an exhaustive synthetic task:

- A hidden world is 8 binary facts about a support case (paid plan, data
  loss, security risk, billing dispute, widespread outage, within warranty,
  repeat issue, VIP account).
- The required answer is one of 6 handling routes from a fixed priority rule.
  Many worlds share a route, so the answer can be certain before every fact
  is known. One fact (VIP account) never changes the route at all.
- A solver recomputes, after each answer, which of the 256 worlds and which
  routes remain consistent with the evidence.
- Five policies are compared over all 256 worlds, so there is no sampling
  noise: SCOPE-style greedy answer-entropy questions with solver stopping,
  stopping only when the exact world is known, an unguided question order
  with solver stopping, guessing after 2 questions, and always asking
  exactly 6 questions.

## Results (all 256 worlds, exact)

| policy | mean questions | max | accuracy | evidence-supported | wasted questions |
| --- | ---: | ---: | ---: | ---: | ---: |
| scope (answer-space, solver stop) | 2.08 | 7 | 1.000 | 1.000 | 0.00 |
| fact_first (stop at one world) | 8.00 | 8 | 1.000 | 1.000 | 5.92 |
| random_ask (unguided, solver stop) | 6.16 | 8 | 1.000 | 1.000 | 0.00 |
| early_guess (2 questions, then guess) | 1.50 | 2 | 0.875 | 0.750 | 0.00 |
| fixed_six (always 6 questions) | 6.00 | 6 | 0.992 | 0.984 | 3.94 |

Reading the table:

- Asking in answer space is the big win: 2.08 questions on average against
  6.16 for the same stopping guarantee with an unguided order, because the
  greedy criterion never spends a question on a fact that cannot split the
  remaining routes (the VIP fact scores exactly zero answer-entropy gain).
- Stopping at one *answer* rather than one *world* saves most of the rest:
  pinning down every fact costs 8 questions, 5.92 of them after the route
  was already certain.
- Guessing early is cheaper still (1.50 questions) but a quarter of its
  answers are given while other routes were still consistent with the
  evidence, and accuracy drops to 0.875. That gap between accuracy and
  evidence-supported completion is exactly what SCOPE argues final accuracy
  hides.
- A fixed budget of 6 is the worst of both: 3.94 wasted questions on
  average, yet still short on the worlds that need a seventh.

## Honest limits

- The rule here is hand-written and fully known, which is the easy case for a
  solver. In SCOPE the constraints come from an LLM translating task rules,
  so translation errors are a failure mode this miniature does not test.
- Worlds are uniform and independent; real case mixes are neither, and the
  greedy criterion would need the true prior to stay optimal.
- `early_guess` and `random_ask` are labelled stand-ins for model behaviour,
  not measurements of any real model.

## Run it

```bash
python3 scope_agent.py        # table plus a one-question trace
python3 test_scope_agent.py   # 10 tests, stdlib runner
```
