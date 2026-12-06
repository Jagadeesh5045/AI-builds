# Loss Is Not Capability - a composite-index miniature

Trending (4 Dec 2026): Anthropic published pretraining loss curves from
Claude 1 through Mythos Preview to rebut a proposal to use a single
pretraining-loss value as a regulatory capability threshold. Their points:
loss scales are not comparable across labs (different codebases and
objectives), large-scale reinforcement learning raises capability sharply
while barely changing pretraining loss, and loss can be made to look worse
by adjusting the learning rate or objective. They proposed instead a
composite capability index, oversight-evasion evaluations, and independent
evaluators. (Summary as reported in the 5 Dec 2026 AI nightly report; the
loss-manipulation and RL points are Anthropic's, labelled as such.)

## What this demo shows

`capability_index.py` simulates 12 training runs whose *true* capability is
known by construction (pretraining with diminishing returns plus a strong
RL term). Reported pretraining loss depends on data scale and on reporting
choices (off-schedule learning rate, shifted objective), and not on RL at
all, because RL happens after pretraining.

Results on the seeded pool:

- Ranking by loss recovers true capability poorly: RL twins share identical
  loss while differing by 0.25+ in capability, and the loss-inflated strong
  run is pushed down the loss ranking.
- A composite index (the mean of four independent task evaluations:
  reasoning, coding, agentic tool use, knowledge QA) recovers the true
  ranking with Spearman correlation above 0.95 in the tests.

The lesson generalises beyond regulation: any single cheap proxy metric
(loss, one benchmark, one eval) is gameable and incomplete; a composite of
independent measurements is harder to game and tracks the thing you
actually care about. That is the same reason serious RAG and agent
evaluation uses a panel of metrics rather than one score.

## Run it

```bash
python3 capability_index.py
python3 -m unittest test_capability_index -v   # 6 tests
```

Stdlib only, deterministic (seeded per run and task). This is a simulation
with known ground truth, not a measurement of any real model; the numbers
illustrate the argument, they do not reproduce Anthropic's data.
