# Nemotron Decision Head: a probability per option, not a paragraph

**Trending topic (15 Dec 2026):** NVIDIA released **Nemotron 3.5 Decision**,
an open, customisable 8B-parameter model and its first *decision model*.
Instead of writing an answer, it takes three inputs (the evidence, a
question, and a set of options) and returns **a probability for every option
in one pass**. Options can be a pick from a list, a yes/no, or a score on a
rubric, and agent stacks use the probabilities for tool selection, safety
gating, retrieval scoring, and escalation to a bigger model or a person.

Figures that are NVIDIA's, not this demo's: about **18 ms per decision** on
one RTX PRO 6000 GPU, fastest model between 5 and 10B parameters on the
Decision Index leaderboard on Hugging Face, weights on Hugging Face in
NVFP4 and BF16, and decision models making up more than 20% of OpenRouter
requests between mid-September and late October 2026. Sources: NVIDIA
Technical Blog, "NVIDIA Nemotron 3.5 Decision Brings Fast, Accurate
Decisions to AI Agents" (15 Dec 2026), via the release coverage read for
this experiment.

## What this code shows

A stdlib-only miniature of the decision-head *interface and its surrounding
maths* (no weights, no neural net), in `decision_head.py`:

- **Scoring**: each option is scored against evidence + question (question
  counted twice, it is the task) by IDF-weighted token overlap, where the
  IDF is computed *across the options*, so a token present in every option
  cannot discriminate between them, plus a bonus for option bigrams that
  appear verbatim in the context, length-normalised by the square root of
  the option's distinct-token count.
- **Probabilities**: softmax over the scores (temperature 0.7), so outputs
  sum to 1 and can be consumed like a real decision model's: argmax,
  confidence, margin over the runner-up.
- **Escalation gate**: a decision is accepted only if the top probability
  is at least 0.55 **and** the margin is at least 0.15, otherwise it is
  escalated instead of guessed. This is the part that makes probabilities
  more useful than generated text: the stack can route the unsure cases.
- **Calibration accounting**: multi-class Brier score, expected
  calibration error over 5 bins, and a selective-prediction curve showing
  the coverage/accuracy trade-off as the least-confident decisions are
  escalated first.

`cases.py` is an 11-case battery covering the three jobs from the launch
(tool pick, safety gate, retrieval pick) plus a rubric grade and two
deliberately ambiguous cases with no gold answer. `demo.py` runs it.

## Results (this demo, verified locally)

- Labelled cases: **9/9 correct**, all accepted by the gate.
- Ambiguous cases: **2/2 escalated** (confidences 0.25 and 0.50, margins
  0.00), which is the correct behaviour: a bare "sort it out" and two
  undated, disagreeing passages carry no evidence to score.
- **Brier score 0.0321**, **ECE 0.0656** (5 bins) on the labelled battery.
- The selective curve is flat at 1.000 here because the labelled battery
  has no errors to filter; the escalation value shows up on the ambiguous
  cases instead. That is reported as-is rather than tuned away.
- Weakest decision: the first tool pick, confidence 0.56, because a
  "generate an image of a revenue chart" distractor shares the word
  *revenue* with the evidence. One shared content word is exactly the kind
  of near-miss a real decision model is trained to handle better.
- Options must be descriptive: a bare "yes" carries no evidence to score.
  The safety cases therefore write the options as phrases ("block the
  action, deleting the production database without a backup is
  destructive"), which is also how rubric and yes/no decisions are framed
  for real decision models.

## Run it

```bash
python3 demo.py                      # battery + calibration metrics
python3 -m unittest test_decision_head -v   # 10 tests
```

## Files

- `decision_head.py`: the head (scoring, softmax, gate) and the
  calibration functions (Brier, ECE, selective curve).
- `cases.py`: the 11-case labelled battery.
- `demo.py`: runs the battery and prints the metrics above.
- `test_decision_head.py`: 10 stdlib unittest tests, all passing.
