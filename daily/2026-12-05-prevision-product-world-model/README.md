# PreVision in miniature: predict the product, not the observation

**Trending:** Li et al., *Predict the Product, Not the Observation:
Product-Level World Models for Coding Agents*, arXiv:2612.04946,
submitted 3 Dec 2026.

## Why this matters

World models help LLM agents plan by predicting what happens after an
action. Most agent world models predict the next *observation*. For
coding agents that is a weak target:

- Applying an edit returns the same confirmation (`edit applied`)
  whether or not the edit fixes the bug.
- Local tests can disagree with official outcomes: an edit that
  hardcodes the local test input passes locally and fails officially.

The paper argues the model should instead forecast the state of the
*product*: will the code pass the official tests, and how will the
rendered program behave? Its PreVision approach writes verified
product forecasts into the agent's reasoning at key decision points
during training, so the agent learns to anticipate outcomes and act
on its own predictions.

Reported results (the paper's figures, not this demo's): PreVision
improved trial-level task success over agent-only training by 10.4
percentage points on SWE-MM and 7.7 points on SWE-rebench V2 +
ScaleSWE, while also improving product-level prediction, on its
ProWM-Bench evaluation over real repository tasks.

## What this demo shows

Stdlib-only, fully synthetic, deterministic:

- Each task hides a bug in one module. Four candidate edits are
  offered in shuffled order: a genuine fix, a hardcoding trap, a
  cosmetic edit in the wrong module, and a logic edit that breaks
  the public API.
- Every edit returns the identical observation, and three of the four
  pass the local test, so neither an observation agent nor a
  local-test agent can reliably pick the fix.
- The hidden official outcome follows a rule over visible diff
  features. A `ProductForecaster` (logistic regression trained by
  gradient descent) learns that rule from 120 tasks of labelled
  history, seeing only features and outcomes, never the rule.
- The product agent writes a forecast probability for every
  candidate *before* any outcome is revealed, acts on the highest
  forecast, and its forecasts are then scored (accuracy and Brier
  score). The forecast-before-outcome ordering is in the trace and
  is checked by a test.

## Results (seeded demo run)

Run `python prevision.py` to reproduce. On 200 held-out tasks the
product agent succeeds on at least 90% of trials, while the
observation and local-test baselines stay below 60% (near the
positional chance level among lookalike edits), and the learned
weights recover the rule's direction: positive for touching the
failing module, making a logic change and preserving the public
API, negative for hardcoding the local test input. Exact numbers
are printed by the script and asserted by the tests.

## Honest limits

- The world here is a four-edit synthetic task with a clean hidden
  rule; real repositories have noisy features, partial test suites
  and outcomes that are expensive to verify. Learning the forecaster
  is easy here precisely because the feature set is small and the
  rule is deterministic.
- A product forecaster is only as good as its verified outcomes:
  PreVision's training loop depends on actually running official
  tests and rendered-behaviour checks to label forecasts, which is
  the costly part in practice.
- Forecasting the product does not replace running the tests. It
  ranks actions *before* spending the run, which is where the
  planning gain comes from.

## Run it

```bash
python prevision.py
python -m pytest test_prevision.py -q
```
