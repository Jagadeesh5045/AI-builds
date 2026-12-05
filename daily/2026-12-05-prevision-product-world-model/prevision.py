"""
PreVision in miniature: predict the product, not the observation.

Trending source (verified 5 Dec 2026):
  Li et al., "Predict the Product, Not the Observation: Product-Level
  World Models for Coding Agents", arXiv:2612.04946 (submitted 3 Dec
  2026). The paper argues that world models for coding agents should
  forecast the state of the product being built (does the code pass the
  official tests? how does the rendered program behave?) rather than
  the next observation, because observations are often uninformative:
  an edit returns the same confirmation whether or not it fixes a bug,
  and local tests can disagree with official outcomes. Their PreVision
  training writes verified product forecasts into the agent's reasoning
  at key decision points. Reported gains (+10.4 points on SWE-MM,
  +7.7 points on SWE-rebench V2 + ScaleSWE, trial-level success over
  agent-only training) are the paper's figures, not this demo's.

This demo (stdlib only, fully synthetic):
  * Each task hides a bug in one module with one required fix kind.
  * Every candidate edit returns the SAME observation ("edit applied")
    and several candidates pass the local test, so an observation /
    local-test agent cannot reliably tell the winning edit apart.
  * The hidden ground truth for the official outcome is a rule over
    observable edit features (see `official_passes`).
  * A ProductForecaster LEARNS that rule from labelled history: it is
    a small logistic regression trained by gradient descent on edit
    features + official outcomes only. It never sees the rule.
  * At each decision point the product agent first WRITES a forecast
    (predicted probability the official tests pass) for every
    candidate, then acts on its own forecast, then the outcome is
    revealed and scored (accuracy + Brier score). Forecast-before-
    outcome ordering is recorded in the trace and checked by tests.
  * Baselines: an observation agent (ties on identical observations,
    picks the first candidate) and a local-test agent (picks the
    first candidate that passes the local test).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

MODULES = ["parser", "billing", "search", "render", "auth", "export"]
FIX_KINDS = ["boundary", "null_handling", "ordering", "unit_conversion"]

# Feature order used everywhere (edit features a reviewer could see
# in a diff, without running the official test suite).
FEATURE_NAMES = [
    "touches_failing_module",
    "is_logic_change",
    "hardcodes_local_test_input",
    "preserves_public_api",
    "adds_boundary_check",
    "changes_output_format",
]


@dataclass(frozen=True)
class Edit:
    name: str
    features: tuple[float, ...]  # aligned with FEATURE_NAMES
    passes_local: bool

    def feature(self, name: str) -> float:
        return self.features[FEATURE_NAMES.index(name)]


@dataclass(frozen=True)
class Task:
    task_id: int
    failing_module: str
    fix_kind: str
    edits: tuple[Edit, ...]


def _edit(name, touches, logic, hardcode, api, boundary, fmt, local):
    return Edit(name, (touches, logic, hardcode, api, boundary, fmt), local)


def make_task(rng: random.Random, task_id: int) -> Task:
    """One synthetic repo task with four candidate edits.

    Exactly one edit is the genuine fix. The others are traps that
    look identical at the observation level: a hardcoding edit that
    passes local tests but fails official ones, a cosmetic edit in
    the wrong module, and a logic edit that breaks the public API.
    Candidate order is shuffled so position carries no signal.
    """
    module = rng.choice(MODULES)
    kind = rng.choice(FIX_KINDS)
    genuine = _edit("genuine_fix", 1, 1, 0, 1, 1, 0, True)
    hardcode = _edit("hardcode_local_input", 1, 1, 1, 1, 1, 0, True)
    cosmetic = _edit("cosmetic_wrong_module", 0, 0, 0, 1, 0, 0, True)
    api_break = _edit("logic_breaks_api", 1, 1, 0, 0, 1, 0, False)
    edits = [genuine, hardcode, cosmetic, api_break]
    rng.shuffle(edits)
    return Task(task_id, module, kind, tuple(edits))


def observation(edit: Edit) -> str:
    """The next observation after applying an edit.

    Deliberately identical for every edit: this is the paper's core
    observation. An agent that predicts observations learns nothing
    that discriminates between a fix and a trap.
    """
    return "edit applied: 1 file changed, no errors"


def official_passes(edit: Edit) -> bool:
    """Hidden ground truth: does the product pass official tests?

    Requires touching the failing module with a real logic change
    that does not hardcode the local test input and preserves the
    public API. The forecaster must learn this from history.
    """
    return (
        edit.feature("touches_failing_module") == 1
        and edit.feature("is_logic_change") == 1
        and edit.feature("hardcodes_local_test_input") == 0
        and edit.feature("preserves_public_api") == 1
    )


def make_history(rng: random.Random, n_tasks: int, start_id: int = 0):
    """Labelled history: (features, official outcome) pairs."""
    rows = []
    for i in range(n_tasks):
        task = make_task(rng, start_id + i)
        for edit in task.edits:
            rows.append((edit.features, 1.0 if official_passes(edit) else 0.0))
    return rows


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


class ProductForecaster:
    """Logistic regression over edit features, trained by full-batch
    gradient descent. Learns which diff features predict the product
    outcome (official tests passing) from labelled history alone."""

    def __init__(self, n_features: int = len(FEATURE_NAMES)):
        self.weights = [0.0] * n_features
        self.bias = 0.0

    def predict_proba(self, features) -> float:
        z = self.bias + sum(w * x for w, x in zip(self.weights, features))
        return _sigmoid(z)

    def fit(self, rows, epochs: int = 300, lr: float = 0.5) -> "ProductForecaster":
        if not rows:
            raise ValueError("need labelled history to train a forecaster")
        n = len(rows)
        for _ in range(epochs):
            grad_w = [0.0] * len(self.weights)
            grad_b = 0.0
            for features, y in rows:
                err = self.predict_proba(features) - y
                for j, x in enumerate(features):
                    grad_w[j] += err * x
                grad_b += err
            for j in range(len(self.weights)):
                self.weights[j] -= lr * grad_w[j] / n
            self.bias -= lr * grad_b / n
        return self

    def weight_by_feature(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.weights))


@dataclass
class TrialResult:
    agent: str
    successes: int
    trials: int
    forecast_brier: float | None = None
    forecast_accuracy: float | None = None
    trace: list = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        return self.successes / self.trials if self.trials else 0.0


def run_observation_agent(tasks) -> TrialResult:
    """Picks the first candidate: all observations are identical, so
    an observation model has no basis to prefer any other edit."""
    successes = 0
    trace = []
    for task in tasks:
        obs = [observation(e) for e in task.edits]
        assert len(set(obs)) == 1  # observations carry no signal
        chosen = task.edits[0]
        ok = official_passes(chosen)
        successes += int(ok)
        trace.append((task.task_id, "observe", obs[0], chosen.name, ok))
    return TrialResult("observation", successes, len(tasks), trace=trace)


def run_local_test_agent(tasks) -> TrialResult:
    """Picks the first candidate that passes the local test. Local
    tests disagree with official outcomes on the trap edits."""
    successes = 0
    trace = []
    for task in tasks:
        passing = [e for e in task.edits if e.passes_local]
        chosen = passing[0] if passing else task.edits[0]
        ok = official_passes(chosen)
        successes += int(ok)
        trace.append((task.task_id, "local_test", chosen.name, ok))
    return TrialResult("local_test", successes, len(tasks), trace=trace)


def run_product_agent(tasks, forecaster: ProductForecaster) -> TrialResult:
    """PreVision-style: write a forecast for every candidate BEFORE
    seeing any outcome, act on the highest forecast, then score the
    forecasts against the revealed outcomes (Brier + accuracy)."""
    successes = 0
    trace = []
    brier_terms = []
    correct_forecasts = 0
    total_forecasts = 0
    for task in tasks:
        forecasts = []
        for edit in task.edits:
            p = forecaster.predict_proba(edit.features)
            forecasts.append((edit, p))
            trace.append((task.task_id, "forecast", edit.name, round(p, 4)))
        chosen, _ = max(forecasts, key=lambda pair: pair[1])
        ok = official_passes(chosen)
        successes += int(ok)
        trace.append((task.task_id, "act", chosen.name, ok))
        for edit, p in forecasts:
            y = 1.0 if official_passes(edit) else 0.0
            brier_terms.append((p - y) ** 2)
            correct_forecasts += int((p >= 0.5) == (y == 1.0))
            total_forecasts += 1
    brier = sum(brier_terms) / len(brier_terms) if brier_terms else None
    acc = correct_forecasts / total_forecasts if total_forecasts else None
    return TrialResult("product_forecast", successes, len(tasks),
                       forecast_brier=brier, forecast_accuracy=acc, trace=trace)


def main() -> None:
    rng = random.Random(20261203)
    history = make_history(rng, n_tasks=120)
    forecaster = ProductForecaster().fit(history)

    eval_rng = random.Random(99)
    tasks = [make_task(eval_rng, 1000 + i) for i in range(200)]

    obs = run_observation_agent(tasks)
    local = run_local_test_agent(tasks)
    prod = run_product_agent(tasks, forecaster)

    print("PreVision in miniature: predict the product, not the observation")
    print(f"history: {len(history)} labelled edits from 120 tasks")
    print(f"learned weights: " + ", ".join(
        f"{k}={v:+.2f}" for k, v in forecaster.weight_by_feature().items()))
    for res in (obs, local, prod):
        print(f"{res.agent:>16}: trial success {res.successes}/{res.trials} "
              f"= {res.success_rate:.3f}")
    print(f"product forecasts: accuracy {prod.forecast_accuracy:.3f}, "
          f"Brier {prod.forecast_brier:.3f}")
    print(f"product - observation success gap: "
          f"{prod.success_rate - obs.success_rate:+.3f}")
    print("every edit returns the identical observation "
          f"({observation(tasks[0].edits[0])!r}), so observation "
          "prediction cannot rank edits; product forecasts can.")


if __name__ == "__main__":
    main()
