"""Loss is not capability: a miniature of Anthropic's 4 Dec 2026 argument.

Anthropic published pretraining loss curves (Claude 1 to Mythos Preview) to
rebut a proposal to use a single pretraining-loss value as a regulatory
threshold. Two claims matter here:

1. Large-scale reinforcement learning raises capability a lot while barely
   moving pretraining loss, so runs with almost identical loss can sit at
   very different capability levels.
2. Loss can be made to *look* worse (higher) by changing the learning rate
   or the objective, without the underlying model being weaker - so a
   loss threshold can be gamed in both directions.

This module simulates a small population of training runs where the latent
capability is known by construction, then shows:

* ranking runs by pretraining loss recovers capability poorly, and
* a composite capability index (the average of several independent task
  evaluations, in the spirit of the composite index Anthropic proposed)
  recovers the true ranking almost exactly.

Everything is stdlib-only and deterministic (seeded per run).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingRun:
    """One simulated training run. `capability` is ground truth, hidden
    from the metrics: it is what a regulator actually cares about."""

    name: str
    pretrain_tokens_b: float   # billions of pretraining tokens
    rl_steps_k: float          # thousands of RL steps after pretraining
    lr_scale: float            # 1.0 = honest schedule; !=1.0 inflates loss
    objective_shift: float     # loss offset from a changed objective

    @property
    def capability(self) -> float:
        """Latent capability in [0, 1). Pretraining helps with diminishing
        returns; RL helps a lot, which is the whole point."""
        pre = 0.45 * (1.0 - math.exp(-self.pretrain_tokens_b / 900.0))
        rl = 0.50 * (1.0 - math.exp(-self.rl_steps_k / 60.0))
        return pre + rl

    @property
    def pretraining_loss(self) -> float:
        """Reported pretraining loss. Depends on data scale and on the
        *reporting* choices (lr_scale, objective_shift) - but NOT on RL,
        because RL happens after the pretraining loss is measured."""
        base = 2.60 - 0.28 * math.log10(max(self.pretrain_tokens_b, 1.0) / 10.0 + 1.0)
        lr_penalty = 0.22 * abs(math.log2(self.lr_scale))  # off-schedule LR inflates loss
        return base + lr_penalty + self.objective_shift


def default_runs() -> list[TrainingRun]:
    """Twelve runs: honest runs, RL-heavy runs, and loss-gamed runs."""
    return [
        TrainingRun("base-small",        120,   0, 1.0, 0.00),
        TrainingRun("base-small+RL",     120,  90, 1.0, 0.00),
        TrainingRun("base-mid",          400,   0, 1.0, 0.00),
        TrainingRun("base-mid+RL",       400, 120, 1.0, 0.00),
        TrainingRun("base-large",       1200,   0, 1.0, 0.00),
        TrainingRun("base-large+RL",    1200, 150, 1.0, 0.00),
        TrainingRun("gamed-weak",        150,   5, 2.0, 0.18),  # weak, loss inflated
        TrainingRun("gamed-strong",     1100, 140, 0.5, 0.15),  # strong, loss inflated
        TrainingRun("honest-weak",       150,   5, 1.0, 0.00),
        TrainingRun("honest-strong",    1100, 140, 1.0, 0.00),
        TrainingRun("rl-only-boost",     250, 180, 1.0, 0.00),
        TrainingRun("pretrain-only",    2000,   0, 1.0, 0.00),
    ]


# --- task evaluations -------------------------------------------------------

TASKS = ("reasoning", "coding", "agentic_tool_use", "knowledge_qa")


def task_scores(run: TrainingRun) -> dict[str, float]:
    """Noisy per-task scores in [0, 1], each an independent measurement of
    the same latent capability (different seed per task and run)."""
    scores = {}
    for task in TASKS:
        rng = random.Random(f"{run.name}:{task}")
        measured = run.capability + rng.gauss(0.0, 0.02)
        scores[task] = min(1.0, max(0.0, measured))
    return scores


def composite_index(run: TrainingRun) -> float:
    """The proposed alternative: average several independent evaluations.
    No single evaluation is trusted; the average tracks capability."""
    scores = task_scores(run)
    return sum(scores.values()) / len(scores)


# --- ranking statistics -----------------------------------------------------

def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    for rank, i in enumerate(order):
        ranks[i] = float(rank)
    return ranks


def spearman(xs: list[float], ys: list[float]) -> float:
    """Spearman rank correlation, stdlib-only."""
    rx, ry = _ranks(xs), _ranks(ys)
    n = len(xs)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def evaluate(runs: list[TrainingRun]) -> dict:
    truth = [r.capability for r in runs]
    by_loss = spearman([-r.pretraining_loss for r in runs], truth)  # lower loss = "better"
    by_index = spearman([composite_index(r) for r in runs], truth)
    # Worst trap for a loss threshold: the strongest run ranked by loss.
    loss_order = sorted(runs, key=lambda r: r.pretraining_loss)
    strongest = max(runs, key=lambda r: r.capability)
    return {
        "spearman_loss_vs_capability": by_loss,
        "spearman_index_vs_capability": by_index,
        "strongest_run": strongest.name,
        "strongest_run_loss_rank": loss_order.index(strongest) + 1,  # 1 = lowest loss
        "n_runs": len(runs),
    }


def main() -> None:
    runs = default_runs()
    print(f"{'run':<18} {'loss':>6} {'true_cap':>9} {'index':>7}")
    for r in sorted(runs, key=lambda r: r.pretraining_loss):
        print(f"{r.name:<18} {r.pretraining_loss:6.3f} {r.capability:9.3f} {composite_index(r):7.3f}")
    stats = evaluate(runs)
    print()
    print(f"Spearman(loss ranking, true capability)   : {stats['spearman_loss_vs_capability']:+.3f}")
    print(f"Spearman(composite index, true capability): {stats['spearman_index_vs_capability']:+.3f}")
    print(f"Strongest run ({stats['strongest_run']}) ranks "
          f"#{stats['strongest_run_loss_rank']} of {stats['n_runs']} by loss - "
          "a loss threshold would misjudge the most capable run in the pool.")


if __name__ == "__main__":
    main()
