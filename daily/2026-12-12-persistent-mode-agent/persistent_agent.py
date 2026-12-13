"""Persistent-mode agent miniature, stdlib only.

Trending context (12 Dec 2026): OpenAI released GPT-6.3 Astra on
11 Dec 2026. Reporting of the launch (Reuters via TechXplore, Dev News
Digest and Silicon Noon, all 12 Dec 2026) describes a new "persistent
mode" in Codex and the Responses API that lets the model work on a
single complex task for hours, sometimes more than a day, with OpenAI
reporting 78.5% on a set of hard mathematical research problems in
persistent mode against 67.3% at maximum effort without it. Those are
the vendor's reported figures, not measurements made here.

This file does not run a model. It implements the *plumbing* that a
day-long mode needs, in a form you can test deterministically:

  * work is a list of steps, each with an idempotency key;
  * the agent runs in bounded time slices and checkpoints after
    every single step, so a crash, restart or budget pause loses at
    most the step in flight;
  * resuming reads the checkpoint and never re-executes a completed
    step (the idempotency key is checked before execution, and the
    executor in the demo refuses a duplicate key);
  * a simulated clock tracks elapsed work against a budget
    (default 24 simulated hours, echoing the reported day-long mode);
    when the budget is spent the agent pauses cleanly with a
    resumable checkpoint instead of failing;
  * a heartbeat ledger records slice starts, checkpoints and pauses,
    which is the audit trail a human supervisor would read.

Everything is simulated and deterministic: step durations are data,
not wall-clock time, so the tests run in milliseconds.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


def step_key(task_id: str, step_id: str) -> str:
    """Stable idempotency key for one step of one task."""
    raw = f"{task_id}:{step_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


@dataclass
class Step:
    step_id: str
    minutes: int          # simulated duration
    payload: str = ""

    def __post_init__(self):
        if self.minutes <= 0:
            raise ValueError("step minutes must be positive")


@dataclass
class Checkpoint:
    task_id: str
    done_keys: list = field(default_factory=list)   # idempotency keys, in order
    results: dict = field(default_factory=dict)     # step_id -> result string
    elapsed_minutes: int = 0
    slices: int = 0

    def to_json(self) -> str:
        return json.dumps({
            "task_id": self.task_id,
            "done_keys": self.done_keys,
            "results": self.results,
            "elapsed_minutes": self.elapsed_minutes,
            "slices": self.slices,
        }, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Checkpoint":
        d = json.loads(text)
        return cls(task_id=d["task_id"], done_keys=list(d["done_keys"]),
                   results=dict(d["results"]),
                   elapsed_minutes=int(d["elapsed_minutes"]),
                   slices=int(d["slices"]))


class DuplicateExecution(RuntimeError):
    """Raised by the demo executor if a step key is executed twice."""


class RecordingExecutor:
    """Executes a step deterministically and remembers every key used.

    A real executor would call tools or a model. This one returns a
    derived result string, and raises on a duplicate key so tests can
    prove the agent never re-runs completed work after a resume.
    """

    def __init__(self):
        self.executed: list[str] = []

    def __call__(self, task_id: str, step: Step) -> str:
        key = step_key(task_id, step.step_id)
        if key in self.executed:
            raise DuplicateExecution(f"step executed twice: {step.step_id}")
        self.executed.append(key)
        return f"done:{step.step_id}:{step.payload or 'ok'}"


class PersistentAgent:
    """Runs steps in slices, checkpointing after each step.

    slice_minutes caps how much simulated work one slice may start.
    A slice always finishes the step it started (steps are atomic),
    so a slice can overshoot its cap by less than one step.
    budget_minutes caps total elapsed simulated time; hitting it
    pauses the run with status 'budget_paused', not an error.
    """

    def __init__(self, task_id: str, steps: list[Step], executor,
                 slice_minutes: int = 120, budget_minutes: int = 24 * 60,
                 checkpoint: Checkpoint | None = None):
        if slice_minutes <= 0 or budget_minutes <= 0:
            raise ValueError("slice and budget must be positive")
        ids = [s.step_id for s in steps]
        if len(ids) != len(set(ids)):
            raise ValueError("step ids must be unique")
        self.task_id = task_id
        self.steps = steps
        self.executor = executor
        self.slice_minutes = slice_minutes
        self.budget_minutes = budget_minutes
        self.cp = checkpoint or Checkpoint(task_id=task_id)
        if self.cp.task_id != task_id:
            raise ValueError("checkpoint belongs to a different task")
        self.ledger: list[str] = []

    # -- introspection -------------------------------------------------
    def remaining(self) -> list[Step]:
        done = set(self.cp.done_keys)
        return [s for s in self.steps
                if step_key(self.task_id, s.step_id) not in done]

    def is_complete(self) -> bool:
        return not self.remaining()

    def progress(self) -> tuple[int, int]:
        return (len(self.steps) - len(self.remaining()), len(self.steps))

    # -- running -------------------------------------------------------
    def run_slice(self) -> str:
        """Run one slice. Returns 'complete', 'slice_done' or
        'budget_paused'."""
        if self.is_complete():
            return "complete"
        if self.cp.elapsed_minutes >= self.budget_minutes:
            self.ledger.append(
                f"slice {self.cp.slices + 1}: budget_paused at "
                f"{self.cp.elapsed_minutes} min")
            return "budget_paused"
        self.cp.slices += 1
        slice_start = self.cp.elapsed_minutes
        self.ledger.append(f"slice {self.cp.slices}: start at {slice_start} min")
        for step in self.remaining():
            if self.cp.elapsed_minutes >= self.budget_minutes:
                self.ledger.append(
                    f"slice {self.cp.slices}: budget_paused at "
                    f"{self.cp.elapsed_minutes} min")
                return "budget_paused"
            if (self.cp.elapsed_minutes - slice_start >= self.slice_minutes
                    and self.cp.elapsed_minutes > slice_start):
                self.ledger.append(
                    f"slice {self.cp.slices}: slice_done at "
                    f"{self.cp.elapsed_minutes} min")
                return "slice_done"
            result = self.executor(self.task_id, step)
            self.cp.done_keys.append(step_key(self.task_id, step.step_id))
            self.cp.results[step.step_id] = result
            self.cp.elapsed_minutes += step.minutes
            self.ledger.append(
                f"slice {self.cp.slices}: checkpoint {step.step_id} "
                f"at {self.cp.elapsed_minutes} min")
        self.ledger.append(
            f"slice {self.cp.slices}: complete at {self.cp.elapsed_minutes} min")
        return "complete"

    def run(self, max_slices: int = 1000) -> str:
        """Run slices until complete or budget-paused.

        A 'crash' is modelled by the caller simply stopping: the
        checkpoint (self.cp) is complete after every step, so a new
        PersistentAgent built with checkpoint=Checkpoint.from_json(
        old.to_json()) and a fresh executor-sharing-keys resumes
        exactly where the old one stopped. In this miniature the
        executor's duplicate guard is per-executor, so a resumed run
        must share the executor or a persistent key store; the tests
        share the executor, which is the honest analogue of a durable
        idempotency store.
        """
        for _ in range(max_slices):
            status = self.run_slice()
            if status in ("complete", "budget_paused"):
                return status
        raise RuntimeError("max_slices exceeded without completing")


def demo() -> dict:
    """A 12-step simulated long task: crashes mid-run, then resumes."""
    steps = [Step(f"step-{i:02d}", minutes=45 + (i % 4) * 15,
                  payload=f"part {i}") for i in range(12)]
    executor = RecordingExecutor()
    agent = PersistentAgent("long-research-task", steps, executor,
                            slice_minutes=120, budget_minutes=24 * 60)
    # First incarnation: run two slices, then 'crash' (drop the agent).
    agent.run_slice()
    agent.run_slice()
    saved = agent.cp.to_json()
    done_before_crash = len(agent.cp.done_keys)
    # New incarnation: restore from the serialised checkpoint only.
    restored = Checkpoint.from_json(saved)
    agent2 = PersistentAgent("long-research-task", steps, executor,
                             slice_minutes=120, budget_minutes=24 * 60,
                             checkpoint=restored)
    status = agent2.run()
    return {
        "status": status,
        "steps": len(steps),
        "done_before_crash": done_before_crash,
        "done_total": len(agent2.cp.done_keys),
        "executions": len(executor.executed),
        "elapsed_minutes": agent2.cp.elapsed_minutes,
        "slices_total": agent2.cp.slices,
        "duplicates": len(executor.executed) - len(set(executor.executed)),
    }


if __name__ == "__main__":
    out = demo()
    for k, v in out.items():
        print(f"{k}: {v}")
