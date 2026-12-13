# Persistent-mode agent: checkpoint, resume, never repeat a step

A stdlib-only miniature of the plumbing behind a day-long agent mode:
bounded time slices, a checkpoint after every step, idempotency keys
that stop a resume from re-doing finished work, a clean pause when the
time budget runs out, and a heartbeat ledger a supervisor can audit.

## Why today

OpenAI released GPT-6.3 Astra on 11 December 2026. Reporting of the
launch on 12 December 2026 (Reuters via TechXplore; Dev News Digest,
12 Dec 2026; Silicon Noon, 12 Dec 2026) describes a new persistent
mode in Codex and the Responses API that lets the model work on a
single complex task for hours, sometimes more than a day. OpenAI
reports 78.5% in persistent mode on a set of hard mathematical
research problems that were open when first posed, against 67.3% at
maximum effort without it, and 76.5% against 60.8% on its
kernel-writing benchmark. Those are the vendor's reported figures,
not measurements made here, and this demo runs no model at all.

The interesting engineering question a day-long mode raises is not
the model, it is survivability: a run that lasts hours will meet
restarts, pauses and budget limits, so it must be able to stop at any
point and resume without losing or repeating work. That is what the
code here demonstrates and tests.

## What the code does

`persistent_agent.py`:

- A task is a list of `Step`s (simulated duration plus payload).
  Each step gets a stable SHA-256 idempotency key from task and step
  id.
- `PersistentAgent` runs in slices capped by `slice_minutes`. Steps
  are atomic: a slice finishes the step it started, then stops.
- After every step the checkpoint records the key, the result and
  the elapsed simulated time. The checkpoint serialises to JSON, so
  a new process can restore it exactly.
- `RecordingExecutor` refuses to execute the same key twice, which
  turns "resume repeated a step" from a silent cost into a loud test
  failure.
- When elapsed time reaches `budget_minutes` (default 1,440, echoing
  the reported day-long mode) the run returns `budget_paused` with a
  fully resumable checkpoint, not an error.
- Every slice start, checkpoint and pause is appended to a ledger:
  the audit trail for the run.

## Demo (verified locally, 12 Dec 2026)

A 12-step simulated long task (step durations 45 to 90 minutes,
810 simulated minutes in total):

- first incarnation runs two slices, completes 5 steps, then is
  dropped (the simulated crash);
- a second incarnation is built only from the JSON checkpoint and
  finishes the task: status complete, 12 of 12 steps done;
- total executions across both incarnations: 12, duplicates: 0;
- total slices across both incarnations: 6.

## Tests

12/12 passing (`python3 test_persistent_agent.py`, also runnable
under pytest): key stability and uniqueness, checkpoint JSON
round-trip, full run executes each step exactly once, slice cap
bounds work per slice, crash-and-resume repeats nothing, the
executor duplicate guard fires, budget pause is clean and resumable
with a raised budget, foreign checkpoints and duplicate step ids
are rejected, results are recorded in order, the ledger reads as an
audit trail, and the demo numbers above are asserted directly.

## Honest limits

Durations are simulated data, not wall-clock time, and the executor
is a deterministic stand-in, not a model or tool call. In a real
system the idempotency store must be durable and shared across
processes (a database table, not an in-memory list), and step
results that change the outside world need transactional checks of
their own. The miniature shows the control flow and the invariants;
it does not claim production readiness.
