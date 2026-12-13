"""Tests for persistent_agent. Run: python3 -m pytest test_persistent_agent.py
or plain: python3 test_persistent_agent.py (runs the same checks)."""
import json

from persistent_agent import (Checkpoint, DuplicateExecution, PersistentAgent,
                              RecordingExecutor, Step, demo, step_key)


def make_steps(n=6, minutes=30):
    return [Step(f"s{i}", minutes=minutes, payload=f"p{i}") for i in range(n)]


def test_step_key_stable_and_unique():
    assert step_key("t", "a") == step_key("t", "a")
    assert step_key("t", "a") != step_key("t", "b")
    assert step_key("t", "a") != step_key("u", "a")


def test_checkpoint_json_roundtrip():
    cp = Checkpoint(task_id="t", done_keys=["k1"], results={"s0": "done:s0:ok"},
                    elapsed_minutes=90, slices=2)
    back = Checkpoint.from_json(cp.to_json())
    assert back == cp
    assert json.loads(cp.to_json())["elapsed_minutes"] == 90


def test_full_run_completes_each_step_once():
    ex = RecordingExecutor()
    ag = PersistentAgent("t", make_steps(), ex, slice_minutes=60)
    assert ag.run() == "complete"
    assert ag.is_complete()
    assert len(ex.executed) == 6
    assert len(set(ex.executed)) == 6
    assert ag.cp.elapsed_minutes == 180


def test_slice_cap_bounds_work_per_slice():
    ex = RecordingExecutor()
    ag = PersistentAgent("t", make_steps(n=6, minutes=30), ex, slice_minutes=60)
    assert ag.run_slice() == "slice_done"
    done, total = ag.progress()
    # A 60-min slice starting 30-min steps finishes exactly 2 steps.
    assert done == 2 and total == 6


def test_crash_and_resume_never_repeats_steps():
    steps = make_steps(n=8, minutes=20)
    ex = RecordingExecutor()
    ag = PersistentAgent("t", steps, ex, slice_minutes=40)
    ag.run_slice()
    saved = ag.cp.to_json()
    done_before = len(ag.cp.done_keys)
    ag2 = PersistentAgent("t", steps, ex, slice_minutes=40,
                          checkpoint=Checkpoint.from_json(saved))
    assert ag2.run() == "complete"
    assert done_before == 2
    assert len(ex.executed) == 8  # no DuplicateExecution, no repeats


def test_executor_duplicate_guard_fires():
    ex = RecordingExecutor()
    step = Step("s0", minutes=10)
    ex("t", step)
    try:
        ex("t", step)
    except DuplicateExecution:
        return
    raise AssertionError("duplicate execution was not refused")


def test_budget_pause_is_clean_and_resumable():
    ex = RecordingExecutor()
    steps = make_steps(n=10, minutes=60)
    ag = PersistentAgent("t", steps, ex, slice_minutes=600, budget_minutes=180)
    assert ag.run() == "budget_paused"
    done, _ = ag.progress()
    assert done == 3 and ag.cp.elapsed_minutes == 180
    # Raising the budget on resume finishes the job, still once each.
    ag2 = PersistentAgent("t", steps, ex, slice_minutes=600,
                          budget_minutes=600,
                          checkpoint=Checkpoint.from_json(ag.cp.to_json()))
    assert ag2.run() == "complete"
    assert len(ex.executed) == 10


def test_checkpoint_mismatch_rejected():
    try:
        PersistentAgent("other", make_steps(), RecordingExecutor(),
                        checkpoint=Checkpoint(task_id="t"))
    except ValueError:
        return
    raise AssertionError("foreign checkpoint was accepted")


def test_duplicate_step_ids_rejected():
    try:
        PersistentAgent("t", [Step("x", 10), Step("x", 10)],
                        RecordingExecutor())
    except ValueError:
        return
    raise AssertionError("duplicate step ids were accepted")


def test_results_recorded_in_order():
    ex = RecordingExecutor()
    ag = PersistentAgent("t", make_steps(n=3), ex, slice_minutes=1000)
    ag.run()
    assert list(ag.cp.results) == ["s0", "s1", "s2"]
    assert ag.cp.results["s1"] == "done:s1:p1"


def test_ledger_is_an_audit_trail():
    ex = RecordingExecutor()
    ag = PersistentAgent("t", make_steps(n=3, minutes=10), ex, slice_minutes=20)
    ag.run()
    joined = "\n".join(ag.ledger)
    assert "checkpoint s0" in joined and "complete" in joined
    assert ag.ledger[0].startswith("slice 1: start")


def test_demo_crash_resume_numbers():
    out = demo()
    assert out["status"] == "complete"
    assert out["steps"] == 12
    assert out["done_total"] == 12
    assert out["executions"] == 12
    assert out["duplicates"] == 0
    assert 0 < out["done_before_crash"] < 12
    assert out["elapsed_minutes"] == sum(45 + (i % 4) * 15 for i in range(12))


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)}/{len(fns)} tests passing")
