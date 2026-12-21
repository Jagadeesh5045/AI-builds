"""Tests for the twinenv_shift miniature. Run: python3 -m pytest -q
or plain: python3 test_twinenv_shift.py"""

from twinenv_shift import (
    POLICIES, SETTINGS, Task, evaluate, make_tasks, paired_rescue,
    run_policy, shifted_environment,
)

BASELINE = {s.name: s.default for s in SETTINGS}


def make_task(shifted="db_port", loud=False, deps=("db_port", "env_var_name")):
    return Task(task_id="task-x", archetype="test", depends_on=deps,
                shifted_setting=shifted, failure_is_loud=loud)


def test_shift_changes_exactly_one_setting():
    for task in make_tasks():
        env = shifted_environment(task)
        changed = [k for k in env if env[k] != BASELINE[k]]
        assert changed == [task.shifted_setting]


def test_shifted_setting_is_a_dependency():
    # The benchmark design choice: the one change must matter to the task.
    for task in make_tasks():
        assert task.shifted_setting in task.depends_on


def test_every_policy_passes_on_baseline():
    for task in make_tasks():
        for policy in POLICIES:
            assert run_policy(policy, task, BASELINE).passed


def test_assume_fails_silent_shift_and_recovers_loud_one():
    silent = make_task(loud=False)
    loud = make_task(loud=True)
    assert not run_policy("assume", silent, shifted_environment(silent)).passed
    out = run_policy("assume", loud, shifted_environment(loud))
    assert out.passed and out.retries == 1


def test_shallow_probe_sees_visible_but_not_hidden_shifts():
    visible = make_task(shifted="db_port", loud=False)
    assert run_policy("shallow", visible,
                      shifted_environment(visible)).passed
    hidden = make_task(shifted="line_ending", loud=False,
                       deps=("line_ending", "locale_decimal"))
    assert not run_policy("shallow", hidden,
                          shifted_environment(hidden)).passed


def test_deep_policies_pass_every_shifted_twin():
    for task in make_tasks():
        env = shifted_environment(task)
        assert run_policy("deep_selective", task, env).passed
        assert run_policy("deep_full", task, env).passed


def test_selective_probing_is_cheaper_than_full_probing():
    summaries = evaluate(make_tasks())
    selective = summaries[("deep_selective", "shifted")]
    full = summaries[("deep_full", "shifted")]
    assert selective.pass_rate == full.pass_rate == 1.0
    assert selective.mean_steps < full.mean_steps
    assert selective.probed < full.probed


def test_assume_collapses_on_shifted_twins():
    summaries = evaluate(make_tasks())
    assert summaries[("assume", "baseline")].pass_rate == 1.0
    # Only loud failures recover, so the shifted pass rate stays well
    # under half, mirroring the direction of the reported benchmark.
    assert summaries[("assume", "shifted")].pass_rate < 0.6
    assert (summaries[("shallow", "shifted")].pass_rate
            > summaries[("assume", "shifted")].pass_rate)


def test_inspection_tax_is_small_against_retry_cost():
    summaries = evaluate(make_tasks())
    tax = (summaries[("deep_selective", "baseline")].mean_steps
           - summaries[("assume", "baseline")].mean_steps)
    assert 0 < tax < 4.0  # probing plus verifying, per task
    # On shifted machines the assuming policy is the expensive one
    # per passed task, because silent failures waste the whole attempt.
    assert (summaries[("assume", "shifted")].steps_per_pass
            > summaries[("deep_selective", "shifted")].steps_per_pass)


def test_paired_rescue_counts_cover_every_task_and_never_regress():
    tasks = make_tasks()
    for after in ("shallow", "deep_selective", "deep_full"):
        counts = paired_rescue(tasks, "assume", after)
        assert sum(counts.values()) == len(tasks)
        assert counts["regressed"] == 0
        assert counts["rescued"] > 0


def test_generation_is_deterministic():
    assert make_tasks() == make_tasks()
    assert make_tasks(seed=1) != make_tasks(seed=2)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"ok {test.__name__}")
    print(f"{len(tests)} tests passed")
