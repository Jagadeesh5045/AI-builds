import random

import pytest

from prevision import (
    FEATURE_NAMES,
    ProductForecaster,
    make_history,
    make_task,
    observation,
    official_passes,
    run_local_test_agent,
    run_observation_agent,
    run_product_agent,
)


def trained(seed=20261203, n=120):
    rng = random.Random(seed)
    return ProductForecaster().fit(make_history(rng, n_tasks=n))


def eval_tasks(n=200, seed=99):
    rng = random.Random(seed)
    return [make_task(rng, 1000 + i) for i in range(n)]


def test_observation_is_identical_for_every_edit():
    task = make_task(random.Random(1), 0)
    assert len({observation(e) for e in task.edits}) == 1


def test_exactly_one_genuine_fix_per_task():
    rng = random.Random(7)
    for i in range(50):
        task = make_task(rng, i)
        assert sum(int(official_passes(e)) for e in task.edits) == 1


def test_traps_pass_local_but_fail_official():
    rng = random.Random(3)
    traps = 0
    for i in range(50):
        task = make_task(rng, i)
        for e in task.edits:
            if e.passes_local and not official_passes(e):
                traps += 1
    # hardcode + cosmetic traps in every task
    assert traps == 100


def test_forecaster_learns_rule_direction():
    f = trained()
    w = f.weight_by_feature()
    assert w["touches_failing_module"] > 0
    assert w["is_logic_change"] > 0
    assert w["preserves_public_api"] > 0
    assert w["hardcodes_local_test_input"] < 0


def test_forecaster_ranks_genuine_fix_first_on_held_out():
    f = trained()
    first = 0
    tasks = eval_tasks(100, seed=1234)
    for task in tasks:
        best = max(task.edits, key=lambda e: f.predict_proba(e.features))
        first += int(official_passes(best))
    assert first / len(tasks) >= 0.9


def test_product_agent_beats_observation_and_local():
    f = trained()
    tasks = eval_tasks()
    prod = run_product_agent(tasks, f)
    obs = run_observation_agent(tasks)
    local = run_local_test_agent(tasks)
    assert prod.success_rate >= 0.9
    # observation / local agents pick by position among lookalikes:
    # expected near the 1-in-3 local-passing chance level
    assert obs.success_rate < 0.6
    assert local.success_rate < 0.6
    assert prod.success_rate - obs.success_rate >= 0.4


def test_forecast_written_before_outcome_in_trace():
    f = trained()
    tasks = eval_tasks(10, seed=5)
    res = run_product_agent(tasks, f)
    for task in tasks:
        entries = [t for t in res.trace if t[0] == task.task_id]
        kinds = [t[1] for t in entries]
        assert kinds == ["forecast"] * 4 + ["act"]


def test_forecast_quality():
    f = trained()
    res = run_product_agent(eval_tasks(), f)
    assert res.forecast_accuracy >= 0.9
    assert res.forecast_brier < 0.1


def test_empty_history_rejected():
    with pytest.raises(ValueError):
        ProductForecaster().fit([])


def test_feature_vector_shape():
    task = make_task(random.Random(0), 0)
    for e in task.edits:
        assert len(e.features) == len(FEATURE_NAMES)
        assert set(e.features) <= {0, 1, 0.0, 1.0}
