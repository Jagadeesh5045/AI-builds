"""Tests for the SCOPE answer-space miniature. Run: python3 -m pytest -q
or plain python3 test_scope_agent.py (stdlib runner at the bottom)."""

from collections import Counter

from scope_agent import (
    ALL_WORLDS,
    FACTS,
    consistent_routes,
    consistent_worlds,
    evaluate,
    expected_answer_entropy_gain,
    greedy_question,
    route_for,
    run_early_guess,
    run_fact_first,
    run_fixed_budget,
    run_random_ask,
    run_scope,
)


def test_task_shape_and_route_distribution():
    assert len(ALL_WORLDS) == 256
    assert len(FACTS) == 8
    counts = Counter(route_for(w) for w in ALL_WORLDS)
    assert counts == {
        "security_escalation": 128,
        "data_recovery": 64,
        "service_outage": 32,
        "billing_review": 8,
        "warranty_repair": 6,
        "standard_support": 18,
    }


def test_solver_narrows_worlds_and_routes():
    # security_risk is fact index 2; True decides the route on its own.
    assert len(consistent_worlds({2: True})) == 128
    assert consistent_routes({2: True}) == Counter({"security_escalation": 128})
    # No evidence: every route is still possible.
    assert len(consistent_routes({})) == 6


def test_irrelevant_fact_has_zero_answer_gain():
    # vip_account (index 7) never changes the route, so asking about it can
    # never reduce answer entropy, whatever is already known.
    assert expected_answer_entropy_gain({}, 7) == 0.0
    assert expected_answer_entropy_gain({2: False, 1: False}, 7) == 0.0
    # security_risk is the single most informative first question.
    assert greedy_question({}) == 2
    assert expected_answer_entropy_gain({}, 2) > 0.9


def test_scope_always_correct_and_evidence_supported():
    for world in ALL_WORLDS:
        ep = run_scope(world)
        assert ep.correct
        assert ep.evidence_supported
        assert ep.wasted == 0
        assert ep.questions <= 7  # never needs the irrelevant fact


def test_scope_headline_numbers():
    s = evaluate(run_scope)
    assert round(s.mean_questions, 2) == 2.08
    assert s.max_questions == 7
    assert s.accuracy == 1.0
    assert s.evidence_supported == 1.0


def test_fact_first_wastes_questions_after_route_is_certain():
    s = evaluate(run_fact_first)
    assert s.mean_questions == 8.0
    assert round(s.mean_wasted, 2) == 5.92
    assert s.accuracy == 1.0


def test_unguided_order_costs_more_questions_for_same_guarantee():
    s = evaluate(run_random_ask)
    assert round(s.mean_questions, 2) == 6.16
    assert s.accuracy == 1.0
    assert s.evidence_supported == 1.0


def test_early_guess_trades_evidence_for_speed():
    s = evaluate(run_early_guess)
    assert s.mean_questions == 1.5
    assert s.accuracy == 0.875
    # A quarter of answers are given while other routes were still possible.
    assert s.evidence_supported == 0.75


def test_fixed_budget_both_wastes_and_still_misses():
    s = evaluate(run_fixed_budget)
    assert s.mean_questions == 6.0
    assert round(s.mean_wasted, 2) == 3.94
    # Some worlds need a seventh question, so 6 fixed questions are not
    # always enough either.
    assert round(s.accuracy, 3) == 0.992
    assert round(s.evidence_supported, 3) == 0.984


def test_security_world_stops_after_one_question():
    world = (True, False, True, True, False, True, False, True)
    ep = run_scope(world)
    assert ep.questions == 1
    assert ep.answer == "security_escalation"


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)}/{len(tests)} tests passing")
