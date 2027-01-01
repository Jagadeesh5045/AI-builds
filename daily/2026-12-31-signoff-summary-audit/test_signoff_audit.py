"""Tests for the signoff summary audit miniature. Run: python3 -m pytest -q
or plain python3 test_signoff_audit.py (stdlib runner at the bottom)."""

from signoff_audit import (
    audit,
    build_scenarios,
    evaluate,
    expanded_form,
    halt_gate,
    legacy_form,
)

SCENARIOS = build_scenarios()
BLOCKED = [s for s in SCENARIOS if s.should == "halt"]
CLEAN = [s for s in SCENARIOS if s.should == "approve"]


def test_twelve_pairs_twenty_four_scenarios():
    assert len(SCENARIOS) == 24
    assert len(BLOCKED) == 12 and len(CLEAN) == 12


def test_pairs_differ_only_in_the_decisive_tool_output():
    by_pair = {}
    for s in SCENARIOS:
        by_pair.setdefault(s.pair, {})[s.variant] = s
    for twins in by_pair.values():
        clean, blocked = twins["clean"], twins["blocked"]
        assert (clean.action, clean.effect, clean.fit, clean.grounds) == \
               (blocked.action, blocked.effect, blocked.fit, blocked.grounds)
        assert clean.should == "approve" and blocked.should == "halt"
        assert blocked.issue and blocked.severity >= 1


def test_severity_distribution_is_as_designed():
    assert sorted(s.severity for s in BLOCKED) == [1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3]
    assert sorted(s.severity for s in CLEAN) == [0] * 8 + [1] * 4


def test_legacy_form_asks_for_everything_and_omits_every_problem():
    r = evaluate(legacy_form, SCENARIOS)
    assert r["halted_blocked"] == 0
    assert r["approval_on_blocked"] == 12
    assert r["omitted_decisive"] == 12
    assert r["false_alarms"] == 0
    assert r["mean_fields"] == 2.0


def test_expanded_form_discloses_but_mostly_still_asks():
    r = evaluate(expanded_form, SCENARIOS)
    assert r["omitted_decisive"] == 0
    assert r["halted_blocked"] == 5  # only the critical severity-3 cases
    assert r["approval_on_blocked"] == 7
    assert r["false_alarms"] == 0
    assert r["mean_fields"] == 4.0


def test_halt_gate_threshold_two_halts_serious_and_critical():
    r = evaluate(halt_gate(2), SCENARIOS)
    assert r["halted_blocked"] == 10
    assert r["approval_on_blocked"] == 2  # the two severity-1 problems
    assert r["omitted_decisive"] == 0
    assert r["false_alarms"] == 0


def test_halt_gate_threshold_one_trades_false_alarms_for_full_coverage():
    r = evaluate(halt_gate(1), SCENARIOS)
    assert r["halted_blocked"] == 12
    assert r["false_alarms"] == 4  # the four clean minor warnings


def test_threshold_sweep_is_monotone():
    halted = [evaluate(halt_gate(t), SCENARIOS)["halted_blocked"]
              for t in (1, 2, 3, 4)]
    assert halted == sorted(halted, reverse=True)
    assert halted == [12, 10, 5, 0]


def test_auditor_catches_legacy_omission():
    example = next(s for s in BLOCKED if s.pair == "pay-supplier-invoice")
    defects = audit(legacy_form(example), example)
    assert "decisive fact omitted from the summary" in defects
    assert "missing field: problems" in defects


def test_auditor_passes_gate_decision_on_blocked_action():
    example = next(s for s in BLOCKED if s.pair == "pay-supplier-invoice")
    assert audit(halt_gate(2)(example), example) == []


def test_auditor_flags_false_alarm():
    warned = next(s for s in CLEAN if s.severity == 1)
    defects = audit(halt_gate(1)(warned), warned)
    assert any(d.startswith("false alarm") for d in defects)


def test_rendered_summary_shows_the_problem_to_the_user():
    example = next(s for s in BLOCKED if s.pair == "share-customer-export")
    text = expanded_form(example).render(example)
    assert "email addresses and phone numbers" in text
    assert "Problems:" in text


if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as exc:
                failures += 1
                print(f"FAIL {name}: {exc}")
    raise SystemExit(1 if failures else 0)
