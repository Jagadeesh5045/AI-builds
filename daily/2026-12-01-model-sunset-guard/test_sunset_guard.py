"""Tests for sunset_guard. Run: python3 -m pytest test_sunset_guard.py -q
(or plain python3 test_sunset_guard.py)."""
from datetime import date

from sunset_guard import (ALLOW, BLOCK_RETIRED, REROUTE, UNKNOWN,
                          WARN_DEADLINE, audit, reroute_cost, resolve,
                          scan_source)

BEFORE = date(2026, 11, 15)
ON_DAY = date(2026, 12, 1)
AFTER_DEADLINE = date(2026, 12, 12)


def test_active_model_allows():
    r = resolve("gemini-3.8-flash", ON_DAY)
    assert r.action == ALLOW and r.effective_model == "gemini-3.8-flash"


def test_reroute_after_effective_date():
    r = resolve("gemini-2.5-pro", ON_DAY)
    assert r.action == REROUTE and r.effective_model == "gemini-3.8-flash"


def test_reroute_warns_before_effective_date():
    r = resolve("gemini-2.5-pro", BEFORE)
    assert r.action == WARN_DEADLINE and r.effective_model == "gemini-2.5-pro"


def test_retired_model_blocks_with_successor():
    r = resolve("gpt-image-1-mini", ON_DAY)
    assert r.action == BLOCK_RETIRED and r.effective_model is None
    assert "gpt-image-2.6-sunburst" in r.reason


def test_retired_without_successor_still_blocks():
    r = resolve("claude-sonnet-4.5", ON_DAY)
    assert r.action == BLOCK_RETIRED and "No successor named" in r.reason


def test_deadline_warns_before_and_blocks_after():
    assert resolve("gpt-5", ON_DAY).action == WARN_DEADLINE
    r = resolve("gpt-5", AFTER_DEADLINE)
    assert r.action == BLOCK_RETIRED and "gpt-6.1-sol" in r.reason


def test_unknown_model_is_flagged_not_allowed():
    r = resolve("totally-made-up-9", ON_DAY)
    assert r.action == UNKNOWN and r.effective_model is None


def test_scan_finds_quoted_registry_names_and_assignments():
    src = 'a = "gemini-2.5-flash"\ncall(model="mystery-1")\n'
    found = scan_source(src)
    assert found[0] == "gemini-2.5-flash" and "mystery-1" in found


def test_scan_ignores_unquoted_mentions_in_comments():
    src = "# we used to use gemini-2.5-pro here\nx = 1\n"
    assert scan_source(src) == []


def test_audit_groups_and_counts():
    files = {"a.py": 'm="gemini-2.5-pro"', "b.py": 'm="claude-sonnet-4.5"',
             "c.py": 'm="gemini-3.8-flash"'}
    rep = audit(files, ON_DAY)
    assert rep.blocking == 1 and rep.needs_work == 2
    assert len(rep.by_action[ALLOW]) == 1


def test_audit_dedupes_across_files():
    files = {"a.py": 'm="gpt-5"', "b.py": 'n="gpt-5"'}
    rep = audit(files, ON_DAY)
    assert sum(len(v) for v in rep.by_action.values()) == 1


def test_reroute_cost_arithmetic():
    assert reroute_cost(1_000_000, 0, 4.00, 20.00) == 4.00
    assert abs(reroute_cost(500_000, 100_000, 2.00, 10.00) - 2.00) < 1e-9
    # Doubling both rates exactly doubles the bill for the same traffic.
    base = reroute_cost(2_000_000, 300_000, 2.00, 10.00)
    assert reroute_cost(2_000_000, 300_000, 4.00, 20.00) == 2 * base


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
    print(f"{len(fns)}/{len(fns)} tests passing")
