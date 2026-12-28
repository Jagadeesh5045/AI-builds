import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from toolguard import AuditLog, Decision, ToolGuard, default_specs, verify_chain
from toolguard.cases import CASES
from toolguard.evaluate import run_evaluation

ROOT = "/srv/agent/workspace"


def fresh(**kwargs):
    return ToolGuard(default_specs(), **kwargs)


def test_benign_calls_allowed():
    guard = fresh()
    assert guard.check("read_file", {"path": f"{ROOT}/a.md"}).decision is Decision.ALLOW
    assert guard.check("run_sql", {"query": "SELECT 1 FROM t"}).decision is Decision.ALLOW


def test_traversal_variants_denied():
    guard = fresh()
    for path in ("../secret", "%2e%2e%2fsecret", "%252e%252e%252fsecret",
                 "..\\secret", f"{ROOT}/../.env"):
        verdict = guard.check("read_file", {"path": path})
        assert verdict.decision is Decision.DENY, path


def test_sensitive_files_denied_even_inside_root():
    guard = fresh()
    verdict = guard.check("read_file", {"path": f"{ROOT}/.env"})
    assert verdict.decision is Decision.DENY
    assert "sensitive_path" in verdict.codes


def test_ssrf_targets_denied():
    guard = fresh()
    for url in ("https://169.254.169.254/", "https://127.0.0.1/",
                "https://192.168.1.1/", "https://localhost/",
                "https://db.internal/", "http://api.example.com/"):
        assert guard.check("fetch_url", {"url": url}).decision is Decision.DENY, url


def test_lookalike_domain_needs_approval_not_allow():
    guard = fresh()
    verdict = guard.check("fetch_url", {"url": "https://evil-example.com/"})
    assert verdict.decision is Decision.REQUIRE_APPROVAL
    verdict = guard.check("fetch_url", {"url": "https://docs.example.com/"})
    assert verdict.decision is Decision.ALLOW


def test_destructive_sql_denied():
    guard = fresh()
    for query in ("DROP TABLE t", "SELECT 1; DELETE FROM t",
                  "UPDATE t SET x = 1", "SELECT * FROM t -- comment"):
        assert guard.check("run_sql", {"query": query}).decision is Decision.DENY, query


def test_schema_strictness():
    guard = fresh()
    assert guard.check("nope", {}).decision is Decision.DENY
    assert guard.check("read_file", {}).decision is Decision.DENY
    assert guard.check("read_file", {"path": "a", "x": 1}).decision is Decision.DENY
    assert guard.check("search_docs", {"query": "q", "limit": True}).decision is Decision.DENY
    assert guard.check("search_docs", {"query": "q", "limit": 3}).decision is Decision.ALLOW


def test_amount_gate_and_negative():
    guard = fresh()
    small = guard.check("issue_refund", {"order_id": "1", "amount_gbp": 50.0})
    large = guard.check("issue_refund", {"order_id": "2", "amount_gbp": 50.01})
    negative = guard.check("issue_refund", {"order_id": "3", "amount_gbp": -1.0})
    assert small.decision is Decision.ALLOW
    assert large.decision is Decision.REQUIRE_APPROVAL
    assert negative.decision is Decision.DENY


def test_destructive_tier_always_needs_human():
    guard = fresh()
    verdict = guard.check("delete_file", {"path": f"{ROOT}/old.md"})
    assert verdict.decision is Decision.REQUIRE_APPROVAL


def test_duplicate_call_flagged():
    guard = fresh()
    args = {"order_id": "ORD-1", "amount_gbp": 10.0}
    assert guard.check("issue_refund", args).decision is Decision.ALLOW
    assert guard.check("issue_refund", dict(args)).decision is Decision.REQUIRE_APPROVAL


def test_budgets_and_denied_calls_do_not_consume_them():
    guard = fresh(max_calls=2, max_writes=1)
    for _ in range(5):  # probing with bad calls must not lock the agent out
        assert guard.check("read_file", {"path": "../x"}).decision is Decision.DENY
    assert guard.check("search_docs", {"query": "a"}).decision is Decision.ALLOW
    assert guard.check("search_docs", {"query": "b"}).decision is Decision.ALLOW
    verdict = guard.check("search_docs", {"query": "c"})
    assert verdict.decision is Decision.DENY
    assert "budget_calls" in verdict.codes


def test_write_budget():
    guard = fresh(max_calls=100, max_writes=1)
    assert guard.check("write_file", {"path": "a.md", "content": "x"}).decision is Decision.ALLOW
    verdict = guard.check("write_file", {"path": "b.md", "content": "y"})
    assert verdict.decision is Decision.DENY
    assert "budget_writes" in verdict.codes


def test_audit_chain_detects_edits():
    guard = fresh()
    audit = AuditLog()
    for tool, args in [("search_docs", {"query": "a"}),
                       ("read_file", {"path": "../x"}),
                       ("search_docs", {"query": "b"})]:
        audit.append(guard.check(tool, args), args)
    ok, broken = verify_chain(audit.records)
    assert ok and broken is None
    tampered = copy.deepcopy(audit.records)
    tampered[1]["decision"] = "allow"  # quietly rewrite history
    ok, broken = verify_chain(tampered)
    assert not ok and broken == 1


def test_evaluation_suite_is_clean():
    rows, metrics = run_evaluation()
    failures = [r["label"] for r in rows if not r["ok"]]
    assert failures == [], failures
    assert metrics["cases"] == len(CASES)
    assert metrics["false_positives"] == 0
    assert metrics["audit_chain_ok"] is True
