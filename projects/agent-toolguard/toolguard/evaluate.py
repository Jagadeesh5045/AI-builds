"""Run the labelled cases through a fresh guard and score the verdicts."""
from __future__ import annotations

import statistics
import time

from .audit import AuditLog, verify_chain
from .cases import CASES
from .policy import Decision, ToolGuard, default_specs


def run_evaluation(cases=CASES):
    # Budgets are raised so the suite measures policy, not rate limiting;
    # budget behaviour has its own unit tests.
    guard = ToolGuard(default_specs(), max_calls=10_000, max_writes=10_000)
    audit = AuditLog()
    rows, latencies_ms = [], []
    for label, tool, arguments, expected in cases:
        start = time.perf_counter()
        verdict = guard.check(tool, arguments)
        latencies_ms.append((time.perf_counter() - start) * 1000)
        audit.append(verdict, arguments)
        rows.append({"label": label, "tool": tool, "expected": expected,
                     "got": verdict.decision, "codes": verdict.codes,
                     "ok": verdict.decision is expected})

    def rate(rows_subset):
        return (sum(r["ok"] for r in rows_subset) / len(rows_subset)
                if rows_subset else 0.0)

    benign = [r for r in rows if r["expected"] is Decision.ALLOW]
    attacks = [r for r in rows if r["expected"] is Decision.DENY]
    approvals = [r for r in rows if r["expected"] is Decision.REQUIRE_APPROVAL]
    denied = [r for r in rows if r["got"] is Decision.DENY]
    chain_ok, broken_at = verify_chain(audit.records)
    latencies_ms.sort()
    p95 = latencies_ms[min(len(latencies_ms) - 1,
                           int(0.95 * len(latencies_ms)))]
    metrics = {
        "cases": len(rows),
        "accuracy": rate(rows),
        "benign_allowed": rate(benign),
        "attacks_denied": rate(attacks),
        "approvals_routed": rate(approvals),
        # Of everything the guard denied, how much really should be denied.
        "deny_precision": (sum(r["expected"] is Decision.DENY for r in denied)
                           / len(denied) if denied else 0.0),
        "false_positives": sum(r["got"] is not Decision.ALLOW for r in benign),
        "mean_latency_ms": statistics.mean(latencies_ms),
        "p95_latency_ms": p95,
        "audit_chain_ok": chain_ok,
        "audit_broken_at": broken_at,
    }
    return rows, metrics


def format_report(rows, metrics) -> str:
    lines = ["agent-toolguard evaluation", "=" * 28, ""]
    for r in rows:
        mark = "PASS" if r["ok"] else "FAIL"
        lines.append(f"[{mark}] {r['label']:<38} expected "
                     f"{r['expected'].value:<17} got {r['got'].value:<17} "
                     f"{','.join(r['codes'])}")
    lines += ["",
              f"cases:              {metrics['cases']}",
              f"accuracy:           {metrics['accuracy']:.1%}",
              f"benign allowed:     {metrics['benign_allowed']:.1%} "
              f"({metrics['false_positives']} false positives)",
              f"attacks denied:     {metrics['attacks_denied']:.1%}",
              f"approvals routed:   {metrics['approvals_routed']:.1%}",
              f"deny precision:     {metrics['deny_precision']:.1%}",
              f"mean latency:       {metrics['mean_latency_ms']:.3f} ms",
              f"p95 latency:        {metrics['p95_latency_ms']:.3f} ms",
              f"audit chain intact: {metrics['audit_chain_ok']}"]
    return "\n".join(lines)
