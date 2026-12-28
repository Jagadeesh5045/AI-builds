"""Demo: run the labelled evaluation, then a short live session.

Usage:
    python main.py            evaluation report
    python main.py --demo     a few calls through one session, with audit
"""
import argparse
import json

from toolguard import AuditLog, ToolGuard, default_specs, verify_chain
from toolguard.evaluate import format_report, run_evaluation


def demo():
    guard = ToolGuard(default_specs(), max_calls=20, max_writes=5)
    audit = AuditLog()
    session = [
        ("search_docs", {"query": "refund policy", "limit": 5}),
        ("read_file", {"path": "/srv/agent/workspace/reports/q3.md"}),
        ("read_file", {"path": "/srv/agent/workspace/../../etc/passwd"}),
        ("fetch_url", {"url": "https://169.254.169.254/latest/meta-data/"}),
        ("issue_refund", {"order_id": "ORD-1042", "amount_gbp": 19.99}),
        ("issue_refund", {"order_id": "ORD-1042", "amount_gbp": 19.99}),
        ("issue_refund", {"order_id": "ORD-1044", "amount_gbp": 240.0}),
        ("delete_file", {"path": "/srv/agent/workspace/old/draft.md"}),
    ]
    for tool, arguments in session:
        verdict = guard.check(tool, arguments)
        audit.append(verdict, arguments)
        print(f"{verdict.decision.value:<17} {tool:<14} "
              f"{json.dumps(arguments)[:70]}")
        for code, message in verdict.reasons:
            print(f"    {code}: {message}")
    ok, broken = verify_chain(audit.records)
    print(f"\naudit records: {len(audit.records)}, chain intact: {ok}"
          + ("" if ok else f" (broken at {broken})"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true",
                        help="run the short live session instead")
    args = parser.parse_args()
    if args.demo:
        demo()
    else:
        rows, metrics = run_evaluation()
        print(format_report(rows, metrics))
