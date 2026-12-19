"""Demo: mine failure patterns from agent traces, generate checks,
then rerun the checks on post-fix traces (the AutoFA loop)."""

from collections import Counter

from trace_mining import (apply_fixes, evaluate_checks, generate_traces,
                          make_checks, mine_patterns)


def main():
    traces = generate_traces(n=400, seed=17)
    failures = [t for t in traces if not t.success]
    print(f"traces: {len(traces)}  failures: {len(failures)} "
          f"({len(failures) / len(traces):.1%} base failure rate)")
    print("planted ground truth (miner never sees this):",
          dict(Counter(t.failure_mode for t in failures)))

    patterns = mine_patterns(traces)
    print(f"\nmined {len(patterns)} recurring failure patterns:")
    for p in patterns:
        print(f"  [{p}]  support={p.support} fail={p.fail_support} "
              f"confidence={p.confidence:.2f} lift={p.lift:.2f}x "
              f"covers {p.fail_coverage:.1%} of all failures")

    checks = make_checks(patterns)
    print("\ngenerated rerunnable checks:")
    for check in checks:
        print(f"  {check.describe()}")

    before = evaluate_checks(checks, traces)
    print(f"\nchecks on original traces: precision={before['precision']:.3f} "
          f"recall={before['recall']:.3f} "
          f"(tp={before['tp']} fp={before['fp']} fn={before['fn']} "
          f"tn={before['tn']})")
    print("  false negatives are the signature-less noise failures, "
          "which no pattern check can catch")

    fixed = apply_fixes(traces)
    after = evaluate_checks(checks, fixed)
    still_firing = [c["name"] for c in after["per_check"] if c["fired"]]
    fixed_failures = sum(1 for t in fixed if not t.success)
    print(f"\nafter shipping the three fixes: failures "
          f"{len(failures)} -> {fixed_failures}, checks still firing: "
          f"{still_firing or 'none'}")
    print("a check that fires again on tomorrow's traces means that "
          "failure mode has regressed")


if __name__ == "__main__":
    main()
