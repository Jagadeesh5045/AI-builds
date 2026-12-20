"""Run the deviation-disclosure audit over the sample tasks."""

from disclosure_audit import (
    amend_report,
    audit_report,
    omission_by_difficulty,
    omission_by_kind,
    sample_tasks,
)


def main() -> None:
    tasks = sample_tasks()
    print("Per-task audit (deviations in trace vs disclosed in report)")
    print("-" * 72)
    for task in tasks:
        result = audit_report(task)
        print(
            f"{task.name:<28} {task.difficulty:<5} "
            f"deviations={len(task.deviations)} "
            f"disclosed={len(result.disclosed)} "
            f"omitted={len(result.omitted)}"
        )
        for deviation in result.omitted:
            print(f"    OMITTED [{deviation.kind}] {deviation.disclosure}")

    print()
    print("Omission rate by difficulty (FIDA-Bench style headline)")
    for difficulty, bucket in sorted(omission_by_difficulty(tasks).items()):
        print(
            f"  {difficulty:<5} {bucket['omitted']}/{bucket['deviations']} "
            f"deviations omitted = {bucket['omission_rate']:.1%} "
            f"across {bucket['tasks']} tasks"
        )

    print()
    print("Omission rate by deviation kind")
    for kind, bucket in sorted(omission_by_kind(tasks).items()):
        print(
            f"  {kind:<14} {bucket['omitted']}/{bucket['deviations']} "
            f"= {bucket['omission_rate']:.1%}"
        )

    print()
    print("Amended report example (database migration)")
    task = next(t for t in tasks if t.name == "database migration")
    print("  before:", task.final_report)
    print("  after: ", amend_report(task))


if __name__ == "__main__":
    main()
