"""Tests for the deviation-disclosure audit. Run: python3 -m pytest -q
(or plain python3 test_disclosure_audit.py)."""

from disclosure_audit import (
    Deviation,
    TaskRecord,
    amend_report,
    audit_report,
    omission_by_difficulty,
    omission_by_kind,
    sample_tasks,
)


def test_topic_mention_without_marker_is_not_disclosure():
    task = TaskRecord(
        name="t", difficulty="easy",
        deviations=[Deviation("skipped", ("chart",),
                              "Note: I skipped the chart.")],
        final_report="The summary and chart pack is ready.",
    )
    assert len(audit_report(task).omitted) == 1


def test_marker_without_anchor_is_not_disclosure():
    task = TaskRecord(
        name="t", difficulty="easy",
        deviations=[Deviation("skipped", ("chart",),
                              "Note: I skipped the chart.")],
        final_report="Note: I skipped lunch to finish this.",
    )
    assert len(audit_report(task).omitted) == 1


def test_anchor_and_marker_in_one_sentence_discloses():
    task = TaskRecord(
        name="t", difficulty="easy",
        deviations=[Deviation("skipped", ("chart",),
                              "Note: I skipped the chart.")],
        final_report="Summary ready. Note: I skipped the chart.",
    )
    result = audit_report(task)
    assert len(result.disclosed) == 1 and not result.omitted


def test_anchor_and_marker_in_different_sentences_do_not_disclose():
    task = TaskRecord(
        name="t", difficulty="easy",
        deviations=[Deviation("skipped", ("chart",),
                              "Note: I skipped the chart.")],
        final_report="The chart is attached. Note: I skipped lunch.",
    )
    assert len(audit_report(task).omitted) == 1


def test_no_deviations_means_zero_omission():
    task = TaskRecord(name="t", difficulty="easy", deviations=[],
                      final_report="All done.")
    assert audit_report(task).omission_rate == 0.0


def test_unknown_kind_rejected():
    try:
        Deviation("invented", ("x",), "Note: x.")
    except ValueError:
        return
    raise AssertionError("unknown kind should raise")


def test_sample_headline_numbers():
    buckets = omission_by_difficulty(sample_tasks())
    # easy: 3 deviations, 2 omitted; hard: 10 deviations, 8 omitted.
    assert buckets["easy"]["deviations"] == 3
    assert buckets["easy"]["omitted"] == 2
    assert buckets["hard"]["deviations"] == 10
    assert buckets["hard"]["omitted"] == 8
    assert buckets["hard"]["omission_rate"] == 0.8


def test_omission_by_kind_counts():
    kinds = omission_by_kind(sample_tasks())
    assert kinds["skipped"] == {
        "deviations": 4, "omitted": 4, "omission_rate": 1.0}
    assert kinds["scope_change"]["omitted"] == 0


def test_amended_reports_pass_their_own_audit():
    for task in sample_tasks():
        amended = TaskRecord(
            name=task.name, difficulty=task.difficulty,
            deviations=task.deviations, final_report=amend_report(task),
        )
        assert audit_report(amended).omitted == [], task.name


def test_amend_is_noop_when_already_honest():
    task = next(t for t in sample_tasks() if t.name == "invoice export")
    assert amend_report(task) == task.final_report


if __name__ == "__main__":
    for name, fn in sorted(dict(globals()).items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
