"""Tests for the outpatient DNA analytics pipeline (synthetic data only)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analytics import all_analytics
from src.briefing import allowed_numbers, build_briefing, verify_briefing
from src.generate import DEFECT_TYPES, generate_raw
from src.model import risk_reasons, train_model
from src.quality import quarantine_counts, validate
from src.warehouse import build_warehouse, connect


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    raw = generate_raw()
    clean, quarantine = validate(raw)
    db_path = tmp_path_factory.mktemp("warehouse") / "appointments.db"
    counts = build_warehouse(clean, quarantine, db_path)
    with connect(db_path) as conn:
        analytics = all_analytics(conn)
    return {
        "raw": raw,
        "clean": clean,
        "quarantine": quarantine,
        "counts": counts,
        "analytics": analytics,
    }


def test_raw_feed_size_and_defect_counts(pipeline):
    assert len(pipeline["raw"]) == 10_575
    by_defect = quarantine_counts(pipeline["quarantine"])
    assert set(by_defect) == set(DEFECT_TYPES)
    assert all(count == 15 for count in by_defect.values())
    assert len(pipeline["quarantine"]) == 75


def test_clean_warehouse_size(pipeline):
    assert len(pipeline["clean"]) == 10_500
    assert pipeline["counts"] == {"appointments": 10_500, "quarantine": 75}
    assert pipeline["clean"]["appointment_id"].is_unique


def test_generation_is_reproducible():
    first = generate_raw()
    second = generate_raw()
    assert first.equals(second)


def test_overall_dna_rate_in_expected_range(pipeline):
    overall = pipeline["analytics"]["overall"]
    assert overall["appointments"] == 10_500
    assert 8.0 <= overall["dna_rate_pct"] <= 16.0
    assert overall["dna_count"] == int(pipeline["clean"]["dna"].sum())


def test_breakdowns_add_up_to_overall(pipeline):
    analytics = pipeline["analytics"]
    for key in (
        "by_specialty",
        "by_reminder",
        "by_lead_time_band",
        "by_previous_dnas",
        "by_deprivation",
        "by_session",
    ):
        rows = analytics[key]
        assert sum(row["appointments"] for row in rows) == 10_500
        assert sum(row["dna_count"] for row in rows) == analytics["overall"]["dna_count"]


def test_expected_gradients(pipeline):
    analytics = pipeline["analytics"]

    def rate(rows, segment):
        return next(r["dna_rate_pct"] for r in rows if str(r["segment"]) == str(segment))

    # Previous DNAs: strongest gradient.
    assert rate(analytics["by_previous_dnas"], "3 or more") > rate(
        analytics["by_previous_dnas"], "0"
    )
    # No reminder is worse than a phone reminder.
    assert rate(analytics["by_reminder"], "none") > rate(analytics["by_reminder"], "phone")
    # Longer waits miss more.
    assert rate(analytics["by_lead_time_band"], "61+ days") > rate(
        analytics["by_lead_time_band"], "0-7 days"
    )
    # Most deprived quintile misses more than the least deprived.
    assert rate(analytics["by_deprivation"], 1) > rate(analytics["by_deprivation"], 5)


def test_wasted_capacity_uses_stated_assumption(pipeline):
    wasted = pipeline["analytics"]["wasted_capacity"]
    dna_count = pipeline["analytics"]["overall"]["dna_count"]
    assert wasted["slot_minutes_assumption"] == 20
    assert wasted["wasted_slots"] == dna_count
    assert wasted["wasted_hours"] == round(dna_count * 20 / 60.0, 1)


def test_model_beats_chance_and_top_decile_concentrates_risk(pipeline):
    metrics = train_model(pipeline["clean"])
    assert metrics["test_size"] == 2_100
    assert metrics["roc_auc"] > 0.65
    assert metrics["top_decile_dna_rate_pct"] > pipeline["analytics"]["overall"]["dna_rate_pct"]
    assert 0 < metrics["top_decile_capture_pct"] <= 100
    assert len(metrics["top_features"]) == 5


def test_briefing_is_fully_grounded(pipeline):
    metrics = train_model(pipeline["clean"])
    counts = {"warehouse": 10_500, "quarantined": 75}
    text, claims = build_briefing(pipeline["analytics"], metrics, counts)
    assert 10 <= len(claims) <= 12
    result = verify_briefing(text, allowed_numbers(pipeline["analytics"], metrics, counts))
    assert result["ungrounded_count"] == 0
    assert result["numbers_checked"] > 0


def test_verifier_catches_invented_number(pipeline):
    metrics = train_model(pipeline["clean"])
    counts = {"warehouse": 10_500, "quarantined": 75}
    allowed = allowed_numbers(pipeline["analytics"], metrics, counts)
    result = verify_briefing("The DNA rate was 99.9% last year.", allowed)
    assert result["ungrounded_count"] == 1
    assert result["ungrounded_values"] == [99.9]


def test_risk_reasons_are_plain_english(pipeline):
    clean = pipeline["clean"]
    high_risk = clean.sort_values("previous_dnas", ascending=False).iloc[0]
    reasons = risk_reasons(high_risk, pipeline["analytics"])
    assert reasons
    assert any("previous DNA" in reason for reason in reasons)


def test_no_em_dashes_in_briefing(pipeline):
    metrics = train_model(pipeline["clean"])
    counts = {"warehouse": 10_500, "quarantined": 75}
    text, _ = build_briefing(pipeline["analytics"], metrics, counts)
    assert "\u2014" not in text
