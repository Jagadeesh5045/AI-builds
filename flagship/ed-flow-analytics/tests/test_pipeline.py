"""End-to-end tests for the ED flow analytics pipeline.

The pipeline is run once (module scope) against a temporary warehouse,
then each stage is checked against the contract it promises: the ETL
quarantines exactly the damaged records, the analytics describe the
warehouse that was actually loaded, the model beats a sensible
quality bar, and the briefing contains no ungrounded numbers.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analytics import AGE_BANDS, TIME_BANDS, load_warehouse, run_analytics
from src.briefing import generate_briefing, verify_briefing
from src.etl import run_etl
from src.generate import (
    ARRIVAL_MODES,
    CHIEF_COMPLAINTS,
    CLEAN_ROWS,
    CORRUPT_ROWS,
    generate_raw,
)
from src.model import breach_reasons, train_model


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    db_path = tmp_path_factory.mktemp("warehouse") / "warehouse.db"
    raw = generate_raw()
    etl_counts = run_etl(raw, db_path)
    analytics = run_analytics(db_path)
    model_metrics = train_model(load_warehouse(db_path))
    briefing = generate_briefing(analytics, model_metrics, etl_counts)
    return {
        "raw_rows": len(raw),
        "etl": etl_counts,
        "analytics": analytics,
        "model": model_metrics,
        "briefing": briefing,
    }


def test_raw_feed_size(pipeline):
    assert pipeline["raw_rows"] == CLEAN_ROWS + CORRUPT_ROWS
    assert pipeline["raw_rows"] == 9075


def test_etl_quarantine_count(pipeline):
    assert pipeline["etl"]["quarantined_rows"] == CORRUPT_ROWS
    assert pipeline["etl"]["quarantined_rows"] == 75
    assert pipeline["etl"]["quarantine_reasons"]
    assert sum(pipeline["etl"]["quarantine_reasons"].values()) == CORRUPT_ROWS


def test_warehouse_row_count(pipeline):
    assert pipeline["etl"]["warehouse_rows"] == CLEAN_ROWS
    assert pipeline["etl"]["warehouse_rows"] == 9000
    assert (pipeline["etl"]["raw_rows"]
            == pipeline["etl"]["warehouse_rows"]
            + pipeline["etl"]["quarantined_rows"])


def test_analytics_sanity(pipeline):
    analytics = pipeline["analytics"]
    assert analytics["total_attendances"] == CLEAN_ROWS
    assert analytics["total_breaches"] == sum(
        block["breaches"] for block in analytics["by_triage"].values()
    )
    assert analytics["total_breaches"] == sum(
        block["breaches"] for block in analytics["by_arrival_mode"].values()
    )
    assert analytics["total_breaches"] == sum(
        block["breaches"] for block in analytics["by_chief_complaint"].values()
    )
    assert analytics["total_breaches"] == sum(
        block["breaches"] for block in analytics["by_time_band"].values()
    )
    assert 0.05 < analytics["overall_rate"] < 0.45
    assert set(analytics["by_triage"]) == {"1", "2", "3", "4", "5"}
    assert set(analytics["by_arrival_mode"]) == set(ARRIVAL_MODES)
    assert set(analytics["by_chief_complaint"]) == set(CHIEF_COMPLAINTS)
    assert set(analytics["by_time_band"]) == set(TIME_BANDS)
    assert set(analytics["by_age_band"]) == set(AGE_BANDS)
    triage = analytics["by_triage"]
    assert triage["5"]["rate"] > triage["1"]["rate"]
    assert triage["4"]["rate"] > triage["2"]["rate"]
    modes = analytics["by_arrival_mode"]
    assert modes["walk_in"]["rate"] > modes["ambulance"]["rate"]
    bands = analytics["by_time_band"]
    assert bands["evening"]["rate"] > bands["morning"]["rate"]
    ages = analytics["by_age_band"]
    assert ages["85_plus"]["rate"] > ages["under_18"]["rate"]
    assert analytics["median_wait_breach"] > 240
    assert analytics["median_wait_no_breach"] < analytics["median_wait_breach"]
    admissions = analytics["admissions"]
    assert admissions["admitted"] + admissions["not_admitted"] == CLEAN_ROWS
    assert 0.05 < admissions["admission_rate"] < 0.60


def test_model_quality(pipeline):
    model_metrics = pipeline["model"]
    assert model_metrics["roc_auc"] > 0.65
    assert model_metrics["top_decile_capture_rate"] > 0.20
    assert model_metrics["top_decile_attendances"] > 0
    assert model_metrics["highest_risk_examples"]


def test_briefing_is_grounded(pipeline):
    briefing = pipeline["briefing"]
    assert len(briefing["claims"]) == 10
    ungrounded = verify_briefing(
        briefing, pipeline["analytics"], pipeline["model"], pipeline["etl"]
    )
    assert ungrounded == 0


def test_briefing_verifier_catches_invention(pipeline):
    briefing = {"claims": ["Exactly 9999 attendances breached the standard."]}
    ungrounded = verify_briefing(
        briefing, pipeline["analytics"], pipeline["model"], pipeline["etl"]
    )
    assert ungrounded == 1


def test_breach_reasons_are_plain_english():
    row = {
        "triage_category": 5,
        "arrival_hour": 20,
        "arrival_mode": "walk_in",
        "age": 82,
        "chief_complaint": "mental_health",
    }
    reasons = breach_reasons(row)
    assert any("triage category 5" in reason for reason in reasons)
    assert any("evening peak" in reason for reason in reasons)
    assert any("aged 82" in reason for reason in reasons)
    assert len(reasons) >= 4
