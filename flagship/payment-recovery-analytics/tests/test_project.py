import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.generate import generate_raw, generate_clean
from src.quality import run_quality_checks
from src.warehouse import load_warehouse
from src.analytics import run_analytics
from src.model import train_model, explain_payment
from src.briefing import build_briefing, verify_briefing


def test_generator_row_counts():
    raw = generate_raw()
    assert len(raw) == 10075


def test_quality_quarantines_bad_rows():
    clean, quarantine = run_quality_checks(generate_raw())
    assert len(quarantine) == 75
    assert len(clean) == 10000


def test_clean_has_no_duplicates_or_negatives():
    clean, _ = run_quality_checks(generate_raw())
    assert clean["payment_id"].is_unique
    assert (clean["amount_gbp"] > 0).all()
    assert clean["customer_id"].astype(str).str.strip().ne("").all()


def test_warehouse_counts(tmp_path):
    clean, quarantine = run_quality_checks(generate_raw())
    db = str(tmp_path / "w.db")
    counts = load_warehouse(db, clean, quarantine)
    assert counts == {"payments_clean": 10000, "payments_quarantine": 75}


def test_analytics_overall_matches_clean():
    clean, quarantine = run_quality_checks(generate_raw())
    import tempfile
    db = os.path.join(tempfile.mkdtemp(), "w.db")
    load_warehouse(db, clean, quarantine)
    results = run_analytics(db)
    overall = results["overall"].iloc[0]
    assert int(overall["attempts"]) == 10000
    assert int(overall["recovered"]) == int(clean["recovered"].sum())
    assert set(results["by_reason"]["failure_reason"]) == set(clean["failure_reason"].unique())


def _small_metrics():
    clean, quarantine = run_quality_checks(generate_raw())
    import tempfile
    db = os.path.join(tempfile.mkdtemp(), "w.db")
    load_warehouse(db, clean, quarantine)
    results = run_analytics(db)
    overall = results["overall"].iloc[0]
    result = train_model(clean)
    by_retry = results["by_retry"].set_index("retry_number")["recovery_rate_pct"]
    by_method = results["by_method"]
    metrics = {
        "clean_rows": 10000.0, "quarantined_rows": 75.0,
        "recovery_rate_pct": float(overall["recovery_rate_pct"]),
        "recovered_revenue_gbp": float(overall["recovered_revenue_gbp"]),
        "reason_rates": {k: float(v) for k, v in zip(results["by_reason"]["failure_reason"], results["by_reason"]["recovery_rate_pct"])},
        "retry_1_rate": float(by_retry.loc[1]), "retry_4_rate": float(by_retry.loc[4]),
        "roc_auc": round(float(result["roc_auc"]), 3),
        "top_decile_capture_pct": round(float(result["top_decile_capture"] * 100), 2),
        "best_method": str(by_method.iloc[0]["payment_method"]),
        "best_method_rate": float(by_method.iloc[0]["recovery_rate_pct"]),
    }
    return clean, result, metrics


def test_model_beats_chance():
    _, result, _ = _small_metrics()
    assert result["roc_auc"] > 0.55
    assert 0.0 < result["top_decile_capture"] <= 1.0


def test_briefing_is_fully_grounded():
    _, _, metrics = _small_metrics()
    claims = build_briefing(metrics)
    checked, ungrounded = verify_briefing(claims, metrics)
    assert checked == len(claims)
    assert ungrounded == 0


def test_explain_payment_mentions_reason():
    clean = generate_clean(n=50)
    row = clean.iloc[0]
    text = explain_payment(row, {row["failure_reason"]: 42.5})
    assert row["failure_reason"] in text
    assert "42.5%" in text
