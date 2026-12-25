"""End-to-end demo: generate, quality gate, warehouse, SQL, model, briefing.

Run with:  python run_demo.py
Writes data/appointments_warehouse.db, data/sample_appointments.csv and
data/summary.json, and prints every headline number.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.analytics import all_analytics
from src.briefing import allowed_numbers, build_briefing, verify_briefing
from src.generate import generate_raw
from src.model import risk_reasons, train_model
from src.quality import quarantine_counts, validate
from src.warehouse import build_warehouse, connect

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def _print_breakdown(title: str, rows: list[dict]) -> None:
    print(title)
    for row in rows:
        print(
            f"  {row['segment']}: {row['appointments']:,} appointments, "
            f"{row['dna_count']:,} DNAs, {row['dna_rate_pct']}%"
        )


def main() -> dict:
    DATA.mkdir(exist_ok=True)

    raw = generate_raw()
    clean, quarantine = validate(raw)
    by_defect = quarantine_counts(quarantine)
    print(f"Raw synthetic appointments generated: {len(raw):,}")
    print(f"Quarantined broken rows: {len(quarantine)}")
    for defect, count in by_defect.items():
        print(f"  {defect}: {count}")
    print(f"Clean rows passed to warehouse: {len(clean):,}")

    db_path = DATA / "appointments_warehouse.db"
    warehouse_counts = build_warehouse(clean, quarantine, db_path)
    print(
        f"Warehouse rows: appointments={warehouse_counts['appointments']:,}, "
        f"quarantine={warehouse_counts['quarantine']}"
    )

    with connect(db_path) as conn:
        analytics = all_analytics(conn)

    overall = analytics["overall"]
    print(
        f"Overall DNA: {overall['dna_count']:,} of {overall['appointments']:,} "
        f"({overall['dna_rate_pct']}%)"
    )
    _print_breakdown("DNA rate by specialty (highest first):", analytics["by_specialty"])
    _print_breakdown("DNA rate by reminder type:", analytics["by_reminder"])
    _print_breakdown("DNA rate by lead-time band:", analytics["by_lead_time_band"])
    _print_breakdown("DNA rate by previous DNAs:", analytics["by_previous_dnas"])
    _print_breakdown("DNA rate by deprivation quintile (1 most deprived):", analytics["by_deprivation"])
    _print_breakdown("DNA rate by clinic session:", analytics["by_session"])
    wasted = analytics["wasted_capacity"]
    print(
        f"Wasted capacity at {wasted['slot_minutes_assumption']} minutes per slot: "
        f"{wasted['wasted_slots']:,} slots, {wasted['wasted_hours']:,} hours"
    )

    model_metrics = train_model(clean)
    print(
        f"Model: HistGradientBoostingClassifier, train {model_metrics['train_size']:,}, "
        f"test {model_metrics['test_size']:,}"
    )
    print(f"Model ROC-AUC: {model_metrics['roc_auc']}")
    print(
        f"Top decile: {model_metrics['top_decile_size']} appointments, "
        f"{model_metrics['top_decile_dna_count']} DNAs, "
        f"capture {model_metrics['top_decile_capture_pct']}% of test DNAs, "
        f"DNA rate {model_metrics['top_decile_dna_rate_pct']}%"
    )
    print("Top features by permutation importance:")
    for feature in model_metrics["top_features"]:
        print(f"  {feature['feature']}: {feature['importance']}")

    # Plain-English reasons for the highest-risk appointment in the test set.
    scores = model_metrics["_test_scores"]
    test_index = model_metrics["_test_index"]
    riskiest = clean.loc[test_index[int(scores.argmax())]]
    print(
        f"Highest-risk test appointment: {riskiest['appointment_id']}, "
        f"{riskiest['specialty']}, predicted DNA probability {scores.max():.3f}"
    )
    for reason in risk_reasons(riskiest, analytics):
        print(f"  Reason: {reason}")

    counts = {"warehouse": warehouse_counts["appointments"], "quarantined": len(quarantine)}
    briefing_text, claims = build_briefing(analytics, model_metrics, counts)
    verification = verify_briefing(
        briefing_text, allowed_numbers(analytics, model_metrics, counts)
    )
    print()
    print(briefing_text)
    print(
        f"Briefing claims: {len(claims)}, numbers checked: "
        f"{verification['numbers_checked']}, ungrounded: {verification['ungrounded_count']}"
    )

    clean.head(50).to_csv(DATA / "sample_appointments.csv", index=False)
    summary = {
        "raw_rows": int(len(raw)),
        "quarantined_rows": int(len(quarantine)),
        "quarantine_by_defect": by_defect,
        "warehouse_rows": warehouse_counts["appointments"],
        "analytics": analytics,
        "model": {
            key: value
            for key, value in model_metrics.items()
            if key not in ("model", "feature_columns") and not key.startswith("_")
        },
        "briefing_claims": len(claims),
        "briefing_verification": verification,
    }
    (DATA / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Wrote data/appointments_warehouse.db, data/sample_appointments.csv, data/summary.json")
    return summary


if __name__ == "__main__":
    main()
