"""Run the ED flow analytics pipeline end to end.

    python run_demo.py

Generates the synthetic Emergency Department attendance feed, ETLs it
into a SQLite warehouse with quarantine, runs the SQL analytics on
four-hour breaches, trains the breach risk model, and prints a
grounded briefing after verifying every number in it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.analytics import load_warehouse, run_analytics
from src.briefing import generate_briefing, verify_briefing
from src.etl import run_etl
from src.generate import generate_raw
from src.model import train_model

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "data" / "warehouse.db"
RAW_PATH = BASE / "data" / "attendances_raw.csv"
SAMPLE_PATH = BASE / "data" / "sample_attendances.csv"
SUMMARY_PATH = BASE / "data" / "summary.json"


def main() -> dict:
    print("=" * 68)
    print("ED FLOW ANALYTICS - end-to-end demo")
    print("=" * 68)

    raw = generate_raw()
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw.to_csv(RAW_PATH, index=False)
    print(f"\n[1/5] Generated raw attendance feed: {len(raw)} rows "
          f"(saved to data/attendances_raw.csv)")

    etl_counts = run_etl(raw, DB_PATH)
    print(f"[2/5] ETL complete: {etl_counts['quarantined_rows']} quarantined, "
          f"{etl_counts['warehouse_rows']} loaded into SQLite warehouse")

    warehouse = load_warehouse(DB_PATH)
    warehouse.head(10).to_csv(SAMPLE_PATH, index=False)

    analytics = run_analytics(DB_PATH)
    print(f"[3/5] SQL analytics: overall four-hour breach rate "
          f"{analytics['overall_rate'] * 100:.1f}% "
          f"({analytics['total_breaches']} of "
          f"{analytics['total_attendances']} attendances)")
    riskiest = analytics["riskiest_complaint"]
    print(f"      Riskiest complaint: {riskiest['chief_complaint']} "
          f"at {riskiest['rate'] * 100:.1f}%")
    print("      Breach rate by triage category:")
    for category in ("1", "2", "3", "4", "5"):
        block = analytics["by_triage"][category]
        print(f"        category {category:<10} {block['rate'] * 100:5.1f}%  "
              f"({block['breaches']}/{block['attendances']})")
    print("      Breach rate by time band:")
    for band in ("night", "morning", "afternoon", "evening"):
        block = analytics["by_time_band"][band]
        print(f"        {band:<15} {block['rate'] * 100:5.1f}%  "
              f"({block['breaches']}/{block['attendances']})")
    print("      Breach rate by chief complaint:")
    for complaint, block in sorted(
            analytics["by_chief_complaint"].items(),
            key=lambda item: item[1]["rate"], reverse=True):
        print(f"        {complaint:<15} {block['rate'] * 100:5.1f}%  "
              f"({block['breaches']}/{block['attendances']})")

    model_metrics = train_model(warehouse)
    print(f"[4/5] Model: test ROC-AUC {model_metrics['roc_auc']:.3f} | "
          f"top-decile capture "
          f"{model_metrics['top_decile_capture_rate'] * 100:.1f}% of breaches")
    print("      Highest-risk test attendances, with reasons:")
    for example in model_metrics["highest_risk_examples"][:3]:
        reasons = "; ".join(example["reasons"]) or "no single dominant factor"
        print(f"        {example['attendance_id']} "
              f"({example['chief_complaint']}): risk "
              f"{example['probability']:.3f} - {reasons}")

    briefing = generate_briefing(analytics, model_metrics, etl_counts)
    ungrounded = verify_briefing(briefing, analytics, model_metrics, etl_counts)
    print(f"[5/5] Grounded briefing: {len(briefing['claims'])} claims, "
          f"{ungrounded} ungrounded")
    print("\nBRIEFING")
    print("-" * 68)
    for claim in briefing["claims"]:
        print(f"  - {claim}")
    print("-" * 68)
    assert ungrounded == 0, "Briefing contains ungrounded numbers - do not share it."

    summary = {
        "etl": etl_counts,
        "analytics": analytics,
        "model": model_metrics,
        "briefing_claims": len(briefing["claims"]),
        "briefing_ungrounded": ungrounded,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFull summary written to data/summary.json")
    return summary


if __name__ == "__main__":
    main()
