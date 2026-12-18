"""End to end demo: generate, check quality, warehouse, analyse, model, brief."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.generate import generate_raw
from src.quality import run_quality_checks
from src.warehouse import load_warehouse
from src.analytics import run_analytics
from src.model import train_model, explain_payment
from src.briefing import build_briefing, verify_briefing

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
DB = os.path.join(DATA, "payments_warehouse.db")


def main():
    os.makedirs(DATA, exist_ok=True)
    raw = generate_raw()
    print(f"Raw rows generated: {len(raw)}")
    clean, quarantine = run_quality_checks(raw)
    print(f"Quarantined rows: {len(quarantine)}")
    print(f"Clean warehouse rows: {len(clean)}")
    if len(quarantine):
        counts = quarantine["quarantine_reasons"].str.split(";").explode().value_counts()
        print("Quarantine reasons:")
        for label, count in counts.items():
            print(f"  {label}: {count}")

    counts = load_warehouse(DB, clean, quarantine)
    print(f"Warehouse payments_clean: {counts['payments_clean']}")
    print(f"Warehouse payments_quarantine: {counts['payments_quarantine']}")

    results = run_analytics(DB)
    overall = results["overall"].iloc[0]
    print("\nOverall analytics:")
    print(f"  Attempts: {int(overall['attempts'])}")
    print(f"  Recovered: {int(overall['recovered'])}")
    print(f"  Recovery rate (%): {overall['recovery_rate_pct']:.2f}")
    print(f"  Recovered revenue (GBP): {overall['recovered_revenue_gbp']:.2f}")
    print(f"  Attempted revenue (GBP): {overall['attempted_revenue_gbp']:.2f}")

    for key, title in [("by_reason", "By failure reason"), ("by_retry", "By retry number"),
                       ("by_method", "By payment method"), ("by_band", "By amount band"),
                       ("by_country", "By issuer country")]:
        print(f"\n{title}:")
        print(results[key].to_string(index=False))

    print("\nModel:")
    model_result = train_model(clean)
    print(f"  Test rows: {model_result['test_size']}")
    print(f"  ROC-AUC: {model_result['roc_auc']:.3f}")
    print(f"  Top decile capture (% of all recoveries): {model_result['top_decile_capture'] * 100:.2f}")
    print(f"  Top decile recovery rate (%): {model_result['top_decile_rate'] * 100:.2f}")
    if len(model_result["importances"]):
        print("  Top features by permutation importance:")
        for name, value in model_result["importances"].head(5).items():
            print(f"    {name}: {value:.4f}")

    reason_rates = dict(zip(results["by_reason"]["failure_reason"],
                            results["by_reason"]["recovery_rate_pct"]))
    print("\nSample plain English recovery reasons:")
    for _, row in clean.head(3).iterrows():
        print(f"  {row['payment_id']}: {explain_payment(row, reason_rates)}")

    by_retry = results["by_retry"].set_index("retry_number")["recovery_rate_pct"]
    by_method = results["by_method"]
    metrics = {
        "clean_rows": float(counts["payments_clean"]),
        "quarantined_rows": float(counts["payments_quarantine"]),
        "recovery_rate_pct": float(overall["recovery_rate_pct"]),
        "recovered_revenue_gbp": float(overall["recovered_revenue_gbp"]),
        "reason_rates": {k: float(v) for k, v in reason_rates.items()},
        "retry_1_rate": float(by_retry.loc[1]),
        "retry_4_rate": float(by_retry.loc[4]),
        "roc_auc": round(float(model_result["roc_auc"]), 3),
        "top_decile_capture_pct": round(float(model_result["top_decile_capture"] * 100), 2),
        "best_method": str(by_method.iloc[0]["payment_method"]),
        "best_method_rate": float(by_method.iloc[0]["recovery_rate_pct"]),
    }
    claims = build_briefing(metrics)
    checked, ungrounded = verify_briefing(claims, metrics)
    print("\nGrounded briefing:")
    for claim in claims:
        print(f"  - {claim['text']}")
    print(f"Briefing claims checked: {checked}")
    print(f"Ungrounded claims: {ungrounded}")
    return metrics


if __name__ == "__main__":
    main()
