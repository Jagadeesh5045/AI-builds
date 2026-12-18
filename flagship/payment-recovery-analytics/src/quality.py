"""Data quality checks. Rows that fail any check are quarantined."""
import pandas as pd

from .generate import REASONS


def run_quality_checks(raw):
    df = raw.copy()
    reasons = []

    def flag(mask, label):
        for i in df.index[mask]:
            reasons.append((i, label))

    flag(df["customer_id"].isna() | (df["customer_id"].astype(str).str.strip() == ""), "missing_customer_id")
    flag(pd.to_numeric(df["amount_gbp"], errors="coerce").isna() | (df["amount_gbp"] <= 0), "non_positive_amount")
    flag(~df["failure_reason"].isin(REASONS), "unknown_failure_reason")
    parsed_dates = pd.to_datetime(df["attempt_date"], errors="coerce", format="%Y-%m-%d")
    flag(parsed_dates.isna(), "invalid_attempt_date")
    flag(df.duplicated(subset=["payment_id"], keep=False), "duplicate_payment_id")
    flag(~df["recovered"].isin([0, 1]), "invalid_recovered_flag")
    flag((df["retry_number"] < 1) | (df["retry_number"] > 6), "retry_number_out_of_range")

    bad_idx = sorted({i for i, _ in reasons})
    reason_map = {}
    for i, label in reasons:
        reason_map.setdefault(i, []).append(label)
    quarantine = df.loc[bad_idx].copy()
    if len(quarantine):
        quarantine["quarantine_reasons"] = [";".join(reason_map[i]) for i in quarantine.index]
    clean = df.drop(index=bad_idx).reset_index(drop=True)
    quarantine = quarantine.reset_index(drop=True)
    return clean, quarantine
