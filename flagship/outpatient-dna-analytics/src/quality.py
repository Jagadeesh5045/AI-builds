"""Data quality gate: split the raw feed into clean and quarantined rows.

Every rejected row carries exactly one defect reason, the first check it
fails, so quarantine counts by reason add up to the quarantined total.
"""

from __future__ import annotations

import pandas as pd

from .generate import SPECIALTIES


def _defect_reason(row: pd.Series, seen_ids: set) -> str | None:
    if not str(row["patient_id"]).strip():
        return "missing_patient_id"
    parsed = pd.to_datetime(row["appointment_date"], errors="coerce")
    if pd.isna(parsed):
        return "invalid_appointment_date"
    if row["specialty"] not in SPECIALTIES:
        return "unknown_specialty"
    if int(row["lead_time_days"]) < 0:
        return "negative_lead_time"
    if row["appointment_id"] in seen_ids:
        return "duplicate_appointment_id"
    return None


def validate(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean, quarantine). Quarantine gains a defect_reason column."""
    seen_ids: set = set()
    clean_mask = []
    reasons = []
    for _, row in raw.iterrows():
        reason = _defect_reason(row, seen_ids)
        if reason is None:
            seen_ids.add(row["appointment_id"])
            clean_mask.append(True)
            reasons.append("")
        else:
            clean_mask.append(False)
            reasons.append(reason)

    clean = raw[clean_mask].reset_index(drop=True)
    quarantine = raw[[not keep for keep in clean_mask]].copy().reset_index(drop=True)
    quarantine["defect_reason"] = [r for r, keep in zip(reasons, clean_mask) if not keep]
    return clean, quarantine


def quarantine_counts(quarantine: pd.DataFrame) -> dict:
    """Counts by defect reason, sorted by reason name for stable output."""
    counts = quarantine["defect_reason"].value_counts().sort_index()
    return {str(k): int(v) for k, v in counts.items()}
