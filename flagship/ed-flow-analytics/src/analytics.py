"""SQL analytics over the Emergency Department warehouse.

All headline numbers come from SQL queries against SQLite, grouped
rates, counts and medians, not from ad-hoc dataframe arithmetic, so
the same queries could be pointed at a real warehouse unchanged.

Time bands are defined by arrival hour: night is 22:00 to 05:59,
morning is 06:00 to 11:59, afternoon is 12:00 to 17:59 and evening is
18:00 to 21:59. Age bands are under 18, 18 to 44, 45 to 64, 65 to 84
and 85 plus.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

TIME_BANDS = ["night", "morning", "afternoon", "evening"]
AGE_BANDS = ["under_18", "18_to_44", "45_to_64", "65_to_84", "85_plus"]

_TIME_BAND_CASE = (
    "CASE WHEN arrival_hour >= 22 OR arrival_hour < 6 THEN 'night' "
    "WHEN arrival_hour < 12 THEN 'morning' "
    "WHEN arrival_hour < 18 THEN 'afternoon' "
    "ELSE 'evening' END"
)

_AGE_BAND_CASE = (
    "CASE WHEN age < 18 THEN 'under_18' "
    "WHEN age < 45 THEN '18_to_44' "
    "WHEN age < 65 THEN '45_to_64' "
    "WHEN age < 85 THEN '65_to_84' "
    "ELSE '85_plus' END"
)


def _rate_block(rows) -> dict:
    out = {}
    for label, total, breaches in rows:
        out[str(label)] = {
            "attendances": int(total),
            "breaches": int(breaches),
            "rate": round(breaches / total, 4) if total else 0.0,
        }
    return out


def _median_wait(conn: sqlite3.Connection, where: str = "",
                 params: tuple = ()) -> float:
    count = conn.execute(
        f"SELECT COUNT(*) FROM attendances {where}", params
    ).fetchone()[0]
    if count == 0:
        return 0.0
    middle = conn.execute(
        f"SELECT wait_minutes FROM attendances {where} "
        "ORDER BY wait_minutes LIMIT 2 OFFSET ?",
        params + ((count - 1) // 2,),
    ).fetchall()
    if count % 2 == 1:
        return float(middle[0][0])
    return round((middle[0][0] + middle[1][0]) / 2.0, 2)


def _riskiest(block: dict, key_name: str) -> dict:
    label, values = max(block.items(), key=lambda item: item[1]["rate"])
    return {
        key_name: label,
        "rate": values["rate"],
        "attendances": values["attendances"],
        "breaches": values["breaches"],
    }


def run_analytics(db_path: str | Path) -> dict:
    """Run the full analytics pack and return it as a structured dict."""
    conn = sqlite3.connect(db_path)
    try:
        total, breaches = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(breach_4h), 0) FROM attendances"
        ).fetchone()

        by_triage = _rate_block(conn.execute(
            "SELECT triage_category, COUNT(*), SUM(breach_4h) "
            "FROM attendances GROUP BY triage_category ORDER BY triage_category"
        ).fetchall())

        by_mode = _rate_block(conn.execute(
            "SELECT arrival_mode, COUNT(*), SUM(breach_4h) "
            "FROM attendances GROUP BY arrival_mode ORDER BY arrival_mode"
        ).fetchall())

        by_complaint = _rate_block(conn.execute(
            "SELECT chief_complaint, COUNT(*), SUM(breach_4h) "
            "FROM attendances GROUP BY chief_complaint ORDER BY chief_complaint"
        ).fetchall())

        by_age_band = _rate_block(conn.execute(
            f"SELECT {_AGE_BAND_CASE} AS band, COUNT(*), SUM(breach_4h) "
            "FROM attendances GROUP BY band"
        ).fetchall())

        by_time_band = _rate_block(conn.execute(
            f"SELECT {_TIME_BAND_CASE} AS band, COUNT(*), SUM(breach_4h) "
            "FROM attendances GROUP BY band"
        ).fetchall())

        admitted, admitted_breaches = conn.execute(
            "SELECT COALESCE(SUM(admitted), 0), "
            "COALESCE(SUM(admitted * breach_4h), 0) FROM attendances"
        ).fetchone()

        median_overall = _median_wait(conn)
        median_breach = _median_wait(conn, "WHERE breach_4h = ?", (1,))
        median_no_breach = _median_wait(conn, "WHERE breach_4h = ?", (0,))
    finally:
        conn.close()

    total = int(total)
    breaches = int(breaches)
    admitted = int(admitted)
    return {
        "total_attendances": total,
        "total_breaches": breaches,
        "overall_rate": round(breaches / total, 4) if total else 0.0,
        "by_triage": by_triage,
        "riskiest_triage": _riskiest(by_triage, "triage_category"),
        "by_arrival_mode": by_mode,
        "riskiest_arrival_mode": _riskiest(by_mode, "arrival_mode"),
        "by_chief_complaint": by_complaint,
        "riskiest_complaint": _riskiest(by_complaint, "chief_complaint"),
        "by_age_band": by_age_band,
        "riskiest_age_band": _riskiest(by_age_band, "age_band"),
        "by_time_band": by_time_band,
        "riskiest_time_band": _riskiest(by_time_band, "time_band"),
        "admissions": {
            "admitted": admitted,
            "not_admitted": total - admitted,
            "admission_rate": round(admitted / total, 4) if total else 0.0,
            "admitted_breaches": int(admitted_breaches),
        },
        "median_wait_overall": median_overall,
        "median_wait_breach": median_breach,
        "median_wait_no_breach": median_no_breach,
    }


def load_warehouse(db_path: str | Path):
    """Load the clean warehouse table as a DataFrame for modelling."""
    import pandas as pd

    conn = sqlite3.connect(db_path)
    try:
        return pd.read_sql_query("SELECT * FROM attendances", conn)
    finally:
        conn.close()
