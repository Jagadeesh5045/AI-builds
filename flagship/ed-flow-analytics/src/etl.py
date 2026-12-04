"""ETL: validate the raw attendance feed and load a SQLite warehouse.

Every record is checked field by field. A record that fails any check
is never silently dropped and never loaded: it goes to the
``quarantine`` table with a human-readable reason, so data-quality
problems stay visible and countable. Only records that pass every
check reach the ``attendances`` warehouse table that analytics and
modelling read from.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from .generate import ARRIVAL_MODES, CHIEF_COMPLAINTS, SEXES, TRIAGE_CATEGORIES

_WAREHOUSE_DDL = """
CREATE TABLE IF NOT EXISTS attendances (
    attendance_id TEXT PRIMARY KEY,
    arrival_date TEXT NOT NULL,
    arrival_hour INTEGER NOT NULL,
    age INTEGER NOT NULL,
    sex TEXT NOT NULL,
    arrival_mode TEXT NOT NULL,
    triage_category INTEGER NOT NULL,
    chief_complaint TEXT NOT NULL,
    wait_minutes INTEGER NOT NULL,
    admitted INTEGER NOT NULL,
    breach_4h INTEGER NOT NULL
)
"""

_QUARANTINE_DDL = """
CREATE TABLE IF NOT EXISTS quarantine (
    attendance_id TEXT,
    arrival_date TEXT,
    arrival_hour INTEGER,
    age INTEGER,
    sex TEXT,
    arrival_mode TEXT,
    triage_category INTEGER,
    chief_complaint TEXT,
    wait_minutes INTEGER,
    admitted INTEGER,
    breach_4h INTEGER,
    quarantine_reason TEXT NOT NULL
)
"""


def _is_missing(value) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or value == ""


def _as_int(value):
    if _is_missing(value) or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else None


def _valid_date(value) -> bool:
    if _is_missing(value) or not isinstance(value, str):
        return False
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return False
    return True


def validate_row(row: dict, seen_ids: set) -> str | None:
    """Return a quarantine reason for ``row``, or None if it is clean."""
    for field in ("attendance_id", "arrival_date", "sex", "arrival_mode",
                  "chief_complaint"):
        if _is_missing(row.get(field)):
            return f"missing value: {field}"
    for field in ("arrival_hour", "age", "triage_category", "wait_minutes",
                  "admitted", "breach_4h"):
        if _is_missing(row.get(field)):
            return f"missing value: {field}"

    if row["attendance_id"] in seen_ids:
        return "duplicate attendance_id"
    if not _valid_date(row["arrival_date"]):
        return f"invalid arrival_date: {row['arrival_date']}"
    hour = _as_int(row["arrival_hour"])
    if hour is None or not 0 <= hour <= 23:
        return f"arrival_hour out of range: {row['arrival_hour']}"
    age = _as_int(row["age"])
    if age is None or not 0 <= age <= 120:
        return f"age out of range: {row['age']}"
    if row["sex"] not in SEXES:
        return f"invalid sex: {row['sex']}"
    if row["arrival_mode"] not in ARRIVAL_MODES:
        return f"invalid arrival_mode: {row['arrival_mode']}"
    triage = _as_int(row["triage_category"])
    if triage is None or triage not in TRIAGE_CATEGORIES:
        return f"invalid triage_category: {row['triage_category']}"
    if row["chief_complaint"] not in CHIEF_COMPLAINTS:
        return f"invalid chief_complaint: {row['chief_complaint']}"
    wait = _as_int(row["wait_minutes"])
    if wait is None or not 0 <= wait <= 1440:
        return f"wait_minutes out of range: {row['wait_minutes']}"
    admitted = _as_int(row["admitted"])
    if admitted not in (0, 1):
        return f"invalid admitted flag: {row['admitted']}"
    breach = _as_int(row["breach_4h"])
    if breach not in (0, 1):
        return f"invalid breach_4h flag: {row['breach_4h']}"
    if breach != (1 if wait > 240 else 0):
        return "breach_4h inconsistent with wait_minutes"
    return None


def run_etl(raw: pd.DataFrame, db_path: str | Path) -> dict:
    """Validate ``raw``, load clean rows, quarantine the rest."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    clean_rows, quarantined_rows = [], []
    seen_ids: set = set()
    for record in raw.to_dict("records"):
        reason = validate_row(record, seen_ids)
        if reason is None:
            seen_ids.add(record["attendance_id"])
            clean_rows.append(record)
        else:
            quarantined_rows.append({**record, "quarantine_reason": reason})

    clean = pd.DataFrame(clean_rows, columns=list(raw.columns))
    quarantined = pd.DataFrame(
        quarantined_rows, columns=list(raw.columns) + ["quarantine_reason"]
    )

    conn = sqlite3.connect(db_path)
    try:
        conn.execute(_WAREHOUSE_DDL)
        conn.execute(_QUARANTINE_DDL)
        clean.to_sql("attendances", conn, if_exists="append", index=False)
        if not quarantined.empty:
            quarantined.to_sql("quarantine", conn, if_exists="append", index=False)
        conn.commit()
        warehouse_count = conn.execute(
            "SELECT COUNT(*) FROM attendances").fetchone()[0]
        quarantine_count = conn.execute(
            "SELECT COUNT(*) FROM quarantine").fetchone()[0]
    finally:
        conn.close()

    return {
        "raw_rows": int(len(raw)),
        "warehouse_rows": int(warehouse_count),
        "quarantined_rows": int(quarantine_count),
        "quarantine_reasons": (
            quarantined["quarantine_reason"].value_counts().to_dict()
            if not quarantined.empty else {}
        ),
    }
