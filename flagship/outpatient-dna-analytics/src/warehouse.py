"""SQLite warehouse for clean appointments and quarantined rows."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def build_warehouse(clean: pd.DataFrame, quarantine: pd.DataFrame, db_path: str | Path) -> dict:
    """Write clean and quarantine tables to SQLite. Returns row counts."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        clean.to_sql("appointments", conn, index=False)
        quarantine.to_sql("quarantine", conn, index=False)
        conn.execute(
            "CREATE INDEX idx_appointments_specialty ON appointments (specialty)"
        )
        conn.execute("CREATE INDEX idx_appointments_dna ON appointments (dna)")
        conn.commit()
        appointments = conn.execute("SELECT COUNT(*) FROM appointments").fetchone()[0]
        quarantined = conn.execute("SELECT COUNT(*) FROM quarantine").fetchone()[0]

    return {"appointments": int(appointments), "quarantine": int(quarantined)}


def connect(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn
