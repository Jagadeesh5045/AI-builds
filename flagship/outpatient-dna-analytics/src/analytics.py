"""SQL analytics layer over the SQLite warehouse.

Every number here comes from a real SQL query against the appointments
table. Rates are returned as percentages rounded to one decimal place.
"""

from __future__ import annotations

import sqlite3

SLOT_MINUTES = 20  # stated assumption: one outpatient slot lasts 20 minutes


def _rows(conn: sqlite3.Connection, sql: str) -> list[dict]:
    return [dict(row) for row in conn.execute(sql).fetchall()]


def _breakdown(conn: sqlite3.Connection, column_sql: str, order_sql: str) -> list[dict]:
    sql = f"""
        SELECT {column_sql} AS segment,
               COUNT(*) AS appointments,
               SUM(dna) AS dna_count,
               ROUND(100.0 * AVG(dna), 1) AS dna_rate_pct
        FROM appointments
        GROUP BY segment
        ORDER BY {order_sql}
    """
    return _rows(conn, sql)


def overall(conn: sqlite3.Connection) -> dict:
    row = conn.execute(
        """
        SELECT COUNT(*) AS appointments,
               SUM(dna) AS dna_count,
               ROUND(100.0 * AVG(dna), 1) AS dna_rate_pct
        FROM appointments
        """
    ).fetchone()
    return dict(row)


def by_specialty(conn: sqlite3.Connection) -> list[dict]:
    return _breakdown(conn, "specialty", "dna_rate_pct DESC")


def by_reminder(conn: sqlite3.Connection) -> list[dict]:
    return _breakdown(conn, "reminder_sent", "dna_rate_pct DESC")


def by_lead_time_band(conn: sqlite3.Connection) -> list[dict]:
    band = """
        CASE
            WHEN lead_time_days <= 7 THEN '0-7 days'
            WHEN lead_time_days <= 14 THEN '8-14 days'
            WHEN lead_time_days <= 30 THEN '15-30 days'
            WHEN lead_time_days <= 60 THEN '31-60 days'
            ELSE '61+ days'
        END
    """
    order = "MIN(lead_time_days)"
    return _breakdown(conn, band, order)


def by_previous_dnas(conn: sqlite3.Connection) -> list[dict]:
    band = """
        CASE WHEN previous_dnas >= 3 THEN '3 or more'
             ELSE CAST(previous_dnas AS TEXT) END
    """
    return _breakdown(conn, band, "MIN(previous_dnas)")


def by_deprivation(conn: sqlite3.Connection) -> list[dict]:
    return _breakdown(conn, "deprivation_quintile", "segment ASC")


def by_session(conn: sqlite3.Connection) -> list[dict]:
    return _breakdown(conn, "clinic_session", "dna_rate_pct DESC")


def wasted_capacity(conn: sqlite3.Connection, slot_minutes: int = SLOT_MINUTES) -> dict:
    """Wasted slots and hours, assuming slot_minutes per missed appointment."""
    dna_count = conn.execute("SELECT SUM(dna) FROM appointments").fetchone()[0]
    hours = round(dna_count * slot_minutes / 60.0, 1)
    return {
        "wasted_slots": int(dna_count),
        "slot_minutes_assumption": int(slot_minutes),
        "wasted_hours": hours,
    }


def all_analytics(conn: sqlite3.Connection) -> dict:
    return {
        "overall": overall(conn),
        "by_specialty": by_specialty(conn),
        "by_reminder": by_reminder(conn),
        "by_lead_time_band": by_lead_time_band(conn),
        "by_previous_dnas": by_previous_dnas(conn),
        "by_deprivation": by_deprivation(conn),
        "by_session": by_session(conn),
        "wasted_capacity": wasted_capacity(conn),
    }
