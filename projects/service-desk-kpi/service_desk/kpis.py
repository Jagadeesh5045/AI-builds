"""Load tickets into SQLite and run the named KPI queries."""
from __future__ import annotations

import sqlite3

from .queries import QUERIES

SCHEMA = """
CREATE TABLE tickets (
    ticket_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    team TEXT NOT NULL,
    channel TEXT NOT NULL,
    category TEXT NOT NULL,
    priority TEXT NOT NULL,
    first_response_minutes REAL NOT NULL,
    fr_target_minutes INTEGER NOT NULL,
    resolution_hours REAL,
    res_target_hours INTEGER NOT NULL,
    status TEXT NOT NULL,
    reopened INTEGER NOT NULL,
    csat INTEGER
);
CREATE INDEX idx_tickets_created ON tickets(created_at);
CREATE INDEX idx_tickets_team ON tickets(team);
"""


def build_db(tickets: list[dict], path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    cols = list(tickets[0].keys())
    conn.executemany(
        f"INSERT INTO tickets ({', '.join(cols)}) "
        f"VALUES ({', '.join('?' for _ in cols)})",
        [[t[c] for c in cols] for t in tickets],
    )
    conn.commit()
    return conn


def run_kpis(conn: sqlite3.Connection) -> dict[str, list[dict]]:
    """Run every named query and return rows keyed by query name."""
    out: dict[str, list[dict]] = {}
    for name, sql in QUERIES.items():
        out[name] = [dict(r) for r in conn.execute(sql).fetchall()]
    return out


def headline(conn: sqlite3.Connection) -> dict:
    """Single-row headline figures used by the CLI and the report."""
    kpis = run_kpis(conn)
    total = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    return {
        "total_tickets": total,
        "sla": kpis["sla_breach_rate"][0],
        "first_response": kpis["first_response"][0],
        "csat": kpis["csat_summary"][0],
        "reopen": kpis["reopen_rate"][0],
        "backlog": kpis["backlog_ageing"][0],
    }
