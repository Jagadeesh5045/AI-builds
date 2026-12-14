"""Entry point: generate tickets, build the KPI board, write outputs.

Usage:
    python run.py [--days 180] [--seed 42] [--out output]

Writes report.md and one CSV extract per KPI query into the output
folder, and prints the headline figures.
"""
from __future__ import annotations

import argparse
import csv
import os

from service_desk.data import generate_tickets
from service_desk.kpis import build_db, headline, run_kpis
from service_desk.report import render_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=180)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="output")
    args = ap.parse_args()

    tickets = generate_tickets(days=args.days, seed=args.seed)
    conn = build_db(tickets)
    h = headline(conn)
    print(f"Tickets: {h['total_tickets']:,}")
    print(f"SLA breach rate: {h['sla']['breach_pct']}% "
          f"({h['sla']['breached']}/{h['sla']['closed']})")
    print(f"First response within target: {h['first_response']['within_pct']}% "
          f"(avg {h['first_response']['avg_minutes']} min)")
    print(f"CSAT: {h['csat']['avg_csat']}/5, "
          f"{h['csat']['pct_satisfied']}% satisfied")
    print(f"Reopen rate: {h['reopen']['reopen_pct']}%")
    print(f"Open backlog: {h['backlog']['open_total']} "
          f"({h['backlog']['age_over_7d']} over 7 days old)")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.md"), "w") as fh:
        fh.write(render_report(conn))
    for name, rows in run_kpis(conn).items():
        if not rows:
            continue
        with open(os.path.join(args.out, f"{name}.csv"), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Wrote report.md and CSV extracts to {args.out}/")


if __name__ == "__main__":
    main()
