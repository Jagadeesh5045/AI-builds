"""Render the KPI results as a Markdown board report."""
from __future__ import annotations

import sqlite3

from .kpis import headline, run_kpis


def render_report(conn: sqlite3.Connection) -> str:
    h = headline(conn)
    kpis = run_kpis(conn)
    sla, fr, csat = h["sla"], h["first_response"], h["csat"]
    lines = [
        "# Service Desk KPI Board",
        "",
        f"Tickets analysed: **{h['total_tickets']:,}** "
        f"({sla['closed']:,} closed, {h['backlog']['open_total']} still open).",
        "",
        "## Headlines",
        "",
        f"- SLA breach rate: **{sla['breach_pct']}%** "
        f"({sla['breached']} of {sla['closed']:,} closed tickets missed "
        "their resolution target).",
        f"- First response: average **{fr['avg_minutes']} minutes**, "
        f"**{fr['within_pct']}%** inside target.",
        f"- Customer satisfaction: **{csat['avg_csat']} / 5** average, "
        f"{csat['pct_satisfied']}% scored 4 or 5 "
        f"({csat['responses']:,} responses).",
        f"- Reopen rate: **{h['reopen']['reopen_pct']}%** "
        f"({h['reopen']['reopened']} tickets came back after closure).",
        "",
        "## Resolution by priority",
        "",
        "| Priority | Closed | Avg resolution (h) | Breach % |",
        "| --- | ---: | ---: | ---: |",
    ]
    for r in kpis["resolution_by_priority"]:
        lines.append(
            f"| {r['priority']} | {r['closed']} | {r['avg_hours']} "
            f"| {r['breach_pct']} |")
    lines += ["", "## Team workload", "",
              "| Team | Tickets | Open | Avg resolution (h) |",
              "| --- | ---: | ---: | ---: |"]
    for r in kpis["team_workload"]:
        lines.append(
            f"| {r['team']} | {r['tickets']} | {r['open_tickets']} "
            f"| {r['avg_resolution_hours']} |")
    b = h["backlog"]
    lines += ["", "## Backlog ageing (open tickets)", "",
              f"- 0 to 1 day: {b['age_0_1d']}",
              f"- 1 to 3 days: {b['age_1_3d']}",
              f"- 3 to 7 days: {b['age_3_7d']}",
              f"- Over 7 days: {b['age_over_7d']}",
              "",
              "## Channel mix", "",
              "| Channel | Tickets | Share % | Avg first response (min) |",
              "| --- | ---: | ---: | ---: |"]
    for r in kpis["channel_mix"]:
        lines.append(
            f"| {r['channel']} | {r['tickets']} | {r['share_pct']} "
            f"| {r['avg_first_response_minutes']} |")
    lines += ["", "## Top categories by volume", "",
              "| Category | Tickets | Breach % |", "| --- | ---: | ---: |"]
    for r in kpis["top_categories"]:
        lines.append(f"| {r['category']} | {r['tickets']} | {r['breach_pct']} |")
    lines += ["", "## Monthly volume", "", "| Month | Tickets |", "| --- | ---: |"]
    for r in kpis["volume_by_month"]:
        lines.append(f"| {r['month']} | {r['tickets']} |")
    lines.append("")
    return "\n".join(lines)
