"""Named SQL KPI queries.

Every headline number in the report comes from one of these queries.
The test suite checks that this dict and the KPI runner stay in sync,
so a number can never appear in the report without a named query
behind it.
"""

QUERIES: dict[str, str] = {
    "volume_by_month": """
        SELECT substr(created_at, 1, 7) AS month, COUNT(*) AS tickets
        FROM tickets GROUP BY month ORDER BY month
    """,
    "sla_breach_rate": """
        SELECT
          COUNT(*) AS closed,
          SUM(CASE WHEN resolution_hours > res_target_hours THEN 1 ELSE 0 END) AS breached,
          ROUND(100.0 * SUM(CASE WHEN resolution_hours > res_target_hours
                            THEN 1 ELSE 0 END) / COUNT(*), 2) AS breach_pct
        FROM tickets WHERE status = 'closed'
    """,
    "first_response": """
        SELECT
          ROUND(AVG(first_response_minutes), 1) AS avg_minutes,
          SUM(CASE WHEN first_response_minutes <= fr_target_minutes
                   THEN 1 ELSE 0 END) AS within_target,
          COUNT(*) AS tickets,
          ROUND(100.0 * SUM(CASE WHEN first_response_minutes <= fr_target_minutes
                            THEN 1 ELSE 0 END) / COUNT(*), 2) AS within_pct
        FROM tickets
    """,
    "resolution_by_priority": """
        SELECT priority,
               COUNT(*) AS closed,
               ROUND(AVG(resolution_hours), 2) AS avg_hours,
               ROUND(100.0 * SUM(CASE WHEN resolution_hours > res_target_hours
                                 THEN 1 ELSE 0 END) / COUNT(*), 2) AS breach_pct
        FROM tickets WHERE status = 'closed'
        GROUP BY priority ORDER BY priority
    """,
    "team_workload": """
        SELECT team, COUNT(*) AS tickets,
               SUM(CASE WHEN status = 'open' THEN 1 ELSE 0 END) AS open_tickets,
               ROUND(AVG(CASE WHEN status = 'closed'
                              THEN resolution_hours END), 2) AS avg_resolution_hours
        FROM tickets GROUP BY team ORDER BY tickets DESC
    """,
    "backlog_ageing": """
        SELECT
          SUM(CASE WHEN julianday('2026-11-30 17:00:00') - julianday(created_at) <= 1
                   THEN 1 ELSE 0 END) AS age_0_1d,
          SUM(CASE WHEN julianday('2026-11-30 17:00:00') - julianday(created_at) BETWEEN 1 AND 3
                   THEN 1 ELSE 0 END) AS age_1_3d,
          SUM(CASE WHEN julianday('2026-11-30 17:00:00') - julianday(created_at) BETWEEN 3 AND 7
                   THEN 1 ELSE 0 END) AS age_3_7d,
          SUM(CASE WHEN julianday('2026-11-30 17:00:00') - julianday(created_at) > 7
                   THEN 1 ELSE 0 END) AS age_over_7d,
          COUNT(*) AS open_total
        FROM tickets WHERE status = 'open'
    """,
    "csat_summary": """
        SELECT COUNT(csat) AS responses,
               ROUND(AVG(csat), 2) AS avg_csat,
               ROUND(100.0 * SUM(CASE WHEN csat >= 4 THEN 1 ELSE 0 END)
                     / COUNT(csat), 2) AS pct_satisfied
        FROM tickets WHERE csat IS NOT NULL
    """,
    "reopen_rate": """
        SELECT ROUND(100.0 * SUM(reopened) / COUNT(*), 2) AS reopen_pct,
               SUM(reopened) AS reopened, COUNT(*) AS closed
        FROM tickets WHERE status = 'closed'
    """,
    "channel_mix": """
        SELECT channel, COUNT(*) AS tickets,
               ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM tickets), 2) AS share_pct,
               ROUND(AVG(first_response_minutes), 1) AS avg_first_response_minutes
        FROM tickets GROUP BY channel ORDER BY tickets DESC
    """,
    "top_categories": """
        SELECT category, COUNT(*) AS tickets,
               ROUND(100.0 * SUM(CASE WHEN status = 'closed'
                                       AND resolution_hours > res_target_hours
                                  THEN 1 ELSE 0 END)
                     / MAX(1, SUM(CASE WHEN status = 'closed' THEN 1 ELSE 0 END)), 2)
                 AS breach_pct
        FROM tickets GROUP BY category ORDER BY tickets DESC LIMIT 5
    """,
}
