"""SQL analytics over the SQLite warehouse."""
import sqlite3

import pandas as pd


def _q(con, sql):
    return pd.read_sql_query(sql, con)


def run_analytics(db_path):
    con = sqlite3.connect(db_path)
    try:
        overall = _q(con, "SELECT COUNT(*) AS attempts, SUM(recovered) AS recovered, "
                          "ROUND(100.0 * AVG(recovered), 2) AS recovery_rate_pct, "
                          "ROUND(SUM(amount_gbp * recovered), 2) AS recovered_revenue_gbp, "
                          "ROUND(SUM(amount_gbp), 2) AS attempted_revenue_gbp FROM payments_clean")
        by_reason = _q(con, "SELECT failure_reason, COUNT(*) AS attempts, SUM(recovered) AS recovered, "
                            "ROUND(100.0 * AVG(recovered), 2) AS recovery_rate_pct "
                            "FROM payments_clean GROUP BY failure_reason ORDER BY recovery_rate_pct DESC")
        by_retry = _q(con, "SELECT retry_number, COUNT(*) AS attempts, "
                           "ROUND(100.0 * AVG(recovered), 2) AS recovery_rate_pct "
                           "FROM payments_clean GROUP BY retry_number ORDER BY retry_number")
        by_method = _q(con, "SELECT payment_method, COUNT(*) AS attempts, "
                            "ROUND(100.0 * AVG(recovered), 2) AS recovery_rate_pct "
                            "FROM payments_clean GROUP BY payment_method ORDER BY recovery_rate_pct DESC")
        by_band = _q(con, "SELECT CASE WHEN amount_gbp < 20 THEN 'under_20' "
                          "WHEN amount_gbp < 50 THEN '20_to_49' WHEN amount_gbp < 150 THEN '50_to_149' "
                          "ELSE '150_plus' END AS amount_band, COUNT(*) AS attempts, "
                          "ROUND(100.0 * AVG(recovered), 2) AS recovery_rate_pct "
                          "FROM payments_clean GROUP BY amount_band")
        by_country = _q(con, "SELECT issuer_country, COUNT(*) AS attempts, "
                             "ROUND(100.0 * AVG(recovered), 2) AS recovery_rate_pct "
                             "FROM payments_clean GROUP BY issuer_country ORDER BY recovery_rate_pct DESC")
    finally:
        con.close()
    return {"overall": overall, "by_reason": by_reason, "by_retry": by_retry,
            "by_method": by_method, "by_band": by_band, "by_country": by_country}
