"""SQLite warehouse loader."""
import sqlite3


def load_warehouse(db_path, clean, quarantine):
    con = sqlite3.connect(db_path)
    try:
        clean.to_sql("payments_clean", con, if_exists="replace", index=False)
        quarantine.to_sql("payments_quarantine", con, if_exists="replace", index=False)
        con.execute("CREATE INDEX IF NOT EXISTS idx_reason ON payments_clean(failure_reason)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_method ON payments_clean(payment_method)")
        con.commit()
        counts = {
            "payments_clean": con.execute("SELECT COUNT(*) FROM payments_clean").fetchone()[0],
            "payments_quarantine": con.execute("SELECT COUNT(*) FROM payments_quarantine").fetchone()[0],
        }
    finally:
        con.close()
    return counts
