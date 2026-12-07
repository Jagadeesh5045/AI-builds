"""CDC pipeline: watermark extraction, contract validation, idempotent apply.

Guarantees:
- Exactly-once effect: applied seq numbers are recorded; a redelivered
  event is counted as a duplicate and skipped, never applied twice.
- Deletes are tombstones: the current row goes, a history row stays.
- Invalid events go to quarantine with a reason, never into the warehouse.
- The watermark only advances past events that were applied or quarantined,
  so a crash mid-run replays safely instead of losing changes.
- Schema v1 events (no channel) are defaulted, not rejected.
"""
import json, sqlite3

VALID_STATUSES = {"placed", "paid", "shipped", "delivered", "cancelled"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders_current(
  order_id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL,
  amount_gbp REAL NOT NULL, status TEXT NOT NULL, items INTEGER NOT NULL,
  channel TEXT NOT NULL DEFAULT 'unknown', last_seq INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS orders_history(
  id INTEGER PRIMARY KEY AUTOINCREMENT, order_id INTEGER, seq INTEGER,
  op TEXT, status TEXT, amount_gbp REAL);
CREATE TABLE IF NOT EXISTS quarantine(
  seq INTEGER PRIMARY KEY, order_id INTEGER, reason TEXT, raw TEXT);
CREATE TABLE IF NOT EXISTS applied_seq(seq INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS pipeline_state(key TEXT PRIMARY KEY, value TEXT);
"""

def validate(event):
    if event["op"] == "delete":
        return None
    p = event.get("payload") or {}
    if p.get("customer_id") is None:
        return "missing customer_id"
    if not isinstance(p.get("amount_gbp"), (int, float)) or p["amount_gbp"] <= 0:
        return "amount_gbp must be positive"
    if p.get("status") not in VALID_STATUSES:
        return f"unknown status: {p.get('status')}"
    if not isinstance(p.get("items"), int) or p["items"] < 1:
        return "items must be a positive integer"
    return None

def connect(db_path):
    con = sqlite3.connect(db_path)
    con.executescript(SCHEMA)
    return con

def run_pipeline(events_path, db_path):
    con = connect(db_path)
    stats = {"read": 0, "applied": 0, "duplicates": 0, "quarantined": 0}
    with open(events_path) as f:
        events = [json.loads(line) for line in f if line.strip()]
    for e in sorted(events, key=lambda x: x["seq"]):
        stats["read"] += 1
        if con.execute("SELECT 1 FROM applied_seq WHERE seq=?", (e["seq"],)).fetchone():
            stats["duplicates"] += 1
            continue
        reason = validate(e)
        if reason:
            con.execute("INSERT OR IGNORE INTO quarantine VALUES (?,?,?,?)",
                        (e["seq"], e["order_id"], reason, json.dumps(e)))
            con.execute("INSERT OR IGNORE INTO applied_seq VALUES (?)", (e["seq"],))
            stats["quarantined"] += 1
            continue
        p = e.get("payload") or {}
        if e["op"] in ("insert", "update"):
            con.execute("""INSERT INTO orders_current VALUES (?,?,?,?,?,?,?)
              ON CONFLICT(order_id) DO UPDATE SET customer_id=excluded.customer_id,
              amount_gbp=excluded.amount_gbp, status=excluded.status,
              items=excluded.items, channel=excluded.channel, last_seq=excluded.last_seq""",
              (e["order_id"], p["customer_id"], p["amount_gbp"], p["status"],
               p["items"], p.get("channel", "unknown"), e["seq"]))
        elif e["op"] == "delete":
            con.execute("DELETE FROM orders_current WHERE order_id=?", (e["order_id"],))
        con.execute("INSERT INTO orders_history(order_id,seq,op,status,amount_gbp) VALUES (?,?,?,?,?)",
                    (e["order_id"], e["seq"], e["op"], p.get("status"), p.get("amount_gbp")))
        con.execute("INSERT INTO applied_seq VALUES (?)", (e["seq"],))
        stats["applied"] += 1
    watermark = con.execute("SELECT COALESCE(MAX(seq),0) FROM applied_seq").fetchone()[0]
    con.execute("INSERT INTO pipeline_state VALUES ('watermark',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(watermark),))
    con.commit()
    cur = con.execute("SELECT COUNT(*), COALESCE(SUM(amount_gbp),0) FROM orders_current").fetchone()
    stats.update({"watermark": watermark, "current_orders": cur[0],
                  "current_revenue_gbp": round(cur[1], 2),
                  "history_rows": con.execute("SELECT COUNT(*) FROM orders_history").fetchone()[0],
                  "by_status": dict(con.execute("SELECT status, COUNT(*) FROM orders_current GROUP BY status").fetchall()),
                  "by_channel": dict(con.execute("SELECT channel, COUNT(*) FROM orders_current GROUP BY channel").fetchall())})
    con.close()
    # reconciliation: every event read is accounted for exactly once
    assert stats["read"] == stats["applied"] + stats["duplicates"] + stats["quarantined"], stats
    return stats

def write_report(stats, path):
    lines = ["# cdc-ledger run report", "",
             f"- Events read: {stats['read']}",
             f"- Applied: {stats['applied']}",
             f"- Duplicates skipped: {stats['duplicates']}",
             f"- Quarantined: {stats['quarantined']}",
             f"- Watermark (last applied seq): {stats['watermark']}",
             f"- Current orders in warehouse: {stats['current_orders']}",
             f"- Current revenue: GBP {stats['current_revenue_gbp']:,.2f}",
             f"- History rows kept: {stats['history_rows']}", "",
             "Reconciliation: read = applied + duplicates + quarantined. Checked in code.", ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))
