"""Generate a deterministic change log for an orders ledger.

The log mimics what a CDC tool (Debezium-style) emits from an OLTP
orders table: insert / update / delete events with a monotonic seq,
an event timestamp, and a schema version. Later events carry a new
`channel` column (schema v2); earlier ones do not. A handful of events
are deliberately invalid, and some valid events are delivered twice,
because real change streams do both.
"""
import json, random

STATUSES = ["placed", "paid", "shipped", "delivered", "cancelled"]
CHANNELS = ["web", "mobile", "phone", "store"]

def generate_events(seed=42, n_orders=1200):
    rng = random.Random(seed)
    events, seq = [], 0
    def emit(op, order_id, payload, schema=1, ts_day=1):
        nonlocal seq
        seq += 1
        e = {"seq": seq, "op": op, "order_id": order_id, "schema": schema,
             "ts": f"2026-11-{ts_day:02d}T09:{seq % 60:02d}:00Z", "payload": payload}
        events.append(e)
        return e
    live = {}
    for oid in range(1, n_orders + 1):
        amount = round(rng.uniform(8, 240), 2)
        payload = {"customer_id": rng.randint(1, 300), "amount_gbp": amount,
                   "status": "placed", "items": rng.randint(1, 5)}
        live[oid] = dict(payload)
        emit("insert", oid, payload, schema=1, ts_day=1)
    # updates: status progression and amount corrections, schema v2 adds channel
    for oid in rng.sample(range(1, n_orders + 1), 420):
        p = dict(live[oid]); p["status"] = rng.choice(STATUSES[1:4])
        p["channel"] = rng.choice(CHANNELS)
        if rng.random() < 0.3:
            p["amount_gbp"] = round(p["amount_gbp"] * rng.uniform(0.9, 1.15), 2)
        live[oid] = {k: v for k, v in p.items() if k != "channel"}
        live[oid].update(p)
        emit("update", oid, p, schema=2, ts_day=2)
    # deletes: cancellations arrive as tombstones
    deleted = rng.sample(range(1, n_orders + 1), 80)
    for oid in deleted:
        emit("delete", oid, {}, schema=2, ts_day=3)
        live.pop(oid, None)
    # invalid events: negative amount, missing customer, unknown status
    emit("insert", 9001, {"customer_id": 7, "amount_gbp": -12.0, "status": "placed", "items": 1}, schema=2, ts_day=3)
    emit("insert", 9002, {"amount_gbp": 40.0, "status": "placed", "items": 1}, schema=2, ts_day=3)
    emit("update", 5, {"customer_id": 3, "amount_gbp": 50.0, "status": "refunded-ish", "items": 1, "channel": "web"}, schema=2, ts_day=3)
    # duplicate delivery: 50 already-emitted events repeated verbatim
    duplicates = [dict(e) for e in rng.sample(events[:n_orders], 50)]
    all_events = events + duplicates
    return all_events, live

def write_jsonl(path, seed=42):
    events, _ = generate_events(seed=seed)
    with open(path, "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    return len(events)

if __name__ == "__main__":
    import sys
    print("events written:", write_jsonl(sys.argv[1] if len(sys.argv) > 1 else "changes.jsonl"))
