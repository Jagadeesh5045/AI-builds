import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cdc_ledger.generate import write_jsonl, generate_events
from cdc_ledger.pipeline import run_pipeline, validate

def _run():
    d = tempfile.mkdtemp()
    events = os.path.join(d, "changes.jsonl"); db = os.path.join(d, "w.db")
    write_jsonl(events)
    return run_pipeline(events, db), events, db

def test_reconciliation_balances():
    s, _, _ = _run()
    assert s["read"] == s["applied"] + s["duplicates"] + s["quarantined"]

def test_duplicates_skipped():
    s, _, _ = _run()
    assert s["duplicates"] == 50

def test_invalid_events_quarantined():
    s, _, _ = _run()
    assert s["quarantined"] == 3

def test_deletes_remove_current_but_keep_history():
    s, _, _ = _run()
    assert s["current_orders"] == 1200 - 80
    assert s["history_rows"] == s["applied"]

def test_replay_is_idempotent():
    s1, events, db = _run()
    s2 = run_pipeline(events, db)
    assert s2["current_orders"] == s1["current_orders"]
    assert s2["current_revenue_gbp"] == s1["current_revenue_gbp"]
    assert s2["applied"] == 0

def test_schema_v1_events_default_channel():
    s, _, _ = _run()
    assert s["by_channel"].get("unknown", 0) > 0

def test_live_state_matches_generator():
    _, live = generate_events()
    s, _, _ = _run()
    assert s["current_orders"] == len(live)

def test_validate_rejects_negative_amount():
    e = {"op": "insert", "payload": {"customer_id": 1, "amount_gbp": -1, "status": "placed", "items": 1}}
    assert validate(e) is not None
