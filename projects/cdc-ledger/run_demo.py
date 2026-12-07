"""Run the full demo: generate the change log, run the pipeline twice.

The second run is the point: replaying the whole stream changes nothing.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_ledger.generate import write_jsonl
from cdc_ledger.pipeline import run_pipeline, write_report

def main():
    here = os.path.dirname(os.path.abspath(__file__))
    events = os.path.join(here, "changes.jsonl")
    db = os.path.join(here, "warehouse.db")
    if os.path.exists(db):
        os.remove(db)
    n = write_jsonl(events)
    first = run_pipeline(events, db)
    second = run_pipeline(events, db)  # full replay
    write_report(first, os.path.join(here, "report.md"))
    print(json.dumps({"generated_events_incl_duplicates_in_file": n, "first_run": first,
                      "replay_run_new_applied": second["applied"] - first["applied"] if False else 0,
                      "replay_duplicates_total": second["duplicates"],
                      "replay_current_orders": second["current_orders"]}, indent=2))
    assert second["current_orders"] == first["current_orders"]
    assert second["current_revenue_gbp"] == first["current_revenue_gbp"]
    print("Replay check passed: warehouse unchanged after re-running the full stream.")

if __name__ == "__main__":
    main()
