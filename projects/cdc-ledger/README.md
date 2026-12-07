# cdc-ledger

A change data capture (CDC) pipeline for an orders ledger, in pure Python standard library with SQLite. It takes the kind of change stream a CDC tool emits from an OLTP orders table and lands it in a warehouse safely: no double-apply on redelivery, no lost changes on a crash, no silent acceptance of bad events, and no breakage when the source schema grows a column.

## The problem

Downstream reporting usually polls a source table or re-loads it in full. Both break in predictable ways. Polling misses deletes. Full reloads get slower every week and cannot tell you what changed. A change stream fixes that, but only if the consumer handles the messy parts: events delivered twice, events that fail the data contract, deletes, and schema evolution. This project handles all four and proves it with a replay test.

## Real-world use case

An e-commerce orders table feeding a reporting warehouse. Orders are inserted, progress through paid and shipped, get amount corrections, and are sometimes cancelled. The warehouse needs the current state of every live order, a history of what happened, and a reconciliation a finance user can check: every event read is accounted for as applied, duplicate, or quarantined.

## Approach

1. `cdc_ledger/generate.py` builds a deterministic change log: 1,200 inserts (schema v1), 420 updates (schema v2, which adds a `channel` column), 80 delete tombstones, 3 deliberately invalid events, and 50 events delivered twice.
2. `cdc_ledger/pipeline.py` validates each event against the data contract (positive amount, known status, customer present, positive item count). Failures go to a quarantine table with a reason.
3. Applied sequence numbers are recorded, so a redelivered event is counted as a duplicate and skipped. Deletes remove the current row and keep a history row. Schema v1 events are defaulted (`channel = unknown`), not rejected.
4. A watermark records the highest applied sequence. Re-running the whole stream is a no-op, which the demo asserts.
5. Reconciliation is checked in code on every run: read = applied + duplicates + quarantined.

## Results from the seeded run

- Events read: 1,753
- Applied: 1,700 (history rows kept: 1,700)
- Duplicates skipped: 50
- Quarantined: 3 (negative amount, missing customer, unknown status)
- Current orders in the warehouse: 1,120 (1,200 inserted minus 80 deleted)
- Current revenue: £136,381.06
- Full replay: 0 new events applied, warehouse unchanged
- Tests: 8 passed

## How to run

```bash
python3 run_demo.py        # generates changes.jsonl, runs the pipeline twice, writes report.md
python3 -m pytest tests/   # or run the test functions with any runner, they use no fixtures
```

No third-party dependencies. Python 3.10+ only.

## Tech stack

Python (json, sqlite3, random), SQLite warehouse with current, history, quarantine, applied-sequence and watermark tables, JSONL change stream.

## Layout

- `cdc_ledger/generate.py`: deterministic change-log generator with schema v1 and v2 events
- `cdc_ledger/pipeline.py`: validation, idempotent apply, watermark, reconciliation, report writer
- `run_demo.py`: end-to-end demo including the replay check
- `tests/test_pipeline.py`: 8 tests covering reconciliation, dedupe, quarantine, deletes, replay, schema defaulting and validation
