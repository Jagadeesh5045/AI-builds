# service-desk-kpi

Service desk KPI analytics in pure Python and SQL: SLA breaches, first response, backlog ageing, CSAT and reopen rates from a seeded ticket dataset, reported as a Markdown KPI board plus CSV extracts.

## Problem

Support managers usually get their numbers from whatever the ticket system happens to export: a breach count here, a satisfaction average there, no shared definitions and no way to check one figure against another. When the board asks why breaches rose, nobody can reproduce the number, let alone break it down by priority, team or category.

## What this does

- Generates a seeded, reproducible ticket dataset (180 days, weekday demand, Monday spikes, priority targets, a breach tail, reopened tickets, partial CSAT collection) with the patterns a real service desk shows.
- Loads the tickets into SQLite and runs a suite of named SQL queries: SLA breach rate, first response against target, resolution by priority, team workload, backlog ageing buckets, CSAT summary, reopen rate, channel mix, top categories and monthly volume.
- Renders a Markdown KPI board (`report.md`) and one CSV extract per query, so every headline figure can be traced back to a named query and re-run.
- The test suite checks that the KPI runner and the named query set stay in sync, that monthly volume sums to the ticket total, that backlog buckets sum to the open count, and that channel shares sum to 100%.

## Sample output (seed 42, 180 days)

```text
Tickets: 1,970
SLA breach rate: 19.8% (379/1914)
First response within target: 95.43% (avg 119.6 min)
CSAT: 3.98/5, 74.25% satisfied
Reopen rate: 6.17%
Open backlog: 56 (33 over 7 days old)
```

Findings worth a manager's attention in this run: breaches are spread fairly evenly across priorities (18.1% to 21.0%), so this is a system-wide pattern rather than one priority being neglected; Password and access and VPN and remote access breach most often by category (24.4% and 24.7%); and 33 of the 56 open tickets are already over 7 days old, which is where the next breach wave is sitting.

## How to run

```bash
python run.py                 # writes output/report.md and output/*.csv
python run.py --days 90 --seed 7 --out out90
python -m unittest discover -s tests -v
```

No third-party packages are needed: Python 3.10+ standard library only.

## Tech stack

Python, SQLite, SQL (window-free aggregate queries, julianday ageing buckets), unittest, CSV and Markdown reporting.

## Layout

- `service_desk/data.py` seeded ticket generation
- `service_desk/queries.py` the named SQL KPI suite
- `service_desk/kpis.py` SQLite loading and KPI runner
- `service_desk/report.py` Markdown board renderer
- `run.py` command line entry point
- `tests/` 11 unit and reconciliation tests
