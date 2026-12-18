# Payment Recovery Analytics

## Problem statement

Subscription businesses lose real money every month when payments fail. A card expires, a bank says do not honour, a customer needs to authenticate, and the retry logic often runs blind. Teams can see that payments failed, but not which failures are worth chasing first, which retry is likely to land, or how much revenue a smarter recovery order could bring back.

This project builds the full loop on synthetic data. It generates failed payment attempts, checks the data quality and quarantines broken rows, loads the clean rows into a SQLite warehouse, runs SQL analytics on recovery rates, trains a gradient boosting model that predicts which payments will eventually recover, explains each payment in plain English, and writes a briefing where every number is checked against the computed results before it is allowed to stand.

## Architecture

```mermaid
flowchart LR
    A[Synthetic generator] --> B[Raw attempts: 10075 rows]
    B --> C[Data quality checks]
    C -->|75 broken rows| D[Quarantine table]
    C -->|10000 clean rows| E[SQLite warehouse]
    E --> F[SQL analytics]
    E --> G[Gradient boosting model]
    F --> H[Grounded briefing]
    G --> H
    H --> I[Verifier: 0 ungrounded claims]
    G --> J[Plain English recovery reasons]
```

## What it does

- Generates 10,075 synthetic failed payment attempts, including 75 deliberately broken rows.
- Runs data quality checks for missing customer IDs, non positive amounts, unknown failure reasons, invalid dates and duplicate payment IDs. Each defect type accounts for 15 quarantined rows.
- Loads 10,000 clean rows into a SQLite warehouse, with the 75 quarantined rows kept in a separate table with their reasons.
- Answers the recovery questions in SQL: overall recovery, recovery by failure reason, by retry number, by payment method, by amount band and by issuer country.
- Trains a HistGradientBoostingClassifier from scikit-learn to predict eventual recovery, and reports ROC-AUC and top decile capture on held out data.
- Writes a plain English recovery reason for each payment, based on its failure reason, retry number, amount band and customer history.
- Builds a grounded briefing of 12 claims, then verifies every number in it. The verifier found 0 ungrounded claims.

## Key results

All numbers below are printed by `run_demo.py` on the synthetic data set, seed fixed so the run is repeatable.

- Raw rows generated: 10,075
- Quarantined rows: 75
- Clean warehouse rows: 10,000
- Payments recovered: 3,640 out of 10,000 attempts
- Overall recovery rate: 36.40%
- Recovered revenue: GBP 139,124.39 out of GBP 388,721.47 attempted
- Recovery by failure reason: authentication_required 57.40%, insufficient_funds 47.39%, card_expired 27.91%, card_declined_generic 19.59%, do_not_honour 16.78%
- Recovery by retry number: first retry 44.19%, second 34.86%, third 28.86%, fourth 21.62%
- Recovery by payment method: direct_debit 44.49%, wallet 41.10%, card 32.57%
- Recovery by amount band: under GBP 20 at 39.12%, GBP 150 and above at 34.33%
- Recovery by issuer country: IE 38.44%, GB 38.20%, DE 36.94%, US 34.23%, FR 32.88%, IN 32.11%
- Model test rows: 2,500
- Model ROC-AUC: 0.687
- Top decile capture: 15.82% of all recoveries sit in the top 10% of model scores
- Top decile recovery rate: 57.60%
- Briefing claims checked: 12, ungrounded claims: 0
- Tests: 8 passed

The pattern is clear in the data. Asking a customer to authenticate recovers well, a do not honour almost never does, and every extra retry is worth less than the one before it. That is exactly the order a recovery queue should work in.

## How to run

```bash
pip install -r requirements.txt
python run_demo.py
python -m pytest tests/ -q
```

`run_demo.py` generates the data, runs the quality checks, builds the SQLite warehouse under `data/`, prints the analytics, trains the model and prints the verified briefing. The generated database is a local artefact and is not committed. A 25-row sample of the synthetic data is in `data/sample_payments.csv`, and the headline results are in `data/summary.json`.

## Sample output

```text
Raw rows generated: 10075
Quarantined rows: 75
Clean warehouse rows: 10000
Warehouse payments_clean: 10000
Warehouse payments_quarantine: 75

Overall analytics:
  Attempts: 10000
  Recovered: 3640
  Recovery rate (%): 36.40
  Recovered revenue (GBP): 139124.39
  Attempted revenue (GBP): 388721.47

Model:
  Test rows: 2500
  ROC-AUC: 0.687
  Top decile capture (% of all recoveries): 15.82
  Top decile recovery rate (%): 57.60

Briefing claims checked: 12
Ungrounded claims: 0
```

## Tech stack

- Python, pandas and NumPy for generation and data handling
- SQLite for the warehouse, with all analytics written in SQL
- scikit-learn HistGradientBoostingClassifier for the recovery model
- pytest for the test suite, 8 tests covering generation, quality, warehouse, analytics, the model, the briefing verifier and the plain English explanations

## Notes

The data is fully synthetic and generated by the code in `src/generate.py`. No real payment, customer or bank data is used, and no external API keys are needed at runtime.
