# ED Flow Analytics

A production-style health analytics pipeline that follows an Emergency Department attendance from a messy raw feed all the way to a decision a flow team could act on: which patients are most likely to breach the four-hour standard, why, and what the numbers actually say, with every number in the final briefing re-checked against the warehouse before it is trusted.

Built by Jagadeeswara Rao Padala (MSc Artificial Intelligence, Aston University) as a pairing of data analytics and applied AI: a data pipeline and SQL analytics layer underneath, and an explainable machine learning model with a grounded plain-English briefing on top.

Author: Jagadeeswara Rao Padala, MSc Artificial Intelligence, Aston University.

## The problem

Emergency Departments are judged on the four-hour standard, but breaches are not spread evenly across the day or across patients. They concentrate in low-acuity triage categories, in the evening and night hours, among walk-in patients and in particular presenting complaints, and the signals sit in attendance data that is often too messy to analyse directly. This project tackles the whole chain: clean the feed without hiding its faults, measure breach patterns honestly with SQL, score individual attendances for breach risk at the point of arrival with reasons attached, and report the findings in language where no number is invented.

All data is synthetic. No real patient records are used anywhere in this project.

## Architecture

```mermaid
flowchart LR
    A[Synthetic attendance generator<br/>9000 clean + 75 damaged records] --> B[Raw feed<br/>9075 rows]
    B --> C{ETL validation<br/>field, range, date<br/>and duplicate checks}
    C -->|fail| D[(Quarantine table<br/>75 rows, each with a reason)]
    C -->|pass| E[(SQLite warehouse<br/>attendances: 9000 rows)]
    E --> F[SQL analytics<br/>breach rates by triage, mode,<br/>complaint, age band, time band]
    E --> G[Gradient boosting<br/>four-hour breach risk<br/>+ plain-English reasons]
    F --> H[Grounded briefing<br/>10 claims]
    G --> H
    H --> I{Briefing verifier<br/>re-checks every number<br/>against source values}
    I -->|0 ungrounded| J[Trusted briefing]
    I -->|any ungrounded| K[Rejected - do not share]
```

## What it does

1. **Synthetic data generation** (`src/generate.py`): 9,000 clean attendance records with arrival date and hour, age, sex, arrival mode (ambulance, walk_in, referral), triage category 1 to 5, chief complaint (chest_pain, breathing, injury, abdominal, fever, mental_health, other), wait in minutes, admission flag, and a breach flag derived from the wait (a wait over 240 minutes is a breach). The wait is generated with realistic flow logic: low-acuity triage categories 4 and 5 wait longest, evening and night arrivals face crowding, older patients and walk-in arrivals wait longer, and mental health presentations wait longest of all, while triage 1 and 2 patients and chest pain presentations are seen quickly, so there is a genuine signal to find. Exactly 75 deliberately corrupted records (impossible dates, out-of-range ages, hours and waits, invalid mode, triage and complaint codes, a missing value, an invalid admission flag and duplicate attendance ids) are injected, for a raw feed of 9,075 rows. Fixed seed, fully reproducible.
2. **ETL with quarantine** (`src/etl.py`): every record is validated for missing values, impossible or malformed dates, out-of-range arrival hour, age and wait, invalid sex, arrival mode, triage and complaint codes, invalid admission and breach flags, a breach flag that disagrees with the recorded wait, and duplicate attendance IDs. Failures are never dropped silently: they land in a `quarantine` table with a reason. Clean records load into an `attendances` table in a SQLite warehouse.
3. **SQL analytics** (`src/analytics.py`): headline measures are computed with SQL queries against the warehouse, not ad-hoc dataframe arithmetic: overall breach rate and count, breach rate by triage category, by arrival mode, by chief complaint, by age band (under 18, 18 to 44, 45 to 64, 65 to 84, 85 plus), by time band (night 22:00 to 05:59, morning 06:00 to 11:59, afternoon 12:00 to 17:59, evening 18:00 to 21:59), the admission rate, and median wait overall and for breaching versus non-breaching attendances.
4. **Breach risk model** (`src/model.py`): a scikit-learn `GradientBoostingClassifier` on a stratified train/test split scores breach risk using only what is known at arrival: age, arrival hour, triage category, sex, arrival mode and chief complaint. The wait itself is deliberately excluded, because a breach is defined by the wait, so using it would be leakage. Evaluation reports test ROC-AUC and top-decile capture: the share of all breaches concentrated in the highest-risk 10% of attendances, which is the group a flow coordinator would watch first. Each high-risk attendance also gets plain-English reasons, such as "triage category 5, the lowest acuity group, which waits longest".
5. **Grounded briefing** (`src/briefing.py`): 10 factual claims written only from the analytics and model results. A verifier then extracts every number from every claim and re-checks it against the source values. Any claim with an untraceable number is counted as ungrounded, and the demo refuses to present a briefing with ungrounded claims.

## Sample output

Real output from `python run_demo.py` (seed 42):

```
[1/5] Generated raw attendance feed: 9075 rows
[2/5] ETL complete: 75 quarantined, 9000 loaded into SQLite warehouse
[3/5] SQL analytics: overall four-hour breach rate 33.7% (3032 of 9000 attendances)
      Riskiest complaint: mental_health at 57.9%
[4/5] Model: test ROC-AUC 0.897 | top-decile capture 27.3% of breaches
[5/5] Grounded briefing: 10 claims, 0 ungrounded
```

Breach rate by triage category:

| Triage category | Breaches / attendances | Rate |
|---|---|---|
| 1 | 2 / 296 | 0.7% |
| 2 | 61 / 1506 | 4.0% |
| 3 | 657 / 3351 | 19.6% |
| 4 | 1482 / 2724 | 54.4% |
| 5 | 830 / 1123 | 73.9% |

Breach rate by chief complaint:

| Chief complaint | Breaches / attendances | Rate |
|---|---|---|
| mental_health | 425 / 734 | 57.9% |
| other | 541 / 1193 | 45.4% |
| fever | 430 / 1062 | 40.5% |
| abdominal | 551 / 1480 | 37.2% |
| injury | 749 / 2147 | 34.9% |
| breathing | 181 / 1128 | 16.1% |
| chest_pain | 155 / 1256 | 12.3% |

Headline findings from the same run:

- The evening band (18:00 to 21:59) had the highest breach rate by time of day at 45.4% (966 of 2129 attendances), followed by night at 39.8% (451 of 1133), afternoon at 30.6% (975 of 3185) and morning at 25.1% (640 of 2553).
- Walk-in patients breached at 45.4% (2606 of 5737 attendances), compared with 27.0% for referrals (274 of 1013) and 6.8% for patients who arrived by ambulance (152 of 2250).
- Breach risk rose steadily with age: 44.1% for patients aged 85 plus (450 of 1021), 40.2% for ages 65 to 84 (579 of 1441), 33.8% for ages 45 to 64 (795 of 2350), 30.6% for ages 18 to 44 (837 of 2735) and 25.5% for patients under 18 (371 of 1453).
- 2780 of 9000 attendances were admitted, an admission rate of 30.9%.
- Median wait was 163 minutes overall, 384 minutes for attendances that breached and 107 minutes for attendances that did not breach.
- The model's highest-risk test attendance (ED-06312, mental_health, risk 0.984) carried the reasons: triage category 5, the lowest acuity group, which waits longest; arrived at 19:00 in the busy evening peak; walk-in arrival, which tends to wait longer; aged 89, and older patients wait longer; chief complaint: mental health, a group with long waits in this data.
- The model's most important feature was triage category (importance 0.5411), followed by chest pain complaint (0.0965) and arrival hour (0.0786).

Briefing verification: **10 claims, 0 ungrounded.**

## How to run

```bash
pip install -r requirements.txt
python run_demo.py
python -m pytest tests/ -q
```

The demo regenerates the raw feed (`data/attendances_raw.csv`), rebuilds the warehouse (`data/warehouse.db`) and writes a machine-readable run summary (`data/summary.json`) on every run, so the numbers above reproduce exactly. A small clean sample is kept at `data/sample_attendances.csv`.

## Tests

8 pytest tests cover the whole contract: raw feed size (9,075), exact ETL quarantine count (75, each with a reason), warehouse row count (9,000), analytics sanity (triage, arrival mode, complaint and time band breach counts reconcile with the overall count, triage, arrival mode, time band and age gradients present, median waits ordered correctly, admission counts reconcile), model quality (ROC-AUC above 0.65, top-decile capture above 20%), briefing grounding (0 ungrounded), the verifier catching an invented number, and plain-English breach reasons.

## Tech stack

Python, pandas, scikit-learn, SQLite (standard library), pytest. No external APIs, no API keys, no secrets.

## Limitations

The data is synthetic and the wait logic is built in by design, so the model metrics show the pipeline works end to end. They are not evidence about any real Emergency Department and this is not a clinical or operational decision tool. No real patient data is used anywhere in this project. On real data the same stages would need proper information governance, calibration checks, fairness review across protected characteristics, and clinician and flow-team oversight before any operational use.
