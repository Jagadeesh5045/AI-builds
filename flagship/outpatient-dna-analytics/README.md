# Outpatient DNA Analytics

An end-to-end data and AI project on NHS outpatient "did not attend" (DNA)
appointments. It pairs a data pipeline with a SQL analytics layer and a
machine learning risk model, then turns the computed results into a short
briefing whose every number is machine-checked against the source metrics.

All data in this project is synthetic and clearly labelled as such. No real
patient data is used, and no external API keys are needed.

## Problem statement

Missed outpatient appointments waste clinic capacity, lengthen waiting lists
for other patients, and often signal that a patient needs more support to
attend, not less. A useful analytics product for an outpatient service team
needs to answer three questions:

1. How big is the DNA problem, and where is it concentrated?
2. Which appointments are most at risk, so reminders and booking support can
   be targeted where they help most?
3. Can the findings be summarised for managers without any number being
   invented or mistyped along the way?

This project builds that chain end to end: a quality-gated pipeline into a
SQLite warehouse, SQL breakdowns by specialty, reminder type, lead time,
previous DNAs, deprivation and clinic session, a gradient boosting risk
model with plain-English risk reasons, and a grounded briefing generator
with a verifier.

## Architecture

```mermaid
flowchart LR
    A[Synthetic appointment feed<br/>10,575 raw rows] --> B[Quality gate<br/>validate and quarantine]
    B -->|10,500 clean rows| C[(SQLite warehouse<br/>appointments table)]
    B -->|75 broken rows with reasons| D[(Quarantine table)]
    C --> E[SQL analytics<br/>rates, gradients, wasted hours]
    C --> F[Risk model<br/>HistGradientBoostingClassifier]
    E --> G[Grounded briefing<br/>11 claims]
    F --> G
    G --> H[Number verifier<br/>0 ungrounded]
    E --> I[data/summary.json]
    F --> I
```

## How it works

### 1. Data pipeline

`src/generate.py` simulates 10,575 raw outpatient appointments with seed 42.
The DNA outcome is drawn from a logistic model, so attendance depends
sensibly on previous DNAs, lead time, reminder type, deprivation quintile,
travel distance, age band, specialty, weekday and clinic session. Of the raw
rows, 75 are deliberately broken, 15 each of five defect types: missing
patient id, invalid appointment date, unknown specialty, negative lead time
and duplicate appointment id.

`src/quality.py` is the quality gate. It checks every row, keeps the first
occurrence of each appointment id, and quarantines broken rows with exactly
one defect reason each. `src/warehouse.py` loads the 10,500 clean rows into a
SQLite `appointments` table and the 75 rejected rows into a `quarantine`
table, with indexes on specialty and outcome.

Clean fields: `appointment_id`, `patient_id`, `specialty` (cardiology,
dermatology, orthopaedics, ophthalmology, gastroenterology, ent,
rheumatology, diabetes), `appointment_type` (new or follow_up), `age_band`,
`deprivation_quintile` (1 most deprived to 5 least deprived),
`lead_time_days`, `reminder_sent` (none, sms, letter or phone),
`previous_dnas`, `distance_km`, `appointment_date`, `weekday`,
`clinic_session` (morning, afternoon or evening) and `dna` (1 if the patient
did not attend, else 0).

### 2. SQL analytics layer

`src/analytics.py` runs real SQL against the warehouse: overall DNA count
and rate, then breakdowns by specialty, reminder type, lead-time band,
previous DNA count, deprivation quintile and clinic session. Wasted capacity
uses a stated assumption of 20 minutes per outpatient slot, computed from
the DNA count in the data.

Headline findings from the actual run:

| Measure | Result |
| --- | --- |
| Raw synthetic appointments | 10,575 |
| Quarantined broken rows | 75 (15 per defect type) |
| Clean warehouse rows | 10,500 |
| Overall DNA | 1,599 of 10,500 (15.2%) |
| Highest specialty | orthopaedics, 18.9% |
| Lowest specialty | ophthalmology, 12.6% |
| No reminder vs phone reminder | 19.8% vs 11.8% |
| Lead time 61+ days vs 0-7 days | 18.8% vs 12.4% |
| Previous DNAs 3 or more vs none | 48.2% vs 9.1% |
| Deprivation quintile 1 vs quintile 5 | 19.4% vs 10.9% |
| Evening clinics | 18.8% |
| Wasted capacity at 20 minutes per slot | 1,599 slots, 533.0 hours |

### 3. AI and ML component

`src/model.py` trains a `HistGradientBoostingClassifier` to predict DNA risk
from the appointment features, using a stratified 80/20 split (8,400 train,
2,100 test). On the held-out test set it scores a ROC-AUC of 0.698. The
highest-risk tenth of the test set (210 appointments) contains 92 DNAs: it
captures 28.8% of all test DNAs, and 43.8% of that tenth actually missed,
against 15.2% overall. That concentration is what makes targeted reminders
worthwhile.

Permutation importance ranks `previous_dnas` first by a wide margin (0.1324),
followed by `deprivation_quintile` (0.0187), `lead_time_days` (0.0143),
`distance_km` (0.0119) and `specialty_rheumatology` (0.0087).

The model is paired with a plain-English risk reason function. Each reason
quotes the warehouse DNA rate for that segment, for example the highest-risk
test appointment in the demo run:

```text
Highest-risk test appointment: APPT-008612, ent, predicted DNA probability 0.967
  Reason: 4 previous DNA(s): that group missed 48.2% of appointments in the warehouse, against 15.2% overall.
  Reason: Booked 76 days ahead: the 61+ days group missed 18.8% of appointments.
```

### 4. Grounded briefing and verifier

`src/briefing.py` builds an 11-claim management briefing using only computed
metrics, then a verifier extracts every number in the briefing text and
checks it against the allowed set of computed values. In the demo run, 27
numbers were checked and 0 were ungrounded. A test also proves the verifier
catches an invented figure.

## How to run

```bash
pip install -r requirements.txt
python run_demo.py
python -m pytest tests/ -q
```

The demo writes `data/appointments_warehouse.db`,
`data/sample_appointments.csv` (the first 50 clean rows) and
`data/summary.json` (every headline metric), and prints the full results.
The run is fully reproducible from seed 42.

## Sample output

Exact output from the verified run:

```text
Raw synthetic appointments generated: 10,575
Quarantined broken rows: 75
  duplicate_appointment_id: 15
  invalid_appointment_date: 15
  missing_patient_id: 15
  negative_lead_time: 15
  unknown_specialty: 15
Clean rows passed to warehouse: 10,500
Warehouse rows: appointments=10,500, quarantine=75
Overall DNA: 1,599 of 10,500 (15.2%)
DNA rate by specialty (highest first):
  orthopaedics: 1,674 appointments, 316 DNAs, 18.9%
  ent: 1,133 appointments, 203 DNAs, 17.9%
  dermatology: 1,596 appointments, 257 DNAs, 16.1%
  gastroenterology: 1,173 appointments, 175 DNAs, 14.9%
  rheumatology: 814 appointments, 114 DNAs, 14.0%
  diabetes: 1,036 appointments, 139 DNAs, 13.4%
  cardiology: 1,699 appointments, 222 DNAs, 13.1%
  ophthalmology: 1,375 appointments, 173 DNAs, 12.6%
DNA rate by reminder type:
  none: 2,244 appointments, 445 DNAs, 19.8%
  letter: 2,001 appointments, 305 DNAs, 15.2%
  sms: 5,051 appointments, 707 DNAs, 14.0%
  phone: 1,204 appointments, 142 DNAs, 11.8%
Wasted capacity at 20 minutes per slot: 1,599 slots, 533.0 hours
Model: HistGradientBoostingClassifier, train 8,400, test 2,100
Model ROC-AUC: 0.698
Top decile: 210 appointments, 92 DNAs, capture 28.8% of test DNAs, DNA rate 43.8%
Briefing claims: 11, numbers checked: 27, ungrounded: 0
```

The full demo also prints the lead-time, previous-DNA, deprivation and
session breakdowns, the top features, the risk reasons and the complete
briefing text.

## Project structure

```text
outpatient-dna-analytics/
  README.md
  requirements.txt
  run_demo.py
  src/
    __init__.py
    generate.py    synthetic feed with known defects
    quality.py     quality gate and quarantine reasons
    warehouse.py   SQLite warehouse loader
    analytics.py   SQL analytics layer
    model.py       risk model and plain-English reasons
    briefing.py    grounded briefing and number verifier
  tests/
    test_project.py
  data/
    appointments_warehouse.db
    sample_appointments.csv
    summary.json
```

## Tests

12 tests cover the raw feed size and defect counts, warehouse size,
reproducibility from seed, the overall DNA rate range, breakdown totals
adding up to the overall figures, the expected gradients, the wasted
capacity assumption, model quality and top-decile concentration, briefing
grounding, the verifier catching an invented number, plain-English risk
reasons, and the no-em-dash writing rule. All 12 pass.

## Limitations

- The data is synthetic. The gradients reflect the assumptions built into
  the generator, which mirror published patterns, but they are not evidence
  about any real clinic or patient group.
- The 20-minutes-per-slot figure is a stated assumption for illustration.
  Real slot lengths vary by specialty and appointment type.
- The model predicts risk, not cause. A high score should trigger support,
  such as a phone reminder or a more convenient time, never a penalty, and
  the deprivation gradient is a reason to target help carefully, with equity
  monitoring, not to deprioritise anyone.
- There is no live data feed, scheduling system integration or patient
  contact function. In production this would need information governance
  approval, data protection review and clinical safety assessment before
  any real data was touched.

## Author

Jagadeeswara Rao Padala, MSc Artificial Intelligence, Aston University.
