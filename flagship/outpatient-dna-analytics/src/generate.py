"""Generate synthetic outpatient appointments with known data defects.

All records are simulated. No real patient data is used anywhere in this
project. The outcome (did not attend, or DNA) is drawn from a logistic model
so that the analytics layer shows sensible gradients: people with previous
DNAs, longer waits, no reminder, greater deprivation and longer travel
distance miss appointments more often in the synthetic world, mirroring the
patterns reported in published outpatient research.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SPECIALTIES = [
    "cardiology",
    "dermatology",
    "orthopaedics",
    "ophthalmology",
    "gastroenterology",
    "ent",
    "rheumatology",
    "diabetes",
]
SPECIALTY_WEIGHTS = [0.16, 0.15, 0.16, 0.13, 0.11, 0.11, 0.08, 0.10]
SPECIALTY_EFFECT = {
    "cardiology": -0.10,
    "dermatology": 0.25,
    "orthopaedics": 0.10,
    "ophthalmology": -0.20,
    "gastroenterology": 0.00,
    "ent": 0.20,
    "rheumatology": -0.15,
    "diabetes": -0.10,
}
AGE_BANDS = ["0-17", "18-29", "30-44", "45-59", "60-74", "75+"]
AGE_WEIGHTS = [0.10, 0.16, 0.20, 0.22, 0.20, 0.12]
AGE_EFFECT = {
    "0-17": 0.15,
    "18-29": 0.35,
    "30-44": 0.10,
    "45-59": 0.00,
    "60-74": -0.20,
    "75+": -0.10,
}
REMINDERS = ["none", "sms", "letter", "phone"]
REMINDER_WEIGHTS = [0.22, 0.48, 0.18, 0.12]
REMINDER_EFFECT = {"none": 0.45, "sms": 0.00, "letter": 0.15, "phone": -0.25}
SESSIONS = ["morning", "afternoon", "evening"]
SESSION_WEIGHTS = [0.45, 0.40, 0.15]
SESSION_EFFECT = {"morning": -0.05, "afternoon": 0.00, "evening": 0.25}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
WEEKDAY_EFFECT = {
    "Monday": 0.10,
    "Tuesday": 0.00,
    "Wednesday": -0.05,
    "Thursday": 0.00,
    "Friday": 0.15,
}

DEFECT_TYPES = [
    "missing_patient_id",
    "invalid_appointment_date",
    "unknown_specialty",
    "negative_lead_time",
    "duplicate_appointment_id",
]


def _clean_frame(rng: np.random.Generator, n: int) -> pd.DataFrame:
    specialty = rng.choice(SPECIALTIES, size=n, p=SPECIALTY_WEIGHTS)
    age_band = rng.choice(AGE_BANDS, size=n, p=AGE_WEIGHTS)
    reminder = rng.choice(REMINDERS, size=n, p=REMINDER_WEIGHTS)
    session = rng.choice(SESSIONS, size=n, p=SESSION_WEIGHTS)
    appointment_type = rng.choice(["new", "follow_up"], size=n, p=[0.42, 0.58])
    deprivation = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.24, 0.22, 0.20, 0.18, 0.16])
    previous_dnas = rng.choice(
        [0, 1, 2, 3, 4, 5], size=n, p=[0.62, 0.20, 0.09, 0.05, 0.025, 0.015]
    )
    lead_time = np.clip(rng.lognormal(mean=3.4, sigma=0.75, size=n), 0, 180).round().astype(int)
    distance = np.clip(rng.lognormal(mean=2.0, sigma=0.8, size=n), 0.3, 80.0).round(1)

    # Weekday appointment dates across 2025, so weekday always matches date.
    start = np.datetime64("2025-01-06")  # a Monday
    offsets = rng.integers(0, 50, size=n) * 7 + rng.integers(0, 5, size=n)
    dates = start + offsets.astype("timedelta64[D]")
    # 2025-01-06 is a Monday, so offset modulo 7 gives the weekday directly.
    weekday = np.array(WEEKDAYS)[offsets % 7]

    lead_effect = np.select(
        [lead_time <= 7, lead_time <= 14, lead_time <= 30, lead_time <= 60],
        [0.0, 0.10, 0.20, 0.35],
        default=0.55,
    )
    logit = (
        -3.10
        + np.array([SPECIALTY_EFFECT[s] for s in specialty])
        + np.array([AGE_EFFECT[a] for a in age_band])
        + np.array([REMINDER_EFFECT[r] for r in reminder])
        + np.array([SESSION_EFFECT[s] for s in session])
        + np.array([WEEKDAY_EFFECT[w] for w in weekday])
        + np.where(appointment_type == "follow_up", 0.15, 0.0)
        + (3 - deprivation) * 0.18
        + np.minimum(previous_dnas, 4) * 0.65
        + lead_effect
        + np.minimum(distance, 50.0) / 50.0 * 0.40
    )
    probability = 1.0 / (1.0 + np.exp(-logit))
    dna = (rng.random(n) < probability).astype(int)

    return pd.DataFrame(
        {
            "appointment_id": [f"APPT-{i + 1:06d}" for i in range(n)],
            "patient_id": [f"PAT-{int(p):05d}" for p in rng.integers(1, 7001, size=n)],
            "specialty": specialty,
            "appointment_type": appointment_type,
            "age_band": age_band,
            "deprivation_quintile": deprivation.astype(int),
            "lead_time_days": lead_time,
            "reminder_sent": reminder,
            "previous_dnas": previous_dnas.astype(int),
            "distance_km": distance,
            "appointment_date": [str(d) for d in dates],
            "weekday": weekday,
            "clinic_session": session,
            "dna": dna,
        }
    )


def generate_raw(n_clean: int = 10_500, per_defect: int = 15, seed: int = 42) -> pd.DataFrame:
    """Return the raw feed: clean rows plus deliberately broken rows.

    With the defaults this is 10,575 rows: 10,500 clean plus 75 broken,
    made of 15 rows for each of the five defect types in DEFECT_TYPES.
    """
    rng = np.random.default_rng(seed)
    clean = _clean_frame(rng, n_clean)

    broken_rows = []
    next_id = n_clean + 1
    for defect in DEFECT_TYPES:
        for j in range(per_defect):
            row = clean.iloc[(j * 37) % n_clean].copy()
            if defect == "duplicate_appointment_id":
                row["appointment_id"] = clean.iloc[j]["appointment_id"]
            else:
                row["appointment_id"] = f"APPT-{next_id:06d}"
                next_id += 1
            if defect == "missing_patient_id":
                row["patient_id"] = ""
            elif defect == "invalid_appointment_date":
                row["appointment_date"] = "2025-13-40"
            elif defect == "unknown_specialty":
                row["specialty"] = "unknown"
            elif defect == "negative_lead_time":
                row["lead_time_days"] = -5 - j
            broken_rows.append(row)

    broken = pd.DataFrame(broken_rows).reset_index(drop=True)
    # Shuffle the broken block among itself, keep it after the clean block so
    # duplicate detection keeps the original clean record.
    broken = broken.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    raw = pd.concat([clean, broken], ignore_index=True)
    return raw
