"""Synthetic Emergency Department attendance generation.

The generator builds plausible attendance records from scratch with a
hand-written wait model: a patient tends to wait longer, and is more
likely to breach the four-hour standard, when their triage category is
low acuity (4 or 5), when they arrive in the crowded evening or night
hours, when they are older, when they walk in rather than arriving by
ambulance, and for some chief complaints such as mental health
presentations. High acuity patients (triage 1 or 2) and time-critical
complaints such as chest pain are seen much faster. That structure is
deliberate, it gives the downstream model something real to learn,
without copying any real patient record.

Exactly ``CORRUPT_ROWS`` deliberately damaged records are then
injected, each broken in exactly one way, so the ETL stage has a
known, countable job to do.
"""

from __future__ import annotations

import math
import random
from datetime import date, timedelta

import pandas as pd

SEED = 42
CLEAN_ROWS = 9000
CORRUPT_ROWS = 75

SEXES = ["M", "F"]
ARRIVAL_MODES = ["ambulance", "walk_in", "referral"]
TRIAGE_CATEGORIES = [1, 2, 3, 4, 5]
CHIEF_COMPLAINTS = [
    "chest_pain",
    "breathing",
    "injury",
    "abdominal",
    "fever",
    "mental_health",
    "other",
]

_TRIAGE_WEIGHTS = [0.03, 0.17, 0.38, 0.30, 0.12]
_COMPLAINT_WEIGHTS = [0.14, 0.13, 0.24, 0.16, 0.12, 0.08, 0.13]
_HOUR_WEIGHTS = [
    2.0, 1.5, 1.0, 1.0, 1.0, 1.5, 2.5, 4.0,
    5.5, 7.0, 8.0, 8.5, 8.0, 7.5, 7.0, 6.5,
    6.5, 7.0, 7.5, 7.5, 7.0, 6.0, 4.5, 3.0,
]

# Ambulance share falls steeply as acuity falls; the rest mostly walk in.
_MODE_BY_TRIAGE = {
    1: (0.85, 0.10, 0.05),
    2: (0.55, 0.35, 0.10),
    3: (0.25, 0.62, 0.13),
    4: (0.08, 0.80, 0.12),
    5: (0.05, 0.85, 0.10),
}

_TRIAGE_WAIT = {1: -0.90, 2: -0.45, 3: 0.0, 4: 0.55, 5: 0.85}
_MODE_WAIT = {"ambulance": -0.25, "walk_in": 0.35, "referral": 0.10}
_COMPLAINT_WAIT = {
    "chest_pain": -0.50,
    "breathing": -0.40,
    "injury": 0.10,
    "abdominal": 0.15,
    "fever": 0.25,
    "mental_health": 0.55,
    "other": 0.30,
}
_TRIAGE_ADMIT = {1: 1.70, 2: 1.00, 3: 0.25, 4: -0.45, 5: -0.85}
_COMPLAINT_ADMIT = {
    "chest_pain": 0.45,
    "breathing": 0.40,
    "mental_health": 0.20,
    "abdominal": 0.10,
    "injury": -0.10,
    "fever": 0.0,
    "other": -0.10,
}

COLUMNS = [
    "attendance_id",
    "arrival_date",
    "arrival_hour",
    "age",
    "sex",
    "arrival_mode",
    "triage_category",
    "chief_complaint",
    "wait_minutes",
    "admitted",
    "breach_4h",
]

_BASE_DATE = date(2026, 1, 1)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _hour_wait_effect(hour: int) -> float:
    if 18 <= hour < 22:
        return 0.50
    if hour >= 22 or hour < 6:
        return 0.35
    if 12 <= hour < 18:
        return 0.15
    return 0.0


def _age(rng: random.Random) -> int:
    roll = rng.random()
    if roll < 0.16:
        return rng.randrange(0, 18)
    if roll < 0.82:
        return int(min(84, max(18, rng.gauss(46, 17))))
    return rng.randrange(75, 101)


def _one_record(rng: random.Random, seq: int) -> dict:
    triage = rng.choices(TRIAGE_CATEGORIES, weights=_TRIAGE_WEIGHTS)[0]
    complaint = rng.choices(CHIEF_COMPLAINTS, weights=_COMPLAINT_WEIGHTS)[0]
    mode = rng.choices(ARRIVAL_MODES, weights=_MODE_BY_TRIAGE[triage])[0]
    hour = rng.choices(range(24), weights=_HOUR_WEIGHTS)[0]
    age = _age(rng)
    sex = rng.choices(SEXES, weights=[0.49, 0.51])[0]
    arrival_day = _BASE_DATE + timedelta(days=rng.randrange(0, 273))

    age_wait = max(-0.15, min(0.35, (age - 40) * 0.006))
    log_wait = (
        math.log(82)
        + _TRIAGE_WAIT[triage]
        + _hour_wait_effect(hour)
        + _MODE_WAIT[mode]
        + _COMPLAINT_WAIT[complaint]
        + age_wait
        + rng.gauss(0, 0.52)
    )
    wait = int(round(min(1439, max(5, math.exp(log_wait)))))

    admit_logit = (
        -1.35
        + _TRIAGE_ADMIT[triage]
        + _COMPLAINT_ADMIT[complaint]
        + max(-0.30, min(0.60, (age - 40) * 0.012))
        + (0.55 if mode == "ambulance" else 0.0)
    )
    admitted = 1 if rng.random() < _sigmoid(admit_logit) else 0

    return {
        "attendance_id": f"ED-{seq:05d}",
        "arrival_date": arrival_day.isoformat(),
        "arrival_hour": hour,
        "age": age,
        "sex": sex,
        "arrival_mode": mode,
        "triage_category": triage,
        "chief_complaint": complaint,
        "wait_minutes": wait,
        "admitted": admitted,
        "breach_4h": 1 if wait > 240 else 0,
    }


def _corrupt(record: dict, kind: int, clean_first_id: str) -> dict:
    """Break one field of an otherwise valid record."""
    row = dict(record)
    if kind == 0:
        row["sex"] = None
    elif kind == 1:
        row["arrival_date"] = "2026-13-45"
    elif kind == 2:
        row["arrival_date"] = "not-a-date"
    elif kind == 3:
        row["arrival_hour"] = 24
    elif kind == 4:
        row["arrival_hour"] = -1
    elif kind == 5:
        row["age"] = -3
    elif kind == 6:
        row["age"] = 150
    elif kind == 7:
        row["arrival_mode"] = "helicopter"
    elif kind == 8:
        row["triage_category"] = 0
    elif kind == 9:
        row["triage_category"] = 6
    elif kind == 10:
        row["chief_complaint"] = "toothache"
    elif kind == 11:
        row["wait_minutes"] = -15
    elif kind == 12:
        row["wait_minutes"] = 100000
    elif kind == 13:
        row["admitted"] = 2
    elif kind == 14:
        row["attendance_id"] = clean_first_id
    return row


def generate_raw(seed: int = SEED, clean_rows: int = CLEAN_ROWS,
                 corrupt_rows: int = CORRUPT_ROWS) -> pd.DataFrame:
    """Return the raw feed: ``clean_rows`` valid records plus exactly
    ``corrupt_rows`` damaged ones, shuffled deterministically."""
    rng = random.Random(seed)
    clean = [_one_record(rng, seq) for seq in range(1, clean_rows + 1)]

    damaged = []
    kinds = 15
    for i in range(corrupt_rows):
        base = _one_record(rng, clean_rows + 1 + i)
        damaged.append(_corrupt(base, i % kinds, clean[0]["attendance_id"]))

    frame = pd.DataFrame(clean + damaged, columns=COLUMNS)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
