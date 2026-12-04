"""Breach risk model: gradient boosting with plain-English reasons.

The model scores each attendance, at arrival, for the chance that the
patient will still be waiting after four hours. It only uses what is
known at the front door: age, arrival hour, sex, arrival mode, triage
category and chief complaint. The wait itself is deliberately not a
feature, because a breach is defined by the wait, so using it would
be leakage and the score would be useless in a real department.
Alongside the headline metrics, each high-risk attendance gets
reasons in words a flow coordinator can act on.
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = ["age", "arrival_hour", "triage_category"]
CATEGORICAL_FEATURES = ["sex", "arrival_mode", "chief_complaint"]
TARGET = "breach_4h"


def _features(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(
        frame[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES, dtype=float,
    )


def breach_reasons(row) -> list[str]:
    """Plain-English reasons one attendance looks likely to breach."""
    reasons = []
    triage = int(row["triage_category"])
    if triage >= 5:
        reasons.append("triage category 5, the lowest acuity group, "
                       "which waits longest")
    elif triage == 4:
        reasons.append("triage category 4, a low acuity group that "
                       "waits longer")
    elif triage <= 2:
        reasons.append(f"triage category {triage}, a high acuity group "
                       "normally seen quickly")
    hour = int(row["arrival_hour"])
    if 18 <= hour < 22:
        reasons.append(f"arrived at {hour:02d}:00 in the busy evening peak")
    elif hour >= 22 or hour < 6:
        reasons.append(f"arrived at {hour:02d}:00 during the night, "
                       "when staffing is thinnest")
    if row["arrival_mode"] == "walk_in":
        reasons.append("walk-in arrival, which tends to wait longer")
    elif row["arrival_mode"] == "ambulance":
        reasons.append("arrived by ambulance")
    age = int(row["age"])
    if age >= 75:
        reasons.append(f"aged {age}, and older patients wait longer")
    elif age >= 65:
        reasons.append(f"aged {age}")
    complaint = str(row["chief_complaint"]).replace("_", " ")
    if row["chief_complaint"] in ("mental_health", "other", "fever"):
        reasons.append(f"chief complaint: {complaint}, a group with "
                       "long waits in this data")
    else:
        reasons.append(f"chief complaint: {complaint}")
    return reasons


def train_model(frame: pd.DataFrame, seed: int = 42) -> dict:
    """Train, evaluate and explain the breach risk model."""
    features = _features(frame)
    train_x, test_x, train_y, test_y = train_test_split(
        features, frame[TARGET], test_size=0.25, random_state=seed,
        stratify=frame[TARGET],
    )
    test_rows = frame.loc[test_x.index]

    clf = GradientBoostingClassifier(
        n_estimators=180, learning_rate=0.06, max_depth=3, random_state=seed,
    )
    clf.fit(train_x, train_y)
    probabilities = clf.predict_proba(test_x)[:, 1]

    auc = roc_auc_score(test_y, probabilities)

    scored = pd.DataFrame({"probability": probabilities, "actual": test_y.values})
    decile_size = max(1, int(round(0.10 * len(scored))))
    top_decile = scored.nlargest(decile_size, "probability")
    total_positives = int(scored["actual"].sum())
    captured = int(top_decile["actual"].sum())
    capture_rate = round(captured / total_positives, 4) if total_positives else 0.0

    importances = sorted(
        zip(features.columns, clf.feature_importances_),
        key=lambda pair: pair[1], reverse=True,
    )

    ranked_test = test_rows.assign(probability=probabilities).sort_values(
        "probability", ascending=False
    )
    examples = []
    for _, row in ranked_test.head(5).iterrows():
        examples.append({
            "attendance_id": row["attendance_id"],
            "chief_complaint": row["chief_complaint"],
            "triage_category": int(row["triage_category"]),
            "probability": round(float(row["probability"]), 3),
            "breach_4h": int(row[TARGET]),
            "reasons": breach_reasons(row),
        })

    return {
        "roc_auc": round(float(auc), 4),
        "test_attendances": int(len(scored)),
        "test_breaches": total_positives,
        "top_decile_attendances": decile_size,
        "top_decile_capture_rate": capture_rate,
        "top_decile_captured": captured,
        "top_features": [
            {"feature": name, "importance": round(float(score), 4)}
            for name, score in importances[:6]
        ],
        "highest_risk_examples": examples,
    }
