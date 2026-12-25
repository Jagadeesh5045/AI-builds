"""DNA risk model: gradient boosting plus plain-English risk reasons.

The model predicts the probability that an appointment ends as a DNA, so a
clinic team could target reminders and booking support at the highest-risk
appointments first. Permutation importance shows which signals drive it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

NUMERIC_FEATURES = [
    "deprivation_quintile",
    "lead_time_days",
    "previous_dnas",
    "distance_km",
]
CATEGORICAL_FEATURES = [
    "specialty",
    "appointment_type",
    "age_band",
    "reminder_sent",
    "weekday",
    "clinic_session",
]


def _design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=float,
    )


def train_model(clean: pd.DataFrame, seed: int = 42) -> dict:
    """Train and evaluate on a stratified 80/20 split. Returns metrics."""
    X = _design_matrix(clean)
    y = clean["dna"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed, stratify=y
    )
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=seed
    )
    model.fit(X_train, y_train)
    scores = model.predict_proba(X_test)[:, 1]

    auc = float(roc_auc_score(y_test, scores))
    top_n = int(round(0.10 * len(y_test)))
    top_idx = np.argsort(scores)[::-1][:top_n]
    top_positives = int(y_test.iloc[top_idx].sum())
    total_positives = int(y_test.sum())

    importance = permutation_importance(
        model, X_test, y_test, n_repeats=5, random_state=seed, scoring="roc_auc"
    )
    ranked = sorted(
        zip(X.columns, importance.importances_mean),
        key=lambda pair: pair[1],
        reverse=True,
    )
    top_features = [
        {"feature": str(name), "importance": round(float(value), 4)}
        for name, value in ranked[:5]
    ]

    return {
        "model": model,
        "feature_columns": list(X.columns),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "test_dna_count": total_positives,
        "roc_auc": round(auc, 3),
        "top_decile_size": top_n,
        "top_decile_dna_count": top_positives,
        "top_decile_capture_pct": round(100.0 * top_positives / total_positives, 1),
        "top_decile_dna_rate_pct": round(100.0 * top_positives / top_n, 1),
        "top_features": top_features,
        "_test_scores": scores,
        "_test_index": X_test.index,
    }


def _rate(rows: list[dict], segment) -> float | None:
    for row in rows:
        if str(row["segment"]) == str(segment):
            return float(row["dna_rate_pct"])
    return None


def risk_reasons(row: pd.Series, analytics: dict) -> list[str]:
    """Plain-English reasons an appointment looks high risk.

    Each reason quotes the warehouse DNA rate for that segment, so the
    explanation is grounded in the same SQL analytics as the report.
    """
    reasons: list[str] = []
    overall_rate = float(analytics["overall"]["dna_rate_pct"])

    previous = int(row["previous_dnas"])
    if previous >= 1:
        segment = "3 or more" if previous >= 3 else str(previous)
        rate = _rate(analytics["by_previous_dnas"], segment)
        reasons.append(
            f"{previous} previous DNA(s): that group missed {rate}% of "
            f"appointments in the warehouse, against {overall_rate}% overall."
        )
    if int(row["lead_time_days"]) > 30:
        band = "31-60 days" if int(row["lead_time_days"]) <= 60 else "61+ days"
        rate = _rate(analytics["by_lead_time_band"], band)
        reasons.append(
            f"Booked {int(row['lead_time_days'])} days ahead: the {band} "
            f"group missed {rate}% of appointments."
        )
    if row["reminder_sent"] in ("none", "letter"):
        rate = _rate(analytics["by_reminder"], row["reminder_sent"])
        label = "No reminder sent" if row["reminder_sent"] == "none" else "Letter reminder only"
        reasons.append(f"{label}: that group missed {rate}% of appointments.")
    if int(row["deprivation_quintile"]) == 1:
        rate = _rate(analytics["by_deprivation"], 1)
        reasons.append(
            f"Most deprived quintile: that group missed {rate}% of appointments, "
            "so booking support and flexible times may help."
        )
    if float(row["distance_km"]) >= 20:
        reasons.append(
            f"Travel distance is {float(row['distance_km'])} km, which raises "
            "the chance of a missed appointment in this data."
        )
    if row["clinic_session"] == "evening":
        rate = _rate(analytics["by_session"], "evening")
        reasons.append(f"Evening clinic: that session missed {rate}% of appointments.")
    if not reasons:
        reasons.append(
            f"No strong risk signals: the overall warehouse DNA rate is {overall_rate}%."
        )
    return reasons
