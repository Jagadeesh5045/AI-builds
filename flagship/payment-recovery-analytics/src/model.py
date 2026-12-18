"""Gradient boosting model that predicts eventual recovery."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["failure_reason", "retry_number", "payment_method", "amount_gbp",
            "issuer_country", "days_since_failure", "prior_successes"]
CATEGORICAL = ["failure_reason", "payment_method", "issuer_country"]


def prepare(df):
    X = pd.get_dummies(df[FEATURES], columns=CATEGORICAL, dtype=float)
    return X, df["recovered"].astype(int)


def train_model(df, seed=42):
    X, y = prepare(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y)
    model = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_depth=None,
        min_samples_leaf=40, random_state=seed)
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    order = np.argsort(-proba)
    k = max(1, int(round(0.10 * len(y_test))))
    top = y_test.iloc[order[:k]]
    top_decile_capture = float(top.sum() / y_test.sum())
    top_decile_rate = float(top.mean())
    importances = None
    try:
        from sklearn.inspection import permutation_importance
        result = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=seed, n_jobs=1)
        importances = pd.Series(result.importances_mean, index=X.columns).sort_values(ascending=False)
    except Exception:
        importances = pd.Series(dtype=float)
    return {"model": model, "columns": list(X.columns), "roc_auc": float(auc),
            "top_decile_capture": top_decile_capture, "top_decile_rate": top_decile_rate,
            "test_size": int(len(y_test)), "test_recovered": int(y_test.sum()),
            "importances": importances}


def explain_payment(row, reason_rates):
    """Plain English reason summary for one failed payment."""
    reason = row["failure_reason"]
    rate = reason_rates.get(reason, 0.0)
    bits = [f"This payment failed with {reason}, a reason that recovered "
            f"{rate:.1f}% of the time in the warehouse data."]
    if int(row["retry_number"]) == 1:
        bits.append("It is on its first retry, which is when recovery is most likely.")
    elif int(row["retry_number"]) >= 3:
        bits.append("It is on a later retry, and later retries recover less often.")
    if float(row["amount_gbp"]) >= 150:
        bits.append("The amount is in the highest band, where recovery runs lower.")
    elif float(row["amount_gbp"]) < 20:
        bits.append("The amount is small, and small amounts recover more often.")
    if int(row["prior_successes"]) >= 8:
        bits.append("The customer has a strong history of successful payments.")
    return " ".join(bits)
