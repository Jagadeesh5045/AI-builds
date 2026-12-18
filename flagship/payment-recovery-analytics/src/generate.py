"""Synthetic failed payment attempt generator.

Creates clean failed subscription payment attempts plus a small set of
deliberately broken rows so the data quality step has something real
to catch. Everything is deterministic from a fixed seed.
"""
import numpy as np
import pandas as pd

REASONS = ["insufficient_funds", "card_expired", "do_not_honour",
           "authentication_required", "card_declined_generic"]
REASON_P = [0.34, 0.22, 0.18, 0.16, 0.10]
REASON_BASE = {
    "insufficient_funds": 0.46,
    "card_expired": 0.28,
    "do_not_honour": 0.16,
    "authentication_required": 0.58,
    "card_declined_generic": 0.22,
}
METHODS = ["card", "wallet", "direct_debit"]
METHOD_P = [0.62, 0.23, 0.15]
METHOD_EFFECT = {"card": 0.0, "wallet": 0.07, "direct_debit": 0.11}
COUNTRIES = ["GB", "US", "DE", "FR", "IE", "IN"]
COUNTRY_P = [0.46, 0.20, 0.12, 0.09, 0.07, 0.06]
COUNTRY_EFFECT = {"GB": 0.04, "US": 0.0, "DE": 0.02, "FR": -0.02, "IE": 0.03, "IN": -0.04}


def generate_clean(n=10000, seed=42):
    rng = np.random.default_rng(seed)
    reasons = rng.choice(REASONS, size=n, p=REASON_P)
    methods = rng.choice(METHODS, size=n, p=METHOD_P)
    countries = rng.choice(COUNTRIES, size=n, p=COUNTRY_P)
    retries = rng.choice([1, 2, 3, 4], size=n, p=[0.44, 0.28, 0.17, 0.11])
    amounts = np.round(rng.lognormal(mean=3.4, sigma=0.75, size=n), 2)
    amounts = np.clip(amounts, 4.99, 499.99)
    days_since_failure = rng.integers(1, 31, size=n)
    prior_successes = rng.integers(0, 13, size=n)

    prob = np.array([REASON_BASE[r] for r in reasons], dtype=float)
    prob += np.array([METHOD_EFFECT[m] for m in methods])
    prob += np.array([COUNTRY_EFFECT[c] for c in countries])
    prob += (retries - 1) * -0.07
    prob += np.where(amounts > 150, -0.08, 0.0)
    prob += np.where(amounts < 20, 0.05, 0.0)
    prob += np.clip((prior_successes - 5) * 0.012, -0.06, 0.08)
    prob += np.where(days_since_failure <= 7, 0.04, -0.02)
    prob = np.clip(prob, 0.02, 0.92)
    recovered = (rng.random(n) < prob).astype(int)

    start = pd.Timestamp("2026-09-01")
    dates = start + pd.to_timedelta(rng.integers(0, 90, size=n), unit="D")
    df = pd.DataFrame({
        "payment_id": [f"pay_{i:06d}" for i in range(1, n + 1)],
        "customer_id": [f"cust_{j:05d}" for j in rng.integers(1, 4201, size=n)],
        "attempt_date": dates.strftime("%Y-%m-%d"),
        "failure_reason": reasons,
        "retry_number": retries,
        "payment_method": methods,
        "amount_gbp": amounts,
        "issuer_country": countries,
        "days_since_failure": days_since_failure,
        "prior_successes": prior_successes,
        "recovered": recovered,
    })
    return df


def generate_bad(n=75, seed=7):
    """75 deliberately broken rows, 15 each of 5 defect types."""
    rng = np.random.default_rng(seed)
    base = generate_clean(n=200, seed=99).head(n).copy()
    base["payment_id"] = [f"bad_{i:04d}" for i in range(1, n + 1)]
    defects = (["missing_customer"] * 15 + ["negative_amount"] * 15 +
               ["unknown_reason"] * 15 + ["bad_date"] * 15 + ["duplicate_id"] * 15)
    rng.shuffle(defects)
    base["defect"] = defects
    for idx, row in base.iterrows():
        d = row["defect"]
        if d == "missing_customer":
            base.at[idx, "customer_id"] = ""
        elif d == "negative_amount":
            base.at[idx, "amount_gbp"] = -abs(float(row["amount_gbp"]))
        elif d == "unknown_reason":
            base.at[idx, "failure_reason"] = "unknown_code_xyz"
        elif d == "bad_date":
            base.at[idx, "attempt_date"] = "2026-13-40"
        elif d == "duplicate_id":
            base.at[idx, "payment_id"] = "bad_dup_001"
    return base.drop(columns=["defect"])


def generate_raw(n_clean=10000, n_bad=75, seed=42):
    clean = generate_clean(n=n_clean, seed=seed)
    bad = generate_bad(n=n_bad)
    raw = pd.concat([clean, bad], ignore_index=True)
    return raw.sample(frac=1.0, random_state=seed).reset_index(drop=True)
