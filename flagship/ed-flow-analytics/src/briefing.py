"""Grounded briefing: every number in the text is re-checked.

The briefing is written only from the analytics and model
dictionaries. After it is drafted, a verifier extracts every number
from every claim and checks it against the source values. A claim
with even one number that cannot be traced back is counted as
ungrounded, and a briefing with any ungrounded claims is not fit
to share.
"""

from __future__ import annotations

import re

_NUMBER_RE = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")
TOP_DECILE_PCT = 10
FOUR_HOURS = 4


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def generate_briefing(analytics: dict, model_metrics: dict, etl_counts: dict) -> dict:
    """Draft the briefing claims from source numbers only."""
    triage = analytics["by_triage"]
    mode = analytics["by_arrival_mode"]
    complaint = analytics["riskiest_complaint"]
    age_band = analytics["riskiest_age_band"]
    time_band = analytics["riskiest_time_band"]
    admissions = analytics["admissions"]

    claims = [
        f"Of {analytics['total_attendances']} attendances in the warehouse, "
        f"{analytics['total_breaches']} breached the 4 hour standard, "
        f"an overall breach rate of {_pct(analytics['overall_rate'])}.",

        f"Triage category 5 patients breached at "
        f"{_pct(triage['5']['rate'])}, compared with "
        f"{_pct(triage['1']['rate'])} for triage category 1 patients.",

        f"The highest breach rate by chief complaint was "
        f"{complaint['chief_complaint']} at {_pct(complaint['rate'])} "
        f"across {complaint['attendances']} attendances.",

        f"The {time_band['time_band']} time band had the highest breach "
        f"rate at {_pct(time_band['rate'])}, compared with "
        f"{_pct(analytics['by_time_band']['morning']['rate'])} "
        f"for the morning band.",

        f"Walk-in patients breached at {_pct(mode['walk_in']['rate'])}, "
        f"compared with {_pct(mode['ambulance']['rate'])} for patients "
        f"who arrived by ambulance.",

        f"The {age_band['age_band']} age band had the highest breach "
        f"rate at {_pct(age_band['rate'])}, compared with "
        f"{_pct(analytics['by_age_band']['under_18']['rate'])} "
        f"for patients under 18.",

        f"Median wait was {analytics['median_wait_overall']:.0f} minutes "
        f"overall, {analytics['median_wait_breach']:.0f} minutes for "
        f"attendances that breached and "
        f"{analytics['median_wait_no_breach']:.0f} minutes for "
        f"attendances that did not breach.",

        f"{admissions['admitted']} of {analytics['total_attendances']} "
        f"attendances were admitted, an admission rate of "
        f"{_pct(admissions['admission_rate'])}.",

        f"The ETL stage quarantined {etl_counts['quarantined_rows']} of "
        f"{etl_counts['raw_rows']} raw records, loading "
        f"{etl_counts['warehouse_rows']} clean records into the warehouse.",

        f"The gradient boosting model achieved a test ROC-AUC of "
        f"{model_metrics['roc_auc']:.3f} on "
        f"{model_metrics['test_attendances']} held-out test attendances, "
        f"and the highest-risk 10% of test attendances captured "
        f"{_pct(model_metrics['top_decile_capture_rate'])} of all "
        f"breaches in the test set.",
    ]
    return {"claims": claims, "text": " ".join(claims)}


def _collect_numbers(obj, sink: set) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        sink.add(round(float(obj), 4))
        sink.add(round(float(obj) * 100, 4))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _collect_numbers(key, sink)
            _collect_numbers(value, sink)
    elif isinstance(obj, (list, tuple, set)):
        for item in obj:
            _collect_numbers(item, sink)
    elif isinstance(obj, str):
        for token in _NUMBER_RE.findall(obj):
            sink.add(float(token.replace(",", "")))


def source_number_pool(analytics: dict, model_metrics: dict, etl_counts: dict) -> set:
    """Every number a briefing is allowed to use, in any quoted form."""
    pool: set = set()
    for source in (analytics, model_metrics, etl_counts):
        _collect_numbers(source, pool)
    pool.update({float(TOP_DECILE_PCT), float(FOUR_HOURS), 18.0, 240.0})
    rounded = set()
    for value in pool:
        for places in (0, 1, 2, 3):
            rounded.add(round(value, places))
    return pool | rounded


def verify_briefing(briefing: dict, analytics: dict, model_metrics: dict,
                    etl_counts: dict) -> int:
    """Count claims containing a number that no source value supports."""
    pool = source_number_pool(analytics, model_metrics, etl_counts)
    ungrounded = 0
    for claim in briefing["claims"]:
        numbers = [float(t.replace(",", "")) for t in _NUMBER_RE.findall(claim)]
        if any(not any(abs(number - allowed) < 0.011 for allowed in pool)
               for number in numbers):
            ungrounded += 1
    return ungrounded
