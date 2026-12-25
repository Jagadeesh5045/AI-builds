"""Grounded briefing generator with a number verifier.

The briefing is built only from computed metrics. The verifier then extracts
every number in the briefing text and checks it against the allowed set of
computed values, so a number that was never computed cannot slip through.
"""

from __future__ import annotations

import re


def _segment(rows: list[dict], segment) -> dict:
    for row in rows:
        if str(row["segment"]) == str(segment):
            return row
    raise KeyError(f"segment not found: {segment}")


def build_briefing(analytics: dict, model_metrics: dict, counts: dict) -> tuple[str, list[dict]]:
    """Return (briefing text, claims). Each claim carries its computed value."""
    overall = analytics["overall"]
    specialty = analytics["by_specialty"]
    highest, lowest = specialty[0], specialty[-1]
    reminder_none = _segment(analytics["by_reminder"], "none")
    reminder_phone = _segment(analytics["by_reminder"], "phone")
    lead_short = _segment(analytics["by_lead_time_band"], "0-7 days")
    lead_long = _segment(analytics["by_lead_time_band"], "61+ days")
    previous_zero = _segment(analytics["by_previous_dnas"], "0")
    previous_many = _segment(analytics["by_previous_dnas"], "3 or more")
    deprivation_1 = _segment(analytics["by_deprivation"], 1)
    deprivation_5 = _segment(analytics["by_deprivation"], 5)
    evening = _segment(analytics["by_session"], "evening")
    wasted = analytics["wasted_capacity"]

    claims = [
        {
            "label": "warehouse_size",
            "value": counts["warehouse"],
            "text": (
                f"The warehouse holds {counts['warehouse']:,} clean synthetic "
                f"appointments after {counts['quarantined']} broken rows were "
                "quarantined by the quality gate."
            ),
        },
        {
            "label": "overall_dna_rate",
            "value": overall["dna_rate_pct"],
            "text": (
                f"Overall, {overall['dna_count']:,} appointments ended as a DNA, "
                f"a rate of {overall['dna_rate_pct']}%."
            ),
        },
        {
            "label": "highest_specialty",
            "value": highest["dna_rate_pct"],
            "text": (
                f"{str(highest['segment']).title()} had the highest DNA rate at "
                f"{highest['dna_rate_pct']}%, while {lowest['segment']} had the "
                f"lowest at {lowest['dna_rate_pct']}%."
            ),
        },
        {
            "label": "reminder_gap",
            "value": reminder_none["dna_rate_pct"],
            "text": (
                f"Appointments with no reminder missed at {reminder_none['dna_rate_pct']}%, "
                f"against {reminder_phone['dna_rate_pct']}% after a phone reminder."
            ),
        },
        {
            "label": "lead_time_gradient",
            "value": lead_long["dna_rate_pct"],
            "text": (
                f"Long waits hurt attendance: appointments booked 61 or more days "
                f"ahead missed at {lead_long['dna_rate_pct']}%, against "
                f"{lead_short['dna_rate_pct']}% for waits of 7 days or fewer."
            ),
        },
        {
            "label": "previous_dna_gradient",
            "value": previous_many["dna_rate_pct"],
            "text": (
                f"Previous behaviour is the strongest signal: patients with 3 or "
                f"more previous DNAs missed at {previous_many['dna_rate_pct']}%, "
                f"against {previous_zero['dna_rate_pct']}% for patients with none."
            ),
        },
        {
            "label": "deprivation_gradient",
            "value": deprivation_1["dna_rate_pct"],
            "text": (
                f"The most deprived quintile (quintile 1) missed at "
                f"{deprivation_1['dna_rate_pct']}%, against "
                f"{deprivation_5['dna_rate_pct']}% in the least deprived quintile "
                "(quintile 5), so support needs to be targeted with equity in mind."
            ),
        },
        {
            "label": "evening_session",
            "value": evening["dna_rate_pct"],
            "text": f"Evening clinics missed at {evening['dna_rate_pct']}%.",
        },
        {
            "label": "wasted_capacity",
            "value": wasted["wasted_hours"],
            "text": (
                f"At an assumed {wasted['slot_minutes_assumption']} minutes per slot, "
                f"the {wasted['wasted_slots']:,} missed appointments represent "
                f"{wasted['wasted_hours']:,} wasted clinic hours."
            ),
        },
        {
            "label": "model_auc",
            "value": model_metrics["roc_auc"],
            "text": (
                f"The risk model scored a ROC-AUC of {model_metrics['roc_auc']} on "
                f"a held-out test set of {model_metrics['test_size']:,} appointments."
            ),
        },
        {
            "label": "top_decile_capture",
            "value": model_metrics["top_decile_capture_pct"],
            "text": (
                f"The highest-risk tenth of the test set captured "
                f"{model_metrics['top_decile_capture_pct']}% of all DNAs, and "
                f"{model_metrics['top_decile_dna_rate_pct']}% of that tenth "
                "actually missed, so reminder effort can be focused there first."
            ),
        },
    ]

    header = "Outpatient DNA briefing (synthetic data, no real patients)"
    text = header + "\n" + "\n".join(f"- {claim['text']}" for claim in claims)
    return text, claims


def allowed_numbers(analytics: dict, model_metrics: dict, counts: dict) -> list[float]:
    """Every computed value the briefing is allowed to quote.

    Includes segment label numbers that appear in the text (quintiles, lead
    time band edges, the previous-DNA threshold) alongside computed metrics.
    """
    values: list[float] = []

    def collect(obj):
        if isinstance(obj, dict):
            for value in obj.values():
                collect(value)
        elif isinstance(obj, list):
            for value in obj:
                collect(value)
        elif isinstance(obj, (int, float)):
            values.append(float(obj))

    collect(analytics)
    collect({k: v for k, v in model_metrics.items() if not k.startswith("_") and k != "model"})
    collect(counts)
    values.extend([1.0, 3.0, 5.0, 7.0, 61.0])  # label numbers in claim text
    return values


_NUMBER_RE = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?")


def verify_briefing(text: str, allowed: list[float]) -> dict:
    """Check every number in the text against the allowed computed values."""
    found = [float(match.replace(",", "")) for match in _NUMBER_RE.findall(text)]
    ungrounded = [
        value
        for value in found
        if not any(abs(value - candidate) < 0.001 for candidate in allowed)
    ]
    return {
        "numbers_checked": len(found),
        "ungrounded_count": len(ungrounded),
        "ungrounded_values": ungrounded,
    }
