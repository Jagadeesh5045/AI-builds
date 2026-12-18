"""Grounded briefing generator and verifier.

Every claim in the briefing carries the exact computed value it cites.
The verifier re-reads each claim, checks the number in the text matches
the stored value, and checks that value against the computed metrics.
"""
import re


def build_briefing(metrics):
    claims = []

    def add(text, value):
        claims.append({"text": text, "value": float(value)})

    add(f"Overall, {metrics['recovery_rate_pct']:.2f}% of failed payments were eventually recovered.",
        metrics["recovery_rate_pct"])
    add(f"The warehouse holds {metrics['clean_rows']:.0f} clean payment attempts after quarantining "
        f"{metrics['quarantined_rows']:.0f} broken rows.", metrics["clean_rows"])
    add(f"Recovered payments brought back GBP {metrics['recovered_revenue_gbp']:.2f} of attempted revenue.",
        metrics["recovered_revenue_gbp"])
    for reason, rate in metrics["reason_rates"].items():
        add(f"Payments failing with {reason} recovered {rate:.2f}% of the time.", rate)
    add(f"First retry attempts recovered {metrics['retry_1_rate']:.2f}% of the time, compared with "
        f"{metrics['retry_4_rate']:.2f}% on the fourth retry.",
        metrics["retry_1_rate"])
    add(f"The recovery model scored a ROC-AUC of {metrics['roc_auc']:.3f} on held out payments.",
        metrics["roc_auc"])
    add(f"The top decile of model scores captured {metrics['top_decile_capture_pct']:.2f}% of all recoveries.",
        metrics["top_decile_capture_pct"])
    add(f"The best recovering payment method was {metrics['best_method']} at "
        f"{metrics['best_method_rate']:.2f}%.", metrics["best_method_rate"])
    return claims


def verify_briefing(claims, metrics):
    """Return (checked, ungrounded). A claim is grounded only if the
    numbers in its text match its stored value and that value matches
    a computed metric value."""
    known = set()
    for v in metrics.values():
        if isinstance(v, (int, float)):
            known.add(round(float(v), 3))
        elif isinstance(v, dict):
            for sub in v.values():
                known.add(round(float(sub), 3))
    ungrounded = 0
    for claim in claims:
        numbers = [float(x) for x in re.findall(r"\d+\.\d+|\d+", claim["text"])]
        value = round(float(claim["value"]), 3)
        text_ok = any(abs(round(n, 3) - value) < 0.011 or abs(n - float(claim["value"])) < 0.011
                      for n in numbers)
        metric_ok = value in known or any(abs(value - k) < 0.011 for k in known)
        if not (text_ok and metric_ok):
            ungrounded += 1
    return len(claims), ungrounded
