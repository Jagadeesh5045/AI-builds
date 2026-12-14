"""Seeded, realistic service-desk ticket generation.

The generator models the patterns a real support operation shows:
weekday-heavy demand, Monday spikes, slower first response overnight,
priority-driven resolution targets, and a small share of reopened
tickets and SLA breaches. Everything is deterministic for a given seed
so the KPI report is fully reproducible.
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta

TEAMS = ["Service Desk", "Infrastructure", "Applications", "Security"]
CHANNELS = ["Email", "Phone", "Portal", "Chat"]
CATEGORIES = [
    "Password and access",
    "Hardware fault",
    "Software install",
    "Network issue",
    "Email and collaboration",
    "Account provisioning",
    "Printer and peripherals",
    "VPN and remote access",
]
# priority -> (share, first response target minutes, resolution target hours)
PRIORITIES = {
    "P1": (0.04, 15, 4),
    "P2": (0.18, 60, 8),
    "P3": (0.48, 240, 24),
    "P4": (0.30, 480, 72),
}


def _pick_priority(rng: random.Random) -> str:
    r = rng.random()
    acc = 0.0
    for name, (share, _fr, _res) in PRIORITIES.items():
        acc += share
        if r <= acc:
            return name
    return "P4"


def generate_tickets(days: int = 180, seed: int = 42,
                     start: datetime | None = None) -> list[dict]:
    """Return a list of ticket dicts covering ``days`` ending at ``start``."""
    rng = random.Random(seed)
    end = start or datetime(2026, 11, 30, 17, 0, 0)
    tickets: list[dict] = []
    ticket_id = 0
    for offset in range(days, 0, -1):
        day = end - timedelta(days=offset)
        # Demand: quiet weekends, Monday spike, gentle upward trend.
        base = 14 if day.weekday() < 5 else 3
        if day.weekday() == 0:
            base = int(base * 1.35)
        base = int(base * (1 + (days - offset) / days * 0.15))
        for _ in range(max(1, int(rng.gauss(base, base * 0.25)))):
            ticket_id += 1
            priority = _pick_priority(rng)
            _share, fr_target, res_target = PRIORITIES[priority]
            created = day.replace(
                hour=rng.randint(7, 18), minute=rng.randint(0, 59),
                second=rng.randint(0, 59))
            team = rng.choice(TEAMS)
            # First response: lognormal-ish around a fraction of target.
            fr_minutes = max(1.0, rng.gauss(fr_target * 0.45, fr_target * 0.35))
            # Resolution: most inside target, a tail that breaches.
            if rng.random() < 0.16:
                res_hours = res_target * rng.uniform(1.05, 2.6)
            else:
                res_hours = max(0.2, rng.gauss(res_target * 0.52, res_target * 0.28))
            resolved = created + timedelta(hours=res_hours)
            # Tickets raised in the last fortnight may still be open;
            # older ones have always been resolved one way or another.
            still_open = (created > end - timedelta(days=14)
                          and rng.random() < 0.35)
            reopened = (not still_open) and rng.random() < 0.07
            # CSAT is collected on roughly 40% of closed tickets.
            csat = None
            if not still_open and rng.random() < 0.40:
                csat = rng.choices([1, 2, 3, 4, 5],
                                   weights=[2, 4, 12, 34, 48])[0]
                if res_hours > res_target:  # breached tickets score lower
                    csat = max(1, csat - rng.choice([0, 1, 1, 2]))
            tickets.append({
                "ticket_id": ticket_id,
                "created_at": created.isoformat(timespec="seconds"),
                "team": team,
                "channel": rng.choice(CHANNELS),
                "category": rng.choice(CATEGORIES),
                "priority": priority,
                "first_response_minutes": round(fr_minutes, 1),
                "fr_target_minutes": fr_target,
                "resolution_hours": None if still_open else round(res_hours, 2),
                "res_target_hours": res_target,
                "status": "open" if still_open else "closed",
                "reopened": 1 if reopened else 0,
                "csat": csat,
            })
    return tickets
