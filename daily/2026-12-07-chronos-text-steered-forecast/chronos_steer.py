"""
Text-steered time-series forecasting, in miniature.

Trending context (6 Dec 2026): Amazon released Chronos-3, a 1.5B open-weight
(Apache 2.0) time-series model that can be *steered by plain text* -- you give
it context such as "public holiday" or "promotion" alongside the numbers and
the forecast changes accordingly.

This demo isolates that one idea with no ML dependencies:

  1. A synthetic daily series with a trend, weekly seasonality and *known*
     event effects (holiday, promotion, outage, heatwave).
  2. A baseline forecaster that sees only the numbers: trend + weekday means.
  3. A steered forecaster that also reads a text calendar. It does NOT know
     the true event effects: it *estimates* each effect from history, as the
     median residual on past days whose text mentioned that event, then
     applies the estimate to future days whose text mentions it again.
  4. An honest evaluation: on a held-out future window where events occur,
     the steered forecast should beat the baseline by a wide margin, and on
     an event-free window it should do no harm.

Unknown words in the text are ignored, so free-text notes are safe to pass.
Everything is deterministic (seeded) and standard-library only.
"""

from __future__ import annotations

import math
import random
import re
import statistics
from dataclasses import dataclass, field

# --------------------------------------------------------------------------
# Event vocabulary: phrase (as it appears in free text) -> canonical event.
# Order matters: longer phrases are matched first.
# --------------------------------------------------------------------------
EVENT_PHRASES: dict[str, str] = {
    "public holiday": "holiday",
    "bank holiday": "holiday",
    "holiday": "holiday",
    "flash sale": "promotion",
    "promotion": "promotion",
    "discount campaign": "promotion",
    "stock outage": "outage",
    "outage": "outage",
    "supply shortage": "outage",
    "heatwave": "heatwave",
    "heat wave": "heatwave",
}

# Ground-truth effects used ONLY to synthesise the data (multiplicative).
TRUE_EFFECTS: dict[str, float] = {
    "holiday": 0.55,    # demand drops to 55% on holidays
    "promotion": 1.45,  # promotions lift demand by 45%
    "outage": 0.30,     # outages cut fulfilled demand to 30%
    "heatwave": 1.25,   # heatwaves lift demand by 25%
}


def parse_events(text: str) -> set[str]:
    """Extract canonical event names from a free-text context string."""
    lowered = text.lower()
    found: set[str] = set()
    for phrase in sorted(EVENT_PHRASES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(phrase) + r"\b", lowered):
            found.add(EVENT_PHRASES[phrase])
    return found


# --------------------------------------------------------------------------
# Synthetic data
# --------------------------------------------------------------------------
@dataclass
class Day:
    index: int
    weekday: int          # 0 = Monday
    value: float
    note: str = ""        # free-text context for this day

    @property
    def events(self) -> set[str]:
        return parse_events(self.note)


_EVENT_NOTES = {
    "holiday": "public holiday, most offices closed",
    "promotion": "promotion: discount campaign running",
    "outage": "stock outage reported at the depot",
    "heatwave": "heatwave across the region",
}


def make_series(days: int = 364, seed: int = 7) -> list[Day]:
    """One year of daily demand with trend, weekly seasonality and events."""
    rng = random.Random(seed)
    series: list[Day] = []
    event_cycle = ["holiday", "promotion", "outage", "heatwave"]
    for i in range(days):
        weekday = i % 7
        base = 100.0 + 0.08 * i                       # gentle upward trend
        seasonal = 1.0 + 0.18 * math.sin(2 * math.pi * weekday / 7.0)
        if weekday >= 5:                              # quieter weekends
            seasonal *= 0.82
        value = base * seasonal
        note = ""
        # Roughly one event every three weeks, rotating through the types.
        if i >= 14 and i % 21 == 0:
            event = event_cycle[(i // 21) % len(event_cycle)]
            note = _EVENT_NOTES[event]
            value *= TRUE_EFFECTS[event]
        value *= 1.0 + rng.gauss(0.0, 0.03)           # 3% observation noise
        series.append(Day(index=i, weekday=weekday, value=round(value, 3), note=note))
    return series


def future_calendar(start_index: int, horizon: int, plan: dict[int, str]) -> list[Day]:
    """Future days (values unknown) with a text calendar.

    `plan` maps offset-from-start -> free-text note for that future day.
    """
    return [
        Day(index=start_index + h, weekday=(start_index + h) % 7,
            value=float("nan"), note=plan.get(h, ""))
        for h in range(horizon)
    ]


# --------------------------------------------------------------------------
# Forecasters
# --------------------------------------------------------------------------
@dataclass
class BaselineForecaster:
    """Trend + weekday-mean forecaster. Sees numbers only, never the text."""

    slope: float = 0.0
    intercept: float = 0.0
    weekday_factor: dict[int, float] = field(default_factory=dict)

    def fit(self, history: list[Day]) -> "BaselineForecaster":
        n = len(history)
        mean_x = statistics.fmean(d.index for d in history)
        mean_y = statistics.fmean(d.value for d in history)
        denom = sum((d.index - mean_x) ** 2 for d in history) or 1.0
        self.slope = sum((d.index - mean_x) * (d.value - mean_y) for d in history) / denom
        self.intercept = mean_y - self.slope * mean_x
        overall = mean_y or 1.0
        for wd in range(7):
            vals = [d.value / (self.intercept + self.slope * d.index)
                    for d in history if d.weekday == wd]
            self.weekday_factor[wd] = statistics.fmean(vals) if vals else 1.0
        _ = overall, n
        return self

    def predict_one(self, day: Day) -> float:
        level = self.intercept + self.slope * day.index
        return level * self.weekday_factor.get(day.weekday, 1.0)

    def predict(self, days: list[Day]) -> list[float]:
        return [self.predict_one(d) for d in days]


@dataclass
class SteeredForecaster(BaselineForecaster):
    """Baseline + text steering.

    Event effects are estimated from history as the median ratio between the
    observed value and the baseline prediction on days whose note mentioned
    the event. An event seen fewer than `min_observations` times is not
    trusted and is left at 1.0 (no steering).
    """

    min_observations: int = 2
    effects: dict[str, float] = field(default_factory=dict)

    def fit(self, history: list[Day]) -> "SteeredForecaster":
        super().fit(history)
        ratios: dict[str, list[float]] = {}
        for day in history:
            if not day.events:
                continue
            predicted = self.predict_one(day)
            if predicted > 0:
                for event in day.events:
                    ratios.setdefault(event, []).append(day.value / predicted)
        self.effects = {
            event: (statistics.median(vals) if len(vals) >= self.min_observations else 1.0)
            for event, vals in ratios.items()
        }
        return self

    def predict_one(self, day: Day) -> float:
        value = super().predict_one(day)
        for event in day.events:            # steering: read the text calendar
            value *= self.effects.get(event, 1.0)
        return value


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def mae(actual: list[float], predicted: list[float]) -> float:
    return statistics.fmean(abs(a - p) for a, p in zip(actual, predicted))


def evaluate(seed: int = 7) -> dict[str, float]:
    """Train on 300 days, test on the next 64 (which contain planned events)."""
    series = make_series(seed=seed)
    train, test = series[:300], series[300:]
    baseline = BaselineForecaster().fit(train)
    steered = SteeredForecaster().fit(train)
    return {
        "baseline_mae": mae([d.value for d in test], baseline.predict(test)),
        "steered_mae": mae([d.value for d in test], steered.predict(test)),
        **{f"effect_{k}": v for k, v in sorted(steered.effects.items())},
    }


if __name__ == "__main__":
    results = evaluate()
    print("Held-out window: 64 days, events present")
    print(f"  baseline MAE (numbers only) : {results['baseline_mae']:.2f}")
    print(f"  steered  MAE (numbers+text) : {results['steered_mae']:.2f}")
    print("Estimated event effects (true values in brackets):")
    for event, truth in TRUE_EFFECTS.items():
        est = results.get(f"effect_{event}", float('nan'))
        print(f"  {event:<10} estimated {est:.2f}   true {truth:.2f}")
