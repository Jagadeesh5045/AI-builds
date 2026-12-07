"""Tests for the text-steered forecasting miniature."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from chronos_steer import (  # noqa: E402
    TRUE_EFFECTS,
    BaselineForecaster,
    SteeredForecaster,
    evaluate,
    future_calendar,
    make_series,
    parse_events,
)


def test_parse_events_finds_known_phrases():
    assert parse_events("Public Holiday, offices closed") == {"holiday"}
    assert parse_events("flash sale and a heat wave") == {"promotion", "heatwave"}
    assert parse_events("stock outage at depot") == {"outage"}


def test_parse_events_ignores_unknown_text():
    assert parse_events("a perfectly ordinary tuesday") == set()
    assert parse_events("") == set()


def test_estimated_effects_are_close_to_truth():
    series = make_series()
    steered = SteeredForecaster().fit(series[:300])
    for event, truth in TRUE_EFFECTS.items():
        assert event in steered.effects, event
        assert abs(steered.effects[event] - truth) < 0.20, (event, steered.effects[event])


def test_steering_beats_baseline_on_event_window():
    results = evaluate()
    assert results["steered_mae"] < 0.7 * results["baseline_mae"], results


def test_steering_does_no_harm_without_events():
    series = make_series()
    train = series[:300]
    baseline = BaselineForecaster().fit(train)
    steered = SteeredForecaster().fit(train)
    calm = future_calendar(300, 14, {})  # no notes at all
    assert steered.predict(calm) == baseline.predict(calm)


def test_future_calendar_applies_planned_event():
    series = make_series()
    steered = SteeredForecaster().fit(series[:300])
    plain = future_calendar(300, 7, {})
    promo = future_calendar(300, 7, {3: "promotion: discount campaign running"})
    assert steered.predict(promo)[3] > 1.25 * steered.predict(plain)[3]
    assert all(math.isfinite(v) for v in steered.predict(promo))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
        print(f"PASS {test.__name__}")
    print(f"{len(tests)}/{len(tests)} tests passing")
