# Text-Steered Forecasting (Chronos-3, in miniature)

**Trending:** on 6 December 2026 Amazon released Chronos-3, a 1.5B open-weight
(Apache 2.0) time-series foundation model with a 32,768-step context that can
be *steered by plain text*: alongside the numbers you can supply context such
as holidays, promotions or disruptions, and the forecast responds to it.
That is a real shift for applied forecasting, because in business data the
biggest forecast errors rarely come from the series itself. They come from
events the numbers alone cannot see coming.

This miniature isolates the steering idea with no ML dependencies, so the
mechanism is fully inspectable:

1. `make_series` builds a year of synthetic daily demand with a trend, weekly
   seasonality and known event effects (holiday x0.55, promotion x1.45,
   outage x0.30, heatwave x1.25), each event described in a free-text note.
2. `BaselineForecaster` sees numbers only: a linear trend plus weekday
   factors. It cannot anticipate events.
3. `SteeredForecaster` also reads the text. It estimates each event effect
   from history, as the median ratio of observed to baseline-predicted value
   on past days whose note mentioned that event, then applies the estimate
   to future days whose calendar note mentions it again. Effects seen fewer
   than twice are not trusted.
4. `parse_events` maps free text to canonical events and ignores unknown
   words, so messy real-world notes are safe to pass through.

## Results (seeded, deterministic)

Held-out window: the final 64 days, which contain planned events.

| Forecaster | MAE |
|---|---|
| Baseline (numbers only) | 6.10 |
| Steered (numbers + text) | 3.81 |

Estimated effects recovered from history alone: holiday 0.57 (true 0.55),
promotion 1.49 (true 1.45), outage 0.32 (true 0.30), heatwave 1.29 (true
1.25). On an event-free future calendar the steered forecast is identical to
the baseline, so steering does no harm when there is nothing to steer by.

## Run it

```bash
python3 chronos_steer.py        # prints the evaluation above
python3 test_chronos_steer.py   # 6/6 tests
```

## Honest limits

This is a mechanism demo, not a forecaster you would ship. Real Chronos-3
learns text conditioning end to end from large corpora; here the effect of
each event is a single multiplicative constant estimated by a median, events
are assumed independent, and the synthetic series is far cleaner than real
demand data. The point is the evaluation discipline: estimate the steering
effect from history, never from the future, and check both that steering
helps when events occur and that it is inert when they do not.
