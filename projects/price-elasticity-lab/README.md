# price-elasticity-lab

Estimating price elasticity of demand without fooling yourself: a Data Scientist project on confounding, log-log regression and bootstrap uncertainty.

## Problem

A retailer wants to know what happens to sales if prices move. The obvious analysis, regress log quantity on log price, gives a clean number that is badly wrong when promotions are in the data, because promoted weeks have both lower prices and higher demand for a second reason (the promotion itself). Acting on the naive number means mispricing every category.

## Real-world use case

Category managers and pricing analysts run exactly this estimation before price changes, promotion planning and range reviews. The deliverable they need is not a single elasticity, it is an elasticity per category, with an interval, and a clear statement of what was controlled for and what the estimate cannot support.

## Approach

- Seeded demand data with known ground truth: 104 weeks across 3 categories (312 rows). Staples are inelastic (true -0.9), snacks elastic (-1.7), premium most elastic (-2.4). Promotions lift log quantity by 0.45 and coincide with 12 to 28 percent discounts, creating the confounder on purpose so estimators can be scored.
- Naive estimator: log-log OLS of quantity on price only.
- Controlled estimator: log-log OLS plus promotion and seasonal (sine/cosine) terms, fitted with NumPy least squares and analytic standard errors.
- Uncertainty: 400-resample percentile bootstrap per category.
- Revenue what-if: a bounded grid (60% to 160% of base price) under constant elasticity, reported with its limits, not as a recommendation.

## Results (real run, seed 42)

| Category | True | Naive | Controlled | Bootstrap 95% CI |
|---|---:|---:|---:|---|
| staples | -0.90 | -2.329 | -0.811 | [-1.095, -0.514] |
| snacks | -1.70 | -3.108 | -1.613 | [-1.892, -1.347] |
| premium | -2.40 | -3.752 | -2.228 | [-2.492, -1.983] |

Mean absolute error: naive 1.396, controlled 0.116. Controlling for promotion cuts the error by 91.7 percent. Full generated output is in `outputs/report.md` after a run.

## Honest limits

Constant elasticity is a local approximation. These are simulated data built to expose one confounder; real transaction data adds stockouts, competitor pricing, assortment change and price endogeneity that controls alone may not fix (instruments or experiments are the stronger designs). No cost data is modelled, so no profit-optimal price is claimed.

## How to run

```bash
pip install -r requirements.txt
python run_experiment.py
python -m pytest tests -q   # 6 tests
```

Outputs land in `outputs/report.md` and `outputs/elasticity_results.csv`.

## Tech stack

Python, NumPy (OLS, bootstrap), standard library csv and dataclasses. Tests cover OLS recovery, estimator bias, per-category tolerance and bootstrap coverage of the point estimate.

## Sample output

```
Mean absolute error: naive 1.396, controlled 0.116.
Controlling for promotion cuts the error by 91.7%.
```
