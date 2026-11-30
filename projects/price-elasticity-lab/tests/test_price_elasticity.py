import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from price_elasticity.data import generate, TRUE_ELASTICITY
from price_elasticity.models import elasticity, bootstrap_ci, ols

def test_ols_recovers_line():
    x = np.linspace(0, 10, 50); y = 2 + 3*x
    beta, _ = ols(np.column_stack([np.ones_like(x), x]), y)
    assert abs(beta[0]-2) < 1e-8 and abs(beta[1]-3) < 1e-8

def test_dataset_shape():
    ds = generate()
    assert len(ds.qty) == 312 and set(ds.category) == set(TRUE_ELASTICITY)

def test_controlled_beats_naive_on_average():
    ds = generate(); ne, ce = [], []
    for cat, truth in TRUE_ELASTICITY.items():
        m = ds.category == cat
        n, _ = elasticity(ds.log_price[m], ds.log_qty[m], controlled=False)
        c, _ = elasticity(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m], True)
        ne.append(abs(n-truth)); ce.append(abs(c-truth))
    assert np.mean(ce) < np.mean(ne)

def test_controlled_within_tolerance_each_category():
    ds = generate()
    for cat, truth in TRUE_ELASTICITY.items():
        m = ds.category == cat
        c, _ = elasticity(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m], True)
        assert abs(c-truth) < 0.45, (cat, c, truth)

def test_bootstrap_ci_contains_controlled_estimate():
    ds = generate(); m = ds.category == "snacks"
    c, _ = elasticity(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m], True)
    lo, hi, sd = bootstrap_ci(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m], n_boot=200)
    assert lo < c < hi and sd > 0

def test_all_elasticities_negative():
    ds = generate()
    for cat in TRUE_ELASTICITY:
        m = ds.category == cat
        c, _ = elasticity(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m], True)
        assert c < 0
