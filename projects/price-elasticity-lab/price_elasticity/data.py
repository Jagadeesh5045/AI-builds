"""Seeded retail demand data with known ground-truth elasticities.

Design that creates the real-world problem:
- Each category has its own true price elasticity.
- Promotions lift demand AND tend to coincide with lower prices.
  A naive log-log regression of quantity on price alone therefore
  mixes the price effect with the promotion effect and is biased.
- Controlling for promotion (and seasonality) recovers an estimate
  much closer to the truth. That gap is the lesson of the project.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass

TRUE_ELASTICITY = {
    "staples": -0.9,    # necessities: inelastic
    "snacks": -1.7,     # discretionary: elastic
    "premium": -2.4,    # luxury-leaning: most elastic
}
BASE_PRICE = {"staples": 2.50, "snacks": 1.80, "premium": 6.00}
BASE_DEMAND = {"staples": 900.0, "snacks": 650.0, "premium": 220.0}
PROMO_LIFT = 0.45  # log-quantity lift when on promotion

@dataclass
class Dataset:
    category: np.ndarray
    log_price: np.ndarray
    log_qty: np.ndarray
    promo: np.ndarray
    week: np.ndarray
    price: np.ndarray
    qty: np.ndarray

def generate(n_weeks: int = 104, seed: int = 42) -> Dataset:
    rng = np.random.default_rng(seed)
    cats, lp, lq, promo, week, price, qty = [], [], [], [], [], [], []
    for cat, elast in TRUE_ELASTICITY.items():
        for w in range(n_weeks):
            is_promo = rng.random() < 0.28
            # Promoted weeks get a discount, so price and promo correlate.
            discount = rng.uniform(0.12, 0.28) if is_promo else 0.0
            seasonal = 0.08 * np.sin(2 * np.pi * w / 52.0)
            p = BASE_PRICE[cat] * (1 - discount) * float(np.exp(rng.normal(0, 0.05) + 0.02*np.sin(w/9.0)))
            logp = np.log(p)
            # Demand: constant-elasticity form around the base price.
            logq = (np.log(BASE_DEMAND[cat])
                    + elast * (logp - np.log(BASE_PRICE[cat]))
                    + PROMO_LIFT * (1.0 if is_promo else 0.0)
                    + seasonal + rng.normal(0, 0.09))
            q = float(np.exp(logq))
            cats.append(cat); lp.append(logp); lq.append(logq)
            promo.append(1.0 if is_promo else 0.0); week.append(w)
            price.append(p); qty.append(q)
    return Dataset(np.array(cats), np.array(lp), np.array(lq),
                   np.array(promo), np.array(week), np.array(price), np.array(qty))
