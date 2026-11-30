"""OLS elasticity estimation, bootstrap intervals, revenue simulation."""
from __future__ import annotations
import numpy as np

def ols(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares via normal equations; returns (beta, standard errors)."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    resid = y - X @ beta
    dof = max(len(y) - X.shape[1], 1)
    sigma2 = float(resid @ resid) / dof
    se = np.sqrt(np.maximum(np.diag(xtx_inv) * sigma2, 0.0))
    return beta, se

def design(log_price, promo=None, week=None, controlled: bool = True):
    cols = [np.ones_like(log_price), log_price]
    if controlled:
        if promo is not None:
            cols.append(np.asarray(promo, float))
        if week is not None:
            w = np.asarray(week, float)
            cols.append(np.sin(2*np.pi*w/52.0)); cols.append(np.cos(2*np.pi*w/52.0))
    return np.column_stack(cols)

def elasticity(log_price, log_qty, promo=None, week=None, controlled=True):
    X = design(log_price, promo, week, controlled)
    beta, se = ols(X, log_qty)
    return float(beta[1]), float(se[1])

def bootstrap_ci(log_price, log_qty, promo, week, n_boot=400, seed=7, alpha=0.05):
    rng = np.random.default_rng(seed)
    n = len(log_qty); ests = []
    idx_all = np.arange(n)
    for _ in range(n_boot):
        idx = rng.choice(idx_all, size=n, replace=True)
        try:
            e, _ = elasticity(log_price[idx], log_qty[idx], promo[idx], week[idx], True)
            ests.append(e)
        except np.linalg.LinAlgError:
            continue
    lo, hi = np.quantile(ests, [alpha/2, 1-alpha/2])
    return float(lo), float(hi), float(np.std(ests))

def revenue_optimal_price(base_price: float, base_qty: float, elast: float,
                          grid=None) -> tuple[float, float]:
    """Under constant elasticity, revenue rises with price if |e|<1 and
    falls if |e|>1; report the best price on a bounded, realistic grid
    and flag that an interior optimum needs a cost/margin model."""
    if grid is None:
        grid = np.linspace(base_price*0.6, base_price*1.6, 401)
    qty = base_qty * (grid/base_price) ** elast
    rev = grid * qty
    i = int(np.argmax(rev))
    return float(grid[i]), float(rev[i])
