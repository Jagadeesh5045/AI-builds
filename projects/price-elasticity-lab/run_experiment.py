"""Run the full elasticity study and write outputs/report.md + CSVs."""
from __future__ import annotations
import csv, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from price_elasticity.data import generate, TRUE_ELASTICITY, BASE_PRICE, BASE_DEMAND
from price_elasticity.models import elasticity, bootstrap_ci, revenue_optimal_price

def main(outdir="outputs"):
    os.makedirs(outdir, exist_ok=True)
    ds = generate()
    rows = []
    lines = ["# Price Elasticity Lab: results", "",
             "Seeded retail demand, 104 weeks x 3 categories (312 rows). Ground truth is known by construction, so each estimator can be scored against it. Promotions lift demand and coincide with discounts, which is the confounder.", "",
             "| Category | True | Naive (price only) | Controlled (promo + season) | Bootstrap 95% CI | Naive error | Controlled error |",
             "|---|---:|---:|---:|---|---:|---:|"]
    for cat, truth in TRUE_ELASTICITY.items():
        m = ds.category == cat
        naive, _ = elasticity(ds.log_price[m], ds.log_qty[m], controlled=False)
        ctrl, se = elasticity(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m], True)
        lo, hi, bse = bootstrap_ci(ds.log_price[m], ds.log_qty[m], ds.promo[m], ds.week[m])
        best_p, best_r = revenue_optimal_price(BASE_PRICE[cat], BASE_DEMAND[cat], ctrl)
        rows.append(dict(category=cat, true_elasticity=truth, naive=round(naive,3),
                         controlled=round(ctrl,3), se=round(se,3), ci_lo=round(lo,3), ci_hi=round(hi,3),
                         revenue_grid_best_price=round(best_p,2), revenue_grid_best_revenue=round(best_r,2)))
        lines.append(f"| {cat} | {truth:.2f} | {naive:.3f} | {ctrl:.3f} | [{lo:.3f}, {hi:.3f}] | {abs(naive-truth):.3f} | {abs(ctrl-truth):.3f} |")
    naive_err = np.mean([abs(r["naive"]-r["true_elasticity"]) for r in rows])
    ctrl_err = np.mean([abs(r["controlled"]-r["true_elasticity"]) for r in rows])
    lines += ["", f"Mean absolute error: naive {naive_err:.3f}, controlled {ctrl_err:.3f}. Controlling for promotion cuts the error by {(1-ctrl_err/max(naive_err,1e-9))*100:.1f}%.",
              "", "## Reading this honestly",
              "- The naive estimate is not a small miss. It blends the discount effect with the promotion lift, so it overstates how strongly quantity responds to price alone, by more than a full elasticity point in every category here.",
              "- Bootstrap intervals are percentile intervals from 400 resamples per category, resampling weeks within a category.",
              "- The revenue grid is a bounded what-if (60% to 160% of base price) under constant elasticity. It is not a pricing recommendation: with no cost or margin in the model, an inelastic category mechanically favours the top of the grid.",
              "- Real pricing work needs observed cost, competitor response and guardrails against extrapolating elasticity far outside observed prices."]
    with open(os.path.join(outdir, "elasticity_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write("\n".join(lines)+"\n")
    print("\n".join(lines))
    return rows

if __name__ == "__main__":
    main()
