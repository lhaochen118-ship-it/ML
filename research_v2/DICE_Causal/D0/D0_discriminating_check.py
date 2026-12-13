"""D0 discriminating check: does the DICE structural estimand differ from a full-conditional
predictive interaction test (regress Y on ALL observed variables)?

Theory (D0_estimand_spec.md §4): if Y is a sink, all variables are observed and eps_Y is independent of Pa(Y), then
Y ⫫ X_rest | Pa(Y), so E[Y | X_all] = m_Y(Pa(Y)) and the two tests coincide. They differ when Y has observed
descendants (children / colliders), because E[Y | X_all] then depends on the children.

Regimes (n=1200, 500 replicates each, OLS t-tests at 0.05):
  sink     : X1,X2,Z,X3 ~ N(0,1); M = X1*Z + N(0,.7^2); Y = M + .8*X1*X2 + N(0,1)
  child    : same, plus an observed child of Y:  C = X3*Y + N(0,.5^2)
Tests:
  full-conditional predictive : OLS of Y on {X1,X2,Z,X3,M,C} + candidate products {X1X2, X1Z, X3C}
  structural (oracle Pa(Y)={M,X1,X2}) : OLS of Y on {M,X1,X2,Z} + {X1X2, X1Z}; pairs with a non-parent are
                                        "not direct" by definition and never reported.
Run: python3 D0_discriminating_check.py --replicates 500 --n 1200 --seed 20261214
"""
import argparse
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint


def trial(seed, n, regime):
    rng = np.random.default_rng(seed)
    x1, x2, z, x3 = (rng.normal(size=n) for _ in range(4))
    m = x1 * z + rng.normal(scale=.7, size=n)
    y = m + .8 * x1 * x2 + rng.normal(size=n)
    cols = dict(x1=x1, x2=x2, z=z, x3=x3, m=m, x1x2=x1 * x2, x1z=x1 * z)
    if regime == "child":
        c = x3 * y + rng.normal(scale=.5, size=n)
        cols.update(c=c, x3c=x3 * c)
    full = sm.OLS(y, sm.add_constant(pd.DataFrame(cols))).fit()
    struct = sm.OLS(y, sm.add_constant(pd.DataFrame({k: cols[k] for k in ["m", "x1", "x2", "z", "x1x2", "x1z"]}))).fit()
    r = dict(p_full_x1x2=full.pvalues["x1x2"], p_full_x1z=full.pvalues["x1z"],
             p_struct_x1x2=struct.pvalues["x1x2"], p_struct_x1z=struct.pvalues["x1z"],
             b_full_x1x2=full.params["x1x2"], b_struct_x1x2=struct.params["x1x2"])
    if regime == "child":
        r.update(p_full_x3c=full.pvalues["x3c"])
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=500); ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261214); ap.add_argument("--out", default="D0_discriminating_check")
    a = ap.parse_args()
    rows = [dict(regime=reg, rep=i, **trial(a.seed + i + (10 ** 6 if reg == "child" else 0), a.n, reg))
            for reg in ["sink", "child"] for i in range(a.replicates)]
    df = pd.DataFrame(rows); df.to_csv(f"{a.out}_raw.csv", index=False)
    summ = []
    for reg, g in df.groupby("regime", sort=False):
        for lab, col, truth in [("full-conditional X1-X2", "p_full_x1x2", "direct"), ("full-conditional X1-Z", "p_full_x1z", "transitive"),
                                ("full-conditional X3-C", "p_full_x3c", "none (C is a child of Y)"),
                                ("structural X1-X2", "p_struct_x1x2", "direct"), ("structural X1-Z", "p_struct_x1z", "transitive")]:
            if col not in g or g[col].isna().all():
                continue
            k = int((g[col] < .05).sum()); lo, hi = proportion_confint(k, len(g), method="wilson")
            summ.append(dict(regime=reg, test=lab, truth=truth, rejections=k, replicates=len(g), rate=k / len(g), wilson_lo=lo, wilson_hi=hi))
        summ.append(dict(regime=reg, test="mean beta X1X2 full / structural", truth="0.8",
                         rejections=np.nan, replicates=len(g), rate=np.nan,
                         wilson_lo=g.b_full_x1x2.mean(), wilson_hi=g.b_struct_x1x2.mean()))
    s = pd.DataFrame(summ); s.to_csv(f"{a.out}_summary.csv", index=False); print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
