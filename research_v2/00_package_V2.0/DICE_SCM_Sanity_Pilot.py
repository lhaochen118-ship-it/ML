"""
DICE SCM sanity pilot.
Purpose: demonstrate that a reduced-form pairwise interaction can be induced
by a mediator, while a correctly specified structural outcome model can
separate that transitive effect from a direct interaction.

This is ONLY a low-dimensional, known-mediator sanity test.
It does NOT establish high-dimensional FDR control, causal discovery,
unknown-graph identification, or NeurIPS-level novelty.

Run:
    python DICE_SCM_Sanity_Pilot.py --replicates 500 --n 1200 --seed 20261213
Dependencies:
    numpy, pandas, statsmodels
"""
import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.proportion import proportion_confint

def trial(seed, n, regime, sigma_m=0.7, sigma_y=1.0, beta=0.8):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    z = rng.normal(size=n)
    m = x1 * z + rng.normal(scale=sigma_m, size=n)
    direct = beta * x1 * x2 if regime == "mixed" else 0.0
    y = m + direct + rng.normal(scale=sigma_y, size=n)

    x1x2, x1z = x1 * x2, x1 * z
    X_red = sm.add_constant(pd.DataFrame({
        "x1": x1, "x2": x2, "z": z, "x1x2": x1x2, "x1z": x1z
    }))
    X_struct = sm.add_constant(pd.DataFrame({
        "m": m, "x1": x1, "x2": x2, "z": z,
        "x1x2": x1x2, "x1z": x1z
    }))
    red = sm.OLS(y, X_red).fit()
    struct = sm.OLS(y, X_struct).fit()
    return {
        "p_reduced_x1_z": red.pvalues["x1z"],
        "p_structural_x1_z": struct.pvalues["x1z"],
        "p_structural_x1_x2": struct.pvalues["x1x2"],
        "beta_structural_x1_x2": struct.params["x1x2"],
        "beta_structural_x1_z": struct.params["x1z"],
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=500)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--out", default="dice_scm_pilot.csv")
    args = ap.parse_args()

    rows = []
    for regime in ["mediated", "mixed"]:
        for i in range(args.replicates):
            r = trial(args.seed + i + (100000 if regime == "mixed" else 0),
                      args.n, regime)
            rows.append({"regime": regime, "seed": i, "n": args.n, **r})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)

    for regime, g in df.groupby("regime"):
        print(f"REGIME={regime}, n={args.n}, reps={len(g)}")
        for label, col in [
            ("reduced-form transitive pair", "p_reduced_x1_z"),
            ("structural transitive pair", "p_structural_x1_z"),
            ("structural direct pair", "p_structural_x1_x2"),
        ]:
            k = int((g[col] < 0.05).sum())
            lo, hi = proportion_confint(k, len(g), method="wilson")
            print(f"  {label}: {k}/{len(g)} = {k/len(g):.3f}; "
                  f"Wilson95=[{lo:.3f}, {hi:.3f}]")

if __name__ == "__main__":
    main()
