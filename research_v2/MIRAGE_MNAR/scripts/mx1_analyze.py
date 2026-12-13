"""MX1 analysis: selective error at matched keep fractions; MIRAGE rankings vs confidence baselines (paired over seeds)."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "outputs", "MX1")
d = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(root, "*", "MX1", "mx1_*.csv"))])
mk = d[d.keep_name.isin(["k30", "k50", "k70", "k90", "k_at_mirage_crossing", "k_at_conformal"])]
tab = mk.pivot_table(index=["dataset", "scenario", "keep_name"], columns="method", values="sel_err", aggfunc="mean")
tab.round(4).to_csv(os.path.join(root, "MX1_sel_err_matched.csv"))
rows = []
for (ds, sc, kn), g in mk.groupby(["dataset", "scenario", "keep_name"]):
    w = g.pivot(index="seed", columns="method", values="sel_err")
    base = w[["lgbm_nan_conf", "mice_conf"]].mean().idxmin()
    for m in ["mirage_margin", "mirage_width", "mirage_mid_conf"]:
        diff = w[m] - w[base]
        rows.append(dict(dataset=ds, scenario=sc, keep=kn, mirage=m, best_baseline=base, mean_diff=diff.mean(),
                         seeds_better=int((diff < 0).sum()), n_seeds=len(diff)))
cmp = pd.DataFrame(rows); cmp.to_csv(os.path.join(root, "MX1_mirage_vs_best_baseline.csv"), index=False)
nat = d[d.keep_name.isin(["conformal_natural", "crossing_natural"])].groupby(["dataset", "scenario", "method"])[["keep_frac", "sel_err"]].mean()
nat.round(4).to_csv(os.path.join(root, "MX1_natural_rules.csv"))
s = cmp.groupby("mirage").agg(cells=("mean_diff", "size"), cells_better=("mean_diff", lambda x: int((x < 0).sum())),
                              mean_diff=("mean_diff", "mean"))
print(tab.round(3)); print(nat.round(3)); print(s)
json.dump({"cells_mirage_better_than_best_baseline": s.to_dict(orient="index")}, open(os.path.join(root, "MX1_summary.json"), "w"), indent=1, default=float)
