"""Summarise D1 rerun CSVs: rejection rates, Wilson CIs, KS uniformity of null p-values."""
import pandas as pd
from scipy.stats import kstest
from statsmodels.stats.proportion import proportion_confint
T = [("reduced_transitive_X1Z", "p_reduced_x1_z"), ("structural_transitive_X1Z", "p_structural_x1_z"), ("structural_direct_X1X2", "p_structural_x1_x2")]
def rates(g):
    out = []
    for lab, c in T:
        k = int((g[c] < 0.05).sum()); lo, hi = proportion_confint(k, len(g), method="wilson")
        out.append(dict(test=lab, rejections=k, replicates=len(g), rate=k / len(g), wilson_lo=lo, wilson_hi=hi, ks_uniform_p=kstest(g[c], "uniform").pvalue))
    return out
d = pd.read_csv("rerun/rerun_n1200_r500.csv")
pd.DataFrame([dict(regime=r, **x) for r, g in d.groupby("regime") for x in rates(g)]).to_csv("rerun/rerun_summary_n1200.csv", index=False)
rows = []
for n in [300, 600, 1200]:
    d = pd.read_csv(f"rerun/rerun_n{n}_r150.csv")
    for r, g in d.groupby("regime"):
        rows += [dict(n=n, regime=r, **x) for x in rates(g)]
pd.DataFrame(rows).to_csv("rerun/rerun_sample_size_summary.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string(index=False))
