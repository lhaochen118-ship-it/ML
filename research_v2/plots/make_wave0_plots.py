"""Wave 0 plots, generated only from raw result CSVs. Run from research_v2/."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
R = Path(__file__).resolve().parents[1]; OUT = R / "plots"

# D1: QQ plot of null p-values vs Uniform(0,1)
d = pd.read_csv(R / "DICE_Causal/D1/rerun/rerun_n1200_r500.csv")
fig, ax = plt.subplots(figsize=(5, 5))
for reg, col, lab in [("mediated", "p_structural_x1_z", "mediated: structural X1-Z"), ("mixed", "p_structural_x1_z", "mixed: structural X1-Z"),
                      ("mediated", "p_structural_x1_x2", "mediated: structural X1-X2")]:
    p = np.sort(d[d.regime == reg][col].values); u = (np.arange(1, len(p) + 1) - .5) / len(p)
    ax.plot(u, p, lw=1.5, label=lab)
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Uniform(0,1)")
ax.set(xlabel="Uniform quantile", ylabel="Observed null p-value", title="D1: null p-value calibration (n=1200, 500 reps)")
ax.legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(OUT / "D1_null_pvalue_qq.png", dpi=150)

# D0: rejection rates full-conditional vs structural
s = pd.read_csv(R / "DICE_Causal/D0/D0_discriminating_check_summary.csv").dropna(subset=["rate"])
fig, ax = plt.subplots(figsize=(7, 3.6)); lab = s.regime + " | " + s.test
y = np.arange(len(s)); ax.barh(y, s.rate, color=["#4C78A8" if "structural" in t else "#E45756" for t in s.test])
ax.errorbar(s.rate, y, xerr=[s.rate - s.wilson_lo, s.wilson_hi - s.rate], fmt="none", ecolor="k", lw=1)
ax.axvline(.05, color="gray", ls=":"); ax.set_yticks(y, lab, fontsize=7); ax.invert_yaxis()
ax.set(xlabel="Rejection rate (Wilson 95% CI)", title="D0: full-conditional (red) vs structural (blue)"); fig.tight_layout()
fig.savefig(OUT / "D0_full_vs_structural.png", dpi=150)

# G0: mean Brier with 95% CI per scenario/method (100 untouched seeds)
g = pd.read_csv(R / "GCMR_Legacy/G0/results/G0_summary_ext100.csv")
meths = ["source", "GCMR", "naive_bayes", "max_entropy_brier", "BBSE", "cell_oracle_REFERENCE"]
scen = ["iid", "coupling_shift", "mild_moment_shift", "label_flip"]
fig, ax = plt.subplots(figsize=(8, 3.8)); w = .13
for k, m in enumerate(meths):
    sub = g[g.method == m].set_index("scenario").loc[scen]
    x = np.arange(len(scen)) + (k - 2.5) * w
    ax.bar(x, sub.brier_mean, w, label=m, yerr=[sub.brier_mean - sub.brier_ci95_lo, sub.brier_ci95_hi - sub.brier_mean], capsize=2)
ax.set_xticks(range(len(scen)), scen); ax.set(ylabel="Target Brier (lower is better)", title="G0: GCMR vs simple baselines (100 untouched seeds)")
ax.legend(frameon=False, fontsize=7, ncol=3); fig.tight_layout(); fig.savefig(OUT / "G0_brier_by_scenario.png", dpi=150)
print("plots written to", OUT)
