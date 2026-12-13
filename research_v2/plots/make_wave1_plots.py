"""Wave 1 plots (run from research_v2/)."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
P = Path(__file__).resolve().parent
d = pd.read_csv(P.parent / "DICE_Causal/D2/results/D2_summary.csv", keep_default_na=False)
d = d[(d.beta == 0) & (d.truth == "null") & d.method.isin(["structural_ML", "structural_OLS", "fullcond_ML"])]
d["lab"] = d.scenario.str.split("_").str[0] + " " + d.pair
fig, ax = plt.subplots(figsize=(9, 4.2))
meths = ["structural_ML", "structural_OLS", "fullcond_ML"]; cols = ["#2a6f97", "#c9a227", "#8c8c8c"]
labs = sorted(d.lab.unique()); x = np.arange(len(labs))
for k, (mth, c) in enumerate(zip(meths, cols)):
    s = d[d.method == mth].set_index("lab").reindex(labs)
    ax.errorbar(x + (k - 1) * 0.25, s.rate, yerr=[s.rate - s.wilson_lo, s.wilson_hi - s.rate], fmt="o", ms=4, color=c, label=mth, capsize=2)
ax.axhline(0.05, color="k", lw=0.8); ax.axhline(0.08, color="k", lw=0.8, ls="--")
ax.set_xticks(x); ax.set_xticklabels(labs, rotation=60, ha="right", fontsize=8); ax.set_ylim(0, 0.6)
ax.set_ylabel("rejection rate under null (α = 0.05)"); ax.set_title("D2: size of structural-null tests (Wilson 95% CI); dashed = gate 0.08; OLS off-scale points clipped")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(P / "D2_null_rejection.png", dpi=150)

g = pd.read_csv(P.parent / "DICE_Causal/D2/diagnostics/diagnose_typeI_summary.csv")
fig, ax = plt.subplots(figsize=(6.5, 3.5)); cases = list(g.case.unique()); vs = ["current", "linear_first", "oracle_m0"]
for k, (v, c) in enumerate(zip(vs, ["#2a6f97", "#c9a227", "#3a7d44"])):
    s = g[g.variant == v].set_index("case").reindex(cases)
    ax.bar(np.arange(len(cases)) + (k - 1) * 0.27, s.reject, width=0.27, color=c, label=v)
ax.axhline(0.05, color="k", lw=0.8); ax.set_xticks(range(len(cases))); ax.set_xticklabels([c.split("_")[0] + " " + c.split()[-1] for c in cases])
ax.set_ylabel("null rejection (60 reps)"); ax.set_title("D2 diagnosis: oracle m0 restores size"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(P / "D2_diagnosis.png", dpi=150); print("ok")
