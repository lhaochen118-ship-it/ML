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

# ---- Wave 1b: D2 vs D2-bis null size ----
b = pd.read_csv(P.parent / "DICE_Causal/D2bis/results/D2bis_summary.csv", keep_default_na=False)
b = b[(b.kind == "main") & (b.beta == 0) & (b.method == "orth_k6_hc2")]
a = pd.read_csv(P.parent / "DICE_Causal/D2/results/D2_summary.csv", keep_default_na=False)
a = a[(a.beta == 0) & (a.method == "structural_ML") & (a.truth == "null")]
fig, ax = plt.subplots(figsize=(9, 4))
for k, (df, c, lab) in enumerate([(a, "#b5483b", "D2 (three-way, boosting projection)"), (b, "#2a6f97", "D2-bis (in-sample sieve projection)")]):
    df = df.assign(lab=df.scenario.str.split("_").str[0] + " " + df.pair).set_index("lab").sort_index()
    xx = np.arange(len(df)) + (k - 0.5) * 0.3
    ax.errorbar(xx, df.rate, yerr=[df.rate - df.wilson_lo, df.wilson_hi - df.rate], fmt="o", ms=4, color=c, label=lab, capsize=2)
ax.set_xticks(range(len(df))); ax.set_xticklabels(df.index, rotation=60, ha="right", fontsize=8)
ax.axhline(0.05, color="k", lw=0.8); ax.axhline(0.075, color="k", lw=0.8, ls="--")
ax.set_ylabel("null rejection rate (α = 0.05)"); ax.set_title("Structural null size: D2 vs D2-bis (Wilson 95% CI; dashed = D2-bis per-pair gate)")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(P / "D2bis_vs_D2_null_size.png", dpi=150); print("ok wave1b")
