"""Aggregate D3 raw outputs -> D3_fdr_power.csv, D3_gate_numbers.json, D3_calibration_plots/.
Usage: python d3_analyze.py <dir with **/d3_raw_*.csv>"""
import glob, json, os, sys
import numpy as np, pandas as pd
d = os.path.abspath(sys.argv[1])
df = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(d, "**", "d3_raw_*.csv"), recursive=True))
df["FDP"] = df.V / df.R.clip(lower=1); df["any_false"] = df.V > 0
df["power"] = np.where(df.n_direct > 0, df.TP / df.n_direct.clip(lower=1), np.nan)
grp = ["learner", "regime", "p", "mode", "method", "proc", "q"]
t = df.groupby(grp).agg(reps=("rep", "nunique"), FDR=("FDP", "mean"), FDR_se=("FDP", lambda x: x.std(ddof=1) / np.sqrt(len(x))),
                        P_any_false=("any_false", "mean"), power=("power", "mean"), mean_R=("R", "mean"),
                        rej_transitive=("rej_transitive", "mean"), rej_descendant=("rej_descendant", "mean"),
                        null_rate_at_05=("null_rate_at_05", "mean"), family=("family", "mean"), sec=("sec", "mean")).reset_index()
if "screen_missed_parents" in df:
    sm = df[df["mode"] == "screened"].groupby(["learner", "regime", "p"])[["screen_missed_parents", "screen_size"]].mean()
    sm.round(3).to_csv(os.path.join(d, "D3_screening_cost.csv"))
t.round(4).to_csv(os.path.join(d, "D3_fdr_power.csv"), index=False)
# gate: empirical FDR tracks target (BH, DSI) -> FDR <= q + 2*se in every cell
dsi = t[t.method.str.startswith("dsi_flex") & (t.proc == "BH")]
dsi = dsi.assign(ok=dsi.FDR <= dsi.q + 2 * dsi.FDR_se)
gate = {"dsi_BH_cells": len(dsi), "dsi_BH_cells_FDR_within_q+2se": int(dsi.ok.sum()),
        "worst_cell": dsi.assign(ex=dsi.FDR - dsi.q).sort_values("ex").iloc[-1][grp + ["FDR", "FDR_se"]].to_dict() if len(dsi) else None,
        "ols_BH_max_FDR": float(t[(t.method == "ols_pairwise_hc3") & (t.proc == "BH")].FDR.max()) if (t.method == "ols_pairwise_hc3").any() else None}
json.dump(gate, open(os.path.join(d, "D3_gate_numbers.json"), "w"), indent=1, default=str)
try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    os.makedirs(os.path.join(d, "D3_calibration_plots"), exist_ok=True)
    for (lr, mode), g in t[t.proc == "BH"].groupby(["learner", "mode"]):
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for (meth, q), h in g.groupby(["method", "q"]):
            h = h.groupby("p").agg(FDR=("FDR", "max"), power=("power", "max")).reset_index()
            ax[0].plot(h.p, h.FDR, marker="o", label=f"{meth} q={q}"); ax[1].plot(h.p, h.power, marker="o", label=f"{meth} q={q}")
        for q in (0.05, 0.10): ax[0].axhline(q, ls=":", c="grey")
        ax[0].set(xlabel="p", ylabel="empirical FDR (max over regimes)", title=f"{lr} {mode}"); ax[1].set(xlabel="p", ylabel="power (sparse_direct)")
        ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(d, "D3_calibration_plots", f"{lr}_{mode}.png"), dpi=120); plt.close(fig)
except Exception as e:
    print("plot skipped:", e)
print(t[t.q == 0.1].round(3).to_string(index=False)); print(json.dumps(gate, indent=1, default=str))
