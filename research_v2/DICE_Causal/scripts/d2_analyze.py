"""Aggregate D2 raw outputs -> D2_summary.csv + gate json."""
import glob, json, os, sys
import numpy as np, pandas as pd
from statsmodels.stats.proportion import proportion_confint
d = os.path.abspath(sys.argv[1]); df = pd.concat(pd.read_csv(f) for f in glob.glob(os.path.join(d, "**", "d2_raw_*.csv.gz"), recursive=True))
df["rej"] = df.p < 0.05; df["rej_single"] = df.p_single_split < 0.05
g = df.groupby(["regime", "cond_set", "method", "truth"]).agg(k=("rej", "sum"), m=("rej", "size"), single=("rej_single", "mean"), reps=("rep", "nunique")).reset_index()
g["rate"] = g.k / g.m; ci = [proportion_confint(k, m, method="wilson") for k, m in zip(g.k, g.m)]
g["lo"], g["hi"] = [c[0] for c in ci], [c[1] for c in ci]; g.to_csv(os.path.join(d, "D2_summary.csv"), index=False)
key = df[df.pair.isin(["X3-X4", "X1-Z"])].groupby(["regime", "cond_set", "method", "pair"]).rej.mean().unstack(); key.to_csv(os.path.join(d, "D2_trap_pairs.csv"))
# per-null-pair max rate (worst pair) for oracle dsi_flex
o = df[(df.cond_set == "oracle_parents") & (df.truth == "not_direct")]
worst = o.groupby(["regime", "method", "pair"]).rej.mean().groupby(level=[0, 1]).max().unstack()
worst.to_csv(os.path.join(d, "D2_worst_null_pair_rate.csv"))
null = g[(g.cond_set == "oracle_parents") & (g.method == "dsi_flex") & (g.truth == "not_direct")]
pw = g[(g.cond_set == "oracle_parents") & (g.method == "dsi_flex") & (g.truth == "direct")]
gate = {"typeI_oracle_dsi_flex_by_regime": dict(zip(null.regime, null.rate.round(4))),
        "typeI_wilson_hi": dict(zip(null.regime, null.hi.round(4))),
        "power_oracle_dsi_flex": dict(zip(pw.regime, pw.rate.round(4))),
        "worst_single_null_pair_rate": worst.get("dsi_flex", pd.Series(dtype=float)).round(3).to_dict()}
gate["typeI_oracle_dsi_flex_wilson_lo"] = dict(zip(null.regime, null.lo.round(4)))
gate["typeI_valid_all_regimes(<=0.05 nominal, wilson_lo<=0.05)"] = bool((null.lo <= 0.05).all())
# rev2 preregistered gate (outputs/D2_rev2/PREREGISTRATION.md)
c1 = bool((null.lo <= 0.05).all() and (null.rate <= 0.07).all())
wf = worst.get("dsi_flex", pd.Series(dtype=float)); c2 = bool((wf <= 0.12).all())
c3 = bool(len(pw) > 0 and (pw.rate >= 0.8).all())
excess = float((null.rate - 0.05).max())
gate["prereg_rev2"] = {"c1_typeI": c1, "c2_worst_pair": c2, "c3_power": c3, "max_excess_over_0.05": round(excess, 4),
                       "decision": "PASS" if (c1 and c2 and c3) else ("INCONCLUSIVE" if (c3 and excess <= 0.03) else "FAIL")}
json.dump(gate, open(os.path.join(d, "D2_gate_numbers.json"), "w"), indent=1)
print(g.round(3).to_string(index=False)); print(key.round(3).to_string()); print(worst.round(3).to_string()); print(json.dumps(gate, indent=1))
