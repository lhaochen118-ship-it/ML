"""Summarise D2-bis and apply the pre-registered gate (run from D2bis/)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kstest
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "D2bis_config.json").read_text()); PRIM = CFG["primary_method"]["name"]
d = pd.read_csv(HERE / "results/D2bis_raw.csv", keep_default_na=False)
d["reject"] = d.p < CFG["alpha"]


def summ(g):
    k, n = int(g.reject.sum()), len(g); lo, hi = proportion_confint(k, n, method="wilson")
    nul = str(g.name[-1]).startswith("null")
    return pd.Series(dict(reps=n, rejections=k, rate=k / n, wilson_lo=lo, wilson_hi=hi, mean_z=g.stat.mean(), sd_z=g.stat.std(),
                          ks_uniform_p=kstest(g.p, "uniform").pvalue if nul else np.nan))


S = d.groupby(["kind", "scenario", "n", "beta", "method", "pair", "truth"]).apply(summ, include_groups=False).reset_index()
S.to_csv(HERE / "results/D2bis_summary.csv", index=False)

m = d[(d.kind == "main") & (d.method == PRIM)]
nul = m[(m.beta == 0)]
pair_rates = nul.groupby(["scenario", "pair"]).reject.mean()
pooled = nul.reject.mean()
type_I = dict(pass_=bool((pair_rates <= 0.075).all() and pooled <= 0.06), max_pair_rate=float(pair_rates.max()),
              worst=list(pair_rates.idxmax()), pooled=float(pooled),
              pair_rates={f"{a} {b}": float(v) for (a, b), v in pair_rates.items()})
cal = {}
for s, g in nul.groupby("scenario"):
    r = {a: float((g.p < a).mean()) for a in (0.01, 0.05, 0.10)}
    cal[s] = dict(rates=r, ks_p=float(kstest(g.p, "uniform").pvalue), pass_=bool(r[0.01] <= .02 and r[0.05] <= .065 and r[0.10] <= .12))
power = {s: float(g.reject.mean()) for s, g in m[(m.beta > 0) & (m.pair == "X1-X2")].groupby("scenario")}
pw_pass = power["S1_linear"] >= .5 and power["S2_nonlinear"] >= .5
# D2's original per-pair rule, reported for transparency (mis-specified; see config)
d2_rule = bool(all(proportion_confint(int(k), int(n), method="wilson")[1] <= 0.08
                   for k, n in nul.groupby(["scenario", "pair"]).reject.agg(["sum", "count"]).values) and pooled <= 0.065)
var = {}
for meth, g in d[(d.kind == "main") & (d.beta == 0)].groupby("method"):
    var[meth] = dict(pooled=float(g.reject.mean()), max_pair=float(g.groupby(["scenario", "pair"]).reject.mean().max()))
sec = {f"{r.kind} {r.scenario} n={r.n} beta={r.beta} {r.method} {r.pair}": float(r.rate) for r in S[S.kind != "main"].itertuples()}
gate = dict(type_I=type_I, calibration=dict(pass_=all(v["pass_"] for v in cal.values()), by_scenario=cal),
            power=dict(pass_=bool(pw_pass), by_scenario=power), D2_original_rule_would_pass=d2_rule,
            variants_null=var, secondary=sec,
            decision="PASS" if (type_I["pass_"] and all(v["pass_"] for v in cal.values()) and pw_pass) else "FAIL")
(HERE / "D2bis_gate.json").write_text(json.dumps(gate, indent=2)); print(json.dumps(gate, indent=1))
