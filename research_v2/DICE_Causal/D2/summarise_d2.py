"""Summarise D2 raw results and evaluate the pre-registered gate (D2_config.json). Run from D2/."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kstest
from statsmodels.stats.proportion import proportion_confint

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "D2_config.json").read_text())
d = pd.read_csv(HERE / "results" / "D2_raw.csv", keep_default_na=False)  # "null" is a label, not NaN
rows = []
for (s, b, m, pr, t), g in d.groupby(["scenario", "beta", "method", "pair", "truth"]):
    k = int(g.reject.sum()); lo, hi = proportion_confint(k, len(g), method="wilson")
    ks = kstest(g.p, "uniform").pvalue if t.startswith("null") else np.nan
    rows.append(dict(scenario=s, beta=b, method=m, pair=pr, truth=t, n=len(g), rejections=k, rate=k / len(g), wilson_lo=lo, wilson_hi=hi, ks_uniform_p=ks))
S = pd.DataFrame(rows); S.to_csv(HERE / "results" / "D2_summary.csv", index=False)
st = S[S.method == "structural_ML"]
nul = st[st.truth == "null"]
pooled = d[(d.method == "structural_ML") & (d.truth == "null")]
typeI_each = bool((nul.wilson_hi <= 0.08).all())
typeI_pooled = float(pooled.reject.mean())
ks_by = {s: float(kstest(g.p, "uniform").pvalue) for s, g in pooled.groupby("scenario")}
power = {s: float(st[(st.scenario == s) & (st.truth == "direct")].rate.iloc[0]) for s in st.scenario.unique()}
gate = dict(
    type_I=dict(pass_=typeI_each and typeI_pooled <= 0.065, every_null_pair_wilson_hi_le_0_08=typeI_each, pooled_rate=typeI_pooled,
                worst=nul.sort_values("wilson_hi").iloc[-1][["scenario", "pair", "rate", "wilson_hi"]].to_dict()),
    calibration=dict(pass_=all(v >= 0.01 for v in ks_by.values()), ks_p_by_scenario=ks_by),
    power=dict(pass_=power["S1_linear"] >= 0.5 and power["S2_nonlinear"] >= 0.5, direct_pair_power_beta_0_2=power))
gate["decision"] = "PASS" if all(gate[k]["pass_"] for k in ["type_I", "calibration", "power"]) else "FAIL"
(HERE / "D2_gate.json").write_text(json.dumps(gate, indent=2, default=float))
pd.set_option("display.width", 250)
print(S.drop(columns=["wilson_lo"]).round(3).to_string(index=False)); print(json.dumps(gate, indent=2, default=float))
