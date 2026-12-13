"""D2 simulation: calibration and power of the cross-fitted structural interaction test, with baselines.

Run from research_v2/DICE_Causal/D2:
    OMP_NUM_THREADS=1 python3 run_d2.py --workers 4 --out results
Config and pre-registered gate: D2_config.json.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from dice_causal import ols_product_test, pair_interaction_test  # noqa: E402

CFG = json.loads((HERE / "D2_config.json").read_text())
N = CFG["n"]
SCEN = ["S1_linear", "S2_nonlinear", "S3_heteroskedastic", "S4_correlated_nonlinear_additive", "S5_child_of_Y"]


def simulate(scenario, beta, seed, n=N):
    rng = np.random.default_rng(seed)
    x1, x2, z, x3 = rng.normal(size=(4, n))
    if scenario.startswith("S4"):
        x2 = 0.8 * x1 + 0.6 * x2
    m = x1 * z + 0.7 * rng.normal(size=n)
    e = rng.normal(size=n)
    if scenario.startswith("S2"):
        y = np.sin(1.5 * m) + 0.5 * x1 ** 2 + np.tanh(2 * x2) + beta * x1 * x2 + e
    elif scenario.startswith("S3"):
        y = m + x1 + x2 + beta * x1 * x2 + (0.5 + 0.5 * np.abs(x1 * x2)) * e
    elif scenario.startswith("S4"):
        y = m + x1 ** 2 + x2 ** 2 + beta * x1 * x2 + e
    else:
        y = m + x1 + x2 + beta * x1 * x2 + e
    V = dict(X1=x1, X2=x2, Z=z, X3=x3, M=m)
    if scenario.startswith("S5"):
        V["C"] = x3 * y + 0.5 * rng.normal(size=n)
    return V, y


def tests_for(scenario, with_baselines):
    """(method, pair_i, pair_j, conditioning set or 'ALL'/'ALL-M', truth_label)."""
    out = [("structural_ML", "X1", "X2", ["M"], "direct_if_beta"),
           ("structural_ML", "M", "X1", ["X2"], "null"),
           ("structural_ML", "M", "X2", ["X1"], "null")]
    if with_baselines:
        out += [("structural_OLS", a, b, w, t) for _, a, b, w, t in out]
        out += [("fullcond_ML", "X1", "X2", "ALL", "direct_if_beta"),
                ("fullcond_ML", "X1", "Z", "ALL", "null(transitive)"),
                ("reduced_ML", "X1", "Z", "ALL-M", "null(transitive)")]
        if scenario.startswith("S5"):
            out += [("fullcond_ML", "X3", "C", "ALL", "null(descendant)"),
                    ("fullcond_ML", "X1", "X3", "ALL", "null(descendant)")]
    return out


def one_rep(args):
    scenario, beta, rep, with_baselines, scheme = args
    seed = 1_000_003 * (SCEN.index(scenario) + 1) + (0 if beta == 0 else 500_000) + rep
    V, y = simulate(scenario, beta, seed)
    rows = []
    specs = tests_for(scenario, with_baselines) if scheme == "three_way" else [("structural_ML_twofold", "X1", "X2", ["M"], "direct_if_beta")]
    for method, a, b, w, truth in specs:
        if w == "ALL":
            w = [k for k in V if k not in (a, b)]
        elif w == "ALL-M":
            w = [k for k in V if k not in (a, b, "M")]
        W = np.column_stack([V[k] for k in w]) if w else None
        t0 = time.perf_counter()
        if method == "structural_OLS":
            stat, p = ols_product_test(V[a], V[b], W, y)
        else:
            r = pair_interaction_test(V[a], V[b], W, y, seed=rep, scheme="two_fold" if method.endswith("twofold") else "three_way")
            stat, p = r.z, r.p_value
        label = ("direct" if beta != 0 else "null") if truth == "direct_if_beta" else truth
        rows.append(dict(scenario=scenario, beta=beta, rep=rep, method=method, pair=f"{a}-{b}", cond="+".join(w),
                         truth=label, stat=stat, p=p, reject=p < CFG["alpha"], sec=time.perf_counter() - t0))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    out = HERE / a.out; out.mkdir(exist_ok=True)
    R = CFG["replicates"]
    if a.quick:
        R = {k: 4 for k in R}
    jobs = []
    for s in SCEN:
        for rep in range(R["null"]):
            jobs.append((s, 0.0, rep, rep < R["baselines_per_condition"], "three_way"))
        for rep in range(R["alt"]):
            jobs.append((s, CFG["betas"]["alt"], rep, rep < R["baselines_per_condition"], "three_way"))
    for rep in range(R["two_fold_ablation"]):
        jobs.append(("S1_linear", 0.0, rep, False, "two_fold"))
    t0 = time.time(); rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(one_rep, jobs, chunksize=2)):
            rows += r
            if k % 100 == 0:
                print(f"{k}/{len(jobs)} reps, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["scenario", "beta", "method", "pair", "rep"])
    df.to_csv(out / "D2_raw.csv", index=False)
    (out / "D2_run_meta.json").write_text(json.dumps({"wall_sec": time.time() - t0, "workers": a.workers, "jobs": len(jobs),
                                                      "cpu_sec_in_tests": float(df.sec.sum())}, indent=2))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
