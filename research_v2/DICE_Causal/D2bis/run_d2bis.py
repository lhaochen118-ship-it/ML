"""D2-bis simulation (run from research_v2/DICE_Causal/D2bis):
    OMP_NUM_THREADS=1 python3 run_d2bis.py --workers 4 --out results
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "D2"))
from dice_causal.orthogonal import sieve_orth_multi  # noqa: E402
from run_d2 import SCEN, simulate  # noqa: E402

CFG = json.loads((HERE / "D2bis_config.json").read_text())
VARIANTS = {CFG["primary_method"]["name"]: {k: v for k, v in CFG["primary_method"].items() if k != "name"}}
VARIANTS.update({k: {a: b for a, b in v.items() if a != "note"} for k, v in CFG["secondary_variants"].items()})
STRUCT = [("X1", "X2", ["M"]), ("M", "X1", ["X2"]), ("M", "X2", ["X1"])]


def true_m(s, V, beta):
    x1, x2, m = V["X1"], V["X2"], V["M"]
    if s.startswith("S2"):
        f = np.sin(1.5 * m) + 0.5 * x1 ** 2 + np.tanh(2 * x2)
    elif s.startswith("S4"):
        f = m + x1 ** 2 + x2 ** 2
    else:
        f = m + x1 + x2
    return f + beta * x1 * x2


def one(args):
    s, beta, rep, n, kind = args
    if kind == "main":
        seed = 20_000_000 + 1_000_003 * SCEN.index(s) + (500_000 if beta else 0) + rep
    else:
        seed = 30_000_000 + (500_000 if beta else 0) + rep
    V, y = simulate(s, beta, seed, n=n)
    orc = true_m(s, V, 0.0)   # oracle m0 = the null-class part of m (exact under H0; under H1 it removes the additive part)
    rows = []
    pairs = STRUCT if kind == "main" else STRUCT[:1]
    variants = VARIANTS if kind == "main" else {CFG["primary_method"]["name"]: VARIANTS[CFG["primary_method"]["name"]]}
    for a, b, w in pairs:
        t0 = time.perf_counter()
        res = sieve_orth_multi(V[a], V[b], np.column_stack([V[k] for k in w]), y, seed=rep, variants=variants, m0_oracle=orc)
        sec = time.perf_counter() - t0
        truth = ("direct" if beta else "null") if (a, b) == ("X1", "X2") else "null"
        for meth, r in res.items():
            rows.append(dict(kind=kind, scenario=s, n=n, beta=beta, rep=rep, method=meth, pair=f"{a}-{b}", cond="+".join(w),
                             truth=truth, stat=r.z, p=r.p_value, reject=r.p_value < CFG["alpha"], sec=sec))
    if kind == "main" and s.startswith("S5") and rep < CFG["reps"]["fullcond_S5"]:
        for a, b, truth in [("X3", "C", "null(descendant)"), ("X1", "X2", "direct" if beta else "null")]:
            w = [k for k in V if k not in (a, b)]
            r = sieve_orth_multi(V[a], V[b], np.column_stack([V[k] for k in w]), y, seed=rep, variants={"fullcond_k4": {"n_basis": 4}})["fullcond_k4"]
            rows.append(dict(kind="fullcond", scenario=s, n=n, beta=beta, rep=rep, method="fullcond_orth_k4", pair=f"{a}-{b}",
                             cond="+".join(w), truth=truth, stat=r.z, p=r.p_value, reject=r.p_value < CFG["alpha"], sec=np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--out", default="results")
    ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    R = CFG["reps"]; q = 3 if a.quick else None
    jobs = [(s, 0.0, r, CFG["n"], "main") for s in SCEN for r in range(q or R["null"])]
    jobs += [(s, 0.2, r, CFG["n"], "main") for s in SCEN for r in range(q or R["alt"])]
    jobs += [(SCEN[3], b, r, 8000, "nscale") for b in (0.0, 0.2) for r in range(q or R["n_scaling_S4"])]
    jobs.sort(key=lambda j: -j[3])  # large-n first for load balance
    out = HERE / a.out; out.mkdir(exist_ok=True); t0 = time.time(); rows = []
    with Pool(a.workers) as p:
        for i, rs in enumerate(p.imap_unordered(one, jobs, chunksize=1)):
            rows += rs
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows).sort_values(["kind", "scenario", "n", "beta", "rep", "method", "pair"])
    df.to_csv(out / ("D2bis_raw_quick.csv" if a.quick else "D2bis_raw.csv"), index=False)
    meta = dict(wall_sec=time.time() - t0, workers=a.workers, jobs=len(jobs), quick=a.quick)
    (out / ("D2bis_run_meta_quick.json" if a.quick else "D2bis_run_meta.json")).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
