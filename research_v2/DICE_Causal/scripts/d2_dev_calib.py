"""D2 rev2 development: type-I calibration of estimator variants on DEV seeds (disjoint from D2 seeds 20261213+).
Usage: python d2_dev_calib.py --variants v0,v1,v2 --regimes null_linear,null_nonlinear --reps 40 --out dir"""
import argparse, os, sys, itertools, time
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dice_causal.scm import generate, PARENTS, NAMES
from dice_causal.estimator import DSITester
import dice_causal.learners as L

DEV_SEED = 777000
VARIANTS = {"v0": dict(learner="lgbm", k_oof=2), "v1": dict(learner="lgbm", k_oof=5),
            "v2": dict(learner="lgbm_lin", k_oof=5), "v3": dict(learner="lgbm_lin", k_oof=5, big=True),
            "v4": dict(learner="lgbm", scheme="split3"), "v5": dict(learner="lgbm", scheme="split3", big=True),
            "v6": dict(learner="lgbm_lin", scheme="split3", big=True)}
BASE_LGB = dict(L.LGB); BIG = dict(n_estimators=500, learning_rate=0.03, num_leaves=7, min_child_samples=10)


def one(args):
    var, regime, rep, n = args
    cfg = dict(VARIANTS[var]); big = cfg.pop("big", False)
    L.LGB.clear(); L.LGB.update(BASE_LGB)
    if big:
        L.LGB.update(BIG)
    X, y = generate(regime, n, DEV_SEED + 1000 * rep)
    t = DSITester(X, y, PARENTS, seed=DEV_SEED + rep, **cfg); out = []
    for a, b in itertools.combinations(PARENTS, 2):
        r = t.test(a, b, "flex"); out.append(dict(variant=var, regime=regime, rep=rep, n=n,
                                                  pair=f"{NAMES[a]}-{NAMES[b]}", **r))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--variants", default="v0,v1,v2")
    ap.add_argument("--regimes", default="null_linear,null_nonlinear,direct_linear,direct_nonlinear"); ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="."); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    jobs = [(v, r, k, a.n) for v in a.variants.split(",") for r in a.regimes.split(",") for k in range(a.reps)]
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(a.procs) as ex:
        for res in ex.map(one, jobs):
            rows += res
    d = pd.DataFrame(rows); tag = f"{a.variants.replace(',', '')}_{a.n}"
    d.to_csv(os.path.join(a.out, f"d2dev_{tag}.csv"), index=False)
    d["rej"] = d.p < 0.05
    print(d.groupby(["variant", "regime"]).rej.mean().unstack().round(3))
    zc = [c for c in ["z1", "z2", "z3"] if c in d]
    print(d.groupby(["variant", "regime"])[zc].agg(["mean", "std"]).round(2))
    print(d.groupby(["variant", "regime", "pair"]).rej.mean().unstack(1).round(2))
    print("secs", round(time.time() - t0))
