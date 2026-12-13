"""D2 — cross-fitted structural interaction estimator: type-I, power, conditioning-set comparison.
Usage: python DICE_Causal/scripts/d2_run.py --regimes all --reps 100 --n 2000 --out DICE_Causal/outputs/D2"""
import argparse, itertools, os, sys, time
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from dice_causal.estimator import DSITester, ols_pairwise_pvalues, configure
from dice_causal import scm
from common.runmeta import RunRecorder

SETS = {"oracle_parents": scm.PARENTS, "full_with_descendant": list(range(7)), "mediator_omitted": [0, 1, 2, 3, 4]}
BASE_SEED = 20261213


def one(args):
    regime, rep, n, preset = args
    kw = configure(preset)
    seed = BASE_SEED + 1000 * scm.REGIMES.index(regime) + rep
    X, y = scm.generate(regime, n, seed)
    rows = []
    for sname, S in SETS.items():
        pairs = list(itertools.combinations(S, 2))
        t = DSITester(X, y, S, seed=seed, **kw)
        ols = ols_pairwise_pvalues(X, y, S, pairs)
        kinds = ["flex", "product"] if sname == "oracle_parents" else ["flex"]
        for pr in pairs:
            base = dict(regime=regime, rep=rep, n=n, cond_set=sname, pair=f"{scm.NAMES[pr[0]]}-{scm.NAMES[pr[1]]}",
                        truth=scm.truth(regime, pr))
            for k in kinds:
                r = t.test(*pr, kind=k)
                rows.append(dict(base, method=f"dsi_{k}", p=r["p"], p_single_split=r["p_split1"], z1=r["z1"], z2=r["z2"],
                                 z3=r.get("z3", np.nan), preset=preset))
            rows.append(dict(base, method="ols_pairwise_hc3", p=ols[pr], p_single_split=np.nan, z1=np.nan, z2=np.nan, z3=np.nan, preset=preset))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="all"); ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--rep0", type=int, default=0); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "D2")); ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--preset", default="rev2", choices=["v1", "rev2"])
    a = ap.parse_args()
    regs = scm.REGIMES if a.regimes == "all" else a.regimes.split(",")
    os.makedirs(a.out, exist_ok=True); tag = "_".join(regs) if a.regimes != "all" else "all"
    with RunRecorder(f"D2_{tag}_r{a.rep0}-{a.rep0 + a.reps}", a.out, seed=BASE_SEED, extra=dict(n=a.n, reps=a.reps, regimes=regs, preset=a.preset)):
        jobs = [(r, k, a.n, a.preset) for r in regs for k in range(a.rep0, a.rep0 + a.reps)]
        t0 = time.time(); rows = []
        with Pool(a.procs) as pool:
            for i, rr in enumerate(pool.imap_unordered(one, jobs)):
                rows += rr
                if i % 20 == 0: print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"d2_raw_{tag}_r{a.rep0}.csv.gz"), index=False)
        print("done", len(rows), "rows", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
