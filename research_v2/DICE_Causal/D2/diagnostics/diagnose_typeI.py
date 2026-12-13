"""D2 failure diagnosis on DIAGNOSTIC seeds (9_000_000+), disjoint from all D2 evaluation seeds.
Variants: current learner | linear_first learner | oracle m0 (true regression function) with current learner.
Cases: the two worst null pairs in D2 (S4 X1-X2 | M and S1 M-X1 | X2) plus S5 X1-X2 | M.
Run from D2/:  OMP_NUM_THREADS=1 python3 diagnostics/diagnose_typeI.py --reps 60
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.model_selection import KFold
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE.parent))
from dice_causal.estimator import _learner, additive_pair_constraints  # noqa: E402
import run_d2 as R  # noqa: E402

CASES = [("S4_correlated_nonlinear_additive", "X1", "X2", ["M"]), ("S1_linear", "M", "X1", ["X2"]), ("S5_child_of_Y", "X1", "X2", ["M"])]


def true_m(s, V):
    x1, x2, m = V["X1"], V["X2"], V["M"]
    if s.startswith("S4"):
        return m + x1 ** 2 + x2 ** 2
    return m + x1 + x2


def test(D, y, seed, kw, oracle=None):
    n = len(y); psi = np.empty(n); cst = additive_pair_constraints(D.shape[1])
    folds = [te for _, te in KFold(3, shuffle=True, random_state=seed).split(D)]
    for r in range(3):
        fd, fn, fe = folds[r], folds[(r + 1) % 3], folds[(r + 2) % 3]
        m0p = _learner(cst, seed, kw).fit(D[fd], y[fd]); m1 = _learner(None, seed + 1, kw).fit(D[fd], y[fd])
        d = lambda Z: m1.predict(Z) - m0p.predict(Z)  # noqa: E731
        m0 = None if oracle is not None else _learner(cst, seed + 2, kw).fit(D[fn], y[fn])
        proj = _learner(cst, seed + 3, kw).fit(D[fn], d(D[fn]))
        res = y[fe] - (oracle[fe] if oracle is not None else m0.predict(D[fe]))
        psi[fe] = res * (d(D[fe]) - proj.predict(D[fe]))
    z = psi.mean() / (psi.std(ddof=1) / np.sqrt(n)); return z


def one(args):
    ci, rep = args; s, a, b, w = CASES[ci]
    V, y = R.simulate(s, 0.0, 9_000_000 + 1000 * ci + rep)
    D = np.column_stack([V[a], V[b]] + [V[k] for k in w])
    return [dict(case=f"{s} {a}-{b}", rep=rep, variant=v, z=test(D, y, rep, kw, orc))
            for v, kw, orc in [("current", None, None), ("linear_first", dict(linear_first=True), None), ("oracle_m0", None, true_m(s, V))]]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=60); a = ap.parse_args()
    with Pool(4) as p:
        rows = [r for rs in p.map(one, [(c, k) for c in range(len(CASES)) for k in range(a.reps)]) for r in rs]
    df = pd.DataFrame(rows); df.to_csv(HERE / "diagnose_typeI_raw.csv", index=False)
    s = df.groupby(["case", "variant"]).z.agg(mean_z="mean", sd_z="std", reject=lambda z: (z > norm.ppf(.95)).mean()).reset_index()
    s.to_csv(HERE / "diagnose_typeI_summary.csv", index=False); print(s.round(3).to_string(index=False))
