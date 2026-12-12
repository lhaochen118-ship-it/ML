"""D3 — DICE high-correlation, support-overlap and real-data validation (Wave 2).

Generalises D2 to K-level (ordinal) features. For pair (i,j), cells (a,b) in K x K:
  direction  h_ab(z) = unweighted double-centring of m_hat(a,b,z)  (sum_a h_ab = sum_b h_ab = 0)
  score      T = mean_S2 w(z) sum_ab h_ab(z) [ m_hat(a,b,z) + 1{cell=ab}(Y - m_hat(a,b,z)) / e_ab(z) ]
  Any m additive in (a,b) at fixed z gives sum_ab h_ab m(a,b,z) = 0, so E[T | S1] = 0 under H_ij (doubly robust).
  w(z) = 1{min_ab e_ab(z) >= eps}: abstain where the K^2 product support is not covered.

Pre-registered synthetic design (p=8, K=3 ordinal via latent AR(1) Gaussian tertiles, n=5000, 30 seeds, rho in {0.3,0.6,0.9}):
  Y = 1.2 (X0-1)^2 + 0.8 X2 + 1.0 (X2-1)(X4-1) + 0.6 X5 + N(0,1);  X3 = X2 with prob 0.85 else random level (proxy).
  true pair: (2,4). Traps: (0,1) [unmodelled curvature of X0 + corr(X0,X1) -> spurious linear-by-linear product],
  (3,4) [transitive via proxy X3 of X2].
Real benchmark: California housing (8 features -> tertiles, Y = log median value), 20 random half-split repetitions,
  DICE vs full pairwise OLS selection frequency (no ground truth: stability only, no causal claim).
Spec note: a 1-seed smoke test (before any full run) showed that an ordinal-linear propensity model rejects the
  transitive pair (3,4) because P(X3|X2) is not linear in ordinal X2. Z is therefore one-hot encoded (fixed before the full run).
Run: python d3_stress.py --part synthetic|real --out ../outputs/D3
"""
import argparse, itertools, os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402
from d2_fdr_screen import bh, by, ols_t_pvals  # noqa: E402

K, Q_FDR, EPS = 3, 0.10, 0.01


def gen(n, rho, rng, p=8):
    L = np.empty((n, p)); L[:, 0] = rng.standard_normal(n)
    for k in range(1, p):
        L[:, k] = rho * L[:, k - 1] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
    X = np.digitize(L, [-0.4307, 0.4307]).astype(float)  # tertiles
    X[:, 3] = np.where(rng.random(n) < 0.85, X[:, 2], rng.integers(0, K, n))
    y = 1.2 * (X[:, 0] - 1) ** 2 + 0.8 * X[:, 2] + 1.0 * (X[:, 2] - 1) * (X[:, 4] - 1) + 0.6 * X[:, 5] + rng.standard_normal(n)
    return X, y


def fit_m(X, y, seed):
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                             subsample_freq=1, random_state=seed, verbose=-1, n_jobs=4).fit(X, y).predict


def dice_k(X1, y1, X2, y2, m_hat, i, j):
    from sklearn.linear_model import LogisticRegression
    c1 = (X1[:, i] * K + X1[:, j]).astype(int)
    oh = lambda X: np.eye(K)[np.delete(X, [i, j], 1).astype(int)].reshape(len(X), -1)  # one-hot Z (categorical)
    lr = LogisticRegression(max_iter=1000).fit(oh(X1), c1)
    E = np.full((len(X2), K * K), 1e-6)
    E[:, lr.classes_] = lr.predict_proba(oh(X2))
    Mc = np.empty((len(X2), K, K))
    for a, b in itertools.product(range(K), repeat=2):
        Xc = X2.copy(); Xc[:, i] = a; Xc[:, j] = b; Mc[:, a, b] = m_hat(Xc)
    H = Mc - Mc.mean(2, keepdims=True) - Mc.mean(1, keepdims=True) + Mc.mean((1, 2), keepdims=True)
    H = H.reshape(len(X2), -1); Mf = Mc.reshape(len(X2), -1)
    c2 = (X2[:, i] * K + X2[:, j]).astype(int); r = np.arange(len(X2))
    w = (E.min(1) >= EPS).astype(float)
    g = w * ((H * Mf).sum(1) + H[r, c2] * (y2 - Mf[r, c2]) / E[r, c2])
    sd = g.std(ddof=1)
    p = 1.0 if sd < 1e-12 else float(1 - norm.cdf(g.mean() / (sd / np.sqrt(len(g)))))
    return p, float(w.mean())


def screen(X, y, seed):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y)); s1, s2 = idx[: len(y) // 2], idx[len(y) // 2:]
    m_hat = fit_m(X[s1], y[s1], seed)
    pairs = list(itertools.combinations(range(X.shape[1]), 2))
    res = [dice_k(X[s1], y[s1], X[s2], y[s2], m_hat, i, j) for i, j in pairs]
    p_dice = [r[0] for r in res]; ov = np.array([r[1] for r in res])
    A = np.c_[X, np.stack([X[:, i] * X[:, j] for i, j in pairs], 1)]
    p_ols = ols_t_pvals(A, y, list(range(X.shape[1], X.shape[1] + len(pairs))))
    return pairs, {"dice": p_dice, "full_pairwise_ols": p_ols}, ov


def synthetic(out, seeds, n):
    rows = []
    for rho in (0.3, 0.6, 0.9):
        for s in range(seeds):
            X, y = gen(n, rho, np.random.default_rng([20261212, s, int(rho * 10)]))
            pairs, pv, ov = screen(X, y, s)
            for meth, p in pv.items():
                for proc, f in (("BH", bh), ("BY", by)):
                    rej = f(p, Q_FDR); truth = np.array([pr == (2, 4) for pr in pairs])
                    R, V = rej.sum(), (rej & ~truth).sum()
                    rows.append(dict(rho=rho, seed=s, method=meth, proc=proc, fdp=V / max(R, 1), power=float(rej[truth].any()),
                                     curvature_trap=bool(rej[pairs.index((0, 1))]), transitive_trap=bool(rej[pairs.index((3, 4))]),
                                     overlap_mean=float(ov.mean()), overlap_true_pair=float(ov[pairs.index((2, 4))])))
        print(f"rho={rho} done", flush=True)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "d3_synthetic_raw.csv"), index=False)
    agg = df.groupby(["rho", "method", "proc"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    agg.to_csv(os.path.join(out, "d3_synthetic_summary.csv"), index=False)
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def real(out, reps):
    from sklearn.datasets import fetch_california_housing
    d = fetch_california_housing(as_frame=True)
    F = d.data
    X = np.stack([pd.qcut(F[c].rank(method="first"), K, labels=False).values for c in F.columns], 1).astype(float)
    y = np.log(d.target.values); y = (y - y.mean()) / y.std()
    rows = []
    for r in range(reps):
        sub = np.random.default_rng([5, r]).permutation(len(y))[: len(y) // 2]
        pairs, pv, ov = screen(X[sub], y[sub], 1000 + r)
        for meth, p in pv.items():
            rej = bh(p, Q_FDR)
            for k, pr in enumerate(pairs):
                rows.append(dict(rep=r, method=meth, pair=f"{F.columns[pr[0]]}x{F.columns[pr[1]]}", selected=bool(rej[k]),
                                 overlap=float(ov[k])))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "real_data_results.csv"), index=False)
    st = df.groupby(["method", "pair"]).agg(sel_freq=("selected", "mean"), overlap=("overlap", "mean")).reset_index()
    st.to_csv(os.path.join(out, "real_data_stability.csv"), index=False)
    print(st.pivot(index="pair", columns="method", values="sel_freq").join(st[st.method == "dice"].set_index("pair").overlap)
          .sort_values("dice", ascending=False).to_string(float_format=lambda v: f"{v:.2f}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["synthetic", "real"], required=True)
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "D3"))
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    with RunRecorder(f"D3_{a.part}", out, seed=20261212):
        synthetic(out, a.seeds, a.n) if a.part == "synthetic" else real(out, a.reps)


if __name__ == "__main__":
    main()
