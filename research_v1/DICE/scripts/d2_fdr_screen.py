"""D2 — DICE orthogonalised interaction test + FDR screening (Wave 1).

Binary features. For a pair (i,j) with Z = X_{-ij}, the conditional-product DICE contrast is
    psi_ij(x) = (x_i - pi_i(z)) (x_j - pi_j(z)) Delta_ij(z),
    Delta_ij(z) = m(1,1,z) - m(1,0,z) - m(0,1,z) + m(0,0,z),
so H_ij: Psi_ij = 0  <=>  Delta_ij(Z) = 0 a.s. on the overlap set.

Test (sample split; valid at the boundary null):
  S1: fit m_hat (LightGBM) and the 4-cell propensity e_ab(z) = P(X_i=a, X_j=b | z) (multinomial logit);
      direction h(z) = Delta_hat(z) from m_hat.
  S2: AIPW score for Delta(z):  phi = sum_ab s_ab [ m_hat(a,b,z) + 1{X=(a,b)} (Y - m_hat(a,b,z)) / e_ab(z) ],
      s = (+1,-1,-1,+1);  statistic T = mean_S2[ w(z) h(z) phi ] / se,  w(z) = 1{min_ab e_ab(z) >= eps}.
  E[T-numerator | S1] = E[w h Delta] = 0 under H_ij (doubly robust: needs m_hat OR e correct).
  One-sided p = 1 - Phi(T); BH (and BY) at q over all pairs.
Baselines: marginal-pair OLS interaction t-test; full OLS with all pairwise products (t-tests);
           DICE with oracle nuisances. Ablations: propensity ignoring Z; additive (main-effect) m in the score.
Run: python d2_fdr_screen.py --out ../outputs/D2 [--ns 2000 5000] [--seeds 50]
"""
import argparse, itertools, json, os, sys, time
import numpy as np
import warnings
warnings.filterwarnings("ignore")
from scipy.stats import norm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402

P = 10
Q_FDR = 0.10
EPS_OVERLAP = 0.02
S = np.array([1, -1, -1, 1])           # cell signs for (1,1),(1,0),(0,1),(0,0)
CELLS = [(1, 1), (1, 0), (0, 1), (0, 0)]


# ----------------------------------------------------------------------------- data
def scenario(name):
    """Pre-registered scenarios. Features 0-based. Proxy: X3 is a noisy copy of X2."""
    base = dict(rho=0.5, flip=0.15, main=np.r_[1.0, 1.0, 0.5, 0.0, 0.5, 0.5, 0.3, 0.3, 0.3, 0.0],
                pair={(1, 2): 1.0, (4, 5): 0.8}, three={}, noise=1.0)
    if name == "S1_pairwise":
        return base
    if name == "S2_threeway":
        b = dict(base); b["three"] = {(6, 7, 8): 1.2}; return b
    if name == "S3_global_null":
        b = dict(base); b["pair"] = {}; return b
    if name == "S4_strong_corr":
        b = dict(base); b["rho"] = 0.85; b["flip"] = 0.07; return b
    raise ValueError(name)


def sample(sc, n, rng):
    # latent AR(1) Gaussian -> binary; X3 := X2 with flip prob (proxy => transitive pair (1,3))
    L = np.empty((n, P)); L[:, 0] = rng.standard_normal(n)
    for k in range(1, P):
        L[:, k] = sc["rho"] * L[:, k - 1] + np.sqrt(1 - sc["rho"] ** 2) * rng.standard_normal(n)
    X = (L > 0).astype(float)
    X[:, 3] = np.where(rng.random(n) < sc["flip"], 1 - X[:, 2], X[:, 2])
    mu = X @ sc["main"]
    for (i, j), c in sc["pair"].items():
        mu += c * X[:, i] * X[:, j]
    for (i, j, k), c in sc["three"].items():
        mu += c * X[:, i] * X[:, j] * X[:, k]
    return X, mu + sc["noise"] * rng.standard_normal(n), mu


def true_pairs(sc):
    """Pairs with Delta_ij(z) != 0 for some z of positive probability."""
    T = set(sc["pair"])
    for tri in sc["three"]:
        T |= set(itertools.combinations(tri, 2))
    return T


def m_true_fn(sc):
    def m(X):
        mu = X @ sc["main"]
        for (i, j), c in sc["pair"].items():
            mu = mu + c * X[:, i] * X[:, j]
        for (i, j, k), c in sc["three"].items():
            mu = mu + c * X[:, i] * X[:, j] * X[:, k]
        return mu
    return m


# ----------------------------------------------------------------------------- nuisances
def fit_m(X, y, seed):
    import lightgbm as lgb
    mdl = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=20,
                            subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=seed, verbose=-1, n_jobs=2)
    mdl.fit(X, y)
    return mdl.predict


def fit_additive(X, y):
    A = np.c_[np.ones(len(X)), X]
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    return lambda Xn: np.c_[np.ones(len(Xn)), Xn] @ beta


def cell_index(X, i, j):
    return np.select([(X[:, i] == 1) & (X[:, j] == 1), (X[:, i] == 1) & (X[:, j] == 0),
                      (X[:, i] == 0) & (X[:, j] == 1)], [0, 1, 2], 3)


def fit_propensity(X, i, j, use_z=True):
    from sklearn.linear_model import LogisticRegression
    c = cell_index(X, i, j)
    if not use_z:
        freq = np.bincount(c, minlength=4) / len(c)
        return lambda Xn: np.tile(freq, (len(Xn), 1))
    Z = np.delete(X, [i, j], axis=1)
    lr = LogisticRegression(C=10.0, max_iter=500)
    lr.fit(Z, c)
    def pred(Xn):
        out = np.zeros((len(Xn), 4))
        out[:, lr.classes_] = lr.predict_proba(np.delete(Xn, [i, j], axis=1))
        return out
    return pred


def true_propensity(sc, i, j, X_pool):
    """Oracle e_ab(z) via a large Monte-Carlo pool, exact cell frequencies per z pattern."""
    Z = np.delete(X_pool, [i, j], axis=1)
    keys = Z @ (2 ** np.arange(Z.shape[1]))
    c = cell_index(X_pool, i, j)
    tab = {}
    for k in np.unique(keys):
        cc = c[keys == k]
        tab[k] = (np.bincount(cc, minlength=4) + 0.5) / (len(cc) + 2.0)
    def pred(Xn):
        kz = np.delete(Xn, [i, j], axis=1) @ (2 ** np.arange(P - 2))
        return np.array([tab.get(k, np.full(4, 0.25)) for k in kz])
    return pred


def cells_eval(mfun, X, i, j):
    out = []
    for a, b in CELLS:
        Xc = X.copy(); Xc[:, i] = a; Xc[:, j] = b
        out.append(mfun(Xc))
    return np.stack(out, 1)  # n x 4


# ----------------------------------------------------------------------------- tests
def dice_test(X2, y2, i, j, m_dir, m_score, e_fun):
    M_dir = cells_eval(m_dir, X2, i, j)
    h = M_dir @ S
    Ms = cells_eval(m_score, X2, i, j)
    E = e_fun(X2)
    w = (E.min(1) >= EPS_OVERLAP).astype(float)
    c = cell_index(X2, i, j)
    resid = y2 - Ms[np.arange(len(y2)), c]
    phi = Ms @ S + S[c] * resid / np.clip(E[np.arange(len(y2)), c], 1e-6, None)
    g = w * h * phi
    sd = g.std(ddof=1)
    if sd < 1e-12:
        return 1.0, float(w.mean())
    T = g.mean() / (sd / np.sqrt(len(g)))
    return float(1 - norm.cdf(T)), float(w.mean())


def ols_t_pvals(A, y, cols):
    import statsmodels.api as sm
    r = sm.OLS(y, sm.add_constant(A)).fit()
    return [float(r.pvalues[c + 1]) for c in cols]


def bh(p, q):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    thr = q * np.arange(1, m + 1) / m
    ok = np.nonzero(p[o] <= thr)[0]
    rej = np.zeros(m, bool)
    if len(ok):
        rej[o[: ok.max() + 1]] = True
    return rej


def by(p, q):
    m = len(p)
    return bh(p, q / np.sum(1 / np.arange(1, m + 1)))


def run_one(sc_name, n, seed, pool_cache):
    sc = scenario(sc_name)
    rng = np.random.default_rng([20261212, n, seed, hash_name(sc_name)])
    X, y, _ = sample(sc, n, rng)
    idx = rng.permutation(n); s1, s2 = idx[: n // 2], idx[n // 2:]
    m_hat = fit_m(X[s1], y[s1], seed)
    m_add = fit_additive(X[s1], y[s1])
    m_or = m_true_fn(sc)
    pairs = list(itertools.combinations(range(P), 2))
    pv = {k: [] for k in ["dice", "dice_oracle", "abl_prop_noZ", "abl_additive_m_in_score", "marginal_pair_ols", "full_pairwise_ols"]}
    overlap = []
    if sc_name not in pool_cache:
        pool_cache[sc_name] = sample(sc, 400000, np.random.default_rng([7, hash_name(sc_name)]))[0]
    for i, j in pairs:
        e_hat = fit_propensity(X[s1], i, j, True)
        p_dice, ov = dice_test(X[s2], y[s2], i, j, m_hat, m_hat, e_hat)
        pv["dice"].append(p_dice); overlap.append(ov)
        e_or = true_propensity(sc, i, j, pool_cache[sc_name])
        pv["dice_oracle"].append(dice_test(X[s2], y[s2], i, j, m_or, m_or, e_or)[0])
        pv["abl_prop_noZ"].append(dice_test(X[s2], y[s2], i, j, m_hat, m_hat, fit_propensity(X[s1], i, j, False))[0])
        pv["abl_additive_m_in_score"].append(dice_test(X[s2], y[s2], i, j, m_hat, m_add, e_hat)[0])
        pv["marginal_pair_ols"].append(ols_t_pvals(np.c_[X[:, i], X[:, j], X[:, i] * X[:, j]], y, [2])[0])
    # full pairwise OLS, all pairs at once (uses all n)
    A = np.c_[X, np.stack([X[:, i] * X[:, j] for i, j in pairs], 1)]
    pv["full_pairwise_ols"] = ols_t_pvals(A, y, list(range(P, P + len(pairs))))
    truth = true_pairs(sc)
    is_true = np.array([(i, j) in truth for i, j in pairs])
    transitive = np.array([(i, j) == (1, 3) for i, j in pairs])
    rows = []
    for meth, p in pv.items():
        for proc, f in (("BH", bh), ("BY", by)):
            rej = f(p, Q_FDR)
            R = rej.sum(); V = (rej & ~is_true).sum()
            rows.append(dict(scenario=sc_name, n=n, seed=seed, method=meth, proc=proc, R=int(R), V=int(V),
                             fdp=float(V / max(R, 1)), power=float((rej & is_true).sum() / max(is_true.sum(), 1)) if is_true.any() else None,
                             any_false=bool(V > 0), transitive_rejected=bool(rej[transitive].any()),
                             mean_overlap=float(np.mean(overlap))))
    return rows


def hash_name(s):
    return sum(ord(ch) * (k + 1) for k, ch in enumerate(s)) % 100003


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "D2"))
    ap.add_argument("--ns", type=int, nargs="+", default=[2000, 5000])
    ap.add_argument("--seeds", type=int, default=50)
    ap.add_argument("--scenarios", nargs="+", default=["S1_pairwise", "S2_threeway", "S3_global_null", "S4_strong_corr"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import pandas as pd
    out = os.path.abspath(a.out)
    with RunRecorder("D2" + a.tag, out, seed=20261212) as rec:
        rows, cache, t0 = [], {}, time.time()
        for sc in a.scenarios:
            for n in a.ns:
                for s in range(a.seeds):
                    rows += run_one(sc, n, s, cache)
                print(f"{sc} n={n} done {time.time()-t0:.0f}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, f"fdr_power_raw{a.tag}.csv"), index=False)
        agg = (df.groupby(["scenario", "n", "method", "proc"])
                 .agg(FDR=("fdp", "mean"), FDR_se=("fdp", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
                      power=("power", "mean"), FWER=("any_false", "mean"), transitive_FD=("transitive_rejected", "mean"),
                      overlap=("mean_overlap", "mean"), seeds=("seed", "count")).reset_index())
        agg.to_csv(os.path.join(out, f"fdr_power_report{a.tag}.csv"), index=False)
        rec.extra["n_rows"] = len(df)
        print(agg[agg.proc == "BH"].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
