"""M2 — MIRAGE synthetic MNAR + missingness-policy shift screening (Wave 1).

DGP (pre-registered): W ~ N(0, Sigma) (d=3, corr 0.5); X2 in {0,1,2} | W ~ softmax(W A); Y | W,X2 ~ Bern(sigmoid(W b + c[X2])).
A0 holds: R independent of Y given (W, X2).
Missingness odds: odds(R=0 | W, X2=k) = exp(a0 + a_W.W + theta_k),  max_k theta_k - min_k theta_k = log Gamma.
Train mechanism (Gamma_tr, dir_tr, a0_tr); deployment mechanism (Gamma_dep, dir_dep, a0_dep) may differ (policy shift).

For deployment rows with X2 missing, MIRAGE returns the sharp composite interval for mu(w) = P(Y=1 | w, R_dep=0)
under declared (Gamma, Gamma) [train, deploy]: exact by enumerating box vertices (linear-fractional in each block; see M1),
plus the minimax Brier prediction (interval midpoint) and abstention when width > tau.
Nuisances from TRAIN data only: m_k(w) (complete rows, logistic w/ interactions), p_k(w)=P(X2=k|w,R=1) (multinomial),
r(w)=P(R=0|w) (logistic). Oracle-nuisance variant uses the true DGP pieces.
Baselines: MAR plug-in (= Gamma 1), pattern model (LightGBM on train rows with X2 missing; PENN-style per-pattern),
LightGBM native NaN handling, MICE (IterativeImputer+BayesianRidge) -> logistic, missForest-style (IterativeImputer+ExtraTrees) -> logistic.
Run: python m2_synthetic.py --out ../outputs/M2 [--seeds 20]
"""
import argparse, itertools, json, os, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402

D, K = 3, 3
A = np.array([[1.0, 0.0, -1.0], [0.0, 0.8, 0.4], [-0.5, 0.5, 0.0]])
B = np.array([0.8, -0.6, 0.4])
C = np.array([-1.5, 0.0, 1.5])
AW = np.array([0.5, 0.0, -0.3])
G_DECL = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0]
TAUS = [0.1, 0.2]

SCEN = {  # name: (G_tr, dir_tr, a0_tr, G_dep, dir_dep, a0_dep)
    "A_noshift_MAR":        (1.0, +1, -1.0, 1.0, +1, -1.0),
    "B_noshift_MNAR":       (3.0, +1, -1.0, 3.0, +1, -1.0),
    "C_shift_rate":         (3.0, +1, -1.0, 3.0, +1, 0.0),
    "D_shift_reversed":     (3.0, +1, -1.0, 3.0, -1, -1.0),
    "E_shift_MAR_to_MNAR":  (1.0, +1, -1.0, 4.0, +1, -1.0),
}


def sig(z):
    return 1 / (1 + np.exp(-z))


def softmax(Z):
    Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


def theta(G, direction):
    t = np.log(G) * np.array([0.0, 0.5, 1.0])
    return t if direction > 0 else t[::-1]


def gen(n, rng):
    S = 0.5 * np.ones((D, D)) + 0.5 * np.eye(D)
    W = rng.multivariate_normal(np.zeros(D), S, n)
    PX = softmax(W @ A)
    X2 = (rng.random((n, 1)) > PX.cumsum(1)).sum(1)
    Y = (rng.random(n) < sig(W @ B + C[X2])).astype(float)
    return W, X2, Y, PX


def miss_prob(W, k_or_all, G, direction, a0):
    th = theta(G, direction)
    base = a0 + W @ AW
    if k_or_all is None:
        return sig(base[:, None] + th[None, :])  # n x K
    return sig(base + th[k_or_all])


# ----------------------------------------------------------------------------- composite bounds
VERTS = None


def composite_bounds(m, p, r, Gtr, Gdep):
    """m,p: n x K; r: n. Exact min/max over w in [1,Gtr]^K, u in [1,Gdep]^K of
    mu = m.(q_pop*u)/sum(q_pop*u),  q_pop = (1-r) p + r (p*w)/(p.w)."""
    Wv = np.array(list(itertools.product([1.0, Gtr], repeat=K)))
    Uv = np.array(list(itertools.product([1.0, Gdep], repeat=K)))
    lo = np.full(len(r), np.inf); hi = np.full(len(r), -np.inf)
    for wv in Wv:
        pw = p * wv
        qpop = (1 - r)[:, None] * p + r[:, None] * pw / pw.sum(1, keepdims=True)
        for uv in Uv:
            q = qpop * uv
            mu = (m * q).sum(1) / q.sum(1)
            lo = np.minimum(lo, mu); hi = np.maximum(hi, mu)
    return lo, hi


# ----------------------------------------------------------------------------- nuisances
def feats(W):
    return np.c_[W, W ** 2, W[:, [0]] * W[:, [1]]]


def fit_nuisances(Wt, X2t, Yt, Rt):
    from sklearn.linear_model import LogisticRegression
    obs = Rt == 1
    Fm = np.c_[feats(Wt[obs]), np.eye(K)[X2t[obs]]]
    lm = LogisticRegression(max_iter=1000).fit(Fm, Yt[obs])
    lp = LogisticRegression(max_iter=1000).fit(feats(Wt[obs]), X2t[obs])
    lr = LogisticRegression(max_iter=1000).fit(feats(Wt), 1 - Rt)
    def m_fun(W):
        F = feats(W)
        return np.stack([lm.predict_proba(np.c_[F, np.tile(np.eye(K)[k], (len(W), 1))])[:, 1] for k in range(K)], 1)
    return m_fun, (lambda W: lp.predict_proba(feats(W))), (lambda W: lr.predict_proba(feats(W))[:, 1])


def baselines(Wt, X2t, Yt, Rt, Wd):
    import lightgbm as lgb
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    from sklearn.linear_model import LogisticRegression, BayesianRidge
    from sklearn.ensemble import ExtraTreesRegressor
    out = {}
    kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1, n_jobs=2, random_state=0)
    mis = Rt == 0
    out["pattern_lgbm"] = lgb.LGBMClassifier(**kw).fit(Wt[mis], Yt[mis]).predict_proba(Wd)[:, 1]
    Xt = np.c_[Wt, np.where(Rt == 1, X2t, np.nan)]
    Xd = np.c_[Wd, np.full(len(Wd), np.nan)]
    out["lgbm_native_nan"] = lgb.LGBMClassifier(**kw).fit(Xt, Yt).predict_proba(Xd)[:, 1]
    for name, est in (("mice_lr", BayesianRidge()), ("missforest_lr", ExtraTreesRegressor(n_estimators=20, min_samples_leaf=5, n_jobs=2, random_state=0))):
        imp = IterativeImputer(estimator=est, max_iter=5, random_state=0).fit(Xt)
        It, Id = imp.transform(Xt), imp.transform(Xd)
        def F(I):
            x2 = np.clip(I[:, D], 0, K - 1)
            return np.c_[feats(I[:, :D]), x2, x2 ** 2]
        out[name] = LogisticRegression(max_iter=1000).fit(F(It), Yt).predict_proba(F(Id))[:, 1]
    return out


# ----------------------------------------------------------------------------- one run
def run(scn, seed, n):
    Gtr, dtr, a0tr, Gdep, ddep, a0dep = SCEN[scn]
    rng = np.random.default_rng([20261212, seed, list(SCEN).index(scn)])
    Wt, X2t, Yt, PXt = gen(n, rng)
    Rt = (rng.random(n) >= miss_prob(Wt, X2t, Gtr, dtr, a0tr)).astype(int)
    Wd, X2d, Yd, PXd = gen(n, rng)
    Rd = (rng.random(n) >= miss_prob(Wd, X2d, Gdep, ddep, a0dep)).astype(int)
    sel = Rd == 0
    Wm, Ym = Wd[sel], Yd[sel]
    # truth: mu(w) = sum_k m_k(w) P(X2=k | w, R_dep=0)
    m_true = sig((Wm @ B)[:, None] + C[None, :])
    post = PXd[sel] * miss_prob(Wm, None, Gdep, ddep, a0dep)
    post /= post.sum(1, keepdims=True)
    mu = (m_true * post).sum(1)
    # oracle nuisances (train law)
    PXm = softmax(Wm @ A)
    q_obs = PXm * (1 - miss_prob(Wm, None, Gtr, dtr, a0tr)); r_or = 1 - q_obs.sum(1); p_or = q_obs / q_obs.sum(1, keepdims=True)
    m_fun, p_fun, r_fun = fit_nuisances(Wt, X2t, Yt, Rt)
    m_hat, p_hat, r_hat = m_fun(Wm), p_fun(Wm), r_fun(Wm)
    rows = []
    def score(name, pred, extra=None):
        d = dict(scenario=scn, seed=seed, method=name, n_missing_deploy=int(sel.sum()),
                 brier=float(np.mean((pred - Ym) ** 2)), mse_to_mu=float(np.mean((pred - mu) ** 2)))
        d.update(extra or {}); rows.append(d)
    score("oracle_mu", mu)
    score("mar_plugin", (m_hat * p_hat).sum(1))
    for k, v in baselines(Wt, X2t, Yt, Rt, Wm).items():
        score(k, v)
    for nuis, (mm, pp, rr) in (("est", (m_hat, p_hat, r_hat)), ("oracle", (m_true, p_or, r_or))):
        for G in G_DECL:
            lo, hi = composite_bounds(mm, pp, rr, G, G)
            mid = 0.5 * (lo + hi); width = hi - lo
            ex = dict(nuisance=nuis, gamma_decl=G, coverage=float(np.mean((lo - 1e-9 <= mu) & (mu <= hi + 1e-9))),
                      mean_width=float(width.mean()),
                      worst_case_excess=float(np.mean(np.maximum((mid - lo) ** 2, (hi - mid) ** 2))))
            for tau in TAUS:
                keep = width <= tau
                ex[f"keep_frac_tau{tau}"] = float(keep.mean())
                ex[f"selective_mse_tau{tau}"] = float(np.mean((mid[keep] - mu[keep]) ** 2)) if keep.any() else None
            score(f"mirage_{nuis}", mid, ex)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "M2"))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--scenarios", nargs="+", default=list(SCEN))
    a = ap.parse_args()
    import pandas as pd
    out = os.path.abspath(a.out)
    with RunRecorder("M2", out, seed=20261212) as rec:
        rows, t0 = [], time.time()
        for scn in a.scenarios:
            for s in range(a.seeds):
                rows += run(scn, s, a.n)
            print(f"{scn} done {time.time()-t0:.0f}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, "mirage_synthetic.csv"), index=False)
        df["gamma_decl"] = df.get("gamma_decl").fillna(-1) if "gamma_decl" in df else -1
        df["nuisance"] = df.get("nuisance").fillna("-") if "nuisance" in df else "-"
        agg = df.groupby(["scenario", "method", "nuisance", "gamma_decl"]).mean(numeric_only=True).drop(columns=["seed"]).reset_index()
        agg.to_csv(os.path.join(out, "mirage_synthetic_agg.csv"), index=False)
        rec.extra["n_rows"] = len(df)
        cols = ["scenario", "method", "nuisance", "gamma_decl", "mse_to_mu", "coverage", "mean_width"]
        print(agg[[c for c in cols if c in agg]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
