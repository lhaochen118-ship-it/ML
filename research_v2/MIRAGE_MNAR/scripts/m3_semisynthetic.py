"""M3 — MIRAGE semi-synthetic real-data validation (Wave 2).

Pre-registered (fixed before any run; M4 datasets are disjoint and untouched here):
  datasets: adult (OpenML 1590, X2 = age tertiles), bank-marketing (OpenML 1461, X2 = balance tertiles; rows are in
            time order; V12 call duration dropped as a known leak). Y binary. W = remaining features (categoricals as pandas category for LightGBM).
  split: first 50% (time order for bank; seeded random order for adult, which has no time stamp) = TRAIN;
         the remaining 50% (deploy period) is split at random into REF (40%) and DEPLOY (60%).
  missingness on X2 (known, imposed): odds(R=0|W,X2=k) = exp(a0 + s(W) + theta_k), theta spread = log Gamma,
         s(W) = standardized numeric-score MAR part (sd 0.5). A0 holds by construction.
  scenarios = M2's B, C, D, E (noshift MNAR G3, rate shift, reversed direction, MAR->MNAR G4).
  truth proxy mu_ref(w) = sum_k m_ref(w,k) p_ref(k|w) pi_dep(k,w) / norm, with m_ref, p_ref fitted on REF (full X2).
  MIRAGE nuisances (TRAIN only): m(w,k), p(k|w,R=1), r(w) via LightGBM; composite bounds as in M2; plus a
  bootstrap layer (B=10 refits, union of the 10%-90% envelope of the endpoints) for nuisance sampling error.
  Gamma grid {1,1.5,2,3,5}; abstention tau in {0.1,0.2}; seeds 0..4.
Run: python m3_semisynthetic.py --out ../outputs/M3 [--datasets adult bank] [--seeds 5]
"""
import argparse, os, sys, time, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402
from m2_synthetic import composite_bounds, theta, sig  # noqa: E402

K = 3
G_DECL = [1.0, 1.5, 2.0, 3.0, 5.0]
SCEN = {"B_noshift_MNAR": (3.0, +1, -1.0, 3.0, +1, -1.0), "C_shift_rate": (3.0, +1, -1.0, 3.0, +1, 0.0),
        "D_shift_reversed": (3.0, +1, -1.0, 3.0, -1, -1.0), "E_shift_MAR_to_MNAR": (1.0, +1, -1.0, 4.0, +1, -1.0)}
DATA = {"adult": dict(data_id=1590, x2="age", pos=">50K", time_ordered=False),
        "bank": dict(data_id=1461, x2="V6", pos="2", time_ordered=True)}  # bank V6 = balance


def load(name, synthetic=False):
    if synthetic:  # smoke test without network
        rng = np.random.default_rng(0); n = 6000
        W = pd.DataFrame(rng.standard_normal((n, 4)), columns=list("abcd"))
        W["cat"] = pd.Categorical(rng.integers(0, 3, n))
        x2 = np.digitize(W.a + rng.standard_normal(n), [-0.5, 0.5])
        y = (rng.random(n) < sig(W.b - 1 + x2)).astype(int)
        return W, x2, y, False
    from sklearn.datasets import fetch_openml
    cfg = DATA[name]
    df = fetch_openml(data_id=cfg["data_id"], as_frame=True, parser="auto").frame
    tcol = df.columns[-1] if name == "bank" else "class"
    y = (df[tcol].astype(str) == cfg["pos"]).astype(int).values
    src = pd.to_numeric(df[cfg["x2"]], errors="coerce")
    x2 = pd.qcut(src.rank(method="first"), 3, labels=False).values.astype(int)
    W = df.drop(columns=[tcol, cfg["x2"]] + (["V12"] if name == "bank" else []))  # bank V12=call duration: known target leak
    for c in W.columns:
        if W[c].dtype == object or str(W[c].dtype) == "category":
            W[c] = W[c].astype("category")
    return W.reset_index(drop=True), x2, y, cfg["time_ordered"]


def mar_score(W, rng):
    num = W.select_dtypes(include="number")
    Z = ((num - num.mean()) / (num.std() + 1e-9)).fillna(0).values
    s = Z @ rng.standard_normal(Z.shape[1])
    return 0.5 * (s - s.mean()) / (s.std() + 1e-9)


def lgb_clf(seed, multi=False):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=4)


def with_x2(W, k):
    Z = W.copy(); Z["__x2"] = k; return Z


def fit_nuis(W, x2, y, R, seed):
    obs = R == 1
    m = lgb_clf(seed).fit(with_x2(W[obs], x2[obs]), y[obs])
    p = lgb_clf(seed).fit(W[obs], x2[obs])
    r = lgb_clf(seed).fit(W, 1 - R)
    def pred(Wd):
        mm = np.stack([m.predict_proba(with_x2(Wd, np.full(len(Wd), k)))[:, 1] for k in range(K)], 1)
        return mm, p.predict_proba(Wd), r.predict_proba(Wd)[:, 1]
    return pred


def run(ds, W, x2, y, time_ordered, scn, seed, B):
    rng = np.random.default_rng([20261212, seed, list(SCEN).index(scn), len(ds)])
    n = len(y)
    order = np.arange(n) if time_ordered else rng.permutation(n)
    tr, rest = order[: n // 2], order[n // 2:]
    rest = rng.permutation(rest)
    ref, dep = rest[: int(0.4 * len(rest))], rest[int(0.4 * len(rest)):]
    s = mar_score(W, np.random.default_rng([99, len(ds)]))
    Gtr, dtr, a0tr, Gdep, ddep, a0dep = SCEN[scn]
    pi_tr = sig(a0tr + s[:, None] + theta(Gtr, dtr)[None, :])
    pi_dep = sig(a0dep + s[:, None] + theta(Gdep, ddep)[None, :])
    R = (rng.random(n) >= pi_tr[np.arange(n), x2]).astype(int)
    Rd = (rng.random(n) >= pi_dep[np.arange(n), x2]).astype(int)
    Wtr, x2tr, ytr, Rtr = W.iloc[tr].reset_index(drop=True), x2[tr], y[tr], R[tr]
    md = dep[Rd[dep] == 0]
    Wm, ym = W.iloc[md].reset_index(drop=True), y[md]
    # truth proxy from REF (full information)
    mref = lgb_clf(1).fit(with_x2(W.iloc[ref], x2[ref]), y[ref])
    pref = lgb_clf(1).fit(W.iloc[ref], x2[ref])
    mr = np.stack([mref.predict_proba(with_x2(Wm, np.full(len(md), k)))[:, 1] for k in range(K)], 1)
    post = pref.predict_proba(Wm) * pi_dep[md]
    mu = (mr * post).sum(1) / post.sum(1)
    rows = []
    def add(name, pred, **ex):
        rows.append(dict(dataset=ds, scenario=scn, seed=seed, method=name, n_eval=len(md),
                         brier=float(np.mean((pred - ym) ** 2)), mse_to_mu_ref=float(np.mean((pred - mu) ** 2)), **ex))
    add("ref_mu", mu)
    import lightgbm as lgb  # noqa: F401
    mis = Rtr == 0
    add("pattern_lgbm", lgb_clf(seed).fit(Wtr[mis], ytr[mis]).predict_proba(Wm)[:, 1])
    Xn = with_x2(Wtr, np.where(Rtr == 1, x2tr, np.nan).astype(float))
    add("lgbm_native_nan", lgb_clf(seed).fit(Xn, ytr).predict_proba(with_x2(Wm, np.full(len(md), np.nan)))[:, 1])
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    num = Wtr.select_dtypes(include="number").columns
    imp = IterativeImputer(max_iter=5, random_state=0).fit(np.c_[Wtr[num].values, Xn["__x2"].values])
    x2i_tr = np.clip(imp.transform(np.c_[Wtr[num].values, Xn["__x2"].values])[:, -1], 0, K - 1)
    x2i_m = np.clip(imp.transform(np.c_[Wm[num].values, np.full(len(md), np.nan)])[:, -1], 0, K - 1)
    add("mice_lgbm", lgb_clf(seed).fit(with_x2(Wtr, x2i_tr), ytr).predict_proba(with_x2(Wm, x2i_m))[:, 1])
    mm, pp, rr = fit_nuis(Wtr, x2tr, ytr, Rtr, seed)(Wm)
    add("mar_plugin", (mm * pp).sum(1))
    boots = []
    for b in range(B):
        bi = np.random.default_rng([seed, b]).integers(0, len(tr), len(tr))
        boots.append(fit_nuis(Wtr.iloc[bi], x2tr[bi], ytr[bi], Rtr[bi], seed + 100 + b)(Wm))
    for G in G_DECL:
        lo, hi = composite_bounds(mm, pp, rr, G, G)
        bl = np.array([composite_bounds(*bb, G, G) for bb in boots])  # B x 2 x n
        lo_b = np.minimum(lo, np.quantile(bl[:, 0], 0.10, axis=0)); hi_b = np.maximum(hi, np.quantile(bl[:, 1], 0.90, axis=0))
        for tag, (l, h) in (("plain", (lo, hi)), ("boot", (lo_b, hi_b))):
            mid, w = (l + h) / 2, h - l
            ex = dict(gamma_decl=G, interval=tag, coverage=float(np.mean((l <= mu) & (mu <= h))), mean_width=float(w.mean()))
            # truth-proxy-free check: within 10 midpoint-deciles, is the realised mean of Y inside the mean interval
            # (with a +-1.96 binomial SE allowance)?
            bins = np.digitize(mid, np.quantile(mid, np.linspace(0.1, 0.9, 9)))
            hit = []
            for bb in np.unique(bins):
                sel_b = bins == bb; yb = ym[sel_b].mean(); se = np.sqrt(max(yb * (1 - yb), 1e-6) / sel_b.sum())
                hit.append((l[sel_b].mean() - 1.96 * se <= yb) & (yb <= h[sel_b].mean() + 1.96 * se))
            ex["decile_calibration_coverage"] = float(np.mean(hit))
            for tau in (0.1, 0.2):
                keep = w <= tau
                ex[f"keep_tau{tau}"] = float(keep.mean())
                ex[f"sel_brier_tau{tau}"] = float(np.mean((mid[keep] - ym[keep]) ** 2)) if keep.any() else np.nan
            add(f"mirage_{tag}", mid, **ex)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "M3"))
    ap.add_argument("--datasets", nargs="+", default=["adult", "bank"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--B", type=int, default=10)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    with RunRecorder("M3", out, seed=20261212) as rec:
        rows, t0 = [], time.time()
        for ds in a.datasets:
            W, x2, y, tord = load(ds, synthetic=a.smoke); x2, y = np.asarray(x2), np.asarray(y)
            rec.extra[f"{ds}_n"] = int(len(y)); rec.extra[f"{ds}_pos_rate"] = float(y.mean())
            for scn in SCEN:
                for s in range(a.seeds):
                    rows += run(ds, W, x2, y, tord, scn, s, a.B)
                print(f"{ds} {scn} {time.time()-t0:.0f}s", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(out, "mirage_semisynthetic_results.csv"), index=False)
        df["gamma_decl"] = df["gamma_decl"].fillna(-1); df["interval"] = df["interval"].fillna("-")
        agg = df.groupby(["dataset", "scenario", "method", "interval", "gamma_decl"]).mean(numeric_only=True).drop(columns="seed").reset_index()
        agg.to_csv(os.path.join(out, "mirage_semisynthetic_agg.csv"), index=False)
        print(agg[["dataset", "scenario", "method", "interval", "gamma_decl", "brier", "mse_to_mu_ref", "coverage", "mean_width"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
