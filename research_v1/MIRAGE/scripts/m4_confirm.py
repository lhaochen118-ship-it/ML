"""M4 — MIRAGE locked confirmatory missingness-shift evaluation (Wave 3, OWNER_OVERRIDE after M3 gate failure).
Config: MIRAGE/configs_locked_M4.yaml (locked before running).
Run: python m4_confirm.py --dataset credit_default|magic_telescope --out ../outputs/M4
"""
import argparse, os, re, sys, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402
from m2_synthetic import composite_bounds, sig  # noqa: E402
from m3_semisynthetic import lgb_clf, with_x2, fit_nuis, mar_score, K  # noqa: E402

DATA = {"credit_default": 42477, "magic_telescope": 1120}
PAT = {"a": np.array([0.0, 1.0, 0.5]), "b": np.array([1.0, 0.0, 0.5])}
SCEN = {"P_noshift_MNAR": (2.5, "a", -1.0, 2.5, "a", -1.0),
        "Q_shift_pattern": (2.5, "a", -1.0, 2.5, "b", -0.5),
        "R_MAR_to_MNAR": (1.0, "a", -1.0, 2.5, "a", -1.0)}
G_DECL, SEEDS, B, TAU = [1.0, 2.5, 4.0], [100, 101, 102, 103, 104], 10, 0.1


def load(name):
    from sklearn.datasets import fetch_openml
    df = fetch_openml(data_id=DATA[name], as_frame=True, parser="auto").frame
    tcol = df.columns[-1]
    t = df[tcol].astype(str)
    y = (t == t.value_counts().idxmin()).astype(int).values
    W = df.drop(columns=[tcol])
    # technical fix (not a config change): LightGBM rejects special JSON characters in feature names (magic_telescope)
    W.columns = [re.sub(r"[^0-9A-Za-z_]", "_", str(c)) for c in W.columns]
    for c in W.columns:
        if W[c].dtype == object or str(W[c].dtype) == "category":
            W[c] = W[c].astype("category")
    return W.reset_index(drop=True), y


def decile_cov(l, h, mid, ym):
    bins = np.digitize(mid, np.quantile(mid, np.linspace(0.1, 0.9, 9))); hit = []
    for bb in np.unique(bins):
        s = bins == bb; yb = ym[s].mean(); se = np.sqrt(max(yb * (1 - yb), 1e-6) / s.sum())
        hit.append((l[s].mean() - 1.96 * se <= yb) & (yb <= h[s].mean() + 1.96 * se))
    return float(np.mean(hit))


def run(ds, Wall, y, scn, seed):
    rng = np.random.default_rng([seed, list(SCEN).index(scn), len(ds)])
    n = len(y); order = rng.permutation(n)
    tr, rest = order[: n // 2], order[n // 2:]
    ref, dep = rest[: int(0.4 * len(rest))], rest[int(0.4 * len(rest)):]
    num = Wall.select_dtypes(include="number").columns
    corr = {c: abs(pd.Series(Wall[c].values[tr]).corr(pd.Series(y[tr]), method="spearman")) for c in num}
    x2col = max(corr, key=lambda c: np.nan_to_num(corr[c]))
    x2 = pd.qcut(Wall[x2col].rank(method="first"), K, labels=False).values.astype(int)
    W = Wall.drop(columns=[x2col])
    s = mar_score(W, np.random.default_rng([99, len(ds)]))
    Gtr, ptr, a0tr, Gdep, pdep, a0dep = SCEN[scn]
    pi_tr = sig(a0tr + s[:, None] + np.log(Gtr) * PAT[ptr][None, :])
    pi_dep = sig(a0dep + s[:, None] + np.log(Gdep) * PAT[pdep][None, :])
    R = (rng.random(n) >= pi_tr[np.arange(n), x2]).astype(int)
    Rd = (rng.random(n) >= pi_dep[np.arange(n), x2]).astype(int)
    Wtr, x2tr, ytr, Rtr = W.iloc[tr].reset_index(drop=True), x2[tr], y[tr], R[tr]
    md = dep[Rd[dep] == 0]; Wm, ym = W.iloc[md].reset_index(drop=True), y[md]
    mref = lgb_clf(1).fit(with_x2(W.iloc[ref], x2[ref]), y[ref]); pref = lgb_clf(1).fit(W.iloc[ref], x2[ref])
    mr = np.stack([mref.predict_proba(with_x2(Wm, np.full(len(md), k)))[:, 1] for k in range(K)], 1)
    post = pref.predict_proba(Wm) * pi_dep[md]; mu = (mr * post).sum(1) / post.sum(1)
    preds = {}
    mis = Rtr == 0
    preds["pattern_lgbm"] = lgb_clf(seed).fit(Wtr[mis], ytr[mis]).predict_proba(Wm)[:, 1]
    Xn = with_x2(Wtr, np.where(Rtr == 1, x2tr, np.nan).astype(float))
    preds["lgbm_native_nan"] = lgb_clf(seed).fit(Xn, ytr).predict_proba(with_x2(Wm, np.full(len(md), np.nan)))[:, 1]
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    nm = Wtr.select_dtypes(include="number").columns
    imp = IterativeImputer(max_iter=5, random_state=0).fit(np.c_[Wtr[nm].values, Xn["__x2"].values])
    xi_tr = np.clip(imp.transform(np.c_[Wtr[nm].values, Xn["__x2"].values])[:, -1], 0, K - 1)
    xi_m = np.clip(imp.transform(np.c_[Wm[nm].values, np.full(len(md), np.nan)])[:, -1], 0, K - 1)
    preds["mice_lgbm"] = lgb_clf(seed).fit(with_x2(Wtr, xi_tr), ytr).predict_proba(with_x2(Wm, xi_m))[:, 1]
    mm, pp, rr = fit_nuis(Wtr, x2tr, ytr, Rtr, seed)(Wm)
    preds["mar_plugin"] = (mm * pp).sum(1)
    rows = [dict(dataset=ds, scenario=scn, seed=seed, method=k, x2col=x2col, n_eval=len(md), brier=float(np.mean((v - ym) ** 2)),
                 mse_to_mu_ref=float(np.mean((v - mu) ** 2))) for k, v in preds.items()]
    boots = []
    for b in range(B):
        bi = np.random.default_rng([seed, b]).integers(0, len(tr), len(tr))
        boots.append(fit_nuis(Wtr.iloc[bi].reset_index(drop=True), x2tr[bi], ytr[bi], Rtr[bi], seed + 100 + b)(Wm))
    for G in G_DECL:
        lo, hi = composite_bounds(mm, pp, rr, G, G)
        bl = np.array([composite_bounds(*bb, G, G) for bb in boots])
        lob, hib = np.minimum(lo, np.quantile(bl[:, 0], 0.1, axis=0)), np.maximum(hi, np.quantile(bl[:, 1], 0.9, axis=0))
        for tag, (l, h) in (("plain", (lo, hi)), ("boot", (lob, hib))):
            mid, w = (l + h) / 2, h - l
            keep = w <= TAU; kf = keep.mean()
            d = dict(dataset=ds, scenario=scn, seed=seed, method=f"mirage_{tag}", x2col=x2col, n_eval=len(md), gamma_decl=G,
                     brier=float(np.mean((mid - ym) ** 2)), mse_to_mu_ref=float(np.mean((mid - mu) ** 2)),
                     coverage_mu_ref=float(np.mean((l <= mu) & (mu <= h))), decile_cov=decile_cov(l, h, mid, ym),
                     mean_width=float(w.mean()), keep_frac=float(kf),
                     sel_brier=float(np.mean((mid[keep] - ym[keep]) ** 2)) if keep.any() else np.nan)
            nk = int(round(kf * len(md)))
            for bname in ("lgbm_native_nan", "mice_lgbm"):
                pb = preds[bname]
                idx = np.argsort(-np.abs(pb - 0.5))[:nk]  # most confident rows
                d[f"sel_brier_{bname}_matched"] = float(np.mean((pb[idx] - ym[idx]) ** 2)) if nk > 0 else np.nan
            rows.append(d)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATA))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "M4"))
    a = ap.parse_args(); out = os.path.abspath(a.out)
    with RunRecorder(f"M4_{a.dataset}", out, seed=None) as rec:
        W, y = load(a.dataset); rec.extra.update(n=int(len(y)), pos_rate=float(y.mean()))
        rows = []
        for scn in SCEN:
            for s in SEEDS:
                rows += run(a.dataset, W, y, scn, s)
            print(scn, "done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"m4_results_{a.dataset}.csv"), index=False)
