"""MX1 — owner-requested exploratory follow-up of research_v1 MIRAGE (NOT a gate override; M0 = NO_GO).
Question: is MIRAGE useful for abstention if it abstains when the bound interval CROSSES the decision threshold 0.5
(instead of by width, which lost 0/6 in M4)? Compared at matched keep fractions against confidence ranking
(selective classification, Geifman & El-Yaniv 2017) of LightGBM-NaN and MICE-LGBM, and split-conformal LAC (alpha=0.1)
singleton sets. Same data/scenarios/seeds as research_v1 M4 (so not confirmatory: M4 data already seen). Gamma_decl=2.5.
Run: python MIRAGE_MNAR/scripts/mx1_abstention.py --dataset magic_telescope --out MIRAGE_MNAR/outputs/MX1
"""
import argparse, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from common.runmeta import RunRecorder
from m4_confirm import load, SCEN, PAT, SEEDS, B, DATA
from m2_synthetic import composite_bounds, sig
from m3_semisynthetic import lgb_clf, with_x2, fit_nuis, mar_score, K

def run(ds, Wall, y, scn, seed):  # copied from research_v1 m4_confirm.run up to the bootstrap step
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
    G = 2.5
    lo, hi = composite_bounds(mm, pp, rr, G, G)
    bl = np.array([composite_bounds(*bb, G, G) for bb in boots])
    l, h = np.minimum(lo, np.quantile(bl[:, 0], 0.1, axis=0)), np.maximum(hi, np.quantile(bl[:, 1], 0.9, axis=0))
    mid = (l + h) / 2
    # conformal (split, LAC) on lgbm_native_nan using the REF split as calibration (labels observed there)
    Xref = with_x2(W.iloc[ref].reset_index(drop=True), np.where(R[ref] == 1, x2[ref], np.nan).astype(float))
    p_ref = lgb_clf(seed).fit(Xn, ytr).predict_proba(Xref)[:, 1]
    s_cal = 1 - np.where(y[ref] == 1, p_ref, 1 - p_ref)
    nq = len(s_cal); qhat = np.quantile(s_cal, min(1.0, np.ceil((nq + 1) * 0.9) / nq), method="higher")
    pb = preds["lgbm_native_nan"]
    conf_single = ((pb >= 1 - qhat) ^ (1 - pb >= 1 - qhat))  # exactly one label in the set
    # rankings (higher = keep first)
    margin = np.where(l > 0.5, l - 0.5, np.where(h < 0.5, 0.5 - h, -np.minimum(0.5 - l, h - 0.5)))
    ranks = {"mirage_width": -(h - l), "mirage_margin": margin, "mirage_mid_conf": np.abs(mid - 0.5),
             "lgbm_nan_conf": np.abs(pb - 0.5), "mice_conf": np.abs(preds["mice_lgbm"] - 0.5)}
    point = {"mirage_width": mid, "mirage_margin": mid, "mirage_mid_conf": mid, "lgbm_nan_conf": pb, "mice_conf": preds["mice_lgbm"]}
    natural = {"mirage_crossing_rule": float((margin > 0).mean()), "conformal_lac_singleton": float(conf_single.mean())}
    out = []
    fracs = [0.3, 0.5, 0.7, 0.9, natural["mirage_crossing_rule"], natural["conformal_lac_singleton"]]
    names = ["k30", "k50", "k70", "k90", "k_at_mirage_crossing", "k_at_conformal"]
    for fname, kf in zip(names, fracs):
        nk = max(1, int(round(kf * len(md))))
        for m, r in ranks.items():
            idx = np.argsort(-r, kind="stable")[:nk]; pr = point[m][idx]
            out.append(dict(dataset=ds, scenario=scn, seed=seed, keep_name=fname, keep_frac=nk / len(md), method=m,
                            sel_err=float(np.mean((pr >= 0.5) != ym[idx])), sel_brier=float(np.mean((pr - ym[idx]) ** 2))))
    idx = np.where(conf_single)[0]
    out.append(dict(dataset=ds, scenario=scn, seed=seed, keep_name="conformal_natural", keep_frac=float(conf_single.mean()),
                    method="conformal_lac_singleton", sel_err=float(np.mean((pb[idx] >= 0.5) != ym[idx])) if len(idx) else np.nan,
                    sel_brier=float(np.mean((pb[idx] - ym[idx]) ** 2)) if len(idx) else np.nan))
    idx = np.where(margin > 0)[0]
    out.append(dict(dataset=ds, scenario=scn, seed=seed, keep_name="crossing_natural", keep_frac=float((margin > 0).mean()),
                    method="mirage_crossing_rule", sel_err=float(np.mean((mid[idx] >= 0.5) != ym[idx])) if len(idx) else np.nan,
                    sel_brier=float(np.mean((mid[idx] - ym[idx]) ** 2)) if len(idx) else np.nan))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True, choices=list(DATA)); ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "MX1"))
    a = ap.parse_args(); out = os.path.abspath(a.out)
    with RunRecorder(f"MX1_{a.dataset}", out, seed=None) as rec:
        W, y = load(a.dataset); rows = []
        for scn in SCEN:
            for s in SEEDS:
                rows += run(a.dataset, W, y, scn, s)
            print(scn, "done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, f"mx1_{a.dataset}.csv"), index=False)
