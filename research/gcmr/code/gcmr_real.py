"""GCMR real-data pipeline (wave 2: K4 controlled shift, K5 natural shift, K6 locked confirmation).

Everything that defines the method/benchmark protocol lives in PROTOCOL. K4 freezes it into frozen_config.json; K6 reads
that file (never this module's constants) so the confirmation cannot silently drift from what K4 ran.

Separation of concerns (plan §06):
  * fit (source train only): view score models -> frozen quantile bins, anchor b, strong baseline, NB table
  * calibrate (source cal only): joint label-group moments per fine cell
  * infer (target FEATURES only: fine cell ids + anchor values): bands, candidate repairs, widths, locked selection
  * evaluate (target labels, after every choice is frozen): realized Brier, feasibility, violation
Partitions: view A score -> 4 quantile bins (A4) and its median split (A2 = A4 >= 2, exactly nested); same for B.
Fine cell f = 4*a4 + b4 (16 cells). Every group is a union of fine cells, so feasibility / mass-width LPs aggregate
exactly to cells (sample-level LP == cell LP); the projection and certificate are solved at SAMPLE level because the
anchor varies inside a cell (plan §04: no arbitrary averaging of a varying baseline).
"""
import io, json, os, sys, time, zipfile, zlib, tempfile, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
import gcmr_core as gc  # noqa: E402
import gcmr_synth as gs  # noqa: E402


class Blocked(Exception):
    """data/resources missing or integrity check failed -> job returns BLOCKED (never faked)."""


# ------------------------------------------------------------------------------------------------ protocol
PROTOCOL = {
    "version": "gcmr-real-v1",
    "delta": 0.05,
    "accept_tol": gc.ACCEPT_TOL,
    "violation_tol": 1e-7,
    "bins": 4,                          # quantile bins of each view score on D_train; 2-bin partition = median split
    # pre-registered candidate witness pairs (view, bins); index 0 = "fixed pair"
    "pairs": [["A", 4, "B", 4], ["A", 4, "B", 2], ["A", 2, "B", 4], ["A", 2, "B", 2]],
    "family": "A4+A2+B4+B2 = 12 groups, M = 24 (same family-wise bands for every graph comparator)",
    "random_lock": 777000,              # same lock as K2
    "tie_tol": 1e-9,
    "env_lock": 880000,
    "boot_lock": 990000,
    "boot_B": 10000,
    "anchor": "sklearn LogisticRegression(max_iter=1000) on one-hot(categorical)+standardized(numeric), "
              "all view features, fit on D_train",
    "view_model": "same LogisticRegression on the view's features only, fit on D_train",
    "strong_baseline": "CatBoostClassifier default (1000 it.), random_seed=seed, thread_count=1, D_train",
    "n_target": "= size of the locked target pool (controlled shift; resampled IID from the shifted law)",
    "envs": [
        {"name": "flow_mix50_random", "kind": "flow", "lam": 0.5, "cost": "random", "lock": 0, "valid": True},
        {"name": "flow_full_random", "kind": "flow", "lam": 1.0, "cost": "random", "lock": 1, "valid": True},
        {"name": "flow_full_anti", "kind": "flow", "lam": 1.0, "cost": "comonotone", "lock": 2, "valid": True},
        {"name": "iid_control", "kind": "flow", "lam": 0.0, "cost": None, "lock": 3, "valid": True, "control": True},
        {"name": "invalid_tilt", "kind": "tilt", "valid": False,
         "rule": "class-1 cell law reweighted by (1 + a4) (A-marginal of Y=1 changes): Assumption A violated"},
    ],
    "gate_k4": {"rel_brier_reduction": 0.02, "min_envs": 2, "useful_cert": 0.002, "ci": 0.95},
    "cell_mass_check": {"min_bin_frac": 0.05, "min_cells_with_rows": 8, "min_rows_per_cell": 30},
    "views": {
        "uci_adult": {"A": ["age", "sex", "race", "marital-status", "relationship", "native-country"],
                      "B": ["workclass", "education", "education-num", "occupation", "hours-per-week",
                            "capital-gain", "capital-loss"],
                      "categorical": [], "dropped": ["fnlwgt (census sampling weight)", "income", "source_file"]},
        "uci_bank_marketing": {"A": ["age", "job", "marital", "education", "default", "housing", "loan"],
                               "B": ["contact", "month", "day_of_week", "campaign", "pdays", "previous", "poutcome",
                                     "emp.var.rate", "cons.price.idx", "cons.conf.idx", "euribor3m", "nr.employed"],
                               "categorical": [],
                               "dropped": ["duration (UCI: known only after the call, label leakage)", "time_index",
                                           "time_quarter"]},
        "uci_default_credit": {"A": ["LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE"],
                               "B": ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"] +
                                    [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)],
                               "categorical": ["SEX", "EDUCATION", "MARRIAGE"],
                               "dropped": ["ID", "default payment next month"]},
    },
}
GRAPH_METHODS = {"graph_aware": "GCMR_graph", "fixed": "GCMR_fixed", "random_locked": "GCMR_random",
                 "max_cert_only": "GCMR_maxcert"}


# ------------------------------------------------------------------------------------------------- groups
def group_index(bins=4):
    """rows of the 12-group family over the 16 fine cells: A4 (0-3), A2 (4-5), B4 (6-9), B2 (10-11)."""
    a4, b4 = np.divmod(np.arange(bins * bins), bins)
    half = bins // 2
    rows = [a4 == k for k in range(bins)] + [(a4 >= half) == bool(k) for k in range(2)]
    rows += [b4 == k for k in range(bins)] + [(b4 >= half) == bool(k) for k in range(2)]
    return np.array(rows, float)


def pair_rows(pair, bins=4):
    va, ka, vb, kb = pair
    off = {("A", bins): 0, ("A", 2): bins, ("B", bins): bins + 2, ("B", 2): 2 * bins + 2}
    sz = {bins: bins, 2: 2}
    ra = np.arange(off[(va, ka)], off[(va, ka)] + sz[ka])
    rb = np.arange(off[(vb, kb)], off[(vb, kb)] + sz[kb])
    return np.r_[ra, rb]


def pair_edges(pair, bins=4):
    """coarse-edge indicator over fine cells for the pair's bipartite graph."""
    _, ka, _, kb = pair
    a4, b4 = np.divmod(np.arange(bins * bins), bins)
    ca = a4 if ka == bins else (a4 >= bins // 2).astype(int)
    cb = b4 if kb == bins else (b4 >= bins // 2).astype(int)
    return np.array([(ca == i) & (cb == j) for i in range(ka) for j in range(kb)], float)


# ------------------------------------------------------------------------------------------ fit (source only)
def _is_cat(s, categorical=()):
    return s.name in categorical or not pd.api.types.is_numeric_dtype(s)


def _preproc(df, cols, categorical):
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    cats = [c for c in cols if _is_cat(df[c], categorical)]
    nums = [c for c in cols if c not in cats]
    return cats, nums, ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cats),
                                          ("num", StandardScaler(), nums)])


def clean_frame(df, cols, categorical, train_idx):
    X = df[cols].copy()
    for c in cols:
        if _is_cat(X[c], categorical):
            X[c] = X[c].astype(object).where(X[c].notna(), "NA").astype(str)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X[c] = X[c].fillna(float(X[c].iloc[train_idx].median()))
    return X


def fit_logreg(X, y, train_idx, categorical):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    _, _, pre = _preproc(X, list(X.columns), categorical)
    m = Pipeline([("pre", pre), ("lr", LogisticRegression(max_iter=1000))])
    m.fit(X.iloc[train_idx], y[train_idx])
    return m.predict_proba(X)[:, 1]


def quantile_bins(score, train_idx, bins=4):
    edges = np.quantile(score[train_idx], np.arange(1, bins) / bins)
    return np.searchsorted(edges, score, side="right").astype(int), edges


def prepare_tabular(df, y, spec, split, bins=4):
    """source-only fitting on split['train']: view scores, frozen bins, anchor, NB. Returns arrays over ALL rows."""
    tr = split["train"]
    cat = spec.get("categorical", [])
    XA = clean_frame(df, spec["A"], cat, tr)
    XB = clean_frame(df, spec["B"], cat, tr)
    sA = fit_logreg(XA, y, tr, cat)
    sB = fit_logreg(XB, y, tr, cat)
    a4, eA = quantile_bins(sA, tr, bins)
    b4, eB = quantile_bins(sB, tr, bins)
    Xall = pd.concat([XA, XB], axis=1)
    b = fit_logreg(Xall, y, tr, cat)
    f = a4 * bins + b4
    tc = np.zeros((2, bins, bins))
    np.add.at(tc, (y[tr], a4[tr], b4[tr]), 1)
    nb = gs.naive_bayes(tc)                      # K3 NB analog on the two frozen partitions (Laplace)
    return {"X": Xall, "cat_cols": [c for c in Xall.columns if _is_cat(Xall[c], cat)], "b": b, "f": f,
            "a4": a4, "b4": b4, "edges": {"A": eA.tolist(), "B": eB.tolist()}, "nb": nb[f], "train_counts": tc}


def catboost_scores(X, y, train_idx, cat_cols, seed, iterations=None):
    from catboost import CatBoostClassifier
    kw = dict(random_seed=int(seed), verbose=0, thread_count=1, allow_writing_files=False)
    if iterations:
        kw["iterations"] = int(iterations)
    m = CatBoostClassifier(**kw)
    m.fit(X.iloc[train_idx], y[train_idx], cat_features=list(cat_cols))
    return m.predict_proba(X)[:, 1]


def cell_mass_check(f, y, train_idx, rule, bins=4):
    """source-train-only check that the frozen partitions are usable (K6: 'kiểm tra cell mass trước khi khóa')."""
    ft = f[train_idx]
    n = len(ft)
    a, b_ = np.divmod(ft, bins)
    fa = np.bincount(a, minlength=bins) / n
    fb = np.bincount(b_, minlength=bins) / n
    cells = np.bincount(ft, minlength=bins * bins)
    ok = bool(fa.min() >= rule["min_bin_frac"] and fb.min() >= rule["min_bin_frac"]
              and int((cells >= rule["min_rows_per_cell"]).sum()) >= rule["min_cells_with_rows"])
    return {"ok": ok, "bin_frac_A": fa.tolist(), "bin_frac_B": fb.tolist(), "cell_rows": cells.tolist(),
            "cells_with_min_rows": int((cells >= rule["min_rows_per_cell"]).sum()), "rule": rule}


def cal_moments(f, y, cal_idx, bins=4):
    """per-fine-cell joint label moments on D_cal: pos_cell = mean 1{Y=1, f}, neg_cell = mean 1{Y=0, f}."""
    n = len(cal_idx)
    pos = np.bincount(f[cal_idx][y[cal_idx] == 1], minlength=bins * bins) / n
    neg = np.bincount(f[cal_idx][y[cal_idx] == 0], minlength=bins * bins) / n
    return pos, neg, n


# --------------------------------------------------------------------------------- infer (target features)
def infer(b, f, pos_cell, neg_cell, n_cal, seed, protocol, d=0.0, extra_anchors=None, bins=4):
    """All GCMR methods on one target batch. Inputs: anchor values b (n_t), fine-cell ids f (n_t), source moments.
    Target labels are NOT an argument. Returns {method: {...p, cert, ...}} and selection diagnostics."""
    n = len(b)
    w = np.full(n, 1.0 / n)
    Gc = group_index(bins)
    G = Gc[:, f]
    wc = np.bincount(f, minlength=bins * bins) / n
    M = 2 * Gc.shape[0]
    delta = protocol["delta"]
    r_all = d + gc.hoeffding_radius(M, n_cal, n, delta)
    L, U = gc.bands(Gc, wc, Gc @ pos_cell, Gc @ neg_cell, r_all)
    pairs = protocol["pairs"]

    def graph_select(anchor):
        cands = []
        for k, pr in enumerate(pairs):
            rows = pair_rows(pr, bins)
            rep = gc.repair(w, anchor, G[rows], L[rows], U[rows], accept_tol=protocol["accept_tol"])
            if rep["status"] == "ok":
                lo, hi = gc.mass_widths(pair_edges(pr, bins), Gc[rows], L[rows], U[rows], wc)
                W = float(np.nansum(hi - lo))
            else:
                W = np.nan
            cands.append({"k": k, "rep": rep, "W": W, "rows": rows})
        certs = np.array([c["rep"]["cert"] for c in cands])
        Ws = np.array([c["W"] if np.isfinite(c["W"]) else np.inf for c in cands])
        Wq = np.where(np.isfinite(Ws), np.round(np.where(np.isfinite(Ws), Ws, 0) / protocol["tie_tol"]), np.inf)
        order = sorted(range(len(pairs)), key=lambda k: (Wq[k], -certs[k], k))
        sel = {"graph_aware": order[0], "fixed": 0,
               "random_locked": int(np.random.default_rng(protocol["random_lock"] + seed).integers(len(pairs))),
               "max_cert_only": int(sorted(range(len(pairs)), key=lambda k: (-certs[k], k))[0])}
        return cands, sel

    out = {"source": {"p": b, "cert": 0.0, "status": "ok", "rows": np.arange(Gc.shape[0]), "r": r_all}}
    cands, sel = graph_select(b)
    for key, meth in GRAPH_METHODS.items():
        c = cands[sel[key]]
        out[meth] = {"p": c["rep"]["p"], "cert": c["rep"]["cert"], "status": c["rep"]["status"],
                     "accepted": c["rep"]["accepted"], "kkt": c["rep"]["kkt"], "rows": c["rows"], "W": c["W"],
                     "pair": "".join(map(str, pairs[c["k"]])), "pair_idx": c["k"], "r": r_all, "certified": True}
    rep = gc.repair(w, b, G, L, U, accept_tol=protocol["accept_tol"])
    W_all = np.nan
    if rep["status"] == "ok":
        pr = pairs[sel["graph_aware"]]
        lo, hi = gc.mass_widths(pair_edges(pr, bins), Gc, L, U, wc)
        W_all = float(np.nansum(hi - lo))
    out["GCMR_all"] = {"p": rep["p"], "cert": rep["cert"], "status": rep["status"], "accepted": rep["accepted"],
                       "kkt": rep["kkt"], "rows": np.arange(Gc.shape[0]), "W": W_all, "pair": "ALL", "r": r_all,
                       "certified": True}
    for meth, rows in (("one_view", np.arange(bins)), ("prior_only", None)):
        if rows is None:
            Gf_c = np.ones((1, bins * bins))
        else:
            Gf_c = Gc[rows]
        r_own = d + gc.hoeffding_radius(2 * Gf_c.shape[0], n_cal, n, delta)   # own pre-registered family (K3)
        Lf, Uf = gc.bands(Gf_c, wc, Gf_c @ pos_cell, Gf_c @ neg_cell, r_own)
        rp = gc.repair(w, b, Gf_c[:, f], Lf, Uf, accept_tol=protocol["accept_tol"])
        out[meth] = {"p": rp["p"], "cert": rp["cert"], "status": rp["status"], "accepted": rp["accepted"],
                     "kkt": rp["kkt"], "G_cell": Gf_c, "L": Lf, "U": Uf, "r": r_own, "certified": True}
    me = gc.repair(w, b, G, L, U, reference=np.full(n, .5), gate=False)
    out["max_entropy_brier"] = {"p": me["p"] if me["status"] == "ok" else b, "cert": 0.0, "status": me["status"],
                                "rows": np.arange(Gc.shape[0]), "r": r_all}
    for name, a in (extra_anchors or {}).items():
        out[name] = {"p": a, "cert": 0.0, "status": "ok", "rows": np.arange(Gc.shape[0]), "r": r_all}
        if name == "catboost":
            cc, sc = graph_select(a)
            c = cc[sc["graph_aware"]]
            out["GCMR_graph_catboost"] = {"p": c["rep"]["p"], "cert": c["rep"]["cert"],
                                          "status": c["rep"]["status"], "accepted": c["rep"]["accepted"],
                                          "kkt": c["rep"]["kkt"], "rows": c["rows"], "W": c["W"],
                                          "pair": "".join(map(str, pairs[c["k"]])), "pair_idx": c["k"],
                                          "anchor": "catboost", "r": r_all, "certified": True}
    diag = {"selection": sel, "cand_W": [c["W"] for c in cands], "cand_cert": [c["rep"]["cert"] for c in cands],
            "radius": r_all, "L": L, "U": U, "wc": wc}
    return out, diag


# ---------------------------------------------------------------------------------- evaluate (after freeze)
def evaluate(out, diag, y, f, anchors, bins=4, viol_tol=1e-7):
    """labels revealed only here. anchors: {name: array} incl. 'source'."""
    n = len(y)
    w = np.full(n, 1.0 / n)
    q = y * w
    Gc = group_index(bins)
    G = Gc[:, f]
    base = gc.evaluate_brier(w, q, anchors["source"])
    rows = []
    for meth, o in out.items():
        risk = gc.evaluate_brier(w, q, o["p"])
        an = anchors.get(o.get("anchor", "source"), anchors["source"])
        own = gc.evaluate_brier(w, q, an) - risk
        if "G_cell" in o:
            feas = gc.labels_feasible(o["G_cell"][:, f], q, o["L"], o["U"])
        else:
            rws = o["rows"]
            feas = gc.labels_feasible(G[rws], q, diag["L"][rws], diag["U"][rws])
        cert = o.get("cert", 0.0)
        rows.append({"method": meth, "anchor": o.get("anchor", "source"), "brier": risk, "brier_source": base,
                     "gain_vs_source": base - risk, "gain_vs_own_anchor": own, "certificate": cert,
                     "accepted": bool(o.get("accepted", False)), "status": o["status"], "kkt": o.get("kkt"),
                     "changed": bool(np.max(np.abs(o["p"] - an)) > 1e-8) if meth != "source" else False,
                     "W": o.get("W", np.nan), "pair": o.get("pair"), "radius": o.get("r"),
                     "labels_feasible_own": bool(feas),
                     "violation": (cert - own) if (feas and o.get("certified")) else np.nan,
                     "degraded_when_feasible": bool(feas and o.get("certified") and own < -viol_tol)})
    return rows


# ---------------------------------------------------------------------------- controlled shift environments
def class_cell_law(f, y, idx, bins=4):
    K = bins * bins
    cnt = np.zeros((2, K))
    np.add.at(cnt, (y[idx], f[idx]), 1)
    prior = cnt.sum(1) / cnt.sum()
    law = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    return cnt, prior, law


def flow_coupling(law_c, cost, bins=4):
    """extreme point of {pi >= 0 on supp(law_c), same row/col marginals as law_c} minimising <cost, pi>
    (transportation LP = min-cost flow on the support graph). Exact marginal preservation."""
    P = law_c.reshape(bins, bins)
    sup = np.where(P.ravel() > 0)[0]
    a, b_ = np.divmod(sup, bins)
    rmask = P.sum(1) > 0
    cmask = P.sum(0) > 0
    Aeq = np.r_[np.array([(a == i) for i in np.where(rmask)[0]], float),
                np.array([(b_ == j) for j in np.where(cmask)[0]], float)]
    beq = np.r_[P.sum(1)[rmask], P.sum(0)[cmask]]
    res = linprog(cost.ravel()[sup], A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
    if not res.success:
        raise RuntimeError(f"flow LP failed: {res.status}")
    out = np.zeros(bins * bins)
    out[sup] = np.maximum(res.x, 0)
    return out / out.sum()


def env_laws(f, y, pool_idx, env, ds_key, protocol, bins=4):
    """target law over (class, fine cell) for one locked environment; built from the target pool (labels allowed
    here: benchmark construction)."""
    cnt, prior, law = class_cell_law(f, y, pool_idx, bins)
    new = law.copy()
    if env["kind"] == "flow":
        for c in (0, 1):
            if env["lam"] == 0:
                continue
            if env["cost"] == "random":
                cost = np.random.default_rng([protocol["env_lock"], ds_key, env["lock"], c]).uniform(size=bins * bins)
            elif env["cost"] == "comonotone":
                a, b_ = np.divmod(np.arange(bins * bins), bins)
                cost = (a * b_).astype(float)
            else:
                raise ValueError(env["cost"])
            new[c] = (1 - env["lam"]) * law[c] + env["lam"] * flow_coupling(law[c], cost, bins)
    elif env["kind"] == "tilt":
        a4 = np.arange(bins * bins) // bins
        t = law[1] * (1 + a4)
        new[1] = t / t.sum()
    else:
        raise ValueError(env["kind"])
    return {"prior": prior, "law": law, "new": new, "cnt": cnt}


def integrity(laws, bins=4):
    """marginal preservation and shift magnitude (benchmark construction diagnostics)."""
    res = {}
    for c in (0, 1):
        P, Q = laws["law"][c].reshape(bins, bins), laws["new"][c].reshape(bins, bins)
        res[f"class{c}"] = {"max_marginal_err_A": float(np.abs(P.sum(1) - Q.sum(1)).max()),
                            "max_marginal_err_B": float(np.abs(P.sum(0) - Q.sum(0)).max()),
                            "tv_coupling_shift": float(.5 * np.abs(P - Q).sum()),
                            "support_violation": float(Q.ravel()[P.ravel() == 0].sum()),
                            "max_dup_factor": float(np.max(np.where(laws["cnt"][c] > 0, Q.ravel() * laws["cnt"][c].sum()
                                                                    / np.maximum(laws["cnt"][c], 1), 0)))}
    return res


def sample_target(laws, f, y, pool_idx, n_t, rng, bins=4):
    """IID draws from the shifted law: multinomial over (class, cell), then uniform rows of the pool in that cell."""
    K = bins * bins
    probs = (laws["prior"][:, None] * laws["new"]).ravel()
    counts = rng.multinomial(n_t, probs / probs.sum())
    pf, py = f[pool_idx], y[pool_idx]
    out = []
    for j in np.nonzero(counts)[0]:
        c, e = divmod(j, K)
        rows = pool_idx[(py == c) & (pf == e)]
        out.append(rng.choice(rows, counts[j], replace=True))
    idx = np.concatenate(out)
    return idx[rng.permutation(len(idx))]


# --------------------------------------------------------------------------------------------- statistics
def paired_ci(x, B, seed, level=.95):
    """percentile bootstrap CI of the mean of paired differences x (units = seed x environment)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"mean": np.nan, "lo": np.nan, "hi": np.nan, "n": 0}
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), size=(B, len(x)))].mean(1)
    a = (1 - level) / 2
    return {"mean": float(x.mean()), "lo": float(np.quantile(bs, a)), "hi": float(np.quantile(bs, 1 - a)),
            "n": int(len(x))}


def selection_summary(df):
    """K2-style medians for the four graph comparators (H05/H06 on real data; reported, K2 gate logic)."""
    s = {}
    for key, meth in GRAPH_METHODS.items():
        g = df[df.method == meth]
        s[key] = {"median_cert": float(g.certificate.median()), "median_W": float(g.W.median())}
    return s


# ------------------------------------------------------------------------------------- data (K0-locked)
def load_manifest(cfg, here=HERE):
    """K0 manifest: deps_out['gcmr-K0'] -> bundled results copy -> repo results path."""
    cands = []
    dep = (cfg.get("deps_out") or {}).get("gcmr-K0")
    if dep:
        cands.append(Path(dep) / "benchmark_manifest.json")
    if cfg.get("manifest"):
        cands.append(Path(cfg["manifest"]))
    cands.append(here.parent / "results" / "gcmr-K0" / "out" / "benchmark_manifest.json")
    for p in cands:
        if p.exists():
            raw = p.read_bytes()
            return json.loads(raw), {"path": str(p), "sha256": hashlib.sha256(raw).hexdigest()}
    raise Blocked("K0 benchmark_manifest.json not found (deps_out / bundled results)")


def fetch_verified(name, manifest, workdir, cfg):
    """re-download by the manifest URL and verify member sha256 (stable) + archive sha256 (UCI static zips)."""
    import k0_benchmark as k0
    rec = manifest["datasets"].get(name)
    if not rec or rec.get("status") != "locked":
        raise Blocked(f"{name}: not locked in the K0 manifest")
    url = (cfg.get("urls") or {}).get(name, rec["url"])
    parser = (cfg.get("parsers") or {}).get(name, rec["parser"])
    dest = Path(workdir) / (name + ".bin")
    try:
        dl = k0.download(url, dest, timeout=int(cfg.get("timeout_s", 180)))
    except Exception as e:  # noqa: BLE001
        raise Blocked(f"{name}: download failed: {e}")
    try:
        df, files, info = PARSERS_EXTRA.get(parser, k0.PARSERS.get(parser))(dest)
    except Exception as e:  # noqa: BLE001  (archive no longer has the locked layout -> integrity failure)
        raise Blocked(f"{name}: archive does not parse with the K0 parser ({type(e).__name__}: {e}); "
                      f"archive sha256 {dl['sha256']}")
    exp = rec.get("member_sha256", {})
    bad = {k: (v, files.get(k)) for k, v in exp.items() if files.get(k) != v}
    if bad or not exp:
        raise Blocked(f"{name}: member sha256 mismatch vs K0 manifest: {bad}")
    arch_ok = dl["sha256"] == rec.get("download", {}).get("sha256")
    n = len(df)
    if n != rec["n_rows"]:
        raise Blocked(f"{name}: n_rows {n} != manifest {rec['n_rows']}")
    perm = np.random.default_rng(manifest["split_seed"]).permutation(n)
    a, b_ = int(.4 * n), int(.6 * n)
    split = {"train": np.sort(perm[:a]), "cal": np.sort(perm[a:b_]), "pool": np.sort(perm[b_:])}
    bs = rec["base_split"]
    chk = {"train": k0.idx_hash(split["train"]) == bs["train"]["sha256"],
           "cal": k0.idx_hash(split["cal"]) == bs["cal"]["sha256"],
           "target_pool": k0.idx_hash(split["pool"]) == bs["target_pool"]["sha256"]}
    if not all(chk.values()):
        raise Blocked(f"{name}: locked split hash mismatch {chk}")
    return df, split, {"url": url, "archive_sha256": dl["sha256"], "archive_sha256_matches_manifest": arch_ok,
                       "member_sha256_ok": True, "split_hash_ok": chk, "n_rows": n, "info_label": info.get("label")}


def p_default_csv(path):
    """smoke-test stand-in for the .xls parser (same columns, csv inside a zip)."""
    z = zipfile.ZipFile(path)
    name = [n for n in z.namelist() if n.endswith(".csv")][0]
    raw = z.read(name)
    df = pd.read_csv(io.BytesIO(raw))
    df["y"] = df["default payment next month"].astype(int)
    return df, {name: hashlib.sha256(raw).hexdigest()}, {"label": "default payment next month == 1",
                                                         "domain_meta": ["SEX"], "natural_split": None}


PARSERS_EXTRA = {"default_csv": p_default_csv}


def ds_key(name):
    return zlib.crc32(name.encode()) % (2 ** 31)
