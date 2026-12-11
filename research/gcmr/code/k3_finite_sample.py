"""GCMR K3: finite-sample usefulness of the certificate vs strong baselines, and harm under invisible violation.

Registry K3: n in {1000, 12000}; regimes IID / valid coupling shift / unidentifiable violation (label flip); 12 seeds;
methods: source smoothed joint (anchor), Naive Bayes, source CatBoost (default; no regularized config is registered),
prior-only repair, one-view repair, Brier max-entropy, reference projection (GCMR, all two-view moments).
Secondary: GCMR repair of the CatBoost anchor. Generator = spec/pilot.py law (gcmr_synth.pilot_*), n_train=n_cal=n_target=n.
Gate: valid shift median certificate >= 0.002 at >= one n; no violation when labels feasible; IID median degradation
<= 0.001 (each n). Invalid shift reported separately (assumption_failure.csv), no detection promise.
"""
import sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import gcmr_core as gc  # noqa: E402
import gcmr_synth as gs  # noqa: E402

D = 4
NS = [1000, 12000]
REGIMES = ["iid", "coupling_shift", "label_flip"]
SEEDS = list(range(3500, 3512))                  # 12 new locked seeds (pilot used 3400-3411)
DELTA = .05
CERT_MIN = .002
IID_DEG_MAX = .001
VIOL_TOL = 1e-7
CERT_METHODS = ["GCMR", "one_view", "prior_only", "GCMR_catboost"]


def catboost_anchor(train, seed, iterations=None):
    """CatBoost default params on raw source-train rows (2 categorical views); predicts the 16 cells."""
    from catboost import CatBoostClassifier
    cnt = train.reshape(2, -1)
    cells = np.arange(D * D)
    X = np.r_[np.repeat(cells, cnt[0]), np.repeat(cells, cnt[1])]
    y = np.r_[np.zeros(cnt[0].sum(), int), np.ones(cnt[1].sum(), int)]
    perm = np.random.default_rng(seed).permutation(len(y))       # rows in random order (no class-sorted file)
    X, y = X[perm], y[perm]
    Xf = np.c_[X // D, X % D].astype(int)
    kw = dict(random_seed=seed, verbose=0, thread_count=1, allow_writing_files=False)
    if iterations:
        kw["iterations"] = iterations
    m = CatBoostClassifier(**kw)
    m.fit(Xf, y, cat_features=[0, 1])
    return m.predict_proba(np.c_[cells // D, cells % D].astype(int))[:, 1]


def run_one(item):
    regime, n, seed, cb_iter = item
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    source, target = gs.pilot_regime(regime, rng)
    train, cal, test = (gs.pilot_sample(source, n, rng), gs.pilot_sample(source, n, rng),
                        gs.pilot_sample(target, n, rng))       # three independent draws (split independence)
    # ---------------------------------------------- inference (target features only)
    w = test.sum(0).ravel() / n
    b = gs.smoothed_anchor(train)
    nb = gs.naive_bayes(train)
    t1 = time.perf_counter()
    cb = catboost_anchor(train, seed, cb_iter)
    cb_s = time.perf_counter() - t1
    G2 = gs.two_view_groups(D, D)
    G1 = G2[:D]
    G0 = np.ones((1, D * D))
    pos = lambda G: G @ cal[1].ravel() / n  # noqa: E731
    neg = lambda G: G @ cal[0].ravel() / n  # noqa: E731
    fam = {}
    for name, G in (("all", G2), ("one", G1), ("prior", G0)):
        r = gc.hoeffding_radius(2 * len(G), n, n, DELTA)      # pilot convention: each method's own family size
        fam[name] = (G, *gc.bands(G, w, pos(G), neg(G), r), r)
    out = {}
    G, L, U, r = fam["all"]
    out["source"] = {"p": b, "cert": 0.0, "status": "ok", "fam": "all"}
    out["naive_bayes"] = {"p": nb, "cert": 0.0, "status": "ok", "fam": "all"}
    out["catboost"] = {"p": cb, "cert": 0.0, "status": "ok", "fam": "all"}
    for meth, fname, anchor in (("GCMR", "all", b), ("one_view", "one", b), ("prior_only", "prior", b),
                                ("GCMR_catboost", "all", cb)):
        Gf, Lf, Uf, _ = fam[fname]
        rp = gc.repair(w, anchor, Gf, Lf, Uf)
        out[meth] = {"p": rp["p"], "cert": rp["cert"], "status": rp["status"], "fam": fname, "anchor": anchor,
                     "kkt": rp["kkt"], "accepted": rp["accepted"]}
    me = gc.repair(w, b, G, L, U, reference=np.full_like(b, .5), gate=False)
    out["max_entropy_brier"] = {"p": me["p"] if me["status"] == "ok" else b, "cert": 0.0, "status": me["status"],
                                "fam": "all"}
    # ---------------------------------------------- evaluation (after freeze)
    q = test[1].ravel() / n
    base = gc.evaluate_brier(w, q, b)
    rows = []
    for meth, o in out.items():
        Gf, Lf, Uf, rf = fam[o["fam"]]
        risk = gc.evaluate_brier(w, q, o["p"])
        anchor = o.get("anchor", b)
        own_gain = gc.evaluate_brier(w, q, anchor) - risk           # gain vs the method's own anchor
        feas = gc.labels_feasible(Gf, q, Lf, Uf)
        rows.append({"regime": regime, "n": n, "seed": seed, "method": meth, "brier": risk, "gain_vs_source": base - risk,
                     "gain_vs_own_anchor": own_gain, "certificate": o["cert"], "status": o["status"],
                     "accepted": bool(o.get("accepted", False)), "kkt": o.get("kkt"),
                     "changed": bool(np.max(np.abs(o["p"] - anchor)) > 1e-8),
                     "labels_feasible_own_family": feas,
                     "labels_feasible_all": gc.labels_feasible(G, q, L, U), "radius": rf,
                     "violation": (o["cert"] - own_gain) if (feas and meth in CERT_METHODS) else np.nan,
                     "catboost_seconds": cb_s, "seconds": time.perf_counter() - t0})
    return rows


def summarize(df):
    g = df.groupby(["regime", "n", "method"])
    return g.agg(brier_mean=("brier", "mean"), brier_median=("brier", "median"),
                 gain_mean=("gain_vs_source", "mean"), gain_median=("gain_vs_source", "median"),
                 own_gain_median=("gain_vs_own_anchor", "median"),
                 cert_mean=("certificate", "mean"), cert_median=("certificate", "median"),
                 changed=("changed", "sum"), accepted=("accepted", "sum"),
                 feasible=("labels_feasible_own_family", "sum"),
                 failures=("status", lambda s: int((s != "ok").sum())),
                 degraded_vs_source=("gain_vs_source", lambda a: int((a < -1e-8).sum())),
                 degraded_vs_own_anchor=("gain_vs_own_anchor", lambda a: int((a < -1e-8).sum())),
                 max_violation=("violation", "max"), n_seeds=("seed", "nunique")).reset_index()


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    seeds = cfg.get("seeds", SEEDS[:2] if smoke else SEEDS)
    ns = cfg.get("ns", [300, 1000] if smoke else NS)
    cb_iter = cfg.get("catboost_iterations", 50 if smoke else None)       # None = CatBoost default (1000)
    dep = (cfg.get("deps_out") or {}).get("gcmr-K0")
    dep_info = None
    if dep:
        import json
        gp = Path(dep) / "gate.json"
        dep_info = {"dir": str(dep), "gate": json.loads(gp.read_text()).get("status") if gp.exists() else None,
                    "benchmark_manifest_sha256": jobio.sha256_of((Path(dep) / "benchmark_manifest.json").read_bytes())
                    if (Path(dep) / "benchmark_manifest.json").exists() else None}
    items = [(rg, n, sd, cb_iter) for rg in REGIMES for n in ns for sd in seeds]
    # heaviest first (n=12000 CatBoost) for better pool balance
    items.sort(key=lambda x: -x[1])
    jobio.stage(f"runs x{len(items)}")
    rows = [r for rs in jobio.pmap(run_one, items) for r in rs]
    df = pd.DataFrame(rows).sort_values(["regime", "n", "seed", "method"]).reset_index(drop=True)
    df.to_csv(Path(out) / "results_raw.csv", index=False)
    valid = df[df.regime.isin(["iid", "coupling_shift"])]
    invalid = df[df.regime == "label_flip"]
    valid.to_csv(Path(out) / "finite_sample.csv", index=False)
    invalid.to_csv(Path(out) / "assumption_failure.csv", index=False)
    summ = summarize(df)
    summ.to_csv(Path(out) / "summary.csv", index=False)
    jobio.stage("gate")
    g = df[df.method == "GCMR"]
    cert_med = {int(n): float(g[(g.regime == "coupling_shift") & (g.n == n)].certificate.median()) for n in ns}
    iid_deg = {int(n): float((-g[(g.regime == "iid") & (g.n == n)].gain_vs_source).median()) for n in ns}
    viol = df.violation.dropna()
    max_viol = float(viol.max()) if len(viol) else -np.inf
    c1 = any(v >= CERT_MIN for v in cert_med.values())
    c2 = max_viol <= VIOL_TOL
    c3 = all(v <= IID_DEG_MAX for v in iid_deg.values())
    lf = invalid[invalid.method == "GCMR"]
    evidence = {"valid_shift_median_cert_GCMR": cert_med, "iid_median_degradation_GCMR": iid_deg,
                "max_violation_feasible_labels": max_viol, "n_violation_checks": int(len(viol)),
                "label_flip_GCMR": {"labels_feasible": int(lf.labels_feasible_own_family.sum()),
                                    "changed": int(lf.changed.sum()),
                                    "degraded": int((lf.gain_vs_source < -1e-8).sum()), "n": int(len(lf)),
                                    "mean_gain": float(lf.gain_vs_source.mean())},
                "valid_shift_mean_brier": {f"{m}@{n}": float(df[(df.regime == "coupling_shift") & (df.n == n) &
                                                                (df.method == m)].brier.mean())
                                           for m in df.method.unique() for n in ns},
                "catboost_seconds_max": float(df.catboost_seconds.max()), "k0_dependency": dep_info}
    criteria = {"valid_shift_median_cert_min": CERT_MIN, "valid_shift_cert_ok_at_some_n": bool(c1),
                "no_violation_when_feasible": bool(c2), "violation_tol": VIOL_TOL,
                "iid_median_degradation_max": IID_DEG_MAX, "iid_degradation_ok_all_n": bool(c3)}
    passed = c1 and c2 and c3
    dec = ("K3 PASS: certificate useful under valid coupling shift, never violated on feasible labels, IID safe. "
           "Label-flip harm reported separately; no detection claim." if passed else
           "K3 FAIL: certificate not useful / violated / IID degradation -> stop expansion (K4-K6 blocked).")
    if smoke:
        dec = "SMOKE run (2 seeds, small n, 50 CatBoost iterations): not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence, "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
