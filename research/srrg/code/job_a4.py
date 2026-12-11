"""SRRG A4 — does the mechanism gain transfer to out-of-sample prediction?

Generators S1-S4 (n_train=512, n_val=256, n_test=2048, d=16), seeds 100..109, independent train/val/test draws.
Candidate = A2's selected_candidate (read from the A2 gate via cfg["deps_out"]["srrg-A2"]).
Matched geometry baselines (same anchors / folds / label budget / guard / KRR): raw local OPG KRR (matched raw of the
candidate), isotropic KRR, pooled HC3 KRR. Contextual: CatBoost (default + 2 predefined), ridge (default + 5).
KRR-geometry configs: successive one-factor from (tau=.03, eta=.75, alpha=1e-3): alpha .1 -> eta 0 -> tau .3 (only
if A2 kept H); <= 4 configs, selection on validation RMSE only; test evaluated once for the selected config.
Gate: median RMSE gain >= 5% vs the strongest matched geometry baseline on S2+S3 pooled (strongest = the baseline
with the smallest median gain) AND median RMSE increase <= 2% vs every matched geometry baseline on S1+S4 pooled.
"""
import os
import json
import numpy as np

from srrg_common import jobio, write_csv, dep_dir, read_json
import srrg_core as C
import srrg_data as D
import srrg_baselines as B

GENS = ["S1", "S2", "S3", "S4"]
CAND = {"srrg_aligned_cross": ("shared_cross", "shared_raw", True),
        "cross_only_unaligned": ("cross_unaligned", "ridge_split", False)}
GEOM_BASE = ["raw_opg_krr", "isotropic_krr", "pooled_hc3_krr"]


def _krr_val(Xtr, ytr, Xva, yva, M, alpha):
    m = C.KRR(M, alpha).fit(Xtr, ytr)
    return m, C.rmse(m.predict(Xva), yva)


def _metric(fit, tau, est, eta, d):
    g = fit["per_tau"].get(tau, {}).get(est) if fit["per_tau"] else None
    if g is None or not g["guard"]["active"] or eta == 0:
        return np.eye(d), bool(g and g["guard"]["active"])
    return C.metric_from_C(g["C"], eta), True


def successive(fit, est, uses_tau, keep_H, Xtr, ytr, Xva, yva):
    """successive one-factor search; returns (model, config, tried)"""
    d = Xtr.shape[1]
    tried = []

    def ev(tau, eta, alpha):
        M, act = _metric(fit, tau, est, eta, d)
        m, r = _krr_val(Xtr, ytr, Xva, yva, M, alpha)
        tried.append({"tau": tau, "eta": eta, "alpha": alpha, "val_rmse": r, "guard_active": act})
        return m, r

    best = None

    def consider(cfg):
        nonlocal best
        m, r = ev(*cfg)
        if best is None or r < best[1]:
            best = (m, r, cfg)

    consider((.03, .75, 1e-3))
    consider((.03, .75, 1e-1))
    a = best[2][2]
    consider((.03, 0.0, a))
    e = best[2][1]
    if uses_tau and keep_H and e != 0:
        consider((.3, e, a))
    return best[0], {"tau": best[2][0], "eta": best[2][1], "alpha": best[2][2], "val_rmse": best[1]}, tried


def _scores(pred, y):
    r = C.rmse(pred, y)
    return {"test_rmse": r, "test_mae": float(np.mean(np.abs(pred - y))),
            "test_r2": float(1 - np.mean((pred - y) ** 2) / np.var(y))}


def _item(it):
    gen, seed, selected = it
    cand_est, raw_est, keep_H = CAND[selected]
    dat = D.a4_data(gen, seed)
    tr, va, te = dat["train"], dat["val"], dat["test"]
    mu, sd, _ = C.standardize_fit(tr["X"])
    Xtr, Xva, Xte = [(s["X"] - mu) / sd for s in (tr, va, te)]
    ytr, yva, yte = tr["y"], va["y"], te["y"]
    d = Xtr.shape[1]
    taus = (.03, .3) if keep_H else (.03,)
    mode = "group_balanced" if gen == "S3" else "random"
    methods = tuple(sorted({cand_est, raw_est, "shared_hc3"}))
    fit = C.fit_local_geometry(Xtr, ytr, seed, taus=taus, n_perm=19, split_mode=mode, groups=tr["groups"],
                               methods=methods)
    Ptrue = C.projector_from_basis(sd[:, None] * D.true_basis(gen, dat["U"], d))
    r_true = D.true_rank(gen)
    rows = []
    geo = {"candidate": (cand_est, True), "raw_opg_krr": (raw_est, keep_H), "pooled_hc3_krr": ("shared_hc3", True)}
    for name, (est, uses_tau) in geo.items():
        m, cfg, tried = successive(fit, est, uses_tau, keep_H, Xtr, ytr, Xva, yva)
        g = fit["per_tau"][.03][est] if fit["per_tau"] else None
        proj = C.subspace_error(g["C"], Ptrue, r_true) if g is not None else None
        rows.append(dict(gen=gen, seed=seed, method=name, estimator=est, n_configs=len(tried),
                         selected=json.dumps(cfg), tried=json.dumps(tried), val_rmse=cfg["val_rmse"],
                         guard_active_tau03=None if g is None else g["guard"]["active"],
                         guard_p_tau03=None if g is None else g["guard"]["p"], true_proj_err_tau03=proj,
                         **_scores(m.predict(Xte), yte)))
    best = None
    tried = []
    for a in (1e-3, 1e-1):
        m, r = _krr_val(Xtr, ytr, Xva, yva, None, a)
        tried.append({"alpha": a, "val_rmse": r})
        if best is None or r < best[1]:
            best = (m, r, a)
    rows.append(dict(gen=gen, seed=seed, method="isotropic_krr", estimator="identity", n_configs=2,
                     selected=json.dumps({"alpha": best[2]}), tried=json.dumps(tried), val_rmse=best[1],
                     **_scores(best[0].predict(Xte), yte)))
    for name, make, cfgs in (("catboost", lambda c: B.CatBoostAdapter(c, seed=seed), B.CATBOOST_CONFIGS),
                             ("ridge", lambda c: B.RidgeAdapter(c), B.RIDGE_CONFIGS)):
        m, c, tr_ = B.select_by_val(make, cfgs, Xtr, ytr, Xva, yva)
        rows.append(dict(gen=gen, seed=seed, method=name, estimator="contextual", n_configs=len(tr_),
                         selected=json.dumps(c), tried=json.dumps(tr_), val_rmse=min(t["val_rmse"] for t in tr_),
                         **_scores(m.predict(Xte), yte)))
    for r in rows:
        r.update(reject_count=fit["diag"].get("reject_count"), coverage_fallback=fit["diag"].get("coverage_fallback"),
                 k=fit["diag"]["k"])
    return rows


def gate(rows, gain_min=0.05, harm_max=0.02):
    """pure gate logic (unit-tested)"""
    def rm(gen_set, method):
        return {(r["gen"], r["seed"]): r["test_rmse"] for r in rows if r["gen"] in gen_set and r["method"] == method}
    out = {"target_pool": {}, "control_pool": {}}
    cand_t = rm({"S2", "S3"}, "candidate")
    for b in GEOM_BASE:
        bb = rm({"S2", "S3"}, b)
        gains = [1 - cand_t[k] / bb[k] for k in cand_t if k in bb]
        out["target_pool"][b] = {"median_gain": float(np.median(gains)), "n": len(gains),
                                 "wins": int(sum(g > 0 for g in gains))}
    strongest = min(out["target_pool"], key=lambda b: out["target_pool"][b]["median_gain"])
    cand_c = rm({"S1", "S4"}, "candidate")
    for b in GEOM_BASE:
        bb = rm({"S1", "S4"}, b)
        inc = [cand_c[k] / bb[k] - 1 for k in cand_c if k in bb]
        out["control_pool"][b] = {"median_increase": float(np.median(inc)), "n": len(inc)}
    worst = max(out["control_pool"], key=lambda b: out["control_pool"][b]["median_increase"])
    p1 = out["target_pool"][strongest]["median_gain"] >= gain_min
    p2 = out["control_pool"][worst]["median_increase"] <= harm_max
    out.update(strongest_matched_baseline=strongest, worst_control_baseline=worst, target_pass=bool(p1),
               control_pass=bool(p2), passed=bool(p1 and p2))
    return out


def read_a2(cfg):
    d = dep_dir(cfg, "srrg-A2")
    if d is None:
        return None, "A2 output directory not found (cfg.deps_out['srrg-A2'])"
    for fn in ("gate.json", "a2.json"):
        p = os.path.join(d, fn)
        if os.path.exists(p):
            j = read_json(p)
            ev = j.get("evidence", {})
            sel = ev.get("selected_candidate")
            if sel in CAND:
                if fn == "gate.json" and j.get("status") != "PASS":
                    return None, f"A2 gate status {j.get('status')}"
                return {"selected_candidate": sel, "keep_H": bool(ev.get("keep_H")), "source": p}, None
            return None, f"A2 selected_candidate={sel!r} is not runnable"
    return None, "A2 gate.json/a2.json missing"


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    a2, err = read_a2(cfg)
    if a2 is None:
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"reason": err}, "decision": "A4 not run: " + err}
    seeds = list(range(100, 100 + int(cfg.get("n_seeds", 2 if smoke else 10))))
    jobio.stage(f"fit {len(GENS)}x{len(seeds)} candidate={a2['selected_candidate']}")
    items = [(g, s, a2["selected_candidate"]) for g in GENS for s in seeds]
    rows = [r for x in jobio.pmap(_item, items) for r in x]
    write_csv(os.path.join(out, "a4_per_seed.csv"), rows)
    jobio.stage("gate")
    gt = gate(rows)
    ctx = {}
    for gs, nm in ((("S2", "S3"), "S2S3"), (("S1", "S4"), "S1S4")):
        for b in ("catboost", "ridge"):
            c = {(r["gen"], r["seed"]): r["test_rmse"] for r in rows if r["gen"] in gs and r["method"] == "candidate"}
            bb = {(r["gen"], r["seed"]): r["test_rmse"] for r in rows if r["gen"] in gs and r["method"] == b}
            ctx[f"{nm}|{b}"] = float(np.median([c[k] / bb[k] for k in c if k in bb]))
    per_gen = {}
    for g in GENS:
        for mth in ["candidate"] + GEOM_BASE + ["catboost", "ridge"]:
            v = [r["test_rmse"] for r in rows if r["gen"] == g and r["method"] == mth]
            per_gen[f"{g}|{mth}"] = float(np.median(v))
    proj = {}
    for g in GENS:
        for mth in ("candidate", "raw_opg_krr", "pooled_hc3_krr"):
            v = [r["true_proj_err_tau03"] for r in rows if r["gen"] == g and r["method"] == mth
                 and r.get("true_proj_err_tau03") is not None]
            act = [r["guard_active_tau03"] for r in rows if r["gen"] == g and r["method"] == mth]
            proj[f"{g}|{mth}"] = {"median_true_proj_err": float(np.median(v)) if v else None,
                                  "guard_activation_rate": float(np.mean(act)) if act else None}
    criteria = {"target": ">=5% median RMSE gain vs strongest matched geometry baseline on S2+S3 pooled",
                "control": "<=2% median RMSE increase on S1+S4 pooled (vs every matched geometry baseline)",
                "matched_geometry_baselines": GEOM_BASE, "selection": "validation RMSE only; test once",
                "seeds": [seeds[0], seeds[-1]], "n_train": 512, "n_val": 256, "n_test": 2048, "d": 16}
    evidence = {"a2": a2, "gate": gt, "contextual_median_rmse_ratio_cand_over": ctx,
                "median_test_rmse": per_gen, "geometry": proj, "smoke": smoke,
                "evidence_paths": ["a4.json", "a4_per_seed.csv"]}
    jobio.dump(os.path.join(out, "a4.json"), {"criteria": criteria, "evidence": evidence})
    dec = ("prediction gain transfers: B2 may proceed (with A5)" if gt["passed"] else
           "no out-of-sample gain at the preregistered threshold: stop prediction confirmation (negative result kept)")
    return {"status": "PASS" if gt["passed"] else "FAIL", "criteria": criteria, "evidence": evidence,
            "decision": ("SMOKE: " if smoke else "") + dec}


if __name__ == "__main__":
    jobio.run(main)
