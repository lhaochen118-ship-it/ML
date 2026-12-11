"""SRRG A3 — spurious signal under the null, curvature and group-shared errors.

Full local pipeline (section 03): n=512, d=16, R=2 random 50/50 row folds, 48 X-only anchors, k=max(64,3d)=64
per fold, Gaussian weights (median bandwidth), WLS, H (tau=.03), cross; permutation guard with 19 permutations
(active iff observed max(lambda_max,0) exceeds all 19 permuted values).
Regimes (shared X / noise draw per seed -> paired): null (y=.5 eps; seeds 300..399), smooth sin(z1)+.5 z2^2,
oscillatory sin(5 z1)+.5 z2^2 (S2 heteroskedastic noise), group = smooth + shared N(0,1) per spatial cluster
(negative control; row split and group-aware split). Signal regimes seeds 300..329.
Curvature: noiseless companion fit (labels = f) on the same folds/anchors measures pure curvature bias;
k2=min(2k,n_fold) is run only for regimes where curvature is evident (median noiseless rel. error > 0.10).
Gate: null fallback >= 90/100 for the aligned AND the unaligned cross guard (A2 decides which is used).
"""
import os
import numpy as np

from srrg_common import jobio, write_csv
import srrg_core as C
import srrg_data as D

TAU = .03
N_PERM = 19
CURV_THRESH = 0.10
METH = ("shared_cross", "cross_unaligned", "shared_raw", "ridge_split", "shared_pooled", "shared_hc3",
        "shared_oracle_debias")


def _prep(seed):
    dat = D.a3_data(seed)
    X = dat["X"]
    mu, sd, _ = C.standardize_fit(X)
    Xs = (X - mu) / sd
    Ps = C.projector_from_basis(sd[:, None] * dat["U"])        # true subspace in standardised coordinates
    return dat, Xs, sd, Ps


def _errors(fit, reg, grad_s, Ps, Gstar, prefix, use_extra=False):
    res = fit["per_tau"][TAU]
    v = fit["valid"]
    T = C.target_H(res["H"], grad_s[fit["anchors"]], v)
    PT = C.top_projector(T, 2)
    out = []
    for m in METH:
        if m not in res:
            continue
        M = res["extra"][m][0] if use_extra else res[m]["C"]
        out.append({"regime": reg, "variant": prefix, "method": m,
                    "rel_err_Htarget": C.relative_matrix_error(M, T), "proj_err_Htarget": C.subspace_error(M, PT, 2),
                    "rel_err_Gstar": C.relative_matrix_error(M, Gstar), "true_proj_err": C.subspace_error(M, Ps, 2),
                    "trace": float(np.trace(M)), "trace_T": float(np.trace(T)),
                    "active": None if use_extra else res[m]["guard"]["active"],
                    "p": None if use_extra else res[m]["guard"]["p"]})
    return out


def _item(it):
    seed, signal, k = it
    dat, Xs, sd, Ps = _prep(seed)
    rows = []
    fit = C.fit_local_geometry(Xs, dat["null"]["y"], seed, taus=(TAU,), n_perm=N_PERM, k=k,
                               methods=("shared_cross", "cross_unaligned"))
    dg = fit["diag"]
    for m in ("shared_cross", "cross_unaligned"):
        g = fit["per_tau"][TAU][m]["guard"] if fit["per_tau"] else {"active": False, "p": None}
        rows.append({"seed": seed, "regime": "null", "variant": f"k{dg['k']}", "method": m, "active": g["active"],
                     "p": g["p"], "S_obs": g.get("S_obs"), "S_perm_max": g.get("S_perm_max"),
                     "reject_count": dg["reject_count"], "coverage_fallback": dg["coverage_fallback"]})
    if not signal:
        return rows
    for reg in ("smooth", "oscillatory", "group"):
        lab = dat[reg]
        grad_s = lab["grad"] * sd
        Gstar = (grad_s[:, :, None] * grad_s[:, None, :]).mean(0)
        splits = [("random", None)] + ([("group_aware", dat["groups"])] if reg == "group" else [])
        for mode, grp in splits:
            fit = C.fit_local_geometry(Xs, lab["y"], seed, taus=(TAU,), n_perm=N_PERM, k=k, split_mode=mode,
                                       groups=grp, s2=lab["s2"], methods=METH, extra_labels=lab["f"][None])
            tag = f"k{fit['diag']['k']}_{mode}"
            for r in _errors(fit, reg, grad_s, Ps, Gstar, tag + "_noisy"):
                rows.append(dict(r, seed=seed, reject_count=fit["diag"]["reject_count"]))
            if reg != "group":
                for r in _errors(fit, reg, grad_s, Ps, Gstar, tag + "_noiseless", use_extra=True):
                    rows.append(dict(r, seed=seed, reject_count=fit["diag"]["reject_count"]))
    return rows


def _sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def null_gate(rows, n_null, thresh_frac=0.90):
    out = {}
    for m in ("shared_cross", "cross_unaligned"):
        rr = _sel(rows, regime="null", method=m)
        fb = sum(1 for r in rr if not r["active"])
        out[m] = {"fallback": fb, "n": len(rr), "pass": bool(len(rr) == n_null and fb >= thresh_frac * n_null)}
    return out


def main(cfg, out):
    from scipy.stats import wilcoxon
    smoke = bool(cfg.get("smoke"))
    n_null = int(cfg.get("n_null", 6 if smoke else 100))
    n_sig = int(cfg.get("n_signal", 3 if smoke else 30))
    k1 = 64                                              # max(64, 3d), d=16
    jobio.stage(f"phase1 null={n_null} signal={n_sig}")
    items = [(300 + i, i < n_sig, k1) for i in range(n_null)]
    rows = [r for x in jobio.pmap(_item, items) for r in x]

    jobio.stage("curvature / group analysis")
    curv = {}
    for reg in ("smooth", "oscillatory"):
        curv[reg] = {}
        for m in ("shared_cross", "cross_unaligned"):
            nl = [r["rel_err_Htarget"] for r in _sel(rows, regime=reg, method=m, variant=f"k{k1}_random_noiseless")]
            nz = [r["rel_err_Htarget"] for r in _sel(rows, regime=reg, method=m, variant=f"k{k1}_random_noisy")]
            curv[reg][m] = {"median_noiseless_rel_err": float(np.median(nl)), "median_noisy_rel_err": float(np.median(nz)),
                            "curvature_evident": bool(np.median(nl) > CURV_THRESH)}
    k2_regs = [reg for reg in curv if any(v["curvature_evident"] for v in curv[reg].values())]
    k2 = min(2 * k1, 256)
    if k2_regs:
        jobio.stage(f"phase2 k2={k2} for {k2_regs}")
        rows2 = [r for x in jobio.pmap(_item, [(300 + i, True, k2) for i in range(n_sig)]) for r in x]
        rows += [r for r in rows2 if r["regime"] in k2_regs]
        for reg in k2_regs:
            for m in ("shared_cross", "cross_unaligned"):
                nl = [r["rel_err_Htarget"] for r in _sel(rows2, regime=reg, method=m, variant=f"k{k2}_random_noiseless")]
                nz = [r["rel_err_Htarget"] for r in _sel(rows2, regime=reg, method=m, variant=f"k{k2}_random_noisy")]
                curv[reg][m]["k2"] = {"k": k2, "median_noiseless_rel_err": float(np.median(nl)),
                                      "median_noisy_rel_err": float(np.median(nz))}
    group = {}
    for m in ("shared_cross", "cross_unaligned", "shared_hc3"):
        for mode in ("random", "group_aware"):
            gr = {r["seed"]: r for r in _sel(rows, regime="group", method=m, variant=f"k{k1}_{mode}_noisy")}
            sm = {r["seed"]: r for r in _sel(rows, regime="smooth", method=m, variant=f"k{k1}_random_noisy")}
            dtr = np.array([(gr[s]["trace"] - sm[s]["trace"]) / sm[s]["trace_T"] for s in sorted(gr) if s in sm])
            try:
                p = float(wilcoxon(dtr, alternative="greater").pvalue) if len(dtr) >= 3 and np.any(dtr != 0) else 1.0
            except ValueError:
                p = 1.0
            group[f"{m}|{mode}"] = {"median_rel_trace_shift": float(np.median(dtr)) if len(dtr) else None,
                                    "wilcoxon_greater_p": p,
                                    "bias_detected": bool(len(dtr) and np.median(dtr) > 0 and p < 0.05),
                                    "median_rel_err_Htarget": float(np.median([r["rel_err_Htarget"] for r in gr.values()]))}
    power = {}
    for reg in ("smooth", "oscillatory", "group"):
        for m in ("shared_cross", "cross_unaligned"):
            rr = _sel(rows, regime=reg, method=m, variant=f"k{k1}_random_noisy")
            power[f"{reg}|{m}"] = float(np.mean([r["active"] for r in rr])) if rr else None
    h15 = {}
    for reg in ("smooth", "oscillatory"):
        for m in METH:
            rr = _sel(rows, regime=reg, method=m, variant=f"k{k1}_random_noisy")
            h15[f"{reg}|{m}"] = {"median_rel_err_Htarget": float(np.median([r["rel_err_Htarget"] for r in rr])),
                                 "median_true_proj_err": float(np.median([r["true_proj_err"] for r in rr]))}
    write_csv(os.path.join(out, "a3_per_seed.csv"), rows)

    ng = null_gate(rows, n_null)
    passed = all(v["pass"] for v in ng.values())
    curvature_any = any(v["curvature_evident"] for reg in curv.values() for v in reg.values())
    group_any = any(v["bias_detected"] for k, v in group.items() if k.endswith("|random"))
    criteria = {"null_fallback": ">= 90/100 null seeds fall back to M=I (aligned and unaligned cross guards)",
                "n_perm": N_PERM, "guard": "active iff S_obs > all permuted S; S=max(lambda_max(C),0)",
                "curvature_evident_rule": f"median noiseless rel. matrix error vs H-target > {CURV_THRESH}",
                "group_bias_rule": "Wilcoxon (one-sided) on paired relative trace shift group-smooth, p<0.05 & median>0",
                "n": 512, "d": 16, "k": k1, "tau": TAU, "seeds_null": [300, 300 + n_null - 1],
                "seeds_signal": [300, 300 + n_sig - 1]}
    evidence = {"null_guard": ng, "curvature": curv, "k2_run_for": k2_regs, "group_negative_control": group,
                "activation_rate": power, "h15_estimator_comparison": h15,
                "claim_unbiased_allowed": bool(not curvature_any and not group_any),
                "curvature_bias_detected": curvature_any, "group_dependence_bias_detected": group_any,
                "smoke": smoke, "evidence_paths": ["a3.json", "a3_per_seed.csv"]}
    jobio.dump(os.path.join(out, "a3.json"), {"criteria": criteria, "evidence": evidence})
    decision = ("null guard calibrated (fallback >= 90%)" if passed else
                "null guard NOT calibrated: one corrective guard revision allowed, then stop") + \
               ("; do NOT claim unbiasedness (curvature and/or group dependence bias present)"
                if not evidence["claim_unbiased_allowed"] else "")
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence,
            "decision": ("SMOKE: " if smoke else "") + decision}


if __name__ == "__main__":
    jobio.run(main)
