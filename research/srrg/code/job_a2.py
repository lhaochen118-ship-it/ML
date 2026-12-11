"""SRRG A2 — does H alignment add value beyond shrinkage? Is cross worth it?

4 regimes (balanced_isotropic, anisotropic, rot45, rot90) x 30 new seeds (200..229), d=12, n=32/fold, noise=1,
scale=.15 for the last 3, tau=.03, 48 anchors (pilot design). Methods: raw ridge (ridge_split), unaligned cross,
aligned cross (shared_cross), matched raw aligned (shared_raw), pooled same H, pooled HC3, oracle (+ OLS raw_split).
Targets: H-target mean (H g)(H g)^T (pilot definition) and true g target (mean g g^T, projector span(e1,e2)).

Gate (registry, literal reading recorded in IMPLEMENTATION_NOTES.md):
 H:     on BOTH rot45 and rot90: median rel. matrix error(aligned cross) <= 0.90 * median(unaligned cross)
        AND median true-projector error(aligned) - median(unaligned) <= 0.02.
 cand:  aligned cross if H passes, else unaligned cross (cross-only pivot, name change recorded).
 Cross: median rel. error(cand) <= 0.85 * median(matched raw) in >= 2 of the 3 anisotropic regimes
        AND median rel. error(cand) < median(pooled HC3) in at least one regime.
 PASS iff Cross passes (selected_candidate tells A4/B1 what to run); FAIL -> stop SRRG, keep pooled baseline only.
"""
import os
import numpy as np

from srrg_common import jobio, write_csv
import srrg_core as C
import srrg_data as D

TAU = .03
REGIMES = ["balanced_isotropic", "anisotropic", "rot45", "rot90"]
ANISO = ["anisotropic", "rot45", "rot90"]
ROT = ["rot45", "rot90"]
LABEL = {"ridge_split": "raw_ridge_unaligned", "cross_unaligned": "unaligned_cross", "shared_cross": "aligned_cross",
         "shared_raw": "raw_aligned", "shared_pooled": "pooled_same_H", "shared_hc3": "pooled_hc3",
         "shared_oracle_debias": "oracle", "raw_split": "raw_ols"}


def _item(it):
    regime, seed = it
    Xn, Y, g, s2 = D.a2_data(seed, regime)
    n = Xn.shape[2]
    ds = C.design_stats(Xn, np.full(Xn.shape[:3], 1.0 / n))
    m = C.local_matrices(ds, Y[None], TAU, s2=s2)
    v = ds["valid"]
    T = C.target_H(m["H"], g, v)
    PT = C.top_projector(T, 2)
    Ttrue = C.outer(g[v], g[v]).mean(0)
    Ptrue = C.projector_from_basis(np.eye(g.shape[1])[:, :2])
    rows = []
    for meth in C.METHODS:
        M = C.aggregate(m[meth], v)[0]
        rows.append({"regime": regime, "seed": seed, "method": LABEL[meth], "estimator": meth,
                     "rel_matrix_error_Htarget": C.relative_matrix_error(M, T),
                     "projector_error_Htarget": C.subspace_error(M, PT, 2),
                     "rel_matrix_error_true": C.relative_matrix_error(M, Ttrue),
                     "true_projector_error": C.subspace_error(M, Ptrue, 2),
                     "n_valid_anchors": int(v.sum())})
    return rows


def _med(rows, regime, method, key):
    return float(np.median([r[key] for r in rows if r["regime"] == regime and r["method"] == method]))


def decide(rows, regimes=REGIMES, key="rel_matrix_error_Htarget"):
    """pure gate logic (unit-tested). Returns dict with selected_candidate etc."""
    med = {(rg, m): _med(rows, rg, m, key) for rg in regimes for m in set(r["method"] for r in rows)}
    medp = {(rg, m): _med(rows, rg, m, "true_projector_error") for rg in regimes for m in set(r["method"] for r in rows)}
    h_detail = {}
    for rg in ROT:
        red = 1 - med[(rg, "aligned_cross")] / med[(rg, "unaligned_cross")]
        dproj = medp[(rg, "aligned_cross")] - medp[(rg, "unaligned_cross")]
        h_detail[rg] = {"reduction_vs_unaligned": red, "true_projector_increase": dproj,
                        "pass": bool(red >= 0.10 and dproj <= 0.02)}
    keep_H = all(h_detail[rg]["pass"] for rg in ROT)
    cand, raw = ("aligned_cross", "raw_aligned") if keep_H else ("unaligned_cross", "raw_ridge_unaligned")
    c_detail = {}
    for rg in regimes:
        red = 1 - med[(rg, cand)] / med[(rg, raw)]
        c_detail[rg] = {"reduction_vs_matched_raw": red, "pass_15pct": bool(red >= 0.15) if rg in ANISO else None,
                        "cand_median": med[(rg, cand)], "hc3_median": med[(rg, "pooled_hc3")],
                        "beats_hc3": bool(med[(rg, cand)] < med[(rg, "pooled_hc3")])}
    n15 = sum(1 for rg in ANISO if c_detail[rg]["pass_15pct"])
    nhc3 = sum(1 for rg in regimes if c_detail[rg]["beats_hc3"])
    cross_pass = n15 >= 2 and nhc3 >= 1
    if cross_pass:
        sel = "srrg_aligned_cross" if keep_H else "cross_only_unaligned"
    else:
        sel = "none_pooled_baseline_only"
    return {"keep_H": keep_H, "H_detail": h_detail, "candidate_estimator": cand, "matched_raw": raw,
            "cross_detail": c_detail, "n_aniso_regimes_ge15pct": n15, "n_regimes_beating_hc3": nhc3,
            "cross_pass": cross_pass, "selected_candidate": sel,
            "method_name": {"srrg_aligned_cross": "SRRG (shared-resolution aligned cross)",
                            "cross_only_unaligned": "Cross-fitted OPG (cross-only pivot, H dropped; name change)",
                            "none_pooled_baseline_only": "none (SRRG stopped; pooled baseline only)"}[sel],
            "medians": {f"{rg}|{m}": v for (rg, m), v in med.items()},
            "medians_true_projector": {f"{rg}|{m}": v for (rg, m), v in medp.items()}}


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    seeds = list(range(200, 200 + int(cfg.get("n_seeds", 4 if smoke else 30))))
    jobio.stage(f"simulate {len(REGIMES)}x{len(seeds)}")
    res = jobio.pmap(_item, [(rg, s) for rg in REGIMES for s in seeds])
    rows = [r for x in res for r in x]
    write_csv(os.path.join(out, "a2_per_seed.csv"), rows)
    jobio.stage("gate")
    dec = decide(rows)
    # sensitivity (not gating): same logic on true-target relative error
    sens = decide(rows, key="rel_matrix_error_true")
    sens_p = decide(rows, key="true_projector_error")
    paired = {}
    for rg in REGIMES:
        for a, b in (("aligned_cross", "unaligned_cross"), ("aligned_cross", "raw_aligned"),
                     ("unaligned_cross", "raw_ridge_unaligned"), ("aligned_cross", "pooled_hc3"),
                     ("unaligned_cross", "pooled_hc3"), ("pooled_hc3", "oracle")):
            xa = np.array([r["rel_matrix_error_Htarget"] for r in rows if r["regime"] == rg and r["method"] == a])
            xb = np.array([r["rel_matrix_error_Htarget"] for r in rows if r["regime"] == rg and r["method"] == b])
            ratio = xa / xb
            paired[f"{rg}|{a}/{b}"] = {"median_ratio": float(np.median(ratio)), "frac_a_better": float(np.mean(ratio < 1))}
    criteria = {"H": "both rot45,rot90: >=10% median rel. matrix error reduction vs unaligned cross AND "
                     "true-projector median increase <= 0.02",
                "Cross": ">=15% median reduction vs matched raw in >=2/3 anisotropic regimes AND median below pooled "
                         "HC3 in >=1 regime",
                "error_metric": "relative matrix error vs H-target mean (Hg)(Hg)^T (pilot definition)",
                "seeds": [seeds[0], seeds[-1]], "tau": TAU, "d": 12, "n_per_fold": 32, "noise": 1.0}
    evidence = dict(dec, sensitivity_true_target=dict(keep_H=sens["keep_H"], cross_pass=sens["cross_pass"],
                                                       selected_candidate=sens["selected_candidate"]),
                    sensitivity_true_projector=dict(keep_H=sens_p["keep_H"], cross_pass=sens_p["cross_pass"],
                                                    selected_candidate=sens_p["selected_candidate"]),
                    paired=paired, smoke=smoke, n_seeds=len(seeds),
                    evidence_paths=["a2.json", "a2_per_seed.csv"])
    jobio.dump(os.path.join(out, "a2.json"), {"criteria": criteria, "evidence": evidence})
    status = "PASS" if dec["cross_pass"] else "FAIL"
    decision = {"srrg_aligned_cross": "keep H: SRRG aligned cross is the candidate for A4/B1",
                "cross_only_unaligned": "drop H: cross-only pivot (unaligned cross) is the candidate for A4/B1",
                "none_pooled_baseline_only": "Cross gate failed: stop SRRG direction, keep pooled baseline only"}[
        dec["selected_candidate"]]
    return {"status": status, "criteria": criteria, "evidence": evidence,
            "decision": ("SMOKE: " if smoke else "") + decision}


if __name__ == "__main__":
    jobio.run(main)
