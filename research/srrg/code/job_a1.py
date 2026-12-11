"""SRRG A1 — mathematical correctness and independent reproduction of the 400 seed-regime pilot.

* re-runs the ORIGINAL pilot.probe (byte-identical copy ref/pilot.py, sha256 checked) for 4 regimes x 100 seeds
  into the new output dir and compares with spec/pilot_results.json (copy ref/pilot_results.json);
* re-computes every pilot estimator with the independent vectorised implementation (srrg_core) on the same data
  (max abs difference per seed and metric);
* adds pooled HC3 on the same data and true-g targets;
* exact identity checks (WLS, H, cross, pooled/HC3 sandwich, oracle covariance) < 1e-9;
* Monte-Carlo checks H02/H03 and Rao-Blackwell oracle check H04 (fixed design, Gaussian noise) plus
  oracle-vs-cross matrix MSE on the 3 noisy pilot regimes.
"""
import os
import json
import hashlib
import importlib.util
import numpy as np

from srrg_common import jobio, write_csv, HERE
import srrg_core as C
import srrg_data as D
import srrg_checks as K

PILOT_SHA256 = "e7708b9b12afb0d7e607f727fd4f9c69c7ff1eb7ecc66f1f78aeeb7c2401ba28"
PILOT_RESULTS_SHA256 = "65e9c4bbc8d28799285d5c84239387ce250d89ccc6795a4cec971f6b7e23b9bd"
REF = os.path.join(HERE, "ref")
TAU = .03
_PILOT = {}


def _pilot():
    if "m" not in _PILOT:
        spec = importlib.util.spec_from_file_location("srrg_pilot_orig", os.path.join(REF, "pilot.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _PILOT["m"] = mod
    return _PILOT["m"]


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _item(it):
    name, noise, scale, seed = it
    orig = _pilot().probe(seed, noise, scale)
    Xn, Y, g, s2 = D.pilot_data(seed, noise, scale)
    n = Xn.shape[2]
    ds = C.design_stats(Xn, np.full(Xn.shape[:3], 1.0 / n), reject=False)
    m = C.local_matrices(ds, Y[None], TAU, s2=s2)
    allv = np.ones(len(g), bool)
    T = C.target_H(m["H"], g, allv)
    PT = C.top_projector(T, 2)
    Ttrue = C.outer(g, g).mean(0)
    Ptrue = C.projector_from_basis(np.eye(g.shape[1])[:, :2])
    rows, maxdiff = [], 0.0
    for meth in C.METHODS:
        M = m[meth][0].mean(0)
        r = {"regime": name, "seed": seed, "method": meth,
             "subspace_error": C.subspace_error(M, PT, 2),
             "relative_matrix_error": C.relative_matrix_error(M, T),
             "sq_frob_error": float(np.sum((M - T) ** 2)),
             "true_projector_error": C.subspace_error(M, Ptrue, 2),
             "true_relative_matrix_error": C.relative_matrix_error(M, Ttrue)}
        if meth in orig:
            for k in ("subspace_error", "relative_matrix_error"):
                r["orig_" + k] = orig[meth][k]
                maxdiff = max(maxdiff, abs(orig[meth][k] - r[k]))
        rows.append(r)
    return {"orig": orig, "rows": rows, "maxdiff": maxdiff}


def _summarise(runs):
    keys = list(runs[0].keys())
    return {k: {mm: {"mean": float(np.mean([r[k][mm] for r in runs])),
                     "sd": float(np.std([r[k][mm] for r in runs], ddof=1))} for mm in runs[0][k]} for k in keys}


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    n_seeds = int(cfg.get("n_seeds", 3 if smoke else 100))
    n_rep = int(cfg.get("mc_reps", 2000 if smoke else 20000))
    tol_rel, tol_abs = 1e-6, 1e-9
    jobio.stage("hash_check")
    hashes = {"ref/pilot.py": _sha(os.path.join(REF, "pilot.py")),
              "ref/pilot_results.json": _sha(os.path.join(REF, "pilot_results.json"))}
    hash_ok = hashes["ref/pilot.py"] == PILOT_SHA256 and hashes["ref/pilot_results.json"] == PILOT_RESULTS_SHA256

    jobio.stage(f"pilot_rerun seeds={n_seeds}")
    items = [(nm, nz, sc, s) for nm, nz, sc in D.PILOT_REGIMES for s in range(n_seeds)]
    res = jobio.pmap(_item, items)
    rows = [r for x in res for r in x["rows"]]
    write_csv(os.path.join(out, "a1_per_seed.csv"), rows)
    impl_maxdiff = max(x["maxdiff"] for x in res)
    rerun = {}
    for nm, _, _ in D.PILOT_REGIMES:
        rerun[nm] = _summarise([x["orig"] for x, it in zip(res, items) if it[0] == nm])
    jobio.dump(os.path.join(out, "pilot_results.json"), rerun)

    ref = json.load(open(os.path.join(REF, "pilot_results.json")))
    repro_dev, repro_ok = 0.0, None
    if n_seeds == 100:
        repro_ok = True
        for nm in ref:
            for meth in ref[nm]:
                for met in ref[nm][meth]:
                    for st in ("mean", "sd"):
                        a, b = rerun[nm][meth][met][st], ref[nm][meth][met][st]
                        repro_dev = max(repro_dev, abs(a - b) / (tol_abs + tol_rel * abs(b)))
                        if abs(a - b) > tol_abs + tol_rel * abs(b):
                            repro_ok = False

    # extended summary incl. HC3 and true-g targets (same data)
    ext = {}
    for nm, _, _ in D.PILOT_REGIMES:
        ext[nm] = {}
        for meth in C.METHODS:
            rr = [r for r in rows if r["regime"] == nm and r["method"] == meth]
            ext[nm][meth] = {k: {"mean": float(np.mean([r[k] for r in rr])), "median": float(np.median([r[k] for r in rr])),
                                 "sd": float(np.std([r[k] for r in rr], ddof=1)) if len(rr) > 1 else 0.0}
                             for k in ("subspace_error", "relative_matrix_error", "sq_frob_error",
                                       "true_projector_error", "true_relative_matrix_error")}
    # oracle vs aligned cross matrix MSE (pilot noisy regimes, paired over seeds)
    oracle_pilot = {}
    for nm, nz, _ in D.PILOT_REGIMES:
        if nz == 0:
            continue
        o = np.array([r["sq_frob_error"] for r in rows if r["regime"] == nm and r["method"] == "shared_oracle_debias"])
        c = np.array([r["sq_frob_error"] for r in rows if r["regime"] == nm and r["method"] == "shared_cross"])
        h = np.array([r["sq_frob_error"] for r in rows if r["regime"] == nm and r["method"] == "shared_hc3"])
        dd = o - c
        oracle_pilot[nm] = {"mse_oracle": float(o.mean()), "mse_cross": float(c.mean()), "mse_hc3": float(h.mean()),
                            "mean_diff": float(dd.mean()),
                            "se_diff": float(dd.std(ddof=1) / np.sqrt(len(dd))) if len(dd) > 1 else None,
                            "oracle_not_worse": bool(o.mean() <= c.mean())}

    jobio.stage("identity_checks")
    ident = K.identity_checks()
    ident["impl_vs_original_pilot_max_abs_diff"] = impl_maxdiff
    ident_max = max(ident.values())

    jobio.stage(f"mc_checks reps={n_rep}")
    mc = K.mc_checks(n_rep=n_rep)
    mc_ok = all(mc[r][k]["within_3se"] for r in mc for k in ("shared_raw", "shared_cross", "shared_oracle_debias"))
    oracle_mc_ok = all(mc[r]["H04_oracle_minus_cross_mse"]["oracle_not_worse"] for r in mc)
    oracle_ok = oracle_mc_ok and all(v["oracle_not_worse"] for v in oracle_pilot.values())

    criteria = {"identity_max_err_lt": 1e-9, "reproduction_tolerance": f"|a-b| <= {tol_abs} + {tol_rel}*|b| (mean,sd)",
                "oracle_not_worse_matrix_mse": "Gaussian homoskedastic fixed-design MC and 3 noisy pilot regimes",
                "mc_unbiasedness": "H02 raw bias, H03 cross, oracle: |z| <= 3 SE on preselected entries",
                "pilot_files_sha256": [PILOT_SHA256, PILOT_RESULTS_SHA256]}
    checks = {"identity_ok": ident_max < 1e-9, "reproduction_ok": repro_ok, "oracle_not_worse": oracle_ok,
              "mc_unbiasedness_ok": mc_ok, "pilot_hash_ok": hash_ok}
    passed = all(v for v in checks.values() if v is not None) and (repro_ok is not None or smoke)
    evidence = {"checks": checks, "identity_errors": ident, "identity_max_err": ident_max,
                "reproduction_max_scaled_dev": repro_dev, "n_seeds_per_regime": n_seeds,
                "oracle_vs_cross_pilot": oracle_pilot, "mc": mc, "hashes": hashes,
                "pilot_extended_summary": ext, "smoke": smoke,
                "notes": "HC3 is not unbiased (conservative, MC z reported under mc[*].shared_hc3); informational only."}
    jobio.dump(os.path.join(out, "a1.json"), {"criteria": criteria, "evidence": evidence})
    decision = ("A1 PASS: implementation exact, pilot reproduced, oracle Rao-Blackwell ceiling holds; A2/A3 may start"
                if passed else "A1 FAIL: fix implementation before any dependent job")
    if smoke:
        decision = "SMOKE: " + decision
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria,
            "evidence": {k: evidence[k] for k in ("checks", "identity_max_err", "reproduction_max_scaled_dev",
                                                  "oracle_vs_cross_pilot", "n_seeds_per_regime", "smoke", "hashes")}
            | {"evidence_paths": ["a1.json", "a1_per_seed.csv", "pilot_results.json"]},
            "decision": decision}


if __name__ == "__main__":
    jobio.run(main)
