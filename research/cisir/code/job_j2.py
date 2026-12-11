"""J2 | Control false discoveries.
Registry: 40 null datasets, fixed 99 within-context permutations, one supported imbalance stress; compare
calibrated and raw; assess power on 12 mixed datasets.
Gate: null any-false <= 4/40 (empirical, binomial CI reported); mixed recall >= 0.80 and <= 0.10 absolute loss
vs raw. If fail: ONE predeclared repair via independent confirmation, rerun on new seeds once -- the repair is
NOT run automatically here; it is recorded in the verdict for the Research Agent.
Outputs: calibration.json, power.json (+ j2_rows.csv raw per-dataset records)."""
import os
import csv
import numpy as np
from scipy.stats import beta
import jobio
import cisir_core as cc
import cisir_synth as cs
import cisir_prereg as pr

REPAIR = ("Predeclared single repair (NOT executed automatically): independent confirmation. Split train "
          "stratified by context into discovery/calibration/confirmation (1/3 each); discovery nominates, "
          "calibration max-T check as now, then every surviving pair must also pass its own within-context "
          "permutation test (99 permutations) on the untouched confirmation split at Bonferroni level "
          "0.05/#survivors. Rerun ONCE on new seeds: null 500..539, imbalance 540..579, mixed 600..611; "
          "same gate. Requires explicit Research-Agent approval (registry: one repair, new seeds).")


def clopper_pearson(k, n, level=0.95):
    a = 1 - level
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return [lo, hi]


def run_item(item):
    """one dataset: raw (gain > 0, full train) vs calibrated (split + 99 within-context permutations)"""
    regime, seed, n, n_perm = item
    d = cs.make_dataset(seed, regime, n, n_test=16, p=pr.SYNTH["p"], G=pr.SYNTH["G"])
    X, c, y, G = d["X"], d["c"], d["y"], d["G"]
    pi = np.bincount(c, minlength=G) / len(c)
    mu, sd = cc.standardizer(X)
    Xs = (X - mu) / sd
    fam = pr.BUDGET["families_adaptive"]
    mp, mt = pr.BUDGET["max_pairs"], pr.BUDGET["max_terms"]
    raw = cc.raw_select(Xs, c, y, G, fam, pi, mp, mt)
    rng = np.random.default_rng(np.random.SeedSequence([seed, cs.REGIME_CODE[regime], n, 99]))
    cm = cc.calibration_moments(Xs, c, y, G, rng, n_perm, pr.CALIBRATION["discovery_fraction"])
    cal, info = cc.select_calibrated(cm, fam, pi, mp, mt, pr.CALIBRATION["alpha"])
    I, J = cc.pair_index(X.shape[1])
    truth = set(d["pairs"])

    def summ(sel):
        found = {(int(I[p]), int(J[p])) for p, _, _ in sel}
        return {"n_pairs": len(found), "false_pairs": len(found - truth), "any_false": int(len(found - truth) > 0),
                "recall": (len(found & truth) / len(truth)) if truth else None,
                "terms": sum(len(a) for _, _, a in sel), "families": "|".join(f for _, f, _ in sel)}
    disc = cm["disc"]
    cells_train = np.bincount(c, minlength=G)
    row = {"regime": regime, "seed": seed, "n": n, "n_perm": n_perm, "dataset_sha256": cs.dataset_hash(d),
           "split_sha256": jobio.sha256_of(np.packbits(disc).tobytes()),
           "min_cell_train": int(cells_train.min()), "min_cell_calibration": int(np.bincount(c[~disc], minlength=G).min()),
           "min_cell_discovery": int(np.bincount(c[disc], minlength=G).min()),
           "t_obs_max": info["t_obs_max"], "t_perm_q95": info["t_perm_q95"], "global_p": info["global_p"],
           "n_nominated": info["n_nominated"], "n_confirmed": info["n_confirmed"]}
    for k, v in summ(raw).items():
        row["raw_" + k] = v
    for k, v in summ(cal).items():
        row["cal_" + k] = v
    return row


def j2_checks(k_null, n_null, rec_raw, rec_cal, smoke=False):
    """registry gate: null any-false <= 4 of 40; calibrated mixed recall >= .80; loss vs raw <= .10"""
    G = pr.J2["gate"]
    ok_null = k_null <= G["null_any_false_max"] and (smoke or n_null == G["n_null"])
    ok_rec = bool(rec_cal >= G["mixed_recall_min"])
    ok_loss = bool((rec_raw - rec_cal) <= G["max_recall_loss_vs_raw"] + 1e-12)
    return bool(ok_null), ok_rec, ok_loss


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    n = pr.J2["n"]
    n_perm = pr.CALIBRATION["n_perm"]
    null_seeds, imb_seeds, mix_seeds = pr.J2["null_seeds"], pr.J2["imbalance_seeds"], pr.J2["mixed_seeds"]
    if smoke:
        n, n_perm = 512, 19
        null_seeds, imb_seeds, mix_seeds = null_seeds[:3], imb_seeds[:2], mix_seeds[:2]
    items = ([("null", s, n, n_perm) for s in null_seeds] + [("null_imbalanced", s, n, n_perm) for s in imb_seeds]
             + [("mixed", s, n, n_perm) for s in mix_seeds])
    jobio.stage(f"datasets x{len(items)} (pmap)")
    rows = jobio.pmap(run_item, items)
    with open(os.path.join(out, "j2_rows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    jobio.stage("gate")
    G = pr.J2["gate"]
    nul = [r for r in rows if r["regime"] == "null"]
    imb = [r for r in rows if r["regime"] == "null_imbalanced"]
    mix = [r for r in rows if r["regime"] == "mixed"]

    def fw(rs, pre):
        k = sum(r[pre + "any_false"] for r in rs)
        return {"any_false": k, "n": len(rs), "rate": k / max(len(rs), 1), "clopper_pearson_95": clopper_pearson(k, len(rs)),
                "mean_false_pairs": float(np.mean([r[pre + "false_pairs"] for r in rs])) if rs else None}
    calib = {"config": {"n": n, "p": pr.SYNTH["p"], "G": pr.SYNTH["G"], "n_perm": n_perm, **pr.CALIBRATION,
                        "budget": pr.BUDGET, "seeds_null": null_seeds, "seeds_imbalance": imb_seeds,
                        "imbalance_pi": pr.J2["imbalance_pi"], "smoke": smoke},
             "null_balanced": {"raw": fw(nul, "raw_"), "calibrated": fw(nul, "cal_")},
             "imbalance_stress": {"raw": fw(imb, "raw_"), "calibrated": fw(imb, "cal_"),
                                  "min_cell_train": min((r["min_cell_train"] for r in imb), default=None),
                                  "min_cell_calibration": min((r["min_cell_calibration"] for r in imb), default=None),
                                  "supported_rule": "min train cell >= 30 (spec 02 'Unbalanced contexts')",
                                  "gating": False},
             "max_stat_null_q95_mean": float(np.mean([r["t_perm_q95"] for r in nul])) if nul else None,
             "locked_procedure": "cisir_core.calibration_moments + select_calibrated (J3 uses it unchanged)"}
    rec_raw = float(np.mean([r["raw_recall"] for r in mix])) if mix else float("nan")
    rec_cal = float(np.mean([r["cal_recall"] for r in mix])) if mix else float("nan")
    power = {"n_datasets": len(mix), "seeds": mix_seeds, "recall_raw": rec_raw, "recall_calibrated": rec_cal,
             "recall_loss": rec_raw - rec_cal,
             "false_pairs_raw": float(np.mean([r["raw_false_pairs"] for r in mix])) if mix else None,
             "false_pairs_calibrated": float(np.mean([r["cal_false_pairs"] for r in mix])) if mix else None,
             "per_dataset": [{k: r[k] for k in ("seed", "raw_recall", "cal_recall", "raw_false_pairs",
                                                "cal_false_pairs", "cal_families")} for r in mix]}
    jobio.dump(os.path.join(out, "calibration.json"), calib)
    jobio.dump(os.path.join(out, "power.json"), power)

    k_null = calib["null_balanced"]["calibrated"]["any_false"]
    ok_null, ok_rec, ok_loss = j2_checks(k_null, len(nul), rec_raw, rec_cal, smoke)
    status = "PASS" if (ok_null and ok_rec and ok_loss) else "FAIL"
    ev = {"null_any_false_calibrated": k_null, "null_n": len(nul),
          "null_any_false_ci95": calib["null_balanced"]["calibrated"]["clopper_pearson_95"],
          "null_any_false_raw": calib["null_balanced"]["raw"]["any_false"],
          "imbalance_any_false_calibrated": calib["imbalance_stress"]["calibrated"]["any_false"],
          "imbalance_any_false_raw": calib["imbalance_stress"]["raw"]["any_false"],
          "mixed_recall_calibrated": rec_cal, "mixed_recall_raw": rec_raw, "recall_loss": rec_raw - rec_cal,
          "checks": {"null": ok_null, "recall": ok_rec, "loss": ok_loss}, "smoke": smoke}
    dec = ("J2 PASS: calibrated procedure locked for J3" if status == "PASS" else
           "J2 FAIL: STOP J3/J4. " + REPAIR)
    return {"status": status,
            "criteria": {"null_any_false_max": f"<= {G['null_any_false_max']}/{G['n_null']}",
                         "mixed_recall_min": G["mixed_recall_min"],
                         "max_abs_recall_loss_vs_raw": G["max_recall_loss_vs_raw"],
                         "imbalance_stress": "reported, non-gating (registry gate names only the 40 null datasets)"},
            "evidence": ev, "decision": dec, "repair_if_fail": REPAIR, "repair_executed": False}
