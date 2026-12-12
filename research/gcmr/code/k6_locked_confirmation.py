"""GCMR K6: locked confirmation with configs frozen by K4 (read ONLY from deps_out['gcmr-K4']/frozen_config.json).

Registry K6: one independent K0-locked dataset (UCI Default of Credit Card Clients; cell mass checked on source train
before locking), 10 new locked seeds; plus a locked replay on the two K4 datasets (same frozen protocol, the same 10 new
seeds) and an exact re-run of one K4 item per dataset (reproducibility). Paired bootstrap over seed x environment,
95% CI; no tuning is reopened.
Gate: keep the claim only if the paired CI of the main improvement (Brier gain of GCMR_graph over the same source anchor,
valid environments) is > 0 on the independent dataset AND on the pooled replay, and no certificate violation /
conditional degradation when labels are feasible. Invalid-shift risk is reported (not gated).
Outputs: locked_results.csv, confidence_intervals.json.
"""
import sys, json, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import gcmr_real as gr  # noqa: E402
import k4_controlled_real as k4  # noqa: E402

NEW_DATASET = "uci_default_credit"
SEEDS = list(range(4600, 4610))               # 10 new locked seeds (K4 used 4400-4404)
REPLAY_TOL = 1e-6


def load_frozen(cfg):
    d = (cfg.get("deps_out") or {}).get("gcmr-K4")
    if not d or not (Path(d) / "frozen_config.json").exists():
        raise gr.Blocked("frozen_config.json from gcmr-K4 not available in deps_out")
    raw = (Path(d) / "frozen_config.json").read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    gp = Path(d) / "gate.json"
    k4gate = json.loads(gp.read_text()) if gp.exists() else {}
    rec = (k4gate.get("evidence") or {}).get("frozen_config_sha256")
    if rec and rec != sha:
        raise gr.Blocked(f"frozen_config.json sha {sha} != K4 gate record {rec}")
    return json.loads(raw), sha, k4gate, Path(d)


def ci_block(d, protocol, tag):
    m = d[(d.method == "GCMR_graph") & d.env_valid & ~d.env_control]
    return gr.paired_ci(m.gain_vs_source.values, protocol["boot_B"], protocol["boot_lock"] + gr.ds_key(tag) % 1000)


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    out = Path(out)
    try:
        frozen, fsha, k4gate, k4dir = load_frozen(cfg)
    except gr.Blocked as e:
        return {"status": "BLOCKED", "criteria": {"frozen_config": False}, "evidence": {"reason": str(e)},
                "decision": f"K6 BLOCKED: {e}"}
    protocol = frozen["protocol"]
    replay_ds = frozen["datasets_k4"]
    names = [NEW_DATASET] + list(replay_ds)
    seeds = cfg.get("seeds", SEEDS[:2] if smoke else SEEDS)
    cb_iter = frozen.get("catboost_iterations")
    try:
        preps, integ = k4.prepare_all(cfg, names, protocol, out)
    except gr.Blocked as e:
        jobio.dump(str(out / "confidence_intervals.json"), {"blocked": str(e)})
        return {"status": "BLOCKED", "criteria": {"data_integrity": False}, "evidence": {"reason": str(e)},
                "decision": f"K6 BLOCKED: {e}"}
    cm = integ["datasets"][NEW_DATASET]["cell_mass_check"]
    integ["frozen_config_sha256"] = fsha
    jobio.dump(str(out / "lock_check.json"), integ)
    if not cm["ok"]:
        return {"status": "BLOCKED", "criteria": {"cell_mass_check": False}, "evidence": {"cell_mass_check": cm},
                "decision": "K6 BLOCKED: Default-credit cell mass check failed on source train; not locked, "
                            "no adjustment (frozen rule)."}
    items = [(n, s, preps[n][0], preps[n][1], preps[n][2], protocol, cb_iter, preps[n][3])
             for n in names for s in seeds]
    k4_seed0 = frozen["k4_seeds"][0]
    rep_items = [(n, k4_seed0, preps[n][0], preps[n][1], preps[n][2], protocol, cb_iter, preps[n][3])
                 for n in replay_ds]
    jobio.stage(f"items x{len(items) + len(rep_items)}")
    res = jobio.pmap(k4.run_item, items + rep_items)
    df = pd.DataFrame([r for rs in res[:len(items)] for r in rs])
    rep = pd.DataFrame([r for rs in res[len(items):] for r in rs])
    df.to_csv(out / "locked_results.csv", index=False)
    rep.to_csv(out / "k4_replay.csv", index=False)
    jobio.stage("confidence intervals")
    # exact replay of one K4 item per dataset (same seed) vs K4 controlled_real.csv
    k4csv = k4dir / "controlled_real.csv"
    replay = {"checked": False}
    if k4csv.exists():
        old = pd.read_csv(k4csv)
        key = ["dataset", "env", "seed", "method"]
        mrg = rep.merge(old[key + ["brier", "certificate"]], on=key, suffixes=("", "_k4"))
        mrg = mrg[mrg.method.isin(["source", "GCMR_graph", "GCMR_all", "catboost"])]
        diff = float(np.max(np.abs(np.r_[mrg.brier - mrg.brier_k4, mrg.certificate - mrg.certificate_k4])))
        replay = {"checked": True, "rows": int(len(mrg)), "max_absdiff": diff, "ok": bool(len(mrg) and diff <= REPLAY_TOL)}
    new = df[df.dataset == NEW_DATASET]
    old_ds = df[df.dataset.isin(replay_ds)]
    cis = {"independent_" + NEW_DATASET: ci_block(new, protocol, NEW_DATASET),
           "replay_pooled": ci_block(old_ds, protocol, "replay_pooled")}
    for n in replay_ds:
        cis["replay_" + n] = ci_block(df[df.dataset == n], protocol, n)
    per_env = {}
    for (n, env), e in df[df.method == "GCMR_graph"].groupby(["dataset", "env"]):
        per_env[f"{n}|{env}"] = {**gr.paired_ci(e.gain_vs_source.values, protocol["boot_B"], protocol["boot_lock"]),
                                 "median_cert": float(e.certificate.median()),
                                 "feasible": int(e.labels_feasible_own.sum()), "n": int(len(e))}
    inval = df[~df.env_valid & (df.method == "GCMR_graph")]
    risk = {"labels_feasible": int(inval.labels_feasible_own.sum()), "changed": int(inval.changed.sum()),
            "degraded": int((inval.gain_vs_source < -1e-8).sum()), "n": int(len(inval)),
            "worst_gain": float(inval.gain_vs_source.min()) if len(inval) else None,
            "mean_gain_ci": gr.paired_ci(inval.gain_vs_source.values, protocol["boot_B"], protocol["boot_lock"])}
    vrows = df[df.env_valid & df.violation.notna()]
    max_viol = float(vrows.violation.max()) if len(vrows) else -np.inf
    n_deg = int(df[df.env_valid & df.degraded_when_feasible].shape[0])
    no_viol = max_viol <= protocol["violation_tol"] and n_deg == 0
    sel = {n: gr.selection_summary(d[d.env_valid & ~d.env_control]) for n, d in df.groupby("dataset")}
    jobio.dump(str(out / "confidence_intervals.json"), {"cis": cis, "per_env": per_env, "invalid_shift_risk": risk,
                                                        "replay_k4": replay, "selection_medians": sel,
                                                        "frozen_config_sha256": fsha, "seeds": seeds})
    criteria = {"ci_level": 0.95, "independent_ci_lo_gt_0": bool(cis["independent_" + NEW_DATASET]["lo"] > 0),
                "replay_pooled_ci_lo_gt_0": bool(cis["replay_pooled"]["lo"] > 0),
                "no_certificate_violation_when_feasible": bool(no_viol),
                "k4_exact_replay_ok": replay.get("ok") if replay["checked"] else None}
    passed = (criteria["independent_ci_lo_gt_0"] and criteria["replay_pooled_ci_lo_gt_0"] and no_viol
              and replay.get("ok", True) is not False)
    evidence = {"cis": cis, "max_violation": max_viol, "n_degraded_when_feasible": n_deg,
                "invalid_shift_risk": risk, "replay_k4": replay, "cell_mass_check_default": cm,
                "k4_gate": k4gate.get("status"), "frozen_config_sha256": fsha}
    dec = ("K6 PASS: paired 95% CI of the GCMR_graph gain is > 0 on the independent locked dataset and on the "
           "locked replay; no violation. Invalid-shift risk reported." if passed else
           "K6 FAIL: locked confirmation does not reproduce the improvement (or violation / replay mismatch) -> "
           "no generalization claim.")
    if smoke:
        dec = "SMOKE run: not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence, "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
