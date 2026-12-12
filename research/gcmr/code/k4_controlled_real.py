"""GCMR K4: controlled coupling shift on real data (UCI Adult, Bank Marketing; K0-locked downloads + splits).

Registry K4: target labels used only to build the benchmark and to evaluate. Shift = label-conditional cell resampling by
a flow that keeps both partition-score marginals per class (exact); source/target person-disjoint (K0 40/20/40 split);
3 locked environments, 5 seeds, same baselines, no target tuning. Extra (reported, not gated): iid_control and an
invalid (Assumption-A-violating) tilt environment.
Gate: same source anchor -> per dataset, Brier reduction >= 2% relative in >= 2/3 valid environments, OR useful
certificate (median >= 0.002) with paired 95% CI of the gain > 0; and no conditional degradation (no feasible-label run
degrades / violates its certificate).
Outputs: controlled_real.csv, shift_integrity.json, frozen_config.json (read by K6), summary.csv.
"""
import sys, json, time, shutil, tempfile, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import gcmr_real as gr  # noqa: E402

DATASETS = ["uci_adult", "uci_bank_marketing"]
SEEDS = [4400, 4401, 4402, 4403, 4404]          # 5 new locked seeds


def run_item(item):
    """one (dataset, seed): CatBoost fit once, then every environment. Every RNG is derived from the item."""
    name, seed, prep, split, y, protocol, cb_iter, envs_laws = item
    t0 = time.perf_counter()
    cb = gr.catboost_scores(prep["X"], y, split["train"], prep["cat_cols"], seed, cb_iter)
    cb_s = time.perf_counter() - t0
    pos, neg, n_cal = gr.cal_moments(prep["f"], y, split["cal"])
    rows = []
    for ei, env in enumerate(protocol["envs"]):
        laws = envs_laws[ei]
        rng = np.random.default_rng([seed, gr.ds_key(name), ei])
        n_t = len(split["pool"])
        idx = gr.sample_target(laws, prep["f"], y, split["pool"], n_t, rng)
        t1 = time.perf_counter()
        b, f = prep["b"][idx], prep["f"][idx]
        out, diag = gr.infer(b, f, pos, neg, n_cal, seed, protocol,
                             extra_anchors={"catboost": cb[idx], "naive_bayes": prep["nb"][idx]})
        inf_s = time.perf_counter() - t1
        # ---- labels revealed (evaluation only)
        ev = gr.evaluate(out, diag, y[idx], f, {"source": b, "catboost": cb[idx]},
                         viol_tol=protocol["violation_tol"])
        for r in ev:
            r.update(dataset=name, env=env["name"], env_valid=env["valid"], env_control=bool(env.get("control")),
                     seed=seed, n_t=n_t, n_cal=n_cal, unique_rows=int(len(np.unique(idx))),
                     sel_graph=diag["selection"]["graph_aware"], sel_maxcert=diag["selection"]["max_cert_only"],
                     sel_random=diag["selection"]["random_locked"], infer_s=inf_s, catboost_s=cb_s,
                     target_idx_sha=jobio.sha256_of(np.sort(idx).astype(np.int64).tobytes())[:16])
            rows.append(r)
    return rows


def gate_k4(df, protocol):
    g = protocol["gate_k4"]
    per = {}
    main = df[(df.method == "GCMR_graph") & df.env_valid & ~df.env_control]
    for name, d in main.groupby("dataset"):
        envs = {}
        for env, e in d.groupby("env"):
            src = e.brier_source.mean()
            envs[env] = {"brier_source": float(src), "brier_gcmr": float(e.brier.mean()),
                         "rel_reduction": float((src - e.brier.mean()) / src), "median_cert": float(e.certificate.median())}
        n_ok = sum(v["rel_reduction"] >= g["rel_brier_reduction"] for v in envs.values())
        ci = gr.paired_ci(d.gain_vs_source.values, protocol["boot_B"], protocol["boot_lock"] + gr.ds_key(name) % 1000)
        med_cert = float(d.certificate.median())
        a = n_ok >= g["min_envs"]
        b = (med_cert >= g["useful_cert"]) and ci["lo"] > 0
        per[name] = {"envs": envs, "n_envs_rel_reduction_ok": int(n_ok), "criterion_a_2pct_in_2of3": bool(a),
                     "median_cert": med_cert, "paired_ci_gain": ci, "criterion_b_cert_and_ci": bool(b),
                     "ok": bool(a or b)}
    cert_rows = df[df.env_valid & df.violation.notna()]
    max_viol = float(cert_rows.violation.max()) if len(cert_rows) else -np.inf
    degr = df[df.env_valid & df.degraded_when_feasible]
    no_deg = len(degr) == 0 and max_viol <= protocol["violation_tol"]
    return per, {"max_violation_valid_envs": max_viol, "n_degraded_when_feasible": int(len(degr)),
                 "degraded_rows": degr[["dataset", "env", "seed", "method"]].to_dict("records")[:20],
                 "ok": bool(no_deg)}


def summarize(df):
    g = df.groupby(["dataset", "env", "method"])
    return g.agg(brier_mean=("brier", "mean"), gain_mean=("gain_vs_source", "mean"),
                 gain_median=("gain_vs_source", "median"), own_gain_mean=("gain_vs_own_anchor", "mean"),
                 cert_median=("certificate", "median"), cert_mean=("certificate", "mean"),
                 accepted=("accepted", "sum"), changed=("changed", "sum"), feasible=("labels_feasible_own", "sum"),
                 degraded_vs_source=("gain_vs_source", lambda a: int((a < -1e-8).sum())),
                 degraded_when_feasible=("degraded_when_feasible", "sum"), max_violation=("violation", "max"),
                 W_median=("W", "median"), n=("seed", "nunique")).reset_index()


def dep_gates(cfg, ids):
    res = {}
    for d in ids:
        p = Path((cfg.get("deps_out") or {}).get(d, "/nonexistent")) / "gate.json"
        res[d] = json.loads(p.read_text()).get("status") if p.exists() else None
    return res


def prepare_all(cfg, names, protocol, out):
    """download + verify every dataset (BLOCKED on any integrity failure), source-only fitting, locked envs."""
    manifest, man_info = gr.load_manifest(cfg)
    work = Path(tempfile.mkdtemp(prefix="gcmr_real_"))
    preps, integ = {}, {"manifest": man_info, "datasets": {}}
    try:
        for name in names:
            jobio.stage(f"data {name}")
            df, split, info = gr.fetch_verified(name, manifest, work, cfg)
            y = df.y.values.astype(int)
            prep = gr.prepare_tabular(df, y, protocol["views"][name], split, protocol["bins"])
            cm = gr.cell_mass_check(prep["f"], y, split["train"], protocol["cell_mass_check"], protocol["bins"])
            laws = [gr.env_laws(prep["f"], y, split["pool"], env, gr.ds_key(name), protocol, protocol["bins"])
                    for env in protocol["envs"]]
            disj = {"train_cal": len(np.intersect1d(split["train"], split["cal"])),
                    "train_pool": len(np.intersect1d(split["train"], split["pool"])),
                    "cal_pool": len(np.intersect1d(split["cal"], split["pool"]))}
            # population check of Assumption A for the benchmark (labels allowed: benchmark construction):
            # pool (target-law marginals) vs source train+cal joint group moments
            Gc = gr.group_index(protocol["bins"])
            src = np.r_[split["train"], split["cal"]]

            def mom(ix):
                return np.r_[Gc @ np.bincount(prep["f"][ix][y[ix] == 1], minlength=Gc.shape[1]),
                             Gc @ np.bincount(prep["f"][ix][y[ix] == 0], minlength=Gc.shape[1])] / len(ix)
            drift_pool = float(np.abs(mom(split["pool"]) - mom(src)).max())
            r_ref = gr.gc.hoeffding_radius(2 * Gc.shape[0], len(split["cal"]), len(split["pool"]), protocol["delta"])
            integ["datasets"][name] = {
                "download": info, "cell_mass_check": cm, "person_disjoint_overlaps": disj,
                "person_disjoint": all(v == 0 for v in disj.values()), "n_split": {k: len(v) for k, v in split.items()},
                "bins_edges_train": prep["edges"], "pool_vs_source_max_moment_drift": drift_pool,
                "family_radius_at_pool_size": r_ref,
                "envs": {env["name"]: {"valid_by_construction": env["valid"], **gr.integrity(laws[i], protocol["bins"])}
                         for i, env in enumerate(protocol["envs"])}}
            if not integ["datasets"][name]["person_disjoint"]:
                raise gr.Blocked(f"{name}: source/target not person-disjoint {disj}")
            preps[name] = (prep, split, y, laws)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return preps, integ


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    out = Path(out)
    protocol = json.loads(json.dumps(gr.PROTOCOL))
    names = cfg.get("datasets", DATASETS)
    seeds = cfg.get("seeds", SEEDS[:2] if smoke else SEEDS)
    cb_iter = cfg.get("catboost_iterations", 30 if smoke else None)
    deps = dep_gates(cfg, ["gcmr-K0", "gcmr-K2", "gcmr-K3"])
    try:
        preps, integ = prepare_all(cfg, names, protocol, out)
    except gr.Blocked as e:
        jobio.dump(str(out / "shift_integrity.json"), {"blocked": str(e)})
        return {"status": "BLOCKED", "criteria": {"data_integrity": False}, "evidence": {"reason": str(e),
                                                                                          "dep_gates": deps},
                "decision": f"K4 BLOCKED: {e}"}
    jobio.dump(str(out / "shift_integrity.json"), integ)
    frozen = {"protocol": protocol, "k4_seeds": seeds, "datasets_k4": names, "catboost_iterations": cb_iter,
              "code_sha256": {f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
                              for f in ("gcmr_real.py", "gcmr_core.py", "k4_controlled_real.py")},
              "manifest_sha256": integ["manifest"]["sha256"],
              "frozen_before_target_evaluation": True, "smoke": smoke}
    jobio.dump(str(out / "frozen_config.json"), frozen)          # written BEFORE any evaluation
    frozen_sha = hashlib.sha256((out / "frozen_config.json").read_bytes()).hexdigest()
    items = [(n, s, *[preps[n][0], preps[n][1], preps[n][2]], protocol, cb_iter, preps[n][3])
             for n in names for s in seeds]
    jobio.stage(f"items x{len(items)}")
    rows = [r for rs in jobio.pmap(run_item, items) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(out / "controlled_real.csv", index=False)
    summarize(df).to_csv(out / "summary.csv", index=False)
    jobio.stage("gate")
    per, deg = gate_k4(df, protocol)
    valid = df[df.env_valid & ~df.env_control]
    import k2_graph_budget as k2
    sel = {}
    for name, d in valid.groupby("dataset"):
        s = gr.selection_summary(d)
        sel[name] = {"medians": s, "k2_rule": k2.gate_selection(s)}
    s_all = gr.selection_summary(valid)
    sel["pooled"] = {"medians": s_all, "k2_rule": k2.gate_selection(s_all)}
    jobio.dump(str(out / "selection_real.json"), sel)
    ctrl = df[df.env_control & (df.method == "GCMR_graph")]
    inval = df[~df.env_valid & (df.method == "GCMR_graph")]
    criteria = {"rel_brier_reduction_min": protocol["gate_k4"]["rel_brier_reduction"],
                "min_valid_envs": protocol["gate_k4"]["min_envs"], "useful_cert": protocol["gate_k4"]["useful_cert"],
                "per_dataset_ok": {k: v["ok"] for k, v in per.items()},
                "no_conditional_degradation": deg["ok"]}
    passed = bool(per) and all(v["ok"] for v in per.values()) and set(per) == set(names) and deg["ok"]
    evidence = {"per_dataset": per, "degradation": deg, "selection_real_H05_H06": {k: v["k2_rule"]["ok"]
                                                                                   for k, v in sel.items()},
                "iid_control_GCMR_graph": {"changed": int(ctrl.changed.sum()), "n": int(len(ctrl)),
                                           "mean_gain": float(ctrl.gain_vs_source.mean()) if len(ctrl) else None},
                "invalid_tilt_GCMR_graph": {"labels_feasible": int(inval.labels_feasible_own.sum()),
                                            "changed": int(inval.changed.sum()),
                                            "degraded": int((inval.gain_vs_source < -1e-8).sum()), "n": int(len(inval)),
                                            "mean_gain": float(inval.gain_vs_source.mean()) if len(inval) else None},
                "catboost_vs_source_mean_gain_valid": float(valid[valid.method == "catboost"].gain_vs_source.mean()),
                "frozen_config_sha256": frozen_sha, "dep_gates": deps, "n_rows": int(len(df))}
    dec = ("K4 PASS: on both real datasets the graph-aware repair of the same source anchor meets the registry "
           "criterion; no conditional degradation. Configs frozen for K6." if passed else
           "K4 FAIL: registry criterion not met on every dataset (or conditional degradation) -> stop the "
           "practical-effectiveness claim; K6 is skipped by the launcher.")
    if smoke:
        dec = "SMOKE run: not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence, "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
