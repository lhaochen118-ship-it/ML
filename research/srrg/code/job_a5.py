"""SRRG A5 — pin a fair, reproducible regression benchmark manifest (no model training, no scores).

Rule (registry): TabArena regression tasks (OpenML suite 457 "tabarena-v0.1"), filter n_train <= 10000 (largest
train fold of the split actually used) and numeric d_eff <= 64 (non-constant numeric non-target features), sort by
OpenML task ID, first 3 = dev, next <= 10 = locked. If fewer than 10 locked (or TabArena unreachable), supplement
from OpenML-CTR23 (suite 353) with the same rule, ascending task ID, skipping datasets already present (same
normalised name, or >= 50% row overlap with an already selected dataset), before any score is seen.
Splits: 1 repeat of the official 3-fold CV if the task has one, else a 3-fold seeded split (seed 0); hashed.
Leakage checks: train/test disjoint + complete per fold, ignore/row-id columns excluded, target excluded, duplicate
feature rows across train/test counted. Provenance: URLs, dataset versions, md5 (verified against the downloaded
ARFF), suite hashes, TabArena GitHub commit (best effort), baseline package versions.
"""
import os
import sys
import json
import time
import hashlib
import subprocess
import numpy as np

from srrg_common import jobio, write_csv
import srrg_bench as Bn
import srrg_baselines as B
import srrg_core as C

N_TRAIN_MAX, D_EFF_MAX, N_DEV, N_LOCKED, MIN_LOCKED_INFERENCE = 10000, 64, 3, 10, 5
PREFILTER_N = 15100        # n_instances above this cannot give a 3-fold train fold <= 10000 (skip download)


def suite_tasks(sid, retries, timeout):
    st = Bn.fetch_json(f"/study/{sid}", retries=retries, timeout=timeout)["study"]
    tids = [int(t) for t in st["tasks"]["task_id"]]
    lst = Bn.fetch_json("/task/list/task_id/" + ",".join(map(str, tids)), retries=retries, timeout=timeout)
    meta = {}
    for t in lst["tasks"]["task"]:
        q = {x["name"]: x["value"] for x in t.get("quality", [])}
        meta[int(t["task_id"])] = {"task_type_id": int(t["task_type_id"]), "did": int(t["did"]), "name": t["name"],
                                   "n_instances": float(q.get("NumberOfInstances", "nan"))}
    info = {"study_id": sid, "alias": st.get("alias"), "name": st.get("name"), "status": st.get("status"),
            "creation_date": st.get("creation_date"), "n_tasks": len(tids),
            "task_ids_sha256": hashlib.sha256(json.dumps(sorted(tids)).encode()).hexdigest(),
            "url": f"{Bn.API}/study/{sid}"}
    return info, meta


def process(tid, source, out):
    ti = Bn.task_info(tid)
    di = Bn.dataset_info(ti["did"])
    data = Bn.load_dataset(di, ti["target"])
    n = data["n"]
    if ti["n_folds"] is not None and str(ti["n_folds"]) == "3" and ti["splits_url"]:
        folds, sp = Bn.official_splits(ti["splits_url"], n, repeat=0, n_folds=3)
        split_kind = "official_repeat0_3fold"
    else:
        folds, sp = Bn.seeded_splits(n), {"seed": Bn.SEEDED_SPLIT_SEED, "method": "numpy default_rng(0).permutation"
                                                                                  " -> array_split into 3"}
        split_kind = "seeded_3fold"
    issues = Bn.verify_splits(folds, n)
    sig_all = Bn.row_signatures(data["X_num"], data["nom_cols"])
    dup = []
    for f in folds:
        trs = set(sig_all[i] for i in f["train"])
        dup.append(float(np.mean([sig_all[i] in trs for i in f["test"]])) if f["test"] else 0.0)
    n_train_max = max(len(f["train"]) for f in folds)
    reasons = []
    if n_train_max > N_TRAIN_MAX:
        reasons.append(f"n_train_max={n_train_max}>{N_TRAIN_MAX}")
    if not (1 <= data["d_eff"] <= D_EFF_MAX):
        reasons.append(f"d_eff={data['d_eff']} not in [1,{D_EFF_MAX}]")
    if not data["md5_ok"]:
        reasons.append("md5 mismatch")
    if issues:
        reasons.append("split issues: " + "; ".join(issues))
    if data["target_missing"]:
        reasons.append(f"target missing values={data['target_missing']}")
    shash = Bn.split_hash(folds)
    if not reasons:
        jobio.dump(os.path.join(out, "splits", f"{tid}.json"),
                   {"task_id": tid, "split_kind": split_kind, "split_sha256": shash, "folds": folds})
    entry = {"task_id": tid, "source": source, "dataset_id": ti["did"], "name": di["name"],
             "dataset_version": di["version"], "version_label": di["version_label"], "md5": di["md5"],
             "md5_verified": data["md5_ok"], "arff_sha256": data["sha256"], "arff_url": data["arff_url"],
             "licence": di["licence"], "target": ti["target"], "estimation_procedure_id": ti["estimation_procedure_id"],
             "official_folds": ti["n_folds"], "official_repeats": ti["n_repeats"], "split_kind": split_kind,
             "split_source": sp, "split_sha256": shash, "n": n, "n_train_per_fold": [len(f["train"]) for f in folds],
             "n_test_per_fold": [len(f["test"]) for f in folds], "d_eff": data["d_eff"],
             "numeric_features_used": data["nonconstant_numeric"],
             "constant_numeric_dropped": sorted(set(data["numeric_features"]) - set(data["nonconstant_numeric"])),
             "nominal_features": data["nominal_features"], "has_categorical": bool(data["nominal_features"]),
             "onehot_dim_nominal": data["onehot_dim_nominal"], "n_missing_numeric": data["n_missing_numeric"],
             "excluded_columns_ignore_or_rowid": [f["name"] for f in di["features"] if f["is_ignore"] or
                                                  f["is_row_identifier"]],
             "dup_test_rows_in_train_frac": dup, "split_issues": issues, "eligible": not reasons,
             "ineligible_reasons": reasons}
    num_sig = Bn.row_signatures(data["X_num"])
    return entry, set(num_sig)


def overlap(sig_new, sig_old):
    return len(sig_new & sig_old) / max(1, min(len(sig_new), len(sig_old)))


def github_metadata(ta_reg_ids, retries, timeout):
    """best effort: pin TabArena repo commit and look for task metadata files mentioning the regression task IDs"""
    res = {"repo": "autogluon/tabarena"}
    try:
        c = json.loads(Bn.fetch("https://api.github.com/repos/autogluon/tabarena/commits/main", retries=retries,
                                timeout=timeout))
        sha = c["sha"]
        res["commit"] = sha
        tree = json.loads(Bn.fetch(f"https://api.github.com/repos/autogluon/tabarena/git/trees/{sha}?recursive=1",
                                   retries=retries, timeout=timeout))
        cands = [t["path"] for t in tree.get("tree", []) if t.get("type") == "blob"
                 and "metadata" in t["path"].lower() and t["path"].lower().endswith((".csv", ".json"))
                 and t.get("size", 0) < 3_000_000]
        res["metadata_files_found"] = cands[:50]
        hits = {}
        for p in cands[:8]:
            txt = Bn.fetch(f"https://raw.githubusercontent.com/autogluon/tabarena/{sha}/{p}", retries=retries,
                           timeout=timeout).decode("utf-8", "replace")
            hits[p] = {"sha256": hashlib.sha256(txt.encode()).hexdigest(),
                       "regression_task_ids_present": [t for t in ta_reg_ids if str(t) in txt]}
        res["files_checked"] = hits
        res["status"] = "ok"
    except Exception as e:
        res["status"] = f"unavailable: {e}"
    return res


def baseline_provenance(try_pip):
    info = {"pip_xrfm": None}
    try:
        import xrfm  # noqa: F401
    except Exception:
        if try_pip:
            try:
                ver = json.loads(Bn.fetch("https://pypi.org/pypi/xrfm/json", retries=3, timeout=60))["info"]["version"]
                r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", f"xrfm=={ver}"],
                                   capture_output=True, text=True, timeout=900)
                info["pip_xrfm"] = {"version_requested": ver, "returncode": r.returncode, "stderr_tail": r.stderr[-400:]}
            except Exception as e:
                info["pip_xrfm"] = {"error": str(e)}
    info["versions"] = B.versions()
    # adapter smoke validation on synthetic data (not benchmark training)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 5))
    y = X[:, 0] + .1 * rng.normal(size=120)
    ok = {}
    for nm, mk in (("catboost", lambda: B.CatBoostAdapter({"iterations": 50}, seed=0)), ("ridge", lambda: B.RidgeAdapter()),
                   ("isotropic_krr", lambda: C.KRR(None, 1e-3)), ("xrfm", lambda: B.XRFMAdapter())):
        try:
            p = mk().fit(X[:100], y[:100]).predict(X[100:])
            ok[nm] = bool(np.all(np.isfinite(p)) and len(p) == 20)
        except Exception as e:
            ok[nm] = f"unavailable: {type(e).__name__}: {str(e)[:200]}"
    info["adapter_smoke"] = ok
    info["adapters"] = {"catboost": B.CATBOOST_CONFIGS, "ridge": B.RIDGE_CONFIGS,
                        "krr": "srrg_core.KRR (median bandwidth, alpha in {1e-3,1e-1})"}
    return info


def select(ta_ok, ta_meta, ctr_ok, ctr_meta, out, limit, log):
    """apply the registry rule; returns dev, locked, excluded"""
    selected, sigs, excluded = [], [], []
    ta_names = {Bn.norm_name(m["name"]) for m in ta_meta.values() if m["task_type_id"] == 2}

    def consider(tid, meta, source):
        if meta["n_instances"] > PREFILTER_N:
            excluded.append({"task_id": tid, "source": source, "name": meta["name"],
                             "reason": f"n_instances={meta['n_instances']:.0f} -> n_train>10000 (qualities prefilter)"})
            return
        try:
            entry, sig = process(tid, source, out)
        except Exception as e:
            excluded.append({"task_id": tid, "source": source, "name": meta["name"], "reason": f"fetch/parse error: {e}"})
            log.append(f"task {tid}: {e}")
            return
        if not entry["eligible"]:
            excluded.append({"task_id": tid, "source": source, "name": entry["name"],
                             "reason": "; ".join(entry["ineligible_reasons"]), "entry": entry})
            return
        ov = [(s["task_id"], overlap(sig, o)) for s, o in zip(selected, sigs)]
        bad = [(t, o) for t, o in ov if o >= 0.5]
        if bad:
            excluded.append({"task_id": tid, "source": source, "name": entry["name"],
                             "reason": f"row overlap >=50% with selected task(s) {bad}", "entry": entry})
            return
        entry["max_row_overlap_with_selected"] = max([o for _, o in ov], default=0.0)
        selected.append(entry)
        sigs.append(sig)

    if ta_ok:
        reg = sorted(t for t, m in ta_meta.items() if m["task_type_id"] == 2)[:limit]
        for tid in reg:
            consider(tid, ta_meta[tid], "tabarena-v0.1")
            if len(selected) >= N_DEV + N_LOCKED:
                break
    if len(selected) < N_DEV + N_LOCKED and ctr_ok:
        reg = sorted(t for t, m in ctr_meta.items() if m["task_type_id"] == 2)
        added = 0
        for tid in reg:
            if len(selected) >= N_DEV + N_LOCKED or added >= limit:
                break
            if Bn.norm_name(ctr_meta[tid]["name"]) in ta_names:
                excluded.append({"task_id": tid, "source": "openml-ctr23", "name": ctr_meta[tid]["name"],
                                 "reason": "same dataset name as a TabArena regression task"})
                continue
            consider(tid, ctr_meta[tid], "openml-ctr23")
            added += 1
    # dev = first 3 by task ID among the primary source (TabArena if available), locked = the rest
    return selected[:N_DEV], selected[N_DEV:N_DEV + N_LOCKED], excluded


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    retries, timeout = (2, 30) if smoke else (6, 120)
    limit = int(cfg.get("limit_tasks", 2 if smoke else 10 ** 6))
    os.makedirs(os.path.join(out, "splits"), exist_ok=True)
    jobio.stage("fetch suites")
    src, log = {}, []
    ta_ok = ctr_ok = False
    ta_meta = ctr_meta = {}
    try:
        src["tabarena"], ta_meta = suite_tasks(Bn.SUITE_TABARENA, retries, timeout)
        ta_ok = True
    except Exception as e:
        src["tabarena"] = {"status": f"unavailable: {e}"}
    try:
        src["ctr23"], ctr_meta = suite_tasks(Bn.SUITE_CTR23, retries, timeout)
        ctr_ok = True
    except Exception as e:
        src["ctr23"] = {"status": f"unavailable: {e}"}
    if not ta_ok and not ctr_ok:
        jobio.dump(os.path.join(out, "fetch_log.json"), Bn.LOG)
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"sources": src},
                "decision": "neither TabArena (OpenML suite 457) nor OpenML-CTR23 (suite 353) reachable; no task IDs invented"}
    ta_reg = sorted(t for t, m in ta_meta.items() if m["task_type_id"] == 2)
    jobio.stage("tabarena github metadata (best effort)")
    src["tabarena_github"] = github_metadata(ta_reg, 2 if smoke else 4, timeout) if not smoke else {"status": "skipped (smoke)"}

    jobio.stage("process tasks")
    dev, locked, excluded = select(ta_ok, ta_meta, ctr_ok, ctr_meta, out, limit, log)

    jobio.stage("immutability re-check")
    recheck = {}
    try:
        for key, sid in (("tabarena", Bn.SUITE_TABARENA), ("ctr23", Bn.SUITE_CTR23)):
            if key in src and "task_ids_sha256" in src[key]:
                i2, _ = suite_tasks(sid, retries, timeout)
                recheck[key] = i2["task_ids_sha256"] == src[key]["task_ids_sha256"]
        for e in dev + locked:
            d2 = Bn.fetch_json(f"/data/{e['dataset_id']}", retries=retries, timeout=timeout)["data_set_description"]
            recheck[f"md5_{e['task_id']}"] = d2.get("md5_checksum") == e["md5"] and d2.get("version") == e["dataset_version"]
    except Exception as e:
        recheck["error"] = str(e)
    stable = bool(recheck) and all(v is True for k, v in recheck.items() if k != "error") and "error" not in recheck

    jobio.stage("baseline provenance")
    base = baseline_provenance(try_pip=bool(cfg.get("pip_xrfm", not smoke)))

    for e in dev:
        e["role"] = "dev"
    for e in locked:
        e["role"] = "locked"
    claim = "inferential_possible" if len(locked) >= MIN_LOCKED_INFERENCE else "exploratory"
    core = [{k: e[k] for k in ("task_id", "dataset_id", "dataset_version", "md5", "split_kind", "split_sha256", "role",
                               "source")} for e in dev + locked]
    manifest = {"manifest_version": "srrg-A5-1", "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "rules": {"n_train_max": N_TRAIN_MAX, "d_eff_max": D_EFF_MAX, "d_eff_definition":
                          "non-constant numeric non-target features (ignore/row-id excluded); nominal features "
                          "recorded but not counted (core is numeric-only)", "sort": "OpenML task ID ascending",
                          "n_dev": N_DEV, "n_locked_max": N_LOCKED, "min_locked_for_inference": MIN_LOCKED_INFERENCE,
                          "supplement": "OpenML-CTR23 same rule, ascending task ID, skip same-name or >=50% row "
                                        "overlap with an already selected dataset",
                          "splits": "official repeat 0 3-fold if available else 3-fold seeded split (seed 0)",
                          "prefilter_n_instances": PREFILTER_N, "no_scores_used": True},
                "sources": src, "dev": dev, "locked": locked, "claim_level": claim,
                "selection_core": core, "manifest_sha256": hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest(),
                "baselines": base, "immutability_recheck": recheck}
    jobio.dump(os.path.join(out, "manifest.json"), manifest)
    jobio.dump(os.path.join(out, "excluded_tasks.json"), excluded)
    jobio.dump(os.path.join(out, "fetch_log.json"), Bn.LOG)
    write_csv(os.path.join(out, "manifest_tasks.csv"),
              [{k: e[k] for k in ("role", "task_id", "source", "name", "dataset_id", "dataset_version", "n", "d_eff",
                                  "has_categorical", "split_kind", "split_sha256")} for e in dev + locked])
    leak_ok = all(not e["split_issues"] for e in dev + locked)
    versions_ok = all(base["versions"].get(k) for k in ("numpy", "scipy", "sklearn", "catboost"))
    checks = {"n_dev_ok": len(dev) == N_DEV, "manifest_stable_on_refetch": stable, "no_split_leakage": leak_ok,
              "baseline_versions_recorded": versions_ok, "md5_verified_all": all(e["md5_verified"] for e in dev + locked)}
    passed = all(checks.values())
    criteria = {"manifest_immutable": "suite task lists and dataset md5/version identical on re-fetch",
                "no_leakage": "train/test disjoint & complete per fold; target/ignore/row-id excluded",
                "baseline_versions": "numpy/scipy/sklearn/catboost versions recorded (xrfm optional)",
                "too_few_tasks": "claim downgraded to exploratory (not a failure)"}
    evidence = {"checks": checks, "claim_level": claim, "n_dev": len(dev), "n_locked": len(locked),
                "dev_task_ids": [e["task_id"] for e in dev], "locked_task_ids": [e["task_id"] for e in locked],
                "manifest_sha256": manifest["manifest_sha256"], "sources_status": {k: v.get("status") for k, v in src.items()},
                "xrfm_available": base["adapter_smoke"].get("xrfm") is True, "versions": base["versions"],
                "n_excluded": len(excluded), "smoke": smoke, "log": log[:20],
                "evidence_paths": ["manifest.json", "manifest_tasks.csv", "excluded_tasks.json", "splits/", "fetch_log.json"]}
    dec = (f"manifest pinned: {len(dev)} dev + {len(locked)} locked tasks, claim level {claim}" if passed
           else "manifest not valid: " + ", ".join(k for k, v in checks.items() if not v))
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence,
            "decision": ("SMOKE: " if smoke else "") + dec}


if __name__ == "__main__":
    jobio.run(main)
