"""GCMR K5: natural shift with a source-domain budget (benchmark chosen in K0 by a pre-registered rule).

Registry K5: one natural benchmark chosen in K0, not by target performance: WILDS CivilComments (identity-group
metadata; text scores from two FIXED encoders) or sensor data with domain/time and two views (Gas drift fallback).
Source domains set the drift budget d; target labels only after the lock. 3 target environments, 5 seeds.
Gate: if the target moment drift exceeds the budget -> that environment is invalid, no guarantee claimed. Keep the
benchmark only if the source audit supports the assumption AND there is a conditional improvement; otherwise the claim
is limited to controlled shift (FAIL here, an honest negative).

Locked choices (IMPLEMENTATION_NOTES.md, written before any target label is read):
  * dataset: first entry of manifest['k5_natural_preference'] that downloads; a sha256 mismatch -> BLOCKED (no silent
    switch). Encoders (CPU): A = hashed word 1-2-grams, B = hashed char_wb 3-5-grams (2^20 dims, no learned vocabulary),
    each followed by a LogisticRegression head fit on source-fit rows; anchor = LogisticRegression on [A|B].
    Gas: A = sensors 1-8 (f1-f64), B = sensors 9-16 (f65-f128), standardized, LogisticRegression; anchor on all.
  * source = K0 natural-split source rows, split 50/50 (seed 20261211) into source-fit / source-cal.
  * source domains (cal rows): CivilComments = 8 identity groups (>= 0.5) + 'none'; Gas = batches 1-5.
  * budget d = max over source domains with >= 100 cal rows of [max_{g,c} |mu_k - mu_cal| - e(n_k) - e(n_cal)]_+.
  * audit (leave-one-domain-out): domain k is covered iff its excess drift <= max excess of the other domains;
    audit supports A iff every domain is covered.
  * target environments (label-free definitions): CivilComments test rows with no identity / gender identity
    (male|female|LGBTQ) / religion-or-race identity (christian|muslim|other_religions|black|white); Gas batches
    {6}, {7}, {8,9,10}. Target batch per seed = min(12000, floor(0.8 |env|)) rows without replacement.
"""
import io, sys, json, time, shutil, tarfile, tempfile, hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import gcmr_core as gc  # noqa: E402
import gcmr_real as gr  # noqa: E402

SEEDS = [4500, 4501, 4502, 4503, 4504]
SPLIT_SEED = 20261211
N_T_MAX = 12000
MIN_DOMAIN = 100
IDENT = ["male", "female", "LGBTQ", "christian", "muslim", "other_religions", "black", "white"]
GENDER = ["male", "female", "LGBTQ"]
RELRACE = ["christian", "muslim", "other_religions", "black", "white"]


# ------------------------------------------------------------------------------------------------ data
def load_civil(path):
    with tarfile.open(path, "r:*") as tf:
        m = [x for x in tf.getmembers() if x.name.endswith("all_data_with_identities.csv")][0]
        raw = tf.extractfile(m).read()
    df = pd.read_csv(io.BytesIO(raw), index_col=0)
    return df, {m.name: hashlib.sha256(raw).hexdigest()}


def verify(name, rec, files, df, src, tgt):
    import k0_benchmark as k0
    exp = rec.get("member_sha256", {})
    bad = {k: (v, files.get(k)) for k, v in exp.items() if files.get(k) != v}
    if bad or not exp:
        raise gr.Blocked(f"{name}: member sha256 mismatch vs K0 manifest: {bad}")
    if len(df) != rec["n_rows"]:
        raise gr.Blocked(f"{name}: n_rows {len(df)} != manifest {rec['n_rows']}")
    ns = rec.get("natural_split") or {}
    if not ns:
        raise gr.Blocked(f"{name}: no natural source/target split in the K0 manifest")
    ok = {"source": k0.idx_hash(src) == ns["source"]["sha256"], "target": k0.idx_hash(tgt) == ns["target"]["sha256"]}
    if not all(ok.values()):
        raise gr.Blocked(f"{name}: natural split hash mismatch {ok}")
    return ok


def build_civil(path, rec, smoke):
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    import scipy.sparse as sp
    try:
        df, files = load_civil(path)
    except Exception as e:  # noqa: BLE001
        raise gr.Blocked(f"civilcomments archive does not parse ({type(e).__name__}: {e})")
    df["y"] = (df["toxicity"] >= .5).astype(int)
    src = np.where(df["split"].values == "train")[0]
    tgt = np.where(df["split"].values == "test")[0]
    chk = verify("wilds_civilcomments_v1.0", rec, files, df, src, tgt)
    fit, cal = split_source(src)
    use = np.r_[fit, cal, tgt]
    txt = df["comment_text"].fillna("").astype(str).values
    nf = 2 ** (14 if smoke else 20)
    mats = {}
    for v, kw in (("A", dict(analyzer="word", ngram_range=(1, 2))), ("B", dict(analyzer="char_wb", ngram_range=(3, 5)))):
        jobio.stage(f"encoder {v}")
        X = HashingVectorizer(n_features=nf, alternate_sign=False, dtype=np.float32, **kw).transform(txt[use])
        mats[v] = X.tocsr()
    y = df["y"].values
    inv = np.full(len(df), -1)
    inv[use] = np.arange(len(use))
    lf = inv[fit]
    scores = {}
    for v, X in (("A", mats["A"]), ("B", mats["B"]), ("anchor", None)):
        jobio.stage(f"head {v}")
        X = X if X is not None else sp.hstack([mats["A"], mats["B"]]).tocsr()
        m = LogisticRegression(max_iter=1000).fit(X[lf], y[fit])
        s = np.full(len(df), np.nan)
        s[use] = m.predict_proba(X)[:, 1]
        scores[v] = s
    I = (df[IDENT].fillna(0).values >= .5)
    gmask = (df[GENDER].fillna(0).values >= .5).any(1)
    rmask = (df[RELRACE].fillna(0).values >= .5).any(1)
    none = ~I.any(1)
    domains = {g: cal[I[cal, j]] for j, g in enumerate(IDENT)}
    domains["none"] = cal[none[cal]]
    envs = {"test_no_identity": tgt[none[tgt]], "test_gender_identity": tgt[gmask[tgt]],
            "test_religion_race_identity": tgt[rmask[tgt]]}
    enc = {"A": "HashingVectorizer(word 1-2-grams, 2^20, no sign) + LogisticRegression(max_iter=1000)",
           "B": "HashingVectorizer(char_wb 3-5-grams, 2^20, no sign) + LogisticRegression(max_iter=1000)",
           "anchor": "LogisticRegression(max_iter=1000) on [A|B] features", "n_features": nf}
    return y, scores, fit, cal, tgt, domains, envs, enc, chk


def build_gas(path, rec):
    import k0_benchmark as k0
    try:
        df, files, info = k0.p_gas(path)
    except Exception as e:  # noqa: BLE001
        raise gr.Blocked(f"gas archive does not parse ({type(e).__name__}: {e})")
    src, tgt = info["natural_split"]["source"], info["natural_split"]["target"]
    chk = verify("uci_gas_sensor_drift", rec, files, df, src, tgt)
    fit, cal = split_source(src)
    y = df["y"].values.astype(int)
    A = [f"f{i}" for i in range(1, 65)]
    B = [f"f{i}" for i in range(65, 129)]
    scores = {"A": gr.fit_logreg(df[A], y, fit, []), "B": gr.fit_logreg(df[B], y, fit, []),
              "anchor": gr.fit_logreg(df[A + B], y, fit, [])}
    bt = df["batch"].values
    domains = {f"batch{k}": cal[bt[cal] == k] for k in range(1, 6)}
    envs = {"batch6": tgt[bt[tgt] == 6], "batch7": tgt[bt[tgt] == 7], "batch8_10": tgt[bt[tgt] >= 8]}
    enc = {"A": "sensors 1-8 (f1-f64) standardized + LogisticRegression", "B": "sensors 9-16 (f65-f128)",
           "anchor": "LogisticRegression on f1-f128"}
    return y, scores, fit, cal, tgt, domains, envs, enc, chk


def split_source(src):
    p = np.random.default_rng(SPLIT_SEED).permutation(len(src))
    h = len(src) // 2
    return np.sort(src[p[:h]]), np.sort(src[p[h:]])


# --------------------------------------------------------------------------------------------- budget
def moments(f, y, ix, Gc):
    n = len(ix)
    return np.r_[Gc @ np.bincount(f[ix][y[ix] == 1], minlength=Gc.shape[1]),
                 Gc @ np.bincount(f[ix][y[ix] == 0], minlength=Gc.shape[1])] / n


def budget(f, y, cal, domains, protocol):
    """source-only budget and leave-one-domain-out audit (labels of SOURCE cal rows only)."""
    Gc = gr.group_index(protocol["bins"])
    M = 2 * Gc.shape[0]
    mc = moments(f, y, cal, Gc)
    e = lambda n: np.sqrt(np.log(4 * M / protocol["delta"]) / (2 * n))  # noqa: E731
    rows = []
    for k, ix in domains.items():
        if len(ix) < MIN_DOMAIN:
            rows.append({"domain": k, "n_cal": int(len(ix)), "used": False})
            continue
        raw = float(np.abs(moments(f, y, ix, Gc) - mc).max())
        rows.append({"domain": k, "n_cal": int(len(ix)), "used": True, "raw_drift": raw,
                     "noise": float(e(len(ix)) + e(len(cal))), "excess": max(0.0, raw - e(len(ix)) - e(len(cal)))})
    used = [r for r in rows if r["used"]]
    d = max((r["excess"] for r in used), default=np.nan)
    for r in used:
        others = [o["excess"] for o in used if o is not r]
        r["budget_without"] = max(others) if others else np.nan
        r["covered_lodo"] = bool(others and r["excess"] <= r["budget_without"] + 1e-15)
    supports = bool(len(used) >= 2 and all(r["covered_lodo"] for r in used))
    return float(d), rows, supports


# ----------------------------------------------------------------------------------------------- run
def run_env_seed(item):
    env, ix_env, seed, b, f, y, pos, neg, n_cal, d, protocol, nb = item
    rng = np.random.default_rng([seed, int(hashlib.sha256(env.encode()).hexdigest()[:8], 16)])
    n_t = min(N_T_MAX, int(.8 * len(ix_env)))
    idx = np.sort(rng.choice(ix_env, n_t, replace=False))
    out, diag = gr.infer(b[idx], f[idx], pos, neg, n_cal, seed, protocol, d=d,
                         extra_anchors={"naive_bayes": nb[idx]})
    rows = gr.evaluate(out, diag, y[idx], f[idx], {"source": b[idx]}, viol_tol=protocol["violation_tol"])
    Gc = gr.group_index(protocol["bins"])
    drift = float(np.abs(moments(f, y, idx, Gc) - np.r_[Gc @ pos, Gc @ neg]).max())
    valid = next(r["labels_feasible_own"] for r in rows if r["method"] == "GCMR_all")
    for r in rows:
        r.update(env=env, seed=seed, n_t=n_t, budget_d=d, target_moment_drift=drift, env_seed_valid=bool(valid),
                 sel_graph=diag["selection"]["graph_aware"])
    return rows


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    out = Path(out)
    protocol = json.loads(json.dumps(gr.PROTOCOL))
    seeds = cfg.get("seeds", SEEDS[:2] if smoke else SEEDS)
    try:
        manifest, man_info = gr.load_manifest(cfg)
    except gr.Blocked as e:
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"reason": str(e)}, "decision": f"K5 BLOCKED: {e}"}
    import k0_benchmark as k0
    pref = manifest.get("k5_natural_preference") or ["wilds_civilcomments_v1.0", "uci_gas_sensor_drift"]
    work = Path(tempfile.mkdtemp(prefix="gcmr_k5_"))
    tried = {}
    built = None
    try:
        for name in pref:
            rec = manifest["datasets"].get(name)
            if not rec or rec.get("status") != "locked" or not rec.get("natural_split"):
                tried[name] = "not eligible in K0 manifest"
                continue
            url = (cfg.get("urls") or {}).get(name, rec["url"])
            jobio.stage(f"download {name}")
            try:
                dl = k0.download(url, work / (name + ".bin"), timeout=int(cfg.get("timeout_s", 300)))
            except Exception as e:  # noqa: BLE001  (unavailable -> next eligible by the K0 rule)
                tried[name] = f"download failed: {e}"
                continue
            if name.startswith("wilds_civilcomments"):
                built = build_civil(work / (name + ".bin"), rec, smoke)
            elif name == "uci_gas_sensor_drift":
                built = build_gas(work / (name + ".bin"), rec)
            else:
                tried[name] = "no K5 builder"
                continue
            chosen, dlinfo = name, dl
            break
    except gr.Blocked as e:
        return {"status": "BLOCKED", "criteria": {"data_integrity": False}, "evidence": {"reason": str(e),
                                                                                          "tried": tried},
                "decision": f"K5 BLOCKED: {e}"}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if built is None:
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"tried": tried},
                "decision": "K5 BLOCKED: no pre-registered natural benchmark could be fetched."}
    y, scores, fit, cal, tgt, domains, envs, enc, chk = built
    jobio.stage("partitions + budget (source only)")
    bins = protocol["bins"]
    a4, eA = gr.quantile_bins(np.nan_to_num(scores["A"]), fit, bins)
    b4, eB = gr.quantile_bins(np.nan_to_num(scores["B"]), fit, bins)
    f = a4 * bins + b4
    b = scores["anchor"]
    tc = np.zeros((2, bins, bins))
    np.add.at(tc, (y[fit], a4[fit], b4[fit]), 1)
    import gcmr_synth as gs
    nb = gs.naive_bayes(tc)[f]
    pos, neg, n_cal = gr.cal_moments(f, y, cal, bins)
    d, dom_rows, supports = budget(f, y, cal, domains, protocol)
    if not np.isfinite(d):
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"domains": dom_rows},
                "decision": "K5 BLOCKED: fewer than one source domain with >= 100 cal rows."}
    cm = gr.cell_mass_check(f, y, fit, protocol["cell_mass_check"], bins)
    lock = {"dataset": chosen, "tried_before": tried, "download_sha256": dlinfo["sha256"], "split_hash_ok": chk,
            "manifest": man_info, "encoders": enc, "n_fit": int(len(fit)), "n_cal": int(len(cal)),
            "n_target": int(len(tgt)), "bins_edges_fit": {"A": eA.tolist(), "B": eB.tolist()},
            "cell_mass_check": cm, "budget_d": d, "audit_supports_assumption": supports,
            "source_domains": dom_rows, "envs": {k: int(len(v)) for k, v in envs.items()},
            "seeds": seeds, "n_t_rule": f"min({N_T_MAX}, floor(0.8 |env|)) without replacement",
            "protocol_version": protocol["version"], "radius_rule": "d + e_s(n_cal) + e_t(n_t), M = 24, delta = .05"}
    locked_sha = jobio.sha256_of(lock)
    md = ["# GCMR K5 locked protocol (written before target labels are read)", "",
          f"- dataset: **{chosen}** (K0 preference order {pref}; skipped: {tried or 'none'})",
          f"- encoders: {json.dumps(enc)}", f"- source fit / cal rows: {len(fit)} / {len(cal)}; target rows {len(tgt)}",
          f"- frozen bin edges (source fit): A={np.round(eA, 6).tolist()} B={np.round(eB, 6).tolist()}",
          f"- budget d (source domains, excess drift beyond Hoeffding noise): **{d:.6f}**",
          f"- leave-one-domain-out audit supports Assumption A: **{supports}**",
          "- source domains: " + "; ".join(f"{r['domain']} n={r['n_cal']} excess={r.get('excess', 'unused')}"
                                           for r in dom_rows),
          f"- target environments: {lock['envs']}", f"- seeds {seeds}; {lock['n_t_rule']}",
          f"- methods: GCMR_graph (primary), fixed/random/max-cert, all-moments, one-view, prior-only, "
          f"max-entropy, naive Bayes; protocol {protocol['version']}", f"- lock sha256: {locked_sha}"]
    (out / "locked_protocol.md").write_text("\n".join(md) + "\n")
    jobio.dump(str(out / "locked_protocol.json"), lock)
    # --------------------------------------------- target labels from here on (evaluation only)
    items = [(env, ix, s, b, f, y, pos, neg, n_cal, d, protocol, nb) for env, ix in envs.items() for s in seeds]
    jobio.stage(f"evaluate x{len(items)}")
    df = pd.DataFrame([r for rs in jobio.pmap(run_env_seed, items) for r in rs])
    df.to_csv(out / "natural_shift_results.csv", index=False)
    aud = pd.DataFrame([{"kind": "source_domain", **r} for r in dom_rows])
    env_rows = []
    for env, e in df[df.method == "GCMR_graph"].groupby("env"):
        env_rows.append({"kind": "target_env", "domain": env, "n_seeds": int(len(e)),
                         "valid_seeds": int(e.env_seed_valid.sum()), "budget_d": d,
                         "target_moment_drift_median": float(e.target_moment_drift.median()),
                         "radius": float(e.radius.iloc[0]), "gain_mean": float(e.gain_vs_source.mean()),
                         "cert_median": float(e.certificate.median())})
    pd.concat([aud, pd.DataFrame(env_rows)], ignore_index=True).to_csv(out / "natural_shift_audit.csv", index=False)
    jobio.stage("gate")
    g = df[df.method == "GCMR_graph"]
    gv = g[g.env_seed_valid]
    ci = gr.paired_ci(gv.gain_vs_source.values, protocol["boot_B"], protocol["boot_lock"])
    cond_impr = bool(len(gv) and ci["lo"] > 0)
    vr = df[df.env_seed_valid & df.violation.notna()]
    max_viol = float(vr.violation.max()) if len(vr) else -np.inf
    n_deg = int(df[df.env_seed_valid & df.degraded_when_feasible].shape[0])
    no_viol = max_viol <= protocol["violation_tol"] and n_deg == 0
    inval = g[~g.env_seed_valid]
    criteria = {"audit_supports_assumption": supports, "conditional_improvement_ci_lo_gt_0": cond_impr,
                "no_violation_when_feasible": bool(no_viol), "n_valid_env_seeds": int(len(gv)),
                "n_invalid_env_seeds": int(len(inval))}
    passed = supports and cond_impr and no_viol
    evidence = {"dataset": chosen, "budget_d": d, "source_domains": dom_rows, "conditional_gain_ci": ci,
                "max_violation": max_viol, "n_degraded_when_feasible": n_deg, "env_summary": env_rows,
                "invalid_env_seeds_GCMR_graph": {"n": int(len(inval)), "changed": int(inval.changed.sum()),
                                                 "degraded": int((inval.gain_vs_source < -1e-8).sum())},
                "locked_protocol_sha256": locked_sha, "cell_mass_check": cm}
    dec = ("K5 PASS: source audit supports the transfer assumption and the repair improves Brier conditionally on "
           "valid environments; no violation." if passed else
           "K5 FAIL: source audit does not support Assumption A and/or no conditional improvement -> natural-shift "
           "claim dropped; GCMR claims limited to controlled shift. Environments whose drift exceeds the budget "
           "are reported invalid (no guarantee claimed).")
    if smoke:
        dec = "SMOKE run: not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence, "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
