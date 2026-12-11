"""J0 | Novelty and benchmark audit (Kaggle CPU, internet ON).
Registry: inspect full papers and code for the closest structured varying-coefficient / union-dictionary model;
lock dataset manifests, splits, seeds and budget.
Gate: no exact prior equivalence without a distinct testable claim; at least 2 valid dev contexts + 1 held-out
candidate for J6. If absent, synthetic-only scope.
Outputs: prior_art.md, datasets.json, preregistration.json.

Part (a) (prior-art reading) was done by the agent with web tools -> code/prior_art.md + prior_art_verdict.json;
this job copies them and computes the gate. Part (b) downloads the candidate datasets, records URLs and sha256,
checks schema validity WITHOUT looking at target values beyond presence/numeric type, and locks splits."""
import os
import io
import re
import json
import time
import shutil
import hashlib
import zipfile
import urllib.request
import numpy as np
import jobio
import cisir_prereg as pr

HERE = os.path.dirname(os.path.abspath(__file__))
MIN_SUPPORT = 30            # spec 02: min cell < 30 train samples -> unsupported
UA = "cisir-benchmark-audit/1.0"

DATASETS = [   # role fixed BEFORE any result (spec 06 'Real-world candidate datasets'); backup replaces the first invalid role
    {"name": "uci_bike_sharing_hourly", "role": "dev", "url": "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
     "member": "hour.csv"},
    {"name": "uci_energy_efficiency", "role": "dev", "url": "https://archive.ics.uci.edu/static/public/242/energy+efficiency.zip",
     "member": "ENB2012_data.xlsx"},
    {"name": "uci_online_news_popularity", "role": "heldout", "url": "https://archive.ics.uci.edu/static/public/332/online+news+popularity.zip",
     "member": "OnlineNewsPopularity/OnlineNewsPopularity.csv"},
    {"name": "uci_communities_and_crime", "role": "backup", "url": "https://archive.ics.uci.edu/static/public/183/communities+and+crime.zip",
     "member": "communities.data"},
]

CENSUS_REGION = {}          # state FIPS -> region (US Census: 0 Northeast, 1 Midwest, 2 South, 3 West)
for _r, _codes in enumerate([[9, 23, 25, 33, 44, 50, 34, 36, 42],
                             [17, 18, 26, 39, 55, 19, 20, 27, 29, 31, 38, 46],
                             [10, 11, 12, 13, 24, 37, 45, 51, 54, 1, 21, 28, 47, 5, 22, 40, 48],
                             [4, 8, 16, 30, 32, 35, 49, 56, 2, 6, 15, 41, 53]]):
    for _c in _codes:
        CENSUS_REGION[_c] = _r


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def fetch(url, cache_dir=None, tries=3):
    name = os.path.basename(url)
    if cache_dir and os.path.exists(os.path.join(cache_dir, name)):
        return open(os.path.join(cache_dir, name), "rb").read(), "cache"
    err = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read(), "download"
        except Exception as e:      # network problems are recorded, not hidden
            err = e
            time.sleep(2 * (k + 1))
    raise RuntimeError(f"download failed: {err!r}")


def read_xlsx_first_sheet(b):
    """pandas.read_excel, with a dependency-free fallback (zip/xml) if openpyxl is missing"""
    import pandas as pd
    try:
        return pd.read_excel(io.BytesIO(b))
    except ImportError:
        return xlsx_fallback(b)


def xlsx_fallback(b):
    import pandas as pd
    import xml.etree.ElementTree as ET
    z = zipfile.ZipFile(io.BytesIO(b))
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
            shared.append("".join(t.text or "" for t in si.iter("{%s}t" % ns["m"])))
    rows = []
    for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).iter("{%s}row" % ns["m"]):
        vals = {}
        for cell in row.findall("m:c", ns):
            col = re.match(r"[A-Z]+", cell.get("r")).group(0)
            v = cell.find("m:v", ns)
            if v is None:
                continue
            vals[col] = shared[int(v.text)] if cell.get("t") == "s" else float(v.text)
        rows.append(vals)
    cols = sorted(rows[0], key=lambda s: (len(s), s))
    header = [rows[0][c] for c in cols]
    data = [[r.get(c) for c in cols] for r in rows[1:] if r]
    return pd.DataFrame(data, columns=header)


def split_hash(idx):
    return jobio.sha256_of([int(i) for i in np.sort(np.asarray(idx))])


def folds_manifest(ctx, folds, G):
    out, ok = [], True
    for k, (tr, te) in enumerate(folds):
        sup_tr = np.bincount(ctx[tr], minlength=G)
        sup_te = np.bincount(ctx[te], minlength=G)
        ok &= bool(sup_tr.min() >= MIN_SUPPORT)
        out.append({"fold": k, "n_train": int(len(tr)), "n_test": int(len(te)), "train_sha256": split_hash(tr),
                    "test_sha256": split_hash(te), "train_context_support": sup_tr.tolist(),
                    "test_context_support": sup_te.tolist()})
    return out, ok


def prepare(spec, raw):
    """schema audit + locked split. Only uses feature/context columns and target presence (never y values)."""
    import pandas as pd
    z = zipfile.ZipFile(io.BytesIO(raw))
    member = z.read(spec["member"])
    man = {"member": spec["member"], "member_sha256": sha256_bytes(member)}
    name = spec["name"]
    if name == "uci_bike_sharing_hourly":
        d = pd.read_csv(io.BytesIO(member)).sort_values("instant", kind="stable").reset_index(drop=True)
        target = "cnt"
        drop = ["instant", "dteday", "casual", "registered", "cnt", "workingday"]
        hb = (d["hr"].values // 6).astype(int)                    # hour blocks 0-5, 6-11, 12-17, 18-23
        ctx = (d["workingday"].values.astype(int) * 4 + hb).astype(int)
        G = 8
        ctx_def = "context = 4*workingday + hour_block (hr//6); G=8 (Walsh bits: workingday, 2 hour-block bits)"
        n = len(d)
        blocks = np.array_split(np.arange(n), 4)                   # chronological (instant order)
        folds = [(np.concatenate(blocks[:k + 1]), blocks[k + 1]) for k in range(3)]
        split_def = "forward-chaining on 4 contiguous chronological blocks: fold k trains on blocks<=k, tests block k+1"
        leakage = ["casual", "registered (cnt = casual + registered)", "instant", "dteday"]
    elif name == "uci_energy_efficiency":
        d = read_xlsx_first_sheet(member)
        d = d.dropna(how="all").dropna(axis=1, how="all")
        target = "Y1"
        drop = ["X6", "Y1", "Y2"]
        levels = sorted(d["X6"].unique().tolist())
        ctx = np.searchsorted(np.asarray(levels), d["X6"].values).astype(int)
        G = len(levels)
        ctx_def = f"context = orientation X6 levels {levels}; G={G}"
        shape_vals = sorted(d["X1"].unique().tolist())             # relative compactness identifies the 12 shapes
        shape = np.searchsorted(np.asarray(shape_vals), d["X1"].values)
        fold_of = shape % 3
        folds = [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in range(3)]
        split_def = "group folds by building shape (X1 rank mod 3) so near-duplicate configurations never straddle train/test"
        leakage = ["Y2 (cooling load, alternate target) excluded"]
    elif name == "uci_online_news_popularity":
        d = pd.read_csv(io.BytesIO(member), skipinitialspace=True)
        d.columns = [c.strip() for c in d.columns]
        target = "shares"
        ch = ["data_channel_is_lifestyle", "data_channel_is_entertainment", "data_channel_is_bus",
              "data_channel_is_socmed", "data_channel_is_tech", "data_channel_is_world"]
        onehot = d[ch].values
        if np.any(onehot.sum(1) > 1):
            raise ValueError("data channel one-hot not exclusive")
        ctx = np.where(onehot.sum(1) == 0, 6, onehot.argmax(1)).astype(int)
        G = 7
        ctx_def = "context = data channel (lifestyle, entertainment, bus, socmed, tech, world, other); G=7 (not 2^q: local family only)"
        drop = ["url", "timedelta", "shares"] + ch
        order = np.argsort(-d["timedelta"].values, kind="stable")  # oldest article first
        cut = int(np.floor(0.8 * len(d)))
        folds = [(order[:cut], order[cut:])]
        split_def = "chronological: oldest 80% (by timedelta desc) = train, newest 20% = locked untouched test for J6"
        leakage = ["url", "timedelta (non-predictive per UCI)"]
    elif name == "uci_communities_and_crime":
        d = pd.read_csv(io.BytesIO(member), header=None, na_values="?")
        target = 127
        state = d[0].astype(int).values
        unknown = sorted(set(state.tolist()) - set(CENSUS_REGION))
        if unknown:
            raise ValueError(f"unknown state codes {unknown}")
        ctx = np.array([CENSUS_REGION[s] for s in state], int)
        G = 4
        ctx_def = "context = US Census region of state FIPS (Northeast, Midwest, South, West); descriptive only, not causal"
        miss = d.iloc[:, 5:127].isna().mean(0)
        sparse_cols = [int(c) for c in miss.index[miss > 0.5]]
        drop = [0, 1, 2, 3, 4, 127] + sparse_cols
        st_sorted = sorted(set(state.tolist()))
        fold_of = np.array([st_sorted.index(s) % 3 for s in state])
        folds = [(np.flatnonzero(fold_of != k), np.flatnonzero(fold_of == k)) for k in range(3)]
        split_def = "group folds by state (sorted FIPS rank mod 3)"
        leakage = ["state/county/community/communityname/fold identifiers", f"{len(sparse_cols)} features >50% missing dropped"]
    else:
        raise ValueError(name)
    y = pd.to_numeric(d[target], errors="coerce")
    target_ok = bool(y.notna().all())                              # presence/type only; values never summarised
    feats = [c for c in d.columns if c not in drop]
    Xdf = d[feats].apply(pd.to_numeric, errors="coerce")
    feat_numeric = bool(Xdf.notna().mean().min() > 0.5)
    fm, folds_ok = folds_manifest(ctx, folds, G)
    sup = np.bincount(ctx, minlength=G)
    reasons = []
    if not target_ok:
        reasons.append("target missing/non-numeric")
    if not feat_numeric:
        reasons.append("non-numeric features")
    if not (2 <= G <= 16):
        reasons.append("context levels outside 2..16")
    if not folds_ok:
        reasons.append(f"a training portion has a context cell < {MIN_SUPPORT}")
    if len(feats) < 2:
        reasons.append("fewer than 2 features")
    man.update({"n": int(len(d)), "target": str(target), "target_transform": "log1p" if name == "uci_online_news_popularity" else "none",
                "features": [str(f) for f in feats], "p": len(feats), "context": ctx_def, "G": int(G),
                "walsh_available": bool(G & (G - 1) == 0), "context_support": sup.tolist(),
                "context_sha256": jobio.sha256_of(ctx.tolist()), "split": split_def, "folds": fm,
                "leakage_removed": leakage, "missing_feature_rate_max": float(Xdf.isna().mean().max()),
                "valid": not reasons, "invalid_reasons": reasons,
                "y_inspected": "presence and numeric type only"})
    return man


def assign_roles(mans):
    """fixed in advance: backup replaces the first invalid role (dev before heldout); sets m['role_final']"""
    roles = {m["name"]: m["role_preregistered"] for m in mans}
    backup = next((m for m in mans if m["role_preregistered"] == "backup"), None)
    for want in ("dev", "heldout"):
        bad = [m for m in mans if roles[m["name"]] == want and not m["valid"]]
        if bad and backup is not None and backup["valid"] and roles[backup["name"]] == "backup":
            roles[backup["name"]] = want
            roles[bad[0]["name"]] = "invalid"
    for m in mans:
        m["role_final"] = roles[m["name"]] if m["valid"] else "invalid"
    dev = [m["name"] for m in mans if m["role_final"] == "dev"]
    held = [m["name"] for m in mans if m["role_final"] == "heldout"]
    return dev, held


def main(cfg, out):
    jobio.stage("prior_art")
    pa_md = os.path.join(HERE, "prior_art.md")
    pa_js = os.path.join(HERE, "prior_art_verdict.json")
    if not (os.path.exists(pa_md) and os.path.exists(pa_js)):
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"reason": "prior_art.md / prior_art_verdict.json missing"},
                "decision": "J0 BLOCKED: prior-art audit files missing"}
    shutil.copy(pa_md, os.path.join(out, "prior_art.md"))
    shutil.copy(pa_js, os.path.join(out, "prior_art_verdict.json"))
    verdict = json.load(open(pa_js))
    exact = bool(verdict["exact_equivalent_found"])
    claim = str(verdict.get("distinct_testable_claim") or "").strip()
    prior_ok = (not exact) or bool(claim)

    jobio.stage("datasets")
    cache = cfg.get("data_cache")
    mans = []
    for spec in DATASETS:
        m = {"name": spec["name"], "role_preregistered": spec["role"], "url": spec["url"]}
        try:
            raw, how = fetch(spec["url"], cache, int(cfg.get("fetch_tries", 3)))
            m.update({"raw_sha256": sha256_bytes(raw), "raw_bytes": len(raw), "obtained_by": how,
                      "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
            m.update(prepare(spec, raw))
        except Exception as e:
            m.update({"valid": False, "invalid_reasons": [f"{type(e).__name__}: {e}"]})
        mans.append(m)
        print(f"[J0] {spec['name']}: valid={m['valid']} {m.get('invalid_reasons')}", flush=True)
    dev, held = assign_roles(mans)
    data_ok = len(dev) >= 2 and len(held) >= 1
    scope = "synthetic_and_real" if data_ok else "synthetic_only"
    jobio.dump(os.path.join(out, "datasets.json"), {"datasets": mans, "dev": dev, "heldout": held, "scope": scope,
                                                    "min_context_support": MIN_SUPPORT,
                                                    "role_rule": "backup replaces first invalid role (dev before heldout)"})

    jobio.stage("preregistration")
    reg_path = os.path.join(HERE, "spec_ref", "EXPERIMENT_REGISTRY.json")
    prereg = {"direction": "CISIR", "version": "V2.0", "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "registry_sha256": hashlib.sha256(open(reg_path, "rb").read()).hexdigest(),
              "gates": {j["id"]: j["gate"] for j in json.load(open(reg_path))["jobs"]},
              "constants": pr.as_dict(), "scope": scope, "dev_datasets": dev, "heldout_datasets": held,
              "dataset_manifest_sha256": jobio.sha256_of(mans),
              "prior_art_sha256": hashlib.sha256(open(pa_md, "rb").read()).hexdigest(),
              "primary_contrasts": {
                  "J3": "excess MSE, CISIR vs best fixed basis (mixed), paired over 12 seeds, bootstrap 95% CI",
                  "J5": "normalized RMSE vs strongest non-oracle baseline per dev dataset, outer locked folds",
                  "J6": "normalized RMSE on the locked held-out test, single frozen config; synthetic seeds 100..111"},
              "metrics": {"synthetic": ["excess_mse", "pair_f1"], "real": ["normalized_rmse", "mae"],
                          "uncertainty": "paired seed bootstrap 95% CI; per-dataset differences, folds not datasets"},
              "tuning": "fixed defaults; at most 2 widely separated values only if gate allows (spec 08); no test tuning",
              "budget_cpu_hours": pr.CPU_BUDGET_HOURS}
    jobio.dump(os.path.join(out, "preregistration.json"), prereg)
    status = "PASS" if prior_ok else "FAIL"
    return {"status": status,
            "criteria": {"no_exact_equivalent_without_distinct_claim": True, "dev_datasets_min": 2, "heldout_min": 1,
                         "if_datasets_absent": "PASS with scope synthetic_only (registry rule)"},
            "evidence": {"exact_equivalent_found": exact, "distinct_testable_claim": claim,
                         "sources_read": len(verdict.get("sources_read", [])), "dev_valid": dev, "heldout_valid": held,
                         "scope": scope, "invalid": {m["name"]: m["invalid_reasons"] for m in mans if not m["valid"]}},
            "decision": (f"J0 {status}: prior-art gate {'ok' if prior_ok else 'FAILED (exact equivalent, no distinct claim)'}; "
                         f"scope={scope}" + ("" if data_ok else " (fewer than 2 valid dev + 1 held-out datasets: "
                                                                "real-data jobs J5/J6 out of scope)"))}
