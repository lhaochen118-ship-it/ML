"""OpenML REST access (urllib, retries), ARFF parsing, split recipes and hashing for A5 (and B2/C1 reuse).
No `openml` package needed. Never selects anything from model scores."""
import io
import re
import json
import time
import hashlib
import urllib.request
import urllib.error
import numpy as np

API = "https://www.openml.org/api/v1/json"
UA = {"User-Agent": "srrg-benchmark-manifest/1.0 (python-urllib)"}
SUITE_TABARENA = 457          # OpenML suite alias "tabarena-v0.1" (TabArena-v0.1 Suite)
SUITE_CTR23 = 353             # OpenML-CTR23 regression suite
SEEDED_SPLIT_SEED = 0
LOG = []


class FetchError(RuntimeError):
    pass


def fetch(url, retries=6, timeout=120, backoff=2.0):
    """GET with retries (429/5xx/network errors, exponential backoff). Returns bytes."""
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                b = r.read()
            LOG.append({"url": url, "ok": True, "attempt": i + 1, "bytes": len(b)})
            return b
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (400, 401, 403, 404, 412):
                break
        except Exception as e:                      # URLError, timeout, reset
            last = f"{type(e).__name__}: {e}"
        if i + 1 < retries:
            time.sleep(min(60.0, backoff * 2 ** i))
    LOG.append({"url": url, "ok": False, "error": last})
    raise FetchError(f"{url}: {last}")


def fetch_json(path_or_url, **kw):
    url = path_or_url if path_or_url.startswith("http") else API + path_or_url
    return json.loads(fetch(url, **kw).decode("utf-8"))


# ----------------------------------------------------------------------------------------------- ARFF
class SparseARFF(ValueError):
    pass


def _split_values(s):
    out, cur, q, i, quoted = [], [], None, 0, False
    while i < len(s):
        ch = s[i]
        if q:
            if ch == "\\" and i + 1 < len(s):
                cur.append(s[i + 1])
                i += 2
                continue
            if ch == q:
                q = None
            else:
                cur.append(ch)
        elif ch in ("'", '"'):
            q, quoted = ch, True
        elif ch == ",":
            out.append(("".join(cur) if quoted else "".join(cur).strip(), quoted))
            cur, quoted = [], False
        else:
            cur.append(ch)
        i += 1
    out.append(("".join(cur) if quoted else "".join(cur).strip(), quoted))
    return out


def _parse_attr(rest):
    rest = rest.strip()
    if rest[0] in ("'", '"'):
        q = rest[0]
        j = 1
        while j < len(rest) and not (rest[j] == q and rest[j - 1] != "\\"):
            j += 1
        name, typ = rest[1:j], rest[j + 1:].strip()
    else:
        parts = rest.split(None, 1)
        name, typ = parts[0], parts[1].strip() if len(parts) > 1 else ""
    if typ.startswith("{"):
        vals = [v for v, _ in _split_values(typ.strip()[1:-1])]
        return name, "nominal", vals
    return name, typ.split()[0].lower() if typ else "", None


def parse_arff(text):
    """dense ARFF -> (attributes [(name,type,values)], rows [list of str|None]); '?' -> None"""
    attrs, rows, in_data = [], [], False
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        if not in_data:
            low = s.lower()
            if low.startswith("@attribute"):
                attrs.append(_parse_attr(s[len("@attribute"):]))
            elif low.startswith("@data"):
                in_data = True
            continue
        if s.startswith("{"):
            raise SparseARFF("sparse ARFF not supported")
        vals = _split_values(s)
        rows.append([None if (v == "?" and not qd) else v for v, qd in vals])
    return attrs, rows


def to_float(col):
    return np.array([np.nan if v is None or v == "" else float(v) for v in col], float)


# ----------------------------------------------------------------------------------------------- datasets / tasks
def task_info(tid):
    t = fetch_json(f"/task/{tid}")["task"]
    src = est = None
    for inp in t["input"]:
        if inp["name"] == "source_data":
            src = inp["data_set"]
        if inp["name"] == "estimation_procedure":
            est = inp["estimation_procedure"]
    params = {p["name"]: p.get("value") for p in est.get("parameter", [])}
    return {"task_id": int(tid), "task_type_id": int(t["task_type_id"]), "task_type": t["task_type"],
            "did": int(src["data_set_id"]), "target": src["target_feature"],
            "estimation_procedure_id": int(est["id"]), "estimation_type": est.get("type"),
            "splits_url": est.get("data_splits_url"), "n_repeats": params.get("number_repeats"),
            "n_folds": params.get("number_folds")}


def dataset_info(did):
    d = fetch_json(f"/data/{did}")["data_set_description"]
    f = fetch_json(f"/data/features/{did}")["data_features"]["feature"]
    return {"did": int(did), "name": d["name"], "version": d.get("version"), "md5": d.get("md5_checksum"),
            "file_id": d.get("file_id"), "arff_url": d.get("url"), "licence": d.get("licence"),
            "status": d.get("status"), "upload_date": d.get("upload_date"), "version_label": d.get("version_label"),
            "default_target": d.get("default_target_attribute"),
            "row_id_attribute": d.get("row_id_attribute"), "ignore_attribute": d.get("ignore_attribute"),
            "features": [{"name": x["name"], "type": x["data_type"], "is_target": x.get("is_target") == "true",
                          "is_ignore": x.get("is_ignore") == "true",
                          "is_row_identifier": x.get("is_row_identifier") == "true"} for x in f]}


def load_dataset(dinfo, target):
    """download ARFF, verify md5, return dict with numeric feature matrix (train-agnostic stats only)"""
    url = "https://www.openml.org/data/v1/download/{}".format(dinfo["file_id"])
    raw = fetch(url, timeout=300)
    md5 = hashlib.md5(raw).hexdigest()
    attrs, rows = parse_arff(raw.decode("utf-8", errors="replace"))
    names = [a[0] for a in attrs]
    excl = {f["name"] for f in dinfo["features"] if f["is_ignore"] or f["is_row_identifier"]}
    ftype = {f["name"]: f["type"] for f in dinfo["features"]}
    cols = list(zip(*rows)) if rows else [[] for _ in names]
    num_names, nom_names, X, nom_cols = [], [], [], []
    y = None
    for j, nm in enumerate(names):
        if nm == target:
            y = to_float(cols[j])
            continue
        if nm in excl:
            continue
        if ftype.get(nm) == "numeric":
            num_names.append(nm)
            X.append(to_float(cols[j]))
        else:
            nom_names.append(nm)
            nom_cols.append(list(cols[j]))
    X = np.stack(X, 1) if X else np.zeros((len(rows), 0))
    nonconst = [j for j in range(X.shape[1]) if np.unique(X[~np.isnan(X[:, j]), j]).size > 1]
    onehot = sum(max(len(set(v for v in c if v is not None)) - 1, 0) for c in nom_cols)
    return {"n": len(rows), "md5": md5, "md5_ok": md5 == dinfo.get("md5"), "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw), "arff_url": url, "numeric_features": num_names, "nominal_features": nom_names,
            "X_num": X, "nonconstant_numeric": [num_names[j] for j in nonconst], "d_eff": len(nonconst),
            "onehot_dim_nominal": int(onehot), "y": y, "nom_cols": nom_cols,
            "n_missing_numeric": int(np.isnan(X).sum()), "target_missing": int(np.isnan(y).sum()) if y is not None else None}


def official_splits(splits_url, n, repeat=0, n_folds=3):
    url = splits_url.replace("openml.org//", "www.openml.org/").replace("https://openml.org/", "https://www.openml.org/")
    raw = fetch(url, timeout=300)
    attrs, rows = parse_arff(raw.decode("utf-8"))
    names = [a[0].lower() for a in attrs]
    it, ir, irp, ifd = names.index("type"), names.index("rowid"), names.index("repeat"), names.index("fold")
    folds = []
    for f in range(n_folds):
        tr = sorted(int(float(r[ir])) for r in rows if int(float(r[irp])) == repeat and int(float(r[ifd])) == f
                    and r[it] == "TRAIN")
        te = sorted(int(float(r[ir])) for r in rows if int(float(r[irp])) == repeat and int(float(r[ifd])) == f
                    and r[it] == "TEST")
        folds.append({"fold": f, "train": tr, "test": te})
    return folds, {"url": url, "sha256_file": hashlib.sha256(raw).hexdigest(), "repeat": repeat}


def seeded_splits(n, n_folds=3, seed=SEEDED_SPLIT_SEED):
    perm = np.random.default_rng(seed).permutation(n)
    parts = np.array_split(perm, n_folds)
    return [{"fold": f, "train": sorted(int(i) for j, p in enumerate(parts) if j != f for i in p),
             "test": sorted(int(i) for i in parts[f])} for f in range(n_folds)]


def split_hash(folds):
    return hashlib.sha256(json.dumps([[f["fold"], f["train"], f["test"]] for f in folds]).encode()).hexdigest()


def verify_splits(folds, n):
    """no leakage: train/test disjoint per fold, every row in train or test, test folds partition all rows"""
    allrows = set(range(n))
    issues = []
    tests = []
    for f in folds:
        tr, te = set(f["train"]), set(f["test"])
        if tr & te:
            issues.append(f"fold {f['fold']}: {len(tr & te)} rows in both train and test")
        if tr | te != allrows:
            issues.append(f"fold {f['fold']}: train+test does not cover all rows")
        if len(tr) != len(f["train"]) or len(te) != len(f["test"]):
            issues.append(f"fold {f['fold']}: duplicate row ids")
        tests.append(te)
    if set().union(*tests) != allrows or sum(len(t) for t in tests) != n:
        issues.append("test folds do not partition the rows")
    return issues


def row_signatures(X_num, nom_cols=None, digits=6):
    """hash of each row's feature values (numeric rounded, order-free multiset) -> for duplicate/overlap checks"""
    out = []
    for i in range(X_num.shape[0]):
        vals = sorted("nan" if np.isnan(v) else format(v, f".{digits}g") for v in X_num[i])
        if nom_cols:
            vals += sorted(str(c[i]) for c in nom_cols)
        out.append(hashlib.sha1("|".join(vals).encode()).hexdigest()[:16])
    return out


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
