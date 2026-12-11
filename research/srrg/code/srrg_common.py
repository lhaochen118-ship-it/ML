"""shared helpers for SRRG job entries: jobio import, csv writing, dependency lookup."""
import os
import sys
import csv
import json

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(HERE, "..", "..", "shared")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jobio  # noqa: E402


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        open(path, "w").close()
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


def dep_dir(cfg, dep_id):
    """directory holding a dependency's out/ files (launcher: cfg['deps_out'][id]; local fallback: results/<id>/out)"""
    d = (cfg.get("deps_out") or {}).get(dep_id)
    if d and os.path.isdir(d):
        return d
    local = os.path.join(HERE, "..", "results", dep_id, "out")
    return local if os.path.isdir(local) else None


def read_json(path):
    with open(path) as f:
        return json.load(f)


def median(x):
    import numpy as np
    return float(np.median(np.asarray(x, float)))
