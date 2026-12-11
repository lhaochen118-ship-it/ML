"""SRRG unit + smoke tests: python3 test_srrg.py  (prints 'SRRG TESTS OK')."""
import os
import sys
import ast
import json
import glob
import tempfile
import subprocess
import importlib.util
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import srrg_core as C       # noqa: E402
import srrg_data as D       # noqa: E402
import srrg_checks as K     # noqa: E402
import srrg_bench as Bn     # noqa: E402


def t_ast():
    for f in glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "ref", "*.py")):
        ast.parse(open(f).read(), f)


def t_ref_files_identical():
    spec = os.path.join(HERE, "..", "spec")
    for fn in ("pilot.py", "pilot_results.json"):
        assert open(os.path.join(spec, fn), "rb").read() == open(os.path.join(HERE, "ref", fn), "rb").read(), fn


def t_identities():
    r = K.identity_checks()
    assert max(r.values()) < 1e-9, r


def t_pilot_replica():
    spec = importlib.util.spec_from_file_location("p", os.path.join(HERE, "ref", "pilot.py"))
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    import job_a1
    for nm, nz, sc in D.PILOT_REGIMES:
        for s in (0, 7):
            r = job_a1._item((nm, nz, sc, s))
            assert r["maxdiff"] < 1e-9, (nm, s, r["maxdiff"])
            o = P.probe(s, nz, sc)
            assert all(abs(o[k][m] - r["orig"][k][m]) == 0 for k in o for m in o[k])


def t_mc():
    m = K.mc_checks(n_rep=20000)
    for rg in m:
        for k in ("shared_raw", "shared_cross", "shared_oracle_debias"):
            assert m[rg][k]["within_3se"], (rg, k, m[rg][k])
        assert m[rg]["H04_oracle_minus_cross_mse"]["oracle_not_worse"]


def t_guard_metric_krr():
    rng = np.random.default_rng(0)
    d = 5
    base = np.diag([3.0, 0, 0, 0, 0])
    CP = np.stack([base] + [np.diag(rng.uniform(0, 1, d)) for _ in range(19)])
    g = C.perm_guard(CP)
    assert g["active"] and abs(g["p"] - 0.05) < 1e-12
    CP[3] = np.diag([5.0, 0, 0, 0, 0])
    g = C.perm_guard(CP)
    assert not g["active"] and abs(g["p"] - 0.10) < 1e-12
    A = rng.normal(size=(d, d))
    Cm = A + A.T
    M = C.metric_from_C(Cm, .75)
    assert np.allclose(M, M.T) and np.linalg.eigvalsh(M).min() > 0
    assert abs(np.trace(C.metric_from_C(Cm, 1.0)) - d) < 1e-9
    assert np.allclose(C.metric_from_C(Cm, 0.0), np.eye(d))
    X = rng.normal(size=(80, d))
    y = np.sin(X[:, 0]) + .1 * rng.normal(size=80)
    Xt = rng.normal(size=(30, d))
    p1 = C.KRR(None, 1e-3).fit(X, y).predict(Xt)
    p2 = C.KRR(C.metric_from_C(Cm, 0.0), 1e-3).fit(X, y).predict(Xt)
    p3 = C.KRR(4.0 * np.eye(d), 1e-3).fit(X, y).predict(Xt)            # median bandwidth -> scale invariant
    assert np.all(np.isfinite(p1)) and np.allclose(p1, p2) and np.allclose(p1, p3)


def t_local_pipeline():
    dat = D.a3_data(300)
    X = dat["X"]
    mu, sd, _ = C.standardize_fit(X)
    Xs = (X - mu) / sd
    f1 = C.fit_local_geometry(Xs, dat["smooth"]["y"], 5, n_perm=19)
    f2 = C.fit_local_geometry(Xs, dat["null"]["y"], 5, n_perm=19)
    assert np.array_equal(f1["anchors"], f2["anchors"])                    # anchors label-free
    assert all(np.array_equal(a, b) for a, b in zip(f1["folds"], f2["folds"]))
    a, b = f1["folds"]
    assert len(np.intersect1d(a, b)) == 0 and len(a) + len(b) == len(Xs)
    # neighbours of fold r come from fold r only
    for r, rows in enumerate(f1["folds"]):
        assert np.isin(f1["idx"][:, r], rows).all()
    f3 = C.fit_local_geometry(Xs, dat["smooth"]["y"], 5, n_perm=19)
    assert f1["per_tau"][.03]["shared_cross"]["guard"] == f3["per_tau"][.03]["shared_cross"]["guard"]
    for m in C.METHODS:
        if m in f1["per_tau"][.03]:
            Cm = f1["per_tau"][.03][m]["C"]
            assert np.allclose(Cm, Cm.T) and np.all(np.isfinite(Cm))
    # rank deficiency -> rejected anchors -> coverage fallback (guard inactive)
    Xd = np.c_[Xs[:, :5], Xs[:, :5]]
    fd = C.fit_local_geometry(Xd, dat["smooth"]["y"], 5, n_perm=3)
    assert fd["diag"]["coverage_fallback"] and not fd["per_tau"][.03]["shared_cross"]["guard"]["active"]
    # group-aware folds keep groups intact; group-balanced splits each group
    rng = np.random.default_rng(1)
    grp = np.repeat(np.arange(10), 6)
    fa = C.make_folds(60, 2, rng, "group_aware", grp)
    assert not set(grp[fa[0]]) & set(grp[fa[1]])
    fb = C.make_folds(60, 2, rng, "group_balanced", grp)
    assert all(np.sum(grp[fb[0]] == g) == 3 for g in range(10))
    # NaN-free generators, S data shapes
    for g in ("S1", "S2", "S3", "S4"):
        dd = D.a4_data(g, 100, n_train=64, n_val=32, n_test=32)
        assert dd["train"]["X"].shape == (64, 16) and np.all(np.isfinite(dd["test"]["y"]))
        assert np.allclose(dd["U"].T @ dd["U"], np.eye(2))


def _rows_a2(spec):
    rows = []
    for rg, meds in spec.items():
        for m, (v, p) in meds.items():
            for s in range(3):
                rows.append({"regime": rg, "method": m, "seed": s, "rel_matrix_error_Htarget": v,
                             "true_projector_error": p, "rel_matrix_error_true": v})
    return rows


def t_a2_gate():
    import job_a2
    def mk(al, un, rawa, rawu, hc3, pa=.1, pu=.1):
        return {"aligned_cross": (al, pa), "unaligned_cross": (un, pu), "raw_aligned": (rawa, .1),
                "raw_ridge_unaligned": (rawu, .1), "pooled_hc3": (hc3, .1), "oracle": (.1, .1)}
    keep = {rg: mk(.5, .6, 1.0, 1.0, .55) for rg in job_a2.REGIMES}
    d = job_a2.decide(_rows_a2(keep))
    assert d["keep_H"] and d["cross_pass"] and d["selected_candidate"] == "srrg_aligned_cross"
    noH = {rg: mk(.58, .6, 1.0, 1.0, .65) for rg in job_a2.REGIMES}      # only 3.3% reduction vs unaligned
    d = job_a2.decide(_rows_a2(noH))
    assert not d["keep_H"] and d["selected_candidate"] == "cross_only_unaligned"
    projbad = {rg: mk(.5, .6, 1.0, 1.0, .55, pa=.2, pu=.1) for rg in job_a2.REGIMES}
    assert not job_a2.decide(_rows_a2(projbad))["keep_H"]
    hc3wins = {rg: mk(.5, .6, 1.0, 1.0, .3) for rg in job_a2.REGIMES}
    d = job_a2.decide(_rows_a2(hc3wins))
    assert not d["cross_pass"] and d["selected_candidate"] == "none_pooled_baseline_only"
    weak = {rg: mk(.5, .6, .55, .55, .6) for rg in job_a2.REGIMES}       # 9% vs matched raw < 15%
    assert not job_a2.decide(_rows_a2(weak))["cross_pass"]


def t_a3_gate():
    import job_a3
    rows = [{"regime": "null", "method": m, "active": i < 10} for m in ("shared_cross", "cross_unaligned")
            for i in range(100)]
    assert all(v["pass"] for v in job_a3.null_gate(rows, 100).values())
    rows = [{"regime": "null", "method": m, "active": i < 11} for m in ("shared_cross", "cross_unaligned")
            for i in range(100)]
    assert not any(v["pass"] for v in job_a3.null_gate(rows, 100).values())


def t_a4_gate_and_dep():
    import job_a4
    rows = []
    for g in ("S1", "S2", "S3", "S4"):
        for s in range(10):
            base = 1.0
            c = .90 if g in ("S2", "S3") else 1.01
            rows.append({"gen": g, "seed": s, "method": "candidate", "test_rmse": c})
            for b in job_a4.GEOM_BASE:
                rows.append({"gen": g, "seed": s, "method": b, "test_rmse": base})
    assert job_a4.gate(rows)["passed"]
    for r in rows:
        if r["method"] == "pooled_hc3_krr" and r["gen"] in ("S2", "S3"):
            r["test_rmse"] = .93                                             # strongest: gain only 3.2%
    gt = job_a4.gate(rows)
    assert not gt["passed"] and gt["strongest_matched_baseline"] == "pooled_hc3_krr"
    with tempfile.TemporaryDirectory() as td:
        json.dump({"status": "PASS", "evidence": {"selected_candidate": "cross_only_unaligned", "keep_H": False}},
                  open(os.path.join(td, "gate.json"), "w"))
        a2, err = job_a4.read_a2({"deps_out": {"srrg-A2": td}})
        assert a2["selected_candidate"] == "cross_only_unaligned" and not a2["keep_H"]
        json.dump({"status": "FAIL", "evidence": {"selected_candidate": "none_pooled_baseline_only"}},
                  open(os.path.join(td, "gate.json"), "w"))
        assert job_a4.read_a2({"deps_out": {"srrg-A2": td}})[0] is None


def t_bench():
    txt = """% c
@relation x
@attribute 'a b' numeric
@attribute c {'x y',z}
@attribute t REAL
@data
1.5,'x y',3
?,z,4
2,"z",5
"""
    attrs, rows = Bn.parse_arff(txt)
    assert [a[0] for a in attrs] == ["a b", "c", "t"] and attrs[1][2] == ["x y", "z"]
    assert rows[0] == ["1.5", "x y", "3"] and rows[1][0] is None and rows[2][1] == "z"
    f = Bn.seeded_splits(10)
    assert not Bn.verify_splits(f, 10) and Bn.split_hash(f) == Bn.split_hash(Bn.seeded_splits(10))
    bad = [dict(x) for x in f]
    bad[0] = {"fold": 0, "train": f[0]["train"] + f[0]["test"][:1], "test": f[0]["test"]}
    assert Bn.verify_splits(bad, 10)


def t_smoke_entries():
    env = dict(os.environ, JOBIO_WORKERS="2", PYTHONPATH=os.pathsep.join([HERE, os.path.join(HERE, "..", "..", "shared")]))
    with tempfile.TemporaryDirectory() as td:
        a2fake = os.path.join(td, "deps", "srrg-A2")
        os.makedirs(a2fake)
        json.dump({"status": "PASS", "evidence": {"selected_candidate": "srrg_aligned_cross", "keep_H": True}},
                  open(os.path.join(a2fake, "gate.json"), "w"))
        cfgs = {"A1": {}, "A2": {}, "A3": {}, "A4": {"n_seeds": 1, "deps_out": {"srrg-A2": a2fake}}, "A5": {}}
        for job, extra in cfgs.items():
            out = os.path.join(td, job)
            cfg = dict({"job": job, "smoke": True, "out": out}, **extra)
            r = subprocess.run([sys.executable, os.path.join(HERE, f"job_{job.lower()}.py"), json.dumps(cfg)],
                               env=env, capture_output=True, text=True, timeout=300)
            assert r.returncode == 0, (job, r.stdout[-2000:], r.stderr[-2000:])
            for fn in ("gate.json", "meta.json"):
                assert os.path.exists(os.path.join(out, fn)), (job, fn)
            g = json.load(open(os.path.join(out, "gate.json")))
            print(f"  smoke {job}: {g['status']} - {g['decision'][:90]}")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("t_") and callable(fn):
            fn()
            print("ok", name)
    print("SRRG TESTS OK")
