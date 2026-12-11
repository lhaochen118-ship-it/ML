"""CISIR unit + smoke tests (plain asserts). Run: python3 test_cisir.py  -> prints 'CISIR TESTS OK'."""
import os
import sys
import ast
import json
import glob
import shutil
import hashlib
import tempfile
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
TRACK = os.path.dirname(HERE)
SHARED = os.path.normpath(os.path.join(HERE, "..", "..", "shared"))
sys.path[:0] = [HERE, SHARED]
import jobio  # noqa: E402
import numpy as np  # noqa: E402
import cisir_checks  # noqa: E402
import cisir_core as cc  # noqa: E402
import cisir_prereg as pr  # noqa: E402
import job_j0  # noqa: E402
import job_j2  # noqa: E402
import job_j3  # noqa: E402

ENTRY = os.path.join(HERE, "run_cisir.py")
SCR = os.environ.get("CISIR_DATA_CACHE", "")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def test_parse_all():
    for f in glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "pilot_ref", "*.py")):
        ast.parse(open(f).read(), f)


def test_reference_copies_identical():
    spec = os.path.join(TRACK, "spec")
    pairs = [("pilot_ref/pilot.py", "pilot.py"), ("pilot_ref/pilot_results.json", "pilot_results.json"),
             ("spec_ref/EXPERIMENT_REGISTRY.json", "EXPERIMENT_REGISTRY.json"),
             ("spec_ref/EXPERIMENT_DEPENDENCY_GRAPH.json", "EXPERIMENT_DEPENDENCY_GRAPH.json")]
    for mine, orig in pairs:
        assert sha(os.path.join(HERE, mine)) == sha(os.path.join(spec, orig)), mine
    import job_j1
    assert sha(os.path.join(HERE, "pilot_ref", "pilot.py")) == job_j1.PILOT_SHA
    assert sha(os.path.join(HERE, "pilot_ref", "pilot_results.json")) == job_j1.RESULTS_SHA


def test_math_checks():
    res = cisir_checks.run_all()
    bad = [r for r in res if not r["ok"]]
    assert not bad, bad[0]["error"]
    xml = cisir_checks.junit_xml(res + [{"name": "x<&", "ok": False, "seconds": 0.0, "error": "boom <x>\nline2"}])
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml)
    assert root.get("failures") == "1" and len(root.findall("testcase")) == len(res) + 1


def test_prereg_consistent_with_registry():
    reg = json.load(open(os.path.join(HERE, "spec_ref", "EXPERIMENT_REGISTRY.json")))
    jobs = {j["id"]: j for j in reg["jobs"]}
    assert "40 null datasets" in jobs["J2"]["setup"] and len(pr.J2["null_seeds"]) == 40
    assert "99 within-context permutations" in jobs["J2"]["setup"] and pr.CALIBRATION["n_perm"] == 99
    assert "12 mixed datasets" in jobs["J2"]["setup"] and len(pr.J2["mixed_seeds"]) == 12
    assert "12 seeds each" in jobs["J3"]["setup"] and len(pr.J3["seeds"]) == 12
    assert sorted(n for r, n in pr.J3["cells"] if r == "mixed") == [512, 2048]
    assert ["shared", 2048] in pr.J3["cells"] and ["localized", 2048] in pr.J3["cells"]
    used = set(pr.J2["null_seeds"]) | set(pr.J2["imbalance_seeds"]) | set(pr.J2["mixed_seeds"]) | set(pr.J3["seeds"])
    assert not used & set(pr.RESERVED_SEEDS["J6_synthetic"]) and not used & set(pr.RESERVED_SEEDS["pilot"])
    assert abs(sum(pr.J2["imbalance_pi"]) - 1) < 1e-12 and min(pr.J2["imbalance_pi"]) == 0.03
    assert min(pr.J2["imbalance_pi"]) * pr.J2["n"] >= 30, "imbalance stress must be 'supported' (>=30 per cell)"


def test_calibration_logic():
    # J2 gate
    assert job_j2.j2_checks(4, 40, 1.0, 0.95) == (True, True, True)
    assert job_j2.j2_checks(5, 40, 1.0, 0.95)[0] is False
    assert job_j2.j2_checks(0, 39, 1.0, 1.0)[0] is False             # production needs all 40
    assert job_j2.j2_checks(0, 40, 1.0, 0.79)[1] is False
    assert job_j2.j2_checks(0, 40, 1.0, 0.89)[2] is False            # loss .11 > .10
    assert job_j2.j2_checks(0, 40, 0.95, 0.85)[2] is True             # loss exactly .10
    lo, hi = job_j2.clopper_pearson(0, 40)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** (1 / 40))) < 1e-9
    # global null: calibrated selection keeps FWER (tiny Monte-Carlo sanity, permutations exact)
    import cisir_synth as cs
    anyf = 0
    for s in range(6):
        d = cs.make_dataset(900 + s, "null", 512, n_test=8, p=16)
        sel = cc.calibrated_select(d["X"], d["c"], d["y"], 8, ["walsh", "local"], np.full(8, 1 / 8), 8, 32,
                                   np.random.default_rng(s), n_perm=19)
        anyf += bool(sel)
    assert anyf <= 2


def test_j3_gate_logic():
    def rows(effects):
        out = []
        for (regime, n), means in effects.items():
            for s in range(12):
                for m in job_j3.METHODS:
                    e = means.get(m, 1.0) * (1 + 0.01 * ((s * 7 + len(m)) % 5))
                    out.append({"regime": regime, "n": n, "seed": s, "method": m, "excess_mse": e,
                                "terms": 3 if m == "cisir" else 10, "false_pairs": 0})
        return out
    cells = [("mixed", 512), ("mixed", 2048), ("shared", 2048), ("localized", 2048)]
    good = {("mixed", 512): {"cisir": 0.5, "fixed_walsh": 0.8, "union_enet_refit": 0.7},
            ("mixed", 2048): {"cisir": 0.5, "fixed_walsh": 0.52, "union_enet_refit": 0.7},
            ("shared", 2048): {"cisir": 0.5, "fixed_pooled": 0.48},
            ("localized", 2048): {"cisir": 0.5, "fixed_local": 0.5}}
    g = job_j3.evaluate_gate(rows(good), cells)
    assert g["pass"] and g["primary_ok_at_n"] == [512], g
    bad = dict(good)
    bad[("shared", 2048)] = {"cisir": 0.6, "fixed_pooled": 0.5}          # 20% degradation
    assert not job_j3.evaluate_gate(rows(bad), cells)["pass"]
    nounion = dict(good)
    nounion[("mixed", 512)] = {"cisir": 0.5, "fixed_walsh": 0.8, "union_enet_refit": 0.5}
    nounion[("mixed", 2048)] = {"cisir": 0.5, "fixed_walsh": 0.52, "union_enet_refit": 0.4}
    g = job_j3.evaluate_gate(rows(nounion), cells)
    # union equal at n=512 but CISIR uses 3 vs 10 terms with CI > 0 -> verified complexity advantage
    assert g["cells"]["mixed_n512"]["complexity_advantage"] and g["pass"]
    lo, hi = job_j3.paired_boot_ci(np.ones(12))
    assert lo == hi == 1.0


def test_j0_roles():
    def m(name, role, valid):
        return {"name": name, "role_preregistered": role, "valid": valid}
    ms = [m("a", "dev", True), m("b", "dev", False), m("c", "heldout", True), m("d", "backup", True)]
    dev, held = job_j0.assign_roles(ms)
    assert sorted(dev) == ["a", "d"] and held == ["c"]
    ms = [m("a", "dev", True), m("b", "dev", True), m("c", "heldout", False), m("d", "backup", False)]
    dev, held = job_j0.assign_roles(ms)
    assert sorted(dev) == ["a", "b"] and held == []


def run_entry(cfg, timeout=110):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([HERE, SHARED]), JOBIO_WORKERS="2")
    p = subprocess.run([sys.executable, ENTRY, json.dumps(cfg)], capture_output=True, text=True, timeout=timeout,
                       env=env)
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-3000:]
    for f in ("gate.json", "meta.json"):
        assert os.path.exists(os.path.join(cfg["out"], f)), f
    return json.load(open(os.path.join(cfg["out"], "gate.json")))


def test_smoke_entries():
    tmp = tempfile.mkdtemp(prefix="cisir_smoke_")
    try:
        o = {j: os.path.join(tmp, j, "out") for j in ("J0", "J1", "J2", "J3", "J3b")}
        cfg0 = {"job": "J0", "smoke": True, "out": o["J0"], "fetch_tries": 1}
        if SCR and os.path.isdir(SCR):
            cfg0["data_cache"] = SCR
        g0 = run_entry(cfg0)
        assert g0["status"] == "PASS", g0
        for f in ("prior_art.md", "datasets.json", "preregistration.json"):
            assert os.path.exists(os.path.join(o["J0"], f))
        g1 = run_entry({"job": "J1", "smoke": True, "out": o["J1"]})
        assert g1["status"] == "PASS", g1
        assert os.path.exists(os.path.join(o["J1"], "unit_tests.xml"))
        assert os.path.exists(os.path.join(o["J1"], "pilot_reproduced.json"))
        g2 = run_entry({"job": "J2", "smoke": True, "out": o["J2"]})
        assert g2["status"] in ("PASS", "FAIL") and g2["repair_executed"] is False
        for f in ("calibration.json", "power.json"):
            assert os.path.exists(os.path.join(o["J2"], f))
        # J3 with simulated deps_out (same layout as results/<id>/out); J2 calibration patched to the locked
        # production config so the dependency check path is exercised
        dj2 = os.path.join(tmp, "deps_J2")
        shutil.copytree(o["J2"], dj2)
        cj = json.load(open(os.path.join(dj2, "calibration.json")))
        cj["config"].update({"n_perm": 99, "alpha": 0.05, "smoke": False})
        jobio.dump(os.path.join(dj2, "calibration.json"), cj)
        deps = {"cisir-J0": o["J0"], "cisir-J1": o["J1"], "cisir-J2": dj2}
        g3 = run_entry({"job": "J3", "smoke": True, "out": o["J3"], "deps_out": deps})
        assert g3["status"] in ("PASS", "FAIL")
        for f in ("mechanism.csv", "model_card.md"):
            assert os.path.exists(os.path.join(o["J3"], f))
        summ = json.load(open(os.path.join(o["J3"], "j3_summary.json")))
        assert "smoke_without_deps" not in summ["deps"], summ["deps"]
        import csv
        rws = list(csv.DictReader(open(os.path.join(o["J3"], "mechanism.csv"))))
        assert {r["method"] for r in rws} == set(job_j3.METHODS)
        assert all(int(r["terms"]) <= 32 for r in rws if r["method"] in job_j3.COMPARATORS + ["cisir"])
        # production J3 without deps must refuse (BLOCKED) before computing anything
        g3b = run_entry({"job": "J3", "out": o["J3b"]})
        assert g3b["status"] == "BLOCKED", g3b
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_plan():
    plan = json.load(open(os.path.join(TRACK, "plan_w1.json")))
    ids = {j["id"] for j in plan}
    assert ids == {"cisir-J0", "cisir-J1", "cisir-J2", "cisir-J3"}
    want_deps = {"cisir-J0": [], "cisir-J1": [], "cisir-J2": ["cisir-J1"], "cisir-J3": ["cisir-J0", "cisir-J1", "cisir-J2"]}
    root = os.path.dirname(os.path.dirname(TRACK))
    for j in plan:
        assert sorted(j["deps"]) == sorted(want_deps[j["id"]])
        assert j["track"] == "cisir" and j["wave"] == 1 and j["kind"] == "cpu" and j["cfg"]["job"] == j["job"]
        assert os.path.exists(os.path.join(root, j["entry"])) and isinstance(j["est_min"], int)
        assert j["results_dir"] == "research/cisir/results" and "smoke" not in j["cfg"]
        for d in j["code_dirs"]:
            assert os.path.isdir(os.path.join(root, d))
    blob = json.dumps(plan).lower()
    assert "token" not in blob and "username" not in blob


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name, flush=True)
    print("CISIR TESTS OK")
