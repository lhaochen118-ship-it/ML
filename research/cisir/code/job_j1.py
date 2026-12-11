"""J1 | Correctness and replicate pilot.
Registry gate: all correctness tests pass; pilot means within 1e-6 of recorded except runtime; inspect
numerical deviations. Outputs: unit_tests.xml, pilot_reproduced.json."""
import os
import sys
import json
import shutil
import hashlib
import subprocess
import jobio
import cisir_checks

HERE = os.path.dirname(os.path.abspath(__file__))
PILOT_SHA = "68e6590c28c8da7e5581e63f4ab0598ea9e763b9c460d12e5a3056e8243f98b8"
RESULTS_SHA = "c6ecdb8ea1c5280e8f02919fe5b1f3fef0bda27669fa54e40ee733ee3c18168c"
METRICS = ["excess_mse", "test_mse", "recall", "false_pairs", "terms"]
TOL = 1e-6


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def compare(rec, rep):
    """per-summary-cell and per-row absolute deviations (runtime 'seconds' excluded)"""
    def key(a, row):
        return (a["mode"], a["method"]) + ((a["seed"],) if row else ())
    out = {}
    for part, row in (("summary", False), ("rows", True)):
        A = {key(a, row): a for a in rec[part]}
        B = {key(b, row): b for b in rep[part]}
        missing = sorted(set(A) ^ set(B))
        dev, worst = {}, {}
        for m in METRICS:
            mx, arg = -1.0, None
            for k in A:
                if k not in B:
                    continue
                x, y = A[k][m], B[k][m]
                if x is None or y is None:
                    d = 0.0 if x is None and y is None else float("inf")
                else:
                    d = abs(float(x) - float(y))
                if d > mx:
                    mx, arg = d, k
            dev[m], worst[m] = max(mx, 0.0), (list(arg) if arg else None)
        out[part] = {"max_abs_dev": dev, "argmax": worst, "missing_keys": [list(k) for k in missing]}
    return out


def main(cfg, out):
    jobio.stage("unit_tests")
    results = cisir_checks.run_all()
    with open(os.path.join(out, "unit_tests.xml"), "w") as f:
        f.write(cisir_checks.junit_xml(results))
    tests_ok = all(r["ok"] for r in results)

    jobio.stage("pilot_rerun")
    src = os.path.join(HERE, "pilot_ref", "pilot.py")
    ref = os.path.join(HERE, "pilot_ref", "pilot_results.json")
    integrity = {"pilot_py_sha256": sha(src), "recorded_results_sha256": sha(ref),
                 "pilot_py_expected": PILOT_SHA, "recorded_expected": RESULTS_SHA}
    integrity_ok = integrity["pilot_py_sha256"] == PILOT_SHA and integrity["recorded_results_sha256"] == RESULTS_SHA
    run_dir = os.path.join(out, "pilot_rerun")
    os.makedirs(run_dir, exist_ok=True)
    shutil.copy(src, os.path.join(run_dir, "pilot.py"))          # the pilot writes next to itself: copy, never the original
    proc = subprocess.run([sys.executable, "pilot.py"], cwd=run_dir, capture_output=True, text=True, timeout=1800)
    with open(os.path.join(run_dir, "stdout.txt"), "w") as f:
        f.write(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        return {"status": "FAIL", "criteria": {"pilot_runs": True}, "evidence": {"returncode": proc.returncode,
                "stderr_tail": proc.stderr[-2000:]}, "decision": "pilot did not run; STOP J2/J3"}
    rep = json.load(open(os.path.join(run_dir, "pilot_results.json")))
    rec = json.load(open(ref))
    dev = compare(rec, rep)
    summ_max = max(dev["summary"]["max_abs_dev"].values())
    row_max = max(dev["rows"]["max_abs_dev"].values())
    config_same = rec["config"] == rep["config"]
    means_ok = summ_max <= TOL and config_same and not dev["summary"]["missing_keys"]
    runtime = {"recorded_mean_seconds": sum(a["seconds"] for a in rec["rows"]) / len(rec["rows"]),
               "rerun_mean_seconds": sum(a["seconds"] for a in rep["rows"]) / len(rep["rows"])}
    reproduced = {"tolerance": TOL, "config_identical": config_same, "deviations": dev, "integrity": integrity,
                  "runtime_excluded_from_gate": runtime, "summary_rerun": rep["summary"],
                  "means_within_tolerance": means_ok,
                  "inspection": ("bit-identical rerun" if summ_max == 0 and row_max == 0 else
                                 f"max summary dev {summ_max:.3e}, max per-row dev {row_max:.3e}")}
    jobio.dump(os.path.join(out, "pilot_reproduced.json"), reproduced)
    status = "PASS" if (tests_ok and means_ok and integrity_ok) else "FAIL"
    return {"status": status,
            "criteria": {"all_correctness_tests_pass": True, "pilot_mean_abs_dev_max": TOL,
                         "runtime_excluded": True, "pilot_integrity_sha256": True},
            "evidence": {"tests": {r["name"]: r["ok"] for r in results}, "n_tests": len(results),
                         "n_failed": sum(not r["ok"] for r in results), "summary_max_abs_dev": summ_max,
                         "row_max_abs_dev": row_max, "integrity_ok": integrity_ok, **runtime},
            "decision": ("J1 PASS: correctness tests pass and pilot reproduced within 1e-6; J2 may start"
                         if status == "PASS" else "J1 FAIL: STOP J2/J3 (see unit_tests.xml / pilot_reproduced.json)")}
