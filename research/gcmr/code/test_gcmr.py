"""GCMR unit tests (< 2 min): maths, gate logic, smoke run of every wave-1 entry. Prints 'GCMR TESTS OK'."""
import ast, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "shared"))
import numpy as np  # noqa: E402
from scipy.optimize import minimize, LinearConstraint  # noqa: E402
import gcmr_core as gc  # noqa: E402
import gcmr_synth as gs  # noqa: E402
import k2_graph_budget as k2  # noqa: E402

# 1. every file parses
for f in sorted(HERE.glob("*.py")):
    ast.parse(f.read_text(), filename=str(f))
for f in ("prior_art_verdict.json",):
    json.loads((HERE / f).read_text())
plan = json.loads((HERE.parent / "plan_w1.json").read_text())
assert {j["id"] for j in plan} == {"gcmr-K0", "gcmr-K1", "gcmr-K2", "gcmr-K3"}
for j in plan:
    assert (HERE.parent.parent.parent / j["entry"]).exists(), j["entry"]
    assert set(j["deps"]) <= {"gcmr-K0", "gcmr-K1"}
assert {d for j in plan if j["id"] == "gcmr-K3" for d in j["deps"]} == {"gcmr-K0", "gcmr-K1"}
assert [d for j in plan if j["id"] == "gcmr-K2" for d in j["deps"]] == ["gcmr-K1"]

# 2. maths: projection == SLSQP reference, certificate = dist^2 (projection identity), dual <= primal, gain >= cert
rng = np.random.default_rng(0)
for it in range(15):
    D1, D2 = int(rng.integers(2, 5)), int(rng.integers(2, 5))
    G = gs.two_view_groups(D1, D2)
    w = rng.dirichlet(np.ones(D1 * D2))
    qt = w * rng.uniform(size=w.size)
    b = rng.uniform(size=w.size)
    L, U = gc.bands(G, w, G @ qt, G @ (w - qt), .01)
    q, info = gc.project(w * b, w, G, L, U)
    ref = minimize(lambda z: np.sum((z - w * b) ** 2 / w), qt, jac=lambda z: 2 * (z - w * b) / w,
                   bounds=list(zip(np.zeros_like(w), w)), constraints=[LinearConstraint(G, L, U)], method="SLSQP",
                   options={"ftol": 1e-14, "maxiter": 1000})
    f = lambda z: np.sum((z - w * b) ** 2 / w)  # noqa: E731
    assert f(q) <= f(ref.x) + 1e-9 and info["resid"] < 1e-9, (it, f(q), f(ref.x), info)
    p = np.clip(q / w, 0, 1)
    c = gc.certificate(w, b, p, G, L, U)
    assert c["dual"] <= c["primal"] + 1e-14 and c["gap"] < 1e-7
    assert abs(c["primal"] - float(w @ (p - b) ** 2)) < 1e-7          # min over C of regret gain = dist^2
    gain = gc.evaluate_brier(w, qt, b) - gc.evaluate_brier(w, qt, p)  # qt in C
    assert gain >= c["dual"] - 1e-7
assert abs(gc.hoeffding_radius(16, 12000, 12000) - 0.034531665074521725) < 1e-15
Z = np.zeros((1, 4))
assert gc.certificate(np.full(4, .25), np.full(4, .3), np.full(4, .6), Z, np.zeros(1), np.zeros(1))["primal"] < 0

# 3. graph facts
st = gc.graph_stats([(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)], 3, 3)
assert st["nullity"] == 0 and st["rank_signed"] == 5
st = gc.graph_stats([(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 0)], 3, 3)
assert st["nullity"] == 1 and gc.bridges([(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 0)], 3, 3) == []
assert len(gc.bridges([(0, 0), (0, 1), (1, 1)], 2, 2)) == 3
t = gs.random_spanning_tree(4, 4, np.random.default_rng(1))
assert len(t) == 7 and gc.graph_stats(t, 4, 4)["k"] == 1
assert len(gs.support_graph("one_cycle", 4, np.random.default_rng(2))) == 8

# 4. K2 gate logic
S = lambda c, w_: {"median_cert": c, "median_W": w_}  # noqa: E731
g = k2.gate_selection({"graph_aware": S(.010, .5), "fixed": S(.004, .5), "random_locked": S(.004, .5),
                       "max_cert_only": S(.010, .6), "all_moments": S(.02, .4)})
assert g["ok"] and g["vs_fixed"]["cert_ok"]
g = k2.gate_selection({"graph_aware": S(.004, .39), "fixed": S(.004, .5), "random_locked": S(.0042, .5),
                       "max_cert_only": S(.004, .45), "all_moments": S(.02, .4)})
assert g["ok"] and g["vs_fixed"]["width_ok"] and not g["vs_fixed"]["cert_ok"]
g = k2.gate_selection({"graph_aware": S(.010, .5), "fixed": S(.004, .5), "random_locked": S(.004, .5),
                       "max_cert_only": S(.012, .6), "all_moments": S(.02, .4)})
assert not g["ok"] and not g["vs_max_cert_only"]["not_lose_cert"]
g = k2.gate_selection({"graph_aware": S(.006, .45), "fixed": S(.004, .5), "random_locked": S(.004, .5),
                       "max_cert_only": S(.006, .45), "all_moments": S(.02, .4)})
assert not g["ok"]                                              # +0.002 cert and 10% width: neither criterion


# 5. smoke every entry (tiny cfg), simulated deps_out layout
def run(entry, cfg):
    r = subprocess.run([sys.executable, str(HERE / entry), json.dumps(cfg)], capture_output=True, text=True,
                       timeout=100)
    assert r.returncode == 0, (entry, r.stdout[-2000:], r.stderr[-2000:])
    out = Path(cfg["out"])
    assert (out / "gate.json").exists() and (out / "meta.json").exists(), entry
    return json.loads((out / "gate.json").read_text())


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    csv = td / "smoke.csv"
    r = np.random.default_rng(3)
    csv.write_text("y,d,x\n" + "\n".join(f"{int(r.random() < .3)},{i % 3},{r.normal():.3f}" for i in range(90)))
    k0o = td / "results" / "gcmr-K0" / "out"
    g0 = run("k0_benchmark.py", {"job": "K0", "smoke": True, "out": str(k0o), "candidates": [
        {"name": "smoke_csv", "url": csv.as_uri(), "parser": "csv_generic"},
        {"name": "smoke_missing", "url": (td / "nope.zip").as_uri(), "parser": "adult"}]})
    man = json.loads((k0o / "benchmark_manifest.json").read_text())
    assert g0["status"] == "PASS" and man["eligible"] == ["smoke_csv"], g0
    assert man["datasets"]["smoke_missing"]["status"] == "failed"
    assert (k0o / "prior_art_matrix.md").exists()
    g0b = run("k0_benchmark.py", {"job": "K0", "smoke": True, "out": str(td / "k0b"), "candidates": [
        {"name": "smoke_missing", "url": (td / "nope.zip").as_uri(), "parser": "adult"}]})
    assert g0b["status"] == "BLOCKED"
    g1 = run("k1_correctness.py", {"job": "K1", "smoke": True, "out": str(td / "k1")})
    assert g1["status"] == "PASS", g1["evidence"].get("failed")
    assert (td / "k1" / "unit_tests.json").exists() and (td / "k1" / "replay.csv").exists()
    g2 = run("k2_graph_budget.py", {"job": "K2", "smoke": True, "out": str(td / "k2"),
                                    "deps_out": {"gcmr-K1": str(td / "k1")}})
    assert g2["criteria"]["theory_tree_cycle_correct"] and g2["criteria"]["no_certificate_violation"]
    assert (td / "k2" / "graph_budget_results.csv").exists() and (td / "k2" / "witness_ablation.json").exists()
    g3 = run("k3_finite_sample.py", {"job": "K3", "smoke": True, "out": str(td / "k3"),
                                     "deps_out": {"gcmr-K0": str(k0o), "gcmr-K1": str(td / "k1")}})
    assert g3["criteria"]["no_violation_when_feasible"] and g3["evidence"]["k0_dependency"]["gate"] == "PASS"
    for f in ("finite_sample.csv", "assumption_failure.csv"):
        assert (td / "k3" / f).exists()

print("GCMR TESTS OK")
