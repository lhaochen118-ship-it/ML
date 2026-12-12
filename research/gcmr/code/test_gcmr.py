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


# ================================================================== wave 2 (K4, K5, K6, K7-theory, K7-final)
import shutil  # noqa: E402
import pandas as pd  # noqa: E402
import gcmr_real as gr  # noqa: E402
import gcmr_fixtures as fx  # noqa: E402

plan2 = json.loads((HERE.parent / "plan_w2.json").read_text())
ids2 = {j["id"]: j for j in plan2}
assert set(ids2) == {"gcmr-K4", "gcmr-K5", "gcmr-K6", "gcmr-K7-theory", "gcmr-K7-final"}
w1 = {"gcmr-K0", "gcmr-K1", "gcmr-K2", "gcmr-K3"}
for j in plan2:
    assert j["wave"] == 2 and j["kind"] == "cpu" and j["track"] == "gcmr" and j["cfg"]["job"] == j["job"]
    assert (HERE.parent.parent.parent / j["entry"]).exists(), j["entry"]
    assert set(j["deps"]) <= w1 | set(ids2), j
assert {"gcmr-K2", "gcmr-K3"} <= set(ids2["gcmr-K4"]["deps"])
assert {"gcmr-K0", "gcmr-K2", "gcmr-K3"} <= set(ids2["gcmr-K5"]["deps"])
assert "gcmr-K4" in ids2["gcmr-K6"]["deps"]
assert set(ids2["gcmr-K7-theory"]["deps"]) == {"gcmr-K0", "gcmr-K2", "gcmr-K3"}
assert set(ids2["gcmr-K7-final"]["deps"]) == {"gcmr-K0", "gcmr-K2", "gcmr-K3"}
assert ids2["gcmr-K7-final"]["deps_terminal"] == ["gcmr-K4", "gcmr-K5", "gcmr-K6"]

# maths of the real-data pipeline
Gc = gr.group_index(4)
assert Gc.shape == (12, 16) and np.allclose(Gc[4] + Gc[5], 1) and np.allclose(Gc[4], Gc[0] + Gc[1])  # nesting
for pr in gr.PROTOCOL["pairs"]:
    E = gr.pair_edges(pr)
    assert np.allclose(E.sum(0), 1) and len(gr.pair_rows(pr)) == pr[1] + pr[3]
rng = np.random.default_rng(11)
n = 400
f = rng.integers(0, 16, n)
b = rng.uniform(.05, .95, n)
y = (rng.random(n) < b).astype(int)
w = np.full(n, 1 / n)
qc = np.bincount(f, weights=y, minlength=16) / n
wc = np.bincount(f, minlength=16) / n
L, U = gc.bands(Gc, wc, Gc @ qc, Gc @ (wc - qc) + .01, .02)
lo_c, hi_c = gc.mass_widths(gr.pair_edges([["A", 4, "B", 4]][0]), Gc, L, U, wc)
lo_s, hi_s = gc.mass_widths(gr.pair_edges([["A", 4, "B", 4]][0])[:, f], Gc[:, f], L, U, w)
assert np.allclose(lo_c, lo_s, atol=1e-9) and np.allclose(hi_c, hi_s, atol=1e-9)        # cell LP == sample LP
rep = gc.repair(w, b, Gc[:, f], L, U, gate=False)
if rep["status"] == "ok":
    assert abs(rep["cert_primal"] - float(w @ (rep["p"] - b) ** 2)) < 1e-7              # sample-level identity
law = rng.dirichlet(np.ones(16))
for cost in (rng.uniform(size=16), np.outer(np.arange(4), np.arange(4)).ravel().astype(float)):
    pi = gr.flow_coupling(law, cost)
    P_, Q_ = law.reshape(4, 4), pi.reshape(4, 4)
    assert np.allclose(P_.sum(1), Q_.sum(1), atol=1e-9) and np.allclose(P_.sum(0), Q_.sum(0), atol=1e-9)
ci1 = gr.paired_ci(np.arange(10.), 2000, 5)
assert ci1 == gr.paired_ci(np.arange(10.), 2000, 5) and ci1["lo"] < 4.5 < ci1["hi"]
k4gate = __import__("k4_controlled_real").gate_k4
mk = lambda ds, env, s, gain, cert: {"dataset": ds, "env": env, "seed": s, "method": "GCMR_graph",  # noqa: E731
                                      "env_valid": True, "env_control": False, "brier_source": .1,
                                      "brier": .1 - gain, "gain_vs_source": gain, "certificate": cert,
                                      "violation": cert - gain, "degraded_when_feasible": False}
dfg = pd.DataFrame([mk(ds, e, s, .003 if e != "c" else 0, .001 if e != "c" else 0.) for ds in ("d1", "d2") for e in "abc" for s in range(5)])
per, deg = k4gate(dfg, gr.PROTOCOL)
assert per["d1"]["criterion_a_2pct_in_2of3"] and per["d1"]["ok"] and deg["ok"]
dfg["gain_vs_source"] = .001
dfg["brier"] = .099
per, _ = k4gate(dfg, gr.PROTOCOL)
assert not per["d1"]["criterion_a_2pct_in_2of3"] and not per["d1"]["criterion_b_cert_and_ci"] and not per["d1"]["ok"]


# smoke every wave-2 entry from a launcher-style bundle (every file of code_dirs except binary/large ones)
def bundle(dst):
    root = HERE.parent.parent.parent
    for rel in ["research/shared", "research/gcmr/code"]:
        for fp in sorted((root / rel).rglob("*")):
            if (fp.is_file() and "__pycache__" not in str(fp) and not str(fp).endswith(
                    (".pdf", ".zip", ".pyc", ".png", ".jpg", ".xlsx", ".gz")) and fp.stat().st_size < 2_000_000):
                t = Path(dst) / fp.relative_to(root)
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(fp, t)
    return Path(dst) / "research" / "gcmr" / "code"


def runb(code, entry, cfg):
    Path(cfg["out"]).parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run([sys.executable, str(code / entry), json.dumps(cfg)], capture_output=True, text=True,
                       timeout=100, cwd=str(Path(cfg["out"]).parent))
    assert r.returncode == 0, (entry, r.stdout[-2000:], r.stderr[-2000:])
    out = Path(cfg["out"])
    assert (out / "gate.json").exists() and (out / "meta.json").exists(), entry
    return json.loads((out / "gate.json").read_text())


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    code = bundle(td / "src")
    k0o, urls = fx.build(td / "fx")
    res = td / "src" / "research" / "gcmr" / "results"
    dep = lambda j: str(res / j / "out")  # noqa: E731
    shutil.copytree(k0o, res / "gcmr-K0" / "out")
    for j in ("gcmr-K2", "gcmr-K3"):
        (res / j / "out").mkdir(parents=True)
        (res / j / "out" / "gate.json").write_text(json.dumps({"status": "PASS"}))
    base = {"smoke": True, "urls": urls}
    D = {j: dep(j) for j in ("gcmr-K0", "gcmr-K2", "gcmr-K3")}
    g4 = runb(code, "k4_controlled_real.py", {**base, "job": "K4", "out": dep("gcmr-K4"), "deps_out": D})
    for fn in ("controlled_real.csv", "shift_integrity.json", "frozen_config.json"):
        assert (res / "gcmr-K4" / "out" / fn).exists(), fn
    assert g4["status"] in ("PASS", "FAIL") and g4["criteria"]["no_conditional_degradation"]
    integ = json.loads((res / "gcmr-K4" / "out" / "shift_integrity.json").read_text())
    for ds in integ["datasets"].values():
        assert ds["person_disjoint"] and ds["download"]["member_sha256_ok"]
        for env, e in ds["envs"].items():
            for c in ("class0", "class1"):
                if e["valid_by_construction"]:
                    assert e[c]["max_marginal_err_A"] < 1e-9 and e[c]["max_marginal_err_B"] < 1e-9, env
                assert e[c]["support_violation"] < 1e-12
    cr = pd.read_csv(res / "gcmr-K4" / "out" / "controlled_real.csv")
    assert set(cr.env) == {e["name"] for e in gr.PROTOCOL["envs"]} and cr.seed.nunique() == 2
    g6 = runb(code, "k6_locked_confirmation.py", {**base, "job": "K6", "out": dep("gcmr-K6"),
                                                  "deps_out": {"gcmr-K0": D["gcmr-K0"], "gcmr-K4": dep("gcmr-K4")}})
    assert g6["status"] in ("PASS", "FAIL") and g6["criteria"]["k4_exact_replay_ok"] is True, g6
    for fn in ("locked_results.csv", "confidence_intervals.json"):
        assert (res / "gcmr-K6" / "out" / fn).exists(), fn
    g6b = runb(code, "k6_locked_confirmation.py", {**base, "job": "K6", "out": str(td / "k6b"), "deps_out": {}})
    assert g6b["status"] == "BLOCKED"                                  # no frozen config -> never run unfrozen
    bad = dict(urls, uci_adult=urls["uci_bank_marketing"])            # wrong archive -> sha mismatch -> BLOCKED
    g4b = runb(code, "k4_controlled_real.py", {**base, "urls": bad, "job": "K4", "out": str(td / "k4b"), "deps_out": D})
    assert g4b["status"] == "BLOCKED", g4b
    g5 = runb(code, "k5_natural_shift.py", {**base, "job": "K5", "out": dep("gcmr-K5"), "deps_out": D})
    assert g5["status"] in ("PASS", "FAIL") and g5["evidence"]["dataset"] == "wilds_civilcomments_v1.0"
    for fn in ("natural_shift_audit.csv", "locked_protocol.md"):
        assert (res / "gcmr-K5" / "out" / fn).exists(), fn
    g5b = runb(code, "k5_natural_shift.py", {**base, "urls": dict(urls, **{"wilds_civilcomments_v1.0": (
        td / "missing.tgz").as_uri()}), "job": "K5", "out": str(td / "k5b"), "deps_out": D})
    assert g5b["status"] == "BLOCKED" and "download failed" in json.dumps(g5b["evidence"]["tried"]), g5b
    g7 = runb(code, "k7_theory.py", {"smoke": True, "job": "K7-theory", "out": dep("gcmr-K7-theory"), "deps_out": D})
    assert g7["status"] == "PASS", g7["criteria"]
    assert (res / "gcmr-K7-theory" / "out" / "theory_notes.md").exists()
    # final: K6 skipped (no outputs), K4/K5 terminal
    shutil.rmtree(res / "gcmr-K6")
    DF = {**D, **{j: dep(j) for j in ("gcmr-K4", "gcmr-K5", "gcmr-K6")}}
    g8 = runb(code, "k7_final.py", {"smoke": True, "job": "K7-final", "out": dep("gcmr-K7-final"), "deps_out": DF})
    led = json.loads((res / "gcmr-K7-final" / "out" / "final_claim_ledger.json").read_text())
    assert g8["status"] == "FAIL" and led["job_status"]["gcmr-K6"].startswith("SKIPPED")          # never a false PASS
    assert "gcmr-K6" in led["skipped_or_failed_branches"] and led["decisions"]["paper_method_graph_aware_selection"] \
        == "NO-GO"
    txt = (res / "gcmr-K7-final" / "out" / "final_claim_ledger.md").read_text()
    assert "0.0005" in txt and "naive Bayes" in txt and "n=1000" in txt

print("GCMR TESTS OK")
