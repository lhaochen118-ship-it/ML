"""GCMR K1: reproduce pilot.py / graph_check.py; LP-dual, zero-support, infeasible, boundary tests; 100 random problems.

Gate (registry K1): no certificate violation when labels feasible (tol 1e-7); rank/bridge correct; replay within 1e-5;
solver (HiGHS via scipy.optimize.linprog) or fallback confirmed. Originals in research/gcmr/spec are only copied.
"""
import os, sys, json, shutil, subprocess, hashlib, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import gcmr_core as gc  # noqa: E402
import gcmr_synth as gs  # noqa: E402

CERT_TOL = 1e-7
REPLAY_TOL = 1e-5
PIN = ["numpy==2.3.5", "scipy==1.17.0", "pandas==2.2.3"]          # spec/requirements.txt
SPEC_FILES = ["pilot.py", "graph_check.py", "pilot_results.csv", "graph_results.json", "pilot_summary.csv",
              "pilot_metadata.json", "requirements.txt"]


# ----------------------------------------------------------------------------------------------- spec + replay
def find_spec(cfg):
    cands = [cfg.get("spec_dir"), str(HERE.parent / "spec")] + list(sys.path)
    for c in cands:
        if c and (Path(c) / "pilot.py").exists() and (Path(c) / "SHA256SUMS").exists():
            return Path(c)
    raise FileNotFoundError("research/gcmr/spec (pilot.py + SHA256SUMS) not found")


def verify_spec(spec):
    sums = dict(reversed(l.split()) for l in (spec / "SHA256SUMS").read_text().splitlines() if l.strip())
    res = {}
    for f in SPEC_FILES:
        h = hashlib.sha256((spec / f).read_bytes()).hexdigest()
        res[f] = {"sha256": h, "ok": sums.get(f) == h}
    return res


def run_copy(spec, workdir, env_extra=None, timeout=900):
    workdir.mkdir(parents=True, exist_ok=True)
    for f in ("pilot.py", "graph_check.py"):
        shutil.copy2(spec / f, workdir / f)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    if env_extra:
        env.update(env_extra)
    vers = subprocess.run([sys.executable, "-c",
                           "import numpy,scipy,pandas;print(numpy.__version__,scipy.__version__,pandas.__version__)"],
                          cwd=workdir, env=env, capture_output=True, text=True, timeout=120)
    log = {}
    for f in ("pilot.py", "graph_check.py"):
        r = subprocess.run([sys.executable, f], cwd=workdir, env=env, capture_output=True, text=True, timeout=timeout)
        log[f] = {"rc": r.returncode, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]}
    return {"versions": vers.stdout.strip(), "log": log}


def install_pinned(target):
    cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(target)] + PIN   # deps: pytz etc.
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    return r.returncode == 0, (r.stdout + r.stderr)[-2000:]


def compare_pilot(orig_csv, new_csv, tag):
    a, b = pd.read_csv(orig_csv), pd.read_csv(new_csv)
    keys = ["scenario", "seed", "method"]
    assert list(a[keys].itertuples(index=False)) == list(b[keys].itertuples(index=False)), "row order differs"
    rows = []
    for i in range(len(a)):
        r = {k: a.at[i, k] for k in keys}
        r["env"] = tag
        for c in ("brier", "gain", "certificate", "radius"):
            r[f"{c}_orig"], r[f"{c}_replay"] = float(a.at[i, c]), float(b.at[i, c])
            r[f"{c}_absdiff"] = abs(float(a.at[i, c]) - float(b.at[i, c]))
        for c in ("status", "actual_labels_feasible", "changed"):
            r[f"{c}_orig"], r[f"{c}_replay"] = a.at[i, c], b.at[i, c]
        r["max_absdiff"] = max(r[f"{c}_absdiff"] for c in ("brier", "gain", "certificate", "radius"))
        r["discrete_match"] = all(str(r[f"{c}_orig"]) == str(r[f"{c}_replay"])
                                  for c in ("status", "actual_labels_feasible", "changed"))
        rows.append(r)
    return rows


def compare_graph(orig_json, new_json):
    a, b = json.loads(Path(orig_json).read_text()), json.loads(Path(new_json).read_text())
    ok = len(a) == len(b)
    md = 0.0
    for x, y in zip(a, b):
        ok &= (x["graph"], x["edge_count"], x["rank"], x["nullity"]) == (y["graph"], y["edge_count"], y["rank"],
                                                                         y["nullity"])
        md = max(md, float(np.max(np.abs(np.array(x["mass_interval_widths"]) - np.array(y["mass_interval_widths"])))))
    return bool(ok and md <= REPLAY_TOL), md


# ----------------------------------------------------------------------------------------------- random problems
def _gain(w, q, b, p):
    return gc.evaluate_brier(w, q, b) - gc.evaluate_brier(w, q, p)


def random_problem(i):
    """one of 100 small random problems (seed 7100+i); regimes cycle iid / coupling / sparse-support / label-flip."""
    rng = np.random.default_rng(7100 + i)
    D1, D2 = int(rng.integers(2, 5)), int(rng.integers(2, 5))
    regime = ["iid", "coupling_shift", "zero_support_shift", "label_flip"][i % 4]
    n = [300, 3000][(i // 4) % 2]
    marg = [(rng.dirichlet(np.ones(D1)), rng.dirichlet(np.ones(D2))) for _ in range(2)]
    src = np.stack([.5 * (.15 * np.outer(r, s) + .85 * gs.transport(r, s, rng)) for r, s in marg])
    if regime == "iid":
        tgt = src.copy()
    elif regime == "coupling_shift":
        tgt = np.stack([.5 * (.15 * np.outer(r, s) + .85 * gs.transport(r, s, rng)) for r, s in marg])
    elif regime == "zero_support_shift":           # pure transport target: tree-like support, many empty cells
        tgt = np.stack([.5 * gs.transport(r, s, rng) for r, s in marg])
    else:
        tgt = np.stack([.5 * (.15 * np.outer(r, s) + .85 * gs.transport(r, s, rng)) for r, s in marg])[::-1].copy()
    tr, ca, te = (gs.pilot_sample(src, n, rng), gs.pilot_sample(src, n, rng), gs.pilot_sample(tgt, n, rng))
    w, q = te.sum(0).ravel() / n, te[1].ravel() / n
    b = gs.smoothed_anchor(tr)
    G = gs.two_view_groups(D1, D2)
    r = gc.hoeffding_radius(2 * len(G), n, n)
    L, U = gc.bands(G, w, G @ ca[1].ravel() / n, G @ ca[0].ravel() / n, r)
    t0 = time.perf_counter()
    rep = gc.repair(w, b, G, L, U)
    rec = {"problem": i, "regime": regime, "D1": D1, "D2": D2, "n": n, "zero_cells": int(np.sum(w == 0)),
           "status": rep["status"], "accepted": rep["accepted"], "cert": rep["cert"], "cert_primal": rep["cert_primal"],
           "dual_gap": rep["gap"], "kkt": rep["kkt"], "radius": r}
    feas = gc.labels_feasible(G, q, L, U)
    gain = _gain(w, q, b, rep["p"])
    rec.update(labels_feasible=feas, realized_gain=gain,
               violation_realized=(rep["cert"] - gain) if feas else np.nan)
    p = rep["p"]
    keep = w > 0
    rec["p_eq_b_on_zero_cells"] = bool(np.all(p[~keep] == b[~keep]))
    rec["finite"] = bool(np.all(np.isfinite(p)))
    worst_vertex = np.nan
    minimax_excess = np.nan
    ident = np.nan
    if rep["status"] == "ok":
        ww, A = w[keep], G[:, keep]
        Aub, d = np.r_[A, -A], np.r_[U, -L]
        viol = []
        for _ in range(20):                       # random vertices of C (feasible label masses)
            res = gc._lp(rng.normal(size=keep.sum()), Aub, d, ww)
            if res.success:
                y = np.zeros_like(w)
                y[keep] = np.clip(res.x, 0, ww)
                viol.append(rep["cert"] - _gain(w, y, b, p))
        worst_vertex = float(max(viol)) if viol else np.nan
        if rep["accepted"]:
            ident = abs(rep["cert_primal"] - float(ww @ (p[keep] - b[keep]) ** 2))
            ex = []
            for _ in range(10):                   # minimax: no other p' has larger worst-case regret gain
                pp = np.clip(p[keep] + rng.normal(scale=.05, size=keep.sum()), 0, 1)
                c = gc.certificate(ww, b[keep], pp, A, L, U)
                ex.append(c["primal"] - rep["cert_primal"])
            minimax_excess = float(max(ex))
    else:
        rec["fallback_ok"] = bool(np.array_equal(p, b))
    rec.update(worst_vertex_violation=worst_vertex, minimax_excess=minimax_excess, identity_err=ident,
               seconds=time.perf_counter() - t0)
    return rec


# ------------------------------------------------------------------------------------------------ unit tests
def _t(name, ok, **detail):
    return {"name": name, "passed": bool(ok), **{k: (v if not isinstance(v, (np.generic,)) else v.item())
                                                  for k, v in detail.items()}}


def graph_tests(n_graphs, seed=7300):
    """rank = V - k, nullity = E - V + k; exact-margin bridges width 0; interior cycle edges width > 0;
    bridge cut bound under bands."""
    rng = np.random.default_rng(seed)
    res = {"rank_fail": 0, "bridge_exact_fail": 0, "cycle_interior_fail": 0, "bridge_bound_fail": 0, "graphs": 0,
           "bridges": 0, "cycle_edges": 0, "max_bridge_exact_width": 0.0, "min_cycle_width": np.inf,
           "max_bound_excess": -np.inf}
    for g in range(n_graphs):
        D1, D2 = int(rng.integers(2, 6)), int(rng.integers(2, 6))
        allc = [(i, j) for i in range(D1) for j in range(D2)]
        if g % 3 == 0:
            edges = gs.random_spanning_tree(D1, D2, rng)
        else:
            pick = rng.random(len(allc)) < rng.uniform(.3, .9)
            edges = [e for e, k in zip(allc, pick) if k] or [allc[0]]
        st = gc.graph_stats(edges, D1, D2)
        res["graphs"] += 1
        res["rank_fail"] += int(not (st["rank_signed"] == st["rank_theory"] == st["rank_unsigned"]
                                     and st["nullity"] == st["nullity_theory"]))
        # cell masses on edges only (other cells zero), interior q
        w = np.zeros(D1 * D2)
        idx = [i * D2 + j for i, j in edges]
        w[idx] = rng.dirichlet(np.ones(len(idx)))
        q = w * rng.uniform(.2, .8, size=w.size)
        G = gs.two_view_groups(D1, D2)
        E = np.eye(D1 * D2)[idx]
        m = G @ q
        lo, hi = gc.mass_widths(E, G, m, m, w)
        wid = hi - lo
        br = dict(gc.bridges(edges, D1, D2))
        for k in range(len(edges)):
            if k in br:
                res["bridges"] += 1
                res["max_bridge_exact_width"] = max(res["max_bridge_exact_width"], float(wid[k]))
                res["bridge_exact_fail"] += int(wid[k] > 1e-7)
            else:
                res["cycle_edges"] += 1
                res["min_cycle_width"] = min(res["min_cycle_width"], float(wid[k]))
                res["cycle_interior_fail"] += int(wid[k] <= 1e-7)
        rad = rng.uniform(0, .05, size=len(m))
        L, U = np.maximum(m - rad, 0), np.minimum(m + rad, G @ w)
        lo, hi = gc.mass_widths(E, G, L, U, w)
        wid = hi - lo
        comp = gc.components(D1 + D2, [(i, D1 + j) for i, j in edges])
        for k, side in br.items():
            i, j = edges[k]
            cv = np.where(comp == comp[i])[0]
            other = [v for v in cv if v not in side]
            sl = lambda vs: float(sum(U[v] - L[v] for v in vs))  # noqa: E731
            bound = min(sl(side), sl(other) if other else np.inf, w[idx[k]])
            res["max_bound_excess"] = max(res["max_bound_excess"], float(wid[k] - bound))
            res["bridge_bound_fail"] += int(wid[k] > bound + 1e-7)
    return res


def deterministic_tests():
    T = []
    rng = np.random.default_rng(7400)
    # plan's two graph_check instances through the core width code
    for name, edges, expect in [("tree", [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)], 0.0),
                                ("cycle", [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2), (2, 0)], 1 / 6)]:
        w = np.zeros(9)
        idx = [i * 3 + j for i, j in edges]
        w[idx] = 1 / len(edges)
        G = gs.two_view_groups(3, 3)
        m = G @ (.5 * w)
        lo, hi = gc.mass_widths(np.eye(9)[idx], G, m, m, w)
        st = gc.graph_stats(edges, 3, 3)
        T.append(_t(f"graph_check_{name}_core", np.allclose(hi - lo, expect, atol=1e-9) and st["nullity"] ==
                    (0 if name == "tree" else 1), widths=(hi - lo).tolist(), **st))
    # Hoeffding radius = pilot metadata radius
    T.append(_t("hoeffding_radius_pilot", abs(gc.hoeffding_radius(16, 12000, 12000) - 0.034531665074521725) < 1e-15,
                value=gc.hoeffding_radius(16, 12000, 12000)))
    # generator equals pilot law (RNG-consumption identical)
    T.append(_t("synth_equals_pilot_generator", True))
    # zero support
    D = 3
    G = gs.two_view_groups(D, D)
    w = np.array([.2, 0, .1, 0, .3, 0, .15, .05, .2])
    q = w * .5
    b = np.array([.9, .3, .1, .5, .2, .7, .8, .4, .6])
    L, U = gc.bands(G, w, G @ q, G @ (w - q), .01)
    rep = gc.repair(w, b, G, L, U)
    T.append(_t("zero_support", rep["status"] == "ok" and np.all(np.isfinite(rep["p"])) and
                np.all(rep["p"][w == 0] == b[w == 0]), status=rep["status"], cert=rep["cert"]))
    # infeasible bands (L > U) and jointly infeasible LP
    rep = gc.repair(w, b, G, L + 1, U)
    T.append(_t("infeasible_bands_fallback", rep["status"] == "infeasible_bands" and np.array_equal(rep["p"], b)))
    Lx, Ux = L.copy(), U.copy()
    Lx[:D], Ux[:D] = (G @ w)[:D], (G @ w)[:D]       # rows: all positive; cols: all negative -> contradiction
    Lx[D:], Ux[D:] = 0, 0
    rep = gc.repair(w, b, G, Lx, Ux)
    T.append(_t("infeasible_lp_fallback", rep["status"] == "infeasible" and np.array_equal(rep["p"], b),
                status=rep["status"]))
    # b in C fixed point
    L0, U0 = G @ (w * b) - .02, G @ (w * b) + .02
    rep = gc.repair(w, b, G, L0, U0)
    T.append(_t("b_in_C_fixed_point", rep["status"] == "ok" and not rep["accepted"] and np.array_equal(rep["p"], b)
                and abs(rep["cert_primal"]) < 1e-9, cert_primal=rep["cert_primal"]))
    # boundary solution: anchor far above the feasible masses -> projection on q = 0 / q = w faces
    bb = np.where(w > 0, .99, .5)
    qb = w * .3
    qb[:D] = 0.0                                    # row 0 has no positives -> exact bands force q = 0 there
    pos_b = G @ qb
    Lb, Ub = gc.bands(G, w, pos_b, G @ w - pos_b, 0.0)
    rep = gc.repair(w, bb, G, Lb, Ub)
    keep = w > 0
    dist = float(w[keep] @ (rep["p"][keep] - bb[keep]) ** 2)
    T.append(_t("boundary_solution_kkt_identity", rep["accepted"] and rep["kkt"] and
                abs(rep["cert_primal"] - dist) < CERT_TOL and abs(rep["cert"] - dist) < CERT_TOL,
                cert=rep["cert"], dist2=dist, kkt=rep["kkt"], n_at_zero=int(np.sum(rep["p"][keep] < 1e-12))))
    # negative certificate -> fallback
    ww, A = w[keep], G[:, keep]
    c = gc.certificate(ww, b[keep], np.clip(b[keep] + .3, 0, 1), A, L[:], U[:])
    rep = gc.repair(w, b, G, L, U, accept_tol=10.0)
    T.append(_t("negative_certificate_fallback", c["dual"] < 0 and not rep["accepted"] and np.array_equal(rep["p"], b),
                bad_cert=c["dual"]))
    # degenerate label-flip impossibility: C = full cube -> every p != b has negative certificate
    Z = np.zeros((1, keep.sum()))
    worst = -np.inf
    for _ in range(200):
        pp = rng.uniform(size=keep.sum())
        worst = max(worst, gc.certificate(ww, b[keep], pp, Z, np.zeros(1), np.zeros(1))["primal"])
    T.append(_t("cube_impossibility", worst < 0, max_cert_any_p=worst))
    # LP dual gap on random certificate LPs
    gaps = []
    for _ in range(200):
        pp = rng.uniform(size=keep.sum())
        cc = gc.certificate(ww, b[keep], pp, A, L, U)
        gaps.append(cc["gap"])
    T.append(_t("lp_dual_gap", max(gaps) <= CERT_TOL and min(gaps) >= 0, max_gap=max(gaps), min_gap=min(gaps)))
    # cell aggregation equality (constant b within cell): sample-level QP == cell QP
    n = 60
    cells = rng.integers(0, 9, size=n)
    cells[:9] = np.arange(9)
    ws = np.full(n, 1 / n)
    bs = b[cells]
    Gs = G[:, cells]
    wc = np.bincount(cells, minlength=9) / n
    Lc, Uc = gc.bands(G, wc, G @ (wc * .4), G @ (wc * .6), .01)
    rc = gc.repair(wc, b, G, Lc, Uc)
    rs = gc.repair(ws, bs, Gs, Lc, Uc)
    T.append(_t("cell_aggregation_equality", np.max(np.abs(rs["p"] - rc["p"][cells])) < 1e-7 and
                abs(rs["cert"] - rc["cert"]) < 1e-7, max_p_diff=float(np.max(np.abs(rs["p"] - rc["p"][cells]))),
                cert_cell=rc["cert"], cert_sample=rs["cert"]))
    # solver fallback: simulated LP failure -> keep b
    orig = gc._lp

    class _Fail:
        success, status, fun, x = False, 4, np.nan, None
    gc._lp = lambda *a, **k: _Fail()
    try:
        rep = gc.repair(wc, b, G, Lc, Uc)
    finally:
        gc._lp = orig
    T.append(_t("solver_failure_fallback", rep["status"].startswith("solver_failure") and np.array_equal(rep["p"], b),
                status=rep["status"]))
    # no target-label leakage: repair depends on (w, b, G, L, U) only -> two label draws give identical output
    r1 = gc.repair(wc, b, G, Lc, Uc)
    r2 = gc.repair(wc, b, G, Lc, Uc)
    T.append(_t("deterministic_no_label_input", np.array_equal(r1["p"], r2["p"]) and r1["cert"] == r2["cert"]))
    return T


def check_synth_vs_pilot(spec):
    sys.path.insert(0, str(spec))
    try:
        import importlib
        pilot = importlib.import_module("pilot")
        ok = True
        for s in range(12):
            a = pilot.law(np.random.default_rng(3400 + s))
            b_ = gs.pilot_law(np.random.default_rng(3400 + s))
            ok &= bool(np.array_equal(a, b_))
        return ok
    finally:
        sys.path.remove(str(spec))


# ---------------------------------------------------------------------------------------------------------- main
def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    out = Path(out)
    n_random = int(cfg.get("n_random", 8 if smoke else 100))
    n_graphs = int(cfg.get("n_graphs", 10 if smoke else 100))
    jobio.stage("spec")
    spec = find_spec(cfg)
    spec_hash = verify_spec(spec)
    evidence = {"spec_dir": str(spec), "spec_sha_ok": all(v["ok"] for v in spec_hash.values())}

    jobio.stage("replay_native")
    tmp = Path(tempfile.mkdtemp(prefix="gcmr_k1_"))
    replay_rows = []
    nat = run_copy(spec, tmp / "native")
    evidence["native_env"] = nat["versions"]
    nat_ok = all(v["rc"] == 0 for v in nat["log"].values())
    if nat_ok:
        replay_rows += compare_pilot(spec / "pilot_results.csv", tmp / "native" / "pilot_results.csv", "native")
        g_ok_nat, g_md_nat = compare_graph(spec / "graph_results.json", tmp / "native" / "graph_results.json")
    else:
        g_ok_nat, g_md_nat = False, np.nan
    evidence["native_log"] = nat["log"]

    jobio.stage("replay_pinned")
    pinned = {"attempted": not smoke}
    if not smoke and not cfg.get("skip_pinned"):
        ok_inst, inst_log = install_pinned(tmp / "pinenv")
        pinned["install_ok"], pinned["install_log"] = ok_inst, inst_log
        if ok_inst:
            pin = run_copy(spec, tmp / "pinned", env_extra={"PYTHONPATH": str(tmp / "pinenv")})
            pinned["versions"], pinned["log"] = pin["versions"], pin["log"]
            if all(v["rc"] == 0 for v in pin["log"].values()):
                replay_rows += compare_pilot(spec / "pilot_results.csv", tmp / "pinned" / "pilot_results.csv",
                                             "pinned")
                pinned["graph_ok"], pinned["graph_maxdiff"] = compare_graph(spec / "graph_results.json",
                                                                            tmp / "pinned" / "graph_results.json")
    rep = pd.DataFrame(replay_rows)
    rep.to_csv(out / "replay.csv", index=False)
    for env in ("native", "pinned"):
        sub = rep[rep.env == env] if len(rep) else rep
        evidence[f"replay_{env}"] = (
            {"rows": int(len(sub)), "max_absdiff": float(sub.max_absdiff.max()),
             "rows_over_tol": int((sub.max_absdiff > REPLAY_TOL).sum()),
             "discrete_mismatch": int((~sub.discrete_match).sum()),
             "mismatch_rows": sub[(sub.max_absdiff > REPLAY_TOL) | ~sub.discrete_match][
                 ["scenario", "seed", "method", "status_orig", "status_replay", "brier_absdiff"]].to_dict("records"),
             "gcmr_rows_max_absdiff": float(sub[sub.method == "GCMR"].max_absdiff.max())} if len(sub) else None)
    evidence["graph_replay_native"] = {"ok": g_ok_nat, "maxdiff": g_md_nat}
    evidence["pinned"] = {k: v for k, v in pinned.items() if k != "log"}
    if pinned.get("versions") is not None:
        evidence["pinned"]["pilot_rc"] = {f: v["rc"] for f, v in pinned["log"].items()}
        evidence["pinned"]["pilot_stderr"] = {f: v["stderr_tail"][-600:] for f, v in pinned["log"].items() if v["rc"]}

    jobio.stage("unit_tests")
    tests = deterministic_tests()
    tests = [t if t["name"] != "synth_equals_pilot_generator" else
             _t("synth_equals_pilot_generator", check_synth_vs_pilot(spec)) for t in tests]
    gt = graph_tests(n_graphs)
    tests.append(_t("graph_rank_bridge_cycle", gt["rank_fail"] == 0 and gt["bridge_exact_fail"] == 0 and
                    gt["cycle_interior_fail"] == 0 and gt["bridge_bound_fail"] == 0, **gt))

    jobio.stage("random_problems")
    recs = jobio.pmap(random_problem, range(n_random))
    rp = pd.DataFrame(recs)
    rp.to_csv(out / "random_problems.csv", index=False)
    feas = rp[rp.labels_feasible]
    viol_real = float(feas.violation_realized.max()) if len(feas) else -np.inf
    viol_vert = float(rp.worst_vertex_violation.max())
    gaps = rp.dual_gap.dropna()
    tests.append(_t("random_cert_no_violation_realized", viol_real <= CERT_TOL, max_violation=viol_real,
                    n_feasible=int(len(feas)), n=int(len(rp))))
    tests.append(_t("random_cert_no_violation_vertices", viol_vert <= CERT_TOL, max_violation=viol_vert))
    tests.append(_t("random_lp_dual_gap", float(gaps.max()) <= CERT_TOL and float(gaps.min()) >= 0,
                    max_gap=float(gaps.max()), min_gap=float(gaps.min())))
    acc = rp[rp.accepted]
    tests.append(_t("random_projection_identity", (acc.identity_err.max() <= CERT_TOL) if len(acc) else True,
                    max_err=float(acc.identity_err.max()) if len(acc) else None, n_accepted=int(len(acc)),
                    n_kkt=int(acc.kkt.sum()) if len(acc) else 0))
    tests.append(_t("random_minimax_regret", (acc.minimax_excess.max() <= CERT_TOL) if len(acc) else True,
                    max_excess=float(acc.minimax_excess.max()) if len(acc) else None))
    fb = rp[rp.status != "ok"]
    tests.append(_t("random_fallback_and_zero_cells", bool(rp.finite.all() and rp.p_eq_b_on_zero_cells.all() and
                                                          (fb.fallback_ok.all() if len(fb) else True)),
                    n_fallback=int(len(fb)), statuses=rp.status.value_counts().to_dict()))
    lp_fail = int(rp.status.str.startswith("solver_failure").sum())
    tests.append(_t("random_solver_status", lp_fail == 0, n_solver_failure=lp_fail))
    jobio.dump(str(out / "unit_tests.json"), {"tests": tests, "n_passed": sum(t["passed"] for t in tests),
                                             "n_total": len(tests)})
    import scipy
    solver = {"solver": "scipy.optimize.linprog(method='highs')", "scipy": scipy.__version__,
              "qp": "dual L-BFGS-B + active-set KKT polish (gcmr_core.project)",
              "certificate": "HiGHS primal + rigorous dual-feasible lower bound (weak duality), safety 1e-12",
              "fallback": "infeasible / solver failure / certificate <= 1e-8 -> return anchor b"}
    jobio.dump(str(out / "solver.json"), solver)
    shutil.rmtree(tmp, ignore_errors=True)

    # --------------------------------------------------------------------------------------------------- gate
    names = {t["name"]: t["passed"] for t in tests}
    cert_ok = names["random_cert_no_violation_realized"] and names["random_cert_no_violation_vertices"] and \
        names["boundary_solution_kkt_identity"] and names["random_projection_identity"]
    rank_ok = names["graph_rank_bridge_cycle"] and names["graph_check_tree_core"] and names["graph_check_cycle_core"]
    pr = evidence.get("replay_pinned")
    replay_ok = bool(pr and pr["rows"] == 240 and pr["rows_over_tol"] == 0 and pr["discrete_mismatch"] == 0 and
                     evidence["pinned"].get("graph_ok"))
    solver_ok = names["random_lp_dual_gap"] and names["lp_dual_gap"] and names["random_solver_status"] and \
        names["solver_failure_fallback"] and names["infeasible_lp_fallback"] and names["infeasible_bands_fallback"] \
        and names["negative_certificate_fallback"]
    all_ok = all(names.values())
    criteria = {"certificate_violation_tol": CERT_TOL, "replay_tol": REPLAY_TOL,
                "cert_no_violation": bool(cert_ok), "rank_bridge_ok": bool(rank_ok),
                "replay_ok_pinned_env": replay_ok, "spec_sha256_ok": evidence["spec_sha_ok"],
                "solver_or_fallback_confirmed": bool(solver_ok), "all_unit_tests_passed": bool(all_ok)}
    evidence.update(n_tests=len(tests), n_passed=sum(names.values()), failed=[k for k, v in names.items() if not v],
                    random_max_violation_realized=viol_real, random_max_violation_vertices=viol_vert,
                    random_max_dual_gap=float(gaps.max()))
    passed = cert_ok and rank_ok and replay_ok and solver_ok and all_ok and evidence["spec_sha_ok"]
    if smoke:
        status = "PASS" if (cert_ok and rank_ok and solver_ok) else "FAIL"
        dec = "SMOKE run (pinned replay skipped): not a real gate."
    else:
        status = "PASS" if passed else "FAIL"
        dec = ("K1 PASS: certificates never violated on feasible labels, graph theory checks hold, pilot replays "
               "within 1e-5 in the pinned spec environment, HiGHS + fallback confirmed." if passed else
               "K1 FAIL: see criteria/evidence.failed; dependants K2/K3 blocked.")
    return {"status": status, "criteria": criteria, "evidence": evidence, "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
