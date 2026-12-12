"""GCMR K7-theory: numerical checks of the proof notes (theory_notes.md) + prior-art equivalence checks + the
counterexample search "all-moments dominates subset".

Checks (each maps to a section of theory_notes.md):
  C1 (T2) certificate under data-dependent witness selection with family-wise bands: no violation on feasible labels
  C2 (T3) bridge cut bound under random bands; exact-margin bridges have width 0
  C3 (T4) impossibility: with C = cube no p != b has a positive certificate; repair returns b
  C4 (T5) dominance under common bands (certificate, width) + counterexamples (own radius, realized gain, empty C_all)
  C5 (T6) exact equivalences: one-partition exact-proportion GCMR == per-bag water-filling (LLP); risk-DRO saddle point
          == Brier max-entropy projection of 1/2 (Farnia & Tse), != GCMR unless b = 1/2; empty family == identity (safe SSL)
Gate: every check agrees with the notes (0 failures) and the notes + contribution matrix are shipped. Counterexamples
are reported, not gated (their existence is part of the theory).
"""
import sys, json, shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent.parent / "shared"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import jobio  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linprog  # noqa: E402
import gcmr_core as gc  # noqa: E402
import gcmr_synth as gs  # noqa: E402

TOL = 1e-7
DELTA = .05


def pilot_instance(seed, n, regime="coupling_shift"):
    rng = np.random.default_rng(seed)
    s, t = gs.pilot_regime(regime, rng)
    tr, ca, te = gs.pilot_sample(s, n, rng), gs.pilot_sample(s, n, rng), gs.pilot_sample(t, n, rng)
    w = te.sum(0).ravel() / n
    q = te[1].ravel() / n
    return {"w": w, "q": q, "b": gs.smoothed_anchor(tr), "pos": ca[1].ravel() / n, "neg": ca[0].ravel() / n}


def bands_for(G, I, r):
    return gc.bands(G, I["w"], G @ I["pos"], G @ I["neg"], r)


# ---------------------------------------------------------------------------------------------- C1
def c1_item(item):
    seed, n = item
    I = pilot_instance(seed, n)
    G = gs.two_view_groups(4, 4)
    subsets = {"rows": np.arange(4), "cols": np.arange(4, 8), "all": np.arange(8)}
    r = gc.hoeffding_radius(2 * len(G), n, n, DELTA)              # family-wise (M = 16)
    L, U = bands_for(G, I, r)
    reps = {k: gc.repair(I["w"], I["b"], G[s], L[s], U[s]) for k, s in subsets.items()}
    sel = max(sorted(reps), key=lambda k: reps[k]["cert"])         # data-dependent selection (max certificate)
    s = subsets[sel]
    gain = gc.evaluate_brier(I["w"], I["q"], I["b"]) - gc.evaluate_brier(I["w"], I["q"], reps[sel]["p"])
    feas = gc.labels_feasible(G[s], I["q"], L[s], U[s])
    E = gc.labels_feasible(G, I["q"], L, U)
    # own-radius variant: choose between rows/cols with their own M = 8 radius (not covered by T2)
    r8 = gc.hoeffding_radius(8, n, n, DELTA)
    own = {}
    for k in ("rows", "cols"):
        Lk, Uk = bands_for(G[subsets[k]], I, r8)
        own[k] = (gc.repair(I["w"], I["b"], G[subsets[k]], Lk, Uk), Lk, Uk)
    ko = max(sorted(own), key=lambda k: own[k][0]["cert"])
    own_feas = gc.labels_feasible(G[subsets[ko]], I["q"], own[ko][1], own[ko][2])
    return {"seed": seed, "selected": sel, "cert": reps[sel]["cert"], "gain": gain, "feasible_selected": feas,
            "event_E": E, "violation": (reps[sel]["cert"] - gain) if feas else None, "own_radius_feasible": own_feas}


# ---------------------------------------------------------------------------------------------- C2
def c2_item(seed):
    rng = np.random.default_rng(seed)
    D1, D2 = int(rng.integers(3, 6)), int(rng.integers(3, 6))
    tree = gs.random_spanning_tree(D1, D2, rng)
    edges = sorted(set(tree))
    extra = int(rng.integers(0, 3))
    rest = [(i, j) for i in range(D1) for j in range(D2) if (i, j) not in set(edges)]
    for k in rng.permutation(len(rest))[:extra]:
        edges.append(rest[k])
    edges = sorted(edges)
    E = len(edges)
    w = rng.dirichlet(np.ones(E))
    q = w * rng.uniform(.05, .95, E)
    G = np.zeros((D1 + D2, E))
    for k, (i, j) in enumerate(edges):
        G[i, k] = G[D1 + j, k] = 1
    r = rng.uniform(0, .02)
    L, U = gc.bands(G, w, G @ q, G @ (w - q), r)
    I = np.eye(E)
    lo, hi = gc.mass_widths(I, G, L, U, w)
    lo0, hi0 = gc.mass_widths(I, G, G @ q, G @ q, w)
    st = gc.graph_stats(edges, D1, D2)
    comp = gc.components(D1 + D2, [(i, D1 + j) for i, j in edges])
    fails, exact_fails, nb, excess = 0, 0, 0, -np.inf
    for e, side in gc.bridges(edges, D1, D2):
        nb += 1
        i, _ = edges[e]
        cv = np.where(comp == comp[i])[0]
        other = [v for v in cv if v not in side]
        sl = lambda vs: float(sum(U[v] - L[v] for v in vs))  # noqa: E731
        bound = min(sl(side), sl(other) if other else np.inf, w[e])
        excess = max(excess, float(hi[e] - lo[e] - bound))
        fails += int(hi[e] - lo[e] > bound + TOL)
        exact_fails += int(hi0[e] - lo0[e] > TOL)
    rank_ok = st["rank_signed"] == st["rank_theory"] and st["nullity"] == st["nullity_theory"]
    return {"seed": seed, "E": E, "bridges": nb, "bound_fail": fails, "exact_bridge_fail": exact_fails,
            "max_excess": excess, "rank_ok": bool(rank_ok)}


# ---------------------------------------------------------------------------------------------- C3
def c3(n_trials, seed=7300):
    rng = np.random.default_rng(seed)
    worst, ident = -np.inf, True
    for _ in range(n_trials):
        m = int(rng.integers(2, 12))
        w = rng.dirichlet(np.ones(m))
        b = rng.uniform(size=m)
        p = np.clip(b + rng.normal(0, .2, m), 0, 1)
        if np.max(np.abs(p - b)) < 1e-6:
            continue
        Z = np.zeros((1, m))
        c = gc.certificate(w, b, p, Z, np.zeros(1), np.zeros(1))
        worst = max(worst, c["primal"])
        rp = gc.repair(w, b, Z, np.zeros(1), np.zeros(1))
        ident &= (not rp["accepted"]) and np.allclose(rp["p"], b)
    return {"max_cert_of_p_ne_b_on_cube": worst, "repair_identity": bool(ident), "ok": bool(worst < 0 and ident)}


# ---------------------------------------------------------------------------------------------- C4
def c4_item(item):
    seed, n = item
    I = pilot_instance(seed, n)
    G = gs.two_view_groups(4, 4)
    S = {"rows": np.arange(4), "cols": np.arange(4, 8)}
    r = gc.hoeffding_radius(16, n, n, DELTA)
    L, U = bands_for(G, I, r)
    ra = gc.repair(I["w"], I["b"], G, L, U)
    E16 = np.eye(16)
    res = {"seed": seed, "cert_fail": 0, "width_fail": 0, "own_radius_cx": 0, "realized_gain_cx": 0}
    Wa = np.nansum(np.subtract(*gc.mass_widths(E16, G, L, U, I["w"])[::-1])) if ra["status"] == "ok" else np.nan
    ga = gc.evaluate_brier(I["w"], I["q"], I["b"]) - gc.evaluate_brier(I["w"], I["q"], ra["p"])
    for k, s in S.items():
        rs = gc.repair(I["w"], I["b"], G[s], L[s], U[s])
        res["cert_fail"] += int(rs["cert"] > ra["cert"] + TOL)
        if ra["status"] == "ok":
            Ws = np.nansum(np.subtract(*gc.mass_widths(E16, G[s], L[s], U[s], I["w"])[::-1]))
            res["width_fail"] += int(Wa > Ws + TOL)
        gs_ = gc.evaluate_brier(I["w"], I["q"], I["b"]) - gc.evaluate_brier(I["w"], I["q"], rs["p"])
        if gs_ > ga + 1e-9:
            res["realized_gain_cx"] += 1
            res.setdefault("realized_gain_example", {"subset": k, "gain_subset": gs_, "gain_all": ga})
        Lo, Uo = bands_for(G[s], I, gc.hoeffding_radius(8, n, n, DELTA))
        ro = gc.repair(I["w"], I["b"], G[s], Lo, Uo)
        if ro["cert"] > ra["cert"] + 1e-9:
            res["own_radius_cx"] += 1
            res.setdefault("own_radius_example", {"subset": k, "cert_subset_own": ro["cert"], "cert_all": ra["cert"]})
    # (c) empty C_all, non-empty C_rows: bands from a different law with a tiny radius
    J = pilot_instance(seed + 50000, n)
    Lw, Uw = gc.bands(G, I["w"], G @ J["pos"], G @ J["neg"], 1e-3)
    fa, _ = gc.feasible(G, Lw, Uw, I["w"])
    fr, _ = gc.feasible(G[S["rows"]], Lw[S["rows"]], Uw[S["rows"]], I["w"])
    res["empty_all_cx"] = int((not fa) and fr)
    return res


# ---------------------------------------------------------------------------------------------- C5
def water_fill(b, w, bags, target):
    """reference: p_i = clip(b_i + lam_k) with sum_{i in bag k} w_i p_i = target_k (bisection)."""
    p = b.copy()
    for k in np.unique(bags):
        ix = bags == k
        lo, hi = -1.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if w[ix] @ np.clip(b[ix] + mid, 0, 1) < target[k]:
                lo = mid
            else:
                hi = mid
        p[ix] = np.clip(b[ix] + (lo + hi) / 2, 0, 1)
    return p


def c5(n_trials, seed=7500):
    rng = np.random.default_rng(seed)
    llp_diff, dro_gap, saddle_viol, dist_gcmr_dro = 0.0, 0.0, -np.inf, []
    for t in range(n_trials):
        m, K = int(rng.integers(6, 30)), int(rng.integers(2, 5))
        bags = rng.integers(0, K, m)
        bags[:K] = np.arange(K)
        w = rng.dirichlet(np.ones(m))
        b = rng.uniform(.05, .95, m)
        G = np.array([(bags == k).astype(float) for k in range(K)])
        qt = w * rng.uniform(size=m)
        tgt = G @ qt
        q, info = gc.project(w * b, w, G, tgt, tgt)
        p = np.clip(q / w, 0, 1)
        ref = water_fill(b, w, bags, tgt)
        llp_diff = max(llp_diff, float(np.max(np.abs(p - ref))))
        # DRO saddle point on a pilot C
        I = pilot_instance(8000 + t, 3000)
        G2 = gs.two_view_groups(4, 4)
        L, U = bands_for(G2, I, gc.hoeffding_radius(16, 3000, 3000, DELTA))
        me = gc.repair(I["w"], I["b"], G2, L, U, reference=np.full(16, .5), gate=False)
        z = me["p"]
        keep = I["w"] > 0
        ww, zz = I["w"][keep], z[keep]
        A = G2[:, keep]

        def worst(pp):
            res = linprog(-(1 - 2 * pp), A_ub=np.r_[A, -A], b_ub=np.r_[U, -L], bounds=np.c_[np.zeros_like(ww), ww],
                          method="highs")
            return float(ww @ (pp * pp) - res.fun)
        val = float(ww @ (zz * (1 - zz)))
        dro_gap = max(dro_gap, abs(worst(zz) - val))
        for _ in range(5):
            pp = np.clip(zz + rng.normal(0, .05, zz.size), 0, 1)
            saddle_viol = max(saddle_viol, val - worst(pp))
        rg = gc.repair(I["w"], I["b"], G2, L, U, gate=False)
        dist_gcmr_dro.append(float(np.sqrt(ww @ (rg["p"][keep] - zz) ** 2)))
    # safe SSL: empty family -> identity
    w = rng.dirichlet(np.ones(8))
    b = rng.uniform(size=8)
    rp = gc.repair(w, b, np.zeros((1, 8)), np.zeros(1), np.zeros(1))
    ident = bool(np.allclose(rp["p"], b) and not rp["accepted"])
    ok = llp_diff <= 1e-6 and dro_gap <= 1e-6 and saddle_viol <= 1e-7 and ident
    return {"llp_waterfill_max_abs_diff": llp_diff, "dro_saddle_gap": dro_gap, "dro_minimax_violation": saddle_viol,
            "dist_gcmr_vs_dro_median": float(np.median(dist_gcmr_dro)),
            "gcmr_equals_dro_any": bool(min(dist_gcmr_dro) < 1e-6), "safe_ssl_empty_family_identity": ident,
            "ok": bool(ok)}


def run_checks(smoke=False, deps_out=None):
    n = 600 if smoke else 3000
    R = 12 if smoke else 300
    jobio.stage("C1 selection")
    c1r = jobio.pmap(c1_item, [(7000 + i, n) for i in range(R)])
    v = [x["violation"] for x in c1r if x["violation"] is not None]
    C1 = {"reps": R, "n": n, "event_E_rate": float(np.mean([x["event_E"] for x in c1r])),
          "selected_feasible_rate": float(np.mean([x["feasible_selected"] for x in c1r])),
          "max_violation_when_feasible": float(max(v)) if v else None,
          "accepted_rate": float(np.mean([x["cert"] > 0 for x in c1r])),
          "own_radius_selected_feasible_rate": float(np.mean([x["own_radius_feasible"] for x in c1r])),
          "selection_counts": {k: sum(x["selected"] == k for x in c1r) for k in ("rows", "cols", "all")}}
    C1["ok"] = bool((not v or max(v) <= TOL) and C1["event_E_rate"] >= 1 - DELTA - 3 * np.sqrt(DELTA / R))
    jobio.stage("C2 bridges")
    c2r = jobio.pmap(c2_item, list(range(7200, 7200 + (20 if smoke else 300))))
    C2 = {"graphs": len(c2r), "bridges": sum(x["bridges"] for x in c2r),
          "bound_fail": sum(x["bound_fail"] for x in c2r), "exact_bridge_fail": sum(x["exact_bridge_fail"] for x in c2r),
          "rank_fail": sum(not x["rank_ok"] for x in c2r), "max_excess": max(x["max_excess"] for x in c2r)}
    C2["ok"] = C2["bound_fail"] == 0 and C2["exact_bridge_fail"] == 0 and C2["rank_fail"] == 0
    jobio.stage("C3 impossibility")
    C3 = c3(30 if smoke else 300)
    jobio.stage("C4 dominance")
    c4r = jobio.pmap(c4_item, [(7400 + i, n) for i in range(R)])
    C4 = {k: int(sum(x[k] for x in c4r)) for k in ("cert_fail", "width_fail", "own_radius_cx", "realized_gain_cx",
                                                   "empty_all_cx")}
    C4["instances"] = R
    k2 = None
    k2d = (deps_out or {}).get("gcmr-K2")
    if k2d and (Path(k2d) / "witness_ablation.json").exists():
        wa = json.loads((Path(k2d) / "witness_ablation.json").read_text())
        k2 = wa.get("all_moments_ceiling_max_excess_subset_over_all")
    C4["k2_ceiling_excess_subset_over_all"] = k2
    C4["ok"] = bool(C4["cert_fail"] == 0 and C4["width_fail"] == 0 and (k2 is None or k2 <= TOL))
    cx = {"own_radius": next((x["own_radius_example"] for x in c4r if "own_radius_example" in x), None),
          "realized_gain": next((x["realized_gain_example"] for x in c4r if "realized_gain_example" in x), None),
          "empty_all_seed": next((x["seed"] for x in c4r if x["empty_all_cx"]), None)}
    jobio.stage("C5 equivalences")
    C5 = c5(5 if smoke else 40)
    return {"C1_certificate_under_selection": C1, "C2_bridge_cut_bound": C2, "C3_impossibility": C3,
            "C4_dominance": C4, "C5_equivalences": C5}, cx


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    out = Path(out)
    notes = HERE / "theory_notes.md"
    if not notes.exists():
        return {"status": "BLOCKED", "criteria": {}, "evidence": {}, "decision": "theory_notes.md missing"}
    shutil.copy2(notes, out / "theory_notes.md")
    deps = {}
    for d in ("gcmr-K0", "gcmr-K2", "gcmr-K3"):
        p = Path((cfg.get("deps_out") or {}).get(d, "/nonexistent")) / "gate.json"
        deps[d] = json.loads(p.read_text()).get("status") if p.exists() else None
    checks, cx = run_checks(smoke, cfg.get("deps_out"))
    jobio.dump(str(out / "theory_checks.json"), checks)
    jobio.dump(str(out / "counterexamples.json"), {"found": {k: checks["C4_dominance"][k] for k in
                                                             ("own_radius_cx", "realized_gain_cx", "empty_all_cx")},
                                                   "examples": cx,
                                                   "note": "dominance holds under common bands (T5); these are the "
                                                           "pre-registered counterexample families"})
    ok = {k: bool(v["ok"]) for k, v in checks.items()}
    has_matrix = "## T7. Contribution matrix" in notes.read_text()
    passed = all(ok.values()) and has_matrix
    dec = ("K7-theory PASS: every numerical check agrees with the proof notes; contribution matrix shipped. The "
           "paper-method GO/NO-GO is decided by K7-final." if passed else
           "K7-theory FAIL: a numerical check contradicts the notes (see theory_checks.json).")
    if smoke:
        dec = "SMOKE run: not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL", "criteria": {**ok, "contribution_matrix": has_matrix},
            "evidence": {"checks": checks, "counterexamples_found": {k: checks["C4_dominance"][k] for k in
                                                                     ("own_radius_cx", "realized_gain_cx",
                                                                      "empty_all_cx")}, "dep_gates": deps},
            "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
