"""GCMR K2: does graph-aware budgeted witness selection add value under the same moment budget?

Design (registry K2; details + reasons in IMPLEMENTATION_NOTES.md):
  * 4 discrete views V1..V4 (4 levels). Given Y, two disjoint view blocks are coupled ((V1,V3),(V2,V4) or
    (V1,V4),(V2,V3), drawn per seed); blocks independent given Y. Target block couplings live on a support graph of
    the regime's structure (tree / one_cycle / dense); source couplings are pilot-style (.15 product + .85 transport)
    with the SAME class-conditional view marginals -> valid coupling shift (Assumption A, d = 0).
  * 4 candidate partition pairs, fixed before seeing data: (V1,V3), (V1,V4), (V2,V3), (V2,V4) (4 bins per view).
    Budget = one pair (8 vertex groups). Family = all 16 view-level groups, M = 32, same bands for every method.
  * Methods: graph-aware (min mass width W, tie -> max certificate, tie -> fixed order), fixed pair (index 0),
    locked random pair, max-certificate-only, all-moments ceiling. 3 structures x 8 seeds.
  * Target labels are used only for (a) evaluation of realized Brier and (b) the theory checks with exact margins.
"""
import sys, time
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

D = 4
PAIRS = [(0, 2), (0, 3), (1, 2), (1, 3)]          # pre-registered candidate order; index 0 = "fixed pair"
STRUCTURES = ["tree", "one_cycle", "dense"]
SEEDS = list(range(3600, 3608))                   # 8 locked seeds
RANDOM_LOCK = 777000                              # locked RNG for the random-pair comparator
N = 12000
DELTA = .05
ALPHA = 1.0                                       # Dirichlet concentration of target block couplings on the support
MIN_CERT_GAIN = .005                              # registry: median certificate +0.005 ...
WIDTH_RED = .20                                   # ... or >= 20% less ambiguity width at the same certificate
SAME_CERT_TOL = .0005                             # "same certificate" / "not lose": within 0.1 x 0.005 (notes)
THEORY_TOL = 1e-7


def make_instance(structure, seed, n):
    rng = np.random.default_rng([seed, STRUCTURES.index(structure)])
    pairing = int(rng.integers(2))
    blocks = [(0, 2), (1, 3)] if pairing == 0 else [(0, 3), (1, 2)]
    src_b, tgt_b, supports = [], [], []
    for _ in blocks:
        sup = gs.support_graph(structure, D, rng)
        supports.append(sup)
        tg, sr = [], []
        for c in (0, 1):
            m = np.zeros((D, D))
            m[tuple(np.array(sup).T)] = rng.dirichlet(np.full(len(sup), ALPHA))
            r_, s_ = m.sum(1), m.sum(0)
            tg.append(m)
            sr.append(.15 * np.outer(r_, s_) + .85 * gs.transport(r_, s_, rng))
        tgt_b.append(tg)
        src_b.append(sr)
    spec = "ac,bd->abcd" if pairing == 0 else "ad,bc->abcd"

    def joint(bl):
        return np.stack([.5 * np.einsum(spec, bl[0][c], bl[1][c]) for c in (0, 1)])
    src, tgt = joint(src_b), joint(tgt_b)
    tr, ca, te = (gs.pilot_sample(src, n, rng), gs.pilot_sample(src, n, rng), gs.pilot_sample(tgt, n, rng))
    return {"pairing": pairing, "blocks": blocks, "supports": supports, "train": tr, "cal": ca, "test": te}


def view_groups():
    idx = np.indices((D, D, D, D)).reshape(4, -1)          # cell -> (v1..v4) levels
    G = np.zeros((4 * D, D ** 4))
    for v in range(4):
        for a in range(D):
            G[v * D + a] = idx[v] == a
    return G, idx


def pair_groups(k):
    i, j = PAIRS[k]
    return np.r_[np.arange(i * D, i * D + D), np.arange(j * D, j * D + D)]


def edge_matrix(k, idx):
    i, j = PAIRS[k]
    E = np.zeros((D * D, D ** 4))
    for a in range(D):
        for b_ in range(D):
            E[a * D + b_] = (idx[i] == a) & (idx[j] == b_)
    return E


def run_instance(item):
    structure, seed, n = item
    t0 = time.perf_counter()
    inst = make_instance(structure, seed, n)
    G, idx = view_groups()
    tr, ca, te = inst["train"], inst["cal"], inst["test"]
    # ------------------------------------------------ inference: features of target batch only
    w = te.sum(0).ravel() / n
    b = gs.smoothed_anchor(tr)
    M = 2 * G.shape[0]
    r = gc.hoeffding_radius(M, n, n, DELTA)
    Lall, Uall = gc.bands(G, w, G @ ca[1].ravel() / n, G @ ca[0].ravel() / n, r)
    cands = []
    for k in range(len(PAIRS)):
        rows = pair_groups(k)
        Gk, Lk, Uk = G[rows], Lall[rows], Uall[rows]
        rep = gc.repair(w, b, Gk, Lk, Uk)
        E = edge_matrix(k, idx)
        if rep["status"] == "ok":
            lo, hi = gc.mass_widths(E, Gk, Lk, Uk, w)
            W = float(np.nansum(hi - lo))
        else:
            lo = hi = np.full(D * D, np.nan)
            W = np.nan
        cands.append({"k": k, "rep": rep, "W": W, "lo": lo, "hi": hi, "E": E, "rows": rows})
    rep_all = gc.repair(w, b, G, Lall, Uall)
    certs = np.array([c["rep"]["cert"] for c in cands])
    Ws = np.array([c["W"] if np.isfinite(c["W"]) else np.inf for c in cands])
    Wq = np.where(np.isfinite(Ws), np.round(np.where(np.isfinite(Ws), Ws, 0) / 1e-9), np.inf)   # tie tol 1e-9
    order = sorted(range(4), key=lambda k: (Wq[k], -certs[k], k))   # W, then certificate, then fixed order
    sel = {"graph_aware": order[0], "fixed": 0,
           "random_locked": int(np.random.default_rng(RANDOM_LOCK + seed).integers(4)),
           "max_cert_only": int(sorted(range(4), key=lambda k: (-certs[k], k))[0])}
    W_all = {}
    for k in sorted({sel["graph_aware"], sel["fixed"]}):
        if rep_all["status"] == "ok":
            lo, hi = gc.mass_widths(cands[k]["E"], G, Lall, Uall, w)
            W_all[k] = float(np.nansum(hi - lo))
        else:
            W_all[k] = np.nan
    infer_s = time.perf_counter() - t0
    # ------------------------------------------------ evaluation (labels revealed after all choices are frozen)
    q = te[1].ravel() / n
    base = gc.evaluate_brier(w, q, b)
    rows_out = []
    for meth, k in sel.items():
        rp = cands[k]["rep"]
        rows_out.append({"method": meth, "pair": f"V{PAIRS[k][0] + 1}V{PAIRS[k][1] + 1}", "pair_idx": k,
                         "cert": rp["cert"], "W": cands[k]["W"], "accepted": rp["accepted"], "status": rp["status"],
                         "realized_gain": base - gc.evaluate_brier(w, q, rp["p"]),
                         "labels_feasible": gc.labels_feasible(G[cands[k]["rows"]], q, Lall[cands[k]["rows"]],
                                                               Uall[cands[k]["rows"]])})
    rows_out.append({"method": "all_moments", "pair": "ALL", "pair_idx": -1, "cert": rep_all["cert"],
                     "W": W_all.get(sel["graph_aware"], np.nan), "accepted": rep_all["accepted"],
                     "status": rep_all["status"], "realized_gain": base - gc.evaluate_brier(w, q, rep_all["p"]),
                     "labels_feasible": gc.labels_feasible(G, q, Lall, Uall)})
    for x in rows_out:
        x.update(structure=structure, seed=seed, n=n, pairing=inst["pairing"], radius=r, base_brier=base)
        x["violation"] = (x["cert"] - x["realized_gain"]) if x["labels_feasible"] else np.nan
    cand_rows = [{"structure": structure, "seed": seed, "pair": f"V{PAIRS[c['k']][0] + 1}V{PAIRS[c['k']][1] + 1}",
                  "pair_idx": c["k"], "coupled_block": tuple(PAIRS[c["k"]]) in [tuple(bk) for bk in inst["blocks"]],
                  "W": c["W"], "cert": c["rep"]["cert"], "accepted": c["rep"]["accepted"],
                  "status": c["rep"]["status"], "kkt": c["rep"]["kkt"],
                  "n_edges": int(np.sum(c["E"] @ w > 0))} for c in cands]
    # ------------------------------------------------ theory checks (tree / cycle / bridges) per candidate graph
    th = {"rank_fail": 0, "bridge_exact_fail": 0, "cycle_interior_fail": 0, "cycle_capacity_binding": 0,
          "bridge_bound_fail": 0, "tree_nullity_fail": 0, "one_cycle_nullity_fail": 0, "max_bridge_exact": 0.0,
          "max_bound_excess": -np.inf, "n_bridges": 0, "n_cycle_edges": 0}
    for c in cands:
        ew = c["E"] @ w
        eq = c["E"] @ q
        act = np.where(ew > 0)[0]
        edges = [(int(e // D), int(e % D)) for e in act]
        st = gc.graph_stats(edges, D, D)
        cand_rows[c["k"]].update(V=st["V"], E=st["E"], k_comp=st["k"], nullity=st["nullity"])
        th["rank_fail"] += int(not (st["rank_signed"] == st["rank_theory"] == st["rank_unsigned"]
                                    and st["nullity"] == st["nullity_theory"]))
        coupled = cand_rows[c["k"]]["coupled_block"]
        if coupled and structure == "tree":
            th["tree_nullity_fail"] += int(st["nullity"] != 0)
        if coupled and structure == "one_cycle":
            th["one_cycle_nullity_fail"] += int(st["nullity"] > 1)
        Gk = G[c["rows"]]
        m = Gk @ q
        lo, hi = gc.mass_widths(c["E"][act], Gk, m, m, w)
        wid = hi - lo
        br = dict(gc.bridges(edges, D, D))
        nonbr = [e for e in range(len(edges)) if e not in br]
        interior = all(1e-12 < eq[act[e]] < ew[act[e]] - 1e-12 for e in nonbr)
        for e in range(len(edges)):
            if e in br:
                th["n_bridges"] += 1
                th["max_bridge_exact"] = max(th["max_bridge_exact"], float(wid[e]))
                th["bridge_exact_fail"] += int(wid[e] > THEORY_TOL)
            else:
                th["n_cycle_edges"] += 1
                if interior:
                    th["cycle_interior_fail"] += int(wid[e] <= THEORY_TOL)
                else:
                    th["cycle_capacity_binding"] += 1
        if c["rep"]["status"] == "ok":
            Lk, Uk = Lall[c["rows"]], Uall[c["rows"]]
            band_w = (c["hi"] - c["lo"])[act]
            comp = gc.components(2 * D, [(i, D + j) for i, j in edges])
            for e, side in br.items():
                i, _ = edges[e]
                cv = np.where(comp == comp[i])[0]
                other = [v for v in cv if v not in side]
                sl = lambda vs: float(sum(Uk[v] - Lk[v] for v in vs))  # noqa: E731
                bound = min(sl(side), sl(other) if other else np.inf, ew[act[e]])
                th["max_bound_excess"] = max(th["max_bound_excess"], float(band_w[e] - bound))
                th["bridge_bound_fail"] += int(band_w[e] > bound + THEORY_TOL)
    ceiling_violation = float(max(c["rep"]["cert"] for c in cands) - rep_all["cert"])
    meta = {"structure": structure, "seed": seed, "theory": th, "ceiling_excess": ceiling_violation,
            "infer_seconds": infer_s, "seconds": time.perf_counter() - t0, "selection": sel}
    return rows_out, cand_rows, meta


def summarize(df, structure=None):
    d = df if structure is None else df[df.structure == structure]
    s = {}
    for meth, g in d.groupby("method"):
        s[meth] = {"median_cert": float(g.cert.median()), "median_W": float(g.W.median()),
                   "mean_cert": float(g.cert.mean()), "mean_realized_gain": float(g.realized_gain.mean()),
                   "median_realized_gain": float(g.realized_gain.median()),
                   "degraded": int((g.realized_gain < -1e-8).sum()), "accepted": int(g.accepted.sum()), "n": len(g)}
    return s


def gate_selection(s):
    g = s["graph_aware"]

    def better(c):
        o = s[c]
        cert_up = g["median_cert"] - o["median_cert"] >= MIN_CERT_GAIN
        width_dn = (g["median_W"] <= (1 - WIDTH_RED) * o["median_W"]) and (g["median_cert"] >= o["median_cert"] -
                                                                           SAME_CERT_TOL)
        return {"cert_improvement": g["median_cert"] - o["median_cert"], "cert_ok": bool(cert_up),
                "width_ratio": g["median_W"] / o["median_W"] if o["median_W"] > 0 else np.nan,
                "width_ok": bool(width_dn), "ok": bool(cert_up or width_dn)}
    vf, vr = better("fixed"), better("random_locked")
    m = s["max_cert_only"]
    nl_cert = g["median_cert"] >= m["median_cert"] - SAME_CERT_TOL
    nl_w = g["median_W"] <= m["median_W"] + 1e-12
    return {"vs_fixed": vf, "vs_random": vr,
            "vs_max_cert_only": {"cert_diff": g["median_cert"] - m["median_cert"], "not_lose_cert": bool(nl_cert),
                                 "width_diff": g["median_W"] - m["median_W"], "not_lose_width": bool(nl_w),
                                 "ok": bool(nl_cert and nl_w)},
            "ok": bool(vf["ok"] and vr["ok"] and nl_cert and nl_w)}


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    seeds = cfg.get("seeds", SEEDS[:2] if smoke else SEEDS)
    n = int(cfg.get("n", 3000 if smoke else N))
    items = [(s, sd, n) for s in STRUCTURES for sd in seeds]
    jobio.stage(f"instances x{len(items)}")
    res = jobio.pmap(run_instance, items)
    rows = [r for rs, _, _ in res for r in rs]
    cand = [c for _, cs, _ in res for c in cs]
    metas = [m for _, _, m in res]
    df = pd.DataFrame(rows)
    df.to_csv(Path(out) / "graph_budget_results.csv", index=False)
    pd.DataFrame(cand).to_csv(Path(out) / "candidates.csv", index=False)
    jobio.stage("summary")
    th = {k: (sum(m["theory"][k] for m in metas) if "max" not in k else max(m["theory"][k] for m in metas))
          for k in metas[0]["theory"]}
    theory_ok = all(th[k] == 0 for k in ("rank_fail", "bridge_exact_fail", "cycle_interior_fail",
                                         "bridge_bound_fail", "tree_nullity_fail", "one_cycle_nullity_fail"))
    pooled = summarize(df)
    per = {s: summarize(df, s) for s in STRUCTURES}
    sel_gate = gate_selection(pooled)
    agree = df.pivot_table(index=["structure", "seed"], columns="method", values="pair_idx")
    viol = df.violation.dropna()
    witness = {"pooled": pooled, "per_structure": per, "gate_selection": sel_gate,
               "per_structure_gate": {s: gate_selection(per[s]) for s in STRUCTURES},
               "theory": th, "theory_ok": theory_ok,
               "all_moments_ceiling_max_excess_subset_over_all": float(max(m["ceiling_excess"] for m in metas)),
               "selection_agreement": {"graph_eq_maxcert": float((agree.graph_aware == agree.max_cert_only).mean()),
                                       "graph_eq_fixed": float((agree.graph_aware == agree.fixed).mean()),
                                       "graph_eq_random": float((agree.graph_aware == agree.random_locked).mean())},
               "graph_selected_coupled_block": float(pd.DataFrame(cand).merge(
                   df[df.method == "graph_aware"][["structure", "seed", "pair_idx"]],
                   on=["structure", "seed", "pair_idx"]).coupled_block.mean()),
               "max_certificate_violation_feasible": float(viol.max()) if len(viol) else None,
               "runtime_s": {"max_instance": max(m["seconds"] for m in metas),
                             "mean_instance": float(np.mean([m["seconds"] for m in metas]))},
               "design": {"pairs": PAIRS, "structures": STRUCTURES, "seeds": seeds, "n": n, "M": 32, "delta": DELTA,
                          "alpha": ALPHA, "random_lock": RANDOM_LOCK, "same_cert_tol": SAME_CERT_TOL}}
    jobio.dump(str(Path(out) / "witness_ablation.json"), witness)
    no_viol = (not len(viol)) or float(viol.max()) <= 1e-7
    criteria = {"theory_tree_cycle_correct": bool(theory_ok), "min_median_cert_gain": MIN_CERT_GAIN,
                "min_width_reduction": WIDTH_RED, "same_cert_tol": SAME_CERT_TOL,
                "graph_vs_fixed_ok": sel_gate["vs_fixed"]["ok"], "graph_vs_random_ok": sel_gate["vs_random"]["ok"],
                "graph_not_lose_to_max_cert_only": sel_gate["vs_max_cert_only"]["ok"],
                "no_certificate_violation": bool(no_viol)}
    passed = theory_ok and sel_gate["ok"] and no_viol
    evidence = {"pooled_medians": {m: {"cert": v["median_cert"], "W": v["median_W"]} for m, v in pooled.items()},
                "gate_selection": sel_gate, "theory": th, "selection_agreement": witness["selection_agreement"],
                "n_instances": len(items)}
    dec = ("K2 PASS: graph-aware witness selection beats fixed/random and does not lose to max-certificate-only."
           if passed else "K2 FAIL: graph selection does not meet the registry gate -> drop graph selection, "
           "re-evaluate novelty (K4/K5/K7 blocked).")
    if smoke:
        dec = "SMOKE run (2 seeds, n=3000): not a real gate. " + dec
    return {"status": "PASS" if passed else "FAIL", "criteria": criteria, "evidence": evidence, "decision": dec}


if __name__ == "__main__":
    jobio.run(main)
