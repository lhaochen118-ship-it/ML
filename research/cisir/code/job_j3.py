"""J3 | Mechanism against fair dictionary controls.
Registry: balanced mixed at n=512, 2048 plus shared/localized controls at n=2048; 12 seeds each; union elastic
net / global selection / group lasso, matched term budget; nuisance residual branch only if justified.
Gate: >= 10% relative excess-MSE improvement vs best fixed-basis control in mixed at one n AND paired CI of the
improvement > 0; no > 10% degradation in shared/localized relative to the best comparator; beat the
union-dictionary baseline or show a distinct verified complexity/interpretability advantage.
Outputs: mechanism.csv, model_card.md (+ j3_summary.json)."""
import os
import csv
import json
import time
import numpy as np
import jobio
import cisir_core as cc
import cisir_synth as cs
import cisir_baselines as cb
import cisir_prereg as pr

FIXED = ["fixed_pooled", "fixed_walsh", "fixed_local"]
UNION = ["union_enet", "union_enet_refit"]
GLASSO = ["group_lasso", "group_lasso_refit"]
COMPARATORS = FIXED + ["global_select"] + UNION + GLASSO          # budget-matched, non-oracle
REPORTED_ONLY = ["union_enet_refit_natural", "group_lasso_refit_natural", "cisir_raw", "oracle_pairs_local"]
METHODS = ["cisir"] + COMPARATORS + REPORTED_ONLY


def _choose(path, val_mse, feasible):
    best, bm = None, np.inf
    for pt in path:
        if not feasible(pt):
            continue
        m = val_mse(pt)
        if m < bm:
            best, bm = pt, m
    return best, bm


def run_item(item):
    regime, seed, n, n_perm, p, n_test = item
    G = pr.SYNTH["G"]
    d = cs.make_dataset(seed, regime, n, n_test=n_test, p=p, G=G)
    X, c, y, Xt, ct, st, yt = d["X"], d["c"], d["y"], d["Xt"], d["ct"], d["st"], d["yt"]
    pi = np.bincount(c, minlength=G) / n
    mu, sd = cc.standardizer(X)
    Xs, Xts = (X - mu) / sd, (Xt - mu) / sd
    mp, mt, lam = pr.BUDGET["max_pairs"], pr.BUDGET["max_terms"], pr.BUDGET["ridge_lambda_per_n"]
    I, J = cc.pair_index(p)
    pidx = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(I, J))}
    truth = set(d["pairs"])
    t_all = time.perf_counter()
    rng = np.random.default_rng(np.random.SeedSequence([seed, cs.REGIME_CODE[regime], n, 99]))
    cm = cc.calibration_moments(Xs, c, y, G, rng, n_perm, pr.CALIBRATION["discovery_fraction"])
    disc = cm["disc"]
    cal = ~disc
    t_shared = time.perf_counter() - t_all
    rows, preds = [], {}

    def model(sel, fams, rows_mask=None):
        m = cc.CISIRModel(p, G, pi, fams, sel, mu, sd, lam, True, {"seed": seed})
        if rows_mask is None:
            return m.fit(X, c, y)
        return m.fit(X[rows_mask], c[rows_mask], y[rows_mask])

    def record(name, pred, sel, t0, extra=None):
        found = {(int(I[q]), int(J[q])) for q, _, _ in sel}
        tp = len(found & truth)
        rows.append({"regime": regime, "n": n, "seed": seed, "method": name,
                     "excess_mse": float(np.mean((pred - st) ** 2)), "test_mse": float(np.mean((pred - yt) ** 2)),
                     "n_pairs": len(found), "terms": int(sum(len(a) for _, _, a in sel)),
                     "recall": tp / len(truth) if truth else None, "false_pairs": len(found - truth),
                     "f1": (2 * tp / (len(found) + len(truth))) if (found or truth) else 1.0,
                     "families": "|".join(sorted({f for _, f, _ in sel})),
                     "seconds": time.perf_counter() - t0, "extra": json.dumps(extra or {})})
        preds[name] = pred

    # --- CISIR (adaptive per pair, calibrated) and the fixed-basis controls on the same split/permutations
    sels = {}
    for name, fams in [("cisir", pr.BUDGET["families_adaptive"]), ("fixed_pooled", ["pooled"]),
                       ("fixed_walsh", ["walsh"]), ("fixed_local", ["local"])]:
        t0 = time.perf_counter()
        sel, info = cc.select_calibrated(cm, fams, pi, mp, mt, pr.CALIBRATION["alpha"])
        sels[name] = (sel, fams)
        m = model(sel, fams)
        record(name, m.predict(Xt, ct), sel, t0 - t_shared,
               {"n_nominated": info["n_nominated"], "n_confirmed": info["n_confirmed"], "global_p": info["global_p"]})
        if name == "cisir":
            card_model = m.to_dict()
    # --- global dictionary chosen by validation (one family for all pairs)
    t0 = time.perf_counter()
    val = {}
    for name in FIXED:
        sel, fams = sels[name]
        md = model(sel, fams, disc)
        val[name] = float(np.mean((y[cal] - md.predict(X[cal], c[cal])) ** 2))
    gbest = min(FIXED, key=lambda k: (val[k], FIXED.index(k)))
    record("global_select", preds[gbest], sels[gbest][0], t0, {"chosen": gbest, "val_mse": val})
    # --- raw (uncalibrated) CISIR, diagnostic
    t0 = time.perf_counter()
    sel = cc.raw_select(Xs, c, y, G, pr.BUDGET["families_adaptive"], pi, mp, mt)
    record("cisir_raw", model(sel, pr.BUDGET["families_adaptive"]).predict(Xt, ct), sel, t0)
    # --- oracle pairs (diagnostic only)
    t0 = time.perf_counter()
    sel = [(pidx[pq], "local", list(range(G))) for pq in sorted(truth)]
    record("oracle_pairs_local", model(sel, ["local"]).predict(Xt, ct), sel, t0)

    # --- union-dictionary elastic net
    t0 = time.perf_counter()
    ufam = ["walsh", "local"]
    bases = cc.bases_for(ufam, pi)
    sp_d = cb.AtomSpace(Xs[disc], c[disc], G, bases, ufam)
    sp_f = cb.AtomSpace(Xs, c, G, bases, ufam)
    l1 = pr.EN["l1_ratio"]
    path = cb.enet_path(sp_d, y[disc], l1, pr.EN["path_points"], pr.EN["path_ratio"], stop_terms=96)

    def en_val(pt):
        return float(np.mean((y[cal] - pt["b0"] - sp_d.columns(pt["ids"], Xs[cal], c[cal]) @ pt["coef"]) ** 2))
    t_path = time.perf_counter() - t0
    for budget in (True, False):
        t1 = time.perf_counter()
        feas = (lambda pt: bool(pt["ids"]) and cb._budget_ok(sp_d, pt["ids"], mt, mp)) if budget else \
            (lambda pt: bool(pt["ids"]))
        best, bm = _choose(path, en_val, feas)
        if best is None:
            ids, coef, b0, alpha = [], np.zeros(0), float(np.mean(y)), None
        else:
            alpha = best["alpha"]
            ids, coef, b0 = cb.enet_fit(sp_f, y, alpha, l1, best["ids"])
            while budget and ids and not cb._budget_ok(sp_f, ids, mt, mp):
                alpha *= 1.25
                ids, coef, b0 = cb.enet_fit(sp_f, y, alpha, l1, ids)
        sel = sp_f.selection_of(ids)
        extra = {"alpha": alpha, "val_mse": None if best is None else bm, "atoms": len(ids)}
        if budget:
            pred = b0 + (sp_f.columns(ids, Xts, ct) @ coef if ids else 0.0)
            record("union_enet", np.broadcast_to(pred, st.shape).astype(float), sel, t1 - t_path, extra)
            record("union_enet_refit", model(sel, ufam).predict(Xt, ct), sel, t0, extra)
        else:
            record("union_enet_refit_natural", model(sel, ufam).predict(Xt, ct), sel, t1 - t_path, extra)

    # --- group lasso over context coefficients (groups = pairs, local atoms)
    t0 = time.perf_counter()
    lb = {"local": cc.context_basis("local", pi)}
    gs_d = cb.AtomSpace(Xs[disc], c[disc], G, lb, ["local"])
    gs_f = cb.AtomSpace(Xs, c, G, lb, ["local"])
    gpath = cb.glasso_path(gs_d, y[disc], pr.GROUP_LASSO["path_points"], pr.GROUP_LASSO["path_ratio"], stop_groups=12)
    t_gpath = time.perf_counter() - t0
    max_groups = min(mp, mt // G)
    for budget in (True, False):
        t1 = time.perf_counter()
        feas = (lambda pt: bool(pt["groups"]) and len(pt["groups"]) <= max_groups) if budget else \
            (lambda pt: bool(pt["groups"]))
        best, bm = _choose(gpath, lambda pt: float(np.mean((y[cal] - cb.glasso_predict(gs_d, pt, Xs[cal], c[cal])) ** 2)),
                           feas)
        if best is None:
            fit = {"groups": [], "beta": {}, "b0": float(np.mean(y))}
            lamg = None
        else:
            lamg = best["lam"]
            gr, beta, b0 = cb.glasso_fit(gs_f, y, lamg, best["groups"])
            while budget and gr and len(gr) > max_groups:
                lamg *= 1.25
                gr, beta, b0 = cb.glasso_fit(gs_f, y, lamg, gr)
            fit = {"groups": gr, "beta": beta, "b0": b0}
        sel = [(q, "local", list(range(G))) for q in sorted(fit["groups"])]
        extra = {"lambda": lamg, "val_mse": None if best is None else bm, "groups": len(fit["groups"])}
        if budget:
            record("group_lasso", cb.glasso_predict(gs_f, fit, Xts, ct), sel, t1 - t_gpath, extra)
            record("group_lasso_refit", model(sel, ["local"]).predict(Xt, ct), sel, t0, extra)
        else:
            record("group_lasso_refit_natural", model(sel, ["local"]).predict(Xt, ct), sel, t1 - t_gpath, extra)
    for r in rows:
        r["dataset_sha256"] = cs.dataset_hash(d)
        r["split_sha256"] = jobio.sha256_of(np.packbits(disc).tobytes())
    return {"rows": rows, "cisir_model": card_model, "truth": [list(t) for t in sorted(truth)],
            "types": d["types"], "seconds": time.perf_counter() - t_all}


def paired_boot_ci(diff, n_boot=10000, seed=12345):
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), (n_boot, len(diff)))
    means = diff[idx].mean(1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def evaluate_gate(rows, cells):
    def per(regime, n, method):
        rs = sorted((r for r in rows if r["regime"] == regime and r["n"] == n and r["method"] == method),
                    key=lambda r: r["seed"])
        return np.array([r["excess_mse"] for r in rs]), np.array([r["terms"] for r in rs]), \
            np.array([r["false_pairs"] for r in rs])
    ev, mixed_ok_n = {}, []
    for regime, n in cells:
        e_c, t_c, f_c = per(regime, n, "cisir")
        means = {m: float(per(regime, n, m)[0].mean()) for m in METHODS}
        cell = {"means_excess_mse": means}
        if regime == "mixed":
            bf = min(FIXED, key=lambda m: means[m])
            e_b = per(regime, n, bf)[0]
            rel = 1 - means["cisir"] / means[bf]
            ci = paired_boot_ci(e_b - e_c)
            primary = bool(rel >= 0.10 and ci[0] > 0)
            ub = min(UNION, key=lambda m: means[m])
            e_u, t_u, f_u = per(regime, n, ub)
            ci_u = paired_boot_ci(e_u - e_c)
            beat_union = bool(ci_u[0] > 0)
            ci_terms = paired_boot_ci(t_u - t_c)
            complexity_adv = bool(means["cisir"] <= 1.10 * means[ub] and t_c.mean() <= 0.75 * t_u.mean()
                                  and ci_terms[0] > 0 and f_c.mean() <= f_u.mean())
            cell.update({"best_fixed": bf, "rel_improvement_vs_best_fixed": rel, "paired_ci_improvement": ci,
                         "primary_ok": primary, "best_union": ub, "paired_ci_vs_union": ci_u,
                         "beats_union": beat_union, "terms_cisir": float(t_c.mean()), "terms_union": float(t_u.mean()),
                         "paired_ci_terms_saved_vs_union": ci_terms, "false_pairs_cisir": float(f_c.mean()),
                         "false_pairs_union": float(f_u.mean()), "complexity_advantage": complexity_adv,
                         "union_criterion_ok": bool(beat_union or complexity_adv)})
            if primary:
                mixed_ok_n.append(n)
        else:
            bc = min(COMPARATORS, key=lambda m: means[m])
            degr = means["cisir"] / means[bc] - 1
            cell.update({"best_comparator": bc, "rel_degradation_vs_best_comparator": degr,
                         "no_large_degradation": bool(degr <= 0.10)})
        ev[f"{regime}_n{n}"] = cell
    mixed_cells = [k for k in ev if k.startswith("mixed")]
    primary = any(ev[k]["primary_ok"] for k in mixed_cells)
    union_ok = any(ev[k]["primary_ok"] and ev[k]["union_criterion_ok"] for k in mixed_cells)
    single = all(ev[k]["no_large_degradation"] for k in ev if not k.startswith("mixed"))
    return {"cells": ev, "primary_mixed_ok": primary, "primary_ok_at_n": mixed_ok_n,
            "single_family_no_degradation": single, "union_criterion_ok": union_ok,
            "pass": bool(primary and single and union_ok)}


def _check_deps(cfg):
    """J3 reads J0 (preregistration, scope) and J2 (locked calibration) outputs via cfg['deps_out']"""
    deps = cfg.get("deps_out") or {}
    need = ["cisir-J0", "cisir-J1", "cisir-J2"]
    miss = [k for k in need if k not in deps]
    if miss:
        return None, f"missing deps_out for {miss}"
    pre = json.load(open(os.path.join(deps["cisir-J0"], "preregistration.json")))
    if json.loads(json.dumps(pre.get("constants"))) != json.loads(json.dumps(pr.as_dict())):
        return None, "preregistered constants differ from code constants (cisir_prereg.py drifted)"
    calj = json.load(open(os.path.join(deps["cisir-J2"], "calibration.json")))
    c2 = calj["config"]
    if c2.get("n_perm") != pr.CALIBRATION["n_perm"] or c2.get("alpha") != pr.CALIBRATION["alpha"] or c2.get("smoke"):
        return None, "J2 calibration config is not the locked production one"
    return {"prereg_scope": pre.get("scope"), "prereg_sha256": jobio.sha256_of(pre),
            "j2_null_calibrated": calj["null_balanced"]["calibrated"]}, None


def model_card(summary, cfg_used, deps_info, example_model):
    g = summary["gate"]
    lines = ["# CISIR model card (J3, synthetic mechanism study)", "",
             "**Model.** Context-Indexed Sparse Interaction Routing: per pair (i,j) the context-indexed conditional",
             "moments M_ij,g are expanded in a library of context bases {Walsh (weighted QR), local one-hot}; each",
             "pair keeps the family and top-k atoms maximising the MDL-type gain; pairs are nominated on a",
             "discovery split and confirmed on a calibration split with a within-context permutation max-T test",
             f"(99 permutations, alpha {pr.CALIBRATION['alpha']}); budget <= {pr.BUDGET['max_pairs']} pairs / "
             f"{pr.BUDGET['max_terms']} atoms; ridge refit on standardized atoms with lambda/n = "
             f"{pr.BUDGET['ridge_lambda_per_n']}; unseen context -> pooled component.", "",
             "**Intended use / scope.** Tabular regression with a categorical context observed at train and inference.",
             "This card covers ONLY synthetic generator-matched regimes (Rademacher X independent of a balanced context,",
             "p=64, G=8); it is not evidence about real data, correlated features, imbalance or misspecification (J4/J5).", "",
             f"**Data.** cells {cfg_used['cells']}, seeds {cfg_used['seeds'][0]}..{cfg_used['seeds'][-1]}, test n "
             f"{cfg_used['n_test']}; noise sd 1; amplitudes 1/.8/.6.", "",
             "**Dependencies.** " + json.dumps(deps_info, default=str), "",
             "## Mean excess MSE (lower is better)", "",
             "| cell | " + " | ".join(METHODS) + " |", "|---|" + "---|" * len(METHODS)]
    for k, cell in g["cells"].items():
        lines.append(f"| {k} | " + " | ".join(f"{cell['means_excess_mse'][m]:.4f}" for m in METHODS) + " |")
    lines += ["", "## Gate", "", "```", json.dumps(g, indent=1, default=str), "```", "",
              "**Limitations.** Generator families coincide with the dictionary families (favourable to per-pair",
              "selection by construction); no additive nuisance in the generator, so the nuisance residual branch was",
              "not justified and not run; union-EN and group-lasso use one fixed l1_ratio / path and calibration-split",
              "selection of the penalty (no extra tuning); oracle rows are diagnostic only.", "",
              "## Example fitted CISIR model (first mixed seed, serialised schema)", "", "```json",
              json.dumps({k: example_model[k] for k in ("schema", "selection", "coef", "intercept", "lam_per_n",
                                                        "unseen_context")}, default=str)[:4000], "```"]
    return "\n".join(lines) + "\n"


def main(cfg, out):
    smoke = bool(cfg.get("smoke"))
    deps_info, err = _check_deps(cfg)
    if err and not smoke:
        return {"status": "BLOCKED", "criteria": {}, "evidence": {"reason": err}, "decision": "J3 BLOCKED: " + err}
    if err:
        deps_info = {"smoke_without_deps": err}
    seeds = pr.J3["seeds"]
    cells = [tuple(x) for x in pr.J3["cells"]]
    p, n_test, n_perm = pr.SYNTH["p"], pr.SYNTH["n_test"], pr.CALIBRATION["n_perm"]
    if smoke:
        seeds, p, n_test, n_perm = seeds[:2], 24, 512, 19
        cells = [("mixed", 256), ("mixed", 512), ("shared", 512), ("localized", 512)]
    items = [(r, s, n, n_perm, p, n_test) for (r, n) in cells for s in seeds]
    items.sort(key=lambda it: -it[2])                 # big n first: better pool load balance
    jobio.stage(f"cells x seeds = {len(items)} items (pmap)")
    res = jobio.pmap(run_item, items)
    rows = [r for x in res for r in x["rows"]]
    rows.sort(key=lambda r: (r["regime"], r["n"], r["seed"], METHODS.index(r["method"])))
    with open(os.path.join(out, "mechanism.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    jobio.stage("gate")
    gate = evaluate_gate(rows, cells)
    summary = {"gate": gate, "config": {"cells": cells, "seeds": seeds, "p": p, "n_test": n_test, "n_perm": n_perm,
                                        "smoke": smoke, "methods": METHODS, "comparators": COMPARATORS},
               "item_seconds": {f"{it[0]}_{it[2]}_{it[1]}": x["seconds"] for it, x in zip(items, res)},
               "truth": {f"{it[0]}_{it[2]}_{it[1]}": {"pairs": x["truth"], "types": x["types"]}
                         for it, x in zip(items, res)}, "deps": deps_info,
               "nuisance_residual_branch": "not run: generator has no additive nuisance (not justified)"}
    jobio.dump(os.path.join(out, "j3_summary.json"), summary)
    ex = next(x["cisir_model"] for it, x in zip(items, res) if it[0] == "mixed")
    with open(os.path.join(out, "model_card.md"), "w") as f:
        f.write(model_card(summary, summary["config"], deps_info, ex))
    status = "PASS" if gate["pass"] else "FAIL"
    return {"status": status,
            "criteria": {"min_rel_improvement_vs_best_fixed_mixed_one_n": 0.10, "paired_ci_lower": "> 0",
                         "max_rel_degradation_shared_localized_vs_best_comparator": 0.10,
                         "union": "paired CI vs best union-EN variant > 0, or verified complexity advantage "
                                  "(excess <= 1.10x union, terms <= 0.75x with CI > 0, false pairs not higher)"},
            "evidence": {"primary_mixed_ok": gate["primary_mixed_ok"], "primary_ok_at_n": gate["primary_ok_at_n"],
                         "single_family_no_degradation": gate["single_family_no_degradation"],
                         "union_criterion_ok": gate["union_criterion_ok"],
                         "cells": {k: {kk: v for kk, v in c.items() if kk != "means_excess_mse"}
                                   for k, c in gate["cells"].items()},
                         "smoke": smoke},
            "decision": ("J3 PASS: mechanism supported against fair dictionary controls in synthetic regimes; J4 and "
                         "(J0 PASS) J5 eligible" if status == "PASS" else
                         "J3 FAIL: STOP J4/J5/J7; preserve negative result (see j3_summary.json)")}
