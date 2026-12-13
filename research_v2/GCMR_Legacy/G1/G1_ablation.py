"""G1: GCMR graph-witness ablation and label-flip / prior-shift falsification (Wave 1, CPU only).

Config and pre-registered gate: G1_config.json.  Reuses the unmodified V3.1 `repair` (G0/legacy/pilot.py)
and the G0 baselines (BBSE, EM, certificate, worst-case Brier).
Run from research_v2/GCMR_Legacy/G1:   OMP_NUM_THREADS=1 python3 G1_ablation.py --workers 4 --out results
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse, itertools, json, sys, time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "G0"))
import G0_audit as G0  # noqa: E402  (also puts legacy/ on sys.path)
from pilot import repair  # noqa: E402

NF, NB_ = 4, 3
CELLS = np.indices((NB_,) * NF).reshape(NF, -1).T          # 81 x 4 bin codes
NC = len(CELLS)
PAIRS = list(itertools.combinations(range(NF), 2))
MU1 = np.array([.6, .4, .5, .3])
NS = NT = 12000; DELTA = .05
CUTS = np.array([-0.4307, 0.4307])                          # N(0,1) tertiles
M_FAMILY = 2 * NF * NB_                                     # 12 masks x 2 classes
EPS = 2 * np.sqrt(np.log(4 * M_FAMILY / DELTA) / (2 * NS))  # NS == NT
SCEN = ["no_shift", "coupling_shift", "partial_shift", "prior_shift", "label_flip"]


def rand_corr(rng):
    L = rng.normal(size=(NF, 2)) * 0.9
    S = L @ L.T + 0.5 * np.eye(NF); d = np.sqrt(np.diag(S))
    return S / np.outer(d, d)


def cell_law(mu1, R, prior1, rng, ndraw=400_000):
    law = np.zeros((2, NC))
    for y, mu, pr in [(0, -mu1, 1 - prior1), (1, mu1, prior1)]:
        Z = mu + rng.normal(size=(ndraw, NF)) @ np.linalg.cholesky(R[y]).T
        codes = np.digitize(Z, CUTS)
        idx = np.ravel_multi_index(codes.T, (NB_,) * NF)
        law[y] = pr * np.bincount(idx, minlength=NC) / ndraw
    return law


def masks(features):
    return np.array([(CELLS[:, f] == k).astype(float) for f in features for k in range(NB_)])


def bounds(A, w, cal):
    pos = A @ cal[1] / NS; neg = A @ cal[0] / NS; mass = A @ w
    L = np.maximum.reduce([np.zeros_like(pos), pos - EPS, mass - neg - EPS])
    U = np.minimum.reduce([mass, pos + EPS, mass - neg + EPS])
    return L, U


def graph_width(pair, w, cal):
    """Sum over bipartite edges (bin of X_a, bin of X_b) of the LP interval width of the edge's positive mass."""
    a, b = pair
    E = [(k, l) for k in range(NB_) for l in range(NB_)]
    we = np.array([w[(CELLS[:, a] == k) & (CELLS[:, b] == l)].sum() for k, l in E])
    keep = we > 0; E = [e for e, kp in zip(E, keep) if kp]; we = we[keep]
    La, Ua = bounds(masks([a]), w, cal); Lb, Ub = bounds(masks([b]), w, cal)
    if np.any(La > Ua + 1e-12) or np.any(Lb > Ub + 1e-12):
        return np.nan
    B = np.array([[1.0 if e[0] == k else 0.0 for e in E] for k in range(NB_)] + [[1.0 if e[1] == l else 0.0 for e in E] for l in range(NB_)])
    Lv = np.r_[La, Lb]; Uv = np.r_[Ua, Ub]; Cm = np.r_[B, -B]; dv = np.r_[Uv, -Lv]; bnd = list(zip(np.zeros(len(we)), we))
    W = 0.0
    for e in range(len(E)):
        c = np.zeros(len(E)); c[e] = 1
        lo = linprog(c, A_ub=Cm, b_ub=dv, bounds=bnd, method="highs"); hi = linprog(-c, A_ub=Cm, b_ub=dv, bounds=bnd, method="highs")
        if not (lo.success and hi.success):
            return np.nan
        W += -hi.fun - lo.fun
    return float(W)


def gcmr(features, w, b, cal):
    A = masks(features); L, U = bounds(A, w, cal)
    p, cert, st = repair(w, b, A, L, U)
    if cert < 1e-8:
        p = b.copy(); cert = 0.0
    return p, cert, st, A, L, U


def make_laws(scenario, seed):
    rng = np.random.default_rng(seed)
    Rs = [rand_corr(rng), rand_corr(rng)]
    source = cell_law(MU1, Rs, .5, rng)
    if scenario == "no_shift":
        target = source.copy()
    elif scenario in ("coupling_shift", "partial_shift"):
        mu_t = MU1.copy()
        if scenario == "partial_shift":
            mu_t[2] = 0.0
        target = cell_law(mu_t, [rand_corr(rng), rand_corr(rng)], .5, rng)
    elif scenario == "prior_shift":
        target = cell_law(MU1, Rs, .25, rng)
    else:  # label_flip
        target = source[::-1].copy()
    return source, target, rng


def one_run(args):
    scenario, seed = args
    source, target, rng = make_laws(scenario, 10_000 + seed)
    train = rng.multinomial(NS, source.ravel()).reshape(2, NC).astype(float)
    cal = rng.multinomial(NS, source.ravel()).reshape(2, NC).astype(float)
    test = rng.multinomial(NT, target.ravel()).reshape(2, NC).astype(float)
    w = test.sum(0) / NT; q = test[1] / NT
    b = (train[1] + 1) / (train.sum(0) + 2)
    # Naive Bayes
    nb_post = []
    for y in (0, 1):
        lik = np.ones(NC) * (train[y].sum() + 1) / (train.sum() + 2)
        for f in range(NF):
            cnt = np.array([train[y][CELLS[:, f] == k].sum() for k in range(NB_)]) + 1
            lik = lik * (cnt / cnt.sum())[CELLS[:, f]]
        nb_post.append(lik)
    nb = nb_post[1] / (nb_post[0] + nb_post[1])
    pi_s = float(train[1].sum() / train.sum())
    bbse, _ = G0.bbse(b, cal, w, pi_s)
    em, _ = G0.em_prior(b, w, pi_s)
    allf = list(range(NF))
    A_all = masks(allf); L_all, U_all = bounds(A_all, w, cal)
    flag_infeasible = bool(np.any(L_all > U_all + 1e-12))
    if not flag_infeasible:
        C = np.r_[A_all, -A_all]; d = np.r_[U_all, -L_all]
        flag_infeasible = not linprog(np.zeros(NC), A_ub=C, b_ub=d, bounds=list(zip(np.zeros(NC), w)), method="highs").success
    maxent, _, _ = repair(w, b, A_all, L_all, U_all, np.full_like(b, .5))
    widths, fits = {}, {}
    for pr in PAIRS:
        widths[pr] = graph_width(pr, w, cal)
        fits[pr] = gcmr(list(pr), w, b, cal)
    finite = [pr for pr in PAIRS if np.isfinite(widths[pr])]
    graph_pick = min(finite, key=lambda pr: (round(widths[pr], 12), -fits[pr][1])) if finite else PAIRS[0]
    maxcert_pick = max(PAIRS, key=lambda pr: fits[pr][1])
    rand_pick = PAIRS[np.random.default_rng(777 + seed).integers(len(PAIRS))]
    valid = [f for f in allf if not (scenario == "partial_shift" and f == 2)]
    methods = {
        "source": (b, 0.0, None, None), "naive_bayes": (nb, 0.0, None, None), "BBSE": (bbse, 0.0, None, None),
        "EM_prior": (em, 0.0, None, None), "max_entropy_all": (maxent, 0.0, None, None),
        "GCMR_all": gcmr(allf, w, b, cal)[:2] + (allf, None),
        "GCMR_graph": fits[graph_pick][:2] + (list(graph_pick), widths[graph_pick]),
        "GCMR_fixed": fits[(0, 1)][:2] + ([0, 1], widths[(0, 1)]),
        "GCMR_random": fits[rand_pick][:2] + (list(rand_pick), widths[rand_pick]),
        "GCMR_maxcert": fits[maxcert_pick][:2] + (list(maxcert_pick), widths[maxcert_pick]),
        "GCMR_misspec_pair": fits[(2, 3)][:2] + ([2, 3], widths[(2, 3)]),
        "GCMR_oracle_valid": gcmr(valid, w, b, cal)[:2] + (valid, None),
    }
    base = G0.brier_from_counts(test, b); rows = []
    for name, (pred, cert, feats, W) in methods.items():
        br = G0.brier_from_counts(test, pred)
        feas = np.nan
        if feats is not None:
            A = masks(feats); L, U = bounds(A, w, cal); feas = bool(np.all(A @ q >= L - 1e-8) and np.all(A @ q <= U + 1e-8))
        rows.append(dict(scenario=scenario, seed=seed, method=name, brier=br, gain=base - br, certificate=cert,
                         features="+".join(f"X{f + 1}" for f in feats) if feats is not None else "", width=W, labels_feasible=feas,
                         xonly_infeasible_flag=flag_infeasible, target_prior=float(q.sum())))
    return rows


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); return x.mean() - h, x.mean() + h


def evaluate(df, out):
    summ = df.groupby(["scenario", "method"]).agg(
        brier=("brier", "mean"), gain=("gain", "mean"), harmed=("gain", lambda g: int((g < -1e-8).sum())),
        median_cert=("certificate", "median"), median_width=("width", "median"), deployed=("certificate", lambda c: int((c > 0).sum())),
        labels_feasible=("labels_feasible", "mean"), xonly_flag_rate=("xonly_infeasible_flag", "mean"), n=("seed", "count")).reset_index()
    summ.to_csv(out / "G1_summary.csv", index=False)
    piv = df.pivot_table(index=["scenario", "seed"], columns="method", values="brier")
    h2h = []
    for sc in SCEN:
        s = piv.loc[sc]
        for m in ["source", "naive_bayes", "max_entropy_all", "BBSE", "EM_prior", "GCMR_all", "GCMR_fixed", "GCMR_random", "GCMR_maxcert", "GCMR_oracle_valid"]:
            d = s["GCMR_graph"] - s[m]; lo, hi = ci(d)
            h2h.append(dict(scenario=sc, baseline=m, mean_diff_graph_minus_baseline=d.mean(), ci95_lo=lo, ci95_hi=hi, graph_better_runs=int((d < -1e-12).sum())))
    h2h = pd.DataFrame(h2h); h2h.to_csv(out / "G1_head_to_head.csv", index=False)
    # Pre-registered gate
    S = summ.set_index(["scenario", "method"])
    A_detail = {}
    for sc in ["coupling_shift", "partial_shift"]:
        g = S.loc[(sc, "GCMR_graph")]; ok_vs = {}
        for m in ["GCMR_fixed", "GCMR_random"]:
            o = S.loc[(sc, m)]
            ok_vs[m] = bool(g.median_cert - o.median_cert >= 0.005 or (o.median_width > 0 and g.median_width <= 0.8 * o.median_width))
        mc = S.loc[(sc, "GCMR_maxcert")]
        not_worse_maxcert = bool(g.median_cert >= mc.median_cert - 1e-12 or g.brier <= mc.brier + 1e-12)
        A_detail[sc] = dict(beats_fixed=ok_vs["GCMR_fixed"], beats_random=ok_vs["GCMR_random"], not_worse_than_maxcert=not_worse_maxcert,
                            graph=dict(median_cert=g.median_cert, median_width=g.median_width, brier=g.brier),
                            fixed=dict(median_cert=S.loc[(sc, "GCMR_fixed")].median_cert, median_width=S.loc[(sc, "GCMR_fixed")].median_width),
                            random=dict(median_cert=S.loc[(sc, "GCMR_random")].median_cert, median_width=S.loc[(sc, "GCMR_random")].median_width),
                            maxcert=dict(median_cert=mc.median_cert, brier=mc.brier))
    A = all(v["beats_fixed"] and v["beats_random"] and v["not_worse_than_maxcert"] for v in A_detail.values())
    hc = h2h[h2h.scenario == "coupling_shift"].set_index("baseline")
    B_detail = {m: dict(diff=float(hc.loc[m, "mean_diff_graph_minus_baseline"]), ci=[float(hc.loc[m, "ci95_lo"]), float(hc.loc[m, "ci95_hi"])])
                for m in ["naive_bayes", "max_entropy_all", "BBSE", "EM_prior"]}
    B = all(v["ci"][1] < 0 for v in B_detail.values())
    gate = dict(A_graph_selection=A, A_detail=A_detail, B_beyond_simple_baselines=B, B_detail_coupling_shift=B_detail,
                decision="RETAIN" if (A and B) else "NO_GO")
    (out / "G1_gate.json").write_text(json.dumps(gate, indent=2, default=float))
    return summ, h2h, gate


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--out", default="results"); a = ap.parse_args()
    out = HERE / a.out; out.mkdir(exist_ok=True); t0 = time.time()
    jobs = [(s, k) for s in SCEN for k in range(a.seeds)]
    with Pool(a.workers) as pool:
        rows = [r for rs in pool.imap_unordered(one_run, jobs, chunksize=2) for r in rs]
    df = pd.DataFrame(rows).sort_values(["scenario", "seed", "method"]); df.to_csv(out / "G1_raw.csv", index=False)
    summ, h2h, gate = evaluate(df, out)
    (out / "G1_run_meta.json").write_text(json.dumps({"wall_sec": time.time() - t0, "runs": len(jobs), "eps": EPS}, indent=2))
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string(index=False)); print(json.dumps({k: gate[k] for k in ["A_graph_selection", "B_beyond_simple_baselines", "decision"]}))


if __name__ == "__main__":
    main()
