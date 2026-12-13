"""D3 — high-dimensional pair testing and FDR (p = 20, 50, 100; q = 0.05, 0.10).
Modes per replicate:
  oracle      : conditioning set = Pa(Y); family = all pairs in Pa(Y); DSI-flex (BH, BY) + OLS-pairwise HC3 (BH, BY)
  screened    : needs only the descendant set (temporal order). 30% screening split: LightGBM gain on non-descendants,
                keep vars with >= 2% of total gain (cap 16). 70% test split: conditioning set = ALL non-descendants
                (E[Y|ND] = m_Y), family = pairs among screened vars; DSI-flex (BH, BY)
  knockoff_all: Diamond-style Gaussian-knockoff pair filter over ALL p variables (includes descendants of Y)
  knockoff_nd : same filter over non-descendants only
Usage: python DICE_Causal/scripts/d3_run.py --p 20 --regime sparse_direct --reps 50 --out DICE_Causal/outputs/D3"""
import argparse, itertools, os, sys, time, json
import numpy as np, pandas as pd
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
from dice_causal.estimator import DSITester, ols_pairwise_pvalues, configure
from dice_causal.knockoff_pairs import knockoff_pairs
from dice_causal.learners import fit_lgbm, BATCH_LOG
from dice_causal import scm_hd as H
from common.runmeta import RunRecorder

QS = (0.05, 0.10); BASE = 20261214


def bh(p, q, by=False):
    p = np.asarray(p); m = len(p)
    if m == 0: return np.zeros(0, bool)
    c = q / (np.sum(1 / np.arange(1, m + 1)) if by else 1.0)
    o = np.argsort(p); ok = p[o] <= c * np.arange(1, m + 1) / m
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    rej = np.zeros(m, bool); rej[o[:k]] = True; return rej


def one(args):
    p, regime, rep, n, learner, modes, preset = args
    kw = configure(preset)
    if learner:
        kw["learner"] = learner
    learner = kw["learner"]
    seed = BASE + 100000 * [20, 50, 100].index(p) + 10000 * (regime == "sparse_direct") + rep
    X, y = H.generate(p, regime, n, seed); L = H.layout(p); rows = []; t0 = time.time()

    def record(mode, method, pairs, pvals=None, rejsets=None):
        for q in QS:
            for proc in (["BH", "BY"] if pvals is not None else ["knockoff+"]):
                rej = bh(pvals, q, proc == "BY") if pvals is not None else np.array([tuple(pr) in rejsets[q] for pr in pairs])
                lab = [H.label(p, regime, pr) for pr in pairs]
                rows.append(dict(p=p, regime=regime, rep=rep, mode=mode, method=method, proc=proc, q=q, family=len(pairs),
                                 R=int(rej.sum()), V=int(sum(r and l != "direct" for r, l in zip(rej, lab))),
                                 TP=int(sum(r and l == "direct" for r, l in zip(rej, lab))), n_direct=len(H.direct_pairs(p, regime)),
                                 rej_transitive=int(sum(r and l == "transitive" for r, l in zip(rej, lab))),
                                 rej_descendant=int(sum(r and l in ("descendant", "descendant_trap") for r, l in zip(rej, lab))),
                                 null_rate_at_05=float(np.mean([pv < 0.05 for pv, l in zip(pvals, lab) if l != "direct"])) if pvals is not None and any(l != "direct" for l in lab) else np.nan,
                                 sec=round(time.time() - t0, 1), learner=learner))

    if "oracle" in modes:
        S = L["parents"]; pairs = list(itertools.combinations(S, 2)); t = DSITester(X, y, S, seed=seed, **kw)
        record("oracle", f"dsi_flex_{learner}", pairs, [t.test(*pr)["p"] for pr in pairs])
        if learner.startswith("lgbm"):
            ols = ols_pairwise_pvalues(X, y, S, pairs); record("oracle", "ols_pairwise_hc3", pairs, [ols[pr] for pr in pairs])
    if "screened" in modes:
        rng = np.random.default_rng(seed); perm = rng.permutation(n); scr, te = perm[: int(0.3 * n)], perm[int(0.3 * n):]
        ND = L["non_descendants"]; m = fit_lgbm(X[scr][:, ND], y[scr], seed)
        g = m.booster_.feature_importance("gain"); g = g / g.sum(); keep = [ND[k] for k in np.argsort(-g)[:16] if g[k] >= 0.02]
        pairs = list(itertools.combinations(sorted(keep), 2)); t = DSITester(X[te], y[te], ND, seed=seed, **kw)
        missed = sorted(set(L["parents"]) - set(keep))
        record("screened", f"dsi_flex_{learner}", pairs, [t.test(*pr)["p"] for pr in pairs])
        rows[-1]["screen_missed_parents"] = len(missed); rows[-1]["screen_size"] = len(keep)
    if "knockoff" in modes and learner.startswith("lgbm"):
        for mode, cols in (("knockoff_all", list(range(p))), ("knockoff_nd", L["non_descendants"])):
            sel, pairs_loc, _ = knockoff_pairs(X, y, cols, QS, seed)
            pairs = [(cols[i], cols[j]) for i, j in pairs_loc]
            record(mode, "diamond_style_knockoff", pairs, rejsets=sel)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, required=True); ap.add_argument("--regime", required=True, choices=["null_only", "sparse_direct"])
    ap.add_argument("--reps", type=int, default=50); ap.add_argument("--rep0", type=int, default=0); ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--learner", default=None); ap.add_argument("--preset", default="rev2", choices=["v1", "rev2"]); ap.add_argument("--modes", default="oracle,screened")  # knockoff mode: see outputs/D3/naive_knockoff_note.md
    ap.add_argument("--procs", type=int, default=os.cpu_count()); ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs", "D3"))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); tag = f"p{a.p}_{a.regime}_{a.learner or a.preset}_r{a.rep0}"
    with RunRecorder(f"D3_{tag}", a.out, seed=BASE, extra=dict(vars(a))) as rec:
        jobs = [(a.p, a.regime, r, a.n, a.learner, a.modes.split(","), a.preset) for r in range(a.rep0, a.rep0 + a.reps)]
        rows = []; t0 = time.time()
        if a.procs > 1:
            with Pool(a.procs) as pool:
                for i, rr in enumerate(pool.imap_unordered(one, jobs)):
                    rows += rr; print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        else:
            for i, j in enumerate(jobs):
                rows += one(j); print(f"{i + 1}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(a.out, f"d3_raw_{tag}.csv"), index=False)
        if BATCH_LOG:
            rec.extra["batch_sizes_used"] = sorted({b["batch"] for b in BATCH_LOG}); rec.extra["batch_device"] = BATCH_LOG[0]["device"]
            json.dump(BATCH_LOG, open(os.path.join(a.out, f"batch_log_{tag}.json"), "w"))


if __name__ == "__main__":
    main()
