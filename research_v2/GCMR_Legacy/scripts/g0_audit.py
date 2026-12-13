"""G0 — GCMR legacy baseline/metric audit. Re-runs the V3.1 pilot code unchanged (imported), then adds:
oracle Bayes Brier, EM prior-adjusted source (Saerens et al. 2002), paired seed-level CIs vs GCMR."""
import sys, os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "legacy_v3"))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import pilot as P
from common.runmeta import RunRecorder

def em_prior(b, w, prior_src=0.5, iters=200):
    # Saerens EM: adjust posteriors b(x) for unknown target prior using target X counts w.
    pi = prior_src
    for _ in range(iters):
        num = pi / prior_src * b; den = num + (1 - pi) / (1 - prior_src) * (1 - b)
        post = num / den; pi = float(w @ post)
    return post, pi

def main(out):
    os.makedirs(out, exist_ok=True)
    with RunRecorder("G0", out, seed=3400):
        rows = []
        for scenario in ['iid', 'coupling_shift', 'mild_moment_shift', 'label_flip']:
            for seed in P.SEEDS:
                rng = np.random.default_rng(seed + 3400); source = P.law(rng); target = P.law(rng)
                if scenario == 'iid': target = source.copy()
                if scenario == 'mild_moment_shift': target = .9 * target + .1 * target[::-1]
                if scenario == 'label_flip': target = target[::-1].copy()
                train = P.sample(source, P.NS, rng); cal = P.sample(source, P.NS, rng); test = P.sample(target, P.NT, rng)
                w = test.sum(0).ravel() / P.NT; q = test[1].ravel() / P.NT
                b = ((train[1] + 1) / (train.sum(0) + 2)).ravel()
                c = train + 1; prior = c.sum((1, 2)) / c.sum()
                nb = np.stack([prior[k] * np.outer(c[k].sum(1) / c[k].sum(), c[k].sum(0) / c[k].sum()) for k in (0, 1)]); nb = (nb[1] / nb.sum(0)).ravel()
                A, L, U, eps = P.matrices(w, cal); p, cert, st = P.repair(w, b, A, L, U)
                if cert < 1e-8: p = b.copy()
                center, _, _ = P.repair(w, b, A, L, U, np.full_like(b, .5))
                em, pi_hat = em_prior(b, w)
                tl = target.reshape(2, -1); oracle = np.divide(tl[1], tl.sum(0), out=np.full(tl.shape[1], .5), where=tl.sum(0) > 0)
                risk = lambda pr: float(w @ (pr * pr) + q @ (1 - 2 * pr))
                for name, pr in dict(source=b, naive_bayes=nb, GCMR=p, constraint_center_aka_max_entropy_brier=center, em_prior_adjusted=em, oracle_bayes=oracle).items():
                    rows.append(dict(scenario=scenario, seed=seed, method=name, brier=risk(pr)))
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "G0_raw.csv"), index=False)
        piv = df.pivot_table(index=["scenario", "seed"], columns="method", values="brier")
        rec = []
        for sc, g in piv.groupby(level=0):
            for m in g.columns:
                d = g[m] - g["GCMR"]  # negative = better than GCMR
                se = d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
                rec.append(dict(scenario=sc, method=m, mean_brier=g[m].mean(), diff_vs_GCMR=d.mean(), ci95_lo=d.mean() - 2.201 * se, ci95_hi=d.mean() + 2.201 * se, n_seeds=len(d)))
        pd.DataFrame(rec).to_csv(os.path.join(out, "G0_baseline_reconciliation.csv"), index=False)
        print(pd.DataFrame(rec).round(4).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "outputs", "G0"))
