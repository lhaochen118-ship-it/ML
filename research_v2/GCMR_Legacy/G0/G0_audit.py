"""G0 — GCMR targeted baseline and metric audit (Wave 0, CPU only).

Reuses the *unmodified* V3.1 pilot functions (legacy/pilot.py) and adds:
  * an independent Brier recomputation from raw target counts,
  * worst-case Brier of every predictor over GCMR's own feasible set (LP),
  * 10-bin ECE and excess Brier over the per-cell target oracle,
  * label-shift baselines BBSE and EM (Saerens et al. 2002),
  * the original 12 seeds plus 100 untouched seeds (3400+1000..1099) for CIs.

Run:  python3 G0_audit.py --out results
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "legacy"))
import pilot as P  # noqa: E402  (legacy V3.1 code, unmodified)


def brier_from_counts(test, pred):
    """E[(p-Y)^2] over the target sample, computed directly from cell counts."""
    n1, n0 = test[1].ravel(), test[0].ravel()
    return float((n1 * (1 - pred) ** 2 + n0 * pred ** 2).sum() / test.sum())


def worst_case_brier(w, pred, A, L, U):
    """max_q sum_c w_c p_c^2 + q_c (1 - 2 p_c)  s.t. 0<=q<=w, L<=Aq<=U  (+E[Y^2] const handled)."""
    keep = w > 0
    ww, pp, a = w[keep], pred[keep], A[:, keep]
    if np.any(L > U + 1e-10):
        return np.nan
    C = np.r_[a, -a]; d = np.r_[U, -L]
    r = linprog(-(1 - 2 * pp), A_ub=C, b_ub=d, bounds=list(zip(np.zeros(len(ww)), ww)), method="highs")
    if not r.success:
        return np.nan
    return float(ww @ (pp * pp) - r.fun)


def ece(test, pred, bins=10):
    n = test.sum(0).ravel(); n1 = test[1].ravel(); tot = n.sum(); e = 0.0
    idx = np.minimum((pred * bins).astype(int), bins - 1)
    for k in range(bins):
        m = idx == k
        if n[m].sum() > 0:
            e += n[m].sum() / tot * abs((n[m] * pred[m]).sum() / n[m].sum() - n1[m].sum() / n[m].sum())
    return float(e)


def reweight(b, pi_t, pi_s=0.5):
    num = b * pi_t / pi_s
    return num / (num + (1 - b) * (1 - pi_t) / (1 - pi_s))


def bbse(b, cal, w, pi_s):
    """Black-box shift estimation with hard source classifier 1[b>0.5]."""
    h = (b > 0.5).astype(float)
    n0, n1 = cal[0].ravel(), cal[1].ravel(); n = cal.sum()
    Cmat = np.array([[((1 - h) * n0).sum(), ((1 - h) * n1).sum()], [(h * n0).sum(), (h * n1).sum()]]) / n
    mu = np.array([(w * (1 - h)).sum(), (w * h).sum()])
    try:
        wt = np.linalg.solve(Cmat, mu) / np.array([1 - pi_s, pi_s])
    except np.linalg.LinAlgError:
        return b.copy(), np.nan
    wt = np.clip(wt, 0, None)
    pi_t = float(np.clip(wt[1] * pi_s / (wt[0] * (1 - pi_s) + wt[1] * pi_s), 1e-3, 1 - 1e-3))
    return reweight(b, pi_t, pi_s), pi_t


def em_prior(b, w, pi_s, iters=200):
    pi = pi_s
    for _ in range(iters):
        p = reweight(b, pi, pi_s); new = float(w @ p)
        if abs(new - pi) < 1e-10:
            break
        pi = new
    return reweight(b, pi, pi_s), pi


def one_run(scenario, seed):
    rng = np.random.default_rng(seed + 3400)
    source = P.law(rng); target = P.law(rng)
    if scenario == "iid": target = source.copy()
    if scenario == "mild_moment_shift": target = .9 * target + .1 * target[::-1]
    if scenario == "label_flip": target = target[::-1].copy()
    train = P.sample(source, P.NS, rng); cal = P.sample(source, P.NS, rng); test = P.sample(target, P.NT, rng)
    w = test.sum(0).ravel() / P.NT; q = test[1].ravel() / P.NT
    b = ((train[1] + 1) / (train.sum(0) + 2)).ravel()
    c = train + 1; prior = c.sum((1, 2)) / c.sum()
    nb = np.stack([prior[k] * np.outer(c[k].sum(1) / c[k].sum(), c[k].sum(0) / c[k].sum()) for k in (0, 1)]); nb = (nb[1] / nb.sum(0)).ravel()
    A, L, U, eps = P.matrices(w, cal); A1, L1, U1, _ = P.matrices(w, cal, "one")
    p, cert, st = P.repair(w, b, A, L, U)
    if cert < 1e-8: p = b.copy(); cert = 0.
    one, cert1, s1 = P.repair(w, b, A1, L1, U1)
    if cert1 < 1e-8: one = b.copy(); cert1 = 0.
    center, _, sc = P.repair(w, b, A, L, U, np.full_like(b, .5))
    pi_s = float(train[1].sum() / train.sum())
    bb, pi_bbse = bbse(b, cal, w, pi_s)
    em, pi_em = em_prior(b, w, pi_s)
    cmx = certificate(w, b, center, A, L, U); cnb = certificate(w, b, nb, A, L, U)
    cert_mx = center if cmx > 1e-8 else b.copy(); cert_nb = nb if cnb > 1e-8 else b.copy()
    oracle = np.where(w > 0, q / np.where(w > 0, w, 1), b)
    methods = {"source": (b, 0., "ok"), "naive_bayes": (nb, 0., "ok"), "one_view": (one, cert1, s1),
               "max_entropy_brier": (center, 0., sc), "GCMR": (p, cert, st),
               "BBSE": (bb, 0., "ok"),
               "certified_max_entropy": (cert_mx, max(cmx, 0.) if cmx > 1e-8 else 0., "ok"),
               "certified_naive_bayes": (cert_nb, max(cnb, 0.) if cnb > 1e-8 else 0., "ok"), "EM_prior": (em, 0., "ok"), "cell_oracle_REFERENCE": (oracle, 0., "ok")}
    feasible = bool(np.all(A @ q >= L - 1e-8) and np.all(A @ q <= U + 1e-8))
    base = brier_from_counts(test, b); rows = []
    for name, (pred, cr, s) in methods.items():
        legacy = float(w @ (pred * pred) + q @ (1 - 2 * pred))
        br = brier_from_counts(test, pred)
        rows.append(dict(scenario=scenario, seed=seed, method=name, brier=br, legacy_brier=legacy,
                         gain=base - br, certificate=cr, status=s, labels_feasible=feasible,
                         worst_case_brier=worst_case_brier(w, pred, A, L, U), ece10=ece(test, pred),
                         excess_over_oracle=float(w @ (pred - oracle) ** 2),
                         target_prior=float(q.sum()), pi_bbse=pi_bbse, pi_em=pi_em, radius=eps))
    return rows


def certificate(w, b, pred, A, L, U):
    """Worst-case Brier improvement of `pred` over `b` across GCMR's feasible set (same LP as legacy repair)."""
    keep = w > 0; ww, bb, pp, a = w[keep], b[keep], pred[keep], A[:, keep]
    if np.any(L > U + 1e-10): return 0.
    C = np.r_[a, -a]; d = np.r_[U, -L]
    v = linprog(2 * (pp - bb), A_ub=C, b_ub=d, bounds=list(zip(np.zeros(len(ww)), ww)), method="highs")
    return float(np.dot(ww, bb ** 2 - pp ** 2) + v.fun) if v.success else 0.


def ci(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) < 2: return (np.nan, np.nan)
    h = 1.96 * x.std(ddof=1) / np.sqrt(len(x)); return (x.mean() - h, x.mean() + h)


def summarise(df):
    out = []
    for (sc, m), g in df.groupby(["scenario", "method"]):
        lo, hi = ci(g.brier); glo, ghi = ci(g.gain)
        out.append(dict(scenario=sc, method=m, n_seeds=len(g), brier_mean=g.brier.mean(), brier_sd=g.brier.std(ddof=1),
                        brier_ci95_lo=lo, brier_ci95_hi=hi, gain_mean=g.gain.mean(), gain_ci95_lo=glo, gain_ci95_hi=ghi,
                        negative_gain_runs=int((g.gain < -1e-8).sum()), worst_case_brier_mean=g.worst_case_brier.mean(),
                        ece10_mean=g.ece10.mean(), excess_over_oracle_mean=g.excess_over_oracle.mean(),
                        certificate_mean=g.certificate.mean(), labels_feasible_runs=int(g.labels_feasible.sum()),
                        solver_failures=int((g.status != "ok").sum())))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results"); a = ap.parse_args()
    out = HERE / a.out; out.mkdir(exist_ok=True); t0 = time.perf_counter()
    scen = ["iid", "coupling_shift", "mild_moment_shift", "label_flip"]
    for tag, seeds in [("orig12", range(12)), ("ext100", range(1000, 1100))]:
        df = pd.DataFrame([r for s in scen for sd in seeds for r in one_run(s, sd)])
        assert np.allclose(df.brier, df.legacy_brier, atol=1e-12), 'legacy Brier formula disagrees with direct count-based Brier'
        df.to_csv(out / f"G0_raw_{tag}.csv", index=False)
        summarise(df).to_csv(out / f"G0_summary_{tag}.csv", index=False)
        # Paired head-to-head: GCMR vs each baseline, per seed.
        piv = df.pivot_table(index=["scenario", "seed"], columns="method", values="brier")
        h2h = []
        for sc in scen:
            s = piv.loc[sc]
            for m in ["source", "naive_bayes", "max_entropy_brier", "BBSE", "EM_prior", "one_view", "certified_max_entropy", "certified_naive_bayes"]:
                d = s["GCMR"] - s[m]; lo, hi = ci(d)
                h2h.append(dict(scenario=sc, baseline=m, mean_brier_diff_GCMR_minus_baseline=d.mean(), ci95_lo=lo, ci95_hi=hi,
                                GCMR_better_runs=int((d < -1e-12).sum()), n=len(d)))
        pd.DataFrame(h2h).to_csv(out / f"G0_head_to_head_{tag}.csv", index=False)
    (out / "G0_run_meta.json").write_text(json.dumps({"runtime_sec": time.perf_counter() - t0, "numpy": np.__version__,
        "seeds_orig": "0..11 (+3400)", "seeds_ext": "1000..1099 (+3400)", "NS": P.NS, "NT": P.NT, "delta": P.DELTA}, indent=2))
    print("done", time.perf_counter() - t0)


if __name__ == "__main__":
    main()
