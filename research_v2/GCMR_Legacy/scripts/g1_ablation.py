"""G1 — GCMR graph-witness ablation + label-flip falsification (+ prior-shift scenario for a fair label-shift baseline).
Constraint 'graphs' (which marginal masses are assumed invariant per class):
  oracle   = row and column marginals (the true invariant witnesses in this DGP)
  one_view = row marginals only
  wrong    = 2x2 block masses (NOT invariant under coupling shift -> misspecified graph)
Methods: source, naive_bayes, em_prior (Saerens), GCMR[graph], center[graph] (=legacy max_entropy_brier),
certified_select[oracle]: among {GCMR, center, naive_bayes} deploy the one with the largest positive worst-case
Brier gain over the feasible set (LP certificate), else keep source."""
import sys, os, json, numpy as np, pandas as pd
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "legacy_v3")); sys.path.insert(0, os.path.join(HERE, "..", ".."))
import pilot as P
from common.runmeta import RunRecorder
D = P.D

def masks(kind):
    out = []
    if kind in ("oracle", "one_view"):
        for axis in (0, 1) if kind == "oracle" else (0,):
            for k in range(D):
                m = np.zeros((D, D)); (m[k, :] if axis == 0 else m[:, k])[:] = 1; out.append(m.ravel())
    elif kind == "wrong":
        for r in range(2):
            for c in range(2):
                m = np.zeros((D, D)); m[2 * r:2 * r + 2, 2 * c:2 * c + 2] = 1; out.append(m.ravel())
    return np.array(out)

def bounds(A, w, cal):
    m = 2 * len(A); eps = np.sqrt(np.log(4 * m / P.DELTA) / (2 * P.NS)) + np.sqrt(np.log(4 * m / P.DELTA) / (2 * P.NT))
    L, U = [], []
    for a in A:
        pos = a @ cal[1].ravel() / P.NS; neg = a @ cal[0].ravel() / P.NS; mass = a @ w
        L.append(max(0, pos - eps, mass - neg - eps)); U.append(min(mass, pos + eps, mass - neg + eps))
    return np.array(L), np.array(U)

def certificate(p, b, w, A, L, U):
    keep = w > 0; ww = w[keep]; a = A[:, keep]
    if np.any(L > U + 1e-10): return -np.inf
    # gain(q) = w.(b^2-p^2) + q.(2p-2b); minimise over feasible q
    res = linprog(2 * (p[keep] - b[keep]), A_ub=np.r_[a, -a], b_ub=np.r_[U, -L], bounds=list(zip(np.zeros(len(ww)), ww)), method="highs")
    return float(ww @ (b[keep] ** 2 - p[keep] ** 2) + res.fun) if res.success else -np.inf

def em_prior(b, w, prior_src, iters=300):
    pi = prior_src
    for _ in range(iters):
        num = pi / prior_src * b; post = num / (num + (1 - pi) / (1 - prior_src) * (1 - b)); pi = float(w @ post)
    return post

def main(out, seeds=50):
    os.makedirs(out, exist_ok=True); rows = []
    with RunRecorder("G1", out, seed=5400, extra=dict(seeds=seeds)):
        for scenario in ["no_shift", "coupling_shift", "prior_shift", "label_flip"]:
            for seed in range(seeds):
                rng = np.random.default_rng(seed + 5400); source = P.law(rng); target = P.law(rng)
                if scenario == "no_shift": target = source.copy()
                if scenario == "prior_shift": target = source.copy(); target[1] *= 0.3 / 0.5; target[0] *= 0.7 / 0.5
                if scenario == "label_flip": target = target[::-1].copy()
                train = P.sample(source, P.NS, rng); cal = P.sample(source, P.NS, rng); test = P.sample(target, P.NT, rng)
                w = test.sum(0).ravel() / P.NT; q = test[1].ravel() / P.NT
                b = ((train[1] + 1) / (train.sum(0) + 2)).ravel()
                c = train + 1; prior = c.sum((1, 2)) / c.sum()
                nb = np.stack([prior[k] * np.outer(c[k].sum(1) / c[k].sum(), c[k].sum(0) / c[k].sum()) for k in (0, 1)]); nb = (nb[1] / nb.sum(0)).ravel()
                risk = lambda pr: float(w @ (pr * pr) + q @ (1 - 2 * pr))
                preds = {"source": b, "naive_bayes": nb, "em_prior": em_prior(b, w, train[1].sum() / train.sum())}
                info = {}
                for g in ("oracle", "one_view", "wrong"):
                    A = masks(g); L, U = bounds(A, w, cal)
                    gp, cert, st = P.repair(w, b, A, L, U)
                    if cert < 1e-8: gp = b.copy()
                    ctr, _, _ = P.repair(w, b, A, L, U, np.full_like(b, .5))
                    preds[f"GCMR[{g}]"] = gp; preds[f"center[{g}]"] = ctr
                    info[g] = (A, L, U, bool(np.all(A @ q >= L - 1e-8) and np.all(A @ q <= U + 1e-8)))
                A, L, U, feas = info["oracle"]
                certs = {k: certificate(preds[k], b, w, A, L, U) for k in ("GCMR[oracle]", "center[oracle]", "naive_bayes")}
                best = max(certs, key=certs.get)
                preds["certified_select[oracle]"] = preds[best] if certs[best] > 1e-8 else b
                base = risk(b)
                for k, pr in preds.items():
                    rows.append(dict(scenario=scenario, seed=seed, method=k, brier=risk(pr), gain_vs_source=base - risk(pr),
                                     truth_feasible_oracle=feas, selected=best if k.startswith("certified") else ""))
        df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "G1_raw.csv"), index=False)
        s = df.groupby(["scenario", "method"]).agg(brier=("brier", "mean"), gain=("gain_vs_source", "mean"),
            gain_se=("gain_vs_source", lambda x: x.std(ddof=1) / np.sqrt(len(x))), negative_runs=("gain_vs_source", lambda x: int((x < -1e-8).sum())),
            truth_feasible=("truth_feasible_oracle", "sum")).reset_index()
        s.to_csv(os.path.join(out, "G1_graph_witness_ablation.csv"), index=False); print(s.round(4).to_string(index=False))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "outputs", "G1"))
