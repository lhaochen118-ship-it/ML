"""M1 — MIRAGE binary/categorical MNAR partial-identification toy solver (Wave 0).

Model (toy, declared assumptions):
  * X1 observed (categorical), X2 categorical with K levels, possibly missing (R=1 observed, R=0 missing), Y binary.
  * A0: R ⊥ Y | (X1, X2)  -> m(x1,x2) = P(Y=1|x1,x2) is identified from complete rows.
  * Sensitivity (bounded selection odds ratio): for all k,l
        1/Gamma <= odds(R=0|X2=k,x1) / odds(R=0|X2=l,x1) <= Gamma .
    Equivalently P(X2=k|x1,R=0) ∝ p_k w_k with p_k=P(X2=k|x1,R=1) and w_k ∈ [1, Gamma] (after rescaling).
Target for a case with X2 missing:  mu = P(Y=1 | x1, R=0) = Σ_k m_k p_k w_k / Σ_k p_k w_k  (linear-fractional in w).
Charnes-Cooper LP: v_k = t w_k,  max/min Σ m_k p_k v_k  s.t. Σ p_k v_k = 1,  t <= v_k <= Gamma t,  t >= 0.

Brier risk of prediction a: R(a,mu) = mu (1-a)^2 + (1-mu) a^2 (linear in mu) -> risk interval from mu interval;
minimax prediction a* minimises max endpoint risk  (a* = midpoint of the mu interval).

Also: two-mechanism shift toy (train MNAR with Gamma_tr, deployment MNAR with Gamma_dep) for binary X2,
compared with a single collapsed sensitivity Gamma_tr*Gamma_dep.
Run: python mirage_lp_solver.py --out ../outputs
"""
import argparse, itertools, json, os, sys
import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402


# ----------------------------------------------------------------------------- core solver
def mu_bounds_lp(m, p, Gamma):
    """Sharp bounds of Σ m_k p_k w_k / Σ p_k w_k over w ∈ [1,Gamma]^K via Charnes-Cooper LP."""
    m, p = np.asarray(m, float), np.asarray(p, float)
    K = len(m)
    if np.isinf(Gamma):  # limit: any distribution on supp(p)
        s = p > 0
        return float(m[s].min()), float(m[s].max())
    # variables [v_1..v_K, t]
    A_eq = np.r_[p, 0.0][None, :]
    b_eq = [1.0]
    A_ub, b_ub = [], []
    for k in range(K):
        r = np.zeros(K + 1); r[k] = -1; r[K] = 1; A_ub.append(r); b_ub.append(0.0)      # t - v_k <= 0
        r = np.zeros(K + 1); r[k] = 1; r[K] = -Gamma; A_ub.append(r); b_ub.append(0.0)  # v_k - G t <= 0
    bounds = [(0, None)] * (K + 1)
    out = []
    for sgn in (1, -1):
        c = np.r_[sgn * m * p, 0.0]
        res = linprog(c, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
        assert res.status == 0, res.message
        out.append(sgn * res.fun)
        if sgn == 1:
            w_lo = res.x[:K] / res.x[K]
        else:
            w_hi = res.x[:K] / res.x[K]
    return float(out[0]), float(out[1]), w_lo, w_hi


def mu_of_w(m, p, w):
    q = p * w
    return float(np.sum(m * q) / q.sum())


def brier_risk(a, mu):
    return mu * (1 - a) ** 2 + (1 - mu) * a ** 2


def minimax_prediction(lo, hi):
    grid = np.linspace(0, 1, 100001)
    worst = np.maximum(brier_risk(grid, lo), brier_risk(grid, hi))
    a = grid[np.argmin(worst)]
    return float(a), float(worst.min())


# ----------------------------------------------------------------------------- truth generator
def true_mechanism(p_full, gamma_true, rng, K):
    """A selection mechanism with odds(R=0|X2=k) = base * exp(theta_k), max-min theta = log gamma_true."""
    theta = rng.uniform(0, 1, K)
    theta = (theta - theta.min()) / max(theta.max() - theta.min(), 1e-12) * np.log(gamma_true)
    base = rng.uniform(0.2, 1.0)
    odds = base * np.exp(theta)
    pr_miss = odds / (1 + odds)
    return pr_miss


def observed_from_truth(p_full, pr_miss):
    """Observed-law pieces: p_k = P(X2=k|R=1), and the true P(X2=k|R=0)."""
    p_obs = p_full * (1 - pr_miss); p_obs /= p_obs.sum()
    p_mis = p_full * pr_miss; p_mis /= p_mis.sum()
    return p_obs, p_mis


# ----------------------------------------------------------------------------- shift toy (binary X2)
def shift_bounds_binary(m, p_obs_tr, pmiss_tr_rate, G_tr, G_dep):
    """Binary X2. Population P(X2=1|x1) = (1-r) a + r b, a = P(X2=1|R_tr=1), b ∈ odds-ball(a, G_tr).
    Deployment missing-case law: odds(P(X2=1|R_dep=0)) = odds(pop) * u, u ∈ [1/G_dep, G_dep]. Exact via monotonicity."""
    a, r = p_obs_tr, pmiss_tr_rate
    odds = lambda q: q / (1 - q)
    inv = lambda o: o / (1 + o)
    b_lo, b_hi = inv(odds(a) / G_tr), inv(odds(a) * G_tr)
    pop_lo, pop_hi = (1 - r) * a + r * b_lo, (1 - r) * a + r * b_hi
    q_lo, q_hi = inv(odds(pop_lo) / G_dep), inv(odds(pop_hi) * G_dep)
    mus = [m[0] * (1 - q) + m[1] * q for q in (q_lo, q_hi)]
    composite = (min(mus), max(mus))
    # collapsed: treat deployment missing law as odds-ball around the TRAIN observed law with Gamma_tr*Gamma_dep
    G = G_tr * G_dep
    qc = [inv(odds(a) / G), inv(odds(a) * G)]
    mus_c = [m[0] * (1 - q) + m[1] * q for q in qc]
    return composite, (min(mus_c), max(mus_c))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs"))
    ap.add_argument("--n_problems", type=int, default=300)
    ap.add_argument("--seed0", type=int, default=20261212)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    rng = np.random.default_rng(args.seed0)
    GAMMAS = [1.0, 1.5, 2.0, 3.0, 5.0, 10.0]
    checks = {k: [] for k in ["gamma1_point", "gamma_inf_manski", "lp_vs_bruteforce_valid", "lp_attained",
                              "truth_contained_when_assumption_holds", "nested_in_gamma", "shift_composite_inside_collapsed"]}
    tipping, examples, minimax_rows, shift_rows = [], [], [], []
    with RunRecorder("M1", out, seed=args.seed0) as rec:
        for prob in range(args.n_problems):
            K = int(rng.integers(2, 6))
            p_full = rng.dirichlet(np.ones(K))
            m = rng.uniform(0.02, 0.98, K)
            gamma_true = float(rng.choice([1.0, 1.5, 2.0, 3.0, 5.0]))
            pr_miss = true_mechanism(p_full, gamma_true, rng, K)
            p_obs, p_mis_true = observed_from_truth(p_full, pr_miss)
            mu_true = float(np.sum(m * p_mis_true))
            prev = None
            first_contain = None
            for G in GAMMAS:
                lo, hi, w_lo, w_hi = mu_bounds_lp(m, p_obs, G)
                # attained: endpoints come from feasible w in [1,G] (up to scale)
                for w, val in ((w_lo, lo), (w_hi, hi)):
                    ws = w / w.min()
                    checks["lp_attained"].append(bool(ws.max() <= G * (1 + 1e-7) and abs(mu_of_w(m, p_obs, ws) - val) < 1e-8))
                # brute force: all vertices {1,G}^K + random interior points
                vals = [mu_of_w(m, p_obs, np.array(v)) for v in itertools.product([1.0, G], repeat=K)]
                vals += [mu_of_w(m, p_obs, rng.uniform(1, G, K)) for _ in range(200)]
                checks["lp_vs_bruteforce_valid"].append(bool(min(vals) >= lo - 1e-9 and max(vals) <= hi + 1e-9
                                                             and abs(min(vals) - lo) < 1e-9 and abs(max(vals) - hi) < 1e-9))
                if G == 1.0:
                    checks["gamma1_point"].append(bool(abs(hi - lo) < 1e-9 and abs(lo - np.sum(m * p_obs)) < 1e-9))
                if G >= gamma_true - 1e-12:
                    checks["truth_contained_when_assumption_holds"].append(bool(lo - 1e-9 <= mu_true <= hi + 1e-9))
                if prev is not None:
                    checks["nested_in_gamma"].append(bool(lo <= prev[0] + 1e-9 and hi >= prev[1] - 1e-9))
                prev = (lo, hi)
                if first_contain is None and lo - 1e-9 <= mu_true <= hi + 1e-9:
                    first_contain = G
                a_star, worst = minimax_prediction(lo, hi)
                if prob < 40:
                    a_mar = float(np.sum(m * p_obs))
                    minimax_rows.append({"problem": prob, "Gamma": G, "mu_lo": lo, "mu_hi": hi, "width": hi - lo,
                                         "a_minimax": a_star, "worst_risk_minimax": worst,
                                         "worst_risk_MAR_plugin": float(max(brier_risk(a_mar, lo), brier_risk(a_mar, hi))),
                                         "mu_true": mu_true, "gamma_true": gamma_true})
            lo_inf, hi_inf = mu_bounds_lp(m, p_obs, np.inf)
            lo_big, hi_big, _, _ = mu_bounds_lp(m, p_obs, 1e7)
            # convergence to the Manski-type limit at the theoretical rate |err| <= 1/(Gamma * min_k p_k)
            tol_inf = 1.0 / (1e7 * p_obs.min()) + 1e-8
            checks["gamma_inf_manski"].append(bool(abs(lo_big - lo_inf) <= tol_inf and abs(hi_big - hi_inf) <= tol_inf))
            tipping.append({"problem": prob, "K": K, "gamma_true": gamma_true, "smallest_grid_gamma_containing_truth": first_contain})
            if prob < 5:
                examples.append({"problem": prob, "K": K, "m": m.tolist(), "p_obs": p_obs.tolist(),
                                 "p_mis_true": p_mis_true.tolist(), "mu_true": mu_true, "gamma_true": gamma_true})
        # shift toy
        for s in range(200):
            m2 = rng.uniform(0.02, 0.98, 2)
            a = rng.uniform(0.1, 0.9); r = rng.uniform(0.05, 0.6)
            for G_tr, G_dep in [(1.5, 1.5), (2, 2), (3, 1.5), (1.5, 3), (5, 2)]:
                comp, coll = shift_bounds_binary(m2, a, r, G_tr, G_dep)
                checks["shift_composite_inside_collapsed"].append(bool(comp[0] >= coll[0] - 1e-12 and comp[1] <= coll[1] + 1e-12))
                shift_rows.append({"G_tr": G_tr, "G_dep": G_dep, "train_missing_rate": r,
                                   "width_composite": comp[1] - comp[0], "width_collapsed": coll[1] - coll[0]})
        summary = {k: {"n": len(v), "pass_rate": float(np.mean(v))} for k, v in checks.items()}
        gate = all(s["pass_rate"] == 1.0 for s in summary.values())
        import pandas as pd
        sdf = pd.DataFrame(shift_rows)
        shift_summary = (sdf.assign(ratio=sdf.width_composite / sdf.width_collapsed.replace(0, np.nan))
                         .groupby(["G_tr", "G_dep"]).ratio.describe()[["mean", "min", "max"]].reset_index().to_dict("records"))
        mm = pd.DataFrame(minimax_rows)
        mm_summary = mm.groupby("Gamma").agg(width=("width", "mean"), worst_minimax=("worst_risk_minimax", "mean"),
                                             worst_mar=("worst_risk_MAR_plugin", "mean")).reset_index().to_dict("records")
        tp = pd.DataFrame(tipping)
        tip_ok = bool((tp.smallest_grid_gamma_containing_truth.fillna(np.inf) <= tp.gamma_true + 1e-12).all())
        rec.extra.update({"gate_passed": gate})
        res = {"job": "M1", "gate_rule": "Bounds contain truth when the sensitivity assumption holds and are sharp on toys; "
               "MNAR is not assumed identified from observed data", "gate_passed": gate, "checks": summary,
               "tipping_point_never_above_true_gamma": tip_ok,
               "frac_problems_truth_outside_MAR_point": float(np.mean(tp.smallest_grid_gamma_containing_truth != 1.0)),
               "minimax_vs_MAR_plugin_worst_case_risk": mm_summary,
               "shift_width_ratio_composite_over_collapsed": shift_summary,
               "examples": examples}
        with open(os.path.join(out, "sharpness_tests.json"), "w") as f:
            json.dump(res, f, indent=1)
        mm.to_csv(os.path.join(out, "minimax_toy_rows.csv"), index=False)
        print(json.dumps({k: res[k] for k in ["gate_passed", "checks", "tipping_point_never_above_true_gamma",
                                               "frac_problems_truth_outside_MAR_point"]}, indent=1))
        print(pd.DataFrame(mm_summary).to_string(index=False))
        print(pd.DataFrame(shift_summary).to_string(index=False))


if __name__ == "__main__":
    main()
