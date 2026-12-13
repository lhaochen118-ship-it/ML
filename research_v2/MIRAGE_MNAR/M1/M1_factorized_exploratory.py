"""M1 exploratory addendum (NOT part of the pre-registered kill test).

Question: the pattern-level Gamma model separates across patterns (see M1_report.md, Lemma). Does a
*variable-level factorised* MNAR model couple patterns enough to give strictly tighter bounds?

Factorised model: pi(r | v) = pi_X2(m2 | v) * pi_Y(mY | v)  (missingness indicators independent given v), so
    rho_noX2 = odds_X2(v),  rho_noY = odds_Y(v),  rho_none(v) = rho_noX2(v) * rho_noY(v)      (bilinear coupling)
with the Gamma constraint on rho_noX2 within noX2 groups and on rho_noY within noY groups.
Its natural pattern-level relaxation keeps those two constraints and allows rho_none any ratio <= Gamma^2 within
none groups, with no product constraint. That relaxation is an LP.

For each instance and Gamma we report the widths of:
  relaxed  : the pattern-level LP above (outer)
  mccormick: LP with McCormick envelopes for z = x*y (a valid outer bound for the factorised model)
  inner    : best feasible factorised points found by multistart SLSQP (a valid inner bound)
If mccormick < relaxed, the factorised model is *provably* tighter than any pattern-level treatment.
Run:  python3 M1_factorized_exploratory.py --instances 20 --out results
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

import M1_lp_solver as M

HERE = Path(__file__).resolve().parent
K = len(M.V)


def factorised_instance(rng):
    P = rng.dirichlet(np.full(K, 3.0)); b2 = rng.uniform(-0.6, 0.6, size=3); bY = rng.uniform(-0.6, 0.6, size=3)
    # |slopes| <= 0.6 keeps every within-group odds ratio <= e^1.2 < 4, so the truth is feasible for all Gamma >= 4;
    # for Gamma = 2 it may not be, and the inner bound then starts from perturbed points only.
    pi = np.zeros((K, 4))
    for k, (x1, x2, y) in enumerate(M.V):
        p2 = 1 / (1 + np.exp(-(-1.0 + 0.3 * x1 + b2[1] * x2 + b2[2] * y)))     # P(X2 missing | v)
        pY = 1 / (1 + np.exp(-(-1.2 + 0.2 * x1 + bY[1] * x2 + bY[2] * y)))     # P(Y missing | v)
        pi[k] = [(1 - p2) * (1 - pY), p2 * (1 - pY), (1 - p2) * pY, p2 * pY]
    return M.make_observed(P, pi)


def build(inst, gamma):
    """Variables: x = rho_noX2 (K), y = rho_noY (K), z = rho_none (K)."""
    idx = {"noX2": 0, "noY": K, "none": 2 * K}; n = 3 * K
    A_eq, b_eq, A_ub, b_ub = [], [], [], []
    for r in M.MIS_PATTERNS:
        g = gamma ** 2 if r == "none" else gamma
        for o, ks in M.GROUPS[r].items():
            row = np.zeros(n); row[[idx[r] + k for k in ks]] = inst["Pfull"][ks]; A_eq.append(row); b_eq.append(inst["Pobs"][r][o])
            for k in ks:
                for k2 in ks:
                    if k != k2:
                        row = np.zeros(n); row[idx[r] + k] = 1; row[idx[r] + k2] = -g; A_ub.append(row); b_ub.append(0.0)
    ub = np.zeros(n)
    for r in M.MIS_PATTERNS:
        for o, ks in M.GROUPS[r].items():
            for k in ks:
                ub[idx[r] + k] = inst["Pobs"][r][o] / inst["Pfull"][k]
    return idx, np.array(A_eq), np.array(b_eq), np.array(A_ub), np.array(b_ub), ub


def objective_vec(inst, coef):
    const, c = M.objective(inst, coef)       # c is ordered as M.VAR = noX2, noY, none blocks of K
    return const, c


def lp_width(c, const, A_eq, b_eq, A_ub, b_ub, ub):
    bnd = list(zip(np.zeros(len(ub)), ub))
    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnd, method="highs")
    hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bnd, method="highs")
    if not (lo.success and hi.success):
        return np.nan, np.nan
    return const + lo.fun, const - hi.fun


def mccormick(idx, A_eq, A_ub, ub):
    rows, rhs = [], []
    for k in range(K):
        X, Y = ub[idx["noX2"] + k], ub[idx["noY"] + k]; ix, iy, iz = idx["noX2"] + k, idx["noY"] + k, idx["none"] + k
        r = np.zeros(3 * K); r[iz] = 1; r[ix] = -Y; rows.append(r); rhs.append(0.0)        # z <= Y x
        r = np.zeros(3 * K); r[iz] = 1; r[iy] = -X; rows.append(r); rhs.append(0.0)        # z <= X y
        r = np.zeros(3 * K); r[iz] = -1; r[ix] = Y; r[iy] = X; rows.append(r); rhs.append(X * Y)  # z >= Y x + X y - XY
    return np.array(rows), np.array(rhs)


def inner_bounds(inst, gamma, c, const, idx, A_eq, b_eq, A_ub, b_ub, ub, rng, starts=12):
    """Best feasible points of the exact factorised model (z = x*y), by multistart SLSQP over (x, y)."""
    def full(u):
        return np.r_[u, u[:K] * u[K:]]
    cons = [dict(type="eq", fun=lambda u: A_eq @ full(u) - b_eq), dict(type="ineq", fun=lambda u: b_ub - A_ub @ full(u))]
    bnd = list(zip(np.zeros(2 * K), ub[:2 * K]))
    true_u = np.r_[inst["rho_true"]["noX2"], inst["rho_true"]["noY"]]
    best = [np.inf, -np.inf]
    for s in range(starts):
        u0 = true_u if s == 0 else np.clip(true_u * np.exp(rng.normal(scale=0.7, size=2 * K)), 0, ub[:2 * K])
        for sign, j in [(1, 0), (-1, 1)]:
            res = minimize(lambda u: sign * (c @ full(u)), u0, method="SLSQP", bounds=bnd, constraints=cons, options=dict(maxiter=500, ftol=1e-12))
            if res.success and np.abs(A_eq @ full(res.x) - b_eq).max() < 1e-7 and (A_ub @ full(res.x) - b_ub).max() < 1e-7:
                val = const + c @ full(res.x)
                best[j] = min(best[j], val) if j == 0 else max(best[j], val)
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--instances", type=int, default=20); ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results"); a = ap.parse_args()
    out = HERE / a.out; out.mkdir(exist_ok=True); rng = np.random.default_rng(a.seed); rows = []; t0 = time.time()
    for i in range(a.instances):
        inst = factorised_instance(rng); fo, fm = M.plugin_predictor(inst)
        for g in [4.0, 8.0, 16.0]:
            idx, A_eq, b_eq, A_ub, b_ub, ub = build(inst, g)
            Amc, bmc = mccormick(idx, A_eq, A_ub, ub)
            for t, coef in {"EY": M.coef_EY(), "brier_risk_shifted_policy": M.coef_risk(fo, fm, "shifted", M.brier)}.items():
                const, c = objective_vec(inst, coef)
                rlo, rhi = lp_width(c, const, A_eq, b_eq, A_ub, b_ub, ub)
                mlo, mhi = lp_width(c, const, A_eq, b_eq, np.r_[A_ub, Amc], np.r_[b_ub, bmc], ub)
                ilo, ihi = inner_bounds(inst, g, c, const, idx, A_eq, b_eq, A_ub, b_ub, ub, rng)
                rows.append(dict(instance=i, gamma=g, target=t, relaxed_width=rhi - rlo, mccormick_width=mhi - mlo,
                                 inner_width=ihi - ilo, relaxed_lo=rlo, relaxed_hi=rhi, mccormick_lo=mlo, mccormick_hi=mhi, inner_lo=ilo, inner_hi=ihi))
    df = pd.DataFrame(rows); df.to_csv(out / "M1_factorized_exploratory.csv", index=False)
    df = df[np.isfinite(df.inner_width)].copy() if np.isfinite(df.inner_width).any() else df
    df["mccormick_over_relaxed"] = df.mccormick_width / df.relaxed_width
    df["inner_over_relaxed"] = df.inner_width / df.relaxed_width
    s = df.groupby(["target", "gamma"])[["relaxed_width", "mccormick_width", "inner_width", "mccormick_over_relaxed", "inner_over_relaxed"]].median().reset_index()
    s.to_csv(out / "M1_factorized_summary.csv", index=False)
    res = dict(instances=a.instances, rows_with_finite_inner=len(df), provably_tighter_cases=f"{int((df.mccormick_width < df.relaxed_width - 1e-6).sum())}/{len(df)}",
               median_mccormick_over_relaxed=float(df.mccormick_over_relaxed.median()), median_inner_over_relaxed=float(df.inner_over_relaxed.median()),
               runtime_sec=time.time() - t0)
    (out / "M1_factorized_result.json").write_text(json.dumps(res, indent=2))
    print(s.round(4).to_string(index=False)); print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
