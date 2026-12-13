"""DICE-CAUSAL D2-bis: a cross-fitted interaction test with an *in-sample* sieve projection.

Why (D2 diagnosis): the D2 statistic psi = (Y - m0_hat) * (d - Pi_hat d) has null bias
    E[(m - m0_hat)(Pi d - Pi_hat d)],
which is a product of two nuisance errors. With regularised boosting at n = 2000 this is not o(n^{-1/2}).
Replacing m0_hat by the truth restored nominal size (D2/diagnostics).

Construction. Use three folds, rotated. For rotation r:
  fold A = r      : fit the direction d = m1 - m0' (unconstrained minus additive-in-pair boosting fit of Y).
  fold B = r + 1  : fit the null regression m0_hat (additive-in-pair boosting fit of Y).
  fold E = r + 2  : evaluate. Build a sieve basis S_E for the null class
                    N = {g(x_i, w) + h(x_j, w)} *on the points of E* (B-spline tensor products of (x_i, w_l) and
                    of (x_j, w_l) for each w_l, plus the column m0_hat(X_E), which lies in N). Then compute the
                    least-squares residual of d(X_E) on S_E:  e = (I - P_E) d(X_E).
                    psi_k = (Y_k - m0_hat(X_k)) * e_k  for k in E.
The projection uses only the covariates of E, never Y_E.

Key property. Conditional on folds A, B and X_E, the terms psi_k are independent with mean
    delta_k * e_k,   where delta = m - m0_hat.
The vector e is exactly orthogonal in-sample to every column of S_E, so
    sum_k E[psi_k | ...] = sum_k [(I - P_E) delta]_k * e_k.
This is zero whenever delta lies in span(S_E), so the null bias only involves the part of m - m0_hat that the
sieve cannot represent. It is doubly robust: the bias is small if m0_hat is good OR the sieve is rich.
Unlike D2, nothing is a product of two *estimation* errors fitted on the same distribution.

Statistic. S = sum_k psi_k over all folds; V = HC2 variance (default, see sieve_orth_test) or sum_k psi_k^2 (uncentred,
conservative). z = S / sqrt(V); the one-sided p-value is 1 - Phi(z).
The rotation is cyclic: rotation r pairs the noise of fold r + 2 with that of fold r. Each pair of folds
therefore appears in exactly one rotation, and the bilinear noise terms of different rotations are uncorrelated.

Scope. For |W| = 1 the sieve is the full bivariate tensor product. For |W| > 1 it is the sum over l of the
(x_i, w_l) tensors, which is a strict subset of N. The test stays valid only through the doubly-robust route
there (m0_hat must then capture higher-order w-structure). D2-bis evaluates |W| = 1 only.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import BSpline
from scipy.stats import norm
from sklearn.model_selection import KFold

from .estimator import PairTestResult, _learner, additive_pair_constraints


def bspline_basis(x: np.ndarray, n_basis: int = 6, degree: int = 3) -> np.ndarray:
    """Cubic B-spline design matrix with interior knots at quantiles of x (in-sample; partition of unity)."""
    x = np.asarray(x, float)
    n_inner = n_basis - degree - 1
    if n_inner < 0:
        raise ValueError("n_basis must be >= degree + 1")
    lo, hi = x.min(), x.max()
    inner = np.quantile(x, np.linspace(0, 1, n_inner + 2)[1:-1]) if n_inner > 0 else np.array([])
    t = np.concatenate([[lo] * (degree + 1), inner, [hi] * (degree + 1)])
    B = BSpline.design_matrix(np.clip(x, lo, hi), t, degree).toarray()
    return B


def null_sieve(xi, xj, W, n_basis: int = 6) -> np.ndarray:
    """Columns spanning a sieve subspace of N = {g(x_i, w) + h(x_j, w)} on the given points."""
    Bi, Bj = bspline_basis(xi, n_basis), bspline_basis(xj, n_basis)
    if W.shape[1] == 0:
        return np.column_stack([Bi, Bj])
    cols = []
    for l in range(W.shape[1]):
        Bw = bspline_basis(W[:, l], n_basis)
        cols.append(np.einsum("na,nb->nab", Bi, Bw).reshape(len(xi), -1))
        cols.append(np.einsum("na,nb->nab", Bj, Bw).reshape(len(xi), -1))
    return np.column_stack(cols)


def residualise(v: np.ndarray, S: np.ndarray) -> np.ndarray:
    """(I - P_S) v via SVD least squares (S may be rank deficient: the blocks share the w-only functions)."""
    coef, *_ = np.linalg.lstsq(S, v, rcond=None)
    return v - S @ coef


def sieve_orth_multi(xi, xj, W, y, seed: int = 0, variants=None, learner_kw=None, m0_oracle=None):
    """Run several variants of the test from the SAME boosting fits (only the sieve / variance / m0 choice differs).

    variants: {name: dict(n_basis=6, variance="hc2"|"uncentred", m0="boost"|"none"|"oracle", add_m0_column=True)}
    Returns {name: PairTestResult}. See sieve_orth_test for the definitions.
    """
    variants = variants or {"primary": {}}
    xi = np.asarray(xi, float).reshape(-1); xj = np.asarray(xj, float).reshape(-1); y = np.asarray(y, float)
    n = len(y)
    W = np.empty((n, 0)) if W is None else np.asarray(W, float).reshape(n, -1)
    D = np.column_stack([xi, xj, W]); cst = additive_pair_constraints(D.shape[1])
    acc = {k: [0.0, 0.0] for k in variants}
    folds = [te for _, te in KFold(3, shuffle=True, random_state=seed).split(D)]
    for r in range(3):
        fa, fb, fe = folds[r], folds[(r + 1) % 3], folds[(r + 2) % 3]
        m0p = _learner(cst, seed + 11 * r, learner_kw).fit(D[fa], y[fa])
        m1 = _learner(None, seed + 11 * r + 1, learner_kw).fit(D[fa], y[fa])
        d_e = m1.predict(D[fe]) - m0p.predict(D[fe])
        m0_boost = None
        if any(v.get("m0", "boost") == "boost" for v in variants.values()):
            m0_boost = _learner(cst, seed + 11 * r + 2, learner_kw).fit(D[fb], y[fb]).predict(D[fe])
        sieves = {}
        for name, v in variants.items():
            kb, var, m0 = v.get("n_basis", 6), v.get("variance", "hc2"), v.get("m0", "boost")
            m0_e = {"boost": m0_boost, "none": np.zeros(len(fe)),
                    "oracle": None if m0_oracle is None else np.asarray(m0_oracle, float)[fe]}[m0]
            if kb not in sieves:
                sieves[kb] = null_sieve(xi[fe], xj[fe], W[fe], kb)
            cols = [np.ones(len(fe)), sieves[kb]]
            if m0 == "boost" and v.get("add_m0_column", True):
                cols.append(m0_e)
            U, sv, _ = np.linalg.svd(np.column_stack(cols), full_matrices=False); U = U[:, sv > sv[0] * 1e-10]
            e = d_e - U @ (U.T @ d_e)
            res_y = y[fe] - m0_e
            psi = res_y * e
            if var == "hc2":
                r_ = res_y - U @ (U.T @ res_y); h = np.minimum((U ** 2).sum(1), 0.99)
                vt = e ** 2 * r_ ** 2 / (1 - h)
            elif var == "uncentred":
                vt = psi ** 2
            else:
                raise ValueError(var)
            acc[name][0] += float(psi.sum()); acc[name][1] += float(vt.sum())
    out = {}
    for name, (S_, V_) in acc.items():
        if V_ < 1e-24:
            out[name] = PairTestResult(0.0, 1.0, S_ / n, 0.0, n, 3)
        else:
            z = S_ / np.sqrt(V_)
            out[name] = PairTestResult(float(z), float(norm.sf(z)), S_ / n, float(np.sqrt(V_ / n)), n, 3)
    return out


def sieve_orth_test(xi, xj, W, y, seed: int = 0, n_basis: int = 6, learner_kw=None, m0: str = "boost",
                    m0_oracle=None, add_m0_column: bool = True, variance: str = "hc2"):
    """Three-way cross-fitted test of H0: E[Y | x_i, x_j, W] is additive in (x_i, x_j) given W.

    m0: "boost" (default) | "none" (use Y itself; validity then rests on the sieve alone) |
        "oracle" (use m0_oracle, the true regression function at the sample points; diagnostic only).
    variance: "hc2" (default): sum_k e_k^2 r_k^2 / (1 - h_kk), where r = (I - P_E)(Y - m0_hat) and h = leverage of S_E.
              Because e is orthogonal to S_E, sum_k psi_k = sum_k r_k e_k exactly, so this is the HC2-robust
              t-statistic for adding the fixed direction e to a regression of Y - m0_hat on S_E.
              "uncentred": sum_k psi_k^2 (conservative; includes (m - m0_hat)^2).
    """
    v = dict(n_basis=n_basis, m0=m0, add_m0_column=add_m0_column, variance=variance)
    return sieve_orth_multi(xi, xj, W, y, seed, {"v": v}, learner_kw, m0_oracle)["v"]
