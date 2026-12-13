"""DICE-CAUSAL D2: cross-fitted, model-agnostic test of a pairwise structural interaction.

Estimand (see ../D0/D0_estimand_spec.md): for i, j in Pa(Y) with W = Pa(Y) \\ {i, j},
    H0_ij : m_Y(x_i, x_j, w) = g(x_i, w) + h(x_j, w)          (no (i, j) interaction)
where m_Y(pa) = E[Y | Pa(Y) = pa] = E[Y | do(Pa(Y) = pa)] under A1-A4.

Test (a projected-covariance / PCM-type construction, cf. Lundborg, Kim, Shah & Samworth 2022, adapted to the
additive-in-pair null class instead of conditional mean independence):
  (Reported version: three-way rotation, see pair_interaction_test. Two-fold sketch:)
  For each cross-fitting fold k with training part A and evaluation part B:
    1. On A fit the null model  m0 in  N = {g(x_i, w) + h(x_j, w)}   (gradient boosting with interaction
       constraints [{i} U W, {j} U W], so every fitted function lies exactly in N), and an unconstrained model m1.
    2. Direction d = m1 - m0 (estimated interaction component, a fixed function after step 1).
    3. Project d onto N on A:  d_perp = d - Pi_N d  (again a constrained boosting fit).
    4. On B compute psi = (Y - m0(X)) * d_perp(X).
  Under H0, E[psi | A] = E[(m - m0)(Pi_N d - Pi_hat_N d)], a product of two nuisance errors (m - m0 is in N and
  d - Pi_N d is orthogonal to N), so the statistic is first-order insensitive to nuisance estimation.
  Under H1 with d close to the true interaction component, E[psi] ~ E[(m - Pi_N m)^2] > 0.
  The statistic is z = mean(psi) / (sd(psi)/sqrt(n)) over all folds. The p-value is one-sided: 1 - Phi(z).
Because d is fit on A and evaluated on B, the null is not degenerate: Var(psi) > 0 whenever d_perp is not 0.

The same function serves as the *full-conditional predictive* baseline (pass W = every other observed variable)
and the *reduced-form* baseline (pass W without the mediator). Only the conditioning set changes, and with it
the hypothesis being tested.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

DEFAULT_LEARNER = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                       l2_regularization=1.0, early_stopping=False)


@dataclass
class PairTestResult:
    z: float
    p_value: float
    mean_psi: float
    sd_psi: float
    n: int
    n_folds: int


class LinearThenBoost:
    """OLS on all columns, then (interaction-constrained) boosting on the OLS residual.
    A linear function of [x_i, x_j, w] is additive in (x_i, x_j), so the null class N is preserved exactly."""

    def __init__(self, constraints, seed, kw):
        self.hgb = HistGradientBoostingRegressor(interaction_cst=constraints, random_state=seed, **kw)

    def fit(self, X, y):
        Xa = np.column_stack([np.ones(len(X)), X]); self.coef_ = np.linalg.lstsq(Xa, y, rcond=None)[0]
        self.hgb.fit(X, y - Xa @ self.coef_); return self

    def predict(self, X):
        return np.column_stack([np.ones(len(X)), X]) @ self.coef_ + self.hgb.predict(X)


def _learner(constraints, seed, learner_kw):
    kw = {**DEFAULT_LEARNER, **(learner_kw or {})}
    linear_first = kw.pop("linear_first", False)
    if linear_first:
        return LinearThenBoost(constraints, seed, kw)
    return HistGradientBoostingRegressor(interaction_cst=constraints, random_state=seed, **kw)


def additive_pair_constraints(n_cols: int):
    """Interaction groups so that f(x_i, x_j, w) = g(x_i, w) + h(x_j, w). Columns are [x_i, x_j, w...]."""
    w = list(range(2, n_cols))
    return [[0] + w, [1] + w]


def fit_null_model(D, y, seed=0, learner_kw=None):
    return _learner(additive_pair_constraints(D.shape[1]), seed, learner_kw).fit(D, y)


def pair_interaction_test(xi, xj, W, y, n_folds: int = 3, seed: int = 0, learner_kw=None,
                          scheme: str = "three_way") -> PairTestResult:
    """Cross-fitted one-sided test of H0: no (x_i, x_j) interaction in E[Y | x_i, x_j, W].

    scheme="three_way" (default, used for all reported results): data are split into 3 folds and rotated.
        fold r     -> direction d = m1 - m0'   (unconstrained minus constrained fit of Y)
        fold r+1   -> null regression m0 of Y and projection Pi_hat d of d onto N
        fold r+2   -> evaluation psi = (Y - m0) * (d - Pi_hat d)
      The noise that m0' memorises on fold r lives inside d but is independent of fold r+1, so it cannot
      correlate with the error of m0. This removes the first-order overfitting bias of the two-fold version.
    scheme="two_fold": the original version (d, m0 and Pi_hat d all from fold A). Kept only to document
      its failure (badly anti-conservative; see D2_report.md section 2).
    """
    xi = np.asarray(xi, float).reshape(-1); xj = np.asarray(xj, float).reshape(-1); y = np.asarray(y, float)
    W = np.empty((len(y), 0)) if W is None else np.asarray(W, float).reshape(len(y), -1)
    D = np.column_stack([xi, xj, W]); n = len(y)
    psi = np.empty(n)
    if scheme == "two_fold":
        for k, (a, b) in enumerate(KFold(2, shuffle=True, random_state=seed).split(D)):
            m0 = fit_null_model(D[a], y[a], seed + 11 * k, learner_kw)
            m1 = _learner(None, seed + 11 * k + 1, learner_kw).fit(D[a], y[a])
            proj = fit_null_model(D[a], m1.predict(D[a]) - m0.predict(D[a]), seed + 11 * k + 2, learner_kw)
            d_perp_b = (m1.predict(D[b]) - m0.predict(D[b])) - proj.predict(D[b])
            psi[b] = (y[b] - m0.predict(D[b])) * d_perp_b
        n_folds = 2
    elif scheme == "three_way":
        folds = [te for _, te in KFold(n_folds, shuffle=True, random_state=seed).split(D)]
        if n_folds != 3:
            raise ValueError("three_way scheme uses exactly 3 folds")
        for r in range(3):
            f_d, f_n, f_e = folds[r], folds[(r + 1) % 3], folds[(r + 2) % 3]
            m0p = fit_null_model(D[f_d], y[f_d], seed + 11 * r, learner_kw)
            m1 = _learner(None, seed + 11 * r + 1, learner_kw).fit(D[f_d], y[f_d])
            d = lambda Z: m1.predict(Z) - m0p.predict(Z)  # noqa: E731
            m0 = fit_null_model(D[f_n], y[f_n], seed + 11 * r + 2, learner_kw)
            proj = fit_null_model(D[f_n], d(D[f_n]), seed + 11 * r + 3, learner_kw)
            psi[f_e] = (y[f_e] - m0.predict(D[f_e])) * (d(D[f_e]) - proj.predict(D[f_e]))
    else:
        raise ValueError(scheme)
    mu, sd = float(psi.mean()), float(psi.std(ddof=1))
    if not np.isfinite(sd) or sd < 1e-12:
        return PairTestResult(0.0, 1.0, mu, sd, n, n_folds)
    z = mu / (sd / np.sqrt(n))
    return PairTestResult(float(z), float(norm.sf(z)), mu, sd, n, n_folds)


def ols_product_test(xi, xj, W, y):
    """Parametric baseline: OLS with linear main effects of (x_i, x_j, W) plus x_i*x_j; two-sided p for the product."""
    import statsmodels.api as sm
    xi = np.asarray(xi, float); xj = np.asarray(xj, float)
    W = np.empty((len(y), 0)) if W is None else np.asarray(W, float).reshape(len(y), -1)
    X = sm.add_constant(np.column_stack([xi, xj, W, xi * xj]), has_constant="add")
    fit = sm.OLS(np.asarray(y, float), X).fit()
    return float(fit.params[-1]), float(fit.pvalues[-1])
