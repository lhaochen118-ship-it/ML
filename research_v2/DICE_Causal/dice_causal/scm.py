"""Synthetic SCMs with ground-truth direct/transitive labels for DICE-CAUSAL D2.
Columns: 0..3 = X1..X4 (exogenous, correlated, parents of Y), 4 = Z (exogenous, not a parent),
5 = M = X1*Z + noise (mediator, parent of Y), 6 = C = Y + X3*X4 + noise (child of Y, descendant).
Pa(Y) = {X1, X2, X3, X4, M}."""
import numpy as np

NAMES = ["X1", "X2", "X3", "X4", "Z", "M", "C"]
PARENTS = [0, 1, 2, 3, 5]
REGIMES = ["null_linear", "null_nonlinear", "null_hetero", "direct_linear", "direct_nonlinear"]
DIRECT = {"null_linear": [], "null_nonlinear": [], "null_hetero": [], "direct_linear": [(0, 1)],
          "direct_nonlinear": [(0, 2)]}


def generate(regime, n, seed, rho=0.5):
    rng = np.random.default_rng(seed)
    cov = np.full((4, 4), rho) + (1 - rho) * np.eye(4)
    X = rng.multivariate_normal(np.zeros(4), cov, size=n)
    Z = rng.normal(size=n)
    M = X[:, 0] * Z + 0.7 * rng.normal(size=n)
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    sd = 1.0
    if regime == "null_linear":
        f = x1 + x2 + x3
    elif regime == "null_nonlinear":
        f = np.sin(2 * x1) + x2 ** 2 + np.abs(x3)
    elif regime == "null_hetero":
        f = x1 + x2; sd = 0.5 + np.abs(x1 * x2)
    elif regime == "direct_linear":
        f = x1 + x2 + x3 + 0.4 * x1 * x2
    elif regime == "direct_nonlinear":
        f = np.sin(2 * x1) + x2 ** 2 + np.abs(x3) + 0.8 * np.sin(x1) * np.tanh(1.5 * x3)
    else:
        raise ValueError(regime)
    Y = f + M + sd * rng.normal(size=n)
    C = Y + X[:, 2] * X[:, 3] + 0.5 * rng.normal(size=n)
    return np.column_stack([X, Z, M, C]), Y


def truth(regime, pair):
    """'direct' if both are parents and interact in f_Y; else 'not_direct'."""
    return "direct" if tuple(sorted(pair)) in DIRECT[regime] else "not_direct"
