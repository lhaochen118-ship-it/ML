"""Unit tests for dice_causal. Run from research_v2/DICE_Causal:  python3 -m pytest -q dice_causal/tests"""
import numpy as np
import pytest

from dice_causal import fit_null_model, ols_product_test, pair_interaction_test


def _data(n, beta, seed, hetero=False):
    rng = np.random.default_rng(seed)
    x1, x2, w = rng.normal(size=(3, n))
    noise = rng.normal(size=n) * ((0.5 + 0.5 * np.abs(x1 * x2)) if hetero else 1.0)
    y = np.sin(x1) + x2 ** 2 + w + 0.5 * x1 * w + beta * x1 * x2 + noise
    return x1, x2, w, y


def test_null_model_is_exactly_additive_in_pair():
    """Constrained boosting must have zero mixed finite difference in (x_i, x_j) at any fixed w."""
    x1, x2, w, y = _data(3000, 1.0, 0)
    D = np.column_stack([x1, x2, w]); m0 = fit_null_model(D, y)
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, a2, b, b2, ww = rng.normal(size=5)
        pts = np.array([[a, b, ww], [a2, b, ww], [a, b2, ww], [a2, b2, ww]])
        f = m0.predict(pts)
        assert abs(f[0] - f[1] - f[2] + f[3]) < 1e-9


def test_unconstrained_model_can_interact():
    from dice_causal.estimator import _learner
    x1, x2, w, y = _data(3000, 1.0, 2)
    m1 = _learner(None, 0, None).fit(np.column_stack([x1, x2, w]), y)
    f = m1.predict(np.array([[1, 1, 0], [-1, 1, 0], [1, -1, 0], [-1, -1, 0.]]))
    assert f[0] - f[1] - f[2] + f[3] > 1.0  # true value 4*beta = 4


def test_detects_strong_interaction():
    x1, x2, w, y = _data(2000, 0.6, 3)
    r = pair_interaction_test(x1, x2, w, y, seed=0)
    assert r.p_value < 1e-3 and r.z > 3


def test_null_pvalues_not_degenerate_and_reasonable():
    ps = [pair_interaction_test(*_data(1000, 0.0, 100 + s), seed=s).p_value for s in range(30)]
    ps = np.array(ps)
    assert np.all((ps >= 0) & (ps <= 1))
    assert (ps < 0.05).mean() <= 0.2       # loose smoke check; calibration is measured in run_d2.py
    assert ps.std() > 0.05                  # not collapsed to a constant


def test_heteroskedastic_null_runs():
    x1, x2, w, y = _data(1000, 0.0, 7, hetero=True)
    r = pair_interaction_test(x1, x2, w, y, seed=0)
    assert 0 <= r.p_value <= 1 and np.isfinite(r.z)


def test_ols_product_recovers_coefficient():
    rng = np.random.default_rng(0); n = 4000
    x1, x2, w = rng.normal(size=(3, n)); y = x1 + x2 + w + 0.8 * x1 * x2 + rng.normal(size=n)
    b, p = ols_product_test(x1, x2, w, y)
    assert abs(b - 0.8) < 0.08 and p < 1e-10


def test_input_validation_shapes():
    x1, x2, w, y = _data(400, 0.0, 9)
    r = pair_interaction_test(x1, x2, None, y, seed=0)  # empty conditioning set allowed
    assert 0 <= r.p_value <= 1


def test_two_fold_scheme_is_anticonservative_documented():
    """Regression record: the naive two-fold scheme over-rejects under H0 (reason in D2_report.md)."""
    zs = [pair_interaction_test(*_data(1000, 0.0, 300 + s), seed=s, scheme="two_fold").z for s in range(10)]
    assert np.mean(zs) > 1.0


def test_three_way_requires_three_folds():
    with pytest.raises(ValueError):
        pair_interaction_test(*_data(300, 0.0, 1), n_folds=2)


def test_linear_first_learner_stays_in_null_class():
    """linear_first = OLS + constrained boosting; a linear term is additive, so the fit must stay in N."""
    from dice_causal.estimator import _learner, additive_pair_constraints
    rng = np.random.default_rng(3)
    X = rng.normal(size=(1500, 3)); y = X[:, 0] * X[:, 1] + X[:, 2] + rng.normal(size=1500)
    m = _learner(additive_pair_constraints(3), 0, dict(linear_first=True)).fit(X, y)
    a, b = np.array([-1.0, 1.0]), np.array([-1.0, 1.0])
    G = np.array([[m.predict(np.array([[ai, bj, 0.3]]))[0] for bj in b] for ai in a])
    assert abs(G[1, 1] - G[1, 0] - G[0, 1] + G[0, 0]) < 1e-8
