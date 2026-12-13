import numpy as np
from scipy.stats import kstest

from dice_causal.orthogonal import null_sieve, residualise, sieve_orth_multi, sieve_orth_test


def _sim(n, beta, seed, rho=0.0):
    rng = np.random.default_rng(seed)
    x1, x2, w = rng.normal(size=(3, n)); x2 = rho * x1 + np.sqrt(1 - rho ** 2) * x2
    y = np.sin(w) + x1 ** 2 / 2 + np.tanh(x2) + w * x1 + beta * x1 * x2 + rng.normal(size=n)
    return x1, x2, w[:, None], y


def test_sieve_spans_additive_functions_exactly_in_sample():
    rng = np.random.default_rng(0); x1, x2, w = rng.normal(size=(3, 500))
    S = np.column_stack([np.ones(500), null_sieve(x1, x2, w[:, None], 6)])
    f = (x1 ** 3 - x1 * w) + (2 * x2 - w ** 2)          # cubic, within the cubic tensor-spline span
    assert np.abs(residualise(f, S)).max() < 1e-8
    assert np.abs(residualise(x1 * x2, S)).std() > 0.5   # the interaction is not in the span


def test_residual_is_orthogonal_to_sieve():
    rng = np.random.default_rng(1); x1, x2, w = rng.normal(size=(3, 400))
    S = np.column_stack([np.ones(400), null_sieve(x1, x2, w[:, None], 6)]); e = residualise(rng.normal(size=400), S)
    assert np.abs(S.T @ e).max() < 1e-8


def test_numerator_identity_sum_psi_equals_sum_residual_times_e():
    """sum_k (Y_k - m0_k) e_k == sum_k r_k e_k with r = (I-P)(Y - m0): adding any span function to Y - m0 is irrelevant."""
    rng = np.random.default_rng(2); x1, x2, w = rng.normal(size=(3, 500)); W = w[:, None]
    S = np.column_stack([np.ones(500), null_sieve(x1, x2, W, 6)])
    e = residualise(rng.normal(size=500), S); res = rng.normal(size=500); g = S @ rng.normal(size=S.shape[1])
    assert abs((res * e).sum() - ((res + g) * e).sum()) < 1e-8
    assert abs((res * e).sum() - (residualise(res, S) * e).sum()) < 1e-8


def test_null_calibration_small():
    z = [sieve_orth_test(*_sim(900, 0.0, s, rho=0.5), seed=s).z for s in range(30)]
    assert abs(np.mean(z)) < 0.6 and 0.6 < np.std(z) < 1.5
    assert kstest(z, "norm").pvalue > 0.001


def test_power_strong_interaction():
    r = sieve_orth_test(*_sim(1500, 0.6, 5), seed=0)
    assert r.p_value < 1e-4


def test_multi_shares_fits_and_matches_single():
    x1, x2, W, y = _sim(900, 0.3, 7)
    m = sieve_orth_multi(x1, x2, W, y, seed=3, variants={"a": {}, "b": dict(n_basis=4)})
    s = sieve_orth_test(x1, x2, W, y, seed=3)
    assert abs(m["a"].z - s.z) < 1e-10 and m["a"].z != m["b"].z


def test_oracle_m0_variant_runs():
    x1, x2, W, y = _sim(600, 0.0, 9)
    orc = np.sin(W[:, 0]) + x1 ** 2 / 2 + np.tanh(x2) + W[:, 0] * x1
    assert np.isfinite(sieve_orth_test(x1, x2, W, y, m0="oracle", m0_oracle=orc).z)
