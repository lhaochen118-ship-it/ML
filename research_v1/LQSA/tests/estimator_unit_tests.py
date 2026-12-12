"""L1 unit tests (run: python estimator_unit_tests.py  or  pytest estimator_unit_tests.py)."""
import itertools, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import lqsa_core as L  # noqa: E402


def _toy(N=10, seed=0):
    rng = np.random.default_rng(seed)
    p0, p1 = rng.uniform(0.05, 0.95, N), rng.uniform(0.05, 0.95, N)
    y = (rng.random(N) < 0.5).astype(float)
    return p0, p1, y


def test_ht_exact_unbiasedness_enumeration():
    """E[Delta_hat] == Delta exactly, by enumerating all 2^N query patterns."""
    for design in ["uniform", "disagreement"]:
        p0, p1, y = _toy()
        d = L.paired_diff(p0, p1, y)
        pi = L.design_uniform(p0, p1, 4) if design == "uniform" else L.design_disagreement(p0, p1, 4)
        assert np.all(pi > 0)
        E, E2 = 0.0, 0.0
        for pat in itertools.product([0, 1], repeat=len(pi)):
            Q = np.array(pat, dtype=bool)
            prob = np.prod(np.where(Q, pi, 1 - pi))
            est = L.ht_estimate(np.where(Q, d, np.nan), pi, Q)
            E += prob * est
            E2 += prob * est ** 2
        assert abs(E - d.mean()) < 1e-12, (design, E, d.mean())
        assert abs((E2 - E ** 2) - L.ht_design_variance(d, pi)) < 1e-12


def test_brier_variance_identity_and_envelope():
    """Var[d|x] = 4 (p0-p1)^2 eta(1-eta) <= (p0-p1)^2, exact on a grid."""
    g = np.linspace(0, 1, 41)
    for p0, p1, eta in itertools.product(g, g, g):
        d1, d0 = L.paired_diff(p0, p1, 1.0), L.paired_diff(p0, p1, 0.0)
        mean = eta * d1 + (1 - eta) * d0
        var = eta * (d1 - mean) ** 2 + (1 - eta) * (d0 - mean) ** 2
        assert abs(var - 4 * (p0 - p1) ** 2 * eta * (1 - eta)) < 1e-12
        assert var <= (p0 - p1) ** 2 + 1e-12


def test_range_bound_holds():
    g = np.linspace(0, 1, 51)
    for p0, p1 in itertools.product(g, g):
        B = L.diff_range_bound(np.array([p0]), np.array([p1]))[0]
        for y in (0.0, 1.0):
            assert abs(L.paired_diff(p0, p1, y)) <= B + 1e-12
        assert B <= 2 * abs(p0 - p1) + 1e-12


def test_design_budget_and_floor():
    rng = np.random.default_rng(1)
    p0, p1 = rng.uniform(size=5000), rng.uniform(size=5000)
    for b in [50, 250, 500]:
        pi = L.design_disagreement(p0, p1, b, floor_frac=0.1)
        assert abs(pi.sum() - b) < 1e-6 * b + 1e-6
        assert pi.min() >= 0.1 * b / 5000 - 1e-12 and pi.max() <= 1


def test_identical_models_zero():
    p = np.random.default_rng(2).uniform(size=100)
    y = (np.random.default_rng(3).random(100) < p).astype(float)
    assert np.allclose(L.paired_diff(p, p, y), 0)


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("PASS", f.__name__)
    print(f"{len(fns)}/{len(fns)} tests passed")
