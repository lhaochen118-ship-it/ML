import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dice_causal.estimator import DSITester, _oof_additive

def test_additive_class_cannot_absorb_interaction():
    rng = np.random.default_rng(0); X = rng.normal(size=(1500, 3)); t = X[:, 0] * X[:, 1]
    r = _oof_additive(X, t, 0, 1, seed=1)
    assert np.corrcoef(r, t)[0, 1] > 0.8  # interaction survives the additive-in-(0,1) fit

def test_detects_strong_interaction_and_not_additive_pair():
    rng = np.random.default_rng(1); X = rng.normal(size=(2000, 3))
    y = X[:, 0] + np.sin(X[:, 1]) + X[:, 2] ** 2 + 1.0 * X[:, 0] * X[:, 1] + rng.normal(size=2000)
    t = DSITester(X, y, [0, 1, 2], seed=2)
    assert t.test(0, 1)["p"] < 1e-4
    assert t.test(1, 2)["p"] > 0.01

if __name__ == "__main__":
    test_additive_class_cannot_absorb_interaction(); test_detects_strong_interaction_and_not_additive_pair(); print("estimator tests passed")
