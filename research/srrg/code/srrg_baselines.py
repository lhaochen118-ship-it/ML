"""Baseline adapters shared by A4 (contextual baselines) and B2/C1 (real data). fit(X,y) / predict(X).
Every adapter exposes .name, .config and versions() for provenance. Preprocessing (train-only standardisation)
is done by the caller; adapters never see validation/test labels."""
import numpy as np

CATBOOST_CONFIGS = [{}, {"depth": 4}, {"depth": 8}]                 # default + 2 predefined alternatives
RIDGE_CONFIGS = [{"alpha": 1.0}, {"alpha": 0.01}, {"alpha": 0.1}, {"alpha": 10.0}, {"alpha": 100.0},
                 {"alpha": 1000.0}]                                  # default + 5 predefined


class CatBoostAdapter:
    name = "catboost"

    def __init__(self, config=None, seed=0, threads=1):
        self.config = dict(config or {})
        self.seed, self.threads = seed, threads

    def fit(self, X, y):
        from catboost import CatBoostRegressor
        self.m = CatBoostRegressor(loss_function="RMSE", random_seed=self.seed, thread_count=self.threads,
                                   verbose=False, allow_writing_files=False, **self.config)
        self.m.fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, float))


class RidgeAdapter:
    name = "ridge"

    def __init__(self, config=None, seed=0):
        self.config = dict(config or {"alpha": 1.0})

    def fit(self, X, y):
        from sklearn.linear_model import Ridge
        self.m = Ridge(**self.config).fit(np.asarray(X, float), np.asarray(y, float))
        return self

    def predict(self, X):
        return self.m.predict(np.asarray(X, float))


class XRFMAdapter:
    """optional (pip xrfm); only used if importable"""
    name = "xrfm"

    def __init__(self, config=None, seed=0):
        self.config = dict(config or {})
        self.seed = seed

    def fit(self, X, y, X_val=None, y_val=None):
        import torch
        from xrfm import xRFM
        torch.manual_seed(self.seed)
        self.m = xRFM(**self.config)
        Xt = torch.tensor(np.asarray(X, np.float32))
        yt = torch.tensor(np.asarray(y, np.float32)).reshape(-1, 1)
        if X_val is None:
            self.m.fit(Xt, yt, Xt, yt)
        else:
            self.m.fit(Xt, yt, torch.tensor(np.asarray(X_val, np.float32)),
                       torch.tensor(np.asarray(y_val, np.float32)).reshape(-1, 1))
        return self

    def predict(self, X):
        import torch
        return np.asarray(self.m.predict(torch.tensor(np.asarray(X, np.float32)))).reshape(-1)


def versions():
    out = {}
    for m in ("numpy", "scipy", "sklearn", "catboost", "xrfm", "torch"):
        try:
            mod = __import__(m)
            out[m] = getattr(mod, "__version__", "?")
        except Exception:
            out[m] = None
    return out


def select_by_val(make, configs, Xtr, ytr, Xva, yva):
    """fit every predefined config on train, pick lowest validation RMSE (ties -> earliest = default)"""
    best, tried = None, []
    for c in configs:
        m = make(c).fit(Xtr, ytr)
        r = float(np.sqrt(np.mean((m.predict(Xva) - yva) ** 2)))
        tried.append({"config": c, "val_rmse": r})
        if best is None or r < best[1]:
            best = (m, r, c)
    return best[0], best[2], tried
