"""Diamond-style baseline (NOT the official Diamond implementation): second-order Gaussian model-X knockoffs
(equicorrelated, estimated covariance), LightGBM fit on [X, X~], pair importance = mean |double difference| of the
fit, pair statistic W_ij = I(i,j) - I(i~,j~), knockoff+ threshold at level q over the full pair family."""
import itertools
import numpy as np
from .learners import fit_lgbm


def gaussian_knockoffs(X, rng):
    mu = X.mean(0); sd = X.std(0) + 1e-12; Z = (X - mu) / sd
    S = np.corrcoef(Z, rowvar=False); lam = np.linalg.eigvalsh(S).min()
    s = min(1.0, 2 * lam) * 0.999; Si = np.linalg.inv(S)
    Ck = 2 * s * np.eye(len(S)) - s * s * Si
    Ck = (Ck + Ck.T) / 2; w, V = np.linalg.eigh(Ck); Lc = V * np.sqrt(np.clip(w, 0, None))
    Zk = Z - s * Z @ Si + rng.normal(size=Z.shape) @ Lc.T
    return Zk * sd + mu


def pair_importance(model, X, i, j, rng, n_eval=300, n_mc=2):
    idx = rng.integers(len(X), size=n_eval); Xe = X[idx]; base = model.predict(Xe); tot = np.zeros(n_eval)
    for _ in range(n_mc):
        a = X[rng.integers(len(X), size=n_eval), i]; b = X[rng.integers(len(X), size=n_eval), j]
        Xi = Xe.copy(); Xi[:, i] = a; Xj = Xe.copy(); Xj[:, j] = b; Xij = Xi.copy(); Xij[:, j] = b
        tot += base - model.predict(Xi) - model.predict(Xj) + model.predict(Xij)
    return float(np.mean(np.abs(tot / n_mc)))


def knockoff_pairs(X, y, cols, qs, seed):
    rng = np.random.default_rng(seed); Xs = X[:, cols]; Xk = gaussian_knockoffs(Xs, rng); d = len(cols)
    m = fit_lgbm(np.hstack([Xs, Xk]), y, seed); full = np.hstack([Xs, Xk])
    pairs = list(itertools.combinations(range(d), 2)); W = np.empty(len(pairs))
    for t, (i, j) in enumerate(pairs):
        W[t] = pair_importance(m, full, i, j, rng) - pair_importance(m, full, d + i, d + j, rng)
    out = {}
    for q in qs:
        thr = np.inf
        for tcand in np.sort(np.abs(W[W != 0])):
            if (1 + np.sum(W <= -tcand)) / max(1, np.sum(W >= tcand)) <= q:
                thr = tcand; break
        out[q] = {(cols[i], cols[j]) for (i, j), w in zip(pairs, W) if w >= thr}
    return out, pairs, W
