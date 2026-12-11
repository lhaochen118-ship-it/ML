"""Synthetic generators for CISIR J2/J3 (spec 06 'Dataset protocol').

p=64, G=8, Rademacher X independent of a balanced (or imbalanced) observed context, Gaussian noise sd 1,
three disjoint pairs at RANDOM locations (seeded), amplitudes 1, .8, .6 as in the pilot:
  shared    : a_k(c) = amp_k                               (constant)
  switch    : a_k(c) = amp_k * H[c, w_k]   (random non-constant Walsh column)
  localized : a_k(c) = amp_k * sqrt(G) * 1[c = g_k]   (random distinct contexts)
  mixed     : pair 0 shared (1.0), pair 1 Walsh contrast (.8), pair 2 localized (.6)  [pilot 'mixed']
  null      : no signal
Every dataset's RNG comes from SeedSequence([seed, regime_code, n]) so items are independent and
bit-identical whether run serially or in a process pool.
"""
import numpy as np
from scipy.linalg import hadamard

REGIME_CODE = {"null": 0, "shared": 1, "switch": 2, "localized": 3, "mixed": 4, "null_imbalanced": 5}
AMPS = (1.0, 0.8, 0.6)
IMBALANCED_PI = (0.03, 0.05, 0.08, 0.12, 0.14, 0.16, 0.18, 0.24)   # min pi = .03 (spec 06), sums to 1


def _contexts(rng, n, G, pi):
    if pi is None:
        counts = np.full(G, n // G)
        counts[: n - counts.sum()] += 1
    else:
        pi = np.asarray(pi, float)
        counts = np.floor(pi * n).astype(int)
        rem = n - counts.sum()
        frac = pi * n - counts
        counts[np.argsort(-frac, kind="stable")[:rem]] += 1
    c = np.repeat(np.arange(G), counts)
    rng.shuffle(c)
    return c


def truth(rng, regime, p, G):
    """random pair locations and coefficient functions; returns pairs [(i,j)], coef (3, G), types"""
    if regime in ("null", "null_imbalanced"):
        return [], np.zeros((0, G)), []
    feats = rng.permutation(p)[:6]
    pairs = [tuple(sorted((int(feats[2 * a]), int(feats[2 * a + 1])))) for a in range(3)]
    H = hadamard(G).astype(float)
    wcols = rng.choice(np.arange(1, G), 3, replace=False)
    lctx = rng.choice(G, 3, replace=False)
    coef = np.zeros((3, G))
    if regime == "shared":
        types = ["shared"] * 3
    elif regime == "switch":
        types = ["switch"] * 3
    elif regime == "localized":
        types = ["localized"] * 3
    elif regime == "mixed":
        types = ["shared", "switch", "localized"]
    else:
        raise ValueError(regime)
    for a, t in enumerate(types):
        if t == "shared":
            coef[a] = AMPS[a]
        elif t == "switch":
            coef[a] = AMPS[a] * H[:, wcols[a]]
        else:
            coef[a, lctx[a]] = AMPS[a] * np.sqrt(G)
    return pairs, coef, types


def draw(rng, n, p, G, pairs, coef, pi, noise):
    X = rng.choice(np.array([-1.0, 1.0]), (n, p))
    c = _contexts(rng, n, G, pi)
    s = np.zeros(n)
    for a, (i, j) in enumerate(pairs):
        s += coef[a, c] * X[:, i] * X[:, j]
    y = s + noise * rng.normal(size=n)
    return X, c, y, s


def make_dataset(seed, regime, n, n_test=4096, p=64, G=8, noise=1.0):
    pi = IMBALANCED_PI if regime == "null_imbalanced" else None
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), REGIME_CODE[regime], int(n)]))
    pairs, coef, types = truth(rng, regime, p, G)
    X, c, y, s = draw(rng, n, p, G, pairs, coef, pi, noise)
    Xt, ct, yt, st = draw(rng, n_test, p, G, pairs, coef, pi, noise)
    return {"X": X, "c": c, "y": y, "signal": s, "Xt": Xt, "ct": ct, "yt": yt, "st": st,
            "pairs": pairs, "coef": coef, "types": types, "p": p, "G": G, "pi_gen": pi,
            "seed": int(seed), "regime": regime, "n": int(n)}


def dataset_hash(d):
    import hashlib
    h = hashlib.sha256()
    for k in ("X", "c", "y", "Xt", "ct", "yt"):
        h.update(np.ascontiguousarray(d[k]).tobytes())
    return h.hexdigest()
