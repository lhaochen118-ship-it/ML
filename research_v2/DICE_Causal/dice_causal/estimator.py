"""DICE-CAUSAL D2: cross-fitted test for a direct structural interaction (DSI) between parents i, j of Y.

H0_ij: m(x)=E[Y|X_S=x] is additive in (x_i, x_j) given W=S\\{i,j}, i.e. m = g1(x_i,w) + g2(x_j,w).
Statistic (GCM-type with an estimated direction):
  split A/B; on A fit unconstrained m_hat and build direction h(x) = pure (i,j) interaction of m_hat
  (double difference averaged over marginal draws), or h = centred product (baseline direction);
  on B compute out-of-fold residuals of Y and of h against the additive-in-(i,j) null class
  (LightGBM with interaction_constraints [[i]+W, [j]+W]); T = mean(R_y * R_h), one-sided z test.
  Under H0, E[R_y R_h] = E[eps * R_h] + product of nuisance errors -> 0 for ANY h fitted on A.
Cross-fitting: swap A/B; combine p = min(1, 2 min(p1, p2)) (valid under arbitrary dependence).
Validity needs the product of nuisance L2 errors to be o(n^-1/2) (stated assumption, not proved here).
"""
import numpy as np
from scipy.stats import norm
from . import learners as _L
from .learners import fit as _fitl, LGB  # noqa: F401  (LGB re-exported for configs)

# v1 = estimator used for the first D2 run (type-I inflated, see D2_report.md);
# rev2 = chosen on DEV seeds (scripts/d2_dev_calib.py, variant v6) before the D2 rerun on the original seeds.
PRESETS = {"v1": dict(learner="lgbm", scheme="oof", k_oof=2, lgb={}),
           "rev2": dict(learner="lgbm_lin", scheme="split3", k_oof=2,
                        lgb=dict(n_estimators=500, learning_rate=0.03, num_leaves=7, min_child_samples=10))}


def configure(preset):
    """Set the global LightGBM params for a preset; return DSITester kwargs. Call at the start of each worker job."""
    c = PRESETS[preset]; _L.LGB.clear(); _L.LGB.update(_L.LGB_BASE); _L.LGB.update(c["lgb"])
    return dict(learner=c["learner"], scheme=c["scheme"], k_oof=c["k_oof"])


def _fit(X, y, seed, constraints=None, learner="lgbm"):
    return _fitl(learner, X, y, seed, constraints)


def _oof_additive(X, t, i, j, seed, k=2, learner="lgbm"):
    """Out-of-fold predictions of target t from the additive-in-(i,j) class on X (local column indices)."""
    W = [c for c in range(X.shape[1]) if c not in (i, j)]
    cons = [[i] + W, [j] + W]
    pred = np.empty(len(t)); rng = np.random.default_rng(seed)
    folds = rng.permutation(len(t)) % k
    for f in range(k):
        tr, te = folds != f, folds == f
        pred[te] = _fit(X[tr], t[tr], seed + f, cons, learner).predict(X[te])
    return t - pred


def _direction(m, Xfit, Xev, i, j, kind, seed, n_mc=8):
    if kind == "product":
        return (Xev[:, i] - Xfit[:, i].mean()) * (Xev[:, j] - Xfit[:, j].mean())
    # Same RNG draw order as the original loop (ai, bj per Monte-Carlo step); all 3*n_mc+1 predictions are made in a
    # single predict call on a stacked matrix (identical values, far fewer model calls - matters for GPU learners).
    rng = np.random.default_rng(seed); n = len(Xev); blocks = [Xev]
    for _ in range(n_mc):
        ai = Xfit[rng.integers(len(Xfit), size=n), i]; bj = Xfit[rng.integers(len(Xfit), size=n), j]
        Xi = Xev.copy(); Xi[:, i] = ai
        Xj = Xev.copy(); Xj[:, j] = bj
        Xij = Xi.copy(); Xij[:, j] = bj
        blocks += [Xi, Xj, Xij]
    pr = m.predict(np.vstack(blocks)).reshape(-1, n)
    base, rest = pr[0], pr[1:].reshape(n_mc, 3, n)
    return (base - rest[:, 0] - rest[:, 1] + rest[:, 2]).mean(0)


class DSITester:
    """Tests all pairs within a conditioning set S (column indices of X). Unconstrained fits are shared across pairs."""

    def __init__(self, X, y, S, seed=0, learner="lgbm", k_oof=2, scheme="oof"):
        """scheme='oof' (v1): 2 halves, OOF residuals on the evaluation half (variance under-estimated, see D2 report).
        scheme='split3' (rev2): thirds A/B/C rotated; A fits m_hat and h, B fits the additive nuisances, C evaluates.
        Conditional on A and B the products on C are iid, so the plug-in variance is valid; p = min(1, 3 min p_r)."""
        self.learner = learner; self.k_oof = k_oof; self.scheme = scheme
        self.X = np.asarray(X, float)[:, S]; self.y = np.asarray(y, float); self.S = list(S); self.seed = seed
        rng = np.random.default_rng(seed); perm = rng.permutation(len(y))
        if scheme == "split3":
            t = np.array_split(perm, 3); self.splits = [(t[r], t[(r + 1) % 3], t[(r + 2) % 3]) for r in range(3)]
        else:
            h = len(y) // 2; self.splits = [(perm[:h], perm[h:]), (perm[h:], perm[:h])]
        self.m = [_fit(self.X[sp[0]], self.y[sp[0]], seed + 11 * s, None, learner) for s, sp in enumerate(self.splits)]

    def _test_split3(self, i, j, kind):
        ps, zs = [], []; W = [c for c in range(self.X.shape[1]) if c not in (i, j)]; cons = [[i] + W, [j] + W]
        for s, (a, b, c) in enumerate(self.splits):
            Xa, Xb, Xc = self.X[a], self.X[b], self.X[c]
            hb = _direction(self.m[s], Xa, Xb, i, j, kind, self.seed + 101 * s)
            hc = _direction(self.m[s], Xa, Xc, i, j, kind, self.seed + 103 * s)
            ry = self.y[c] - _fit(Xb, self.y[b], self.seed + 7 * s, cons, self.learner).predict(Xc)
            rh = hc - _fit(Xb, hb, self.seed + 13 * s, cons, self.learner).predict(Xc)
            prod = ry * rh; sd = prod.std(ddof=1)
            z = 0.0 if sd == 0 else np.sqrt(len(prod)) * prod.mean() / sd
            zs.append(z); ps.append(1 - norm.cdf(z))
        return dict(p=min(1.0, 3 * min(ps)), p_split1=ps[0], z1=zs[0], z2=zs[1], z3=zs[2])

    def test(self, gi, gj, kind="flex"):
        """gi, gj: global column ids (must be in S). Returns dict with combined and single-split p-values."""
        i, j = self.S.index(gi), self.S.index(gj); ps, zs = [], []
        if self.scheme == "split3":
            return self._test_split3(i, j, kind)
        for s, (a, b) in enumerate(self.splits):
            Xa, Xb, yb = self.X[a], self.X[b], self.y[b]
            hb = _direction(self.m[s], Xa, Xb, i, j, kind, self.seed + 101 * s)
            ry = _oof_additive(Xb, yb, i, j, self.seed + 7 * s, k=self.k_oof, learner=self.learner)
            rh = _oof_additive(Xb, hb, i, j, self.seed + 13 * s, k=self.k_oof, learner=self.learner)
            prod = ry * rh; sd = prod.std(ddof=1)
            z = 0.0 if sd == 0 else np.sqrt(len(prod)) * prod.mean() / sd
            zs.append(z); ps.append(1 - norm.cdf(z))
        return dict(p=min(1.0, 2 * min(ps)), p_split1=ps[0], z1=zs[0], z2=zs[1])


def ols_pairwise_pvalues(X, y, S, pairs):
    """Baseline: OLS of y on linear terms of S + all pairwise products within S; HC3 two-sided p for each pair."""
    import statsmodels.api as sm
    X = np.asarray(X, float); cols = [X[:, c] for c in S]; names = [("lin", c) for c in S]
    for a in range(len(S)):
        for b in range(a + 1, len(S)):
            cols.append(X[:, S[a]] * X[:, S[b]]); names.append(("prod", S[a], S[b]))
    D = sm.add_constant(np.column_stack(cols)); fit = sm.OLS(y, D).fit(cov_type="HC3")
    idx = {n: k + 1 for k, n in enumerate(names)}
    return {pr: float(fit.pvalues[idx[("prod",) + tuple(sorted(pr, key=S.index))]]) for pr in pairs}
