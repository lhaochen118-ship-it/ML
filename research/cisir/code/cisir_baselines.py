"""Fair dictionary controls for CISIR J3 (spec 06 'Baselines'), all on the SAME candidate atoms, train data,
discovery/calibration split and term budget (<= 32 atoms, <= 8 pairs):
  * union elastic net over the union dictionary {Walsh, local} x all pairs (key equivalence control);
    alpha chosen on the calibration split among path points within budget; EN coefficients and ridge refit
  * group lasso across context coefficients (one group = one pair's G local atoms), lambda chosen the same way
  * global dictionary choice by validation (one family for all pairs) -> evaluated in the J3 job
Atom correlations with any residual come from grouped conditional moments (one GEMM per context), so
KKT checks over all ~32k atoms are cheap; the explicit design is only built for the working set.
"""
import numpy as np
from sklearn.linear_model import ElasticNet
import cisir_core as cc


class AtomSpace:
    """atoms (family f, pair p, k): z_p * B_f(c, k) / s_fpk, s from the fitting set (RMS, no centering)."""

    def __init__(self, Xs, c, G, bases, families):
        self.Xs, self.c, self.G = Xs, np.asarray(c, int), G
        self.n, self.p = Xs.shape
        self.families = list(families)
        self.bases = {f: bases[f] for f in self.families}
        self.gd = cc.GroupedData(Xs, self.c, G)
        M2 = cc.GroupedData(Xs * Xs, self.c, G).moments(np.ones(self.n))     # (P, G): mean z^2 per context
        self.P = M2.shape[0]
        self.scale, self.offset = {}, {}
        off = 0
        for f in self.families:
            B = self.bases[f]
            s = np.sqrt(np.maximum(M2 @ (B * B), 0.0))
            s[s < 1e-12] = np.inf                                               # empty atom -> zero column
            self.scale[f] = s
            self.offset[f] = off
            off += self.P * B.shape[1]
        self.n_atoms = off
        self.I, self.J = cc.pair_index(self.p)

    def decode(self, a):
        for f in reversed(self.families):
            if a >= self.offset[f]:
                q = self.bases[f].shape[1]
                r = a - self.offset[f]
                return f, r // q, r % q
        raise IndexError(a)

    def grad(self, r):
        """(1/n) A^T r for every atom"""
        M = self.gd.moments(r)
        return np.concatenate([((M @ self.bases[f]) / self.scale[f]).ravel() for f in self.families])

    def columns(self, ids, Xs=None, c=None):
        Xs = self.Xs if Xs is None else Xs
        c = self.c if c is None else np.asarray(c, int)
        out = np.empty((len(Xs), len(ids)))
        for j, a in enumerate(ids):
            f, p, k = self.decode(int(a))
            out[:, j] = Xs[:, self.I[p]] * Xs[:, self.J[p]] * self.bases[f][c, k] / self.scale[f][p, k]
        return out

    def selection_of(self, ids):
        """CISIR-style selection list [(pair, family, atoms)] for a set of atom ids"""
        d = {}
        for a in sorted(int(x) for x in ids):
            f, p, k = self.decode(a)
            d.setdefault((p, f), []).append(int(k))
        return [(p, f, ks) for (p, f), ks in sorted(d.items())]


def _budget_ok(space, ids, max_terms, max_pairs):
    pairs = {space.decode(int(a))[1] for a in ids}
    return len(ids) <= max_terms and len(pairs) <= max_pairs


# ------------------------------------------------------------------------------------- elastic net
def enet_fit(space, y, alpha, l1_ratio, ws, max_rounds=30):
    """exact EN on all atoms via working set + KKT check over every atom"""
    ws = sorted({int(a) for a in ws})
    for _ in range(max_rounds):
        A = space.columns(ws) if ws else np.zeros((space.n, 0))
        if ws:
            m = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, fit_intercept=True, max_iter=50000, tol=1e-8)
            m.fit(A, y)
            coef, b0 = m.coef_.copy(), float(m.intercept_)
            r = y - b0 - A @ coef
        else:
            coef, b0 = np.zeros(0), float(np.mean(y))
            r = y - b0
        g = np.abs(space.grad(r))
        g[ws] = 0.0
        viol = np.flatnonzero(g > alpha * l1_ratio * (1 + 1e-6))
        if len(viol) == 0:
            nz = np.abs(coef) > 0
            return [ws[j] for j in np.flatnonzero(nz)], coef[nz], b0
        viol = viol[np.argsort(-g[viol])][:256]
        ws = sorted(set(ws) | set(viol.tolist()))
    raise RuntimeError("EN working set did not converge")


def enet_path(space, y, l1_ratio=0.5, n_alpha=100, ratio=0.01, stop_terms=48):
    yc = y - y.mean()
    amax = np.max(np.abs(space.grad(yc))) / l1_ratio
    alphas = amax * np.geomspace(1.0, ratio, n_alpha)[1:]
    path, active = [], []
    for a in alphas:
        g = np.abs(space.grad(yc if not path else y - path[-1]["b0"] - space.columns(path[-1]["ids"]) @ path[-1]["coef"]))
        init = set(active) | set(np.argsort(-g)[:64].tolist())
        ids, coef, b0 = enet_fit(space, y, a, l1_ratio, init)
        path.append({"alpha": float(a), "ids": ids, "coef": coef, "b0": b0})
        active = ids
        if len(ids) > stop_terms:
            break
    return path


def enet_select(space_d, yd, Xs_val, c_val, y_val, space_f, y, max_terms, max_pairs, l1_ratio=0.5):
    """alpha by calibration-split MSE among budget-feasible path points (path on discovery), then EN on the
    full training data at that alpha (falling back to the nearest larger feasible alpha)."""
    path = enet_path(space_d, yd, l1_ratio)
    best, best_mse = None, np.inf
    for pt in path:
        if not pt["ids"] or not _budget_ok(space_d, pt["ids"], max_terms, max_pairs):
            continue
        pred = pt["b0"] + space_d.columns(pt["ids"], Xs_val, c_val) @ pt["coef"]
        mse = float(np.mean((y_val - pred) ** 2))
        if mse < best_mse:
            best, best_mse = pt, mse
    if best is None:
        return {"ids": [], "coef": np.zeros(0), "b0": float(np.mean(y)), "alpha": None, "val_mse": None}
    ids, coef, b0 = enet_fit(space_f, y, best["alpha"], l1_ratio, best["ids"])
    alpha = best["alpha"]
    while ids and not _budget_ok(space_f, ids, max_terms, max_pairs):
        alpha *= 1.25
        ids, coef, b0 = enet_fit(space_f, y, alpha, l1_ratio, ids)
    return {"ids": ids, "coef": coef, "b0": b0, "alpha": alpha, "val_mse": best_mse}


# ------------------------------------------------------------------------------------- group lasso
def glasso_fit(space, y, lam, active, tol=1e-9, max_sweeps=2000, max_rounds=30):
    """(1/2n)||y - b0 - sum_p Z_p beta_p||^2 + lam sqrt(q) sum_p ||beta_p||, one family (local), groups = pairs.
    On the fitting set each group's columns are orthogonal (disjoint context supports) with ||col||^2 = n,
    so block coordinate descent uses the exact block solution; KKT over all groups via moments."""
    f = space.families[0]
    q = space.bases[f].shape[1]
    w = lam * np.sqrt(q)
    off = space.offset[f]
    n = space.n
    beta = {}
    A = sorted({int(p) for p in active})
    for _ in range(max_rounds):
        Z = {p: space.columns(off + p * q + np.arange(q)) for p in A}
        for p in A:
            beta.setdefault(p, np.zeros(q))
        b0 = float(np.mean(y - sum((Z[p] @ beta[p] for p in A), np.zeros(n))))
        r = y - b0 - sum((Z[p] @ beta[p] for p in A), np.zeros(n))
        for _s in range(max_sweeps):
            chg = 0.0
            for p in A:
                v = Z[p].T @ r / n + beta[p] * (np.sum(Z[p] ** 2, 0) / n)
                d2 = np.sum(Z[p] ** 2, 0) / n
                nv = np.linalg.norm(v)
                new = np.zeros(q) if nv <= w else (1 - w / nv) * v / np.where(d2 > 0, d2, 1.0)
                new[d2 == 0] = 0.0
                d = new - beta[p]
                if np.any(d):
                    r -= Z[p] @ d
                    beta[p] = new
                    chg = max(chg, float(np.max(np.abs(d))))
            db = float(r.mean())
            b0 += db
            r -= db
            if chg < tol:
                break
        g = space.grad(r).reshape(space.P, q)
        norms = np.linalg.norm(g, axis=1)
        norms[A] = 0.0
        viol = np.flatnonzero(norms > w * (1 + 1e-6))
        if len(viol) == 0:
            groups = [p for p in A if np.any(beta[p] != 0)]
            return groups, {p: beta[p] for p in groups}, b0
        A = sorted(set(A) | set(viol[np.argsort(-norms[viol])][:64].tolist()))
    raise RuntimeError("group lasso active set did not converge")


def glasso_path(space, y, n_lam=100, ratio=0.02, stop_groups=6):
    f = space.families[0]
    q = space.bases[f].shape[1]
    g = space.grad(y - y.mean()).reshape(space.P, q)
    lmax = np.max(np.linalg.norm(g, axis=1)) / np.sqrt(q)
    path, active = [], []
    for lam in lmax * np.geomspace(1.0, ratio, n_lam)[1:]:
        norms = np.linalg.norm(g, axis=1)
        init = set(active) | set(np.argsort(-norms)[:8].tolist())
        groups, beta, b0 = glasso_fit(space, y, lam, init)
        path.append({"lam": float(lam), "groups": groups, "beta": beta, "b0": b0})
        active = groups
        if groups:
            r = y - b0 - sum(space.columns(space.offset[f] + p * q + np.arange(q)) @ beta[p] for p in groups)
            g = space.grad(r).reshape(space.P, q)
        if len(groups) > stop_groups:
            break
    return path


def glasso_predict(space, fit, Xs, c):
    f = space.families[0]
    q = space.bases[f].shape[1]
    pred = np.full(len(Xs), fit["b0"])
    for p in fit["groups"]:
        pred += space.columns(space.offset[f] + p * q + np.arange(q), Xs, c) @ fit["beta"][p]
    return pred


def glasso_select(space_d, yd, Xs_val, c_val, y_val, space_f, y, max_terms, max_pairs):
    f = space_d.families[0]
    q = space_d.bases[f].shape[1]
    max_groups = min(max_pairs, max_terms // q)
    path = glasso_path(space_d, yd)
    best, best_mse = None, np.inf
    for pt in path:
        if not pt["groups"] or len(pt["groups"]) > max_groups:
            continue
        mse = float(np.mean((y_val - glasso_predict(space_d, pt, Xs_val, c_val)) ** 2))
        if mse < best_mse:
            best, best_mse = pt, mse
    if best is None:
        return {"groups": [], "beta": {}, "b0": float(np.mean(y)), "lam": None, "val_mse": None}
    lam = best["lam"]
    groups, beta, b0 = glasso_fit(space_f, y, lam, best["groups"])
    while groups and len(groups) > max_groups:
        lam *= 1.25
        groups, beta, b0 = glasso_fit(space_f, y, lam, groups)
    return {"groups": groups, "beta": beta, "b0": b0, "lam": lam, "val_mse": best_mse}
