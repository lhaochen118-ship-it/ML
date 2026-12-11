"""SRRG core maths (RESEARCH_MASTER_PLAN.md section 03), float64, batched over anchors and label sets.

Array conventions
  A anchors, R independent folds (replicates), k rows per fold neighbourhood, d features, P label sets
  (P = 1 observed labels, or 1 + n_perm for the permutation guard: only label-dependent parts are recomputed).
  Xn  (A, R, k, d)   neighbour design per anchor and fold (uncentred)
  w   (A, R, k)      kernel weights, normalised to sum 1 inside every fold ("equal normalized fold weight")
  Yn  (P, A, R, k)   labels of the neighbours
  s2  (A, R, k)      true noise variance per row (synthetic oracle only)

Estimators (names follow pilot.py so that A1 can compare 1:1)
  raw_split            R^-1 sum_r b_r b_r^T                (OLS slopes, no alignment)
  ridge_split          R^-1 sum_r t_r t_r^T,  t_r=(G_r+tau I)^-1 q_r   (matched raw for unaligned cross)
  cross_unaligned      [R(R-1)]^-1 sum_{r!=s} t_r t_s^T
  shared_raw           R^-1 sum_r z_r z_r^T,  z_r = H b_r  (matched raw OPG of SRRG)
  shared_cross         [R(R-1)]^-1 sum_{r!=s} z_r z_s^T   (SRRG aligned cross)
  shared_pooled        H b_p b_p^T H                       (pooled, same H)
  shared_hc3           H (b_p b_p^T - V_HC3) H             (feasible pooled covariance correction)
  shared_oracle_debias H (b_p b_p^T - V_true) H            (oracle, synthetic only)
with H = [I + tau/R sum_r G_r^-1]^-1, b_p = (sum G_r)^-1 sum q_r.
"""
import numpy as np

COND_MAX = 1e8
METHODS = ("raw_split", "ridge_split", "cross_unaligned", "shared_raw", "shared_cross",
           "shared_pooled", "shared_hc3", "shared_oracle_debias")


def sym(a):
    return 0.5 * (a + np.swapaxes(a, -1, -2))


def outer(u, v):
    return u[..., :, None] * v[..., None, :]


# ----------------------------------------------------------------------------------------------- design part
def design_stats(Xn, w, reject=True, cond_max=COND_MAX):
    """label-independent quantities, computed once and reused for every label set and tau"""
    Xn = np.asarray(Xn, float)
    A, R, k, d = Xn.shape
    w = np.asarray(w, float)
    w = w / w.sum(-1, keepdims=True)
    mx = np.einsum("ark,arkd->ard", w, Xn)
    Xc = Xn - mx[:, :, None, :]
    G = sym(np.einsum("arkd,ark,arke->arde", Xc, w, Xc))
    lam, V = np.linalg.eigh(G)
    lmin, lmax = lam[..., 0], lam[..., -1]
    fold_ok = np.isfinite(lam).all(-1) & (lmin > 0) & (lmax <= cond_max * np.where(lmin > 0, lmin, np.inf))
    valid = fold_ok.all(-1) if reject else np.ones(A, bool)
    eye = np.eye(d)
    lam = np.where(valid[:, None, None], lam, 1.0)          # neutral values for rejected anchors (masked later)
    V = np.where(valid[:, None, None, None], V, eye)
    G = np.where(valid[:, None, None, None], G, eye)
    Ginv = sym(np.einsum("arij,arj,arkj->arik", V, 1.0 / lam, V))
    Gs = G.sum(1)                                            # pooled Gram (A,d,d), equal fold weight
    Gs_inv = sym(np.linalg.solve(Gs, np.broadcast_to(eye, Gs.shape)))
    lev = w * (1.0 + np.einsum("arkd,ade,arke->ark", Xc, Gs_inv, Xc))   # WLS leverage incl. fold intercepts
    cond = lam[..., -1] / lam[..., 0]
    return {"A": A, "R": R, "k": k, "d": d, "Xc": Xc, "w": w, "G": G, "lam": lam, "V": V, "Ginv": Ginv,
            "Gs": Gs, "Gs_inv": Gs_inv, "lev": lev, "valid": valid, "cond": cond}


def H_matrix(ds, tau):
    """H_a = [I + tau/R sum_r G_r^-1]^-1, solved (not inverted)"""
    d = ds["d"]
    eye = np.eye(d)
    Mx = eye + tau * ds["Ginv"].mean(1)
    return sym(np.linalg.solve(Mx, np.broadcast_to(eye, Mx.shape)))


# ----------------------------------------------------------------------------------------------- label part
def slopes(ds, Yn):
    """weighted-centred WLS per fold: q_r = Xc^T W y_c, b_r = G_r^-1 q_r ; Yn (P,A,R,k)"""
    Yn = np.asarray(Yn, float)
    w = ds["w"]
    yc = Yn - np.einsum("ark,park->par", w, Yn)[..., None]
    q = np.einsum("arkd,ark,park->pard", ds["Xc"], w, yc)
    b = np.einsum("arde,pare->pard", ds["Ginv"], q)
    return yc, q, b


def local_matrices(ds, Yn, tau, s2=None, methods=METHODS, slope_cache=None):
    """per-anchor estimator matrices, dict name -> (P,A,d,d); plus 'H' (A,d,d) and 'valid' (A,)"""
    yc, q, b = slope_cache if slope_cache is not None else slopes(ds, Yn)
    R = ds["R"]
    H = H_matrix(ds, tau)
    out = {"H": H, "valid": ds["valid"]}
    need = set(methods)

    def raw_and_cross(v):                                     # v (P,A,R,d)
        sq = np.einsum("pard,pare->pade", v, v)
        s = v.sum(2)
        return sq / R, (outer(s, s) - sq) / (R * (R - 1))

    if "raw_split" in need:
        out["raw_split"] = np.einsum("pard,pare->pade", b, b) / R
    if need & {"ridge_split", "cross_unaligned"}:
        lam, V = ds["lam"], ds["V"]
        t = np.einsum("arij,arj,arkj,park->pari", V, 1.0 / (lam + tau), V, q)
        raw_t, cross_t = raw_and_cross(t)
        out["ridge_split"], out["cross_unaligned"] = raw_t, cross_t
    if need & {"shared_raw", "shared_cross"}:
        z = np.einsum("ade,pare->pard", H, b)
        raw_z, cross_z = raw_and_cross(z)
        out["shared_raw"], out["shared_cross"] = raw_z, cross_z
    if need & {"shared_pooled", "shared_hc3", "shared_oracle_debias"}:
        bp = np.einsum("ade,pae->pad", ds["Gs_inv"], q.sum(2))
        Hbp = np.einsum("ade,pae->pad", H, bp)
        BB = outer(Hbp, Hbp)
        out["b_pooled"] = bp
        if "shared_pooled" in need:
            out["shared_pooled"] = BB
        if "shared_hc3" in need:
            e = yc - np.einsum("arkd,pad->park", ds["Xc"], bp)
            u = ds["w"] * e / np.maximum(1.0 - ds["lev"], 1e-8)
            meat = np.einsum("park,arkd,arke->pade", u * u, ds["Xc"], ds["Xc"])
            V = sym(ds["Gs_inv"] @ meat @ ds["Gs_inv"])
            out["V_hc3"] = V
            out["shared_hc3"] = BB - sym(H @ V @ H)
        if "shared_oracle_debias" in need and s2 is not None:
            meat = np.einsum("ark,arkd,arke->ade", ds["w"] ** 2 * s2, ds["Xc"], ds["Xc"])
            V = sym(ds["Gs_inv"] @ meat @ ds["Gs_inv"])
            out["V_oracle"] = V
            out["shared_oracle_debias"] = BB - sym(H @ V @ H)[None]
    return out


def aggregate(mats, valid):
    """C = mean over valid anchors; (P,A,d,d) -> (P,d,d). Returns None-equivalent zeros if no valid anchor."""
    v = np.asarray(valid, bool)
    if not v.any():
        return np.zeros(mats.shape[:1] + mats.shape[2:])
    return mats[:, v].mean(1)


# ----------------------------------------------------------------------------------------------- metrics
def top_projector(M, r):
    _, V = np.linalg.eigh(sym(M))
    U = V[..., -r:]
    return U @ np.swapaxes(U, -1, -2)


def subspace_error(M, P_target, r):
    """||P_hat - P_target||_F / 2  (pilot definition)"""
    return float(np.linalg.norm(top_projector(M, r) - P_target) / 2)


def relative_matrix_error(M, T):
    return float(np.linalg.norm(M - T) / np.linalg.norm(T))


def projector_from_basis(B):
    Q, _ = np.linalg.qr(np.asarray(B, float))
    return Q @ Q.T


# ----------------------------------------------------------------------------------------------- guard / metric
def perm_guard(C_P):
    """C_P (P,d,d): row 0 observed, rows 1.. permuted labels. S=max(lambda_max,0).
    Active iff observed S is larger than all permuted S; p=(1+#{perm>=obs})/P."""
    S = np.maximum(np.linalg.eigvalsh(sym(C_P))[:, -1], 0.0)
    obs, perm = S[0], S[1:]
    active = bool(perm.size > 0 and np.all(obs > perm))
    p = float((1 + np.sum(perm >= obs)) / (perm.size + 1))
    return {"active": active, "p": p, "S_obs": float(obs), "S_perm_max": float(perm.max()) if perm.size else None}


def psd_part(C):
    lam, Q = np.linalg.eigh(sym(C))
    return (Q * np.maximum(lam, 0.0)) @ Q.T


def metric_from_C(C, eta, trace_floor=1e-12):
    """M=(1-eta) I + eta d C_+/tr(C_+)"""
    d = C.shape[0]
    Cp = psd_part(C)
    return (1.0 - eta) * np.eye(d) + eta * d * Cp / max(np.trace(Cp), trace_floor)


# ----------------------------------------------------------------------------------------------- full local pipeline
def standardize_fit(X, floor=1e-12):
    mu = X.mean(0)
    sd = X.std(0)
    keep = sd > floor
    return mu, np.where(keep, sd, 1.0), keep


def select_neighbours(X, anchors_idx, fold_rows, k):
    """k nearest rows of each fold (standardised Euclidean) for every anchor; Gaussian weights with
    h = median neighbour distance (floor 1e-8), normalised per fold. Returns idx (A,R,k), w (A,R,k)."""
    Xa = X[anchors_idx]
    idx_all, w_all = [], []
    for rows in fold_rows:
        Xf = X[rows]
        d2 = (Xa ** 2).sum(1)[:, None] + (Xf ** 2).sum(1)[None, :] - 2 * Xa @ Xf.T
        d2 = np.maximum(d2, 0.0)
        part = np.argpartition(d2, k - 1, axis=1)[:, :k]
        dsel = np.take_along_axis(d2, part, 1)
        order = np.argsort(dsel, axis=1, kind="stable")
        part = np.take_along_axis(part, order, 1)
        dsel = np.take_along_axis(dsel, order, 1)
        dist = np.sqrt(dsel)
        h = np.maximum(np.median(dist, axis=1), 1e-8)
        w = np.exp(-dsel / (2 * h[:, None] ** 2))
        w = w / w.sum(1, keepdims=True)
        idx_all.append(rows[part])
        w_all.append(w)
    return np.stack(idx_all, 1), np.stack(w_all, 1)


def make_folds(n, R, rng, mode="random", groups=None):
    """X-only / group-only fold split. random: 50/50 row split; group_aware: whole groups per fold;
    group_balanced: each group's rows split evenly over folds."""
    if mode == "random":
        perm = rng.permutation(n)
        return [np.sort(a) for a in np.array_split(perm, R)]
    groups = np.asarray(groups)
    ug = np.unique(groups)
    if mode == "group_aware":
        pg = rng.permutation(ug)
        parts = np.array_split(pg, R)
        return [np.sort(np.flatnonzero(np.isin(groups, p))) for p in parts]
    if mode == "group_balanced":
        out = [[] for _ in range(R)]
        for g in ug:
            rows = rng.permutation(np.flatnonzero(groups == g))
            for r, a in enumerate(np.array_split(rows, R)):
                out[r].append(a)
        return [np.sort(np.concatenate(o)) for o in out]
    raise ValueError(mode)


def fit_local_geometry(X, y, seed, taus=(0.03,), R=2, n_anchors=48, k=None, n_perm=19, split_mode="random",
                       groups=None, s2=None, methods=METHODS, extra_labels=None):
    """Full SRRG geometry stage on standardised training X (n,d).
    RNG streams (all from `seed`): folds, anchors (X-only) and permutations are independent streams.
    Returns dict: per tau -> per method -> {"C": (d,d) observed, "guard": {...}}, plus diagnostics.
    extra_labels: optional (E,n) label vectors evaluated without guard (e.g. noiseless f for curvature)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    ss = np.random.SeedSequence([int(seed), 7177])
    r_fold, r_anchor, r_perm = [np.random.default_rng(s) for s in ss.spawn(3)]
    folds = make_folds(n, R, r_fold, split_mode, groups)
    nf = min(len(f) for f in folds)
    if k is None:
        k = min(nf, max(64, 3 * d))
    k = min(k, nf)
    anchors = np.sort(r_anchor.choice(n, size=min(n_anchors, n), replace=False))
    diag = {"n": n, "d": d, "k": k, "R": R, "n_anchors": len(anchors), "fold_sizes": [len(f) for f in folds],
            "split_mode": split_mode}
    labels = [y] + [y[r_perm.permutation(n)] for _ in range(n_perm)]
    Y = np.stack(labels)                               # (P,n)
    if k < d + 2:                                      # spec: fail if k<d+2 -> isotropic fallback
        diag.update(reject_count=len(anchors), coverage_fallback=True, k_too_small=True)
        return {"diag": diag, "per_tau": {}, "folds": folds, "anchors": anchors}
    idx, w = select_neighbours(X, anchors, folds, k)
    ds = design_stats(X[idx], w)
    valid = ds["valid"]
    rej = int((~valid).sum())
    cov_fb = rej > 0.5 * len(anchors)
    diag.update(reject_count=rej, coverage_fallback=bool(cov_fb), k_too_small=False,
                cond_max=float(ds["cond"].max()), cond_median=float(np.median(ds["cond"])))
    Yn = Y[:, idx]
    s2n = None if s2 is None else np.asarray(s2, float)[idx]
    cache = slopes(ds, Yn)
    if extra_labels is not None:
        En = np.asarray(extra_labels, float)[:, idx]
        cache_e = slopes(ds, En)
    per_tau = {}
    for tau in taus:
        mats = local_matrices(ds, Yn, tau, s2=s2n, methods=methods, slope_cache=cache)
        res = {"H": mats["H"]}
        for m in methods:
            if m not in mats:
                continue
            CP = aggregate(mats[m], valid)
            g = perm_guard(CP) if n_perm > 0 else {"active": True, "p": None, "S_obs": None, "S_perm_max": None}
            if cov_fb:
                g = dict(g, active=False, coverage_fallback=True)
            res[m] = {"C": CP[0], "guard": g}
        if extra_labels is not None:
            me = local_matrices(ds, En, tau, s2=s2n, methods=methods, slope_cache=cache_e)
            res["extra"] = {m: aggregate(me[m], valid) for m in methods if m in me}
        per_tau[tau] = res
    return {"diag": diag, "per_tau": per_tau, "folds": folds, "anchors": anchors, "valid": valid, "idx": idx}


def target_H(H, grads, valid):
    """T_H = mean_a (H_a g_a)(H_a g_a)^T over valid anchors"""
    Hg = np.einsum("ade,ae->ad", H, grads)
    v = np.asarray(valid, bool)
    return outer(Hg[v], Hg[v]).mean(0)


# ----------------------------------------------------------------------------------------------- KRR
_PAIR_CACHE = {}


def _pairs(n, max_pairs=2048):
    if n not in _PAIR_CACHE:
        if n * (n - 1) // 2 <= max_pairs:
            i, j = np.triu_indices(n, 1)
        else:
            rng = np.random.default_rng(0)                 # deterministic, label-free, shared by all methods
            i = rng.integers(0, n, max_pairs)
            j = (i + rng.integers(1, n, max_pairs)) % n    # j != i
        _PAIR_CACHE[n] = (i, j)
    return _PAIR_CACHE[n]


def metric_sqrt(M):
    lam, Q = np.linalg.eigh(sym(M))
    return Q * np.sqrt(np.maximum(lam, 0.0))


def _sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


class KRR:
    """K_ij = exp(-(xi-xj)^T M (xi-xj) / (2 l^2)); l = median training pair distance in the metric;
    (K + n alpha I) c = y - mean(y); f(x) = mean(y) + k(x,X) c"""

    def __init__(self, M=None, alpha=1e-3):
        self.M, self.alpha = M, alpha

    def fit(self, X, y):
        import scipy.linalg as sla
        X = np.asarray(X, float)
        n, d = X.shape
        L = metric_sqrt(np.eye(d) if self.M is None else self.M)
        self.L, self.Xt = L, X @ L
        i, j = _pairs(n)
        dist = np.sqrt(((self.Xt[i] - self.Xt[j]) ** 2).sum(1))
        self.ell = max(float(np.median(dist)), 1e-8)
        K = np.exp(-_sqdist(self.Xt, self.Xt) / (2 * self.ell ** 2))
        self.ymean = float(np.mean(y))
        K[np.diag_indices(n)] += n * self.alpha
        self.c = sla.cho_solve(sla.cho_factor(K, lower=True, check_finite=False), np.asarray(y, float) - self.ymean,
                               check_finite=False)
        return self

    def predict(self, X):
        Kx = np.exp(-_sqdist(np.asarray(X, float) @ self.L, self.Xt) / (2 * self.ell ** 2))
        return self.ymean + Kx @ self.c


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
