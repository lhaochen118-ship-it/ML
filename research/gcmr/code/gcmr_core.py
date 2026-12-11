"""GCMR core: moment bands, convex projection (repair), LP dual-certified Brier certificate, support-graph widths.

All inference functions take target *features only* (cell masses w) plus source moments; target labels never enter
fit/repair/selection. `evaluate_brier` is the only function that takes target labels and it is used after freezing.

Cell formulation (plan §04): cells e with target mass w_e = count_e / n_t, q_e = positive mass, 0 <= q_e <= w_e.
Moment g (group indicator over cells, row of G): positive moment G q, negative moment G (w - q).
C = {q in [0,w] : L <= G q <= U}, with L = max(0, pos - r, mass - neg - r), U = min(mass, pos + r, mass - neg + r)
(identical to spec/pilot.py `matrices`).
"""
import numpy as np
from scipy.optimize import linprog, minimize

ACCEPT_TOL = 1e-8          # pilot: accept repair iff certificate > 1e-8
DUAL_SAFETY = 1e-12        # conservative slack subtracted from the dual lower bound


# ----------------------------------------------------------------------------------------------- moments / bands
def hoeffding_radius(M, n_s, n_t, delta=0.05):
    """e_s + e_t with e = sqrt(log(4M/delta)/(2n)); M = number of moments (pilot: m = 2 * #groups)."""
    c = np.log(4 * M / delta)
    return float(np.sqrt(c / (2 * n_s)) + np.sqrt(c / (2 * n_t)))


def bands(G, w, pos, neg, r):
    """L/U on the positive group mass G q (both class moments folded in, exactly as pilot.matrices)."""
    mass = G @ w
    L = np.maximum.reduce([np.zeros_like(mass), pos - r, mass - neg - r])
    U = np.minimum.reduce([mass, pos + r, mass - neg + r])
    return L, U


def evaluate_brier(w, q, p):
    """realized empirical Brier on the target batch: sum_e w_e p_e^2 + q_e (1 - 2 p_e)  (EVALUATION ONLY)."""
    return float(w @ (p * p) + q @ (1 - 2 * p))


def labels_feasible(G, q, L, U, tol=1e-8):
    """EVALUATION ONLY: is the realized label mass q inside C?"""
    a = G @ q
    return bool(np.all(a >= L - tol) and np.all(a <= U + tol))


# ----------------------------------------------------------------------------------------------------- LP helpers
def _lp(c, Aub, bub, ub):
    return linprog(c, A_ub=Aub, b_ub=bub, bounds=np.c_[np.zeros_like(ub), ub], method="highs")


def feasible(G, L, U, w):
    """LP feasibility of C (zero objective). Returns (feasible: bool, status str)."""
    if np.any(L > U + 1e-12):
        return False, "infeasible_bands"
    res = _lp(np.zeros(len(w)), np.r_[G, -G], np.r_[U, -L], w)
    if res.status == 2:
        return False, "infeasible"
    if not res.success:
        return False, f"solver_failure:{res.status}"
    return True, "ok"


def certificate(w, b, p, G, L, U):
    """L(p) = min_{q in C} [sum w(b^2 - p^2) + 2 q.(p - b)]  (worst-case realized Brier gain of p over b on C).

    primal: HiGHS optimum (not a rigorous bound by itself).
    dual:   rigorous lower bound from any y >= 0 on the inequality rows (weak duality):
            min_{0<=q<=w} (c + A^T y).q - y.d = sum w min(0, c + A^T y) - y.d ;  minus DUAL_SAFETY.
    """
    const = float(w @ (b * b - p * p))
    c = 2 * (p - b)
    Aub = np.r_[G, -G]
    d = np.r_[U, -L]
    res = _lp(c, Aub, d, w)
    if not res.success:
        return {"status": f"lp_fail:{res.status}", "primal": np.nan, "dual": -np.inf, "gap": np.inf}
    y = np.maximum(-np.asarray(res.ineqlin.marginals, float), 0.0)
    red = c + Aub.T @ y
    dual_lp = float(w @ np.minimum(red, 0.0) - y @ d)
    primal = const + float(res.fun)
    dual = const + dual_lp - DUAL_SAFETY
    return {"status": "ok", "primal": primal, "dual": dual, "gap": primal - dual}


def mass_widths(E, G, L, U, w):
    """sharp interval [min, max] of each coarse edge mass E_k q over C (2 LPs per edge with w-mass > 0).

    E: (K x cells) coarse-edge indicator matrix. Returns lo, hi arrays (nan for edges with zero target mass)."""
    Aub, d = np.r_[G, -G], np.r_[U, -L]
    K = E.shape[0]
    lo = np.full(K, np.nan)
    hi = np.full(K, np.nan)
    for k in range(K):
        if E[k] @ w <= 0:
            continue
        a = _lp(E[k], Aub, d, w)
        bmax = _lp(-E[k], Aub, d, w)
        if not (a.success and bmax.success):
            raise RuntimeError(f"width LP failed: {a.status} {bmax.status}")
        lo[k], hi[k] = a.fun, -bmax.fun
    return lo, hi


# ---------------------------------------------------------------------------------------------------- projection
def project(t, w, G, L, U):
    """argmin_q sum (q - t)^2 / w  s.t. L <= G q <= U, 0 <= q <= w   (weighted Euclidean projection, w > 0).

    Solved through the smooth concave dual over (mu, nu) >= 0 with L-BFGS-B, then an active-set KKT polish.
    Returns q, info{'kkt': bool (exact KKT verified after polish), 'resid': max constraint violation}."""
    m = G.shape[0]

    def neg_dual(x):
        lam = x[:m] - x[m:]
        q = np.clip(t - w * (G.T @ lam) / 2, 0, w)
        Gq = G @ q
        val = np.sum((q - t) ** 2 / w) + lam @ Gq - x[:m] @ U + x[m:] @ L
        return -val, -np.r_[Gq - U, L - Gq]

    res = minimize(neg_dual, np.zeros(2 * m), jac=True, method="L-BFGS-B", bounds=[(0, None)] * (2 * m),
                   options={"maxiter": 20000, "maxfun": 40000, "ftol": 1e-16, "gtol": 1e-13, "maxcor": 30})
    lam = res.x[:m] - res.x[m:]
    q = np.clip(t - w * (G.T @ lam) / 2, 0, w)
    qp, ok = _polish(t, w, G, L, U, lam, q)
    if not ok:                                 # degenerate (box and row both active): retry with all cells free
        qp, ok = _polish(t, w, G, L, U, lam, q, box=False)
    if ok:
        q = qp
    Gq = G @ q
    resid = float(max(0.0, np.max(L - Gq, initial=0.0), np.max(Gq - U, initial=0.0)))
    return q, {"kkt": bool(ok), "resid": resid, "dual_iters": int(res.nit)}


def _polish(t, w, G, L, U, lam, q, tol=1e-10, box=True):
    """Solve the equality-constrained KKT system on the identified active set; verify all KKT conditions."""
    Gq = G @ q
    up = (lam > tol) | (Gq > U + tol)
    lo = ((lam < -tol) | (Gq < L - tol)) & ~up
    eq = (U - L) <= 1e-15                     # equality rows: multiplier sign is free
    S = np.where(up | lo)[0]
    beta = np.where(up, U, L)[S]
    z0 = (q <= 1e-13 * np.maximum(w, 1e-300)) & box
    zw = (q >= w * (1 - 1e-13)) & ~z0 & box
    F = ~(z0 | zw)
    qn = np.where(zw, w, 0.0).astype(float)
    lam_full = np.zeros(G.shape[0])
    if len(S):
        A = G[S][:, F]
        Mx = (A * (w[F] / 2)) @ A.T
        rhs = A @ t[F] + G[S][:, zw] @ w[zw] - beta
        ls, *_ = np.linalg.lstsq(Mx, rhs, rcond=None)
        lam_full[S] = ls
    g = G.T @ lam_full
    qn[F] = t[F] - w[F] * g[F] / 2
    raw = t - w * g / 2
    Gq = G @ qn
    scale = max(1.0, float(np.max(np.abs(t))))
    eps = 1e-11 * scale
    ok = (np.all(qn[F] >= -eps) and np.all(qn[F] <= w[F] + eps)
          and np.all(Gq >= L - eps) and np.all(Gq <= U + eps)
          and np.all(lam_full[up & ~eq] >= -1e-9) and np.all(lam_full[lo & ~eq] <= 1e-9)
          and np.all(raw[z0] <= eps) and np.all(raw[zw] >= w[zw] - eps))
    return np.clip(qn, 0, w), bool(ok)


def repair(w, b, G, L, U, reference=None, gate=True, accept_tol=ACCEPT_TOL):
    """GCMR repair on cells. Inputs: target cell masses w (features only), anchor b, groups G, bands L/U.

    reference=None: project the anchor (GCMR); reference=array: project that vector (e.g. 0.5 -> Brier max-entropy).
    gate=True: accept p only if the dual-certified certificate > accept_tol, else keep b (fallback)."""
    b = np.asarray(b, float)
    keep = w > 0
    ww, bb, A = w[keep], b[keep], G[:, keep]
    ref = bb if reference is None else np.asarray(reference, float)[keep]
    out = {"p": b.copy(), "cert": 0.0, "cert_primal": 0.0, "status": "ok", "accepted": False, "kkt": None,
           "resid": None, "gap": None}
    ok, st = feasible(A, L, U, ww)
    if not ok:
        out["status"] = st
        return out
    q, info = project(ww * ref, ww, A, L, U)
    pp = np.clip(q / ww, 0, 1)
    out.update(kkt=info["kkt"], resid=info["resid"])
    c = certificate(ww, bb, pp, A, L, U)
    if c["status"] != "ok":
        out["status"] = "solver_failure"
        return out
    out.update(cert_primal=c["primal"], gap=c["gap"])
    p = b.copy()
    p[keep] = pp
    if not gate:
        out.update(p=p, cert=c["dual"], accepted=True)
        return out
    if c["dual"] > accept_tol:
        out.update(p=p, cert=c["dual"], accepted=True)
    return out


# ------------------------------------------------------------------------------------------------- graph helpers
def incidence(edges, n_rows, n_cols, signed=False):
    """vertex-edge incidence of the bipartite cell graph (rows 0..n_rows-1, cols n_rows..)."""
    B = np.zeros((n_rows + n_cols, len(edges)))
    for k, (i, j) in enumerate(edges):
        B[i, k] = 1
        B[n_rows + j, k] = -1 if signed else 1
    return B


def components(n_vert, edges_vv):
    """connected components (union-find) over vertices touched by edges; returns label array (-1 = isolated)."""
    par = list(range(n_vert))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges_vv:
        par[f(a)] = f(b)
    act = sorted({v for e in edges_vv for v in e})
    lab = -np.ones(n_vert, int)
    roots = {}
    for v in act:
        lab[v] = roots.setdefault(f(v), len(roots))
    return lab


def graph_stats(edges, n_rows, n_cols):
    """active V, E, components k, rank of unsigned/signed incidence, nullity; theory: rank = V - k."""
    vv = [(i, n_rows + j) for i, j in edges]
    lab = components(n_rows + n_cols, vv)
    V = int(np.sum(lab >= 0))
    k = int(lab.max() + 1) if V else 0
    E = len(edges)
    Bu = incidence(edges, n_rows, n_cols)[lab >= 0]
    Bs = incidence(edges, n_rows, n_cols, signed=True)[lab >= 0]
    ru = int(np.linalg.matrix_rank(Bu)) if E else 0
    rs = int(np.linalg.matrix_rank(Bs)) if E else 0
    return {"V": V, "E": E, "k": k, "rank_unsigned": ru, "rank_signed": rs, "rank_theory": V - k,
            "nullity": E - rs, "nullity_theory": E - V + k}


def bridges(edges, n_rows, n_cols):
    """brute force: edge is a bridge iff removing it increases #components; returns list of (idx, side_vertex_set)."""
    vv = [(i, n_rows + j) for i, j in edges]
    base = components(n_rows + n_cols, vv)
    out = []
    for k in range(len(vv)):
        rest = vv[:k] + vv[k + 1:]
        lab = components(n_rows + n_cols, rest)
        a, b = vv[k]
        # isolated endpoint after removal also counts as split
        same = lab[a] >= 0 and lab[a] == lab[b]
        if not same:
            comp = np.where(base == base[a])[0]
            side = [v for v in comp if (lab[v] == lab[a] and lab[a] >= 0) or v == a]
            out.append((k, sorted(set(side))))
    return out
