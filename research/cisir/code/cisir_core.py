"""CISIR core maths (Context-Indexed Sparse Interaction Routing).

Spec: research/cisir/spec/RESEARCH_MASTER_PLAN.md sections 02-04 (authoritative).
  * contexts c in {0..G-1}; pair products z_ij = x_i x_j; conditional moments
        M[ij, g] = (1/n) sum_{t: c_t = g} r_t x_ti x_tj
  * a family b has a basis B_b (G x q_b), orthonormal under the context distribution pi
    (B^T diag(pi) B = I); score vector u_ij,b = M_ij B_b
  * gain(k) = sum of top-k u^2 - 2 v [log P + log nF + log C(q_b, k) + k];  v = (MAD(pooled)/0.67448975)^2
  * per (pair, family): best k by sort + cumsum (not a hyper-parameter grid)
Everything is vectorised over an extra trailing axis m (observed response + permutations), so that all
permutation statistics come from one GEMM per context group.
"""
import math
import json
import numpy as np
from scipy.linalg import hadamard, cho_factor, cho_solve

SCHEMA_VERSION = "cisir-model-1.0"
MAD_CONST = 0.67448975
FAMILY_ORDER = ("pooled", "walsh", "local")


# ----------------------------------------------------------------------------------------- bases
def is_pow2(G):
    return G >= 1 and (G & (G - 1)) == 0


def default_families(G):
    """adaptive family set: walsh+local as in the pilot; arbitrary (non 2^q) contexts: local only
    (spec 02: 'Context arbitrary: default only constant+local')."""
    return ["walsh", "local"] if is_pow2(G) else ["local"]


def context_basis(family, pi):
    """basis matrix B (G x q) with B^T diag(pi) B = I (orthonormal under the context distribution).
    pooled: constant 1; local: e_g / sqrt(pi_g); walsh: weighted QR of the Hadamard matrix (first column
    stays constant). For uniform pi this returns exactly-scaled H (Walsh) and sqrt(G) I (local)."""
    pi = np.asarray(pi, float)
    G = len(pi)
    if np.any(pi <= 0):
        raise ValueError("every context needs positive training support")
    if family == "pooled":
        return np.ones((G, 1))
    if family == "local":
        return np.diag(1.0 / np.sqrt(pi))
    if family == "walsh":
        if not is_pow2(G):
            raise ValueError("Walsh basis needs G = 2^q")
        H = hadamard(G).astype(float)
        if np.allclose(pi, 1.0 / G, rtol=0, atol=1e-15):
            return H
        sq = np.sqrt(pi)
        Q, R = np.linalg.qr(sq[:, None] * H)
        s = np.sign(np.diag(R))
        s[s == 0] = 1.0
        return (Q * s[None, :]) / sq[:, None]
    raise ValueError(family)


def bases_for(families, pi):
    return {f: context_basis(f, pi) for f in families}


# --------------------------------------------------------------------------------------- moments
def pair_index(p):
    return np.triu_indices(p, 1)


def pair_products(X):
    I, J = pair_index(X.shape[1])
    return X[:, I] * X[:, J]


class GroupedData:
    """rows sorted by context once; slices reused for every moment computation (train-only object)."""

    def __init__(self, X, c, G):
        self.X = np.asarray(X, float)
        self.c = np.asarray(c, int)
        self.G = G
        self.n = len(self.c)
        self.order = np.argsort(self.c, kind="stable")
        cs = self.c[self.order]
        self.bounds = np.searchsorted(cs, np.arange(G + 1))
        self.counts = np.diff(self.bounds)
        self._Z = None

    @property
    def Z(self):                       # explicit pair design, rows in context-sorted order
        if self._Z is None:
            self._Z = pair_products(self.X[self.order])
        return self._Z

    def moments(self, R):
        """M[pair, g, m] = (1/n) sum_{t in g} R[t, m] z_t,pair ; R rows in ORIGINAL order (n x m or n)."""
        R = np.asarray(R, float)
        squeeze = R.ndim == 1
        Rs = (R[:, None] if squeeze else R)[self.order]
        Z = self.Z
        out = np.empty((Z.shape[1], self.G, Rs.shape[1]))
        for g in range(self.G):
            a, b = self.bounds[g], self.bounds[g + 1]
            out[:, g, :] = Z[a:b].T @ Rs[a:b]
        out /= self.n
        return out[:, :, 0] if squeeze else out


def moments_explicit(X, c, r, G):
    """reference: explicit pair design z = x_i x_j, M[:, g] = z_g^T r_g / n"""
    z = pair_products(np.asarray(X, float))
    n = len(r)
    return np.stack([z[c == g].T @ r[c == g] / n for g in range(G)], 1)


def moments_grouped_gemm(X, c, r, G):
    """grouped GEMM: X_g^T diag(r_g) X_g / n, off-diagonal upper triangle (no pair design materialised)"""
    X = np.asarray(X, float)
    p = X.shape[1]
    I, J = pair_index(p)
    n = len(r)
    out = np.empty((len(I), G))
    for g in range(G):
        Xg = X[c == g]
        S = (Xg * r[c == g][:, None]).T @ Xg / n
        out[:, g] = S[I, J]
    return out


# ------------------------------------------------------------------------------------- scoring
def null_scale(M):
    """v = (MAD of pooled moments / 0.67448975)^2 ; M (P, G[, m]) -> scalar or (m,)"""
    w = M.sum(1)
    med = np.median(w, axis=0)
    return (np.median(np.abs(w - med), axis=0) / MAD_CONST) ** 2


def penalty_table(q, n_pairs, n_families):
    """pen_k / (2 v) for k = 1..q (spec 03)"""
    k = np.arange(1, q + 1)
    lc = np.array([math.log(math.comb(q, int(kk))) for kk in k])
    return math.log(n_pairs) + math.log(n_families) + lc + k


def family_gain(M, B, v, n_families):
    """M (P,G,m), B (G,q), v (m,) -> best gain (P,m), best k (P,m) [1-based], order (P,q,m), U (P,q,m)"""
    U = np.einsum("pgm,gk->pkm", M, B, optimize=True)
    P, q, m = U.shape
    order = np.argsort(-np.abs(U), axis=1, kind="stable")
    sq = np.take_along_axis(U * U, order, axis=1)
    cum = np.cumsum(sq, axis=1)
    pen = 2.0 * v[None, None, :] * penalty_table(q, P, n_families)[None, :, None]
    gain = cum - pen
    kb = np.argmax(gain, axis=1)
    best = np.take_along_axis(gain, kb[:, None, :], axis=1)[:, 0, :]
    return best, kb + 1, order, U


def search_scores(M, bases, families):
    """full search over pairs x families x k for every column m.
    returns dict family -> (best (P,m), kbest (P,m), order (P,q,m)), v (m,)"""
    if M.ndim == 2:
        M = M[:, :, None]
    v = null_scale(M)
    v = np.maximum(v, 1e-300)
    res = {}
    for f in families:
        best, kb, order, _ = family_gain(M, bases[f], v, len(families))
        res[f] = (best, kb, order)
    return res, v


def max_statistic(res, v):
    """studentised max over pairs, families and k (includes basis selection): (m,)"""
    return np.max(np.stack([res[f][0].max(0) for f in res]), 0) / v


# ----------------------------------------------------------------------------------- selection
def candidates(res, families, col=0):
    """list of (gain, pair, family, atoms) for the observed column, best family per pair first.
    Deterministic tie-break: gain desc, pair asc, family order asc."""
    out = []
    for fi, f in enumerate(families):
        best, kb, order = res[f]
        g = best[:, col]
        for p in range(len(g)):
            out.append((float(g[p]), p, fi, f, order[p, :kb[p, col], col].tolist()))
    out.sort(key=lambda t: (-t[0], t[1], t[2]))
    seen, per_pair = set(), []
    for gain, p, fi, f, atoms in out:
        if p in seen:
            continue
        seen.add(p)
        per_pair.append((gain, p, f, atoms))
    return per_pair                       # one (best-family) candidate per pair, sorted by gain desc


def greedy_budget(cands, max_pairs, max_terms, threshold=0.0):
    """keep candidates with gain > threshold in gain order, at most max_pairs pairs and max_terms atoms
    (a candidate that would exceed max_terms is skipped, later smaller ones may still enter)."""
    sel, terms = [], 0
    for gain, p, f, atoms in cands:
        if gain <= threshold or len(sel) >= max_pairs:
            break
        if terms + len(atoms) > max_terms:
            continue
        sel.append((p, f, atoms))
        terms += len(atoms)
    return sel


def pvalue_maxT(t_obs, t_perm):
    """order-statistic convention p = (1 + #{T_perm >= T_obs}) / (1 + R)"""
    t_perm = np.asarray(t_perm)
    return (1.0 + np.sum(t_perm >= t_obs)) / (1.0 + len(t_perm))


# ---------------------------------------------------------------------------------- permutations
def within_context_permutations(c, n_perm, rng):
    """(n, n_perm) index matrix; each column permutes rows only within their context"""
    c = np.asarray(c)
    n = len(c)
    idx = np.empty((n, n_perm), dtype=np.int64)
    for g in np.unique(c):
        rows = np.flatnonzero(c == g)
        perm = np.argsort(rng.random((len(rows), n_perm)), axis=0)
        idx[rows, :] = rows[perm]
    return idx


def stratified_split(c, frac, rng):
    """boolean mask of the first part, stratified by context (floor(frac * n_g) per context)"""
    c = np.asarray(c)
    mask = np.zeros(len(c), bool)
    for g in np.unique(c):
        rows = np.flatnonzero(c == g)
        rows = rows[rng.permutation(len(rows))]
        mask[rows[: int(math.floor(frac * len(rows)))]] = True
    return mask


# ------------------------------------------------------------------------------------- the model
def ridge_fit(A, y, lam):
    """argmin ||y - b0 - A w||^2 + lam ||w||^2, intercept unpenalised; returns (b0, w)"""
    n, k = A.shape
    if k == 0:
        return float(np.mean(y)), np.zeros(0)
    D = np.column_stack([np.ones(n), A])
    pen = np.full(k + 1, lam)
    pen[0] = 0.0
    Gm = D.T @ D + np.diag(pen)
    try:
        sol = cho_solve(cho_factor(Gm), D.T @ y)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(Gm, D.T @ y, rcond=None)[0]
    return float(sol[0]), sol[1:]


class CISIRModel:
    """fitted (or to-be-fitted) context-indexed sparse interaction model; JSON-serialisable.

    selection: list of (pair_index, family, [atom indices]).  Atom column = x_i x_j B_f(c, k) / scale."""

    def __init__(self, p, G, pi, families, selection, x_mean=None, x_scale=None, lam_per_n=0.01,
                 standardize_cols=True, meta=None):
        self.p, self.G = int(p), int(G)
        self.pi = np.asarray(pi, float)
        self.families = list(families)
        self.selection = [(int(a), str(f), [int(k) for k in atoms]) for a, f, atoms in selection]
        self.x_mean = np.zeros(p) if x_mean is None else np.asarray(x_mean, float)
        self.x_scale = np.ones(p) if x_scale is None else np.asarray(x_scale, float)
        self.lam_per_n = float(lam_per_n)
        self.standardize_cols = bool(standardize_cols)
        self.meta = dict(meta or {})
        used = sorted({f for _, f, _ in self.selection} | set(self.families))
        self.bases = bases_for(used, self.pi)
        I, J = pair_index(self.p)
        self.I, self.J = I, J
        self.col_scale = None
        self.coef = None
        self.intercept = None

    # -- design
    def _prep(self, X):
        return (np.asarray(X, float) - self.x_mean) / self.x_scale

    def raw_design(self, X, c):
        Xs = self._prep(X)
        c = np.asarray(c, int)
        known = (c >= 0) & (c < self.G)
        cc = np.where(known, c, 0)
        cols = []
        for pidx, f, atoms in self.selection:
            z = Xs[:, self.I[pidx]] * Xs[:, self.J[pidx]]
            B = self.bases[f]
            for k in atoms:
                cols.append(z * B[cc, k])
        A = np.column_stack(cols) if cols else np.zeros((len(c), 0))
        return A, known, Xs

    def fit(self, X, c, y):
        A, known, _ = self.raw_design(X, c)
        if not np.all(known):
            raise ValueError("training contexts must be in 0..G-1")
        if self.standardize_cols and A.shape[1]:
            s = np.sqrt(np.mean(A * A, 0))
            s[s < 1e-12] = 1.0
        else:
            s = np.ones(A.shape[1])
        self.col_scale = s
        lam = self.lam_per_n * len(y) if self.standardize_cols else self.lam_per_n
        self.intercept, self.coef = ridge_fit(A / s, np.asarray(y, float), lam)
        return self

    def context_coefficients(self):
        """a_hat[pair](g) for every selected pair: (n_sel, G)"""
        out = np.zeros((len(self.selection), self.G))
        pos = 0
        for s_i, (pidx, f, atoms) in enumerate(self.selection):
            B = self.bases[f]
            for k in atoms:
                out[s_i] += self.coef[pos] / self.col_scale[pos] * B[:, k]
                pos += 1
        return out

    def predict(self, X, c):
        """unseen context (outside 0..G-1, e.g. -1): pooled component fallback
        a_bar = sum_g pi_g a_hat(g) (spec 02 'Unknown context: only pooled component')."""
        A, known, Xs = self.raw_design(X, c)
        pred = np.full(len(known), self.intercept)
        if A.shape[1]:
            pred = pred + (A / self.col_scale) @ self.coef
        if not np.all(known):
            a = self.context_coefficients()
            abar = a @ self.pi
            u = ~known
            fb = np.full(u.sum(), self.intercept)
            for s_i, (pidx, f, atoms) in enumerate(self.selection):
                fb += abar[s_i] * Xs[u, self.I[pidx]] * Xs[u, self.J[pidx]]
            pred[u] = fb
        return pred

    def n_terms(self):
        return sum(len(a) for _, _, a in self.selection)

    def pairs(self):
        return {(int(self.I[p]), int(self.J[p])) for p, _, _ in self.selection}

    # -- serialisation
    def to_dict(self):
        return {"schema": SCHEMA_VERSION, "p": self.p, "G": self.G, "pi": self.pi.tolist(),
                "families": self.families, "context_encoder": list(range(self.G)),
                "x_mean": self.x_mean.tolist(), "x_scale": self.x_scale.tolist(),
                "bases": {f: B.tolist() for f, B in self.bases.items()},
                "selection": [{"pair_index": p, "pair": [int(self.I[p]), int(self.J[p])], "family": f,
                               "atoms": a} for p, f, a in self.selection],
                "coef_order": "selection order, atoms in listed order",
                "col_scale": None if self.col_scale is None else self.col_scale.tolist(),
                "coef": None if self.coef is None else self.coef.tolist(),
                "intercept": self.intercept, "lam_per_n": self.lam_per_n,
                "standardize_cols": self.standardize_cols, "base_estimator": "intercept",
                "unseen_context": "pooled_component", "meta": self.meta}

    def to_json(self):
        return json.dumps(self.to_dict())

    @classmethod
    def from_dict(cls, d):
        if d.get("schema") != SCHEMA_VERSION:
            raise ValueError("schema mismatch")
        m = cls(d["p"], d["G"], d["pi"], d["families"],
                [(s["pair_index"], s["family"], s["atoms"]) for s in d["selection"]],
                d["x_mean"], d["x_scale"], d["lam_per_n"], d["standardize_cols"], d.get("meta"))
        m.bases = {f: np.asarray(B, float) for f, B in d["bases"].items()}
        m.col_scale = None if d["col_scale"] is None else np.asarray(d["col_scale"], float)
        m.coef = None if d["coef"] is None else np.asarray(d["coef"], float)
        m.intercept = d["intercept"]
        return m

    @classmethod
    def from_json(cls, s):
        return cls.from_dict(json.loads(s))


# ------------------------------------------------------------------------- selection procedures
def standardizer(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-12] = 1.0                    # zero-variance column guard
    return mu, sd


def raw_select(X, c, y, G, families, pi, max_pairs, max_terms, x_mean=None, x_scale=None):
    """pilot-style rule (gain > 0) on the full training data, with the fixed budget"""
    Xs = (X - x_mean) / x_scale if x_mean is not None else X
    gd = GroupedData(Xs, c, G)
    r = y - y.mean()
    M = gd.moments(r)
    res, v = search_scores(M, bases_for(families, pi), families)
    return greedy_budget(candidates(res, families), max_pairs, max_terms)


def calibration_moments(Xs, c, y, G, rng, n_perm=99, disc_frac=0.5, disc=None, perm=None):
    """step 1 + shared moments of the calibrated procedure (family independent, computed ONCE per dataset):
    stratified discovery/calibration split made before any selection; discovery moments Md (P,G);
    calibration moments for the observed response and n_perm within-context permutations in ONE batched
    GEMM per context group: Mc (P, G, 1 + n_perm)."""
    if disc is None:
        disc = stratified_split(c, disc_frac, rng)
    cal = ~disc
    gd = GroupedData(Xs[disc], c[disc], G)
    yd = y[disc]
    Md = gd.moments(yd - yd.mean())
    yc = y[cal] - y[cal].mean()
    if perm is None:
        perm = within_context_permutations(c[cal], n_perm, rng)
    gc = GroupedData(Xs[cal], c[cal], G)
    Mc = gc.moments(np.column_stack([yc, yc[perm]]))
    return {"disc": disc, "Md": Md, "Mc": Mc, "n_perm": perm.shape[1]}


def select_calibrated(cm, families, pi, max_pairs, max_terms, alpha=0.05):
    """steps 2-4 (spec 04): discovery nominates (gain > 0, best family per pair); calibration checks with the
    studentised max statistic over the FULL search of this method (pairs x families x k); confirmed iff
    p = (1 + #{T_perm >= T_obs}) / (1 + n_perm) <= alpha; confirmed pairs enter in discovery-gain order
    under the fixed budget."""
    bases = bases_for(families, pi)
    res_d, _ = search_scores(cm["Md"], bases, families)
    nominated = [t for t in candidates(res_d, families) if t[0] > 0]
    res_c, v_c = search_scores(cm["Mc"], bases, families)
    tmax = max_statistic(res_c, v_c)
    t_perm = tmax[1:]
    confirmed, pvals = [], {}
    for gain, p, f, atoms in nominated:
        pv = pvalue_maxT(res_c[f][0][p, 0] / v_c[0], t_perm)
        pvals[int(p)] = float(pv)
        if pv <= alpha:
            confirmed.append((gain, p, f, atoms))
    sel = greedy_budget(confirmed, max_pairs, max_terms)
    info = {"n_nominated": len(nominated), "n_confirmed": len(confirmed), "t_obs_max": float(tmax[0]),
            "t_perm_q95": float(np.quantile(t_perm, 0.95)), "global_p": float(pvalue_maxT(tmax[0], t_perm)),
            "pvals": pvals}
    return sel, info


def calibrated_select(X, c, y, G, families, pi, max_pairs, max_terms, rng, n_perm=99, alpha=0.05,
                      disc_frac=0.5, x_mean=None, x_scale=None, return_info=False):
    """J2 calibrated procedure end to end (see calibration_moments / select_calibrated)."""
    Xs = (X - x_mean) / x_scale if x_mean is not None else X
    cm = calibration_moments(Xs, c, y, G, rng, n_perm, disc_frac)
    sel, info = select_calibrated(cm, families, pi, max_pairs, max_terms, alpha)
    if not return_info:
        return sel
    info["disc"] = cm["disc"]
    return sel, info
