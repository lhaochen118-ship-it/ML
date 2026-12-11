"""Data generators for SRRG wave-1 jobs (A1 pilot replica, A2 regimes, A3 regimes, A4 S1-S4)."""
import numpy as np


# ------------------------------------------------------------------ A1: exact replica of spec/pilot.py draw order
def pilot_data(seed, noise, scale, d=12, anchors=48, n=32):
    """Same RNG call sequence as pilot.probe: per anchor g=U@N(2); per fold X=N(n,d)*s, eps=N(0,noise,n).
    Returns Xn (A,2,n,d) uncentred, y (A,2,n), g (A,d), s2 (A,2,n)."""
    rng = np.random.default_rng(seed)
    U = np.eye(d)[:, :2]
    sc = np.r_[np.ones(2), np.full(d - 2, scale)]
    Xn = np.empty((anchors, 2, n, d))
    Y = np.empty((anchors, 2, n))
    G = np.empty((anchors, d))
    for j in range(anchors):
        g = U @ rng.normal(size=2)
        G[j] = g
        for r in range(2):
            X = rng.normal(size=(n, d)) * sc
            Xc = X - X.mean(0)
            Xn[j, r] = X
            Y[j, r] = Xc @ g + rng.normal(0, noise, n)   # pilot: X centred before y=X@g+eps
    return Xn, Y, G, np.full((anchors, 2, n), float(noise) ** 2)


PILOT_REGIMES = [("noiseless", 0, .15), ("isotropic", 1, 1), ("anisotropic", 1, .15), ("high_noise", 2, .15)]


# ------------------------------------------------------------------ A2 regimes
def rotation_signal_nuisance(d, theta_deg, pairs=((0, 2), (1, 3))):
    """Givens rotation by theta in the planes (e1,e3) and (e2,e4): mixes each signal axis with one nuisance axis"""
    t = np.deg2rad(theta_deg)
    Rm = np.eye(d)
    for i, j in pairs:
        Rm[i, i] = Rm[j, j] = np.cos(t)
        Rm[i, j], Rm[j, i] = -np.sin(t), np.sin(t)
    return Rm


A2_REGIMES = {"balanced_isotropic": (1.0, None), "anisotropic": (.15, None), "rot45": (.15, 45.0),
              "rot90": (.15, 90.0)}


def a2_data(seed, regime, d=12, anchors=48, n=32, noise=1.0):
    """fixed-design local-linear probe (as pilot) with fold-specific design covariance.
    fold 0: N(0, diag(1,1,s^2..)); fold 1: same, rotated by theta (rot regimes)."""
    scale, theta = A2_REGIMES[regime]
    rng = np.random.default_rng([int(seed), 202])
    g = np.zeros((anchors, d))
    g[:, :2] = rng.normal(size=(anchors, 2))
    sc = np.r_[np.ones(2), np.full(d - 2, scale)]
    X = rng.normal(size=(anchors, 2, n, d)) * sc
    if theta is not None:
        X[:, 1] = X[:, 1] @ rotation_signal_nuisance(d, theta).T
    Xc = X - X.mean(2, keepdims=True)
    Y = np.einsum("arkd,ad->ark", Xc, g) + rng.normal(0, noise, size=(anchors, 2, n))
    return X, Y, g, np.full((anchors, 2, n), noise ** 2)


# ------------------------------------------------------------------ S-type generators (A3 / A4)
def random_U(rng, d, r):
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return Q[:, :r], Q[:, r:]


def f_and_grad(kind, X, U):
    """returns f (n,), grad_x f (n,d)"""
    n, d = X.shape
    if kind == "null":
        return np.zeros(n), np.zeros((n, d))
    if kind == "linear":                         # S1
        return X @ U[:, 0], np.tile(U[:, 0], (n, 1))
    if kind in ("smooth", "oscillatory"):        # S2/S3: sin(c z1) + .5 z2^2
        c = 1.0 if kind == "smooth" else 5.0
        z = X @ U[:, :2]
        f = np.sin(c * z[:, 0]) + .5 * z[:, 1] ** 2
        grad = np.outer(c * np.cos(c * z[:, 0]), U[:, 0]) + np.outer(z[:, 1], U[:, 1])
        return f, grad
    if kind == "sign":                           # S4: sign(x1)+sign(x2)+.5 x3 (gradient a.e. = .5 e3)
        f = np.sign(X[:, 0]) + np.sign(X[:, 1]) + .5 * X[:, 2]
        grad = np.zeros((n, d))
        grad[:, 2] = .5
        return f, grad
    raise ValueError(kind)


def aniso_sqrt(U, Vn, nuis=.15):
    """Sigma^{1/2} with eigenvalue 1 on span(U) and nuis^2 on the complement"""
    return U @ U.T + nuis * (Vn @ Vn.T)


def sample_S(gen, rng, U, Vn, n, d=16):
    """one independent sample of generator gen. Returns X, f, grad, sd (noise sd per row), groups"""
    groups = np.zeros(n, int)
    if gen in ("S1", "S4"):
        X = rng.normal(size=(n, d))
    elif gen == "S2":
        X = rng.normal(size=(n, d)) @ aniso_sqrt(U, Vn)
    elif gen == "S3":
        X = rng.normal(size=(n, d)) @ aniso_sqrt(U, Vn)
        groups = (np.arange(n) >= n // 2).astype(int)
        # group 1 design rotated 45 deg in planes (u1,v1),(u2,v2)
        B = np.c_[U[:, :2], Vn[:, :2]]                  # d x 4 orthonormal
        Rloc = rotation_signal_nuisance(4, 45.0, pairs=((0, 2), (1, 3)))
        Rot = np.eye(d) + B @ (Rloc - np.eye(4)) @ B.T
        X[groups == 1] = X[groups == 1] @ Rot.T
    else:
        raise ValueError(gen)
    kind = {"S1": "linear", "S2": "smooth", "S3": "smooth", "S4": "sign"}[gen]
    f, grad = f_and_grad(kind, X, U)
    if gen in ("S1", "S4"):
        sd = np.full(n, .5)
    elif gen == "S2":
        sd = .5 + .5 * np.abs(X @ U[:, 0])
    else:
        sd = np.full(n, 1.0)
    return X, f, grad, sd, groups


def true_rank(gen):
    return {"S1": 1, "S2": 2, "S3": 2, "S4": 3}[gen]


def true_basis(gen, U, d=16):
    if gen == "S4":
        return np.eye(d)[:, :3]
    return U[:, :true_rank(gen)]


def a4_data(gen, seed, n_train=512, n_val=256, n_test=2048, d=16):
    """train/val/test independent draws; U drawn per seed, fixed across splits"""
    ss = np.random.SeedSequence([int(seed), 404, int(gen[1])])
    r_u, r_tr, r_va, r_te = [np.random.default_rng(s) for s in ss.spawn(4)]
    U, Vn = random_U(r_u, d, 2)                     # S1 uses U[:,0] only (rank 1)
    out = {"U": U}
    for name, rng, n in (("train", r_tr, n_train), ("val", r_va, n_val), ("test", r_te, n_test)):
        X, f, grad, sd, groups = sample_S(gen, rng, U, Vn, n, d)
        y = f + sd * rng.normal(size=n)
        out[name] = {"X": X, "y": y, "f": f, "grad": grad, "sd": sd, "groups": groups}
    return out


A3_REGIMES = ("null", "smooth", "oscillatory", "group")


def a3_data(seed, n=512, d=16, n_groups=32):
    """all A3 regimes share X (S2 anisotropic design, random U) and the iid noise draw -> paired comparisons.
    null: y = .5 eps; smooth/oscillatory: S2 heteroskedastic noise .5+.5|z1|; group: smooth + shared N(0,1)
    per spatial cluster (32 clusters: nearest of 32 random rows)."""
    ss = np.random.SeedSequence([int(seed), 303])
    r_u, r_x, r_e, r_g = [np.random.default_rng(s) for s in ss.spawn(4)]
    U, Vn = random_U(r_u, d, 2)
    X = r_x.normal(size=(n, d)) @ aniso_sqrt(U, Vn)
    eps = r_e.normal(size=n)
    centers = X[r_g.choice(n, n_groups, replace=False)]
    d2 = ((X[:, None, :] - centers[None]) ** 2).sum(-1)
    groups = d2.argmin(1)
    u = r_g.normal(size=n_groups)
    sd_het = .5 + .5 * np.abs(X @ U[:, 0])
    out = {"X": X, "U": U, "groups": groups}
    for reg in A3_REGIMES:
        kind = {"null": "null", "smooth": "smooth", "oscillatory": "oscillatory", "group": "smooth"}[reg]
        f, grad = f_and_grad(kind, X, U)
        if reg == "null":
            sd = np.full(n, .5)
            y = sd * eps
            s2 = sd ** 2
        else:
            y = f + sd_het * eps
            s2 = sd_het ** 2
            if reg == "group":
                y = y + u[groups]
                s2 = s2 + 1.0
        out[reg] = {"y": y, "f": f, "grad": grad, "s2": s2}
    return out
