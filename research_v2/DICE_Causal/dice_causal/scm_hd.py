"""High-dimensional SCM for D3 with ground-truth direct/transitive/descendant labels.
p observed non-Y variables = s parents of Y + 4 mediator sources + 2 descendants of Y + exogenous distractors.
Parents: s-2 exogenous correlated Gaussians (Toeplitz rho^|i-j|) + 2 mediators M1 = A1*A2 + e, M2 = A3*sin(A4) + e
(A* = mediator sources, non-parents -> pairs (A1,A2), (A3,A4) are TRANSITIVE interactions in any reduced form omitting M).
Y = sum_k g_k(parent_k) + sum_{direct pairs} beta * phi(xa) psi(xb) + eps.
Descendants: D1 = Y + P0*P1 + e (P0,P1 parents with no direct interaction -> conditioning on D1 creates a spurious pair),
D2 = 0.5*Y + e."""
import numpy as np

S_BY_P = {20: 8, 50: 10, 100: 12}
G_FUNCS = [lambda x: x, lambda x: np.sin(2 * x), lambda x: x ** 2 / 2, np.abs, lambda x: np.tanh(2 * x)]


def layout(p):
    s = S_BY_P[p]
    parents_exo = list(range(s - 2)); med = [s - 2, s - 1]; src = list(range(s, s + 4)); desc = [s + 4, s + 5]
    distract = list(range(s + 6, p))
    return dict(s=s, parents=parents_exo + med, parents_exo=parents_exo, mediators=med, sources=src, descendants=desc,
                distractors=distract, non_descendants=[c for c in range(p) if c not in desc])


def direct_pairs(p, regime):
    if regime == "null_only":
        return []
    L = layout(p); pe = L["parents_exo"]
    # 3 direct pairs among exogenous parents (avoid P0-P1, used by the descendant trap) + 1 parent x mediator pair
    return sorted([(pe[2], pe[3]), (pe[4], pe[5]), (pe[1], pe[-1]), (pe[3], L["mediators"][0])])


def generate(p, regime, n, seed, rho=0.5, beta=0.6):
    rng = np.random.default_rng(seed); L = layout(p); X = np.zeros((n, p))
    k = len(L["parents_exo"]) + 4 + len(L["distractors"])
    ex_idx = L["parents_exo"] + L["sources"] + L["distractors"]
    cov = rho ** np.abs(np.subtract.outer(np.arange(k), np.arange(k)))
    X[:, ex_idx] = rng.multivariate_normal(np.zeros(k), cov, size=n)
    a = L["sources"]
    X[:, L["mediators"][0]] = X[:, a[0]] * X[:, a[1]] + 0.5 * rng.normal(size=n)
    X[:, L["mediators"][1]] = X[:, a[2]] * np.sin(X[:, a[3]]) + 0.5 * rng.normal(size=n)
    y = np.zeros(n)
    for t, c in enumerate(L["parents"]):
        y += G_FUNCS[t % len(G_FUNCS)](X[:, c])
    for t, (i, j) in enumerate(direct_pairs(p, regime)):
        y += beta * (X[:, i] * X[:, j] if t % 2 == 0 else 1.5 * np.sin(X[:, i]) * np.tanh(1.5 * X[:, j]))
    y += rng.normal(size=n)
    P0, P1 = L["parents_exo"][0], L["parents_exo"][1]
    X[:, L["descendants"][0]] = y + X[:, P0] * X[:, P1] + 0.5 * rng.normal(size=n)
    X[:, L["descendants"][1]] = 0.5 * y + rng.normal(size=n)
    return X, y


def label(p, regime, pair):
    L = layout(p); pr = tuple(sorted(pair))
    if pr in direct_pairs(p, regime):
        return "direct"
    if pr in [tuple(sorted(L["sources"][:2])), tuple(sorted(L["sources"][2:]))]:
        return "transitive"
    if any(c in L["descendants"] for c in pr):
        return "descendant"
    if pr == (L["parents_exo"][0], L["parents_exo"][1]):
        return "descendant_trap"
    return "null"
