"""Synthetic generators for GCMR jobs (pilot-compatible).

pilot_law / pilot_sample reproduce spec/pilot.py exactly (same RNG consumption) so K3 extends the pilot generator.
"""
import numpy as np

P_MARG = np.array([.10, .15, .25, .50])
N_MARG = P_MARG[::-1].copy()


def transport(a, b, rng):
    """north-west-corner coupling with random row/col orders (pilot.transport, generalised to D1 x D2)."""
    a = np.array(a, float)
    b = np.array(b, float)
    D1, D2 = len(a), len(b)
    z = np.zeros((D1, D2))
    io, jo = rng.permutation(D1), rng.permutation(D2)
    i = j = 0
    while i < D1 and j < D2:
        r, c = io[i], jo[j]
        v = min(a[r], b[c])
        z[r, c] = v
        a[r] -= v
        b[c] -= v
        if a[r] < 1e-12:
            i += 1
        if b[c] < 1e-12:
            j += 1
    return z


def pilot_law(rng):
    """(2, 4, 4) joint law: class 0 uses N marginals, class 1 P marginals; .15 product + .85 random transport."""
    return np.stack([.5 * (.15 * np.outer(a, a) + .85 * transport(a, a, rng)) for a in (N_MARG, P_MARG)])


def pilot_sample(law, n, rng):
    return rng.multinomial(n, law.ravel()).reshape(law.shape)


def pilot_regime(scenario, rng):
    """returns (source_law, target_law) for scenario in iid / coupling_shift / mild_moment_shift / label_flip."""
    source = pilot_law(rng)
    target = pilot_law(rng)
    if scenario == "iid":
        target = source.copy()
    elif scenario == "mild_moment_shift":
        target = .9 * target + .1 * target[::-1]
    elif scenario == "label_flip":
        target = target[::-1].copy()
    elif scenario != "coupling_shift":
        raise ValueError(scenario)
    return source, target


def two_view_groups(D1, D2):
    """row-group and column-group indicators over the D1*D2 cells (row-major), as pilot.matrices('all')."""
    G = []
    for k in range(D1):
        m = np.zeros((D1, D2))
        m[k, :] = 1
        G.append(m.ravel())
    for k in range(D2):
        m = np.zeros((D1, D2))
        m[:, k] = 1
        G.append(m.ravel())
    return np.array(G)


def smoothed_anchor(train):
    """Laplace-smoothed cell posterior from source train counts (2, ...)."""
    return ((train[1] + 1) / (train.sum(0) + 2)).ravel()


def naive_bayes(train):
    """pilot NB: Laplace counts, class prior x product of per-view marginals (2 views)."""
    c = train + 1
    prior = c.sum((1, 2)) / c.sum()
    nb = np.stack([prior[k] * np.outer(c[k].sum(1) / c[k].sum(), c[k].sum(0) / c[k].sum()) for k in (0, 1)])
    return (nb[1] / nb.sum(0)).ravel()


# ------------------------------------------------------------------------------------------- K2 support structures
def random_spanning_tree(D1, D2, rng):
    """uniform spanning tree of K_{D1,D2} via Aldous-Broder random walk; edges as (row, col)."""
    V = D1 + D2
    cur = int(rng.integers(V))
    seen = {cur}
    edges = []
    while len(seen) < V:
        nxt = int(rng.integers(D2)) + D1 if cur < D1 else int(rng.integers(D1))
        if nxt not in seen:
            seen.add(nxt)
            edges.append((cur, nxt - D1) if cur < D1 else (nxt, cur - D1))
        cur = nxt
    return sorted(edges)


def support_graph(structure, D, rng):
    """tree: spanning tree (2D-1 edges); one_cycle: tree + one extra edge; dense: all D*D cells."""
    if structure == "dense":
        return [(i, j) for i in range(D) for j in range(D)]
    t = random_spanning_tree(D, D, rng)
    if structure == "tree":
        return t
    if structure == "one_cycle":
        rest = [(i, j) for i in range(D) for j in range(D) if (i, j) not in set(t)]
        return sorted(t + [rest[int(rng.integers(len(rest)))]])
    raise ValueError(structure)
