"""Correctness checks for CISIR (J1 'unit tests explicit pair vs grouped GEMM, basis orthogonality and
prediction serialization' + H1/H2 population checks + pilot consistency). Each check raises on failure.
Used by job J1 (written to unit_tests.xml) and by test_cisir.py."""
import itertools
import json
import math
import time
import numpy as np
from scipy.linalg import hadamard
import cisir_core as cc
import cisir_synth as cs


def check_pair_vs_grouped_gemm():
    rng = np.random.default_rng(11)
    for p, G, n in ((7, 4, 200), (20, 8, 503)):
        X = rng.normal(size=(n, p))
        c = rng.integers(0, G, n)
        r = rng.normal(size=n)
        A = cc.moments_explicit(X, c, r, G)
        B = cc.moments_grouped_gemm(X, c, r, G)
        C = cc.GroupedData(X, c, G).moments(r)
        assert A.shape == (p * (p - 1) // 2, G)
        assert np.allclose(A, B, rtol=0, atol=1e-12), np.abs(A - B).max()
        assert np.allclose(A, C, rtol=0, atol=1e-12), np.abs(A - C).max()
        # brute force for one entry
        i, j = cc.pair_index(p)
        k = len(i) // 2
        g = 1
        bf = sum(r[t] * X[t, i[k]] * X[t, j[k]] for t in range(n) if c[t] == g) / n
        assert abs(bf - A[k, g]) < 1e-12


def check_batched_permutation_moments():
    """batched GEMM over (observed + permutations) == one-at-a-time; permutations stay within context"""
    rng = np.random.default_rng(5)
    n, p, G = 160, 9, 4
    X = rng.choice([-1.0, 1.0], (n, p))
    c = np.repeat(np.arange(G), n // G)
    rng.shuffle(c)
    y = rng.normal(size=n)
    perm = cc.within_context_permutations(c, 7, rng)
    assert np.all(c[perm] == c[:, None])
    for col in range(7):
        assert sorted(perm[:, col].tolist()) == list(range(n))
    R = np.column_stack([y, y[perm]])
    gd = cc.GroupedData(X, c, G)
    Mb = gd.moments(R)
    for m in range(R.shape[1]):
        assert np.allclose(Mb[:, :, m], cc.moments_explicit(X, c, R[:, m], G), rtol=0, atol=1e-12)
    bases = cc.bases_for(["walsh", "local"], np.full(G, 1 / G))
    res, v = cc.search_scores(Mb, bases, ["walsh", "local"])
    tb = cc.max_statistic(res, v)
    for m in range(R.shape[1]):
        r1, v1 = cc.search_scores(Mb[:, :, m], bases, ["walsh", "local"])
        assert abs(cc.max_statistic(r1, v1)[0] - tb[m]) < 1e-9


def check_basis_orthogonality():
    for G in (2, 4, 8, 16):
        H = hadamard(G).astype(float)
        assert np.allclose(H.T @ H / G, np.eye(G), atol=1e-14)
        u = np.full(G, 1 / G)
        for f in ("pooled", "walsh", "local"):
            B = cc.context_basis(f, u)
            assert np.allclose(B.T @ np.diag(u) @ B, np.eye(B.shape[1]), atol=1e-12)
        assert np.allclose(cc.context_basis("walsh", u), H)
        assert np.allclose(cc.context_basis("local", u), np.sqrt(G) * np.eye(G))
    pi = np.asarray(cs.IMBALANCED_PI)
    for f in ("pooled", "walsh", "local"):
        B = cc.context_basis(f, pi)
        assert np.allclose(B.T @ np.diag(pi) @ B, np.eye(B.shape[1]), atol=1e-10), f
    Bw = cc.context_basis("walsh", pi)
    assert np.allclose(Bw[:, 0], 1.0), "weighted Walsh keeps the constant first column"
    try:
        cc.context_basis("walsh", np.full(6, 1 / 6))
        raise AssertionError("Walsh must refuse G != 2^q")
    except ValueError:
        pass


def check_parseval_truncation():
    """H2 / Proposition 2: with B orthonormal under pi, ||a||^2_pi = sum theta^2 and keeping a support K
    leaves approximation risk sum_{k not in K} theta_k^2"""
    rng = np.random.default_rng(3)
    for pi in (np.full(8, 1 / 8), np.asarray(cs.IMBALANCED_PI)):
        for f in ("walsh", "local"):
            B = cc.context_basis(f, pi)
            a = rng.normal(size=8)
            theta = B.T @ (pi * a)
            assert np.allclose(B @ theta, a, atol=1e-10)
            assert abs(np.sum(pi * a * a) - np.sum(theta ** 2)) < 1e-10
            K = np.argsort(-np.abs(theta))[:3]
            aK = B[:, K] @ theta[K]
            rest = np.setdiff1d(np.arange(8), K)
            assert abs(np.sum(pi * (a - aK) ** 2) - np.sum(theta[rest] ** 2)) < 1e-10


def check_population_identification():
    """H1 / Proposition 1 exactly (full enumeration of x in {-1,1}^p): E[Y x_i x_j | C=c] = a_ij(c) and the
    pooled moment equals E_C a_ij(C) (cancellation when it is 0 although E a^2 > 0)."""
    p, G = 5, 4
    xs = np.array(list(itertools.product([-1.0, 1.0], repeat=p)))
    a01 = np.array([1.0, -1.0, 1.0, -1.0])           # cancels when pooled
    a23 = np.array([0.0, 0.0, 2.0, 0.0])             # localized
    for g in range(G):
        f = a01[g] * xs[:, 0] * xs[:, 1] + a23[g] * xs[:, 2] * xs[:, 3] + 0.7 * xs[:, 4]  # + main effect x4
        for (i, j) in itertools.combinations(range(p), 2):
            mom = np.mean(f * xs[:, i] * xs[:, j])
            want = a01[g] if (i, j) == (0, 1) else a23[g] if (i, j) == (2, 3) else 0.0
            assert abs(mom - want) < 1e-12, ((i, j), g, mom)
    assert abs(a01.mean()) < 1e-15 and np.mean(a01 ** 2) > 0


def check_serialization_and_fallback():
    d = cs.make_dataset(7, "mixed", 512, n_test=300, p=16)
    X, c, y = d["X"], d["c"], d["y"]
    pi = np.bincount(c, minlength=8) / len(c)
    mu, sd = cc.standardizer(X)
    sel = cc.raw_select(X, c, y, 8, ["walsh", "local"], pi, 8, 32, mu, sd)
    assert sel, "mixed data should select something"
    m = cc.CISIRModel(16, 8, pi, ["walsh", "local"], sel, mu, sd, 0.01, True, {"seed": 7}).fit(X, c, y)
    s = m.to_json()
    m2 = cc.CISIRModel.from_json(s)
    ct = d["ct"].copy()
    ct[:20] = -1                                   # unseen context
    p1, p2 = m.predict(d["Xt"], ct), m2.predict(d["Xt"], ct)
    assert np.array_equal(p1, p2), "predictions must be bit-identical after JSON round trip"
    assert json.loads(s)["schema"] == cc.SCHEMA_VERSION
    # fallback = intercept + sum pooled component
    a = m.context_coefficients()
    abar = a @ pi
    Xs = (d["Xt"][:20] - mu) / sd
    fb = m.intercept + sum(abar[k] * Xs[:, m.I[pp]] * Xs[:, m.J[pp]] for k, (pp, _, _) in enumerate(m.selection))
    assert np.allclose(p1[:20], fb, atol=1e-12)
    # known contexts: prediction == intercept + sum_pairs a_hat(c) z
    Xs2 = (d["Xt"][20:] - mu) / sd
    direct = m.intercept + sum(a[k, d["ct"][20:]] * Xs2[:, m.I[pp]] * Xs2[:, m.J[pp]]
                               for k, (pp, _, _) in enumerate(m.selection))
    assert np.allclose(p1[20:], direct, atol=1e-10)


def check_permutation_equivariance():
    """relabelling features permutes the selected pairs (no ties in continuous data)"""
    d = cs.make_dataset(4, "mixed", 1024, n_test=10, p=12)
    X, c, y = d["X"], d["c"], d["y"]
    pi = np.full(8, 1 / 8)
    perm = np.random.default_rng(0).permutation(12)
    s1 = cc.raw_select(X, c, y, 8, ["walsh", "local"], pi, 8, 32)
    s2 = cc.raw_select(X[:, perm], c, y, 8, ["walsh", "local"], pi, 8, 32)
    I, J = cc.pair_index(12)
    m1 = {(int(I[p]), int(J[p])): (f, tuple(a)) for p, f, a in s1}
    m2 = {}
    for p, f, a in s2:
        i, j = int(perm[I[p]]), int(perm[J[p]])
        m2[(min(i, j), max(i, j))] = (f, tuple(a))
    assert m1 == m2


def check_core_matches_pilot_select():
    """production scoring (vectorised, batched) reproduces the pilot's select() on pilot data"""
    import importlib.util
    import os
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pilot_ref", "pilot.py")
    spec = importlib.util.spec_from_file_location("cisir_pilot_ref", path)
    pil = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pil)
    H = hadamard(8).astype(float)
    bases = {"walsh": H, "local": np.eye(8) * np.sqrt(8), "pooled": np.ones((8, 1))}
    for mode in ("mixed", "null", "switch"):
        for seed in range(3):
            rng = np.random.default_rng(seed)
            x, c, y, s = pil.gen(rng, pil.N, mode)
            for method in ("pooled", "walsh", "local", "adaptive"):
                fam = ["walsh", "local"] if method == "adaptive" else [method]
                M = cc.moments_explicit(x, c, y, 8)
                res, v = cc.search_scores(M, {f: bases[f] for f in fam}, fam)
                mine = cc.greedy_budget(cc.candidates(res, fam), 4, 10 ** 9)
                ref = pil.select(x, c, y, method)
                assert [(p, f, sorted(a)) for p, f, a in mine] == [(p, f, sorted(a)) for p, f, a in ref], \
                    (mode, seed, method)


def check_pvalue_and_split():
    assert cc.pvalue_maxT(5.0, [1, 2, 3]) == 0.25
    assert cc.pvalue_maxT(0.0, [1, 2, 3]) == 1.0
    assert abs(cc.pvalue_maxT(10.0, np.zeros(99)) - 0.01) < 1e-15
    c = np.repeat(np.arange(4), 10)
    m = cc.stratified_split(c, 0.5, np.random.default_rng(0))
    assert all(m[c == g].sum() == 5 for g in range(4))
    pen = cc.penalty_table(8, 2016, 2)
    assert abs(pen[0] - (math.log(2016) + math.log(2) + math.log(8) + 1)) < 1e-12


ALL_CHECKS = [check_pair_vs_grouped_gemm, check_batched_permutation_moments, check_basis_orthogonality,
              check_parseval_truncation, check_population_identification, check_serialization_and_fallback,
              check_permutation_equivariance, check_core_matches_pilot_select, check_pvalue_and_split]


def run_all():
    out = []
    for fn in ALL_CHECKS:
        t = time.perf_counter()
        try:
            fn()
            out.append({"name": fn.__name__, "ok": True, "seconds": time.perf_counter() - t, "error": None})
        except Exception as e:                     # recorded, never swallowed silently
            import traceback
            out.append({"name": fn.__name__, "ok": False, "seconds": time.perf_counter() - t,
                        "error": f"{type(e).__name__}: {e}\n{traceback.format_exc()}"})
    return out


def junit_xml(results, suite="cisir.J1"):
    from xml.sax.saxutils import escape, quoteattr
    fails = sum(not r["ok"] for r in results)
    tot = sum(r["seconds"] for r in results)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<testsuite name={quoteattr(suite)} tests="{len(results)}" failures="{fails}" errors="0" '
             f'time="{tot:.3f}">']
    for r in results:
        lines.append(f'  <testcase classname={quoteattr(suite)} name={quoteattr(r["name"])} time="{r["seconds"]:.3f}">')
        if not r["ok"]:
            lines.append(f'    <failure message={quoteattr(r["error"].splitlines()[0])}>{escape(r["error"])}</failure>')
        lines.append("  </testcase>")
    lines.append("</testsuite>")
    return "\n".join(lines) + "\n"
