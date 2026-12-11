"""A1 mathematical identity and Monte-Carlo checks (also used by test_srrg.py)."""
import numpy as np
import srrg_core as C
import srrg_data as D


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / max(1.0, float(np.max(np.abs(b)))))


def _weighted_design(rng, A=3, R=2, k=40, d=6):
    Xn = rng.normal(size=(A, R, k, d)) * rng.uniform(.3, 2, size=d)
    w = rng.uniform(.1, 1, size=(A, R, k))
    return Xn, w / w.sum(-1, keepdims=True)


def identity_checks(seed=12345, tau=.03):
    """each entry: max relative abs error of an exact algebraic identity (must be < 1e-9)"""
    rng = np.random.default_rng(seed)
    res = {}
    Xn, w = _weighted_design(rng)
    A, R, k, d = Xn.shape
    ds = C.design_stats(Xn, w)
    g = rng.normal(size=(A, d))
    alpha = rng.normal(size=(A, R))
    Y = np.einsum("arkd,ad->ark", Xn, g) + alpha[..., None]          # exact affine, fold intercepts
    yc, q, b = C.slopes(ds, Y[None])
    res["wls_exact_affine_recovery"] = _rel(b[0], np.broadcast_to(g[:, None], b[0].shape))
    res["gram_inverse"] = _rel(ds["G"] @ ds["Ginv"], np.broadcast_to(np.eye(d), ds["G"].shape))
    H = C.H_matrix(ds, tau)
    res["H_definition"] = _rel(H @ (np.eye(d) + tau * ds["Ginv"].mean(1)), np.broadcast_to(np.eye(d), H.shape))
    # noiseless: aligned replicates equal H g exactly, so aligned cross == target H g g^T H
    m = C.local_matrices(ds, Y[None], tau, methods=("shared_cross", "shared_raw", "shared_pooled"))
    Tg = C.outer(np.einsum("ade,ae->ad", H, g), np.einsum("ade,ae->ad", H, g))
    res["noiseless_aligned_cross_equals_target"] = _rel(m["shared_cross"][0], Tg)
    res["noiseless_pooled_equals_target"] = _rel(m["shared_pooled"][0], Tg)
    # R=1: aligned slope H b == ridge slope (G+tau I)^-1 q
    ds1 = C.design_stats(Xn[:, :1], w[:, :1])
    Ye = rng.normal(size=(1, A, 1, k))
    _, q1, b1 = C.slopes(ds1, Ye)
    H1 = C.H_matrix(ds1, tau)
    ridge = np.linalg.solve(ds1["G"][:, 0] + tau * np.eye(d), q1[0, :, 0][..., None])[..., 0]
    res["R1_aligned_equals_ridge"] = _rel(np.einsum("ade,ae->ad", H1, b1[0, :, 0]), ridge)
    # cross formula for R=3 vs explicit pairwise sum
    Xn3, w3 = _weighted_design(rng, R=3)
    ds3 = C.design_stats(Xn3, w3)
    Y3 = rng.normal(size=(2,) + Xn3.shape[:3])
    m3 = C.local_matrices(ds3, Y3, tau, methods=("shared_cross", "cross_unaligned"))
    _, q3, b3 = C.slopes(ds3, Y3)
    H3 = C.H_matrix(ds3, tau)
    z = np.einsum("ade,pare->pard", H3, b3)
    expl = sum(C.outer(z[:, :, r], z[:, :, s]) for r in range(3) for s in range(3) if r != s) / 6
    res["cross_formula_R3"] = _rel(m3["shared_cross"], expl)
    t = np.linalg.solve(ds3["G"][None] + tau * np.eye(d), q3[..., None])[..., 0]
    explu = sum(C.outer(t[:, :, r], t[:, :, s]) for r in range(3) for s in range(3) if r != s) / 6
    res["cross_unaligned_formula_R3"] = _rel(m3["cross_unaligned"], explu)
    # pooled slope and HC3 vs explicit stacked WLS with fold dummies
    Yr = rng.normal(size=(1, A, R, k)) + np.einsum("arkd,ad->ark", Xn, g)[None]
    mp = C.local_matrices(ds, Yr, tau, methods=("shared_hc3",))
    errs_b, errs_v = [], []
    for a in range(A):
        Z = np.zeros((R * k, R + d))
        ww = np.zeros(R * k)
        yy = np.zeros(R * k)
        for r in range(R):
            Z[r * k:(r + 1) * k, r] = 1
            Z[r * k:(r + 1) * k, R:] = Xn[a, r]
            ww[r * k:(r + 1) * k] = w[a, r]
            yy[r * k:(r + 1) * k] = Yr[0, a, r]
        ZtWZ = Z.T @ (ww[:, None] * Z)
        beta = np.linalg.solve(ZtWZ, Z.T @ (ww * yy))
        e = yy - Z @ beta
        h = ww * np.einsum("ij,jk,ik->i", Z, np.linalg.inv(ZtWZ), Z)
        meat = Z.T @ (((ww * e / (1 - h)) ** 2)[:, None] * Z)
        Vfull = np.linalg.inv(ZtWZ) @ meat @ np.linalg.inv(ZtWZ)
        errs_b.append(_rel(mp["b_pooled"][0, a], beta[R:]))
        errs_v.append(_rel(mp["V_hc3"][0, a], Vfull[R:, R:]))
    res["pooled_slope_equals_stacked_WLS"] = max(errs_b)
    res["hc3_equals_explicit_sandwich"] = max(errs_v)
    # oracle covariance in the pilot setting == sigma^2/n (G0+G1)^-1
    Xp, Yp, gp, s2p = D.pilot_data(3, 1.0, .15, anchors=4)
    n = Xp.shape[2]
    dsp = C.design_stats(Xp, np.full(Xp.shape[:3], 1.0 / n), reject=False)
    mo = C.local_matrices(dsp, Yp[None], tau, s2=s2p, methods=("shared_oracle_debias",))
    res["oracle_cov_equals_sigma2_over_n_Gs_inv"] = _rel(mo["V_oracle"], np.linalg.inv(dsp["Gs"]) / n)
    return res


MC_ENTRIES = [(0, 0), (1, 1), (0, 1), (2, 2), (0, 2), (2, 3)]


def mc_checks(seed=2024, n_rep=20000, batch=5000, regimes=("anisotropic", "rot90"), tau=.03, n_anchor=2):
    """Fixed design, repeated Gaussian noise (sigma=1).
    H02: E[raw aligned] - T = R^-1 sum_r H Cov(b_r) H   (3 SE per preselected entry)
    H03: E[aligned cross] = T                            (3 SE)
    oracle: E[H(b_p b_p^T - V)H] = T                     (3 SE)
    H04: E||oracle - T||_F^2 <= E||cross - T||_F^2 per anchor (Rao-Blackwell), paired MC difference."""
    out = {}
    for regime in regimes:
        Xn, _, g, s2 = D.a2_data(seed, regime, anchors=n_anchor)
        n = Xn.shape[2]
        ds = C.design_stats(Xn, np.full(Xn.shape[:3], 1.0 / n))
        H = C.H_matrix(ds, tau)
        Hg = np.einsum("ade,ae->ad", H, g)
        T = C.outer(Hg, Hg)                                           # (A,d,d)
        meat = np.einsum("ark,arkd,arke->arde", ds["w"] ** 2 * s2, ds["Xc"], ds["Xc"])
        covb = ds["Ginv"] @ meat @ ds["Ginv"]
        bias_raw = np.einsum("ade,aref,afg->adg", H, covb, H) / ds["R"]
        mean_sig = np.einsum("arkd,ad->ark", ds["Xc"], g)
        rng = np.random.default_rng([seed, 99])
        keys = ("shared_raw", "shared_cross", "shared_oracle_debias", "shared_hc3")
        s1 = {m: 0.0 for m in keys}
        s2s = {m: 0.0 for m in keys}
        e1 = {m: 0.0 for m in keys}
        dsum = dsq = 0.0
        hsum = hsq = 0.0
        for start in range(0, n_rep, batch):
            nb = min(batch, n_rep - start)
            Y = mean_sig[None] + rng.normal(size=(nb,) + mean_sig.shape)
            m = C.local_matrices(ds, Y, tau, s2=s2, methods=keys)
            for k in keys:
                s1[k] = s1[k] + m[k].sum(0)
                s2s[k] = s2s[k] + (m[k] ** 2).sum(0)
                e1[k] = e1[k] + ((m[k] - T[None]) ** 2).sum((-1, -2)).sum(0)
            diff = ((m["shared_oracle_debias"] - T) ** 2).sum((-1, -2)) - ((m["shared_cross"] - T) ** 2).sum((-1, -2))
            dsum = dsum + diff.sum(0)
            dsq = dsq + (diff ** 2).sum(0)
            hd = ((m["shared_hc3"] - T) ** 2).sum((-1, -2)) - ((m["shared_cross"] - T) ** 2).sum((-1, -2))
            hsum = hsum + hd.sum(0)
            hsq = hsq + (hd ** 2).sum(0)
        N = n_rep
        rr = {}
        for k in keys:
            mean = s1[k] / N
            se = np.sqrt(np.maximum(s2s[k] / N - mean ** 2, 0) / N)
            expect = T + bias_raw if k == "shared_raw" else T
            z = np.abs(mean - expect) / np.where(se > 0, se, np.inf)
            zs = [float(z[a, i, j]) for a in range(len(T)) for (i, j) in MC_ENTRIES]
            rr[k] = {"max_abs_z": max(zs), "n_entries": len(zs), "within_3se": bool(max(zs) <= 3.0),
                     "mse_frob": (e1[k] / N).tolist()}
        md = dsum / N
        sd_d = np.sqrt(np.maximum(dsq / N - md ** 2, 0) / N)
        rr["H04_oracle_minus_cross_mse"] = {"mean_diff": md.tolist(), "se": sd_d.tolist(),
                                            "oracle_not_worse": bool(np.all(md <= 0))}
        mh = hsum / N
        rr["hc3_minus_cross_mse"] = {"mean_diff": mh.tolist(),
                                     "se": np.sqrt(np.maximum(hsq / N - mh ** 2, 0) / N).tolist()}
        rr["raw_bias_trace_theory"] = np.trace(bias_raw, axis1=1, axis2=2).tolist()
        out[regime] = rr
    return out
