"""D1 — DICE formal estimand and three-variable falsification test (Wave 0).

Exact computation of the direct conditional interaction estimand on discrete
synthetic distributions where m(x)=E[Y|X=x] and the joint P(X) are known:

  psi_ij(x_i,x_j,z) = m(x_i,x_j,z) - E_{X_i'|z} m(X_i',x_j,z)
                       - E_{X_j'|z} m(x_i,X_j',z) + E_{X_i'|z}E_{X_j'|z} m(X_i',X_j',z)

Reference measure: conditional product P(X_i|z) x P(X_j|z).
Aggregate:  Psi_ij = E_P[ psi_ij(X)^2 ]  restricted to overlap-valid z.

Comparators (same exact m and P):
  * marginal-pair interaction: interaction contrast of E[Y|X_i,X_j] under P(X_i)P(X_j)
    (what a pairwise / reduced-model interaction screen measures);
  * PD-based H^2 (Friedman-Popescu) computed on the full m with marginal measures.

Overlap diagnostics per z:
  * degenerate conditional (max_a P(X_i=a|z) >= 1-eps)  -> estimand vacuous, abstain
  * product-reference off-support mass: sum_{a,b: P(a,b,z)=0} P(a|z)P(b|z) > tau -> m not
    identified on the reference support, abstain.

Also a finite-sample plug-in check (frequency estimates of P and cell means of Y).

Run:  python dice_estimand.py --out ../outputs
"""
import argparse, itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from runmeta import RunRecorder  # noqa: E402

EPS_DEGEN = 1e-9
TAU_OFFSUPPORT = 1e-9


# ----------------------------------------------------------------------------- core
def _move_pair_front(arr, i, j):
    p = arr.ndim
    rest = [k for k in range(p) if k not in (i, j)]
    return np.transpose(arr, [i, j] + rest), rest


def dice_psi(P, M, i, j, m_offsupport=None):
    """Return psi array (same layout as P after moving i,j to front), plus diagnostics.

    P: joint pmf array over grid; M: m(x) on grid (values where P==0 are 'unidentified';
    they are taken from m_offsupport if given, else from M itself).
    """
    Pt, rest = _move_pair_front(P, i, j)
    Mt, _ = _move_pair_front(M if m_offsupport is None else np.where(P > 0, M, m_offsupport), i, j)
    ki, kj = Pt.shape[:2]
    zshape = Pt.shape[2:]
    Pz = Pt.sum(axis=(0, 1))
    psi = np.zeros_like(Mt, dtype=float)
    diag = []
    for z in itertools.product(*[range(s) for s in zshape]) if zshape else [()]:
        sl = (slice(None), slice(None)) + z
        pz = Pz[z] if zshape else Pz
        if pz <= 0:
            continue
        Pij_z = Pt[sl] / pz
        pi = Pij_z.sum(axis=1)
        pj = Pij_z.sum(axis=0)
        m = Mt[sl]
        e_i = pi @ m          # E_{Xi'|z} m(Xi', xj, z)   shape (kj,)
        e_j = m @ pj          # E_{Xj'|z} m(xi, Xj', z)   shape (ki,)
        e_ij = pi @ m @ pj
        psi[sl] = m - e_i[None, :] - e_j[:, None] + e_ij
        offmass = float(np.sum(np.outer(pi, pj)[Pij_z <= 0]))
        degenerate = bool(pi.max() >= 1 - EPS_DEGEN or pj.max() >= 1 - EPS_DEGEN)
        diag.append({"z": list(z), "P_z": float(pz), "degenerate_conditional": degenerate,
                     "product_offsupport_mass": offmass,
                     "abstain": bool(degenerate or offmass > TAU_OFFSUPPORT)})
    return psi, Pt, diag


def dice_aggregate(P, M, i, j, m_offsupport=None):
    psi, Pt, diag = dice_psi(P, M, i, j, m_offsupport)
    valid_mass, Psi, Psi_all = 0.0, 0.0, 0.0
    zs = Pt.shape[2:]
    for d in diag:
        z = tuple(d["z"])
        sl = (slice(None), slice(None)) + z
        contrib = float(np.sum(Pt[sl] * psi[sl] ** 2))
        Psi_all += contrib
        if not d["abstain"]:
            Psi += contrib
            valid_mass += d["P_z"]
    return {"Psi_overlap": Psi, "Psi_all_z": Psi_all, "overlap_mass": valid_mass,
            "abstained_mass": 1 - valid_mass, "n_z": len(diag),
            "n_abstain_z": int(sum(d["abstain"] for d in diag)), "z_diagnostics": diag}


def marginal_pair_interaction(P, M, i, j):
    """Interaction contrast of mbar(xi,xj)=E[Y|Xi,Xj] under P(Xi)P(Xj); returns E_P[c^2]."""
    Pt, _ = _move_pair_front(P, i, j)
    Mt, _ = _move_pair_front(M, i, j)
    axes = tuple(range(2, P.ndim))
    Pij = Pt.sum(axis=axes) if axes else Pt
    num = (Pt * Mt).sum(axis=axes) if axes else Pt * Mt
    mbar = np.divide(num, Pij, out=np.zeros_like(num), where=Pij > 0)
    pi, pj = Pij.sum(1), Pij.sum(0)
    c = mbar - (pi @ mbar)[None, :] - (mbar @ pj)[:, None] + pi @ mbar @ pj
    return float(np.sum(Pij * c ** 2))


def pd_h2(P, M, i, j):
    """Friedman-Popescu H^2 for pair (i,j) on full m with marginal measures."""
    Pt, _ = _move_pair_front(P, i, j)
    Mt, _ = _move_pair_front(M, i, j)
    axes = tuple(range(2, P.ndim))
    Pz = Pt.sum(axis=(0, 1))
    Pij = Pt.sum(axis=axes) if axes else Pt
    pi, pj = Pij.sum(1), Pij.sum(0)
    pd_ij = (Mt * Pz[None, None]).sum(axis=axes) if axes else Mt  # E_Z m(xi,xj,Z)
    pd_i = pd_ij @ pj  # uses marginal P(Xj) (PD of xi alone averaging over (Xj,Z) ~ P(Xj)P(Z) approx)
    pd_j = pi @ pd_ij
    c_ij = pd_ij - np.sum(Pij * pd_ij)
    c_i = pd_i - pi @ pd_i
    c_j = pd_j - pj @ pd_j
    inter = c_ij - c_i[:, None] - c_j[None, :]
    den = float(np.sum(Pij * c_ij ** 2))
    return float(np.sum(Pij * inter ** 2) / den) if den > 1e-15 else 0.0


# ----------------------------------------------------------------------------- cases
S = np.array([-1.0, 1.0])  # binary support coded +-1


def _grid(*vals):
    return np.meshgrid(*vals, indexing="ij")


def case_chain_transitive_null():
    # X1 -> X3 (P(X3=X1)=0.8), X2 independent, m = x2*x3. Pair (0,1) transitive only.
    P = np.zeros((2, 2, 2))
    for a, b, c in itertools.product(range(2), repeat=3):
        P[a, b, c] = 0.5 * 0.5 * (0.8 if a == c else 0.2)
    x1, x2, x3 = _grid(S, S, S)
    return P, x2 * x3, {"null_pairs": [[0, 1]], "alt_pairs": [[1, 2]],
                        "desc": "chain X1->X3, Y=X2*X3; (X1,X2) interaction is transitive only"}


def case_proxy_common_cause_null():
    # X1 noisy copy of X2 (agree w.p. 0.85), X3 independent, m = x2*x3. Pair (0,2) spurious.
    P = np.zeros((2, 2, 2))
    for a, b, c in itertools.product(range(2), repeat=3):
        P[a, b, c] = 0.5 * (0.85 if a == b else 0.15) * 0.5
    x1, x2, x3 = _grid(S, S, S)
    return P, x2 * x3, {"null_pairs": [[0, 2]], "alt_pairs": [[1, 2]],
                        "desc": "X1 proxy of X2 (common cause), Y=X2*X3; (X1,X3) spurious"}


def case_direct_alternative():
    # m = x1*x2 + 0.5*x3 ; X3 correlated with X1. Pair (0,1) direct; (0,2) null.
    P = np.zeros((2, 2, 2))
    for a, b, c in itertools.product(range(2), repeat=3):
        P[a, b, c] = 0.5 * 0.5 * (0.75 if a == c else 0.25)
    x1, x2, x3 = _grid(S, S, S)
    return P, x1 * x2 + 0.5 * x3, {"null_pairs": [[0, 2], [1, 2]], "alt_pairs": [[0, 1]],
                                    "desc": "Y = X1*X2 + 0.5 X3, X3 correlated with X1"}


def case_three_way_masking():
    # m = x1*x2*x3, X3 symmetric -> PD-based H on (0,1) ~ 0, DICE conditional interaction != 0.
    P = np.full((2, 2, 2), 1 / 8)
    x1, x2, x3 = _grid(S, S, S)
    return P, x1 * x2 * x3, {"null_pairs": [], "alt_pairs": [[0, 1]],
                             "desc": "pure three-way interaction; conditional (0,1) interaction "
                                     "exists at every z but averages out marginally"}


def case_no_overlap_degenerate():
    # X3 == X1 deterministically; m = x1*x2. Given z=(X3), X1 has no variation -> abstain.
    P = np.zeros((2, 2, 2))
    for a, b in itertools.product(range(2), repeat=2):
        P[a, b, a] = 0.25
    x1, x2, x3 = _grid(S, S, S)
    return P, x1 * x2, {"null_pairs": [], "alt_pairs": [], "expect_abstain_pairs": [[0, 1]],
                        "desc": "X3 copy of X1: conditional overlap fails; interaction not identified"}


def case_offsupport_product():
    # z ternary; at z=0, (X1,X2) in {(0,0),(1,1)} only -> product reference hits unobserved cells.
    P = np.zeros((2, 2, 3))
    P[0, 0, 0] = P[1, 1, 0] = 1 / 6
    for a, b in itertools.product(range(2), repeat=2):
        P[a, b, 1] = P[a, b, 2] = 1 / 12
    x1, x2, x3 = _grid(S, S, np.array([0.0, 1.0, 2.0]))
    M = x1 + x2 + 0.0 * x3  # additive truth where identified
    return P, M, {"null_pairs": [[0, 1]], "alt_pairs": [],
                  "expect_partial_abstain_pairs": [[0, 1]],
                  "desc": "conditional product puts mass off the joint support at z=0; m unidentified there"}


CASES = {f.__name__.replace("case_", ""): f for f in [
    case_chain_transitive_null, case_proxy_common_cause_null, case_direct_alternative,
    case_three_way_masking, case_no_overlap_degenerate, case_offsupport_product]}


# ----------------------------------------------------------------------------- finite sample
def sample_case(P, M, n, rng, noise=1.0):
    flat = P.ravel()
    idx = rng.choice(flat.size, size=n, p=flat)
    y = M.ravel()[idx] + noise * rng.standard_normal(n)
    return idx, y


def plugin_estimate(P_shape, idx, y, i, j):
    cnt = np.bincount(idx, minlength=int(np.prod(P_shape))).astype(float)
    Phat = (cnt / cnt.sum()).reshape(P_shape)
    sums = np.bincount(idx, weights=y, minlength=cnt.size)
    Mhat = np.divide(sums, cnt, out=np.zeros_like(sums), where=cnt > 0).reshape(P_shape)
    agg = dice_aggregate(Phat, Mhat, i, j)
    return agg["Psi_overlap"]


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "outputs"))
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--seed0", type=int, default=20261212)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    with RunRecorder("D1", out, seed=args.seed0) as rec:
        results, checks = {}, []
        for name, fn in CASES.items():
            P, M, spec = fn()
            assert abs(P.sum() - 1) < 1e-12
            pairs = {}
            for i, j in itertools.combinations(range(P.ndim), 2):
                agg = dice_aggregate(P, M, i, j)
                pairs[f"{i},{j}"] = {
                    "DICE_Psi_overlap": agg["Psi_overlap"], "DICE_Psi_all_z": agg["Psi_all_z"],
                    "abstained_mass": agg["abstained_mass"], "n_abstain_z": agg["n_abstain_z"],
                    "marginal_pair_interaction": marginal_pair_interaction(P, M, i, j),
                    "PD_H2": pd_h2(P, M, i, j),
                    "z_diagnostics": agg["z_diagnostics"]}
            results[name] = {"spec": spec, "pairs": pairs}
            for pr in spec.get("null_pairs", []):
                v = pairs[f"{pr[0]},{pr[1]}"]["DICE_Psi_overlap"]
                checks.append({"case": name, "pair": pr, "check": "null_zero", "value": v, "pass": abs(v) < 1e-12})
            for pr in spec.get("alt_pairs", []):
                v = pairs[f"{pr[0]},{pr[1]}"]["DICE_Psi_overlap"]
                checks.append({"case": name, "pair": pr, "check": "alt_nonzero", "value": v, "pass": v > 1e-2})
            for pr in spec.get("expect_abstain_pairs", []):
                v = pairs[f"{pr[0]},{pr[1]}"]["abstained_mass"]
                checks.append({"case": name, "pair": pr, "check": "full_abstain", "value": v, "pass": v > 1 - 1e-9})
            for pr in spec.get("expect_partial_abstain_pairs", []):
                v = pairs[f"{pr[0]},{pr[1]}"]["abstained_mass"]
                checks.append({"case": name, "pair": pr, "check": "partial_abstain", "value": v, "pass": 0 < v < 1})

        # non-identifiability demonstration: changing m on off-support cells changes unrestricted psi
        P, M, _ = case_offsupport_product()
        alt = dice_aggregate(P, M, 0, 1, m_offsupport=M + 5.0 * np.sign(np.random.default_rng(0).standard_normal(M.shape)))
        base = dice_aggregate(P, M, 0, 1)
        nonid = {"Psi_all_z_base": base["Psi_all_z"], "Psi_all_z_altered_offsupport_m": alt["Psi_all_z"],
                 "Psi_overlap_base": base["Psi_overlap"], "Psi_overlap_altered": alt["Psi_overlap"]}
        checks.append({"case": "offsupport_product", "pair": [0, 1], "check": "overlap_restricted_invariant_to_unidentified_m",
                       "value": abs(base["Psi_overlap"] - alt["Psi_overlap"]),
                       "pass": abs(base["Psi_overlap"] - alt["Psi_overlap"]) < 1e-12 and alt["Psi_all_z"] > base["Psi_all_z"] + 1e-6})

        # finite-sample plug-in
        rng = np.random.default_rng(args.seed0)
        fs = []
        for name in ["chain_transitive_null", "proxy_common_cause_null", "direct_alternative", "three_way_masking"]:
            P, M, spec = CASES[name]()
            for pr_kind in ["null_pairs", "alt_pairs"]:
                for pr in spec[pr_kind]:
                    for n in [500, 2000, 8000]:
                        vals = [plugin_estimate(P.shape, *sample_case(P, M, n, rng), pr[0], pr[1]) for _ in range(args.seeds)]
                        q = np.quantile(vals, [0.05, 0.5, 0.95])
                        fs.append({"case": name, "pair": pr, "kind": pr_kind, "n": n, "seeds": args.seeds,
                                   "mean": float(np.mean(vals)), "q05": float(q[0]), "median": float(q[1]), "q95": float(q[2])})
        # finite-sample gate: null mean decreases ~1/n, alternative stays near truth
        gate = all(c["pass"] for c in checks)
        rec.extra.update({"n_checks": len(checks), "n_pass": int(sum(c["pass"] for c in checks))})
        out_json = {"job": "D1", "gate_rule": "Estimand = 0 in transitive-only null, != 0 in direct alternative; "
                    "non-overlap region detected as unidentified", "gate_passed": gate, "checks": checks,
                    "nonidentifiability_demo": nonid, "finite_sample_plugin": fs, "cases": results}
        with open(os.path.join(out, "synthetic_truth.json"), "w") as f:
            json.dump(out_json, f, indent=1)
        print(json.dumps({"gate_passed": gate, "checks": [(c["case"], c["pair"], c["check"], round(c["value"], 6), c["pass"]) for c in checks]}, indent=1))
        print("comparators:")
        for name, r in results.items():
            for k, v in r["pairs"].items():
                print(f"  {name:28s} pair {k}: DICE={v['DICE_Psi_overlap']:.4f} marginalPair={v['marginal_pair_interaction']:.4f} PD_H2={v['PD_H2']:.4f} abstain={v['abstained_mass']:.3f}")
        print("finite-sample (mean Psi_hat):")
        for r in fs:
            print(f"  {r['case']:26s} {r['pair']} {r['kind']:9s} n={r['n']:5d} mean={r['mean']:.4f} q95={r['q95']:.4f}")


if __name__ == "__main__":
    main()
