"""L1 — coverage / false-safe / efficiency simulation for the paired-risk HT audit (Wave 0, toy).

For each scenario a finite target pool (N=5000) with fixed labels is generated ONCE per population seed;
the query design is then re-randomised R times. Reported:
  * coverage   = P(LCB <= Delta)                      (target >= 1-alpha)
  * false_safe = P(deploy | Delta <= 0)               (target <= alpha)
  * power      = P(deploy | Delta > 0)
  * exact design variance ratio  Var_uniform / Var_design  (efficiency, uses true d_i; analysis only)
Run: python coverage_simulation.py --out ../outputs
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))
import lqsa_core as L  # noqa: E402
from runmeta import RunRecorder  # noqa: E402

N = 5000
ALPHA = 0.05


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def make_pool(scenario, rng):
    """Returns p0 (source), p1 (candidate), y (fixed labels)."""
    x = rng.standard_normal((N, 2))
    logit_true = 1.5 * x[:, 0] - 1.0 * x[:, 1]
    eta = sigmoid(logit_true)
    y = (rng.random(N) < eta).astype(float)
    if scenario == "helpful":          # source miscalibrated (shift), candidate fixes most of it
        p0 = sigmoid(logit_true + 1.2)
        p1 = sigmoid(logit_true + 0.2 + 0.3 * rng.standard_normal(N))
    elif scenario == "harmful":        # candidate overconfident & biased
        p0 = sigmoid(logit_true + 0.3)
        p1 = sigmoid(2.0 * logit_true - 1.0)
    elif scenario == "near_null":      # tiny true difference, local disagreements cancel
        p0 = sigmoid(logit_true + 0.4 * x[:, 1])
        p1 = sigmoid(logit_true - 0.4 * x[:, 1])
    elif scenario == "sparse_disagreement":  # candidate changes only 5% of points, helpful there
        p0 = sigmoid(logit_true + 0.1)
        p1 = p0.copy()
        idx = rng.random(N) < 0.05
        p1[idx] = sigmoid(logit_true[idx])
        p0[idx] = sigmoid(-logit_true[idx])  # source badly wrong on that subgroup
    else:
        raise ValueError(scenario)
    return p0, p1, y


DESIGNS = {
    "uniform": lambda p0, p1, d, b: L.design_uniform(p0, p1, b),
    "disagreement": lambda p0, p1, d, b: L.design_disagreement(p0, p1, b, floor_frac=0.1),
    "entropy_src": lambda p0, p1, d, b: L.design_entropy(p0, b),
    "oracle_neyman": lambda p0, p1, d, b: L.design_oracle_neyman(d, b, floor_frac=0.01),
}
METHODS = ["hoeffding", "bernstein", "normal"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "outputs"))
    ap.add_argument("--pop_seeds", type=int, default=5)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--seed0", type=int, default=20261212)
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    rows = []
    with RunRecorder("L1", out, seed=args.seed0) as rec:
        for si, scenario in enumerate(["helpful", "harmful", "near_null", "sparse_disagreement"]):
            for ps in range(args.pop_seeds):
                prng = np.random.default_rng([args.seed0, ps, si])
                p0, p1, y = make_pool(scenario, prng)
                d = L.paired_diff(p0, p1, y)
                Delta = d.mean()
                for bfrac in [0.01, 0.05, 0.10]:
                    b = bfrac * N
                    var_u = L.ht_design_variance(d, L.design_uniform(p0, p1, b))
                    for dname, dfn in DESIGNS.items():
                        pi = dfn(p0, p1, d, b)
                        var_d = L.ht_design_variance(d, pi)
                        qrng = np.random.default_rng([args.seed0, ps, si, int(round(bfrac * 1000)), list(DESIGNS).index(dname)])
                        for m in METHODS:
                            res = [L.audit(p0, p1, y, pi, ALPHA, qrng, method=m) for _ in range(args.reps)]
                            lcb = np.array([r["lcb"] for r in res])
                            dep = np.array([r["deploy"] for r in res])
                            est = np.array([r["est"] for r in res])
                            rows.append({
                                "scenario": scenario, "pop_seed": ps, "budget_frac": bfrac, "design": dname,
                                "bound": m, "Delta": float(Delta), "reps": args.reps,
                                "coverage": float(np.mean(lcb <= Delta)),
                                "deploy_rate": float(dep.mean()),
                                "false_safe": float(dep.mean()) if Delta <= 0 else None,
                                "power": float(dep.mean()) if Delta > 0 else None,
                                "mc_bias": float(est.mean() - Delta),
                                "mc_bias_se": float(est.std(ddof=1) / np.sqrt(args.reps)),
                                "exact_var_ratio_uniform_over_design": float(var_u / var_d) if var_d > 0 else None,
                                "mean_lcb_gap": float(np.mean(Delta - lcb)),
                            })
        # ---- aggregate gate checks
        valid = [r for r in rows if r["bound"] in ("hoeffding", "bernstein") and r["design"] != "oracle_neyman"]
        min_cov = min(r["coverage"] for r in valid)
        fs = [r["false_safe"] for r in valid if r["false_safe"] is not None]
        max_fs = max(fs) if fs else None
        z = np.array([r["mc_bias"] / max(r["mc_bias_se"], 1e-15) for r in rows if r["bound"] == "bernstein"])
        normal_cov = min(r["coverage"] for r in rows if r["bound"] == "normal" and r["design"] != "oracle_neyman")
        summary = {
            "min_coverage_finite_sample_bounds": min_cov,
            "max_false_safe_finite_sample_bounds": max_fs,
            "min_coverage_normal_approx": normal_cov,
            "bias_z_scores_abs_max": float(np.max(np.abs(z))),
            "bias_z_scores_frac_gt_3": float(np.mean(np.abs(z) > 3)),
        }
        # Binomial MC tolerance: with 400 reps, coverage 0.95 has SE ~0.011; accept >= 0.95 - 3 SE.
        tol = 3 * np.sqrt(0.05 * 0.95 / args.reps)
        gate = (min_cov >= 1 - ALPHA - tol) and (max_fs is None or max_fs <= ALPHA + tol) and summary["bias_z_scores_frac_gt_3"] <= 0.02
        summary["mc_tolerance"] = float(tol)
        summary["gate_passed"] = bool(gate)
        rec.extra.update(summary)
        with open(os.path.join(out, "coverage_simulation.json"), "w") as f:
            json.dump({"job": "L1", "alpha": ALPHA, "N": N, "summary": summary, "rows": rows}, f, indent=1)
        print(json.dumps(summary, indent=1))
        # compact table: power & efficiency by scenario/design/budget (bernstein), averaged over pop seeds
        import pandas as pd
        df = pd.DataFrame(rows)
        tab = (df[df.bound.isin(["bernstein", "normal"])]
               .groupby(["scenario", "budget_frac", "design", "bound"])
               .agg(Delta=("Delta", "mean"), deploy=("deploy_rate", "mean"), cov=("coverage", "min"),
                    var_ratio=("exact_var_ratio_uniform_over_design", "mean"), gap=("mean_lcb_gap", "mean"))
               .reset_index())
        tab.to_csv(os.path.join(out, "coverage_summary_table.csv"), index=False)
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
