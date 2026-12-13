"""M1 — exact low-dimensional MNAR sensitivity-set toy (Wave 1, CPU only).

Full data V = (X1, X2, Y) in {0,1}^3. X1 is always observed. Missingness patterns:
    full (X2, Y observed) | noX2 (X2 missing) | noY (Y missing) | none (X2 and Y missing)
Sensitivity model (pattern level, selection odds relative to complete cases):
    rho_r(v) = pi(r | v) / pi(full | v),   P(r, v) = P(full, v) * rho_r(v)   (P(full, v) is observed)
    Gamma constraint: rho_r(v) <= Gamma * rho_r(v') whenever v and v' agree on the components observed in r.
    Observed-data constraint: sum_{v : v_obs(r) = o} P(full, v) rho_r(v) = P_obs(r, o).
Every target here is linear in {P(r, v)}, so bounds are LPs over rho (24 variables).

Kill criteria (pre-registered in ../M0/M0_gap_statement.md):
  (a) joint-LP bounds on deployment risk equal per-pattern closed-form MSM bounds (gap < 1e-6)  -> NO_GO
  (b) minimax-regret decision equals the per-pattern worst-case (maximin) decision in every instance -> NO_GO
Run:  python3 M1_lp_solver.py --instances 50 --out results
"""
import argparse, itertools, json, time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
V = list(itertools.product([0, 1], repeat=3))                      # (x1, x2, y)
OBS = {"full": (0, 1, 2), "noX2": (0, 2), "noY": (0, 1), "none": (0,)}
MIS_PATTERNS = ["noX2", "noY", "none"]
GAMMAS = [1.0, 2.0, 4.0, 8.0, 16.0]
PI_DEP = {0: 0.7, 1: 0.1}            # shifted deployment policy: P(X2 not measured | x1), MAR by design
COST = 0.3                            # decision loss: treat costs COST, untreated Y=1 costs 1


def groups(r):
    g = {}
    for k, v in enumerate(V):
        g.setdefault(tuple(v[i] for i in OBS[r]), []).append(k)
    return g


GROUPS = {r: groups(r) for r in MIS_PATTERNS}
VAR = {(r, k): i for i, (r, k) in enumerate((r, k) for r in MIS_PATTERNS for k in range(len(V)))}


# ----------------------------------------------------------------------------------------------- instances
def random_instance(rng, mnar_strength=1.0):
    P = rng.dirichlet(np.full(len(V), 3.0))
    pi = np.zeros((len(V), 4))
    beta = rng.normal(size=(2, 4)) * mnar_strength                     # MNAR slopes on (x2, y) per pattern
    for k, (x1, x2, y) in enumerate(V):
        logit = np.array([0.0, -1.0 + 0.3 * x1, -1.0 - 0.2 * x1, -1.8])  # baseline pattern logits (MAR part)
        logit[1:] += beta[0, 1:] * x2 + beta[1, 1:] * y                # MNAR: depends on missing values
        e = np.exp(logit); pi[k] = e / e.sum()                          # order: full, noX2, noY, none
    return make_observed(P, pi)


def make_observed(P, pi):
    pat = ["full", "noX2", "noY", "none"]
    Pfull = P * pi[:, 0]
    Pobs = {r: {o: float(sum(P[k] * pi[k, pat.index(r)] for k in ks)) for o, ks in GROUPS[r].items()} for r in MIS_PATTERNS}
    rho_true = {r: pi[:, pat.index(r)] / pi[:, 0] for r in MIS_PATTERNS}
    gstar = max(max(rho_true[r][ks].max() / rho_true[r][ks].min() for ks in GROUPS[r].values()) for r in MIS_PATTERNS)
    return dict(P=P, pi=pi, Pfull=Pfull, Pobs=Pobs, rho_true=rho_true, gamma_star=float(gstar))


# ----------------------------------------------------------------------------------------------- LP
def constraints(inst, gamma):
    nv = len(VAR); A_eq, b_eq, A_ub = [], [], []
    for r in MIS_PATTERNS:
        for o, ks in GROUPS[r].items():
            row = np.zeros(nv)
            for k in ks:
                row[VAR[(r, k)]] = inst["Pfull"][k]
            A_eq.append(row); b_eq.append(inst["Pobs"][r][o])
            for k, k2 in itertools.permutations(ks, 2):
                row = np.zeros(nv); row[VAR[(r, k)]] = 1.0; row[VAR[(r, k2)]] = -gamma; A_ub.append(row)
    return np.array(A_eq), np.array(b_eq), np.array(A_ub), np.zeros(len(A_ub))


def objective(inst, coef):
    """coef[r][k] = weight on P(r, v_k). Returns (constant, linear vector over rho)."""
    const = float(sum(coef["full"][k] * inst["Pfull"][k] for k in range(len(V))))
    c = np.zeros(len(VAR))
    for (r, k), i in VAR.items():
        c[i] = coef[r][k] * inst["Pfull"][k]
    return const, c


def lp_bounds(inst, gamma, coef):
    A_eq, b_eq, A_ub, b_ub = constraints(inst, gamma); const, c = objective(inst, coef)
    lo = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    hi = linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    assert lo.success and hi.success, (lo.message, hi.message)
    return const + lo.fun, const - hi.fun, lo.x, hi.x


def msm_group_max(a, c, T, gamma):
    """Closed-form max of sum a_v c_v rho_v  s.t.  sum a_v rho_v = T,  max rho <= gamma * min rho  (threshold rule)."""
    order = np.argsort(-c); a, c = a[order], c[order]; best = -np.inf
    for k in range(len(a) + 1):
        num = gamma * (a[:k] @ c[:k]) + a[k:] @ c[k:]; den = gamma * a[:k].sum() + a[k:].sum()
        best = max(best, num / den)
    return T * best


def closed_form_bounds(inst, gamma, coef):
    """Sum of per-pattern, per-observed-cell closed-form MSM bounds (no joint LP)."""
    const, _ = objective(inst, coef); lo = hi = const
    for r in MIS_PATTERNS:
        for o, ks in GROUPS[r].items():
            a = inst["Pfull"][ks]; c = np.array([coef[r][k] for k in ks]); T = inst["Pobs"][r][o]
            hi += msm_group_max(a, c, T, gamma); lo -= msm_group_max(a, -c, T, gamma)
    return lo, hi


def full_law_from_rho(inst, x):
    P = inst["Pfull"].copy()
    for (r, k), i in VAR.items():
        P[k] += inst["Pfull"][k] * x[i]
    return P


# ----------------------------------------------------------------------------------------------- targets
def coef_uniform(fn):
    vals = [fn(*v) for v in V]
    return {r: vals for r in ["full"] + MIS_PATTERNS}


def coef_EY():
    return coef_uniform(lambda x1, x2, y: float(y))


def plugin_predictor(inst):
    """Gamma = 1 point-identified predictor: P(Y=1 | x1, x2) and P(Y=1 | x1) under the shifted deployment."""
    _, _, _, x = lp_bounds(inst, 1.0, coef_EY()); P = full_law_from_rho(inst, x)
    f_obs = {}; f_mis = {}
    for x1 in (0, 1):
        for x2 in (0, 1):
            k1, k0 = V.index((x1, x2, 1)), V.index((x1, x2, 0)); f_obs[(x1, x2)] = P[k1] / (P[k1] + P[k0])
        num = sum(P[V.index((x1, x2, 1))] for x2 in (0, 1)); den = sum(P[V.index((x1, x2, y))] for x2 in (0, 1) for y in (0, 1))
        f_mis[x1] = num / den
    return f_obs, f_mis


def coef_risk(f_obs, f_mis, policy, loss):
    """Deployment risk of rule (f_obs, f_mis). policy='shifted': known MAR deployment policy PI_DEP;
    policy='fixed': X2 missing exactly as in training (patterns noX2/none), observed otherwise."""
    coef = {}
    for r in ["full"] + MIS_PATTERNS:
        row = []
        for (x1, x2, y) in V:
            lo, lm = loss(f_obs[(x1, x2)], y), loss(f_mis[x1], y)
            if policy == "shifted":
                row.append((1 - PI_DEP[x1]) * lo + PI_DEP[x1] * lm)
            else:
                row.append(lm if r in ("noX2", "none") else lo)
        coef[r] = row
    return coef


def brier(p, y):
    return (p - y) ** 2


def dec_loss(a, y):
    return COST * a + (1 - a) * y


# ----------------------------------------------------------------------------------------------- decisions
CELLS_OBS = [(x1, x2) for x1 in (0, 1) for x2 in (0, 1)]
RULES = [(dict(zip(CELLS_OBS, bits[:4])), dict(zip((0, 1), bits[4:]))) for bits in itertools.product([0, 1], repeat=6)]


def decision_analysis(inst, gamma, policy):
    """Maximin and minimax-regret over all 64 deterministic rules, exact via the closed form (validated against LP)."""
    coefs = [coef_risk(fo, fm, policy, dec_loss) for fo, fm in RULES]
    worst = np.array([closed_form_bounds(inst, gamma, c)[1] for c in coefs])
    regret = np.zeros(len(RULES))
    for i, ci in enumerate(coefs):
        best = -np.inf
        for j, cj in enumerate(coefs):
            if i == j:
                continue
            diff = {r: [ci[r][k] - cj[r][k] for k in range(len(V))] for r in ci}
            best = max(best, closed_form_bounds(inst, gamma, diff)[1])
        regret[i] = max(best, 0.0)
    point = np.array([closed_form_bounds(inst, 1.0, c)[1] for c in coefs])
    return dict(plugin=int(point.argmin()), maximin=int(worst.argmin()), minimax_regret=int(regret.argmin()),
                maximin_worst=float(worst.min()), mmr_regret=float(regret.min()))


# ----------------------------------------------------------------------------------------------- runs
def sharpness_tests(rng, n_inst):
    out = {}
    # T1: single-outcome case reproduces the packaged V2.0 illustration (response .6, positive rate .7)
    pkg = pd.read_csv(HERE.parents[1] / "00_package_V2.0" / "MIRAGE_Sensitivity_Illustration.csv")
    errs = []
    for _, row in pkg.iterrows():
        g = row.Gamma; a = np.array([.6 * .3, .6 * .7]); c = np.array([0.0, 1.0])
        hi = .6 * .7 + msm_group_max(a, c, .4, g); lo = .6 * .7 - msm_group_max(a, -c, .4, g)
        errs.append(max(abs(lo - row.population_mean_lower), abs(hi - row.population_mean_upper)))
    out["T1_reproduces_package_illustration_max_abs_err"] = float(max(errs))
    worst_gap = 0.0; worst_gap_inf = 0.0; attained_err = 0.0; cover_fail = 0; cover_n = 0; mono_fail = 0; width1 = 0.0; manski_err = 0.0
    for _ in range(n_inst):
        inst = random_instance(rng)
        fo, fm = plugin_predictor(inst)
        targets = {"EY": coef_EY(), "risk_shifted": coef_risk(fo, fm, "shifted", brier), "risk_fixed": coef_risk(fo, fm, "fixed", brier)}
        prev = {t: 0.0 for t in targets}
        for g in GAMMAS + [1e6]:
            for t, coef in targets.items():
                lo, hi, xlo, xhi = lp_bounds(inst, g, coef); clo, chi = closed_form_bounds(inst, g, coef)
                if g in GAMMAS:
                    worst_gap = max(worst_gap, abs(lo - clo), abs(hi - chi))
                else:   # Gamma = 1e6 sanity limit only: the 1e6 coefficient makes the LP badly scaled
                    worst_gap_inf = max(worst_gap_inf, abs(lo - clo), abs(hi - chi))
                A_eq, b_eq, A_ub, b_ub = constraints(inst, g)
                for x in (xlo, xhi):        # attainment: optimiser is a valid full-data law reproducing the observed law
                    attained_err = max(attained_err, np.abs(A_eq @ x - b_eq).max(), max(0.0, (A_ub @ x - b_ub).max()), max(0.0, -x.min()))
                if g == 1.0:
                    width1 = max(width1, hi - lo)
                if hi - lo < prev[t] - 1e-9:
                    mono_fail += 1
                prev[t] = hi - lo
                truth = sum(coef["full"][k] * inst["Pfull"][k] for k in range(len(V))) + sum(
                    coef[r][k] * inst["Pfull"][k] * inst["rho_true"][r][k] for r in MIS_PATTERNS for k in range(len(V)))
                if inst["gamma_star"] <= g:
                    cover_n += 1; cover_fail += int(not (lo - 1e-9 <= truth <= hi + 1e-9))
                if g == 1e6 and t == "EY":
                    obs_y1 = sum(inst["Pfull"][k] for k, v in enumerate(V) if v[2] == 1) + sum(
                        inst["Pobs"]["noX2"][o] for o in inst["Pobs"]["noX2"] if o[1] == 1)
                    ymiss = sum(inst["Pobs"]["noY"].values()) + sum(inst["Pobs"]["none"].values())
                    manski_err = max(manski_err, abs(lo - obs_y1), abs(hi - (obs_y1 + ymiss)))
    out.update({"T2_gamma1_max_width (point identification)": width1,
                "T3_gamma_inf_vs_manski_EY_max_abs_err": manski_err,
                "T4_attainment_max_constraint_violation": attained_err,
                "T5_coverage_failures_when_gamma>=gamma_star": f"{cover_fail}/{cover_n}",
                "T6_KILL_a_max_gap_joint_LP_vs_per_pattern_closed_form (preregistered Gamma grid 1..16)": worst_gap,
                "T6b_same_gap_at_Gamma_1e6_sanity_limit (LP scaling, not part of kill test)": worst_gap_inf,
                "T7_width_monotonicity_failures": mono_fail, "instances": n_inst})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--instances", type=int, default=50); ap.add_argument("--decision_instances", type=int, default=30)
    ap.add_argument("--seed", type=int, default=20261213); ap.add_argument("--out", default="results"); a = ap.parse_args()
    out = HERE / a.out; out.mkdir(exist_ok=True); t0 = time.time(); rng = np.random.default_rng(a.seed)
    tests = sharpness_tests(rng, a.instances)
    # Width / coverage table across Gamma for both policies
    rows = []; rng2 = np.random.default_rng(a.seed + 1)
    for i in range(a.instances):
        inst = random_instance(rng2); fo, fm = plugin_predictor(inst)
        for g in GAMMAS:
            for t, coef in {"EY": coef_EY(), "brier_risk_fixed_policy": coef_risk(fo, fm, "fixed", brier),
                            "brier_risk_shifted_policy": coef_risk(fo, fm, "shifted", brier)}.items():
                lo, hi, _, _ = lp_bounds(inst, g, coef)
                rows.append(dict(instance=i, gamma=g, target=t, lower=lo, upper=hi, width=hi - lo, gamma_star=inst["gamma_star"]))
    widths = pd.DataFrame(rows); widths.to_csv(out / "M1_bounds_by_gamma.csv", index=False)
    wsum = widths.groupby(["target", "gamma"]).width.describe()[["mean", "50%", "max"]].reset_index(); wsum.to_csv(out / "M1_width_summary.csv", index=False)
    # Decisions (kill criterion b)
    drows = []; rng3 = np.random.default_rng(a.seed + 2)
    for i in range(a.decision_instances):
        inst = random_instance(rng3)
        for g in GAMMAS[1:]:
            for pol in ["shifted", "fixed"]:
                d = decision_analysis(inst, g, pol); drows.append(dict(instance=i, gamma=g, policy=pol, **d))
    dec = pd.DataFrame(drows); dec.to_csv(out / "M1_decisions.csv", index=False)
    tests["KILL_b_instances_minimax_regret_differs_from_maximin"] = f"{int((dec.minimax_regret != dec.maximin).sum())}/{len(dec)}"
    tests["minimax_regret_differs_from_plugin"] = f"{int((dec.minimax_regret != dec.plugin).sum())}/{len(dec)}"
    tests["maximin_differs_from_plugin"] = f"{int((dec.maximin != dec.plugin).sum())}/{len(dec)}"
    tests["runtime_sec"] = time.time() - t0
    (out / "M1_sharpness_tests.json").write_text(json.dumps(tests, indent=2, default=float))
    print(json.dumps(tests, indent=2, default=float)); print(wsum.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
