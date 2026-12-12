"""LQSA core: paired-risk Horvitz-Thompson estimator, query designs, finite-sample lower bounds.

Setting (finite population / design-based): a target pool of N points with FIXED (unknown) labels y_i.
Randomness comes only from the query design Q_i ~ Bernoulli(pi_i), independent (Poisson sampling).
Target: Delta = (1/N) sum_i d_i,  d_i = loss(p0_i, y_i) - loss(p1_i, y_i)  (>0 means adaptation helps).
"""
import numpy as np


def brier(p, y):
    return (p - y) ** 2


def paired_diff(p0, p1, y):
    return brier(p0, y) - brier(p1, y)


def diff_range_bound(p0, p1):
    """Known-before-query bound B_i >= |d_i(y)| for all y in {0,1} (Brier).
    d(y) = (p0-p1)(p0+p1-2y)  =>  |d| <= |p0-p1| * max(p0+p1, 2-p0-p1)."""
    return np.abs(p0 - p1) * np.maximum(p0 + p1, 2 - p0 - p1)


# ----------------------------------------------------------------------------- designs
def _calibrate(score, budget, floor):
    """pi_i = clip(max(floor, c*score_i), <=1) with sum pi = budget (bisection on c)."""
    N = len(score)
    floor = min(floor, budget / N)
    if np.all(score <= 0):
        return np.full(N, budget / N)
    lo, hi = 0.0, 1e12
    for _ in range(200):
        c = 0.5 * (lo + hi)
        s = np.clip(np.maximum(floor, c * score), 0, 1).sum()
        lo, hi = (c, hi) if s < budget else (lo, c)
    return np.clip(np.maximum(floor, hi * score), 0, 1)


def design_uniform(p0, p1, budget, floor=None):
    return np.full(len(p0), budget / len(p0))


def design_disagreement(p0, p1, budget, floor_frac=0.1):
    """pi proportional to the known range bound B_i, with floor = floor_frac * budget/N."""
    return _calibrate(diff_range_bound(p0, p1), budget, floor_frac * budget / len(p0))


def design_entropy(p, budget, floor_frac=0.1):
    pc = np.clip(p, 1e-12, 1 - 1e-12)
    h = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
    return _calibrate(h, budget, floor_frac * budget / len(p))


def design_margin(p, budget, floor_frac=0.1):
    return _calibrate(1 - np.abs(2 * p - 1), budget, floor_frac * budget / len(p))


def design_oracle_neyman(d, budget, floor_frac=0.0):
    """Oracle (uses true d_i): pi proportional to |d_i| minimises HT variance. Reference only."""
    return _calibrate(np.abs(d) + 1e-12, budget, floor_frac * budget / len(d))


# ----------------------------------------------------------------------------- estimator
def ht_estimate(d, pi, Q):
    """Horvitz-Thompson estimate of mean(d). d may contain NaN where Q==0 (never read)."""
    N = len(pi)
    w = np.zeros(N)
    w[Q] = d[Q] / pi[Q]
    return w.sum() / N


def ht_design_variance(d, pi):
    """Exact Var of HT mean under Poisson sampling: (1/N^2) sum d_i^2 (1-pi_i)/pi_i."""
    return float(np.sum(d ** 2 * (1 - pi) / pi)) / len(d) ** 2


def lcb_hoeffding(est, B, pi, alpha):
    """W_i = Q_i d_i/pi_i lies in an interval of length B_i/pi_i (B_i known pre-query)."""
    N = len(pi)
    r = B / pi
    return est - np.sqrt(np.sum(r ** 2) * np.log(1 / alpha) / 2) / N


def lcb_bernstein(est, B, pi, alpha):
    """Bernstein with known variance envelope V = sum B_i^2 (1-pi_i)/pi_i and
    centred summands bounded by c = max_i B_i max(1-pi_i,pi_i)/pi_i (one-sided).
    Solving exp(-t^2/(2(V+ct/3))) = alpha gives t <= sqrt(2VL) + 2cL/3."""
    N = len(pi)
    V = np.sum(B ** 2 * (1 - pi) / pi)
    c = np.max(B * np.maximum(1 - pi, pi) / pi)  # |W_i - d_i| <= |d_i| max(1/pi_i - 1, 1)
    L = np.log(1 / alpha)
    return est - (np.sqrt(2 * V * L) + 2 * c * L / 3) / N


def lcb_normal(est, d_obs_over_pi_sq, pi_obs, N, alpha):
    """CLT plug-in (NOT finite-sample valid): Var_hat = (1/N^2) sum_Q d_i^2 (1-pi_i)/pi_i^2."""
    from scipy.stats import norm
    v = np.sum(d_obs_over_pi_sq * (1 - pi_obs)) / N ** 2
    return est - norm.ppf(1 - alpha) * np.sqrt(v)


def audit(p0, p1, y, pi, alpha, rng, method="bernstein"):
    """One audit: query, estimate, lower bound, deploy decision (deploy iff LCB>0).
    Labels of unqueried points are never read."""
    Q = rng.random(len(pi)) < pi
    d = np.full(len(pi), np.nan)
    d[Q] = paired_diff(p0[Q], p1[Q], y[Q])
    est = ht_estimate(d, pi, Q)
    B = diff_range_bound(p0, p1)
    if method == "hoeffding":
        lcb = lcb_hoeffding(est, B, pi, alpha)
    elif method == "bernstein":
        lcb = lcb_bernstein(est, B, pi, alpha)
    elif method == "normal":
        lcb = lcb_normal(est, (d[Q] / pi[Q]) ** 2, pi[Q], len(pi), alpha)
    else:
        raise ValueError(method)
    return {"est": est, "lcb": lcb, "deploy": bool(lcb > 0), "n_labels": int(Q.sum())}
