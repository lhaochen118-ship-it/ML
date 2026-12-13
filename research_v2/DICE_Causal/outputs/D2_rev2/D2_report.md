# D2 — DSI calibration (v1 → rev2) report

Status: **INCONCLUSIVE** under the preregistered rev2 gate (`PREREGISTRATION.md`).
Consequence (preregistered): D3 runs; every D3 result is labelled **"estimator mildly anti-conservative"**.

## 1. v1 result (outputs/D2, 100 reps × 5 regimes, n = 2000) — FAILED calibration
Oracle-parents DSI (`dsi_flex`) type-I on non-direct pairs at α = 0.05:
direct_linear 0.101, direct_nonlinear 0.089, null_hetero 0.068, null_linear 0.107, null_nonlinear 0.125
(worst single pair 0.23). Power 1.0 in both direct regimes.

## 2. Diagnosis (dev seeds 777000+, disjoint from all D2 seeds; `scripts/d2_dev_calib.py`, `outputs/D2_dev/`)
z under H0 had small bias (mean 0–0.2) but sd 1.1–1.3: out-of-fold residuals shared fitted nuisances, so the
variance estimate was too small. Variants v0–v6 compared; v6 chosen = **rev2**:
three-way split (A fits m̂ and the direction h, B fits the additive nuisances, C evaluates; rotated, p = min(1, 3·min p_r))
and learner `lgbm_lin` (OLS main effects + LightGBM on the residual; 500 trees, lr 0.03, 7 leaves, min_child 10).
Dev: type-I 0.056–0.062, power 1.0, z sd 1.02–1.06. The gate was written before any rev2 D2 seed was run.

## 3. rev2 result (this folder, 100 reps × 5 regimes, n = 2000, commit 64157530, preset rev2, BASE_SEED 20261213)
Type-I on non-direct pairs, oracle parents:

| regime | dsi_flex (rev2) | Wilson 95% | dsi_product | OLS pairwise HC3 |
|---|---|---|---|---|
| direct_linear | 0.062 | 0.048–0.080 | 0.079 | 0.049 |
| direct_nonlinear | 0.068 | 0.053–0.086 | 0.203 | 0.469 |
| null_hetero | 0.055 | 0.043–0.071 | 0.053 | 0.047 |
| null_linear | 0.060 | 0.047–0.077 | 0.065 | 0.037 |
| null_nonlinear | 0.062 | 0.049–0.079 | 0.164 | 0.434 |

Power (direct pairs, oracle): 1.0 / 1.0. Worst single null pair: 0.07–0.10 (v1: up to 0.23).

Gate: c1 (every regime Wilson lo ≤ 0.05 and point ≤ 0.07) **false**: direct_nonlinear lo = 0.053;
c2 (worst pair ≤ 0.12) true; c3 (power ≥ 0.8) true; max excess over 0.05 = 0.018 ≤ 0.03 → **INCONCLUSIVE**.

## 4. Conditioning-set traps (unchanged by design; `D2_trap_pairs.csv`)
- `full_with_descendant`: X3–X4 rejected at 1.00 by every method (collider/descendant conditioning creates a real interaction in the conditional law). Not a calibration failure: the test is correct for its conditional null, which is not the causal null.
- `mediator_omitted`: X1–Z rejected at 1.00 by every method.
- Correct conditioning set is a hard prerequisite: DSI does not repair a wrong W.

## 5. Honest reading
- rev2 cuts the v1 excess by ~3–6×. It remains ~1–2 points above nominal, consistently across regimes, so a small residual anti-conservatism is likely real, not noise.
- Against comparators under nonlinear additive nulls, DSI is far better calibrated (0.06 vs OLS 0.43–0.47, product 0.16–0.20). Under linear nulls OLS is nominal and DSI is slightly liberal.
- No claim of exact finite-sample validity. Runtime 70–112 min per regime (4 CPU cores).
