# D2 rev2: preregistration (written before the rev2 run on the original D2 seeds)

## Why there is a rev2
D2 v1 (preset `v1`: 2 halves, out-of-fold residuals with k = 2, LightGBM with 200 trees) had a mean oracle DSI-flex type-I rate of 6.8–12.5% under the structural null. Its worst single pair was 0.23 (X1-M).
On the DEV seeds (777000+, disjoint from the D2 seeds 20261213+), `scripts/d2_dev_calib.py` showed that:
- the bias is small: z has mean 0.0–0.2;
- z is **over-dispersed**: sd 1.1–1.3. The out-of-fold residuals share fitted nuisances across folds, so the iid plug-in variance is too small.

## Fix chosen on the DEV seeds (variant v6, now preset `rev2`)
- **Three-way split:** the sample is split into thirds A/B/C, rotated 3 times.
  - A fits m̂ and the direction h.
  - B fits the nuisances that are additive in (i,j).
  - C evaluates the statistic.
  - Combined p = min(1, 3·min p_r) (Bonferroni over rotations).
  - Conditional on A and B, the products on C are iid, so the plug-in variance is valid.
- **Nuisance learner:** OLS main effects plus LightGBM on the residual, with 500 trees, lr 0.03, 7 leaves and min_child 10.
- **DEV results** (40 reps, 4 regimes):
  - type-I 5.6–6.2%;
  - power 1.0 / 1.0;
  - sd of z between 1.02 and 1.06.
- Variants v1–v5 are kept in `outputs/D2_dev/` for transparency. Choosing among 7 variants on the DEV seeds is itself a selection step. That is why the gate below is evaluated on the original, untouched D2 seeds.

## Gate (fixed now, before the run)
The run uses the original seeds, n = 2000, 100 reps × 5 regimes, oracle_parents, DSI-flex. The gate PASSES only if all three conditions hold:
1. In every regime, the type-I rate over non-direct pairs has Wilson 95% lower bound ≤ 0.05 and point estimate ≤ 0.07.
2. The worst single non-direct pair, in any regime, has a rejection rate ≤ 0.12 (100 reps).
3. Power is ≥ 0.8 for the direct pair in direct_linear and in direct_nonlinear.

If (1) fails but the excess is ≤ 0.03, D2 is INCONCLUSIVE: D3 may run, but every D3 result must be labelled "estimator mildly anti-conservative". If the excess is larger, D2 FAILS and D3 is BLOCKED.
