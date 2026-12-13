# D2 — Cross-fitted structural interaction test: simulation report

**Pre-registered gate decision: FAIL** (`D2_gate.json`). Type I and calibration fail; power passes.
Per the gate in `D2_config.json`, the next step is estimator review. There is **no D3 scale-up and no GPU**.

## What was tested
- Estimand (D0): H0_ij says m_Y = E[Y | Pa(Y)] is additive in (x_i, x_j) given W = Pa(Y) \ {i,j}.
- Estimator: `dice_causal/estimator.py::pair_interaction_test`. It is a PCM-type, three-way cross-fitted statistic.
  - The null class N is enforced exactly with interaction-constrained gradient boosting.
- Setup: n = 2000, β ∈ {0, 0.2}, 5 SCMs (S1–S5, see `D2_config.json`).
  - 200 null and 100 alternative reps per scenario for the structural test.
  - 100 reps per baseline.
  - 1600 jobs, 2339 s wall on 4 CPU workers.
- Exact commands are in `../../reproducibility/commands.sh`.

## Development history (reported, not hidden)
- The first two-fold version was badly anti-conservative. In the kept ablation it rejected 98/100 times under the S1 null.
  - Cause: noise memorised by m0 on the training fold also enters d = m1 − m0. The residual Y − m0 on the evaluation fold then correlates with d.
  - Unit test `test_two_fold_is_anti_conservative_record` keeps this failure on record.
- Fix: a three-way rotation that fits d, (m0, Π̂d) and ψ on disjoint folds. This removed the gross failure (z ≈ 3 → ≈ 0.2), but not all of it.

## Results (rejection rate at α = 0.05; Wilson 95% CI)
| Scenario | structural_ML, null pairs (max) | structural_ML power X1-X2 (β = .2) | KS p of null p-values |
|---|---|---|---|
| S1 linear | M-X1 0.140 [.099, .195] | 0.96 | 2.2e-7 |
| S2 nonlinear | M-X1 0.075 [.046, .120] | 0.99 | 0.033 |
| S3 heteroskedastic | M-X1 0.125 [.086, .178] | 0.89 | 7.2e-9 |
| S4 corr(X1,X2) = .8, X1² + X2² | X1-X2 **0.220** [.168, .282] | 0.37 | 1.2e-3 |
| S5 observed child of Y | 0.110 (M-X1, X1-X2) | 0.98 | 6.6e-12 |

- Pooled structural null rejection rate: 0.0865 (gate ≤ 0.065).

## Baselines: what they test, and how they fail
- **structural_OLS** (product-term OLS on the true parents). It is valid only when the model is right (S1, S5: 0.02–0.08).
  - It is invalid under nonlinearity (S2 up to 0.29), heteroskedasticity (S3 up to 0.33) and S4 (X1-X2 null rejected 100/100; other pairs 0.43–0.49).
  - Where it is valid, it is more powerful than the ML test.
- **fullcond_ML** (same test, conditioning on every other observed variable). In S5 it flags the descendant-induced pairs X3-C and X1-X3 in **100/100** reps under both β values.
  - Its power on the true direct pair falls to 0.40, against 0.98 for the structural test.
  - This confirms the D0 discriminating check: the structural vs full-conditional distinction matters once Y has observed descendants.
- **reduced_ML** (mediator dropped from the conditioning set). It flags the transitive pair X1-Z in **100/100** reps in every scenario.
  - This is expected: that hypothesis is a different one.

## Failure diagnosis (diagnostic seeds 9,000,000+, disjoint from D2; 60 reps per cell)
- Script and outputs: `diagnostics/diagnose_typeI.py`, `diagnose_typeI_{raw,summary}.csv`.

| Null case | current learner | linear-first learner | oracle m0 (true regression) |
|---|---|---|---|
| S4 X1-X2 \| M | rej .250, mean z .88 | .217, .55 | **.050**, .18 |
| S1 M-X1 \| X2 | .083, .26 | .033, −.22 | .017, −.11 |
| S5 X1-X2 \| M | .083, .26 | .017, −.07 | .033, .07 |

- **Conclusion:** the excess size comes from the error of the null-model nuisance m0.
  - Replacing m0 by the truth restores nominal size, even in the worst case (S4).
  - The second-order "product of nuisance errors" term, E[(m − m̂0)(Πd − Π̂d)], is not negligible at n = 2000 with boosted trees. This is worst when correlated parents make the additive fit hard (S4: x1² + x2² with corr .8).
- **linear-first** (OLS, then constrained boosting on its residual) only removes the bias where m is close to linear (S1, S5). It is not a general fix.
  - It has been added to the estimator as an option, `linear_first`, with a unit test that it stays in N. The D2 numbers above use the default learner and are unchanged.
- The diagnosis is a small discriminating check, not a rerun of the gate. The gate stays FAIL.

## What this means
- The estimand and its discriminating property survive. Full-conditional and reduced-form tests reject structural nulls at 100% in the predicted settings.
- The current *estimator* does not control size at n = 2000. **Do not** build FDR or discovery (D3) on top of it.
- Candidates for estimator review (not run; they need the user's gate decision):
  1. A truly orthogonal construction, for example GCM-type double residualisation of both Y and the direction on N, so that the bias term involves the m0 error only through a product with an independently estimated factor.
  2. Better m0 (stacked or additive-model learners such as backfitting / GAM on the pair), checked against the oracle-m0 diagnostic.
  3. A size-correcting resampling null (conditional randomisation is not available here because the null is not a CI statement).
- A theory gate should come before any rerun: a rate condition under which the bias is o(n^{-1/2}).

## Addendum (written during D2-bis): the per-pair gate rule was mis-specified
- The D2 rule "every null pair has Wilson upper ≤ 0.08 with 200 reps" allows at most 8/200 rejections.
  - An exactly valid level-0.05 test passes one pair with probability 0.33, and all 15 pairs with probability 5e-8.
  - The rule could therefore not be passed even by a perfect test.
- **The D2 FAIL does not depend on this.** S4 X1-X2 0.22 [0.17, 0.28] and the pooled rate 0.0865 are each far outside what a valid test produces, and the calibration failures are separate.
- D2-bis uses a corrected gate written before its run (`../D2bis/D2bis_config.json`). It also reports the old rule.
- **S4 power is mostly not real power.** When corr(X1, X2) = 0.8, only ~4.5% of Var(x1·x2) is orthogonal to the null class (D2-bis check), so the identifiable interaction signal is weak. The 0.37 "power" in S4 was largely inflated by the test's own null bias (0.22).
