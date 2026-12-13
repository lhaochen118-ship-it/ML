# D2-bis — In-sample orthogonalised structural interaction test

**Pre-registered gate decision: PASS** (`D2bis_gate.json`, gate in `D2bis_config.json`, committed before the run in 7da06fc).
Type I, calibration and power all pass. This is a **simulation result on five small SCMs with oracle parents and |W| = 1**. It is not evidence of usefulness on real data, and not a NeurIPS-level result.

## What changed from D2
- Diagnosis from D2: the null bias E[(m − m̂0)(Πd − Π̂d)] is a product of two nuisance errors, and it is not negligible at n = 2000.
- New estimator: `dice_causal/orthogonal.py`.
  - The direction d and the null fit m̂0 still come from boosting, on separate folds.
  - On the evaluation fold, d is residualised by least squares onto a B-spline sieve of the null class, *using that fold's covariates only*.
  - The residual e is then exactly orthogonal in-sample to every sieve function. So the null bias involves only the part of m − m̂0 that the sieve cannot represent (doubly robust).
  - Variance is HC2. Numerically, Σψ equals the HC2-robust t-numerator for adding the fixed direction e to a sieve regression.
- Unit tests: `dice_causal/tests/test_orthogonal.py` (7 tests). All 17 DICE tests pass.
- Development disclosure: design choices were tuned on diagnostic seeds (9.5e6+). The evaluation seeds (20e6+, 30e6+) are disjoint from all earlier runs.
- Run: 3200 jobs, 29 min wall on 4 CPU.

## Results (primary `orth_k6_hc2`, n = 2000, α = 0.05)
| Scenario | Null pairs, 400 reps each (max rate) | Tail rates at α = .01 / .05 / .10 | KS p | Power X1-X2, β = .2 (200 reps) | D2 power, for reference |
|---|---|---|---|---|---|
| S1 linear | .060 | .009 / .052 / .100 | .35 | **.865** | .96 (anti-conservative test) |
| S2 nonlinear | .0375 | .008 / .031 / .088 | .22 | **.945** | .99 |
| S3 heteroskedastic | .0625 | .008 / .051 / .098 | .08 | .82 | .89 |
| S4 corr .8, quadratic | .0475 | .007 / .038 / .085 | .002 (conservative side) | .07 | .37 (inflated by .22 null bias) |
| S5 child of Y | .065 | .014 / .053 / .107 | .45 | .875 | .98 |

- Pooled null rejection rate: **0.0448** (gate ≤ .06). The worst pair is S5 X1-X2 at 0.065 (gate ≤ .075).
- The D2 per-pair rule (Wilson upper ≤ .08) would still fail. That rule fails an exactly valid test with probability ≈ 1; see the D2 addendum.

## Secondary analyses (pre-registered, not gated)
- **S4 has a weak identifiable signal, as predicted.** Only ~4.5% of Var(x1·x2) is orthogonal to the null class when corr = .8.
  - Power is .07 at n = 2000 and .23 at n = 8000. Size at n = 8000 is .06 (100 reps).
  - Near-collinear parents make the direct interaction *hard to identify*, not just hard to estimate. D3 needs an abstention rule for this.
- **Full-conditional baseline with the same estimator (S5).**
  - It flags the descendant pair X3-C in **100/100** reps, both under the null and under β = .2.
  - Its power on the true direct pair X1-X2 is **.06**, against .875 for the structural test. Conditioning on Y's child destroys the signal.
  - This is the population-level failure that D0 predicted, now reproduced with a calibrated estimator.
- **Ablations.**

  | Variant | Pooled null rate | Power S1 / S2 |
  |---|---|---|
  | k = 4 | .048 | .925 / .92 |
  | k = 8 | .043 | .825 / .91 |
  | uncentred variance | .027 (conservative) | .855 / .91 |
  | m0 = none | .045 | .865 / .945 |
  | oracle m0 | .046 | .865 / .95 |

## Honest limitations
1. **The boosting m̂0 does not matter here.** The m0 = none and oracle-m0 variants are nearly identical to the primary. With |W| = 1, validity comes from the sieve alone: this is effectively a series-regression test with an ML-learned direction.
   - The doubly-robust benefit of m̂0 is untested. It would only matter when the sieve is poor, for example with large |W| where the sieve is restricted to (x_i, w_l) tensors.
   - D3 must test |W| ≥ 3 before calling the method model-agnostic.
2. **Power is below a correctly specified parametric test.** OLS-product power was 1.0 in S1 and S5, where OLS is valid. The ML test pays for robustness: OLS is invalid in S2, S3 and S4.
3. **Watch item.** Under β = .2, the non-direct pairs in S2 reject at .08–.09 (200 reps, Wilson upper ≈ .13). This is not gated. Re-check it with more reps in D3.
4. **Oracle parents only.** Parent-set (graph) uncertainty, multiplicity / FDR across pairs, and real data are all untested.
5. **Results depend on the sieve dimension** (k = 4 / 6 / 8 give power .825–.925). k = 6 was fixed before the run.

## Decision
- The DICE estimator stage **passes**.
- Per the gate, D3 (graph uncertainty + FDR across pairs, |W| ≥ 3, abstention under weak identifiability) becomes **eligible**, but it needs the user's approval.
- No GPU is needed for D3. It is a CPU simulation.
