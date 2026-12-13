# D1 — SCM direct-versus-transitive sanity pilot (Wave 0)

**Status:** COMPLETED · **Gate:** PASS (in this controlled, correctly specified toy only)

## Question
In a known-mediator SCM, does a reduced-form interaction test mistake a mediated (transitive)
interaction for a direct one, and does a structural test (conditioning on the mediator) separate them?

## Design (unchanged from the V2.0 package)
`X1, X2, Z ~ N(0,1)` independent; `M = X1·Z + N(0, 0.7²)`; `Y = M + β·X1·X2·1[mixed] + N(0,1)`, β = 0.8.
Reduced form: OLS of Y on {X1, X2, Z, X1X2, X1Z}. Structural: same plus M. Test level 0.05.

## Commands
```bash
python3 DICE_SCM_Sanity_Pilot.py --replicates 500 --n 1200 --seed 20261213 --out rerun/rerun_n1200_r500.csv
python3 DICE_SCM_Sanity_Pilot.py --replicates 150 --n 300  --seed 20261213 --out rerun/rerun_n300_r150.csv
python3 DICE_SCM_Sanity_Pilot.py --replicates 150 --n 600  --seed 20261213 --out rerun/rerun_n600_r150.csv
python3 DICE_SCM_Sanity_Pilot.py --replicates 150 --n 1200 --seed 20261213 --out rerun/rerun_n1200_r150.csv
```
Environment: see `../../reproducibility/`. Wall-clock < 1 min total on 4 vCPU, CPU only.

## Rerun results, n = 1200, 500 replicates (`rerun/rerun_summary_n1200.csv`)
| Regime | Test | Reject/500 | Rate | Wilson 95% | KS vs U(0,1) p |
|---|---|---|---|---|---|
| mediated | reduced-form transitive X1–Z | 500 | 1.000 | [0.992, 1.000] | <1e-16 |
| mediated | structural transitive X1–Z (null) | 26 | 0.052 | [0.036, 0.075] | 0.39 |
| mediated | structural direct X1–X2 (null) | 16 | 0.032 | [0.020, 0.051] | 0.06 |
| mixed | reduced-form transitive X1–Z | 500 | 1.000 | [0.992, 1.000] | <1e-16 |
| mixed | structural transitive X1–Z (null) | 24 | 0.048 | [0.032, 0.070] | 0.64 |
| mixed | structural direct X1–X2 (alt) | 500 | 1.000 | [0.992, 1.000] | — |

Sample-size rerun (`rerun/rerun_sample_size_summary.csv`, 150 reps/cell): reduced-form transitive
rejection 100% at every n; structural transitive rejection 4.0–6.0%; mixed-regime direct power 100%;
mean structural β̂(X1X2) ≈ 0.80 (true 0.8) and β̂(X1Z) ≈ 0.

## Reproducibility finding (negative, recorded honestly)
The packaged CSVs (`../../00_package_V2.0/DICE_SCM_Sanity_Pilot_*.csv`) **cannot be reproduced
bit-for-bit** from the packaged script: they use different regime labels
(`mediated_only` vs `mediated`), contain an extra column `p_reduced_x1_x2` the script does not emit, and
the seed-0 p-values differ. They were therefore produced by a different (unshipped) script version or
seeding scheme. Packaged counts 24/23/29 vs rerun 26/16/24 for the three null tests — all within
Monte-Carlo error of 5%, so the **qualitative** conclusion reproduces. Only the rerun outputs here are
treated as reproducible evidence; the packaged CSVs are kept unchanged for the record.

## Gate decision
PASS: in this toy the structural test separates direct from transitive interaction with nominal size
and full power. This is expected by construction — the structural regression is correctly specified and
includes the true mediator, so the X1–Z coefficient is exactly zero under the truth.

## What this does NOT show
Known mediator; linear-Gaussian, correctly specified model; one motif; no graph learning; no hidden
confounding; no nonlinear nuisance; no multiplicity/FDR; no comparison with Diamond; no real data.
It is a sanity check that the estimand is not vacuous, not evidence that DICE works.
