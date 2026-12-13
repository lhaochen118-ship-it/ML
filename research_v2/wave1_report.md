# Wave 1 report — ML NeurIPS Research V2.0

- Date: 2026-12-13. Compute: one cloud container (4 vCPU, 15 GB RAM, no GPU), about 3 CPU-hours in total. Kaggle jobs: 0. GPU hours: 0.
- Commands: `reproducibility/commands.sh` (Wave 1 section). Environment and package versions are unchanged from Wave 0 (`reproducibility/`).
- Every gate was written to the job's config **before** its run.
- Runnable jobs per Wave 0 decisions: D2, M1, G1. L1, P1 and the rest stayed SKIPPED_BY_GATE.

## Questions and outcomes
| Job | Question | Gate decision | Key evidence |
|---|---|---|---|
| D2 | Does a model-agnostic cross-fitted test of the structural interaction null control size and have power across 5 SCMs? | **FAIL** (type I, calibration); power passes | Pooled structural null rejection 0.0865 (gate ≤ .065). Worst: S4 X1-X2 0.22 [.17, .28]. KS p < .01 in 4 of 5 scenarios. Power at β = .2: .96 / .99 / .89 / .37 / .98. |
| M1 | Is the joint multivariate pattern-level Γ-MNAR LP more than per-pattern MSM bounds, and do decisions differ? | **NO_GO** (kill a) → M2 skipped | The joint LP equals the per-(pattern, cell) closed-form MSM bounds (max gap 2.2e-16 on the Γ grid). A separability lemma explains why. |
| G1 | Does graph-width witness selection give GCMR a real advantage beyond simple baselines? | **NO_GO** | Selection picks witnesses that contain the shifted feature in 79/100 partial-shift runs (32 harmed). Under coupling shift it is worse than NB by .032 [.026, .039]. |

## Positive results
- **D2 estimand evidence holds up.** The two failure modes predicted in D0 appear in the data:
  - The full-conditional test flags descendant-induced pairs (X3-C, X1-X3) in 100/100 S5 reps. Its power on the true direct pair drops from .98 to .40.
  - The reduced-form test flags the transitive pair X1-Z in 100/100 reps in every scenario.
- **D2 shows clear model-agnostic value over parametric tests.** Product-term OLS on the true parents is invalid under nonlinearity, heteroskedasticity and correlated parents. In S4 it rejects the X1-X2 null 100/100.
- **D2 failure diagnosis is clean.** On fresh diagnostic seeds, replacing the null-model nuisance m0 by the truth restores size (S4: .25 → .05). The excess size is a nuisance-rate problem, not an estimand problem.
- **M1 sharpness tests all pass** (T1–T7). Exploratory finding: a *factorised* MNAR model (shared selection slopes across patterns) is provably tighter in 120/120 instances (McCormick/relaxed median 0.955). This is a new question that needs its own prior-art audit; it is not a continuation of M1.
- **G1:** GCMR's certified no-harm property held with valid witnesses (0 harmed runs).

## Negative results
- **D2 first two-fold estimator: 98/100 false rejections under the null.** It is fixed by three-way cross-fitting; the failure is kept as an ablation and a unit test.
- **D2 three-way estimator still fails size at n = 2000.** The worst case is correlated nonlinear parents (S4). Power in S4 is low (.37).
  - A linear-first learner fixes only the near-linear scenarios.
- **M1:** the headline LP is a re-expression of known per-pattern MSM bounds. Decision divergence (110/240) is the classical minimax-regret vs maximin gap and is not novel.
- **G1:** the graph criterion is not a safe witness selector. GCMR has no Brier advantage under any scenario tested.

## Decisions → `decision.md`

## Wave 2
- **Nothing is runnable.**
  - D3 is blocked by the D2 FAIL.
  - M2 is skipped by the M1 NO_GO.
  - L2 and P2 were already skipped.
  - GCMR has no descendants.
- Any further work needs the user's gate review. See the options in `decision.md`.
