# M1 — Exact low-dimensional MNAR sensitivity-set toy (Wave 1)

**Status:** COMPLETED · **Gate:** **NO_GO** — pre-registered kill criterion (a) triggered.
(The plan named this output `.pdf`. It is Markdown here; content is unchanged.)

## Commands
```bash
python3 M1_lp_solver.py --instances 50 --decision_instances 30 --out results          # pre-registered part
python3 M1_factorized_exploratory.py --instances 20 --out results                     # exploratory addendum
```
CPU only. About 5 min + 1 min. Seeds 20261213 (and +1, +2) and 7.

## Setup
- Data: V = (X1, X2, Y) ∈ {0,1}³. X1 is always observed.
- Missingness patterns: full / noX2 / noY / none.
- Training mechanism: MNAR (logits depend on x2 and y).
- Sensitivity model: pattern-level selection odds relative to complete cases. Define ρ_r(v) = π(r|v)/π(full|v). Then ρ_r(v) ≤ Γ·ρ_r(v′) for any v, v′ that share the components observed in r.
- Targets:
  - E[Y].
  - Deployment Brier risk of the Γ=1 plug-in predictor under the **fixed** policy (X2 missing as in training).
  - Deployment Brier risk under a **shifted**, designed MAR policy: P(X2 not measured | x1) = 0.7 / 0.1.
  - Treat / don't-treat decisions with treatment cost 0.3.
- Cases covered:
  - Γ grid 1, 2, 4, 8, 16.
  - Single-outcome MNAR, i.e. the packaged illustration.
  - Two-feature MNAR (X2 and Y).
  - Fixed vs shifted mask policy.

## Sharpness tests (`results/M1_sharpness_tests.json`, 50 random instances)
| Test | Result |
|---|---|
| T1 reproduces the packaged `MIRAGE_Sensitivity_Illustration.csv` (single outcome, all Γ) | max error 1.1e-16 |
| T2 Γ = 1 gives point identification | max width 2.8e-17 |
| T3 Γ → ∞ (1e6) recovers worst-case (Manski) bounds on E[Y] | max error 2.4e-6 (finite Γ) |
| T4 optimisers are valid full-data laws that reproduce the observed law exactly (sharpness / attainment) | max violation 1.8e-15 |
| T5 coverage of the true value whenever Γ ≥ Γ* of the instance | 0 failures / 447 |
| T7 widths monotone in Γ | 0 failures |

Median width at Γ = 2 / 4 / 8 / 16 (`results/M1_width_summary.csv`):
- E[Y]: 0.080 / 0.149 / 0.201 / 0.232.
- Brier risk, fixed policy: 0.021 / 0.039 / 0.052 / 0.061.
- Brier risk, shifted policy: 0.027 / 0.052 / 0.073 / 0.088.

The risk intervals are not vacuous: at Γ = 2 they are about 0.02–0.03 Brier wide.

## Kill criterion (a): joint LP vs per-pattern closed-form MSM bounds
On the pre-registered Γ grid, the max gap over 50 instances × 3 targets × 5 Γ is **2.2e-16**, i.e. exact equality.
- At the Γ = 1e6 sanity limit the gap is 7e-4. That is LP scaling from the 1e6 coefficient, not part of the test.
- **Criterion (a) is triggered → NO_GO.**

**Why this had to happen (Lemma, proved here).** Under any pattern-level model, the unknowns ρ_r(v) of pattern r and observed cell o appear only in:
- that cell's observed-data equality, Σ_{v∈(r,o)} P(full,v)ρ_r(v) = P_obs(r,o);
- that cell's Γ ratio constraints.

So the feasible set is a Cartesian product over (r,o) cells. Every target used here is linear in {P(r,v)}: means, Brier or decision risk of a fixed rule, under any *known* deployment policy, fixed or shifted. Such a target is a sum of per-cell terms. Its supremum over a product set is therefore the sum of per-cell suprema. Each per-cell supremum is the marginal-sensitivity-model linear-fractional program, which has a closed-form threshold solution (Dorn & Guo 2023; Zhao, Small & Bhattacharya 2019).

Consequences:
- A "joint multivariate LP" adds nothing over per-pattern MSM bounds in this model class.
- A designed mask-policy shift changes only the linear objective, so it does not create coupling either.

## Kill criterion (b): decisions (`results/M1_decisions.csv`)
Results over 30 instances × Γ ∈ {2, 4, 8, 16} × 2 policies = 240 cases:
- The minimax-regret rule differs from the maximin (worst-case) rule in 110 cases.
- The minimax-regret rule differs from the plug-in rule in 70 cases.
- The maximin rule differs from the plug-in rule in 117 cases.

So criterion (b) is **not** triggered. But this is the classical gap between minimax-regret and maximin treatment choice under partial identification (Manski 2004 onward), not a new phenomenon. By the Lemma, the maximin rule computed from per-pattern bounds equals the joint maximin rule. Since (a) alone is a kill condition, the decision stands: **NO_GO**.

## Exploratory addendum (not pre-registered): factorised variable-level MNAR
Model:
- π(r|v) = π_X2(m₂|v)·π_Y(m_Y|v), which implies ρ_none = ρ_noX2·ρ_noY (bilinear coupling across patterns).
- Γ applies to ρ_noX2 and to ρ_noY.
- Compared against its natural pattern-level relaxation, which allows ratio Γ² for ρ_none with no product constraint.

Results (`results/M1_factorized_*`, 20 instances × Γ ∈ {4, 8, 16} × 2 targets):
- A McCormick LP gives a **valid outer bound** for the factorised model. It is strictly narrower than the relaxation in **120/120** cases (median ratio 0.95).
- Multistart feasible points give an inner bound at median ratio 0.83.
- Hence the exact factorised width lies between about 83% and 95% of the pattern-level width.

The factorised model is **provably tighter**, but only by a modest 5–17%, and it is a non-convex (bilinear) problem.

This is the only route left for MIRAGE. It would be a *different* contribution, "partial identification under factorised multivariate MNAR", and needs its own prior-art audit: selection models with conditionally independent missingness indicators, and the no-self-censoring and itemwise-conditionally-independent nonresponse literature (Sadinle & Reiter 2017; Malinsky et al. 2022). It is **not** a continuation of M1.

## Decision
- **NO_GO.** Skip M2; spend no GPU.
- Reopen only if the user explicitly chooses the factorised-MNAR question above, after a new prior-art audit.
