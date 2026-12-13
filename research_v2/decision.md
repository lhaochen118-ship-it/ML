# Decisions after Wave 0

| Direction | Decision | Why | Next |
|---|---|---|---|
| DICE-CAUSAL | **CONTINUE, narrowed** | The estimand is identifiable but is a known CDE-level interaction. The open gap is error-controlled discovery of direct interactions under graph uncertainty, with abstention. | D2 (CPU) |
| LQSA-DECISION | **STOP** | Reduces to structured BAI. PORTAL (Oct 2026) pre-empts it. | Only reopen if the user explicitly chooses the realised-batch / order-dependent question in `L0_no_go_or_continue.json` |
| MIRAGE-MNAR | **CONTINUE, exact toy only** | Only the multivariate MNAR + mask-policy shift + decision-risk gap remains. | M1 (CPU). NO_GO if the joint LP equals per-pattern MSM bounds or decisions coincide. |
| PRISM-GEOMETRY | **STOP** | MLKR 2007 plus Dai et al. 2022 cover both the method and its theory. | Reopen only with a separation theorem against AGOP and the training-objective KRR |
| GCMR-LEGACY | **DIAGNOSTIC ONLY** | No Brier advantage. The certified no-harm property is the only distinct asset. | G1 (CPU). Claims are restricted to certified safe improvement. |

## Claims to drop now
- "DICE introduces a new causal interaction estimand / identification result."
- "The D1 pilot shows DICE beats predictive interaction methods" (its comparator omits the observed mediator).
- "Decision-focused label querying for TTA is new" (LQSA).
- "Risk-optimised metrics are a new kernel-geometry method" (PRISM).
- "GCMR improves Brier over simple baselines."

## DICE design changes for D2 (from D0)
1. Synthetic scenarios where full-conditional predictive methods fail in population:
   - observed descendants or colliders of Y;
   - near-collinear mediators (positivity);
   - interaction scores that marginalise over other features instead of conditioning;
   - chained (Diamond-type) interactions.
2. Ground-truth labels: direct / mediated-transitive / chained-transitive / descendant-induced / none.
3. Test engine: split-sample or PCM-type statistic, because an integrated Δ² has a degenerate null. Use a support-restricted null and abstention.
4. Baselines: Diamond, LENS, aLKF, a PCM additivity test on all covariates, the H-statistic, and an additive-GP test. Report oracle-parent and estimated-parent results separately.

## Compute
Wave 1 is CPU-only, about 11 CPU-hours in total (D2 6, M1 2, G1 3), and fits in this container. No Kaggle account or GPU is needed before Wave 2 (D3), and only if D2 passes.

---

# Decisions after Wave 1

| Direction | Decision | Why | Next |
|---|---|---|---|
| DICE-CAUSAL | **HOLD: estimator review** (D2 FAIL) | The estimand's discriminating property is confirmed. The cross-fitted ML test over-rejects (pooled .0865; S4 .22) because of null-model nuisance error (oracle m0 → nominal size). | D3+ blocked. Option A below. |
| MIRAGE-MNAR | **STOP** (M1 NO_GO, kill a) | The joint Γ-LP separates into closed-form per-pattern MSM bounds. | M2 skipped. Option B below is a *new* question. |
| GCMR-LEGACY | **STOP** (G1 NO_GO) | The graph-width criterion picks invalid witnesses, and there is no gain over NB or minimax-Brier. | No further jobs. The certified no-harm property can stay a footnote. |
| LQSA, PRISM | STOP (unchanged) | — | — |

## Options for the user's gate review (none started)
- **A. DICE D2-bis (CPU, about 3 h).** Redesign the test to be properly orthogonal: double-residualise Y and the direction on the null class N, and use better m0 learners (additive or backfitting on the pair).
  - First write down the rate condition under which the bias is o(n^{-1/2}).
  - Then rerun D2 on fresh seeds with a new pre-registered gate, keeping the oracle-m0 diagnostic as a positive control.
- **B. Factorised MNAR (new direction).** A prior-art audit of shared-slope / factorised selection models (bilinear coupling, McCormick bounds) before any code.
- **C. Stop** the V2.0 programme at this point and write up the negative results.

## Claims to drop now (in addition to Wave 0)
- "The DICE cross-fitted test is valid / calibrated" (it is not, at n = 2000).
- "The joint multivariate Γ-MNAR LP gives sharper bounds than per-pattern MSM" (it is identical).
- "Graph-width witness selection makes GCMR reliable."

## Compute and accounts
- Still **0 Kaggle accounts** and 0 GPU needed. Option A runs in this container.

---

# Decisions after Wave 1b

| Direction | Decision | Next |
|---|---|---|
| DICE-CAUSAL | **Estimator stage PASS** (D2-bis). The claims are limited to oracle parents, \|W\| = 1 and simulation. | D3 eligible (CPU, about 4–6 h): estimated parent sets / graph uncertainty, FDR across pairs, \|W\| ≥ 3 (tests the doubly-robust route), abstention when the orthogonal signal is weak (S4-type), and real data only after that. **Needs user approval.** |
| MIRAGE-MNAR | **STOP** (MF0 NO_GO). | MF1 only on an explicit override. Kill criteria K1–K6 are in `MIRAGE_MNAR/MF0/`. |
| GCMR, LQSA, PRISM | STOP (unchanged) | — |

## Kaggle
Still not needed. All remaining DICE jobs are CPU jobs that run in about an hour in this container.
