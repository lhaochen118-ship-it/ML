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
