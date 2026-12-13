# Wave 0 report — ML Independent Research Blueprint V1.0

Date: 2026-12-12 · Branch: `claude/kind-brown-mmpr29` · Manifest: `experiment_manifest.json`
Hardware: cloud container, 4 vCPU, 15 GB RAM, no GPU. Wave 0 needed no GPU and no Kaggle.

## Summary of gates
| Direction | Prior-art audit | Math/prototype test | Branch decision |
|---|---|---|---|
| **DICE** | D0 CONTINUE (claim narrowed; **low** confidence) | D1 **PASS** (16/16 exact checks) | → Wave 1 (D2) |
| **LQSA** | L0 **NO_GO** (medium) | L1 PASS | **Stop**: L2–L4 SKIPPED_BY_GATE |
| **MIRAGE** | M0 CONTINUE (medium) | M1 **PASS** (7/7 check families, 100%) | → Wave 1 (M2) |
| **PRISM** | P0 **NO_GO** (medium) | P1 SKIPPED_BY_GATE | **Stop**: P2–P3 SKIPPED_BY_GATE |

## DICE
* D1: the conditional-product estimand is exactly 0 on chain and proxy/common-cause transitive nulls and >0 on
  direct alternatives. It abstains where conditional overlap fails. A marginal-pair (reduced-model) screen
  gives false interactions of 0.25–0.49 on the same nulls.
* Negative: with the exact `m`, full-model PD/H² also separates transitive pairs. DICE differs from it only on
  conditional three-way structure and on non-overlap. The plug-in Ψ̂ has positive O(1/n) bias, so D2 needs a
  debiased test.
* D0: the null (conditional additivity) is shared with Hooker gfANOVA, the Fruth total interaction index and
  Vansteelandt 2008. The defensible claim is the **conditional-product total interaction functional plus an
  orthogonal cross-fitted test with FDR over pairs** (still to be proven). Strongest baseline: an interaction
  importance measure in the Williamson et al. 2023 style. Direct-vs-transitive separation must not be claimed as unique.

## LQSA
* L1: HT paired-risk estimator exactly unbiased; Brier variance identity proven; finite-sample Hoeffding/Bernstein
  bounds coverage ≥0.99, false-safe 0; CLT bound under-covers (0.91) — unacceptable for a safety gate.
  Disagreement sampling: 1.3–1.9× variance reduction (≥30× when disagreement is sparse); entropy sampling can be worse than uniform.
* L0: covered by Sawade et al. 2012 (active comparison), Zrnic & Candès 2024 (active inference), Hara 2024 and
  DISCERN 2026 (preprint). Only an incremental residual remains → **NO_GO**.

## MIRAGE
* M1: Charnes–Cooper LP identified set is sharp (LP = brute force, endpoints attained). The truth is always
  covered when Γ ≥ Γ_true. Γ=1 gives the MAR point and Γ→∞ the Manski bounds. Minimax prediction lowers
  worst-case Brier relative to MAR plug-in (0.236 vs 0.262 at Γ=10). The two-mechanism (train/deploy) composite
  set is 0.54–0.84× the width of a collapsed Γ_tr·Γ_dep band.
* M0: without shift, the single-feature result is Tan's MSM / Dorn–Guo moved to a covariate, so it is not new.
  The candidate contribution is two-mechanism shift, multi-feature MNAR and abstention guarantees.

## PRISM
* P0: the objective is MLKR (2007) plus CV/LOO-tuned ARD/low-rank GP kernels, Cawley–Talbot shrinkage and
  stability-regularised CV. No theorem distinction, so PRISM stopped per §5.4. P1 was not run (it could not change the decision).

## Limits of this wave
* All four audits read **abstracts/search listings only**. arxiv.org, nature.com, doi/crossref and the
  proceedings sites were unreachable from this environment. DICE's continuation in particular has low confidence.
  Full-text checks are the first task of D2/M2.
* No novelty, acceptance or state-of-the-art claim is made.

## Next eligible jobs
D2 (DICE, 5 CPUh + 1 GPUh) and M2 (MIRAGE, 4 CPUh), independent of each other.
Kaggle need from here on: **2 accounts** (see `kaggle/README.md`).

---
# Waves 1–3 report (2026-12-12, Kaggle CPU kernels + cloud container)

| Job | Status | Key evidence |
|---|---|---|
| D2 | COMPLETED (PASS*) | BH FDR 0.06–0.10 at q=0.10. Marginal-pair screen FDR 0.46–0.90. Propensity must model Z (FDR up to 0.88 otherwise). |
| D3 | COMPLETED (PASS*) | Curvature trap rejected by OLS 100%, DICE 0%. FDR does not rise as overlap shrinks. Power 0.30 at ρ=0.9 (abstention). |
| **D4** | **COMPLETED (PASS, locked)** | Unseen DGP and seeds: FDR 0.113, power 0.988, traps 2.5%/5% (OLS curvature 100%). Wine: 0 stable DICE pairs (OLS: 7, several off-support). |
| M2 | COMPLETED (PASS*) | Coverage correct when Γ ≥ Γ_true; midpoint not the best point predictor. |
| M3 | **FAILED** | No advantage on adult. Bank concept drift breaks coverage (calibration 0–12%). |
| M4 | **FAILED** (owner override, locked) | Calibration OK (0.97–1.00). Selective Brier worse than confidence-matched LightGBM-NaN in 6/6 cells. |

## Conclusions (evidence-scoped, no novelty or acceptance claim)
* **DICE is the only direction that passed every gate, including the locked confirmation.** Supported claim:
  with a correctly specified propensity model, the doubly robust conditional-product interaction test controls
  FDR. It avoids the false interactions that a linear-by-linear pairwise OLS reports under unmodelled curvature,
  and the false transitive interactions of marginal screens. It abstains where overlap fails.
  Limits:
  * power collapses under strong correlation, by design;
  * validity needs the propensity model;
  * no full-text prior-art check yet. D0 had low confidence; the interaction-VIM (Williamson-style) and
    ALE2 baselines were **not** run;
  * real-data results show stability only.
  Before any paper route: a full-text prior-art check, an interaction-VIM baseline, a formal proof of the
  boundary-null validity, and continuous features.
* **MIRAGE**: the theory is correct (sharp LP bounds, composite shift set), and the bootstrap intervals are calibrated
  on unseen data (M4 G1). But it has no point-prediction advantage, it does not cover concept drift (M3 bank), and
  its abstention is **worse** than plain confidence-based abstention (M4 G2, 0/6). It fails as a practical method;
  its value is limited to sensitivity analysis.
* **LQSA, PRISM**: stopped at Wave 0 because the ideas are already covered by prior work.

Compute: 0 GPU-hours. Kaggle CPU kernels ran 8–54 minutes each.
