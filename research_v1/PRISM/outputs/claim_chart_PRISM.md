# PRISM claim chart (Job P0: predictive-geometry novelty audit)

Date: 2026-12-12. Decision: **NO_GO** (gate P0 not passed). Confidence: medium.
Full matrix: `prior_art_matrix_PRISM.csv` (R1-R27). Decision record: `novelty_decision.json`.

## 1. Proposal as audited

PRISM learns a Gaussian-kernel KRR with metric M = UU^T (low rank, trace(M) = d) by solving

    min_M  max_k R_val,k(K_M) + lambda ||M - I||_F^2 + eta * Dispersion_k[R_val,k(K_M)]

PRISM's stated motivation has two parts: (a) AGOP estimates of geometry, as used in RFM and xRFM, are noisy; (b) learned geometry can hurt ("negative transfer") when the data do not support it.

## 2. Claim-by-claim mapping

| PRISM element | Existing prior art (all verified) | Assessment |
|---|---|---|
| Mahalanobis Gaussian kernel metric for a kernel regressor | MLKR (R3), Vivarelli & Williams 1998 (R4), GPML factor-analysis distance (R5), Snelson & Ghahramani 2006 (R6), Garnett et al. 2014 (R7), Chen et al. 2023 (R20), RFM/xRFM (R1, R2) | Fully covered |
| Low-rank M = UU^T | MLKR with rectangular A (R3), GPML Lambda Lambda^T + diag (R5), SPGP projection (R6), linear embeddings (R7), NCA (R24); Chen et al. prove the KRR-optimal Sigma is low rank (R20) | Fully covered, including a theorem |
| Metric fitted by directly minimizing held-out / LOO regression risk | MLKR minimizes LOO regression error (R3). Closed-form LOO-CV for GP/KRR hyperparameters: Sundararajan & Keerthi (R11), GPML Ch.5 (R5). CV-hypergradients: Bengio (R9), Chapelle et al. (R8), Keerthi et al. (R10). Kernel Flows uses random half-sample held-out loss (R21) | Fully covered; this is the core of PRISM |
| Shrinkage toward isotropic, lambda ‖M−I‖² | Cawley & Talbot 2007 (R12): penalize kernel hyperparameters inside the LOO-CV criterion because that criterion has high variance. Priors on ARD scales are standard in GPs | Covered in function. Frobenius-to-I is a specific choice of prior, not a new method |
| Worst-fold max over K folds | Group DRO (R26) with folds treated as groups | Re-application. CV folds are exchangeable random splits, so the max mostly tracks split noise. It does not supply robustness to shift. Group DRO itself needs strong regularization to generalize |
| Fold-dispersion penalty | Stability Regularized CV (R27): CV error plus an empirical stability penalty that takes a worst case over folds, weighted by nested CV. Cawley & Talbot 2010 (R13) diagnose CV-variance overfitting | Covered in function at the model-selection level |
| "AGOP is noisy" motivation | Consistent EGOP estimators: Trivedi et al. 2014 (R19), gKDR (R17), OPG to MAVE refinement (R18). MAVE already replaces OPG with direct risk minimization, which is the same move PRISM makes against AGOP | The motivation is known. The AGOP-to-direct-risk replacement has a precedent from 2002 |
| Fallback / no negative transfer | No new theorem. The only property available is objective(M*) <= objective(I), because M = I is feasible | This is an in-sample statement on reused validation folds and gives no test-risk guarantee |

## 3. Per-reference notes (abridged)

- **R1 xRFM (ICLR 2026, VERIFIED).** Leaf-wise RFMs (AGOP metric, full or diagonal) on a tree that splits at the median projection onto the top AGOP eigenvector. Leaf hyperparameters are tuned on validation points that fall in the leaf, and the code has an early-stopping flag. So xRFM already uses validation data to select geometry among AGOP iterates. Evaluation: about 100 TALENT regression datasets and about 200 classification datasets, against 31 baselines. Full text was not fetched; details come from search snippets and the GitHub README.
- **R2 RFM (Science 2024, VERIFIED).** Neural feature ansatz; the metric is an AGOP fixed-point iteration with no estimation guarantee. About 150 tabular datasets.
- **R3 MLKR (AISTATS 2007, VERIFIED).** This is the decisive prior art: a Mahalanobis metric for a Gaussian-kernel regressor learned by gradient descent on leave-one-out regression error, used for supervised dimensionality reduction. PRISM differs only in four respects: KRR instead of Nadaraya-Watson, a max over K folds instead of a LOO mean, Frobenius shrinkage, and a dispersion penalty.
- **R4-R7 GP metric learning (VERIFIED).** Full-matrix, low-rank-plus-diagonal, projected and Bayesian-marginalized embeddings, fitted by evidence or LOO-CV. Note: Vivarelli & Williams is NIPS 11 (1998), not 1999.
- **R8-R13 CV-based kernel hyperparameter learning (VERIFIED).** Gradient-based K-fold/LOO selection of many kernel scalings, including the observation that this overfits the CV criterion (R13) and a regularized-CV remedy (R12).
- **R14-R15 alignment / MKL (VERIFIED).** Different, non-risk criteria. Low overlap.
- **R16-R19 kernel SDR / OPG (VERIFIED).** Supply low-rank geometry with consistency theory, which PRISM lacks.
- **R20 Chen, Li, Liu, Ruan (arXiv 2310.11736, VERIFIED).** Joint KRR and Sigma optimization. Theorem: the minimizer is low rank, with rank at most the dimension of the central mean subspace, without explicit regularization. Any PRISM low-rank result would have to go beyond this.
- **R21 Kernel Flows (VERIFIED).** Kernel parameters learned by randomized held-out loss.
- **R22-R25 other metric learning (VERIFIED; R23's authors and venue unconfirmed).** Regression and classification analogues.
- **R26 Group DRO, R27 Stability-regularized CV (VERIFIED).** Supply the worst-fold and dispersion components.

## 4. Decision against gate P0

Gate text: "If PRISM only swaps AGOP for a validation-risk metric without theorem/method distinction, stop PRISM after the audit."

- **Method distinction:** none. Every term in the objective has an existing counterpart, and putting them together is a configuration of regularized, robustified CV-based metric learning, i.e. MLKR or LOO-CV ARD with Cawley-Talbot regularization plus Group-DRO/stability-CV aggregation.
- **Theorem distinction:** none in hand. Feasibility of M = I gives only an in-sample, fold-reusing inequality. A real guarantee would need a test-risk oracle inequality over the class {UU^T : rank r, trace d} that shows an advantage of the worst-fold+dispersion criterion over mean-CV. Nothing in the proposal suggests how to obtain one. Because folds are exchangeable, the max and dispersion terms act as variance penalties on the CV estimate, the same regime that Cawley & Talbot and Cory-Wright & Gomez already address.

**Result: NO_GO. Stop PRISM after this audit.**

## 5. Conditions for reopening (falsification criteria)

1. A proved test-risk oracle inequality that prior work does not already give (see `novelty_decision.json`).
2. A significant gain from the full objective over mean-CV + Frobenius-to-I metric learning at matched compute, under nested CV on 100 or more datasets.
3. A gain over xRFM on the TALENT regression suite, together with fewer losses to isotropic KRR than mean-CV metric learning has.
4. Better small-n subspace recovery than AGOP/RFM, gKDR and Chen et al. on synthetic multi-index models.

Strongest baselines, if PRISM is ever reopened: xRFM/RFM; MLKR-for-KRR via CV-hypergradient (with and without shrinkage toward I); ARD and low-rank GP fitted by marginal likelihood; isotropic KRR; Chen et al. joint kernel learning; gKDR/MAVE+KRR; GBDT; TabPFNv2.

## 6. Verification caveats

- The arxiv.org page fetch was blocked in this session. For xRFM (R1) and R23 only search snippets and the GitHub README were used.
- The section location of the GPML factor-analysis distance was not checked in the full text.
- No reference in the matrix was invented. Every row has a URL that a search confirmed.
