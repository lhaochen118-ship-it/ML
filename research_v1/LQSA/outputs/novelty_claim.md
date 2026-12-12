# L0 novelty audit: LQSA (Label-Query Safe Adaptation)

Date: 2026-12-12. **Gate decision: NO_GO** for LQSA as proposed. A narrow residual, listed in section 4, is at best incremental.

**Verification caveat.** WebFetch could not reach arxiv.org, neurips.cc, proceedings.mlr.press, papers.neurips.cc or bytez.com from this session; every lookup failed with ENOTFOUND. All entries were checked through search-result abstracts and snippets only. No full text was read.

- Sawade et al. 2012: the form of q* and the asymptotic nature of the test come from my memory. They are marked "not verified".
- DISCERN (arXiv 2609.17560): its soft-loss extension is known from one search snippet only.

## 1. What LQSA claims
- **Inputs:** a fixed pool of N points, a source model f0, and an adapted model f1 built without labels.
- **Labeling:** Bernoulli/Poisson labeling with pi_i proportional to |p0_i - p1_i|, plus a floor.
- **Estimator:** Horvitz-Thompson (HT) estimate of the paired finite-pool risk difference Delta.
- **Gate:** deploy f1 only if a finite-sample lower confidence bound (LCB) on Delta is above 0.
- **Brier envelope:** d_i = (p0-p1)(p0+p1-2y), so |d_i| <= 2|p0-p1| holds deterministically, and Var[d_i|x] = 4(p0-p1)^2 Var(Y|x) <= (p0-p1)^2.

## 2. Claim-by-claim comparison with the closest work

| LQSA ingredient | Already present in |
|---|---|
| Paired risk difference of two models as the estimand | Sawade 2012 (baseline vs challenger); Hara et al. 2023/24 (difference of test losses); Choe & Ramdas 2024 (forecaster score differences); DISCERN 2026 |
| Label sampling concentrated where the models disagree / variance-optimal design for the difference | Sawade 2012 (power-optimal instrumental q; recalled to depend on the spread of loss differences); Hara 2024 (variance-minimizing labeling for the difference); CODA 2025 (disagreement/consensus-driven acquisition, no guarantee); DISCERN (label iff disagree; soft-disagreement moments for score losses) |
| Bernoulli inclusion probabilities, HT/IPW estimator, mixing with uniform (= floor) | Zrnic & Candes 2024 (active inference: Bernoulli labeling with pi proportional to uncertainty, mixed with uniform, any M-estimand, including a mean of d_i); Kossen 2021 (stochastic acquisition + IS); Schmutz 2026 (online adaptive IS) |
| Finite-sample one-sided bound used as a deploy/no-deploy gate | DISCERN (finite-sample anytime-valid SAFE/REGRESSION verdict for model updates, with matching label-complexity bounds); Thomas et al. 2015 (deploy only if an IS lower bound clears the baseline); ALTT 2025 and R-AutoEval+ 2025 (finite-sample e-process certification); Xu et al. 2024 (IPW inside anytime-valid risk control under active labeling) |
| Safety of test-time adaptation / adapted model vs source | Schirmer 2025 (label-free CS monitoring of TTA risk); Choi 2026 (anytime-valid confirmation of label-shift corrections vs source predictive); Podkopaev & Ramdas 2022 (one-sided harmful-shift test) |

**Differences per close work**
- **Sawade 2012.** Same estimand and same "active comparison" idea. Sawade derives a power-optimal design but, as recalled, uses an asymptotic test and i.i.d. instrumental sampling. LQSA differs by using finite-pool Poisson-HT, a finite-sample LCB and an explicit floor. These are design or inference-tool changes, not a new problem.
- **Zrnic & Candes 2024.** LQSA is a special case: the estimand is the mean of d_i, the uncertainty proxy is the disagreement envelope, the floor is the uniform mixing, and the CI is thresholded at 0. The only difference is a finite-sample LCB in place of a CLT interval.
- **Hara 2024.** Active testing on the loss difference with a variance-minimizing design. It has no finite-sample gate, but the design part of LQSA is covered.
- **DISCERN (Balachandran 2026, preprint).** This covers the core LQSA thesis: pay labels only for disagreement, get a finite-sample certified SAFE/REGRESSION verdict for an update, with a 1/rho label saving and lower bounds. It also reports a soft-loss extension (unverified in detail). The remaining differences are small:
  - batch fixed pool with Poisson-HT vs a sequential stream;
  - TTA framing, where f1 is fit on the same unlabeled pool;
  - an explicit floor on pi.
  - A sequential anytime-valid audit run on a random ordering of the pool is already valid for the batch problem. A fixed-n bound only buys constant-factor tightness.
- **Thomas et al. 2015.** Same decision logic (high-confidence improvement over baseline), applied to logged RL data without an active design.
- **CODA 2025.** Disagreement-driven labeling for picking the best model; Bayesian, with no false-safe control.
- **R6, R7, R8.** Adjacent work (TTA monitoring, certificates, label-shift adaptation). None queries labels to make a paired deploy decision. They are low to medium overlap and do not threaten novelty, but R6 and R8 are natural sources of f1 candidates.

## 3. Answers to the novelty rule
- **(i) Problem class.** The class does not differ. "Certify that an updated or adapted model is no worse than the incumbent, using labels concentrated on disagreement, with finite-sample error control" is the DISCERN problem. It is also Sawade's 2012 active-comparison problem, which has an asymptotic guarantee. The TTA framing (a candidate adapted model built without labels on the same pool) is an application instance, not a new class.
- **(ii) New guarantee.** None that is clearly new. The candidate is a finite-pool, design-based (randomization-only, no superpopulation) one-sided LCB for Delta under Poisson-HT with a floor, giving P(deploy and Delta <= 0) <= alpha. Two facts make it nearly mechanical:
  - The per-unit HT terms d_i * xi_i / pi_i are independent with known deterministic range 2|p0_i - p1_i| / pi_i.
  - With pi proportional to |p0-p1|, all ranges are equal, so standard Bernstein or betting bounds for independent bounded variables give the LCB immediately.
  - DISCERN's soft-disagreement result reportedly covers the sequential analogue.
- **(iii) Strongest baselines.**
  - DISCERN (sequential disagreement-only audit, anytime-valid);
  - Zrnic & Candes active inference with a CI on mean(d_i);
  - Sawade 2012 active comparison;
  - Hara 2024 variance-minimizing active model selection;
  - uniform-sampling paired betting CS (Choe & Ramdas style) / PPI on Delta;
  - Thomas et al. 2015-style high-confidence lower bound.
- **(iv) What falsifies LQSA.**
  - At equal label budget, DISCERN applied to a random pool ordering (or Zrnic-Candes with a finite-sample correction) reaches the same or a lower false-safe rate and the same or higher power.
  - The empirical false-safe rate of the LQSA gate exceeds alpha on any benchmark, for example from floor or HT boundary effects.
  - Labels saved vs uniform paired sampling are under about 1.5x when disagreement is diffuse. Soft TTA updates may change almost every p_i slightly, making pi nearly uniform. One 2026 LLM-eval study reports uniform sampling can beat adaptive querying.
  - The Brier envelope is loose enough that the finite-sample LCB is never above 0 at practical budgets.

## 4. What a distinct claim could look like (residual, incremental)
If the team still wants to pursue this, the only defensible statement is narrow:

> "For a fixed target pool, a design-based finite-population LCB for the paired Brier (or bounded proper-score) risk difference under Poisson sampling with pi_i proportional to max(|p0_i - p1_i|, floor). It comes with an explicit budget-optimal floor and pi allocation minimizing the LCB width, and a non-asymptotic false-safe bound for the deploy decision, applied to TTA-produced candidates."

This is a fixed-n, batch, design-based counterpart of DISCERN and a finite-sample counterpart of Sawade 2012 / Zrnic-Candes. It is likely incremental and possibly subsumed by DISCERN's soft-loss extension.

Before any CONTINUE, a pivot would need one of these:
- **(a)** A result DISCERN does not give: for example, the gate is valid even though f1 was fit on the same pool X, using design-based randomization only.
- **(b)** A lower bound showing the batch fixed-budget design strictly beats anytime-valid sequential audits by more than a constant factor.
- **(c)** A materially different setting, such as many candidate adaptations, multiple testing across TTA checkpoints, or unbounded losses.

None of these has been established.

## 5. Risks
- DISCERN is an unreviewed preprint, but its existence alone removes the clean novelty story. Its soft-loss coverage needs full-text confirmation; fetch was blocked here.
- Sawade 2012 details (form of q*, asymptotic test) were not verified from full text in this session.
- The R5 arXiv id 2612.05567 was seen only on a mirror (bytez) URL. Title, authors and abstract were confirmed via the NeurIPS 2026 listing.
- No claim in this document should be phrased as "first", "novel" or "state-of-the-art".
