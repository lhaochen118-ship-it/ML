# MIRAGE — Sensitivity assumptions (job M0)

Date: 2026-12-12. Companion to `prior_art_matrix_MIRAGE.csv` and `no_go_or_continue.json`.
Verification note: arxiv.org and doi.org could not be fetched from this session (network allowlist). Existence was checked from search-result metadata (publisher, PMLR, RePEc and arXiv listings). Technical details for Xu & Jiang (ICML 2026), Stokes et al. (2025) and Ma–Wang–Samworth come from abstracts or secondary summaries and must be checked against the full text before any distinctness claim.

## 1. Setup and notation

- Features X = (X_j, X_-j), label Y. R_j = 1 if X_j is observed, 0 if missing. Start with a single possibly-missing feature; other features may follow a known MAR/MCAR mechanism. The mask pattern is m.
- Training law P_tr for (X, Y, R_j); deployment law P_dep. Both share the full-data law P(X, Y) (the DAMS convention of Zhou et al. 2023), but the selection mechanisms pi_tr(x) = P_tr(R_j=0 | X=x) and pi_dep(x) may differ.
- The target is the conditional risk of an action at a deployment point that has X_j missing:
  `rho(a; x_-j) = E_dep[ loss(a, Y) | X_-j = x_-j, R_j = 0 ]`.
  The predictor is `f_Gamma(x_-j) = argmin_a sup_{Q in Q_Gamma} rho_Q(a; x_-j)`.

## 2. Assumptions

**A0 (no direct label selection; the key structural assumption).** R_j is independent of Y given X (in both training and deployment). Missingness may depend on the unseen value X_j itself, which is MNAR, but not on Y beyond X.
*Consequence:* P(Y | X_j, X_-j) is identified from complete cases (R_j = 1), given positivity. The only unidentified object is the missing-cell covariate law P(X_j | X_-j, R_j = 0). Then
  `rho(a; x_-j) = integral g_a(x_j, x_-j) dP(x_j | x_-j, R_j=0)`, where `g_a = E[loss(a,Y) | X_j, X_-j]` is identified.
If A0 is dropped, ambiguity also enters P(Y | X) and the problem becomes a joint (X_j, Y) MSM. That case is harder, and outcome-MSM work (Zhao–Small–Bhattacharya; Jin–Ren–Candès) covers it more directly.

**A1 (bounded selection odds ratio; Gamma-MNAR).** For all x_j, x_j', x_-j:
  `1/Gamma <= [odds(R_j=0 | X_j=x_j, x_-j)] / [odds(R_j=0 | X_j=x_j', x_-j)] <= Gamma`.
*Equivalent density-ratio form (Tan-MSM):* `w(x_j) = dP(x_j | x_-j, R_j=0) / dP(x_j | x_-j, R_j=1)` satisfies `w(x_j)/w(x_j') in [1/Gamma, Gamma]` and `E_{R=1}[w] = 1`.
- Gamma = 1 gives R_j independent of X_j given X_-j (MAR-type reference). The missing cell then has the same law as the observed cell, and impute-from-conditional is exact.
- Gamma = infinity gives Manski / Horowitz–Manski / Aucejo–Bugni–Hotz worst-case bounds (any law on the support).
- Interpretation: "Among patients with the same X_-j, a value x_j can be at most Gamma times more likely (in odds) than x_j' to go unrecorded." This can be elicited and calibrated, for example by benchmarking against the observed dependence of R_j on each X_k, as in Rosenbaum/Cinelli–Hazlett-style calibration.

**A2 (mechanism shift; two-level version).** The training mechanism satisfies A1 with Gamma_tr. The deployment mechanism satisfies A1 relative to the full-data law with Gamma_dep. The deployment missing-cell law is `q0(x_j) ∝ p(x_j | x_-j) * pi_dep(x_j, x_-j)`, where `p = P(R=1) p1 + P(R=0) p0` (all conditional on x_-j and on the training mechanism) and p0 is itself only Gamma_tr-identified from p1.
- The resulting ambiguity set Q_{Gamma_tr, Gamma_dep} for q0 is a set of densities whose ratio to p1 is bounded. Because p mixes in the observed mass p1, that set is plausibly strictly smaller than a single MSM ball with Gamma_tr * Gamma_dep. This is to be proved or refuted in M1.
- One-level variant (simpler): the deployment missing cell is directly constrained by A1 relative to the training observed cell with a single Gamma. This variant is exactly a Tan MSM.

**A3 (support/positivity).** P_tr(R_j=1 | X_-j) > 0, and X_j has known bounded support. For categorical toys the support is finite, so the ambiguity set is a polytope.

## 3. What is (partially) identified

- For a fixed action a: `[rho_lo(a), rho_hi(a)]`. Under A0+A1 (one level) this is the sharp MSM bound on the mean of g_a(X_j) under p1. By Dorn & Guo (2023), the extremal weights are Gamma-to-1 step functions that switch at the Gamma/(1+Gamma) quantile of g_a. For categorical X_j this is a small LP, matching the LP view in Zhao et al. (2019).
- The minimax action f_Gamma: `sup_Q rho_Q(a)` is convex in a for convex loss, and Q is convex. Sion's theorem applies, so the minimax and maximin values are equal and the solution is a saddle point (an LP for finite actions and categorical X_j).
- For binary Y with 0-1 loss: P(Y=1 | x_-j, R_j=0) lies in [L_Gamma, U_Gamma]. The robust rule predicts 1 if L_Gamma > 1/2, predicts 0 if U_Gamma < 1/2, and otherwise **abstains**.
- **Tipping point:** Gamma*(x_-j) = inf{Gamma : 1/2 in [L_Gamma, U_Gamma]}. This is the per-instance analog of Rosenbaum's sensitivity value and of the Jin–Ren–Candès individual Gamma.

## 4. Relation to existing sensitivity models

| Model | Selection on | Unobserved variable | Target | Relation to MIRAGE |
|---|---|---|---|---|
| Rosenbaum Gamma (1987) | treatment within matched pairs | confounder U | test p-value | Same parametrization and tipping-point reporting. Different target. |
| Tan MSM (2006); ZSB (2019); Dorn–Guo (2023) | treatment or response indicator | potential outcome / missing Y | mean or ATE | **Mathematically the same restriction** once X_j is relabelled as the "unobserved outcome" and the mean is taken of g_a(X_j). MIRAGE's one-level identification is a reapplication, not a new model. |
| Kallus–Zhou (2018); Kallus–Mao–Zhou (2019) | treatment | confounder | policy value / CATE interval and minimax-regret rules | Template for minimax decisions under MSM and conditional sharp intervals. |
| Jin–Ren–Candès (2023) | treatment | confounder | predictive interval for counterfactual Y | Closest "MSM-robust prediction with per-unit Gamma". There the missing quantity is Y. In MIRAGE it is a covariate integrated through an identified regression. |
| Scharfstein–Rotnitzky–Robins (1999) tilting | drop-out | Y | mean | Parametric curve inside the Gamma-ball. It point-identifies for each alpha. |
| Manski (1989); Horowitz–Manski (2000); Aucejo–Bugni–Hotz (2017) | outcome and/or covariate missingness | missing Y / X | bounds on E(Y\|X) or regression parameters | Gamma = infinity endpoint. ABH covers missing covariates without an intermediate Gamma. |
| Xu & Jiang (ICML 2026) | covariate missingness (MAR per summaries) | missing covariates | DRO decision cost | Closest DRO analog (an ambiguity set compatible with the observed data). The divergence ball and the MAR structure differ from selection-odds Gamma-MNAR, but this is unverified from the full text. |

## 5. What is plausibly distinct (to be tested, not claimed)

1. **Object:** a sensitivity-indexed ambiguity over a *missing covariate's* conditional law. It propagates to the *conditional risk of a predictor at a deployment mask*, instead of to a population mean, ATE or outcome interval. Search turned up no paper that applies an odds-ratio/MSM restriction to a missing covariate for minimax prediction. Absence from search is weak evidence.
2. **Mechanism shift composition (A2):** the sharp set for the deployment missing cell when training is Gamma_tr-MNAR (so the population law is itself only partially identified) and deployment is Gamma_dep-MNAR. Results that Bayes predictors are invariant to ignorable shifts (Rockenschaub et al. 2024), and adaptation results under MAR shift (Zhou et al. 2023), do not give Gamma-indexed bounds for non-ignorable shift. This is the main candidate for a new identification result.
3. **Decision layer:** per-instance tipping points and an abstention rule with a selective-risk guarantee, holding uniformly over Q_Gamma.
4. **Multi-feature extension:** several MNAR features with separate Gamma_j. The joint ambiguity set (rectangular or not) and how hard it is to compute are open. Non-rectangular coupling may make the problem non-LP.

## 6. Risks

- **Reduction risk (main):** under A0 with one level and one feature, the core lemma is the Dorn–Guo/ZSB MSM bound applied to g_a. Reviewers may regard it as a direct corollary. Distinctness then rests on A2 composition, multi-feature structure, and the predictor/abstention guarantees.
- **A0 is strong and untestable.** Missingness that depends on Y (for example, a test is ordered because a clinician suspects the outcome) violates it. Without A0 the problem becomes a joint (X_j, Y) MSM, which overlaps more with outcome-MSM work.
- **Vacuity:** at plausible Gamma values (2–3), intervals may cover the decision threshold for most instances, so abstention rates become unusably high.
- **Calibration of Gamma** is subjective. The shift claim needs a defensible way to set Gamma_dep.
- **Estimation:** g_a and the conditional quantiles must be estimated. Sharpness needs consistent quantile estimation (as in Dorn–Guo), and finite-sample validity needs a bootstrap or conformal layer (ZSB percentile bootstrap; Jin–Ren–Candès).
- **Overlap with Xu & Jiang (ICML 2026)** cannot be ruled out until the full text is read. It may already contain an MNAR or sensitivity variant.
- **Pattern-embedding collapse:** if A2 is dropped (deployment mechanism equal to training), Le Morvan et al. (2021) show that Bayes-optimal prediction under any mechanism is attainable by impute-then-regress or pattern embedding (PENNs, NeuMiss, Bertsimas et al.). MIRAGE then adds nothing beyond reporting the identified Bayes predictor. **The shift component is therefore essential, not optional.**
