# M0 — MIRAGE-MNAR gap statement (V2.0)

Evidence already in this repo (research_v1): the V1 MIRAGE method (Tan-style Γ odds bound on a missing covariate,
Charnes–Cooper LP, composite train/deploy two-mechanism bounds = a missingness-**policy-shift** uncertainty set)
was taken through M1–M4. M1/M2 were technically correct (coverage 0.976–0.991), but M3 FAILED (no advantage, bank
concept drift) and the locked M4 FAILED (interval-width abstention lost 0/6 to confidence-matched LightGBM-NaN
abstention, also worse than MICE).

Prior art (V2.0 list + search 2026-12-13): PENNs (JRSSB 2026) finite-sample risk under arbitrary missingness;
Chen, Simchi-Levi & Xiong 2026 weak-shadow LP — **sharp MNAR bounds via a pair of LPs**, 75–83% narrower intervals;
Rockenschaub 2024 and Zhou et al. 2023 missingness shift; Catoire et al. 2026 prediction targets under MNAR.

The proposed V2 gap "joint MNAR + policy shift + decision-focused risk" is partly what V1 already built (policy shift via
composite mechanisms) and it failed empirically; the LP machinery is a re-expression of the weak-shadow / Γ-sensitivity
LP family.

Decision: **NO_GO** (moderate–high confidence). M1, M2 SKIPPED_BY_GATE.
Owner-requested exploratory follow-up (not a gate override, labelled MX1): test the one V1 lesson that could change the
conclusion — abstain when the bound interval **crosses the decision threshold** (instead of by width), against
conformal (split-conformal set size) and selective-classification baselines at matched coverage.
