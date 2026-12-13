# MF0: Prior-art audit for factorised (indicator-independent) Gamma-MNAR bounds

**Status:** COMPLETED (literature only, no simulation).
**Gate: NO_GO.** The model can be reopened only through the narrow analytic question in Section 3, and then only under the kill criteria in Section 5.

References use the IDs in `MF0_prior_art_matrix.csv`. M0 rows such as Zhou–Balakrishnan–Lipton 2023 still apply.

## 1. The idea being audited
- Discrete full data v = (X1, X2, Y). X1 is always observed.
- Missingness indicators are conditionally independent given v: π(r|v) = π_X2(r_X2|v)·π_Y(r_Y|v).
- Each indicator's selection odds are Γ-bounded across values of the unobserved variable within an observed cell.
- So ρ_none = ρ_noX2·ρ_noY. This product creates a bilinear coupling across patterns.
- Results so far:
  - Linear targets (E[Y], deployment risk of a fixed rule under a known mask policy) give a nonconvex bilinear program.
  - A McCormick LP gives an outer bound. Multistart local search gives an inner bound.
  - The bounds are strictly tighter than the pattern-level relaxation: width ratio about 0.83–0.955 (M1 addendum).

## 2. What is not new (each piece already in the literature)
| Ingredient | Already present in |
|---|---|
| Missingness indicators conditionally independent given the full data (m-DAG with V→R edges and no R–R edges) | Mohan–Pearl–Tian 2013 / Mohan–Pearl 2021 (F8). Malinsky et al. 2022 call the "no R–R edge" model a known submodel (F6). Li et al. 2023's "strict self-censoring" is a special case (F5) |
| Selection odds of a multi-missing pattern = product of itemwise odds | Li et al. 2023: OR(y,r\|x) = ∏ Γ_i(x,y_i)^(1−r_i) (F5). Log-linear odds-ratio parameterisation of p(R\|L) in which "no interaction" means a product (F6) |
| Self-censoring makes the full law non-identified, so bounds or sensitivity analysis are needed | Nabi–Bhattacharya–Shpitser 2020 (F9) |
| Γ-bounded selection odds and their sharp closed-form bounds | Zhao–Small–Bhattacharya 2019; Dorn–Guo 2023 (F12). M1 showed pattern-level Γ separates exactly into these |
| Discrete partial identification with DAG restrictions + polynomial constraints, posed as a polynomial program with anytime-valid outer bounds (dual relaxation, spatial B&B) | Duarte et al. JASA 2024 / autobounds (F1). Zhang–Tian–Bareinboim 2022 (F13). Applied use: Cooper et al. 2025 (F4) |
| "Anchored odds bounds give an LP; unanchored odds bounds or products of latent laws give a bilinear program, solved by McCormick envelopes + branch-and-bound", plus a criterion for when one LP is sharp | Bellot, arXiv 2611.33950 (Nov 2026) (F2), for confounding graphs |
| A tighter set after adding the CI restriction | Automatic: adding a constraint can only shrink the identified set, and strict shrinkage is generic. Not a finding in itself |
| Deployment / mask-policy shift | Changes only the linear objective (M1 Lemma). No new structure. Shift literature: F17–F19, M0 R11/R12 |

**Conclusion.** The factorised Γ-MNAR bound is a direct special case of the discrete polynomial-programming partial-identification framework (F1, F13):
- The model is an m-DAG with no R–R edges.
- Each per-indicator Γ constraint, written as q(v,noX2)·q(v',full) ≤ Γ·q(v',noX2)·q(v,full), is a bilinear polynomial inequality.
- The CI restriction is the bilinear equality q(v,none)·q(v,full) = q(v,noX2)·q(v,noY).

Our McCormick LP is a textbook relaxation, and the same relaxation is used inside the spatial B&B of these solvers (F1 uses dual envelopes; F2 uses McCormick explicitly). The anchored/unanchored dichotomy in F2 is the same mechanism that explains our M1 result:
- Pattern-level Γ is anchored on the observed P(full,v), so it is linear and separable.
- Factorised Γ makes a product of two free odds functions, so it is bilinear.

## 3. Narrowest defensible gap (weak)
I found no paper that does all four of the following:
- (a) studies missing-data m-graphs with self-censoring and **no** R–R edges;
- (b) puts **MSM-type Γ bounds** on each indicator's selection odds, rather than point-identifying via completeness (F5) or no-self-censoring (F6, F7), and rather than a "share of violators" sensitivity parameter (F3, F4);
- (c) derives **sharp** bounds for linear functionals (E[Y], deployment risk under a mask policy);
- (d) characterises them **analytically**, e.g. proving that the optimum has a threshold or vertex structure that reduces the bilinear program to a finite enumeration of LPs or to a closed form (the analogue of Dorn–Guo for the factorised case).

Only (d) could carry a paper. Pieces (a)–(c) without (d) amount to "write the model into autobounds/SCIP and report the numbers", which is not a methodological contribution.

The expected payoff is also small:
- the tightening is 5–17% of width (M1);
- it is bought with an untestable-looking indicator-independence assumption that practitioners would rarely defend (missingness of a lab value and of a label often share a cause such as loss to follow-up);
- it is fragile: any R–R dependence breaks the product.

## 4. Closest competitors (ranked)
1. **F1 Duarte et al. 2024 (autobounds).** A general solver that covers the model in principle. Distinction is only that Γ-odds constraints are not part of the documented API or examples (their sensitivity device is removing or relaxing assumptions); the theory covers them.
2. **F2 Bellot 2026.** The same anchored-vs-unanchored odds and bilinear/McCormick B&B analysis, plus an LP-sharpness criterion, in confounding graphs. Distinction is only that it does not cover missing-data m-graphs.
3. **F5 Li et al. 2023.** Product-of-itemwise-odds factorisation for multivariate nonmonotone MNAR with self-censoring. Its route is point identification.
4. **F6 Malinsky et al. 2022.** Odds-ratio parameterisation; names the no-R–R-edge submodel.
5. **F12 Zhao–Small–Bhattacharya / Dorn–Guo.** Per-indicator Γ machinery.

## 5. Pre-registered kill criteria for a possible MF1
MF1 would be optional and run only if the user explicitly reopens. It would be an exact CPU toy with binary (X1, X2, Y), the M1 instances, and Γ ∈ {2, 4, 8, 16}.

- **K1 (subsumption by generic global optimisation).** A generic global solver certifies the sharp bounds to within 1e-6 on every M1 instance in under 60 s each:
  - either an exact spatial B&B (e.g. SCIP, Gurobi nonconvex, or our own McCormick B&B);
  - or autobounds with the CI and Γ constraints, if its API allows custom polynomial constraints.
  - If this holds **and** K3 finds no analytic structure, then NO_GO is final: the contribution reduces to "use F1/F2".
- **K2 (practical irrelevance).** The median sharp width ratio (factorised / pattern-level) is ≥ 0.90 at all Γ, or ≥ 0.95 for the deployment-risk target.
- **K3 (no analytic structure).** Among the global optima, fewer than 95% of instances have ρ_X2 and ρ_Y at threshold (two-level {1/Γ, Γ}-type) configurations. Or a finite enumeration of threshold configurations, each solved as an LP, fails to reproduce the certified global optimum within 1e-6.
  - If this triggers, no Dorn–Guo-style closed form exists, and the gap in Section 3(d) is empty.
- **K4 (LP-reducibility).** The sharp bound equals a single LP, e.g. McCormick outer = global optimum on ≥ 95% of instances, or an F2-style lifting to joint response types makes it linear.
  - Then the problem is "secretly linear", a special case of F2's criterion, and not novel.
- **K5 (fragility).** Allow a bounded R_X2–R_Y conditional odds ratio Δ ∈ [1/δ, δ] instead of exact independence. If at δ = 1.25 the bounds lose more than 50% of the factorised improvement (bound-width reduction relative to the pattern-level bound), the assumption is too fragile to be useful.
- **K6 (prior-art late check).** The F5 Biometrics version or its supplement, Bellot's appendices on sensitivity models (F2), or a Shpitser/Nabi/Bhattacharya-group paper already gives Γ-type bounds for self-censoring m-graphs without R–R edges.

**Continue rule.** MF1 earns CONTINUE only if K3 does **not** trigger (an exact threshold/enumeration characterisation holds) **and** K2 and K5 do not trigger. In that case the publishable claim would be: "sharp closed-form/finite-enumeration bounds for factorised MSM missingness, with a valid relaxation guarantee".

## 6. Open checks (not verified here)
- F5: I did not see the sensitivity-analysis section in the arXiv v2 text. Check the Biometrics version and supplement for a set-valued (bounds) sensitivity analysis.
- F1/autobounds: whether the current API (`Bounder`, `causalProblem`, `add_assumption`) accepts arbitrary polynomial inequalities such as Γ-odds constraints.
  - The README documents only linear symbolic constraints.
  - The `examples/paper_discrete.py` joint-missingness example includes an R_X→R_Y edge.
  - The GitHub repo was not reachable from this session's API.
- F2: I read only the HTML main text and appendices A–D; there was no missing-data passage. Check whether `partialid` can encode R nodes and NA-coarsened observations.
- F3: abstract only.
- Daly-Grafstein 2026, *Canadian Journal of Statistics* (cjs.70037, "Partial identification with categorical data and nonignorable missing outcomes"): seen only in a search snippet (403 on fetch). Probably single outcome with an IV, but unverified, so not in the matrix.
- F20 (Suen & Chen 2026): unverified whether its sensitivity analysis is set-valued.

## Independent citation check (second pass, separate fetch)
- **F1** Duarte et al. is confirmed at arXiv 2109.13471.
  - Title and authors match.
  - The abstract says causal questions with discrete data "reduce to polynomial programming problems", solved with dual relaxation and spatial branch-and-bound.
  - Its simulations include selection and nonresponse.
- **F3** Duarte 2026 (arXiv 2611.02239) is confirmed. It is a sensitivity framework via polynomial programs.
- **F5** Li, Miao, Shpitser & Tchetgen Tchetgen (arXiv 2207.08535) is confirmed: title, authors, and the itemwise product form of the odds ratio (eq. 6).
  - The Biometrics 2023 venue was **not** confirmed in the second pass.
- **F2** Bellot (arXiv 2611.33950) is confirmed: title, single author, date, a graphical criterion for when sharp bounds are a single LP, and the `partialid` package.
  - The abstract does **not** mention McCormick envelopes or branch-and-bound.
  - Those details come only from the first pass's full-text reading and are **not independently confirmed**.
- **Effect on the decision:** none. The NO_GO does not depend on F2. F1 alone covers the factorised model as a discrete polynomial program solved by spatial B&B, and F5 already has the product-of-itemwise-odds structure.
  - F2 is downgraded to "supporting, details unverified".
