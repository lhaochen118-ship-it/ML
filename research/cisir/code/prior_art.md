# CISIR J0 (a) — prior-art audit

Date: 2026-12-11. Auditor: coding agent (web search + fetch tools). Scope: the closest
structured varying-coefficient / union-dictionary / context-specific interaction models named in
`spec/RESEARCH_MASTER_PLAN.md` §01 and §11, plus the closest neighbours found while auditing
(library best-basis selection with complexity penalties, pliable lasso, glinternet).

**Honesty rule.** "Full text read" means the PDF text was retrieved and the method sections were
read (model, objective/penalty, selection rule). "Abstract/landing page only" means only the
publisher/arXiv landing page or a search-engine summary was seen. Nothing below claims more.

## 1. What CISIR is (the object being compared)

For a regression with features x ∈ R^p and an observed categorical context c ∈ {0..G−1}:
1. per pair (i,j) and context g, the conditional moment M_ij,g = (1/n) Σ_{c_t=g} r_t x_ti x_tj;
2. a fixed *library* of context bases (Walsh/Hadamard contrasts orthonormalised under π, local
   one-hot e_g/√π_g; pooled = Walsh column 0);
3. per pair, choose the basis b and the number k of largest-magnitude coefficients of M_ij B_b by
   an MDL-type gain Σ_top-k u² − 2v[log P + log |library| + log C(q,k) + k] (v = robust null
   moment variance);
4. (J2) discovery/calibration split; within-context permutation max-T statistic over the full
   pair × basis × k search for familywise control; ridge refit of the selected atoms
   x_i x_j B_b(c,k).

So CISIR = (varying-coefficient pairwise-interaction model with categorical modifier)
∘ (per-coefficient-vector best-basis selection from a library with a complexity penalty)
∘ (Westfall–Young-type max-T permutation calibration).

## 2. Sources and what was actually read

| # | Source | URL | Access |
|---|---|---|---|
| S1 | Tibshirani & Friedman, *A Pliable Lasso* (arXiv:1712.00484v4, JCGS 2020) | https://arxiv.org/abs/1712.00484 (PDF https://arxiv.org/pdf/1712.00484) | **Full text read** (§1, model eq. (2)–(5), related work §1.1) |
| S2 | Saito, *Simultaneous noise suppression and signal compression using a library of orthonormal bases and the MDL criterion* (1994) | https://www.math.ucdavis.edu/~saito/publications/saito_snssc_spie.pdf | **Full text read** (§2–4: library, MDL codelength (4.1), top-k thresholding (4.8)) |
| S3 | Lim & Hastie, *Learning interactions via hierarchical group-lasso regularization* (JCGS 2015; glinternet) | https://hastie.su.domains/Papers/glinternet.pdf ; https://arxiv.org/abs/1308.2719 | **Full text read** for §3.4–3.5 (categorical×continuous parameterisation X∗[1 Z], group lasso) and §4 (screening) |
| S4 | Krim, Tucker, Mallat & Donoho, *On denoising and best signal representation* (IEEE TIT 1999) | https://www.di.ens.fr/~mallat/papiers/MallatKrim99.pdf | **Full text partially read** (introduction: risk-based best-basis search over libraries; attribution to Donoho–Johnstone 1994) |
| S5 | Borgonovo, Plischke & Rabitti, *Interactions and computer experiments* (SJS 49, 2022), doi 10.1111/sjos.12560 | https://iris.unibocconi.it/retrieve/57b7477e-95fe-4b68-aa72-dfb8b338559f/Scandinavian%20J%20Statistics%20-%202021%20-%20Borgonovo%20-%20Interactions%20and%20computer%20experiments.pdf | **Abstract + first pages read** (Wiley page returned HTTP 403; open-access copy used) |
| S6 | Thanei, Meinshausen & Shah, *The xyz algorithm for fast interaction search* (JMLR 19, 2018) | https://jmlr.csail.mit.edu/papers/v19/16-515.html | Abstract/landing page only |
| S7 | Bach, *High-dimensional non-linear variable selection through hierarchical kernel learning* | https://arxiv.org/abs/0909.0844 | Abstract only |
| S8 | Agrawal et al., *The Kernel Interaction Trick* (ICML 2019) | https://proceedings.mlr.press/v97/agrawal19a.html | Abstract only |
| S9 | Agrawal & Broderick, *The SKIM-FA kernel* (JMLR 24, 2023) | https://www.jmlr.org/papers/v24/21-1403.html | Abstract only |
| S10 | Zhou et al., *BOLT-SSI* (arXiv:1902.03525; Statistica Sinica 33, 2023) | https://arxiv.org/abs/1902.03525 | Abstract only |
| S11 | Xiong & Pan (2021), *Interaction screening for high-dimensional heterogeneous data via robust hybrid metrics*, Stat Med, doi 10.1002/sim.9204 | (Wiley 403); search-engine summaries of https://www.bohrium.com/paper-details/interaction-screening-for-high-dimensional-heterogeneous-data-via-robust-hybrid-metrics/811795544975343618-8526 | **Not read** (only third-party summary) |
| S12 | Davoudabadi et al., *A Sparse-Group Pliable Lasso* (arXiv:2608.21665, Aug 2026) | https://arxiv.org/abs/2608.21665 | Abstract only |
| S13 | Donoho & Johnstone, *Ideal denoising in an orthonormal basis chosen from a library of bases*, C. R. Acad. Sci. Paris 319 (1994) | (no accessible full text found) | **Not read** — known only through S4's citation and index pages |
| S14 | Coifman & Wickerhauser, *Entropy-based algorithms for best basis selection*, IEEE TIT 38 (1992) | index page https://profiles.wustl.edu/en/publications/entropy-based-algorithms-for-best-basis-selection/ | **Not read** (bibliographic metadata only) |

Not consulted at all (named for completeness, no claims made): Hastie & Tibshirani (1993)
varying-coefficient models (cited inside S1); Westfall & Young (1993) max-T resampling; Bien,
Taylor & Tibshirani (2013) hierarchical lasso; Pham & Pagh TensorSketch and its 2026 follow-up
(scalability backlog only).

## 3. Mechanism-level equivalence table

| Component of CISIR | Closest prior art (read) | Same? | Difference that remains |
|---|---|---|---|
| Interaction coefficient varying with an observed modifier: y ≈ Σ x_i x_j a_ij(c) | S1 pliable lasso: ŷ = β0 + Zθ0 + Σ_j X_j(β_j + Zθ_j); with X_j := x_i x_j and Z := one-hot(c) this *is* a pairwise varying-coefficient model; S3 glinternet: categorical×continuous interaction X∗[1 Z] | **Model class equivalent** (S1 with pair products as predictors; S3 with c × (x_i x_j) as an interaction of a categorical with a constructed continuous variable) | S1/S3 penalise the context coefficients with (group) lasso in one fixed (one-hot/linear-in-Z) parameterisation; neither selects a *different* context basis per interaction; S1 requires the main effect β_j for hierarchy (CISIR targets cancelled interactions whose pooled effect is 0, which S1's hierarchy (3) would exclude); S3 has no three-way (c × x_i × x_j) term natively |
| Per-pair choice of basis from a library + keep top-k coefficients, penalised by a description length | S2 Saito: library of orthonormal bases (incl. Haar-Walsh and the standard (Dirac) basis), choose basis m and k largest coefficients by MDL (eq. 4.1–4.9); S4/S13 risk-based best basis from a library (Donoho–Johnstone) | **Algorithmically equivalent** for one coefficient vector: CISIR's step 3 is library best-basis + top-k thresholding with a complexity penalty (CISIR's penalty includes log C(q,k), a subset code, and log |library|) | S2/S4 operate on one observed signal with white Gaussian noise; CISIR applies it to P = p(p−1)/2 *estimated* moment vectors, jointly with pair selection (log P term), under a calibration step. No source read applies library best-basis selection to context-indexed interaction coefficients |
| Union-dictionary sparse regression | Basis pursuit / EN over a union of bases (general knowledge; EN implemented as J3 control); S1/S12 sparse-group penalties | Control, not claimed | J3 tests whether per-pair library selection beats EN on the union dictionary at matched budget (H8) |
| Group lasso across context coefficients per pair | S3 (group lasso with indicator matrices), S1 (overlapping groups) | **Equivalent** to the J3 group-lasso control | — (it is a baseline) |
| Exhaustive pair scan by moments | S6 xyz (closest-pair search), S10 BOLT-SSI (O(p²n) SSI screen + discretised fast version) | Different goal | CISIR makes no sub-quadratic claim; it scans pairs exactly (spec §01) |
| Max-T within-context permutation for FWER over the full search incl. basis choice | Westfall–Young max-T (not read here; standard) | Standard tool | Calibrating *over basis selection* is an application detail, not a new method |
| Cancellation / sign reversal of interactions across regions | S5 (local vs global interactions, sign of finite-scale interactions, "scale of analysis is essential") | Phenomenon known | Spec §01 already states sign reversal is not a discovery |

## 4. Verdict

* **Exact equivalent found: no** — among the sources actually read, none combines (i) pairwise
  interactions whose coefficients vary over an observed categorical context with (ii) a per-
  interaction choice of context basis from a library with a description-length penalty and
  (iii) permutation calibration over that whole search. This is a statement about the sources
  read, not a proof of absence: S11, S13, S14 and the kernel methods S7–S9 were not read in full.
* **However, every component has a direct precedent**: model class ≈ pliable lasso / glinternet
  (S1, S3); per-vector library best-basis + top-k + MDL ≈ Saito 1994 (S2) and the Donoho–Johnstone
  line (S4, S13); calibration = Westfall–Young max-T. CISIR must therefore be presented as a
  *composition* whose value is empirical, not as a new algorithmic principle. Any oracle-type
  theorem (J7, H15) must be checked against Donoho–Johnstone's library-selection oracle inequality
  before being claimed (that full text could not be accessed here).
* **Distinct testable claim** (what survives): *at a matched term budget, choosing the context
  basis separately for each interaction (library best-basis on context-indexed moments, max-T
  calibrated) gives ≥10% lower excess MSE than the best single fixed basis and does not lose to
  elastic net on the union dictionary or to pair-wise group lasso (the pliable-lasso/glinternet-type
  parameterisation) in mixed-structure regimes, without >10% loss in single-structure regimes.*
  This is exactly J3's gate (H7–H9); if the union-dictionary EN matches CISIR, H8 is falsified
  and the remaining contribution would be interpretability (one basis label per interaction) only.

## 5. Limitations of this audit
* Wiley (S5 publisher page, S11) returned HTTP 403; S5 was read from an open-access copy, S11 not at all.
* No code repositories were inspected (xyz R package, glinternet CRAN package, pliable lasso
  `pliable` R package were not downloaded); equivalences are at the level of the papers' equations.
* Kernel methods S7–S9 were judged from abstracts only (they target scalable interaction
  discovery; none of the abstracts mentions context-varying coefficients or basis choice).
* Search coverage: web searches for combinations of "varying coefficient", "pairwise interaction",
  "categorical context/modifier", "Walsh/Hadamard contrast", "per-interaction basis/dictionary
  selection", "permutation familywise" returned no closer match (search-engine results, 2026-12-11).
