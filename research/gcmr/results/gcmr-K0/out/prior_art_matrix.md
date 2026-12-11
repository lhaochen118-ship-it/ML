# GCMR K0(a): prior-art matrix

Audit date: 2026-12-11. Auditor: coding agent (wave 1). Scope: the five works K0 names (Krijthe & Loog, Farnia & Tse,
LLP-DC, CIC, LLP moment matching). The audit checks one question: does any of them already contain the GCMR claim
"graph-budgeted transported label-group moments -> certified Brier repair of a fixed anchor on an unlabeled target batch"?
This is **not** a full literature review. See "Honest limitations" at the end.

## What was actually read

The texts below were downloaded and converted with `pdftotext`. I read the formulation, method, theorem and discussion sections
myself. I did not rely on abstracts alone except where noted.

| # | Work | Version read | URL actually fetched | Parts read |
|---|------|--------------|----------------------|-----------|
| R1 | Krijthe & Loog, *Projected Estimators for Robust Semi-supervised Classification* | arXiv v1 preprint (25 Feb 2016), 13 pp. The plan cites the journal version (Machine Learning 2017, doi 10.1007/s10994-017-5626-8), which I **did not** read. | https://arxiv.org/pdf/1602.07865 | Sec. 1–7: constraint set (eq. 4), metric (eq. 5–6), Theorem 1 and proof, Sec. 4.2 transduction, Sec. 5 minimax reformulation, Sec. 6 experiments |
| R2 | Farnia & Tse, *A Minimax Approach to Supervised Learning* (NeurIPS 2016) | arXiv v5 (2017), 20 pp. incl. supplement | https://arxiv.org/pdf/1606.02206 | Sec. 1–4 (eq. 4–6, Γ(Q) in eq. 18, Theorem 2 duality, Theorem 3 generalization), Sec. 4.3.3 quadratic loss. Supplement proofs only skimmed. |
| R3 | Gong, Zhang, Liu, Tao, Glymour, Schölkopf, *Domain Adaptation with Conditional Transferable Components* (ICML 2016) | PMLR v48 PDF | https://proceedings.mlr.press/v48/gong16.pdf. The PMC link in the plan (PMC5321138) returned a reCAPTCHA page, so I did not read it. | Sec. 1–3: CIC definition, Theorem 1 (A_CIC linear independence), β(y) prior reweighting, Theorem 2 (violation case ∆1, ∆0 linearly dependent), location-scale CTC |
| R5a | Ma, Li, Li, Guan, *Learning from Label Proportions with Dual-proportion Constraints* (LLP-DC), arXiv 2603.21153 | arXiv v1 (22 Mar 2026), 10 pp. | https://arxiv.org/pdf/2603.21153 | Sec. 1–4: bag/instance losses, min-cost max-flow pseudo-label construction, experimental protocol (random non-overlapping bags) |
| R5b | Ma, Wang, Zhang, Wu, Ishida, Niu, Sugiyama, *Rethinking Learning from Label Proportions via Moment Matching* (LLP-MM, NeurIPS 2026), arXiv 2610.21262 | arXiv (15 Oct 2026), 35 pp. | https://arxiv.org/pdf/2610.21262 | Sec. 1–3.4: structured-bag assumption, PMD view, factorial-moment matching risk (eq. 11–14), Proposition 3.1 (more moment orders ⇒ smaller minimizer set). Appendix experiments only skimmed. |

These items came up only in web-search result lists or as abstracts. I did **not** read them in full, and they are not used as evidence:
LLP via Belief Propagation (Havaldar et al., ICLR 2024, arXiv 2310.08056); Kobayashi et al., LLP with instance-wise consistency
(arXiv 2203.12836), which allows overlapping bags; Busa-Fekete et al., Easy LLP (arXiv 2302.03115); Saket's linear-threshold LLP with
overlapping bags (cited inside those papers); Entropic Projection Alignment (Amoukou et al., arXiv 2605.31250, abstract only);
moment-based DA bounds (Zellinger et al., arXiv 2002.08260); and the partial-identification / statistical-matching works in plan R4
(PMC5423529; Gao et al., AISTATS 2025).

## Claim-level equivalence table

Key: **=** the work contains this element (GCMR must not claim it); **~** a related but different element; **—** absent from the parts read.

| GCMR element | R1 Krijthe & Loog | R2 Farnia & Tse | R3 CIC (Gong et al.) | R5a LLP-DC | R5b LLP-MM |
|---|---|---|---|---|---|
| E1 Projection of a supervised/anchor solution onto a convex set induced by unlabeled data | **=** wsup is projected onto Θ, the set of least-squares solutions for soft labelings yu ∈ [0,1]^Nu (eq. 4–6) | ~ they use a minimax decision rule, not a projection of an anchor | — | — | — |
| E2 Non-degradation of quadratic loss on the observed batch when the true labels lie in the set (projection inequality) | **=** Theorem 1 (labeled+unlabeled), Sec. 4.2 (unlabeled-only, transductive) | — | — | — | — |
| E3 Minimax-regret form min_p max_{y∈C}[R(p,y) − R(b,y)] | **=** Sec. 5 rewrites the projection as exactly this regret minimax over yu ∈ [0,1]^Nu | ~ minimax of **absolute** risk max_{P∈Γ} E L, not regret vs an anchor | — | — | — |
| E4 Set built from **label-moment** constraints (box around estimated moments) with P_X fixed to the observed marginal | — (constraint set is the full cube; no moment constraints) | **=** structurally: Γ(Q) fixes P_X = Q_X and boxes the cross-moments ‖E_P[θ_i(Y)X] − E_Q[θ_i(Y)X]‖ ≤ ε_i (eq. 18). The moments come from the **same** labeled sample, not transported from a source domain to an unlabeled target batch. | ~ matches P^T(X^ci) to the reweighted source P^S(X^ci\|Y)·P^new(Y) via MMD; the target prior is re-estimated | ~ exact bag proportions per **non-overlapping** bag | ~ exact bag proportions (plus higher-order factorial moments) per bag |
| E5 Moments **transported** from a labeled source calibration set to an unlabeled target batch under a stated joint label-group moment assumption with drift budget d | — (same-distribution SSL) | — (no shift) | ~ the transfer assumption is conditional invariance of P(X^ci\|Y) (stronger in one way: full conditional). It is not a budgeted joint label-group moment. | — (proportions are observed for the training bags themselves) | — (same) |
| E6 Simultaneous finite-sample (Hoeffding + union) bands on the moments, used to build the feasible set | — | ~ an ε uncertainty is treated as regularization, with Theorem 3 generalization. Not a simultaneous band defining a feasible set for a target batch. | — | — | — |
| E7 Groups from **two overlapping partitions** (bipartite cell graph); rank/nullity, bridge-identified masses, cycle ambiguity | — | — | — | ~ uses a flow graph, but it is an instance→label assignment network for **hard pseudo-labels within one bag**. Bags are disjoint, so there is no two-partition cell graph. | — (bags disjoint; no graph) |
| E8 Mass-width statistic W and **budgeted selection of one witness pair** among ≤4 pre-registered candidates (width first, then certificate) | — | — | — | — | ~ Prop. 3.1: more moment orders ⇒ a smaller solution set. This is analogous to the GCMR "all-moments ceiling" fact (I05), not to budgeted selection. |
| E9 Numerical LP certificate (dual-feasible lower bound) of realized-Brier improvement; accept or fall back | — (guarantee is analytic only) | — | — | — | — |
| E10 Explicit invisible-violation counterexample (label flip) and fallback when infeasible | ~ Sec. 4.3 discusses when the projection changes nothing | — | **=**-like: Theorem 2 discusses violation of A_CIC (∆1, ∆0 linearly dependent) where the bound fails | — | — |
| E11 Brier max-entropy comparator | — | **=** the max-conditional-entropy rule for squared loss (eq. 6, Sec. 4.3.3) is the source of the GCMR "max_entropy_brier" baseline | — | — | — |

## Reading of the table

* **Not novel. GCMR must not claim these:** E1–E3, the projection, its non-degradation theorem and its minimax-regret
  interpretation, are in R1. GCMR's "certified gain ≥ distance²" is the same Hilbert-projection argument applied to cell
  masses instead of regression parameters. E4, a moment-box uncertainty set with P_X fixed, is in R2 for absolute risk.
  E11 is R2's rule. LLP (R5a, R5b) already learns from group-level label proportions, uses flow algorithms (R5a), and
  shows that more moment information gives a tighter solution set (R5b, Prop. 3.1).
* **Combination not found in the five works read:** (i) label-group moments **transported** from a source calibration
  sample to an **unlabeled target batch**, with simultaneous bands and a drift budget (E5+E6). (ii) Using **two overlapping
  partitions**, whose bipartite support graph (rank, bridges, cycles) determines how identified the target label masses are
  (E7). (iii) **Budgeted selection of the witness pair by mass width** (E8). (iv) An LP **dual-certified** realized-Brier
  improvement over a fixed anchor, with fallback (E9).
* **Equivalence verdict:** no single work read here is fully equivalent to GCMR-G. Every **component** except E7–E8 has
  close prior art. The only candidate contribution is therefore the graph-aware budgeted witness selection (E7–E8)
  together with the transported-moment certificate setting (E5, E6, E9). The graph facts themselves are standard
  flow and transportation-polytope facts (plan R4), so they are not novel. Whether the selection rule adds value
  beyond max-certificate-only selection is an empirical question for K2 (H06). It is not settled by this audit.

## Honest limitations

1. I read only 5 works, plus two web searches. The absence of E5–E9 in these works is **weak evidence** of a gap, not proof.
   The plan's own R4 (partial identification, statistical matching; Gao et al. 2025) and the overlapping-bag LLP line
   (Saket; Kobayashi et al.) are the most likely places to find E7-type results. I did not read them. K7 must do this.
2. For R1, I read the 2016 arXiv preprint, not the 2017 Machine Learning journal version, which may contain extensions
   (e.g. other losses, multiple projections). For R2, I only skimmed the supplement.
3. For R3, the PMC full text was blocked by reCAPTCHA. I read the PMLR PDF instead, and the supplementary proofs were not read.
4. The WebFetch summarizer could not read the PDFs directly. All statements above come from my own reading of the
   `pdftotext` output of the PDFs fetched at the URLs listed.
5. No claim of acceptance or publication-level novelty follows from this matrix (H12/H15 remain unverified until K2/K7).
