# D0 — DICE-CAUSAL estimand specification (Wave 0)

## Setting
Assume an acyclic SCM with DAG G over (X_1..X_p, Y), Y = f_Y(Pa(Y), ε_Y), ε_Y ⟂ Pa(Y) (no hidden confounding of Y with its parents).
m_Y(pa) = E[Y | Pa(Y)=pa] = E[Y | do(Pa(Y)=pa)] under these assumptions (back-door with empty set: parents only receive
no arrows from ε_Y).

## Estimand (direct structural interaction, DSI)
For i, j ∈ Pa(Y), W = Pa(Y) \ {i, j}:
  Δ_ij(a,a',b,b';w) = m_Y(a,b,w) − m_Y(a',b,w) − m_Y(a,b',w) + m_Y(a',b',w).
Scalar summary used for testing: θ_ij = E_w,a,b,a',b'[Δ_ij²] over a declared support region S (product of marginal draws
restricted to S) — equivalent (up to constants) to the squared L2 norm of the pure (i,j) functional-ANOVA component of m_Y
under the product reference measure.
H0_ij: θ_ij = 0  (m_Y additive in (X_i, X_j) given W on S).  H1_ij: θ_ij > 0.
Pairs with i ∉ Pa(Y) or j ∉ Pa(Y) are **not direct** by definition (null of the direct family).

## Relation to other targets
* Reduced-form / predictive interaction (Diamond, Friedman H, V1 DICE with all covariates): interaction of E[Y | X_S] for
  an arbitrary conditioning set S. Equals DSI only if S = Pa(Y) (or S ⊇ Pa(Y) containing no descendants of Y and no
  variable whose inclusion changes m). Differs when (a) a mediator is omitted (transitive interaction appears, D1),
  (b) a descendant/collider of Y is included (spurious interaction can appear), (c) hidden confounding.
* Causal interaction / controlled direct effect interaction (VanderWeele & Robins 2007; VanderWeele 2014 four-way
  decomposition; Egami & Imai 2019 for factorial experiments): **the estimand itself is a known causal concept** — it is the
  interaction contrast of the controlled (all-other-parents-fixed) intervention. D0 therefore does NOT claim a new estimand.

## Identification (explicit assumptions)
A1 acyclic SCM, Y's parents observed; A2 ε_Y ⟂ Pa(Y); A3 positivity on S for (X_i,X_j,W);
A4 graph: either known Pa(Y) (oracle mode) or a set of candidate parent sets from an equivalence class / bootstrap DAG
ensemble (graph-uncertain mode). Under A1–A3 with known Pa(Y), θ_ij is identified from observational data.
With unknown graph, θ_ij is identified only if every DAG in the admissible set gives the same Pa(Y) ∩ {i,j} membership
and the same m_Y-additivity verdict; otherwise the pair is **graph-ambiguous → abstain**.

## Where the contribution must come from (narrowed claim)
Not the estimand. Candidate contributions: (1) a multi-pair discovery procedure for DSI with valid p-values from
cross-fitted ML nuisance and FDR at the pair level; (2) graph-uncertainty propagation with an abstention rule;
(3) the negative result that full-conditioning predictive interaction methods report descendant-induced and
mediator-induced spurious "interactions". Each is a hypothesis until D2–D4.

## Decision
CONTINUE (narrowed: methods/inference contribution, not estimand novelty). Confidence: low–moderate (abstract-level audit,
2 targeted web searches 2026-12-13 found no method combining causal parent sets with FDR-controlled interaction discovery).
