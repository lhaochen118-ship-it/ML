# GCMR K7: theory notes and contribution matrix

Written by the coding agent (wave 2), 2026-12-11. These are proof notes under stated assumptions, not a publication
claim. Every computational claim below is checked numerically by `k7_theory.py` (out/theory_checks.json); a check that
fails turns the K7-theory gate to FAIL. Notation follows the plan (§03–§05): target batch of n cells/samples with
weights w_i > 0, Σ w_i = 1; anchor b ∈ [0,1]^n; label vector y ∈ {0,1}^n (soft labels z ∈ [0,1]^n allowed);
realized Brier R(p, y) = Σ_i w_i (p_i − y_i)²; groups g ∈ F (a fixed, pre-registered family, |F| = K, M = 2K moments).

## T0. Setting and the event E

Moments: m⁺_g(z) = Σ_i w_i g_i z_i, m⁻_g(z) = Σ_i w_i g_i (1 − z_i). Source calibration estimates μ̂_g1, μ̂_g0.
Assumption A (budget d): |E_t[1{Y=c} g] − E_s[1{Y=c} g]| ≤ d_gc. With radius r_gc = d_gc + e_s + e_t,
e = sqrt(log(4M/δ)/(2n)), Hoeffding + a union bound over the 2M variables gives P(E) ≥ 1 − δ for

  E = { |m⁺_g(y) − μ̂_g1| ≤ r_g1 and |m⁻_g(y) − μ̂_g0| ≤ r_g0 for every g ∈ F }.

On E, y ∈ C_S := {z ∈ [0,1]^n : the moment constraints of every g ∈ S hold} for **every** S ⊆ F simultaneously, because
C_F ⊆ C_S. Under IID sampling inside each domain only; under cluster/time dependence E has no such probability.

## T1. Certificate (recap; not novel: Krijthe & Loog 2016/2017, R1)

For closed convex C and p* = Π_C(b) (w-weighted projection), for every z ∈ C:
R(b, z) − R(p*, z) = ‖b − p*‖²_w + 2⟨b − p*, p* − z⟩_w ≥ ‖b − p*‖²_w, since ⟨b − p*, z − p*⟩_w ≤ 0.
Moreover min_p max_{z∈C} [R(p, z) − R(b, z)] = −‖b − p*‖²_w (the adversary z = p* gives the lower bound; p* attains it).
Hence on E, realized gain ≥ ‖b − p*‖²_w. With soft-label linearization R(p, z) = Σ w(p² + z(1 − 2p)), the
certificate of an arbitrary candidate p is the LP L(p) = min_{z∈C} Σ w(b² − p²) + 2 Σ w z (p − b), and any dual-feasible
y ≥ 0 gives a rigorous lower bound (weak duality): this is what `gcmr_core.certificate` reports (minus 1e-12).
Status: proved; numerically verified in K1 (no violation over 100 random problems + replay) and K2–K6 (violation
column). **Not a contribution.**

## T2. Certificate under data-dependent selection (the part GCMR needs)

Claim. Let Ŝ = Ŝ(X_t, b, μ̂) ⊆ F be any selection rule that uses target features, the anchor and source moments but
not y (graph-aware min-width, max-certificate, random, fixed, all-moments). Let p̂ = Π_{C_Ŝ}(b) if its dual certificate
L̂ > accept_tol, else p̂ = b. Then P(R(b, y) − R(p̂, y) ≥ L̂ · 1{accepted}) ≥ 1 − δ, with bands built for the **whole**
family F (M = 2|F|).

Proof. On E (probability ≥ 1 − δ, T0) y ∈ C_S for all S ⊆ F, in particular for the realized Ŝ, whatever its
dependence on the data. T1 applied to C_Ŝ gives the gain bound deterministically on E. No selective-inference correction
is needed because the union bound already covers every subset; the price is the radius of the full family (log(4M/δ)),
which is why K2/K4 give every graph comparator the same M = 24/32 bands. □

Caveat (counterexample, checked numerically). If the selected subset uses its **own** smaller family radius
(M_S < M) while S is chosen after looking at the data, coverage is no longer guaranteed: the 1 − δ statement holds only
for a subset fixed in advance. The K3 baselines (one-view, prior-only) use their own family because they are
separate pre-registered procedures, not data-selected subsets.

## T3. Cut uncertainty (bridge theorem) and cycle ambiguity (standard flow facts; not novel)

Two partitions h1, h2 give a bipartite support graph H (vertices = bins, edges = non-empty cells e = (a, b)). With the
signed incidence B, exact margins give B q = m. Rank(B) = V − k (k components) and nullity = E − V + k (leaf elimination
on a spanning forest + one dependency per component). Hence: (i) forest ⇒ q identified; (ii) a cycle gives a
null-space direction, but ambiguity needs capacity slack (0 < q_e < w_e on the cycle): "cycle ⇒ ambiguous" is false
in general (K2 counted 32 capacity-binding cases).

Bridge bound. Let e be a bridge whose removal splits a component into S and S̄. Summing the positive-moment
constraints over the vertices of S (each cell of S except e is counted once from each side of the bipartition with
opposite signs in B) gives q_e = ±(Σ_{v∈S} σ_v m_v) — the flow across the cut. With |m_v − m̂_v| ≤ r_v and the band
interval [L_v, U_v] of width ≤ 2 r_v, the width of q_e over C is at most Σ_{v∈S}(U_v − L_v) (≤ 2 Σ_S r_v), likewise
for S̄, and at most w_e; hence width(q_e) ≤ min(Σ_S (U_v − L_v), Σ_S̄ (U_v − L_v), w_e). Exact margins ⇒ width 0.
Checked in K1 (100 random graphs) and K2 (168 bridges, max excess 4e-17) and again in `k7_theory.py`.
These are partial-identification facts of the transportation polytope (plan R4; Gao et al., AISTATS 2025, multi-marginal
OT partial identification — abstract only read here). **Not a contribution.**

## T4. Impossibility

If C = [0,1]^n (no moment information) then for every p ≠ b there is a z ∈ C (z_i = 1 if p_i < b_i, 0 if p_i > b_i)
with R(p, z) > R(b, z); hence no p ≠ b has a positive certificate and the projection returns b. More generally a
positive certificate is possible only if C excludes such a z: information must come from the moments. A label flip
that preserves P(X_t) and keeps y in C̃ (a set built from wrong source moments) cannot be detected from X_t alone (H10,
K3 assumption_failure.csv). Proof: L(p) ≤ R(b, z) − R(p, z) < 0 at that z. □  Checked numerically in K1 and here.

## T5. All-moments dominance and counterexamples

Same bands: C_F ⊆ C_S ⇒ ‖b − Π_{C_F} b‖ ≥ ‖b − Π_{C_S} b‖ (projection distance onto a subset of a convex set is not
smaller) ⇒ projection certificate(all) ≥ certificate(S); and every edge-mass interval over C_F is inside the one over
C_S ⇒ W_all ≤ W_S. So under common family-wise bands "all-moments dominates every subset" on both the certificate and
the width, and a budgeted subset can at best tie the ceiling (K2: max subset − all certificate excess reported).
The dominance is **not** universal; counterexamples searched in `k7_theory.py`:
  (a) own-family radii (a subset uses a smaller M): the subset certificate can exceed the all-moments certificate;
  (b) realized gain (not certificate): a subset can realize more Brier gain than all-moments on the same batch;
  (c) C_F empty (misspecified bands) while C_S ≠ ∅: all-moments falls back to b (certificate 0) and the subset does not.
Consequence for the contribution: a moment *budget* only has value when moments are costly or when (a)/(c) apply;
with free moments and common bands the all-moments ceiling is never beaten on certificate or width. GCMR-G's claimed
value must therefore be "near-ceiling under a budget", not "better than all moments".

## T6. Exact-equivalence checks against prior art

* **LLP (R5a/R5b, Havaldar et al. 2024, Kobayashi et al. 2022).** With one partition (disjoint bags), exact
  proportions (r = 0) and constant-in-bag anchor, GCMR's projection equals the per-bag additive water-filling
  p_i = clip(b_i + λ_bag, 0, 1) with λ_bag fixed by the bag proportion — the squared-loss "proportion matching" of a
  fixed classifier on a bag. Checked numerically (bisection reference). So **one-view GCMR = post-hoc LLP proportion
  projection** (no novelty). Differences in the two-partition case: groups overlap (every cell is in one row bag and
  one column bag), LLP learns a classifier from many training bags with known proportions, whereas GCMR repairs one
  unlabeled target batch with transported, band-limited proportions and certifies the realized gain. Reading notes:
  Kobayashi et al. (arXiv 2203.12836, read sec. 1–2): "overlap" there means label **multisets**, not overlapping bags
  (the K0 note listing it as overlapping-bag LLP was inaccurate). Havaldar et al. (ICLR 2024, read sec. 1–3): the
  Gibbs/BP formulation could accommodate overlapping bags but all experiments use disjoint bags; no certificate, no
  transport, no witness selection. Saket's overlapping-bag LLP was not read (open risk).
* **Safe SSL (Krijthe & Loog, R1).** Their constraint set is the cube of all soft labelings: by T4 the GCMR projection
  with an empty family is b itself (checked). GCMR = their projection/regret argument applied to a moment-restricted
  label set; the restriction is the only new ingredient, and it is supplied by Assumption A, not by the method.
* **DRO (Farnia & Tse, R2).** Risk-DRO min_p max_{z∈C} R(p, z) has the saddle point p = z* = argmax_{z∈C} Σ w z(1 − z)
  = Π_C(1/2) (Brier max-entropy); checked numerically by solving the inner LP at p = z*. GCMR is regret-DRO relative to
  the anchor b; the two coincide iff b ≡ 1/2 (checked: distance between the solutions reported). The max-entropy rule
  is therefore a baseline, not GCMR.

## T7. Contribution matrix (reviewer view)

| Element | Status after K0–K7 | Novel? |
|---|---|---|
| Projection certificate, minimax regret (T1) | proved, verified | No (R1) |
| Moment-box set with fixed P_X; max-entropy comparator | baseline | No (R2) |
| Transported label-group moments with simultaneous bands + drift budget (T0) | proved under IID | Combination not found in 5+2 works read; weak evidence |
| Certificate under data-dependent witness selection (T2) | proved (family-wise union bound); trivial once bands cover F | Minor |
| Rank/bridge/cycle identification, cut bound (T3) | proved, verified | No (flow / partial identification, R4) |
| Impossibility / invisible label flip (T4) | proved, verified | No (standard) |
| All-moments dominance + counterexamples (T5) | proved, verified | No; it limits the claim |
| Graph-aware budgeted witness selection (E8) | K2 PASS only via the 0.0005 same-certificate tolerance; real-data value decided by K4/K6 | The only candidate contribution; depends on K4/K6 |
| Dual LP certificate with fallback | implemented, verified | Engineering |

Reading of the matrix: the theory is a careful assembly of known facts; the paper-level novelty hinges entirely on
whether graph-aware selection gives an empirical benefit beyond max-certificate-only and fixed/random pairs on real data
(H06), under a moment budget. The final GO/NO-GO is made in `final_claim_ledger.md` (K7-final) from the terminal K4/K5/K6
outcomes. No acceptance claim.

## Honest limitations

1. Literature: 5 works read fully in K0 + Kobayashi et al. and Havaldar et al. read (sections 1–3) here; Gao et al. and
   the statistical-matching paper (PMC5423529, blocked by reCAPTCHA) only as abstracts; Saket (overlapping bags) not read.
2. Proofs are written by the agent and checked numerically on random instances, not by an external reviewer.
3. All guarantees are transductive (the observed target batch) and require IID sampling within domains.
