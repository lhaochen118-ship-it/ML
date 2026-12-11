# GCMR wave 1: implementation notes (registry interpretations)

Authoritative source: `spec/RESEARCH_MASTER_PLAN.md` and `spec/EXPERIMENT_REGISTRY.json`. All spec files verify against
`spec/SHA256SUMS` and are never modified. Code is in `code/`; the plan is in `plan_w1.json`.

## Common
- **Target labels.** Target labels never enter fit, repair or selection (`gcmr_core.repair` takes only target cell masses,
  the anchor and source bands). They are used after freezing, in only two ways: realized Brier and feasibility
  checks (`evaluate_brier`, `labels_feasible`), and the K2 theory checks with exact margins.
- **Certificate.** `certificate()` returns the HiGHS primal value and a **rigorous dual-feasible lower bound**: any
  y ≥ 0 on the inequality rows gives `Σ w·min(0, c + Aᵀy) − y·d`, which holds by weak duality, minus 1e-12. We report
  and accept on the dual value. The acceptance rule is that of the pilot: certificate > 1e-8, otherwise keep anchor b.
  Infeasible C, LP failure and a non-positive certificate all fall back to b.
- **QP.** `project()` solves the smooth concave dual over (μ, ν) ≥ 0 with L-BFGS-B, then an active-set KKT polish. It
  retries with all cells free in degenerate cases where both the box and the rows are active, and verifies KKT exactly.
  QP accuracy affects only how good the projection is, never the validity of the certificate. Locally, every accepted
  repair has certificate = ‖p−b‖²_w to 1e-12, which is the projection identity.
- **Tolerances.** Certificate violation means cert − realized gain > 1e-7, checked only when labels are feasible.
  Replay tolerance is 1e-5.

## K0
- **Part (a), prior art.** I did this offline, reading the full texts myself (see `code/prior_art_matrix.md` and
  `code/prior_art_verdict.json`, including their limitations). The job copies both into `out/`.
- **Part (b), benchmarks.** These pre-registered candidates are downloaded on Kaggle:
  - UCI Adult and Bank Marketing (K4)
  - UCI Default of Credit Card Clients (K6)
  - UCI Gas Sensor Array Drift: 10 time batches, two sensor-half views (K5 candidate)
  - WILDS CivilComments v1.0 from the CodaLab bundle used by the `wilds` package (K5 candidate named in the plan)

  For each one the job records the URL, the archive and member sha256 (the CodaLab tarball is generated on the fly, so the
  **member** hash is the stable one), the schema, the label rule, and the domain metadata. Two splits are locked:
  - a person/record-disjoint 40/20/40 base split, seed 20261211, stored as sha256 index hashes;
  - a metadata-defined natural source/target split where one exists: Bank = chronological quarters Q0–1 vs Q2–3;
    Gas = batches 1–5 vs 6–10; CivilComments = official train vs test.

  No target-label statistic is recorded; the positive rate comes from the base-train split only.
- **Gas binary label.** The positive class is the most frequent gas class in source batches 1–5, a source-only rule.
- **K5 choice.** The rule is pre-registered: the first eligible entry in [CivilComments, Gas drift]. K5 must also confirm
  that two fixed views or encoders can be computed on CPU, and must decide this before seeing target labels.
- **Gate.** `full_equivalence_found == false`, gap evidence present, ≥5 sources read, and ≥1 benchmark locked with
  source/target metadata. If no benchmark can be fetched the job returns BLOCKED; nothing is faked.
- **Local check.** All five parsers were checked locally on the real archives (Adult 48 842 rows, Bank 41 188,
  Default 30 000, Gas 13 910, CivilComments 448 000).
- **pip.** `xlrd` is needed to read the Default `.xls` file. A parse failure there is recorded, not fatal.

## K1
- **Replay setup.** `pilot.py` and `graph_check.py` are **copied** to a temp directory, since they write next to
  themselves, and run in subprocesses.
- **Replay criterion = the pinned spec environment.** That is `spec/requirements.txt`: numpy 2.3.5, scipy 1.17.0 and
  pandas 2.2.3, installed with `pip --target` (with dependencies, because pandas 2.2.3 needs pytz). The native
  environment is replayed too and reported, but not gated.
  - **Local finding.** Under scipy 1.18.1, two `one_view` rows (coupling seed 0, label_flip seed 4) change from SLSQP
    `solver_failure` (fallback to b) to `ok`, with |ΔBrier| = 0.0498. All GCMR rows are identical. In the pinned
    environment all 240 rows replay with a difference of 0.0. Conclusion: the pilot's SLSQP fallback is sensitive to the
    solver version. The GCMR core does not use SLSQP.
- **Unit tests.** These run in `unit_tests.json`:
  - zero support, infeasible bands, and an infeasible LP (with fallback)
  - b ∈ C fixed point, and a boundary solution (q = 0 forced by exact bands; KKT and the identity hold)
  - negative-certificate fallback, and cube impossibility (no p ≠ b has a positive certificate when C = [0,1]ⁿ)
  - LP dual gap; cell-aggregation equality (sample-level QP = cell QP for constant b)
  - simulated solver failure (fallback), and Hoeffding radius = the pilot radius
  - `gcmr_synth.pilot_law` is bit-identical to `pilot.law`
  - 100 random bipartite graphs: rank = V−k, nullity = E−V+k; with exact margins, bridges have width 0 and interior
    cycle edges have width > 0; the bridge cut bound holds under random bands
- **100 random small problems.** Seeds 7100–7199. Each has D1, D2 ∈ {2, 3, 4} and n ∈ {300, 3000}, cycling through four
  regimes: iid, coupling shift, zero-support (pure-transport target), and label flip. Checks:
  - realized-label violation (when feasible)
  - violation against 20 random vertices of C
  - dual gap ≤ 1e-7
  - projection identity
  - minimax regret: 10 perturbed p′ never beat p*
  - fallback behaviour and zero cells

## K2 (design choices; the registry gives only the outline)
- **Generator.** Four discrete views V1..V4 with 4 levels each. Given Y, two disjoint view **blocks** are coupled, either
  {(V1,V3),(V2,V4)} or {(V1,V4),(V2,V3)}, drawn per seed by the generator; the blocks are independent given Y.
  - The *support structure* factor sets the target block couplings' cell support (tree = uniform spanning tree of
    K₄,₄ with 7 edges; one_cycle = tree + 1 edge; dense = 16 cells). Masses are Dirichlet(α=1), per class, on the
    support.
  - Source block couplings are pilot-style (.15 product + .85 random transport) with **the same class-conditional view
    marginals**. This is a valid coupling shift (Assumption A with d = 0).
  - n_train = n_cal = n_target = 12 000 (pilot size). Seeds 3600–3607 (8). The anchor is the Laplace posterior over the
    256 fine cells, so b is constant within fine cells: the cell QP is exact.
- **Candidates.** The four fixed pairs are (V1,V3), (V1,V4), (V2,V3), (V2,V4): one partition from each disjoint view
  group {V1,V2} | {V3,V4}, with 4 bins each. With 4-level views and 4 bins, a source-learned bin ordering is only a
  relabelling and leaves C unchanged, so the partitions are the levels.
  - Budget: one pair = 8 vertex groups.
  - The family is all 16 view-level groups, M = 32 moments. The **same** δ = .05 family-wise radius is used by every
    method (plan: "dùng M toàn family kể cả khi chọn subset").
- **Methods.** Graph-aware selects the minimum mass width W = Σ_e (max − min) of the pair's coarse edge masses over C
  (2 LPs per edge); ties within 1e-9 go to the larger certificate, then to the fixed order. The others are:
  - fixed = candidate 0
  - random = `default_rng(777000 + seed)`, locked
  - max-certificate-only
  - all-moments ceiling (16 groups). Its W is reported on the graph-selected pair's edges under C_all.
- **Gate reading.**
  - Pooled medians over 3 structures × 8 seeds; per-structure results are reported.
  - "So với fixed/random" must hold against **both**. For each comparator, either the median certificate improves by
    ≥ 0.005, or the median W falls by ≥ 20% *with the same certificate*, meaning the median certificate is not lower by
    more than τ = 0.0005 = 0.1 × 0.005.
  - "Không thua max-certificate-only trên cả hai tiêu chí" is read as **not worse on either criterion**: median
    certificate ≥ max-cert median − τ, and median W ≤ max-cert median W. The alternative reading, "not worse on both at
    once", is vacuous because graph-aware minimizes W by construction.
  - "Tree/cycle lý thuyết đúng" means, on every candidate's sampled support graph:
    - rank/nullity identities hold
    - coupled tree blocks have nullity 0, and coupled one-cycle blocks have nullity ≤ 1
    - with exact margins, bridges have width ≤ 1e-7
    - non-bridge edges have width > 1e-7 whenever all non-bridge edges are interior; cases where they are not are
      counted as capacity binding, which is not a failure
    - the bridge cut bound holds under the actual bands
  - The all-moments ceiling excess (max subset certificate − all-moments certificate) is reported, not gated.

## K3
- **Generator.** The `spec/pilot.py` law. Regimes are iid, coupling_shift (valid) and label_flip (the unidentifiable
  violation). n applies to train, cal and target (n ∈ {1000, 12000}). Seeds 3500–3511 are new and locked; the pilot used
  3400–3411.
- **Methods.**
  - Anchor: source smoothed joint
  - Naive Bayes
  - CatBoost **default** on raw source rows: 2 categorical views, `random_seed = seed`, `thread_count = 1`. No
    regularized configuration is registered, so none is run.
  - prior-only repair (one all-ones group)
  - one-view repair (view-1 rows)
  - Brier max-entropy: projection of 0.5, ungated, as in the pilot
  - reference projection: GCMR on all two-view moments
  - secondary: GCMR repair of the CatBoost anchor. This answers "baseline mạnh"; it is not gated.
- **Band family size.** As in the pilot, each method uses its own pre-registered family size (one-view M = 8,
  prior-only M = 2, all M = 16). These are separate procedures, not post-hoc subsets.
- **Gate.**
  - The median GCMR certificate under coupling_shift must be ≥ 0.002 at ≥ 1 n.
  - No violation (cert − gain vs own anchor > 1e-7) for any certified method whenever labels are feasible in that
    method's own C.
  - The IID median of (Brier_GCMR − Brier_source) must be ≤ 0.001 at **each** n.
  - Label-flip rows go to `assumption_failure.csv` and are reported separately; no detection is claimed.
- **K0 dependency.** K3 is synthetic. It reads `deps_out["gcmr-K0"]` only to record the K0 gate and the manifest hash
  for provenance.

## Runtime (measured locally, ×3 for Kaggle CPU, 4 workers)
- K1: pinned pip install takes ~1–2 min, plus ~15 s of compute.
- K2: 24 instances × 0.6 s.
- K3: 36 × 6.3 s at n = 12000, plus 36 × 1 s at n = 1000. CatBoost default accounts for 5.3 s of each.
- K0: downloads ~110 MB (CivilComments 91 MB, about 4 s locally); parsing takes under 10 s.
- No job needs sharding.
