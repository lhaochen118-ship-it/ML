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

# GCMR wave 2 (K4, K5, K6, K7): implementation notes

Plan: `plan_w2.json`. Wave-1 code and gates are unchanged. The wave-2 code reuses `gcmr_core` (repair, certificate,
mass_widths) without modification. The shared real-data pipeline is `code/gcmr_real.py`. Its `PROTOCOL` dict was
written **before** the first local run. That first run was a timing smoke on the real Adult/Bank data. Nothing in the
protocol was changed after seeing its numbers.

## Common real-data protocol (`gcmr_real.PROTOCOL`)
- **Data.** Every job re-downloads its data from the K0 manifest URL. It then checks that the **member** sha256, the row
  count and the locked split index hashes all match (40/20/40 base split, or the natural split). Any mismatch, or an
  archive that no longer parses, returns BLOCKED. The archive sha256 is recorded too; it is not gated, because K0 notes
  say CodaLab archives are regenerated.
- **Manifest source.** The manifest is read from `deps_out["gcmr-K0"]`. That is why `gcmr-K0` is listed in the deps of
  K4 and K6, which goes beyond the registry. K0 is already PASS, and the registry closure (K3 ← K0) already requires it,
  so the schedule is unchanged.
- **Views** (two disjoint feature sets per dataset; pre-registered in `PROTOCOL["views"]`):
  - Adult: A = demographic/household features; B = work/education features. fnlwgt is dropped (census weight).
  - Bank: A = client features; B = campaign/macro features. `duration` is dropped (UCI: known only after the call,
    so it leaks the label).
  - Default: A = limit + demographics; B = PAY/BILL/PAY_AMT history.
- **Models.** Each view score is a LogisticRegression (defaults, max_iter=1000) fit on D_train only.
  - Partitions: 4 quantile bins of the D_train scores, plus the median split, nested exactly (A2 = A4 ≥ 2).
  - Fine cell = (A4, B4), 16 cells.
  - Anchor b = the same LR on all view features.
  - Strong baseline = CatBoost default (seed = run seed, 1 thread).
  - NB = Laplace naive Bayes on (A4, B4), the K3 analogue.
- **Candidates, the "max 4 configs" rule.** The plan §05 says "≤4 pairs, two disjoint views, 2 or 4 quantile bins".
  That gives exactly 4 candidates: (A4,B4) [= the fixed pair], (A4,B2), (A2,B4), (A2,B2). Budget = one pair.
  - The family is A4+A2+B4+B2: 12 groups, M = 24. Every graph comparator gets the same family-wise bands (δ = .05).
  - One config per method; no grid; no tuning anywhere.
  - Methods: graph-aware (the K2 rule: min W, then certificate, then fixed order), fixed, random (lock 777000+seed, as
    in K2), max-certificate-only, all-moments, one-view (A4, own M = 8), prior-only (own M = 2, as in K3), Brier
    max-entropy, NB, CatBoost, and GCMR_graph on the CatBoost anchor (secondary).
- **Exactness.** All groups are unions of fine cells. Feasibility and width LPs are therefore solved on cells, which is
  exactly equivalent to the sample-level LP (unit-tested). The projection and certificate are sample-level (w_i = 1/n),
  because b varies inside a cell (plan §04).
- **Selection note (observed, not changed).** At equal family, W of a 2×2 pair sums 4 coarse edges, so the K2 rule often
  selects (A2,B2). The rule is pre-registered as in K2 and is kept. K7-final reports its consequence.
- **Primary method for the gates:** GCMR_graph against the same source anchor (LR).

## K4
- **Environments** are locked per (dataset, env) through `env_lock` 880000 and are the same for every seed. They are
  built from the target pool's (class, cell) law; using labels here is allowed, since this is benchmark construction.
  - `flow_mix50_random` (λ = .5, random cost)
  - `flow_full_random` (λ = 1)
  - `flow_full_anti` (λ = 1, cost a·b, an anti-monotone coupling)
  - Construction: π' = (1−λ)π + λπ*, where π* is the extreme point of the transportation LP on supp(π) with π's exact
    per-class row/column marginals (a min-cost flow). Both partition-score marginals per class and the class prior are
    therefore preserved exactly (checked in `shift_integrity.json`, error < 1e-9).
  - Target batch = |pool| IID draws: multinomial over (class, cell), then uniform rows within the cell, with
    replacement. Source and target are person-disjoint (K0 split; checked).
- **Extra environments, reported but not gated:** `iid_control` (λ = 0) and `invalid_tilt` (class-1 cells reweighted
  by 1 + a4, which violates Assumption A).
- **"3 môi trường khóa"** means these three valid environments. "≥2/3 môi trường valid" is evaluated over them.
- **Seeds.** 4400–4404. The seed drives the target draw and CatBoost; the split and LR are fixed by K0.
- **Gate, read per dataset.** A dataset passes if either of these holds:
  - (a) the relative reduction of the mean Brier (GCMR_graph vs source, 5 seeds) is ≥ 2% in ≥ 2 of the 3 envs;
  - (b) the median certificate is ≥ 0.002 (K3's "useful" level) **and** the paired bootstrap 95% CI of the gain
    (15 env×seed units, B = 10000, locked RNG) has lo > 0.

  Both datasets must pass. "Không degradation có điều kiện" is read as: no valid-env run with feasible labels degrades,
  or violates its certificate by more than 1e-7, for any certified method.
- **Reported only:** H05/H06 on real data, using the K2 selection rule applied to the real medians.
- **`frozen_config.json`** (the protocol plus code hashes) is written **before** any evaluation, and its sha256 goes into
  the gate. The gate is judged honestly; on a FAIL the launcher skips K6.
- **Benchmark caveat (recorded).** d = 0 holds exactly relative to the pool's empirical law. Pool-vs-source sampling
  drift is reported (`pool_vs_source_max_moment_drift`) next to the family radius.

## K6
- **Frozen inputs.** The protocol, envs, views, methods and CatBoost settings are read only from
  `deps_out["gcmr-K4"]/frozen_config.json`. Its sha must match the K4 gate record; a missing file returns BLOCKED.
  No parameter comes from module constants.
- **Datasets and seeds.** Default credit is the independent dataset (pip `xlrd`). Before locking, the source-train
  cell-mass check in the frozen rule must pass: every bin ≥ 5% of rows, and ≥ 8 cells with ≥ 30 rows. If it fails,
  K6 returns BLOCKED with no adjustment.
  - 10 new locked seeds, 4600–4609.
- **"Locked replay trên hai datasets"** is read as two things:
  - (i) the same 10 new seeds on Adult and Bank under the frozen protocol;
  - (ii) an exact re-run of K4's first seed per dataset, compared with K4's `controlled_real.csv` (tol 1e-6 on the
    Brier/certificate of source, GCMR_graph, GCMR_all and CatBoost).
- **Gate:** the paired 95% CI lo of the GCMR_graph gain over valid envs is > 0 on Default (30 units) **and** on the
  pooled replay (60 units); no violation or conditional degradation; the exact replay is OK.
- **Reported only:** invalid-env risk.

## K5
- **Choice.** The K0 rule: CivilComments first. If a download fails, the next eligible benchmark (Gas) is used, and the
  reason is recorded. A sha256 or split-hash mismatch is BLOCKED; there is no silent switch.
- **Encoders.** Two fixed, CPU-feasible text encoders: hashed word 1–2-grams and hashed char_wb 3–5-grams (2^20
  dimensions, no learned vocabulary). Each gets an LR head fit on source-fit rows; the anchor is LR on [A|B].
  - Pretrained transformers were rejected: about 400k comments on CPU is too slow, and they would need pip/HF downloads.
  - Measured locally: about 1 min to vectorize and about 2.5 min for the 3 LR heads at full size.
- **Source split.** The K0 natural split (train = source, test = target). Source is split 50/50 with seed 20261211 into
  fit and cal.
- **Source domains (cal rows).** The 8 identity groups (≥ 0.5) plus "none"; for Gas, batches 1–5. A domain needs
  ≥ 100 cal rows.
- **Budget.** The single, domain-informed d = max_k [max_{g,c} |μ_k − μ_cal| − e(n_k) − e(n_cal)]_+, i.e. the excess
  drift beyond Hoeffding noise.
- **Audit (leave-one-domain-out).** Domain k is covered iff excess_k ≤ max over the other domains. "Audit supports A"
  requires every domain to be covered.
  - This is deliberately strict. It passes only if the largest excess drift is replicated by another domain (in
    practice, when drifts are ~0). A looser LODO-max rule is vacuous, because every non-maximal domain is always
    covered.
- **Target environments.** Three label-free definitions on the official test split: no identity / gender identity /
  religion-or-race identity. For Gas: {6}, {7}, {8, 9, 10}.
  - Seeds 4500–4504. Each draws min(12000, ⌊0.8·|env|⌋) rows without replacement.
- **Locking.** `locked_protocol.md` / `.json` (the budget, the audit, the env sizes and a lock hash) are written before
  any target label is read.
- **Validity, after the lock.** An env×seed is *valid* iff the target labels are feasible in C_all, with radius
  d + e_s + e_t. Otherwise it is reported as invalid, with no guarantee claimed.
- **Gate:** the audit supports A **and** the paired CI lo of the GCMR_graph gain over valid env×seed units is > 0 **and**
  there is no violation. Otherwise FAIL, meaning claims are limited to controlled shift.

## K7 (split into two plan entries)
- **`gcmr-K7-theory`** (deps K0, K2, K3).
  - `code/theory_notes.md` is written by the agent (proofs T0–T6 and the contribution matrix T7).
  - `k7_theory.py` checks the notes numerically:
    - C1: certificate under data-dependent selection with family-wise bands (300 reps)
    - C2: bridge cut bound and exact bridges (300 random graphs)
    - C3: cube impossibility
    - C4: all-moments dominance under common bands (certificate and width). This check also reads K2's ceiling excess,
      and it searches for the three counterexample families: own-family radius, realized gain, and empty C_all.
    - C5: LLP water-filling equivalence; risk-DRO saddle = max-entropy ≠ GCMR; empty family = identity.
  - Gate: every check agrees with the notes, and the matrix is present. Counterexamples are reported, not gated.
  - Locally: PASS in 16 s.
  - **Prior-art addition:**
    - Kobayashi et al. 2203.12836, sections 1–2: its "overlap" means label multisets, not overlapping bags. K0
      mis-listed it.
    - Havaldar et al. (ICLR 2024), sections 1–3: the method could take overlapping bags, but the experiments use
      disjoint bags.
    - Gao et al. (AISTATS 2025): abstract only. It covers MOT partial identification, which is where the E7 facts live.
    - PMC5423529 is blocked by reCAPTCHA, and Saket was not read. Both are recorded as limitations.
- **`gcmr-K7-final`** (deps K0, K2, K3; `deps_terminal` K4, K5, K6).
  - Every dependency output is read defensively: a missing directory means "SKIPPED_OR_NOT_RUN", and a lone error.json
    means "CODE_FAIL". The theory checks are re-run (deterministic), so the job does not need the K7-theory outputs.
  - Writes `final_claim_ledger.md` / `.json`: job outcomes, skipped branches, GO/NO-GO, H01–H15, and the mandatory
    caveats (K2 0.0005-tolerance pass; K3 NB Brier ≈0.133 vs GCMR ≈0.172; K3 certificate median 0 at n=1000), with
    numbers pulled from the gate files.
  - **GO paper method** requires all of: K0 PASS, K2 PASS, theory OK, K4 PASS, the K2 selection rule holding on K4's
    pooled real data (H06), and K6 PASS.
  - Status is PASS only for GO. A NO-GO is FAIL, delivered as a negative/discovery ledger, never a false PASS.

## Runtime (measured locally on 4 cores; Kaggle estimate ≈ ×2–3)
- K4: 4 items in 36 s, so 10 items ≈ 1.5 min (est 8 min).
- K6: 8 items in 70 s, so 32 items ≈ 5 min (est 15 min).
- K5: encoders + heads ≈ 4 min single-thread (est 12 min).
- K7-theory: 16 s (est 3 min). K7-final: < 1 min (est 3 min).
- No job exceeds 60 min, so none is sharded.
- `test_gcmr.py` runs all wave-2 entries from a launcher-style bundle copy (all files except pdf/zip/png/xlsx/gz/pyc
  and those > 2 MB) on fixture archives in the real formats. Total test time ≈ 75 s.
