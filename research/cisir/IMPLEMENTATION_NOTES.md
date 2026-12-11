# CISIR wave 1: implementation notes (registry readings and decisions)

Authoritative sources: `spec/EXPERIMENT_REGISTRY.json` (gates, designs), `spec/RESEARCH_MASTER_PLAN.md`
(method). Each item below gives the decision, then the reason. All numbers are in `code/cisir_prereg.py`. J0 locks
them into `preregistration.json`, and J3 refuses to run (BLOCKED) if the code constants drift from it.

## Code layout
- `code/run_cisir.py` is the single entry point (`cfg.job` is one of J0..J3). It calls `job_j0.py` .. `job_j3.py`.
- `cisir_core.py` holds the maths: bases, moments, scores, selection, calibration and the serialisable model.
  `cisir_synth.py` holds the generators. `cisir_baselines.py` holds the union EN and the group lasso.
  `cisir_checks.py` holds the correctness checks, which J1 runs and which are written to `unit_tests.xml`.
- `code/pilot_ref/` and `code/spec_ref/` are verbatim copies of the spec pilot and registry, so the Kaggle code
  bundle contains them. The tests check that they are sha256-identical to `spec/`. Nothing in `spec/` is ever written.

## Shared method decisions
1. **Bases.** Walsh means the Hadamard matrix, orthonormalised by weighted QR under the training context
   frequencies π. The first column stays constant, and for balanced data the result is exactly H. Local means
   e_g/√π_g. Pooled means the constant column.
   - The adaptive family set is {walsh, local}, as in the pilot. Pooled is Walsh column 0, so it is not a
     separate adaptive family.
   - If G is not a power of 2, the set is {local} (spec 02 "arbitrary context").
2. **Screening residual.** r = y − (split mean of y). Spec 03 says "J3 uses out-of-fold residual". The base model
   here is intercept-only, so its out-of-fold residual is y minus a constant.
   - The additive-nuisance residual branch is **not run**. The registry says "only if justified", and the
     generators have no main effects.
3. **Budget (spec 03 step 3).** At most 8 pairs and at most 32 atoms.
   - Candidates are taken in gain order. A candidate that would exceed 32 atoms is skipped, and later smaller
     ones may still enter.
   - The same budget is used in J2 and J3, so the calibrated procedure J2 validates is exactly the one J3 uses.
4. **Refit (spec 03 step 4).** Ridge on RMS-standardised atom columns with λ = 0.01·n_train and an unpenalised
   intercept. This is identical for every sparse method, including the refit variants of EN and group lasso.
5. **Calibrated procedure (spec 04 "Calibration gate").** The steps are:
   1. A stratified 50/50 discovery/calibration split is made before any selection.
   2. Discovery nominates each pair's best family and support with gain > 0.
   3. On the calibration split, the observed response and 99 within-context permutations go through one batched
      GEMM per context.
   4. The statistic is the **studentised** max over pairs × families × k (gain / v, recomputed per permutation).
      Studentising makes it more pivotal across permutations, and within a dataset the ranking is unchanged.
   5. A nominated pair is confirmed iff p = (1 + #{T_perm ≥ T_obs}) / 100 ≤ 0.05.
   6. Confirmed pairs then enter under the budget. Coefficients are fitted on the full training set after the
      selection is locked.
   - "Fixed 99 permutations" is read as: the permutation indices are a deterministic function of the dataset
     seed (`SeedSequence([seed, regime, n, 99])`), shared by every method on that dataset.
6. **Seeds.** Pilot 0..11 and J6 100..111 are reserved and never used here.

| Job | Datasets | Seeds |
|---|---|---|
| J2 | null | 200..239 |
| J2 | imbalance | 240..279 |
| J2 | mixed | 300..311 |
| J3 | every cell | 400..411 |

   Each dataset's RNG is `SeedSequence([seed, regime_code, n])`, so the J3 cells are independent datasets that
   are paired across methods.
7. **Generators (spec 06).** p=64, G=8, Rademacher X, balanced exact context counts, noise sd 1, test n=4096.
   - There are 3 disjoint true pairs at **random** locations. The Walsh column and the localized context are also
     random.
   - Amplitudes are 1, .8 and .6, as in the pilot. "Mixed" is the pilot's mix: shared, Walsh contrast, localized.
   - Smooth/dense/correlated/relabelled generators belong to J4 (wave 2) and are not implemented here.

## J0
- **Part (a): prior-art audit.** The agent did this with web tools. The result is `code/prior_art.md` and
  `code/prior_art_verdict.json`. It is honest about what was read in full, what was read as an abstract only,
  and what was not read.
  - Verdict: no exact equivalent among the sources read. Every component has a precedent: the pliable lasso and
    glinternet for the model class, Saito 1994 MDL library best-basis for per-pair basis choice, and Westfall–Young
    max-T for calibration.
  - Distinct testable claim: J3's H7–H9 contrast.
- **Part (b): Kaggle job, internet on.** It downloads the four UCI zips, records the URL, raw sha256, member
  sha256, schema, context support and locked folds with split sha256s. The target is checked for presence and
  numeric type only and is never summarised.
  - Bike Sharing (dev): context = workingday × hour block (hr//6), so G=8. The spec allows "season × workingday
    **or hour blocks**". Chronological forward-chaining folds would leave the early training blocks without some
    seasons, so hour blocks were chosen. This decision used the calendar structure only, not y. `casual` and
    `registered` are removed because they leak the target.
  - Energy Efficiency (dev): context = orientation X6, G=4. Target Y1. Y2 is excluded. Folds are grouped by
    building shape (X1 rank mod 3).
  - Online News (held-out for J6): context = data channel, 7 levels including "other". Target log1p(shares).
    Chronological split: the oldest 80% is train and the newest 20% is the locked test.
  - Communities and Crime (backup): context = Census region of the state. Folds are grouped by state. The
    backup replaces the first invalid role, dev before held-out. This rule was fixed before any results.
  - A dataset is valid iff it downloads and parses, its target is numeric with no missing values, 2 ≤ G ≤ 16,
    it has at least 2 features, and every training portion has every context cell ≥ 30 (spec 02).
- **Gate.** The job FAILs only if `exact_equivalent_found` is true and there is no distinct claim. If fewer than
  2 valid dev datasets plus 1 valid held-out dataset are available, it PASSes with `scope = synthetic_only`. This
  is the registry's "if absent, synthetic-only scope", and it is stated in the verdict. A download failure is
  recorded and counts as an invalid dataset.
- Locally, all four datasets downloaded and validated in about 1 s (smoke run).

## J1
- The pilot is run once, from a sha-checked copy in `out/pilot_rerun/`. The spec copy is never touched.
- **Gate.** All 9 correctness checks must pass, the pilot copy must be intact (sha256), and every summary mean of
  excess_mse, test_mse, recall, false_pairs and terms must be within 1e-6 absolute. Runtime `seconds` is excluded.
  Per-row deviations and the location of the worst deviation are reported as the "inspect numerical deviations"
  item.
- **The checks:**
  - explicit pair design vs grouped GEMM vs the context-sorted production GEMM, plus a brute-force entry;
  - batched permutation moments and statistics vs one-at-a-time;
  - basis orthonormality, uniform and weighted;
  - Parseval and truncation (H2);
  - exact population identification by enumeration (H1);
  - JSON serialisation bit-identity plus the unseen-context pooled fallback;
  - feature-permutation equivariance;
  - production scoring reproducing the pilot's `select()` exactly;
  - p-value convention, stratified split and penalty value.
- Local run: bit-identical rerun, 0.0 deviation, 9/9 checks pass.

## J2
- **Choice of n.** The registry does not state n for J2. n=2048 is used, with p=64, G=8 and test n not needed.
  2048 is the larger registered synthetic n and the size used by every J4 stress. Calibration therefore has to
  hold there before J3/J4.
- **Raw vs calibrated.** Raw is the pilot rule (gain > 0) on the full training set with the same budget.
  Calibrated is the procedure in shared decision 5.
- **Imbalance stress.** 40 null datasets with π = (.03, .05, .08, .12, .14, .16, .18, .24). The minimum cell is
  61 training rows, about 30 per split, so it counts as "supported". Bases are weighted by the training π.
  - This stress is **reported but does not gate**. The registry gate names only the 40 null datasets.
- **Gate.** Calibrated any-false on the balanced null must be ≤ 4/40, with the Clopper–Pearson 95% CI reported.
  Mean calibrated recall on 12 mixed datasets must be ≥ .80, and raw recall minus calibrated recall must be ≤ .10.
- **Repair.** On FAIL, the single predeclared repair (independent confirmation split, then a rerun on new seeds
  500..611) is written into `gate.json`. It is **not executed**.
- **Expected power.** In local smoke runs at n=512, calibrated recall drops relative to raw, because of the 50%
  split and the familywise threshold. At n=2048 recall was 1.0 on 5 sanity seeds (not part of the gate).

## J3
- **Methods.** Every method uses the same data, split and permutations.
  - `cisir` (adaptive, calibrated)
  - `fixed_pooled`, `fixed_walsh` and `fixed_local`: the same calibrated pipeline with one family, each
    calibrated over its own search space
  - `global_select`: one family for all pairs, chosen by calibration-split MSE of discovery-fitted models
  - `union_enet`: elastic net on the union dictionary {Walsh, local}, all pairs. l1_ratio .5, a 100-point path
    down to .01·α_max, and α chosen by calibration-split MSE among path points within budget. The final EN is
    fitted on the full training set, with α raised ×1.25 if the budget is exceeded. The exact working set is
    verified by KKT checks over all ~32k atoms, using moments.
  - `union_enet_refit`: the EN selection plus the common ridge refit
  - `group_lasso` and `group_lasso_refit`: groups are pairs, each with G local atoms, so the budget allows at most
    4 groups. Exact block coordinate descent, with λ chosen the same way.
  - Reported only: `*_natural` (validation-chosen penalty without the budget, as spec 06 asks for "natural
    sparsity"), `cisir_raw` and `oracle_pairs_local` (diagnostic).
- **Gate.**
  - **Mixed.** The "best fixed-basis control" is the fixed family with the lowest mean test excess MSE in that
    cell. This is chosen in hindsight, which is conservative against CISIR. The cell passes iff the relative
    improvement is ≥ 10% and the paired percentile-bootstrap 95% CI (10,000 resamples over the 12 seeds) of
    best_fixed − cisir has a lower bound > 0. One passing n is enough.
  - **Shared and localized at 2048.** "Best comparator" is the lowest mean over the budget-matched non-oracle
    comparators (fixed ×3, global, union ×2, group lasso ×2). CISIR must be ≤ 1.10 × that value.
  - **Union.** At an n where the mixed criterion holds, CISIR must beat the better union-EN variant with a paired
    CI > 0, or show a "verified complexity advantage". That advantage means all of the following:
    - excess MSE ≤ 1.10 × union;
    - mean atoms ≤ 0.75 × union, with the paired CI of atoms saved > 0;
    - false pairs no higher than union.
- **Dependencies.** J3 reads `deps_out["cisir-J0"]/preregistration.json`, checking that the constants equal the
  code and recording the scope. It reads `deps_out["cisir-J2"]/calibration.json` and requires a production config
  (99 permutations, α .05, not a smoke run). If either is missing or wrong, a production run returns BLOCKED.
- **Early observation (smoke runs only, not results).** Union-EN with refit is a strong control. H8 may well be
  falsified. The gate decides this; nothing was tuned in response.

## Runtime (measured on smoke runs plus one production-size item per J3 cell, 1 thread)
| Job | Measured / estimated runtime |
|---|---|
| J1 | 3.7 s total |
| J2 | about 0.2 s per n=2048 dataset; 92 datasets on 4 workers is under 1 min |
| J3 | 0.7–1.8 s per item; 48 items on 4 workers is under 1 min |
| J0 | dominated by downloading about 8.1 MB |

`est_min` in `plan_w1.json` includes Kaggle overhead. None of these jobs is worth sharding.
