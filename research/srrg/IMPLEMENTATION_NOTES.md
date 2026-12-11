# SRRG — implementation notes (wave 1: A1–A5)

Source of truth: `spec/EXPERIMENT_REGISTRY.json` (gates) and `spec/RESEARCH_MASTER_PLAN.md` §03/§07 (method, seeds,
generators). Where these are ambiguous, the most literal reading was chosen *before any result was seen* and is
recorded here. Code: `code/` (`srrg_core.py` maths, `srrg_data.py` generators, `job_a*.py` entries,
`test_srrg.py`). Plan: `plan_w1.json`.

## Common
- One entry script per job (`job_a1.py` … `job_a5.py`), each ends with `jobio.run(main)`; per-seed work via
  `jobio.pmap`; every item seeds its own RNG. Local linear algebra is batched over anchors × folds × label sets
  (`einsum` + batched `eigh`/`solve`, float64; no explicit `inv` in the method code).
- Estimator names follow `pilot.py` (`raw_split, ridge_split, cross_unaligned, shared_raw, shared_cross,
  shared_pooled, shared_oracle_debias`) + `shared_hc3` = H(b_p b_pᵀ − V_HC3)H.
- Pooled HC3: stacked design with one intercept per fold, fold weights normalised to sum 1 (equal normalised fold
  weight), leverage h_i = w_i(1 + x_cᵢᵀ(ΣG_r)⁻¹x_cᵢ), meat Σ(w_i e_i/(1−h_i))² x_c x_cᵀ. Verified against the
  explicit dummy-design sandwich (< 1e-15). MC shows HC3 is conservative (biased, |z|≈34) — informational only.
- Oracle: V = (ΣG)⁻¹ Σ w²σ² x_c x_cᵀ (ΣG)⁻¹ with the true σ²; equals σ²/n (G0+G1)⁻¹ of the pilot.
- Anchor rejection: any fold Gram with λ_min ≤ 0 or cond > 1e8 rejects the anchor; > 50 % rejected → M = I.
  The A1 pilot replica disables rejection to stay byte-faithful to `pilot.py` (no anchor is near the limit).
- Permutation guard: S = max(λ_max(C), 0); 19 permutations of y over all training rows, folds/anchors/neighbours
  fixed (X-only); active iff S_obs > all 19; p = (1+#{S_perm ≥ S_obs})/20.
- KRR: ℓ = median distance over 2048 deterministic pairs (rng seed 0, identical for all methods), solve
  (K + nαI)c = y − ȳ by Cholesky.

## A1
- `code/ref/pilot.py` and `code/ref/pilot_results.json` are byte copies of `spec/` (sha256 checked by the job and
  the test); the original in `spec/` is untouched. The job re-runs the original `probe` 4 regimes × 100 seeds into
  `out/pilot_results.json`, writes per-seed rows (the pilot did not), and compares mean/sd with tolerance
  |a−b| ≤ 1e-9 + 1e-6|b| (near-zero noiseless entries are float noise ≈ 1e-16).
- "Identity error < 1e-9" = max over: exact affine WLS recovery, GG⁻¹=I, H definition, noiseless cross = target,
  R=1 aligned = ridge, cross formula (R=3), pooled = stacked WLS, HC3 = explicit sandwich, oracle covariance,
  and the max |difference| between the independent vectorised implementation and `pilot.probe` on all 400 seeds.
- "Oracle not worse in matrix MSE under the correct Gaussian model": (i) fixed-design MC (σ=1, 20 000 draws,
  anisotropic and rot90 designs): E‖D−T‖² ≤ E‖C−T‖² per anchor (Rao–Blackwell); (ii) mean squared Frobenius error
  of the seed-level matrices over 100 seeds in the three noisy pilot regimes. Both must hold.
- H02/H03 (and oracle unbiasedness) MC checks: |z| ≤ 3 SE on 6 preselected entries × 2 anchors × 2 designs; included
  in the gate as implementation checks ("failure invalidates implementation").

## A2
- Regimes: balanced isotropic (scale 1 both folds); anisotropic (scale .15 both folds); rot45/rot90: fold 1's design
  covariance is rotated by θ in the planes (e1,e3) and (e2,e4) — each signal axis mixed with one nuisance axis
  (rotation plane not specified in the registry; a rotation inside the signal or nuisance block would be a no-op).
  48 anchors, g ∈ span(e1,e2) per anchor, d=12, n=32/fold, σ=1, τ=.03, seeds 200..229 (master plan §07).
- "relative matrix error" = pilot definition, vs the H-target mean (H g)(H g)ᵀ. "true-projector error" =
  ‖P̂ − P_span(e1,e2)‖_F/2; "2 điểm %" = +0.02 absolute on the median.
- Cross clause "error" read as the same metric as the H clause (median relative matrix error); "≥2/3 chế độ
  anisotropic" = anisotropic, rot45, rot90; "có lợi vs HC3" = median strictly below pooled HC3 in ≥1 of the 4 regimes.
- Candidate = aligned cross if H passes, else unaligned cross; matched raw = shared_raw / ridge_split.
- Output (machine-readable, read by A4/B1): `gate.json.evidence.selected_candidate` ∈
  {`srrg_aligned_cross`, `cross_only_unaligned`, `none_pooled_baseline_only`}, `keep_H`, `method_name` (name change
  recorded for the pivot). Status PASS iff the Cross clause passes. Sensitivity re-decisions on true-target metrics
  are reported but not gating.

## A3
- Design shared by all regimes per seed (paired): S2 anisotropic X (eigenvalue 1 on span U, .15² elsewhere,
  random U), n=512, d=16, standardised on train; true subspace mapped to standardised coordinates.
  null: y = .5ε (homoskedastic → permutation exact); smooth: sin(z1)+.5z2², oscillatory: sin(5z1)+.5z2² (two
  curvature levels), S2 heteroskedastic noise .5+.5|z1|; group: smooth + shared N(0,1) per spatial cluster (32
  clusters = nearest of 32 random rows), analysed with the naive row split (negative control) and a group-aware split.
- Gate: fallback ≥ 90/100 null seeds for BOTH the aligned and the unaligned cross guard (A3 runs in parallel with
  A2, so it must cover either A2 outcome).
- Curvature is measured by a noiseless companion fit (labels = f, same folds/anchors). "Curvature evident" (my
  preregistered rule) = median noiseless relative error vs H-target > 0.10; only then k2 = min(2k, n_fold) = 128 is
  run for that regime. Group bias = one-sided Wilcoxon on the paired relative trace shift (group − smooth), p < .05
  and median > 0. Either flag ⇒ `claim_unbiased_allowed = false`.

## A4
- Generators per §07. S1: isotropic Gaussian X, f = U[:,0]ᵀx, σ=.5. S2: Σ = UUᵀ + .15²(I−UUᵀ), σ=.5+.5|z1|.
  S3: same f and Σ ("nuisance variances anisotropic" read as the same anisotropic nuisance scale .15), two equal
  groups, group 1's design rotated 45° in planes (u1,v1),(u2,v2), σ=1 iid, folds group-balanced. S4: isotropic,
  f = sign(x1)+sign(x2)+.5x3, σ=.5 (projector error vs span(e1,e2,e3), informational).
- Candidate read from `deps_out["srrg-A2"]/gate.json` (`selected_candidate`, `keep_H`); BLOCKED if absent.
- Matched geometry baselines: raw OPG KRR = matched raw of the candidate (shared_raw or ridge_split), isotropic
  KRR, pooled HC3 KRR (always defined with H as in §03, also under the cross-only pivot). Same anchors, folds,
  guard and KRR for all.
- Successive one-factor (≤ 4 configs): (τ .03, η .75, α 1e-3) → α .1 → η 0 (with best α) → τ .3 (only if A2 kept
  H, the method uses H and η* ≠ 0). Isotropic KRR: α ∈ {1e-3, 1e-1}. CatBoost: default, depth 4, depth 8. Ridge:
  α ∈ {1, .01, .1, 10, 100, 1000}. Selection on validation RMSE; test evaluated once for the selected config; the
  final model is fit on train only.
- Gate: "strongest matched geometry baseline" = the one with the smallest median paired gain on S2+S3 pooled
  (20 seed-generator pairs); ≥ 5 % required. Control: median RMSE increase ≤ 2 % vs every matched geometry baseline
  on S1+S4 pooled.

## A5
- Source: OpenML REST API (no `openml` package), suite 457 `tabarena-v0.1` (status "in_preparation" on OpenML,
  recorded) and suite 353 OpenML-CTR23. TabArena GitHub commit + metadata files are fetched best-effort and only
  recorded (never used for selection).
- n_train = largest train fold of the split actually used; prefilter (skip download) only if n_instances > 15 100.
- numeric d_eff = non-constant numeric non-target features (ignore/row-id excluded); nominal features are recorded
  (`has_categorical`, one-hot dimension) but not counted because the core is numeric-only. Eligible: 1 ≤ d_eff ≤ 64.
  Consequence recorded: solar_flare (CTR23) is eligible with d_eff = 1 and mostly categorical features.
- "Nếu thiếu" read as: fewer than 10 locked tasks ⇒ supplement from CTR23 up to 10, ascending task ID, skipping
  datasets with the same normalised name as any TabArena regression dataset or ≥ 50 % row overlap (numeric feature
  multiset signatures) with an already selected one (catches white_wine/red_wine ⊂ wine_quality). Dev = first 3
  TabArena tasks by ID. Claim level `exploratory` if < 5 locked.
- Splits: TabArena tasks use official repeat 0 of their 10×3-fold CV; CTR23 tasks (10-fold/holdout) use a 3-fold
  seeded split (numpy default_rng(0) permutation, array_split). Every fold's index lists are written to
  `out/splits/<task_id>.json` with sha256; disjointness/completeness verified; duplicate feature rows across
  train/test are counted (not removed).
- Data integrity: ARFF downloaded and its md5 compared with OpenML's `md5_checksum`; suite task lists and dataset
  md5/version re-fetched at the end (immutability). xRFM: if not importable, `pip install --no-deps xrfm==<PyPI
  latest>` is attempted inside the job; availability recorded, not gating.
