# G0 — GCMR legacy metric & baseline audit

* **Brier formula verified**: risk = Σ_x w(x)p(x)² + Σ_x q(x)(1−2p(x)) with w=P_T(x), q=P_T(x,Y=1) equals E[(p−Y)²]−E[Y]+E[Y]… i.e.
  E[p²]−2E[pY]+E[Y] = E[(p−Y)²] since Y²=Y. Correct.
* **`max_entropy_brier` is mislabeled**: it is NOT a max-entropy model. It is `repair(...)` with reference 0.5, i.e. the
  χ²-projection of the uniform predictor onto the **same GCMR moment-constraint set**. So "baseline beats GCMR" means:
  the constraint set is informative, and anchoring the projection to the (shifted) source predictor is what hurts.
  Renamed here `constraint_center`.
* **Re-run**: G0 recomputation reproduces the V3.1 summary (GCMR coupling 0.1775, NB 0.1456, center 0.1545). A separate
  plain re-run of `pilot.py` in this environment differs by ≤0.0042 Brier in some rows (SLSQP/HiGHS version numerics);
  conclusions unchanged.
* **Seed-paired comparison (12 seeds, t-CI)**, Brier diff vs GCMR (negative = better than GCMR):
  coupling shift NB −0.032 [−0.046,−0.018], center −0.023 [−0.036,−0.010]; mild moment shift NB −0.027, center −0.034
  (both CIs exclude 0); iid NB +0.068, center +0.078 (GCMR = source, no harm); label flip center −0.133, NB/source/EM ≈ GCMR.
* **Label-shift baselines (BBSE/RLLS/EM)**: assumptions do NOT match any V3.1 scenario (target prior fixed at 0.5; P(X|Y)
  changes). EM prior adjustment was run for completeness: worse than GCMR under coupling/moment shift (+0.034–0.038),
  equal in iid. A prior-shift scenario is needed (G1) for a fair BBSE/EM comparison.
* **Silent assumption failure**: under label flip the true target labels are infeasible for the constraint set in 12/12
  seeds, yet GCMR still changes predictions and reports positive certificates; 5/12 runs have negative gain. The
  method has no infeasibility/violation detector at the level that matters.
* Oracle Bayes Brier (shift scenarios 0.08–0.14) shows large headroom that no method captures.

## Gate
GCMR does not outperform simple baselines under shift (FAIL on performance). It does offer a distinct property
(certified no-harm vs source in iid, certificate valid whenever assumptions hold, verified on all feasible runs).
Decision: **INCONCLUSIVE → run the minimal discriminating experiment G1** (graph-witness ablation + prior-shift
scenario + certificate-based selection between source and constraint_center). Stop GCMR if G1 shows no repeatable
benefit from graph structure.
