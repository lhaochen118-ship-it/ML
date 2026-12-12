# L1 — LQSA paired-risk identity and sampling estimator (Wave 0)

Code: `scripts/lqsa_core.py`, `scripts/coverage_simulation.py`, `tests/estimator_unit_tests.py`
Raw: `coverage_simulation.json`, `coverage_summary_table.csv`, `run_metadata_L1.json`

## Results that are proved (and unit-tested)

1. **Unbiasedness (design-based).** With independent `Q_i ~ Bernoulli(pi_i)`, `pi_i>0`,
   `E[(1/N) Σ Q_i d_i/pi_i] = Δ` for *fixed* labels. Verified exactly by enumerating all 2^10 query
   patterns (uniform and disagreement designs); the exact design variance
   `(1/N²) Σ d_i²(1-pi_i)/pi_i` is also matched to 1e-12.
2. **Brier variance identity.** `d(y)=(p0-p1)(p0+p1-2y)`, so `Var[d|x] = 4(p0-p1)² η(1-η) ≤ (p0-p1)²`
   (exact on a 41³ grid).
3. **Known-before-query range bound.** `|d_i(y)| ≤ B_i = |p0-p1|·max(p0+p1, 2-p0-p1) ≤ 2|p0-p1|`.
   Because `B_i` is computable without labels, Hoeffding and Bernstein lower bounds for HT
   (`lcb_hoeffding`, `lcb_bernstein`) are finite-sample valid for any design with `pi_i>0`.
   Sampling `pi_i ∝ B_i` (with a floor) equalises the HT summand ranges.

## Simulation (N=5000 pool, 4 scenarios × 5 populations × 3 budgets × 4 designs × 3 bounds × 400 reps)

| Quantity | Value | Gate |
|---|---|---|
| min coverage, finite-sample bounds | 0.990 | ≥ 0.95 − MC tol ✔ |
| max false-safe rate (Δ≤0), finite-sample bounds | 0.000 | ≤ 0.05 ✔ |
| HT bias |z|>3 fraction | 0.4% (≈ nominal) | ✔ |
| min coverage, **normal (CLT) bound** | **0.9075** | **under-covers** at 1% budget |

Efficiency (exact design variance, uniform/design): disagreement design 1.34–1.89× in dense
scenarios, ≥30× when the candidate changes only 5% of points; source-entropy sampling is *worse than
uniform* (0.44×) in that sparse case. Oracle Neyman 1.8–2.9×.

Negative / cautionary results:
* Finite-sample bounds are conservative: at a 1% budget the Bernstein gate almost never deploys a
  helpful candidate (Δ=0.04) except in the sparse-disagreement case.
* Bernstein with tiny floors (oracle design) gets a large `c` term and loses power — floors must be
  chosen together with the bound.
* CLT intervals are not acceptable for a safety gate (coverage down to 0.91).

## Gate L1 — PASS (estimator unbiased; bound coverage correct in toy exact tests)

## Branch decision

L0 (prior-art audit) returned **NO_GO**: paired-risk active comparison with disagreement sampling and a
finite-sample deploy/regress verdict is covered by Sawade et al. 2012, Zrnic & Candès 2024 and a 2026
preprint ("Pay Only for Disagreement", DISCERN). L1's correctness does not create novelty, so per §7
LQSA does not advance to Wave 1. L2–L4 are `SKIPPED_BY_GATE`. Note: the L0 audit could only read
abstracts/snippets (full-text hosts were unreachable), so the decision has medium confidence and could be
reopened if full-text reading shows DISCERN does not cover the batch Brier setting.
