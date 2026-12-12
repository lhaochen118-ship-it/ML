# D1 — DICE identifiability note (Wave 0)

Script: `research_v1/DICE/scripts/dice_estimand.py` · Raw output: `synthetic_truth.json` · Run metadata: `run_metadata_D1.json`

## Estimand

With `m(x)=E[Y|X=x]`, `Z=X_{-ij}` and the **conditional product reference** `P(X_i|z) ⊗ P(X_j|z)`:

```
psi_ij(x_i,x_j,z) = m(x_i,x_j,z) - E_{X_i'|z} m(X_i',x_j,z) - E_{X_j'|z} m(x_i,X_j',z) + E_{X_i'|z}E_{X_j'|z} m(X_i',X_j',z)
Psi_ij = E_P[ psi_ij(X)^2 · 1{z in overlap set} ]
```

`psi_ij ≡ 0` for every z with valid overlap **iff** `m(·,·,z)` is additive in `(x_i,x_j)` on the product support
`supp P(X_i|z) × supp P(X_j|z)`. This is a pointwise-in-z statement, so it does not depend on how `X_i, X_j`
are linked to `Z` (chains, proxies, common causes), only on the regression function itself.

## Overlap / identification conditions

`psi_ij(·,z)` is identified from the observational law only when

1. **Non-degeneracy:** `P(X_i|z)` and `P(X_j|z)` are both non-degenerate (otherwise the contrast is vacuously 0
   and carries no information about interaction).
2. **Product support inside joint support:** every cell `(a,b,z)` with `P(a|z)P(b|z)>0` has `P(a,b,z)>0`.
   Otherwise the reference measure evaluates `m` where it is **not identified** (no data), and any value is
   observationally equivalent.

The diagnostic abstains on z violating (1) or (2) and reports the abstained probability mass.

## Exact results (all exact computations; checks 16/16 pass)

| Case | Pair | DICE Ψ | Marginal-pair interaction | PD-based H² (full m) | Abstained mass |
|---|---|---|---|---|---|
| chain X1→X3, Y=X2·X3 | (1,2) transitive only | **0.000** | 0.360 | 0.000 | 0 |
| chain | (2,3) direct | 0.640 | 1.000 | 1.000 | 0 |
| X1 proxy of X2, Y=X2·X3 | (1,3) spurious | **0.000** | 0.490 | 0.000 | 0 |
| Y=X1·X2+0.5X3, X3~X1 | (1,2) direct | 0.750 | 1.000 | 1.000 | 0 |
| Y=X1·X2+0.5X3 | (2,3) null | 0.000 | 0.250 | 0.000 | 0 |
| Y=X1·X2·X3 (symmetric) | (1,2) | **1.000** | 0.000 | **0.000** | 0 |
| X3 = copy of X1, Y=X1·X2 | (1,2) | 0 (abstain) | 1.000 | 1.000 | **1.000** |
| off-support product at z=0 | (1,2) | 0 | 0 | 0 | **0.333** |

Non-identifiability demo: in the off-support case, perturbing `m` only on unobserved cells changes the
unrestricted Ψ (all z) but leaves the overlap-restricted Ψ unchanged — the abstention rule is doing its job.

## Finite-sample plug-in (cell means + frequencies, 200 seeds)

Null pairs: mean Ψ̂ ≈ 0.005 (n=500) → 0.001 (n=2000) → 0.0003 (n=8000), i.e. a positive `O(1/n)` bias
from squaring noisy contrasts. Alternatives are recovered at their true values (0.51–1.00).
**Consequence for D2:** the test statistic must be debiased (cross-fit / U-statistic / orthogonal score)
or calibrated by conditional randomization; the naive plug-in is not a valid test.

## Honest interpretation — what D1 does and does not show

* **Shown:** DICE is exactly 0 under transitive-only and proxy/common-cause nulls and non-zero under direct
  alternatives, while a *marginal-pair / reduced-model* interaction screen (what pairwise interaction
  discovery on `E[Y|X_i,X_j]` measures) gives false positives (0.36, 0.49, 0.25).
* **Not shown:** an advantage over full-model functional measures on the *exact* `m`. PD-based H² on the
  full `m` is also 0 in the transitive nulls. With the true `m`, transitivity only creates false interactions
  for estimands that marginalise over `Z` in `m`. In practice the issue moves to **estimation**: a learned
  `m̂` with correlated predictors can redistribute signal, and the PD marginal reference extrapolates
  off-support. The two cases where DICE's estimand genuinely differs from full-model PD H² are
  (a) the three-way case (conditional interaction present at each z, averaged out marginally), and
  (b) non-overlap (PD-H reports H²=1 where the interaction is not identified; DICE abstains).
* Therefore the defensible distinction for DICE is the **conditional-product reference + explicit overlap
  abstention + a valid test**, not "transitive vs direct" on the exact regression function alone. Whether
  this is equivalent to second-order ALE / Hooker-style generalized functional ANOVA is decided in D0.
* Direct conditional *predictive* interaction ≠ causal interaction; no causal claim is made.

**D1 gate (estimand = 0 in transitive-only null, ≠ 0 in direct alternative, non-overlap detected): PASS.**
