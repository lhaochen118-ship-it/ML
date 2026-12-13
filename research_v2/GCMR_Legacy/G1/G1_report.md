# G1 — GCMR graph-witness ablation and label-flip / prior-shift falsification (Wave 1)

**Status:** COMPLETED · **Gate:** **NO_GO**. Both pre-registered conditions failed (A: graph selection; B: beyond simple baselines).

## Command
```bash
OMP_NUM_THREADS=1 python3 G1_ablation.py --workers 1 --out results     # ~6 min CPU, 5 scenarios x 100 seeds
```
Design and gate: `G1_config.json`, written before running.
- Simulator: 4 features × 3 bins (81 cells) with a Gaussian-copula class-conditional law.
- Witness family: the 6 feature pairs, with one simultaneous Hoeffding radius (ε = 0.0355).
- The unmodified V3.1 `repair` and the G0 baselines are reused.

## Results (`results/G1_summary.csv`, `results/G1_head_to_head.csv`; mean Brier, harmed runs out of 100)
| scenario | source | GCMR_graph | GCMR_fixed | GCMR_random | GCMR_maxcert | GCMR_all | GCMR_oracle_valid | naive_bayes | max_entropy | BBSE |
|---|---|---|---|---|---|---|---|---|---|---|
| no_shift | 0.099 | 0.099 (0) | 0.099 (0) | 0.099 (0) | 0.099 (0) | 0.099 (0) | 0.099 (0) | 0.141 (100) | 0.155 (100) | 0.099 |
| coupling_shift | 0.182 | 0.175 (0) | 0.175 (0) | 0.174 (0) | 0.169 (0) | 0.169 (0) | 0.169 (0) | **0.143** (14) | 0.156 (24) | 0.189 (83) |
| partial_shift (X3 witness invalid) | 0.231 | 0.224 (**32**) | 0.219 (0) | 0.224 (23) | 0.221 (33) | 0.220 (30) | 0.213 (0) | **0.188** (15) | 0.198 (23) | 0.239 (80) |
| prior_shift | 0.098 | 0.111 (**27**) | 0.098 (0) | 0.100 (5) | 0.111 (27) | 0.098 (0) | 0.098 (0) | 0.139 (100) | 0.098 | **0.080** (0) |
| label_flip | 0.699 | 0.699 (0) | 0.699 (0) | 0.699 (0) | 0.699 (0) | 0.699 (0) | 0.699 (0) | 0.583 (2) | **0.433** (0) | 0.699 |

## Gate A — does graph-aware witness selection help? (V3.0 K2 criterion) **FAIL**
**coupling_shift**
- Median certificate: graph 0.00046, fixed 0.00051, random 0.00048, max-certificate 0.0017.
- Median width W: graph 0.80, fixed 0.87 (−8.6%), random 0.90 (−11%). Both reductions are below the 20% bar.
- Brier: graph equals fixed and random (paired CIs include 0) and is worse than max-certificate selection by 0.0056 [0.0040, 0.0072].

**partial_shift**
- Graph selection beats random on certificate but **not** fixed.
- It is worse than max-certificate on both certificate and Brier.

**Key negative finding: graph-width selection prefers invalid witnesses.**
- In partial_shift, 79/100 picks include the shifted feature X3 (X1+X3: 47, X2+X3: 19, X3+X4: 13).
- The true labels satisfied the chosen constraints in only 21% of runs, and 32 runs were harmed.
- When a witness's moment does not transport, its constraint set is pulled toward infeasibility, which makes the LP width small. So the selection rule rewards misspecification.

## Gate B — beyond simple baselines (coupling_shift) **FAIL**
| comparison | GCMR_graph − baseline (Brier), 95% CI |
|---|---|
| vs naive_bayes | +0.032 [0.026, 0.039] |
| vs max_entropy_all | +0.019 [0.012, 0.025] |
| vs BBSE | −0.014 [−0.018, −0.010] |
| vs EM_prior | −0.014 [−0.018, −0.010] |

GCMR loses to Naive Bayes and to the minimax-Brier projection. It beats BBSE/EM only because those target a shift that is absent here.

## Falsification
- **Prior shift.** The X-only infeasibility check on the all-feature constraint set flags 100/100 runs. GCMR_all, GCMR_fixed and GCMR_oracle correctly stay at source.
  - Single-pair selections (graph, max-certificate) still find a feasible pair and deploy in 27 runs, all harmful.
  - Fix: a global feasibility gate before any per-witness deployment.
  - BBSE/EM do what they should (0.080 vs 0.098).
- **Label flip.** With 81 cells and the simultaneous radius, GCMR never certifies, so it never deploys and never harms. This differs from G0's 2-feature simulator, where it deployed and harmed 25/100. The certificate's behaviour under violated assumptions depends on the design.
- **No shift.** No GCMR variant deploys or harms. NB and max-entropy harm 100/100.
- **Certificate validity.** When a witness's moments transport (all valid scenarios), every deployment has non-negative gain (0 harmed runs for GCMR_all, fixed and oracle in coupling_shift).

## Decision
**NO_GO** for GCMR as a method and for graph-aware witness selection.

Kept as a documented negative result:
- the certified safe-repair property;
- the finding that width-based selection is attracted to misspecified witnesses;
- the need for a global feasibility gate.

No further GCMR jobs.
