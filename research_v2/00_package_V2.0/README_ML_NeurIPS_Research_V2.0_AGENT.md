# ML NeurIPS Research V2.0 — Agent Package

## Start here
1. Read `ML_NeurIPS_Research_Review_and_Execution_Plan_V2.0.pdf` completely.
2. Read `ML_NeurIPS_Research_Execution_Manifest_V2.0.json`.
3. Re-run `DICE_SCM_Sanity_Pilot.py` and compare its output with the included CSVs.
4. Begin with Wave 0 only. Do not start conditional jobs unless their parent gates pass.

## What has actually been executed
- DICE low-dimensional SCM sanity pilot: 500 replicates per regime at n=1200.
- DICE sample-size check: n=300, 600, 1200; 150 replicates per regime/cell.
- MIRAGE pattern-mixture sensitivity illustration (not a proposed method result).

## Important limitations
The DICE pilot assumes a known mediator and a correctly specified low-dimensional linear SCM. It does not establish causal discovery, graph learning, high-dimensional FDR control, or real-world validity.
No Kaggle/GPU jobs have been run. The 19-job campaign is a gated plan, not a completed experiment report.

## Recommended priority
DICE-CAUSAL is the primary candidate. LQSA and MIRAGE are conditional on passing novelty gates. PRISM is held unless a distinct theoretical contribution is found. GCMR receives only a targeted baseline/graph-witness diagnostic.
