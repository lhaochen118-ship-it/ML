# research_v2 — ML NeurIPS Research V2.0 execution

Start with `wave_report.md` and `decision.md`. Job statuses are in `experiment_manifest.json`.

- `00_package_V2.0/`: the V2.0 agent package as received (plan PDF, manifest, pilot script and CSVs), unmodified.
- `DICE_Causal/D0`: estimand spec, prior-art matrix, discriminating check (full-conditional vs structural).
- `DICE_Causal/D1`: rerun of the SCM sanity pilot.
- `LQSA_Decision/L0`, `MIRAGE_MNAR/M0`, `PRISM_Geometry/P0`: novelty audits.
- `GCMR_Legacy/G0`: baseline and metric audit of the V3.1 GCMR pilot.
- `plots/`: generated from raw CSVs by `plots/make_wave0_plots.py`.
- `reproducibility/`: environment, package lock, checksums, `commands.sh` (reruns all Wave 0 compute in about 35 s on CPU).
