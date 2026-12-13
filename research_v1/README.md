# research_v1 — ML Independent Research Blueprint V1.0

Four independent directions (DICE, LQSA, MIRAGE, PRISM). See `RESEARCH_LOG.md` (complete log), `wave_report.md` for gate decisions and
`experiment_manifest.json` for job status. The legacy archive V3.1 at the repo root is untouched.

```
pip install -r requirements.lock.txt          # python 3.13
python DICE/scripts/dice_estimand.py           --out DICE/outputs     # D1
python LQSA/tests/estimator_unit_tests.py                             # L1 tests
python LQSA/scripts/coverage_simulation.py     --out LQSA/outputs     # L1
python MIRAGE/scripts/mirage_lp_solver.py      --out MIRAGE/outputs   # M1
# Wave 1-3 (heavier ones were run on Kaggle via kaggle/kpush.sh; same commands work locally)
python DICE/scripts/d2_fdr_screen.py   --out DICE/outputs/D2 --scenarios S1_pairwise --tag _S1   # also S2_threeway/S3_global_null/S4_strong_corr
python DICE/scripts/d3_stress.py       --part synthetic --out DICE/outputs/D3   # and --part real (needs internet)
python DICE/scripts/d4_confirm.py      --part synthetic --out DICE/outputs/D4   # and --part real; config DICE/configs_locked_D4.yaml
python MIRAGE/scripts/m2_synthetic.py  --out MIRAGE/outputs/M2
python MIRAGE/scripts/m3_semisynthetic.py --datasets adult --out MIRAGE/outputs/M3   # and bank (needs internet / OpenML)
python MIRAGE/scripts/m4_confirm.py    --dataset credit_default --out MIRAGE/outputs/M4   # and magic_telescope
```
Each script writes `run_metadata_<job>.json` (versions, hardware, runtime, peak RAM, commit, command, seed).
Seeds are fixed (seed0 = 20261212). Kaggle packaging: `kaggle/`.
