# research_v1 — ML Independent Research Blueprint V1.0

Four independent directions (DICE, LQSA, MIRAGE, PRISM). See `wave_report.md` for gate decisions and
`experiment_manifest.json` for job status. The legacy archive V3.1 at the repo root is untouched.

```
pip install -r requirements.lock.txt          # python 3.13
python DICE/scripts/dice_estimand.py           --out DICE/outputs     # D1
python LQSA/tests/estimator_unit_tests.py                             # L1 tests
python LQSA/scripts/coverage_simulation.py     --out LQSA/outputs     # L1
python MIRAGE/scripts/mirage_lp_solver.py      --out MIRAGE/outputs   # M1
```
Each script writes `run_metadata_<job>.json` (versions, hardware, runtime, peak RAM, commit, command, seed).
Seeds are fixed (seed0 = 20261212). Kaggle packaging: `kaggle/`.
