#!/usr/bin/env bash
# Wave 0 — exact commands (run from research_v2/). CPU only.
set -euo pipefail
pip install -r reproducibility/requirements_lock.txt
# D1
(cd DICE_Causal/D1 && python3 DICE_SCM_Sanity_Pilot.py --replicates 500 --n 1200 --seed 20261213 --out rerun/rerun_n1200_r500.csv)
for n in 300 600 1200; do (cd DICE_Causal/D1 && python3 DICE_SCM_Sanity_Pilot.py --replicates 150 --n $n --seed 20261213 --out rerun/rerun_n${n}_r150.csv); done
(cd DICE_Causal/D1 && python3 summarise_rerun.py)
# G0 (legacy pilot rerun in a copy; V3.1 archive is never modified)
(cd GCMR_Legacy/G0/legacy && python3 pilot.py)
(cd GCMR_Legacy/G0 && python3 G0_audit.py --out results)
# D0 discriminating check
(cd DICE_Causal/D0 && python3 D0_discriminating_check.py --replicates 500 --n 1200 --seed 20261214)
# Plots
python3 plots/make_wave0_plots.py
# L0/M0/P0 and the D0 prior-art matrix are literature audits (no code).

# ---------------- Wave 1 (run from research_v2/). CPU only. ----------------
(cd DICE_Causal && python3 -m pytest -q dice_causal/tests)                       # 10 tests
(cd DICE_Causal/D2 && OMP_NUM_THREADS=1 python3 run_d2.py --workers 4 2>&1 | tee d2_run.log)   # ~39 min on 4 vCPU
(cd DICE_Causal/D2 && python3 summarise_d2.py)                                   # -> results/D2_summary.csv, D2_gate.json
(cd DICE_Causal/D2 && OMP_NUM_THREADS=1 python3 diagnostics/diagnose_typeI.py --reps 60)   # failure diagnosis, ~2 min
(cd GCMR_Legacy/G1 && OMP_NUM_THREADS=1 python3 G1_ablation.py --workers 1 --out results)
(cd MIRAGE_MNAR/M1 && python3 M1_lp_solver.py)
(cd MIRAGE_MNAR/M1 && python3 M1_factorized_exploratory.py)
python3 plots/make_wave1_plots.py

# ---------------- Wave 1b (user-approved options A and B) ----------------
(cd DICE_Causal && python3 -m pytest -q dice_causal/tests)                       # 17 tests
(cd DICE_Causal/D2bis && OMP_NUM_THREADS=1 python3 run_d2bis.py --workers 4 --out results 2>&1 | tee d2bis_run.log)   # ~29 min, 4 vCPU
(cd DICE_Causal/D2bis && python3 summarise_d2bis.py)                             # -> results/D2bis_summary.csv, D2bis_gate.json
python3 plots/make_wave1_plots.py
# MF0 is a literature audit (no code).
