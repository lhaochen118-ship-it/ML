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
