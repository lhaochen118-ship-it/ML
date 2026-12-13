#!/bin/bash
# D3 launch (preset rev2). Run from research_v2/kaggle after the D2 rev2 gate is PASS or INCONCLUSIVE.
set -e; cd "$(dirname "$0")"
R="python DICE_Causal/scripts/d3_run.py --preset rev2 --n 2000 --out /kaggle/working/D3"
bash kpush.sh caohuyen74 d3-p20-null 0 "$R --p 20 --regime null_only --reps 50"
bash kpush.sh caohuyen74 d3-p20-sparse 0 "$R --p 20 --regime sparse_direct --reps 50"
bash kpush.sh caohuyen74 d3-p50-null 0 "$R --p 50 --regime null_only --reps 50"
bash kpush.sh caohuyen74 d3-p50-sparse 0 "$R --p 50 --regime sparse_direct --reps 50"
bash kpush.sh duckzuykobip d3-p100-null-a 0 "$R --p 100 --regime null_only --reps 25 --rep0 0"
bash kpush.sh duckzuykobip d3-p100-null-b 0 "$R --p 100 --regime null_only --reps 25 --rep0 25"
bash kpush.sh duckzuykobip d3-p100-sparse-a 0 "$R --p 100 --regime sparse_direct --reps 25 --rep0 0"
bash kpush.sh duckzuykobip d3-p100-sparse-b 0 "$R --p 100 --regime sparse_direct --reps 25 --rep0 25"
# GPU ablation: MLP nuisance learner, batch-size fallback ladder 512,500,450,... recorded in run_metadata
bash kpush.sh caohuyen74 d3-gpu-mlp 1 "$R --p 20 --regime sparse_direct --reps 10 --learner mlp --modes oracle --procs 1"
