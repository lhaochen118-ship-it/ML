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
# GPU-only job (MLP nuisance learner): owner rules via kgpu.py - L4 x4 first (20-min queue limit, 3 re-pushes),
# RTX PRO 6000 if the account has no L4 x4 (40-min limit), then next account. Workers are pinned one-per-GPU
# round-robin (spawn), batch size from the fallback ladder 512, 500, 450, ... is logged per fit.
# A 1-rep smoke runs first inside the same session; the full run starts only if it succeeds.
G="python DICE_Causal/scripts/d3_run.py --preset rev2 --n 2000 --learner mlp --modes oracle --require-gpus 1"
GCMD="$G --p 20 --regime sparse_direct --reps 1 --out /kaggle/working/D3_smoke && \
$G --p 20 --regime null_only --reps 50 --out /kaggle/working/D3 && $G --p 20 --regime sparse_direct --reps 50 --out /kaggle/working/D3 && \
$G --p 50 --regime null_only --reps 50 --out /kaggle/working/D3 && $G --p 50 --regime sparse_direct --reps 50 --out /kaggle/working/D3"
nohup python3 kgpu.py --job d3-gpu-mlp --accounts caohuyen74,duckzuykobip,nhannguyen24 --cmd "$GCMD" > /tmp/claude-0/s/815862877350/scratchpad/kgpu_d3.log 2>&1 &
echo "GPU launcher pid $!"
