#!/bin/bash
# Starts the V15 orchestrator detached. Needs QLAB_ACC_ENV in the environment of THIS command only (never a file).
cd /home/user/Quantization-AI-/experiments/qlab || exit 1
export QLAB_PLAN=${QLAB_PLAN:-$PWD/plan_v15.json} QLAB_WORK=/tmp/qlab_work QLAB_RESULTS=/home/user/Quantization-AI-/experiments/results
[ -n "$QLAB_ACC_ENV" ] || { echo "QLAB_ACC_ENV empty: refuse to start with 0 accounts (QL-A57)"; exit 1; }
pgrep -f "python3 orchestrate.py" >/dev/null && { echo "already running"; exit 0; }
setsid nohup python3 orchestrate.py >> /tmp/qlab_work/orch.out 2>&1 < /dev/null &
echo "started pid $!"
