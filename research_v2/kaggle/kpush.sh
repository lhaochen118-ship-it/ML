#!/usr/bin/env bash
# usage: kpush.sh <kaggle_user> <job_tag> <gpu:0|1|machine_shape e.g. NvidiaL4, NvidiaRtxPro6000> <command...>
# Token is read from ~/.kaggle/tokens/<user> (outside the repo, never committed).
set -e
U=$1; JOB=$2; GPU=$3; shift 3
HERE=$(cd "$(dirname "$0")" && pwd)
G=""; [ "$GPU" = "1" ] && G="--gpu"; case "$GPU" in 0|1) ;; *) G="--accel $GPU";; esac
python3 "$HERE/build_kernel.py" --job "$JOB" --user "$U" $G --cmd "$*" --dest "$HERE/build" >/dev/null
KAGGLE_USERNAME=$U KAGGLE_API_TOKEN=$(cat ~/.kaggle/tokens/$U) kaggle kernels push -p "$HERE/build/research-v2-${JOB,,}"
