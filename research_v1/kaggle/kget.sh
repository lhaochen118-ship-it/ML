#!/usr/bin/env bash
# usage: kget.sh user/slug dest_dir
U=${1%%/*}; mkdir -p "$2"
KAGGLE_USERNAME=$U KAGGLE_API_TOKEN=$(cat ~/.kaggle/tokens/$U) kaggle kernels output "$1" -p "$2" >/dev/null 2>&1
