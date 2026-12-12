#!/usr/bin/env bash
# usage: kwait.sh user/slug [user/slug ...]  -> polls every 120s, exits when every kernel is terminal.
while true; do
  done_all=1; line=""
  for ks in "$@"; do
    U=${ks%%/*}
    st=$(KAGGLE_USERNAME=$U KAGGLE_API_TOKEN=$(cat ~/.kaggle/tokens/$U) kaggle kernels status "$ks" 2>&1 | grep -oiE 'complete|error|running|queued|cancel[a-z]*' | head -1)
    line="$line ${ks##*/}=$st"
    case "$st" in complete|COMPLETE|error|ERROR|cancel*|CANCEL*) ;; *) done_all=0;; esac
  done
  echo "$(date +%H:%M)$line"
  [ $done_all = 1 ] && break
  sleep 120
done
