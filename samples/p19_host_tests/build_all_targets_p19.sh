#!/bin/bash
# Phase 19: build every non-object target individually in the b70 build, logging pass/fail.
# Usage: bash build_all_targets_p19.sh [/tmp/xuan-xpu-p19] [logdir]
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P19=${1:-/tmp/xuan-xpu-p19}
LOGDIR=${2:-$P19/logs}; mkdir -p "$LOGDIR"
cd "$P19/xpu-superbuild/build/b70" || exit 1
make help 2>/dev/null | sed -n 's/^\.\.\. //p' \
  | grep -v '\.o$\|/fast$\|^all \|^all$\|^clean$\|^depend$\|edit_cache\|^install\|list_install\|rebuild_cache\|default\|^Continuous\|^Experimental\|^Nightly\|^test$' \
  | sort > "$LOGDIR/targets.txt"
: > "$LOGDIR/target_status.txt"
while read -r t; do
  [ -z "$t" ] && continue
  log="$LOGDIR/build_${t}.log"
  if make "$t" -j 6 > "$log" 2>&1; then
    echo "BUILT $t" >> "$LOGDIR/target_status.txt"
  else
    echo "FAILED $t" >> "$LOGDIR/target_status.txt"
  fi
done < "$LOGDIR/targets.txt"
