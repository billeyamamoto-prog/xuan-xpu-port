#!/bin/bash
# Phase 18: build every non-object target individually in the b70 build, logging pass/fail.
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
cd /tmp/xuan-xpu-p18-clean/xpu-superbuild/build/b70 || exit 1
LOGDIR=${LOGDIR:-/tmp/xuan-xpu-p18-clean/logs}; mkdir -p "$LOGDIR"
targets=$(make help 2>/dev/null | sed -n 's/^\.\.\. //p' \
  | grep -v '\.o$\|/fast$\|^all \|^all$\|^clean$\|^depend$\|edit_cache\|^install\|list_install\|rebuild_cache\|^all \|default' \
  | sort)
: > "$LOGDIR/target_status.txt"
for t in $targets; do
  [ "$t" = "all" ] && continue
  log="$LOGDIR/build_${t}.log"
  if make "$t" -j 6 > "$log" 2>&1; then
    echo "BUILT $t" | tee -a "$LOGDIR/target_status.txt"
  else
    echo "FAILED $t" | tee -a "$LOGDIR/target_status.txt"
  fi
done
