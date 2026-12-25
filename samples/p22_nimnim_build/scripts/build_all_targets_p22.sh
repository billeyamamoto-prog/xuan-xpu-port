#!/bin/bash
# Phase 22: build every non-object target individually in the b70 build, logging pass/fail.
source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1
P22=${1:-/tmp/xuan-xpu-p22}
LOGDIR=${2:-$P22/logs}; mkdir -p "$LOGDIR"
cd "$P22/xpu-superbuild/build/b70" || exit 1
make help 2>/dev/null | sed -n "s/^\.\.\. //p" \
  | grep -v "\.o$\|/fast$\|^all \|^all$\|^clean$\|^depend$\|edit_cache\|^install\|list_install\|rebuild_cache\|default\|^Continuous\|^Experimental\|^Nightly\|^test$\|^install/strip\|^install/local" \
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
echo done
