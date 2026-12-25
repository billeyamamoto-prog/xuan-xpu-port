#!/usr/bin/env bash
# p51_gate.sh — phase 51 (item 149) gated runner (one GPU process at a time).
# usage: OUT=/tmp/xuan-xpu-p51_logs p51_gate.sh <label> <timeout_s> <cmd...>
set -u
LABEL="${1:?label}"; TIMEOUT_S="${2:?timeout}"; shift 2
OUT="${OUT:-/tmp/xuan-xpu-p51_logs}"; mkdir -p "$OUT"
LOG="$OUT/${LABEL}_run.txt"; PRE="$OUT/${LABEL}_pre.txt"; POST="$OUT/${LABEL}_post.txt"
snap() {
  echo "== $(date -u +%FT%TZ) =="; uptime
  echo "engine_resets=$(sudo -n dmesg | grep -c 'Engine reset')"
  echo "oops=$(sudo -n dmesg | grep -ciE 'Oops|general protection fault')"
  echo "oom=$(sudo -n dmesg | grep -c 'Out of memory: Killed process')"
  echo "zombies=$(ps -eo stat | grep -c '^Z')"
  echo "-- mem: $(free -m | sed -n 2p)"
  sudo -n docker ps --format '{{.Names}} {{.Status}}' 2>&1 | grep -ci healthy | sed 's/^/-- healthy: /'
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E 'GPU Utilization|GPU Memory Used' | head -4
}
snap > "$PRE" 2>&1; echo "--- preflight ---"; cat "$PRE"
T0=$(date +%s)
timeout --signal=KILL "$TIMEOUT_S" "$@" > "$LOG" 2>&1; RC=$?
T1=$(date +%s)
echo "--- rc=$RC elapsed=$((T1-T0)) s ---"; cat "$LOG"
snap > "$POST" 2>&1; echo "--- postflight ---"; cat "$POST"
R1=$(sed -n 's/^engine_resets=//p' "$PRE" | head -1); R2=$(sed -n 's/^engine_resets=//p' "$POST" | head -1)
O1=$(sed -n 's/^oops=//p' "$PRE" | head -1); O2=$(sed -n 's/^oops=//p' "$POST" | head -1)
Z1=$(sed -n 's/^zombies=//p' "$PRE" | head -1); Z2=$(sed -n 's/^zombies=//p' "$POST" | head -1)
M1=$(sed -n 's/^oom=//p' "$PRE" | head -1); M2=$(sed -n 's/^oom=//p' "$POST" | head -1)
echo "== gate: resets $R1 -> $R2, Oops $O1 -> $O2, oom $M1 -> $M2, zombies $Z1 -> $Z2, rc=$RC =="
[ "$RC" -ne 0 ] && { echo "GATE: FAIL rc=$RC"; exit 99; }
if [ "$R1" != "$R2" ] || [ "$O1" != "$O2" ]; then echo "GATE: FAIL reset/oops grew"; exit 99; fi
[ "$Z2" -gt "$Z1" ] && { echo "GATE: FAIL zombies grew"; exit 98; }
echo "GATE: PASS"
