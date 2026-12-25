#!/usr/bin/env bash
# p47_run_smoke.sh — phase 47 (item 134) gated standalone pipeline sample runner.
#
# Preflight: dmesg Engine reset / Oops baseline, xpu-smi, zombies, owner
# containers, uptime, MemAvailable.  Runs ONE process under `timeout` with a
# VRAM poll (xpu-smi) in the background; postflight checks the same; if the
# reset/Oops count grew, the process timed out/crashed, or a zombie appeared ->
# STOP (exit 99) and the caller must not retry blindly.
#
# usage: p47_run_smoke.sh <mode: t2va|ref2va> <timeout_s> [binary]
set -u
MODE="${1:-t2va}"
TIMEOUT_S="${2:-300}"
BIN="${3:-/tmp/xuan-xpu-p47/bins/p47_standalone_smoke}"
OUT="${OUT:-/tmp/xuan-xpu-p47/logs}"
OUTDIR="${OUTDIR:-/tmp/xuan-xpu-p47/out_${MODE}}"
mkdir -p "$OUT" "$OUTDIR"
LOG="$OUT/smoke_${MODE}_run.txt"
PRE="$OUT/smoke_${MODE}_pre.txt"
POST="$OUT/smoke_${MODE}_post.txt"
POLL="$OUT/smoke_${MODE}_vram_poll.txt"

snapshot() {
    echo "== $(date -u +%FT%TZ) =="
    echo "-- uptime:"; uptime
    echo "-- engine resets:"; sudo -n dmesg 2>/dev/null | grep -c 'Engine reset'
    echo "-- Oops:"; sudo -n dmesg 2>/dev/null | grep -ci 'Oops'
    echo "-- zombies:"; ps -eo stat | grep -c '^Z' || true
    echo "-- mem:"; free -m | head -2
    echo "-- owner containers:"; sudo -n docker ps --format '{{.Names}} {{.Status}}' 2>&1 | head -8
    echo "-- xpu-smi health/gpu util:"; sudo -n xpu-smi stats -d 0 2>&1 | grep -E 'Health Status|GPU Utilization|GPU Memory Used|Total Memory' | head -6
}
snapshot > "$PRE" 2>&1
echo "--- preflight ---"; cat "$PRE"

# VRAM poll (0.3 s interval) in the background
( for i in $(seq 1 1200); do sudo -n xpu-smi stats -d 0 2>/dev/null | grep "GPU Memory Used"; sleep 0.3; done ) > "$POLL" 2>&1 &
POLL_PID=$!

T0=$(date +%s.%N)
XPU_P47_TRACE=1 timeout --signal=KILL "$TIMEOUT_S" "$BIN" "$MODE" "$OUTDIR" > "$LOG" 2>&1
RC=$?
T1=$(date +%s.%N)
kill $POLL_PID 2>/dev/null; wait $POLL_PID 2>/dev/null
echo "--- smoke rc=$RC elapsed=$(echo "$T1 - $T0" | bc 2>/dev/null || echo '?') s ---"
cat "$LOG"
echo "--- vram peak: $(grep -o 'current: [0-9]*' "$POLL" | awk '{print $2}' | sort -n | tail -1) MiB ---"
snapshot > "$POST" 2>&1
echo "--- postflight ---"; cat "$POST"

RESET_PRE=$(grep -A1 'engine resets' "$PRE" | tail -1)
RESET_POST=$(grep -A1 'engine resets' "$POST" | tail -1)
OOPS_PRE=$(grep -A1 'Oops' "$PRE" | tail -1)
OOPS_POST=$(grep -A1 'Oops' "$POST" | tail -1)
ZOM_PRE=$(grep -A1 'zombies' "$PRE" | tail -1)
ZOM_POST=$(grep -A1 'zombies' "$POST" | tail -1)
echo "== gate: resets $RESET_PRE -> $RESET_POST, Oops $OOPS_PRE -> $OOPS_POST, zombies $ZOM_PRE -> $ZOM_POST, rc=$RC =="
if [ "$RC" -ne 0 ]; then echo "GATE: FAIL rc=$RC"; exit 99; fi
if [ "$RESET_PRE" != "$RESET_POST" ] || [ "$OOPS_PRE" != "$OOPS_POST" ]; then echo "GATE: FAIL reset/oops grew"; exit 99; fi
if [ "$ZOM_POST" -gt "$ZOM_PRE" ]; then echo "GATE: FAIL zombies grew"; exit 99; fi
echo "GATE: PASS"
