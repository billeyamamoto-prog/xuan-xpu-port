#!/usr/bin/env bash
# p46_run_smoke.sh — phase 46 (item 132) gated real-weights smoke runner.
# Preflight: dmesg reset/Oops baseline, xpu-smi, zombies, owner containers,
# uptime.  Runs ONE process under timeout; then post-checks the same; if the
# reset/Oops count grew or the process timed out/crashed -> STOP (rc 99) and
# the caller must not retry blindly.
set -u
STAGE="${1:-fp}"
TIMEOUT_S="${2:-120}"
OUT="/tmp/xuan-xpu-p46/logs"
mkdir -p "$OUT"
LOG="$OUT/smoke_${STAGE}_run.txt"
PRE="$OUT/smoke_${STAGE}_pre.txt"
POST="$OUT/smoke_${STAGE}_post.txt"

snapshot() {
    echo "== $(date -u +%FT%TZ) =="
    echo "-- uptime:"; uptime
    echo "-- engine resets:"; sudo -n dmesg 2>/dev/null | grep -c 'Engine reset'
    echo "-- Oops:"; sudo -n dmesg 2>/dev/null | grep -ci 'Oops'
    echo "-- zombies:"; ps -eo stat | grep -c '^Z' || true
    echo "-- owner containers:"; sudo -n docker ps --format '{{.Names}} {{.Status}}' 2>&1 | head -8
    echo "-- xpu-smi health/gpu util:"; sudo -n xpu-smi stats -d 0 2>&1 | grep -E 'Health Status|GPU Utilization|GPU Memory|Total Memory' | head -6
}
snapshot > "$PRE" 2>&1
echo "--- preflight ---"; cat "$PRE"

start() { date +%s.%N; }
BIN="/tmp/xuan-xpu-p46/bins/p46_smoke_${STAGE}"
CKPT="/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
T0=$(start)
timeout --signal=KILL "$TIMEOUT_S" "$BIN" "$CKPT" "$STAGE" > "$LOG" 2>&1
RC=$?
T1=$(start)
echo "--- smoke rc=$RC elapsed=$(echo "$T1 - $T0" | bc 2>/dev/null || echo '?') s ---"
cat "$LOG"
snapshot > "$POST" 2>&1
echo "--- postflight ---"; cat "$POST"

RESET_PRE=$(grep -A1 'engine resets' "$PRE" | tail -1)
RESET_POST=$(grep -A1 'engine resets' "$POST" | tail -1)
OOPS_PRE=$(grep -A1 'Oops' "$PRE" | tail -1)
OOPS_POST=$(grep -A1 'Oops' "$POST" | tail -1)
echo "== gate: resets $RESET_PRE -> $RESET_POST, Oops $OOPS_PRE -> $OOPS_POST, rc=$RC =="
if [ "$RC" -ne 0 ]; then echo "GATE: FAIL rc=$RC"; exit 99; fi
if [ "$RESET_PRE" != "$RESET_POST" ] || [ "$OOPS_PRE" != "$OOPS_POST" ]; then echo "GATE: FAIL reset/oops grew"; exit 99; fi
echo "GATE: PASS"
