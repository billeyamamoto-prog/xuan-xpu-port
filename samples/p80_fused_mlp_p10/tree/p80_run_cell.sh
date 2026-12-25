#!/usr/bin/env bash
# Phase-80: gated 1-step MLP-only fused cell (P10_USE_FUSED_MLP=1, P10_USE_FUSED_KV=0) (p11_run.py --stage dit) on /tmp/xuan-xpu-p80 (copy of p79 tree; fused MLP on, KV off).
#   usage: bash ./p76_run_cell.sh <tag> <timeout_s> <steps> <sampler> <chunk> [extra env assignments...]
# Environment: P11_ATTN_MICRO (0 default old path / 3 = micro=1 + chunk 16384 when chunk=0),
#   P10_VSCALE (2^-12 = 0.000244140625), P10_USE_FUSED_KV/P10_USE_FUSED_MLP (default 0),
#   P68_OPT_FAST/TILE, P71_OPT_PAR, P68_OPT_WARMUP, P69_*_SLM_CAP, P66_PROFILE*,
#   P10_FUSED_PARITY_GATE, optional P10_DUMP_* etc.
# Rules: ONE process / ONE queue / ONE handle; timeout INT then KILL after 45 s grace;
#   baseline must be clean (resets=0 oops=0 oom=0 zombies=0); single xpu-smi monitor
#   sampler (2 s); gate before/after; no retry.
# Diff vs p75_run_cell.sh: R=/tmp/xuan-xpu-p80; --name xuan_p80_$TAG; leftover pgrep pattern allows p74/p75/p76.
set -uo pipefail
R=/tmp/xuan-xpu-p80
TAG="${1:?tag}"; TO="${2:-900}"; STEPS="${3:-8}"; SAMPLER="${4:-res_multistep}"; CHUNK="${5:-0}"
shift 5 || true
RUN="$R/runs/$TAG"
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
case "$TAG" in */*|*..*) echo "FAIL: bad tag"; exit 2;; esac
mkdir -p "$RUN"
GATE="$RUN/gate.log"
snap() {
  { echo "== $(date -u +%FT%TZ) $1 =="
    echo "engine_resets=$(sudo -n dmesg | grep -c "Engine reset")"
    echo "oops=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")"
    echo "oom=$(sudo -n dmesg | grep -c "Out of memory: Killed process")"
    echo "zombies=$(ps -eo stat= | grep -c "^Z")"
    echo "healthy=$(sudo -n docker ps --format "{{.Status}}" | grep -ci healthy)"
    echo "avail_mib=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"
    echo "uptime=$(uptime | sed 's/^ *//')"
    sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|GPU Memory Used|GPU Power|GPU Core Temperature|GPU Memory Temperature" | head -6
    echo "-- xpu-smi ps nodata=$(xpu-smi ps 2>&1 | grep -c "No data")"
    echo "-- leftover p79 python=$(pgrep -af "xpu/phase11/p11_run.py" | grep -v pgrep | wc -l)"
  }
}
RES0=$(sudo -n dmesg | grep -c "Engine reset")
OOPS0=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")
OOM0=$(sudo -n dmesg | grep -c "Out of memory: Killed process")
Z0=$(ps -eo stat= | grep -c "^Z")
snap baseline > "$GATE" 2>&1
if [ "$RES0" != "0" ] || [ "$OOPS0" != "0" ] || [ "$OOM0" != "0" ] || [ "$Z0" != "0" ]; then
  echo "FAIL: baseline not clean: resets=$RES0 oops=$OOPS0 oom=$OOM0 zombies=$Z0 (STOP; do not run)" | tee -a "$GATE"
  exit 4
fi
# 2 s xpu-smi sampler + host MemAvailable sampler
( while true; do echo "RAW,$(date +%s.%N)"; sudo -n xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 2; done ) >>"$RUN/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"; sleep 2; done ) >>"$RUN/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
cat > "$RUN/env_snapshot.txt" <<ENV
$(date -Iseconds)
tag=$TAG steps=$STEPS sampler=$SAMPLER chunk=$CHUNK timeout=$TO
P11_ATTN_MICRO=${P11_ATTN_MICRO:-<unset>} P10_VSCALE=${P10_VSCALE:-<unset>} P10_DUMP_QKVROPE=${P10_DUMP_QKVROPE:-<unset>} P10_DUMP_ATTN=${P10_DUMP_ATTN:-<unset>} P10_DBG_LAYER=${P10_DBG_LAYER:-<unset>} P10_USE_FUSED_KV=${P10_USE_FUSED_KV:-<unset>} P10_USE_FUSED_MLP=${P10_USE_FUSED_MLP:-<unset>} P10_FUSED_FC1_F32=${P10_FUSED_FC1_F32:-<unset>} P68_OPT_FAST=${P68_OPT_FAST:-<unset>} P68_OPT_TILE=${P68_OPT_TILE:-<unset>} P71_OPT_PAR=${P71_OPT_PAR:-<unset>} P68_OPT_WARMUP=${P68_OPT_WARMUP:-<unset>} P69_KV_SLM_CAP=${P69_KV_SLM_CAP:-<unset>} P69_MLP_SLM_CAP=${P69_MLP_SLM_CAP:-<unset>} P66_PROFILE_MAIN=${P66_PROFILE_MAIN:-<unset>} P66_PROFILE=${P66_PROFILE:-<unset>} P66_PROFILE_VERBOSE=${P66_PROFILE_VERBOSE:-<unset>} P10_FUSED_PARITY_GATE=${P10_FUSED_PARITY_GATE:-<unset>}
lib md5: $(md5sum $R/build/libp10dit.so)
src md5: $(md5sum $R/src/p10_long_dit.cpp $R/src/p11_attn_micro.cpp $R/src/p11_attn_micro.hpp)
python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c 'import torch; print(torch.__version__)' 2>&1)
icpx: $(icpx --version 2>/dev/null | head -1)
ENV
cd "$R/work"
export P10_VSCALE="${P10_VSCALE:-0.000244140625}"
export PYTHONUNBUFFERED=1
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage dit --te-dir "$R/te_124f" --out-dir "$RUN/out" \
  --frames 124 --width 1344 --height 768 --steps "$STEPS" --sampler "$SAMPLER" --seed 4242 \
  --nlayers 50 --chunk "$CHUNK" --dit-lib "$R/build/libp10dit.so" --name "xuan_p80_$TAG" \
  > "$RUN/run.log" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "$rc" > "$RUN/rc.txt"
echo "wall_s=$(echo "$z1 - $z0" | bc)" > "$RUN/wall.txt"
snap after >> "$GATE" 2>&1
RES1=$(sudo -n dmesg | grep -c "Engine reset")
OOPS1=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")
OOM1=$(sudo -n dmesg | grep -c "Out of memory: Killed process")
Z1=$(ps -eo stat= | grep -c "^Z")
{
  echo "RESET_BEFORE=$RES0 RESET_AFTER=$RES1"
  echo "OOPS_BEFORE=$OOPS0 OOPS_AFTER=$OOPS1"
  echo "OOM_BEFORE=$OOM0 OOM_AFTER=$OOM1"
  echo "ZOMBIES_BEFORE=$Z0 ZOMBIES_AFTER=$Z1"
} >> "$GATE"
GATE_OK=1
[ "$RES0" = "$RES1" ] || { echo "*** ENGINE RESET DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$OOPS0" = "$OOPS1" ] || { echo "*** OOPS DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$OOM0" = "$OOM1" ] || { echo "*** OOM DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$Z0" = "$Z1" ] || { echo "*** ZOMBIE DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$rc" = "0" ] || { echo "*** rc=$rc — STOP, do not retry, report ***"; GATE_OK=0; }
grep -q "stopping after latents" "$RUN/run.log" || { echo "*** latents stop line missing — STOP, report ***"; GATE_OK=0; }
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc=$rc, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
