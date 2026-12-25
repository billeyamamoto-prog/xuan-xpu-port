#!/usr/bin/env bash
# Phase-79: gated tiny-shape parity gate run on /tmp/xuan-xpu-p79 (RNE bf16_round
# + shared dense rope helper + optional P10_FUSED_KV_DIAG diagnostic).
#   usage: bash ./p79_run_gate.sh <tag> <timeout_s> <script> [args...]
#   e.g.   bash ./p79_run_gate.sh p79_gate 300 p74_smoke.py build/libp10dit.so out/smoke_p79_rne 128 0
# Rules: ONE process / ONE queue / ONE handle; timeout INT then KILL after 45 s grace;
#   baseline must be clean (resets=0 oops=0 oom=0 zombies=0); single xpu-smi monitor
#   sampler (2 s); gate before/after; no retry.
set -uo pipefail
R=/tmp/xuan-xpu-p79
TAG="${1:?tag}"; TO="${2:-300}"; shift 2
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
    echo "uptime=$(uptime | sed "s/^ *//")"
    sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|GPU Memory Used|GPU Power|GPU Core Temperature|GPU Memory Temperature" | head -6
    echo "-- xpu-smi ps nodata=$(xpu-smi ps 2>&1 | grep -c "No data")"
    echo "-- leftover p11 python=$(pgrep -af "xpu/phase11/p11_run.py" | grep -v pgrep | wc -l)"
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
( while true; do echo "RAW,$(date +%s.%N)"; sudo -n xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 2; done ) >>"$RUN/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"; sleep 2; done ) >>"$RUN/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
{
  date -Iseconds
  echo "tag=$TAG timeout=$TO cmd=$* "
  echo "P10_USE_FUSED_KV=${P10_USE_FUSED_KV:-<unset>} P10_USE_FUSED_MLP=${P10_USE_FUSED_MLP:-<unset>} P10_FUSED_PARITY_GATE=${P10_FUSED_PARITY_GATE:-<unset>}"
  echo "P11_ATTN_MICRO=${P11_ATTN_MICRO:-<unset>} P10_VSCALE=${P10_VSCALE:-<unset>}"
  echo "P68_OPT_FAST=${P68_OPT_FAST:-<unset>} P68_OPT_TILE=${P68_OPT_TILE:-<unset>} P71_OPT_PAR=${P71_OPT_PAR:-<unset>} P68_OPT_WARMUP=${P68_OPT_WARMUP:-<unset>} P69_KV_SLM_CAP=${P69_KV_SLM_CAP:-<unset>} P69_MLP_SLM_CAP=${P69_MLP_SLM_CAP:-<unset>}"
  echo "P10_FUSED_FC1_F32=${P10_FUSED_FC1_F32:-<unset>} (P79: unset/0 => fused MLP fc1 bf16 output = dense parity)"
  echo "P10_FUSED_KV_DIAG=${P10_FUSED_KV_DIAG:-<unset>} P10_DIAG_NOCOS=${P10_DIAG_NOCOS:-<unset>}"
  echo "lib md5: $(md5sum $R/build/libp10dit.so)"
  echo "src md5: $(md5sum $R/src/p10_long_dit.cpp $R/src/dit_perf_opt.cpp $R/src/dit_perf_opt.hpp $R/src/p11_attn_micro.cpp $R/src/p11_attn_micro.hpp $R/src/xpu_i8_gemm.cpp)"
  echo "python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)" 2>&1)"
  echo "icpx: $(icpx --version 2>/dev/null | head -1)"
} >> "$RUN/env_snapshot.txt"
cd "$R"
export PYTHONUNBUFFERED=1
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python "$@" > "$RUN/run.log" 2>&1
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
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc=$rc, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
