#!/usr/bin/env bash
# Phase-72: THE single safe formal (monitor + gate + timeout) B70 test —
# native fused KV (+MLP) harness on /tmp/xuan-xpu-p72.
#
#   usage: bash ./p72_run_minharness.sh <tag> <timeout_s> <R> <mlp_blocks> <S> <Sp> [row_offset] [repeat]
#
# Fixes vs p64_run_minharness.sh: --S AND --Sp are now both forwarded to the
# native harness (the p64 script forwarded --S but never --Sp -> the harness
# kept its default Sp=64 < S=128 -> `bad case dims` rc=3 before any queue work).
# Also: --row-offset is forwarded (default 0), the monitor records GPU
# util/mem/power/temperature and host MemAvailable, and the gate log records
# reset/Oops/OOM/zombie/owner-health before+after and refuses to proceed if the
# baseline is not clean.
#
# Rules (unchanged):
#   * NEVER run the ASan/-O0 binary on the GPU (harness also refuses, rc=6).
#   * External timeout is INT first, KILL only after a 45 s grace — the
#     harness SIGINT handler DRAINS the queue before exiting.
#   * ONE process / ONE queue / ONE handle.  NO retry inside this script.
#   * STOP immediately on segfault / timeout / engine reset (0->1) / Oops /
#     SSH hang.  No reboot/poweroff.  Model weights are NOT loaded.
set -uo pipefail
# PHASE68: profiling is opt-in via env; this script defaults to the p68 PROFILE run:
#   P66_PROFILE=1 (stage timers) + P66_PROFILE_VERBOSE=1 (per-GEMM call log)
#   + P66_PROFILE_MAIN=1 (tile plan). Set P66_PROFILE=0 P66_PROFILE_VERBOSE=0 for p67 behaviour.
export P66_PROFILE=${P66_PROFILE:-1}
export P66_PROFILE_VERBOSE=${P66_PROFILE_VERBOSE:-1}
export P66_PROFILE_MAIN=${P66_PROFILE_MAIN:-1}
# PHASE68 static optimizations: default OFF (p67 parity path). P68_OPT_TILE=1 flips the compact
# prologue / in-place epilogue (compile-only validated in Phase 68; NOT run on GPU).
# PHASE70: P68_OPT_FAST=1 selects the fast epilogue (global sw_temp f32 + groupbuf ~1KB SLM;
# implies the compact prologue) -> MLP R_t=64 (1 tile at R=64); KV unchanged from p69 (rt=32).
export P68_OPT_FAST=${P68_OPT_FAST:-1}
export P68_OPT_TILE=${P68_OPT_TILE:-1}
# PHASE69: runtime SLM cap query (wrapper) + conservative per-kernel SLM budget:
#   B70 local_mem_size = 131,072 B; KV compact prologue 2,048 B/WG at rt=64 uses
#   EXACTLY the cap (no driver margin) -> cap KV to 65,536 B => rt=32 (2 tiles);
#   MLP compact epilogue 58,368 B/WG at rt=2 = 116,736 B has 14,336 B margin.
# PHASE70: with P68_OPT_FAST=1 the MLP epilogue SLM is 1,024 B/WG => MLP rt=64
#   (1 tile; SLM 65,536 B) with the 131,072 cap (unchanged env).
export P71_OPT_PAR=${P71_OPT_PAR:-1}
export P68_OPT_WARMUP=${P68_OPT_WARMUP:-1}
export P69_KV_SLM_CAP=${P69_KV_SLM_CAP:-65536}
export P69_MLP_SLM_CAP=${P69_MLP_SLM_CAP:-131072}
R=/tmp/xuan-xpu-p72
TAG="${1:-minharness_mlp_R64_p72_warmcold}"
TO="${2:-180}"
RROWS="${3:-64}"
MLP_BLOCKS="${4:-0}"
SEQ="${5:-128}"
SP="${6:-128}"
ROW_OFF="${7:-0}"
REPEAT="${8:-0}"
BIN_NATIVE="$R/bin/xpu_p72_minharness_native"
RUN=$R/runs/$TAG
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
[ -x "$BIN_NATIVE" ] || { echo "FAIL: missing native binary $BIN_NATIVE (build it first)"; exit 2; }
case "$TAG" in */*|*..*) echo "FAIL: bad tag"; exit 2;; esac
mkdir -p "$RUN"
GATE=$RUN/gate.log
snap() {
  { echo "== $(date -u +%FT%TZ) $1 =="
    echo "engine_resets=$(sudo -n dmesg | grep -c "Engine reset")"
    echo "oops=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")"
    echo "oom=$(sudo -n dmesg | grep -c "Out of memory: Killed process")"
    echo "zombies=$(ps -eo stat= | grep -c "^Z")"
    echo "healthy=$(sudo -n docker ps --format "{{.Status}}" | grep -ci healthy)"
    echo "-- avail_mib=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"
    free -m | head -2
    echo "-- uptime=$(uptime | sed 's/^ *//')"
    sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|GPU Memory Used|GPU Power|GPU Core Temperature|GPU Memory Util|Compute Engines Util" | head -8
    echo "-- xpu-smi ps nodata=$(xpu-smi ps 2>&1 | grep -c "No data")"
    echo "-- leftover p72 procs=$(pgrep -c -f "xpu_p72_minharness" || true)"
  }
}
# --- baseline gate: must be a clean boot (resets=0 / Oops=0 / OOM=0 / zombies=0) ---
RES0=$(sudo -n dmesg | grep -c "Engine reset")
OOPS0=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")
OOM0=$(sudo -n dmesg | grep -c "Out of memory: Killed process")
Z0=$(ps -eo stat= | grep -c "^Z")
snap baseline > "$GATE" 2>&1
if [ "$RES0" != "0" ] || [ "$OOPS0" != "0" ] || [ "$OOM0" != "0" ] || [ "$Z0" != "0" ]; then
  echo "FAIL: baseline not clean: resets=$RES0 oops=$OOPS0 oom=$OOM0 zombies=$Z0 (STOP; do not run)" | tee -a "$GATE"
  exit 4
fi
# 0.5 s sampling; read-only xpu-smi, does not touch the GPU workload.
( while true; do echo "RAW,$(date +%s.%N)"; sudo -n xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 0.5; done ) >>"$RUN/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"; sleep 0.5; done ) >>"$RUN/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
{
  echo "=== p72 minimal-harness run $(date -Iseconds) ==="
  echo "bin=$BIN_NATIVE md5=$(md5sum $BIN_NATIVE)"
  echo "src md5=$(md5sum $R/src/xpu_p57_fused_small_test.cpp)"
  echo "module md5=$(md5sum $R/src/dit_perf_opt.cpp)"
  echo "hpp md5=$(md5sum $R/include/xpu_dit_perf_opt/dit_perf_opt.hpp)"
  echo "ASAN_OPTIONS=${ASAN_OPTIONS:-<unset>}"
  echo "P66_PROFILE=${P66_PROFILE:-<unset>} P66_PROFILE_VERBOSE=${P66_PROFILE_VERBOSE:-<unset>} P66_PROFILE_MAIN=${P66_PROFILE_MAIN:-<unset>} P68_OPT_FAST=${P68_OPT_FAST:-<unset>} P68_OPT_TILE=${P68_OPT_TILE:-<unset>} P71_OPT_PAR=${P71_OPT_PAR:-<unset>} P68_OPT_WARMUP=${P68_OPT_WARMUP:-<unset>} P69_KV_SLM_CAP=${P69_KV_SLM_CAP:-<unset>} P69_MLP_SLM_CAP=${P69_MLP_SLM_CAP:-<unset>} P66_SCALAR_GEMM=${P66_SCALAR_GEMM:-<unset>} P67_F32_FC1_OUT=${P67_F32_FC1_OUT:-<unset>}"
  echo "argv: --mlp --R ${RROWS} --mlp-blocks ${MLP_BLOCKS} --S ${SEQ} --Sp ${SP} --row-offset ${ROW_OFF} --repeat ${REPEAT} --dump-rows"
  echo "ph72: P71 lane0-parallel + warm-up (same env as p71) + warm-vs-cold harness --repeat ${REPEAT} (1st call = cold, extra calls = warm; timing only, parity from 1st call); (prev ph71: p68c fast epilogue (P68_OPT_FAST=1) + p70 bot-2 PHASE70 lane0 WG-parallel (P71_OPT_PAR=1: ConvRot butterfly WG-parallel, rowmax WG tree reduce, RoPE WG/(row,head)+lane parallel, 32-WI WG / 256 B SLM/WG) + GEMM warm-up (P68_OPT_WARMUP=1, before timed tile loop); (prev: ph70: p68c fast epilogue (P68_OPT_FAST default 1 here; bot-2 sw_temp global f32 + groupbuf ~1KB SLM; implies compact prologue) + p69 runtime SLM cap query + P69_KV_SLM_CAP=65536 (KV rt=32) / P69_MLP_SLM_CAP=131072 (MLP rt=64, 1 tile at R=64)"
  "$(command -v g++)" --version | head -1
  set +u; source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true; set -u
  icpx --version 2>/dev/null | head -2
} > "$RUN/env_snapshot.txt" 2>&1
export SYCL_PI_LEVEL0_TRACING=0
# INT at $TO, KILL only +45 s later (grace for the drain path; must never fire).
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" "$BIN_NATIVE" --mlp --R "${RROWS}" --mlp-blocks "${MLP_BLOCKS}" --S "${SEQ}" --Sp "${SP}" --row-offset "${ROW_OFF}" --repeat "${REPEAT}" --dump-rows > "$RUN/harness.log" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "rc=$rc" > "$RUN/rc.txt"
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
# --- gate on harness.log: SUMMARY must exist with gate failures=0, RESULT must exist ---
SUM=$(grep -E "^SUMMARY: gate failures=" "$RUN/harness.log" 2>/dev/null | tail -1 || true)
GF=$(echo "$SUM" | sed -n 's/.*gate failures=\([0-9]*\).*/\1/p')
echo "---- p72 minharness result ----"
echo "rc=$rc wall=$(cat "$RUN/wall.txt") (expected <= 60 s)"
echo "resets: before=$RES0 after=$RES1 (MUST be equal)"
echo "oops: before=$OOPS0 after=$OOPS1 | oom: before=$OOM0 after=$OOM1 | zombies: before=$Z0 after=$Z1"
echo "SUMMARY line: '${SUM:-<missing>}' -> gate_failures=${GF:-<missing>}"
echo "harness.log stage lines:"; grep -E "\[STAGE\]|\[ABORT\]|RESULT|relL2|FATAL|REFUSING|ok=|SUMMARY|pointer audit|ALLROWS|queue device|case R=|P68REP|warm call|P68PROF" "$RUN/harness.log" || true
GATE_OK=1
[ "$RES0" = "$RES1" ] || { echo "*** ENGINE RESET DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$OOPS0" = "$OOPS1" ] || { echo "*** OOPS DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$OOM0" = "$OOM1" ] || { echo "*** OOM DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$Z0" = "$Z1" ] || { echo "*** ZOMBIE DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$rc" = "0" ] || { echo "*** rc=$rc — STOP, do not retry, report ***"; GATE_OK=0; }
if [ -z "$GF" ]; then echo "*** SUMMARY gate failures line missing — STOP, do not retry, report ***"; GATE_OK=0
elif [ "$GF" != "0" ]; then echo "*** gate failures=$GF — STOP, do not retry, report ***"; GATE_OK=0; fi
grep -qE "RESULT R=${RROWS}" "$RUN/harness.log" || { echo "*** RESULT line missing — STOP, report ***"; GATE_OK=0; }
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc=0, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1}, SUMMARY gate failures=0, RESULT present)"
else
  echo "GATE: FAIL — do not retry"
  exit 1
fi
