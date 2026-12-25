#!/usr/bin/env bash
# Phase-92 (item 420): ONE gated spectral-tracing DiT run on /tmp/xuan-xpu-p92
#   P11_SPECTRAL=on|speed   (p11_run.py --stage dit, 8-step res_multistep, default micro1 lib)
# Same safety envelope as p82/p89/p90: timeout INT then KILL after 45 s grace;
# baseline must be clean (resets=0 oops=0 oom=0 zombies=0) else exit 4 (no run);
# single process / single queue / single handle; 2 s xpu-smi monitor sampler +
# 2 s host MemAvailable sampler; before/after gate snapshots; no retry.
# This stage runs the DiT ONLY (--stage dit); VAE decode is Phase 92.
# Extra gate vs p90: spectral mode on MUST print the spectral log line and MUST
# NOT print the fail-closed fallback line; latents sha256 == p90 anchor fails the
# byte-identical gate BY DESIGN for on/speed (expected difference) -> only the
# relL2 numeric gate (computed afterwards, CPU-only) decides quality.
# Phase-92 (item 420) changes vs p91:
#   * 1-step Stage-A A/B only: <steps> is 1; <spectral> off|on (on = FIX-1 patched);
#   * P11_SPECTRAL_DUMP is set for this run (<dump subdir under $RUN/dump/>);
#   * the "spectral mode=" log line is required for on, the fail-closed line forbidden;
#     latents sha != anchor expected for on (no quality gate; A/B metrics are host-side).
# usage: bash ./p92_run_ab1.sh <tag> <timeout_s> <steps:1> <sampler> <spectral:off|on> [dump_dir]
set -uo pipefail
R=/tmp/xuan-xpu-p92
TAG="${1:?tag}"; TO="${2:-1200}"; STEPS="${3:-8}"; SAMPLER="${4:-res_multistep}"; SPEC="${5:?spectral: on|speed|off}"
RUN="$R/runs/$TAG"
DUMP="${6:-$RUN/dump}"
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
case "$TAG" in */*|*..*) echo "FAIL: bad tag"; exit 2;; esac
case "$SPEC" in off|on) ;; *) echo "FAIL: bad spectral mode (Phase 92 A/B: off|on only): $SPEC"; exit 2;; esac
mkdir -p "$RUN/out"
GATE="$RUN/gate.log"
LAT_ANCHOR="$R/runs/p82_default_res8/out/final_latents.pt"
TE="$R/te_124f"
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
    echo "-- leftover p11_run.py(any tree)=$(pgrep -af "p11_run.py" | grep -v pgrep | wc -l)"
  }
}
cnt() { # cnt <kind>
  case "$1" in
    resets) sudo -n dmesg | grep -c "Engine reset";;
    oops)   sudo -n dmesg | grep -ciE "Oops|general protection fault";;
    oom)    sudo -n dmesg | grep -c "Out of memory: Killed process";;
    zombies) ps -eo stat= | grep -c "^Z";;
  esac
}
RES0=$(cnt resets); OOPS0=$(cnt oops); OOM0=$(cnt oom); Z0=$(cnt zombies)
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
export PYTHONUNBUFFERED=1
export P87_VENDOR="${P87_VENDOR:-$R/vendor_snapshot/ComfyUI}"
# Same defaults as p82 (P11_ATTN_MICRO unset -> lib default 1) and p89/p90 (no P11_VAE_* env).
# Explicitly unset any stray P11_* / P10_* toggle env from the caller, then set P11_SPECTRAL.
unset P11_ATTN_MICRO P11_ATTN_MICRO_ALIAS P11_ATTN_MICRO_CHUNK P10_USE_FUSED_KV P10_USE_FUSED_MLP P86_VAE_DECODE_PROF
unset P11_VAE_STREAM_MUX P11_VAE_TIMERS P11_VAE_ASYNC_IO P11_VAE_AUDIO_THREAD P11_VAE_STREAM_TIMEOUT_S
unset P11_SPECTRAL P11_SPECTRAL_DUMP P11_SPECTRAL_COMP P11_SPECTRAL_DOWN
export P11_SPECTRAL="$SPEC"
export P11_SPECTRAL_DUMP="$DUMP"
export P10_VSCALE="${P10_VSCALE:-0.000244140625}"
cat > "$RUN/env_snapshot.txt" <<ENV
$(date -Iseconds)
tag=$TAG steps=$STEPS sampler=$SAMPLER timeout=$TO spectral=$SPEC
P87_VENDOR=${P87_VENDOR:-<unset>}
P10_VSCALE=$P10_VSCALE P11_SPECTRAL=$P11_SPECTRAL P11_SPECTRAL_DUMP=$P11_SPECTRAL_DUMP P11_SPECTRAL_COMP=${P11_SPECTRAL_COMP-<unset>=0} P11_SPECTRAL_DOWN=${P11_SPECTRAL_DOWN-<unset>=bilinear} P11_ATTN_MICRO=${P11_ATTN_MICRO-<unset>} P11_VAE_STREAM_MUX=${P11_VAE_STREAM_MUX-<unset>}
lib md5:
$(md5sum $R/build/libp10dit.so)
runner md5 (p92 = p91 + NIMNIM FIX-1 patch + read-only A/B dump; p91 = p91_runner.before_fix1; base p90 = p11_run.py.p90.orig):
$(md5sum $R/work/xpu/phase11/p11_run.py $R/work/xpu/phase11/p91_runner.before_fix1 $R/work/xpu/phase11/p11_run.py.p90.orig)
TE cache (reused; no TE stage in p11_run.py):
$(sha256sum $TE/cond.bf16 $TE/text_tags.i32 $TE/cond_meta.json)
latents anchor (p90 byte-identical anchor; NOT expected for on/speed):
$(sha256sum $LAT_ANCHOR)
python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)" 2>&1)
icpx: $(icpx --version 2>/dev/null | head -1)
ENV
cd "$R/work"
GATE_OK=1
echo "== TE stage: cache hit (te_124f/cond.bf16 sha256 $(sha256sum $TE/cond.bf16 | cut -c1-16)...; no TE stage re-run) ==" | tee -a "$GATE"
# ---------------------------------------------------------------- stage: DiT 8-step (`--stage dit`), ONE process
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage dit --te-dir "$TE" --out-dir "$RUN/out" \
  --frames 124 --width 1344 --height 768 --steps "$STEPS" --sampler "$SAMPLER" --seed 4242 \
  --nlayers 50 --chunk 0 --dit-lib "$R/build/libp10dit.so" --name "xuan_p92_$TAG" \
  > "$RUN/run_dit.log" 2>&1
rc_dit=$?
z1=$(date +%s.%N)
echo "$rc_dit" > "$RUN/rc_dit.txt"
echo "$(echo "$z1 - $z0" | bc)" > "$RUN/wall_dit.txt"
snap after_dit >> "$GATE" 2>&1
echo "STAGE dit: rc=$rc_dit wall=$(cat $RUN/wall_dit.txt) spectral=$SPEC" | tee -a "$GATE"
[ "$rc_dit" = "0" ] || { echo "*** DiT rc=$rc_dit — STOP (no retry) ***" | tee -a "$GATE"; GATE_OK=0; }
grep -q "stopping after latents" "$RUN/run_dit.log" || { echo "*** latents stop line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
[ -s "$RUN/out/final_latents.pt" ] || { echo "*** final_latents.pt missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
grep -q "finite=True/True" "$RUN/run_dit.log" || { echo "*** finite log line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
if grep -qE "Traceback|Error|FAILED" "$RUN/run_dit.log"; then echo "*** traceback/error string in log — STOP ***" | tee -a "$GATE"; GATE_OK=0; fi
if [ "$SPEC" != "off" ]; then
  grep -q "^\[orch\] spectral mode=$SPEC:" "$RUN/run_dit.log" || { echo "*** spectral mode log line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  if grep -q "spectral step failed" "$RUN/run_dit.log"; then echo "*** FAIL-CLOSED FALLBACK TRIGGERED in a spectral step — STOP ***" | tee -a "$GATE"; GATE_OK=0; fi
fi
SHA_DIT=$(sha256sum "$RUN/out/final_latents.pt" | cut -d' ' -f1)
echo "latents sha256=$SHA_DIT" | tee -a "$GATE"
echo "$SHA_DIT" > "$RUN/latents_sha256.txt"
if [ "$SPEC" = "off" ]; then
  [ "$SHA_DIT" = "a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0" ] || { echo "*** off: DiT latents sha256 != a211c114 anchor — STOP (parity gate) ***" | tee -a "$GATE"; GATE_OK=0; }
else
  [ "$SHA_DIT" != "a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0" ] || echo "note: latents byte-identical to anchor (unexpected for $SPEC; quality gate still applies)" | tee -a "$GATE"
fi
# ---------------------------------------------------------------- gate totals
RES1=$(cnt resets); OOPS1=$(cnt oops); OOM1=$(cnt oom); Z1=$(cnt zombies)
{
  echo "RESET_BEFORE=$RES0 RESET_AFTER=$RES1"
  echo "OOPS_BEFORE=$OOPS0 OOPS_AFTER=$OOPS1"
  echo "OOM_BEFORE=$OOM0 OOM_AFTER=$OOM1"
  echo "ZOMBIES_BEFORE=$Z0 ZOMBIES_AFTER=$Z1"
} >> "$GATE"
[ "$RES0" = "$RES1" ] || { echo "*** ENGINE RESET DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$OOPS0" = "$OOPS1" ] || { echo "*** OOPS DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$OOM0" = "$OOM1" ] || { echo "*** OOM DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
[ "$Z0" = "$Z1" ] || { echo "*** ZOMBIE DETECTED — STOP, do not retry, report ***"; GATE_OK=0; }
echo "DiT wall (spectral=$SPEC) = $(cat $RUN/wall_dit.txt)" | tee -a "$GATE"
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc_dit=$rc_dit, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})" | tee -a "$GATE"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
