#!/usr/bin/env bash
# Phase-90 (item 400): ONE gated full end-to-end sequence on /tmp/xuan-xpu-p90
#   TE cache hit (p11_1344x768_124f te cache; no TE stage rerun) -> DiT 8-step full cell
#   (p11_run.py --stage dit, default P11_ATTN_MICRO=1 via libp10dit.so) -> VAE stage
#   (p11_run.py --stage vae, p89 default toggles ON: STREAM_MUX / ASYNC_IO / AUDIO_THREAD)
# Stages run STRICTLY sequentially (one active GPU process at a time; single process /
# single queue / single handle per stage).  No retry: a failed stage stops the sequence.
# Safety envelope (same as p82/p89): timeout INT then KILL after 45 s grace; baseline must
# be clean (resets=0 oops=0 oom=0 zombies=0) else exit 4 (no run); single xpu-smi 2 s
# monitor sampler + 2 s host MemAvailable sampler; before/after gate snapshots.
# p90 tree = p89 tree copy (p11_run.py md5 a0e85412...; libp10dit.so md5 7451dda5...).
# usage: bash ./p90_run_e2e.sh <tag> <timeout_s> <steps:SAMPLER>   e.g. e2e_default_124f 1200 res_multistep
set -uo pipefail
R=/tmp/xuan-xpu-p90
TAG="${1:?tag}"; TO="${2:-1200}"; STEPS="${3:-8}"; SAMPLER="${4:-res_multistep}"
shift 4 || true
RUN="$R/runs/$TAG"
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
case "$TAG" in */*|*..*) echo "FAIL: bad tag"; exit 2;; esac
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
# P90: same defaults as p82 (P11_ATTN_MICRO unset -> lib default 1) and p89 (no P11_VAE_* env -> toggles ON,
# TIMERS OFF).  Explicitly unset any stray P11_* / P10_* toggle env from the caller.
unset P11_ATTN_MICRO P11_ATTN_MICRO_ALIAS P11_ATTN_MICRO_CHUNK P10_USE_FUSED_KV P10_USE_FUSED_MLP P86_VAE_DECODE_PROF
unset P11_VAE_STREAM_MUX P11_VAE_TIMERS P11_VAE_ASYNC_IO P11_VAE_AUDIO_THREAD P11_VAE_STREAM_TIMEOUT_S
export P10_VSCALE="${P10_VSCALE:-0.000244140625}"
cat > "$RUN/env_snapshot.txt" <<ENV
$(date -Iseconds)
tag=$TAG steps=$STEPS sampler=$SAMPLER timeout=$TO
P87_VENDOR=${P87_VENDOR:-<unset>}
P10_VSCALE=$P10_VSCALE P11_ATTN_MICRO=${P11_ATTN_MICRO-<unset>} P11_VAE_STREAM_MUX=${P11_VAE_STREAM_MUX-<unset>} P11_VAE_TIMERS=${P11_VAE_TIMERS-<unset>} P11_VAE_ASYNC_IO=${P11_VAE_ASYNC_IO-<unset>} P11_VAE_AUDIO_THREAD=${P11_VAE_AUDIO_THREAD-<unset>}
lib md5:
$(md5sum $R/build/libp10dit.so)
src md5:
$(md5sum $R/work/xpu/phase11/p11_run.py $R/work/xpu/phase11/p11_run.py.p88.orig)
vendor snapshot md5:
$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py.p87.orig)
TE cache (reused; no TE stage in p11_run.py):
$(sha256sum $TE/cond.bf16 $TE/text_tags.i32 $TE/cond_meta.json)
latents anchor:
$(sha256sum $LAT_ANCHOR)
python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)" 2>&1)
icpx: $(icpx --version 2>/dev/null | head -1)
ENV
cd "$R/work"
GATE_OK=1
echo "== TE stage: cache hit (te_124f/cond.bf16 sha256 $(sha256sum $TE/cond.bf16 | cut -c1-16)...; no TE stage re-run) ==" | tee -a "$GATE"
# ---------------------------------------------------------------- stage 1: DiT 8-step (--stage dit)
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage dit --te-dir "$TE" --out-dir "$RUN/out" \
  --frames 124 --width 1344 --height 768 --steps "$STEPS" --sampler "$SAMPLER" --seed 4242 \
  --nlayers 50 --chunk 0 --dit-lib "$R/build/libp10dit.so" --name "xuan_p90_$TAG" \
  > "$RUN/run_dit.log" 2>&1
rc_dit=$?
z1=$(date +%s.%N)
echo "$rc_dit" > "$RUN/rc_dit.txt"
echo "$(echo "$z1 - $z0" | bc)" > "$RUN/wall_dit.txt"
snap after_dit >> "$GATE" 2>&1
echo "STAGE dit: rc=$rc_dit wall=$(cat $RUN/wall_dit.txt)" | tee -a "$GATE"
[ "$rc_dit" = "0" ] || { echo "*** DiT rc=$rc_dit — STOP the sequence (no VAE, no retry) ***" | tee -a "$GATE"; GATE_OK=0; }
grep -q "stopping after latents" "$RUN/run_dit.log" || { echo "*** latents stop line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
[ -s "$RUN/out/final_latents.pt" ] || { echo "*** final_latents.pt missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
SHA_DIT=$(sha256sum "$RUN/out/final_latents.pt" | cut -d' ' -f1)
echo "latents sha256=$SHA_DIT" | tee -a "$GATE"
[ "$SHA_DIT" = "a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0" ] || { echo "*** DiT latents sha256 != a211c114 anchor — STOP (parity gate) ***" | tee -a "$GATE"; GATE_OK=0; }
# ---------------------------------------------------------------- stage 2: VAE (--stage vae; default toggles ON)
if [ "$GATE_OK" = "1" ]; then
  z0=$(date +%s.%N)
  timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
    --stage vae --te-dir "$TE" --out-dir "$RUN/out" --latents-pt "$RUN/out/final_latents.pt" \
    --frames 124 --width 1344 --height 768 --seed 4242 --name "xuan_p90_$TAG" \
    > "$RUN/run_vae.log" 2>&1
  rc_vae=$?
  z1=$(date +%s.%N)
  echo "$rc_vae" > "$RUN/rc_vae.txt"
  echo "$(echo "$z1 - $z0" | bc)" > "$RUN/wall_vae.txt"
  snap after_vae >> "$GATE" 2>&1
  echo "STAGE vae: rc=$rc_vae wall=$(cat $RUN/wall_vae.txt)" | tee -a "$GATE"
  [ "$rc_vae" = "0" ] || { echo "*** VAE rc=$rc_vae — STOP (no retry) ***" | tee -a "$GATE"; GATE_OK=0; }
  grep -q '"stream_mux": {"enabled": true, "fell_back": false, "frames": 124}' "$RUN/run_vae.log" || { echo "*** stream_mux default-path invariant missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  grep -q "stream mux: enabled (frames=124" "$RUN/run_vae.log" || { echo "*** stream mux enabled line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  grep -q "video decoded" "$RUN/run_vae.log" || { echo "*** video decoded line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  grep -q "audio decoded" "$RUN/run_vae.log" || { echo "*** audio decoded line missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  if grep -q "stream mux FAILED\|stream mux: DISABLED" "$RUN/run_vae.log"; then echo "*** fallback/DISABLED message in log — STOP ***" | tee -a "$GATE"; GATE_OK=0; fi
  OUTNAME="xuan_p90_${TAG}"
  ls -l "$RUN/out" | grep -qE "$OUTNAME\.mp4$" || { echo "*** mp4 output missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  [ -s "$RUN/out/$OUTNAME.wav" ] || { echo "*** wav output missing — STOP ***" | tee -a "$GATE"; GATE_OK=0; }
  echo "outputs:" | tee -a "$GATE"
  ( cd "$RUN/out" && sha256sum "$OUTNAME.mp4" "$OUTNAME.wav" frames_uint8.npy preview_*.png final_latents.pt 2>&1 ) | tee -a "$GATE"
else
  echo "STAGE vae: SKIPPED (DiT gate failed)" | tee -a "$GATE"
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
TOTDIR=""
if [ -f "$RUN/wall_vae.txt" ]; then
  echo "E2E wall (dit+vae) = $(echo "$(cat $RUN/wall_dit.txt) + $(cat $RUN/wall_vae.txt)" | bc)" | tee -a "$GATE"
else
  echo "E2E wall (dit only) = $(cat $RUN/wall_dit.txt)" | tee -a "$GATE"
fi
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc_dit=$rc_dit rc_vae=${rc_vae:-NA}, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
