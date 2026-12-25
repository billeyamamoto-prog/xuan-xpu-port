#!/usr/bin/env bash
# Phase-85 (item 350): gated VAE-stage run on /tmp/xuan-xpu-p85 with the NIMNIM
# host-side toggles applied to p11_run.py (P11_VAE_TIMERS / P11_VAE_ASYNC_IO /
# P11_VAE_AUDIO_THREAD; all default OFF in the tree; B1 exports all three = 1).
#   usage: bash ./p85_run_vae.sh <tag> <timeout_s>
# Same safety envelope as Phase-83 p83_run_vae.sh / Phase-84 p84_run_vae.sh:
#   ONE process / ONE queue / ONE handle; timeout INT then KILL after 45 s grace;
#   baseline must be clean (resets=0 oops=0 oom=0 zombies=0) else exit 4 (no run);
#   single xpu-smi 2 s monitor sampler + 2 s host MemAvailable sampler;
#   before/after gate snapshot; no retry.
# No profiling hooks in this tree (p83 tree + NIMNIM patch only) -> no P84_PROF.
set -uo pipefail
R=/tmp/xuan-xpu-p85
TAG="${1:?tag}"; TO="${2:-900}"
RUN="$R/runs/$TAG"
[ -e "$RUN" ] && { echo "FAIL: run dir exists: $RUN"; exit 2; }
case "$TAG" in */*|*..*) echo "FAIL: bad tag"; exit 2;; esac
mkdir -p "$RUN/out"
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
    echo "-- leftover p85 python=$(pgrep -af "xpu/phase11/p11_run.py" | grep -v pgrep | wc -l)"
    echo "-- leftover p11_run.py(any tree)=$(pgrep -af "p11_run.py" | grep -v pgrep | wc -l)"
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
# NOTE: the exports must precede the snapshot heredoc (the recorded run had them after -> the
# snapshot printed <unset>; the effective toggles are proven by timings_vae.json p84_segments).
export P11_VAE_TIMERS="${P11_VAE_TIMERS:-1}"
export P11_VAE_ASYNC_IO="${P11_VAE_ASYNC_IO:-1}"
export P11_VAE_AUDIO_THREAD="${P11_VAE_AUDIO_THREAD:-1}"
cat > "$RUN/env_snapshot.txt" <<ENV
$(date -Iseconds)
tag=$TAG timeout=$TO
P11_VAE_TIMERS=${P11_VAE_TIMERS:-<unset>} P11_VAE_ASYNC_IO=${P11_VAE_ASYNC_IO:-<unset>} P11_VAE_AUDIO_THREAD=${P11_VAE_AUDIO_THREAD:-<unset>}
P11_ATTN_MICRO=${P11_ATTN_MICRO:-<unset>} P11_ATTN_MICRO_ALIAS=${P11_ATTN_MICRO_ALIAS:-<unset>} P11_ATTN_MICRO_CHUNK=${P11_ATTN_MICRO_CHUNK:-<unset>} P10_VSCALE=${P10_VSCALE:-<unset>}
P10_VAE_TILE_SIZE=${P10_VAE_TILE_SIZE:-<unset>} P10_VAE_CONV3D_ANY=${P10_VAE_CONV3D_ANY:-<unset>} P10_VAE_WEIGHT_RESIDENT=${P10_VAE_WEIGHT_RESIDENT:-<unset>} P10_VAE_OVERLAP_AUDIO_MUX=${P10_VAE_OVERLAP_AUDIO_MUX:-<unset>}
R9700_VAE_PROFILE=${R9700_VAE_PROFILE:-<unset>}
lib md5: $(md5sum $R/build/libp10dit.so)
src md5: $(md5sum $R/work/xpu/phase11/p11_run.py $R/work/xpu/phase11/p11_run.py.p85.orig $R/work/xpu/phase8/p8_run.py $R/work/xpu/phase6/p6_layout.py)
patcher: $(md5sum $R/p85_nimnim/p11_vae_stage_p84.patch)
latents: $(sha256sum $R/runs/p82_default_res8/out/final_latents.pt)
python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)" 2>&1)
icpx: $(icpx --version 2>/dev/null | head -1)
ENV
cd "$R/work"
export PYTHONUNBUFFERED=1
export P11_VAE_TIMERS="${P11_VAE_TIMERS:-1}"
export P11_VAE_ASYNC_IO="${P11_VAE_ASYNC_IO:-1}"
export P11_VAE_AUDIO_THREAD="${P11_VAE_AUDIO_THREAD:-1}"
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage vae --te-dir "$R/te_124f" --out-dir "$RUN/out" --latents-pt "$R/runs/p82_default_res8/out/final_latents.pt" \
  --frames 124 --width 1344 --height 768 --seed 4242 --name "xuan_p85_$TAG" \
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
grep -q "vae timings:" "$RUN/run.log" || { echo "*** vae timings line missing — STOP, report ***"; GATE_OK=0; }
grep -q "p84_segments" "$RUN/run.log" || { echo "*** p84_segments missing — STOP, report ***"; GATE_OK=0; }
ls -l "$RUN/out" | grep -qE "\.mp4$" || { echo "*** mp4 output missing — STOP, report ***"; GATE_OK=0; }
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc=$rc, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
