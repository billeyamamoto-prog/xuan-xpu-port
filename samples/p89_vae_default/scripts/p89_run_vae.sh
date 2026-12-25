#!/usr/bin/env bash
# Phase-89 (item 390, Roadmap M1.4 close-out): ONE gated VAE-stage run on /tmp/xuan-xpu-p89 with the
# runner whose VAE toggles are ON BY DEFAULT (P11_VAE_STREAM_MUX / P11_VAE_ASYNC_IO / P11_VAE_AUDIO_THREAD;
# TIMERS default OFF) and NO P11_VAE_* env set: the default behavior is what is being validated.
# Same safety envelope as p83-p87 run scripts:
#   ONE process / ONE queue / ONE handle; timeout INT then KILL after 45 s grace;
#   baseline must be clean (resets=0 oops=0 oom=0 zombies=0) else exit 4 (no run);
#   single xpu-smi 2 s monitor sampler + 2 s host MemAvailable sampler;
#   before/after gate snapshot; no retry.
# p89 tree = p88 tree copy + the P89 default-ON flip (p11_run.py md5 a0e85412...; p88.orig a9289b8c...).
set -uo pipefail
R=/tmp/xuan-xpu-p89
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
# exports BEFORE the env snapshot
export PYTHONUNBUFFERED=1
export P87_VENDOR="${P87_VENDOR:-$R/vendor_snapshot/ComfyUI}"
# P89: NO P11_VAE_* toggle env is exported — the runner defaults (ON for STREAM_MUX/ASYNC_IO/AUDIO_THREAD,
# OFF for TIMERS) must take effect. Any stray P11_VAE_* in the caller env is unset on purpose.
unset P11_VAE_STREAM_MUX P11_VAE_TIMERS P11_VAE_ASYNC_IO P11_VAE_AUDIO_THREAD P11_VAE_STREAM_TIMEOUT_S
cat > "$RUN/env_snapshot.txt" <<ENV
$(date -Iseconds)
tag=$TAG timeout=$TO
P87_VENDOR=${P87_VENDOR:-<unset>} (P89: P11_VAE_* all UNSET -> runner defaults ON; defaults: STREAM_MUX=1 ASYNC_IO=1 AUDIO_THREAD=1 TIMERS=0)
P11_VAE_STREAM_MUX=${P11_VAE_STREAM_MUX-<unset>} P11_VAE_TIMERS=${P11_VAE_TIMERS-<unset>} P11_VAE_ASYNC_IO=${P11_VAE_ASYNC_IO-<unset>} P11_VAE_AUDIO_THREAD=${P11_VAE_AUDIO_THREAD-<unset>} P11_VAE_STREAM_TIMEOUT_S=${P11_VAE_STREAM_TIMEOUT_S-<unset>}
P86_VAE_DECODE_PROF=${P86_VAE_DECODE_PROF:-<unset>} P11_ATTN_MICRO=${P11_ATTN_MICRO:-<unset>} P10_VSCALE=${P10_VSCALE:-<unset>}
lib md5: $(md5sum $R/build/libp10dit.so 2>/dev/null)
src md5:
$(md5sum $R/work/xpu/phase11/p11_run.py $R/work/xpu/phase11/p11_run.py.p88.orig $R/work/xpu/phase11/p11_run.py.p87.1.orig $R/work/xpu/phase11/p11_run.py.p87.orig $R/work/xpu/phase11/p11_run.py.p85.orig)
vendor snapshot md5:
$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py.p87.orig $R/vendor_snapshot/ComfyUI/comfy/sd.py $R/vendor_snapshot/ComfyUI/comfy/ops.py)
latents: $(sha256sum $R/runs/p82_default_res8/out/final_latents.pt 2>/dev/null)
python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)" 2>&1)
icpx: $(icpx --version 2>/dev/null | head -1)
ENV
cd "$R/work"
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python xpu/phase11/p11_run.py \
  --stage vae --te-dir "$R/te_124f" --out-dir "$RUN/out" --latents-pt "$R/runs/p82_default_res8/out/final_latents.pt" \
  --frames 124 --width 1344 --height 768 --seed 4242 --name "xuan_p89_$TAG" \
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
# P89: default mode has P11_VAE_TIMERS OFF (default), so there is NO p84_segments block; check the
# default-path invariants instead: streaming enabled + not fell back + frames 124, and the
# enabled/decoded lines in the log (the p88 script required p84_segments because TIMERS was exported).
grep -q '"stream_mux": {"enabled": true, "fell_back": false, "frames": 124}' "$RUN/run.log" || { echo "*** stream_mux default-path invariant (enabled true / fell_back false / frames 124) missing — STOP, report ***"; GATE_OK=0; }
grep -q "stream mux: enabled (frames=124" "$RUN/run.log" || { echo "*** stream mux enabled line missing — STOP, report ***"; GATE_OK=0; }
grep -q "video decoded" "$RUN/run.log" || { echo "*** video decoded line missing — STOP, report ***"; GATE_OK=0; }
grep -q "audio decoded" "$RUN/run.log" || { echo "*** audio decoded line missing (audio thread default ON) — STOP, report ***"; GATE_OK=0; }
if grep -q "stream mux FAILED\|stream mux: DISABLED" "$RUN/run.log"; then echo "*** fallback/DISABLED message in log — STOP, report ***"; GATE_OK=0; fi
ls -l "$RUN/out" | grep -qE "\.mp4$" || { echo "*** mp4 output missing — STOP, report ***"; GATE_OK=0; }
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc=$rc, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
