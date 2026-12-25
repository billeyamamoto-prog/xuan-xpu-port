#!/usr/bin/env bash
# Phase-85 B2 (optional): SDPA backend probe — ONE gated run on /tmp/xuan-xpu-p85.
#   usage: bash ./p85_run_sdpa_probe.sh <tag> <timeout_s>
# Same safety envelope as p85_run_vae.sh / p83_run_vae.sh:
#   ONE process / ONE queue / ONE handle; timeout INT then KILL after 45 s grace;
#   baseline must be clean (resets=0 oops=0 oom=0 zombies=0) else exit 4 (no run);
#   single xpu-smi 2 s monitor sampler + 2 s host MemAvailable sampler;
#   before/after gate snapshot; no retry.
# Runs p85_nimnim/p85_sdpa_probe.py: part A standalone SDPA shape check (default
# + sdpa_kernel attempts), part B one-chunk (7 latents) decode under
# torch.profiler(CPU+XPU).  No vendor edit, no p11_run.py change.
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
    echo "-- leftover p85 python=$(pgrep -af "p85_sdpa_probe.py" | grep -v pgrep | wc -l)"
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
( while true; do echo "RAW,$(date +%s.%N)"; sudo -n xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 2; done ) >>"$RUN/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"; sleep 2; done ) >>"$RUN/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT
cat > "$RUN/env_snapshot.txt" <<ENV
$(date -Iseconds)
tag=$TAG timeout=$TO
probe=p85_sdpa_probe.py (partA standalone SDPA (1,32,1797,64) bf16 default + sdpa_kernel attempts; partB one-chunk decode video_latent[:, :, :7] under torch.profiler CPU+XPU)
src md5: $(md5sum $R/p85_nimnim/p85_sdpa_probe.py $R/work/xpu/phase11/p11_run.py)
latents: $(sha256sum $R/runs/p82_default_res8/out/final_latents.pt)
python: $(/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import torch; print(torch.__version__)" 2>&1)
ENV
cd "$R"
export PYTHONUNBUFFERED=1
z0=$(date +%s.%N)
timeout -k 45 --signal=INT "$TO" /home/imbelliz/h3-intel/.venv-xpu/bin/python p85_nimnim/p85_sdpa_probe.py \
  --latents-pt "$R/runs/p82_default_res8/out/final_latents.pt" --out "$RUN/sdpa_probe.json" \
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
[ -s "$RUN/sdpa_probe.json" ] || { echo "*** sdpa_probe.json missing/empty — STOP, report ***"; GATE_OK=0; }
if [ "$GATE_OK" = "1" ]; then
  echo "GATE: PASS (rc=$rc, resets ${RES0}->${RES1}, oops ${OOPS0}->${OOPS1}, oom ${OOM0}->${OOM1}, zombies ${Z0}->${Z1})"
else
  echo "GATE: FAIL — do not retry"; exit 1
fi
