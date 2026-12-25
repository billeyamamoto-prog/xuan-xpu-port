#!/usr/bin/env bash
# Phase-75 pre/post-flight snapshot (read-only, no GPU work): resets/oops/oom/zombies,
# owner health, host MemAvailable, xpu-smi idle stats, /proc/meminfo, uptime.
# usage: bash p75_env_snapshot.sh <label> [outfile_dir]  (output file: <outfile_dir>/<label>.out; default .)
set -uo pipefail
LABEL="${1:-snap}"
OUTDIR="${2:-.}"
mkdir -p "$OUTDIR"
{
  echo "== $(date -u +%FT%TZ) $LABEL =="
  echo "engine_resets=$(sudo -n dmesg | grep -c "Engine reset")"
  echo "oops=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")"
  echo "oom=$(sudo -n dmesg | grep -c "Out of memory: Killed process")"
  echo "zombies=$(ps -eo stat= | grep -c "^Z")"
  echo "healthy=$(sudo -n docker ps --format "{{.Status}}" | grep -ci healthy)"
  echo "docker=$(sudo -n docker ps --format "{{.Names}} {{.Status}}" 2>&1 | tr '\n' ';')"
  echo "MemTotal_mib=$(awk "/MemTotal/{print int(\$2/1024)}" /proc/meminfo) avail_mib=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)"
  echo "uptime=$(uptime | sed 's/^ *//')"
  sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Utilization|GPU Memory Used|GPU Power|GPU Core Temperature|GPU Memory Temperature|GPU Frequency" | head -8
  echo "-- xpu-smi ps nodata=$(xpu-smi ps 2>&1 | grep -c "No data")"
  echo "-- leftover p11_run python=$(pgrep -af "xpu/phase11/p11_run.py" | grep -v pgrep | wc -l)"
  echo "-- /tmp/xuan-xpu-p75 exists=$([ -d /tmp/xuan-xpu-p75 ] && echo yes || echo no)"
  echo "-- /tmp/xuan-xpu-p74 exists=$([ -d /tmp/xuan-xpu-p74 ] && echo yes || echo no)"
} | tee "$OUTDIR/$LABEL.out"
