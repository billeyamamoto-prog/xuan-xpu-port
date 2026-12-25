#!/usr/bin/env bash
# p56 cell: Phase-11 runner DiT stage only (--stage dit) on the p56 tree.
# Same protocol cell as p52/p54 (1344x768, 124f, seed 4242, TE cached, dtic
# phase with P10_USE_FUSED_* default OFF).  Extra env knobs are passed through.
set -uo pipefail
TAG="$1"; TO="${2:-3600}"; STEPS="${3:-1}"; SAMPLER="${4:-res_multistep}"
ROOT=/tmp/xuan-xpu-p56
R=$ROOT/runs/$TAG
WORK=$ROOT/work
BUILD=$ROOT/build
VENV=/home/imbelliz/h3-intel/.venv-xpu/bin/python
TE_DIR=$ROOT/te_124f
FRAMES=124; WIDTH=1344; HEIGHT=768; SEED=4242; NLAYERS=50; CHUNK="${CHUNK:-8192}"
VSCALE="${VSCALE:-0.000244140625}"
[ -e "$R" ] && { echo "FAIL: run dir exists: $R"; exit 2; }
mkdir -p "$R"/{out,logs}
GATE=$R/gate.log
snap() {
  { echo "== $(date -u +%FT%TZ) $1 =="; echo "engine_resets=$(sudo -n dmesg | grep -c 'Engine reset')"; echo "oops=$(sudo -n dmesg | grep -ciE 'Oops|general protection fault')"; echo "oom=$(sudo -n dmesg | grep -c 'Out of memory: Killed process')"; echo "zombies=$(ps -eo stat= | grep -c '^Z')"; echo "healthy=$(sudo -n docker ps --format '{{.Status}}' | grep -ci healthy)"; echo "-- mem: $(free -m | sed -n 2p)"; echo "-- avail_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sudo -n xpu-smi stats -d 0 2>&1 | grep -E 'GPU Memory Used|GPU Utilization' | head -2; }
}
snap before > "$GATE" 2>&1
( while true; do echo "RAW,$(date +%s.%N)"; xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 2; done ) >>"$R/mon.log" 2>&1 &
MON_PID=$!
( while true; do echo "$(date +%s.%N),avail_mib,$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sleep 3; done ) >>"$R/host_mem.log" 2>&1 &
MEM_PID=$!
cleanup() { set +e; kill "$MON_PID" "$MEM_PID" 2>/dev/null; }
trap cleanup EXIT
{ echo "=== p56 cell env $(date -Iseconds) ==="; echo "work=$WORK build=$BUILD venv=$VENV"; echo "vscale=$VSCALE chunk=$CHUNK nlayers=$NLAYERS seed=$SEED sampler=$SAMPLER steps=$STEPS"; env | grep -E '^(P10_|P11_|SYCL_)' | sort; echo "dit-lib md5: $(md5sum $BUILD/libp10dit.so)"; "$VENV" -c "import torch; print('torch', torch.__version__, 'xpu', torch.xpu.is_available(), torch.xpu.get_device_name(0))" 2>/dev/null || echo "venv probe failed"; } >"$R/env_snapshot.txt"
z0=$(date +%s.%N)
( cd "$WORK" && P10_VSCALE="$VSCALE" timeout --signal=KILL "$TO" "$VENV" xpu/phase11/p11_run.py \
    --stage dit --te-dir "$TE_DIR" --out-dir "$R/out" \
    --frames "$FRAMES" --width "$WIDTH" --height "$HEIGHT" \
    --steps "$STEPS" --sampler "$SAMPLER" --seed "$SEED" --nlayers "$NLAYERS" --chunk "$CHUNK" \
    --dit-lib "$BUILD/libp10dit.so" --name "p56_${TAG}" ) >"$R/logs/dit.log" 2>&1
rc=$?
z1=$(date +%s.%N)
echo "rc=$rc" > "$R/rc.txt"
snap after >> "$GATE" 2>&1
python3 - "$R" "$rc" "$z0" "$z1" <<'PY'
import json, sys, os
r, rc, z0, z1 = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
out = os.path.join(r, "out")
td = json.load(open(os.path.join(out, "timings_dit.json"))) if os.path.exists(os.path.join(out, "timings_dit.json")) else {}
fwd = td.get("forward_ms") or []
rec = {"run": os.path.basename(r), "rc": rc, "dit_stage_wall_s": round(z1 - z0, 3),
       "dit_load_s": td.get("dit_load_s"), "text_refiner_s": td.get("text_refiner_s"),
       "sampler_s": td.get("sampler_s"), "steps_ms": fwd,
       "per_step_s": round(sum(fwd) / len(fwd) / 1000, 3) if fwd else None,
       "attn_ms": td.get("attn_ms"), "kv_ms": td.get("kv_ms"), "mlp_ms": td.get("mlp_ms"),
       "embed_ms": td.get("embed_ms"), "upload_ms": td.get("upload_ms"),
       "final_ms": td.get("final_ms"), "p10_mem_mib": td.get("p10_mem_mib"),
       "total_before_vae_s": td.get("total_before_vae_s")}
json.dump(rec, open(os.path.join(r, "run.json"), "w"), indent=1)
print(json.dumps(rec)[:800])
PY
echo "[p56] CELL DONE -> $R rc=$rc"
