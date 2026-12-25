#!/usr/bin/env bash
# p52 port cell: Phase-11 runner (p8_te.py + p11_run.py --stage dit / --stage vae) on the
# p52 tree (/tmp/xuan-xpu-p52/work, /tmp/xuan-xpu-p52/build/libp10dit.so).  Same protocol cell as
# the omni cell: 1344x768, 124f, res_multistep/simple 8 steps, seed 4242, landscape prompt,
# P10_VSCALE=2^-12, chunk 8192, nlayers 50, DiT and VAE in separate processes.
set -uo pipefail
TAG="$1"; WARMN="$2"; COLD_TO="${3:-900}"; WARM_TO="${4:-900}"
ROOT=/tmp/xuan-xpu-p52
R=$ROOT/xpu-omni-bench/runs/port/$TAG
WORK=$ROOT/work
BUILD=$ROOT/build
VENV=/home/imbelliz/h3-intel/.venv-xpu/bin/python
MODEL_DIR=/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3
CKPT=$MODEL_DIR/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
PROMPT="A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills."
FRAMES=124; WIDTH=1344; HEIGHT=768; STEPS=8; SAMPLER=res_multistep; SEED=4242; NLAYERS=50; CHUNK=8192
VSCALE=0.000244140625
TE_DIR=$ROOT/te_124f
[ -e "$R" ] && { echo "FAIL: run dir exists: $R"; exit 2; }
mkdir -p "$R"/{out,logs}
[ -f "$BUILD/libp10dit.so" ] && [ -f "$WORK/xpu/phase11/p11_run.py" ] && [ -x "$VENV" ] && [ -f "$CKPT" ] || { echo "FAIL: missing prerequisite"; exit 2; }
mkdir -p $ROOT/logs
GATE=$ROOT/logs/p52_gate_port_${TAG}.log
snap() {
  { echo "== $(date -u +%FT%TZ) $1 =="; echo "engine_resets=$(sudo -n dmesg | grep -c "Engine reset")"; echo "oops=$(sudo -n dmesg | grep -ciE "Oops|general protection fault")"; echo "oom=$(sudo -n dmesg | grep -c "Out of memory: Killed process")"; echo "zombies=$(ps -eo stat= | grep -c "^Z")"; echo "-- mem: $(free -m | sed -n 2p)"; echo "healthy=$(sudo -n docker ps --format "{{.Status}}" | grep -ci healthy)"; echo "-- avail_mib=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sudo -n xpu-smi stats -d 0 2>&1 | grep -E "GPU Memory Used|GPU Utilization" | head -2; }
}
snap before > "$GATE" 2>&1
# host RSS sampler: sum VmRSS of p11_run.py / p8_te.py processes -> host_rss.log (epoch,iso,rss_mib,value)
( while true; do
    total=0
    for pid in $(pgrep -f "p11_run.py|p8_te.py" 2>/dev/null || true); do
        if [ -r "/proc/$pid/status" ]; then v=$(awk '/^VmRSS:/{print $2}' "/proc/$pid/status" 2>/dev/null || echo 0); total=$(( total + v )); fi
    done
    echo "$(date +%s.%N),$(date -Iseconds),rss_mib,$(awk -v k="$total" 'BEGIN{printf "%.1f", k/1024}')" >>"$R/host_rss.log"
    sleep 3
  done ) &
RSS_PID=$!
( while true; do echo "RAW,$(date +%s.%N),$(date -Iseconds)"; xpu-smi stats -d 0 2>&1 || true; echo "RAWEND"; sleep 2; done ) >>"$R/mon.log" 2>&1 &
MON_PID=$!
cleanup() { set +e; kill "$RSS_PID" "$MON_PID" 2>/dev/null; }
trap cleanup EXIT
{ echo "=== port cell env snapshot $(date -Iseconds) ==="; echo "work=$WORK build=$BUILD venv=$VENV"; echo "ckpt=$CKPT"; echo "vscale=$VSCALE chunk=$CHUNK nlayers=$NLAYERS seed=$SEED sampler=$SAMPLER steps=$STEPS"; echo "dit-lib md5: $(md5sum $BUILD/libp10dit.so)"; "$VENV" -c "import torch; print(\x27torch\x27, torch.__version__, \x27xpu\x27, torch.xpu.is_available(), torch.xpu.get_device_name(0))" 2>/dev/null || echo "venv probe failed"; echo "--- xpu-smi discovery ---"; xpu-smi discovery 2>/dev/null | head -20; } >"$R/env_snapshot.txt"
# --- TE stage (timed cold; reuse cached TE dir otherwise)
if [ ! -f "$TE_DIR/cond.bf16" ]; then
    echo "[port] TE cold"
    T0=$(date +%s.%N)
    ( cd "$WORK" && timeout --signal=KILL 600 "$VENV" xpu/phase8/p8_te.py --out "$TE_DIR" --prompt "$PROMPT" ) >"$R/logs/te_cold.log" 2>&1 || { echo "FAIL: p8_te"; tail -5 "$R/logs/te_cold.log"; exit 2; }
    T1=$(date +%s.%N); python3 -c "print(f"{$T1-$T0:.3f}")" >"$R/te_cold_s.txt" || echo "$T1" >/dev/null
    echo "[port] TE cold wall: $(cat $R/te_cold_s.txt) s"
else
    echo "[port] reusing cached TE dir $TE_DIR (the same p11_1344x768_124f/te artifacts; cold TE 28.5 s from XPU_PORT_PHASE11)"
fi
run_one() { # rid timeout
    local rid="$1" to="$2"; local out="$R/out/$rid"; mkdir -p "$out"
    local name="xuan_xpu_port_1344x768_124f_${SAMPLER}${STEPS}_${rid}"
    echo "zombies_before=$(ps -eo stat= | grep -c "^Z")" >"$R/logs/${rid}.env"
    local z0 z1 z2
    z0=$(date +%s.%N)
    ( cd "$WORK" && P10_VSCALE="$VSCALE" timeout --signal=KILL "$to" "$VENV" xpu/phase11/p11_run.py \
        --stage dit --te-dir "$TE_DIR" --out-dir "$out" \
        --frames "$FRAMES" --width "$WIDTH" --height "$HEIGHT" \
        --steps "$STEPS" --sampler "$SAMPLER" --seed "$SEED" --nlayers "$NLAYERS" --chunk "$CHUNK" \
        --dit-lib "$BUILD/libp10dit.so" --name "$name" ) >"$R/logs/${rid}_dit.log" 2>&1
    local rc_dit=$?
    z1=$(date +%s.%N)
    [ $rc_dit -ne 0 ] && { echo "FAIL: p11_run --stage dit failed rc=$rc_dit for $rid"; tail -20 "$R/logs/${rid}_dit.log"; echo "rc_dit=$rc_dit" >>"$R/logs/${rid}.env"; return 2; }
    echo "[port] [$rid] VAE stage (separate process)"
    ( cd "$WORK" && timeout --signal=KILL "$to" "$VENV" xpu/phase11/p11_run.py \
        --stage vae --te-dir "$TE_DIR" --out-dir "$out" \
        --frames "$FRAMES" --width "$WIDTH" --height "$HEIGHT" --name "$name" ) >"$R/logs/${rid}_vae.log" 2>&1
    local rc_vae=$?
    z2=$(date +%s.%N)
    echo "zombies_after=$(ps -eo stat= | grep -c "^Z")" >>"$R/logs/${rid}.env"
    echo "rc_dit=$rc_dit rc_vae=$rc_vae" >>"$R/logs/${rid}.env"
    python3 - "$rid" "$z0" "$z1" "$z2" "$out" "$R" "$TE_DIR" "$rc_dit" "$rc_vae" <<'PY'
import json, sys, os
rid, z0, z1, z2, out, run_dir, te_dir, rc_dit, rc_vae = sys.argv[1:10]
td = json.load(open(os.path.join(out, "timings_dit.json"))) if os.path.exists(os.path.join(out, "timings_dit.json")) else {}
tv = json.load(open(os.path.join(out, "timings_vae.json"))) if os.path.exists(os.path.join(out, "timings_vae.json")) else {}
fwd = td.get("forward_ms") or []
rec = {
    "run_id": f"port_{rid}", "stack": "port", "variant": "full",
    "dit_start_ts": float(z0), "vae_end_ts": float(z2),
    "sampler": td.get("sampler_s"), "dit_load_s": td.get("dit_load_s"),
    "text_refiner_s": td.get("text_refiner_s"), "steps_ms": fwd,
    "per_step_s": round(sum(fwd) / len(fwd) / 1000, 3) if fwd else None,
    "video_vae_decode_s": tv.get("video_vae_decode_s"), "audio_vae_decode_s": tv.get("audio_vae_decode_s"),
    "mux_s": tv.get("mux_s"), "vae_stage_total_s": tv.get("total_s"),
    "total_before_vae_s": td.get("total_before_vae_s"),
    "dit_stage_wall_s": round(float(z1) - float(z0), 3),
    "vae_stage_wall_s": round(float(z2) - float(z1), 3),
    "te_dir": te_dir, "te_cold_s": open(os.path.join(run_dir, "te_cold_s.txt")).read().strip() if os.path.exists(os.path.join(run_dir, "te_cold_s.txt")) else None,
    "rc_dit": int(rc_dit), "rc_vae": int(rc_vae),
    "zombies": {l.split("=")[0]: int(l.split("=")[1]) for l in open(os.path.join(run_dir, "logs", f"{rid}.env")) if "=" in l and l.split("=")[0].startswith("zombies")},
}
json.dump(rec, open(os.path.join(run_dir, f"run_{rid}.json"), "w"), indent=1)
print(json.dumps({k: rec[k] for k in ("run_id","sampler","per_step_s","dit_stage_wall_s","vae_stage_wall_s","rc_dit","rc_vae")}))
PY
    return $(( rc_dit || rc_vae ))
}
echo "[port] cell plan: 1 cold + ${WARMN} warm runs (each = DiT process + VAE process)"
for i in $(seq 0 "$WARMN"); do
    if [ "$i" -eq 0 ]; then rid="port_${TAG}_cold01"; to="$COLD_TO"; else rid=$(printf "port_%s_warm%02d" "$TAG" "$i"); to="$WARM_TO"; fi
    run_one "$rid" "$to" || { echo "[port] STOP: failure in $rid"; break; }
done
snap after >>"$GATE" 2>&1
echo "[port] CELL DONE -> $R"
