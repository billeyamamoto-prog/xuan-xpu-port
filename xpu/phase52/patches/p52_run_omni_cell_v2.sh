#!/usr/bin/env bash
# p52 wrapper: the copied harness scripts use plain `docker` (permission denied on this
# host for imbelliz) and xpu-smi `process` (2.2 has `ps`).  This driver performs the same
# steps as run_omni_t2va.sh (docker run per omni/README.md, /prompt via omni_submit.py,
# monitor_xpu.sh sampler, snapshots) using `sudo -n docker`, with hard timeouts and a
# RAM watcher.  Usage: run_omni_cell.sh <tag> <warm_runs> <cold_timeout_s> <warm_timeout_s>
set -uo pipefail
TAG="$1"; WARMN="$2"; COLD_TO="$3"; WARM_TO="$4"
H=/tmp/xuan-xpu-p52/xpu-omni-bench/scripts
R=/tmp/xuan-xpu-p52/xpu-omni-bench/runs/omni/$TAG
IMG=llm-scaler-omni:0.2.0-b3-comfyui-bmg
MODEL_DIR=/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3
CTR=omni-bench
UNET=minimax_h3_ref2va_pruned_int8_convrot.safetensors
CLIP=qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
VAE_V=minimax_h3_video_vae_int8_convrot.safetensors
VAE_A=minimax_h3_audio_vae_fp32.safetensors
PROMPT="A quiet cinematic landscape at sunrise with subtle natural motion, gentle camera drift, and matching ambient sound, soft golden light on the water and distant hills."
URL=http://127.0.0.1:8188
[ -e "$R" ] && { echo "FAIL: run dir exists: $R"; exit 2; }
mkdir -p "$R"/{workflows,output,input,user}
sudo -n docker rm -f "$CTR" >/dev/null 2>&1
# materialize workflows (same code as run_omni_t2va.sh fill_workflow)
for v in full latent latent_7step; do
python3 - "$H/api_t2va_${v}.json" "$R/workflows/api_t2va_${v}.json" "$UNET" "$CLIP" "$VAE_V" "$VAE_A" "$PROMPT" <<'PY'
import json, sys
src, dst, unet, clip, vaev, vaea, prompt = sys.argv[1:8]
s = json.dumps(json.load(open(src)))
s = s.replace("__UNET__", unet).replace("__CLIP__", clip).replace("__VAE_V__", vaev).replace("__VAE_A__", vaea).replace("__PROMPT__", prompt)
json.dump(json.loads(s), open(dst, "w"), indent=1)
print("workflow materialized:", dst)
PY
done
bash "$H/monitor_xpu.sh" snapshot "$R/snap_before_cell.txt" >/dev/null
bash "$H/monitor_xpu.sh" check-busy 0 || { echo "FAIL: device busy"; exit 3; }
# v2: start the sampler with the documented argv (monitor_xpu.sh start <log> [dev]);
# the frozen cmd_start read DEV as $2 (the log path) -> xpu-smi stats -d <log>.
xpu-smi discovery >/dev/null 2>&1 || { echo "FAIL: xpu-smi discovery"; exit 2; }
( while true; do
    echo "RAW,$(date +%s.%N),$(date -Iseconds)"
    xpu-smi stats -d 0 2>&1 || true
    echo "RAWEND"
    sleep 2
  done ) >>"$R/mon.log" 2>&1 &
echo $! >"$R/mon.log.pid"
cleanup() {
    set +e
    echo "[p52] cleanup: stop sampler, stop container"
    [ -n "${TAIL_PID:-}" ] && kill "$TAIL_PID" 2>/dev/null
    kill "$(cat "$R/mon.log.pid" 2>/dev/null)" 2>/dev/null
    if sudo -n docker container inspect "$CTR" >/dev/null 2>&1; then
        sudo -n docker logs --tail 200 "$CTR" >>"$R/server_final_tail.log" 2>&1
        sudo -n docker stop -t 30 "$CTR" >>"$R/cleanup.log" 2>&1
        sudo -n docker rm "$CTR" >>"$R/cleanup.log" 2>&1
    fi
}
trap cleanup EXIT
DOCKER_RUN=(sudo -n docker run -d --device=/dev/dri --network=host --shm-size=64g --name="$CTR" --workdir=/llm/ComfyUI
    -v "$MODEL_DIR":/models/host:ro -v "$R/input":/data/input -v "$R/output":/data/output -v "$R/user":/data/user
    "$IMG" python main.py --extra-model-paths-config /llm/configs/comfyui_host_models.yaml
    --input-directory /data/input --output-directory /data/output --user-directory /data/user --port 8188)
printf '%q ' "${DOCKER_RUN[@]}" >"$R/docker_run_command.txt"; echo >>"$R/docker_run_command.txt"
echo "[p52] starting container ..."
"${DOCKER_RUN[@]}" >/dev/null || { echo "FAIL: docker run failed"; exit 2; }
sudo -n docker logs -f "$CTR" >"$R/server.log" 2>&1 &
TAIL_PID=$!
for i in $(seq 1 120); do
    curl -s -m 3 "$URL/system_stats" >/dev/null 2>&1 && { echo "[p52] server ready"; break; }
    sleep 3
    [ "$i" -eq 120 ] && { echo "FAIL: server not up"; exit 2; }
done
{
    echo "=== omni cell env snapshot $(date -Iseconds) ==="
    echo "image: $IMG"
    sudo -n docker image inspect "$IMG" --format "image-id: {{.Id}}  created: {{.Created}}"
    sudo -n docker inspect "$CTR" --format "container: {{.Id}} {{.Name}} image={{.Config.Image}}"
    echo "--- docker ps ---"; sudo -n docker ps --format "{{.ID}} {{.Image}} {{.Names}} {{.Status}}"
    echo "--- torch/xpu in container ---"
    sudo -n docker exec "$CTR" python -c "import torch; print(torch.__version__, torch.xpu.is_available(), torch.xpu.get_device_name(0))" 2>/dev/null || echo "(unavailable)"
    echo "--- xpu-smi discovery ---"; xpu-smi discovery 2>/dev/null || true
} >"$R/env_snapshot.txt"
echo "[p52] env snapshot -> $R/env_snapshot.txt"
# wait for device idle before each timed submit, record queue wait; inotify-free: poll queue
wait_idle() {
    local max_s=600 t0=$(date +%s)
    while [ $(( $(date +%s) - t0 )) -lt "$max_s" ]; do
        local q; q=$(curl -s -m 5 "$URL/queue" 2>/dev/null || echo "{}")
        echo "$q" | grep -q "\"queue_running\": \[\]" && echo "$q" | grep -q "\"queue_pending\": \[\]" && { return 0; }
        sleep 2
    done
    return 1
}
ram_ok() {
    local avail; avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$avail" -ge 3000 ]
}
submit() { # run_id variant wf timeout
    local rid="$1" label="$2" wf="$3" to="$4"
    wait_idle || { echo "FAIL: queue not idle before $rid"; return 2; }
    ram_ok || { echo "FAIL: MemAvailable < 3000 MiB before $rid"; return 2; }
    python3 "$H/omni_submit.py" --url "$URL" --workflow "$wf" --run-dir "$R" --label "$label" --run-id "$rid" \
        --server-log "$R/server.log" --timeout-s "$to" 2>&1 | tail -5
    { echo "$(date +%s.%N),$(date -Iseconds),$(sudo -n docker stats --no-stream --format '{{.Name}},{{.MemUsage}},{{.CPUPerc}}' "$CTR" 2>/dev/null)"; } >>"$R/host_rss.log"
}
echo "[p52] COLD run (full A, timeout ${COLD_TO}s)"
submit "omni_${TAG}_cold01" full "$R/workflows/api_t2va_full.json" "$COLD_TO" || { echo "FAIL cold"; exit 1; }
echo "[p52] WARM runs (full A) x${WARMN}"
for i in $(seq 1 "$WARMN"); do
    rid=$(printf "omni_%s_warm%02d" "$TAG" "$i")
    submit "$rid" full "$R/workflows/api_t2va_full.json" "$WARM_TO" || { echo "FAIL $rid"; exit 1; }
done
bash "$H/monitor_xpu.sh" snapshot "$R/snap_after_cell.txt" >/dev/null
kill "$(cat "$R/mon.log.pid" 2>/dev/null)" 2>/dev/null
MON_STOPPED=1
echo "[p52] CELL DONE -> $R"
