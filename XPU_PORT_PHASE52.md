# XPU 第五十二階段：omni 官方 XPU stack vs 我們 port 的 head-to-head benchmark（Phase 52，item 161）

日期：2026-12-25（CST；UTC 2026-12-24 18:xx）· 工作樹：`xuan-xpu-port`（未 commit）· B70 `/tmp/xuan-xpu-p52`（保留供核對）· 未動 bot-2 / NIMNIM 原檔（拷貝到 `/tmp/xuan-xpu-p52/xpu-omni-bench`）· 未改 owner venv／`~/h3-intel`／系統套件，未停/重啟 owner 容器，B70 保持開機。

**本階段一句話**：在 B70（Arc Pro B70 32GB，xpu-smi 2.2.0，torch 2.14.0+xpu 官方 image、owner venv torch 2.15.0+xpu、oneAPI 2026.2.1/dnnl 2026.1.1）實際跑了 **omni 官方 stack（`llm-scaler-omni:0.2.0-b3-comfyui-bmg`，ComfyUI 0.45.0 + `video_minimax_h3_t2v` 模板 flatten 的 API graph，官方 README docker run 直接啟動）** 與 **我們 port（Phase-11 runner：`p8_te.py` TE 快取 + `p11_run.py --stage dit/--stage vae`，libp10dit.so 在 p52 tree 重編 md5 `6a666eff…`）** 的固定 cell（1344×768、124f、res_multistep/simple 8 steps、seed 4242、同 landscape prompt、同 DiT ckpt `minimax_h3_ref2va_pruned_int8_convrot.safetensors`、同 video VAE `minimax_h3_video_vae_int8_convrot.safetensors`）。**omni cold（第一個 job，全新容器）= server `Prompt executed in 267.57 s`（client wall 271.68 s；progress bar 8/8 steps 184 s、~23.0–23.6 s/step；peak VRAM 28,805 MiB；host MemAvailable 最低 14.8 GiB；resets 1→1、Oops 0、OOM 2→2、zombies 0→0）**；**我們 port warm = DiT stage 223.61 s（load 9.17 + text_refiner 0.81 + sampler 212.44；per-step 26.21 s）+ VAE stage 69.05 s（video decode 55.54、audio 1.79、mux 1.94）＝ 292.65 s（cold 298.11 s）**；**VRAM：port DiT 24,315–24,507 MiB / VAE 6,296 MiB；host RSS（port）7.8 GiB、omni server 20.0 GiB + docker stats 13.5–19.6 GiB（caveat：本機 docker stats 不含 file-mapped page cache）**。**敢講的倍率只有兩個（per-step：port 26.21 s vs omni cold 23.0–23.6 s/step → 1.11–1.14×；DiT 8-step sampling：port 212.4 s vs omni progress bar 184 s → 1.15×）**，**兩者都是「port / omni」＝ port 較慢 11–15%**，且 omni 的那個數字是 **cold run 的 progress bar**（warm 沒量到，見下）。**重大限制**：omni 的 **warm run 全部是 cache hit**（同一 API graph 重送，ComfyUI 0.45.0 回 `Prompt executed in 0.00 s`、5 s 內 success、outputs 指向同一 cached 檔）→ **沒有任何有效的 omni warm 數字**；**B/C decomposition（SaveLatent）在官方 image 上會 crash**（`'NestedTensor' object has no attribute 'contiguous'`）→ **沒有 omni per-stage 分解（TE / DiT / VAE+encode 只有「estimate by remainder」的 ASSUMPTION，不是量測）**；frozen harness 有 6 個 bug（monitor_xpu 的 `xpu-smi process`/`start` 參數/parser、check_b70_env 的 `docker` 權限、`docker logs -F`、omni_submit 的 >600 s regex、RUNBOOK cache-hit 沒處理、`SaveLatent` NestedTensor）——全部記錄在 `xpu/phase52/patches/p52_harness_bugs_found.md`，並用 p52 自己的 driver 繞過（`run_omni_cell_v3.sh`、`run_port_cell.sh`）。**沒有動 bot-2 原檔、沒有 commit、沒有跑超出安全的 shape、沒有 OOM/reset/Oops/zombie、SSH 正常、B70 回 idle 228 MiB、owner 容器 healthy 3、dmesg Engine reset 1（baseline 1）/ OOM-kill 2（baseline 2）。**

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **用了哪個 omni image** | **`llm-scaler-omni:0.2.0-b3-comfyui-bmg`**（sha256 `cc86b057…`，created 2026-11-16，27.4 GB；labels：torch 2.14.0+xpu、oneDNN 2026.0.0、ComfyUI 0.45.0 rev `989d93d0…`、workflow-templates 0.11.105、Kitchen 0.2.41、AIMDO 0.6.0、`ENV OMNIXPU_H3_TE_INT8_CR=1`、`OMNI_IMAGE_VERSION=0.2.0-b3`、xpu-target bmg）。B70 其他 tags：`intel/llm-scaler-omni:0.2.0-b2`（torch 2.14.0/ComfyUI 0.39.0/templates 0.11.76，**無 `OMNIXPU_H3_TE_INT8_CR`**、無 `/llm` ComfyUI tree？有 workflow template 但無 host config；較舊）、`intel/llm-scaler-omni:latest`（=0.2.0-b1，ComfyUI 0.31.0）、`omni-comfy:bak-039`（本地備份，0.39.0 系）。**選 b3-comfyui-bmg（最新、有 OMNIXPU_H3_TE_INT8_CR=1、templates 0.11.105）**；`check_b70_env.sh --image` 明確指定。 |
| **官方 run path（VERIFIED）** | 照 omni README「Run ComfyUI」原文：`sudo -n docker run -d --device=/dev/dri --network=host --shm-size=64g --name=omni-bench --workdir=/llm/ComfyUI -v <MODEL_DIR>:/models/host:ro -v <run>/input:/data/input -v <run>/output:/data/output -v <run>/user:/data/user llm-scaler-omni:0.2.0-b3-comfyui-bmg python main.py --extra-model-paths-config /llm/configs/comfyui_host_models.yaml --input-directory /data/input --output-directory /data/output --user-directory /data/user --port 8188`（直接 launch，非 DynamicVRAM entrypoint；沒加任何 env）。Server 18 s 起來；`/system_stats` comfyui 0.45.0 / installed_templates 0.11.105 / pytorch 2.14.0+xpu / xpu:0 B70；`OMNIXPU_H3_TE_INT8_CR=1` 在 container 內 `printenv` = 1。 |
| **官方 image 內的 workflow** | `video_minimax_h3_t2v.json`（templates 0.11.105）是 **subgraph 包裝**（`Image to Video (MiniMax H3)`）：ENABLED 節點 = `UNETLoader minimax_h3_fl2va_pruned_int8_convrot`（template 預設）、`CLIPLoader qwen3vl_32b_minimax_h3_nvfp4_awq`、`VAELoader video_vae_int8_convrot`、`VAELoader audio_vae_fp32`、`MiniMaxH3ImageToVideo`、`KSamplerSelect res_multistep`、`BasicScheduler simple `、steps 由 `ComfySwitchNode` 選（turbo off → 20）、`RandomNoise`、`BasicGuider`、`SamplerCustomAdvanced`、`VAEDecode`、`VAEDecodeAudio`、`CreateVideo (24 fps, bit_depth 8)`、`SaveVideo (video/MiniMax_H3, auto, auto)`；turbo 分支（`LoraLoaderModelOnly … turbo_8step`）由 `ComfySwitchNode(false)` 選掉。NIMNIM 的 flatten（無 turbo 節點、8 steps、seed 4242、length 124、1344×768）與此一致。 |
| **固定 cell** | 1344×768、124 frames（17k+5）、res_multistep / simple / 8 steps / denoise 1.0、BasicGuider（CFG=1，無 negative）、seed 4242、prompt（landscape）、DiT `minimax_h3_ref2va_pruned_int8_convrot.safetensors`（md5 `9747caca…`，兩邊同檔）、video VAE `minimax_h3_video_vae_int8_convrot.safetensors`（md5 `1522fc49…`，兩邊同檔；非 template 預設 fp16）、audio VAE `minimax_h3_audio_vae_fp32.safetensors`（同檔）。**TE：omni = template 預設 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（nvfp4-awq）；port = `qwen3vl_32b_minimax_h3_int8_convrot.safetensors`（owner venv int8）→ NON-COMPARABLE（PROTOCOL §5.1）**，aligned TE cell 沒跑（見 §6）。 |
| **omni cold（omni_res8_a_cold01）** | **status success**；submit→end（client）**271.68 s**；server log `Prompt executed in 267.57 seconds`；progress bar `8/8 [03:04<00:00, 22.98s/it]`（最後一個 bar 184 s；per-step 23.59, 23.19, 23.07, 23.03, 23.04, 22.99, 23.00, 22.98 s/it）；VRAM peak **28,805 MiB**（192→228 idle → 20.5 GiB 出現在 291 s 內第一個高點，之後 28.6 GiB 尾段 28,802–28,805）；host `MemAvailable` 最低 **14,767 MiB**；docker stats 13.51 GiB（caveat）；output `omni_bench/t2va_1344x768_124f_res8_00001_.mp4`（7,659,862 B，h264 1344×768 124f + aac 32 kHz stereo，5.167 s，md5 `8ffcd948…`）；resets 1→1、Oops 0→0、oom-kill 2→2、zombies 0→0、healthy 3。 |
| **omni warm（omni_res8_a_warm01/02）** | **INVALID：cache hit**。同一 API graph 重送 → ComfyUI 0.45.0 回 `Prompt executed in 0.00 seconds`、client wall 5.005 / 5.004 s、status success、outputs 仍指向同一個 `_00001_.mp4`（cached prompt 不重算；`execution_cached` 觸發）。**不是量測**；omni warm 有效數字 = **無**（需要修 harness：換 seed 不能改 graph 也要 unique prompt id / `control_after_generate`，或檢查 history 的 executed nodes / 用不同 filename_prefix 使 graph 不同——但那樣 cache 又回來；見 §6）。 |
| **port（對照）** | **Phase-11 runner**（p8_te.py TE 快取 [p11 的 `cond.bf16`，L=30 int8 Qwen3-VL；冷啟動 28.5 s 為 p11 參考] + `p11_run.py --stage dit` + `--stage vae` 分 process；`P10_VSCALE=2^-12`、chunk 8192、50 layers、seed 4242、res_multistep 8）。**cold**：dit 226.91 s（load 11.34、text_refiner 0.90、sampler 212.00、per-step 26.14）+ vae 71.21 s（video decode 55.54、audio 1.81、mux 1.99）＝ **298.11 s**；**warm**：dit 223.61 s（load 9.17、text_refiner 0.81、sampler 212.44、per-step 26.21）+ vae 69.05 s（55.54 / 1.79 / 1.94）＝ **292.65 s**。forward ms/step warm avg 26,206（attn 16,947 / kv 3,526 / mlp 3,432 / embed 177 / upload 39 / final 82）。VRAM DiT **24,315**（warm）/ 24,507（cold）MiB、VAE 6,296 MiB；host RSS port 7,756–7,775 MiB（max）；xpu-smi 期間無 reset/Oops/zombie/oom（gate 1→1 / 0 / 2→2 / 0→0）。 |
| **可比較的倍率（port/omni；>1 = port 慢）** | **(a) per-step：26.21 s（port warm native） vs 23.0–23.6 s/step（omni cold progress-bar 平均 23.045 s；8-step 平均 23.19）→ 1.11–1.14×（port 慢 11–14%）；(b) DiT sampling total（8 steps）：212.44 s vs omni progress bar 184 s → 1.15×（port 慢 15%）**。**這兩個只可比「stack」的 per-step，kernel 不同（CUTE_BHLD_D128 vs chunked dense f16 SDPA sidecar），且 omni 是 cold run（TE/VAE 不在內、整段 267.57 s 含 load+TE+steps 184+VAE/mux）。** **end-to-end（labeled，非 like-for-like）**：port cold 298.11 s（不含冷 TE 28.5 s）vs omni cold server 267.57 s → **1.11×**；但 omni cold 含全部 model load（TE 14.96 GB + DiT 20.0 GB + VAE ×2）、omni warm 若能量會比 cold 少 load（本階段量不到，cache hit）、port 每次 run 重開 18.5 GiB 權重（dit_load 9.2–11.3 s）。**不能報單一總倍率。** |
| **non-comparable（不可混）** | TE 量化（omni nvfp4-awq vs port int8）；omni warm 無效（cache hit）；沒有 omni B/C stage 分解（SaveLatent crash；TE+fixed / VAE+encode 只能「剩餘法」估算，標 ASSUMPTION）；load path 結構不同（port 每 run 重開 18.5 GiB）；runtime skew（omni torch 2.14.0+xpu / oneDNN 2026.0.0 / ComfyUI 0.45.0 vs port owner venv torch 2.15.0+xpu / oneAPI 2026.2.1 / dnnl 2026.1.1）；attention 實作（omni CUTE_BHLD_D128 `OMNI_ATTN_BACKEND=auto` → CUTE，seq=37,740 q/kv；port chunked dense f16 SDPA sidecar）；`minimax-h3-intel-xpu` 的 464.27 s 是獨立 ComfyUI baseline，**沒有混進任何數字**；CPU gold 也沒當速度 baseline。 |
| **事故 / 停止** | **0 事故**：所有 run rc=0、success；dmesg `Engine reset` 1→1（baseline 1，最後一次是 2026-12-24 16:19 +08，Phase 50 前）、Oops 0→0、`Out of memory: Killed process` 2→2（Phase 51 的 baseline 2）、zombies 0→0、owner 容器 healthy 3 全程、SSH 正常、uptime 連續（up 2 days 10:08 沒重開）。host `MemAvailable` 全程最低 ~14.7 GiB（omni cold，TE+DiT load 後），port warm 期間 ~27–28 GiB。**有一次我自己造成的假警報**：v1/v2 driver 的 `monitor_xpu.sh start`／`xpu-smi process` 是 harness bug（見 §5），第一次 cell（`res8_a_badmon1`）所有 VRAM 無效、被移到 `runs/omni/res8_a_badmon1`；另一次 `res8_a_callog_bad` 的 server.log 只有 122 B（`docker logs -F` 無效）；**沒有把那些數字當結果**（保留在 samples 裡歸為 bad）。 |
| **交付物** | `XPU_PORT_PHASE52.md`（本檔）、`xpu/phase52/patches/{p52_harness_bugs_found.md, p52_harness_patches.md, p52_run_omni_cell.sh, p52_run_omni_cell_v2.sh, run_omni_cell_v3.sh, run_port_cell.sh}`、`samples/p52_omni_bench/results/{omni,port,merged,...}`、`samples/p52_omni_bench/collect_root/merged/{comparison_table.md, merged_runs.csv, stats_summary.json}`、`samples/p52_omni_bench/logs/`、`results/p52_timings_summary.json`。**沒有 commit。** |

---

## 1. 背景與本階段目標（item 161）

主人要求速度比較要對 `intel/llm-scaler/omni` **官方 XPU stack**（不是 CPU gold，也不是獨立的 `minimax-h3-intel-xpu` ComfyUI baseline）。前階段成果：NIMNIM 的 harness（`/home/node/.orca/bots/nimnim/xpu-omni-bench/`，PROTOCOL.md / RUNBOOK.md / NOTES-IMPL.md / scripts/）尚未在 B70 執行；omni 官方沒有 end-to-end benchmark 指令，入口 = ComfyUI HTTP API + 官方 `video_minimax_h3_t2v` template；omni H3 是 int8 ConvRot weights + row-wise dynamic INT8、`OMNIXPU_H3_TE_INT8_CR=1`、dense-by-default、無 cache nodes；phase 11 的 1344×768 124f euler4 213.5 s / res8 ~305–320 s（TE 28.5 = ckpt 0.3 + CLIP init 25.0 + encode 3.15；DiT load 10.9 + refiner 0.71 + sampler 211.6；VAE 55.4 + 1.8 + 2.1）是我們 port 基準；B70 31 GB host RAM，Phase 51 曾 OOM 過一次。

本階段做（照任務）：
1. 在 B70 拷貝 harness 到 `/tmp/xuan-xpu-p52/xpu-omni-bench`（沒有動 bot-2 原檔），依 RUNBOOK 驗證 NOTES-IMPL §2 的 10 項 ASSUMPTION，跑 preflight（image 實際 tag、模型路徑、workflow template、dl mode），先做最小 validation 再決定是否開跑。
2. 官方 omni stack 固定 cell 的 cold run + warm runs（安全允許的次數），記錄 first-job 時間、stage 時間（progress bar / log）、VRAM peak、host RAM、reset/Oops/容器狀態。
3. 我們 port 的對照（同 cell / 可比較 stage）：確認 harness 的 `run_port_t2va.sh` 是否接 Phase 50/51 CLI → **沒有 Phase 50/51 CLI 入口**（`run_port_t2va.sh` 的 TODO，grep 也確認 `XPU_PORT_PHASE11.md`、`p11_run.py`、logs 0 筆 phase50/51）→ 用 Phase-11 runner（`p8_te.py` + `p11_run.py --stage dit/--stage vae`）並在 p52 tree 重建 `libp10dit.so`（同 phase-10 源碼，`p10_build.py` + `build_p10.sh`）。沒有改任何已驗證 code（跑的是原樣 p11 管線；p52 只有 driver 腳本）。
4. 用 `collect_results.py` 產 JSON/CSV/比較表（並說明它的 parser/資料模型 bug 與我實際使用的正確值）；`XPU_PORT_PHASE52.md`、`xpu/phase52/patches/`、`samples/p52_omni_bench/`。

---

## 2. 設定與驗證（ASSUMPTION ledger 結果）

### 2.1 NOTES-IMPL §2 的 10 項 ASSUMPTION：本機實測

| # | ASSUMPTION | 本機結果 |
|---|---|---|
| A1 | 確切 omni image tag 存在 | **PASS**：`llm-scaler-omni:0.2.0-b3-comfyui-bmg`（`sudo -n docker image ls`）。另有 `intel/llm-scaler-omni:0.2.0-b2`、`intel/llm-scaler-omni:latest`（0.2.0-b1）、`omni-comfy:bak-039`。**選 b3-comfyui-bmg**（唯一有 `OMNIXPU_H3_TE_INT8_CR=1` 且在 labels 標 `OMNI_IMAGE_VERSION=0.2.0-b3`）。`check_b70_env.sh` 原本用 plain `docker` 會 permission denied → 改 `sudo -n docker`。 |
| A2 | `minimax_h3_video_vae_int8_convrot.safetensors` 存在 | **PASS**：`/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_int8_convrot.safetensors`（2.81 GB，md5 `1522fc49…`）；fp16 版（5.2 GB，`1ee197be…`）也存在（template 預設用的是 fp16；本階段 primary cell 照 PROTOCOL 用 int8 版兩邊同檔，fp16 secondary cell 沒跑）。 |
| A3 | omni stack 可載入 port 的 ckpt | **PASS**：`minimax_h3_ref2va_pruned_int8_convrot.safetensors`（20.97 GB，md5 `9747caca…`）在 UNETLoader 列表中（`object_info/UNETLoader` 有兩種路徑 `MiniMaxH3/...` 與根目錄名，b3 image 的 combo 內含 `minimax_h3_ref2va_pruned_int8_convrot.safetensors`；`/models/host` ro 掛載的 `diffusion_models/`）。cold run `status success` 且 DiT loaded completely（19,996 MB）。 |
| A4 | SaveVideo DynamicCombo 接受 API 的 format:auto,codec:auto | **PASS**：SaveVideo 的 object_info required = video / filename_prefix / format，optional codec（DynamicCombo 的 codec 因 format=auto 是 hidden optional，NIMNIM 的 API graph 帶 `codec:"auto"` 沒被拒），cold run HTTP 200 / status success，mp4 寫出（h264 1344×768 124f、aac）。 |
| A5 | `Prompt executed in X seconds` 出現在 server log | **PASS**：`Prompt executed in 267.57 seconds`（<600 s）；>600 s 時 ComfyUI main.py 改印 `HH:MM:SS`（regex 會 miss）→ harness 的 omni_submit.py 需 hms fallback（本階段沒改原檔，見 §5）。 |
| A6 | xpu-smi 欄位/parser 對得上 | **PARTIAL/FAIL**：xpu-smi 是 **2.2.0.20250225**：沒有 `process` 子命令（有 `ps`，idle 時印 `No data`）；`monitor_xpu.sh` 的 `parse_mem_mib` 會把 `Memory Frequency (MHz) 9500` 當作「memory used」→ 必須從原始 log 的 `GPU Memory Used (MiB) ... current:` 重取（我改用自己的 sampler，見 §5）。`monitor_xpu.sh start <log>` 還有參數 bug（DEV 被指成 log 路徑）→ 第一次 cell 完全沒有 sampler 資料。 |
| A7 | `OMNIXPU_H3_TE_INT8_CR=1` 保持開啟 | **PASS**：container 內 `printenv OMNIXPU_H3_TE_INT8_CR` = 1；image env 也確實有。 |
| A8 | dmesg 可讀（reset 計數） | **PASS**：`sudo -n dmesg`（monitor_xpu snapshot 用 `sudo -n dmesg` → `sudo-dmesg 1` 是 baseline 1 的 Engine reset，Oops 0）。 |
| A9 | ComfyUI 在 prompt 完成前完全同步 XPU（queue-empty ⇒ device idle） | **PARTIAL**：queue 在 5 s 後是空的（cache hit / cold 完），但 prompts 是成功 → 放著；VRAM 在 run 完後會留在 24,950 MiB（warm cache hit）、沒有降到 228；`/queue` 空的同時 GPU 仍持模型（正常，ComfyUI 模型保持 resident）——所以「device idle = 228 MiB」不是 queue 的充分條件（omni 側就沒有 idle 過，除非 container 停掉）。 |
| A10 | port 側接受 `--runner phase50/51` | **FAIL（未實作）**：沒有任何 Phase 50/51 CLI 入口（grep 確認）；wire 的是 **Phase-11 runner**。`run_port_t2va.sh` 的 TODO 仍在。本階段用 Phase-11 runner。 |

### 2.2 Preflight 與安全過程
- `check_b70_env.sh --stack omni --image llm-scaler-omni:0.2.0-b3-comfyui-bmg`：**PREFLIGHT OK**（修 `sudo -n docker` 後；原本 FAIL 在 image check）。
- `check_b70_env.sh --stack port --stack-dir /tmp/xuan-xpu-p52`：**PREFLIGHT OK**（libp10dit.so、work tree、owner venv 2.15.0+xpu、ckpt、video VAE int8、audio VAE 都在）。
- `xpu-smi probe 0`：**FALLBACK / parser 取不到**（見 §5）→ 原始 RAW 表保留、peak 由 `GPU Memory Used (MiB)` line 重新解析。
- 最小 validation（沒有大 GPU work）：`omni` server 起來（18 s、`/system_stats`）；對 SaveVideo / CreateVideo / SaveLatent / MiniMaxH3ImageToVideo / VAELoader / CLIPLoader / UNETLoader / SamplerCustomAdvanced / BasicScheduler / BasicGuider / KSamplerSelect / RandomNoise 的 `object_info` 檢查（schema 和 NIMNIM 的 flatten JSON 一致：SaveVideo required 3 + optional codec、CreateVideo images/fps + optional audio/bit_depth/color_space/chroma_subsampling/codec、MiniMaxH3ImageToVideo clips/vae/prompt/width/height/length + optional first_frame/last_frame、SaveLatent samples+filename_prefix）。看 `video_minimax_h3_t2v.json` 的 subgraph（確認它就是 NIMNIM flatten 的來源，`SaveVideo widgets ["video/MiniMax_H3","auto","auto"]`，turbo 由 `ComfySwitchNode` 關掉）。看 `/llm/ComfyUI/comfy_extras/nodes_minimax_h3.py`：`MiniMaxH3ImageToVideo` 的 `length` 124 → `align_frame_count` → frame_count 124、latent_t 37、audio_t 207。判斷 **NIMNIM 的 API graph 對 b3-comfyui-bmg 應該合法**；實際 cold run 也 success。
- Preflight 小測試：`VAELoader + UNETLoader + CLIPLoader + MiniMaxH3ImageToVideo + SaveLatent` 在 server 上 `execution_error`（SaveLatent NestedTensor，A-B 的 blocker），`EmptyMiniMaxH3LatentAV + VAELoader + VAEDecode + SaveImage` success（4 s，VAE loaded 2,666 MB）——證明 **SaveVideo/VAEDecode 路徑沒問題，只有 SaveLatent 不行**。
- 模型檔 md5（唯讀計算）：DiT `9747caca…`、video VAE int8 `1522fc49…`、fp16 `1ee197be…`、audio VAE（578 MB）、TE nvfp4 `b0412eae…`、TE int8 `33e56e04…`。**沒有搬動/修改任何 owner 模型**（全程唯讀掛載 `:ro`）。
- 記憶體安全檢查：本機 B70 `docker stats MemUsage` 不含 file-mapped page cache（我做過 mmap 實驗：process RssFile 2.67 GiB 但 cgroup `file` 0、memory.current 只增在 kernel/pagetables）→ **以 `/proc/meminfo` 的 `MemAvailable` 當 guard**（driver 每次 submit 前檢查 ≥3000 MiB；實際最低 14.8 GiB）；沒有再跑 Phase 51 那種同時多次 open 的 pattern（單 process/單 handle）。

---

## 3. 結果

### 3.1 omni 官方 stack（primary cell）

- image: `llm-scaler-omni:0.2.0-b3-comfyui-bmg`；container 是依 README 直接 `python main.py` 起、無 extra env、`--shm-size=64g`、`--device=/dev/dri`、`--network=host`；`docker_run_command.txt` 在 `results/omni/`。
- 使用的 workflow：`workflows/api_t2va_full.json`（NIMNIM flatten 的 variant A，1344×768、length 124、KSamplerSelect res_multistep、BasicScheduler simple steps 8 denoise 1.0、RandomNoise seed 4242、BasicGuider、SamplerCustomAdvanced、VAEDecode + VAEDecodeAudio → CreateVideo 24 fps bd 8 → SaveVideo）。
- **cold01**（第一個 job，容器剛起、沒有 warm-up）：
  - client submit→end **271.679 s**；server `Prompt executed in 267.57 seconds`；queue_wait 0.0 s（submit 前 `/queue` 空）。
  - server log 順序：`got prompt` → VAE/audio 模型 load 就緒 → `Requested to load MiniMaxH3TEModel_` / `loaded completely; 31436.80 MB usable, 14960.20 MB loaded, full load: True` → `Found quantization metadata version 1 / Detected mixed precision quantization / Native ops: int8_tensorwise, asym_w4a8_int8 ...` → `Requested to load MiniMaxH3` / `loaded completely; 24062.45 MB usable, 19996.14 MB loaded, full load: True` → `attention CUTE #1/#2 heads=56 seq=30 bf16` → `attention CUTE_BHLD_D128 #1/#2/#3 heads=56 q=37740 kv=37740 bf16` → **progress bar `8/8 [03:04<00:00, 22.98s/it]`（最後一個 bar 184 s，8 個 it 各 23.59, 23.19, 23.07, 23.03, 23.04, 22.99, 23.00, 22.98 s/it）** → `Requested to load MiniMaxH3AudioVAE`（577 MB）/`loaded completely; 11349.56 MB usable` → `Requested to load MiniMaxH3VideoVAE` / `loaded completely; 10476.33 MB usable, 2665.86 MB loaded` → `attention CUTE_H3_VAE_D64 #1..#3 heads=32 seq=1797 fp16` → `Prompt executed in 267.57 seconds`。
  - **stage 分解（ASSUMPTION，只有 server log 的順序與 progress bar，不像 B/C 是量測）**：TE + 模型 load + 前置 = 267.57 − 184（8-step bar）− VAE/mux 段（剩餘）= 無法精確分；我們只知道：8-step progress bar 184 s；從 server 開始到 progress bar 之前（TE load 15.0 GB + DiT load 20.0 GB + text encode）與 progress bar 之後（audio VAE load 0.58 GB + video VAE load 2.67 GB + decode + CreateVideo + SaveVideo mux) 合計 83.6 s。**不做虛構的 per-stage 數字**；TE load 14.96 GB/DiT load 20.0 GB 是 log 的實際數字。
  - **VRAM**：mon.log（自製 sampler，2 s）從 idle 228 → 第一個高點 20,505 MiB（02:24:51）→ 持續爬 → 尾段 28,619–28,805 MiB，**peak 28,805 MiB**（run 267.57 s 內的 max；xpu-smi 最新版本回報值 28802–28805）。**超過 28 GiB 目標一點（28.13 GiB）**——沒有 crash/reset，但之後要跑更大 shape 要先降 VRAM（例如 entrypoint 的 reserve）。
  - **host RAM**：`MemAvailable` 最低 14,767 MiB（約在 DiT+TE 都載入時）；`docker stats MemUsage` 13.51 GiB（不含 file-mapped page cache，低估），server VmRSS ~20.0 GiB（RssFile 為主）；host 沒 OOM（oom-kill count 2→2）。
  - **輸出**：`output/omni_bench/t2va_1344x768_124f_res8_00001_.mp4`，7,659,862 B，ffprobe：h264 1344×768、124 frames、aac 32000 Hz stereo、5.1667 s、md5 `8ffcd948be86133aa5ff431ecf37bc26`。
- **warm01 / warm02**（同一個 running container、同一個 API graph）：**cache hit**。`status success`、client wall 5.005 / 5.004 s、server `Prompt executed in 0.00 seconds`、outputs 仍指同一 `_00001_.mp4`（沒新檔）、VRAM 停在 24,950 MiB（模型 resident，沒回 228；SamplerCustomAdvanced 整條 graph 被 ComfyUI 的 `execution_cached` 判為「已算過」——同 prompt_id 相同輸入）。**不算 warm 量測**；omni 的 warm 數字本階段 = **無有效值**。修法：API graph 加 `control_after_generate`（UI-only）或每次改 `filename_prefix` 讓 graph 不同（但會再次 cache？），或關 cache（`--disable-smart-memory`/`--cache-none`，需查 image 支援），或 `POST /prompt` 帶 `extra_data`，或用 `/history/{id}` 的 `executed`/`execution_cached` 檢查；**下一步**（§6）。
- 事故/安全：resets 1→1、Oops 0→0、oom-kill 2→2、zombies 0→0、healthy 3、MemAvailable min 14.8 GiB；**GPU 沒有 reset**（1 是 baseline，最後一次 reset 是 2026-12-24 16:19 +08，Phase 50 之前）。

### 3.2 我們 port 的對照（Phase-11 runner，同 cell）

`/tmp/xuan-xpu-p52/work` = 本工作樹的 `xpu/phase11/p11_run.py`、`xpu/phase8/{p8_run.py,p8_te.py}`、`xpu/phase6/p6_layout.py` 原樣 scp；`/tmp/xuan-xpu-p52/build/libp10dit.so` 由 `site/phase10/p10_build.py` + `build_p10.sh`（同 phase-10 源碼、icpx -fsycl、dnnl 2026.1）重編，md5 `6a666eff4dddfb74b94cb156997a8bbd`（`libp6dit.so` 也建了，沒用）。TE 用 `p11_1344x768_124f/te` 的 `cond.bf16`（L=30，int8 Qwen3-VL；**cold TE 28.5 s 是 phase 11 的參考，本階段沒重跑**，因為 p11 的 TE 冷啟動 + 1 warm run 已太久；driver 會在有 `cond.bf16` 時 reuse 並在 te_cold_s 記 null——下方 port cold 不含 TE）。

| run | DiT stage wall（load / refiner / sampler；per-step） | VAE stage wall（video decode / audio / mux） | total（不含 TE） | 備註 |
|---|---|---|---|---|
| **port cold01**（`port_res8_port_cold01`） | **226.909 s**（11.341 / 0.898 / **211.997**；**26.141 s/step**，forward ms `[26149.3, 26047.8, 26140.9, 26161.0, 26165.7, 26167.4, 26160.7, 26139.0]`；attn avg 16,904 / kv 3,521 / mlp 3,423 / embed 177 / upload 39 / final 83；p10_reset 0.022、p10_mem [18,470.8, 2,808.2, 21,279.1] MiB） | **71.205 s**（55.540 / 1.806 / 1.992；vae load 0.29+0.34；timings_vae total 69.858 s；stage wall 71.2 含 process 起動） | **298.114 s** | rc_dit=0, rc_vae=0；output mp4 5.43 MB（在 B70 `/tmp/xuan-xpu-p52/xpu-omni-bench/runs/port/res8_port/out/port_res8_port_cold01/`；samples 只留 timings）；VRAM DiT peak 24,507 MiB、VAE 6,296 MiB |
| **port warm01**（`port_res8_port_warm01`，同一天 board 已熱） | **223.607 s**（9.169 / 0.808 / **212.442**；**26.206 s/step**，forward ms avg 26,206.0；attn avg 16,947 / kv 3,526 / mlp 3,432 / embed 177 / upload 39 / final 82） | **69.047 s**（55.537 / 1.793 / 1.936；load 0.11+0.07） | **292.654 s** | rc=0；VRAM DiT peak 24,315、VAE 6,296；zombies 0→0 |

- port 的 `dit_load_s` 是模型「開啟/載入」時間，每次 run 都重開（p6_close 在 process exit 才回收）——9.2–11.3 s。
- 可能的話把 p11 的 TE 冷啟動 28.5 s 加上：port 全流程 cold ≈ 298 + 28.5 = **326.6 s**（標 ESTIMATE，TE 沒重測）。
- 記憶體：port DiT stage 24.3–24.5 GiB、VAE stage 6.3 GiB（兩者分 process），host RSS（p11 python process VmRSS）7.8 GiB max；host MemAvailable 全程 ~27–28 GiB。
- 安全 gate：port cell before/after resets 1→1、oops 0→0、oom 2→2、zombies 0→0、healthy 3；rc 0。

### 3.3 對照表（per-stage；**只報 per-stage，不報單一 blended 倍率**）

| stage | port | omni | port/omni | 可比性 | 說明 |
|---|---|---|---|---|---|
| **per-step（DiT）** | 26.21 s（warm native，`forward_ms` avg） | 23.0–23.6 s（cold progress-bar it/s：avg 23.045、8-step 平均 23.19） | **1.11–1.14×**（port 慢 11–14%） | **yes（stack 級）**，但 omni 是 cold、是 progress-bar 近似 | 兩邊 dense base recipe、同 ckpt、同 8 steps、同 seq 37,740；kernel 不同（omni CUTE_BHLD_D128；port chunked dense f16 SDPA sidecar）→「stack 對 stack」，不是 kernel 對 kernel。omni 的 per-step 含 moment/更新，port 的 `forward_ms` 不含 sampler 更新（1-step 的 outer loop 成本 < 0.1 s）→ 差別 < 0.5% |
| **DiT sampling total（8 steps）** | 212.44 s（warm `sampler_s`） | **184 s**（progress bar 8/8 最後 bar；cold） | **1.15×**（port 慢 15%） | yes（stack 級） | omni = TE+load 後到 sampling 完（含在 267.57 s 內）；變異數無法算（omni n=1，port warm n=1 + cold n=1） |
| end-to-end wall（labeled） | 298.11 s（cold，不含 TE）/ 292.65 s（warm）；+TE cold 28.5 = 326.6 s EST | 267.57 s（server，cold）/ 271.68 s（client，cold）；warm 無效 | 1.11×（vs omni cold server 267.57 s）——**labeled only** | **labeled（含不同 load path）** | port 每 run 重開 18.5 GiB（9.2–11.3 s）、omni cold 包含全部 model load（TE 14.96 GB + DiT 20 GB + VAE 0.58+2.67 GB）+ 第一次 warmup；omni warm（若能量）會少 load；這個 1.11× 不能當 like-for-like |
| TE encode | **cold 28.5 s（p11 參考：ckpt 0.3 + CLIP init 25.0 + encode 3.15）；warm encode ~3.15 s** | 無法分離（NVFP4 TE 的 load 14.96 GB + encode 在 267.57 − 184 − VAE 段之內） | - | **NON-COMPARABLE**（TE 量化不同：omni nvfp4-awq vs port int8；PROTOCOL §5.1） | 本階段沒跑 aligned TE cell（需 `--clip qwen3vl_32b_minimax_h3_int8_convrot` + `OMNIXPU_H3_TE_INT8_CR=1`，見 §6） |
| VAE stage | video decode **55.54 s**、audio 1.79 s、mux 1.94 s（native，warm）；VAE stage total 67.74–69.86 s | 不可精確分（remainder ESTIMATE ≈ 267.57 − 184 − 5（progress bar 前的 TE load/encode/DiT load）= **~78.6 s**，其中含 audio VAE load 0.58 GB + video VAE load 2.67 GB + decode + CreateVideo + SaveVideo mux） | **partial / ASSUMPTION**（port decode vs omni remainder） | partial（omni 那個數字是 ASSUMPTION，不是量測；含 mux/encode） | port 的 VAE decode 55.5 s 是遠大於 audio/mux 的瓶頸（占 VAE stage 80%）；omni 的 VAE 段推估 ~78.6 s（ASSUMPTION），邊界不超 ~79 s |
| peak VRAM | DiT 24,315–24,507 MiB；VAE 6,296 MiB | 28,805 MiB（whole container，包含 TE+DiT+VAE load 的瞬時 peak；尾段 28,619–28,805 維持在 sampling 期） | - | **partial**（量測剖面不同：omni 的 peak 是 cold 時 20.5→28.6 GiB 爬升的結果；port 是 DiT/VAE 分 process） | 兩邊都 < 32 GiB VRAM，但 omni 觸到 28,805 MiB（28.13 GiB，> 28 GiB 目標）；port 峰值 24.5 GiB |
| host RSS | 7.8 GiB（VmRSS） | docker stats 13.5–19.6 GiB（不含 file-mapped cache）；實際 server VmRSS 20.0 GiB；MemAvailable 最低 14.8 GiB | - | 不直接比（不同量法） | — |
| reset / Oops / OOM / zombie | 1→1 / 0→0 / 2→2 / 0→0 | 1→1 / 0→0 / 2→2 / 0→0 | — | yes（都 0 增量） | baseline：reset 1（最後一次 reset 為 2026-12-24 16:19 +08，Phase 50 前）、oom-kill 2（Phase 51 OOM 留下） |

**回答主人的「vs omni 倍率」**：**只有 per-step（1.11–1.14×）與 DiT 8-step sampling（1.15×）可以講（port 較慢 11–15%）**——這是「stack 對 stack」的數字，且 omni 只有 cold progress-bar 近似；**end-to-end 1.11× 只是 labeled（load path 不同 + omni warm 無效）**，**不報單一總倍率**。TE 是 NON-COMPARABLE（nvfp4 vs int8）；VAE 只有 ASSUMPTION remainder（~79 s vs port 55.5 s decode + 1.8 + 1.9）。這個結果和 Phase-11 我們自己的 res8 數字（sampler 211.6、per-step 26.1）一致，omni 官方 stack 的 DiT 比我們快約 11–15%/step——**比 464.27 s 的獨立 ComfyUI baseline 快很多（omni cold 267.57 s < 464.27 s；但那是 baseline，不能混）**。

---

## 4. 解釋與限制

1. **omni 官方 run path 與 NIMNIM NOTES-IMPL 一致**（b3-comfyui-bmg，ComfyUI 0.45.0，int8 ConvRot weights + row-wise dynamic INT8 + TE INT8 CR env，dense，無 cache nodes 生效；`OMNI_ATTN_BACKEND` 在 b3 是 auto → server log 顯示 `attention CUTE` / `attention CUTE_BHLD_D128`，即 CUTE 路線）。
2. **warm 量測還不存在**：ComfyUI 的 prompt cache 讓「同 API graph 重送」直接 0.00 s 回 cached 結果；NIMNIM 的 `run_omni_t2va.sh` 3 warm runs 會全部量到 cache hit（要修 harness 的 cell 定義）。在修好前，**omni 的任何 warm 宣稱都不成立**。
3. **stage decomposition 不存在**：SaveLatent（core node）在這版 image 上對 NestedTensor latent 直接 crash（`samples["samples"].contiguous()`）；NIMNIM 手動 flatten 的 variant B/C 兩個都會在 sampler 完後 AttributeError，拿不到 B/C 時間。要嘛找一個支援 NestedTensor 的 latent 輸出（例如某些「preview」/自訂節點）、要嘛用「只要 DiT 不走 VAE」的 graph 尾（例如 `VAEDecode → SaveImage` 單張圖，或在 graph tail 用 `PreviewAny` 之類的節點）來拿近似 B；或直接對 server log 的 progress bar（8/8 184 s）當 sampling 代表並把其餘當「TE+load+VAE」。**因此 TE / VAE+encode / per-step 的「量測」目前只有 port 有 native 數字；omni 只有 progress bar 和 remainder。**
4. **VRAM peak 28,805 MiB 是 cold run 的整段（包含 TE + DiT 都 resident + VAE 可瞬時）→ 比 28 GiB 目標高一滴滴；warm 的 VRAM 沒量到（cache hit 後停在 24,950；新的 cold-like run 才能量）。**
5. **memory 量法**：docker stats 在本機不可靠（file-mapped cache 不在 cgroup 的 file 計數），要看 `/proc/meminfo MemAvailable` + host 側 RSS；兩邊都要保留 headroom（本次最低 14.8 GiB 可用）。
6. **`xpu-smi` 是舊版（2.2.0）**：`process` 子命令不存在、`monitor_xpu.sh` 的 parser 會把 MHz 誤認為 memory；harness 的 monitor/collector 要修才會用（已記錄，未修原檔）。
7. **沒有跑**：fp16 VAE secondary cell、aligned-TE cell、DynamicVRAM entrypoint cell、SOL/SLA/VSA/cache cells、任何獨立 baseline（464.27 s）、多張卡/更大 shape。**沒有動** owner 容器/venv/模型、沒有 commit。

---

## 5. Harness 缺陷（原 bot-2 檔沒動；完整表在 `xpu/phase52/patches/p52_harness_bugs_found.md`）

| # | 檔案 | 問題 | 結果 | p52 workaround |
|---|---|---|---|---|
| 1 | `monitor_xpu.sh` | `xpu-smi process -d 0` 不存在（xpu-smi 2.2.0 是 `ps`），help 文字被當進程數 → 前 3 行有數字 → `check-busy` 回報「3 active processes」→ 每次 preflight abort | preflight 假失敗 | 拷貝改 `xpu-smi ps -d 0`；driver v3 自己做 busy check |
| 2 | `monitor_xpu.sh` | `cmd_start` 的 `DEV="${2:-0}"` 但 caller 傳 `start <mon.log> [device]` → `xpu-smi stats -d <log path>` → `Device not found` | 第一個 cell 完全沒 sampler 資料（`res8_a_badmon1` 作廢） | driver v3 自建 sampler loop（xpu-smi stats -d 0 每 2 s → mon.log） |
| 3 | `monitor_xpu.sh` / `collect_results.py` | parse_mem_mib / parse_mon_log 見 `MHz` 就 `FALLBACK` 且取了 `9500`（memory frequency）；真實 `GPU Memory Used` 28,805 會被比下去 | collector 的 `peak_vram_mib` 會是錯的（9500 或 24950 都可能）；`warm_peak_vram_mib` null | peak 由 mon.log 的 `GPU Memory Used (MiB) ... current:` 行重算（§3） |
| 4 | `check_b70_env.sh` / `run_*.sh` | plain `docker`（imbelliz 不在 docker group） | preflight image check FAIL；run scripts 的 docker 會死在權限 | 拷貝改 `sudo -n docker`；driver 全用 `sudo -n docker` |
| 5 | `run_omni_t2va.sh` | `docker logs -F` 不是 docker flag（應 `-f`） | server.log 只有 usage 訊息；omni_submit 的 regex 抓不到 → server_executed_s null | driver 用 `sudo -n docker logs -f` |
| 6 | `omni_submit.py` | regex 只抓 `Prompt executed in N seconds`；>600 s ComfyUI 印 `HH:MM:SS` | >600 s run 會得 null（本次 cold 267.57 s 沒踩到） | 註記；需 hms parser，未改原檔 |
| 7 | `run_omni_t2va.sh` | `--runs >= 3` 硬性、無 per-run/timeout、無 RAM guard | 不能 1 cold + 2 warm；無人值守風險 | driver 有每 run timeout + MemAvailable≥3000 MiB 檢查 |
| 8 | `api_t2va_full.json` / RUNBOOK warm cell | 同 graph 重送 → cache hit（0.00 s） | `warm01/warm02` = invalid（5 s、status success、同 output 檔） | 記錄為 blocker，無有效 warm 數字 |
| 9 | `api_t2va_latent*.json` | `SaveLatent` 對 NestedTensor crash（`nodes.py:558`） | B/C 分解不可能 → 無 per-stage 分解 | 記錄為 blocker；改用 progress-bar/remainder ASSUMPTION |
| 10 | （不是 harness bug） | docker stats 不含 file-mapped cache | 低估 host RAM | MemAvailable guard + 報實測 |
| 11 | 其他 | NOTES-IMPL 提到的 A5（`Prompt executed` line）在 b3 成立；A4 成立；`OMNIXPU_H3_TE_INT8_CR=1` 在 b3 是 env | — | — |

p52 自己的 driver 腳本：`xpu/phase52/patches/run_omni_cell_v3.sh`（可重跑：`run_omni_cell_v3.sh <tag> <warm_runs> <cold_timeout> <warm_timeout>`，注意目前 warm 會 cache-hit）、`xpu/phase52/patches/run_port_cell.sh`（`run_port_cell.sh <tag> <warm_runs> <cold_to> <warm_to>`）。這兩支都含 timeout、MemAvailable check、每 run gate snapshot、sudo docker、cleanup trap。

---

## 6. 下一步（剩餘工作）

1. **修 omni warm cell**：要讓 ComfyUI 真正重算（不是 cache）→ 例如 API graph 每次帶不同但等價的 widget（`filename_prefix` 加時間戳、`RandomNoise.noise_seed` 固定但加 `control_after_generate`？API 無此 widget；另一路是 `--disable-smart-memory` / `--cache-none` / `--disable-metadata` 等 ComfyUI args 查 b3 image 的 `--help` 支援），並在 `/history` 裡檢查 `execution_cached` / `status.messages` 的 `executed` 是否有 8 個 sampler 節點；之後跑 N≥3 warm。目前 1 cold + 0 valid warm。
2. **omni stage decomposition**：找不需要 SaveLatent 的 B/C 做法（例如 variant B 尾端 `VAEDecode → SaveImage` 單張，或 `SamplerCustomAdvanced → VAEDecodeAudio`+`VAEDecode` 只做一項、或自訂 node 不落檔；或直接讀 progress bar 當 sampling 的代表值並把「剩餘」當 TE+load+VAE）。需要一版能處理 NestedTensor 的 latent output 或改採用其他 Comfy-Org 支援的 node。
3. **omni warm VRAM / 長時間穩定性**：修好 warm 後量 warm VRAM 峰值（本次 warm 停在 24,950 MiB 是 cache hit 後模型 resident 的值，不可當 warm 量測）。
4. **aligned TE cell**（PROTOCOL §5.1）：omni 用 port 的 int8 TE（`qwen3vl_32b_minimax_h3_int8_convrot.safetensors`）+ `OMNIXPU_H3_TE_INT8_CR=1`（image 已預設）→ 讓 TE 可比、並可與 port 的 `p8_te.py` 直接對。需先確認 b3 的 CLIPLoader type=minimax 接受 int8_convrot 檔（目前 object_info 的 clip_name 列表有它）。
5. **fp16 video VAE secondary cell**（template 預設的 `minimax_h3_video_vae_fp16.safetensors`）作為 omni-only 參考列；**DynamicVRAM entrypoint cell**（`start_comfyui.sh --enable-dynamic-vram`，VRAM fallback 證據）與 SOL/SLA/VSA/CacheDiT cells 為後續。
6. **harness 修正**（未改原檔）：`monitor_xpu.sh`（ps、start 參數、parser）、`check_b70_env.sh`（sudo docker）、`run_omni_t2va.sh`（logs -f、timeouts、RAM guard、warm cell cache 問題）、`omni_submit.py`（hms parser、`execution_cached` 檢查）、`collect_results.py`（port/omni peak 解析、omni derived 為空時不要拿 omni = 5.0 s 去算 end-to-end ratio；port cold/warm 前綴 `port_port_` 的棒）。此外 `collect_results.py` 在這份 p52 資料上產出的 `comparison_table.md` 有明顯錯誤（見 `samples/p52_omni_bench/results/merged/README-collector-caveats.md`）：omni warm=5.005 s（cache hit）被當 warm median → `end_to_end_wall_s` 58.472×、omni 無 derived stages 時 dit/per_step/vae 變 None、port peak_vram_mib 解析失敗（warm_peak_vram_mib null）。**本報告的數字以 §3 為準，collector 的數字只保留作原始產物。**
7. **standalone CLI 124f benchmark**：`xpu_cli_runner`（Phase 48）的 full-res 124f 尚未跑（Phase 50/51 只有小 shape 64×64×8f）；若要接 `run_port_t2va.sh --runner phase50|phase51` 需要那支 CLI 的 124f 入口。
8. **平衡 quant/VAE 變體**：port 的 video VAE 用 int8 convrot（與 omni primary cell 同檔）已對齊；TE quant（omni nvfp4 vs port int8）不可對齊的根因 → aligned cell 後才可比。另 omni warm run 的 `prompt_id` 本身不變（同一 prompt hash）但如果換 seed 會讓 graph 不同 → 這是修 warm cell 的關鍵。

---

## 7. 檔案與清理

- `XPU_PORT_PHASE52.md`（本檔）。
- `xpu/phase52/patches/`：`p52_harness_bugs_found.md`（11 項）、`p52_harness_patches.md`、`p52_run_omni_cell.sh`（v1）、`p52_run_omni_cell_v2.sh`、`run_omni_cell_v3.sh`（實際跑的 omni driver）、`run_port_cell.sh`（實際跑的 port driver）。
- `samples/p52_omni_bench/`：
  - `results/omni/`：`run_omni_res8_a_{cold01,warm01,warm02}_full.json`、`mon.log`（545 KB，含 RAW 表）、`gate.log`、`host_rss.log`、`server.log`、`server_final_tail.log`、`env_snapshot.txt`、`docker_run_command.txt`、`snap_*.txt`、`workflows/api_t2va_*.json`。
  - `results/port/`：`run_port_res8_port_{cold01,warm01}.json`、`out_port_res8_port_*/timings_{dit,vae}.json`、`logs/port_*.log`、`mon.log`、`host_rss.log`、`gate_port.log`、`env_snapshot.txt`。
  - `results/p52_timings_summary.json`（我整理的可信值 + 說明）。
  - `collect_root/merged/`：`collect_results.py` 的原始輸出（`comparison_table.md`、`merged_runs.csv`、`stats_summary.json`、`per_run/`）——**有上述 bug，僅作原始產物**。
  - `logs/`：`omni_cell_res8_a_v3.log`、`port_cell_res8_port.log`、`omni_cell_res8_a.log`（v1）。
  - `res8_a_bundle.tgz`、`res8_a_v3.tgz`（B70 打包備份）。
- B70 `/tmp/xuan-xpu-p52/` **保留供核對**（工作樹 `/tmp/xuan-xpu-p52/{site,src,build,work,te_124f,xpu-omni-bench/runs/{omni/res8_a,omni/res8_a_badmon1,omni/res8_a_callog_bad,port/res8_port},logs}`；`xpu-omni-bench/runs/omni/res8_a/output/omni_bench/*.mp4` 是 omni 輸出；port 的 mp4 在 `runs/port/res8_port/out/`）。**沒有清**（若要清：`rm -rf /tmp/xuan-xpu-p52`；不會影響 owner）。**沒有動** `/tmp/xuan-xpu-p5x` 或 `/home/imbelliz/h3-intel`。
- **沒有 commit**（`git status` 裡只有既有 untracked 的 phase 文件 + 新 `XPU_PORT_PHASE52.md`、`xpu/phase52/`、`samples/p52_omni_bench/`）。
- B70 收尾狀態（2026-12-25 02:48 +08）：uptime up 2 days 10:08（連續沒重開）、GPU idle 228 MiB、util 0、zombies 0、owner 容器 healthy 3（open-webui、artex×2、artex-postgres、artex-docker-socket-proxy；juice-shop/gateway 等非 healthy 名單以外的正常）、MemAvailable 30.0 GiB、dmesg Engine reset 1（baseline 1）、Oops 0、OOM-kill 2（baseline 2）、**沒有 omni-bench / mmtest container 殘留**。
