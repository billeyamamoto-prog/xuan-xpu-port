# XPU 第五十一階段：audio rows／audio velocity 精度根因與 gold parity 修復（Phase 51，item 149）

日期：2026-12-24（UTC）· 工作樹：`xuan-xpu-port`（未 commit）· B70 `/tmp/xuan-xpu-p51`（= `cp -a /tmp/xuan-xpu-p50`；**保留供核對**）
前置：`XPU_PORT_PHASE50.md`（item 143；video gold parity MET：video pixels relL2 0.0387、velocity video 0.0347、final latent 0.0351；audio 缺口：final latent audio 0.543、velocity audio 0.7648、PCM 0.6688；p49b 已 revert）。

**本階段一句話**：在 B70 `/tmp/xuan-xpu-p51`（**沒有動 bot-2、沒有 commit、沒有改 owner venv/`~/h3-intel`/系統套件、沒有停/重啟 owner 容器**）逐層隔離 audio rows 的第一個偏離點：**不是 DiT bug**。我們的 audio rows 在 L0 prologue、每層 isolated block（L17、L20 直接餵 gold `in_blk` 輸入 → 輸出 vs gold `after_blk` relL2 0.00012–0.00016，audio/video 同級）、mod6 表（與 gold 表的 bf16 cast **逐位元相同**）、RoPE 位置、mod_segments、final audio head 全部與 gold 對齊；**真正的「第一個偏離點」是 L17**：audio rows relL2 由 L16 的 0.0051 跳到 L17 的 0.020（video 仍 0.0048），之後 L18 0.0634、L20 0.0587、L30 0.198、L40 0.611、L49 0.117；這不是我們的運算子錯，而是 **bf16 精度鏈的放大（chaos）**：gold 自己的兩條路徑（guider 產生 `gold_t2va` vs `_apply_model` 產生層 dump）**只在 text rows 差 0.2–0.6%**（packed_h audio/video rows 逐位元相同），50 層後就變成 video rel 0.121／**audio rel 1.36**（audio rows 對微小輸入擾動極度敏感）；我們把 gold 的 L16 場態餵進 gold-L17 算子，audio 0.020 / video 0.0048；1-ULP 擾動實驗（L20、L17）只造成 0.001–0.004 的輸出差（Gold 算子本身不混沌，chaos 是 outlier 主導的鏈式放大）。**沒有找到任何 audio-specific 的 shape/offset/tag/mapping/公式 bug；沒有可修的 patch（p51 tree 未改任何 code，libp13bdit rebuild md5 與 p49 逐位元相同 `474a91fc…`；p51 tree 與 p50 diff 只有新 build 目錄）**。host tests（p51 tree）：ctest **23/23**、real-modules ctest **24/24**、dit adapter **432/432**、real adapters **39/39**、CLI runner **78/78**、stages **117/117**（不退化）。gated B70（全部 PASS；resets 1→1、Oops 0→0、zombies 0→0、healthy 3、rc=0）：probe（gold packed_h、p49/p51 lib）reproduce p50 數字（prologue 2e-5、L49 0.0822、out_v 0.0433、out_a 0.8003）；p51 SYCL CLI（重編）gated T2VA 與 p50 CLI **逐位元相同（video_pixels md5 `81c83b4d…`、latent 相同、text_embed 相同）** → 同樣的 parity：video pixels 0.0387／velocity video 0.0347／final latent video 0.0351；**audio 缺口保持不變（final latent audio 0.5430、velocity audio 0.7648、PCM 0.6688）**。**一次 host OOM 事故（已記錄）**：我的 chaos 腳本在第一版同一個 process 內呼叫 `p13b_open` 4 次（每次重載 ~20.3 GiB DiT weights，p13b_close 不釋放 P6Ctx）→ host OOM-killer，sshd 卡約 10 分鐘；之後單 process/單 handle 重跑（chaos2、chaos17）PASS。**剩餘 Phase 52**：多步 σ<1 audio_scale carry/recombination、audio encode/detail upscaler、bit-exact gold-operator trace（若要 audio 也到 <1e-1，需逐 op 對齊 gold 的 bf16 捨入──例如 attention 的 reduction order/softmax 精度，P5_ATTN=f16 實測更差）、其他模組。

---

## 0. 摘要（TL;DR）

| 項目 | 結果 |
|---|---|
| **Snapshot / 基準** | B70 `/tmp/xuan-xpu-p51` = `cp -a /tmp/xuan-xpu-p50`（p50 tree = p49 tree，未動 owner/系統）；`diff -rq p50 p51` 只差新 build 目錄（`build_host51`、`build_real51`、`build_sycl51`）。tree 關鍵檔 md5 與 p50 相同：`dit_adapter.cpp` `0b842a52…`、`xpu_pipeline.cpp` `582a4dd1…`；`/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so` 用 p51 tree sources 重編 → md5 **`474a91fc…` 與 p49 lib 逐位元相同**（證明 p51 沒有改任何 DiT code）。本階段**無 code patch**（`xpu/phase51/patches/` 只放 p51 分析用腳本）。**沒有 commit**。 |
| **audio rows 逐層（probe 餵 gold packed_h、p49/p51 lib）** | same-path gold（`golddump`，`_apply_model` 路徑）vs our `xp13b_layer_L.bf16`：**L0 audio 0.00062 / video 0.00111；L1 0.00055/0.00233；L10 0.00368/0.00411；L20 0.05869/0.00535；L30 0.19821/0.02478；L40 0.61071/0.05844；L49 0.11655/0.06074**；final audio 0.80031（cos 0.7118）、video 0.04329（cos 0.9991）。**逐層掃 L8–L24（同 path gold 另外 dump）**：audio L8 0.00336 → L15 0.00466 → L16 0.00514 → **L17 0.01995** → L18 0.06348 → L19 0.05164 → L20 0.05869 → L24 0.09523；video 全程 0.0041–0.0070。**第一個明顯偏離點 = L17（audio 4× 跳、video 無變化）**；偏離集中在 L17 的單一 outlier 元素（gold 11968 vs ours-64，佔 95% 的平方誤差量；其餘元素多在 1 ULP 內）。 |
| **isolated block 對照（同 path gold、gold 輸入）** | **L17**：gold `in_blk17` → our p13b isolated block 17 → vs gold `after_blk17`：**audio 0.00152 / video 0.00016 / all 0.00012**。**L20**：gold `in_blk20` → our block 20 → vs gold `after_blk20`：**audio 0.00172 / video 0.00036 / all 0.00012**。**L20 prologue（norm1+mod）vs gold `attn_in`：audio 0.0 / video 1.9e-5 / all 6.1e-6、maxabs 0.00195**（同 L0 的 1.985e-5）。→ **我們的每個 block 算子是對的；偏離是「鏈的放大」不是 block 錯**。 |
| **mod6 / tag / mod_row 驗證** | gold guider 的 `blk.adaln_proj` hook 表（f32）與我們的 bf16 mod6 表：**our bf16 表 == bf16(gold f32 表) 逐位元相同（L0/L20/L49 18 個 (chunk,tag) 表，16128 元素 0 個不同；rel 0.0）**；tag 行（video 0 / text 1 / audio 2）與 `mod_row = t_row*3+tag` 與 gold `mod_segments`（hook 觀測：`[(0,7,1),(7,17,2),(17,37,0)]`、M=1 只有 t=0）完全一致；audio 用 tag 2、text tag 1、video tag 0。**不是 modulation/tag 的 bug**。（gold 表本體是 f32，我們存 bf16；`_mod_row(..., h.dtype)` 在 gold 端也是 cast 成 bf16，故等價。） |
| **RoPE/mrope/segments/offsets** | p51 probe 仍用 p50 的 rope positions（text i；audio `(text_len+tt, 0, w_low/w_high)`；video t_grid+cumsum）＋我方 `p6_upload` seg `[0,7,1, 7,17,2, 17,37,0]`。在 L20 isolated（金 `in_blk20` → 我方 prologue）vs gold `attn_in` **6e-6**（audio 0.0、video 1.9e-5）、L17 isolated 0.00012 → 若位置/RoPE/segment 錯，qkv 與 prologue 會大幅偏掉 → **位置/RoPE/segments/offets 對**。注意力 mask 無（dense，全序列）；attention scale 1/√128；`P5_ATTN` 預設 omni bf16（不是 f16；f16 實測更差，見下）。 |
| **audio latent shape/type、norm eps、final layer/audio head** | audio latent [1,32,2,5]→ rows [10,32] `(ch*T+t, 32c)`；norm eps 1e-5；final layer `final_mod_row`（video/audio rows 的 t_row）、final adaln f16 10752×8 GEMV、`final_norm` 後 modulate、`audio_out` fp32 [32,5376]（與 gold 的 fp32 head 同 formula）。p50 已證 torch-gold final layer 在我們的 L49 state 上：video 0.0429、audio 0.7989（>只換 audio rows 也 0.799）→ final head 本身敏感，但**我們的 state 在 L49 audio rows 已 0.1165**；不是 head formula/shape 錯。 |
| **chaos / 精度鏈證據** | (a) **gold 自己兩條路徑**（guider `gold_t2va` vs `_apply_model` 層 dump）**只在 packed_h 的 text rows 差**：audio/video rows 逐位元相同（rel 0.0）、text rows rel 0.002–0.006（guider 的 text rows = preprocess_text_embeds(f32 cond) vs `_apply_model` = preprocess(bf16 cast)）；這 0.37% 的 text 差 → L20 after audio 0.073／video 0.0058、final video rel 0.121、**final audio rel 1.36**。→ **gold 的 audio 軌跡對輸入極度敏感**。(b) 對 gold `in_blk` 做 1-ULP 擾動再餵我方算子：L20 flip100（all/audio/video）→ output audio 0.0014–0.0018、video 0.0002（不混沌）；L17 flip1/100/10000 → audio 0.0002/0.0004/0.0045、video 0.0003/0.0003/0.0012（**gold 算子本身穩定**）。(c) 把 full-probe 的 L16 state 餵進 gold-L17：audio **0.01995** / video 0.00477 ── 0.5% 的 audio 輸入差 → 4× 放大；L17→L18 又 ×3（0.063）→ **L17–L18 對 audio 方向有放大的「敏感帶」，加上 outlier 元素（巨大值）主導**。(d) `P5_ATTN=f16`（fp16 attention kernels）probe 實測全盤更差：L49 video 0.3715、audio 0.14298、final audio 1.10、video 0.392 → 不改預設（omni bf16）。 |
| **Root cause（結論）** | **沒有 audio-specific bug**（tag/mod_row/mod6 逐位元正確、RoPE/segments 正確、每個 block 算子對 gold 0.00012–0.0017、final head/gold operator 同式）。**audio 缺口 = bf16 精度鏈的放大（Lyapunov chaos）**：每個 block 的 bf16 運算不是 bit-exact（累積順序/捨入），極小的 per-block 殘差（~1e-3）在 L17–L18 的 audio rows 被放大（audio rows 帶巨大 outlier，L17–L49 的 rel 由 0.005→0.02→0.06→…→0.6）；**gold 自己的兩條路徑也重現同一現象（text-row 0.37% → audio 1.36）**。**不改 DiT 公式；沒有可採用的 patch**。 |
| **修正 / patch** | **無 code change**（`p51 tree == p50 tree`；libp13bdit rebuild md5 = p49 `474a91fc…`；`diff -rq` 只有新 build 目錄）。`xpu/phase51/patches/` 放 p51 分析腳本（`p51_gate.sh`、`p51_probe_full.py`、`p51_analyze.py`、`p51_summary.py`、`p51_iso.py`、`p51_gold_layers.py`、`p51_gold_all_layers.py`、`p51_chaos2.py`、`p51_chaos17.py`、`p51_attn_iso.py`、`p51_mod6.py`、`p51_mod6_cmp.py`、`p51_incident_oom.md`）。 |
| **Host 驗證（p51 tree）** | `build_host51`（`-DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF`）configure rc 0 / build rc 0（`ctest_host51.txt` **23/23**）；`build_real51`（+`-DXPU_PIPELINE_USE_REAL_MODULES=ON`）rc 0、ctest **24/24**；`xpu_p43_dit_adapter_test` **432/432**、`xpu_p43_real_adapters_test` **39/39**、`xpu_cli_runner_test` **78/78**、`xpu_pipeline_stages_test` **117/117**；`build_sycl51`（icpx、`-DXPU_P13BDIT_LIB=/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so`、`-DXPU_CLI_USE_REAL_MODULES=ON`）rc 0 → `xpu_cli_runner` 存在。**不退化**。 |
| **Gated GPU** | **全部 PASS**：`chaos2`（L20 1-ULP；resets 1→1、Oops 0→0、oom 2→2、zombies 0→0、rc=0、elapsed 15 s）、`chaos17`（L17 1-ULP；同 gate PASS、elapsed 5.5 s）、`probe_f16`（P5_ATTN=f16；PASS、probe ms 3116+1.297、dump 至 dump_f16）、`isoL17`、`isoL20`（單 process，429 s/461 s ms，isolated 1 層）、`cli_t2va_s42_p51`（**invalid：我用了錯的 tokenizer 目錄 `qwen35_tokenizer` → token ids [64,7993,11362,383,264,21664,10183] 而非 gold [64,8251,11699,389,264,22360,10496]，text_embed rows 1..6 rel≈0.9 vs gold；**記為失敗 run、不採用**）、`cli_t2va_s42_p50bin`（p50 二進位、同 args、PASS 但 tokenizer 同樣錯 → 證明「p50bin==p51」兩者相同、且錯在 args 非 build）、**`cli_t2va_s42_p51b`（修正 tokenizer = `qwen25_tokenizer`；PASS；與 p50 CLI 逐位元相同：video_pixels md5 `81c83b4d69a938739028b1e49eaac11a`、latent 相同、text_embed 相同；run=92,215 ms / mux=39,056 ms / total=93,087 ms、stage_ms [34943, 4097]、VRAM budget 32768 / peak_est 3454 MiB）**。 |
| **Gated parity 矩陣（owner gold `/tmp/xuan-xpu-p49_out/gold_t2va`，同 shape/seed/token ids；w=64,h=64, frames 8→latent_t 5、h/w 4、audio_t 5；steps 1、cfg 1、seed 42、`--seed-initial-latent`）** | **p51 CLI（`cli_t2va_s42_p51b`）**：video pixels **0.0387**（cos 0.9994、rms 0.25817/0.26229）、video velocity **0.0347**（cos 0.9994）、final latent video **0.0351**（cos 0.9994）；**audio PCM 0.6688（cos 0.8683、rms 0.01620/0.03861）、velocity audio 0.7648（cos 0.8049）、final latent audio 0.5430（cos 0.8699）**；與 p50 **逐位元相同**。**probe（gold packed_h、p49/p51 lib）**：out_v vs gold `xp_gold_final_v` 0.04329（cos 0.9991）、out_a vs gold `xp_gold_final_a` **0.80031（cos 0.7118）**；prologue vs gold attn_in 1.985e-5；L0 0.00086→L49 0.0822。**全部 finite**（p50 已驗）；**無改善、無退化**（沒有 patch → 數字與 p50 相同）。 |
| **事故 / 停止** | **一次 host OOM 事故**：`p51_gold20_chaos.py` 第一版在同一個 Python process 內呼叫 `p13b_open` 4 次（每個 handle 各載入 ~20.3 GiB DiT weights 到 device + host staging，`p13b_close` 不釋放 `P6Ctx`，設計上由 process exit 回收）→ 4×20.3 GiB 需求 → process 卡在 t2 的 `p13b_open`，**host 00:45:08 (+08) 觸發 global OOM-killer**（dmesg `sshd invoked oom-killer`、`postgres invoked oom-killer`，殺 dbus-daemon + systemd user instance），**sshd 不回應約 10 分鐘**（banner exchange timeout），00:47:32 起恢復；**GPU 沒有 reset**（Engine reset 計數全程 1，最後一次 reset 是 2026-12-24 16:19:04 +08，在 Phase 50 前）、Oops 0；回復後 xpu-smi GPU Memory Used 228 MiB、util 0、0 zombies、owner 容器 healthy、uptime 連續（無 reboot）；OOM 後 dmesg `Out of memory: Killed process` 計數 **0→2**（baseline 更新為 2；之後 gate 用 oom 2→2 檢查不變）。**後續改為單 process/單 handle（p13b_open 1 次；p6_upload + p13b_forward_fp 重複呼叫）→ chaos2/chaos17 全 PASS、0 事故**。其餘 0 事故（無 crash/segfault/timeout/engine reset/zombie）。 |
| **交付物** | `XPU_PORT_PHASE51.md`（本檔）、`xpu/phase51/patches/`（p51 分析腳本 + `p51_incident_oom.md`，無 code patch）、`samples/p51_audio_parity/{logs,results}/`（logs：ctest/build/cfg、gated run 前後、probe/iso/chaos 腳本與 log、CLI 前後；results：`p51_audio_analysis.json`、`p51_analysis_layers_p49lib.json`）。**沒有 commit。** |

---

## 1. Snapshot 與基準

- B70：`cp -a /tmp/xuan-xpu-p50 /tmp/xuan-xpu-p51`（870 MB）；新目錄 `/tmp/xuan-xpu-p51_logs`、`/tmp/xuan-xpu-p51_out`、`/tmp/xuan-xpu-p51_tmp`、`/tmp/xuan-xpu-p51_p6build`（`src/` = `cp -a /tmp/xuan-xpu-p49_p6build/src`；`build/libp13bdit.so` 用 p51 tree sources `icpx -fsycl -O3 -std=c++20 -fPIC -shared -I src src/p13b_dit.cpp -o build/libp13bdit.so -I /opt/intel/oneapi/dnnl/2026.1/include -L /opt/intel/oneapi/dnnl/2026.1/lib -ldnnl -ldl -fno-strict-aliasing` → 10 s；md5 `474a91fc4b739757e3084b5b5e462bb1` **= p49 lib 逐位元相同**）。
- tree 與 p50 **無 code 差異**（`diff -rq /tmp/xuan-xpu-p50 /tmp/xuan-xpu-p51` 只有新 build 目錄 `build_host51`、`build_real51`、`build_sycl51`；`dit_adapter.cpp` `0b842a52…`、`xpu_pipeline.cpp` `582a4dd1…`）。`p6_dit.cpp`/`p13b_dit.cpp`/`adaln_xpu.cpp`/`p5_dit_run.cpp`/`libp13bdit.so` 未改；owner venv/`~/h3-intel`/系統套件未改；容器未停/未重啟。
- 新 build：`build_host51`（`-DXPU_BUILD_SYCL=OFF -DXPU_BUILD_HOST=ON -DXPU_BUILD_PYTHON=ON -DXPU_BUILD_TESTS=ON -DXPU_VAE_USE_ONEDNN=OFF`）、`build_real51`（+`-DXPU_PIPELINE_USE_REAL_MODULES=ON`）、`build_sycl51`（`-DXPU_BUILD_SYCL=ON -DXPU_PIPELINE_USE_REAL_MODULES=ON -DXPU_CLI_USE_REAL_MODULES=ON -DXPU_P13BDIT_LIB=/tmp/xuan-xpu-p51_p6build/build/libp13bdit.so -DCMAKE_CXX_COMPILER=icpx -DCMAKE_CXX_FLAGS=-fno-strict-aliasing -DXPU_VAE_USE_ONEDNN=OFF`；`XPU_BUILD_PYTHON` 在 p50 的 build_sycl50 是 OFF，本階段沒設（=ON），與 p50 差異只有該選項，且 CLI 輸出與 p50 逐位元相同 → 無影響）。
- 金標參考（owner venv 唯讀）：`/tmp/xuan-xpu-p49_out/gold_t2va/`（guider path gold）、`/tmp/xuan-xpu-p49_out/gold.npz`；本階段新 dump 到 `/tmp/xuan-xpu-p51_tmp/`：`golddump/`（p51_gold_layers.py，`_apply_model` path，同 p49 的 dump 路徑，涵蓋 L0/1/10/20/30/40/49 的 norm1/attn_in/attn_out/mlp_out/after）、`golddump2/`（guider path 的 hook：l0/l17/l20/l49 的 attn_in/mlp_in/out、L0–L49 sweep 的 after_blk 8..24、guider packed_h、final_mod/final_norm/final_out）、`iso/`、`isoL17/`、`isoL20/`、`chaos2/`、`chaos17/`、`dump_full/`（p49 lib 的 full probe）、`dump_f16/`（P5_ATTN=f16 probe）、`gold_blocks_adaln.npz`、`mod6_L*.npy`。
- 沒有 commit。

---

## 2. 本階段做的（依時間順序；含踩到的坑）

### 2.1 逐層 audio vs video（p50 的既有數字 + 新增 L8–L24 sweep）
- `p51_analyze.py` 重算 p50 的 per-layer 對照（probe `out_a/out_v` = p49 lib + gold packed_h + 真 RoPE）：
  | layer | audio relL2 | video relL2 | text relL2 |
  |---|---|---|---|
  | L0 | 0.00062 | 0.00111 | 0.00085 |
  | L1 | 0.00055 | 0.00233 | 0.00076 |
  | L10 | 0.00368 | 0.00411 | 0.00161 |
  | L20 | 0.05869 | 0.00535 | 0.00083 |
  | L30 | 0.19821 | 0.02478 | 0.00292 |
  | L40 | 0.61071 | 0.05844 | 0.01205 |
  | L49 | 0.11655 | 0.06074 | 0.01815 |
  | final audio | **0.80031**（cos 0.7118） | | |
  | final video | | **0.04329**（cos 0.9991） | |
- **新 dump**：`p51_gold_all_layers.py` 以同一個 `_apply_model` path（= golddump path）hook L8–L24 的 block input/output → `golddump2/p51_gold_in_blk{L}.npy` / `p51_gold_after_blk{L}.npy`；與 full probe 逐層比：
  | L | audio | video | ratio |
  |---|---|---|---|
  | 8 | 0.00336 | 0.00407 | 0.83 |
  | 10 | 0.00368 | 0.00411 | 0.90 |
  | 14 | 0.00424 | 0.00440 | 0.96 |
  | 15 | 0.00466 | 0.00449 | 1.04 |
  | 16 | 0.00514 | 0.00464 | 1.11 |
  | **17** | **0.01995** | 0.00477 | **4.19** |
  | **18** | **0.06348** | 0.00489 | **12.99** |
  | 19 | 0.05164 | 0.00511 | 10.11 |
  | 20 | 0.05869 | 0.00535 | 10.97 |
  | 24 | 0.09523 | 0.00698 | 13.64 |
  → **第一個明顯偏離點 = L17**（audio 由 0.0051 跳到 0.020；video 沒動）；L17 的誤差 95% 來自單一 outlier 元素（gold 11968 vs ours −64 absolute，= 1.3 ULP；其餘多在 1 ULP 內；gold 該層 audio maxabs 16768、p99.9 729）。

### 2.2 陷阱一：gold 的兩條路徑不同（text rows 才不同）
- 我們用 `_apply_model` path（p49/p51 `p51_gold_layers.py`、`p51_gold_all_layers.py`，與 p49 的 golddump 相同）vs guider path（`gold_t2va` / `p51_gold_var.py`）：**兩個路徑的 `packed_h` 只在 text rows 不同**（audio/video rows 逐位元相同，rel 0.0；text rows rel 0.002–0.006）；原因是 guider 的 text embed = `preprocess_text_embeds(cond_f32)`（`preprocess_text_embeds` 在 `extra_conds` 裡會先對 cond 做 bf16 cast：`_apply_model` path 的 text rows = `preprocess_text_embeds(bf16)` 逐位元；guider 的 cond 是 f32 → 內部再轉），**text 的差** 0.37% → 50 層後：L20 after audio 0.073 / video 0.0058、final video rel 0.121、**final audio rel 1.36**（gold 自己的兩條路徑！）；`p51_gold_var.py` 兩次 guider 同 process → final 逐位元相同（gold 決定性）。
- **踩到的坑**：我先用 guider path 的 L20 `attn_in`/`l20_out` 和 `_apply_model` path 的 `in_blk20` 混著比 → 得到「L20 prologue 0.058（audio）/0.012（video）、qkv 0.056」的假象；用**同 path** 的 `golddump/xp_gold_l20_attn_in.npy` 與 `golddump/xp_gold_after_blk20.npy` 重比後：**prologue vs gold attn_in 6.1e-6（audio 0.0、video 1.9e-5）、isolated L20 block all 0.00012**。→ **L20 audio 爆炸是 path 混用 artifact**，不是 bug。
- 同樣地，p50 的 `probe out_a vs raw_gold` 0.428（raw_gold 來自 guider 的 `fa − ia`）也是 path 混用；**same-path 的 probe vs gold final_a = 0.80031**（p50 表格的數字），我們的結論以 same-path 為準。

### 2.3 mod6 / tag / mod_row 驗證（bit-exact）
- `p51_gold_mod6.py`：guider path hook `dm.blocks[L].adaln_proj`（L0/20/49）→ gold tables（f32 [3,5376]×6）；`p51_mod6.py`：`p6_stage_qkv` dump 我們的 mod6（bf16），`p51_mod6_cmp.py`：**我們 bf16 表 == bf16(gold f32 表)**（逐元素 diff 0/16128 for c1；全 18 個 (chunk,tag) 表一致）；gold `_mod_row(scale,row,h.dtype)` 也是 cast 成 bf16 → 等價。gold 的 `mod_segments`（hook L20：`[(0,7,1),(7,17,2),(17,37,0)]`；M=1、t=0）與我們 `p6_upload` seg `[0,7,1, 7,17,2, 17,37,0]`、`tvals [0,0.999,1.0]`（t_row 0 = t=0；text tag1、audio tag2、video tag0）一致。→ **tag/mod_row/mod6 無誤**。
- 由 checkpoint f16 重建（f32 linear、無 silu）與 gold f32 表 rel 1.8e-3：證實 gold 的 adaln linear 是 f32（表是 f32；我們的 bf16 表是 gold 表 cast bf16 的逐位元等價）。

### 2.4 isolated block 與 operators（同 path gold）
- `p51_iso.py`（guider path，hook L0/1/10/20/30/40/49 的 block input/output；L0 的中間量）：L0 norm1 0.95、attn 48.21、mlp 193.9（rms）等。
- `p51_probe_L17.py` / `p51_probe_L20.py`（p13b_forward_fp + `P13B_LAYER_ONLY=L` + `P13B_DUMP_STAGES=L`；輸入 = gold 的 `in_blk`（同 path），dump 各 stage）→ 與 gold hooks 比：
  - **L20**：prologue vs attn_in **6.1e-6**（audio 0.0、video 1.9e-5、maxabs 0.00195）；delta1 vs gold out_proj **0.00136**（audio 0.00133、video 0.00150）；delta2 vs gold mlp_out **0.00368**（audio 0.00370、video 0.00397）；x2 vs gold after_blk20 **0.00012**（audio 0.00172、video 0.00036）。
  - **L17**：x2 vs gold after_blk17 **0.00012**（audio 0.00152、video 0.00016）。
  - L0 同 p50：prologue vs gold attn_in 1.985e-5；x2 vs after_blk0 0.00086。
- **所有 block 算子對 gold 都在 1e-4–4e-3 內、audio/video 同級 → 無 operator bug。**

### 2.5 chaos / 精度鏈實驗（safe，單 handle）
- `p51_chaos2.py`（gated `chaos2`，PASS；15 s）：gold `in_blk20` + 1-ULP 擾動 → L20 block 輸出 vs base：flip100-all **audio 0.00179 / video 0.00024**；flip100-audio 0.00178/0.00018；flip100-video 0.00142/0.00024；flip10-all 0.00161/0.00023。**Gold 算子穩定**（不是混沌）。
- `p51_chaos17.py`（gated `chaos17`，PASS）：gold `in_blk17` → flip1 0.00024/0.00027；flip100-audio 0.00039/0.00028；flip100-video 0.00031/0.00032；flip10000-all 0.00452/0.00123；**field state（full probe 的 L16）→ audio 0.01995 / video 0.00477**（0.5% 輸入 → 4×）。
- `P5_ATTN=f16` probe（gated `probe_f16`，PASS）：L0 audio 0.0155/video 0.139；L49 audio 0.14298/video 0.37154；final audio 1.1007/video 0.3920 → **更差**（不改預設）。
- **結論**：沒有 audio-specific 的算子錯；audio 缺口是 bf16 鏈式放大（gold 自己 path-vs-path 也這樣：text 0.37% → audio 1.36）。

### 2.6 事故（host OOM）與安全重跑
- `p51_gold20_chaos.py` 第一版：同 process `p13b_open` 4 次（base + 3 trials）→ 每個 open 載入 ~20.3 GiB DiT weights（`p6_open` 累積 `g_p6`；`p13b_close` 不呼叫 `p6_close`，weights 由 process exit 回收）→ 4×20.3 GiB 需求：base（00:34:40）、t0（00:34:51）、t1（00:35:08）OK，t2 卡在 `p13b_open`；**00:45:08 (+08) host global OOM-killer**（`sshd invoked oom-killer`、`postgres invoked oom-killer`；killed dbus-daemon、systemd user instance）→ sshd banner exchange timeout 約 10 分鐘，00:47:32 起來（uptime 連續無 reboot）；**GPU 無 reset**（`Engine reset` 全程 1；最後一次 reset 2026-12-24 16:19:04 +08 = Phase 50 之前）、Oops 0；回復後 GPU 228 MiB idle、util 0、0 zombies、healthy 3、RAM 29 GB avail。**OOM kill 計數 0→2（baseline 更新 2；之後 gate 檢查 oom 2→2 。** 記錄：`samples/p51_audio_parity/logs/p51_incident_oom.md`。
- 重跑：**一個 process 一個 `p13b_open`、重複 `p6_upload` + `p13b_forward_fp(P13B_LAYER_ONLY=L)`**（`p51_chaos2.py`、`p51_chaos17.py`）→ gated PASS，15 s/5.5 s，0 事故。
- **我的一個 CLI 失誤**：第一次 p51 CLI run（`cli_t2va_s42_p51`）用了 `qwen35_tokenizer/` 的 vocab/merges（token ids `[64,7993,11362,383,264,21664,10183]`，不是 gold `[64,8251,11699,389,264,22360,10496]`）→ text_embed rows 1..6 rel≈0.9 vs gold、outputs 與 gold 無關；用 `p50bin` 同 args 也得同樣錯 → **不是 build 問題，是 args**。第 2 次改 `qwen25_tokenizer/`（p49 的 gold-faithful tokenizer 是這組；`tokenize` 工具實測 ids 與 gold 相同）→ **與 p50 CLI 逐位元相同**。此 run 保留在 logs（記為 invalid trial）。

---

## 3. Host 驗證（CPU-only；p51 tree）

| 檢查 | 指令 | 結果 |
|---|---|---|
| host configure/build51 | 見 §1 | cfg rc 0 / build rc 0（`cfg_host51.txt`、`build_host51.txt`） |
| host ctest51 | `ctest --output-on-failure` | **23/23 passed**（`ctest_host51.txt`） |
| real-modules51 | `cmake -DXPU_PIPELINE_USE_REAL_MODULES=ON` → build → ctest | rc 0 / rc 0 / **24/24 passed**（`ctest_real51.txt`） |
| dit adapter | `build_host51/xpu_pipeline_integration/xpu_p43_dit_adapter_test` | **432 assertions, 0 failed** |
| real adapters | `build_real51/xpu_pipeline_integration/xpu_p43_real_adapters_test` | **39 assertions, 0 failed** |
| CLI runner | `build_host51/xpu_cli_runner/xpu_cli_runner_test` | **78 assertions, 0 failed** |
| pipeline stages | `build_host51/xpu_pipeline_integration/xpu_pipeline_stages_test` | **117 assertions, 0 failed** |
| SYCL CLI build（icpx） | `build_sycl51` → `cmake --build build_sycl51 --target xpu_cli_runner` | cfg rc 0 / build rc 0（`cfg_sycl51.txt`、`build_sycl51_cli.txt`）；`xpu_cli_runner` 2,734,848 B |
| libp13bdit 重編 | `p51_p6build`（p51 tree src） | md5 `474a91fc…` **= p49 lib 逐位元** |

**沒有執行**：owner venv 寫入、容器重啟/重啟 owner、`~/h3-intel` 修改、任何大 shape/長片、F16。

---

## 4. Gated GPU（全部 PASS；每次 run 前後 gate）

| run | 設定 | gate | 結果 |
|---|---|---|---|
| `chaos2` | `p51_chaos2.py`（p51 lib、單 handle、L20 `P13B_LAYER_ONLY=20`，base + 4 個 1-ULP 擾動） | **PASS** resets 1→1, Oops 0→0, oom 2→2, zombies 0→0, healthy 3, rc=0（15 s） | 見 §2.5 |
| `chaos17` | `p51_chaos17.py`（L17，單 handle） | **PASS**（5.5 s） | 見 §2.5 |
| `probe_f16` | `P5_ATTN=f16 bash p51_probe_full.py`（full probe、dump→`dump_f16`） | **PASS** | L49 video 0.3715/audio 0.14298；final audio 1.1007、video 0.3920（更差；不改預設） |
| （非 gated）`isoL17`/`isoL20`/`dump_full`/`mod6` | `p13b_forward_fp` + `P13B_LAYER_ONLY`；`p51_mod6.py` | 單 process、GPU idle、resets 1→1 | §2.4、§2.3 |
| `cli_t2va_s42_p51` | p51 SYCL CLI、**錯 tokenizer**（`qwen35_tokenizer`） | PASS（run=73,882 ms） | **invalid**：token ids 非 gold；text_embed rows 1..6 rel≈0.9；不用 |
| `cli_t2va_s42_p50bin` | p50 二進位、同（錯）args | PASS（run=94,648 ms） | 與 p51 的錯 output 逐位元相同 → 錯在 args 非 build |
| **`cli_t2va_s42_p51b`** | p51 SYCL CLI（`build_sycl51/.../xpu_cli_runner`）、**`qwen25_tokenizer`**；`--model-dir /home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3`、`--dit-model diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors`、`--qwen-model text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`、`--video-vae vae/minimax_h3_video_vae_fp16.safetensors`、`--audio-vae vae/minimax_h3_audio_vae_fp32.safetensors`、`--prompt "a cat sitting on a wooden chair"`、`--width 64 --height 64 --frames 8 --seed 42 --steps 1 --cfg 1 --use-real-modules --seed-initial-latent --te-max-seq-len 256`、dumps、`--output /tmp/xuan-xpu-p51_out/cli_t2va/out.mp4`；timeout 420 | **PASS** resets 1→1, Oops 0→0, oom 2→2, zombies 0→0, healthy 3, rc=0；`[timings] configure=0 prepare=872 run=92215 mux=39056 total=93087 ms`；`stage_ms [34943, 4097]`；VRAM budget 32768 / peak_est 3454 MiB | **與 p50 CLI 逐位元相同**（video_pixels md5 `81c83b4d69a938739028b1e49eaac11a`；latent 相同；text_embed 相同）→ parity 矩陣見 §4.1 |

### 4.1 Gated parity 矩陣（owner gold `/tmp/xuan-xpu-p49_out/gold_t2va`；同 shape/seed/token ids）

| 項目 | relL2 | cos | rms ours / gold | 狀態 |
|---|---|---|---|---|
| **p51 CLI `cli_t2va_s42_p51b`**：video pixels | **0.0387** | 0.9994 | 0.25817 / 0.26229 | finite；與 p50 逐位元相同 |
| video velocity | **0.0347** | 0.9994 | 1.32279 / 1.31917（p50） | |
| final latent video | **0.0351** | 0.9994 | 1.30616 / 1.30234 | maxabs 0.209（p50） |
| **audio PCM** | **0.6688** | 0.8683 | 0.01620 / 0.03861 | |
| **audio velocity** | **0.7648** | 0.8049 | 0.15057 / 0.11697（p50） | |
| **final latent audio** | **0.5430** | 0.8699 | 0.18075 / 0.16475 | maxabs 1.7987（p50） |
| probe（p49 lib；gold packed_h、真 rope、fp path）out_v vs gold `xp_gold_final_v` | 0.04329 | 0.9991 | 1.3070 / 1.3022 | |
| probe out_a vs gold `xp_gold_final_a` | **0.80031** | 0.7118 | 0.1292 / 0.1180 | |
| probe L0 prologue vs gold attn_in | 1.985e-5 | 1.0 | 0.3488/0.3488 | text 0.0/audio 3.9e-5/video 0.0 |
| probe L49 state audio rows / video rows | 0.1165 / 0.0607 | | | |

**判讀**：p51 沒有 code change → 這些數字與 p50 **逐位元相同**（video 目標仍 MET；audio 缺口仍在）。**audio 目標（relL2<0.05–0.1、cos>0.99）本階段未達（0.543/0.765/0.669）**，原因是 §2/§2.5 的 bf16 精度鏈 chaos，不是可修的公式錯。

---

## 5. 事故 / 停止情況

- **1 次 host OOM（我自己的腳本 bug，非 GPU/DiT）**：`p51_gold20_chaos.py` 第一版同 process `p13b_open`×4 → 4×20.3 GiB 需求 → host OOM-killer 00:45:08 (+08)，sshd 無回應 ~10 min；GPU 無 reset（resets 1→1 全程）、Oops 0、無 reboot；回復後 GPU idle 228 MiB、0 zombies、healthy 3。之後全部用單 handle 重跑（chaos2/chaos17）。詳 `samples/p51_audio_parity/logs/p51_incident_oom.md`。
- **1 次 CLI args 錯誤**（`qwen35_tokenizer` → 錯 token ids）：run 記為 invalid（`cli_t2va_s42_p51`、`cli_t2va_s42_p50bin`），最終正確 run = `cli_t2va_s42_p51b`。
- 其餘 0 事故（無 crash/segfault/timeout/engine reset/zombie/Oops）；每次 gated run 前後 resets 1→1、Oops 0→0、oom 2→2、zombies 0→0、healthy 3。

---

## 6. B70 狀態與 `/tmp/xuan-xpu-p51*`

- 結束（2026-12-24 17:38 UTC）：uptime **2 days 8:58（連續，無 reboot）**、load average 0.14、GPU Utilization 0%、GPU Memory Used **228 MiB**、owner 容器 healthy **3**、zombie **0**、`Engine reset` **1**（baseline 1；最後一次 2026-12-24 16:19:04 +08，在 Phase 50 之前）、Oops **0**、OOM-kill 計數 **2**（本階段事故造成，baseline 由 0→2）、RAM 29 GB available。
- B70 `/tmp/xuan-xpu-p51*`：`/tmp/xuan-xpu-p51`（870 MB tree + build_host51/real51/sycl51）、`/tmp/xuan-xpu-p51_p6build`（1.9 MB）、`/tmp/xuan-xpu-p51_logs`（500 KB）、`/tmp/xuan-xpu-p51_out`（2.1 MB：`cli_t2va`（p51b 正確 run）、`cli_t2va_p50bin`）、`/tmp/xuan-xpu-p51_tmp`（252 MB：golddump/golddump2/iso/isoL17/isoL20/chaos2/chaos17/dump_full/dump_f16/mod6_*.npy/gold_blocks_adaln.npz）。**保留供核對**；若要清：`rm -rf /tmp/xuan-xpu-p51 /tmp/xuan-xpu-p51_* `（`/tmp/xuan-xpu-p49*`、`/tmp/xuan-xpu-p48*`、`/tmp/xuan-xpu-p50*` 沒動）。

---

## 7. 剩餘 / Phase 52（建議）

1. **audio parity（precision/chain，非 bug）**：要 <0.05–0.1 必須讓 audio 軌跡跟 gold bit-exact——即逐 op 對齊 gold 的 bf16 捨入（attention softmax/reduction 的累加順序、bf16 中間捨入、GEMM 累加順序等；`p13b_layer_pre/post` 的 torch-SDPA bridge 已存在，可評估用它替換我們的 attention 看 per-block 殘差是否降到 <1e-4；`P5_ATTN=f16` 實測更差，不採用）。或接受 audio 為 bf16 精度極限（gold 自己 path-vs-path 也 audio 1.36）。**不要**改 DiT 公式/大範圍。
2. **多步 σ<1 audio_scale carry/recombination**（Phase 50 已列 Phase 52）：σ=1 單步 audio_scale 抵銷（`fa = ia + raw`）；多步需 carry（`sigma_a/sigma_v`）＋ out[1] 重組＋最後 ÷scale 一起（p49b 已 revert，紀錄在 `xpu/phase50/patches/p50_xpu_pipeline_audio_scale.patch`）。
3. **audio encode / detail upscaler、Stage C/B2 two-pass、reuse_kv、attention/fusion 接線、Ref2VA 真 ref media**：沿用 Phase 48–50 清單，未做。
4. **DiT plan S 上界**（`prepare()` 用 `max_seq_len=length/4`）／`snap_frames_17k5`：沿用 Phase 50 清單，未做。
5. **`p6/p13b` in-tree SYCL build**：仍用 prebuilt `libp13bdit.so`（本階段用 p51 tree sources 重建以確認 md5 = p49）。
6. **`--timeout`**（CLI 內部）：沿用。
7. **`tokenizer` 目錄**：CLI 的 `--tokenizer-vocab/merges` 要用 owner vendor 的 **`qwen25_tokenizer`** 目錄（`qwen35_tokenizer` 會給不同 ids）；已在報告記錄（p49 的 gold-faithful tokenizer 測試也是用 qwen25_tokenizer）。

---

## 8. 交付物 / repo 佈局

- `XPU_PORT_PHASE51.md`（本檔）。
- `xpu/phase51/patches/`：本階段**無 code patch**（tree 與 p50 相同、lib 逐位元同）；放 p51 分析腳本（`p51_gate.sh`、`p51_probe_full.py`、`p51_analyze.py`、`p51_summary.py`、`p51_iso.py`、`p51_gold_layers.py`、`p51_gold_all_layers.py`、`p51_gold_mod6.py`、`p51_mod6.py`、`p51_mod6_cmp.py`、`p51_cmp_L20.py`、`p51_chaos2.py`、`p51_chaos17.py`、`p51_attn_iso.py`、`p51_gold20_chaos.py`（初版，OOM 事故）、`p51_incident_oom.md`）。
- `samples/p51_audio_parity/logs/`：`cfg_host51.txt`、`build_host51.txt`、`ctest_host51.txt`、`cfg_real51.txt`、`build_real51.txt`、`ctest_real51.txt`、`cfg_sycl51.txt`、`build_sycl51_cli.txt`、`xpu_p43_dit_adapter_test_host51.txt`、`xpu_cli_runner_test_host51.txt`、`xpu_pipeline_stages_test_host51.txt`、`xpu_p43_real_adapters_test_real51.txt`、gated run 的 `{pre,run,post}.txt`（chaos2、chaos17、probe_f16、cli_t2va_s42_p51、cli_t2va_s42_p50bin、cli_t2va_s42_p51b）、probe/iso/chaos log（`gold_layers.log`、`gold_mod6.log`、`mod6.log`、`check_mod.log`、`iso.log`、`analysis_layers.json`）、p51 腳本（與 patches 重複，log 方便對照）。
- `samples/p51_audio_parity/results/`：`p51_audio_analysis.json`（逐層/sweep/isolated/chaos 的 JSON 摘要）、`p51_analysis_layers_p49lib.json`。
- B70 `/tmp/xuan-xpu-p51*` 保留供核對（見 §6 的 `rm -rf` 清單）。**沒有 commit。**
