# samples/p31_vae_encode_driver — Phase 31（item 108）：audio/video VAE encode driver 整合與 B70 驗證

此目錄是本階段的腳本與日誌。方法與完整數據見 `XPU_PORT_PHASE31.md`。code 在 `xpu/phase31/work/`，patches 在
`xpu/phase31/patches/`。

## 檔案

| 檔 | 內容 |
|---|---|
| `scripts/smoke_audio_encode_p31.cpp` | 真實 audio VAE（ComfyUI MiniMaxH3AudioVAE）lineage encoder 的 XPU smoke driver：`probe_lineage` → `stage_lineage` → `encode_lineage`（f32 base + 可選 `fast`；`--out=` dump；`set_use_vae_fastpath(false/true)` A/B） |
| `scripts/smoke_video_encode_p31.cpp` | video VAE encoder 的 XPU smoke driver：load → stage → `encode_video_f32`（t/h/w）；`--out=` dump、`P31_IN_DUMP=` 存輸入（給 gold）、`P31_VDBG=1` 逐 conv 印 dims |
| `scripts/p31_make_wave.py` | 產生與 smoke driver 相同的合成 waveform（LCG，seed 1）成 raw bin（給 audio gold） |
| `scripts/p31_gold_video.py` | Reuse Phase-14 `p14_gold.py`（vendor ComfyUI CPU gold）做 video encode 的 gold（raw bin in → latent raw bin out） |
| `scripts/p31_compare.py` / `cmp_audio_p31.py` | 比較 helper（audio 版：xuan layout `[B,S,C,T]` → comfy `[B,C,S,T]` 後算 relL2/maxabs） |
| `scripts/p15_gold_audio.py` / `p15_common.py` / `p15_compare.py` | Phase-15 audio gold（ComfyUI CPU f32；唯讀 vendor），本階段重用 |
| `scripts/p14_gold.py` | Phase-14 video gold 模組（被 `p31_gold_video.py` 重用） |
| `scripts/sycl_host_stub.hpp` | host-only 編譯用的 SYCL stub（probe/CPU 檢查用） |
| `scripts/run_gated_p31.sh` | gated wrapper：一次一個 GPU job（單 process、單 in-order queue）；pre/post `xpu-smi stats`、uptime、zombie、healthy、dmesg `Engine reset`/Oops；reset 增加 rc 99、zombie 增加 rc 98 |
| `scripts/test_onednn_conv3d_p31.cpp`, `test_scalar_conv3d_p31.cpp` | 單獨的 conv3d kernel 測試（量 oneDNN f32 fast path / scalar kernel 時間） |
| `logs/SUMMARY_results.txt` | 本階段所有 GPU 測試結果、事故、根因、最終 B70 狀態的摘要 |
| `logs/b70_dmesg_engine_resets_tail.txt` | B70 dmesg Engine reset 列表（含 session 內新增的 reset） |
| `logs/b70_dmesg_incident_lines.txt` | 事故 dmesg 關鍵行摘錄（timedout job、faulted address、reset 類別） |
| `logs/*_output.txt` | 各 smoke 的輸出（audio fast/base、video scalar/oneDNN、conv3d kernel tests） |

## 關鍵數字（詳見 SUMMARY 與報告）

| case | 結果 |
|---|---|
| audio encode 1600 samples（T=2） | base vs ComfyUI gold **relL2 1.615e-5**（maxabs 8.6e-5）；fast(bf16) vs gold **1.566e-3**；finite |
| audio encode 99200 samples（T=124） | base vs gold **relL2 3.785e-5**（maxabs 4.58e-4）；fast vs gold **1.733e-3**；finite |
| audio 時間 | T=2：scalar 28–35 ms（warm）、fast 27.7 ms；T=124：scalar 1300–1304 ms、fast 1245–1249 ms（−4%） |
| video encode load/probe | in_ch=3 base=128 z=24 moments=48 levels=6 blocks=12 spatial=16 temporal=4 clip=17 drop=3（721 MB f32 weights, 0.30 s） |
| video encode 1×16×16（scalar） | out [24,1,1,1]，finite，173.7 ms（cold）/ 28.9 ms 後續；1×16×16 oneDNN 315.8 ms |
| video encode 17×16×16（scalar） | out [24,2,1,1]，finite，128 ms，決定性（absmax 1.6435 兩次） |
| video encode 17×16×16（oneDNN f32） | 214 ms，finite，但 absmax 兩次不同（1.5764 / 1.7389） |
| 17×32×32 / 17×64×64 | **未完成**（job timeout → xe engine reset，xpu job timeout 觸發；已停手，見 INCIDENTS） |
| 事故 | 11 次 xe engine reset（125307 ccs guc6 → 127443 ccs guc2）；根因已修 4 個（groupnorm stats OOB、stage 上傳 race、onednn_conv3d layout/pads/namespace、safetensors parse）；17×32×32/64×64 仍有未解問題（scalar 也 hang） |

## 重現（B70; `/tmp/xuan-xpu-p31` 已在收尾時清除）

```
source /opt/intel/oneapi/setvars.sh
# audio (fast path build)
icpx -fsycl -O3 -std=c++20 -DXPU_AUDIO_VAE_ENCODE_USE_VAE_FASTPATH=1 -I work/xpu-audio-vae-encode/include \
  -I work/xpu-audio-vae-encode/src -I work/xpu-vae-perf-opt/include -I $DNNL/include \
  -c work/xpu-audio-vae-encode/src/audio_vae_encode_xpu.cpp   # + audio_lineage_kernels.cpp, sycl_kernels.cpp, vae_perf_opt.cpp
icpx -fsycl ... scripts/smoke_audio_encode_p31.cpp ... -ldnnl -o smoke_audio_encode_fp
# video (scalar / oneDNN builds)
icpx -fsycl ... -DXPU_VAE_USE_ONEDNN=1 -DXPU_VO_USE_VAE_FASTPATH=1 ... smoke_video_encode_p31.cpp vve.o sk_v.o ep.o od.o vpo.o -ldnnl
OUTDIR=/tmp/logs bash scripts/run_gated_p31.sh 120 ./smoke_audio_encode_fp <ckpt> 1600 fast
OUTDIR=/tmp/logs bash scripts/run_gated_p31.sh  60 ./smoke_video_scalar <video ckpt> 17 16 16
```
